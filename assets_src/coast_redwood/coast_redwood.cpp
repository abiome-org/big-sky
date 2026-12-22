#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1}, forward{1, 0, 0};
constexpr float golden = 2.39996323f;
constexpr int variants = 8;
constexpr MaterialId timber = mat_id(B::WeatheredTimber);
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Local X follows the rachis. Keep the spray plane facing the sky even on
// pendent branches, allowing individual shoots to twist around the axis.
Mat4 orient(Vec3 p, Vec3 axis, float roll, float size) {
    Vec3 x = normalize(axis);
    Vec3 across = std::abs(x.z) > .999f ? Basis::from_normal(x).tangent : normalize(cross(up, x));
    Vec3 y = across * std::cos(roll) + cross(x, across) * std::sin(roll);
    return Mat4::from_basis(x * size, y * size, cross(x, y) * size, p);
}

struct Redwood {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Fibrous bark", "tree.trunk");
    PartId roots = out.register_part("Buttress roots", "tree.root");
    PartId limbs = out.register_part("Scaffold limbs", "tree.branch");
    PartId dead = out.register_part("Self-pruned limbs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Two-ranked needles", "tree.foliage");
    PartId cones = out.register_part("Seed cones", "tree.cone");
    PartId litter = out.register_part("Redwood duff", "ground.litter");
    PartId stones = out.register_part("Mossy cobbles", "ground.rock");
    PartId fern = out.register_part("Polystichum munitum", "ground.fern");
    PartId sorrel = out.register_part("Oxalis oregana", "ground.sorrel");
    MaterialId bark, channel, charred, green, pale, russet, wood, leaf;
    uint32_t cone_id;
    float height, radius, crown, phase;
    Vec3 lean;
    int leader;

    Redwood(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(33, 41) * (.61f + .6f * env.age)), 8, 116);
        radius = .5f * clampf(params.get_float("dbh", r.range(1.48f, 2.55f) * (.35f + env.age)), .15f, 8);
        float ratio = params.get_float("crown_ratio", r.range(.49f, .57f) + .15f * (.65f - env.age));
        crown = height * (1 - clampf(ratio, .2f, .85f));
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * height * (.017f + env.wind_damage * .058f);
        tree.name = "Sequoia sempervirens";
        auto& library = out.custom_materials;
        auto m = library.get(mat_id(B::PonderosaBarkFissure));
        m.name = "Redwood fibre";
        m.micro_detail = MicroDetailType::BarkFissure;
        m.density_kg_m3 = 360;
        m.roughness = .94f;
        m.bump_scale = 201;
        m.bump_strength = .56f;
        m.coat_roughness = .69f;
        m.weathering_tint = {.042f, .021f, .013f};
        m.reflectance = Spectrum12::from_rgb_and_nir({.157f, .042f, .016f}, .275f);
        bark = library.register_material(m);
        m.name = "Compressed inner bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.053f, .015f, .012f}, .102f);
        channel = library.register_material(m);
        m.name = "Charcoal";
        m.reflectance = Spectrum12::from_rgb_and_nir({.013f, .01f, .008f}, .021f);
        m.weathering_tint = {.014f, .012f, .011f};
        charred = library.register_material(m);
        m.name = "Redwood shoot";
        m.micro_detail = MicroDetailType::BarkFissure;
        m.reflectance = Spectrum12::from_rgb_and_nir({.14f, .071f, .023f}, .23f);
        wood = library.register_material(m);
        m = library.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Sequoia sempervirens foliage";
        // Species index PROSPECT-D bands, including the 850 nm red edge.
        m.reflectance = Spectrum12({.04343f, .04527f, .04636f, .09224f, .12252f, .0729f, .05396f, .03982f, .29892f,
                                    .51657f, .5221f, .51249f});
        m.transmittance = Spectrum12({.00002f, .00004f, .00105f, .04955f, .07669f, .03079f, .01324f, .00082f,
                                      .24422f, .37682f, .37161f, .36727f});
        m.coat_weight = .26f;
        m.roughness = .41f;
        m.weathering_tint = {.026f, .045f, .011f};
        green = library.register_material(m);
        m.name = "Stomatal bands";
        m.reflectance = Spectrum12::from_rgb_and_nir({.129f, .204f, .103f}, .54f);
        pale = library.register_material(m);
        m.name = "Understory pinnules";
        m.reflectance = Spectrum12::from_rgb_and_nir({.052f, .138f, .024f}, .48f);
        leaf = library.register_material(m);
        m = library.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Rust red needle cast";
        m.reflectance = Spectrum12::from_rgb_and_nir({.225f, .064f, .017f}, .44f);
        russet = library.register_material(m);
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

    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, bool dry) {
        Rng r(key);
        Vec3 side = normalize(cross(up, dir) + up * r.range(-.38f, .38f));
        Vec3 n = normalize(cross(dir, side));
        Vec3 curve = n * r.range(-.16f, .23f) + side * r.range(-.15f, .15f);
        auto point = [&](float t) { return foot + (dir + curve * t) * (t * len); };
        p.curves[0].add_strand({foot, point(.33f), point(.67f), point(1)}, {.00135f, .001f, .0008f, .00032f});
        int count = int(len * r.range(570, 730));
        float angle = r.range(.25f, .59f);
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("blade", i));
            float t = (.2f + i + .53f * b.uniform()) / count;
            float tip = smoothstep(.74f, 1, t);
            float length = b.range(.015f, .025f) * (.74f + .26f * std::sin(t * kPi) - .39f * tip);
            float w = b.range(.00082f, .00119f);
            Vec3 d = normalize(side * (i % 2 ? -1 : 1) + dir * (angle + .89f * tip + b.range(-.13f, .13f)) +
                               n * b.range(-.13f, .29f));
            Vec3 a = point(t), c = a + d * length;
            Vec3 mid = lerp(a, c, .68f) + n * b.range(-.00025f, .0011f);
            Vec3 shoulder = lerp(a, mid, .38f) + n * .00018f;
            float tint = b.range(-.93f, .34f) + .44f * tip;
            p.curves[dry ? 3 : 1].add_strand({a, shoulder, mid, c}, {w * .38f, w * .95f, w, .00013f}, tint);
            if (!dry) {
                Vec3 offset = n * .00022f;
                p.curves[2].add_strand({a - offset, mid - offset, c - offset}, {w * .28f, w * .58f, .00007f},
                                       tint);
            }
        }
    }

    void sprays() {
        for (int i = 0; i < variants; ++i) {
            Prototype p;
            p.name = "Planar redwood fan " + std::to_string(i);
            p.curves.push_back(strands("Woody axes", wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Leaf blades", green, foliage));
            p.curves.push_back(strands("Abaxial stripes", pale, foliage));
            p.curves.push_back(strands("Retained shoots", russet, foliage));
            Seed key = seed.child("fan", i);
            Rng r(key);
            float len = r.range(.32f, .51f);
            Vec3 bend = up * r.range(-.24f, .12f);
            auto axis = [&](float t) { return (forward + bend * t) * (t * len); };
            p.curves[0].add_strand({{}, axis(.4f), axis(.7f), axis(1)}, {.005f, .0038f, .0024f, .0012f});
            float dry = .09f + .17f * (1 - env.moisture) + .28f * smoothstep(.59f, .79f, env.season);
            int arms = 7 + i % 4;
            for (int j = 0; j < arms; ++j) {
                Seed branch = key.child("arm", j);
                Rng b(branch);
                float t = .08f + .85f * (j + b.uniform()) / arms;
                Vec3 d = normalize(radial((j % 2 ? -1 : 1) * b.range(.54f, 1.23f)) + up * b.range(-.38f, .29f));
                float reach = b.range(.11f, .24f) * (1.2f - .59f * t);
                Vec3 start = axis(t), end = start + d * reach;
                p.curves[0].add_strand({start, lerp(start, end, .5f), end}, {.0023f, .0016f, .001f});
                int buds = b.range_int(3, 6);
                bool brown = b.chance(dry * (1 - smoothstep(.12f, .48f, t)));
                for (int k = 0; k <= buds; ++k) {
                    Seed bud = branch.child("shoot", k);
                    Rng s(bud);
                    float f = k == buds ? 1 : (.3f + k + .48f * s.uniform()) / buds;
                    Vec3 v = k == buds ? d
                                       : normalize(d * s.range(.43f, 1.34f) + cross(up, d) * (k % 2 ? -1 : 1) +
                                                   up * s.range(-.42f, .43f));
                    shoot(p, bud, lerp(start, end, f), v, s.range(.071f, .149f), brown);
                }
            }
            shoot(p, key.child("apex"), axis(1), forward, .14f, false);
            prototype(std::move(p));
        }
    }

    void cone() {
        Prototype p;
        p.name = "Peltate seed cone";
        auto stalk = strands("Cone stalk", wood, cones, Type::RoundBSpline);
        stalk.add_strand({{}, forward * .007f, forward * .015f}, {.0014f, .0011f, .0017f});
        p.curves.push_back(std::move(stalk));
        Mesh m;
        auto shell = out.custom_materials.get(mat_id(B::PineCone));
        shell.name = "Redwood cone scales";
        shell.reflectance = Spectrum12::from_rgb_and_nir({.106f, .037f, .012f}, .19f);
        shell.weathering_tint = {.052f, .018f, .008f};
        shell.bump_scale = 865;
        shell.bump_strength = .56f;
        shell.coat_roughness = .72f;
        m.default_material = out.custom_materials.register_material(shell);
        m.default_part = cones;
        // Each stalk expands to a wrinkled shield with a depressed centre.
        for (int i = 0; i < 24; ++i) {
            Rng r(seed.child("scale", i));
            float t = (i + .5f) / 24;
            Vec3 d = Vec3{0, 1, 0} * std::cos(i * golden) + up * std::sin(i * golden);
            Vec3 y = cross(forward, d);
            float bulge = std::sqrt(4 * t * (1 - t));
            Vec3 n = normalize(d * bulge + forward * (2 * t - 1));
            Vec3 z = cross(n, y);
            Vec3 foot = forward * (.011f + .020f * t);
            Vec3 end = foot + d * (.0074f * bulge) + forward * (.005f * (t - .5f));
            uint32_t base = m.positions.size();
            m.positions.insert(m.positions.end(), {foot, end});
            // A narrow, corrugated rim turns sharply into the recessed face.
            constexpr int sides = 24;
            for (int j = 0; j < sides; ++j) {
                Vec3 a = radial(j * kTwoPi / sides);
                Vec3 rim = y * (.0049f * a.x) + z * (.00325f * a.y);
                float fold = r.range(-.00021f, .00021f) + .00032f * std::sin(a.x * 11);
                m.positions.insert(m.positions.end(),
                                   {end + rim - n * .0008f, end + rim * .97f + n * (.00057f + fold),
                                    end + rim * .74f + n * (.00067f + fold),
                                    end + rim * .35f + n * (.00013f + fold * .44f)});
                uint32_t v = base + 2 + 4 * j, w = base + 2 + 4 * ((j + 1) % sides);
                m.indices.insert(m.indices.end(), {base, w, v, base + 1, v + 3, w + 3});
                for (int k = 0; k < 3; ++k, ++v, ++w)
                    m.indices.insert(m.indices.end(), {v, w, w + 1, v, w + 1, v + 1});
            }
            SurfaceAttrs attr;
            attr.color_jitter = r.range(-.2f, 1);
            m.attrs.resize(m.positions.size(), attr);
            m.attrs[base].ao = .1f;
            m.attrs[base + 1].color_jitter = -.86f;
            m.attrs[base + 1].ao = .26f;
            for (int j = 0; j < sides; ++j)
                m.attrs[base + 2 + 4 * j].ao = .36f;
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        cone_id = prototype(std::move(p));
    }

    void fan(Seed key, Vec3 pos, Vec3 axis, float vigor) {
        Rng r(key);
        float level = saturate((pos.z - crown) / (height - crown));
        float scorch = smoothstep(.21f, .98f, env.burn_severity - level * .78f);
        if (r.chance(scorch * .78f)) return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float spring = 1 - smoothstep(0, .18f, std::abs(env.season - .32f));
        st.tint_scale = Vec3{.84f + .37f * spring, 1 + .14f * spring, .73f} * (r.range(.48f, .95f) + .14f * level);
        st.scorch = scorch;
        st.snow = env.snow_load * level;
        st.moisture = env.moisture * (1 - level) * .24f;
        auto xf = orient(pos, axis, r.range(-.91f, .91f), vigor * r.range(.83f, 1.17f));
        int variant = r.range_int(0, variants - 1);
        out.instances[variant].add(xf, st);
        Rng c(key.child("cones"));
        if (!c.chance(.074f * env.age)) return;
        const auto& shoots = out.prototypes[variant].curves.front().vertices;
        int count = c.range_int(2, 3);
        for (int j = 0; j < count; ++j) {
            Vec3 foot = xf.transform_point(shoots.back().xyz());
            Vec3 d = normalize(normalize(axis) * .6f + radial(j * golden) * .97f - up * c.range(.42f, 1.07f));
            out.instances[cone_id].add(orient(foot, d, c.uniform() * kTwoPi, c.range(.84f, 1.14f)));
        }
    }

    int at_height(float z) const {
        auto first = tree.nodes.begin();
        return int(std::lower_bound(first, first + leader, z, [](const auto& n, float h) { return n.pos.z < h; }) -
                   first);
    }

    void bole() {
        float top = height - .55f;
        float taper_power = Rng(seed.child("taper")).range(.48f, .72f);
        for (float z = -.58f;;) {
            float t = std::max(z, 0.f) / top;
            Vec3 center =
                up * z + lean * (t * (.6f + .4f * t)) + radial(phase + 1.57f) * (.13f * t * std::sin(t * 10));
            float taper = (1 - t) / (1 - 1.37f / top);
            float size = radius * std::pow(taper, taper_power + .23f * smoothstep(.41f, .91f, t)) *
                         (1 + .27f * std::exp(-2.8f * std::max(z, 0.f)));
            leader = tree.add_node(
                {center, std::max(.012f, size), int(tree.nodes.size()) - 1, bark, stem, 0, env.age * (1 - t)});
            if (z == top) break;
            float step = z < 3 ? .025f : z < 7 ? .075f : std::max(.14f, top / 230);
            z = z + 1.4f * step >= top ? top : z + step;
        }
        for (int i = 0; i < 8; ++i) {
            // The two buttresses flanking a severe basal burn are consumed
            // inside the cavity, below the rolled edges of the scar.
            if (i < 2 && env.burn_severity > .33f) continue;
            Rng r(seed.child("root", i));
            Vec3 d = radial(phase + kTwoPi * i / 8 + r.range(-.09f, .09f)), y = cross(up, d);
            float length = radius * r.range(2.3f, 3.95f), bend = r.range(-.29f, .29f);
            int node = at_height(.72f * radius);
            for (int j = 1; j <= 12; ++j) {
                float t = j / 12.f;
                Vec3 p = (d + y * (t * bend + .033f * std::sin(t * 9))) * (length * t);
                p.z = radius * (.54f * std::exp(-3 * t) - .51f * t * t) + r.range(-.04f, .04f);
                node = tree.add_node({p, radius * (.39f - .36f * t), node, bark, roots, 1, env.age});
            }
        }
    }

    void snag(Seed key, int node, float angle, float reach, float width) {
        Rng r(key);
        Vec3 d = normalize(radial(angle) + up * r.range(-.55f, .32f));
        Vec3 p = tree.nodes[node].pos + d * (.88f * tree.nodes[node].radius);
        node = tree.add_node({p, 1.36f * width, node, channel, dead, 1, 1});
        int steps = 3 + int(reach * 3);
        for (int j = 1; j <= steps; ++j) {
            d = normalize(d + r.unit_sphere() * .48f - up * .085f);
            p += d * (reach / steps);
            float size = width * (1 - .62f * j / steps);
            node = tree.add_node({p, size, node, r.chance(.65f) ? bark : channel, dead, 1, 1});
            if (reach > .7f && j < steps && r.chance(.54f)) {
                Vec3 side = normalize(d + r.unit_sphere() * 1.46f);
                int fork = tree.add_node({p + side * .12f, size * .47f, node, channel, dead, 2, 1});
                tree.add_node({p + side * r.range(.19f, .66f) + up * .05f, .005f, fork, channel, dead, 2, 1});
            }
        }
    }

    void lateral(Seed key, int node, Vec3 d, float reach) {
        Rng r(key);
        Vec3 p = tree.nodes[node].pos;
        float width = std::min(tree.nodes[node].radius * .69f, .012f + .018f * reach);
        float curl = r.range(.08f, .42f);
        int steps = std::clamp(int(reach * 4 + 2), 3, 10);
        for (int j = 1; j <= steps; ++j) {
            Seed tip = key.child("tip", j);
            Rng b(tip);
            float t = float(j) / steps;
            d = normalize(d + b.unit_sphere() * .24f + up * (t * curl - .104f));
            p += d * (reach / steps);
            node = tree.add_node({p, lerpf(width, .005f, t), node, wood, limbs, 2, 1 - .88f * t});
            if (j == steps) fan(tip, p, d + up * .19f, 1);
            if (t < .39f && b.chance(.71f)) continue;
            int forks = b.chance(.55f) ? 2 : 1;
            for (int k = 0; k < forks; ++k) {
                Vec3 v =
                    d * b.range(.37f, 1.28f) + cross(up, d) * ((j + k) % 2 ? -1 : 1) + up * b.range(-.64f, .32f);
                fan(tip.child("fork", k), p, v, b.range(.78f, 1.18f));
            }
        }
    }

    void bough(Seed key, int node, float angle, float level, float reach) {
        Rng r(key);
        Vec3 p = tree.nodes[node].pos, axis = radial(angle), y = cross(up, axis);
        float width = std::min(tree.nodes[node].radius * .58f, .03f + reach * .031f);
        if (r.chance(.045f + env.wind_damage * (.4f + .34f * std::cos(phase - angle)))) {
            snag(key, node, angle, reach * r.range(.27f, .74f), width);
            return;
        }
        float pitch = r.range(-.45f, -.03f) + .53f * level * level - .39f * env.snow_load;
        float curl = r.range(.36f, .93f), bend = r.range(-.38f, .38f);
        int steps = std::clamp(int(reach * 2.85f + 2), 4, 18);
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            float lift = pitch + curl * t * t * t + .29f * (1 - smoothstep(.08f, .35f, t));
            Vec3 d = normalize(axis + y * (bend * t + b.range(-.23f, .23f)) + up * (lift + b.range(-.14f, .14f)));
            p += d * (reach / steps);
            float size = lerpf(.008f, width, std::pow(1 - t, .81f)) * (j == 1 ? 1.33f : 1);
            node = tree.add_node({p, size, node, j < 3 ? channel : bark, limbs, 1, 1 - .83f * t});
            if (j == steps) fan(joint, p, d, 1);
            if (t < .23f || (t < .45f && b.chance(.62f))) continue;
            int forks = b.chance(.48f) ? 2 : 1;
            for (int k = 0; k < forks; ++k) {
                Seed branch = joint.child("branch", k);
                Rng s(branch);
                Vec3 v = axis * s.range(.18f, 1.23f) + y * ((k + j) % 2 ? -1 : 1) +
                         up * (s.range(-.41f, .19f) + lift * .44f);
                float extent = std::min(2.13f, reach * s.range(.29f, .59f)) * (1.25f - .91f * t);
                lateral(branch, node, normalize(v), extent);
            }
        }
    }

    void canopy() {
        int stubs = int(crown * .72f);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs;
            float reach = radius * .32f + r.range(.12f, 2.6f) * t * t;
            float width = r.range(.045f, .13f) * radius;
            float bearing = phase + golden * j + r.range(-.71f, .71f);
            snag(key, at_height(crown * (.23f + .84f * t)), bearing, reach, width);
        }
        float span = height - crown - .54f;
        float width = std::min({height * .149f, radius * 6.3f, 6.f});
        int tiers = std::clamp(int(span * 1.12f), 6, 33);
        for (int i = 0; i < tiers; ++i) {
            Seed tier = seed.child("tier", i);
            Rng r(tier);
            float t = (i + r.range(-.27f, .27f)) / tiers;
            float z = crown + t * span;
            float angle = phase + i * golden + r.range(-.52f, .52f);
            float power = r.range(.67f, 1.17f) * (Rng(tier.child("suppressed")).chance(.18f) ? .63f : 1);
            int count = r.range_int(i < 2 ? 2 : 3, 6);
            for (int j = 0; j < count; ++j) {
                Seed key = tier.child("limb", j);
                Rng b(key);
                float a = angle + j * kTwoPi / count + b.range(-.32f, .32f);
                float reach = width * power * (1 - .96f * t * t) * (.79f + .21f * smoothstep(0, .18f, t)) *
                              (1 + .11f * std::sin(a - phase)) * b.range(.74f, 1.21f);
                int base = std::min(leader - 1, at_height(z + b.range(-.22f, .22f)));
                bough(key, base, a, t, std::min(reach, (height - z) * .96f));
            }
        }
        fan(seed.child("leader"), tree.nodes[leader].pos, up, 1);
        for (int j = 0; j < 7; ++j)
            fan(seed.child("spire", j), tree.nodes[leader - 1].pos, up + radial(j * golden), .86f);
    }

    // Split shared edges once at the shadow boundary, preserving the
    // fibre colour and moisture gradients on both sides of the cut.
    void fissures(Mesh& m, const std::vector<float>& relief) const {
        auto dark = [&](uint32_t v) { return relief[v] < 0; };
        std::unordered_map<uint64_t, uint32_t> edges;
        auto split = [&](uint32_t a, uint32_t b) {
            uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
            auto [it, added] = edges.try_emplace(key, m.positions.size());
            if (added) {
                float t = relief[a] / (relief[a] - relief[b]);
                m.positions.push_back(lerp(m.positions[a], m.positions[b], t));
                auto x = m.vertex_albedo[a], y = m.vertex_albedo[b];
                m.vertex_albedo.emplace_back(lerp(x.xyz(), y.xyz(), t), lerpf(x.w, y.w, t));
                auto attr = [&](float SurfaceAttrs::* v) { return lerpf(m.attrs[a].*v, m.attrs[b].*v, t); };
                m.attrs.push_back({attr(&SurfaceAttrs::curvature), attr(&SurfaceAttrs::ao), m.positions.back().z,
                                   attr(&SurfaceAttrs::sky_exposure), attr(&SurfaceAttrs::drip_factor),
                                   attr(&SurfaceAttrs::moisture), attr(&SurfaceAttrs::color_jitter),
                                   attr(&SurfaceAttrs::wear)});
            }
            return it->second;
        };
        auto faces = std::move(m.indices);
        m.indices.clear();
        m.face_materials.clear();
        auto face = [&](uint32_t a, uint32_t b, uint32_t c, MaterialId mat) {
            if (m.vertex_albedo[a].w + m.vertex_albedo[b].w + m.vertex_albedo[c].w < .19f)
                mat = charred;
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(mat);
        };
        for (size_t i = 0; i < faces.size(); i += 3) {
            uint32_t a = faces[i], b = faces[i + 1], c = faces[i + 2];
            if (dark(a) == dark(b) && dark(b) == dark(c)) {
                face(a, b, c, dark(a) ? channel : bark);
            } else {
                // Rotate the isolated vertex into a, retaining winding.
                if (dark(a) == dark(b)) {
                    std::swap(a, c);
                    std::swap(b, c);
                } else if (dark(a) == dark(c)) {
                    std::swap(a, b);
                    std::swap(b, c);
                }
                auto ab = split(a, b), ac = split(a, c);
                face(a, ab, ac, dark(a) ? channel : bark);
                face(ab, b, c, dark(b) ? channel : bark);
                face(ab, c, ac, dark(b) ? channel : bark);
            }
        }
        geom_ops::compute_normals(m);
        m.default_part = stem;
        m.face_parts.clear();
    }

    void flutes(Mesh& m) const {
        std::vector<float> relief;
        Vec3 offset = Rng(seed.child("grain")).unit_sphere() * 17;
        m.albedo_blend = .9f;
        Rng history(seed.child("old wounds"));
        float fire = std::max(env.burn_severity, history.range(.12f, .48f) * env.age);
        Vec3 knot = radial(history.range(0, kTwoPi));
        float knot_z = history.range(.65f, 3.4f) * radius;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            int k = std::max(1, at_height(p.z));
            auto& a = tree.nodes[k - 1];
            auto& b = tree.nodes[k];
            float t = saturate((p.z - a.pos.z) / (b.pos.z - a.pos.z));
            Vec3 v = p - lerp(a.pos, b.pos, t);
            v.z = 0;
            Vec3 d = normalize(v);
            float angle = std::atan2(v.y, v.x) - phase;
            float h = std::max(0.f, p.z) / radius;
            float old = (.53f + .69f * env.age) * (1 - smoothstep(.13f, .94f, p.z / height));
            Vec3 q = d + up * (p.z * .041f);
            float warp = gradient_noise(q * 4 + offset);
            float lobe = .5f + .5f * std::cos(8 * angle + warp * 1.47f);
            float flare = (1.02f * lobe * lobe + .14f) * std::exp(-h * 1.79f);
            // Grain bends around a burl. Shorter seams fork and die out
            // across the larger ridges as bark is shed.
            float burl = std::exp(-length_sq((d - knot) * 3.7f) - std::pow((p.z - knot_z) / (.54f * radius), 2.f));
            float twist = fbm(q * Vec3{7, 7, 9} + offset, 3);
            float grain = angle + .09f * warp + .065f * twist + .13f * burl;
            float fold = .78f * std::sin(27 * grain + gradient_noise(q * 13)) +
                         .49f * gradient_noise(q * Vec3{19, 19, 18} + offset);
            float fine = fbm(q * Vec3{39, 39, 16} + offset, 3);
            float fibre = gradient_noise(q * Vec3{124, 124, 28} + offset);
            float thread = gradient_noise(q * Vec3{213, 213, 49} + offset);
            float strand = .5f + .5f * std::sin(131 * grain + 4 * fine + 2 * fibre);
            float split = smoothstep(.38f, 1.06f, fold - .47f * fine + .14f * fibre);
            float shade =
                saturate(.81f - .77f * split + .64f * fine + .38f * fibre + .39f * thread + .44f * (strand - .5f));
            // A fire cavity follows a sheltered flute. Its margins converge
            // upwards as the intact cambium rolls over the burned wood.
            float scar = std::abs(std::sin(.5f * (angle - .393f + .09f * warp)));
            float margin = fire * (.54f + .067f * fine) - scar - .075f * h;
            float hollow = smoothstep(0, .158f, margin) * smoothstep(.06f, .62f, fire);
            float lip = smoothstep(-.09f, .01f, margin) * (1 - hollow) * fire;
            float relief_scale = std::min(.19f, b.radius * .21f) * old;
            p += v * (flare + .27f * burl + .058f * lobe * old + lip * .15f - hollow * (.46f + .92f * flare)) +
                 d * (relief_scale * (.31f * fine + .12f * fibre - .51f * split + .12f * strand + .086f * thread));
            SurfaceAttrs& s = m.attrs[i];
            s.height_above_ground = p.z;
            s.ao = shade * (1 - .82f * hollow);
            s.curvature = s.ao - .64f;
            s.sky_exposure = .31f + .33f * shade + .27f * (1 - old);
            s.color_jitter = clampf(fine * 2 + fibre, -1, 1);
            s.drip_factor = (1 - shade) * old;
            s.wear = env.weathering * (1 - shade);
            s.moisture = env.moisture * (1 - smoothstep(.2f, 1.6f, p.z));
            float bleach = smoothstep(.65f, 1.36f, shade + .49f * warp + .42f * fibre) * env.weathering;
            Vec3 rgb = lerp({.064f, .016f, .013f}, {.168f, .037f, .016f}, shade);
            rgb = lerp(rgb, {.212f, .067f, .032f}, bleach);
            float moss = smoothstep(.18f, .61f, .34f * d.y + .85f * warp + fine + env.moisture * .46f) *
                         (1 - smoothstep(.12f, 1.9f, p.z)) * (1 - .44f * shade);
            rgb = lerp(rgb, {.051f, .083f, .016f}, moss);
            float soot = std::max(hollow, smoothstep(.01f, .35f, fire * (.41f + warp + .24f * fine) - .10f * h));
            m.vertex_albedo.emplace_back(lerp(rgb, {.013f, .009f, .008f}, soot),
                                         lerpf(.14f + .17f * shade + .09f * moss, .021f, soot));
            relief.push_back(shade - .34f);
        }
        // Loose fibres follow the tessellated grain. Sample the two nearly
        // vertical edges of a triangle so both ends lie on the bark.
        auto fibres = strands("Fraying phloem", bark, stem);
        auto torn = strands("Torn seams", channel, stem);
        for (size_t j = 0; j < m.indices.size(); j += 3) {
            auto a = m.indices[j], b = m.indices[j + 1], c = m.indices[j + 2];
            Vec3 x = m.positions[a], y = m.positions[b], z = m.positions[c];
            if (x.z < 0 || x.z > 6 || m.vertex_albedo[a].w < .1f) continue;
            Rng r(seed.child("fray", j / 3));
            if (!r.chance(.37f)) continue;
            if (std::abs(x.z - y.z) < .011f)
                std::swap(x, z);
            else if (std::abs(x.z - z.z) < .011f)
                std::swap(x, y);
            Vec3 end = lerp(y, z, r.uniform());
            Vec3 lift = normalize(Vec3{x.x, x.y, 0}) * r.range(.0003f, .004f);
            float w = r.range(.00042f, .0016f);
            auto& set = r.chance(.42f) ? torn : fibres;
            set.add_strand({x, lerp(x, end, .44f) + lift, end + lift * .64f}, {w * .33f, w, w * .13f},
                           r.range(-.95f, .75f));
        }
        out.curves.push_back(std::move(fibres));
        out.curves.push_back(std::move(torn));
        fissures(m, relief);
    }

    // Bark uses spatial relief, so UV and tangent buffers can be released
    // once the tube tessellator has finished computing the surface.
    void store_wood(Mesh m) {
        m.tangents.clear();
        m.uvs.clear();
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void mesh_tree() {
        // Keep a single connected skeleton. Mesh the bole separately so that
        // its centimetre-scale fissures don't set the tessellation of twigs.
        TubeGraph trunk;
        trunk.nodes.assign(tree.nodes.begin(), tree.nodes.begin() + leader + 1);
        TubeMeshOptions opts;
        // Keep the angular samples aligned along the grain. Changing the ring
        // count with taper makes a narrow groove zigzag across the buttress.
        opts.radial_segments_min = opts.radial_segments_base = 792;
        opts.subdivisions_per_segment = 1;
        Mesh bole = geom_ops::mesh_tube_graph(trunk, opts, seed.child("bole"));
        bole.name = "Buttressed bole";
        flutes(bole);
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
        opts.radial_segments_base = 22;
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

    // Folded, tapering pinnae and the paired lobes of an Oxalis leaflet
    // share a keel. The outer margins warp away from its central vein.
    void blade(Mesh& m, Vec3 foot, Vec3 axis, Vec3 side, Vec3 n, float tint, bool heart) {
        uint32_t base = m.positions.size();
        int steps = heart ? 10 : 7;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float w =
                heart ? std::sqrt(4 * t * (1 - t)) * t * 1.68f : (.65f + .35f * std::sin(t * kPi)) * (1 - t * t);
            Vec3 p = foot + axis * t + n * (.004f * std::sin(t * kPi));
            Vec3 y = side * (.012f + w);
            m.positions.insert(m.positions.end(), {p - y, p + n * (.002f * w), p + y});
            SurfaceAttrs a;
            a.color_jitter = tint + .24f * t;
            m.attrs.resize(m.positions.size(), a);
            m.attrs[m.positions.size() - 2].color_jitter += .33f;
            if (i) {
                for (uint32_t j : {0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5})
                    m.indices.push_back(base + j);
                base += 3;
            }
        }
    }

    uint32_t frond(int variant) {
        Prototype p;
        bool heart = variant == 0;
        p.name = heart ? "Redwood sorrel" : "Sword fern";
        Mesh m;
        m.default_material = leaf;
        m.default_part = heart ? sorrel : fern;
        m.double_sided = true;
        auto stalk = strands("Rachis", leaf, m.default_part, Type::RoundBSpline);
        if (heart) {
            Vec3 tip{.027f, 0, .113f};
            stalk.add_strand({{}, up * .065f, tip}, {.0013f, .001f, .0007f});
            for (int i = 0; i < 3; ++i) {
                Vec3 d = radial(i * kTwoPi / 3);
                for (float sign : {-1.f, 1.f})
                    blade(m, tip, d * .03f + cross(up, d) * (.009f * sign) + up * .006f, cross(up, d) * .0105f, up,
                          .24f, true);
            }
        } else {
            Seed key = seed.child("fern", variant);
            float lift = .42f + .29f * variant;
            auto point = [&](float t) {
                return Vec3{.79f * t * (.59f + t * .41f), .034f * std::sin(6 * t),
                            t * (1.46f - (1.67f - .47f * lift) * t)};
            };
            std::vector<Vec3> pts;
            std::vector<float> widths;
            for (int i = 0; i <= 20; ++i) {
                pts.push_back(point(i * .05f));
                widths.push_back(.0041f - .00016f * i);
            }
            stalk.add_strand(pts, widths);
            for (int i = 0; i < 84; ++i) {
                Rng r(key.child("pinna", i));
                float t = .16f + .84f * (i + r.uniform() * .55f) / 84;
                Vec3 x = normalize(point(t + .01f) - point(t));
                Vec3 y = normalize(cross(up, x)) * (i % 2 ? 1 : -1);
                Vec3 n = normalize(cross(x, y)) * (i % 2 ? 1 : -1);
                float extent = r.range(.065f, .094f) * (1 - .88f * std::pow(t, 4.f));
                Vec3 d = normalize(y + x * (.27f + .53f * t) + n * r.range(-.27f, .26f));
                blade(m, point(t), d * extent, x * (.0098f * (1 - .67f * t * t)), n, r.range(-.82f, .44f), false);
            }
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stalk));
        return prototype(std::move(p));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("floor"));
        return p;
    }

    void understory() {
        uint32_t oxalis = frond(0);
        for (int j = 1; j <= 3; ++j)
            frond(j);
        for (int i = 0; i < 96; ++i) {
            Seed key = seed.child("colony", i);
            Rng r(key);
            float theta = r.uniform() * kTwoPi;
            Vec3 base = radial(theta) * (1.48f * radius + r.range(.21f, i < 64 ? 4.05f : 5.95f));
            bool sword = i < 24 || (i >= 64 && i % 2);
            float size = r.range(.62f, 1.31f) * (.91f + .29f * env.moisture);
            if (r.chance(env.burn_severity * .85f)) continue;
            int count = sword ? r.range_int(12, 24) : r.range_int(28, 65);
            for (int j = 0; j < count; ++j) {
                Rng f(key.child("frond", j));
                Vec3 d = radial(theta + j * golden + f.range(-.16f, .16f));
                Vec3 p = ground(base + d * (sword ? .032f : f.range(0, .48f)));
                int variant = sword ? 1 + j % 3 : 0;
                float scale = size * f.range(.62f, 1.29f);
                InstanceState st;
                st.tint_scale = (sword ? Vec3{.86f, .89f, .67f} : Vec3{1.21f, 1.32f, .96f}) * f.range(.57f, 1.26f);
                st.moisture = .22f * env.moisture;
                out.instances[oxalis + variant].add(
                    orient(p - up * .008f, d + up * (variant * .17f), f.range(-.49f, .49f), scale), st);
            }
        }
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = .51f * height;
        h.preferred_camera_dist = height * 1.43f;
        h.slope_deg = 2;
        h.relief_amplitude = 0;
        h.accent_radius = 5.7f;
        // Let the instanced litter taper away over one continuous soil surface.
        h.accent_material = h.ground_material = mat_id(B::DampSoil);
        h.grass_density = .72f;
        understory();
        for (int i = 0; i < 28; ++i) {
            Seed stone = seed.child("cobble", i);
            Rng r(stone);
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * (radius + r.range(.47f, 3.62f)));
            float size = r.range(.058f, .33f);
            RockOptions opts;
            opts.material = mat_id(B::SierraGraniteMossy);
            opts.part = stones;
            opts.subdivisions = 2;
            auto rock = geom_ops::make_displaced_rock(stone, {size, size * .77f, size * .62f}, opts);
            for (auto& v : rock.positions)
                v += p - up * (size * .14f);
            out.meshes.push_back(std::move(rock));
        }
        auto sticks = strands("Windfall", timber, litter, Type::RoundBSpline);
        for (int i = 0; i < 163; ++i) {
            Rng r(seed.child("windfall", i));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * (radius + r.range(.18f, 3.8f)));
            Vec3 d = radial(r.uniform() * kTwoPi);
            Vec3 tip = ground(p + d * r.range(.13f, .78f));
            Vec3 mid = ground(lerp(p, tip, .46f) + r.unit_sphere() * .036f) + up * .021f;
            sticks.add_strand({p, mid, tip}, {r.range(.003f, .016f), .006f, .001f}, r.range(-1, .33f));
            Vec3 fork = ground(mid + d * .18f + cross(up, d) * r.range(-.23f, .23f));
            sticks.add_strand({mid, fork}, {.004f, .001f});
        }
        out.curves.push_back(std::move(sticks));
        Prototype cast;
        cast.name = "Drifting needle and bark litter";
        auto fallen = strands("Needle cast", russet, litter);
        auto strips = strands("Shredded bark", bark, litter);
        for (int i = 0; i < 148; ++i) {
            Rng r(seed.child("shed", i));
            Vec2 v = r.disk() * .171f;
            Vec3 p{v.x, v.y, r.range(0, .014f)}, d = radial(r.uniform() * kTwoPi);
            if (i < 4) {
                Vec3 y = cross(up, d);
                for (int j = 0; j < 5; ++j) {
                    Vec3 a = p + y * (j * .0015f);
                    strips.add_strand({a, a + d * .053f + up * .008f, a + d * r.range(.078f, .155f) + y * .013f},
                                      {.002f, .0027f, .0004f}, r.range(-1, .63f));
                }
            } else {
                fallen.add_strand({p, p + d * r.range(.013f, .033f)}, {.00138f, .0006f}, r.range(-1, .7f));
            }
        }
        cast.curves.push_back(std::move(fallen));
        cast.curves.push_back(std::move(strips));
        auto id = prototype(std::move(cast));
        Vec3 normal = normalize(cross(ground(forward), ground({0, 1, 0})));
        for (int i = 0; i < 1940; ++i) {
            Rng r(seed.child("drift", i));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * (radius + r.range(.24f, 3.54f)));
            Vec3 x = normalize(cross(normal, radial(kTwoPi * r.uniform())));
            float s = r.range(.73f, 1.26f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.37f, 1.08f));
            out.instances[id].add(Mat4::from_basis(x * s, cross(normal, x) * s, normal * s, p), st);
        }
    }

    void grow() {
        sprays();
        cone();
        bole();
        canopy();
        mesh_tree();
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
    out.asset_name = "coast_redwood";
    out.category = "vegetation.tree";
    Redwood(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coast_redwood", "vegetation.tree", "Coast redwood (Sequoia sempervirens)", generate)
