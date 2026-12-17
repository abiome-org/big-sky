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

Vec3 radial(float angle) { return {std::cos(angle), std::sin(angle), 0}; }

Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(frame.normal, x) * scale, frame.normal * scale, base);
}

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet set;
    set.name = name;
    set.type = type;
    set.material = material;
    set.part = part;
    return set;
}

// A short stalk, cylindrical spindle and thin overlapping scales. The scale
// margins curl away from the spindle and ripple across their free edge.
Prototype cone(Seed key, PartId part, MaterialId paper) {
    Prototype p;
    p.name = "Pendant seed cone";
    Mesh m = geom_ops::make_cylinder(.0035f, .002f, .089f, 9, 1, paper, part);
    m.double_sided = true;
    m.uvs.clear();
    m.tangents.clear();
    constexpr int count = 142;
    for (int i = 0; i < count; ++i) {
        Rng r(key.child("scale", i));
        float t = (i + .5f) / count;
        Vec3 x = radial(i * golden_angle + r.range(-.045f, .045f)), y = cross(up, x);
        float bulge = .28f + .72f * std::pow(4 * t * (1 - t), .32f);
        float width = bulge * r.range(.0062f, .0085f);
        float spread = bulge * r.range(.0115f, .015f);
        float curl = r.range(-.001f, .0022f);
        float tint = r.range(-.8f, .7f);
        Vec3 base = up * (.008f + .079f * t) + x * .0015f;
        for (int j = 0; j <= 3; ++j) {
            float v = j / 3.f;
            for (int k = 0; k <= 6; ++k) {
                float u = (k - 3) / 3.f;
                float ripple = j == 3 ? r.range(-.0011f, .0011f) : 0;
                Vec3 pos = base + up * (v * (.016f - .003f * u * u) + ripple)
                         + y * (u * width * (.21f + .79f * std::sqrt(v)))
                         + x * (v * (spread - .002f * u * u + curl * v * v) + ripple);
                uint32_t n = m.positions.size();
                m.positions.push_back(pos);
                SurfaceAttrs a;
                a.ao = .28f + .72f * v;
                a.color_jitter = tint - .42f + .74f * v;
                m.attrs.push_back(a);
                if (j && k) m.indices.insert(m.indices.end(), {n-8,n-7,n, n-8,n,n-1});
            }
        }
    }
    geom_ops::compute_normals(m);
    p.meshes.push_back(std::move(m));
    return p;
}

struct Spruce {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Scaly bark", "tree.trunk");
    PartId roots = out.register_part("Buttresses", "tree.root");
    PartId limbs = out.register_part("Boughs", "tree.branch");
    PartId dead = out.register_part("Suppressed branches", "tree.deadwood");
    PartId twig = out.register_part("Short shoots", "tree.twig");
    PartId foliage = out.register_part("Needles", "tree.foliage");
    PartId cones = out.register_part("Seed cones", "tree.cone");
    PartId duff = out.register_part("Needle cast", "ground.litter");
    PartId stones = out.register_part("Granite", "ground.rock");
    PartId grass = out.register_part("Mountain bunchgrass", "ground.grass");
    float height, radius, crown, spread, phase, bloom;
    Vec3 lean;
    int leader;
    uint32_t cone_id, drift_id = 0;
    MaterialId bark, inner, charred = 0, paper, mature, flush, dry;

    Spruce(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(14, 18) * (.61f + .6f * env.age)), 3, 45);
        radius = .5f * clampf(params.get_float("dbh", r.range(.42f, .58f) * (.35f + env.age)), .06f, 1.6f);
        float ratio = params.get_float("crown_ratio", r.range(.80f, .88f));
        crown = height * (1 - clampf(ratio, .28f, .95f));
        spread = std::min({height * .18f, radius * 14, 5.8f});
        bloom = saturate(params.get_float("glaucous", r.range(.71f, .96f)));
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * (height * (r.range(.006f, .022f) + .089f * env.wind_damage));
        tree.name = "Picea pungens";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto wood = lib.get(mat_id(B::PonderosaBarkOuter));
        wood.name = "Blue spruce scales";
        wood.reflectance = {{.059f, .064f, .071f, .056f, .062f, .082f, .102f, .137f, .165f, .183f, .206f, .242f}};
        wood.density_kg_m3 = 360;
        wood.roughness = .84f;
        wood.bump_scale = 161;
        wood.bump_strength = .69f;
        wood.coat_roughness = .61f;
        wood.weathering_tint = {.036f, .027f, .029f};
        bark = lib.register_material(wood);
        wood.name = "Blue spruce fissures";
        wood.reflectance = Spectrum12::from_rgb_and_nir({.052f, .027f, .021f}, .095f);
        inner = lib.register_material(wood);
        if (env.burn_severity > 0) {
            wood.name = "Charred spruce";
            wood.reflectance = Spectrum12::from_rgb_and_nir({.015f, .012f, .010f}, .026f);
            charred = lib.register_material(wood);
        }
        auto scale = lib.get(mat_id(B::PineCone));
        scale.name = "Spruce cone bracts";
        scale.reflectance = Spectrum12::from_rgb_and_nir({.35f, .161f, .067f}, .37f);
        scale.bump_scale = 340;
        scale.bump_strength = .13f;
        paper = lib.register_material(scale);
        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .46f;
        leaf.coat_weight = .43f;
        leaf.coat_roughness = .38f;
        leaf.weathering_tint = {.044f, .072f, .056f};
        // PIPU leaf optics from the species index. Surface wax scatters
        // short wavelengths most strongly on the current year's growth.
        Spectrum12 base{{.0546f, .05462f, .05442f, .10605f, .13152f, .08038f, .05897f, .04252f,
                         .27971f, .44919f, .44919f, .43257f}};
        Spectrum12 wax{{.161f, .215f, .254f, .095f, .031f, .027f, .033f, .039f, .023f, .016f, .012f, .01f}};
        leaf.transmittance = {{.00004f, .00011f, .00192f, .06005f, .09034f, .03937f, .01849f, .00159f,
                               .26981f, .42168f, .42076f, .42162f}};
        auto needles = [&](const char* name, float green, float coat) {
            leaf.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                leaf.reflectance.v[i] = base.v[i] * (i < 8 ? green : 1) + coat * bloom * wax.v[i];
            return lib.register_material(leaf);
        };
        mature = needles("Blue spruce older foliage", .67f, .38f);
        float summer = smoothstep(.19f, .38f, env.season) * (1 - smoothstep(.59f, .87f, env.season));
        flush = needles("Blue spruce glaucous tips", .98f, .72f + .44f * summer);
        auto cast = lib.get(mat_id(B::PonderosaNeedleDry));
        cast.name = "Spruce cinnamon needles";
        cast.reflectance = {{.047f, .062f, .074f, .089f, .128f, .192f, .269f, .328f, .372f, .430f, .478f, .510f}};
        dry = lib.register_material(cast);
    }

    // Single needles spiral around individual pegs. The flat curve carries
    // the projected width of a quadrangular blade right up to its sharp point.
    void brush(Prototype& p, Seed key, Vec3 base, Vec3 axis, float len, float old) const {
        Basis frame = Basis::from_normal(axis);
        Rng r(key);
        float angle = r.uniform() * kTwoPi;
        int count = int(len * r.range(910, 1260));
        float fade = .12f + .21f * (1 - env.moisture) + .2f * smoothstep(.6f, .78f, env.season);
        float boundary = r.range(.41f, .64f);
        Vec3 end = base + axis * len;
        // Cubic B-splines evaluate one sixth of the first span in from
        // the end control point. Short end spans seat the wood in the bud.
        float foot_radius = .0022f * (1 + old);
        p.curves[0].add_strand({base - axis * .002f, base, base + axis * (.54f * len), end, end + axis * .001f},
                              {foot_radius, foot_radius, .0021f, .0013f, .0012f}, r.range(-.7f, .5f));
        p.curves[4].add_strand({end - axis * .002f, end + axis * .002f, end + axis * .006f},
                              {.0012f, .0022f, .00019f});
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            float shaded = old * (1 - smoothstep(.07f, .58f, t));
            if (b.chance(.64f * shaded)) continue;
            Vec3 lateral = frame.to_world(radial(angle + i * golden_angle + b.range(-.16f, .16f)));
            float inclination = 1.27f - .39f * t - .41f * smoothstep(.85f, 1, t) + b.range(-.24f, .25f);
            Vec3 dir = axis * std::cos(inclination) + lateral * std::sin(inclination);
            Vec3 foot = base + axis * (t * len) + lateral * .0012f;
            float length = b.range(.018f, .029f) * (1 - .32f * smoothstep(.88f, 1, t));
            float radius = b.range(.00061f, .00091f);
            bool dry_tip = b.chance(shaded * fade);
            int set = dry_tip ? 3 : (t > boundary + .24f * old + b.range(-.07f, .07f) ? 2 : 1);
            Vec3 bend = axis * (dry_tip ? -.24f : b.range(-.12f, .13f));
            p.curves[set].add_strand({foot, foot + dir * (.74f * length), foot + (dir + bend * .28f) * length},
                                     {radius, radius * .85f, .000065f}, b.range(-.73f, .75f));
        }
    }

    Prototype shoot(Seed key, int variant) const {
        Prototype p;
        p.name = "Spruce spray " + std::to_string(variant);
        p.curves.push_back(strands("Shoots", bark, twig, Type::RoundBSpline));
        p.curves.push_back(strands("Older needles", mature, foliage));
        p.curves.push_back(strands("New needles", flush, foliage));
        p.curves.push_back(strands("Senescent needles", dry, foliage));
        p.curves.push_back(strands("Bud scales", paper, twig, Type::RoundBSpline));
        Rng r(key);
        float len = r.range(.214f, .301f);
        brush(p, key.child("extension"), {}, up, len, 1);
        int count = variant == 0 ? 3 : 5 + variant % 4;
        for (int i = 0; i < count; ++i) {
            Seed bud = key.child("bud", i);
            Rng b(bud);
            float t = .1f + .7f * (i + b.uniform()) / count;
            float side = i % 2 ? 1 : -1;
            Vec3 axis = normalize(Vec3{side * b.range(.67f, 1.22f), b.range(-.49f, .74f), .46f + .71f*t});
            float reach = len * b.range(.46f, .81f) * (1 - .53f * t);
            Vec3 start = up * (len * t);
            brush(p, bud, start, axis, reach, .67f * (1 - t));
            if (variant && i < count / 2 && b.chance(.76f))
                brush(p, bud.child("fork"), start + axis * (reach * .42f),
                      normalize(axis + up * .32f + Vec3{0,b.range(-1.2f, 1.2f), 0}), reach * .57f, .22f);
        }
        return p;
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
        float top = height - .26f;
        Vec3 bend = cross(up, normalize(lean));
        for (float z = -.42f; ; ) {
            float t = std::max(z, 0.f) / top;
            Vec3 center = up * z + lean * (t * (.6f + .4f * t))
                        + bend * ((.115f * std::sin(t * 8) + .039f * std::sin(t * 21 + phase)) * t);
            float taper = (1 - t) / (1 - 1.37f / top);
            float r = radius * std::pow(std::max(0.f, taper), .87f);
            r *= 1 + .22f * std::exp(-3.7f * std::max(0.f, z));
            float age = env.age * (1 - t);
            float flare = .42f * (1 - smoothstep(-.15f, 1.14f, z)) + .13f * (1 - smoothstep(0, .26f, z));
            leader = tree.add_node({center, std::max(.004f, r), int(tree.nodes.size()) - 1,
                                    bark, stem, 0, age, flare});
            if (z == top) break;
            float step = z < 2.2f ? .008f : (z < 5 ? .026f : .091f);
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
            float reach = radius * r.range(3.48f, 5.32f);
            float thick = radius * r.range(.31f, .53f);
            int node = at_height(.39f);
            float sweep = r.range(-.21f, .21f);
            for (int j = 1; j <= 7; ++j) {
                float t = j / 7.f;
                Vec3 pos = dir * (reach * t) + side * (reach * t * (sweep * t + r.range(-.055f, .055f)));
                pos.z = .27f * std::exp(-3.02f * t) - .23f * t * t * t + r.range(-.046f, .042f);
                node = tree.add_node({pos, thick * (1 - .9f * t), node, bark, roots, 1, env.age});
                if (j == 4) {
                    int fork = node;
                    Vec3 lateral = normalize(dir + side * (i % 2 ? 1.25f : -1.25f));
                    for (int k = 1; k <= 3; ++k) {
                        pos += lateral * (reach * .16f) + up * r.range(-.1f, -.031f);
                        fork = tree.add_node({pos, thick * (.47f - .13f * k), fork, inner, roots, 2, env.age});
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
        node = tree.add_node({p, width, node, inner, dead, 1, 1});
        int steps = 2 + int(reach * 3);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            dir = normalize(dir + r.unit_sphere() * .24f - up * .034f);
            p += dir * (reach / steps);
            float size = width * (1 - .58f * t);
            MaterialId mat = j == steps || r.chance(env.weathering) ? mat_id(B::WeatheredTimber) : inner;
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
        int count = int(crown * (2.75f + 1.25f * env.age));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("snag", i);
            Rng r(key);
            float t = (i + r.uniform()) / count;
            int base = at_height(crown * (.24f + .84f * t));
            float len = .036f + std::pow(t, 2.83f) * r.range(.21f, 1.35f);
            snag(key, base, phase + i * golden_angle + r.range(-.37f, .37f), len, radius * r.range(.061f, .138f));
        }
    }

    void snow_pad() {
        auto snow = out.custom_materials.get(mat_id(B::DefaultNeutral));
        snow.name = "Settled powder";
        snow.reflectance = Spectrum12::from_rgb_and_nir({.86f, .91f, .95f}, .79f);
        snow.roughness = .93f;
        snow.moisture_darkening = .05f;
        snow.weathering_tint = {.68f, .71f, .77f};
        RockOptions o;
        o.material = out.custom_materials.register_material(snow);
        o.part = out.register_part("Intercepted snow", "tree.snow");
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.ridge_strength = .16f;
        o.flatten_bottom = .51f;
        Prototype p;
        p.name = "Snow pillow";
        p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("snow"), {.148f, .078f, .062f}, o));
        drift_id = prototype(std::move(p));
    }

    void spray(Seed key, Vec3 pos, Vec3 direction, float vigor, float light, bool apical = false) {
        Rng r(key);
        float level = saturate((pos.z - crown) / (height - crown));
        float burn = smoothstep(.03f, .54f, env.burn_severity * r.range(.83f, 1.19f) - .71f * level);
        if (r.chance(burn * (.43f + .51f * env.burn_severity))) return;
        Vec3 axis = normalize(direction);
        Vec3 x = std::abs(axis.z) > .999f ? Basis::from_normal(axis).tangent : normalize(cross(up, axis));
        Vec3 y = cross(axis, x);
        float roll = r.range(-.68f, .68f);
        Vec3 across = x * std::cos(roll) + y * std::sin(roll);
        float size = vigor * r.range(.87f, 1.17f);
        float sun = r.range(.79f, 1.13f) * (.64f + .39f * light + .13f * level);
        InstanceState state;
        state.instance_id = uint32_t(key.value);
        state.tint_scale = Vec3{sun, sun * r.range(.96f, 1.06f), sun * (.7f + .38f * light)};
        state.nir_scale = .87f + .13f * light;
        state.moisture = .21f * env.moisture * (1 - light);
        if (r.chance(burn)) {
            state.material_override = dry;
            state.scorch = .19f * burn;
        }
        auto& group = out.instances[apical ? 0 : r.range_int(0, shoot_types-1)];
        group.add(Mat4::from_basis(across * size, cross(axis, across) * size, axis * size, pos), state);
        // Gravity keeps the caps on the upper side even when a shoot rolls.
        float load = env.snow_load * (.61f + .43f * light);
        if (r.chance(load) && std::abs(axis.z) < .89f) {
            Vec3 center = pos + (axis * .135f + up * (.018f + .022f * load)) * size;
            float depth = size * std::max(.01f, load) * r.range(.61f, 1.24f);
            out.instances[drift_id].add(Mat4::from_basis(axis * size, x * size, y * depth, center));
        }
    }

    // Flattened fans of secondaries hang from either side of the main rib.
    // Their outermost shoots turn back towards the light.
    void lateral(Seed key, int parent, Vec3 axis, float reach, float vigor, float light) {
        Rng r(key);
        Vec3 pos = tree.nodes[parent].pos;
        Vec3 across = normalize(cross(up, axis));
        float dip = r.range(-.49f, .19f) - .41f * env.snow_load;
        float width = std::min(.66f * tree.nodes[parent].radius, .004f + .011f * reach);
        int steps = std::clamp(int(1 + reach * 6), 1, 9);
        int node = parent;
        for (int i = 1; i <= steps; ++i) {
            Seed bud = key.child("growth", i);
            Rng b(bud);
            float t = float(i) / steps;
            Vec3 dir = normalize(axis + up * (dip + .45f * t * t) + b.unit_sphere() * .19f);
            pos += dir * (reach / steps);
            node = tree.add_node({pos, lerpf(width, .0028f,t), node, bark, limbs, 2, 1 - t});
            if (i == steps) {
                spray(bud, pos, dir + up * .17f, vigor, light);
                if (pos.z > height * .59f && light > .62f && b.chance(.19f * env.age)) {
                    Vec3 hang = -up + axis * .18f + b.unit_sphere() * .19f;
                    out.instances[cone_id].add(orient(pos, hang, b.uniform() * kTwoPi, b.range(.77f, 1.12f)));
                }
            }
            if (t < .34f && b.chance(.63f)) continue;
            int count = b.chance(.44f) ? 2 : 1;
            for (int j = 0; j < count; ++j) {
                float side = (i+j) % 2 ? 1 : -1;
                Vec3 d = dir * b.range(.32f, 1.35f) + across * side + up * b.range(-.62f, .58f);
                spray(bud.child("bud", j), pos, d, vigor * b.range(.72f, 1.03f), light * (.72f + .28f*t));
            }
        }
    }

    void bough(Seed key, float z, float angle, float level, float reach) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        Vec3 pos = tree.nodes[base].pos;
        Vec3 axis = radial(angle), across = cross(up, axis);
        float width = std::min(tree.nodes[base].radius * .51f, .006f + .013f * reach);
        float windward = .51f + .32f * std::cos(angle - phase);
        if (r.chance(.027f + env.wind_damage * windward)) {
            snag(key.child("break"), base, angle, reach * r.range(.14f, .54f), width);
            return;
        }
        float sweep = r.range(-.23f, .23f);
        float dip = .54f * (1 - level) - .38f * level * level + r.range(-.16f, .16f);
        dip += .38f * env.snow_load + .17f * (1 - smoothstep(.02f, .22f, level));
        dip = std::min(dip, .86f * pos.z / reach);
        float curl = r.range(.72f, 1.26f) - .39f * env.snow_load;
        float vigor = r.range(.86f, 1.14f) * (.91f + .19f * env.moisture);
        vigor *= 1 - .49f * smoothstep(.81f, 1, level);
        int steps = std::clamp(int(2 + reach * 5.8f), 3, 23);
        int node = base;
        for (int i = 1; i <= steps; ++i) {
            Seed joint = key.child("growth", i);
            Rng b(joint);
            float t = float(i) / steps;
            float lift = curl * smoothstep(.58f, 1,t) - dip + .26f * (1 - smoothstep(.05f, .3f,t));
            Vec3 dir = normalize(axis + across * (sweep * t + b.range(-.18f, .18f))
                               + up * (lift + b.range(-.16f, .16f)));
            pos += dir * (reach / steps);
            float rad = lerpf(.0034f, width, std::pow(1 - t, .79f));
            node = tree.add_node({pos, rad, node, bark, limbs, 1, 1 - t});
            if (i == steps) spray(joint, pos, dir, vigor, 1);
            if (t < .16f || (t < .41f && b.chance(.32f))) continue;
            if (t > .53f && b.chance(.83f))
                spray(joint.child("dorsal"), pos, dir + up * .71f + b.unit_sphere() * .65f, vigor, t);
            int forks = b.chance(.63f) ? 2 : 1;
            for (int j = 0; j < forks; ++j) {
                Seed side = joint.child("side", j);
                Rng s(side);
                float sign = (i + j) % 2 ? 1 : -1;
                Vec3 d = normalize(across * sign + axis * s.range(.43f, 1.54f)
                                 + up * (.34f * lift + s.range(-.19f, .35f)));
                float len = std::min(1.4f, reach * s.range(.32f, .62f)) * (1.12f - .96f * t);
                lateral(side, node, d, len, vigor, .38f + .62f * t);
            }
        }
    }

    void canopy() {
        float span = height - crown;
        int tiers = std::clamp(int(span * 2.3f), 5, 56);
        for (int i = 0; i < tiers; ++i) {
            Seed key = seed.child("whorl", i);
            Rng r(key);
            float t = (i + r.range(-.23f, .23f)) / tiers;
            float z = crown + (span - .31f) * t;
            float start = phase + i * golden_angle + r.range(-.48f, .48f);
            int count = r.range_int(4, 7);
            float skirt = 1 - smoothstep(.06f, .49f, t);
            float extent = spread * std::pow(1 - t, .84f) * r.range(.84f, 1.14f) * (1 + .29f * skirt);
            if (i < 3) count += 2;
            for (int j = 0; j < count; ++j) {
                Seed limb = key.child("limb", j);
                Rng b(limb);
                float angle = start + j * kTwoPi / count + b.range(-.28f, .28f);
                float exposure = 1 + .096f * std::cos(angle-phase) + .08f * std::sin(angle*3+t*7);
                float reach = extent * b.range(.74f, 1.16f) * exposure;
                bough(limb, z + b.range(-.085f, .085f), angle, t, reach);
            }
        }
        spray(seed.child("leader"), tree.nodes[leader].pos, up, 1, 1, true);
        for (int j = 0; j < 5; ++j)
            spray(seed.child("spire",j), tree.nodes[leader-2].pos, up + radial(j * golden_angle), .54f, 1);
    }

    // Cut triangles along the plate boundary. Assigning an entire face to
    // either side would leave saw-toothed material changes in close views.
    void fissures(Mesh& m, PartId part) const {
        std::vector<float> relief;
        relief.reserve(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            float upper = height * (.73f + .13f * gradient_noise(p * 3)) - p.z;
            float groove = m.attrs[i].ao - .43f + .45f * smoothstep(2.2f, 4.1f, p.z);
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
                face(a, b, c, dark(a) ? inner : bark);
            } else {
                // Rotate the isolated vertex into a, retaining winding.
                if (dark(a) == dark(b)) { std::swap(a, c); std::swap(b, c); }
                else if (dark(a) == dark(c)) { std::swap(a, b); std::swap(b, c); }
                auto ab = split(a, b), ac = split(a, c);
                face(a, ab, ac, dark(a) ? inner : bark);
                face(ab, b, c, dark(b) ? inner : bark);
                face(ab, c, ac, dark(b) ? inner : bark);
            }
        }
        geom_ops::compute_normals(m);
        m.default_part = part;
        m.face_parts.clear();
    }

    // Older scales separate at their downhill margins. Anchor each flake
    // to a raised plate and lift only its ragged lower edge off the bole.
    void shed_scales(const Mesh& bole) {
        Mesh m;
        m.name = "Exfoliating bark";
        m.default_material = bark;
        m.default_part = stem;
        m.double_sided = true;
        float size = std::min(1.f, radius * 6);
        for (size_t i = 0; i < bole.positions.size(); ++i) {
            Vec3 foot = bole.positions[i];
            if (foot.z < .07f + env.burn_severity * height * .57f || foot.z > 3.6f || bole.attrs[i].ao < .66f) continue;
            Rng r(seed.child("flake", i));
            if (!r.chance(.013f + .048f * env.weathering * env.age)) continue;
            Vec3 n = bole.normals[i];
            if (std::abs(n.z) > .38f) continue;
            Vec3 side = normalize(cross(up, n));
            Vec3 down = cross(side, n) + side * r.range(-.36f, .36f);
            float w = size * r.range(.005f, .017f);
            float h = w * r.range(1.7f, 3.4f);
            float lift = w * r.range(.19f, .57f);
            SurfaceAttrs a = bole.attrs[i];
            a.color_jitter = r.range(-.93f, .78f);
            for (int j = 0; j < 3; ++j) {
                float t = j * .5f;
                for (int k = 0; k < 5; ++k) {
                    float u = (k - 2) * .5f;
                    float length = h * (t * (1 - .27f * u * u) + r.range(-.07f, .07f));
                    float depth = lift * (t * t - .42f * u * u) - .003f * (1 - t);
                    uint32_t v = m.positions.size();
                    m.positions.push_back(foot + side * (u * w * r.range(.81f, 1.12f))
                                          + down * length + n * depth);
                    m.attrs.push_back(a);
                    if (j && k) m.indices.insert(m.indices.end(), {v-6,v-1,v, v-6,v,v-5});
                }
            }
        }
        if (!m.empty()) {
            geom_ops::compute_normals(m);
            store_wood(std::move(m));
        }
    }

    void plate_bark(Mesh& m, PartId part) const {
        Vec3 offset = Rng(seed.child("plates")).unit_sphere() * 12;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            int k = std::max(1, at_height(p.z));
            auto& a = tree.nodes[k - 1];
            auto& b = tree.nodes[k];
            float t = saturate((p.z - a.pos.z) / (b.pos.z - a.pos.z));
            if (part == stem) {
                Vec3 d = p - lerp(a.pos, b.pos, t);
                d.z = 0;
                float angle = std::atan2(d.y, d.x) - phase;
                float flare = lerpf(a.flare, b.flare, t);
                float lobe = .5f + .5f * std::cos(6 * angle + .47f * std::sin(3 * angle));
                p += d * (flare * (.15f + 1.18f * lobe * lobe));
            }

            // Broad, vertically stretched plates break up into smaller scales
            // on the younger, thinner bark. Warp in 3D to avoid an axial seam.
            float old = (1 - smoothstep(.12f, .82f, p.z / height)) * (.56f + .63f * env.age);
            Vec3 q = offset + p * Vec3{15.f, 15.f, 6.2f} * (1.7f - .7f * old);
            float grain = fbm(q * 2.4f, 3);
            Vec2 cell = worley_noise(q + Vec3(.36f * grain));
            float plate = smoothstep(.024f, .26f, cell.y - cell.x);
            float grain_cut = gradient_noise(q * Vec3{4, 4, 1.45f});
            float groove = smoothstep(.17f, .46f, grain_cut);
            float exposed = plate * (1 - .62f * groove);
            float depth = std::min(radius * .059f, b.radius * .077f) * (.26f + .74f * old);
            if (part == roots) depth *= .61f;
            p += m.normals[i] * (depth * (plate * (.95f + .34f * gradient_noise(q)) - .69f + .45f * grain - .43f * groove));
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
        fissures(m, part);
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
        opts.radial_segments_base = 239;
        opts.subdivisions_per_segment = 1;
        opts.bark_ridge_freq = 24;
        opts.bark_ridge_depth = .027f;
        opts.bark_vertical_scale = .73f;
        Mesh bole = geom_ops::mesh_tube_graph(trunk, opts, seed.child("bole"));
        bole.name = "Buttressed bole";
        plate_bark(bole, stem);
        shed_scales(bole);
        store_wood(std::move(bole));

        TubeGraph branches, buttresses;
        std::vector<int> indices(tree.nodes.size());
        for (int i = leader + 1; i < int(tree.nodes.size()); ++i) {
            auto n = tree.nodes[i];
            auto& graph = n.part == roots ? buttresses : branches;
            if (n.parent <= leader) {
                auto base = n;
                base.pos = tree.nodes[n.parent].pos;
                base.parent = -1;
                n.parent = graph.add_node(base);
            } else {
                n.parent = indices[n.parent];
            }
            indices[i] = graph.add_node(n);
        }
        opts.radial_segments_base = 84;
        opts.subdivisions_per_segment = 14;
        opts.bark_ridge_freq = 11;
        opts.bark_ridge_depth = .063f;
        Mesh roots_mesh = geom_ops::mesh_tube_graph(buttresses, opts, seed.child("roots"));
        roots_mesh.name = "Exposed lateral roots";
        plate_bark(roots_mesh, roots);
        store_wood(std::move(roots_mesh));

        opts.radial_segments_base = 11;
        opts.subdivisions_per_segment = 1;
        opts.radial_segments_min = 4;
        opts.bark_ridge_freq = 7;
        opts.bark_ridge_depth = .112f;
        Mesh limbs_mesh = geom_ops::mesh_tube_graph(branches, opts, seed.child("limbs"));
        limbs_mesh.name = "Snags and live branches";
        for (size_t i = 0; i < limbs_mesh.positions.size(); ++i) {
            auto& s = limbs_mesh.attrs[i];
            Vec3 pos = limbs_mesh.positions[i];
            s.height_above_ground = pos.z;
            s.sky_exposure = saturate(.43f + limbs_mesh.normals[i].z * .53f);
            s.color_jitter = gradient_noise(pos * 4) - .42f * smoothstep(crown, height, pos.z);
            s.moisture = env.moisture * (1 - smoothstep(0, .52f, pos.z));
        }
        store_wood(std::move(limbs_mesh));
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .50f * height;
        h.preferred_camera_dist = height * 1.54f;
        h.slope_deg = 3.4f;
        // The landscape has an independent relief seed. Use the shared
        // slope plane under millimetre-scale litter so both sides agree.
        h.relief_amplitude = 0;
        h.accent_radius = spread * 1.09f;
        h.accent_material = mat_id(B::PineDuffLitter);
        h.grass_density = 1.68f;
        auto ground = [&](Vec3 p) {
            p.z = geom_ops::sample_terrain_height(p.x, p.y, h, out.cutouts, seed.child("ground"));
            return p;
        };
        for (int i = 0; i < 9; ++i) {
            Seed stone = seed.child("granite", i);
            Rng r(stone);
            float size = r.range(.09f, .32f);
            Vec3 pos = ground(radial(r.uniform() * kTwoPi) * r.range(1.54f * radius, spread));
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
        auto litter = strands("Windfall", bark, duff, Type::RoundBSpline);
        for (int i = 0; i < 67; ++i) {
            Rng r(seed.child("windfall", i));
            Vec3 foot = ground(radial(r.uniform() * kTwoPi) * r.range(1.47f * radius, spread));
            Vec3 dir = radial(r.uniform() * kTwoPi);
            Vec3 end = ground(foot + dir * r.range(.13f, .61f));
            Vec3 mid = ground(lerp(foot, end, .48f) + r.unit_sphere() * .032f) + up * .017f;
            float w = r.range(.0025f, .0095f);
            litter.add_strand({foot, mid, end}, {w, w * .69f, .002f}, r.range(-.91f, .26f));
            if (r.chance(.44f)) {
                Vec3 fork = ground(mid + dir * .095f + cross(up, dir) * r.range(-.15f, .15f));
                litter.add_strand({mid, fork}, {w * .47f, .0015f});
            }
        }
        for (int i = 0; i < 69; ++i) {
            Rng r(seed.child("spent cone", i));
            float scale = r.range(.73f, 1.19f);
            float distance = lerpf(1.82f * radius, spread, std::pow(r.uniform(), 1.53f));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * distance);
            Vec3 axis = normalize(ground(radial(r.uniform() * kTwoPi))) - up * .018f;
            InstanceState state;
            state.tint_scale = Vec3(r.range(.53f, 1.14f));
            out.instances[cone_id].add(orient(p + up * (.014f * scale), axis, r.uniform() * kTwoPi, scale), state);
        }
        out.curves.push_back(std::move(litter));
        Prototype cast;
        cast.name = "Windblown duff";
        auto fallen = strands("Shed needles", dry, duff);
        for (int i = 0; i < 243; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .099f;
            Vec3 p{xy.x, xy.y, r.range(-.002f, .004f)};
            Vec3 dir = radial(r.uniform() * kTwoPi) * r.range(.009f, .014f);
            Vec3 bow = up * r.range(.001f, .004f) + cross(up, dir) * r.range(-.21f, .21f);
            fallen.add_strand({p - dir, p + bow, p + dir}, {.00076f, .00064f, .00021f}, r.range(-.98f, .48f));
        }
        cast.curves.push_back(std::move(fallen));
        uint32_t id = prototype(std::move(cast));
        Vec3 normal = normalize(cross(ground({1, 0, 0}), ground({0, 1, 0})));
        for (int i = 0; i < 3040; ++i) {
            Rng r(seed.child("drift", i));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * (radius + spread * 1.17f * std::pow(r.uniform(), 1.75f)));
            InstanceState st;
            st.tint_scale = Vec3(r.range(.42f, 1.17f));
            out.instances[id].add(orient(p, normal, r.uniform() * kTwoPi, r.range(.71f, 1.14f)), st);
        }
    }

    void bunchgrass() {
        Prototype p;
        p.name = "Mountain bunchgrass";
        p.curves.push_back(strands("Blades", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Straw", mat_id(B::DryGrass), grass));
        for (int i = 0; i < 153; ++i) {
            Rng r(seed.child("blade", i));
            Vec3 dir = radial(i * golden_angle);
            float arch = r.uniform();
            Vec3 foot = dir * (.047f * arch) - up * .016f;
            float h = r.range(.15f, .29f);
            Vec3 bow = (dir * arch + Vec3{.14f, .07f, 0}) * (.77f * h);
            auto& blade = p.curves[r.chance(.34f + .4f * arch - .35f * env.moisture)];
            blade.add_strand({foot, foot + up * (.59f * h) + bow * .19f,
                              foot + up * ((.87f - .21f * arch) * h) + bow * .58f,
                              foot + up * ((1 - .64f * arch) * h) + bow},
                             {.0017f, .0015f, .0011f, .00012f}, r.range(-.85f, .69f));
        }
        auto id = prototype(std::move(p));
        for (int i = 0; i < 1090; ++i) {
            Rng r(seed.child("tuft", i));
            float distance = r.range(.68f, 2.47f);
            Vec3 pos = radial(r.uniform() * kTwoPi) * (spread * distance);
            float patch = gradient_noise(pos * .93f);
            float fade = smoothstep(1.34f, 2.49f, distance);
            if (patch < -.21f || r.chance(.69f * fade)) continue;
            pos.z = geom_ops::sample_terrain_height(pos.x,pos.y,out.terrain_hint,out.cutouts,seed.child("ground"));
            InstanceState s;
            s.tint_scale = Vec3(r.range(.35f, .86f));
            float scale = r.range(.35f, 1.15f) * (.86f + .67f * patch) * (1 - .62f * fade);
            out.instances[id].add(orient(pos, up, r.uniform() * kTwoPi, scale), s);
        }
    }

    void grow() {
        for (int i = 0; i < shoot_types; ++i)
            prototype(shoot(seed.child("spray", i), i));
        cone_id = prototype(cone(seed.child("cone"), cones, paper));
        if (env.snow_load > 0) snow_pad();
        grow_stem();
        root_fan();
        deadwood();
        canopy();
        wood();
        floor();
        bunchgrass();
        for (auto& group : out.instances) {
            group.transforms.shrink_to_fit();
            group.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "blue_spruce";
    out.category = "vegetation.tree";
    Spruce(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("blue_spruce", "vegetation.tree", "Colorado blue spruce (Picea pungens)", generate)
