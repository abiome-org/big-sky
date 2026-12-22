#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1}, forward{1, 0, 0}, sideways{0, 1, 0};
constexpr float golden = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Local X runs along the shoot and local Z is its upper face, so a spray
// keeps facing the sky whichever way its bough points.
Mat4 planar(Vec3 p, Vec3 axis, float roll, float size) {
    Vec3 x = normalize(axis);
    Vec3 level = std::abs(x.z) > .999f ? Basis::from_normal(x).tangent : normalize(cross(up, x));
    Vec3 y = level * std::cos(roll) + cross(x, level) * std::sin(roll);
    return Mat4::from_basis(x * size, y * size, cross(x, y) * size, p);
}

// Local Z follows the axis. Used for cones, tufts and litter.
Mat4 upright(Vec3 p, Vec3 axis, float roll, float size) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * size, cross(f.normal, x) * size, f.normal * size, p);
}

constexpr int fronds = 9;

// Seed scales wind around the spindle in the golden angle. Local Z runs from
// the stalk to the apex; gape is how far a mature scale leans away from it.
struct ConeShape {
    float length, width, scale_width, gape, cup;
    int scales;
    float blunt; // Lower exponents keep the girth nearly constant to the ends
    float umbo;  // Thickness of the exposed boss at the end of a scale
};

struct ScaleTip {
    Vec3 pos, dir, out;
};

Mesh cone_scales(Seed key, const ConeShape& c, MaterialId material, PartId part, std::vector<ScaleTip>* tips = nullptr) {
    Mesh m = geom_ops::make_cylinder(.13f * c.width, .06f * c.width, .92f * c.length, 8, 1, material, part);
    m.double_sided = true;
    float reach = .52f * c.width / std::sin(c.gape);
    for (int i = 0; i < c.scales; ++i) {
        Rng r(key.child("scale", i));
        float t = (i + .5f) / c.scales;
        Vec3 x = radial(i * golden + r.range(-.05f, .05f)), y = cross(up, x);
        float bulge = std::max(.16f, std::pow(saturate(4 * t * (1 - t)), c.blunt) * (1.1f - .24f * t));
        float gape = c.gape * r.range(.88f, 1.12f) * (1.12f - .5f * t);
        float len = reach * bulge * r.range(.93f, 1.05f);
        float half = .5f * c.scale_width * (.45f + .55f * bulge) * r.range(.92f, 1.08f);
        float tint = r.range(-.6f, .5f);
        Vec3 d = x * std::sin(gape) + up * std::cos(gape), n = cross(d, y);
        Vec3 foot = up * (c.length * (.02f + .88f * t)) + x * (.05f * c.width);
        for (int j = 0; j <= 4; ++j) {
            float v = j / 4.f;
            for (int k = 0; k <= 4; ++k) {
                float u = (k - 2) * .5f;
                float ragged = j == 4 ? r.range(-.02f, .02f) : 0;
                float boss = c.umbo * smoothstep(.5f, .8f, v) * (1 - .8f * u * u);
                Vec3 p = foot + d * (len * (v * (1 - .17f * u * u * v) + ragged))
                       + y * (half * u * (.25f + .75f * std::sqrt(v)))
                       - n * (c.cup * len * (v * v - .35f * u * u * v) + boss);
                uint32_t q = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.ao = .22f + .78f * v;
                a.color_jitter = clampf(tint - .35f + .6f * v, -1, 1);
                m.attrs.push_back(a);
                if (j && k) m.indices.insert(m.indices.end(), {q - 6, q - 5, q, q - 6, q, q - 1});
            }
        }
        if (tips) tips->push_back({foot + d * (.92f * len) - n * (c.cup * len + c.umbo), d, -n});
    }
    m.uvs.clear();
    m.tangents.clear();
    geom_ops::compute_normals(m);
    return m;
}

struct Pinyon {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId stem = out.register_part("Gnarled stems", "tree.trunk");
    PartId roots = out.register_part("Exposed roots", "tree.root");
    PartId limbs = out.register_part("Crooked limbs", "tree.branch");
    PartId dead = out.register_part("Silvered deadwood", "tree.deadwood");
    PartId twig = out.register_part("Shoots", "tree.twig");
    PartId foliage = out.register_part("Two-needle fascicles", "tree.foliage");
    PartId cones = out.register_part("Open seed cones", "tree.cone");
    PartId litter = out.register_part("Needle cast and windfall", "ground.litter");
    PartId stones = out.register_part("Sandstone", "ground.rock");
    PartId gravel = out.register_part("Gravel lag", "ground.gravel");
    PartId grass = out.register_part("Blue grama", "ground.understory");
    PartId brush = out.register_part("Big sagebrush", "vegetation.shrub");
    MaterialId bark, limb_bark, deadwood, shoot_wood, mature, flush, straw, scales, sandstone, sage;
    float height, radius, crown, spread, phase, density, fruit, gnarl;
    int stems;
    uint32_t cone_id = 0, snow_id = 0;

    static constexpr float wood_density = 500, pipe_exponent = 2.25f, tip_radius = .0055f;
    // Limbs thicker than this carry modelled bark.
    static constexpr float coarse = .034f;

    Pinyon(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(6.6f, 8.2f) * (.62f + .56f * env.age)), 2, 14);
        float girth_ratio = r.range(.050f, .058f) * (.72f + .42f * env.age);
        radius = .5f * clampf(params.get_float("dbh", height * girth_ratio), .06f, .9f);
        crown = height * clampf(params.get_float("crown_base", r.range(.17f, .23f)), .05f, .6f);
        spread = params.get_float("crown_radius", height * r.range(.44f, .50f));
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        fruit = clampf(params.get_float("cone_crop", 1), 0, 3);
        gnarl = clampf(params.get_float("gnarl", .55f + .6f * env.age), 0, 1.6f);
        stems = std::clamp(int(params.get_float("stems", float(r.range_int(2, 4)))), 1, 6);
        phase = r.uniform() * kTwoPi;
        tree.name = "Pinus edulis";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Pinyon bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.122f, .092f, .070f}, .238f);
        m.weathering_tint = {.078f, .066f, .054f};
        m.roughness = .94f;
        m.coat_roughness = .7f;
        m.bump_scale = 80;
        m.bump_strength = .9f;
        m.density_kg_m3 = 460;
        bark = lib.register_material(m);
        m.name = "Pinyon limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.126f, .106f, .086f}, .24f);
        limb_bark = lib.register_material(m);
        m.name = "Pinyon shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .116f, .076f}, .28f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silvered pinyon wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.205f, .186f, .163f}, .32f);
        deadwood = lib.register_material(m);

        // PIED leaf optics from the species index, with a trace of the
        // stomatal bloom that greys the inner faces of each pair.
        Spectrum12 leaf{{.03801f, .04142f, .04412f, .0968f, .12567f, .07653f, .05603f, .03989f, .29479f, .48857f,
                         .49362f, .48023f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00001f, .00006f, .00126f, .0375f, .0576f, .0238f, .0106f, .0008f, .23761f, .36402f, .35968f,
                            .3602f}};
        m.roughness = .50f;
        m.coat_weight = .16f;
        m.coat_roughness = .32f;
        m.weathering_tint = {.052f, .056f, .034f};
        auto needles = [&](const char* name, float gain, float bloom) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i)
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain : 1) + (i < 8 ? bloom : 0);
            return lib.register_material(m);
        };
        mature = needles("Pinyon needles", .54f, .004f);
        float spring = 1 - smoothstep(.04f, .22f, std::abs(env.season - .42f));
        flush = needles("Pinyon current growth", .74f + .26f * spring, .012f);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed pinyon needles";
        m.reflectance = Spectrum12::from_rgb_and_nir({.190f, .118f, .058f}, .42f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Pinyon cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.205f, .124f, .062f}, .36f);
        m.bump_scale = 170;
        m.bump_strength = .2f;
        scales = lib.register_material(m);
        m = lib.get(mat_id(B::SierraGranite));
        m.name = "Dakota sandstone";
        m.micro_detail = MicroDetailType::SoilGravel;
        m.reflectance = Spectrum12::from_rgb_and_nir({.245f, .180f, .122f}, .34f);
        m.weathering_tint = {.112f, .080f, .056f};
        m.roughness = .94f;
        m.bump_scale = 70;
        sandstone = lib.register_material(m);
        m = lib.get(mat_id(B::LiveGrass));
        m.name = "Sagebrush leaves";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .150f, .112f}, .46f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.030f, .040f, .022f}, .28f);
        m.roughness = .82f;
        m.coat_weight = .02f;
        sage = lib.register_material(m);
    }

    // Stout, stiff pairs, curved inward and held up to nine years, so a shoot
    // is a dense bottlebrush well back from its tip.
    void tuft(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float old) const {
        Rng r(key);
        Vec3 wander = r.unit_sphere() * .16f;
        Vec3 bend = wander + up * r.range(.05f, .40f);
        auto at = [&](float t) { return foot + (dir + bend * t) * (t * len); };
        p.curves[0].add_strand({foot, at(.35f), at(.7f), at(1)}, {.0036f, .0032f, .0028f, .0021f}, r.range(-.5f, .5f));
        p.curves[4].add_strand({at(1), at(1) + dir * .004f, at(1) + dir * .009f}, {.0021f, .0030f, .0008f}, .3f);
        Basis f = Basis::from_normal(normalize(dir + bend * .5f));
        int count = int(len * r.range(900, 1080) * density);
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("fascicle", i));
            float t = (i + b.uniform()) / count;
            if (b.chance(.35f * old * (1 - smoothstep(0, .4f, t)))) continue;
            Vec3 side = f.to_world(radial(turn + i * golden + b.range(-.2f, .2f)));
            float open = 1.18f - .50f * t - .34f * smoothstep(.82f, 1, t) + b.range(-.22f, .22f);
            Vec3 d = f.normal * std::cos(open) + side * std::sin(open);
            Vec3 q = at(t) + side * .002f;
            float size = b.range(.026f, .045f) * (1 - .15f * smoothstep(.85f, 1, t));
            float w = b.range(.00066f, .00084f);
            float roll = b.uniform() * kTwoPi, tint = b.range(-.7f, .5f) + .2f * t;
            float curve = b.range(.10f, .28f);
            Vec3 splay = Basis::from_normal(d).to_world(radial(roll));
            bool dry = b.chance(old * .10f * (1 - t) * (1.35f - env.moisture));
            auto& set = p.curves[dry ? 3 : t > .35f + .5f * old ? 2 : 1];
            for (float hand : {-1.f, 1.f}) {
                Vec3 s = splay * (hand * .24f * size), inward = f.normal * (curve * size);
                set.add_strand({q, q + d * (.5f * size) + s * .62f, q + d * size + s + inward}, {w, w * .95f, .00016f}, tint);
            }
        }
    }

    void sprays() {
        for (int v = 0; v < fronds; ++v) {
            Prototype p;
            p.name = "Bushy limb end " + std::to_string(v);
            p.curves.push_back(strands("Shoot axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Older needles", mature, foliage));
            p.curves.push_back(strands("Current needles", flush, foliage));
            p.curves.push_back(strands("Senescent needles", straw, foliage));
            p.curves.push_back(strands("Buds", scales, twig, Type::RoundBSpline));
            Seed key = seed.child("frond", v);
            Rng r(key);
            float len = r.range(.15f, .25f), lift = r.range(.05f, .45f), veer = r.range(-.35f, .35f);
            auto at = [&](float t) { return Vec3{t * len, veer * len * t * t, lift * len * t * t}; };
            p.curves[0].add_strand({{}, at(.35f), at(.7f), at(1)}, {.0056f, .0050f, .0044f, .0038f});
            tuft(p, key.child("apex"), at(1), normalize(at(1) - at(.7f) + up * (.1f * len)), r.range(.07f, .12f), .4f);
            tuft(p, key.child("inner"), at(.4f), normalize(at(1) - at(.4f)), .6f * len, 1);
            int arms = r.range_int(5, 8);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .16f + .80f * (j + b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.45f, 1.30f);
                Vec3 d = normalize(radial(yaw) + up * b.range(-.20f, .95f));
                float reach = b.range(.02f, .08f);
                Vec3 q = at(t), e = q + d * reach;
                p.curves[0].add_strand({q, lerp(q, e, .5f), e}, {.0038f, .0036f, .0035f});
                tuft(p, arm, e, normalize(d + up * .25f), b.range(.06f, .11f), .8f * (1 - t));
            }
            prototype(std::move(p));
        }
    }

    // A squat rosette of a few thick scales, each hollowed by two nut pits.
    void cone() {
        ConeShape c{.040f, .054f, .0225f, 1.12f, .20f, 30, .40f, .0032f};
        Prototype p;
        p.name = "Pinyon cone";
        std::vector<ScaleTip> tips;
        p.meshes.push_back(cone_scales(seed.child("cone"), c, scales, cones, &tips));
        auto pitch = strands("Pitch", mat_id(B::PonderosaSapwood), cones, Type::RoundBSpline);
        for (size_t i = 0; i < tips.size(); i += 2) {
            Vec3 q = tips[i].pos + tips[i].out * .0008f;
            pitch.add_strand({q, q + tips[i].dir * .001f, q + tips[i].dir * .0022f}, {.0009f, .0013f, .0007f}, .3f);
        }
        p.curves.push_back(std::move(pitch));
        cone_id = prototype(std::move(p));
    }

    // Target points for the limb ends. They fill a low dome, thickest in its
    // outer shell, and avoid the lobes of noise that become gaps in the crown.
    std::vector<Vec3> crown_points() const {
        std::vector<Vec3> points;
        float waist = crown + .30f * (height - crown);
        int wanted = int(620 * density * std::min(1.f, spread / 3));
        for (int i = 0; i < 9000 && int(points.size()) < wanted; ++i) {
            Rng r(seed.child("limb end", i));
            Vec3 d = r.unit_sphere();
            float shell = std::pow(r.range(.10f, 1.f), .44f);
            float lobe = 1 + .20f * std::sin(3 * std::atan2(d.y, d.x) + phase) + .13f * gradient_noise(d * 2.3f + up * phase);
            Vec3 p = d * shell;
            // Flattened below the waist and domed above it: an umbrella.
            p.z = d.z > 0 ? std::pow(p.z, .82f) * (height - .25f - waist) : p.z * (waist - crown);
            p.x *= spread * lobe;
            p.y *= spread * lobe * .93f;
            p.z += waist;
            // Exposed trees are flagged: the whole crown streams to leeward.
            p += radial(phase) * (.42f * env.wind_damage * std::max(0.f, p.z - crown));
            if (gradient_noise(p * .95f + up * (3 + phase)) < -.34f) continue;
            float room = .245f * std::min(1.2f, spread / 3);
            bool crowded = std::any_of(points.begin(), points.end(), [&](Vec3 q) { return length_sq(q - p) < room * room; });
            if (!crowded) points.push_back(p);
        }
        return points;
    }

    int grow_to(Rng& r, int from, Vec3 start_dir, Vec3 goal, float stride, float wander, PartId part, MaterialId mat, std::vector<Vec3>& heading,
                std::vector<float>& path) {
        Vec3 p = tree.nodes[from].pos, dir = start_dir;
        int node = from;
        float total = length(goal - p);
        int steps = std::max(1, int(total / stride + .5f));
        for (int j = 1; j <= steps; ++j) {
            float left = length(goal - p);
            Vec3 jitter = r.unit_sphere() * (wander * std::min(1.f, left / .35f));
            float pull = lerpf(.45f, 1.f, float(j) / steps);
            dir = normalize(lerp(dir, (goal - p) / std::max(left, 1e-4f), pull) + jitter);
            Vec3 next = j == steps ? goal : p + dir * (left / (steps - j + 1));
            path.push_back(path[node] + length(next - p));
            heading.push_back(normalize(next - p));
            node = tree.add_node({next, tip_radius, node, mat, part, 1, .5f});
            p = next;
        }
        return node;
    }

    // Stems first, then limb ends in order of distance, each joined to the
    // nearest wood that leads towards it. Girths follow from the pipe model,
    // so every fork carries the cross-section its foliage needs.
    void skeleton() {
        std::vector<Vec3> heading{up};
        std::vector<float> path{0};
        tree.add_node({Vec3{0, 0, -.45f}, radius, -1, bark, stem, 1, 1});
        for (int i = 0; i < stems; ++i) {
            Rng r(seed.child("stem", i));
            float a = phase + (i + r.range(-.25f, .25f)) * kTwoPi / stems;
            float splay = stems == 1 ? .1f : r.range(.20f, .52f);
            float tall = height * r.range(.46f, .66f);
            Vec3 foot = radial(a) * (radius * (stems == 1 ? 0 : r.range(.45f, .95f)));
            foot.z = -.12f;
            Vec3 lean = radial(a + r.range(-.5f, .5f));
            int node = grow_to(r, 0, up, foot, .2f, 0, stem, bark, heading, path);
            Vec3 knee = foot + lean * (splay * tall * .52f) + up * (tall * r.range(.34f, .46f));
            node = grow_to(r, node, normalize(lean * .7f + up), knee, .16f, .30f * gnarl, stem, bark, heading, path);
            Vec3 swing = radial(a + r.range(-1.6f, 1.6f)) * (.16f * tall);
            Vec3 end = knee + lean * (splay * tall * .30f) + swing + up * (tall * .56f);
            grow_to(r, node, up, end, .16f, .34f * gnarl, stem, bark, heading, path);
        }
        auto points = crown_points();
        Vec3 heart = up * (.8f * crown);
        std::sort(points.begin(), points.end(), [&](Vec3 a, Vec3 b) { return length_sq(a - heart) < length_sq(b - heart); });
        std::vector<std::pair<int, float>> ends;
        for (size_t i = 0; i < points.size(); ++i) {
            Vec3 goal = points[i];
            Rng r(seed.child("limb", i));
            int best = -1;
            float cost = 1e9f;
            for (int k = 0; k < int(tree.nodes.size()); ++k) {
                const auto& n = tree.nodes[k];
                if (n.pos.z < .55f * crown) continue;
                Vec3 v = goal - n.pos;
                float d = length(v);
                float turn = 1 - dot(v / std::max(d, 1e-4f), heading[k]);
                float drop = std::max(0.f, n.pos.z - goal.z);
                float c = d * (1 + .38f * turn) + .16f * path[k] + .55f * drop;
                if (c < cost) cost = c, best = k;
            }
            if (best < 0) continue;
            int from = int(tree.nodes.size());
            Vec3 aim = normalize(goal - tree.nodes[best].pos);
            Vec3 off = normalize(lerp(heading[best], aim, .62f));
            int node = grow_to(r, best, off, goal, .13f, .30f * gnarl, limbs, limb_bark, heading, path);
            // Foliage clothes the last arm's length of each limb.
            for (int k = from; k <= node; ++k) {
                float back = path[node] - path[k];
                if (back < .70f) ends.push_back({k, 1 - back / .70f});
            }
        }
        size_t last = tree.nodes.size() - 1;
        std::vector<float> area(tree.nodes.size(), 0);
        for (size_t i = last; i > 0; --i) {
            area[i] = std::max(area[i], std::pow(tip_radius, pipe_exponent));
            area[tree.nodes[i].parent] += area[i];
        }
        // Fix the exponent of the growth so that the root collar comes out at
        // the measured girth whatever the number of limbs.
        float grown = std::pow(area[0], 1 / pipe_exponent);
        float stretch = std::log(radius * 1.12f / tip_radius) / std::log(grown / tip_radius);
        for (size_t i = 0; i <= last; ++i) {
            auto& n = tree.nodes[i];
            n.radius = tip_radius * std::pow(std::pow(area[i], 1 / pipe_exponent) / tip_radius, stretch);
            if (n.radius > coarse) n.material = bark;
            // Swell into the root collar.
            n.radius *= 1 + .34f * std::exp(-4.2f * std::max(0.f, n.pos.z));
        }
        for (auto [k, light] : ends) clothe(seed.child("foliage", k), k, heading[k], light);
    }

    void clothe(Seed key, int k, Vec3 dir, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[k].pos;
        // Light falls off quickly inside such a compact crown.
        Vec3 rel{p.x / spread, p.y / spread, (p.z - crown) / (height - crown)};
        float open = saturate(.34f + .72f * length(Vec3{rel.x, rel.y, .8f * rel.z}));
        Vec3 outward = normalize(Vec3{p.x, p.y, .55f * height});
        int count = light > .95f ? 3 : r.chance(.72f) ? 2 : 1;
        for (int i = 0; i < count; ++i) {
            Vec3 wander = r.unit_sphere() * (i ? .95f : .25f);
            spray(key.child("spray", i), p, dir * .7f + outward * .45f + wander + up * .22f, r.range(.86f, 1.12f), open * (.72f + .28f * light));
        }
        if (light > .95f && r.chance(.20f * fruit * env.age)) {
            Vec3 axis = normalize(outward + r.unit_sphere() * .6f);
            InstanceState s;
            s.tint_scale = Vec3(r.range(.75f, 1.15f));
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + axis * .05f, axis, roll, r.range(.85f, 1.15f)), s);
        }
    }

    void spray(Seed key, Vec3 pos, Vec3 dir, float size, float light) {
        Rng r(key);
        float level = saturate((pos.z - crown) / (height - crown));
        float scorch = smoothstep(.05f, .6f, env.burn_severity * r.range(.85f, 1.2f) - .45f * level);
        if (r.chance(scorch * (.35f + .6f * env.burn_severity))) return;
        InstanceState s;
        s.instance_id = uint32_t(key.value);
        float sun = r.range(.78f, 1.18f) * (.52f + .40f * light + .14f * level);
        float warm = r.range(-.06f, .09f) + .05f * light;
        s.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
        s.nir_scale = .9f + .1f * light;
        s.moisture = .12f * env.moisture * (1 - light);
        s.snow = env.snow_load * light;
        if (r.chance(scorch)) {
            s.material_override = straw;
            s.scorch = .2f * scorch;
        }
        float tilt = r.range(-.7f, .7f);
        int variant = r.range_int(0, fronds - 1);
        float scale = size * r.range(.88f, 1.14f);
        out.instances[variant].add(planar(pos, dir, tilt, scale), s);
        if (env.snow_load <= 0 || !r.chance(.5f * env.snow_load * light)) return;
        Vec3 x = normalize(dir);
        if (std::abs(x.z) > .8f) return;
        float deep = r.range(.6f, 1.3f) * (.35f + env.snow_load);
        Vec3 y = normalize(cross(up, x));
        out.instances[snow_id].add(Mat4::from_basis(x * scale, y * scale, up * (scale * deep), pos + x * (.12f * scale) + up * (.03f * scale)));
    }

    // Roots grip the rock in the open before they find a crevice.
    void root_fan() {
        int count = 6;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("lateral root", i));
            Vec3 d = radial(phase + (i + r.range(-.3f, .3f)) * kTwoPi / count), side = cross(up, d);
            float reach = radius * r.range(4.f, 7.5f), thick = radius * r.range(.26f, .42f);
            float sweep = r.range(-.5f, .5f), wave = r.uniform() * kTwoPi;
            int node = 0;
            for (int j = 0; j <= 11; ++j) {
                float t = j / 11.f;
                Vec3 p = d * (radius * .45f + reach * t) + side * (reach * (sweep * t * t + .06f * std::sin(8 * t + wave)));
                p.z = radius * (.62f * std::exp(-4.2f * t) - .20f) - .55f * radius * t * t * t + .07f * radius * std::sin(9 * t + wave);
                node = tree.add_node({p, thick * (1 - .84f * t), node, bark, roots, 2, 1});
            }
        }
    }

    // Shaded-out twigs persist for decades in the dry air.
    void deadwood_twigs() {
        size_t living = tree.nodes.size();
        int count = int(74 * (.35f + env.age) + 60 * env.wind_damage);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("snag", i));
            int from = r.range_int(1, int(living) - 1);
            const auto host = tree.nodes[from];
            if (host.part == roots || host.pos.z < .35f || host.radius < .012f) continue;
            float reach = r.range(.12f, .75f);
            Vec3 out_dir = radial(r.uniform() * kTwoPi);
            Vec3 dir = normalize(out_dir + up * r.range(-.5f, .35f));
            float width = std::min(.45f * host.radius, .0035f + .012f * reach);
            Vec3 p = host.pos;
            int node = from;
            int steps = 3 + int(reach * 6);
            for (int j = 1; j <= steps; ++j) {
                Vec3 wander = r.unit_sphere() * .42f;
                dir = normalize(dir + wander);
                p += dir * (reach / steps);
                float t = float(j) / steps;
                node = tree.add_node({p, std::max(.0016f, width * (1 - .82f * t)), node, deadwood, dead, 2, 1});
                if (j == steps || !r.chance(.6f)) continue;
                Vec3 fork = normalize(dir * .5f + r.unit_sphere());
                float len = reach * r.range(.15f, .4f);
                int twiglet = tree.add_node({p + fork * (.5f * len), .0024f, node, deadwood, dead, 3, 1});
                Vec3 crook = normalize(fork + r.unit_sphere() * .5f);
                tree.add_node({p + fork * (.5f * len) + crook * (.5f * len), .0012f, twiglet, deadwood, dead, 3, 1});
            }
        }
    }

    // Rough, narrow, scaly ridges with rust-red furrows, applied in object
    // space so it carries across forks and collars without a seam.
    void furrow(Mesh& m) const {
        m.vertex_albedo.reserve(m.positions.size());
        m.albedo_blend = .9f;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i];
            // Grain runs up the limb, so only its horizontal turn is squeezed.
            Vec3 q = p + Vec3{6.4f, 3.1f, phase};
            float flank = 1 - .55f * smoothstep(.35f, .95f, std::abs(n.z));
            float warp = gradient_noise(q * Vec3{6, 6, 2.4f});
            float fine = fbm(q * Vec3{52, 52, 26}, 3);
            Vec2 cell = worley_noise(q * Vec3{17, 17, 5.2f} + Vec3(.70f * warp + .16f * fine));
            float ridge = smoothstep(.02f, .26f, cell.y - cell.x);
            Vec2 check = worley_noise(q * Vec3{26, 26, 17} + Vec3(.5f * fine));
            float crack = 1 - smoothstep(.01f, .12f, check.y - check.x);
            float shade = saturate(.07f + .88f * ridge - .30f * crack * ridge + .30f * fine);
            Vec3 wall = lerp({.030f, .016f, .010f}, {.118f, .062f, .036f}, smoothstep(.05f, .5f, shade));
            Vec3 crest = lerp({.112f, .086f, .066f}, {.186f, .158f, .130f}, saturate(.5f + 1.1f * warp + .8f * fine));
            Vec3 rgb = lerp(wall, crest, smoothstep(.34f, .72f, shade));
            // Strips where lightning or porcupines have bared the wood.
            float strip = smoothstep(.36f, .46f, gradient_noise(q * Vec3{3.1f, 3.1f, .7f} + Vec3(4.3f)) + .05f * fine);
            strip *= smoothstep(.55f, 1.f, env.age + .35f * env.weathering) * smoothstep(.15f, .5f, p.z);
            rgb = lerp(rgb, Vec3{.200f, .180f, .156f} * (1 + .5f * gradient_noise(q * Vec3{70, 70, 5})), strip);
            float soot = smoothstep(.05f, .4f, env.burn_severity * (.75f + .7f * warp) - .35f * p.z / height);
            rgb = lerp(rgb, {.014f, .0105f, .009f}, soot);
            m.vertex_albedo.emplace_back(rgb, lerpf(.10f + .17f * shade, .026f, soot));
            float depth = .026f * smoothstep(.03f, .20f, radius) * flank * (p.z < 1.5f ? 1.f : .72f);
            m.positions[i] += n * (depth * lerpf(ridge * (.85f + .4f * warp) - .62f + .40f * fine - .24f * crack, -.75f, strip));
            auto& s = m.attrs[i];
            s.height_above_ground = std::max(0.f, p.z);
            s.ao = shade;
            s.curvature = .6f * (shade - .62f);
            s.sky_exposure = saturate(.3f + .3f * shade + .3f * n.z);
            s.drip_factor = .4f * (1 - shade);
            s.wear = env.weathering * (.05f + .35f * (1 - shade));
            s.moisture = env.moisture * .5f * (1 - smoothstep(.05f, .6f, p.z));
        }
    }

    // Thick wood is finely tessellated for its bark; the rest is not.
    void wood() {
        TubeGraph graphs[2];
        std::vector<std::array<int, 2>> remap(tree.nodes.size(), {-1, -1});
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            auto n = tree.nodes[i];
            int k = i && n.radius < coarse && n.part != roots;
            if (n.parent >= 0) {
                int& host = remap[n.parent][k];
                if (host < 0) {
                    auto base = tree.nodes[n.parent];
                    base.parent = -1;
                    base.radius = std::min(base.radius, n.radius * 1.2f);
                    host = graphs[k].add_node(base);
                }
                n.parent = host;
            }
            remap[i][k] = graphs[k].add_node(n);
        }
        for (int k = 0; k < 2; ++k) {
            TubeMeshOptions o;
            o.radial_segments_base = k ? 13 : 92;
            o.radial_segments_min = k ? 4 : 30;
            o.subdivisions_per_segment = k ? 1 : 8;
            o.bark_ridge_freq = 6;
            o.bark_ridge_depth = k ? .10f : 0;
            Mesh m = geom_ops::mesh_tube_graph(graphs[k], o, seed.child("wood", k));
            m.name = k ? "Limbs and dead twigs" : "Gnarled stems";
            if (k == 0) {
                furrow(m);
            } else {
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    Vec3 p = m.positions[i];
                    auto& s = m.attrs[i];
                    s.height_above_ground = std::max(0.f, p.z);
                    s.sky_exposure = saturate(.4f + m.normals[i].z * .5f);
                    s.color_jitter = clampf(1.4f * gradient_noise(p * 5), -1, 1);
                }
            }
            geom_ops::compute_normals(m);
            store(std::move(m));
        }
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    // Tabular blocks split off along the bedding, half sunk in the grit.
    void ledges(int count, float extent) {
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("stone", i);
            Rng r(key);
            float size = .09f + .42f * std::pow(r.uniform(), 2.f);
            Vec3 p = around(r, radius * 2.4f + size + extent * std::sqrt(r.uniform()));
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 14;
            o.fracture_strength = .42f;
            o.material = sandstone;
            o.part = stones;
            float ry = size * r.range(.55f, .95f), rz = size * r.range(.30f, .52f);
            Mesh m = geom_ops::make_displaced_rock(key, {size, ry, rz}, o);
            float yaw = r.uniform() * kTwoPi, tone = r.range(-.7f, .35f);
            Vec3 x = radial(yaw), y = cross(up, x);
            for (size_t j = 0; j < m.positions.size(); ++j) {
                Vec3 v = m.positions[j];
                float bed = std::sin(v.z * 95 + 3 * gradient_noise(v * 5));
                v += Vec3{v.x, v.y, 0} * (.05f * bed);
                m.positions[j] = p + x * v.x + y * v.y + up * (v.z - .24f * rz);
                m.attrs[j].height_above_ground = std::max(0.f, m.positions[j].z - p.z);
                m.attrs[j].color_jitter = clampf(tone + .35f * bed, -1, 1);
                m.attrs[j].ao = .75f + .25f * bed;
            }
            geom_ops::compute_normals(m);
            store(std::move(m));
        }
    }

    // Wind carries off the fines and leaves a lag of angular chips.
    void gravel_apron(int count, float extent) {
        uint32_t ids[4];
        for (int v = 0; v < 4; ++v) {
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_strength = .5f;
            o.material = v == 3 ? mat_id(B::GravelRoad) : sandstone;
            o.part = gravel;
            Prototype p;
            p.name = "Gravel chip " + std::to_string(v);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip", v), {1.f, .74f, .46f}, o));
            ids[v] = prototype(std::move(p));
        }
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("gravel", i));
            float dist = radius + extent * std::pow(r.uniform(), .62f);
            Vec3 p = around(r, dist);
            float size = .005f + .036f * std::pow(r.uniform(), 3.5f);
            if (!r.chance(.62f + 1.2f * gradient_noise(p * 1.1f + up * 2) - .45f * smoothstep(.6f, 1.f, dist / extent))) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.55f, 1.15f));
            s.snow = env.snow_load;
            Vec3 tilt = up + r.unit_sphere() * .35f;
            float roll = r.uniform() * kTwoPi;
            out.instances[ids[r.range_int(0, 3)]].add(upright(p + up * (.12f * size), tilt, roll, size), s);
        }
    }

    void sagebrush(int count, float inner, float outer) {
        Prototype p;
        p.name = "Big sagebrush";
        p.curves.push_back(strands("Shredding stems", deadwood, brush, Type::RoundBSpline));
        p.curves.push_back(strands("Three-toothed leaves", sage, brush));
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("sage stem", i));
            float lean_out = std::sqrt(r.uniform());
            Vec3 d = normalize(radial(i * golden) * (1.05f * lean_out) + up * (1.15f - .45f * lean_out));
            float len = r.range(.30f, .46f);
            Vec3 bow = r.unit_sphere() * .06f;
            Vec3 mid = d * (.5f * len) + bow, tip = d * len + up * (.06f * lean_out);
            p.curves[0].add_strand({up * -.03f, mid * .5f, mid, tip}, {.0065f, .0046f, .0030f, .0011f}, r.range(-.5f, .5f));
            for (int j = 0; j < 74; ++j) {
                float t = r.range(.42f, 1.04f);
                Vec3 q = lerp(mid, tip, (t - .5f) * 2) + r.unit_sphere() * .020f;
                Vec3 v = normalize(d + r.unit_sphere() * .9f);
                float size = r.range(.012f, .024f);
                p.curves[1].add_strand({q, q + v * (.7f * size), q + v * size}, {.0010f, .0022f, .0016f}, r.range(-.7f, .6f));
            }
        }
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sage", i));
            float dist = lerpf(inner, outer, std::sqrt(r.uniform()));
            Vec3 q = around(r, dist);
            if (r.chance(env.burn_severity)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.72f, 1.05f));
            s.snow = env.snow_load;
            float roll = r.uniform() * kTwoPi;
            out.instances[id].add(upright(q, up, roll, r.range(.55f, 1.35f)), s);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .5f * height;
        h.preferred_camera_dist = 1.6f * height;
        h.slope_deg = 4;
        // Litter has to sit exactly on the patch, whose relief has a seed of
        // its own, so only the shared slope plane is used.
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 1.15f * spread;
        h.grass_density = .22f;
        ledges(34, 1.5f * spread);
        gravel_apron(5200, 2.f * spread);
        windfall(120, 1.2f * spread);
        Prototype cast;
        cast.name = "Needle cast";
        auto fallen = strands("Shed needles", straw, litter);
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .15f;
            Vec3 p{xy.x, xy.y, r.range(0, .007f)};
            float a = r.uniform() * kTwoPi, len = r.range(.026f, .043f), tint = r.range(-.95f, .55f);
            fallen.add_strand({p, p + radial(a) * len}, {.0009f, .0005f}, tint);
            fallen.add_strand({p, p + radial(a + .3f) * len}, {.0009f, .0005f}, tint);
        }
        cast.curves.push_back(std::move(fallen));
        drift(prototype(std::move(cast)), 2400, 1.25f * spread);
        fallen_cones(int(130 * env.age * fruit), 1.05f * spread, .024f);
        tufts("Blue grama", 150, .8f * spread, 2.1f * spread, .24f, .42f);
        sagebrush(9, 1.15f * spread, 2.f * spread);
    }

    void grow() {
        sprays();
        cone();
        if (env.snow_load > 0) snow_pad({.12f, .08f, .035f});
        skeleton();
        root_fan();
        deadwood_twigs();
        wood();
        floor();
        finish();
    }

    uint32_t prototype(Prototype p) {
        for (auto& c : p.curves) {
            c.indices.shrink_to_fit();
            c.vertices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& m : p.meshes) trim(m);
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Shading works in object space here, so the UV and tangent buffers left
    // over from tessellation are dead weight.
    static void trim(Mesh& m) {
        m.tangents.clear();
        m.uvs.clear();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
    }

    void store(Mesh m) {
        trim(m);
        out.meshes.push_back(std::move(m));
    }

    void snow_pad(Vec3 size) {
        auto powder = out.custom_materials.get(mat_id(B::DefaultNeutral));
        powder.name = "Intercepted snow";
        powder.micro_detail = MicroDetailType::SnowSparkle;
        powder.reflectance = Spectrum12::from_rgb_and_nir({.84f, .89f, .94f}, .78f);
        powder.roughness = .92f;
        powder.moisture_darkening = .05f;
        powder.weathering_tint = {.68f, .71f, .77f};
        RockOptions o;
        o.material = out.custom_materials.register_material(powder);
        o.part = out.register_part("Intercepted snow", "tree.snow");
        o.subdivisions = 2;
        o.fracture_planes = 0;
        o.ridge_strength = .17f;
        o.flatten_bottom = .5f;
        Prototype p;
        p.name = "Snow pillow";
        p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("snow"), size, o));
        snow_id = prototype(std::move(p));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return p;
    }

    // Point on the ground at a given distance from the bole.
    Vec3 around(Rng& r, float dist) const { return ground(radial(r.uniform() * kTwoPi) * dist); }

    void windfall(int count, float extent) {
        auto sticks = strands("Windfall", deadwood, litter, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("windfall", i));
            Vec3 a = around(r, radius * 1.35f + extent * std::sqrt(r.uniform()));
            Vec3 d = radial(r.uniform() * kTwoPi);
            float len = .12f + .8f * std::pow(r.uniform(), 2.f);
            float bow = r.range(-.12f, .12f);
            Vec3 c = ground(a + d * len), b = ground(lerp(a, c, .5f) + cross(up, d) * (bow * len));
            float w = .0025f + .011f * len * r.uniform();
            sticks.add_strand({a + up * w, b + up * (w + .012f), c + up * w}, {w, w * .8f, w * .35f},
                              r.range(-.95f, .3f));
            if (!r.chance(.6f)) continue;
            float hand = r.chance(.5f) ? .2f : -.2f;
            Vec3 e = ground(b + d * (.24f * len) + cross(up, d) * (hand * len));
            sticks.add_strand({b + up * (w + .01f), e + up * .006f}, {w * .5f, .0012f}, r.range(-.9f, .2f));
        }
        out.curves.push_back(std::move(sticks));
    }

    // Litter thickens towards the bole and breaks up with the drip line.
    void drift(uint32_t id, int count, float extent) {
        Vec3 o = ground({}), nx = ground(forward) - o, ny = ground(sideways) - o;
        Vec3 n = normalize(cross(nx, ny));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("drift", i));
            float dist = radius * .9f + extent * std::pow(r.uniform(), .8f);
            Vec3 p = around(r, dist);
            float patch = .62f + 1.1f * gradient_noise(p * .8f) - smoothstep(.25f, 1.f, dist / extent + .3f * gradient_noise(p * .31f));
            if (!r.chance(patch)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.4f, 1.05f));
            s.moisture = .3f * env.moisture;
            s.snow = env.snow_load;
            s.scorch = .8f * env.burn_severity;
            float roll = r.uniform() * kTwoPi;
            out.instances[id].add(upright(p, n, roll, r.range(.7f, 1.25f)), s);
        }
    }

    void fallen_cones(int count, float extent, float half_width) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("spent cone", i));
            Vec3 p = around(r, radius * 1.7f + extent * std::sqrt(r.uniform()));
            float pitch = r.range(-.12f, .1f);
            Vec3 axis = radial(r.uniform() * kTwoPi) + up * pitch;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.45f, 1.0f));
            s.snow = env.snow_load;
            float scale = r.range(.75f, 1.12f);
            float roll = r.uniform() * kTwoPi;
            out.instances[cone_id].add(upright(p + up * (.7f * half_width * scale), axis, roll, scale), s);
        }
    }

    // Tufted grass where light reaches the floor.
    void tufts(const char* name, int count, float inner, float outer, float tall, float drought) {
        Prototype p;
        p.name = name;
        p.curves.push_back(strands("Blades", mat_id(B::LiveGrass), grass));
        p.curves.push_back(strands("Cured blades", mat_id(B::DryGrass), grass));
        float cured = .25f + .5f * smoothstep(.45f, .8f, env.season) - .2f * env.moisture + drought;
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("blade", i));
            Vec3 d = radial(i * golden);
            float arch = r.uniform();
            Vec3 foot = d * (.05f * arch) - up * .02f;
            float h = tall * r.range(.42f, 1.f);
            Vec3 bow = (d * arch + Vec3{.12f, .06f, 0}) * (.8f * h);
            auto& set = p.curves[r.chance(cured + .3f * arch)];
            set.add_strand({foot, foot + up * (.58f * h) + bow * .2f, foot + up * ((.88f - .22f * arch) * h) + bow * .6f,
                            foot + up * ((1 - .62f * arch) * h) + bow},
                           {.0017f, .0016f, .0011f, .00012f}, r.range(-.85f, .6f));
        }
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tuft", i));
            float dist = lerpf(inner, outer, std::pow(r.uniform(), .85f));
            Vec3 q = around(r, dist);
            float patch = gradient_noise(q * .6f + up * 5);
            float fade = smoothstep(.6f, 1.f, dist / outer);
            if (!r.chance(.45f + 1.3f * patch - .4f * fade)) continue;
            if (r.chance(env.burn_severity)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.55f, 1.1f));
            s.snow = env.snow_load;
            float size = r.range(.3f, 1.f) * (1 - .45f * fade);
            out.instances[id].add(upright(q, up, r.uniform() * kTwoPi, size), s);
        }
    }

    void finish() {
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        // Stem volume from a form factor, with a share for limbs and foliage.
        out.estimated_mass_kg = 1.18 * wood_density * kPi * radius * radius * height * .37;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "pinyon_pine";
    out.category = "vegetation.tree";
    Pinyon(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pinyon_pine", "vegetation.tree", "Gnarled multi-stemmed two-needle pinyon (Pinus edulis)", generate)
