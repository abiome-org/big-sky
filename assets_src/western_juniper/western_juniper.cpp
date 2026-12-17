#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int variants = 8;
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

// The fused cone scales leave a small depressed scar opposite the pedicel.
void berry(Mesh& m, Vec3 p, Vec3 axis, float radius, float tint) {
    Basis frame = Basis::from_normal(axis);
    constexpr int sides = 20, rings = 14;
    uint32_t base = m.positions.size();
    for (int j = 0; j <= rings; ++j) {
        float a = kPi * j / rings;
        int count = j == 0 || j == rings ? 1 : sides;
        for (int i = 0; i < count; ++i) {
            float angle = kTwoPi * i / sides;
            Vec3 n = radial(angle) * std::sin(a) - up * std::cos(a);
            n.z *= j == rings ? .81f : .97f;
            float wax = fbm(n * 3.9f + p * 119, 3);
            n *= 1 + .028f * wax + .014f * std::cos(3 * angle) * std::sin(a);
            Vec3 skin = lerp({.02f, .036f, .087f}, {.103f, .161f, .247f}, smoothstep(-.4f, .52f, wax));
            if (j == rings)
                skin = {.024f, .013f, .007f};
            m.vertex_albedo.emplace_back(skin, .27f + .075f * wax);
            m.positions.push_back(p + frame.to_world(n) * radius);
            SurfaceAttrs attr;
            attr.color_jitter = tint + .32f * n.z;
            attr.curvature = j == rings ? -1.f : .08f;
            attr.ao = j == rings ? .08f : .87f;
            m.attrs.push_back(attr);
        }
    }
    for (uint32_t i = 0; i < sides; ++i) {
        uint32_t a = base + 1 + i, b = base + 1 + (i + 1) % sides;
        m.indices.insert(m.indices.end(), {base, b, a});
        for (int j = 1; j < rings - 1; ++j) {
            m.indices.insert(m.indices.end(), {a, b, b + sides, a, b + sides, a + sides});
            a += sides;
            b += sides;
        }
        m.indices.insert(m.indices.end(), {a, b, base + (rings - 1) * sides + 1});
    }
}

struct Juniper {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    PartId trunk = out.register_part("Fluted bole", "tree.trunk");
    PartId root = out.register_part("Buttress roots", "tree.root");
    PartId limb = out.register_part("Live limbs", "tree.branch");
    PartId snag = out.register_part("Exposed heartwood", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Scale leaves", "tree.foliage");
    PartId cones = out.register_part("Berry cones", "tree.cone");
    PartId lichen = out.register_part("Letharia vulpina", "tree.lichen");
    PartId stone = out.register_part("Jointed granite", "ground.rock");
    PartId litter = out.register_part("Scale cast", "ground.litter");
    PartId grass = out.register_part("Dry bunchgrass", "ground.grass");
    PartId sage = out.register_part("Artemisia tridentata", "vegetation.shrub");
    MaterialId bark, fibre, ash, rust, green, bloom, wolf, sage_leaf, ochre, granite, charred;
    float height, spread, radius, gnarl, wind;
    CurveSet peel, checks, tufts;
    struct Fan {
        Vec3 tip, knee;
    };
    std::array<std::vector<Fan>, variants> fans;

    Juniper(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(8.1f, 9.35f) * (.74f + .4f * env.age)), 4, 16);
        radius =
            .5f * clampf(params.get_float("dbh", r.range(.8f, .96f) * (.48f + .8f * env.age)), .25f, 1.65f);
        spread = clampf(params.get_float("spread", height * r.range(.94f, 1.12f)), 4, 16);
        gnarl = clampf(params.get_float("gnarl", .45f + .8f * env.age), 0, 1.6f);
        wind = r.uniform() * kTwoPi;
        tree.name = "Juniperus occidentalis";
        auto material = [&](B base, const char* name, Vec3 color, float nir, float rough, float scale) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            if (base == B::DefaultNeutral) {
                m.micro_detail = MicroDetailType::FoliageNeedle;
                m.bump_strength = .073f;
            }
            // Exposed desert grus lacks the wet moss film of forest granite.
            if (base == B::SierraGranite)
                m.micro_detail = MicroDetailType::SoilGravel;
            m.bump_scale = scale;
            m.coat_roughness = .58f;
            m.weathering_tint = color * .38f;
            return out.custom_materials.register_material(m);
        };
        bark = material(B::PonderosaBarkOuter, "Juniper bast", {.117f, .042f, .017f}, .247f, .89f, 109);
        fibre =
            material(B::WeatheredTimber, "Exfoliating juniper bark", {.174f, .104f, .066f}, .27f, .92f, 260);
        ash = material(B::WeatheredTimber, "Silver checked juniper", {.22f, .20f, .18f}, .33f, .88f, 164);
        rust = material(B::PonderosaNeedleDry, "Shed scales", {.19f, .071f, .024f}, .34f, .78f, 370);
        bloom = material(B::DefaultNeutral, "Glaucous cone", {.044f, .08f, .166f}, .28f, .76f, 2350);
        wolf = material(B::MossLichen, "Wolf lichen", {.262f, .31f, .034f}, .43f, .95f, 325);
        ochre = material(B::SierraSoil, "Oxidized grus", {.223f, .114f, .05f}, .29f, .87f, 82);
        granite = material(B::SierraGranite, "Jointed desert granite", {.203f, .179f, .149f}, .26f, .94f, 61);
        charred =
            material(B::PonderosaBarkFissure, "Carbonized juniper", {.024f, .014f, .009f}, .032f, .95f, 120);
        // Species index spectra retain the red edge in the 850 nm channel.
        auto leaf = out.custom_materials.get(mat_id(B::PonderosaNeedleLive));
        leaf.name = "Western juniper scale leaves";
        leaf.reflectance = {
            {.05039, .05089, .05572, .12088, .15576, .10411, .07822, .05146, .3411, .50641, .51144, .49595}};
        leaf.transmittance = {
            {.00003, .00018, .00256, .06331, .09265, .04219, .02083, .00218, .24508, .35085, .34647, .34751}};
        leaf.roughness = .49f;
        leaf.coat_weight = .25f;
        leaf.coat_roughness = .43f;
        green = out.custom_materials.register_material(leaf);
        leaf.name = "Big sagebrush felted leaves";
        leaf.reflectance = {
            {.06021, .07333, .09277, .19195, .23043, .17208, .14221, .10501, .38534, .49397, .50188, .50022}};
        leaf.transmittance = {
            {.00054, .00234, .01301, .11762, .15466, .0884, .05396, .01201, .30636, .38732, .38056, .37339}};
        leaf.roughness = .69f;
        leaf.coat_weight = .07f;
        sage_leaf = out.custom_materials.register_material(leaf);
        peel = strands("Peeling bark ribbons", fibre, trunk);
        checks = strands("Longitudinal checks", mat_id(B::PonderosaBarkFissure), snag);
        tufts = strands("Fruticose lichen", wolf, lichen);
        // Use the common slope plane so the cast seats on the independently seeded terrain.
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .46f;
        h.preferred_camera_dist = height * 1.65f;
        h.slope_deg = 3;
        h.relief_amplitude = 0;
        h.grass_density = 1.22f;
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 8.9f;
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Decussate pairs clasp a green cord. Each successive pair is rotated
    // a quarter turn, exposing just the free tips along the silhouette.
    void cord(CurveSet& c, Rng& r, Vec3 p, Vec3 axis, float len, float tint) {
        Basis b = Basis::from_normal(axis);
        Vec3 bow = b.tangent * (len * r.range(-.11f, .11f));
        Vec3 tip = p + axis * len;
        Vec3 mid = (p + tip) * .5f + bow;
        float w = r.range(.00082f, .00127f);
        c.add_strand({p, mid, tip}, {w, w * .92f, w * .24f}, tint);
        int n = int(len / .0022f);
        float phase = r.uniform() * kPi;
        for (int i = 0; i < n; ++i) {
            float t = (i + .14f * std::sin(phase + i * 1.71f)) / n;
            Vec3 d = b.to_world(radial(phase + i * kHalfPi));
            Vec3 foot = lerp(p, tip, t) + bow * (2 * std::min(t, 1 - t));
            float width = w * (1 - .6f * t * t) * (.97f + .13f * std::sin(i * 3.52f + phase));
            for (float sign : {-1.f, 1.f}) {
                Vec3 side = d * (width * sign);
                c.add_strand({foot + side * .49f, foot + axis * .0017f + side * .84f,
                              foot + axis * .0028f + side * 1.07f},
                             {width * .54f, width * .54f, .00009f}, tint + r.range(-.71f, .48f));
            }
        }
    }

    // Match the uniform cubic basis of RoundBSpline, including add_strand's
    // duplicate end controls. Attach each lateral to the actual curved stem.
    static Vec3 along(const CurveSet& c, size_t start, int segments, float t) {
        float x = .65f + (segments - 1.3f) * t;
        int i = int(x);
        auto cp = [&](int j) { return c.vertices[start + i + j].xyz(); };
        float u = x - i, v = 1 - u;
        return (cp(0) * (v * v * v) + cp(1) * (4 - 6 * u * u + 3 * u * u * u) +
                cp(2) * (4 - 6 * v * v + 3 * v * v * v) + cp(3) * (u * u * u)) /
               6;
    }

    void spray(Seed key, int variant) {
        Prototype p;
        p.name = "Juniper spray " + std::to_string(variant);
        auto wood = strands("Crooked branchlets", bark, twig, Type::RoundBSpline);
        auto live = strands("Scale cords", green, foliage);
        auto dry = strands("Retained inner scales", rust, foliage);
        Mesh fruit;
        fruit.default_material = bloom;
        fruit.default_part = cones;
        Rng r(key);
        float len = r.range(.29f, .43f);
        Vec3 curve = radial(r.uniform() * kTwoPi) * r.range(.028f, .068f);
        auto point = [&](float t) { return up * (len * t) + curve * (t * t + .26f * std::sin(7 * t)); };
        wood.add_strand({point(-.04f), point(.24f), point(.52f), point(.73f), point(1), point(1)},
                        {.0056f, .0045f, .0038f, .0026f, .0015f, .0007f});
        Rng terminal(key.child("apex"));
        cord(live, terminal, point(1), normalize(point(1) - point(.73f)), .029f, .21f);
        float angle = r.uniform() * kTwoPi;
        int count = 10 + variant % 4;
        for (int i = 0; i < count; ++i) {
            Seed bud = key.child("fan", i);
            Rng f(bud);
            float t = .16f + .82f * (i + f.uniform()) / count;
            Vec3 side = radial(angle + golden * i + f.range(-.37f, .37f));
            Vec3 across = cross(up, side);
            Vec3 axis = normalize(side * (1.43f - t) + up * f.range(.54f, 1.23f));
            Vec3 base = along(wood, 0, 5, t);
            Vec3 end = base + axis * (f.range(.13f, .225f) * (1.25f - .64f * t));
            Vec3 knee = lerp(base, end, .52f) + across * f.range(-.024f, .024f) - up * .012f;
            if (env.snow_load > 0)
                fans[variant].push_back({end, knee});
            size_t start = wood.vertices.size();
            wood.add_strand({base, base, knee, end, end}, {.0021f, .002f, .0013f, .0009f, .0006f});
            bool spent = f.chance((.47f - .28f * env.moisture) * (1 - smoothstep(.13f, .53f, t)));
            Rng tip(bud.child("apex"));
            cord(spent ? dry : live, tip, end, normalize(end - knee), tip.range(.022f, .037f), .19f);
            bool fertile = variant < 5 && !spent && (i == count - 2 || f.chance(.18f * env.age));
            for (int j = 0; j < 9; ++j) {
                Rng g(bud.child("sprig", j));
                float u = .21f + .79f * j / 8;
                Vec3 foot = along(wood, start, 4, u);
                Vec3 dir = normalize(axis + across * ((j % 2 ? 1 : -1) * g.range(.4f, 1.37f)) +
                                     up * g.range(-.33f, .71f));
                Vec3 delta = dir * g.range(.038f, .078f);
                bool dead = spent || (j < 2 && g.chance(.32f * (1 - env.moisture)));
                auto& c = dead ? dry : live;
                float tint = g.range(-.84f, .38f) + .37f * u;
                c.add_strand({foot, foot + delta}, {.00125f, .00021f}, tint);
                for (int k = 0; k < 6; ++k) {
                    Vec3 s = Basis::from_normal(dir).to_world(radial(golden * k));
                    Vec3 shoot = normalize(dir + s * g.range(.21f, .86f) + up * .14f);
                    cord(c, g, foot + delta * (.18f + .16f * k), shoot, g.range(.015f, .044f), tint);
                }
                if (fertile && j == 5) {
                    int cluster = g.range_int(2, 4);
                    for (int k = 0; k < cluster; ++k) {
                        Vec3 n = Basis::from_normal(dir).to_world(radial(golden * k));
                        Vec3 joint = foot + delta * (.11f + .12f * k);
                        float size = g.range(.0032f, .0041f);
                        wood.add_strand({joint, joint + n * .0038f}, {.00091f, .00068f});
                        berry(fruit, joint + n * (size + .0027f), n, size, g.range(-.85f, .78f));
                    }
                }
            }
        }
        if (!fruit.empty()) {
            geom_ops::compute_normals(fruit);
            p.meshes.push_back(std::move(fruit));
        }
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(live));
        p.curves.push_back(std::move(dry));
        prototype(std::move(p));
    }

    // Split at the signed cambium boundary. Adjacent faces share their
    // intersection vertex, including on the deeply recessed side of the lip.
    void fissures(Mesh& m, const std::vector<float>& field) const {
        std::unordered_map<uint64_t, uint32_t> edges;
        auto cut = [&](uint32_t a, uint32_t b) {
            uint64_t edge = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
            auto [it, added] = edges.try_emplace(edge, m.positions.size());
            if (added) {
                float t = field[a] / (field[a] - field[b]);
                m.positions.push_back(lerp(m.positions[a], m.positions[b], t));
                auto mix = [&](float SurfaceAttrs::* v) { return lerpf(m.attrs[a].*v, m.attrs[b].*v, t); };
                m.attrs.push_back({mix(&SurfaceAttrs::curvature), mix(&SurfaceAttrs::ao), m.positions.back().z,
                                   mix(&SurfaceAttrs::sky_exposure), mix(&SurfaceAttrs::drip_factor),
                                   mix(&SurfaceAttrs::moisture), mix(&SurfaceAttrs::color_jitter),
                                   mix(&SurfaceAttrs::wear)});
            }
            return it->second;
        };
        auto faces = std::move(m.indices);
        m.indices.clear();
        m.face_materials.clear();
        m.face_parts.clear();
        auto face = [&](uint32_t a, uint32_t b, uint32_t c, bool dead) {
            m.indices.insert(m.indices.end(), {a, b, c});
            MaterialId mat = dead ? ash : bark;
            if (env.burn_severity > 0) {
                Vec3 p = (m.positions[a] + m.positions[b] + m.positions[c]) / 3;
                float scorch = env.burn_severity * (.18f + .44f * value_noise(p * Vec3{3, 3, .7f}));
                if (p.z < height * scorch)
                    mat = charred;
            }
            m.face_materials.push_back(mat);
            m.face_parts.push_back(dead ? snag : m.default_part);
        };
        for (size_t i = 0; i < faces.size(); i += 3) {
            uint32_t a = faces[i], b = faces[i + 1], c = faces[i + 2];
            auto dead = [&](uint32_t v) { return field[v] > 0; };
            if (dead(a) == dead(b) && dead(b) == dead(c)) {
                face(a, b, c, dead(a));
                continue;
            }
            if (dead(a) == dead(b)) {
                std::swap(a, c);
                std::swap(b, c);
            } else if (dead(a) == dead(c)) {
                std::swap(a, b);
                std::swap(b, c);
            }
            uint32_t ab = cut(a, b), ac = cut(a, c);
            face(a, ab, ac, dead(a));
            face(ab, b, c, dead(b));
            face(ab, c, ac, dead(b));
        }
    }

    void fibers(Seed key, Mesh& m, int sides, int rings, const std::vector<float>& field) {
        int stride = sides + 1;
        int count = sides * rings / 7;
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("ribbon", i));
            int row = r.range_int(0, rings - 5);
            int v = row * stride + r.range_int(0, sides - 1);
            bool dead = field[v] > 0;
            int span = std::min(rings - 1 - row, r.range_int(4, dead ? 21 : 12));
            float width = r.range(.00053f, .0036f) * (dead ? .54f : 1);
            float lift = dead ? .0011f : r.range(.001f, .013f);
            float drift = r.range(0, .85f);
            float tint = r.range(-.95f, .96f);
            std::vector<Vec3> line;
            std::vector<float> widths;
            for (int j = 0; j <= span; ++j) {
                int k = v + j * stride;
                if ((field[k] > 0) != dead)
                    break;
                float t = float(j) / span;
                float arch = 4 * t * (1 - t);
                Vec3 p = lerp(m.positions[k], m.positions[k + 1], arch * drift);
                line.push_back(p + m.normals[k] * (arch * lift - .00025f));
                widths.push_back(width * (.08f + arch * r.range(.57f, 1)));
            }
            (dead ? checks : peel).add_strand(line, widths, tint);
            if (!dead || m.positions[v].z < .7f || !r.chance(.039f * env.weathering))
                continue;
            Vec3 p = m.positions[v], n = m.normals[v];
            for (int j = 0; j < 38; ++j) {
                Vec3 dir = normalize(n + r.unit_sphere() * 1.16f);
                Vec3 q = p + dir * r.range(.006f, .025f);
                Vec3 tip = q + (dir + r.unit_sphere()) * .012f - up * .013f;
                tufts.add_strand({p, q, tip}, {.0012f, .001f, .00024f}, tint);
                tufts.add_strand({q, tip + r.unit_sphere() * .014f}, {.00084f, .00019f}, tint);
            }
        }
    }

    // Mesh one continuous growth axis at a time. Fixed ring resolution lets
    // each strip of fibres follow the transported frame around elbows.
    void wood(Seed key, int first, int last, int sides, int steps) {
        TubeGraph path;
        for (int i = first; i <= last; ++i) {
            auto node = tree.nodes[i];
            node.parent = i - first - 1;
            path.add_node(node);
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = opts.radial_segments_min = sides;
        opts.subdivisions_per_segment = steps;
        opts.cap_tips = false;
        Mesh m = geom_ops::mesh_tube_graph(path, opts, key);
        m.default_part = path.nodes.front().part;
        bool bole = m.default_part == trunk, dead = m.default_part == snag;
        bool buttress = m.default_part == root;
        int rings = 1 + (last - first) * steps;
        float extent = m.uvs.back().y;
        Rng r(key.child("grain"));
        float phase = r.uniform() * kTwoPi;
        Vec3 offset = r.unit_sphere() * 17;
        std::vector<float> field(m.positions.size());
        for (int j = 0; j < rings; ++j) {
            int base = j * (sides + 1);
            Vec3 center = (m.positions[base] + m.positions[base + sides / 2]) * .5f;
            Vec3 x = m.positions[base] - center, y = m.positions[base + sides / 4] - center;
            float size = length(x);
            float s = m.uvs[base].y, t = s / extent;
            float twist = gnarl * (.51f * s + .11f * std::sin(2.3f * s + phase));
            float old = env.age * (.7f + .3f * (1 - t));
            for (int i = 0; i <= sides; ++i) {
                int k = base + i;
                float a = kTwoPi * (i % sides) / sides;
                Vec3 q = offset + radial(a) * (sides * .041f) + up * (s * 2.1f);
                float warp = gradient_noise(q * .49f);
                float grain = gradient_noise(q * Vec3{2.9f, 2.9f, 1.19f});
                float ridges = std::sin(a * 6 + phase + 1.1f * std::sin(a * 3 + phase) + warp);
                float bundle = gradient_noise(q * Vec3{.83f, .83f, .62f});
                float lobe = .14f * ridges + .16f * bundle + .035f * std::sin(a * 13 + warp * 3);
                float split = smoothstep(.094f, .39f, -grain);
                float scar =
                    std::cos(a * 2 + phase + (bole ? 1.37f : 0) + .64f * std::sin(a + s * .76f) + .39f * warp);
                float exposed = scar - 1.18f + .43f * old + .52f * env.weathering + .22f * grain;
                if (bole)
                    exposed += 2.35f * smoothstep(.27f, .56f, t);
                else
                    exposed -= buttress ? .74f : .39f;
                if (dead)
                    exposed = 1;
                field[k] = exposed;
                float bare = smoothstep(-.076f, .069f, exposed);
                float depth = std::min(.038f, .125f * size);
                float flute = size * (1 + lobe * (.32f + .81f * gnarl));
                float relief = depth * ((.59f * grain - .46f * split) * (1 - .71f * bare) - bare);
                Vec3 d = normalize(x * std::cos(a + twist) + y * std::sin(a + twist));
                Vec3 p = center + d * (flute + relief);
                m.positions[k] = p;
                SurfaceAttrs& attr = m.attrs[k];
                attr.ao = 1 - .53f * split - .18f * bare;
                attr.curvature = .23f * ridges - .55f * split;
                attr.height_above_ground = p.z;
                attr.sky_exposure = saturate(.47f + .47f * d.z + .19f * t);
                attr.drip_factor = split * .59f;
                attr.color_jitter = clampf(1.8f * grain + .83f * bundle - .23f * bare, -1, 1);
                attr.moisture = env.moisture * (1 - smoothstep(0, .67f, p.z));
                attr.wear = env.weathering * (.21f + .54f * split);
            }
        }
        geom_ops::compute_normals(m);
        fibers(key, m, sides, rings, field);
        fissures(m, field);
        m.uvs.clear();
        m.tangents.clear();
        geom_ops::compute_normals(m);
        for (int j = 0; j < rings; ++j) {
            int v = j * (sides + 1);
            m.normals[v] = m.normals[v + sides] = normalize(m.normals[v] + m.normals[v + sides]);
        }
        out.meshes.push_back(std::move(m));
    }

    Vec3 site(Vec3 p) const {
        Vec3 x = radial(wind), y = cross(up, x);
        return (x * p.x + y * p.y) * (spread / 9) + up * (p.z * height / 9);
    }

    int node(int parent, Vec3 p, float size, PartId part, uint8_t order) {
        return tree.add_node({p, size, parent, part == snag ? ash : bark, part, order, env.age});
    }

    void breakage(Seed key, int base, Vec3 axis, float len, float width, int order) {
        Rng r(key);
        Vec3 p = tree.nodes[base].pos;
        int first = node(base, p + normalize(axis) * (.07f * width), width * 1.27f, snag, order);
        Vec3 dir = normalize(axis);
        int steps = std::clamp(int(3 + len * 2.8f), 4, 12);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            dir = normalize(dir + r.unit_sphere() * (.18f + .46f * gnarl));
            p += dir * (len / steps);
            float taper = std::pow(1 - t, .76f);
            node(first + j - 1, p, .0008f + width * taper, snag, order);
        }
        int last = first + steps;
        wood(key, first, last, width > .06f ? 44 : 20, 5);
        if (order < 3 && len > .31f) {
            int count = len > 1 ? 4 : 2;
            for (int i = 0; i < count; ++i) {
                Seed fork = key.child("stub", i);
                Rng b(fork);
                int j = first + b.range_int(2, steps - 1);
                Vec3 local = normalize(tree.nodes[j].pos - tree.nodes[j - 1].pos);
                Vec3 side = Basis::from_normal(local).to_world(radial(b.uniform() * kTwoPi));
                breakage(fork, j, local * b.range(.07f, 1.2f) + side, len * b.range(.18f, .48f),
                         tree.nodes[j].radius * b.range(.28f, .58f), order + 1);
            }
        }
    }

    void flush(Seed key, Vec3 p, Vec3 dir, float scale) {
        Rng r(key);
        float dry = saturate(env.burn_severity * 1.42f - .66f * p.z / height);
        if (r.chance(dry * .94f))
            return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float light = r.range(.43f, .84f) + .12f * p.z / height;
        st.tint_scale = Vec3{r.range(.81f, 1.11f), .96f, r.range(.97f, 1.31f)} * light;
        st.tint_scale = lerp(st.tint_scale, {2.4f, .73f, .32f}, dry);
        st.scorch = .19f * dry;
        float size = scale * r.range(.79f, 1.18f);
        auto& group = out.instances[r.range_int(0, variants - 1)];
        group.add(orient(p, dir, r.uniform() * kTwoPi, size), st);
    }

    // A canopy pad is a fan of woody forks. Secondary shoots turn back
    // toward the sky while older tips on the underside hang below the fork.
    void pad(Seed key, int base, Vec3 outward, float vigor) {
        Rng r(key);
        float phase = r.uniform() * kTwoPi;
        int count = int(vigor * r.range(9, 14));
        float lift = r.range(.32f, .74f) - .46f * env.snow_load;
        float span = vigor * std::sqrt(spread / 9);
        for (int i = 0; i < count; ++i) {
            Seed fan = key.child("fan", i);
            Rng f(fan);
            Vec3 side = radial(i * golden + phase + f.range(-.45f, .45f));
            Vec3 dir = normalize(outward * .48f + side + up * f.range(-.41f, 1.23f));
            float len = span * f.range(.45f, 1.18f);
            Vec3 p = tree.nodes[base].pos;
            int parent = base;
            for (int j = 1; j <= 5; ++j) {
                float t = j * .2f;
                dir = normalize(dir + f.unit_sphere() * .39f + up * (lift * t - .16f));
                p += dir * (len * .2f);
                parent = node(parent, p, lerpf(.032f, .006f, t) * vigor, limb, 2);
                if (j == 5)
                    flush(fan.child("tip"), p, dir + up * .21f, vigor);
                if (j == 1 || (j == 2 && f.chance(.61f)))
                    continue;
                Seed bud = fan.child("bud", j);
                Rng b(bud);
                Vec3 fork =
                    normalize(dir * .54f + cross(up, side) * (j % 2 ? 1 : -1) + up * b.range(-.46f, .73f));
                Vec3 q = p;
                int branch = parent;
                for (int k = 1; k <= 3; ++k) {
                    fork = normalize(fork + b.unit_sphere() * .46f + up * (.23f - .16f * env.snow_load));
                    q += fork * (span * b.range(.064f, .15f));
                    branch = node(branch, q, .011f - .0022f * k, limb, 3);
                    flush(bud.child("spray", k), q, fork + b.unit_sphere() * .82f + up * .25f, vigor);
                    if (k == 3 || b.chance(.49f))
                        flush(bud.child("lateral", k), q, dir + b.unit_sphere() * 1.53f + up * .31f, vigor);
                }
            }
        }
    }

    void bough(Seed key, int base, Vec3 target, float width, float vigor) {
        Rng r(key);
        Vec3 start = tree.nodes[base].pos;
        Vec3 delta = target - start + r.unit_sphere() * .43f;
        Vec3 axis = normalize(delta), side = normalize(cross(up, axis));
        if (r.chance(env.wind_damage * (.44f - .36f * dot(axis, radial(wind))))) {
            breakage(key.child("break"), base, axis, length(delta) * r.range(.24f, .64f), width, 1);
            return;
        }
        int first = node(base, start + axis * (.23f * width), width * 1.36f, limb, 1);
        int steps = std::max(6, int(2.27f * length(delta)));
        float bend = gnarl * r.range(-.86f, .86f);
        float phase = r.uniform() * kTwoPi;
        float drop = r.range(-.105f, .161f) * length(delta);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            float sway = bend * std::sin(kPi * t) + gnarl * .21f * std::sin(10 * t + phase);
            float arch = -drop * std::sin(kPi * t) + gnarl * .27f * std::sin(9 * t + phase);
            Vec3 p = start + delta * t + side * sway + up * (arch - .33f * t * t * env.snow_load) +
                     r.unit_sphere() * (.12f * gnarl);
            float size = lerpf(.037f, width, std::pow(1 - t, .91f));
            node(first + j - 1, p, size, limb, 1);
        }
        int last = first + steps;
        wood(key, first, last, 64, 11);
        int joint = first + steps / 3;
        breakage(key.child("snag"), joint, axis * .41f + side * (bend > 0 ? 1 : -1) - up * .38f,
                 r.range(.48f, 1.37f), width * .31f, 2);
        pad(key.child("terminal"), last, axis, vigor);
        for (int i = 0; i < 3; ++i) {
            Seed fork = key.child("fork", i);
            Rng f(fork);
            int parent = first + int((.43f + .185f * i) * steps);
            Vec3 p = tree.nodes[parent].pos;
            Vec3 dir =
                normalize(axis * f.range(.15f, .93f) + side * (i % 2 ? -1 : 1) + up * f.range(-.38f, .89f));
            float len = f.range(.56f, 1.36f) * vigor;
            for (int j = 0; j < 5; ++j) {
                dir = normalize(dir + f.unit_sphere() * .39f + up * .14f);
                p += dir * (len * .2f);
                parent = node(parent, p, .058f - j * .008f, limb, 2);
            }
            pad(fork, parent, dir, vigor * f.range(.65f, .94f));
        }
    }

    void crown() {
        // Coordinates are growth targets in the prevailing wind frame, in
        // metres for a 9 m tree. The older axis dies back above the saddle.
        constexpr Vec4 stem[] = {{0, 0, -.47f, 1.61f},          {0, 0, .08f, 1.48f},
                                 {.04f, .04f, .67f, 1.16f},     {-.15f, .11f, 1.39f, 1},
                                 {-.22f, .06f, 1.94f, .99f},    {.12f, -.11f, 2.63f, .91f},
                                 {.31f, -.06f, 3.24f, .82f},    {-.12f, .02f, 3.97f, .66f},
                                 {-.74f, -.12f, 4.54f, .49f},   {-1.09f, -.45f, 5.25f, .46f},
                                 {-1.39f, -.96f, 6.11f, .37f},  {-2.04f, -1.29f, 6.87f, .29f},
                                 {-2.46f, -1.26f, 7.32f, .21f}, {-2.32f, -1.08f, 8.07f, .156f},
                                 {-2.42f, -.87f, 8.51f, .082f}, {-2.21f, -.82f, 9, .002f}};
        for (int i = 0; i < int(std::size(stem)); ++i) {
            Rng r(seed.child("leader", i));
            Vec3 p = stem[i].xyz();
            float t = saturate(p.z / 9);
            p.x *= .39f + .61f * gnarl;
            p.x += t * env.wind_damage;
            p += r.unit_sphere() * Vec3{1, 1, 0} * (gnarl * (.058f + .21f * t) * smoothstep(0, .94f, p.z));
            node(i - 1, site(p), stem[i].w * radius, trunk, 0);
        }
        wood(seed.child("bole"), 0, std::size(stem) - 1, 256, 24);
        for (int i = 0; i < 14; ++i) {
            Seed key = seed.child("jin", i);
            Rng r(key);
            int base = std::min(i + 3, 14);
            Vec3 dir = radial(wind + golden * i + r.range(-.54f, .54f)) + up * r.range(-.65f, 1.37f);
            float len = base < 6 ? r.range(.29f, .68f) : r.range(.61f, 1.82f);
            if (base >= 13) {
                dir += up * 1.54f;
                len *= .45f;
            }
            breakage(key, base, dir, len, tree.nodes[base].radius * r.range(.21f, .46f), 1);
        }
        // Retain gaps beside the dead leader and between the lower skirts.
        struct CrownTip {
            int joint;
            Vec3 point;
            float width, vigor;
        };
        constexpr CrownTip tips[] = {
            {4, {-3.31f, -.77f, 3.32f}, .45f, 1.14f}, {5, {3.67f, -.55f, 3.66f}, .48f, 1.06f},
            {5, {-.57f, 2.79f, 3.68f}, .34f, .95f},   {6, {1.35f, -2.64f, 4.56f}, .34f, .93f},
            {7, {2.93f, 1.72f, 5.71f}, .43f, 1.03f},  {8, {-2.75f, 1.34f, 5.14f}, .34f, .92f},
            {7, {1.18f, -.39f, 6.17f}, .51f, 1.14f},  {8, {.01f, 1.83f, 6.54f}, .32f, 1.02f},
            {8, {-.48f, -1.85f, 5.13f}, .23f, .75f},  {6, {-2.26f, -2.15f, 3.81f}, .27f, .83f},
            {7, {3.46f, -1.17f, 5.71f}, .29f, 1.01f}};
        for (int i = 0; i < int(std::size(tips)); ++i) {
            auto& tip = tips[i];
            bough(seed.child("scaffold", i), tip.joint, site(tip.point), tip.width * radius, tip.vigor);
        }
    }

    // Wind packs snow into the forks at the upper envelope of the canopy.
    // Bin exposed branchlet tips in plan, leaving the lee-side gaps intact.
    void snowpack() {
        if (env.snow_load <= 0)
            return;
        struct Catch {
            Vec3 p, dir;
        };
        std::unordered_map<uint64_t, Catch> tops;
        constexpr float spacing = .056f;
        for (int i = 0; i < variants; ++i) {
            for (auto& xf : out.instances[i].transforms) {
                for (const auto& fan : fans[i]) {
                    Vec3 p = xf.transform_point(fan.tip);
                    uint32_t x = uint32_t(int(std::floor(p.x / spacing)));
                    uint32_t y = uint32_t(int(std::floor(p.y / spacing)));
                    auto& top = tops[(uint64_t(x) << 32) | y];
                    if (p.z > top.p.z)
                        top = {p, xf.transform_point(fan.knee) - p};
                }
            }
        }
        auto snow = out.custom_materials.get(mat_id(B::DefaultNeutral));
        snow.name = "Settled snow";
        snow.reflectance = Spectrum12::from_rgb_and_nir({.77f, .82f, .87f}, .74f);
        snow.roughness = .91f;
        snow.weathering_tint = {.66f, .69f, .73f};
        auto cover = strands("Snow caught in sprays", out.custom_materials.register_material(snow),
                             out.register_part("Crown snow", "tree.snow"), Type::RoundBSpline);
        for (auto& [cell, top] : tops) {
            Rng r(seed.child("snow").child(cell));
            float load = env.snow_load * (.91f + fbm(top.p * 2.6f, 3));
            if (!r.chance(load))
                continue;
            Vec3 p = top.p + up * (.029f * load);
            Vec3 d = top.dir;
            float w = r.range(.017f, .054f) * load;
            cover.add_strand({p - d * .35f, p, p + d * .77f, p + d * 1.43f}, {w * .14f, w, w * .84f, w * .18f});
        }
        out.curves.push_back(std::move(cover));
    }

    void fine_wood() {
        TubeGraph branches;
        std::vector<int> ids(tree.nodes.size(), -1);
        for (int i = 0; i < int(tree.nodes.size()); ++i) {
            auto n = tree.nodes[i];
            if (n.order < 2 || n.part != limb)
                continue;
            if (ids[n.parent] < 0) {
                auto foot = n;
                foot.pos = tree.nodes[n.parent].pos;
                foot.parent = -1;
                n.parent = branches.add_node(foot);
            } else
                n.parent = ids[n.parent];
            ids[i] = branches.add_node(n);
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = 24;
        opts.radial_segments_min = 9;
        opts.subdivisions_per_segment = 2;
        opts.bark_ridge_depth = .091f;
        opts.bark_ridge_freq = 6;
        opts.cap_tips = false;
        Mesh m = geom_ops::mesh_tube_graph(branches, opts, seed.child("limbs"));
        m.default_material = bark;
        m.default_part = limb;
        m.face_materials.clear();
        m.face_parts.clear();
        m.uvs.clear();
        m.tangents.clear();
        out.meshes.push_back(std::move(m));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return p;
    }

    Mesh rock(Seed key, Vec3 radii, int level) const {
        RockOptions opts;
        opts.part = stone;
        opts.material = granite;
        opts.subdivisions = level;
        opts.fracture_planes = 17;
        opts.fracture_strength = .58f;
        opts.ridge_strength = .19f;
        opts.micro_roughness = .051f;
        Mesh m = geom_ops::make_displaced_rock(key, radii, opts);
        Rng r(key);
        float shade = r.range(-.95f, .09f);
        // Intersect radial rays with bedding and two steep joint sets. A
        // projection straight down onto the bedding can fold the side faces.
        Vec3 strike = radial(r.range(-.45f, .45f));
        for (auto& p : m.positions) {
            Vec3 q = p / radii;
            float plane = q.z - .17f * q.x + .26f * q.y;
            float joint = dot(q, cross(up, strike)) + .18f * q.z;
            float bevel = dot(q, strike) - .36f * q.y - .12f * q.z;
            float limit = std::max({1.f, plane / .48f, std::abs(joint) / .49f, bevel / .63f});
            p *= (1 + .043f * fbm(p * 13, 3)) / limit;
        }
        geom_ops::compute_normals(m);
        for (size_t j = 0; j < m.positions.size(); ++j) {
            Vec3 p = m.positions[j];
            auto& a = m.attrs[j];
            float vein = dot(p, strike) - .34f * p.z + .064f * fbm(p * 8, 3);
            float seam = 1 - smoothstep(.003f, .041f, std::abs(vein));
            Vec3 gray = lerp({.041f, .032f, .028f}, {.182f, .158f, .143f},
                             smoothstep(-.34f, .43f, fbm(p * 4, 4) + .74f * gradient_noise(p * 47)));
            gray *= 1 - .71f * seam;
            m.vertex_albedo.emplace_back(gray, gray.x * 1.17f);
            a.color_jitter = shade + .91f * fbm(p * 13, 3);
            a.sky_exposure = saturate(.49f + .5f * m.normals[j].z);
            a.wear = env.weathering * (.66f - .51f * a.sky_exposure);
            a.height_above_ground = p.z;
        }
        return m;
    }

    void outcrop() {
        for (int i = 0; i < 27; ++i) {
            Seed key = seed.child("block", i);
            Rng r(key);
            float a = i == 0 ? -1.23f : i * golden + r.range(-.41f, .41f);
            float dist = i == 0 ? 1.02f : r.range(.82f, 3.74f);
            Vec3 center = ground(radial(a + wind) * dist);
            if (i == 1)
                center = ground(radial(wind - .5f) * 1.82f);
            float size = i == 0 ? 1.13f : r.range(.32f, 1.26f) * (i < 9 ? 1 : .47f);
            Vec3 radii = Vec3{1, r.range(.43f, .84f), r.range(.29f, .49f)} * size;
            if (i == 1)
                radii = {1.48f, .91f, .86f};
            Mesh block = rock(key, radii, i < 9 ? 4 : 2);
            Mat4 xf =
                orient(center, up + radial(wind + 1.18f) * r.range(.14f, .41f), wind + r.range(-.64f, .39f), 1);
            for (auto& p : block.positions)
                p = xf.transform_point(p);
            for (auto& n : block.normals)
                n = xf.transform_vector(n);
            for (auto& d : block.tangents)
                d = xf.transform_vector(d);
            out.meshes.push_back(std::move(block));
        }
    }

    void roots(size_t blocks) {
        // A root arches over high points within its width. Sample the upper
        // hull before inserting any roots so neighbouring roots can cross.
        for (int i = 0; i < 7; ++i) {
            Seed key = seed.child("buttress", i);
            Rng r(key);
            Vec3 d = radial(wind - 1.23f + i * kTwoPi / 7 + r.range(-.18f, .18f));
            Vec3 side = cross(up, d);
            float reach = r.range(1.78f, 2.64f) + .5f * radius;
            float width = radius * r.range(.37f, .62f);
            float bow = r.range(-.48f, .48f);
            int first = node(2, tree.nodes[2].pos - d * (.12f * width), width * 1.06f, root, 1);
            for (int j = 1; j <= 12; ++j) {
                float t = j / 12.f;
                float size = width * (1 - .94f * t) * (1 + .13f * std::sin(12 * t + i));
                Vec3 p = ground(d * (t * reach) + side * (bow * t + .12f * std::sin(10 * t) * gnarl));
                float h = p.z;
                for (size_t k = 0; k < blocks; ++k) {
                    for (auto q : out.meshes[k].positions) {
                        float dist = length(Vec2{p.x - q.x, p.y - q.y});
                        h = std::max(h, q.z + size * .44f - dist * dist / (.19f + size));
                    }
                }
                p.z = std::max(h, p.z + .64f * std::exp(-4.7f * t)) - .32f * smoothstep(.66f, 1, t);
                node(first + j - 1, p, size, root, 1);
            }
            wood(key, first, first + 12, 88, 8);
        }
    }

    void sagebrush() {
        Prototype p;
        p.name = "Sagebrush flowering shoot";
        auto stem = strands("Sagebrush twigs", ash, sage, Type::RoundBSpline);
        auto leaves = strands("Three-toothed leaves", sage_leaf, sage);
        auto seedheads = strands("Spent inflorescence", mat_id(B::DryGrass), sage);
        for (int i = 0; i < 12; ++i) {
            Rng r(seed.child("sage shoot", i));
            Vec3 dir = normalize(radial(golden * i) * r.uniform() + up);
            Vec3 tip = dir * r.range(.087f, .22f);
            Vec3 mid = tip * .49f + r.unit_sphere() * .015f;
            size_t start = stem.vertices.size();
            stem.add_strand({{}, {}, mid, tip, tip}, {.0027f, .0026f, .0017f, .0008f, .0005f});
            for (int j = 0; j < 35; ++j) {
                Vec3 side = Basis::from_normal(dir).to_world(radial(j * golden));
                float t = .39f + .61f * r.uniform();
                Vec3 foot = along(stem, start, 4, t);
                Vec3 axis = normalize(dir + side * r.range(.53f, 2.2f));
                Vec3 end = foot + axis * r.range(.015f, .029f);
                Vec3 across = normalize(cross(axis, dir));
                float tint = r.range(-.86f, .84f);
                leaves.add_strand({foot, end}, {.00054f, .0029f}, tint);
                for (int k = -1; k <= 1; ++k) {
                    Vec3 q = end + across * (.0017f * k);
                    leaves.add_strand({q - axis * .001f, q + axis * .003f}, {.0012f, .00064f}, tint);
                }
            }
            if (i % 5 == 0) {
                Vec3 end = tip + dir * r.range(.085f, .19f);
                seedheads.add_strand({tip, end}, {.00092f, .00031f});
                for (int j = 0; j < 22; ++j) {
                    Vec3 foot = lerp(tip, end, r.range(.26f, .98f));
                    seedheads.add_strand({foot, foot + up * .009f + r.unit_sphere() * .006f}, {.0005f, .0014f});
                }
            }
        }
        p.curves.push_back(std::move(stem));
        p.curves.push_back(std::move(leaves));
        p.curves.push_back(std::move(seedheads));
        auto id = prototype(std::move(p));
        auto canes = strands("Sagebrush stems", ash, sage, Type::RoundBSpline);
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("sagebrush", i);
            Rng r(key);
            Vec3 base = ground(radial(wind - 2.36f + i * 1.65f) * r.range(1.82f, 3.53f));
            float size = r.range(.68f, 1.14f) * (1 - env.burn_severity * .48f);
            for (int j = 0; j < 8; ++j) {
                Rng b(key.child("stem", j));
                Vec3 d = radial(golden * j + i) * b.range(.12f, .58f);
                Vec3 knee = base + (d * .51f + up * .24f) * size;
                Vec3 tip = base + (d + up * b.range(.38f, .72f)) * size;
                size_t start = canes.vertices.size();
                canes.add_strand({base - up * .09f, base, knee, tip, tip}, {.022f, .017f, .011f, .004f, .003f});
                for (int k = 0; k < 12; ++k) {
                    Vec3 side = radial(golden * k + j);
                    Vec3 p = along(canes, start, 4, b.range(.55f, 1));
                    Vec3 q = p + (side * b.range(.04f, .21f) + up * b.range(.06f, .26f)) * size;
                    canes.add_strand({p, p, (p + q) * .5f, q, q}, {.004f, .004f, .003f, .0017f, .001f});
                    InstanceState st;
                    st.tint_scale = Vec3{1.19f, .97f, 1.41f} * b.range(.76f, 1.21f);
                    out.instances[id].add(orient(q, up + side * b.range(.18f, 1), b.uniform() * kTwoPi, size),
                                          st);
                }
            }
        }
        out.curves.push_back(std::move(canes));
    }

    void apron() {
        Vec3 normal = normalize(cross(ground({1, 0, 0}), ground({0, 1, 0})));
        for (int i = 0; i < 6; ++i) {
            Seed key = seed.child("grus", i);
            Prototype p;
            p.name = "Granite chips";
            Mesh chip = rock(key, {1, .74f, .52f}, 1);
            if (i % 2) {
                chip.default_material = ochre;
                chip.vertex_albedo.clear();
            }
            p.meshes.push_back(std::move(chip));
            auto id = prototype(std::move(p));
            for (int j = 0; j < 1200; ++j) {
                Rng r(key.child("chip", j));
                Vec3 pos = ground(radial(r.uniform() * kTwoPi) * r.range(.54f, 4.6f));
                float size = .007f + .09f * std::pow(r.uniform(), 5);
                InstanceState st;
                st.tint_scale = Vec3(r.range(.54f, 1.14f));
                out.instances[id].add(orient(pos, normal, r.uniform() * kTwoPi, size), st);
            }
        }
        Prototype cast;
        cast.name = "Dry juniper cast";
        auto duff = strands("Fallen sprigs", rust, litter);
        for (int i = 0; i < 84; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 xy = r.disk() * .158f;
            Vec3 p{xy.x, xy.y, .001f}, d = radial(r.uniform() * kTwoPi) * r.range(.012f, .084f);
            Vec3 q = p + d * .54f + up * r.range(.001f, .009f);
            duff.add_strand({p, q, p + d}, {.0016f, .0013f, .00042f}, r.range(-.87f, .76f));
            duff.add_strand({q, q + d * .41f + cross(up, d) * .28f}, {.00094f, .00036f});
        }
        cast.curves.push_back(std::move(duff));
        auto id = prototype(std::move(cast));
        for (int i = 0; i < 760; ++i) {
            Rng r(seed.child("litter", i));
            Vec3 p = ground(radial(r.uniform() * kTwoPi) * r.range(.56f, 2.86f));
            InstanceState st;
            st.tint_scale = Vec3(r.range(.38f, 1.13f));
            out.instances[id].add(orient(p, normal, r.uniform() * kTwoPi, r.range(.64f, 1.16f)), st);
        }
        auto straw = strands("Bunchgrass", mat_id(B::DryGrass), grass);
        for (int i = 0; i < 108; ++i) {
            Seed key = seed.child("tussock", i);
            Rng r(key);
            Vec3 base = ground(radial(r.uniform() * kTwoPi) * r.range(1.68f, 5.27f));
            float size = r.range(.14f, .48f) * (1 - env.burn_severity * .82f);
            Vec3 breeze = radial(wind) * (size * r.range(.02f, .27f));
            int blades = r.range_int(83, 203);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("culm", j));
                Vec3 d = radial(b.uniform() * kTwoPi);
                float t = b.uniform();
                Vec3 p = ground(base + d * (t * size * .22f)) - up * .009f;
                Vec3 rise = up * (size * b.range(.54f, 1.18f));
                Vec3 lean = breeze + d * (t * size * b.range(.31f, .86f)) - rise * (t * t * .86f);
                straw.add_strand(
                    {p, p + rise * .45f + lean * .13f, p + rise * .81f + lean * .53f, p + rise + lean},
                    {.0012f, .001f, .00078f, .0001f}, b.range(-.89f, .52f));
            }
        }
        out.curves.push_back(std::move(straw));
    }

    void grow() {
        for (int i = 0; i < variants; ++i)
            spray(seed.child("spray", i), i);
        outcrop();
        size_t blocks = out.meshes.size();
        crown();
        roots(blocks);
        snowpack();
        fine_wood();
        out.curves.push_back(std::move(peel));
        out.curves.push_back(std::move(checks));
        out.curves.push_back(std::move(tufts));
        out.skeletons.push_back(std::move(tree));
        sagebrush();
        apron();
        for (auto& m : out.meshes) {
            m.vertex_albedo.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
        }
        auto compact = [](CurveSet& c) {
            c.vertices.shrink_to_fit();
            c.indices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        };
        for (auto& c : out.curves)
            compact(c);
        for (auto& p : out.prototypes)
            for (auto& c : p.curves)
                compact(c);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "western_juniper";
    out.category = "vegetation.tree";
    Juniper(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("western_juniper", "vegetation.tree",
                    "Western juniper (Juniperus occidentalis) and big sagebrush on fractured granite", generate)
