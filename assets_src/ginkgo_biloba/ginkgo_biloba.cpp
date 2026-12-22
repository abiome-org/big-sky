#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Vec3 flat(Vec3 v) { return normalize(Vec3{v.x, v.y, 0}); }

// Local +Z follows the shoot and +X turns towards the light.
Mat4 orient(Vec3 p, Vec3 axis, Vec3 light, float scale) {
    Vec3 z = normalize(axis);
    Vec3 y = normalize(cross(z, light));
    return Mat4::from_basis(cross(y, z) * scale, y * scale, z * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mesh surface(const char* name, MaterialId mat, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    m.double_sided = true;
    return m;
}

// Relief along the surface normal in metres, with the pigment it exposes.
struct Bark {
    float lift = 0, open = 1;
    Vec3 rgb;
    float nir = .2f;
};

template <class G> void compact(G& geometry) {
    for (auto& c : geometry.curves) {
        c.vertices.shrink_to_fit();
        c.indices.shrink_to_fit();
        c.vertex_v.shrink_to_fit();
        c.vertex_tints.shrink_to_fit();
    }
    for (auto& m : geometry.meshes) {
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
    }
}

struct Ginkgo {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    std::vector<float> reach;
    PartId trunk = out.register_part("Corky bole", "tree.trunk");
    PartId roots = out.register_part("Root collar", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId twigs = out.register_part("Spur shoots", "tree.twig");
    PartId leaves = out.register_part("Fan leaves", "tree.foliage");
    PartId litter = out.register_part("Fallen fans", "ground.litter");
    PartId soil = out.register_part("Tree pit soil", "ground.soil");
    PartId sett = out.register_part("Granite pit edging", "ground.curb");
    PartId walk = out.register_part("Sidewalk slabs", "ground.sidewalk");
    PartId weeds = out.register_part("Pit weeds", "ground.grass");
    MaterialId bark, twig, live, fresh, vein, shed, loam, flag;
    float height, radius, spread, phase, leafing, gold;
    std::array<Vec3, 6> toes;
    static constexpr float pit = .92f;

    Ginkgo(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(18.5f, 21.f) * (.60f + .58f * env.age)), 4, 34);
        float dbh = height * r.range(.029f, .034f);
        radius = .5f * clampf(params.get_float("dbh", dbh), .06f, 1.3f);
        spread = clampf(params.get_float("spread", height * r.range(.50f, .57f)), 2, 24);
        phase = r.uniform() * kTwoPi;
        for (int i = 0; i < int(toes.size()); ++i)
            toes[i] = radial(phase + kTwoPi * i / toes.size() + r.range(-.3f, .3f));
        // The crown turns butter gold as one and then drops within days.
        leafing = smoothstep(.18f, .31f, env.season) * (1 - .985f * smoothstep(.81f, .90f, env.season));
        gold = smoothstep(.62f, .735f, env.season);
        tree.name = "Ginkgo biloba";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Ginkgo cork";
        m.reflectance = spectrum({.112f, .095f, .074f}, .26f);
        m.roughness = .94f;
        m.bump_scale = 80;
        m.bump_strength = .7f;
        // Weathered cork scatters broadly even when damp.
        m.ior = 1.36f;
        m.coat_roughness = .86f;
        m.weathering_tint = {.044f, .039f, .030f};
        m.density_kg_m3 = 455;
        bark = lib.register_material(m);
        m.name = "Ginkgo spur wood";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.150f, .122f, .088f}, .31f);
        m.bump_strength = .2f;
        twig = lib.register_material(m);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .66f;
        leaf.coat_weight = .07f;
        leaf.coat_roughness = .45f;
        leaf.ior = 1.36f;
        leaf.bump_scale = 210;
        leaf.bump_strength = .06f;
        leaf.weathering_tint = {.10f, .09f, .035f};
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            return lib.register_material(leaf);
        };
        live = pigment("Ginkgo fan", lerp({.066f, .112f, .030f}, {.50f, .335f, .022f}, gold),
                       lerp({.048f, .096f, .012f}, {.34f, .215f, .008f}, gold), .52f, .40f);
        fresh = pigment("Ginkgo sunlit fan", lerp({.090f, .143f, .034f}, {.57f, .405f, .030f}, gold),
                        lerp({.068f, .124f, .015f}, {.37f, .250f, .010f}, gold), .53f, .41f);
        vein = pigment("Ginkgo petiole", lerp({.15f, .20f, .06f}, {.46f, .33f, .06f}, gold), {.05f, .07f, .015f}, .5f, .25f);
        leaf.coat_weight = 0;
        shed = pigment("Fallen ginkgo fan", lerp({.23f, .16f, .055f}, {.50f, .33f, .032f}, gold), {.12f, .075f, .010f}, .46f, .25f);

        auto earth = lib.get(mat_id(B::DampSoil));
        earth.name = "Compacted pit soil";
        earth.reflectance = spectrum({.064f, .047f, .032f}, .118f);
        earth.roughness = .95f;
        earth.bump_scale = 46;
        loam = lib.register_material(earth);
        auto slab = lib.get(mat_id(B::WeatheredConcrete));
        slab.name = "Street-worn concrete flag";
        slab.reflectance = spectrum({.148f, .136f, .114f}, .185f);
        flag = lib.register_material(slab);
    }

    Vec3 flare(Vec3 normal, float z) const {
        Vec3 h = flat(normal);
        float lobe = 0;
        for (Vec3 t : toes) lobe += std::pow(saturate(dot(h, t)), 12.f);
        float foot = 1 - smoothstep(-.1f, 2.2f * radius + .35f, z);
        return h * (radius * (foot * foot * (.13f + .48f * lobe) + .06f * gradient_noise(h * 2.6f + up * (.9f * z))));
    }

    // Soft cork splits into long lens-shaped furrows. Rounded ridges merge at
    // their ends and weather to ash grey over a warmer, darker cleft.
    Bark periderm(Vec3 p, Vec3, Vec3 around, float along, float w, Vec3 offset) const {
        Vec3 q = around * (w * 13.5f) + up * (along * 1.75f) + offset;
        q += cross(up, around) * (.65f * fbm(q * .7f, 3));
        float weave = gradient_noise(q) + .22f * gradient_noise(q * 2.3f);
        float cleft = 1 - smoothstep(.02f, .27f, std::abs(weave));
        float minor = 1 - smoothstep(.0f, .12f, std::abs(gradient_noise(q * Vec3{2.4f, 2.4f, 2.1f} + Vec3(5.1f))));
        float fibre = fbm(around * (w * 70) + up * (along * 6) + offset, 3);
        float cross_crack = 1 - smoothstep(0, .10f, std::abs(gradient_noise(around * (w * 14) + up * (along * 19) + offset)));
        float age = smoothstep(.025f, .13f, w);
        float open = saturate(1 - .92f * cleft - .32f * minor * (1 - cleft) - .16f * cross_crack + .10f * fibre);
        Bark b;
        b.lift = lerpf(.0012f, std::min(.027f, .095f * w), age) * (open - .66f + .24f * fibre);
        b.open = lerpf(.8f + .2f * open, open, age);
        Vec3 crest = lerp({.150f, .133f, .108f}, {.092f, .075f, .056f}, saturate(.42f + 1.3f * fibre + .5f * gradient_noise(q * .6f)));
        b.rgb = lerp({.034f, .022f, .014f}, crest, b.open);
        float low = 1 - smoothstep(.1f, 1.6f, p.z);
        b.rgb = b.rgb * (1 - .30f * low * (.6f + gradient_noise(p * 3)));
        b.nir = lerpf(.12f, .29f, open);
        return b;
    }

    int node(int parent, Vec3 p, PartId part, uint8_t order, float r = 0) {
        return tree.add_node({p, r, parent, bark, part, order, env.age});
    }

    // Lay a crooked axis from an existing node to a target. Its girth is
    // assigned later from the wood it carries.
    int sweep(Seed key, int from, Vec3 target, float arch, float sway, int steps, uint8_t order) {
        Rng r(key);
        Vec3 a = tree.nodes[from].pos, span = target - a;
        Vec3 side = normalize(cross(up, span));
        float len = length(span), bend = r.range(-1, 1) * sway, turn = r.uniform() * kTwoPi;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps, bow = std::sin(kPi * t);
            Vec3 p = a + span * t + (up * (arch * bow) + side * (bend * bow + .4f * sway * bow * std::sin(8 * t + turn))
                                     + r.unit_sphere() * (.22f * sway * bow)) * len;
            from = node(from, p, limbs, order);
        }
        return from;
    }

    // Space colonization. Each pocket of light draws the nearest shoot and is
    // used up once a shoot arrives, so forks keep clear of one another.
    void colonize(Seed key, int first, std::vector<Vec3> light, float step, float kill, Vec3 tropism, float wander) {
        std::vector<int> nearest(light.size(), first);
        std::vector<float> gap(light.size(), 1e9f);
        std::vector<std::vector<int>> shoots;
        size_t fresh = first;
        for (int round = 0; round < 400 && !light.empty(); ++round) {
            size_t count = tree.nodes.size();
            shoots.resize(count);
            std::vector<Vec3> pull(count);
            size_t keep = 0;
            for (size_t i = 0; i < light.size(); ++i) {
                for (size_t n = fresh; n < count; ++n) {
                    float d = length_sq(tree.nodes[n].pos - light[i]);
                    if (d < gap[i]) gap[i] = d, nearest[i] = int(n);
                }
                if (gap[i] < kill * kill) continue;
                pull[nearest[i]] += normalize(light[i] - tree.nodes[nearest[i]].pos);
                light[keep] = light[i];
                gap[keep] = gap[i];
                nearest[keep++] = nearest[i];
            }
            light.resize(keep);
            fresh = count;
            for (size_t n = first; n < count; ++n) {
                if (length_sq(pull[n]) < 1e-6f || shoots[n].size() > 2) continue;
                Rng r(key.child("bud", n * 512 + round));
                Vec3 p = tree.nodes[n].pos;
                Vec3 heading = normalize(p - tree.nodes[tree.nodes[n].parent].pos);
                Vec3 dir = normalize(normalize(pull[n]) + heading * .45f + tropism + r.unit_sphere() * wander);
                Vec3 q = p + dir * step;
                bool crowded = std::any_of(shoots[n].begin(), shoots[n].end(), [&](int s) {
                    return length(tree.nodes[s].pos - q) < .55f * step;
                });
                if (crowded) continue;
                shoots[n].push_back(node(int(n), q, limbs, 3));
            }
            if (tree.nodes.size() == count) break;
        }
    }

    // da Vinci's rule from the tips down, remapped so that the bole keeps its
    // measured girth while the outermost wood stays pencil thin.
    void thicken(float tip) {
        size_t n = tree.nodes.size();
        std::vector<float> load(n);
        reach.assign(n, 0);
        for (size_t i = n; i-- > 1;) {
            auto& a = tree.nodes[i];
            if (a.part == roots) continue;
            if (load[i] == 0) load[i] = 1;
            load[a.parent] += load[i];
            reach[a.parent] = std::max(reach[a.parent], reach[i] + length(a.pos - tree.nodes[a.parent].pos));
        }
        float power = std::log(radius / tip) / std::log(load[0]);
        for (size_t i = 0; i < n; ++i)
            if (tree.nodes[i].part != roots)
                tree.nodes[i].radius = tip * std::pow(load[i], power);
    }

    // One continuous tube with bark relief. Coordinates run around the axis and
    // along its arc length so the grain turns with every elbow.
    void limb(Seed key, const std::vector<int>& chain, float girth, float facet) {
        TubeGraph path;
        std::vector<float> along;
        for (int id : chain) {
            auto n = tree.nodes[id];
            n.parent = int(path.nodes.size()) - 1;
            if (n.parent < 0) n.radius = girth;
            along.push_back(n.parent < 0 ? 0 : along.back() + length(n.pos - path.nodes.back().pos));
            path.add_node(n);
        }
        bool bole = chain.front() == 0;
        PartId part = path.nodes.back().part;
        if (bole) part = trunk;
        TubeMeshOptions o;
        o.radial_segments_base = std::clamp(int(kTwoPi * girth / facet), 9, 720);
        o.radial_segments_min = 7;
        o.subdivisions_per_segment = std::clamp(int(along.back() / (chain.size() - 1) / ((bole ? 1.6f : 2.4f) * facet)), 1, 60);
        Mesh m = geom_ops::mesh_tube_graph(path, o, key);
        m.name = out.parts[part].name;
        m.default_part = part;
        m.default_material = bark;
        m.face_parts = {};
        m.face_materials = {};
        m.tangents = {};
        m.vertex_albedo.resize(m.positions.size());
        Vec3 offset = Rng(key).unit_sphere() * 23;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec3 normal = m.normals[i];
            Vec2 uv = m.uvs[i];
            size_t k = std::upper_bound(along.begin(), along.end() - 1, uv.y) - along.begin();
            k = std::max<size_t>(k, 1);
            float w = lerpf(path.nodes[k - 1].radius, path.nodes[k].radius,
                            saturate((uv.y - along[k - 1]) / std::max(1e-5f, along[k] - along[k - 1])));
            if (bole) p += flare(normal, p.z);
            Bark b = periderm(p, normal, radial(uv.x == 1 ? 0 : kTwoPi * uv.x), uv.y, w, offset);
            p += normal * b.lift;
            float low = 1 - smoothstep(.03f, .6f, p.z);
            float char_line = height * env.burn_severity * (.35f + .5f * value_noise(p * Vec3{2, 2, .6f}));
            float soot = env.burn_severity > 0 ? 1 - smoothstep(.7f * char_line, char_line, p.z) : 0;
            m.vertex_albedo[i] = {lerp(b.rgb * (1 - .30f * low * (.6f + env.moisture)), {.013f, .011f, .010f}, soot), lerpf(b.nir, .025f, soot)};
            auto& a = m.attrs[i];
            a.ao = b.open;
            a.curvature = b.open - .7f;
            a.height_above_ground = p.z;
            a.sky_exposure = .35f + .45f * saturate(normal.z);
            a.drip_factor = .3f * (1 - b.open);
            a.moisture = env.moisture * (.10f * low + .15f * (1 - b.open));
            a.wear = .5f * env.weathering * (1 - b.open);
            a.color_jitter = clampf(1.7f * fbm(p * 5 + offset, 3), -1, 1);
        }
        geom_ops::compute_normals(m);
        for (size_t i = 0, start = 0; i < m.uvs.size(); ++i) {
            if (m.uvs[i].x == 0) start = i;
            if (m.uvs[i].x == 1) m.normals[i] = m.normals[start] = normalize(m.normals[i] + m.normals[start]);
        }
        m.uvs = {};
        out.meshes.push_back(std::move(m));
    }

    // Follow the thickest daughter at every fork. Fine axes share one mesh.
    void wood(float fine, float facet) {
        size_t n = tree.nodes.size();
        std::vector<int> next(n, -1);
        for (size_t i = 1; i < n; ++i) {
            const auto& a = tree.nodes[i];
            if (a.part == roots && tree.nodes[a.parent].part != roots) continue;
            int& best = next[a.parent];
            if (best < 0 || a.radius > tree.nodes[best].radius) best = int(i);
        }
        TubeGraph thin;
        for (size_t i = 1; i < n; ++i) {
            int parent = tree.nodes[i].parent;
            if (next[parent] == int(i) && parent) continue;
            std::vector<int> chain{parent};
            for (int id = int(i); id >= 0; id = next[id]) chain.push_back(id);
            float girth = parent ? std::min(tree.nodes[parent].radius, tree.nodes[i].radius * 1.3f) : tree.nodes[0].radius;
            if (girth > fine) {
                limb(seed.child("limb", i), chain, girth,
                     facet * (parent ? clampf(1.15f * std::sqrt(radius / girth), 1, 2.6f) : 1));
                continue;
            }
            int last = -1;
            for (int id : chain) {
                auto a = tree.nodes[id];
                a.parent = last;
                a.material = a.radius < .3f * fine ? twig : bark;
                if (last < 0) a.radius = girth;
                last = thin.add_node(a);
            }
        }
        TubeMeshOptions o;
        o.radial_segments_base = 8;
        o.radial_segments_min = 4;
        o.subdivisions_per_segment = 1;
        o.bark_ridge_depth = .06f;
        o.bark_ridge_freq = 5;
        Mesh m = geom_ops::mesh_tube_graph(thin, o, seed.child("fine wood"));
        m.name = "Branchlets";
        m.default_part = limbs;
        m.default_material = bark;
        m.uvs = {};
        m.tangents = {};
        m.face_parts = {};
        out.meshes.push_back(std::move(m));
    }

    uint32_t prototype(Prototype p) {
        compact(p);
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void buttresses(float length_scale, float girth_scale, float surface_depth) {
        int collar = 1;
        while (tree.nodes[collar].pos.z < .9f * radius) ++collar;
        for (int i = 0; i < int(toes.size()); ++i) {
            Seed key = seed.child("toe", i);
            Rng r(key);
            Vec3 across = cross(up, toes[i]);
            float len = radius * length_scale * r.range(.75f, 1.25f), girth = radius * girth_scale * r.range(.75f, 1.2f);
            float bend = r.range(-.4f, .4f), wave = r.uniform() * kTwoPi;
            int last = collar;
            for (int j = 1; j <= 10; ++j) {
                float t = j / 10.f;
                Vec3 p = toes[i] * (len * t) + across * (len * (bend * t * t + .05f * std::sin(7 * t + wave)));
                p.z = .85f * radius * std::exp(-5 * t) - surface_depth * girth - .30f * t * t * t;
                last = node(last, p, roots, 1, girth * (1 - .85f * t));
            }
        }
    }

    // Vertical bole through `steps` nodes, with a slight lean and sweep.
    int bole(float top, Vec3 lean, float sway, int steps) {
        int last = node(-1, {0, 0, -.55f}, trunk, 0);
        for (int i = 1; i <= steps; ++i) {
            float z = lerpf(-.55f, top, float(i) / steps), t = saturate(z / top);
            Vec3 drift = radial(phase + 4.2f * t) * (sway * t * (1.2f - t));
            last = node(last, up * z + lean * (t * z / top) + drift, trunk, 0);
        }
        return last;
    }

    int at(float z) const {
        int best = 0;
        for (int i = 0; i < int(tree.nodes.size()) && tree.nodes[i].order == 0; ++i)
            if (tree.nodes[i].pos.z <= z) best = i;
        return best;
    }

    void framework() {
        Vec3 lean = radial(phase + 2) * (height * (.010f + .05f * env.wind_damage));
        bole(.95f * height, lean, .014f * height, 42);
        int crown = int(tree.nodes.size());
        std::vector<Vec3> light;
        Vec3 offset = Rng(seed.child("gaps")).unit_sphere() * 17;
        // Foliage sleeves each limb instead of closing into one canopy, which
        // leaves tall slots of sky between neighbours.
        auto sleeve = [&](Seed key, int tip, int nodes, float wide, int count) {
            for (int i = 0; i < count; ++i) {
                Rng r(key.child("light", i));
                float t = r.range(.22f, 1.f) * (nodes - 1);
                int k = tip - nodes + 1 + int(t);
                Vec3 a = tree.nodes[k].pos, b = tree.nodes[std::min(k + 1, tip)].pos;
                float taper = 1.05f - .75f * std::pow(t / (nodes - 1), 2.2f);
                Vec3 stray = r.unit_sphere();
                Vec3 p = lerp(a, b, t - int(t)) + stray * (wide * taper * std::cbrt(r.uniform()));
                float loss = env.wind_damage * smoothstep(-.2f, .7f, dot(flat(p), radial(phase)));
                if (fbm(p * (9 / height) + offset, 2) > -.16f && !r.chance(.7f * loss)) light.push_back(p);
            }
        };
        int count = int(27 * clampf(height / 19, .6f, 1.25f));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("limb", i);
            Rng r(key);
            float t = (i + r.range(-.4f, .4f) + .5f) / count;
            float z = lerpf(.185f, .86f, t) * height;
            Vec3 dir = radial(phase + i * golden_angle + r.range(-.45f, .45f)), side = cross(up, dir);
            // Widest a third of the way up. Every few limbs one bolts well past
            // the rest and gives the tree its ragged outline.
            float profile = std::pow(saturate(t / .16f + .45f), .7f) * (1 - .80f * std::pow(t, 1.15f));
            float vigour = r.chance(.24f) ? r.range(1.12f, 1.36f) : r.range(.58f, 1.02f);
            float run = .55f * spread * profile * vigour;
            float rise = run * r.range(.55f, 1.10f) + .035f * height * vigour;
            int from = at(z);
            Vec3 foot = tree.nodes[from].pos, end = foot + dir * run + up * rise;
            end.z = std::min(end.z, .97f * height);
            constexpr int steps = 12;
            int tip = sweep(key, from, end, -.075f, .055f, steps, 1);
            sleeve(key, tip, steps, .037f * height, int(13 + 54 * run / (.5f * spread)));
            int forks = r.range_int(2, 4);
            for (int j = 0; j < forks; ++j) {
                int joint = tip - steps + 4 + j * 2;
                float sign = (i + j) % 2 ? 1.f : -1.f;
                float len = run * r.range(.30f, .62f) + .02f * height;
                Vec3 d = dir * r.range(.3f, .9f);
                d += side * (sign * r.range(.5f, 1.f));
                d = normalize(d + up * r.range(.45f, 1.2f));
                Seed fork = key.child("fork", j);
                Vec3 target = tree.nodes[joint].pos + d * len;
                target.z = std::min(target.z, .97f * height);
                int fork_tip = sweep(fork, joint, target, -.05f, .06f, 7, 2);
                sleeve(fork, fork_tip, 7, .030f * height, int(7 + 44 * len / (.5f * spread)));
            }
        }
        int top = at(.95f * height);
        for (int i = 0; i < 60; ++i) {
            Rng r(seed.child("summit", i));
            Vec3 p = tree.nodes[top].pos + up * (height * r.range(-.16f, .06f));
            light.push_back(p + r.unit_sphere() * (.042f * height));
        }
        for (int i = 0; i < 3; ++i) {
            Rng r(seed.child("leader", i));
            Vec3 dir = radial(phase + 2.1f * i);
            sweep(seed.child("leader", i), top - 2 * i, tree.nodes[top - 2 * i].pos + (up + dir * r.range(.2f, .5f)) * (.055f * height), 0, .04f, 4, 2);
        }
        float step = .0165f * height;
        colonize(seed.child("shoots"), crown, std::move(light), step, 1.05f * step, up * (.32f - .3f * env.snow_load), .20f);
        thicken(.0052f);
        for (auto& a : tree.nodes)
            if (a.order == 0) a.radius = std::max(a.radius, radius * std::pow(saturate(1 - a.pos.z / height), .80f));
        buttresses(2.9f, .34f, .30f);
        wood(.045f, .0088f);
    }

    // A wedge of dichotomous veins from the petiole tip, notched in the middle
    // and scalloped along the outer rim.
    void fan(Mesh& m, Rng& r, Vec3 foot, Vec3 axis, Vec3 light, float size, float tint) {
        Vec3 side = normalize(cross(light, axis)), n = cross(axis, side);
        float half = r.range(.82f, 1.22f), notch = r.chance(.75f) ? r.range(.22f, .55f) : .06f;
        float cup = r.range(-.10f, .30f), roll = r.range(-.25f, .25f), wave = r.uniform() * kTwoPi;
        constexpr int cells = 12;
        uint32_t base = m.positions.size();
        for (int ring = 0; ring < 3; ++ring)
            for (int i = 0; i <= cells; ++i) {
                float u = 2.f * i / cells - 1, a = u * half;
                float rim = 1 - notch * std::exp(-std::pow(u / .10f, 2.f)) - .13f * u * u + .035f * std::sin(9 * a + wave) + (i % 2 ? .018f : -.018f);
                float s = ring == 0 ? .05f : ring == 1 ? .56f : rim;
                float x = std::sin(a) * s, y = std::cos(a) * s;
                float z = cup * (x * x + .35f * y * y) + roll * x * y + (i % 2 ? .014f : -.014f) * s + .05f * s * s * std::sin(3.4f * a + wave);
                m.positions.push_back(foot + (side * x + axis * y - n * z) * size);
                m.uvs.push_back({.5f + .5f * u, s});
                SurfaceAttrs at;
                at.color_jitter = clampf(tint + .28f * (s - .4f) + (i % 2 ? .10f : -.10f), -1, 1);
                at.sky_exposure = .8f;
                m.attrs.push_back(at);
                if (!ring || !i) continue;
                uint32_t k = base + ring * (cells + 1) + i, below = k - cells - 1;
                m.indices.insert(m.indices.end(), {below - 1, below, k, below - 1, k, k - 1});
            }
    }

    // Stiff long shoot studded with peg-like spurs. Each spur holds a rosette
    // of fans on long petioles.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Ginkgo shoot " + std::to_string(variant);
        auto wood_curves = strands("Spur shoots", twig, twigs, Type::RoundBSpline);
        auto stalks = strands("Petioles", vein, leaves);
        Mesh fans = surface("Fans", live, leaves), pale = surface("Sunlit fans", fresh, leaves);
        auto rosette = [&](Seed spur_key, Vec3 at, Vec3 axis, int count) {
            for (int i = 0; i < count; ++i) {
                Rng g(spur_key.child("leaf", i));
                if (!g.chance(leafing)) continue;
                Vec3 side = Basis::from_normal(axis).to_world(radial(i * golden_angle + g.range(-.3f, .3f)));
                Vec3 dir = normalize(side + axis * g.range(.25f, .95f) + Vec3{.25f, 0, 0});
                float size = g.range(.043f, .066f) * (.55f + .45f * leafing);
                float stalk = size * g.range(.75f, 1.20f);
                Vec3 mid = at + dir * (.55f * stalk);
                Vec3 end = mid + normalize(dir - Vec3{g.range(.05f, .55f), 0, 0}) * (.45f * stalk);
                stalks.add_strand({at, mid, end}, {.0009f, .0007f, .0007f}, g.range(-.4f, .5f));
                Vec3 blade = normalize(end - mid - Vec3{g.range(.0f, .6f) * stalk, 0, 0});
                Vec3 light = normalize(Vec3{1, 0, 0} + side * .35f + g.unit_sphere() * .55f);
                float tint = g.range(-.8f, .75f);
                fan(g.chance(.30f) ? pale : fans, g, end, blade, light, size, tint);
            }
        };
        auto shoot = [&](Seed shoot_key, Vec3 base, Vec3 axis, float len, float girth, int spurs) {
            Rng g(shoot_key);
            Vec3 mid = base + axis * (.5f * len) + g.unit_sphere() * (.035f * len);
            Vec3 end = mid + normalize(axis + Vec3{.10f, 0, 0}) * (.5f * len);
            wood_curves.add_strand({base, lerp(base, mid, .5f), mid, lerp(mid, end, .5f), end}, {girth, .9f * girth, .75f * girth, .6f * girth, .0016f}, g.range(-.4f, .4f));
            float roll = g.uniform() * kTwoPi;
            for (int i = 0; i < spurs; ++i) {
                Rng b(shoot_key.child("spur", i));
                float t = (i + b.range(.2f, .8f)) / spurs;
                Vec3 foot = t < .5f ? lerp(base, mid, 2 * t) : lerp(mid, end, 2 * t - 1);
                Vec3 side = normalize(Basis::from_normal(axis).to_world(radial(roll + i * golden_angle)) + axis * .35f);
                Vec3 knob = foot + side * b.range(.010f, .028f);
                wood_curves.add_strand({foot, lerp(foot, knob, .5f), knob}, {.0030f, .0027f, .0031f}, b.range(-.5f, .3f));
                rosette(shoot_key.child("rosette", i), knob, side, b.range_int(4, 6));
            }
            rosette(shoot_key.child("tip"), end, normalize(end - mid), 5);
            return mid;
        };
        float len = r.range(.36f, .52f);
        Vec3 fork = shoot(key.child("axis"), {}, normalize(Vec3{.08f, 0, 1}), len, .0056f, 8);
        for (int j = 0; j < 2; ++j) {
            Seed side = key.child("lateral", j);
            Rng g(side);
            Vec3 dir = radial(kPi * j + g.range(-.7f, .7f));
            dir = normalize(dir + up * g.range(.5f, 1.1f));
            shoot(side, j ? fork : fork * .55f, dir, len * g.range(.45f, .75f), .0040f, 5);
        }
        for (Mesh* m : {&fans, &pale}) {
            if (m->empty()) continue;
            geom_ops::compute_normals(*m);
            p.meshes.push_back(std::move(*m));
        }
        for (CurveSet* c : {&wood_curves, &stalks})
            if (!c->empty()) p.curves.push_back(std::move(*c));
        prototype(std::move(p));
    }

    void canopy(int variants) {
        for (size_t i = 1; i < tree.nodes.size(); ++i) {
            const auto& a = tree.nodes[i];
            if (a.order == 0 || a.part == roots || a.radius > .055f) continue;
            Seed key = seed.child("canopy", i);
            Rng r(key);
            float level = a.pos.z / height;
            if (r.chance(saturate(1.7f * env.burn_severity - level)) || r.chance(.3f * env.wind_damage)) continue;
            bool end = reach[i] == 0;
            // Spurs persist on wood of any age, so inner limbs stay clothed.
            int count = end ? 1 : (r.chance(a.order == 3 ? .85f : .95f) ? 1 : 0) + (a.order < 3);
            Vec3 along = normalize(a.pos - tree.nodes[a.parent].pos);
            for (int j = 0; j < count; ++j) {
                Vec3 dir = end ? along : normalize(along * .55f + r.unit_sphere() + up * .35f);
                dir = normalize(dir + up * (.22f - .5f * env.snow_load));
                InstanceState st;
                st.instance_id = uint32_t(key.value + j);
                float sun = r.range(.84f, 1.14f), warm = r.range(-.08f, .10f) * (1 - .6f * gold);
                st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
                st.scorch = .5f * env.burn_severity * (1 - level);
                int variant = r.range_int(0, variants - 1);
                Vec3 light = up + r.unit_sphere() * .5f;
                float scale = r.range(.85f, 1.25f) * clampf(height / 19, .7f, 1.15f);
                Vec3 p = a.pos + r.unit_sphere() * (j * .4f * a.radius);
                out.instances[variant].add(orient(p, dir, light, scale), st);
            }
        }
    }

    void finish(float density) {
        double volume = 0;
        for (const auto& a : tree.nodes)
            if (a.parent >= 0) volume += kPi * a.radius * a.radius * length(a.pos - tree.nodes[a.parent].pos);
        out.estimated_mass_kg = 1.1 * density * volume;
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
        compact(out);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }

    // Trodden soil inside the pit, humped where the root collar has lifted it.
    float bedding(float x, float y) const {
        Vec3 q{x, y, 0};
        float hump = .085f * std::exp(-dot(q, q) / (.30f + 2 * radius * radius));
        return .012f + hump + .018f * fbm(q * 3.4f, 4) + .006f * gradient_noise(q * 31);
    }

    float verge(float x, float y) const {
        Vec3 q{x, y, 0};
        float d = std::max(std::abs(x), std::abs(y)) - pit - 1.27f;
        float bank = std::exp(-std::pow((d - .10f) / .30f, 2.f));
        return -.035f + .098f * bank * (.95f + .75f * fbm(q * 2.3f + up * phase, 4)) + .006f * gradient_noise(q * 33);
    }

    Vec3 settle(Rng& r, float extent) const {
        float a = r.uniform() * kTwoPi;
        float d = 1.15f * radius + (extent - radius) * std::pow(r.uniform(), .62f);
        d *= 1 + .5f * gradient_noise(radial(a) * 2.2f + up * phase);
        Vec3 p = radial(a) * d;
        float rim = std::max(std::abs(p.x), std::abs(p.y));
        p.z = rim < pit ? bedding(p.x, p.y) : rim < pit + 1.18f ? .062f : verge(p.x, p.y) + .001f;
        return p;
    }

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_camera_dist = 1.9f * height;
        h.preferred_target_z = .49f * height;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material;
        h.accent_radius = std::min(8.f, .7f * spread);
        h.grass_density = .5f;
        constexpr float slab = 1.05f, edging = .11f;
        float paved = pit + 2 * edging + slab;
        CutoutVolume pad;
        pad.half_extents = {paved, paved, 1};
        pad.blend_width = 1.2f;
        out.cutouts.push_back(pad);

        Mesh m = surface("Pit soil", loam, soil);
        m.double_sided = false;
        constexpr int grid = 90;
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                float x = (pit + .05f) * (2.f * i / grid - 1), y = (pit + .05f) * (2.f * j / grid - 1);
                uint32_t k = m.positions.size();
                m.positions.push_back({x, y, bedding(x, y)});
                SurfaceAttrs a;
                a.height_above_ground = .2f;
                a.color_jitter = clampf(2.4f * fbm(Vec3{x, y, 0} * 7, 4), -1, 1);
                a.moisture = .6f * env.moisture;
                m.attrs.push_back(a);
                if (i && j) m.indices.insert(m.indices.end(), {k - grid - 2, k - grid - 1, k, k, k - 1, k - grid - 2});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // One course of granite setts, each a little out of line.
        Mesh curb = surface("Granite setts", mat_id(B::SierraGranite), sett);
        curb.double_sided = false;
        int per_side = 10;
        float pitch = 2 * (pit + edging) / per_side;
        for (int s = 0; s < 4; ++s)
            for (int i = 0; i < per_side; ++i) {
                Rng r(seed.child("sett", s * 32 + i));
                float along = -pit - edging + pitch * (i + .5f) + (s % 2 ? .5f : -.5f) * edging;
                float half = .5f * pitch - .006f, yaw = r.range(-.03f, .03f), tilt = r.range(-.035f, .035f), z = r.range(-.006f, .008f);
                Mesh block = geom_ops::make_beveled_box({half, .5f * edging - .004f, .10f}, .012f, mat_id(B::SierraGranite), sett);
                Mat4 xf = Mat4::rotation_z(s * kHalfPi) * Mat4::translation({along, pit + .5f * edging, -.03f + z}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt);
                geom_ops::append_mesh(curb, block, xf, r.range(-.7f, .7f));
            }
        out.meshes.push_back(std::move(curb));

        // Broom-finished flags. The ones nearest the bole ride up on its roots.
        Mesh flags = surface("Sidewalk flags", flag, walk);
        flags.double_sided = false;
        float inner = pit + 1.2f * edging, wide = 2 * paved / 4;
        for (int s = 0; s < 4; ++s)
            for (int i = 0; i < 3; ++i) {
                Rng r(seed.child("flag", s * 8 + i));
                float x0 = -paved + i * wide, joint = .006f + r.range(0, .003f), dz = r.range(-.004f, .004f);
                float heave = r.range(.0f, .014f);
                float depth = paved - inner;
                // Each run of three turns the corner into the next.
                float x1 = i == 2 ? inner : x0 + wide;
                Mesh plate = geom_ops::make_beveled_box({.5f * (x1 - x0) - joint, .5f * depth - joint, .07f}, .008f, flag, walk);
                Mat4 xf = Mat4::rotation_z(s * kHalfPi) * Mat4::translation({.5f * (x0 + x1), inner + .5f * depth, -.012f + dz + heave})
                        * Mat4::rotation_x(1.4f * heave);
                geom_ops::append_mesh(flags, plate, xf, r.range(-.6f, .5f));
            }
        out.meshes.push_back(std::move(flags));

        // Windblown soil laps over the outer edge and fades into the site.
        Mesh lap = surface("Soil verge", mat_id(B::SierraSoil), soil);
        lap.double_sided = false;
        constexpr int around = 420, across = 22;
        for (int i = 0; i <= around; ++i)
            for (int k = 0; k <= across; ++k) {
                Vec3 d = radial(kTwoPi * (i % around) / around);
                float edge = paved / std::max(std::abs(d.x), std::abs(d.y));
                Vec3 p = d * (edge + lerpf(-.34f, .95f, float(k) / across));
                p.z = verge(p.x, p.y);
                uint32_t n = lap.positions.size();
                lap.positions.push_back(p);
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.color_jitter = clampf(2 * fbm(p * 4, 3), -1, 1);
                lap.attrs.push_back(a);
                if (i && k) lap.indices.insert(lap.indices.end(), {n - across - 2, n - 1, n, n - across - 2, n, n - across - 1});
            }
        geom_ops::compute_normals(lap);
        out.meshes.push_back(std::move(lap));

        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("fallen", i));
            Prototype p;
            p.name = "Fallen fans";
            Mesh cast = surface("Shed fans", shed, litter);
            auto stalks = strands("Shed petioles", vein, litter);
            for (int j = 0; j < 9; ++j) {
                Vec2 d = r.disk() * .17f;
                Vec3 foot{d.x, d.y, r.range(.004f, .014f)};
                Vec3 dir = radial(r.uniform() * kTwoPi), light = up + r.unit_sphere() * .25f;
                float size = r.range(.040f, .062f), tint = r.range(-.8f, .8f);
                fan(cast, r, foot, dir, light, size, tint);
                stalks.add_strand({foot, foot - dir * (.6f * size) + up * .003f, foot - dir * size - up * .003f}, {.0008f, .0007f, .0007f}, tint);
            }
            geom_ops::compute_normals(cast);
            p.meshes.push_back(std::move(cast));
            p.curves.push_back(std::move(stalks));
            prototype(std::move(p));
        }
        float drop = smoothstep(.70f, .86f, env.season);
        for (int i = 0; i < int(70 + 520 * gold + 2600 * drop); ++i) {
            Rng r(seed.child("drift", i));
            Vec3 p = settle(r, .52f * spread);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.62f, 1.1f));
            Vec3 across = radial(r.uniform() * kTwoPi);
            out.instances[first + i % 4].add(orient(p, up, across, r.range(.75f, 1.15f)), st);
        }

        // Weeds hold the pit corners and the verge.
        auto green = strands("Green weeds", mat_id(B::LiveGrass), weeds), straw = strands("Dry weeds", mat_id(B::DryGrass), weeds);
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("weed", i));
            bool border = i % 5 > 1;
            float reach_out = border ? paved + .95f : pit;
            Vec3 p{r.range(-reach_out, reach_out), 0, 0};
            p.y = r.range(-reach_out, reach_out);
            float rim = std::max(std::abs(p.x), std::abs(p.y));
            if (border ? rim < paved - .12f || fbm(p * 1.4f, 3) < -.05f : length(p) < 2.3f * radius) continue;
            p.z = border ? std::max(0.f, verge(p.x, p.y)) : bedding(p.x, p.y);
            float tall = r.range(.04f, .17f);
            for (int j = 0; j < 16; ++j) {
                Vec3 dir = radial(r.uniform() * kTwoPi);
                float len = tall * r.range(.4f, 1.2f), lean = r.range(.2f, .9f), w = r.range(.0009f, .0021f);
                Vec3 foot = p + dir * r.range(0, .035f) - up * .01f;
                auto& set = r.chance(.45f + .5f * env.moisture) ? green : straw;
                set.add_strand({foot, foot + (up + dir * (.3f * lean)) * (.55f * len), foot + (up * (1 - .4f * lean) + dir * lean) * len},
                               {w, .8f * w, .0001f}, r.range(-.8f, .5f));
            }
        }
        out.curves.push_back(std::move(green));
        out.curves.push_back(std::move(straw));
    }

    void grow() {
        constexpr int variants = 8;
        for (int i = 0; i < variants; ++i) spray(i);
        framework();
        canopy(variants);
        ground();
        finish(455);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "ginkgo_biloba";
    out.category = "vegetation.tree";
    Ginkgo(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("ginkgo_biloba", "vegetation.tree", "Spur-shooted urban ginkgo (Ginkgo biloba) in a paved tree pit", generate)
