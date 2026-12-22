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

// Two half blades hinged on the midrib. `outline` gives the half width along
// the blade as a fraction of `width`; `ripple` alternates to cut the margin.
template <class F>
void lamina(Mesh& m, Rng& r, Vec3 foot, Vec3 axis, Vec3 light, float len, float width, int rows, float fold,
            float curl, float sickle, float ripple, float tint, F outline) {
    Vec3 side = normalize(cross(light, axis));
    Vec3 n = cross(axis, side);
    float twist = r.range(-.55f, .55f), bend = sickle + r.range(-.09f, .09f);
    uint32_t first = m.positions.size();
    for (int j = 0; j <= rows; ++j) {
        float t = float(j) / rows;
        Vec3 c = foot + axis * (len * t) + (side * bend - n * curl) * (len * t * t);
        Vec3 s = normalize(side + n * (twist * t));
        Vec3 lift = cross(axis, s) * fold;
        float w = width * outline(t) * (1 + (j % 2 ? ripple : -ripple));
        for (int e = -1; e <= 1; ++e) {
            m.positions.push_back(c + (s * float(e) + lift * float(e * e)) * w + axis * (e ? .25f * w : 0));
            m.uvs.push_back({.5f + .5f * e, t});
            SurfaceAttrs a;
            a.color_jitter = clampf(tint + .25f * t + (e ? .1f : -.3f), -1, 1);
            a.sky_exposure = .8f;
            m.attrs.push_back(a);
        }
        if (!j) continue;
        uint32_t k = first + 3 * j;
        for (uint32_t i : {k - 3, k - 2}) m.indices.insert(m.indices.end(), {i, i + 1, i + 4, i, i + 4, i + 3});
    }
}

struct Pecan {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    std::vector<float> reach;
    PartId trunk = out.register_part("Furrowed bole", "tree.trunk");
    PartId roots = out.register_part("Root buttresses", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId twigs = out.register_part("Annual wood", "tree.twig");
    PartId leaves = out.register_part("Pinnate leaves", "tree.foliage");
    PartId fruit = out.register_part("Pecan husks", "tree.fruit");
    PartId litter = out.register_part("Leaflet litter", "ground.litter");
    PartId soil = out.register_part("Bottomland loam", "ground.soil");
    PartId grass = out.register_part("Orchard sward", "ground.grass");
    MaterialId bark, twig, live, young, vein, dry, husk, loam;
    float height, radius, spread, phase, bed, leafing, gold;
    std::array<Vec3, 7> toes;

    Pecan(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(22.5f, 25.5f) * (.60f + .58f * env.age)), 6, 42);
        float dbh = height * r.range(.034f, .039f);
        radius = .5f * clampf(params.get_float("dbh", dbh), .12f, 2.f);
        spread = clampf(params.get_float("spread", height * r.range(.80f, .88f)), 4, 40);
        phase = r.uniform() * kTwoPi;
        bed = .52f * spread;
        for (int i = 0; i < int(toes.size()); ++i)
            toes[i] = radial(phase + kTwoPi * i / toes.size() + r.range(-.25f, .25f));
        // Pecan is among the last trees to break bud.
        leafing = smoothstep(.22f, .38f, env.season) * (1 - .97f * smoothstep(.80f, .94f, env.season));
        gold = smoothstep(.65f, .80f, env.season);
        tree.name = "Carya illinoinensis";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Pecan bark";
        m.reflectance = spectrum({.092f, .078f, .064f}, .23f);
        m.roughness = .94f;
        m.bump_scale = 95;
        m.bump_strength = .7f;
        // Weathered cork scatters broadly even when damp.
        m.ior = 1.36f;
        m.coat_roughness = .86f;
        m.weathering_tint = {.036f, .032f, .024f};
        m.density_kg_m3 = 735;
        bark = lib.register_material(m);
        m.name = "Pecan twig";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.098f, .076f, .054f}, .26f);
        m.bump_strength = .2f;
        twig = lib.register_material(m);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .62f;
        leaf.coat_weight = .05f;
        leaf.ior = 1.36f;
        leaf.coat_roughness = .36f;
        leaf.bump_scale = 220;
        leaf.bump_strength = .06f;
        leaf.weathering_tint = {.09f, .085f, .035f};
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            return lib.register_material(leaf);
        };
        live = pigment("Pecan leaflet", lerp({.042f, .074f, .020f}, {.34f, .235f, .026f}, gold),
                       lerp({.036f, .078f, .010f}, {.25f, .16f, .010f}, gold), .52f, .40f);
        young = pigment("Pecan young leaflet", lerp({.064f, .104f, .025f}, {.38f, .28f, .030f}, gold),
                        lerp({.058f, .112f, .014f}, {.27f, .19f, .012f}, gold), .53f, .41f);
        vein = pigment("Pecan rachis", lerp({.14f, .18f, .055f}, {.33f, .24f, .06f}, gold), {.04f, .06f, .015f}, .48f, .2f);
        leaf.coat_weight = 0;
        leaf.roughness = .86f;
        dry = pigment("Dry pecan leaflet", {.165f, .098f, .040f}, {.07f, .035f, .011f}, .38f, .18f);
        leaf.mat_class = MaterialClass::OpaqueDielectric;
        husk = pigment("Pecan husk", lerp({.075f, .110f, .034f}, {.060f, .041f, .025f}, smoothstep(.72f, .82f, env.season)), {}, .42f, 0);

        auto earth = lib.get(mat_id(B::DampSoil));
        earth.name = "Bottomland loam";
        earth.reflectance = spectrum({.066f, .047f, .030f}, .125f);
        earth.roughness = .95f;
        earth.bump_scale = 38;
        loam = lib.register_material(earth);
    }

    Vec3 flare(Vec3 normal, float z) const {
        Vec3 h = flat(normal);
        float lobe = 0;
        for (Vec3 t : toes) lobe += std::pow(saturate(dot(h, t)), 16.f);
        float foot = 1 - smoothstep(-.1f, 2.5f * radius + .5f, z);
        return h * (radius * (foot * foot * (.10f + .60f * lobe) + .05f * gradient_noise(h * 2.4f + up * (.8f * z))));
    }

    // Two families of furrows part and rejoin along the grain, leaving flat
    // interlaced ridges. Old ridges check crosswise into appressed scales.
    Bark periderm(Vec3 p, Vec3, Vec3 around, float along, float w, Vec3 offset) const {
        Vec3 q = around * (w * 15) + up * (along * 2.6f) + offset;
        q += cross(up, around) * (.8f * fbm(q * .6f, 3) + .18f * gradient_noise(q * 2.3f));
        float weave = gradient_noise(q) + .28f * gradient_noise(q * 2.1f);
        float second = gradient_noise(q * Vec3{1.7f, 1.7f, 1.3f} + Vec3(7.3f));
        float ridge = smoothstep(.01f, .21f, std::abs(weave)) * (.45f + .55f * smoothstep(.0f, .16f, std::abs(second)));
        Vec3 s = around * (w * 30) + up * (along * 11) + offset;
        Vec2 scale = worley_noise(s + Vec3(.4f * gradient_noise(s * .8f)));
        float check = smoothstep(.02f, .15f, scale.y - scale.x);
        float fibre = fbm(around * (w * 85) + up * (along * 9) + offset, 3);
        float age = smoothstep(.02f, .11f, w);
        float open = saturate(ridge * (.70f + .30f * check) + .10f * fibre);
        Bark b;
        b.lift = lerpf(.0012f, std::min(.017f, .06f * w), age) * (open - .62f + .30f * fibre + .18f * check * (.5f - scale.x));
        b.open = lerpf(.75f + .25f * open, open, age);
        Vec3 plate = lerp({.118f, .102f, .085f}, {.074f, .059f, .046f}, saturate(.45f + 1.3f * fibre + .5f * gradient_noise(q * .7f)));
        b.rgb = lerp({.021f, .015f, .011f}, plate, b.open);
        float wet = 1 - smoothstep(.1f, 1.8f, p.z);
        float crust = smoothstep(.12f, .42f, fbm(p * 4 + offset, 4) + .10f * wet + .15f * env.moisture) * open;
        b.rgb = lerp(b.rgb, lerp({.155f, .165f, .125f}, {.050f, .072f, .022f}, wet), .42f * crust);
        b.nir = lerpf(.12f, .25f, open) + .1f * crust;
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
        float fork = .19f * height;
        Vec3 lean = radial(phase + 2) * (height * (.012f + .06f * env.wind_damage));
        int top = bole(.30f * height, lean * .4f, .012f * height, 12);
        int crown = int(tree.nodes.size());
        std::vector<Vec3> light, lobes;
        Vec3 offset = Rng(seed.child("gaps")).unit_sphere() * 17;
        auto lead = [&](Seed key, int from, Vec3 dir, float run, float level) {
            Rng r(key);
            Vec3 end = dir * run + up * level + lean * (level / height);
            int tip = sweep(key, from, end, -.035f, .050f, 14, 1);
            // Heavy forks carry the flanks of each lobe below its leader.
            for (int j = 0; j < 3; ++j) {
                float turn = (j % 2 ? 1.f : -1.f) * r.range(.35f, .85f);
                Vec3 side = dir * std::cos(turn) + cross(up, dir) * std::sin(turn);
                float out_run = std::min(.45f * spread, run * r.range(1.0f, 1.25f) + .07f * spread);
                Vec3 target = side * out_run + up * (level - height * r.range(.03f, .20f));
                sweep(key.child("fork", j), tip - 8 + 2 * j, target, -.03f, .06f, 9, 2);
                lobes.push_back(target);
            }
            lobes.push_back(end);
        };
        // The bole divides into a few great limbs rather than tapering to a
        // pole. They climb steeply, then open towards the rim.
        constexpr int great = 5;
        for (int i = 0; i < great; ++i) {
            Rng r(seed.child("limb", i));
            Vec3 dir = radial(phase + kTwoPi * i / great + r.range(-.25f, .25f));
            int from = at(lerpf(fork, .29f * height, float(i * 2 % great) / great));
            float run = spread * r.range(.24f, .39f), level = height * r.range(.58f, .76f);
            lead(seed.child("limb", i), from, dir, run, level);
        }
        for (int i = 0; i < 2; ++i) {
            Rng r(seed.child("leader", i));
            Vec3 dir = radial(phase + .6f + kPi * i + r.range(-.3f, .3f));
            float run = spread * r.range(.07f, .13f), level = height * r.range(.84f, .91f);
            lead(seed.child("leader", i), top - i, dir, run, level);
        }
        float lo = .22f * height;
        for (int i = 0; i < 42000; ++i) {
            Rng r(seed.child("light", i));
            Vec2 d = r.disk();
            float z = r.range(lo, height);
            float t = (z - lo) / (height - lo);
            float profile = std::pow(std::max(0.f, std::sin(kPi * std::pow(clampf(t, .015f, .99f), .92f))), .50f);
            Vec3 p = Vec3{d.x, d.y, 0} * (.55f * spread) + up * z;
            float side = length(d) / profile;
            float noise = fbm(p * (7.f / height) + offset, 3);
            if (side > 1.05f + .8f * noise) continue;
            // Foliage gathers around the limb ends. Sky shows between them.
            float mass = 0;
            for (size_t k = 0; k < lobes.size(); ++k) {
                float size = height * (.095f + .055f * hash_float(uint32_t(k) * 7 + 3));
                mass = std::max(mass, 1 - smoothstep(.75f, 1.12f, length((p - lobes[k]) * Vec3{1, 1, 1.3f}) / size + .9f * noise));
            }
            float density = mass * (.35f + .65f * smoothstep(.2f, .8f, side)) * 1.1f;
            float loss = env.wind_damage * smoothstep(-.2f, .7f, dot(flat(p), radial(phase)));
            if (r.chance(saturate(density) * (1 - .7f * loss))) light.push_back(p + lean * t);
        }
        float step = .0185f * height;
        colonize(seed.child("shoots"), crown, std::move(light), step, 1.45f * step, up * (.13f - .25f * env.snow_load), .26f);
        thicken(.0052f);
        for (auto& a : tree.nodes)
            if (a.order == 1 || a.order == 2) a.radius *= 1.22f;
        buttresses(4.6f, .36f, .35f);
        wood(.080f, .0126f);
    }

    void nuts(Mesh& m, Seed key, Vec3 p) {
        Rng r(key);
        int count = r.range_int(2, 4);
        for (int n = 0; n < count; ++n) {
            Vec3 side = radial(n * golden_angle + r.uniform());
            Vec3 axis = normalize(side * .6f + up * r.range(-.5f, .7f));
            float len = r.range(.038f, .050f);
            Basis frame = Basis::from_normal(axis);
            uint32_t base = m.positions.size();
            constexpr int sides = 12, rings = 6;
            float tint = r.range(-.5f, .5f);
            for (int j = 0; j <= rings; ++j) {
                float t = float(j) / rings;
                float w = .30f * len * std::pow(std::max(0.f, std::sin(kPi * clampf(t, .03f, .98f))), .65f);
                for (int i = 0; i < sides; ++i) {
                    // Four winged sutures run from stalk to tip.
                    float wing = i % 3 ? .93f : 1.12f;
                    m.positions.push_back(p + axis * (len * t) + frame.to_world(radial(kTwoPi * i / sides)) * (w * wing));
                    SurfaceAttrs a;
                    a.color_jitter = tint;
                    m.attrs.push_back(a);
                    if (!j) continue;
                    uint32_t a0 = base + (j - 1) * sides + i, b0 = base + (j - 1) * sides + (i + 1) % sides;
                    m.indices.insert(m.indices.end(), {a0, b0, b0 + sides, a0, b0 + sides, a0 + sides});
                }
            }
        }
    }

    static float sickle_outline(float t) { return .10f + std::pow(std::max(0.f, std::sin(kPi * std::pow(t, .62f))), .9f) * (t < 1 ? 1.f : 0.f); }

    // Odd-pinnate: leaflets lengthen towards the tip and hook forward.
    void compound(Mesh& blades, CurveSet& stalks, Seed key, Vec3 foot, Vec3 axis, Vec3 light, float len) {
        Rng r(key);
        int pairs = r.range_int(5, 7);
        float sag = r.range(.35f, .95f), tint = r.range(-.7f, .6f);
        std::vector<Vec3> rib;
        std::vector<float> radii;
        Vec3 p = foot, dir = axis;
        constexpr int steps = 9;
        for (int i = 0; i <= steps; ++i) {
            rib.push_back(p);
            radii.push_back(lerpf(.0019f, .0006f, float(i) / steps));
            dir = normalize(dir - up * (sag / steps));
            p += dir * (len / steps);
        }
        stalks.add_strand(rib, radii, tint);
        auto on = [&](float t) {
            int k = std::min(int(t * steps), steps - 1);
            return lerp(rib[k], rib[k + 1], t * steps - k);
        };
        Vec3 face = normalize(light + r.unit_sphere() * .35f);
        for (int i = 0; i <= 2 * pairs; ++i) {
            bool end = i == 2 * pairs;
            float t = end ? 1.f : .20f + .76f * (i / 2 + (i % 2) * .22f) / pairs;
            Vec3 along = normalize(on(std::min(1.f, t)) - on(std::max(0.f, t - .12f)));
            Vec3 side = normalize(cross(face, along)) * (i % 2 ? 1.f : -1.f);
            float forward = r.range(.35f, .75f), sink = r.range(.05f, .40f);
            Vec3 d = end ? along : normalize(side + along * forward - up * sink);
            float size = len * r.range(.27f, .33f) * (.62f + .42f * t) * (end ? .9f : 1);
            float width = size * r.range(.135f, .165f), fold = r.range(.10f, .55f), curl = r.range(.02f, .30f);
            float hue = clampf(tint + r.range(-.3f, .3f), -1, 1);
            float hook = end ? 0.f : (i % 2 ? .16f : -.16f);
            lamina(blades, r, on(t), d, face, size, width, 6, fold, curl, hook, .03f, hue, sickle_outline);
        }
    }

    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Pecan shoot " + std::to_string(variant);
        auto wood_curves = strands("Shoots", twig, twigs, Type::RoundBSpline);
        auto stalks = strands("Rachises", vein, leaves);
        Mesh blades = surface("Leaflets", live, leaves), fresh = surface("Tip leaflets", young, leaves);
        Mesh husks = surface("Husks", husk, fruit);
        auto shoot = [&](Seed shoot_key, Vec3 base, Vec3 axis, float len, float girth, int count) {
            Rng g(shoot_key);
            std::vector<Vec3> pts{base};
            std::vector<float> radii{girth};
            for (int i = 1; i <= 5; ++i) {
                axis = normalize(axis + g.unit_sphere() * .20f + Vec3{.08f, 0, 0});
                pts.push_back(pts.back() + axis * (len / 5));
                radii.push_back(lerpf(girth, .0024f, i / 5.f));
            }
            wood_curves.add_strand(pts, radii, g.range(-.5f, .5f));
            float roll = g.uniform() * kTwoPi;
            for (int i = 0; i < count; ++i) {
                Seed bud = shoot_key.child("bud", i);
                Rng b(bud);
                float s = 5 * (.28f + .72f * (i + .5f) / count);
                int k = std::min(int(s), 4);
                Vec3 foot = lerp(pts[k], pts[k + 1], s - k), dir = normalize(pts[k + 1] - pts[k]);
                Vec3 side = Basis::from_normal(dir).to_world(radial(roll + i * golden_angle));
                if (!b.chance(leafing)) continue;
                Vec3 axis_leaf = normalize(side + dir * b.range(.35f, 1.0f) + Vec3{.35f, 0, 0});
                float size = b.range(.36f, .50f) * (.45f + .55f * leafing);
                compound(i + 1 >= count ? fresh : blades, stalks, bud, foot, axis_leaf, normalize(Vec3{1, 0, 0} + dir * .2f), size);
            }
            float crop = smoothstep(.44f, .54f, env.season) * (1 - smoothstep(.84f, .92f, env.season));
            if (g.chance(.45f * crop)) nuts(husks, shoot_key.child("nuts"), pts.back());
            return pts;
        };
        float len = r.range(.46f, .66f);
        auto stem = shoot(key.child("axis"), {}, normalize(Vec3{.10f, 0, 1}), len, .0068f, 6);
        for (int j = 0; j < 3; ++j) {
            Seed side = key.child("lateral", j);
            Rng g(side);
            Vec3 dir = radial(golden_angle * j + g.range(-.4f, .4f));
            dir = normalize(dir + up * g.range(.35f, .95f));
            shoot(side, stem[j + 1], dir, len * g.range(.45f, .72f), .0045f, 4);
        }
        for (Mesh* m : {&blades, &fresh, &husks}) {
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
            if (a.order != 3 || reach[i] > .085f * height) continue;
            Seed key = seed.child("canopy", i);
            Rng r(key);
            float level = a.pos.z / height;
            if (r.chance(saturate(1.7f * env.burn_severity - level)) || r.chance(.3f * env.wind_damage)) continue;
            bool end = reach[i] == 0;
            if (!end && !r.chance(.62f)) continue;
            Vec3 dir = normalize(a.pos - tree.nodes[a.parent].pos);
            if (!end) dir = normalize(dir * .4f + r.unit_sphere() + flat(a.pos) * .6f + up * .2f);
            dir = normalize(dir + up * (.12f - .6f * env.snow_load));
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            float sun = r.range(.82f, 1.16f), warm = r.range(-.10f, .12f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
            st.scorch = .5f * env.burn_severity * (1 - level);
            int variant = r.range_int(0, variants - 1);
            Vec3 light = up + r.unit_sphere() * .45f;
            out.instances[variant].add(orient(a.pos, dir, light, r.range(.85f, 1.22f) * clampf(height / 23, .6f, 1.2f)), st);
        }
    }

    // Litter and tufts sit on a low mound that dives under the terrain at an
    // irregular edge.
    Vec3 floor(Vec3 p) const {
        float edge = length(Vec3{p.x, p.y, 0}) / bed + .30f * fbm(Vec3{p.x, p.y, 4} * (3.f / bed), 3);
        float rise = .045f + .05f * fbm(Vec3{p.x, p.y, 0} * 1.3f, 4) + .012f * gradient_noise(Vec3{p.x, p.y, 0} * 19);
        p.z = lerpf(rise, -.05f, smoothstep(.55f, 1.f, edge));
        return p;
    }

    void humus(int grid) {
        constexpr Vec3 native{.094f, .064f, .038f}; // SierraSoil
        Mesh m = surface("Root bed", loam, soil);
        m.double_sided = false;
        float size = 1.25f * bed;
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                Vec3 p = floor({size * (2.f * i / grid - 1), size * (2.f * j / grid - 1), 0});
                uint32_t k = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.height_above_ground = .2f;
                a.color_jitter = clampf(2.4f * fbm(p * 4, 4), -1, 1);
                a.moisture = .5f * env.moisture;
                m.attrs.push_back(a);
                // Thatch shows between the tufts outside the bare root zone.
                float rim = smoothstep(.38f, .86f, length(p) / bed + .55f * fbm(p * .8f, 3));
                float turf = smoothstep(.10f, .40f, length(p) / bed + .35f * fbm(p * .55f, 3));
                float tone = 1 + .5f * gradient_noise(p * 31);
                m.vertex_albedo.emplace_back(lerp(lerp({.062f, .044f, .028f}, {.066f, .070f, .028f}, turf), native, rim) * tone,
                                             lerpf(lerpf(.125f, .32f, turf), .149f, rim));
                if (i && j) m.indices.insert(m.indices.end(), {k - grid - 2, k - grid - 1, k, k, k - 1, k - grid - 2});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Uniform over the drip line when `bias` is .5, gathered at the bole above.
    Vec3 cast(Rng& r, float extent, float bias) const {
        float a = r.uniform() * kTwoPi;
        float d = 1.2f * radius + (extent - 1.2f * radius) * std::pow(r.uniform(), bias);
        // Wind and foot traffic pull the edge of the cover into tongues.
        d *= 1 + .55f * gradient_noise(radial(a) * 2.1f + up * phase) + .16f * r.normal();
        Vec3 p = floor(radial(a) * std::max(d, 1.1f * radius));
        p.z = std::max(p.z, 0.f) + .001f;
        return p;
    }

    void strew(uint32_t first, int kinds, const char* tag, int count, float extent, float bias, float dim, float glow) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child(tag, i));
            Vec3 p = cast(r, extent, bias);
            InstanceState st;
            st.tint_scale = Vec3(r.range(dim, glow));
            Vec3 across = radial(r.uniform() * kTwoPi);
            out.instances[first + i % kinds].add(orient(p, up, across, r.range(.72f, 1.2f)), st);
        }
    }

    void prunings(int count, float extent, float thick) {
        auto sticks = strands("Shed twigs", twig, litter, Type::RoundBSpline);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("stick", i));
            Vec3 p = cast(r, extent, .6f);
            float w = thick * r.range(.25f, 1.f);
            Vec3 dir = radial(r.uniform() * kTwoPi);
            dir *= w * r.range(12.f, 34.f);
            auto rest = [&](float t) {
                Vec3 q = floor(p + dir * t);
                q.z = std::max(q.z, 0.f) + w;
                return q;
            };
            sticks.add_strand({rest(-1), rest(0) + radial(i) * (3 * w), rest(1)}, {w, .8f * w, .35f * w}, r.range(-.9f, .7f));
        }
        out.curves.push_back(std::move(sticks));
    }

    void sward(int count, float extent, float tall, float green_share) {
        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("tuft", i));
            Prototype p;
            p.name = "Grass tuft";
            auto green = strands("Green blades", mat_id(B::LiveGrass), grass), straw = strands("Dry blades", mat_id(B::DryGrass), grass);
            for (int j = 0; j < 70; ++j) {
                Vec3 dir = radial(r.uniform() * kTwoPi);
                Vec3 foot = dir * r.range(0, .11f) - up * .02f;
                float len = tall * r.range(.4f, 1.2f), lean = r.range(.15f, .95f), w = r.range(.0011f, .0026f);
                auto& set = r.chance(green_share) ? green : straw;
                set.add_strand({foot, foot + (up + dir * (.3f * lean)) * (.55f * len),
                                foot + (up * (1 - .4f * lean) + dir * lean) * len}, {w, .8f * w, .0001f}, r.range(-.8f, .6f));
            }
            for (CurveSet* c : {&green, &straw})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            prototype(std::move(p));
        }
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sward", i));
            Vec3 p = cast(r, extent, .5f);
            float d = length(Vec3{p.x, p.y, 0}) / extent;
            float patch = fbm(Vec3{p.x, p.y, 9} * .55f, 3);
            // Thin in the root zone and ragged where the mown strip ends.
            float cover = smoothstep(.05f, .35f, d + .4f * patch) * std::pow(1 - smoothstep(.20f, 1.08f, d + 1.1f * patch), 1.3f);
            if (!r.chance(cover)) continue;
            InstanceState st;
            float dim = r.range(.34f, .72f);
            st.tint_scale = Vec3{1.f + .25f * patch, 1, .9f} * dim;
            Vec3 across = radial(r.uniform() * kTwoPi);
            out.instances[first + i % 5].add(orient(p, up, across, r.range(.6f, 1.35f)), st);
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

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_camera_dist = 1.9f * height;
        h.preferred_target_z = .48f * height;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material;
        h.accent_radius = std::min(9.f, .5f * spread);
        h.grass_density = .5f;
        humus(125);
        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("fallen", i));
            Prototype p;
            p.name = "Fallen leaflets";
            Mesh shed = surface("Curled leaflets", dry, litter);
            for (int j = 0; j < 13; ++j) {
                Vec2 d = r.disk() * .24f;
                Vec3 dir = radial(r.uniform() * kTwoPi), light = up + r.unit_sphere() * .4f;
                float len = r.range(.07f, .13f), fold = r.range(.2f, .9f), curl = r.range(-.35f, .05f), tint = r.range(-.9f, .7f);
                lamina(shed, r, {d.x, d.y, .008f}, dir, light, len, .16f * len, 5, fold, curl, 0, .03f, tint, sickle_outline);
            }
            if (i % 2 == 0) {
                Mesh hulls = surface("Split husks", husk, litter);
                nuts(hulls, seed.child("windfall", i), {.05f, .02f, .01f});
                geom_ops::compute_normals(hulls);
                p.meshes.push_back(std::move(hulls));
            }
            geom_ops::compute_normals(shed);
            p.meshes.push_back(std::move(shed));
            prototype(std::move(p));
        }
        strew(first, 4, "drift", int(700 + 1900 * gold), .52f * spread, .75f, .5f, 1.15f);
        prunings(420, .45f * spread, .0065f);
        sward(9000, .60f * spread, .17f, .76f + .2f * env.moisture);
    }

    void grow() {
        constexpr int variants = 8;
        for (int i = 0; i < variants; ++i) spray(i);
        framework();
        canopy(variants);
        ground();
        finish(735);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "pecan_tree";
    out.category = "vegetation.tree";
    Pecan(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pecan_tree", "vegetation.tree", "Stately bottomland and orchard pecan (Carya illinoinensis)", generate)
