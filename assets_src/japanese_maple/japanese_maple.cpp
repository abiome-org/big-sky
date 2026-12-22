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
            float curl, float ripple, float tint, F outline) {
    Vec3 side = normalize(cross(light, axis));
    Vec3 n = cross(axis, side);
    float twist = r.range(-.55f, .55f), bend = r.range(-.12f, .12f);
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

struct Maple {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    std::vector<float> reach;
    PartId trunk = out.register_part("Sinuous stems", "tree.trunk");
    PartId roots = out.register_part("Root crown", "tree.root");
    PartId limbs = out.register_part("Tiered branches", "tree.branch");
    PartId twigs = out.register_part("Red shoots", "tree.twig");
    PartId leaves = out.register_part("Palmate leaves", "tree.foliage");
    PartId fruit = out.register_part("Samaras", "tree.fruit");
    PartId litter = out.register_part("Fallen maple leaves", "ground.litter");
    PartId soil = out.register_part("Bark mulch bed", "ground.soil");
    PartId moss = out.register_part("Cushion moss", "ground.moss");
    PartId stone = out.register_part("Garden stones", "ground.rock");
    MaterialId bark, twig, wine, scarlet, vein, dry, wing, loam, pad;
    float height, radius, spread, phase, bed, leafing, fire;
    std::array<Vec3, 6> toes;

    Maple(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(5.0f, 5.7f) * (.60f + .60f * env.age)), 1.6f, 9);
        float dbh = height * r.range(.040f, .047f);
        radius = .5f * clampf(params.get_float("dbh", dbh), .04f, .6f);
        spread = clampf(params.get_float("spread", height * r.range(1.12f, 1.24f)), 1.6f, 12);
        phase = r.uniform() * kTwoPi;
        bed = .34f * spread;
        for (int i = 0; i < int(toes.size()); ++i)
            toes[i] = radial(phase + kTwoPi * i / toes.size() + r.range(-.3f, .3f));
        leafing = smoothstep(.17f, .29f, env.season) * (1 - .98f * smoothstep(.84f, .95f, env.season));
        fire = smoothstep(.62f, .76f, env.season);
        tree.name = "Acer palmatum";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Japanese maple bark";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.095f, .098f, .072f}, .27f);
        m.roughness = .78f;
        m.bump_scale = 85;
        m.bump_strength = .13f;
        // Weathered cork scatters broadly even when damp.
        m.ior = 1.36f;
        m.coat_roughness = .86f;
        m.weathering_tint = {.042f, .046f, .030f};
        m.density_kg_m3 = 650;
        bark = lib.register_material(m);
        m.name = "Maple shoot";
        m.roughness = .52f;
        m.reflectance = spectrum({.075f, .030f, .024f}, .28f);
        twig = lib.register_material(m);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .80f;
        leaf.coat_weight = 0;
        leaf.coat_roughness = .62f;
        leaf.ior = 1.14f;
        leaf.bump_scale = 260;
        leaf.bump_strength = .06f;
        leaf.weathering_tint = {.075f, .035f, .022f};
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            return lib.register_material(leaf);
        };
        // Anthocyanin absorbs the green peak but leaves the red edge intact.
        wine = pigment("Burgundy maple leaf", lerp({.040f, .0032f, .0052f}, {.235f, .030f, .013f}, fire),
                       lerp({.070f, .002f, .004f}, {.33f, .032f, .010f}, fire), .47f, .42f);
        scarlet = pigment("Crimson maple leaf", lerp({.086f, .0052f, .0056f}, {.34f, .066f, .014f}, fire),
                          lerp({.150f, .004f, .004f}, {.42f, .075f, .010f}, fire), .50f, .44f);
        vein = pigment("Maple petiole", {.17f, .030f, .024f}, {.05f, .006f, .005f}, .48f, .2f);
        wing = pigment("Maple samara", {.24f, .060f, .045f}, {.20f, .035f, .025f}, .5f, .4f);
        leaf.coat_weight = 0;
        leaf.roughness = .85f;
        dry = pigment("Fallen maple leaf", lerp({.125f, .034f, .020f}, {.26f, .036f, .016f}, fire), {.07f, .010f, .005f}, .42f, .2f);

        auto earth = lib.get(mat_id(B::PineDuffLitter));
        earth.name = "Fine bark mulch";
        earth.reflectance = spectrum({.056f, .038f, .024f}, .120f);
        earth.roughness = .96f;
        earth.bump_scale = 70;
        loam = lib.register_material(earth);
        auto velvet = lib.get(mat_id(B::MossLichen));
        velvet.name = "Garden moss";
        velvet.reflectance = spectrum({.040f, .064f, .013f}, .40f);
        pad = lib.register_material(velvet);
    }

    Vec3 flare(Vec3 normal, float z) const {
        Vec3 h = flat(normal);
        float lobe = 0;
        for (Vec3 t : toes) lobe += std::pow(saturate(dot(h, t)), 9.f);
        float foot = 1 - smoothstep(-.12f, .16f, z);
        return h * (radius * (foot * foot * (.22f + .42f * lobe) + .05f * gradient_noise(h * 1.8f + up * (4 * z))));
    }

    // Taut skin over muscled wood: pale longitudinal striping, dull green in
    // the shade, creased where the stems bend.
    Bark periderm(Vec3 p, Vec3, Vec3 around, float along, float w, Vec3 offset) const {
        Vec3 skin = around * w + up * along;
        float muscle = gradient_noise(around * 1.7f + up * (along * 1.6f) + offset);
        float stripe = gradient_noise(around * (w * 95) + up * (along * 6) + offset + Vec3(.8f * fbm(skin * 9 + offset, 2)));
        float line = smoothstep(.10f, .42f, stripe);
        float mottle = fbm(skin * 8 + offset, 4);
        float ring = along * 9 + .9f * gradient_noise(skin * 11 + offset);
        float crease = (1 - smoothstep(0, .07f, std::abs(ring - std::round(ring)))) * smoothstep(.12f, .4f, gradient_noise(skin * 13 + offset));
        float old = smoothstep(.03f, .09f, w);
        Bark b;
        b.lift = .055f * w * muscle * old + .0009f * line * old - .0016f * crease * old + .0011f * mottle;
        b.open = 1 - .4f * crease * old;
        Vec3 green{.052f, .062f, .037f}, grey{.102f, .099f, .078f};
        b.rgb = lerp(green, grey, saturate(.42f + .9f * mottle));
        b.rgb = lerp(b.rgb, {.165f, .160f, .124f}, .58f * line);
        b.rgb = b.rgb * (1 - .45f * crease * old);
        float damp = (1 - smoothstep(.05f, .60f, p.z)) * smoothstep(-.22f, .16f, fbm(p * 8 + offset, 3));
        b.rgb = lerp(b.rgb, {.034f, .038f, .017f}, .85f * damp);
        b.nir = lerpf(.27f, .37f, damp);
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

    struct Tier {
        Vec3 center, dir;
        float size;
        int tip;
    };

    void framework() {
        Vec3 lean = radial(phase + 2) * (.10f + .4f * env.wind_damage);
        int base = node(-1, {0, 0, -.35f}, trunk, 0);
        for (int i = 1; i <= 4; ++i) base = node(base, up * (-.35f + .10f * i) + lean * (.03f * i), trunk, 0);
        // Stems part just above the soil, swing outwards and lean back in.
        std::vector<int> stems;
        int count = Rng(seed.child("stems")).range_int(3, 4);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("stem", i));
            float a = phase + kTwoPi * i / count + r.range(-.35f, .35f);
            Vec3 dir = radial(a), side = cross(up, dir);
            float run = spread * r.range(.13f, .21f), top = height * r.range(.60f, .74f), swing = r.range(.06f, .11f);
            if (r.chance(.5f)) swing = -swing;
            float turn = r.uniform() * kTwoPi;
            int last = base - i % 2;
            Vec3 foot = tree.nodes[last].pos;
            for (int j = 1; j <= 18; ++j) {
                float t = j / 18.f;
                Vec3 p = foot + dir * (run * (1.35f * t - .35f * t * t * t + .16f * std::sin(5.4f * t))) + up * ((top - foot.z) * t)
                       + side * (height * swing * std::sin(6.2f * t + turn) * std::pow(t, .8f) - height * swing * std::sin(turn) * std::pow(t, .8f) * (1 - t));
                last = node(last, p + r.unit_sphere() * .012f, trunk, 1);
            }
            stems.push_back(last);
        }
        int crown = int(tree.nodes.size());
        // Foliage pads: one summit, then widening rings of shelves that step
        // down and outwards with open air under each.
        std::vector<Tier> tiers;
        auto shelf = [&](Seed key, float a, float dist, float level, float size) {
            Rng r(key);
            Vec3 dir = radial(a), center = dir * dist + up * level + lean * (level / height);
            // Start from the stem that leans this way, below the shelf.
            int best = -1;
            float cost = 1e9f;
            for (int s : stems)
                for (int j = 0; j < 15; ++j) {
                    Vec3 q = tree.nodes[s - j].pos;
                    float drop = center.z - q.z;
                    float c = length(center - q) + 3 * std::abs(drop - .30f * length(flat(center - q) * dist)) + r.range(0, .3f);
                    if (drop > .02f && c < cost) cost = c, best = s - j;
                }
            if (best < 0) best = stems[0] - 9;
            int tip = sweep(key, best, center - up * (.10f * size), .05f, .085f, 9, 2);
            tiers.push_back({center, dir, size, tip});
        };
        shelf(seed.child("summit"), phase, .04f * spread, .93f * height, .15f * spread);
        const int ring[] = {4, 6, 8, 7};
        const float out_to[] = {.17f, .30f, .385f, .37f}, level[] = {.83f, .70f, .55f, .40f};
        for (int k = 0; k < 4; ++k)
            for (int i = 0; i < ring[k]; ++i) {
                Seed key = seed.child("shelf", k * 16 + i);
                Rng r(key);
                if (k > 1 && r.chance(.14f + .4f * env.wind_damage)) continue;
                float a = phase + .9f * k + kTwoPi * (i + r.range(-.24f, .24f)) / ring[k];
                float dist = spread * out_to[k] * r.range(.82f, 1.12f);
                float z = height * (level[k] + r.range(-.055f, .055f));
                shelf(key, a, dist, z, spread * r.range(.115f, .165f));
            }
        std::vector<Vec3> light;
        for (size_t k = 0; k < tiers.size(); ++k) {
            const Tier& t = tiers[k];
            for (int i = 0; i < 210; ++i) {
                Rng r(seed.child("light", k * 1000 + i));
                Vec2 d = r.disk();
                float q = length(d), wobble = 1 + .5f * gradient_noise(Vec3{d.x, d.y, float(k)} * 1.9f);
                if (q > wobble) continue;
                Vec3 side = cross(up, t.dir);
                // Pads are longer outwards than across and droop at the rim.
                Vec3 p = t.center + (t.dir * (1.18f * d.x) + side * d.y) * t.size;
                p.z += t.size * (r.range(-.055f, .055f) - .20f * q * q - .10f * d.x);
                light.push_back(p);
            }
        }
        float step = .0165f * height;
        colonize(seed.child("shoots"), crown, std::move(light), step, 1.15f * step, up * (-.12f * env.snow_load), .20f);
        thicken(.0026f);
        for (auto& a : tree.nodes)
            if (a.order == 1) a.radius *= 1.12f + .50f * std::exp(-std::max(0.f, a.pos.z - .05f) / .13f);
        for (int i = 0; i < int(toes.size()); ++i) {
            Rng r(seed.child("toe", i));
            Vec3 across = cross(up, toes[i]);
            float len = radius * r.range(4.2f, 7.f), girth = radius * r.range(.20f, .34f), bend = r.range(-.5f, .5f);
            int last = 2;
            for (int j = 1; j <= 9; ++j) {
                float t = j / 9.f;
                Vec3 p = toes[i] * (len * t) + across * (len * (bend * t * t + .07f * std::sin(6 * t + i)));
                p.z = floor(p).z + .075f * std::exp(-5 * t) - .45f * girth - .20f * t * t * t;
                last = node(last, p, roots, 1, girth * (1 - .8f * t));
            }
        }
        wood(.017f, .0052f);
    }

    // Seven slender lobes cut nearly to the petiole, longest in the middle.
    void palmate(Mesh& m, Rng& r, Vec3 foot, Vec3 axis, Vec3 light, float size, float tint) {
        Vec3 side = normalize(cross(light, axis)), n = cross(axis, side);
        constexpr std::array<float, 7> angle{0, .56f, -.56f, 1.13f, -1.13f, 1.85f, -1.85f};
        constexpr std::array<float, 7> share{1, .93f, .93f, .74f, .74f, .40f, .40f};
        float cup = r.range(-.10f, .22f), droop = r.range(.10f, .42f);
        for (int i = 0; i < 7; ++i) {
            float a = angle[i] + r.range(-.06f, .06f);
            Vec3 dir = normalize(axis * std::cos(a) + side * std::sin(a) + n * cup);
            float len = size * share[i] * r.range(.92f, 1.06f);
            lamina(m, r, foot - axis * (.02f * size), dir, n, len, .145f * len, 5, .22f, droop, .07f, clampf(tint + r.range(-.15f, .15f), -1, 1),
                   [](float t) { return t < 1 ? .34f + .66f * std::pow(std::max(0.f, std::sin(kPi * std::pow(t, .85f))), 1.1f) - .30f * t : 0.f; });
        }
    }

    // A flat fan. Opposite pairs lie along the shelf with their faces up.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Maple fan " + std::to_string(variant);
        auto wood_curves = strands("Shoots", twig, twigs, Type::RoundBSpline);
        auto stalks = strands("Petioles", vein, leaves);
        Mesh dark = surface("Burgundy leaves", wine, leaves), bright = surface("Crimson leaves", scarlet, leaves);
        Mesh keys = surface("Samaras", wing, fruit);
        auto shoot = [&](Seed shoot_key, Vec3 base, Vec3 axis, float len, float girth) {
            Rng g(shoot_key);
            int pairs = std::max(2, int(len / .042f));
            std::vector<Vec3> pts{base};
            std::vector<float> radii{girth};
            for (int i = 1; i <= pairs; ++i) {
                axis = normalize(axis + Vec3{g.range(-.09f, .05f), g.range(-.20f, .20f), 0});
                pts.push_back(pts.back() + axis * (len / pairs));
                radii.push_back(lerpf(girth, .0007f, float(i) / pairs));
            }
            wood_curves.add_strand(pts, radii, g.range(-.5f, .5f));
            for (int i = 1; i <= pairs; ++i) {
                float t = float(i) / pairs;
                Vec3 dir = normalize(pts[i] - pts[i - 1]), side = normalize(cross(Vec3{1, 0, 0}, dir));
                for (int e = 0; e < (i == pairs ? 3 : 2); ++e) {
                    Rng b(shoot_key.child("leaf", i * 4 + e));
                    if (!b.chance(leafing)) continue;
                    float sign = e ? 1.f : -1.f;
                    float forward = b.range(.5f, 1.1f), lift = b.range(-.35f, .30f);
                    Vec3 out_dir = e == 2 ? dir : normalize(side * sign + dir * forward + Vec3{lift, 0, 0});
                    float size = b.range(.040f, .064f) * (1.05f - .25f * t) * (.5f + .5f * leafing);
                    Vec3 end = pts[i] + out_dir * (size * b.range(.45f, .75f));
                    stalks.add_strand({pts[i], end}, {.0007f, .0005f}, b.range(-.4f, .6f));
                    Vec3 light = normalize(Vec3{1, 0, 0} + b.unit_sphere() * .55f);
                    bool sunlit = b.chance(.30f + .30f * t);
                    float tint = b.range(-.8f, .8f);
                    palmate(sunlit ? bright : dark, b, end, normalize(out_dir - Vec3{b.range(.05f, .45f), 0, 0}), light, size, tint);
                }
            }
            float crop = smoothstep(.30f, .40f, env.season) * (1 - smoothstep(.66f, .8f, env.season));
            if (g.chance(.25f * crop))
                for (float s : {-1.f, 1.f}) {
                    Vec3 root = pts[pairs - 1] - Vec3{.022f, 0, 0};
                    stalks.add_strand({pts[pairs - 1], root}, {.0004f, .0004f});
                    lamina(keys, g, root, normalize(Vec3{-.45f, s, .1f}), Vec3{0, 0, 1}, .020f, .0045f, 3, .1f, 0, 0, .2f,
                           [](float t) { return .4f + .6f * std::sin(kPi * std::pow(t, 1.5f) * .9f); });
                }
            return pts;
        };
        float len = r.range(.25f, .36f);
        auto stem = shoot(key.child("axis"), {}, normalize(Vec3{.05f, 0, 1}), len, .0024f);
        int laterals = 2 * int((stem.size() - 1) / 2);
        for (int j = 0; j < laterals; ++j) {
            Seed side = key.child("lateral", j);
            Rng g(side);
            Vec3 dir = normalize(Vec3{g.range(-.08f, .14f), (j % 2 ? 1.f : -1.f) * g.range(.7f, 1.1f), 1});
            shoot(side, stem[1 + j / 2], dir, len * (.70f - .10f * (j / 2)) * g.range(.75f, 1.1f), .0015f);
        }
        for (Mesh* m : {&dark, &bright, &keys}) {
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
            if (a.order != 3 || reach[i] > .11f * height) continue;
            Seed key = seed.child("canopy", i);
            Rng r(key);
            float level = a.pos.z / height;
            if (r.chance(saturate(1.7f * env.burn_severity - level)) || r.chance(.3f * env.wind_damage)) continue;
            bool end = reach[i] == 0;
            if (!end && !r.chance(.38f)) continue;
            Vec3 dir = a.pos - tree.nodes[a.parent].pos;
            if (!end) dir = flat(dir) + flat(r.unit_sphere()) * .9f;
            dir = flat(dir + flat(a.pos) * .01f) + up * (r.range(-.16f, .20f) - .5f * env.snow_load);
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            float sun = r.range(.78f, 1.24f), warm = r.range(.85f, 1.25f);
            st.tint_scale = Vec3{sun, sun * warm, sun * r.range(.8f, 1.1f)};
            st.scorch = .5f * env.burn_severity * (1 - level);
            int variant = r.range_int(0, variants - 1);
            Vec3 light = up + r.unit_sphere() * .30f;
            out.instances[variant].add(orient(a.pos, dir, light, r.range(.85f, 1.18f) * clampf(height / 5.3f, .75f, 1.2f)), st);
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
                float rim = smoothstep(.60f, .95f, length(p) / bed + .50f * fbm(p * 1.1f, 3));
                float tone = 1 + .4f * gradient_noise(p * 23);
                m.vertex_albedo.emplace_back(lerp({.056f, .038f, .024f}, {.094f, .064f, .038f}, rim) * tone, lerpf(.12f, .149f, rim));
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
        h.preferred_camera_dist = 2 * height;
        h.preferred_target_z = .48f * height;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material;
        h.accent_radius = .7f * spread;
        h.grass_density = .7f;
        humus(170);

        auto velvet = strands("Moss", pad, moss);
        for (int i = 0; i < 30000; ++i) {
            Rng r(seed.child("moss", i));
            Vec3 p = cast(r, 1.0f * bed, .55f);
            float cover = fbm(p * 2.1f + Vec3{phase, 0, 0}, 3);
            if (cover < .06f + .22f * (1 - env.moisture) * length(p) / bed) continue;
            Vec3 tip = p + up * r.range(.006f, .016f);
            tip += radial(r.uniform() * kTwoPi) * .007f;
            velvet.add_strand({p - up * .003f, tip}, {.0042f, .0011f}, r.range(-.9f, .7f));
        }
        if (!velvet.empty()) out.curves.push_back(std::move(velvet));

        for (int i = 0; i < 9; ++i) {
            Seed key = seed.child("stone", i);
            Rng r(key);
            float size = i < 3 ? r.range(.15f, .27f) : r.range(.035f, .10f);
            Vec3 p = radial(phase + 1.3f * i + r.range(-.3f, .3f));
            p = floor(p * (bed * r.range(.45f, .82f)));
            RockOptions o;
            o.subdivisions = i < 3 ? 4 : 3;
            o.fracture_strength = .24f;
            o.material = mat_id(i % 2 ? B::SierraGranite : B::SierraGraniteMossy);
            o.part = stone;
            float wide = size * r.range(.6f, .95f), tall = size * r.range(.42f, .66f);
            Mesh rock = geom_ops::make_displaced_rock(key, {size, wide, tall}, o);
            for (auto& v : rock.positions) v += p - up * (.22f * tall);
            rock.tangents = {};
            rock.uvs = {};
            out.meshes.push_back(std::move(rock));
        }

        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("fallen", i));
            Prototype p;
            p.name = "Fallen maple leaves";
            Mesh shed = surface("Curled maple leaves", dry, litter);
            for (int j = 0; j < 7; ++j) {
                Vec2 d = r.disk() * .13f;
                Vec3 dir = radial(r.uniform() * kTwoPi), light = up + r.unit_sphere() * .35f;
                float size = r.range(.034f, .054f), tint = r.range(-.95f, .8f);
                palmate(shed, r, {d.x, d.y, .012f}, dir, light, size, tint);
            }
            geom_ops::compute_normals(shed);
            p.meshes.push_back(std::move(shed));
            prototype(std::move(p));
        }
        strew(first, 4, "drift", int(230 + 1500 * fire), .50f * spread, .7f, .5f, 1.15f);
        prunings(130, 1.0f * bed, .0032f);
    }

    void grow() {
        constexpr int variants = 7;
        for (int i = 0; i < variants; ++i) spray(i);
        framework();
        canopy(variants);
        ground();
        finish(650);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "japanese_maple";
    out.category = "vegetation.tree";
    Maple(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("japanese_maple", "vegetation.tree", "Sculpted red-leaved Japanese maple (Acer palmatum) in tiered shelves", generate)
