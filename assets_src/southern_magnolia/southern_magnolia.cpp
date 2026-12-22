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

struct Magnolia {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    std::vector<float> reach;
    PartId trunk = out.register_part("Smooth bole", "tree.trunk");
    PartId roots = out.register_part("Surface roots", "tree.root");
    PartId limbs = out.register_part("Tiered limbs", "tree.branch");
    PartId twigs = out.register_part("Felted shoots", "tree.twig");
    PartId leaves = out.register_part("Evergreen leaves", "tree.foliage");
    PartId flower = out.register_part("Cup flowers", "tree.flower");
    PartId fruit = out.register_part("Seed cones", "tree.fruit");
    PartId litter = out.register_part("Leather leaf litter", "ground.litter");
    PartId soil = out.register_part("Shaded humus", "ground.soil");
    MaterialId bark, twig, gloss, flush, felt, vein, dry, tepal, pistil, cone, loam;
    float height, radius, spread, phase, bed, bloom, autumn;
    std::array<Vec3, 6> toes;

    Magnolia(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(15.6f, 17.8f) * (.58f + .62f * env.age)), 4, 30);
        float dbh = height * r.range(.036f, .042f);
        radius = .5f * clampf(params.get_float("dbh", dbh), .08f, 1.5f);
        spread = clampf(params.get_float("spread", height * r.range(.58f, .65f)), 2.5f, 20);
        phase = r.uniform() * kTwoPi;
        bed = .50f * spread;
        for (int i = 0; i < int(toes.size()); ++i)
            toes[i] = radial(phase + kTwoPi * i / toes.size() + r.range(-.3f, .3f));
        // Peak bloom in early summer, with stragglers until autumn.
        bloom = smoothstep(.26f, .40f, env.season) * (1 - smoothstep(.56f, .74f, env.season));
        autumn = smoothstep(.58f, .72f, env.season) * (1 - smoothstep(.88f, .98f, env.season));
        tree.name = "Magnolia grandiflora";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Magnolia bark";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.118f, .100f, .080f}, .27f);
        m.roughness = .86f;
        m.bump_scale = 60;
        m.bump_strength = .16f;
        // Weathered cork scatters broadly even when damp.
        m.ior = 1.36f;
        m.coat_roughness = .86f;
        m.weathering_tint = {.050f, .046f, .035f};
        m.density_kg_m3 = 560;
        bark = lib.register_material(m);
        m.name = "Rusty felted shoot";
        m.reflectance = spectrum({.120f, .066f, .032f}, .30f);
        twig = lib.register_material(m);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.weathering_tint = {.045f, .050f, .022f};
        leaf.bump_scale = 130;
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            return lib.register_material(leaf);
        };
        // Thick laminae pass little light. A hard cuticle mirrors the sky.
        leaf.roughness = .46f;
        leaf.ior = 1.38f;
        leaf.coat_weight = .34f;
        leaf.coat_roughness = .17f;
        leaf.bump_strength = .10f;
        gloss = pigment("Magnolia cuticle", {.020f, .043f, .012f}, {.045f, .10f, .012f}, .47f, .52f);
        flush = pigment("Magnolia new leaf", {.050f, .098f, .020f}, {.09f, .17f, .02f}, .50f, .56f);
        leaf.roughness = .88f;
        leaf.coat_weight = 0;
        leaf.bump_strength = .16f;
        felt = pigment("Rusty indumentum", {.098f, .058f, .026f}, {.15f, .12f, .03f}, .48f, .50f);
        vein = pigment("Magnolia petiole", {.135f, .110f, .040f}, {}, .45f, 0);
        leaf.roughness = .60f;
        leaf.coat_weight = .06f;
        leaf.weathering_tint = {.09f, .06f, .035f};
        dry = pigment("Leathery fallen leaf", {.150f, .079f, .036f}, {.02f, .010f, .004f}, .39f, .12f);
        leaf.micro_detail = MicroDetailType::None;
        leaf.weathering_tint = {.40f, .30f, .15f};
        tepal = pigment("Magnolia tepal", {.70f, .655f, .515f}, {.13f, .115f, .075f}, .70f, .18f);
        leaf.mat_class = MaterialClass::OpaqueDielectric;
        pistil = pigment("Magnolia pistils", {.42f, .38f, .13f}, {}, .55f, 0);
        cone = pigment("Magnolia seed cone", lerp({.15f, .15f, .055f}, {.20f, .070f, .040f}, autumn), {}, .42f, 0);

        auto earth = lib.get(mat_id(B::DampSoil));
        earth.name = "Shaded humus";
        earth.reflectance = spectrum({.056f, .038f, .024f}, .120f);
        earth.roughness = .95f;
        earth.bump_scale = 42;
        loam = lib.register_material(earth);
    }

    Vec3 flare(Vec3 normal, float z) const {
        Vec3 h = flat(normal);
        float lobe = 0;
        for (Vec3 t : toes) lobe += std::pow(saturate(dot(h, t)), 12.f);
        float foot = 1 - smoothstep(-.1f, 2.4f * radius + .35f, z);
        return h * (radius * (foot * foot * (.12f + .50f * lobe) + .035f * gradient_noise(h * 2 + up * (1.3f * z))));
    }

    // Beech-smooth skin with corky lenticels, faint girdling creases under old
    // limb scars and small plates only on the oldest base.
    Bark periderm(Vec3 p, Vec3, Vec3 around, float along, float w, Vec3 offset) const {
        Vec3 skin = around * w + up * along;
        float lenticel = smoothstep(.34f, .50f, gradient_noise((around * w + up * (1.9f * along)) * 74 + offset));
        float crease_wave = along * 5.2f + 1.1f * fbm(skin * 5 + offset, 3);
        float crease = 1 - smoothstep(.0f, .055f, std::abs(crease_wave - std::round(crease_wave)));
        crease *= smoothstep(.05f, .30f, gradient_noise(skin * 6 + offset)) * smoothstep(.04f, .12f, w);
        Vec2 cell = worley_noise(skin * 31 + offset);
        float plates = env.age * (1 - smoothstep(.35f, 1.9f, p.z)) * smoothstep(.10f, .20f, w);
        float gap = 1 - smoothstep(.02f, .13f, cell.y - cell.x);
        float mottle = fbm(skin * 4.2f + offset, 4), fine = fbm(skin * 48 + offset, 2);
        Bark b;
        b.lift = .0016f * lenticel + .0022f * mottle - .0021f * crease - .0024f * plates * gap + .0008f * fine;
        b.open = 1 - .45f * crease - .55f * plates * gap;
        b.rgb = lerp({.092f, .076f, .059f}, {.158f, .140f, .116f}, saturate(.5f + 1.5f * mottle));
        b.rgb = lerp(b.rgb, {.064f, .046f, .033f}, .50f * lenticel + .55f * crease + .5f * plates * gap);
        b.rgb = b.rgb * (1 + .22f * fine);
        float patch = smoothstep(.14f, .20f, fbm(skin * 7.3f + offset * 1.7f, 4) + .10f * env.moisture);
        b.rgb = lerp(b.rgb, {.205f, .215f, .178f}, .48f * patch);
        b.nir = .27f + .07f * patch;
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

    // Width of the crown against relative height above its skirt: broadest low
    // down, then drawn in to a rounded point.
    static float outline(float t) {
        return std::pow(saturate(t / .22f), .40f) * std::pow(saturate(1 - t), .50f) * (.94f + .30f * t);
    }

    void framework() {
        float skirt = .105f * height;
        Vec3 lean = radial(phase + 2) * (height * (.008f + .05f * env.wind_damage));
        bole(.88f * height, lean, .012f * height, 34);
        int crown = at(.80f * height);
        // Limbs leave the bole in loose tiers, low ones level and long, upper
        // ones short and steep. Two or three reach well beyond their tier.
        int count = int(34 * clampf(height / 16, .6f, 1.3f));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("limb", i);
            Rng r(key);
            float t = std::pow((i + r.uniform()) / count, 1.10f);
            float z = lerpf(.125f, .82f, t) * height;
            Vec3 dir = radial(phase + i * golden_angle + r.range(-.35f, .35f));
            float rise = lerpf(.12f, .95f, t) + r.range(-.08f, .14f);
            float run = .36f * spread * outline(clampf((z - skirt) / (height - skirt) + .06f, 0, 1)) * r.range(.78f, 1.12f);
            Vec3 foot = tree.nodes[at(z)].pos;
            int tip = sweep(key, at(z), foot + dir * run + up * (run * rise), -.09f, .055f, 9, 1);
            for (int j = 0; j < 2; ++j) {
                Vec3 side = cross(up, dir) * (j ? 1.f : -1.f);
                Vec3 base = tree.nodes[tip - 5 + 2 * j].pos;
                Vec3 heading = normalize(dir + side * r.range(.5f, 1.1f) + up * (.5f * rise));
                Vec3 target = base + heading * (run * r.range(.36f, .56f));
                sweep(key.child("fork", j), tip - 5 + 2 * j, target, -.06f, .07f, 5, 2);
            }
        }
        std::vector<Vec3> light;
        Vec3 offset = Rng(seed.child("gaps")).unit_sphere() * 17;
        for (int i = 0; i < 40000; ++i) {
            Rng r(seed.child("light", i));
            Vec2 d = r.disk();
            float t = r.uniform();
            float shell = outline(t);
            Vec3 p = Vec3{d.x, d.y, 0} * (.5f * spread) + up * lerpf(skirt, height, t);
            float side = length(d) / std::max(.05f, shell);
            float noise = fbm(p * (8.5f / height) + offset, 3);
            // Tiers bulge and leave short shadowed ledges between them.
            float ledge = .07f * std::sin(p.z * (31 / height) + 2.2f * std::atan2(d.y, d.x) + 4 * noise);
            if (side > .97f + .80f * noise + ledge) continue;
            float density = .80f * (.10f + .90f * smoothstep(.45f, .85f, side + .2f * t)) * (1 + 1.2f * noise);
            float loss = env.wind_damage * smoothstep(-.2f, .7f, dot(flat(p), radial(phase)));
            if (r.chance(saturate(density) * (1 - .7f * loss))) light.push_back(p + lean * t);
        }
        float step = .0175f * height;
        colonize(seed.child("shoots"), crown, std::move(light), step, 1.05f * step, up * (.20f - .25f * env.snow_load), .22f);
        thicken(.0052f);
        for (auto& a : tree.nodes)
            if (a.order == 0) a.radius = std::max(a.radius, radius * std::pow(saturate(1 - a.pos.z / (.93f * height)), .9f));
        buttresses(4.2f, .30f, .45f);
        wood(.040f, .0105f);
    }

    static float oblong(float t) { return .07f + std::pow(std::max(0.f, std::sin(kPi * std::pow(clampf(t, 0, 1), .88f))), .62f) * (t < 1 ? 1.f : .0f); }

    void leaf(Mesh& face, Mesh* back, CurveSet& stalks, Rng& r, Vec3 foot, Vec3 dir, Vec3 light, float len, float tint) {
        float stalk = len * r.range(.13f, .19f);
        Vec3 base = foot + dir * stalk;
        float width = len * r.range(.185f, .225f), fold = r.range(.10f, .34f), curl = r.range(-.03f, .24f);
        Vec3 tangent = normalize(dir - up * r.range(.0f, .25f));
        Rng twin = r;
        stalks.add_strand({foot, base, base + tangent * (.35f * len)}, {.0021f, .0018f, .0008f}, tint);
        lamina(face, r, base, tangent, light, len, width, 8, fold, curl, .012f, tint, oblong);
        if (!back) return;
        // The felted lower skin shares the same shape a hair beneath the cuticle.
        Vec3 n = cross(tangent, normalize(cross(light, tangent)));
        lamina(*back, twin, base - n * .0009f, tangent, light, len, .985f * width, 8, fold, curl, .012f, tint, oblong);
    }

    void cup(Mesh& petals, Mesh& core, Seed key, Vec3 p, Vec3 axis) {
        Rng r(key);
        Basis frame = Basis::from_normal(axis);
        float open = r.range(.25f, 1.0f), size = r.range(.105f, .138f);
        for (int i = 0; i < 10; ++i) {
            int whorl = i < 3 ? 0 : i < 6 ? 1 : 2;
            float a = i * kTwoPi / 3 + whorl * .7f + r.range(-.16f, .16f);
            Vec3 side = frame.to_world(radial(a));
            float lift = lerpf(1.7f, .30f, open) + (2 - whorl) * -.32f + r.range(-.12f, .12f);
            Vec3 dir = normalize(side + axis * std::max(.05f, lift + .5f));
            float len = size * r.range(.90f, 1.08f), fold = r.range(.24f, .46f), tint = r.range(-.4f, .4f);
            lamina(petals, r, p + side * .008f + axis * (.004f * whorl), dir, normalize(axis - side * .4f), len, .33f * len, 6, fold, -.34f, 0, tint,
                   [](float t) { return .22f + .78f * std::pow(std::max(0.f, std::sin(kPi * clampf(.04f + .84f * std::pow(t, 1.25f), 0, 1))), .8f) * (t > .99f ? .55f : 1); });
        }
        seed_cone(core, key.child("core"), p, axis, .034f, .011f);
    }

    void seed_cone(Mesh& m, Seed key, Vec3 p, Vec3 axis, float len, float wide) {
        Basis frame = Basis::from_normal(axis);
        Rng r(key);
        uint32_t base = m.positions.size();
        constexpr int sides = 12, rings = 10;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i < sides; ++i) {
                float t = float(j) / rings;
                float knob = (i + j) % 2 ? 1.16f : .86f;
                float w = wide * std::pow(std::max(0.f, std::sin(kPi * clampf(.10f + .87f * t, 0, 1))), .6f) * knob;
                m.positions.push_back(p + axis * (len * t) + frame.to_world(radial(kTwoPi * i / sides)) * w);
                SurfaceAttrs a;
                a.color_jitter = r.range(-.8f, .9f);
                a.ao = knob > 1 ? 1 : .5f;
                m.attrs.push_back(a);
                if (!j) continue;
                uint32_t a0 = base + (j - 1) * sides + i, b0 = base + (j - 1) * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a0, b0, b0 + sides, a0, b0 + sides, a0 + sides});
            }
    }

    // Leaves crowd into false whorls at the shoot tips. `kind` 1 opens a
    // flower in the terminal whorl and 2 carries a ripening cone.
    void spray(int variant, int kind) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Magnolia shoot " + std::to_string(variant);
        auto wood_curves = strands("Shoots", twig, twigs, Type::RoundBSpline);
        auto stalks = strands("Petioles", vein, leaves);
        Mesh upper = surface("Cuticle", gloss, leaves), fresh = surface("New leaves", flush, leaves);
        Mesh lower = surface("Indumentum", felt, leaves);
        Mesh petals = surface("Tepals", tepal, flower), core = surface("Pistils", pistil, flower), pod = surface("Seed cone", cone, fruit);
        auto shoot = [&](Seed shoot_key, Vec3 base, Vec3 axis, float len, float girth, int count, bool tip) {
            Rng g(shoot_key);
            Vec3 mid = base + axis * (.5f * len) + g.unit_sphere() * (.06f * len);
            Vec3 end = mid + normalize(axis + Vec3{.22f, 0, 0}) * (.5f * len);
            wood_curves.add_strand({base, mid, end}, {girth, .85f * girth, .0033f}, g.range(-.4f, .4f));
            float roll = g.uniform() * kTwoPi;
            Vec3 dir = normalize(end - mid);
            for (int i = 0; i < count; ++i) {
                Rng b(shoot_key.child("leaf", i));
                float t = float(i) / count;
                float s = 1 - .62f * std::pow(1 - t, 1.6f);
                Vec3 foot = s < .5f ? lerp(base, mid, 2 * s) : lerp(mid, end, 2 * s - 1);
                Vec3 side = Basis::from_normal(dir).to_world(radial(roll + i * golden_angle));
                Vec3 out_dir = normalize(side + dir * (b.range(.10f, .45f) + .85f * t * t));
                float size = b.range(.145f, .215f) * (1 - .22f * t);
                Vec3 light = normalize(dir * .7f + Vec3{1.0f, 0, 0} + b.unit_sphere() * .28f);
                bool pale = t > .82f && b.chance(.45f);
                leaf(pale ? fresh : upper, &lower, stalks, b, foot, out_dir, light, size, b.range(-.7f, .7f));
            }
            if (tip && kind == 1) cup(petals, core, shoot_key.child("flower"), end + dir * .045f, normalize(dir + Vec3{.5f, 0, 0}));
            if (tip && kind == 2) seed_cone(pod, shoot_key.child("cone"), end + dir * .015f, dir, .085f, .021f);
            return mid;
        };
        float len = r.range(.20f, .32f);
        Vec3 fork = shoot(key.child("axis"), {}, normalize(Vec3{.15f, 0, 1}), len, .0060f, 13, true);
        for (int j = 0; j < 2; ++j) {
            Seed side = key.child("lateral", j);
            Rng g(side);
            Vec3 dir = radial(kPi * j + g.range(-.6f, .6f));
            dir = normalize(dir + up * g.range(.45f, 1.0f));
            shoot(side, fork, dir, len * g.range(.65f, 1.0f), .0046f, 9, false);
        }
        for (Mesh* m : {&upper, &fresh, &lower, &petals, &core, &pod}) {
            if (m->empty()) continue;
            geom_ops::compute_normals(*m);
            p.meshes.push_back(std::move(*m));
        }
        p.curves.push_back(std::move(wood_curves));
        p.curves.push_back(std::move(stalks));
        prototype(std::move(p));
    }

    void canopy(int plain, int flowering, int fruiting) {
        for (size_t i = 1; i < tree.nodes.size(); ++i) {
            const auto& a = tree.nodes[i];
            if (a.order == 0 || a.part == roots || reach[i] > .075f * height) continue;
            Seed key = seed.child("canopy", i);
            Rng r(key);
            float level = a.pos.z / height;
            if (r.chance(saturate(1.7f * env.burn_severity - level)) || r.chance(.25f * env.wind_damage)) continue;
            bool end = reach[i] == 0;
            if (!end && !r.chance(.60f)) continue;
            Vec3 dir = normalize(a.pos - tree.nodes[a.parent].pos);
            if (!end) dir = normalize(dir * .4f + r.unit_sphere() * .8f + flat(a.pos) * .8f + up * .3f);
            dir = normalize(dir + up * (.28f - .6f * env.snow_load));
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            float sun = r.range(.80f, 1.20f), warm = r.range(-.08f, .12f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
            st.scorch = .5f * env.burn_severity * (1 - level);
            int variant = r.range_int(0, plain - 1);
            bool rim = end && length(Vec3{a.pos.x, a.pos.y, 0}) > .28f * spread * outline(clampf(level - .1f, 0, 1));
            if (rim && r.chance(.17f * bloom)) variant = plain + r.range_int(0, flowering - 1);
            else if (rim && r.chance(.12f * autumn)) variant = plain + flowering + r.range_int(0, fruiting - 1);
            Vec3 light = up + flat(a.pos) * .3f + r.unit_sphere() * .35f;
            out.instances[variant].add(orient(a.pos, dir, light, r.range(.85f, 1.15f) * clampf(height / 16, .75f, 1.15f)), st);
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
        h.preferred_camera_dist = 1.9f * height;
        h.preferred_target_z = .48f * height;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material;
        h.accent_radius = std::min(8.f, .7f * spread);
        h.grass_density = .8f;
        humus(150);
        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("fallen", i));
            Prototype p;
            p.name = "Fallen magnolia leaves";
            Mesh shed = surface("Leathery leaves", dry, litter);
            auto stalks = strands("Dry petioles", twig, litter);
            for (int j = 0; j < 8; ++j) {
                Vec2 d = r.disk() * .26f;
                Vec3 dir = radial(r.uniform() * kTwoPi), light = r.chance(.6f) ? up : -up;
                light += r.unit_sphere() * .35f;
                float len = r.range(.13f, .20f), tint = r.range(-.95f, .8f);
                leaf(shed, nullptr, stalks, r, {d.x, d.y, r.range(.008f, .03f)}, dir, light, len, tint);
            }
            geom_ops::compute_normals(shed);
            p.meshes.push_back(std::move(shed));
            p.curves.push_back(std::move(stalks));
            prototype(std::move(p));
        }
        strew(first, 4, "drift", 1150, .56f * spread, .62f, .42f, 1.25f);
        prunings(170, .45f * spread, .007f);
    }

    void grow() {
        constexpr int plain = 7, flowering = 2, fruiting = 2;
        for (int i = 0; i < plain + flowering + fruiting; ++i) spray(i, i < plain ? 0 : i < plain + flowering ? 1 : 2);
        framework();
        canopy(plain, flowering, fruiting);
        ground();
        finish(560);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "southern_magnolia";
    out.category = "vegetation.tree";
    Magnolia(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("southern_magnolia", "vegetation.tree", "Dense evergreen southern magnolia (Magnolia grandiflora)", generate)
