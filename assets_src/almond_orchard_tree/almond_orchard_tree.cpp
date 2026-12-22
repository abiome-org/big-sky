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

struct Almond {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    std::vector<float> reach;
    PartId trunk = out.register_part("Grafted trunk", "tree.trunk");
    PartId roots = out.register_part("Surface roots", "tree.root");
    PartId limbs = out.register_part("Vase scaffolds", "tree.branch");
    PartId twigs = out.register_part("Fruiting spurs", "tree.twig");
    PartId leaves = out.register_part("Almond leaves", "tree.foliage");
    PartId blossom = out.register_part("Almond blossom", "tree.flower");
    PartId fruit = out.register_part("Almond hulls", "tree.fruit");
    PartId litter = out.register_part("Orchard litter", "ground.litter");
    PartId soil = out.register_part("Tree row berm", "ground.soil");
    PartId hose = out.register_part("Drip line", "infrastructure.pipe");
    PartId weeds = out.register_part("Row weeds", "ground.grass");
    MaterialId bark, twig, live, young, vein, dry, petal, throat, anther, hull, loam, poly;
    float height, radius, spread, phase, bloom, leafing, gold;
    std::array<Vec3, 5> toes;

    Almond(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(5.7f, 6.4f) * (.62f + .56f * env.age)), 2.4f, 9);
        float dbh = height * r.range(.040f, .047f);
        radius = .5f * clampf(params.get_float("dbh", dbh), .06f, .7f);
        spread = clampf(params.get_float("spread", height * r.range(.92f, 1.02f)), 1.8f, 10);
        phase = r.uniform() * kTwoPi;
        for (int i = 0; i < int(toes.size()); ++i)
            toes[i] = radial(phase + kTwoPi * i / toes.size() + r.range(-.3f, .3f));
        // Bloom opens on bare wood and leaves follow as the petals drop.
        bloom = smoothstep(.10f, .17f, env.season) * (1 - smoothstep(.27f, .35f, env.season));
        leafing = smoothstep(.20f, .37f, env.season) * (1 - .97f * smoothstep(.80f, .95f, env.season));
        gold = smoothstep(.66f, .82f, env.season);
        tree.name = "Prunus dulcis";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Almond bark";
        m.reflectance = spectrum({.088f, .070f, .056f}, .21f);
        m.roughness = .92f;
        m.bump_scale = 120;
        m.bump_strength = .7f;
        // Weathered cork scatters broadly even when damp.
        m.ior = 1.36f;
        m.coat_roughness = .86f;
        m.weathering_tint = {.034f, .028f, .021f};
        m.density_kg_m3 = 760;
        bark = lib.register_material(m);
        m.name = "Almond spur wood";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.112f, .080f, .056f}, .27f);
        m.bump_strength = .2f;
        twig = lib.register_material(m);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .55f;
        leaf.coat_weight = .12f;
        leaf.coat_roughness = .40f;
        leaf.ior = 1.38f;
        leaf.bump_scale = 240;
        leaf.bump_strength = .06f;
        leaf.weathering_tint = {.13f, .105f, .055f}; // Hull-split season dust
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 through, float nir, float nir_through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(through, nir_through);
            return lib.register_material(leaf);
        };
        live = pigment("Almond leaf", lerp({.066f, .094f, .036f}, {.34f, .23f, .035f}, gold),
                       lerp({.036f, .070f, .012f}, {.23f, .145f, .012f}, gold), .51f, .39f);
        young = pigment("Almond extension leaf", lerp({.092f, .131f, .042f}, {.27f, .22f, .04f}, gold),
                        lerp({.060f, .105f, .016f}, {.2f, .15f, .014f}, gold), .53f, .40f);
        vein = pigment("Almond midrib", {.19f, .21f, .085f}, {.06f, .08f, .02f}, .50f, .22f);
        leaf.coat_weight = 0;
        leaf.roughness = .85f;
        dry = pigment("Dry almond leaf", {.235f, .150f, .066f}, {.10f, .055f, .018f}, .42f, .2f);
        leaf.micro_detail = MicroDetailType::None;
        leaf.weathering_tint = {.5f, .4f, .36f};
        petal = pigment("Almond petal", {.68f, .555f, .585f}, {.21f, .145f, .16f}, .64f, .28f);
        throat = pigment("Almond petal claw", {.52f, .17f, .27f}, {.16f, .04f, .07f}, .60f, .25f);
        anther = pigment("Almond anther", {.55f, .37f, .08f}, {}, .6f, 0);
        leaf.mat_class = MaterialClass::OpaqueDielectric;
        leaf.bump_strength = .1f;
        hull = pigment("Almond hull felt", lerp({.135f, .160f, .080f}, {.21f, .15f, .082f}, smoothstep(.55f, .7f, env.season)),
                       {}, .45f, 0);

        auto earth = lib.get(mat_id(B::SierraSoil));
        earth.name = "Sandy orchard loam";
        earth.reflectance = spectrum({.094f, .066f, .041f}, .160f);
        earth.bump_scale = 34;
        earth.moisture_darkening = .56f;
        loam = lib.register_material(earth);
        auto tube = lib.get(mat_id(B::DefaultNeutral));
        tube.name = "Black polyethylene";
        tube.reflectance = spectrum({.021f, .021f, .022f}, .03f);
        tube.roughness = .52f;
        poly = lib.register_material(tube);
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

    Vec3 flare(Vec3 normal, float z) const {
        Vec3 h = flat(normal);
        float lobe = 0;
        for (Vec3 t : toes) lobe += std::pow(saturate(dot(h, t)), 14.f);
        float foot = 1 - smoothstep(-.05f, .42f, z);
        // The scion overgrows the rootstock at the bud union.
        float union_swell = std::exp(-std::pow((z - .24f) / .055f, 2.f)) * (.6f + .5f * gradient_noise(h * 2 + up * z));
        return h * (radius * (foot * foot * (.10f + .62f * lobe) + .13f * union_swell));
    }

    // Short, curling plates that lift along horizontal and vertical checks.
    // Young limbs stay smooth and banded with corky lenticels.
    Bark periderm(Vec3 p, Vec3, Vec3 around, float along, float w, Vec3 offset) const {
        Vec3 q = around * (w * 30) + up * (along * 8.5f) + offset;
        q += Vec3(.95f * fbm(q * .7f, 3) + .22f * gradient_noise(q * 3.1f));
        Vec2 cell = worley_noise(q);
        // Checks fade in and out, so plates run together into broken ridges.
        float broken = smoothstep(-.32f, .18f, gradient_noise(q * .9f + Vec3(3.7f)));
        float edge = 1 - broken * (1 - smoothstep(.01f, .13f, cell.y - cell.x));
        float fibre = fbm(around * (w * 90) + up * (along * 17) + offset, 3);
        float split = 1 - smoothstep(.0f, .11f, std::abs(gradient_noise(around * (w * 17) + up * (along * 2.6f) + offset)));
        float age = smoothstep(.022f, .085f, w);
        float open = saturate(edge * (1 - .85f * split) + .18f * fibre);
        float curl = edge * (1 - smoothstep(.2f, .75f, cell.x));
        float lenticel = smoothstep(.38f, .55f, gradient_noise(around * (w * 55) + up * (along * 210) + offset));
        Bark b;
        b.lift = age * std::min(.0075f, .055f * w) * (open - .6f + .12f * curl + .95f * fibre)
               + (1 - age) * .0011f * lenticel;
        b.open = lerpf(1, open, age);
        Vec3 plate = lerp({.105f, .088f, .073f}, {.073f, .057f, .045f}, saturate(.5f + 1.3f * fibre));
        Vec3 smooth = lerp({.082f, .062f, .050f}, {.15f, .118f, .092f}, .6f * lenticel);
        b.rgb = lerp(smooth, lerp({.019f, .014f, .011f}, plate, open), age);
        float crust = smoothstep(.16f, .42f, fbm(p * 9 + offset, 3)) * (.25f + .3f * env.moisture) * open;
        b.rgb = lerp(b.rgb, {.17f, .165f, .105f}, .55f * crust);
        b.nir = lerpf(.13f, .25f, open) + .08f * crust;
        return b;
    }

    void framework() {
        float fork = .155f * height;
        Vec3 lean = radial(phase + 1) * (.04f + .5f * env.wind_damage);
        node(-1, {0, 0, -.4f}, trunk, 0);
        int top = 0;
        for (int i = 1; i <= 9; ++i) {
            float t = i / 9.f;
            float z = lerpf(-.4f, fork, t);
            top = node(top, up * z + lean * (std::max(0.f, z) * t) + radial(phase + 5 * t) * (.018f * t), trunk, 0);
        }
        int crown = int(tree.nodes.size());
        // Three or four primaries leave the head within a hand's breadth and
        // split once more before they enter the leaf canopy.
        int primaries = Rng(seed.child("primaries")).range_int(3, 4);
        for (int i = 0; i < primaries; ++i) {
            Seed key = seed.child("primary", i);
            Rng r(key);
            float a = phase + kTwoPi * i / primaries + r.range(-.24f, .24f);
            float run = spread * r.range(.115f, .165f);
            Vec3 elbow = tree.nodes[top].pos + radial(a) * run + up * (height * r.range(.15f, .20f));
            int joint = sweep(key, top - i % 2, elbow, -.05f, .055f, 6, 1);
            for (int j = 0; j < 2; ++j) {
                float turn = a + (j ? 1 : -1) * r.range(.24f, .52f);
                float level = r.range(.60f, .74f);
                Vec3 end = radial(turn) * (spread * r.range(.21f, .30f)) + up * (height * level) + lean * level;
                sweep(key.child("secondary", j), joint, end, -.04f, .07f, 9, 2);
            }
        }
        // Leaf area sits on the outside of an open bowl. Pruning keeps the
        // middle clear and the skirt above tractor height.
        std::vector<Vec3> light;
        Vec3 offset = Rng(seed.child("gaps")).unit_sphere() * 17;
        float lo = .27f * height;
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("light", i));
            Vec2 d = r.disk();
            float z = r.range(lo, height);
            float t = (z - lo) / (height - lo);
            float profile = std::pow(std::max(0.f, std::sin(kPi * std::pow(clampf(t, .03f, .985f), .96f))), .66f);
            Vec3 p{d.x * spread * .5f, d.y * spread * .5f, z};
            float side = length(d) / profile;
            float lobes = fbm(p * (4.6f / height) + offset, 3);
            if (side > .96f + 1.05f * lobes) continue;
            float bowl = smoothstep(.10f, .44f, length(d) + .30f * (1 - t));
            float density = .25f * bowl * (.35f + .65f * side) * (1 + 2.6f * lobes);
            float loss = env.wind_damage * smoothstep(-.2f, .7f, dot(flat(p), radial(phase)));
            if (!r.chance(saturate(density) * (1 - .7f * loss))) continue;
            light.push_back(p + lean * t);
        }
        float step = .028f * height;
        colonize(seed.child("shoots"), crown, std::move(light), step, 1.25f * step, up * .16f - up * (.2f * env.snow_load), .24f);
        thicken(.0036f);
        for (int i = 0; i < int(toes.size()); ++i) {
            Seed key = seed.child("toe", i);
            Rng r(key);
            Vec3 across = cross(up, toes[i]);
            float len = radius * r.range(3.4f, 5.2f), girth = radius * r.range(.26f, .40f), bend = r.range(-.4f, .4f);
            int last = 3;
            for (int j = 1; j <= 8; ++j) {
                float t = j / 8.f;
                Vec3 p = toes[i] * (len * t) + across * (len * bend * t * t);
                p.z = berm(p.x, p.y) + .11f * std::exp(-4 * t) - .035f - .22f * t * t;
                last = node(last, p, roots, 1, girth * (1 - .8f * t));
            }
        }
        wood(.021f, .0062f);
    }

    void petals(Mesh& corolla, Mesh& claw, CurveSet& stamens, Seed key, Vec3 p, Vec3 axis) {
        Rng r(key);
        float roll = r.uniform() * kTwoPi, open = r.range(.12f, .75f), size = r.range(.0185f, .0235f);
        Basis frame = Basis::from_normal(axis);
        auto shape = [](float t) { return std::pow(std::max(0.f, std::sin(kPi * clampf(.05f + .83f * t, 0, 1))), .7f) * (t > .93f ? .72f : 1); };
        for (int i = 0; i < 5; ++i) {
            Vec3 out_dir = frame.to_world(radial(roll + kTwoPi * i / 5 + r.range(-.1f, .1f)));
            Vec3 dir = normalize(out_dir + frame.normal * open);
            lamina(corolla, r, p + dir * .002f, dir, frame.normal, size, .0105f, 4, .22f, -.16f, 0, r.range(-.5f, .8f), shape);
            lamina(claw, r, p + frame.normal * .0006f, dir, frame.normal, .0065f, .0026f, 1, .1f, 0, 0, 0,
                   [](float t) { return 1 - .7f * t; });
        }
        for (int i = 0; i < 9; ++i) {
            Vec3 dir = normalize(frame.normal + frame.to_world(radial(i * golden_angle)) * r.range(.15f, .6f));
            float len = r.range(.008f, .012f);
            stamens.add_strand({p, p + dir * (.86f * len), p + dir * len}, {.00018f, .00016f, .0007f}, r.range(-.5f, .5f));
        }
    }

    void nut(Mesh& m, Seed key, Vec3 p, Vec3 axis) {
        Rng r(key);
        float len = r.range(.032f, .042f);
        Vec3 flatten = Basis::from_normal(axis).to_world(radial(r.uniform() * kTwoPi)), across = cross(axis, flatten);
        uint32_t base = m.positions.size();
        constexpr int sides = 9, rings = 7;
        for (int j = 0; j <= rings; ++j) {
            float t = float(j) / rings;
            float w = len * .37f * std::pow(std::max(0.f, std::sin(kPi * clampf(t, .02f, .985f))), .62f) * (1.1f - .3f * t);
            for (int i = 0; i < sides; ++i) {
                Vec3 d = radial(kTwoPi * i / sides);
                float suture = i == 0 ? .86f : 1;
                m.positions.push_back(p + axis * (len * t) + (flatten * (.72f * d.y) + across * (d.x * suture)) * w);
                SurfaceAttrs a;
                a.color_jitter = r.range(-.4f, .5f);
                m.attrs.push_back(a);
                if (!j) continue;
                uint32_t a0 = base + (j - 1) * sides + i, b0 = base + (j - 1) * sides + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a0, b0, b0 + sides, a0, b0 + sides, a0 + sides});
            }
        }
    }

    // A season's extension growth with fruiting spurs on the older wood below.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Almond shoot " + std::to_string(variant);
        auto wood_curves = strands("Shoots", twig, twigs, Type::RoundBSpline);
        auto stalks = strands("Petioles", vein, leaves);
        auto stamens = strands("Stamens", anther, blossom);
        Mesh blades = surface("Leaves", live, leaves), fresh = surface("Tip leaves", young, leaves);
        Mesh husk = surface("Hulls", hull, fruit);
        Mesh corolla = surface("Petals", petal, blossom), claw = surface("Petal claws", throat, blossom);
        auto willow = [](float t) { return .10f + std::pow(std::max(0.f, std::sin(kPi * std::pow(t, .74f))), .85f) * (t < 1 ? 1.f : 0.f); };
        auto leaf = [&](Seed leaf_key, Vec3 foot, Vec3 dir, bool tip) {
            Rng g(leaf_key);
            if (!g.chance(leafing * (.35f + .65f * leafing))) return;
            float len = g.range(.070f, .118f) * (tip ? .78f : 1) * (.55f + .45f * leafing);
            float stalk = len * g.range(.16f, .25f);
            Vec3 droop = normalize(dir - up * g.range(.05f, .45f));
            Vec3 base = foot + dir * stalk;
            stalks.add_strand({foot, base, base + droop * (.8f * len)}, {.0007f, .0006f, .0002f});
            Vec3 light = normalize(Vec3{1, 0, 0} + g.unit_sphere() * .75f);
            float width = len * g.range(.098f, .128f), fold = g.range(.25f, .75f), curl = g.range(.02f, .36f);
            float tint = g.range(-.8f, .7f);
            lamina(tip ? fresh : blades, g, base, droop, light, len, width, 8, fold, curl, .055f, tint, willow);
        };
        auto shoot = [&](Seed shoot_key, Vec3 base, Vec3 axis, float len, float girth, bool spurs) {
            Rng g(shoot_key);
            std::vector<Vec3> pts{base};
            std::vector<float> radii{girth};
            for (int i = 1; i <= 5; ++i) {
                axis = normalize(axis + g.unit_sphere() * .16f + Vec3{.05f, 0, 0});
                pts.push_back(pts.back() + axis * (len / 5));
                radii.push_back(lerpf(girth, .0011f, i / 5.f));
            }
            wood_curves.add_strand(pts, radii, g.range(-.5f, .5f));
            int count = int(len / .021f);
            float roll = g.uniform() * kTwoPi;
            for (int i = 0; i <= count; ++i) {
                float t = (i + .3f) / (count + .3f);
                float s = t * 5;
                int k = std::min(int(s), 4);
                Vec3 foot = lerp(pts[k], pts[k + 1], s - k);
                Vec3 dir = normalize(pts[k + 1] - pts[k]);
                Vec3 side = Basis::from_normal(dir).to_world(radial(roll + i * golden_angle));
                Seed bud = shoot_key.child("bud", i);
                Rng b(bud);
                bool rosette = spurs && t < .72f && b.chance(.42f);
                if (!rosette) {
                    leaf(bud, foot, normalize(dir * b.range(.45f, 1.1f) + side), t > .7f);
                    if (b.chance(.5f * bloom)) petals(corolla, claw, stamens, bud.child("flower"), foot + side * .008f, normalize(side + dir * .3f));
                    continue;
                }
                Vec3 end = foot + normalize(side + dir * .5f) * b.range(.014f, .034f);
                wood_curves.add_strand({foot, lerp(foot, end, .5f), end}, {.0021f, .0019f, .0021f}, .2f);
                int whorl = b.range_int(4, 6);
                for (int w = 0; w < whorl; ++w) {
                    Vec3 out_dir = Basis::from_normal(side).to_world(radial(w * golden_angle + roll));
                    leaf(bud.child("whorl", w), end, normalize(side * b.range(.5f, 1.2f) + out_dir), false);
                }
                for (int w = 0; w < 3; ++w)
                    if (b.chance(.92f * bloom)) {
                        Vec3 out_dir = normalize(side * .7f + Basis::from_normal(side).to_world(radial(w * 2.1f + roll)));
                        petals(corolla, claw, stamens, bud.child("flower", w), end + out_dir * .011f, out_dir);
                    }
                float crop = smoothstep(.33f, .42f, env.season) * (1 - smoothstep(.68f, .76f, env.season));
                if (b.chance(.42f * crop)) nut(husk, bud.child("nut"), end, normalize(side * .5f - up * .3f + b.unit_sphere() * .4f));
            }
            return pts;
        };
        float len = r.range(.34f, .50f);
        auto stem = shoot(key.child("axis"), {}, normalize(Vec3{.12f, 0, 1}), len, .0036f, true);
        for (int j = 0; j < 4; ++j) {
            Seed side = key.child("lateral", j);
            Rng g(side);
            float a = golden_angle * j + g.range(-.3f, .3f);
            Vec3 dir = normalize(radial(a) + up * g.range(.5f, 1.2f));
            shoot(side, stem[j + (j < 2)], dir, len * g.range(.38f, .66f), .0024f, j < 2);
        }
        for (Mesh* m : {&blades, &fresh, &husk, &corolla, &claw}) {
            if (m->empty()) continue;
            geom_ops::compute_normals(*m);
            p.meshes.push_back(std::move(*m));
        }
        for (CurveSet* c : {&wood_curves, &stalks, &stamens})
            if (!c->empty()) p.curves.push_back(std::move(*c));
        prototype(std::move(p));
    }

    void canopy(uint32_t first, int variants) {
        for (size_t i = 1; i < tree.nodes.size(); ++i) {
            const auto& a = tree.nodes[i];
            if (a.order != 3 || reach[i] > .13f * height) continue;
            Seed key = seed.child("canopy", i);
            Rng r(key);
            float level = a.pos.z / height;
            float singe = saturate(1.7f * env.burn_severity - level);
            if (r.chance(singe) || r.chance(.3f * env.wind_damage)) continue;
            bool end = reach[i] == 0;
            if (!end && !r.chance(.62f)) continue;
            Vec3 dir = normalize(a.pos - tree.nodes[a.parent].pos);
            if (!end) dir = normalize(dir * .5f + r.unit_sphere() + flat(a.pos) * .5f + up * .3f);
            dir = normalize(dir + up * (.25f - .7f * env.snow_load));
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            float sun = r.range(.84f, 1.16f);
            float warm = r.range(-.10f, .10f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * sun;
            st.scorch = .5f * env.burn_severity * (1 - level);
            int variant = r.range_int(0, variants - 1);
            Vec3 light = up + r.unit_sphere() * .5f;
            out.instances[first + variant].add(orient(a.pos, dir, light, r.range(.78f, 1.14f) * clampf(height / 6, .7f, 1.2f)), st);
        }
    }

    // The tree row is graded into a low bank along X that sheds winter rain
    // from the crown of the root and carries the drip lines.
    float berm(float x, float y) const {
        Vec3 q{x, y, 0};
        float ends = 1 - smoothstep(.20f, .57f, std::abs(x) / spread + .09f * gradient_noise(q * .9f));
        float bank = 1 - smoothstep(.18f, 1.16f, std::abs(y) + .16f * fbm(q * 1.1f + up * 3, 3));
        float clods = .022f * fbm(q * 5.5f, 4) + .008f * gradient_noise(q * 27);
        return -.05f + (.25f * bank + .055f) * ends + clods * ends * bank;
    }

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_camera_dist = 2 * height;
        h.preferred_target_z = .50f * height;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = .7f * spread;
        h.grass_density = .5f;
        float lx = .62f * spread, ly = 1.5f;
        // Raise the terrain beneath the loam too, so a sloping site meets the
        // bank without a step.
        CutoutVolume row;
        row.kind = CutoutVolume::Kind::EmbankmentBerm;
        row.half_extents = {.16f * spread, .22f, .5f};
        row.target_z = .13f;
        row.blend_width = 1.05f;
        out.cutouts.push_back(row);
        auto grade = [&](float x, float y) {
            return std::max(berm(x, y), geom_ops::sample_terrain_height(x, y, h, out.cutouts, seed));
        };
        Mesh m = surface("Orchard berm", loam, soil);
        m.double_sided = false;
        constexpr int nx = 230, ny = 100;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = lx * (2.f * i / nx - 1), y = ly * (2.f * j / ny - 1);
                Vec3 p{x, y, berm(x, y)};
                uint32_t k = m.positions.size();
                m.positions.push_back(p);
                SurfaceAttrs a;
                a.height_above_ground = .3f;
                a.color_jitter = clampf(2.2f * fbm(p * 3, 4), -1, 1);
                // Emitters wet round onion-shaped patches at half-metre spacing.
                float drip = std::abs(std::abs(y) - .46f);
                float along = std::abs(x - std::round(x / .9f) * .9f);
                a.moisture = (.35f + .5f * env.moisture) * (1 - smoothstep(.08f, .34f, std::hypot(drip, along) + .1f * gradient_noise(p * 6)));
                m.attrs.push_back(a);
                if (i && j) m.indices.insert(m.indices.end(), {k - nx - 2, k - nx - 1, k, k, k - 1, k - nx - 2});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        auto pipe = strands("Drip hose", poly, hose, Type::RoundBSpline);
        for (float side : {-1.f, 1.f}) {
            std::vector<Vec3> pts;
            for (int i = 0; i <= 60; ++i) {
                float x = lx * .86f * (i / 30.f - 1);
                float y = side * .46f + .045f * std::sin(x * 1.7f + side) + .02f * gradient_noise({x * 3, side, 0});
                bool end = i == 0 || i == 60;
                pts.push_back({x, y, grade(x, y) + (end ? -.04f : .006f)});
            }
            pipe.add_strand(pts, std::vector<float>(pts.size(), .0085f));
        }
        out.curves.push_back(std::move(pipe));

        auto sticks = strands("Prunings", twig, litter, Type::RoundBSpline);
        for (int i = 0; i < 190; ++i) {
            Rng r(seed.child("pruning", i));
            float x = lx * r.range(-.85f, .85f), y = r.range(-1.15f, 1.15f), w = r.range(.0012f, .0042f);
            Vec3 dir = radial(r.uniform() * kTwoPi);
            dir *= r.range(.03f, .13f);
            auto rest = [&](float t) { return Vec3{x + dir.x * t, y + dir.y * t, grade(x + dir.x * t, y + dir.y * t) + w}; };
            sticks.add_strand({rest(-1), rest(0) + up * .003f, rest(1)}, {w, .8f * w, .4f * w}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(sticks));

        uint32_t drift = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("fallen", i);
            Rng r(key);
            Prototype p;
            p.name = "Fallen leaves";
            Mesh cast = surface("Curled leaves", dry, litter), snow = surface("Dropped petals", petal, litter);
            for (int j = 0; j < 7; ++j) {
                Vec2 d = r.disk() * .13f;
                Vec3 dir = radial(r.uniform() * kTwoPi);
                Vec3 light = up + r.unit_sphere() * .4f;
                float len = r.range(.055f, .10f), fold = r.range(.3f, 1.1f), curl = r.range(-.35f, .05f), tint = r.range(-.9f, .6f);
                lamina(cast, r, {d.x, d.y, .006f}, dir, light, len, .108f * len, 5, fold, curl, .05f, tint,
                       [](float t) { return .08f + std::sin(kPi * std::pow(t, .75f)); });
            }
            for (int j = 0; j < int(26 * bloom); ++j) {
                Vec2 d = r.disk() * .16f;
                Vec3 dir = radial(r.uniform() * kTwoPi);
                float tint = r.range(-.4f, .6f);
                lamina(snow, r, {d.x, d.y, .004f}, dir, up + r.unit_sphere() * .3f, .019f, .009f, 3, .2f, -.2f, 0, tint,
                       [](float t) { return std::sin(kPi * clampf(.06f + .8f * t, 0, 1)); });
            }
            for (Mesh* mesh : {&cast, &snow}) {
                if (mesh->empty()) continue;
                geom_ops::compute_normals(*mesh);
                p.meshes.push_back(std::move(*mesh));
            }
            prototype(std::move(p));
        }
        auto settle = [&](Rng& r, float bias) {
            float x = lx * r.range(-1.05f, 1.05f), y = r.range(-1, 1) * (bias + .4f);
            return Vec3{x, y, grade(x, y) + .001f};
        };
        for (int i = 0; i < int(420 + 1300 * gold + 700 * bloom); ++i) {
            Rng r(seed.child("drift", i));
            Vec3 p = settle(r, 1.7f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.55f, 1.1f));
            Vec3 light = radial(r.uniform() * kTwoPi);
            out.instances[drift + i % 4].add(orient(p, up, light, r.range(.75f, 1.15f)), st);
        }
        uint32_t tufts = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("tuft", i));
            Prototype p;
            p.name = "Row weeds";
            auto green = strands("Green blades", mat_id(B::LiveGrass), weeds), straw = strands("Dry blades", mat_id(B::DryGrass), weeds);
            for (int j = 0; j < 42; ++j) {
                Vec3 dir = radial(r.uniform() * kTwoPi);
                Vec3 foot = dir * r.range(0, .05f) - up * .015f;
                float len = r.range(.04f, .15f), lean = r.range(.2f, 1.f), w = r.range(.0010f, .0022f);
                auto& set = r.chance(.25f + .6f * env.moisture + .2f * bloom) ? green : straw;
                set.add_strand({foot, foot + (up + dir * (.3f * lean)) * (.55f * len), foot + (up * (1 - .4f * lean) + dir * lean) * len},
                               {w, .8f * w, .0001f}, r.range(-.8f, .6f));
            }
            for (CurveSet* c : {&green, &straw})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            prototype(std::move(p));
        }
        for (int i = 0; i < 900; ++i) {
            Rng r(seed.child("weed", i));
            Vec3 p = settle(r, 1.6f);
            // Strip spray keeps the bank clean. Weeds hold on at its foot.
            float cover = smoothstep(.5f, 1.4f, std::abs(p.y)) * (.45f + 1.1f * fbm(p * 1.3f, 3));
            if (!r.chance(cover)) continue;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.45f, .95f));
            Vec3 light = radial(r.uniform() * kTwoPi);
            out.instances[tufts + i % 4].add(orient(p, up, light, r.range(.6f, 1.4f)), st);
        }
    }

    void grow() {
        constexpr int variants = 9;
        for (int i = 0; i < variants; ++i) spray(i);
        framework();
        canopy(0, variants);
        ground();
        double volume = 0;
        for (const auto& a : tree.nodes)
            if (a.parent >= 0) volume += kPi * a.radius * a.radius * length(a.pos - tree.nodes[a.parent].pos);
        out.estimated_mass_kg = 1.15 * 760 * volume;
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
        compact(out);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "almond_orchard_tree";
    out.category = "vegetation.tree";
    Almond(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("almond_orchard_tree", "vegetation.tree",
                    "Irrigated Central Valley almond (Prunus dulcis) with vase scaffolds on a drip-line berm", generate)
