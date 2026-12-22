#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

// Local X follows the axis of a shoot and local Z is the normal of its face.
Mat4 frame(Vec3 p, Vec3 axis, Vec3 face, float size) {
    Vec3 x = normalize(axis);
    Vec3 z = face - x * dot(face, x);
    z = length_sq(z) > 1e-6f ? normalize(z) : Basis::from_normal(x).tangent;
    return Mat4::from_basis(x * size, cross(z, x) * size, z * size, p);
}

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = material;
    c.part = part;
    return c;
}

// Bark relief and colour at one point of the stem.
struct Skin {
    float lift;
    Vec3 rgb;
    float nir, shade;
};

struct Hemlock {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    CurveSet twigs;
    PartId stem = out.register_part("Furrowed bole", "tree.trunk");
    PartId roots = out.register_part("Surface roots", "tree.root");
    PartId limbs = out.register_part("Tiered boughs", "tree.branch");
    PartId dead = out.register_part("Shaded-out limbs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Two-ranked needles", "tree.foliage");
    PartId cones = out.register_part("Pendent cones", "tree.cone");
    PartId litter = out.register_part("Needle duff", "ground.litter");
    PartId stone = out.register_part("Mossy fieldstone", "ground.rock");
    PartId herb = out.register_part("Woodland sedge", "ground.grass");
    PartId fern = out.register_part("Christmas fern", "ground.fern");
    MaterialId bark, limb_bark, deadwood, shoot_wood, needle, flush, band, straw, scales, frond_leaf;
    float height, top, radius, crown, spread, phase, sway, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0;

    static constexpr int fans = 9;
    static constexpr float green_density = 800, nod = 1.5f;

    Hemlock(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float tall = r.range(23, 28), girthy = r.range(.024f, .029f), wide = r.range(.185f, .21f);
        height = clampf(params.get_float("height", tall * (.62f + .58f * env.age)), 4, 50);
        radius = .5f * clampf(params.get_float("dbh", height * girthy * (.7f + .46f * env.age)), .08f, 2);
        float ratio = params.get_float("crown_ratio", .95f - .13f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .98f));
        spread = params.get_float("crown_radius", height * wide);
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        sway = .006f * height;
        lean = radial(phase) * (height * (.012f + .07f * env.wind_damage));
        top = height - nod * .72f;
        tree.name = "Tsuga canadensis";
        materials();
        twigs = strands("Lateral branches", shoot_wood, twig, Type::RoundBSpline);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Hemlock bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.098f, .064f, .052f}, .225f);
        m.weathering_tint = {.058f, .052f, .044f};
        m.roughness = .85f;
        m.bump_scale = 46;
        m.bump_strength = .6f;
        m.density_kg_m3 = 420;
        bark = lib.register_material(m);
        m.name = "Hemlock limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.082f, .058f, .046f}, .22f);
        limb_bark = lib.register_material(m);
        m.name = "Hemlock shoots";
        m.reflectance = Spectrum12::from_rgb_and_nir({.112f, .070f, .038f}, .26f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Bleached hemlock wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .112f, .094f}, .27f);
        deadwood = lib.register_material(m);

        // Leaf optics follow the TSCA bands of the species index. Curve
        // tints and self-shadowing act on the upper, darker leaf face.
        const Spectrum12 leaf{{.04344f, .04531f, .04692f, .10124f, .13334f, .07961f, .05775f, .04023f, .30775f,
                               .5093f, .5149f, .50609f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.0001f, .00022f, .003f, .046f, .067f, .031f, .0153f, .0016f, .27f, .394f, .389f, .386f}};
                // A ribbon stands in for a rounded needle, which would spread its
        // Fresnel lobe. A lower index keeps level fans from greying over.
        m.ior = 1.2f;
        m.roughness = .60f;
        m.coat_weight = .02f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.034f, .046f, .018f};
        auto blades = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        float spring = 1 - smoothstep(.05f, .2f, std::abs(env.season - .36f));
        needle = blades("Hemlock needles", .45f, {.84f, 1, .40f});
        flush = blades("Hemlock new growth", .62f + .55f * spring, {.95f + .15f * spring, 1.04f, .40f});
        band = blades("Stomatal bands", .52f, {1.05f, 1, 1.35f});
        m.name = "Christmas fern pinnae";
        m.reflectance = Spectrum12::from_rgb_and_nir({.030f, .066f, .016f}, .47f);
        frond_leaf = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Hemlock needle cast";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .066f, .028f}, .38f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Hemlock cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .083f, .040f}, .30f);
        m.bump_scale = 700;
        m.bump_strength = .2f;
        scales = lib.register_material(m);
    }

    // Every prototype owns the instance group with the same index.
    uint32_t prototype(Prototype p) {
        for (auto& m : p.meshes)
            pack(m);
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

    // Shading here is driven by position and vertex attributes, so the UV and
    // tangent buffers left by the tessellators are dead weight.
    static void pack(Mesh& m) {
        m.uvs = {};
        m.tangents = {};
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
    }

    void store(Mesh m) {
        pack(m);
        out.meshes.push_back(std::move(m));
    }

    Vec3 pith(float z) const {
        float t = std::max(z, 0.f) / height;
        return up * z + lean * (t * (.55f + .45f * t)) + radial(phase + 1.9f) * (sway * t * std::sin(5.1f * t));
    }

    int at_height(float z) const {
        auto first = tree.nodes.begin();
        auto it = std::lower_bound(first, first + leader, z, [](const auto& n, float h) { return n.pos.z < h; });
        return int(it - first);
    }

    void trunk() {
        int count = int(top / .24f);
        for (int i = -2; i <= count; ++i) {
            float z = i < 0 ? .3f * i : top * i / count;
            leader = tree.add_node({pith(z), girth(z), int(tree.nodes.size()) - 1, bark, stem, 0, 1 - z / height});
        }
    }

    // A sheet of bark between two heights. Columns stay aligned with the
    // grain, so a narrow furrow never zigzags across the tessellation.
    void shell(const char* name, float z0, float z1, int sides, float step) {
        Mesh m;
        m.name = name;
        m.default_material = bark;
        m.default_part = stem;
        m.albedo_blend = .94f;
        uint32_t rings = 0;
        for (float z = z0;; ++rings) {
            Vec3 c = pith(z);
            float r = girth(z);
            for (int i = 0; i < sides; ++i) {
                float a = kTwoPi * i / sides;
                Skin s = skin(a, z, r);
                m.positions.push_back(c + radial(a) * std::max(.2f * r, r + s.lift));
                m.vertex_albedo.emplace_back(s.rgb, s.nir);
                SurfaceAttrs attr;
                attr.ao = .35f + .65f * s.shade;
                attr.height_above_ground = std::max(z, 0.f);
                attr.sky_exposure = .3f + .4f * s.shade;
                attr.moisture = .3f * env.moisture * (1 - smoothstep(.05f, 1.3f, z));
                attr.drip_factor = .3f * (1 - s.shade);
                m.attrs.push_back(attr);
            }
            if (z >= z1) break;
            z = std::min(z1, z + step * (1 + 2.2f * smoothstep(1.5f, 9, z)));
        }
        for (uint32_t j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * sides + i, b = j * sides + (i + 1) % sides;
                uint32_t c = b + sides, d = a + sides;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        store(std::move(m));
    }

    // Boughs, roots and dead limbs become tubes. Finer branchwood is already
    // held in the twig curves.
    void limb_mesh(int sides, float ridge, float collar) {
        TubeGraph graph;
        std::vector<int> index(tree.nodes.size(), -1);
        for (size_t i = leader + 1; i < tree.nodes.size(); ++i) {
            auto n = tree.nodes[i];
            if (n.order > 1) continue;
            if (n.parent <= leader) {
                const auto& bole = tree.nodes[n.parent];
                auto foot = n;
                foot.pos = bole.pos;
                foot.radius = std::min(collar * n.radius, bole.radius);
                foot.parent = -1;
                n.parent = graph.add_node(foot);
            } else {
                n.parent = index[n.parent];
            }
            index[i] = graph.add_node(n);
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = sides;
        opts.radial_segments_min = 4;
        opts.subdivisions_per_segment = 1;
        opts.bark_ridge_depth = ridge;
        opts.bark_ridge_freq = 7;
        Mesh m = geom_ops::mesh_tube_graph(graph, opts, seed.child("limbs"));
        m.name = "Boughs, roots and dead limbs";
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            auto& a = m.attrs[i];
            float grain = gradient_noise(p * Vec3{17, 17, 9});
            a.height_above_ground = std::max(p.z, 0.f);
            a.sky_exposure = saturate(.45f + .5f * m.normals[i].z);
            a.ao = saturate(.78f + .5f * grain);
            a.color_jitter = clampf(gradient_noise(p * 3.1f) + grain, -1, 1);
            a.moisture = env.moisture * (1 - smoothstep(0, .6f, p.z));
        }
        store(std::move(m));
    }

    // A snapped or shaded-out branch: crooked, tapering and bare.
    void snag(Seed key, float z, float angle, float reach, float width) {
        Rng r(key);
        int node = std::min(leader - 1, at_height(z));
        float pitch = r.range(-.5f, .25f);
        Vec3 d = normalize(radial(angle) + up * pitch);
        Vec3 p = tree.nodes[node].pos + d * (.8f * tree.nodes[node].radius);
        node = tree.add_node({p, width, node, deadwood, dead, 1, 1});
        int steps = 2 + int(reach * 4);
        for (int j = 1; j <= steps; ++j) {
            d = normalize(d + r.unit_sphere() * .22f);
            p += d * (reach / steps);
            node = tree.add_node({p, width * (1 - .74f * j / steps), node, deadwood, dead, 1, 1});
        }
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed.child("floor"));
        return p;
    }

    // Scatter around the stem. A noise threshold rises with distance, so the
    // cover breaks into patches and never ends on a circle.
    template <class Place>
    void around(const char* tag, int count, float inner, float outer, float bias, Place place) {
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child(tag, i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            float f = std::pow(r.uniform(), bias);
            Vec3 p = ground(radial(a) * lerpf(inner, outer, f));
            float patch = gradient_noise(Vec3{p.x, p.y, phase} * .62f) + .5f * gradient_noise(Vec3{p.x, p.y, 9} * 1.9f);
            if (patch < -.62f + .95f * f * f) continue;
            place(key, r, p);
        }
    }

    // Shed foliage and flakes of bark, spread as overlapping drifts.
    void drifts(MaterialId fallen, float leaf, float width, int count, float outer) {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 3; ++v) {
            Prototype p;
            p.name = "Needle drift " + std::to_string(v);
            p.curves.push_back(strands("Shed foliage", fallen, litter));
            p.curves.push_back(strands("Bark flakes", bark, litter));
            Seed key = seed.child("drift", v);
            for (int i = 0; i < 190; ++i) {
                Rng r(key.child("piece", i));
                Vec2 xy = r.disk() * .2f;
                float lift = r.range(.001f, .015f), yaw = r.uniform() * kTwoPi, tint = r.range(-1, .7f);
                float size = r.range(.7f, 1.5f), curl = r.range(-.004f, .007f);
                bool flake = i < 14;
                Vec3 a{xy.x, xy.y, lift}, d = radial(yaw) * (size * (flake ? .035f : leaf));
                float w = flake ? .0034f * size : width;
                p.curves[flake].add_strand({a, a + d * .5f + up * curl, a + d}, {w * .8f, w, w * .5f}, tint);
            }
            prototype(std::move(p));
        }
        Vec3 normal = normalize(cross(ground({1, 0, 0}) - ground({}), ground({0, 1, 0}) - ground({})));
        around("litter", count, .9f * radius, outer, .72f, [&](Seed, Rng& r, Vec3 p) {
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.15f));
            float yaw = r.uniform() * kTwoPi, size = r.range(.7f, 1.4f);
            int pick = r.range_int(0, 2);
            out.instances[first + pick].add(frame(p, radial(yaw), normal, size), st);
        });
    }

    void stones(MaterialId rock, int count, float inner, float outer, float largest) {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 4; ++v) {
            Rng r(seed.child("stone", v));
            float y = r.range(.62f, .95f), z = r.range(.45f, .75f);
            RockOptions o;
            o.material = rock;
            o.part = stone;
            Prototype p;
            p.name = "Fieldstone " + std::to_string(v);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("rock", v), {1, y, z}, o));
            prototype(std::move(p));
        }
        around("cobble", count, inner, outer, .7f, [&](Seed, Rng& r, Vec3 p) {
            float u = r.uniform(), yaw = r.uniform() * kTwoPi;
            float size = .03f + largest * u * u * u;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.6f, 1.1f));
            int pick = r.range_int(0, 3);
            Vec3 tilt = r.unit_sphere() * .3f;
            out.instances[first + pick].add(frame(p - up * (.24f * size), radial(yaw), up + tilt, size), st);
        });
    }

    void fallen_sticks(int count, float outer) {
        auto sticks = strands("Windfall twigs", deadwood, litter, Type::RoundBSpline);
        around("stick", count, 1.1f * radius, outer, .7f, [&](Seed, Rng& r, Vec3 p) {
            float yaw = r.uniform() * kTwoPi, len = r.range(.12f, .75f), kink = r.range(-.25f, .25f);
            float w = r.range(.002f, .008f), tint = r.range(-.8f, .3f);
            Vec3 d = radial(yaw), side = cross(up, d);
            Vec3 mid = ground(p + d * (.5f * len) + side * (kink * len)), tip = ground(p + d * len);
            sticks.add_strand({p + up * w, mid + up * (w + .015f), tip + up * w}, {w, w * .8f, w * .35f}, tint);
            sticks.add_strand({mid + up * (w + .012f), ground(mid + (d + side * (kink > 0 ? -.9f : .9f)) * (.3f * len)) + up * .02f},
                              {w * .5f, w * .2f}, tint);
        });
        out.curves.push_back(std::move(sticks));
    }

    // Grass or sedge: arching blades that spring from one crown.
    uint32_t tufts(const char* name, MaterialId live, MaterialId straw, float tall, float width, float dry) {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 3; ++v) {
            Prototype p;
            p.name = std::string(name) + " " + std::to_string(v);
            p.curves.push_back(strands("Live blades", live, herb));
            p.curves.push_back(strands("Cured blades", straw, herb));
            Seed key = seed.child(name, v);
            for (int i = 0; i < 64; ++i) {
                Rng r(key.child("blade", i));
                Vec2 xy = r.disk();
                float len = tall * r.range(.45f, 1.1f), flop = r.range(.25f, 1), tint = r.range(-.8f, .6f);
                bool cured = r.chance(dry);
                Vec3 out_dir = normalize(Vec3{xy.x, xy.y, 0}), a = Vec3{xy.x, xy.y, 0} * (.12f * tall) - up * .02f;
                auto at = [&](float t) {
                    return a + up * (len * (t - .42f * flop * t * t)) + out_dir * (len * flop * .8f * t * t);
                };
                p.curves[cured].add_strand({a, at(.3f), at(.6f), at(.85f), at(1)},
                                           {width * .8f, width, width * .8f, width * .5f, width * .1f}, tint);
            }
            prototype(std::move(p));
        }
        return first;
    }

    void plant(uint32_t first, const char* tag, int count, float inner, float outer) {
        around(tag, count, inner, outer, .62f, [&](Seed, Rng& r, Vec3 p) {
            if (r.chance(.8f * env.burn_severity)) return;
            InstanceState st;
            float shade = r.range(.65f, 1.15f), warm = r.range(.85f, 1.2f);
            st.tint_scale = Vec3{shade * warm, shade, shade * .9f};
            float yaw = r.uniform() * kTwoPi, size = r.range(.5f, 1.25f);
            int pick = r.range_int(0, 2);
            out.instances[first + pick].add(frame(p, radial(yaw), up, size), st);
        });
    }

    void finish() {
        for (auto& c : out.curves) {
            c.indices.shrink_to_fit();
            c.vertices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        // Green stem and branch volume, plus a tenth for foliage and roots.
        double volume = 0;
        for (const auto& n : tree.nodes)
            if (n.parent >= 0) volume += kPi * n.radius * n.radius * length(n.pos - tree.nodes[n.parent].pos);
        out.estimated_mass_kg = 1.1 * volume * green_density;
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }

    float girth(float z) const {
        float t = saturate(z / height);
        return std::max(.012f, radius * std::pow(1 - .97f * t, .84f) * (1 + .34f * std::exp(-2.6f * std::max(z, 0.f))));
    }

    // Long flat-topped ridges split by deep, interlacing furrows. Where outer
    // scales have flaked away, the inner bark shows its purple streaks.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, .6f) + up * z + Vec3{3.1f, 7.3f, phase};
        float old = (1 - smoothstep(.25f, .9f, z / height)) * (.45f + .7f * env.age);
        float warp = gradient_noise(q * Vec3{5, 5, 1.3f});
        float fine = fbm(q * Vec3{34, 34, 13}, 3);
        Vec2 cell = worley_noise(q * Vec3{15, 15, 2.1f} + Vec3(1.1f * warp + .16f * fine));
        Vec2 plate = worley_noise(q * Vec3{27, 27, 12} + Vec3(.5f * warp));
        float ridge = smoothstep(.02f, .30f, cell.y - cell.x + .06f * fine);
        float scale = smoothstep(.01f, .16f, plate.y - plate.x);
        float shade = saturate(.12f + .72f * ridge + .16f * scale + .28f * fine);
        float flaked = smoothstep(.12f, .36f, gradient_noise(q * Vec3{9, 9, 3.4f} + up * 5) + .2f * fine);
        Vec3 crest = lerp({.104f, .069f, .055f}, {.142f, .122f, .104f}, saturate(env.weathering * (.55f + 1.3f * warp)));
        crest = lerp(crest, {.112f, .047f, .051f}, .75f * flaked);
        Vec3 rgb = lerp({.021f, .013f, .012f}, crest, smoothstep(.1f, .85f, shade));
        float damp = .34f * d.y + .8f * warp + .75f * env.moisture - .16f * z + .3f * fine;
        rgb = lerp(rgb, {.038f, .058f, .014f}, .85f * smoothstep(.22f, .62f, damp));
        // Root spurs carry a shallow swelling up the base of the stem.
        float spur = std::cos(6 * (a - phase) + 1.4f * warp);
        float lobes = .13f * r * spur * std::exp(-2.1f * std::max(z, 0.f));
        float depth = std::min(.031f, .085f * r) * old + .001f;
        return {lobes + depth * (ridge - .55f + .17f * scale + .3f * fine - .16f * flaked), rgb, .10f + .15f * shade, shade};
    }

    // Blunt needles a centimetre long lie flat to either side of the shoot,
    // each with a pair of white bands on its lower face.
    void shoot(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, float young) {
        Rng r(key);
        float tilt = r.range(-.22f, .22f), sag = r.range(.05f, .34f);
        Vec3 side = normalize(cross(up, dir) + up * tilt), n = normalize(cross(dir, side));
        auto at = [&](float t) { return foot + dir * (t * len) - up * (sag * len * t * t); };
        p.curves[0].add_strand({foot, at(.33f), at(.66f), at(1)}, {.0011f, .0009f, .0007f, .0004f});
        int count = std::max(4, int(len * 540));
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count, tip = smoothstep(.78f, 1, t);
            float size = b.range(.0085f, .0145f) * (1 - .42f * tip), w = b.range(.00095f, .0012f);
            float forwards = b.range(.12f, .46f) + .8f * tip, lift = b.range(-.12f, .20f);
            Vec3 d = normalize(side * (i % 2 ? 1.f : -1.f) + dir * forwards + n * lift);
            Vec3 a = at(t), c = a + d * size;
            float tint = b.range(-.8f, .5f);
            p.curves[t > 1 - young ? 2 : 1].add_strand({a, a + d * (.55f * size), c}, {w * .7f, w, w * .5f}, tint);
            Vec3 below = n * .0003f;
            p.curves[3].add_strand({a - below, c - below}, {w * .46f, w * .28f}, tint);
        }
    }

    // A triangular, ferny plane. Side shoots alternate and shorten towards
    // the drooping tip.
    void sprays() {
        float spring = 1 - smoothstep(.05f, .2f, std::abs(env.season - .36f));
        for (int v = 0; v < fans; ++v) {
            Prototype p;
            p.name = "Flat hemlock spray " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Upper leaf faces", needle, foliage));
            p.curves.push_back(strands("New growth", flush, foliage));
            p.curves.push_back(strands("Stomatal bands", band, foliage));
            Seed key = seed.child("fan", v);
            Rng r(key);
            float len = r.range(.40f, .56f), sag = r.range(.12f, .42f), veer = r.range(-.18f, .18f);
            auto axis = [&](float t) { return Vec3{len * t, veer * len * t * t, -sag * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.35f), axis(.7f), axis(1)}, {.0034f, .0026f, .0016f, .0008f});
            int arms = r.range_int(12, 15);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .04f + .93f * (j + .5f * b.uniform()) / arms;
                float yaw = (j % 2 ? 1.f : -1.f) * b.range(.72f, 1.05f) * (1 - .22f * t);
                float dip = b.range(-.22f, .06f);
                float reach = len * (.50f * std::pow(1 - t, .8f) + .10f) * b.range(.7f, 1.15f);
                Vec3 base = axis(t), d = normalize(radial(yaw) + up * (dip - .5f * sag * t));
                shoot(p, arm, base, d, reach, .12f + .16f * spring);
                int buds = int(reach * 26);
                for (int k = 0; k < buds; ++k) {
                    Seed bud = arm.child("bud", k);
                    Rng s(bud);
                    float u = .15f + .72f * (k + s.uniform()) / buds, hand = k % 2 ? 1.f : -1.f;
                    float open = s.range(.7f, 1.05f), extent = reach * (.55f - .42f * u) * s.range(.7f, 1.2f);
                    Vec3 v2 = normalize(d + cross(up, d) * (hand * open) - up * .1f);
                    shoot(p, bud, base + d * (u * reach) - up * (.12f * reach * u * u), v2, std::max(.03f, extent), .16f + .2f * spring);
                }
            }
            shoot(p, key.child("apex"), axis(.86f), normalize(axis(1) - axis(.86f)), .11f, .4f);
            prototype(std::move(p));
        }
    }

    // Ovoid cones under two centimetres long, with a few rounded scales that
    // overlap like shingles.
    void cone() {
        Mesh m;
        m.default_material = scales;
        m.default_part = cones;
        m.double_sided = true;
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("scale", i));
            float t = (i + .5f) / 26, bulge = std::sqrt(std::max(.05f, 4 * t * (1 - t))) * (1.1f - .35f * t);
            Vec3 d = Vec3{0, std::cos(i * golden), std::sin(i * golden)}, y = cross(Vec3{1, 0, 0}, d);
            Vec3 foot = Vec3{.018f * t, 0, 0} + d * (.0026f * bulge), n = normalize(d + Vec3{.35f, 0, 0});
            float gape = r.range(.5f, .8f), tint = r.range(-.5f, .6f);
            Vec3 axis = normalize(Vec3{1, 0, 0} + d * gape);
            uint32_t base = m.positions.size();
            for (int j = 0; j <= 3; ++j)
                for (int k = -1; k <= 1; ++k) {
                    float s = j / 3.f, w = .0042f * bulge * std::sqrt(s * (1.32f - s) * 2.4f);
                    m.positions.push_back(foot + axis * (.0078f * s) + y * (w * k) + n * (.0009f * (1 - k * k) * s));
                    SurfaceAttrs a;
                    a.ao = .25f + .75f * s;
                    a.color_jitter = tint;
                    m.attrs.push_back(a);
                }
            for (uint32_t j = 0; j < 3; ++j)
                for (uint32_t k = 0; k < 2; ++k) {
                    uint32_t q = base + 3 * j + k;
                    m.indices.insert(m.indices.end(), {q, q + 3, q + 4, q, q + 4, q + 1});
                }
        }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = "Hemlock cone";
        p.meshes.push_back(std::move(m));
        cone_id = prototype(std::move(p));
    }

    void spray(Seed key, Vec3 p, Vec3 axis, float size, float light) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.2f, .95f, env.burn_severity - .7f * level);
        if (r.chance(.85f * scorch)) return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float gain = lerpf(.52f, 1.06f, light) * r.range(.82f, 1.18f), warm = r.range(.86f, 1.12f);
        st.tint_scale = Vec3{gain * warm, gain, gain * .92f};
        st.scorch = scorch;
        st.snow = env.snow_load * (.3f + .7f * light);
        st.moisture = .2f * std::max(0.f, env.moisture - .4f);
        Vec3 face = up + r.unit_sphere() * .55f;
        float scale = size * r.range(.84f, 1.16f);
        int pick = r.range_int(0, fans - 1);
        Mat4 xf = frame(p, axis, face, scale);
        out.instances[pick].add(xf, st);
        if (light < .6f || !r.chance(.10f * env.age * (.3f + level))) return;
        for (int i = 0; i < 3; ++i) {
            Vec3 foot = xf.transform_point(Vec3{.36f - .1f * i, .07f * (i - 1), -.045f});
            Vec3 hang = up * -1.f + r.unit_sphere() * .3f;
            float s = r.range(.85f, 1.2f);
            out.instances[cone_id].add(frame(foot, hang, axis, s));
        }
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light, float hang) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.5f * tree.nodes[parent].radius, .003f + .0065f * reach);
        int steps = std::clamp(int(reach * 5 + .5f), 1, 8), node = parent;
        std::vector<Vec3> line{p};
        std::vector<float> size{width};
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .11f;
            dir = normalize(dir + wander - up * (.20f * hang));
            p += dir * (reach / steps);
            float w = std::max(.0016f, width * (1 - .85f * t));
            node = tree.add_node({p, w, node, limb_bark, limbs, 2, 1 - .8f * t});
            line.push_back(p);
            size.push_back(w);
            float bright = light * (.72f + .28f * t);
            Vec3 side = normalize(cross(up, dir));
            for (float hand : {-1.f, 1.f}) {
                float along = b.range(.45f, 1.0f), drop = b.range(.05f, .4f) * hang;
                if (b.chance(.14f)) continue;
                spray(joint.child("side", hand > 0), p, dir * along + side * hand - up * drop, .92f - .22f * t, bright);
            }
            if (j == steps) spray(joint.child("tip"), p - dir * .08f, dir - up * (.25f * hang), .95f, bright);
        }
        twigs.add_strand(line, size);
    }

    // Slender boughs leave the bole near the horizontal and arch over, so
    // that every tier ends in a hanging fringe.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.42f * tree.nodes[base].radius, .005f + .0098f * reach);
        float windward = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.02f + env.wind_damage * (.12f + .5f * windward))) {
            snag(key.child("break"), z, angle, reach * .3f, width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float start = lerpf(.02f, .62f, level) + r.range(-.13f, .13f);
        float arch = lerpf(.62f, .95f, level) * r.range(.75f, 1.25f) + .5f * env.snow_load;
        float veer = r.range(-.32f, .32f), hang = r.range(.7f, 1.3f);
        int steps = std::clamp(int(reach * 4.6f), 3, 26), node = base;
        Vec3 p = tree.nodes[base].pos;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps, yaw = veer * t + b.range(-.10f, .10f);
            float slope = start - arch * std::pow(t, 1.35f) + b.range(-.06f, .06f);
            Vec3 d = normalize(axis + across * yaw + up * slope);
            p += d * (reach / steps);
            float w = std::max(.0024f, width * std::pow(1 - .95f * t, .85f));
            node = tree.add_node({p, w, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .8f, t) * (.78f + .22f * level);
            if (j == steps) {
                spray(joint, p - d * .12f, d - up * .2f, 1.05f, 1);
                continue;
            }
            float bare = reach > 1.4f ? .13f : 0;
            if (t < bare) continue;
            if (b.chance(.42f)) {
                float turn = b.range(-.7f, .7f);
                spray(joint.child("dorsal"), p, d + across * turn, .8f, light);
            }
            float envelope = std::min(1.f, 1.55f * (1 - t) + .16f) * smoothstep(bare - .2f, bare + .2f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.12f / density)) continue;
                float along = s.range(.45f, 1.05f), drop = s.range(.0f, .28f) * hang;
                float len = std::min(1.25f, reach * s.range(.26f, .42f)) * envelope;
                Vec3 v = normalize(across * (k ? 1.f : -1.f) + axis * along + up * (.4f * slope - drop));
                if (len < .26f) spray(branch, p, v, .55f + 1.3f * len, light);
                else lateral(branch, node, v, len, light, hang);
            }
        }
    }

    // The terminal shoot is limp. It bows away from the wind through more
    // than a right angle and carries short, hanging branchlets.
    void nodding_leader() {
        Vec3 p = tree.nodes[leader].pos, d = up, away = radial(phase + .4f);
        int node = leader;
        constexpr int steps = 11;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = seed.child("nod", j);
            Rng r(joint);
            float t = float(j) / steps;
            float bend = 2.25f * t * t;
            d = normalize(up * std::cos(bend) + away * std::sin(bend));
            p += d * (nod / steps);
            node = tree.add_node({p, lerpf(girth(top), .0022f, t), node, limb_bark, limbs, 1, .1f});
            float a = phase + j * golden, drop = r.range(.1f, .6f);
            spray(joint, p, radial(a) + d * .5f - up * drop, .92f - .42f * t, 1);
            spray(joint.child("pair"), p, radial(a + 2.5f) + d * .5f - up * drop, .85f - .42f * t, 1);
        }
        spray(seed.child("nod tip"), p - d * .06f, d - up * .3f, .55f, 1);
    }

    void root_spurs() {
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("root", i));
            float a = phase + kTwoPi * i / 6 + r.range(-.25f, .25f), bend = r.range(-.5f, .5f);
            float reach = radius * r.range(3.2f, 6.2f);
            Vec3 d = radial(a), side = cross(up, d);
            int node = at_height(.55f * radius);
            for (int j = 1; j <= 9; ++j) {
                float t = j / 9.f, w = radius * (.03f + .29f * std::pow(1 - t, 1.4f));
                Vec3 p = ground((d + side * (bend * t * t)) * (reach * t));
                float hump = .30f * radius * std::exp(-5 * t) - w * (.50f + .8f * t);
                node = tree.add_node({p + up * hump, w, node, bark, roots, 1, 1});
            }
        }
    }

    void canopy() {
        float z = crown, power = 1;
        for (int i = 0; z < top - .1f; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = (z - crown) / (height - crown);
            float a = phase + i * golden + r.range(-.5f, .5f);
            power = lerpf(power, r.range(.55f, 1.28f), .5f);
            float shape = std::pow(1 - t, .82f) * (.80f + .20f * smoothstep(0, .12f, t));
            float reach = 1.2f * spread * shape * power * r.range(.8f, 1.15f);
            bough(key, z, a, std::max(.32f, std::min(reach, 2.6f * z)));
            z += r.range(.075f, .175f) * (1 - .35f * t) / density;
        }
        nodding_leader();
        int stubs = int(crown * 5);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs, reach = r.range(.08f, .9f) * t, w = r.range(.006f, .014f);
            snag(key, crown * (.3f + .9f * t), phase + j * golden, .06f + reach, w);
        }
    }

    // Leathery once-divided fronds: every pinna narrows from an eared base.
    uint32_t ferns() {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 3; ++v) {
            Prototype p;
            p.name = "Christmas fern " + std::to_string(v);
            p.curves.push_back(strands("Rachis", shoot_wood, fern, Type::RoundBSpline));
            p.curves.push_back(strands("Pinnae", frond_leaf, fern));
            Seed key = seed.child("fern", v);
            for (int f = 0; f < 13; ++f) {
                Rng r(key.child("frond", f));
                float len = r.range(.28f, .52f), rise = r.range(.45f, 1.1f), a = f * golden + r.range(-.2f, .2f);
                Vec3 d = radial(a), side = cross(up, d);
                auto at = [&](float t) { return d * (len * t) + up * (len * (rise * t - (rise + .12f) * t * t * .8f)); };
                p.curves[0].add_strand({{}, at(.35f), at(.7f), at(1)}, {.0022f, .0018f, .0012f, .0005f});
                for (int j = 0; j < 46; ++j) {
                    float t = .14f + .85f * j / 46, hand = j % 2 ? 1.f : -1.f;
                    float size = .058f * std::pow(std::sin(kPi * (.16f + .82f * t)), .7f) * r.range(.88f, 1.1f);
                    float tint = r.range(-.5f, .5f);
                    Vec3 e = normalize(side * hand + d * .28f - up * .15f), b = at(t);
                    p.curves[1].add_strand({b, b + e * (.2f * size), b + e * (.65f * size), b + e * size}, {.0045f, .0052f, .0036f, .0008f}, tint);
                }
            }
            prototype(std::move(p));
        }
        return first;
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .46f * height;
        h.preferred_camera_dist = 1.5f * height;
        h.patch_radius = 34;
        h.slope_deg = 2;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 5;
        h.grass_density = .4f;
        root_spurs();
        drifts(straw, .013f, .0011f, 3000, 1.25f * spread);
        stones(mat_id(B::SierraGraniteMossy), 90, 1.8f * radius, 1.5f * spread, .34f);
        fallen_sticks(170, 1.2f * spread);
        plant(ferns(), "fern colony", 110, 1.6f, 1.7f * spread);
        uint32_t sedge = tufts("Pennsylvania sedge", mat_id(B::LiveGrass), mat_id(B::DryGrass), .26f, .0014f,
                               .18f + .4f * smoothstep(.65f, .9f, env.season));
        plant(sedge, "sedge patch", 1000, 1.2f, 1.9f * spread);
    }

    void grow() {
        sprays();
        cone();
        trunk();
        canopy();
        floor();
        shell("Lower bole", -.6f, std::min(top, crown + 2.5f), 400, .016f);
        shell("Upper bole", std::min(top, crown + 2.5f) - .04f, top, 90, .035f);
        limb_mesh(14, .07f, 1.7f);
        out.curves.push_back(std::move(twigs));
        finish();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "eastern_hemlock";
    out.category = "vegetation.tree";
    Hemlock(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("eastern_hemlock", "vegetation.tree",
                    "Eastern hemlock (Tsuga canadensis) with nodding leader and layered feathery sprays", generate)
