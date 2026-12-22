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

struct ItalianCypress {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    CurveSet twigs;
    PartId stem = out.register_part("Fissured bole", "tree.trunk");
    PartId roots = out.register_part("Surface roots", "tree.root");
    PartId limbs = out.register_part("Fastigiate branches", "tree.branch");
    PartId dead = out.register_part("Shaded-out stubs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Cord-like scale foliage", "tree.foliage");
    PartId cones = out.register_part("Woody galbuli", "tree.cone");
    PartId litter = out.register_part("Shed branchlets", "ground.litter");
    PartId stone = out.register_part("Limestone rubble", "ground.rock");
    PartId herb = out.register_part("Mediterranean grass", "ground.grass");
    MaterialId bark, limb_bark, deadwood, shoot_wood, scale_leaf, tips, straw, husk, limestone;
    float height, top, radius, crown, spread, phase, sway, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0;

    static constexpr int plumes = 9;
    static constexpr float green_density = 760;

    ItalianCypress(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float tall = r.range(14, 16.5f), stout = r.range(.021f, .025f), wide = r.range(.070f, .080f);
        height = clampf(params.get_float("height", tall * (.62f + .58f * env.age)), 2.5f, 35);
        radius = .5f * clampf(params.get_float("dbh", height * stout * (.7f + .46f * env.age)), .05f, 1.2f);
        crown = params.get_float("crown_base", .035f * height + .55f * env.age);
        spread = params.get_float("crown_radius", height * wide);
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        sway = .004f * height;
        lean = radial(phase) * (height * (.008f + .08f * env.wind_damage));
        top = height - .5f;
        tree.name = "Cupressus sempervirens";
        materials();
        twigs = strands("Ascending shoots", shoot_wood, twig, Type::RoundBSpline);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Cypress bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .118f, .093f}, .30f);
        m.weathering_tint = {.098f, .088f, .074f};
        m.roughness = .88f;
        m.bump_scale = 70;
        m.bump_strength = .6f;
        m.density_kg_m3 = 430;
        bark = lib.register_material(m);
        m.name = "Cypress limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.122f, .088f, .066f}, .27f);
        limb_bark = lib.register_material(m);
        m.name = "Cypress branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.105f, .062f, .036f}, .26f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Grey cypress wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .134f, .112f}, .30f);
        deadwood = lib.register_material(m);

        // Dull dark green and thick: the appressed scale leaves pass little
        // visible light but keep the full near-infrared plateau.
        const Spectrum12 leaf{{.0470f, .0480f, .0510f, .0980f, .1260f, .0840f, .0640f, .0460f, .3000f, .4720f,
                               .4780f, .4640f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00002f, .0001f, .0010f, .022f, .034f, .015f, .0070f, .0007f, .198f, .312f, .310f, .308f}};
        m.roughness = .56f;
        m.coat_weight = .05f;
        m.coat_roughness = .42f;
        m.weathering_tint = {.036f, .044f, .022f};
        auto scales = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        float spring = 1 - smoothstep(.05f, .2f, std::abs(env.season - .3f));
        scale_leaf = scales("Cypress scale leaves", .46f, {.86f, 1, .58f});
        tips = scales("Cypress shoot tips", .66f + .25f * spring, {.94f, 1.04f, .50f});
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Dry cypress branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.168f, .092f, .042f}, .40f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Cypress cone scales";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .118f, .085f}, .33f);
        m.bump_scale = 380;
        m.bump_strength = .18f;
        husk = lib.register_material(m);
        m = lib.get(mat_id(B::SierraGranite));
        m.name = "Limestone rubble";
        m.reflectance = Spectrum12::from_rgb_and_nir({.330f, .300f, .248f}, .36f);
        limestone = lib.register_material(m);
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
        return std::max(.010f, radius * std::pow(1 - .97f * t, .9f) * (1 + .42f * std::exp(-3.6f * std::max(z, 0.f))));
    }

    // Thin bark with long shallow cracks that climb the stem in a slow
    // spiral, following the twist of the grain.
    Skin skin(float a, float z, float r) const {
        float twist = a + .62f * z;
        Vec3 d = radial(twist);
        Vec3 q = d * std::min(radius, .4f) + up * z + Vec3{8.3f, 4.1f, phase};
        float old = (1 - smoothstep(.2f, .9f, z / height)) * (.5f + .65f * env.age);
        float warp = gradient_noise(q * Vec3{6, 6, 1.1f});
        float fine = fbm(q * Vec3{44, 44, 6}, 3);
        float fibre = gradient_noise(q * Vec3{120, 120, 5});
        Vec2 cell = worley_noise(q * Vec3{27, 27, 1.7f} + Vec3(.9f * warp + .12f * fine));
        float strip = smoothstep(.02f, .28f, cell.y - cell.x);
        float shade = saturate(.20f + .62f * strip + .30f * fine + .2f * fibre);
        float torn = smoothstep(.12f, .4f, gradient_noise(q * Vec3{13, 13, 1.5f} + up * 3) + .2f * fine);
        Vec3 crest = lerp({.142f, .104f, .078f}, {.205f, .182f, .152f}, saturate(env.weathering * (.8f + warp)));
        crest = lerp(crest, {.150f, .078f, .046f}, .7f * torn);
        Vec3 rgb = lerp({.036f, .025f, .019f}, crest, smoothstep(.1f, .85f, shade));
        float spur = std::cos(5 * (a - phase) + 1.3f * warp);
        // The stem of an old cypress is lobed and slightly twisted.
        float lobes = r * (.16f * spur * std::exp(-2.6f * std::max(z, 0.f)) + .035f * std::cos(4 * twist + warp));
        float depth = std::min(.013f, .07f * r) * old + .001f;
        return {lobes + depth * (strip - .55f + .35f * fine + .15f * fibre), rgb, .12f + .20f * shade, shade};
    }

    // Four-angled cords about a millimetre thick, beaded by the tips of the
    // overlapping scales.
    static void cord(CurveSet& set, Vec3 a, Vec3 dir, float len, Vec3 bend, float w, float tint) {
        auto at = [&](float t) { return a + dir * (t * len) + bend * (t * t * len); };
        set.add_strand({a, at(.36f), at(.42f), at(.8f), at(1)}, {w * .85f, w, w * .74f, w * .88f, w * .4f}, tint);
    }

    // A brush-like plume. The branchlets spiral around the axis and all lean
    // upwards, unlike the flat fans of the true cedars.
    void sprays() {
        for (int v = 0; v < plumes; ++v) {
            Prototype p;
            p.name = "Cypress plume " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Scale foliage", scale_leaf, foliage));
            p.curves.push_back(strands("Shoot tips", tips, foliage));
            Seed key = seed.child("plume", v);
            Rng r(key);
            float len = r.range(.24f, .33f), cy = r.range(-.14f, .14f), cz = r.range(-.14f, .14f);
            auto axis = [&](float t) { return Vec3{len * t, cy * len * t * t, cz * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.35f), axis(.7f), axis(1)}, {.0030f, .0023f, .0015f, .0009f});
            int arms = r.range_int(20, 25);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .03f + .95f * (j + .5f * b.uniform()) / arms, turn = j * golden + b.range(-.3f, .3f);
                Vec3 around_axis{0, std::cos(turn), std::sin(turn)};
                float open = b.range(.55f, .95f) * (1 - .4f * t), reach = len * (.44f - .25f * t) * b.range(.75f, 1.2f);
                Vec3 d = normalize(Vec3{1, 0, 0} + around_axis * open), bend = Vec3{.22f, 0, 0} - around_axis * .10f;
                Vec3 base = axis(t);
                float tone = b.range(-.5f, .3f);
                cord(p.curves[1], base, d, reach, bend, .0014f, tone);
                int shoots = std::max(5, int(reach * 190));
                for (int k = 0; k < shoots; ++k) {
                    Rng f(arm.child("shoot", k));
                    float u = .08f + .9f * (k + .5f * f.uniform()) / shoots, roll = k * golden;
                    Basis across = Basis::from_normal(d);
                    Vec3 e = across.tangent * std::cos(roll) + across.bitangent * std::sin(roll);
                    float gape = f.range(.45f, .85f), size = f.range(.016f, .034f) * (1.15f - .45f * u), tint = f.range(-.6f, .5f);
                    Vec3 g = normalize(d + e * gape), q = base + d * (u * reach) + bend * (u * u * reach);
                    auto& set = p.curves[u > .62f || t > .8f ? 2 : 1];
                    cord(set, q, g, size, d * .2f, .00118f, tint);
                    for (int l = 0; l < 3; ++l) {
                        float s = .25f + .22f * l, w = f.range(.0009f, .0011f), side = l % 2 ? 1.f : -1.f, fork = f.range(.007f, .013f);
                        Vec3 h = normalize(g + cross(g, e) * (.62f * side) + e * .15f);
                        set.add_strand({q + g * (s * size), q + g * (s * size) + h * fork}, {w, w * .55f}, tint);
                    }
                }
            }
            prototype(std::move(p));
        }
    }

    // A three-centimetre globe of shield-shaped scales, each with a blunt
    // point at its centre and a deep seam around its edge.
    void cone() {
        Mesh m;
        m.default_material = husk;
        m.default_part = cones;
        constexpr int plates = 11, rows = 22, cols = 34;
        std::vector<Vec3> centre;
        for (int i = 0; i < plates; ++i) {
            float z = 1 - 2 * (i + .5f) / plates;
            centre.push_back(radial(i * golden) * std::sqrt(1 - z * z) + up * z);
        }
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i < cols; ++i) {
                float polar = kPi * j / rows;
                Vec3 n = radial(kTwoPi * i / cols) * std::sin(polar) + up * std::cos(polar);
                float near_plate = -1, next = -1;
                int id = 0;
                for (int k = 0; k < plates; ++k) {
                    float c = dot(n, centre[k]);
                    if (c > near_plate) next = std::exchange(near_plate, c), id = k;
                    else next = std::max(next, c);
                }
                float seam = smoothstep(0, .11f, near_plate - next), boss = smoothstep(.955f, 1, near_plate);
                float wrinkle = gradient_noise(n * 9);
                Vec3 p = n * (.0148f * (1 - .15f * (1 - seam) + .10f * boss + .025f * wrinkle));
                p.z *= 1.12f;
                m.positions.push_back({p.z, p.x, p.y});
                SurfaceAttrs a;
                a.ao = .22f + .78f * seam;
                a.color_jitter = clampf(.8f * hash_float(uint32_t(id * 71 + 5)) - .4f + .5f * wrinkle - .4f * boss, -1, 1);
                m.attrs.push_back(a);
                if (!j) continue;
                uint32_t q = m.positions.size() - 1, left = i ? q - 1 : q + cols - 1;
                if (!i) continue;
                m.indices.insert(m.indices.end(), {left - cols, left, q, left - cols, q, q - cols});
                if (i == cols - 1) {
                    uint32_t first = q - cols + 1;
                    m.indices.insert(m.indices.end(), {q - cols, q, first, q - cols, first, first - cols});
                }
            }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = "Cypress galbulus";
        p.meshes.push_back(std::move(m));
        auto stalk = strands("Cone stalk", shoot_wood, cones, Type::RoundBSpline);
        stalk.add_strand({{-.030f, .003f, 0}, {-.022f, 0, 0}, {-.012f, 0, 0}}, {.0014f, .0014f, .0020f});
        p.curves.push_back(std::move(stalk));
        cone_id = prototype(std::move(p));
    }

    // Flame outline: swelling quickly above the base, widest a third of the
    // way up and drawn out into a long point.
    float outline(float z) const {
        float t = saturate((z - crown) / (height - crown));
        return spread * (.46f + .54f * smoothstep(0, .26f, t)) * (1 - std::pow(t, 1.42f));
    }

    void spray(Seed key, Vec3 p, Vec3 axis, float size, float light) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.15f, .9f, env.burn_severity - .5f * level);
        if (r.chance(.85f * scorch)) return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float gain = lerpf(.45f, 1.05f, light) * r.range(.80f, 1.20f), warm = r.range(.88f, 1.12f);
        st.tint_scale = Vec3{gain * warm, gain, gain * .93f};
        st.scorch = scorch;
        st.snow = env.snow_load * (.2f + .6f * light);
        st.moisture = .2f * std::max(0.f, env.moisture - .4f);
        Vec3 face = r.unit_sphere();
        float scale = size * r.range(.82f, 1.2f);
        int pick = r.range_int(0, plumes - 1);
        out.instances[pick].add(frame(p, axis, face, scale), st);
    }

    // Each branch leaves the bole at a steep angle, runs out to the skin of
    // the column and then climbs along it.
    void bough(Seed key, float z, float angle, float climb, float fill) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z));
        float windward = .5f + .5f * std::cos(angle - phase);
        if (r.chance(env.wind_damage * (.05f + .35f * windward))) {
            snag(key.child("break"), z, angle, .5f * climb, .010f);
            return;
        }
        float width = std::min(.38f * tree.nodes[base].radius, .006f + .0062f * climb), veer = r.range(-.35f, .35f);
        float splay = r.chance(.10f * env.age) ? r.range(.10f, .26f) : 0;
        int steps = std::clamp(int(climb * 6), 4, 20), node = base;
        Vec3 p = tree.nodes[base].pos;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps, h = z + climb * t;
            float skin_radius = fill * outline(h) * (1 + splay * t) + b.range(-.03f, .03f);
            float a = angle + veer * t + b.range(-.05f, .05f);
            float reach = lerpf(.55f * tree.nodes[base].radius, skin_radius, smoothstep(-.12f, .62f, t));
            Vec3 next = pith(h) + radial(a) * reach, d = normalize(next - p);
            p = next;
            float w = std::max(.0024f, width * std::pow(1 - .92f * t, .8f));
            node = tree.add_node({p, w, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.25f, .95f, reach / std::max(.1f, outline(h)));
            if (t < .16f) continue;
            int shoots = j == steps ? 6 : b.range_int(3, 5);
            // Shoots shorten and stand upright where the column narrows.
            float slim = saturate(outline(h) / (.45f * spread));
            for (int k = 0; k < shoots; ++k) {
                Seed bud = joint.child("bud", k);
                Rng s(bud);
                if (s.chance(.2f * (1 / density - .6f))) continue;
                float yaw = a + s.range(-1.3f, 1.3f), rise = s.range(1.0f, 2.3f) + 3.4f * (1 - slim);
                float off = s.range(.02f, .15f) * slim, size = s.range(.75f, 1.12f) * (.50f + .50f * slim);
                Vec3 v = normalize(radial(yaw) + up * rise + d * .5f), foot = p + v * (.25f * off);
                Vec3 tip = foot + v * off;
                if (off > .07f)
                    twigs.add_strand({p, foot, tip}, {.5f * w + .0008f, .0022f, .0015f}, s.range(-.5f, .5f));
                spray(bud, tip, v, size, light);
            }
        }
    }

    void canopy() {
        float z = crown * .82f;
        for (int i = 0; z < top - .15f; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = saturate((z - crown) / (height - crown));
            float a = phase + i * golden + r.range(-.4f, .4f);
            float climb = r.range(1.1f, 2.5f) * std::min(1.f, height / 14) * (1 - .45f * t), fill = r.range(.60f, 1.0f);
            // Ends are staggered below the tip, which leaves a drawn-out point.
            climb = std::min(climb, (height - .75f - z) * r.range(.55f, 1));
            bough(key, z, a, climb, fill);
            z += r.range(.022f, .050f) * (height / 15) / density;
        }
        Vec3 tip = tree.nodes[leader].pos;
        for (int j = 0; j < 34; ++j) {
            Rng r(seed.child("spire", j));
            // One slim shoot stands clear of the others, which thicken downwards.
            float h = j / 33.f, away = r.range(.02f, .10f);
            spray(seed.child("spire spray", j), tip + up * (.36f - 1.35f * h), up + radial(j * golden) * (away + .22f * h), .42f + .46f * h, 1);
        }
        twigs.add_strand({tip - up * .2f, tip + up * .1f, tip + up * .42f}, {.011f, .006f, .002f});
        // Clusters of galbuli stay on for years, just inside the outer shoots.
        int clusters = int(95 * env.age * height / 15);
        for (int i = 0; i < clusters; ++i) {
            Rng r(seed.child("cluster", i));
            float h = lerpf(crown + .8f, height - 1.6f, std::pow(r.uniform(), .75f)), a = r.uniform() * kTwoPi;
            Vec3 at = pith(h) + radial(a) * (outline(h) * r.range(.90f, 1.02f));
            int count = r.range_int(2, 6);
            for (int k = 0; k < count; ++k) {
                Vec3 off = r.unit_sphere() * .038f, dir = radial(a) * .7f + r.unit_sphere() * .8f;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.6f, 1.1f));
                float s = r.range(.8f, 1.15f), roll = r.uniform() * kTwoPi;
                out.instances[cone_id].add(frame(at + off, dir, radial(roll), s), st);
            }
        }
        int stubs = int(crown * 9);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float h = crown * r.range(.45f, 1.05f), reach = r.range(.03f, .28f), w = r.range(.005f, .012f);
            snag(key, h, phase + j * golden, reach, w);
        }
    }

    void surface_roots() {
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("root", i));
            float a = phase + kTwoPi * i / 6 + r.range(-.3f, .3f), bend = r.range(-.6f, .6f);
            float reach = radius * r.range(3, 5.5f);
            Vec3 d = radial(a), side = cross(up, d);
            int node = at_height(.5f * radius);
            for (int j = 1; j <= 8; ++j) {
                float t = j / 8.f, w = radius * (.03f + .30f * std::pow(1 - t, 1.4f));
                Vec3 p = ground((d + side * (bend * t * t)) * (reach * t));
                float hump = .22f * radius * std::exp(-4 * t) - w * (.35f + t);
                node = tree.add_node({p + up * hump, w, node, bark, roots, 1, 1});
            }
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .42f * height;
        h.preferred_camera_dist = 1.5f * height;
        h.patch_radius = 28;
        h.slope_deg = 2.5f;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 4;
        h.grass_density = 1;
        surface_roots();
        drifts(straw, .017f, .0012f, 1500, 2.2f * spread);
        stones(limestone, 90, 1.8f * radius, 4 * spread, .24f);
        fallen_sticks(90, 2.4f * spread);
        for (int i = 0; i < 70; ++i) {
            Rng r(seed.child("windfall cone", i));
            float a = r.uniform() * kTwoPi, d = .3f + 2 * spread * r.uniform(), roll = r.uniform() * kTwoPi;
            Vec3 lie = r.unit_sphere();
            out.instances[cone_id].add(frame(ground(radial(a) * d) + up * .012f, lie, radial(roll), 1));
        }
        uint32_t grass = tufts("Wild oat", mat_id(B::LiveGrass), mat_id(B::DryGrass), .30f, .0013f,
                               .35f + .45f * smoothstep(.35f, .6f, env.season) - .25f * env.moisture);
        plant(grass, "oat clump", 900, .5f, 5.5f * spread);
    }

    void grow() {
        sprays();
        cone();
        trunk();
        canopy();
        floor();
        float split = std::min(top, crown + 1.3f);
        shell("Lower bole", -.6f, split, 320, .010f);
        shell("Upper bole", split - .03f, top, 64, .05f);
        limb_mesh(12, .07f, 1.5f);
        out.curves.push_back(std::move(twigs));
        finish();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "italian_cypress";
    out.category = "vegetation.tree";
    ItalianCypress(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("italian_cypress", "vegetation.tree",
                    "Italian cypress (Cupressus sempervirens) with a flame-shaped fastigiate crown", generate)
