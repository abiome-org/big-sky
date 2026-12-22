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

struct IncenseCedar {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    CurveSet twigs;
    PartId stem = out.register_part("Fibrous flared bole", "tree.trunk");
    PartId roots = out.register_part("Root buttresses", "tree.root");
    PartId limbs = out.register_part("Upswept boughs", "tree.branch");
    PartId dead = out.register_part("Dead lower limbs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Vertical scale-leaf fans", "tree.foliage");
    PartId cones = out.register_part("Duckbill cones", "tree.cone");
    PartId litter = out.register_part("Bark strips and shed fans", "ground.litter");
    PartId stone = out.register_part("Granite fieldstone", "ground.rock");
    PartId herb = out.register_part("Bunchgrass", "ground.grass");
    MaterialId bark, limb_bark, deadwood, shoot_wood, scale_leaf, tips, straw, husk;
    float height, top, radius, crown, spread, phase, sway, density;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0;

    static constexpr int fans = 9;
    static constexpr float green_density = 730;

    IncenseCedar(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float tall = r.range(26, 31), stout = r.range(.038f, .044f), wide = r.range(.122f, .138f);
        height = clampf(params.get_float("height", tall * (.60f + .62f * env.age)), 4, 57);
        radius = .5f * clampf(params.get_float("dbh", height * stout * (.60f + .62f * env.age)), .1f, 3.6f);
        float ratio = params.get_float("crown_ratio", .90f - .16f * env.age);
        crown = height * (1 - clampf(ratio, .3f, .97f));
        spread = params.get_float("crown_radius", height * wide);
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        sway = .005f * height;
        lean = radial(phase) * (height * (.008f + .06f * env.wind_damage));
        top = height - .35f;
        tree.name = "Calocedrus decurrens";
        materials();
        twigs = strands("Lateral branches", shoot_wood, twig, Type::RoundBSpline);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Incense cedar bast";
        m.reflectance = Spectrum12::from_rgb_and_nir({.155f, .070f, .038f}, .355f);
        m.weathering_tint = {.080f, .056f, .042f};
        m.roughness = .89f;
        m.bump_scale = 62;
        m.bump_strength = .7f;
        m.density_kg_m3 = 350;
        bark = lib.register_material(m);
        m.name = "Incense cedar limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.128f, .064f, .040f}, .32f);
        limb_bark = lib.register_material(m);
        m.name = "Incense cedar branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.120f, .070f, .032f}, .29f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silvered cedar wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .122f, .096f}, .29f);
        deadwood = lib.register_material(m);

        // CADE27 leaf optics from the species index: brighter and yellower
        // than the needle-leaved conifers that grow beside it.
        const Spectrum12 leaf{{.05038f, .0508f, .05476f, .11184f, .14546f, .09685f, .07359f, .05069f, .33347f,
                               .51005f, .5151f, .49997f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00003f, .0001f, .0014f, .037f, .055f, .024f, .0112f, .001f, .238f, .362f, .358f, .36f}};
        m.roughness = .48f;
        m.coat_weight = .06f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.052f, .058f, .018f};
        auto scales = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        // Pollen cones gild the tips of the fans in the depth of winter.
        float pollen = 1 - smoothstep(.06f, .16f, std::min(env.season, 1 - env.season));
        scale_leaf = scales("Incense cedar scale leaves", .56f, {.92f, 1.02f, .36f});
        tips = scales("Incense cedar branchlet tips", .78f, {1 + .75f * pollen, 1.06f, .34f});
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed cedar fans";
        m.reflectance = Spectrum12::from_rgb_and_nir({.178f, .085f, .032f}, .42f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Duckbill cone scales";
        float ripe = smoothstep(.45f, .66f, env.season);
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.105f, .118f, .030f}, {.205f, .098f, .034f}, ripe), .34f);
        m.bump_scale = 420;
        m.bump_strength = .2f;
        husk = lib.register_material(m);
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
        float t = saturate(z / height), h = std::max(z, 0.f);
        return std::max(.012f, radius * std::pow(1 - .975f * t, .88f) * (1 + .20f * std::exp(-.45f * h) + .42f * std::exp(-2.3f * h)));
    }

    // Thick, spongy ridges run for metres and braid into one another. Their
    // backs weather to grey while torn edges stay cinnamon red.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius, .9f) + up * z + Vec3{5.7f, 2.3f, phase};
        float old = (1 - smoothstep(.2f, .9f, z / height)) * (.4f + .75f * env.age);
        float warp = gradient_noise(q * Vec3{3.4f, 3.4f, .7f});
        float fine = fbm(q * Vec3{26, 26, 4}, 3);
        float fibre = gradient_noise(q * Vec3{74, 74, 3.1f} + Vec3(.9f * warp));
        Vec2 cell = worley_noise(q * Vec3{8.4f, 8.4f, .72f} + Vec3(1.2f * warp + .10f * fine));
        Vec2 strip = worley_noise(q * Vec3{23, 23, 1.5f} + Vec3(.8f * warp));
        float ridge = smoothstep(.02f, .36f, cell.y - cell.x + .05f * fine);
        float shred = smoothstep(.01f, .2f, strip.y - strip.x);
        float shade = saturate(.06f + .74f * ridge + .16f * shred + .24f * fine + .16f * fibre);
        float torn = smoothstep(.02f, .34f, gradient_noise(q * Vec3{7, 7, .8f} + up * 6) + .25f * fibre);
        Vec3 grey = lerp({.150f, .083f, .054f}, {.182f, .134f, .100f}, saturate(env.weathering * (.6f + warp)));
        Vec3 crest = lerp(grey, {.212f, .078f, .034f}, .85f * torn);
        Vec3 rgb = lerp({.038f, .014f, .008f}, crest, smoothstep(.08f, .85f, shade));
        float moss = .28f * smoothstep(.42f, .8f, .4f * d.y + .8f * warp + env.moisture - .3f * z);
        rgb = lerp(rgb, {.046f, .060f, .016f}, moss);
        float spur = std::cos(7 * (a - phase) + 1.8f * warp);
        float lobes = r * spur * (.15f * std::exp(-1.5f * std::max(z, 0.f)) + .022f * old);
        float depth = std::min(.062f, .10f * r) * old + .002f;
        return {lobes + depth * (ridge - .6f + .24f * shred + .28f * fine + .12f * fibre), rgb, .15f + .21f * shade, shade};
    }

    // Shredding bast hangs from the ridges around the lower stem.
    void frayed_bark() {
        auto loose = strands("Loose bast", bark, stem);
        int count = int(2600 * env.weathering * std::min(1.f, radius));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("bast", i));
            float a = r.uniform() * kTwoPi, z = r.range(.1f, 5.5f), len = r.range(.05f, .28f);
            float lift = r.range(.002f, .016f), w = r.range(.0012f, .0042f), tint = r.range(-.8f, .8f), turn = r.range(-.02f, .02f);
            Skin s = skin(a, z, girth(z));
            if (s.shade < .55f) continue;
            auto at = [&](float down, float off) {
                float h = z - down, g = girth(h), b = a + turn * down / len;
                return pith(h) + radial(b) * (g + skin(b, h, g).lift + off);
            };
            loose.add_strand({at(0, 0), at(.4f * len, .002f + .4f * lift), at(len, lift)}, {w, w * .9f, w * .25f}, tint);
        }
        out.curves.push_back(std::move(loose));
    }

    // Decurrent scale leaves in whorls of four make each segment flare like
    // a wine glass, which the alternating radii trace.
    static void jointed(CurveSet& set, Vec3 a, Vec3 mid, Vec3 b, float w, float tint) {
        set.add_strand({a, lerp(a, mid, .9f), mid, lerp(mid, b, .85f), b}, {w * .62f, w, w * .62f, w * .92f, w * .4f}, tint);
    }

    // The fan lies in the local XY plane. All its forks sweep forwards at an
    // acute angle and finish on a rounded front edge.
    void sprays() {
        for (int v = 0; v < fans; ++v) {
            Prototype p;
            p.name = "Vertical cedar fan " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Scale leaves", scale_leaf, foliage));
            p.curves.push_back(strands("Branchlet tips", tips, foliage));
            p.curves.push_back(strands("Flagged sprays", straw, foliage));
            Seed key = seed.child("fan", v);
            Rng r(key);
            float len = r.range(.30f, .42f), curl = r.range(-.18f, .18f), cup = r.range(-.12f, .12f);
            auto axis = [&](float t) { return Vec3{len * t, curl * len * t * t, cup * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.35f), axis(.7f), axis(1)}, {.0036f, .0026f, .0017f, .0011f});
            float flagged = (.03f + .16f * smoothstep(.6f, .75f, env.season)) * (1.4f - env.moisture);
            int arms = r.range_int(11, 14);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .05f + .90f * (j + .4f * b.uniform()) / arms, hand = j % 2 ? 1.f : -1.f;
                float yaw = hand * b.range(.52f, .80f) * (1 - .25f * t), reach = len * (.60f - .34f * t) * b.range(.8f, 1.14f);
                float warp = b.range(-.16f, .16f), bend = b.range(.10f, .32f);
                Vec3 base = axis(t), d = normalize(radial(yaw) + up * warp), inward{1, 0, 0};
                auto at = [&](float u) { return base + (d + (inward - d) * (bend * u)) * (u * reach); };
                bool brown = b.chance(flagged * (1 - t));
                float tone = b.range(-.4f, .3f);
                p.curves[brown ? 3 : 1].add_strand({base, at(.35f), at(.7f), at(1)}, {.0021f, .0019f, .0016f, .0010f}, tone);
                int shoots = std::max(4, int(reach * 92));
                for (int k = 0; k < shoots; ++k) {
                    Rng f(arm.child("shoot", k));
                    float u = .08f + .90f * (k + .4f * f.uniform()) / shoots, side = k % 2 ? 1.f : -1.f;
                    Vec3 along = normalize(at(std::min(1.f, u + .05f)) - at(u - .05f));
                    Vec3 flank = normalize(cross(up, along)) * side;
                    float open = f.range(.50f, .85f), out_of_plane = f.range(-.12f, .12f);
                    Vec3 e = normalize(along + flank * open + up * out_of_plane), q = at(u);
                    float extent = (.018f + reach * (.30f - .16f * u)) * f.range(.75f, 1.2f), tint = f.range(-.5f, .5f);
                    bool young = u > .7f || t > .85f;
                    auto& set = p.curves[brown ? 3 : young ? 2 : 1];
                    jointed(set, q, q + e * (.5f * extent), q + (e + along * .12f) * extent, .0015f, tint);
                    int leaves = std::clamp(int(extent * 170), 2, 8);
                    for (int l = 0; l < leaves; ++l) {
                        float s = .15f + .78f * (l + .5f) / leaves;
                        Vec3 n = normalize(cross(up, e)) * (l % 2 ? 1.f : -1.f);
                        float spread_out = f.range(.45f, .8f), size = f.range(.010f, .021f) * (1.15f - .5f * s);
                        Vec3 g = normalize(e + n * spread_out), a = q + e * (s * extent);
                        jointed(set, a, a + g * (.5f * size), a + g * size, .00125f, tint);
                    }
                }
            }
            prototype(std::move(p));
        }
    }

    // Two long fertile scales gape around a flat central plate, like the
    // bill of a duck with its tongue out.
    void cone() {
        Mesh m;
        m.default_material = husk;
        m.default_part = cones;
        m.double_sided = true;
        float gape = lerpf(.04f, .52f, smoothstep(.52f, .72f, env.season));
        auto bill = [&](float side, float len, float half, float curl, float tone) {
            uint32_t base = m.positions.size();
            constexpr int rows = 8, cols = 4;
            for (int j = 0; j <= rows; ++j)
                for (int k = 0; k <= cols; ++k) {
                    float t = float(j) / rows, u = 2.f * k / cols - 1;
                    float w = half * std::sqrt(std::max(.03f, 1 - t * t * t)) * (.55f + .45f * smoothstep(0, .3f, t));
                    float bow = curl * t * t + .0022f * std::sin(kPi * t) * (1 - .8f * u * u);
                    m.positions.push_back({len * t, u * w, side * bow + .0011f * side});
                    SurfaceAttrs a;
                    a.ao = .45f + .55f * t;
                    a.color_jitter = tone + .4f * (1 - std::abs(u)) - .3f * t;
                    m.attrs.push_back(a);
                    if (!j || !k) continue;
                    uint32_t q = base + j * (cols + 1) + k, s = q - cols - 1;
                    m.indices.insert(m.indices.end(), {s - 1, s, q, s - 1, q, q - 1});
                }
        };
        bill(1, .025f, .0050f, .025f * gape, .1f);
        bill(-1, .024f, .0050f, .025f * gape, -.2f);
        bill(0, .021f, .0036f, 0, .5f);
        bill(1, .008f, .0030f, .009f, -.4f);
        bill(-1, .008f, .0030f, .009f, -.4f);
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = "Duckbill cone";
        p.meshes.push_back(std::move(m));
        auto stalk = strands("Cone stalk", shoot_wood, cones, Type::RoundBSpline);
        stalk.add_strand({{-.012f, 0, .002f}, {-.005f, 0, 0}, {.001f, 0, 0}}, {.0009f, .0009f, .0012f});
        p.curves.push_back(std::move(stalk));
        cone_id = prototype(std::move(p));
    }

    void spray(Seed key, Vec3 p, Vec3 axis, float size, float light) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.2f, .95f, env.burn_severity - .7f * level);
        if (r.chance(.85f * scorch)) return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float gain = lerpf(.50f, 1.06f, light) * r.range(.82f, 1.18f), warm = r.range(.88f, 1.16f);
        st.tint_scale = Vec3{gain * warm, gain, gain * .9f};
        st.scorch = scorch;
        st.snow = env.snow_load * (.3f + .7f * light);
        st.moisture = .2f * std::max(0.f, env.moisture - .4f);
        // Fans stand on edge: the face normal stays close to horizontal.
        float turn = r.uniform() * kTwoPi, tip = r.range(-.28f, .28f);
        Vec3 face = radial(turn) + up * tip;
        float scale = size * r.range(.84f, 1.18f);
        int pick = r.range_int(0, fans - 1);
        Mat4 xf = frame(p, axis, face, scale);
        out.instances[pick].add(xf, st);
        if (light < .7f || !r.chance(.085f * env.age * (.35f + level))) return;
        for (int i = 0; i < 4; ++i) {
            Vec3 foot = xf.transform_point(Vec3{.30f - .045f * i, .05f * (i - 1.5f), 0});
            Vec3 hang = up * -1.f + r.unit_sphere() * .35f;
            float s = r.range(.9f, 1.2f);
            out.instances[cone_id].add(frame(foot, hang, face, s));
        }
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.55f * tree.nodes[parent].radius, .0036f + .0085f * reach);
        int steps = std::clamp(int(reach * 5.5f + .5f), 1, 7), node = parent;
        std::vector<Vec3> line{p};
        std::vector<float> size{width};
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .13f;
            dir = normalize(dir + wander + up * (.26f * t));
            p += dir * (reach / steps);
            float w = std::max(.0018f, width * (1 - .84f * t));
            node = tree.add_node({p, w, node, limb_bark, limbs, 2, 1 - .8f * t});
            line.push_back(p);
            size.push_back(w);
            float bright = light * (.70f + .30f * t);
            Vec3 side = normalize(cross(up, dir) + dir * .01f);
            for (float hand : {-1.f, 1.f}) {
                float open = b.range(.35f, .95f), rise = b.range(.25f, 1.0f);
                if (b.chance(.12f)) continue;
                spray(joint.child("side", hand > 0), p, dir + side * (hand * open) + up * rise, 1.02f - .2f * t, bright);
            }
            if (j == steps) spray(joint.child("tip"), p - dir * .06f, dir + up * .35f, 1.05f, bright);
        }
        twigs.add_strand(line, size);
    }

    // Low boughs dip from the bole, then sweep up like the arms of a
    // candelabrum. Higher ones ascend from the start.
    void bough(Seed key, float z, float angle, float reach) {
        Rng r(key);
        float level = saturate((z - crown) / (height - crown));
        int base = std::min(leader - 1, at_height(z));
        float width = std::min(.44f * tree.nodes[base].radius, .008f + .0165f * reach);
        float windward = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.03f + env.wind_damage * (.12f + .5f * windward))) {
            snag(key.child("break"), z, angle, reach * .35f, width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float start = lerpf(-.28f, .85f, level) + r.range(-.14f, .14f);
        float curl = lerpf(1.55f, .75f, level) * r.range(.75f, 1.3f) - .5f * env.snow_load;
        float veer = r.range(-.35f, .35f);
        int steps = std::clamp(int(reach * 5), 3, 24), node = base;
        Vec3 p = tree.nodes[base].pos;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps, yaw = veer * t + b.range(-.13f, .13f);
            float slope = start + curl * std::pow(t, 1.7f) + b.range(-.08f, .08f);
            Vec3 d = normalize(axis + across * yaw + up * slope);
            p += d * (1.08f * reach / steps);
            float w = std::max(.0028f, width * std::pow(1 - .94f * t, .8f));
            node = tree.add_node({p, w, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .8f, t) * (.76f + .24f * level);
            if (j == steps) {
                spray(joint, p - d * .1f, d + up * .3f, 1.12f, 1);
                spray(joint.child("a"), p - d * .14f, d + across * .6f + up * .3f, 1, 1);
                spray(joint.child("b"), p - d * .14f, d - across * .6f + up * .3f, 1, 1);
                continue;
            }
            float bare = reach > 1.4f ? .20f : 0;
            if (t < bare) continue;
            if (b.chance(.55f)) {
                float turn = b.range(-.6f, .6f);
                spray(joint.child("crest"), p, d * .6f + across * turn + up * .9f, .95f, light);
            }
            float envelope = std::min(1.f, 1.45f * (1 - t) + .22f) * smoothstep(bare - .2f, bare + .2f, t);
            for (int k = 0; k < 2; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(.10f / density)) continue;
                float along = s.range(.35f, 1.0f), rise = s.range(-.1f, .55f);
                float len = std::min(.95f, reach * s.range(.26f, .44f)) * envelope;
                Vec3 v = normalize(across * (k ? 1.f : -1.f) + axis * along + up * (.4f * slope + rise));
                if (len < .22f) spray(branch, p, v + up * .3f, .7f + 1.3f * len, light);
                else lateral(branch, node, v, len, light);
            }
        }
    }

    void canopy() {
        float z = .84f * crown, power = 1;
        for (int i = 0; z < top - .25f; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = (z - crown) / (height - crown);
            float a = phase + i * golden + r.range(-.5f, .5f);
            power = lerpf(power, r.range(.55f, 1.32f), .55f);
            float shape = std::pow(1 - std::max(t, 0.f), .66f) * (.72f + .28f * smoothstep(0, .2f, t));
            float reach = 1.08f * spread * shape * power * r.range(.8f, 1.15f);
            // The skirt of the crown is thinned, never cut off level.
            if (r.chance(smoothstep(.02f, .34f, t + .20f))) bough(key, z, a, std::max(.30f, std::min(reach, 1.6f * z)));
            z += r.range(.075f, .185f) * (1 - .3f * t) / density;
        }
        Vec3 tip = tree.nodes[leader].pos;
        spray(seed.child("leader"), tip - up * .05f, up, 1.05f, 1);
        for (int j = 0; j < 12; ++j) {
            float drop = .06f + .05f * j;
            spray(seed.child("spire", j), tip - up * drop, up * 1.1f + radial(j * golden) * (.35f + .05f * j), .7f + .02f * j, 1);
        }
        int stubs = int(crown * 3.2f);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs, reach = r.range(.05f, 1.3f) * t * t, w = r.range(.010f, .026f);
            snag(key, crown * (.35f + .85f * t), phase + j * golden, .08f + reach, w);
        }
    }

    void buttresses() {
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("root", i));
            float a = phase + kTwoPi * i / 7 + r.range(-.2f, .2f), bend = r.range(-.4f, .4f);
            float reach = radius * r.range(2.4f, 3.8f);
            Vec3 d = radial(a), side = cross(up, d);
            int node = at_height(.45f * radius);
            for (int j = 1; j <= 8; ++j) {
                float t = j / 8.f, w = radius * (.04f + .34f * std::pow(1 - t, 1.3f));
                Vec3 p = ground((d + side * (bend * t * t)) * (reach * t));
                float hump = .24f * radius * std::exp(-4 * t) - w * (.45f + .9f * t);
                node = tree.add_node({p + up * hump, w, node, bark, roots, 1, 1});
            }
        }
    }

    // Long ribbons of bast peel off and lie curled among the needles.
    void bark_strips() {
        auto ribbons = strands("Fallen bast ribbons", bark, litter);
        around("ribbon", 420, 1.2f * radius, 3.6f * radius + 1.2f, .8f, [&](Seed, Rng& r, Vec3 p) {
            float yaw = r.uniform() * kTwoPi, len = r.range(.12f, .5f), arch = r.range(.004f, .035f), w = r.range(.003f, .011f);
            float bend = r.range(-.3f, .3f), tint = r.range(-.8f, .7f);
            Vec3 d = radial(yaw), side = cross(up, d);
            Vec3 a = p + up * .006f, m = ground(p + d * (.5f * len) + side * (bend * len)) + up * arch, b = ground(p + d * len) + up * .008f;
            ribbons.add_strand({a, lerp(a, m, .6f) + up * (.3f * arch), m, b}, {w * .5f, w, w, w * .3f}, tint);
        });
        out.curves.push_back(std::move(ribbons));
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .42f * height;
        h.preferred_camera_dist = 1.5f * height;
        h.patch_radius = 34;
        h.slope_deg = 3;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 5;
        h.grass_density = .8f;
        buttresses();
        bark_strips();
        drifts(straw, .022f, .0016f, 3600, 1.7f * spread);
        stones(mat_id(B::SierraGranite), 70, 1.6f * radius, 2 * spread, .42f);
        fallen_sticks(230, 1.6f * spread);
        uint32_t fescue = tufts("Idaho fescue", mat_id(B::LiveGrass), mat_id(B::DryGrass), .38f, .0015f,
                                .30f + .5f * smoothstep(.4f, .7f, env.season) - .2f * env.moisture);
        plant(fescue, "fescue clump", 760, 1.4f, 2.7f * spread);
    }

    void grow() {
        sprays();
        cone();
        trunk();
        canopy();
        floor();
        float split = std::min(top, crown + 2.5f);
        shell("Lower bole", -.6f, split, 440, .017f);
        shell("Upper bole", split - .04f, top, 110, .04f);
        frayed_bark();
        limb_mesh(16, .09f, 1.6f);
        out.curves.push_back(std::move(twigs));
        finish();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "incense_cedar";
    out.category = "vegetation.tree";
    IncenseCedar(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("incense_cedar", "vegetation.tree",
                    "Incense cedar (Calocedrus decurrens) with cinnamon bast and vertical scale-leaf fans", generate)
