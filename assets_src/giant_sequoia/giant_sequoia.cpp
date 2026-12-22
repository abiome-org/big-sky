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

struct GiantSequoia {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    CurveSet twigs;
    PartId stem = out.register_part("Fluted fibrous bole", "tree.trunk");
    PartId roots = out.register_part("Root buttresses", "tree.root");
    PartId limbs = out.register_part("Gnarled limbs", "tree.branch");
    PartId dead = out.register_part("Broken limbs and dead top", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Awl-leaf cords", "tree.foliage");
    PartId cones = out.register_part("Serotinous cones", "tree.cone");
    PartId litter = out.register_part("Branchlet duff", "ground.litter");
    PartId stone = out.register_part("Granite boulders", "ground.rock");
    PartId herb = out.register_part("Meadow sedge", "ground.grass");
    PartId fern = out.register_part("Bracken", "ground.fern");
    MaterialId bark, limb_bark, deadwood, shoot_wood, awl, tips, straw, husk, bracken;
    float height, top, radius, crown, spread, phase, sway, density, scar;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0;

    static constexpr int plumes = 9;
    static constexpr float green_density = 900;

    GiantSequoia(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float tall = r.range(47, 53), stout = r.range(.080f, .090f), wide = r.range(.188f, .206f);
        height = clampf(params.get_float("height", tall * (.62f + .58f * env.age)), 8, 95);
        radius = .5f * clampf(params.get_float("dbh", height * stout * (.42f + .90f * env.age)), .3f, 9);
        float ratio = params.get_float("crown_ratio", .76f - .24f * env.age);
        crown = height * (1 - clampf(ratio, .25f, .95f));
        spread = params.get_float("crown_radius", height * wide);
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        sway = .004f * height;
        lean = radial(phase) * (height * (.006f + .035f * env.wind_damage));
        top = height - 1.1f;
        // Fuel gathers against the uphill side, so that is where fires eat
        // into the bole. The terrain hint rises towards (.8, .6).
        scar = .6435f + r.range(.05f, .55f);
        tree.name = "Sequoiadendron giganteum";
        materials();
        twigs = strands("Branchwood", shoot_wood, twig, Type::RoundBSpline);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Sequoia bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.190f, .076f, .036f}, .33f);
        m.weathering_tint = {.090f, .050f, .034f};
        m.roughness = .94f;
        m.bump_scale = 34;
        m.bump_strength = .75f;
        m.density_kg_m3 = 240;
        m.combustibility = .15f;
        bark = lib.register_material(m);
        m.name = "Sequoia limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .072f, .042f}, .31f);
        limb_bark = lib.register_material(m);
        m.name = "Sequoia branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.110f, .064f, .034f}, .27f);
        m.combustibility = .5f;
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Silver sequoia wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.178f, .150f, .124f}, .32f);
        deadwood = lib.register_material(m);

        // Bluish, waxy awls: a lifted blue shoulder over the visible bands
        // of its near relative, the coast redwood.
        const Spectrum12 leaf{{.0480f, .0520f, .0580f, .0960f, .1160f, .0740f, .0570f, .0430f, .2950f, .4950f, .5010f,
                               .4900f}};
        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.transmittance = {{.00002f, .0001f, .0012f, .026f, .038f, .017f, .0080f, .0008f, .210f, .330f, .326f, .322f}};
        m.roughness = .52f;
        m.coat_weight = .06f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.034f, .046f, .024f};
        auto blades = [&](const char* name, float gain, Vec3 hue) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                float tint = i < 3 ? hue.z : i < 5 ? hue.y : hue.x;
                m.reflectance.v[i] = leaf.v[i] * (i < 8 ? gain * tint : 1);
            }
            return lib.register_material(m);
        };
        float spring = 1 - smoothstep(.05f, .2f, std::abs(env.season - .36f));
        awl = blades("Sequoia awl leaves", .66f, {.92f, 1.03f, .72f});
        tips = blades("Sequoia shoot tips", .90f + .25f * spring, {.98f, 1.06f, .62f});
        m.name = "Bracken";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.050f, .088f, .018f}, {.200f, .098f, .030f}, smoothstep(.62f, .8f, env.season)), .47f);
        bracken = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Shed sequoia cords";
        m.reflectance = Spectrum12::from_rgb_and_nir({.165f, .074f, .030f}, .40f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Sequoia cone";
        m.reflectance = Spectrum12::from_rgb_and_nir({.098f, .090f, .034f}, .31f);
        m.bump_scale = 320;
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

    // A butt swell, then a thick column that hardly narrows until it is well
    // inside the crown.
    float girth(float z) const {
        float t = saturate(z / height), h = std::max(z, 0.f) / radius;
        float column = .80f * std::pow(1 - std::pow(t, 1.45f), .92f) + .05f * (1 - t);
        return std::max(.03f, radius * column * (1 + .30f * std::exp(-.95f * h) + .16f * std::exp(-.28f * h)));
    }

    // Signed depth inside the fire hollow, in units of its half width. It is
    // a tall gothic arch, widest at the ground.
    float hollow(float a, float z) const {
        float tall = radius * (3.3f + 1.8f * env.burn_severity) * (.55f + .65f * env.age);
        float t = saturate(z / tall);
        float half = (.47f + .24f * env.burn_severity) * std::pow(1 - t, .62f) + .001f;
        float edge = .16f * gradient_noise(Vec3{std::cos(a), std::sin(a), .33f * z} * 3.1f + Vec3(phase));
        return 1 - std::abs(std::remainder(a - scar, kTwoPi)) / half + edge * (1 - t) - 1.4f * smoothstep(.8f, 1, t);
    }

    // Rounded, spongy ridges a hand deep. They run unbroken for many metres,
    // braid together, and shed a felt of loose cinnamon fibre.
    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(1.f, .5f * radius) * 1.9f + up * z + Vec3{2.7f, 9.1f, phase};
        float h = std::max(z, 0.f), old = (1 - smoothstep(.35f, .98f, z / height)) * (.4f + .75f * env.age);
        float warp = gradient_noise(q * Vec3{1.6f, 1.6f, .20f});
        float fine = fbm(q * Vec3{13, 13, 1.5f}, 3);
        float fibre = gradient_noise(q * Vec3{39, 39, 1.8f} + Vec3(.8f * warp));
        float thread = gradient_noise(q * Vec3{83, 83, 4});
        float flute = std::sin(11 * (a - phase) + 2.3f * warp + 1.2f * std::sin(3 * a + phase));
        float fold = 1 - std::pow(.5f - .5f * flute, 2.4f);
        Vec2 cell = worley_noise(q * Vec3{6.2f, 6.2f, .30f} + Vec3(1.1f * warp + .07f * fine));
        Vec2 strip = worley_noise(q * Vec3{15, 15, .8f} + Vec3(.7f * warp));
        float ridge = smoothstep(.02f, .40f, cell.y - cell.x + .05f * fine);
        float cord = smoothstep(.01f, .24f, strip.y - strip.x);
        float shade = saturate((.10f + .60f * ridge + .20f * cord + .24f * fine + .20f * fibre + .12f * thread) * (.50f + .50f * fold));
        float torn = smoothstep(-.05f, .34f, gradient_noise(q * Vec3{4.4f, 4.4f, .5f} + up * 5) + .25f * fibre);
        Vec3 crest = lerp({.188f, .086f, .050f}, {.232f, .148f, .104f}, saturate(env.weathering * (.45f + 1.1f * warp)));
        crest = lerp(crest, {.250f, .083f, .032f}, .75f * torn);
        Vec3 rgb = lerp({.040f, .012f, .007f}, crest, smoothstep(.06f, .85f, shade));
        float depth = std::min(.115f, .075f * r) * old + .003f;
        float lift = r * (.085f * old + .11f * std::exp(-1.1f * h / radius)) * (fold - .7f)
                   + depth * (ridge - .6f + .30f * cord + .30f * fine + .14f * fibre + .05f * thread);
        // New wood curls over both sides of the wound as a smooth lip.
        float inside = hollow(a, z), burnt = smoothstep(.02f, .34f, inside);
        float lip = std::exp(-std::pow((inside + .13f) / .16f, 2.f)) * (h < 4.6f * radius ? 1.f : 0.f);
        float alligator = worley_noise(q * Vec3{9, 9, 6}).x;
        lift = lerpf(lift + .10f * r * lip, -r * (.10f + .30f * smoothstep(.1f, .9f, inside)) + .05f * alligator, burnt);
        rgb = lerp(rgb, lerp({.009f, .008f, .007f}, {.036f, .030f, .026f}, smoothstep(.2f, .6f, alligator)), burnt);
        // Old ground fires singed the ridges for a few metres all round.
        float singe = smoothstep(.12f, .5f, .30f + 1.1f * env.burn_severity + .7f * warp + .3f * fine - .22f * h - .35f * std::abs(std::remainder(a - scar, kTwoPi)));
        rgb = lerp(rgb, {.017f, .013f, .011f}, .85f * singe * (1 - burnt));
        float nir = lerpf(.12f + .23f * shade, .035f, std::max(burnt, .85f * singe));
        return {lift, rgb, nir, lerpf(shade, .35f, burnt)};
    }

    // Overlapping awls, 5 mm long, clothe a cord that is itself about 3 mm
    // thick; their free tips give it a rasp-like outline.
    void rope(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, bool young) {
        Rng r(key);
        Vec3 bend = r.unit_sphere() * .30f;
        float tone = r.range(-.45f, .3f), w = r.range(.0014f, .0018f);
        auto at = [&](float t) { return foot + dir * (t * len) + bend * (t * t * len); };
        auto& set = p.curves[young ? 2 : 1];
        set.add_strand({foot, at(.33f), at(.67f), at(1)}, {w * .8f, w, w * .95f, w * .4f}, tone);
        Basis across = Basis::from_normal(dir);
        int count = std::max(5, int(len * 430));
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("awl", i));
            float t = (i + b.uniform()) / count, turn = i * golden, size = b.range(.0050f, .0085f), gape = b.range(.40f, .85f);
            Vec3 n = across.tangent * std::cos(turn) + across.bitangent * std::sin(turn), a = at(t) + n * (.5f * w);
            float thick = b.range(.00085f, .0012f), tint = clampf(tone + b.range(-.4f, .5f), -1, 1);
            set.add_strand({a, a + normalize(dir + n * gape) * size}, {thick, thick * .25f}, tint);
        }
    }

    void sprays() {
        for (int v = 0; v < plumes; ++v) {
            Prototype p;
            p.name = "Sequoia foliage plume " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Awl cords", awl, foliage));
            p.curves.push_back(strands("Young cords", tips, foliage));
            Seed key = seed.child("plume", v);
            Rng r(key);
            float len = r.range(.34f, .46f), cy = r.range(-.25f, .25f), cz = r.range(-.05f, .30f);
            auto axis = [&](float t) { return Vec3{len * t, cy * len * t * t, cz * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.35f), axis(.7f), axis(1)}, {.0055f, .0042f, .0028f, .0016f});
            int arms = r.range_int(15, 19);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .08f + .90f * (j + .5f * b.uniform()) / arms, turn = j * golden + b.range(-.4f, .4f);
                Vec3 out_dir{0, std::cos(turn), std::sin(turn)};
                float open = b.range(.65f, 1.25f) * (1 - .35f * t), reach = len * (.50f - .22f * t) * b.range(.75f, 1.2f);
                Vec3 d = normalize(Vec3{1, 0, 0} + out_dir * open), base = axis(t);
                rope(p, arm, base, d, reach, t > .8f);
                int cords = 4 + int(reach * 42);
                Basis across = Basis::from_normal(d);
                for (int k = 0; k < cords; ++k) {
                    Seed bud = arm.child("cord", k);
                    Rng s(bud);
                    float u = .10f + .86f * (k + .5f * s.uniform()) / cords, roll = k * golden, gape = s.range(.55f, 1.0f);
                    Vec3 e = across.tangent * std::cos(roll) + across.bitangent * std::sin(roll);
                    float size = s.range(.036f, .078f) * (1.15f - .4f * u);
                    rope(p, bud, base + d * (u * reach), normalize(d + e * gape), size, u > .62f || t > .82f);
                }
            }
            prototype(std::move(p));
        }
    }

    // Egg-shaped cones stay green and closed for decades. Their diamond
    // shields are creased across the middle.
    void cone() {
        Mesh m;
        m.default_material = husk;
        m.default_part = cones;
        constexpr int plates = 32, rows = 24, cols = 36;
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i < cols; ++i) {
                float polar = kPi * j / rows;
                Vec3 n = radial(kTwoPi * i / cols) * std::sin(polar) + up * std::cos(polar);
                float best = -1, next = -1;
                Vec3 centre;
                for (int k = 0; k < plates; ++k) {
                    float z = 1 - 2 * (k + .5f) / plates;
                    Vec3 c = radial(k * golden) * std::sqrt(1 - z * z) + up * z;
                    float score = dot(n, c);
                    if (score > best) next = std::exchange(best, score), centre = c;
                    else next = std::max(next, score);
                }
                float seam = smoothstep(0, .045f, best - next), crease = 1 - smoothstep(0, .05f, std::abs(n.z - centre.z));
                Vec3 p = n * (.0215f * (.88f + .12f * seam - .045f * crease));
                // Stretch along local X, the hanging axis of the cone.
                m.positions.push_back({1.42f * p.z + .024f, p.x, p.y});
                SurfaceAttrs a;
                a.ao = saturate(.25f + .75f * seam - .3f * crease);
                a.color_jitter = gradient_noise(centre * 7) + .3f * seam;
                m.attrs.push_back(a);
                if (!j) continue;
                uint32_t q = j * cols + i, w = j * cols + (i + 1) % cols;
                m.indices.insert(m.indices.end(), {q - cols, q, w, q - cols, w, w - cols});
            }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = "Sequoia cone";
        p.meshes.push_back(std::move(m));
        cone_id = prototype(std::move(p));
    }

    void spray(Seed key, Vec3 p, Vec3 axis, float size, float light) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.35f, 1, env.burn_severity - .55f * level);
        if (r.chance(.8f * scorch)) return;
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float gain = lerpf(.60f, 1.08f, light) * r.range(.80f, 1.20f), warm = r.range(.86f, 1.12f);
        st.tint_scale = Vec3{gain * warm, gain, gain * .97f};
        st.scorch = scorch;
        st.snow = env.snow_load * (.3f + .7f * light);
        st.moisture = .2f * std::max(0.f, env.moisture - .4f);
        Vec3 face = r.unit_sphere();
        float scale = size * r.range(.82f, 1.2f);
        int pick = r.range_int(0, plumes - 1);
        Mat4 xf = frame(p, axis, face, scale);
        out.instances[pick].add(xf, st);
        if (light < .55f || !r.chance(.045f * env.age)) return;
        for (int i = 0; i < 3; ++i) {
            Vec3 foot = xf.transform_point(Vec3{.30f, .035f * (i - 1), .02f}), hang = r.unit_sphere() - up * .8f;
            float s = r.range(.85f, 1.2f);
            out.instances[cone_id].add(frame(foot, hang, axis, s));
        }
    }

    // One billow of the crown: branches radiate from the end of a limb and
    // hold their foliage out on a rounded, sky-facing dome.
    void billow(Seed key, int parent, Vec3 heading, float size, float light) {
        Rng r(key);
        Vec3 hub = tree.nodes[parent].pos;
        float stout = std::min(.6f * tree.nodes[parent].radius, .010f + .018f * size);
        int arms = std::clamp(int(8 * size * size + 6), 6, 28);
        for (int j = 0; j < arms; ++j) {
            Seed arm = key.child("arm", j);
            Rng b(arm);
            float z = 1 - 1.45f * (j + b.uniform()) / arms, a = j * golden + b.range(-.3f, .3f);
            Vec3 dome = radial(a) * std::sqrt(std::max(0.f, 1 - z * z)) + up * z;
            Vec3 d = normalize(dome * .95f + heading * .42f);
            float reach = size * b.range(.55f, 1.20f) * (d.z < 0 ? .85f : 1), hang = b.range(.02f, .16f);
            Vec3 kink = b.unit_sphere() * (.12f * reach);
            auto at = [&](float t) { return hub + d * (reach * t) + kink * (4 * t * (1 - t)) + up * (hang * reach * (t * t - t)); };
            twigs.add_strand({hub, at(.3f), at(.65f), at(1)}, {stout, stout * .7f, stout * .4f, .0026f}, b.range(-.5f, .5f));
            int node = parent;
            for (float t : {.5f, 1.f})
                node = tree.add_node({at(t), lerpf(stout, .003f, t), node, limb_bark, limbs, 2, .2f});
            int shoots = 4 + int(4 * reach);
            for (int k = 0; k < shoots; ++k) {
                Seed bud = arm.child("bud", k);
                Rng s(bud);
                float t = std::min(1.f, .42f + .62f * (k + .5f * s.uniform()) / shoots), side = s.range(.35f, 1.0f), roll = k * golden;
                if (s.chance(.5f * (1 / density - .6f))) continue;
                Basis across = Basis::from_normal(d);
                Vec3 v = d + (across.tangent * std::cos(roll) + across.bitangent * std::sin(roll)) * side + up * .35f;
                spray(bud, at(t), v, 1.18f, light * (.50f + .50f * t) * (.70f + .30f * saturate(d.z + .5f)));
            }
        }
    }

    // Limbs as thick as ordinary trees leave the bole at right angles, sag,
    // and then turn upwards at a knee.
    void limb(Seed key, float z, float angle, float reach, float width, float lift) {
        Rng r(key);
        int base = std::min(leader - 1, at_height(z)), node = base;
        float level = saturate((z - crown) / (height - crown)), windward = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.05f + env.wind_damage * (.1f + .5f * windward))) {
            snag(key.child("break"), z, angle, .30f * reach, .8f * width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float knee = r.range(.30f, .62f), veer = r.range(-.5f, .5f), start = lift + r.range(-.35f, .15f), climb = r.range(.7f, 1.7f);
        int steps = std::clamp(int(reach * 1.9f), 4, 16);
        Vec3 p = tree.nodes[base].pos;
        float bole = tree.nodes[base].radius;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps, yaw = veer * t + b.range(-.42f, .42f);
            float slope = start + climb * smoothstep(knee - .18f, knee + .25f, t) + b.range(-.25f, .25f);
            Vec3 d = normalize(axis + across * yaw + up * slope);
            p += d * ((j == 1 ? .8f * bole : 0) + reach / steps);
            float knot = b.range(.86f, 1.16f), w = std::max(.014f, width * std::pow(1 - .88f * t, .72f) * knot);
            node = tree.add_node({p, w, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = .62f + .38f * smoothstep(.2f, .9f, t) * (.6f + .4f * level);
            if (j == steps) {
                billow(joint, node, d, std::min(1.45f, .50f + .19f * reach), light);
                continue;
            }
            if (t < .28f && reach > 2) continue;
            for (int k = 0; k < 3; ++k) {
                Seed fork = joint.child("fork", k);
                Rng s(fork);
                if (s.chance((k == 2 ? .5f : .22f) / density)) continue;
                float along = s.range(.2f, .9f), rise = s.range(-.25f, .75f), out_by = reach * s.range(.14f, .30f) * (1.25f - .6f * t);
                Vec3 v = normalize(across * (k == 2 ? .3f : k ? 1.f : -1.f) + axis * along + up * (k == 2 ? .9f : rise)), q = p;
                int branch = node, joints = 2 + int(out_by * 1.6f);
                for (int i = 1; i <= joints; ++i) {
                    Vec3 bend = s.unit_sphere() * .32f;
                    v = normalize(v + bend + up * .14f);
                    q += v * (out_by / joints);
                    branch = tree.add_node({q, std::max(.010f, .46f * w * (1 - .6f * i / joints)), branch, limb_bark, limbs, 1, .3f});
                }
                float shrink = s.uniform(), size = lerpf(1.1f, .52f, shrink) * std::min(1.2f, .45f + .20f * reach);
                billow(fork, branch, v, size, light);
            }
        }
    }

    void canopy() {
        float z = crown, power = 1;
        for (int i = 0; z < top - .4f; ++i) {
            Seed key = seed.child("limb", i);
            Rng r(key);
            float t = (z - crown) / (height - crown);
            float a = phase + i * golden + r.range(-.3f, .3f);
            power = lerpf(power, r.range(.74f, 1.28f), .8f);
            // Blunt dome: nearly full width until the last fifth.
            float shape = std::sqrt(std::max(0.f, 1 - std::pow(t, 2.6f))) * (.80f + .20f * smoothstep(0, .20f, t));
            float reach = std::max(.7f, spread * shape * power * r.range(.70f, .98f) - tree.nodes[at_height(z)].radius);
            float width = std::min(.42f * tree.nodes[at_height(z)].radius, (.045f + .034f * reach) * r.range(.85f, 1.35f));
            limb(key, z, a, reach, width, lerpf(-.12f, .85f, std::pow(t, 2.2f)));
            z += r.range(.24f, .62f) * (height / 50) * (1 - .25f * t) / density;
        }
        Vec3 tip = tree.nodes[leader].pos;
        billow(seed.child("apex"), leader, up, 1.55f, 1);
        for (int j = 0; j < 12; ++j) {
            // Short limbs crowd below the summit and round off the dome.
            Rng r(seed.child("crest", j));
            float a = phase + j * golden, reach = r.range(.6f, 1.0f) * (.35f + .25f * j), size = r.range(.75f, 1.2f) * (.62f + .035f * j);
            Vec3 q = tree.nodes[std::max(0, leader - 1 - 4 * j)].pos;
            int node = std::max(0, leader - 1 - 4 * j);
            for (int i = 1; i <= 3; ++i) {
                q += (radial(a) * .85f + up * (.16f * i)) * (reach / 2);
                node = tree.add_node({q, .07f - .015f * i, node, limb_bark, limbs, 1, .2f});
            }
            billow(seed.child("summit", j), node, up, size, 1);
        }
        // Drought and lightning kill the leader of the oldest trees.
        if (env.age > .8f) {
            int node = leader;
            Vec3 d = up;
            for (int j = 1; j <= 7; ++j) {
                Rng r(seed.child("spike", j));
                d = normalize(d + r.unit_sphere() * .16f);
                tip += d * .55f;
                node = tree.add_node({tip, .13f * (1 - j / 7.6f), node, deadwood, dead, 1, 1});
            }
        }
        int stubs = int(crown * .75f);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs, reach = r.range(.15f, 2.4f) * t * t, w = r.range(.03f, .085f);
            float h = crown * (.42f + .62f * t);
            snag(key, h, phase + j * golden, .12f + reach, w);
        }
    }

    void buttresses() {
        for (int i = 0; i < 10; ++i) {
            Rng r(seed.child("root", i));
            float a = phase + kTwoPi * i / 10 + r.range(-.2f, .2f), bend = r.range(-.35f, .35f), reach = radius * r.range(1.9f, 2.6f);
            // The wound is open to the ground, so no root crosses its mouth.
            if (std::abs(std::remainder(a - scar, kTwoPi)) < .5f) continue;
            Vec3 d = radial(a), side = cross(up, d);
            int node = at_height(.3f * radius);
            for (int j = 1; j <= 8; ++j) {
                float t = j / 8.f, w = radius * (.34f - .27f * t);
                Vec3 p = ground((d + side * (bend * t * t)) * (reach * t));
                float hump = .16f * radius * std::exp(-3 * t) - w * (.55f + .8f * t);
                node = tree.add_node({p + up * hump, w, node, bark, roots, 1, 1});
            }
        }
    }

    uint32_t fern_colony() {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 3; ++v) {
            Prototype p;
            p.name = "Bracken " + std::to_string(v);
            p.curves.push_back(strands("Stipes", shoot_wood, fern, Type::RoundBSpline));
            p.curves.push_back(strands("Pinnules", bracken, fern));
            Seed key = seed.child("bracken", v);
            for (int f = 0; f < 5; ++f) {
                Rng r(key.child("frond", f));
                float len = r.range(.55f, .95f), a = f * golden + r.range(-.4f, .4f), rise = r.range(.7f, 1.2f);
                Vec3 d = radial(a), side = cross(up, d);
                auto at = [&](float t) { return d * (len * (.15f * t + .75f * t * t)) + up * (len * (rise * t - .62f * rise * t * t)); };
                p.curves[0].add_strand({up * -.04f, at(.3f), at(.65f), at(1)}, {.0042f, .0034f, .0022f, .0006f});
                for (int j = 0; j < 22; ++j) {
                    float t = .32f + .66f * j / 22, hand = j % 2 ? 1.f : -1.f, size = len * .46f * (1.03f - t) * r.range(.85f, 1.12f), dip = r.range(-.1f, .2f);
                    Vec3 e = normalize(side * hand + d * .35f - up * dip), b = at(t), n = normalize(cross(up, e));
                    for (int k = 0; k < 16; ++k) {
                        float u = (k + .5f) / 16, half = .30f * size * (1.04f - u);
                        Vec3 q = b + e * (u * size) - up * (.12f * size * u * u), g = normalize(n * (k % 2 ? 1.f : -1.f) + e * .35f);
                        p.curves[1].add_strand({q, q + g * (.55f * half), q + g * half}, {.0052f, .0044f, .0010f}, .5f - u);
                    }
                }
            }
            prototype(std::move(p));
        }
        return first;
    }

    // Storms drop whole foliage plumes and limb wood around the butt.
    void windfall() {
        around("fallen plume", 70, 1.3f * radius, 1.3f * spread, .8f, [&](Seed, Rng& r, Vec3 p) {
            InstanceState st;
            float g = r.range(.45f, .9f), yaw = r.uniform() * kTwoPi, s = r.range(.7f, 1.1f);
            st.tint_scale = {1.5f * g, g, .6f * g};
            int pick = r.range_int(0, plumes - 1);
            out.instances[pick].add(frame(p + up * .06f, radial(yaw), up, s), st);
        });
        around("dropped cone", 130, 1.2f * radius, 1.1f * spread, .8f, [&](Seed, Rng& r, Vec3 p) {
            float yaw = r.uniform() * kTwoPi, s = r.range(.85f, 1.2f);
            InstanceState st;
            st.tint_scale = {1.5f, .95f, .8f};
            out.instances[cone_id].add(frame(p + up * .018f, radial(yaw), up, s), st);
        });
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("log", i));
            float a = r.uniform() * kTwoPi, d = r.range(2.0f, 3.4f) * radius, yaw = r.uniform() * kTwoPi, len = r.range(1.3f, 3.6f), w = r.range(.05f, .13f);
            Vec3 along = radial(yaw), p = radial(a) * d;
            TubeGraph log;
            int node = -1;
            for (int j = 0; j <= 6; ++j) {
                float t = j / 6.f, crook = r.range(-.06f, .06f);
                Vec3 q = ground(p + along * (len * t) + cross(up, along) * crook) + up * (.55f * w);
                node = log.add_node({q, w * (1 - .45f * t), node, deadwood, litter, 0, 1});
            }
            TubeMeshOptions opts;
            opts.radial_segments_base = 22;
            opts.bark_ridge_depth = .10f;
            opts.bark_ridge_freq = 9;
            Mesh m = geom_ops::mesh_tube_graph(log, opts, seed.child("log bark", i));
            m.name = "Fallen limb";
            store(std::move(m));
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .38f * height;
        h.preferred_camera_dist = 1.45f * height;
        h.patch_radius = 55;
        h.slope_deg = 3;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 8;
        h.grass_density = .4f;
        buttresses();
        windfall();
        drifts(straw, .030f, .0024f, 5200, 1.35f * spread);
        stones(mat_id(B::SierraGranite), 90, 1.6f * radius, 2 * spread, .85f);
        fallen_sticks(300, 1.3f * spread);
        plant(fern_colony(), "bracken colony", 300, 1.8f * radius, 2.0f * spread);
        uint32_t sedge = tufts("Meadow sedge", mat_id(B::LiveGrass), mat_id(B::DryGrass), .42f, .0022f,
                               .28f + .4f * smoothstep(.5f, .8f, env.season));
        plant(sedge, "sedge clump", 900, 1.7f * radius, 2.3f * spread);
    }

    void grow() {
        sprays();
        cone();
        trunk();
        canopy();
        floor();
        float low = std::min(crown, 5.5f * radius);
        shell("Fire-scarred butt", -.8f, low, 620, .034f);
        shell("Bole", low - .05f, top, 260, .055f);
        limb_mesh(22, .12f, 1.35f);
        out.curves.push_back(std::move(twigs));
        finish();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "giant_sequoia";
    out.category = "vegetation.tree";
    GiantSequoia(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("giant_sequoia", "vegetation.tree",
                    "Giant sequoia (Sequoiadendron giganteum) with fire-scarred fluted bole and billowing crown", generate)
