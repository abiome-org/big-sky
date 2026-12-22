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

struct Knee {
    Vec2 at;
    float height, girth;
};

struct BaldCypress {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree;
    CurveSet twigs;
    PartId stem = out.register_part("Fluted buttress bole", "tree.trunk");
    PartId knees = out.register_part("Pneumatophore knees", "tree.root");
    PartId roots = out.register_part("Lateral roots", "tree.root");
    PartId limbs = out.register_part("Spreading boughs", "tree.branch");
    PartId dead = out.register_part("Bleached stubs", "tree.deadwood");
    PartId twig = out.register_part("Branchlets", "tree.twig");
    PartId foliage = out.register_part("Deciduous needle sprays", "tree.foliage");
    PartId cones = out.register_part("Globose cones", "tree.cone");
    PartId moss = out.register_part("Spanish moss", "tree.epiphyte");
    PartId pool = out.register_part("Backwater", "ground.water");
    PartId litter = out.register_part("Russet needle rafts", "ground.litter");
    PartId stone = out.register_part("Mud hummocks", "ground.soil");
    PartId herb = out.register_part("Swamp sedge", "ground.grass");
    MaterialId bark, limb_bark, deadwood, shoot_wood, needle, tips, straw, husk, tillandsia, water, mud;
    float height, top, radius, crown, spread, phase, sway, density, turned, leafy;
    Vec3 lean;
    int leader = 0;
    uint32_t cone_id = 0, moss_id = 0;

    static constexpr int fans = 9, flutes = 9;
    static constexpr float green_density = 820, waterline = -.075f;

    BaldCypress(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        float tall = r.range(26, 31), stout = r.range(.030f, .035f), wide = r.range(.18f, .205f);
        height = clampf(params.get_float("height", tall * (.60f + .62f * env.age)), 4, 45);
        // Measured above the swell, as foresters do for this species.
        radius = .5f * clampf(params.get_float("dbh", height * stout * (.62f + .58f * env.age)), .1f, 3.5f);
        float ratio = params.get_float("crown_ratio", r.range(.69f, .82f) - .12f * env.age);
        crown = height * (1 - clampf(ratio, .25f, .92f));
        spread = params.get_float("crown_radius", height * wide);
        density = clampf(params.get_float("density", 1), .3f, 1.6f);
        phase = r.uniform() * kTwoPi;
        sway = .007f * height;
        lean = radial(phase) * (height * (.010f + .05f * env.wind_damage));
        top = height - .5f;
        // Foliage flushes in spring, turns russet in autumn, then drops.
        turned = smoothstep(.62f, .76f, env.season);
        leafy = smoothstep(.10f, .24f, env.season) * (1 - smoothstep(.84f, .95f, env.season));
        tree.name = "Taxodium distichum";
        materials();
        twigs = strands("Lateral branches", shoot_wood, twig, Type::RoundBSpline);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::PonderosaBarkFissure));
        m.name = "Bald cypress bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .108f, .080f}, .31f);
        m.weathering_tint = {.088f, .080f, .064f};
        m.roughness = .87f;
        m.micro_detail = MicroDetailType::BarkFissure;
        m.bump_scale = 134;
        m.bump_strength = .55f;
        m.density_kg_m3 = 400;
        bark = lib.register_material(m);
        m.name = "Bald cypress limb bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.140f, .108f, .084f}, .30f);
        limb_bark = lib.register_material(m);
        m.name = "Bald cypress branchlets";
        m.reflectance = Spectrum12::from_rgb_and_nir({.125f, .076f, .045f}, .28f);
        shoot_wood = lib.register_material(m);
        m = lib.get(mat_id(B::WeatheredTimber));
        m.name = "Bleached cypress wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.170f, .150f, .126f}, .31f);
        deadwood = lib.register_material(m);

        // Thin deciduous needles are paler and pass more light than those of
        // the evergreens. In autumn the chlorophyll bands lift to russet.
        const Spectrum12 green{{.0240f, .0260f, .0300f, .0740f, .0980f, .0580f, .0420f, .0300f, .2900f, .4900f, .4980f,
                                .4880f}};
        const Spectrum12 rust = Spectrum12::from_rgb_and_nir({.185f, .066f, .017f}, .445f);
        const Spectrum12 green_through{{.0010f, .0015f, .0040f, .0580f, .0840f, .0390f, .0200f, .0030f, .2900f, .4100f,
                                        .4060f, .4000f}};
        const Spectrum12 rust_through = Spectrum12::from_rgb_and_nir({.120f, .036f, .006f}, .36f);
        m = lib.get(mat_id(B::PonderosaNeedleLive));
                // A ribbon stands in for a rounded needle, which would spread its
        // Fresnel lobe. A lower index keeps level fans from greying over.
        m.ior = 1.2f;
        m.roughness = .60f;
        m.coat_weight = .02f;
        m.coat_roughness = .4f;
        m.weathering_tint = {.060f, .056f, .020f};
        auto blades = [&](const char* name, float gain, float shift) {
            m.name = name;
            for (int i = 0; i < Spectrum12::kBands; ++i) {
                m.reflectance.v[i] = lerpf(green.v[i], rust.v[i], shift) * (i < 8 ? gain : 1);
                m.transmittance.v[i] = lerpf(green_through.v[i], rust_through.v[i], shift);
            }
            return lib.register_material(m);
        };
        needle = blades("Bald cypress needles", .62f, turned);
        tips = blades("Bald cypress outer needles", .78f, saturate(1.25f * turned));
        m.name = "Spanish moss";
        m.reflectance = Spectrum12::from_rgb_and_nir({.150f, .165f, .118f}, .42f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.030f, .038f, .022f}, .20f);
        m.roughness = .8f;
        m.coat_weight = 0;
        tillandsia = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Fallen cypress sprays";
        m.reflectance = Spectrum12::from_rgb_and_nir({.170f, .066f, .024f}, .40f);
        straw = lib.register_material(m);
        m = lib.get(mat_id(B::PineCone));
        m.name = "Bald cypress cone";
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp({.085f, .105f, .040f}, {.125f, .078f, .042f}, smoothstep(.6f, .8f, env.season)), .32f);
        m.bump_scale = 380;
        m.bump_strength = .2f;
        husk = lib.register_material(m);
        // Tannins stain blackwater the colour of strong tea.
        m = lib.get(mat_id(B::ShallowWater));
        m.name = "Tannin backwater";
        m.reflectance = Spectrum12::from_rgb_and_nir({.020f, .017f, .008f}, .004f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.17f, .085f, .022f}, .03f);
        m.bump_strength = .03f;
        water = lib.register_material(m);
        m = lib.get(mat_id(B::DampSoil));
        m.name = "Organic mud";
        m.reflectance = Spectrum12::from_rgb_and_nir({.044f, .032f, .020f}, .085f);
        mud = lib.register_material(m);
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
            float z = i < 0 ? .8f * i : top * i / count;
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

    // The bole above the swell tapers slowly. Below head height the buttress
    // opens out to more than twice that width.
    float girth(float z) const {
        float t = saturate(z / height), h = std::max(z, 0.f) / std::sqrt(radius / .45f);
        float swell = 1.22f * std::exp(-.77f * h) + .32f * std::exp(-.32f * h);
        return std::max(.012f, radius * std::pow(1 - .96f * t, .80f) * (1 + swell) * lerpf(.12f, 1, smoothstep(-1.6f, -.15f, z)));
    }

    // Buttress ribs are rounded and unequal; the flutes between them are
    // narrow folds that run up into the straight bole.
    float rib(float a, float z) const {
        float wander = .24f * gradient_noise(radial(a) * 1.7f + up * (.22f * z) + Vec3(phase));
        float s = std::sin(.5f * flutes * (a - phase + wander) + .5f * std::sin(2 * a + 1.3f * phase));
        return std::pow(std::abs(s) + .001f, .62f);
    }

    Skin skin(float a, float z, float r) const {
        Vec3 d = radial(a);
        Vec3 q = d * std::min(radius * 1.6f, 1.1f) + up * z + Vec3{1.9f, 6.7f, phase};
        float h = std::max(z, 0.f), old = (1 - smoothstep(.25f, .95f, z / height)) * (.5f + .65f * env.age);
        float warp = gradient_noise(q * Vec3{4, 4, .8f});
        float fine = fbm(q * Vec3{56, 56, 3}, 3);
        float fibre = gradient_noise(q * Vec3{96, 96, 3.4f} + Vec3(.7f * warp));
        Vec2 cell = worley_noise(q * Vec3{33, 33, 1.42f} + Vec3(.9f * warp + .12f * fine));
        float strip = smoothstep(.02f, .26f, cell.y - cell.x);
        float fold = rib(a, z);
        float shade = saturate((.20f + .58f * strip + .30f * fine + .22f * fibre) * (.45f + .55f * smoothstep(.12f, .7f, fold)));
        float torn = smoothstep(.10f, .40f, gradient_noise(q * Vec3{10, 10, 1} + up * 8) + .2f * fibre);
        Vec3 crest = lerp({.150f, .100f, .073f}, {.205f, .176f, .146f}, saturate(env.weathering * (.75f + warp)));
        crest = lerp(crest, {.176f, .082f, .044f}, .75f * torn);
        Vec3 rgb = lerp({.034f, .021f, .014f}, crest, smoothstep(.08f, .85f, shade));
        // Floods leave a dark, silt-stained band with a pale line of dried
        // lichen at its upper limit.
        float flood = .75f + .5f * env.moisture + .10f * warp + .05f * fine;
        float drowned = 1 - smoothstep(flood - .10f, flood + .06f, z);
        float mark = std::exp(-std::pow((z - flood - .12f) / .10f, 2.f));
        rgb = lerp(rgb, rgb * Vec3{.44f, .42f, .40f} + Vec3{.008f, .008f, .004f}, drowned);
        rgb = lerp(rgb, {.240f, .228f, .184f}, .38f * mark * shade);
        float mossy = smoothstep(.30f, .70f, .3f * d.y + .8f * warp + .7f * env.moisture + .3f * fine - .22f * std::abs(z - flood - .4f));
        rgb = lerp(rgb, {.046f, .070f, .016f}, .7f * mossy * (1 - drowned));
        float flare = .81f * std::exp(-.62f * h / std::sqrt(radius / .45f)) + .045f * old;
        float depth = std::min(.018f, .05f * r) * old + .001f;
        return {r * flare * (fold - .74f) + depth * (strip - .55f + .35f * fine + .2f * fibre - .2f * torn), rgb,
                lerpf(.12f + .21f * shade, .05f, .6f * drowned), shade};
    }

    // Two-ranked needles about 13 mm long along a shed-as-a-unit branchlet.
    void feather(Prototype& p, Seed key, Vec3 foot, Vec3 dir, float len, int set) {
        Rng r(key);
        float tilt = r.range(-.35f, .35f), sag = r.range(.05f, .40f), tone = r.range(-.35f, .35f);
        Vec3 side = normalize(cross(up, dir) + up * tilt), n = normalize(cross(dir, side));
        auto at = [&](float t) { return foot + dir * (t * len) - up * (sag * len * t * t); };
        p.curves[0].add_strand({foot, at(.33f), at(.66f), at(1)}, {.0009f, .0008f, .0006f, .0003f});
        int count = std::max(6, int(len * 620));
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("needle", i));
            float t = (i + b.uniform()) / count;
            float size = b.range(.0105f, .0165f) * std::pow(std::sin(kPi * (.10f + .84f * t)), .55f), w = b.range(.00070f, .00095f);
            float forwards = b.range(.22f, .62f), lift = b.range(-.14f, .18f), tint = clampf(tone + b.range(-.4f, .4f), -1, 1);
            Vec3 d = normalize(side * (i % 2 ? 1.f : -1.f) + dir * forwards + n * lift), a = at(t);
            p.curves[set].add_strand({a, a + d * (.55f * size), a + d * size}, {w * .75f, w, w * .3f}, tint);
        }
    }

    void sprays() {
        for (int v = 0; v < fans; ++v) {
            Prototype p;
            p.name = "Feathery cypress spray " + std::to_string(v);
            p.curves.push_back(strands("Axes", shoot_wood, twig, Type::RoundBSpline));
            p.curves.push_back(strands("Needles", needle, foliage));
            p.curves.push_back(strands("Outer needles", tips, foliage));
            Seed key = seed.child("fan", v);
            Rng r(key);
            float len = r.range(.34f, .48f), sag = r.range(.10f, .45f), veer = r.range(-.25f, .25f);
            auto axis = [&](float t) { return Vec3{len * t, veer * len * t * t, -sag * len * t * t}; };
            p.curves[0].add_strand({{}, axis(.35f), axis(.7f), axis(1)}, {.0036f, .0028f, .0018f, .0009f});
            int arms = r.range_int(8, 11);
            for (int j = 0; j < arms; ++j) {
                Seed arm = key.child("arm", j);
                Rng b(arm);
                float t = .08f + .88f * (j + .5f * b.uniform()) / arms, hand = j % 2 ? 1.f : -1.f;
                float yaw = hand * b.range(.55f, 1.05f), dip = b.range(-.45f, .30f);
                float reach = len * (.52f - .30f * t) * b.range(.7f, 1.2f);
                Vec3 base = axis(t), d = normalize(radial(yaw) + up * dip);
                p.curves[0].add_strand({base, base + d * (.5f * reach), base + d * reach}, {.0019f, .0015f, .0008f});
                int feathers = 3 + int(reach * 26);
                for (int k = 0; k <= feathers; ++k) {
                    Seed plume = arm.child("feather", k);
                    Rng s(plume);
                    float u = k == feathers ? 1 : .12f + .82f * (k + .5f * s.uniform()) / feathers, side = k % 2 ? 1.f : -1.f;
                    float open = s.range(.5f, 1.1f), drop = s.range(-.55f, .25f), size = s.range(.050f, .098f);
                    Vec3 e = k == feathers ? d : normalize(d + cross(up, d) * (side * open) + up * drop);
                    feather(p, plume, base + d * (u * reach), e, size, u > .7f ? 2 : 1);
                }
            }
            feather(p, key.child("apex"), axis(1), normalize(axis(1) - axis(.8f)), .09f, 2);
            prototype(std::move(p));
        }
    }

    // Round, wrinkled cones of shield-shaped scales.
    void cone() {
        Mesh m;
        m.default_material = husk;
        m.default_part = cones;
        constexpr int plates = 13, rows = 14, cols = 22;
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i < cols; ++i) {
                float polar = kPi * j / rows;
                Vec3 n = radial(kTwoPi * i / cols) * std::sin(polar) + up * std::cos(polar);
                float best = -1, next = -1;
                for (int k = 0; k < plates; ++k) {
                    float z = 1 - 2 * (k + .5f) / plates;
                    float c = dot(n, radial(k * golden) * std::sqrt(1 - z * z) + up * z);
                    if (c > best) next = std::exchange(best, c);
                    else next = std::max(next, c);
                }
                float seam = smoothstep(0, .10f, best - next);
                m.positions.push_back(n * (.0125f * (.86f + .14f * seam + .03f * gradient_noise(n * 8))));
                SurfaceAttrs a;
                a.ao = .25f + .75f * seam;
                a.color_jitter = gradient_noise(n * 5);
                m.attrs.push_back(a);
                if (!j) continue;
                uint32_t q = j * cols + i, w = j * cols + (i + 1) % cols;
                m.indices.insert(m.indices.end(), {q - cols, q, w, q - cols, w, w - cols});
            }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = "Bald cypress cone";
        p.meshes.push_back(std::move(m));
        cone_id = prototype(std::move(p));
    }

    // Festoons of wiry, curling stems, thickest where they catch the bough.
    void spanish_moss() {
        moss_id = out.prototypes.size();
        for (int v = 0; v < 4; ++v) {
            Prototype p;
            p.name = "Spanish moss festoon " + std::to_string(v);
            auto wires = strands("Tillandsia usneoides", tillandsia, moss);
            Seed key = seed.child("moss", v);
            for (int i = 0; i < 210; ++i) {
                Rng r(key.child("wire", i));
                Vec2 xy = r.disk();
                float u = r.uniform(), len = .10f + .85f * u * u * (1 - .55f * length(xy)), tint = r.range(-.8f, .7f), w = r.range(.0009f, .0016f);
                Vec3 a{.10f * xy.x, .035f * xy.y, r.range(-.05f, .02f)};
                std::vector<Vec3> line;
                std::vector<float> size;
                int steps = 5 + int(len * 13);
                for (int j = 0; j <= steps; ++j) {
                    float t = float(j) / steps;
                    Vec3 curl = r.unit_sphere() * .011f;
                    line.push_back(a * (1 - .55f * t) + curl - up * (len * t));
                    size.push_back(w * (1 - .5f * t));
                }
                wires.add_strand(line, size, tint);
            }
            p.curves.push_back(std::move(wires));
            prototype(std::move(p));
        }
    }

    void hang_moss(Seed key, Vec3 p, float width) {
        Rng r(key);
        if (!r.chance(.30f * env.age * (.45f + env.moisture))) return;
        InstanceState st;
        st.tint_scale = Vec3(r.range(.7f, 1.15f));
        float yaw = r.uniform() * kTwoPi, size = r.range(.68f, 1.66f);
        int pick = r.range_int(0, 3);
        out.instances[moss_id + pick].add(frame(p - up * (.6f * width), radial(yaw), up, size), st);
    }

    void spray(Seed key, Vec3 p, Vec3 axis, float size, float light) {
        Rng r(key);
        float level = saturate((p.z - crown) / (height - crown));
        float scorch = smoothstep(.2f, .95f, env.burn_severity - .7f * level);
        bool kept = r.chance(leafy * (1 - .85f * scorch));
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        float gain = lerpf(.60f, 1.08f, light) * r.range(.80f, 1.2f), warm = r.range(.88f, 1.14f) + .15f * turned;
        st.tint_scale = Vec3{gain * warm, gain, gain * .9f};
        st.scorch = scorch;
        st.snow = env.snow_load * light;
        st.moisture = .2f * std::max(0.f, env.moisture - .4f);
        Vec3 face = up + r.unit_sphere() * .8f;
        float scale = size * r.range(.84f, 1.2f);
        int pick = r.range_int(0, fans - 1);
        Mat4 xf = frame(p, axis, face, scale);
        if (kept) out.instances[pick].add(xf, st);
        else twigs.add_strand({p, xf.transform_point({.14f, .01f, 0}), xf.transform_point({.30f, -.01f, .02f})}, {.0032f, .0022f, .0010f});
        if (light < .6f || !r.chance(.06f * env.age)) return;
        for (int i = 0; i < 2; ++i) {
            Vec3 foot = xf.transform_point(Vec3{.24f + .05f * i, .02f, -.03f}), d = r.unit_sphere();
            out.instances[cone_id].add(frame(foot, d, axis, 1));
        }
    }

    void lateral(Seed key, int parent, Vec3 dir, float reach, float light) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float width = std::min(.55f * tree.nodes[parent].radius, .004f + .0095f * reach);
        int steps = std::clamp(int(reach * 4.6f + .5f), 1, 8), node = parent;
        std::vector<Vec3> line{p};
        std::vector<float> size{width};
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps;
            Vec3 wander = b.unit_sphere() * .20f;
            dir = normalize(dir + wander - up * .05f);
            p += dir * (reach / steps);
            float w = std::max(.0018f, width * (1 - .84f * t));
            node = tree.add_node({p, w, node, limb_bark, limbs, 2, 1 - .8f * t});
            line.push_back(p);
            size.push_back(w);
            float bright = light * (.72f + .28f * t);
            Vec3 side = normalize(cross(up, dir) + dir * .01f);
            for (float hand : {-1.f, 1.f}) {
                float along = b.range(.4f, 1.1f), rise = b.range(-.35f, .45f);
                if (b.chance(.14f / density)) continue;
                spray(joint.child("side", hand > 0), p, dir * along + side * hand + up * rise, 1.02f - .2f * t, bright);
            }
            if (b.chance(.3f)) {
                float turn = b.range(-.6f, .6f);
                spray(joint.child("crest"), p, dir + side * turn + up * .7f, .85f, bright);
            }
            if (j == steps) spray(joint.child("tip"), p - dir * .06f, dir, 1.05f, bright);
        }
        twigs.add_strand(line, size);
    }

    void bough(Seed key, int base, float angle, float reach, float rise) {
        Rng r(key);
        float z = tree.nodes[base].pos.z, level = saturate((z - crown) / (height - crown));
        float width = std::min(.56f * tree.nodes[base].radius, .012f + .0175f * reach);
        float windward = .5f + .5f * std::cos(angle - phase);
        if (r.chance(.035f + env.wind_damage * (.15f + .5f * windward))) {
            snag(key.child("break"), z, angle, reach * .4f, width);
            return;
        }
        Vec3 axis = radial(angle), across = cross(up, axis);
        float droop = r.range(.17f, .66f) + .4f * env.snow_load, veer = r.range(-.5f, .5f);
        int steps = std::clamp(int(reach * 3.2f), 3, 20), node = base;
        Vec3 p = tree.nodes[base].pos;
        for (int j = 1; j <= steps; ++j) {
            Seed joint = key.child("joint", j);
            Rng b(joint);
            float t = float(j) / steps, yaw = veer * t + b.range(-.24f, .24f);
            float slope = rise - droop * t + .44f * smoothstep(.68f, 1, t) + b.range(-.21f, .21f);
            Vec3 d = normalize(axis + across * yaw + up * slope);
            p += d * (reach / steps);
            float w = std::max(.0034f, width * std::pow(1 - .94f * t, .78f));
            node = tree.add_node({p, w, node, limb_bark, limbs, 1, 1 - .85f * t});
            float light = smoothstep(.1f, .75f, t) * (.74f + .26f * level);
            hang_moss(joint.child("moss"), p, w);
            if (j == steps) {
                spray(joint, p - d * .08f, d, 1.1f, 1);
                spray(joint.child("a"), p - d * .1f, d + across * .7f, 1, 1);
                spray(joint.child("b"), p - d * .1f, d - across * .7f, 1, 1);
                continue;
            }
            float bare = reach > 1.6f ? .22f : 0;
            if (t < bare) continue;
            float envelope = std::min(1.f, 1.5f * (1 - t) + .25f) * smoothstep(bare - .25f, bare + .2f, t);
            for (int k = 0; k < 3; ++k) {
                Seed branch = joint.child("side", k);
                Rng s(branch);
                if (s.chance(k == 2 ? .45f : .12f)) continue;
                float along = s.range(.35f, 1.1f), lift = s.range(-.25f, .40f), turn = s.range(-.5f, .5f);
                float len = std::min(1.7f, reach * s.range(.28f, .48f)) * envelope;
                Vec3 v = k == 2 ? normalize(axis * along + across * turn + up * .8f)
                                : normalize(across * (k ? 1.f : -1.f) + axis * along + up * (.4f * slope + lift));
                if (k == 2) len *= .6f;
                if (len < .26f) spray(branch, p, v, .75f + len, light);
                else lateral(branch, node, v, len, light);
            }
        }
    }

    // Unequal forks ascend through gaps between older, spreading limbs.
    void canopy() {
        float z = crown, power = 1;
        Rng shape_rng(seed.child("crown gaps"));
        float sparse = shape_rng.range(0, kTwoPi);
        float break_height = shape_rng.range(.68f, .88f);
        bool broken = shape_rng.chance(.10f + .48f * env.wind_damage);
        for (int i = 0; z < top - .3f; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = (z - crown) / (height - crown);
            float a = phase + i * golden + r.range(-.6f, .6f);
            power = lerpf(power, r.range(.42f, 1.42f), .62f);
            float cone_shape = std::pow(1 - t, .72f), flat_shape = std::pow(1 - std::pow(t, 3.f), .6f);
            float shape = lerpf(cone_shape, flat_shape, .62f * env.age) * (.70f + .30f * smoothstep(0, .25f, t));
            float reach = 1.05f * spread * shape * power * r.range(.82f, 1.15f);
            float rise = lerpf(.12f, 1.25f, t) + r.range(-.34f, .37f);
            reach *= 1 - .45f * smoothstep(.4f, 1, std::cos(a - sparse + 2 * t));
            if (broken && t > break_height) reach *= .52f;
            int base = std::min(leader - 1, at_height(z));
            bough(key, base, a, std::max(.5f, std::min(reach, .8f * z)), rise);
            if (i % 9 == 4 && reach > 1.2f) {
                float turn = r.range(-.65f, .65f);
                float length = std::min(reach * 1.26f, height - z);
                bough(key.child("fork"), base, a + turn, length, 1.4f + t);
            }
            z += r.range(.16f, .41f) * (1 - .3f * t) / density;
        }
        Vec3 tip = tree.nodes[leader].pos;
        for (int j = 0; j < (broken ? 0 : 9); ++j) {
            Vec3 d = up * .9f + radial(j * golden) * (.12f * j);
            spray(seed.child("leader", j), tip - up * (.09f * j), d, 1, 1);
        }
        int stubs = int(crown * 1.1f);
        for (int j = 0; j < stubs; ++j) {
            Seed key = seed.child("snag", j);
            Rng r(key);
            float t = (j + r.uniform()) / stubs, reach = r.range(.10f, 1.5f) * t * t, w = r.range(.012f, .034f);
            snag(key, crown * (.42f + .6f * t), phase + j * golden, .08f + reach, w);
        }
    }

    // A meandering backwater. Overlapping troughs make the bank irregular,
    // and the water sheet runs on under it to meet the shore exactly.
    void slough() {
        float reach = 1.5f + 4.6f * radius;
        out.cutouts.clear();
        for (int i = 0; i < 13; ++i) {
            Rng r(seed.child("trough", i));
            float t = i - 6, a = phase + 1.1f + .40f * std::sin(.9f * t);
            float wander = r.range(-1.1f, 1.1f) + .055f * t * t, half = r.range(.7f, 1.9f), yaw = r.uniform() * kPi;
            Vec3 along = radial(phase + 1.1f), side = radial(a + kHalfPi);
            CutoutVolume c;
            c.kind = CutoutVolume::Kind::ChannelTrough;
            c.center = along * (t * .47f * reach) + side * (.35f * reach + wander);
            c.axis_x = radial(yaw);
            c.axis_y = cross(up, c.axis_x);
            c.half_extents = {half, r.range(.6f, 1.5f), 1};
            c.target_z = waterline - r.range(.16f, .34f) * (.6f + .8f * env.moisture);
            c.blend_width = r.range(1.6f, 2.5f);
            out.cutouts.push_back(c);
        }
        AABB box;
        for (const auto& c : out.cutouts) {
            float pad = c.blend_width + std::hypot(c.half_extents.x, c.half_extents.y);
            box.expand(c.center - Vec3{pad, pad, 0});
            box.expand(c.center + Vec3{pad, pad, 0});
        }
        Mesh m;
        m.name = "Tannin-stained backwater";
        m.default_material = water;
        m.default_part = pool;
        constexpr float cell = .16f;
        int nx = int(box.extent().x / cell) + 1, ny = int(box.extent().y / cell) + 1;
        std::vector<int> index((nx + 1) * (ny + 1), -1);
        std::vector<bool> wet((nx + 1) * (ny + 1));
        auto place = [&](int i, int j) { return Vec3{box.min.x + i * cell, box.min.y + j * cell, waterline}; };
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i)
                wet[j * (nx + 1) + i] = ground(place(i, j)).z < waterline;
        auto vertex = [&](int i, int j) {
            int& id = index[j * (nx + 1) + i];
            if (id < 0) {
                id = int(m.positions.size());
                m.positions.push_back(place(i, j));
                m.normals.push_back(up);
                m.attrs.push_back({});
            }
            return uint32_t(id);
        };
        // Keep every cell with a wet corner, so the edge is always buried.
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                int k = j * (nx + 1) + i;
                if (!wet[k] && !wet[k + 1] && !wet[k + nx + 1] && !wet[k + nx + 2]) continue;
                uint32_t a = vertex(i, j), b = vertex(i + 1, j), c = vertex(i + 1, j + 1), d = vertex(i, j + 1);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        if (!m.empty()) store(std::move(m));
    }

    // Knees are hollow-shouldered cones with a smooth, swollen crown. Bark
    // hangs in vertical strips and the living tip stays reddish and bare.
    void pneumatophores() {
        uint32_t first = out.prototypes.size();
        for (int v = 0; v < 7; ++v) {
            Seed key = seed.child("knee", v);
            Rng r(key);
            Mesh m;
            m.default_material = bark;
            m.default_part = knees;
            m.albedo_blend = .94f;
            constexpr int rows = 46, cols = 72;
            float twist = r.range(-.8f, .8f), lobes = float(r.range_int(3, 5)), bend = r.range(.05f, .24f), turn = r.uniform() * kTwoPi;
            float blunt = r.range(.30f, .46f);
            Vec3 shift = r.unit_sphere() * 9;
            // Unit height above the mud, with a foot sunk below it.
            for (int j = 0; j <= rows; ++j)
                for (int i = 0; i < cols; ++i) {
                    float t = 1 - std::pow(1 - float(j) / rows, 1.5f), z = -.55f + 1.55f * t, h = std::max(0.f, z), a = kTwoPi * i / cols;
                    Vec3 d = radial(a), q = d + up * (2 * z) + shift;
                    float s0 = saturate((z - .78f) / .22f), cap_top = std::sqrt(std::max(0.f, 1 - s0 * s0));
                    float body = (blunt + (1 - blunt) * std::exp(-2.7f * h)) * (.92f + .16f * std::exp(-std::pow((z - .84f) / .12f, 2.f))) * cap_top;
                    float fold = std::cos(lobes * a + twist * z * 2 + 1.1f * gradient_noise(q * .8f));
                    float grain = fbm(Vec3{d.x * 9, d.y * 9, z * 2.6f} + shift, 3), strip = gradient_noise(Vec3{d.x * 24, d.y * 24, z * 2} + shift);
                    float live = smoothstep(.70f, .95f, z + .1f * grain);
                    float w = body * (1 + (.20f * fold + .10f * gradient_noise(q)) * (1 - .7f * live) + (.10f * grain + .05f * strip) * (1 - live));
                    m.positions.push_back(d * w + radial(turn) * (bend * h * h) + up * z);
                    float shade = saturate(.55f + .22f * fold + .7f * grain + .35f * strip);
                    Vec3 rgb = lerp({.036f, .023f, .016f}, lerp({.150f, .098f, .070f}, {.196f, .164f, .130f}, saturate(.5f + strip)), shade);
                    rgb = lerp(rgb, {.200f, .098f, .058f}, .75f * live);
                    float soaked = 1 - smoothstep(.02f, .34f, z + .08f * grain);
                    rgb = lerp(rgb, rgb * .42f + Vec3{.004f, .005f, .001f}, soaked);
                    float green = smoothstep(.10f, .45f, gradient_noise(q * 1.7f) + .5f * env.moisture - .7f * std::abs(z - .35f));
                    rgb = lerp(rgb, {.046f, .072f, .016f}, .65f * green * (1 - live));
                    m.vertex_albedo.emplace_back(rgb, lerpf(.12f + .2f * shade, .07f, soaked));
                    SurfaceAttrs s;
                    s.ao = .4f + .6f * shade;
                    s.height_above_ground = h;
                    s.moisture = .6f * soaked;
                    m.attrs.push_back(s);
                    if (!j) continue;
                    uint32_t c = j * cols + i, e = j * cols + (i + 1) % cols;
                    m.indices.insert(m.indices.end(), {c - cols, e - cols, e, c - cols, e, c});
                }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Cypress knee " + std::to_string(v);
            p.meshes.push_back(std::move(m));
            prototype(std::move(p));
        }
        std::vector<Knee> stand;
        int wanted = int(17 + 32 * env.age);
        for (int i = 0; i < 12 * wanted && int(stand.size()) < wanted; ++i) {
            Rng r(seed.child("site", i));
            // Knees rise in files along the buried lateral roots.
            int root = r.range_int(0, flutes - 1);
            float a = phase + (root + .5f) * kTwoPi / flutes + r.range(-.20f, .20f), u = r.uniform();
            float d = 2.45f * radius + r.range(.10f, .72f) + 5.f * radius * u, s = r.uniform();
            Knee k{{std::cos(a) * d, std::sin(a) * d}, (.13f + .65f * s * s) * (1.15f - .5f * u), 0};
            k.girth = k.height * r.range(.24f, .36f) + .035f;
            bool clear = true;
            for (const auto& other : stand)
                clear &= length(other.at - k.at) > .75f * (other.girth + k.girth);
            if (!clear) continue;
            stand.push_back(k);
            Vec3 p = ground({k.at.x, k.at.y, 0});
            // Knees track the flood level: those in the pool grow taller.
            float tall = k.height - .7f * p.z, yaw = r.uniform() * kTwoPi;
            Vec3 x = radial(yaw) * k.girth, y = cross(up, x);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            st.scorch = .8f * env.burn_severity;
            int pick = r.range_int(0, 6);
            out.instances[first + pick].add(Mat4::from_basis(x, y, up * tall, p), st);
        }
    }

    void lateral_roots() {
        for (int i = 0; i < flutes; ++i) {
            Rng r(seed.child("root", i));
            float a = phase + (i + .5f) * kTwoPi / flutes + r.range(-.1f, .1f), bend = r.range(-.4f, .4f);
            float reach = radius * r.range(4.5f, 7.5f);
            Vec3 d = radial(a), side = cross(up, d);
            int node = at_height(.4f * radius);
            for (int j = 1; j <= 11; ++j) {
                float t = j / 11.f, w = radius * (.46f - .38f * t), wave = r.range(-.02f, .03f);
                Vec3 p = ground((d + side * (bend * t * t)) * (reach * t));
                float hump = .30f * radius * std::exp(-3.5f * t) - w * (.55f + .6f * t) + wave;
                node = tree.add_node({p + up * hump, w, node, bark, roots, 1, 1});
            }
        }
    }

    // Shed branchlets float in rafts on the still water.
    void rafts() {
        auto floating = strands("Floating branchlets", straw, litter);
        int count = int(2600 * (.35f + turned));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("raft", i));
            float a = r.uniform() * kTwoPi, d = 1.6f * radius + 7.5f * radius * std::pow(r.uniform(), .7f);
            Vec3 p = radial(a) * d;
            if (ground(p).z > waterline - .015f || gradient_noise(p * .9f + Vec3(phase)) < .02f) continue;
            p.z = waterline + .003f;
            float yaw = r.uniform() * kTwoPi, len = r.range(.04f, .09f), w = r.range(.003f, .0075f), tint = r.range(-1, .6f);
            Vec3 v = radial(yaw), side = cross(up, v) * r.range(-.15f, .15f);
            floating.add_strand({p, p + (v * .5f + side) * len, p + v * len}, {w * .5f, w, w * .2f}, tint);
        }
        out.curves.push_back(std::move(floating));
    }

    // Sedge crowds the wet margin, where the bank dips to the water.
    void fringe(uint32_t sedge) {
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("fringe", i));
            const auto& c = out.cutouts[r.range_int(0, int(out.cutouts.size()) - 1)];
            Vec2 xy = r.disk() * (c.blend_width + std::max(c.half_extents.x, c.half_extents.y));
            Vec3 p = ground(Vec3{c.center.x + xy.x, c.center.y + xy.y, 0});
            float patch = gradient_noise(Vec3{p.x, p.y, phase} * .5f);
            if (p.z > -.012f || p.z < waterline - .055f || length(Vec2{p.x, p.y}) < 2.6f * radius || r.chance(.62f - 2.2f * patch)) continue;
            InstanceState st;
            float shade = r.range(.6f, 1.05f), yaw = r.uniform() * kTwoPi, size = r.range(.45f, 1.15f);
            st.tint_scale = Vec3{shade * 1.05f, shade, shade * .85f};
            int pick = r.range_int(0, 2);
            out.instances[sedge + pick].add(frame(p, radial(yaw), up, size), st);
        }
    }

    void floor() {
        TerrainHint& h = out.terrain_hint;
        h.preferred_target_z = .34f * height;
        h.preferred_camera_dist = 1.5f * height;
        h.patch_radius = 34;
        // Swamps are level, and the water sheet needs a level bank.
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = h.accent_material = mat_id(B::DampSoil);
        h.accent_radius = 5;
        h.scatter_grass = false;
        slough();
        lateral_roots();
        pneumatophores();
        drifts(straw, .034f, .0022f, int(3000 * (1 + .7f * turned)), 1.35f * spread);
        rafts();
        stones(mud, 60, 2.6f * radius, 1.4f * spread, .34f);
        fallen_sticks(170, 1.2f * spread);
        uint32_t sedge = tufts("Swamp sedge", mat_id(B::LiveGrass), mat_id(B::DryGrass), .55f, .0024f, .14f + .5f * turned);
        plant(sedge, "sedge clump", 620, 3.2f * radius, 2.1f * spread);
        fringe(sedge);
    }

    void grow() {
        sprays();
        cone();
        spanish_moss();
        trunk();
        canopy();
        floor();
        float split = std::min(top, .5f * crown + 2);
        shell("Fluted buttress", -1.6f, split, 520, .021f);
        shell("Upper bole", split - .05f, top, 120, .045f);
        limb_mesh(16, .09f, 1.5f);
        out.curves.push_back(std::move(twigs));
        finish();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "bald_cypress";
    out.category = "vegetation.tree";
    BaldCypress(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("bald_cypress", "vegetation.tree",
                    "Bald cypress (Taxodium distichum) with fluted buttress, knees and a blackwater slough", generate)
