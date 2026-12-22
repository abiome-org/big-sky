#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;
constexpr int spray_types = 12;
constexpr int root_count = 6;
constexpr float rib_density = 78; // Bark ridges per metre of stem radius
constexpr float mesh_limit = .019f; // Thinner wood is drawn as native curves

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Vec3 flat(Vec3 v) { return normalize(Vec3{v.x, v.y, 0}); }

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mat4 orient(Vec3 p, Vec3 axis, Vec3 across, float scale) {
    Vec3 z = normalize(axis);
    Vec3 y = normalize(cross(z, across));
    return Mat4::from_basis(cross(y, z) * scale, y * scale, z * scale, p);
}

Vec3 turbulence(Vec3 p) {
    return {gradient_noise(p), gradient_noise(p + Vec3{19.1f, 7.3f, 3.7f}), gradient_noise(p + Vec3{5.9f, 31.7f, 13.3f})};
}

uint32_t vertex(Mesh& m, Vec3 p, Vec2 uv, float jitter, float height = 1) {
    SurfaceAttrs a;
    a.color_jitter = clampf(jitter, -1, 1);
    a.height_above_ground = height;
    a.sky_exposure = .8f;
    a.ao = .86f + .14f * uv.y;
    m.positions.push_back(p);
    m.uvs.push_back(uv);
    m.attrs.push_back(a);
    return uint32_t(m.positions.size() - 1);
}

// Broad saddle-shaped blade: two basal lobes, two shoulder lobes and a wide
// shallow notch where other leaves would carry their tip.
void tulip_leaf(Mesh& m, Seed key, Vec3 base, Vec3 axis, Vec3 facing, float size, MaterialId mat, bool shed) {
    Rng r(key);
    axis = normalize(axis);
    Vec3 side = normalize(cross(facing, axis));
    Vec3 n = cross(axis, side);
    float tint = r.range(-.75f, .75f);
    float cup = shed ? r.range(-.7f, .7f) : r.range(-.38f, .05f);
    float fold = shed ? r.range(.1f, .5f) : r.range(.06f, .26f);
    float twist = r.range(-.2f, .2f);
    float wide = r.range(.92f, 1.08f);
    auto place = [&](float x, float y, float lift) {
        x *= wide;
        Vec3 p = axis * y + side * x + n * (lift + fold * std::abs(x) + cup * (x * x + .6f * y * y) + twist * x * y);
        return vertex(m, base + p * size, {.5f + .5f * x, saturate(.3f + .7f * y)}, tint + r.range(-.15f, .15f),
                      shed ? .01f : 1.f);
    };
    constexpr std::array<Vec2, 9> half{{{.22f, -.05f}, {.47f, .06f}, {.62f, .24f}, {.45f, .40f}, {.37f, .52f},
                                        {.47f, .70f}, {.53f, .95f}, {.30f, .90f}, {.13f, .855f}}};
    std::array<uint32_t, 5> rib;
    constexpr std::array<float, 5> station{0, .24f, .47f, .68f, .82f};
    for (int i = 0; i < 5; ++i) rib[i] = place(0, station[i], 0);
    constexpr std::array<int, 9> inner{0, 1, 1, 2, 2, 3, 3, 4, 4};
    for (float sign : {-1.f, 1.f}) {
        auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
            if (sign < 0) std::swap(b, c);
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(mat);
        };
        uint32_t last = rib[0];
        int at = 0;
        for (size_t i = 0; i < half.size(); ++i) {
            float jx = r.range(.95f, 1.05f), jy = r.range(-.012f, .012f);
            uint32_t edge = place(half[i].x * jx * sign, half[i].y + jy, (i == 2 || i == 6) ? -.03f : .012f);
            if (last != rib[0] || i) face(rib[at], edge, last);
            if (inner[i] != at) {
                face(rib[at], rib[inner[i]], edge);
                at = inner[i];
            }
            last = edge;
        }
    }
}

struct Wood {
    Vec3 p;
    int parent;
    uint8_t order;
    float r = 0;
    int tips = 0;
    int next = -1;
};

struct Tuliptree {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Columnar bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId twig = out.register_part("Twigs", "tree.twig");
    PartId foliage = out.register_part("Tulip leaves", "tree.foliage");
    PartId fruit = out.register_part("Samara cones", "tree.fruit");
    PartId litter = out.register_part("Leaf and samara litter", "ground.litter");
    PartId grass = out.register_part("Shade grass", "ground.grass");
    MaterialId bark, periderm, vein, samara, petal, mould, turf;
    std::array<MaterialId, 5> leaf;
    float height, radius, reach, base_z, phase, autumn, spring, retention;
    Vec3 lean, offset;
    std::vector<Wood> wood;

    Tuliptree(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        float h = r.range(29.5f, 33.f) * (.72f + .43f * env.age);
        height = clampf(params.get_float("height", h), 7, 56);
        float dbh = r.range(.0295f, .0335f) * height * (.72f + .43f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .12f, 2.4f);
        reach = .5f * params.get_float("spread", height * r.range(.40f, .45f));
        base_z = height * r.range(.37f, .41f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * height * (r.range(.002f, .009f) + .05f * env.wind_damage);
        offset = r.unit_sphere() * 17;
        spring = 1 - smoothstep(.27f, .43f, env.season);
        autumn = smoothstep(.62f, .76f, env.season);
        retention = smoothstep(.15f, .28f, env.season) * (1 - smoothstep(.84f, .95f, env.season));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Tuliptree diamond bark";
        m.reflectance = spectrum({.128f, .112f, .092f}, .215f);
        m.roughness = .93f;
        m.ior = 1.38f;
        m.bump_strength = .62f;
        m.bump_scale = 130;
        m.weathering_tint = {.036f, .034f, .022f};
        m.density_kg_m3 = 400;
        m.combustibility = .43f;
        bark = lib.register_material(m);
        m.name = "Tuliptree twig periderm";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.082f, .056f, .034f}, .24f);
        m.bump_strength = .2f;
        periderm = lib.register_material(m);

        auto f = lib.get(mat_id(B::PonderosaNeedleLive));
        f.roughness = .72f;
        f.roughness_variation = .10f;
        f.coat_weight = .04f;
        f.coat_roughness = .58f;
        f.ior = 1.33f;
        f.bump_strength = .06f;
        f.bump_scale = 190;
        f.weathering_tint = {.055f, .052f, .016f};
        f.combustibility = .51f;
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 transmit, float nir, float through) {
            f.name = name;
            f.reflectance = spectrum(reflect, nir);
            f.transmittance = spectrum(transmit, through);
            return lib.register_material(f);
        };
        // Tuliptrees turn a single clear yellow, browning from the margins.
        struct Hue {
            const char* name;
            Vec3 green, young, fall;
            float nir;
        };
        const std::array<Hue, 5> hues{{{"Tuliptree sun leaf", {.046f, .108f, .014f}, {.098f, .180f, .028f}, {.460f, .310f, .024f}, .50f},
                                       {"Tuliptree shade leaf", {.037f, .092f, .014f}, {.082f, .160f, .026f}, {.350f, .262f, .026f}, .51f},
                                       {"Tuliptree pale leaf", {.069f, .138f, .019f}, {.120f, .205f, .030f}, {.540f, .385f, .036f}, .49f},
                                       {"Tuliptree worn leaf", {.060f, .112f, .014f}, {.105f, .172f, .024f}, {.330f, .180f, .026f}, .48f},
                                       {"Tuliptree inner leaf", {.040f, .101f, .016f}, {.088f, .168f, .028f}, {.190f, .205f, .024f}, .52f}}};
        for (size_t i = 0; i < hues.size(); ++i) {
            const Hue& h = hues[i];
            Vec3 c = lerp(lerp(h.green, h.young, spring), h.fall, autumn);
            Vec3 through = c * lerp({.66f, .92f, .50f}, {1.05f, .92f, .52f}, autumn);
            leaf[i] = pigment(h.name, c, through, lerpf(h.nir, .46f, autumn), lerpf(.41f, .38f, autumn));
        }
        vein = pigment("Tuliptree petiole", lerp({.135f, .185f, .052f}, {.42f, .30f, .070f}, autumn),
                       {.05f, .06f, .015f}, .45f, .25f);
        f.roughness = .88f;
        f.coat_weight = .02f;
        mould = pigment("Tuliptree leaf litter", {.140f, .082f, .030f}, {.036f, .020f, .008f}, .27f, .10f);

        auto seed_wing = lib.get(mat_id(B::PonderosaNeedleDry));
        seed_wing.name = "Tuliptree samara";
        seed_wing.reflectance = spectrum(lerp({.105f, .130f, .040f}, {.265f, .190f, .098f}, autumn), .43f);
        samara = lib.register_material(seed_wing);
        seed_wing.name = "Tulip petal";
        seed_wing.reflectance = spectrum({.36f, .43f, .115f}, .60f);
        seed_wing.transmittance = spectrum({.22f, .26f, .05f}, .33f);
        petal = lib.register_material(seed_wing);

        auto blade = lib.get(mat_id(B::LiveGrass));
        blade.name = "Park grass";
        blade.reflectance = spectrum({.050f, .088f, .020f}, .47f);
        blade.transmittance = spectrum({.034f, .062f, .012f}, .34f);
        blade.coat_weight = .06f;
        blade.roughness = .62f;
        turf = lib.register_material(blade);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // --- Crown architecture -------------------------------------------------

    // Outer radius of the living crown at a height, before the lobes.
    float profile(float t) const {
        if (t <= 0 || t >= 1) return 0;
        float shoulder = smoothstep(-.13f, .24f, t);
        return reach * shoulder * std::pow(1 - std::pow(t, 3.4f), .72f);
    }

    Vec3 axis_at(float z) const {
        float t = z / height;
        return up * z + lean * (t * t) + Vec3{gradient_noise(up * (z * .23f) + offset), gradient_noise(up * (z * .23f) - offset), 0}
               * (.24f * smoothstep(.1f, .6f, t));
    }

    int node(Vec3 p, int parent, uint8_t order) {
        wood.push_back({p, parent, order});
        return int(wood.size()) - 1;
    }

    // An arrow-straight bole runs almost to the summit. Shaded limbs have
    // been shed below, and the survivors climb steeply before levelling.
    void frame() {
        constexpr float step = .24f;
        int tip = -1;
        std::vector<int> bole;
        for (float z = -.45f; z < height * .87f; z += step) {
            tip = node(axis_at(z), tip, 0);
            bole.push_back(tip);
        }
        int i = 0;
        for (float z = base_z; z < height * .85f; ++i) {
            Seed key = seed.child("lateral", i);
            Rng r(key);
            float t = (z - base_z) / (height - base_z);
            Vec3 dir = radial(phase + i * golden_angle + r.range(-.35f, .35f));
            float length_out = profile(std::min(.97f, t + .12f)) * r.range(.42f, .74f);
            if (t < .06f) length_out = profile(.18f) * r.range(.60f, .74f);
            float rise = lerpf(.75f, 1.9f, t) * r.range(.7f, 1.3f);
            float turn = r.range(-.35f, .35f);
            int from = bole[std::clamp(int((z + .45f) / step), 0, int(bole.size()) - 1)];
            Vec3 p = wood[from].p, across = cross(up, dir);
            int prev = from;
            int count = std::max(2, int(length_out / .27f));
            for (int j = 1; j <= count; ++j) {
                float s = float(j) / count;
                Vec3 heading = normalize(dir + across * (turn * s) + up * (rise * (1.25f - .75f * s)));
                p += heading * .29f;
                prev = node(p, prev, 1);
            }
            z += height * r.range(.016f, .030f) * (1 - .35f * t);
        }
    }

    std::vector<Vec3> light_sites() const {
        Rng r(seed.child("light"));
        std::vector<Vec3> sites;
        int wanted = int(4500 * std::pow(height / 31, 2.f) * reach / (.21f * height));
        for (int guard = 0; int(sites.size()) < wanted && guard < wanted * 40; ++guard) {
            float t = r.range(-.02f, 1);
            float angle = r.uniform() * kTwoPi;
            float depth = std::pow(r.uniform(), t > .72f ? .52f : .36f);
            float keep = r.uniform();
            float z = lerpf(base_z, height, t);
            Vec3 dir = radial(angle);
            float lobe = 1 + .55f * gradient_noise(dir * 1.7f + up * (z * .27f) + offset)
                           + .34f * gradient_noise(dir * 3.6f + up * (z * .58f) - offset);
            float edge = profile(std::max(.004f, t)) * lobe;
            // Large radii get proportionally more sites per unit of height.
            if (keep > edge / (1.25f * reach)) continue;
            Vec3 p = axis_at(z) + dir * (edge * depth);
            // Voids between the boughs admit sky and deep shadow.
            if (gradient_noise(p * Vec3{.40f, .40f, .58f} + offset) + .45f * gradient_noise(p * 1.05f - offset) < -.06f) continue;
            sites.push_back(p);
        }
        return sites;
    }

    // Space colonisation: each unclaimed patch of light pulls the closest
    // shoot. Distances are longer looking down, so growth favours ascent.
    void colonise(float step, float kill, float inertia, Vec3 tropism, size_t first) {
        struct Site {
            Vec3 p;
            int owner = -1;
            float cost = 1e9f;
        };
        std::vector<Site> sites;
        for (Vec3 p : light_sites()) sites.push_back({p});
        size_t fresh = first;
        std::vector<Vec3> pull;
        std::vector<int> children;
        for (int round = 0; round < 90 && !sites.empty(); ++round) {
            for (auto& s : sites)
                for (size_t i = fresh; i < wood.size(); ++i) {
                    Vec3 d = s.p - wood[i].p;
                    float dist = length(d);
                    if (dist < kill) { s.owner = -2; break; }
                    float cost = dist + .55f * std::max(0.f, -d.z) + (wood[i].order ? 0.f : .8f);
                    if (cost < s.cost) { s.cost = cost; s.owner = int(i); }
                }
            std::erase_if(sites, [](const Site& s) { return s.owner == -2; });
            fresh = wood.size();
            pull.assign(fresh, {});
            children.resize(fresh, 0);
            for (auto& s : sites) pull[s.owner] += normalize(s.p - wood[s.owner].p);
            for (size_t i = first; i < fresh; ++i) {
                if (length_sq(pull[i]) < 1e-8f || children[i] >= 3) continue;
                Vec3 along = wood[i].parent >= 0 ? normalize(wood[i].p - wood[wood[i].parent].p) : up;
                Vec3 dir = normalize(normalize(pull[i]) + along * inertia + tropism);
                Vec3 p = wood[i].p + dir * step;
                bool crowded = false;
                for (size_t j = i + 1; j < wood.size() && !crowded; ++j)
                    crowded = wood[j].parent == int(i) && length_sq(wood[j].p - p) < .22f * step * step;
                ++children[i];
                if (!crowded) node(p, int(i), 2);
            }
            if (wood.size() == fresh) break;
        }
    }

    // Conserve conducting area through every fork, choosing the exponent
    // that joins the twig radius to the requested diameter at breast height.
    void thicken(float twig_radius) {
        for (auto& w : wood) { w.tips = 0; w.next = -1; }
        for (size_t i = wood.size(); i-- > 0;) {
            if (!wood[i].tips) wood[i].tips = 1;
            if (wood[i].parent >= 0) wood[wood[i].parent].tips += wood[i].tips;
        }
        float exponent = std::log(float(wood[0].tips)) / std::log(radius / twig_radius);
        for (auto& w : wood) w.r = twig_radius * std::pow(float(w.tips), 1 / exponent);
        for (size_t i = 1; i < wood.size(); ++i) {
            auto& w = wood[i];
            int& next = wood[w.parent].next;
            if (next < 0 || w.order < wood[next].order ||
                (w.order == wood[next].order && w.tips > wood[next].tips)) next = int(i);
        }
        for (auto& w : wood)
            if (w.order == 0) w.r *= lerpf(1.10f, .88f, smoothstep(0, .30f * height, w.p.z));
    }

    void relax() {
        std::vector<Vec3> q(wood.size());
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < wood.size(); ++i) {
                const auto& w = wood[i];
                q[i] = w.p;
                if (w.order && w.next >= 0) q[i] = w.p * .5f + (wood[w.parent].p + wood[w.next].p) * .25f;
            }
            for (size_t i = 0; i < wood.size(); ++i) wood[i].p = q[i];
        }
        for (auto& w : wood)
            if (w.order) w.p += turbulence(w.p * 1.35f + offset) * .085f - up * (.09f * env.snow_load);
    }

    // --- Bark ---------------------------------------------------------------

    // Two counter-wound families of furrows cross at a shallow angle, leaving
    // flat-topped ridges that part and rejoin around tall narrow diamonds.
    void furrow(Mesh& m, const TubeGraph& path, PartId part, float widest, Vec3 shift) {
        std::vector<float> along{0};
        for (size_t i = 1; i < path.nodes.size(); ++i)
            along.push_back(along.back() + length(path.nodes[i].pos - path.nodes[i - 1].pos));
        size_t k = 0;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec2 uv = m.uvs[i];
            if (uv.y < along[k]) k = 0;
            while (k + 2 < along.size() && along[k + 1] < uv.y) ++k;
            float f = saturate((uv.y - along[k]) / std::max(1e-5f, along[k + 1] - along[k]));
            float r = lerpf(path.nodes[k].radius, path.nodes[k + 1].radius, f);
            Vec3 dir = radial(uv.x >= 1 ? 0 : kTwoPi * uv.x);
            float mature = smoothstep(.035f, .19f, r);
            if (part == trunk) {
                float flare = 1 - smoothstep(-.2f, 1.35f, p.z);
                Vec3 h = flat(m.normals[i]);
                float lobe = 0;
                for (int j = 0; j < root_count; ++j)
                    lobe += std::pow(saturate(dot(h, radial(root_angle(j)))), 16.f);
                p += h * (r * flare * flare * (.10f + .34f * lobe));
            }
            float wander = .95f * gradient_noise(dir * (r * 5.5f) + up * (uv.y * .9f) + shift)
                         + .30f * gradient_noise(dir * (r * 14) + up * (uv.y * 2.6f) - shift);
            // An integer number of strands closes the lattice around the stem.
            float ribs = std::max(5.f, std::round(rib_density * widest));
            float turn = kTwoPi * uv.x * ribs * .5f;
            float climb = uv.y * 5.6f;
            float left = std::abs(std::sin(turn + climb + 2.4f * wander));
            float right = std::abs(std::sin(turn - climb + 2.4f * wander + 1.1f));
            float crest = smoothstep(.10f, .52f, left) * smoothstep(.10f, .52f, right);
            crest = std::max(crest, .55f * smoothstep(.34f, .8f, .5f + gradient_noise(dir * (r * 9) + up * (uv.y * 2.1f) + shift)) * smoothstep(.02f, .4f, left));
            float grain = gradient_noise(dir * (r * 95) + up * (uv.y * 17) + shift);
            float relief = crest - .62f + .15f * grain;
            p += m.normals[i] * (std::min(.017f, r * .06f) * (.25f + .75f * mature) * relief);

            float damp = 1 - smoothstep(.1f, 1.7f, p.z);
            float lichen = smoothstep(.12f, .42f, fbm(p * 3.1f + shift, 3) + .10f * crest) * (.30f + .4f * damp);
            Vec3 ridge = lerp({.118f, .102f, .083f}, {.176f, .160f, .138f}, saturate(.5f + 1.4f * gradient_noise(p * 1.9f)));
            Vec3 young = {.142f, .126f, .102f};
            // Ashy cork lines the furrow walls. Only the deepest seams stay dark.
            Vec3 floor = lerp({.040f, .032f, .025f}, {.118f, .112f, .102f}, smoothstep(.02f, .30f, crest));
            Vec3 color = lerp(floor, ridge, smoothstep(.25f, .85f, crest + .13f * grain));
            color = lerp(young * (.75f + .35f * crest), color, mature);
            color = lerp(color, {.092f, .112f, .062f}, lichen * (.25f + .5f * env.moisture));
            m.vertex_albedo.emplace_back(color, lerpf(.13f, .285f, crest));
            SurfaceAttrs& s = m.attrs[i];
            s.ao = lerpf(1, .32f + .68f * crest, mature);
            s.curvature = mature * (crest - .6f);
            s.color_jitter = clampf(1.5f * grain, -1, 1);
            s.height_above_ground = p.z;
            s.sky_exposure = .42f + .3f * saturate(m.normals[i].z);
            s.drip_factor = .35f * (1 - crest);
            s.moisture = .25f * damp * env.moisture;
            s.wear = .5f * env.weathering * (1 - crest);
        }
    }

    float root_angle(int i) const { return phase + .4f + kTwoPi * i / root_count + .5f * gradient_noise(up * (i * 1.7f) + offset); }

    void limb_mesh(const TubeGraph& coarse, PartId part, Seed key) {
        // Resample along a Catmull-Rom path fine enough to carry the furrows.
        TubeGraph path;
        const auto& n = coarse.nodes;
        // Oversized specimens keep the vertex count of a mature one.
        const float bulk = std::max(1.f, height / 34);
        float widest = 0;
        for (size_t i = 0; i + 1 < n.size(); ++i) {
            Vec3 a = n[i ? i - 1 : 0].pos, b = n[i].pos, c = n[i + 1].pos, d = n[std::min(i + 2, n.size() - 1)].pos;
            float r = n[i].radius;
            widest = std::max(widest, r);
            float pitch = bulk * (part == trunk ? (b.z < 3.f ? .021f : b.z < 9 ? .042f : .075f) : clampf(r * .55f, .030f, .085f));
            int count = std::max(1, int(length(c - b) / pitch));
            for (int j = i ? 1 : 0; j <= count; ++j) {
                float t = float(j) / count, t2 = t * t, t3 = t2 * t;
                TubeGraph::Node s;
                s.pos = (b * 2 + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * t2 + (b * 3 - a - c * 3 + d) * t3) * .5f;
                s.radius = lerpf(n[i].radius, n[i + 1].radius, t);
                s.parent = int(path.nodes.size()) - 1;
                s.material = bark;
                s.part = part;
                path.add_node(s);
            }
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = std::clamp(int(kTwoPi * widest / (bulk * .015f)), 9, 210);
        opts.radial_segments_min = 7;
        opts.subdivisions_per_segment = 1;
        Mesh m = geom_ops::mesh_tube_graph(path, opts, key);
        m.name = out.parts[part].name;
        m.default_part = part;
        m.default_material = bark;
        m.face_parts = {};
        m.face_materials = {};
        geom_ops::ensure_attrs(m);
        furrow(m, path, part, widest, Rng(key).unit_sphere() * 23);
        geom_ops::compute_normals(m);
        m.uvs = {};
        m.tangents = {};
        out.meshes.push_back(std::move(m));
    }

    void timber() {
        auto fine = strands("Fine branches", periderm, limbs, Type::RoundBSpline);
        for (size_t i = 0; i < wood.size(); ++i) {
            int parent = wood[i].parent;
            bool head = parent < 0 || wood[parent].next != int(i);
            if (!head) continue;
            TubeGraph chain;
            std::vector<Vec3> pts;
            std::vector<float> widths;
            auto push = [&](Vec3 p, float r) {
                chain.add_node({p, r, int(chain.nodes.size()) - 1, bark, limbs, 1, env.age});
            };
            // Start inside the parent and swell into a branch collar.
            if (parent >= 0) push(wood[parent].p, std::min(.92f * wood[parent].r, wood[i].r * 1.45f));
            int j = int(i);
            for (; j >= 0 && wood[j].r >= mesh_limit; j = wood[j].next) push(wood[j].p, wood[j].r);
            bool meshed = chain.nodes.size() > size_t(parent >= 0);
            if (meshed) {
                Seed key = seed.child("bark", i);
                if (chain.nodes.size() > 1) limb_mesh(chain, parent < 0 ? trunk : limbs, key);
                pts.push_back(chain.nodes.back().pos);
                widths.push_back(chain.nodes.back().radius);
            } else {
                pts.push_back(wood[parent].p);
                widths.push_back(wood[i].r);
            }
            for (; j >= 0; j = wood[j].next) {
                pts.push_back(wood[j].p);
                widths.push_back(wood[j].r);
            }
            if (pts.size() > 1) fine.add_strand(pts, widths, gradient_noise(pts[0]));
        }
        out.curves.push_back(std::move(fine));

        for (int i = 0; i < root_count; ++i) {
            Seed key = seed.child("root", i);
            Rng r(key);
            Vec3 dir = radial(root_angle(i)), across = cross(up, dir);
            float len = radius * r.range(4.2f, 7.5f), bend = r.range(-.5f, .5f);
            float width = radius * r.range(.27f, .40f), start = radius * r.range(.75f, 1.15f);
            TubeGraph path;
            for (int j = 0; j <= 9; ++j) {
                float t = j / 9.f;
                float wander = .05f * std::sin(5 * t + 2.f * i);
                Vec3 p = dir * (radius * .55f + len * t) + across * (len * (bend * t * t + wander));
                p.z = start * std::exp(-5.2f * t) - .10f * t - width * .62f * smoothstep(.1f, .5f, t);
                path.add_node({p, width * (1 - .80f * t), j - 1, bark, roots, 1, env.age});
            }
            limb_mesh(path, roots, key);
        }
    }

    // --- Foliage ------------------------------------------------------------

    // Local +Z follows the shoot and +X faces the light.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Tuliptree shoot " + std::to_string(variant);
        auto stems = strands("Shoots", periderm, twig, Type::RoundBSpline);
        auto petioles = strands("Petioles", vein, foliage);
        Mesh leaves;
        leaves.name = "Tulip leaves";
        leaves.default_part = foliage;
        leaves.double_sided = true;
        // Three quarters of the leaves share the palette of the shoot.
        MaterialId dominant = leaf[std::array{0, 1, 0, 3, 2, 0, 1, 4, 3, 0, 2, 4}[variant % spray_types]];
        auto shoot = [&](Seed s, Vec3 base, Vec3 axis, float len, float thick, int count, float bare) {
            Rng b(s);
            Vec3 side = normalize(cross(Vec3{1, 0, 0}, axis));
            std::vector<Vec3> pts{base};
            std::vector<float> radii{thick};
            for (int i = 1; i <= count; ++i) {
                float t = float(i) / count, sign = i % 2 ? 1.f : -1.f;
                Vec3 wobble = b.unit_sphere() * .10f;
                Vec3 dir = normalize(axis + side * (.10f * sign) + Vec3{.10f * t, 0, 0} + wobble);
                Vec3 at = pts.back() + dir * (len / count);
                pts.push_back(at);
                radii.push_back(lerpf(thick, .0016f, t));
                if (t < bare) continue;
                int whorl = i == count ? 2 : 1;
                for (int k = 0; k < whorl; ++k) {
                    Seed bud = s.child("bud", i * 8 + k);
                    Rng l(bud);
                    if (!l.chance(retention)) continue;
                    float spread = whorl == 1 ? sign : float(2 * k - 1) * .6f;
                    float forward = whorl == 1 ? l.range(.25f, .75f) : l.range(.75f, 1.2f);
                    float lift = l.range(-.10f, .55f);
                    Vec3 out_dir = normalize(dir * forward + side * (spread * l.range(.75f, 1.05f)) + Vec3{lift, 0, 0});
                    float size = l.range(.100f, .150f) * (1 - .22f * t) * (1 - .38f * spring);
                    float stalk = size * l.range(.70f, 1.15f);
                    Vec3 knee = at + out_dir * (stalk * .55f);
                    Vec3 foot = at + out_dir * stalk - Vec3{.14f * stalk, 0, 0};
                    petioles.add_strand({at, knee, foot}, {.0012f, .0009f, .0008f}, l.range(-.5f, .5f));
                    Vec3 hang = normalize(out_dir + Vec3{l.range(-1.0f, -.15f), 0, 0});
                    Vec3 facing = Vec3{1, 0, 0} + l.unit_sphere() * .36f;
                    MaterialId mat = l.chance(.74f) ? dominant : leaf[l.range_int(0, 4)];
                    tulip_leaf(leaves, bud, foot, hang, facing, size, mat, false);
                }
            }
            stems.add_strand(pts, radii, b.range(-.4f, .4f));
            return pts;
        };
        float len = r.range(.62f, .84f);
        auto main = shoot(key.child("axis"), {}, normalize(Vec3{.12f, 0, 1}), len, .0052f, 9, .38f);
        for (int j = 0; j < 5; ++j) {
            Rng f(key.child("fork", j));
            float sign = j % 2 ? 1.f : -1.f;
            float lift = f.range(-.12f, .42f), side = f.range(.62f, 1.05f), ahead = f.range(.45f, .95f);
            float l = len * f.range(.36f, .56f);
            shoot(key.child("lateral", j), main[1 + j + (j > 2)], normalize(Vec3{lift, sign * side, ahead}),
                  l, .0032f, 5, .15f);
        }
        p.curves.push_back(std::move(stems));
        if (!leaves.empty()) {
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
            p.curves.push_back(std::move(petioles));
        }
        prototype(std::move(p));
    }

    void dress() {
        for (size_t i = 0; i < wood.size(); ++i) {
            const auto& w = wood[i];
            if (!w.order || w.tips > 4 || w.r > .022f) continue;
            Seed key = seed.child("foliage", i);
            Rng r(key);
            bool tip = w.next < 0;
            Vec3 along = normalize(w.p - wood[w.parent].p);
            Vec3 out_dir = w.p - axis_at(w.p.z);
            float edge = profile(saturate((w.p.z - base_z) / (height - base_z)));
            float sun = saturate(length(out_dir) / std::max(.5f, edge));
            out_dir = flat(out_dir);
            int count = tip ? 3 : r.chance(.72f + .3f * sun) ? 1 : 0;
            for (int k = 0; k < count; ++k) {
                Seed ks = key.child("shoot", k);
                Rng q(ks);
                float damage = .4f * env.wind_damage + env.burn_severity * (1.05f - .45f * w.p.z / height);
                if (q.chance(damage)) continue;
                Vec3 spread = q.unit_sphere();
                float bend = k ? .85f : .38f;
                Vec3 dir = along * (tip ? 1.f : .45f) + spread * bend + out_dir * .38f + up * q.range(.0f, .45f);
                Vec3 face = up + out_dir * .55f + q.unit_sphere() * .35f;
                float bright = q.range(.80f, 1.16f) * (.66f + .44f * sun);
                InstanceState st;
                st.instance_id = uint32_t(ks.value);
                float warm = q.range(.90f, 1.14f);
                st.tint_scale = Vec3{warm, 1, q.range(.84f, 1.1f)} * bright;
                // Neighbouring shoots turn colour together.
                float patch = gradient_noise(w.p * .42f - offset) + .55f * gradient_noise(w.p * 1.6f);
                int hue = std::clamp(int((patch * .85f + .5f) * spray_types + q.range(-2.4f, 2.4f)), 0, spray_types - 1);
                out.instances[hue].add(orient(w.p, dir, face, q.range(.86f, 1.16f)), st);
            }
        }
    }

    // Upright spindle of overlapping winged seeds. In late spring the same
    // position holds a cup of six petals around it.
    uint32_t spindle(bool flower) {
        const char* name = flower ? "Tulip flower" : "Samara cone";
        Mesh m;
        m.name = name;
        m.default_part = fruit;
        m.double_sided = true;
        auto scale = [&](Vec3 foot, Vec3 axis, Vec3 out_dir, float len, float wide, MaterialId mat, float tint) {
            Vec3 side = normalize(cross(axis, out_dir));
            uint32_t v = vertex(m, foot - side * (wide * .35f), {0, 0}, tint);
            vertex(m, foot + side * (wide * .35f), {1, 0}, tint);
            vertex(m, foot + axis * (len * .55f) + side * (wide * .5f), {1, .5f}, tint);
            vertex(m, foot + axis * len, {.5f, 1}, tint);
            vertex(m, foot + axis * (len * .55f) - side * (wide * .5f), {0, .5f}, tint);
            m.indices.insert(m.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 4, v + 4, v + 2, v + 3});
            m.face_materials.insert(m.face_materials.end(), 3, mat);
        };
        Rng r(seed.child(name));
        for (int i = 0; i < 44; ++i) {
            float t = i / 44.f;
            Vec3 dir = radial(i * golden_angle);
            float w = .0085f * std::sqrt(1 - .93f * t);
            Vec3 axis = normalize(up + dir * .16f);
            scale(up * (.004f + .036f * t) + dir * w, axis, dir, .027f, .0075f, samara, r.range(-.6f, .6f));
        }
        if (flower)
            for (int i = 0; i < 6; ++i) {
                Vec3 dir = radial(kTwoPi * i / 6 + r.range(-.1f, .1f));
                scale(dir * .012f, normalize(up + dir * .42f), dir, .055f, .034f, petal, r.range(-.3f, .3f));
            }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    void fruiting() {
        float bloom = smoothstep(.31f, .35f, env.season) * (1 - smoothstep(.42f, .47f, env.season));
        uint32_t cone = spindle(false);
        uint32_t flower = spindle(true);
        for (size_t i = 0; i < wood.size(); ++i) {
            const auto& w = wood[i];
            if (w.next >= 0 || !w.order) continue;
            Rng r(seed.child("fruit", i));
            if (!r.chance(.5f * smoothstep(.3f, .6f, env.age + .2f))) continue;
            Vec3 along = normalize(w.p - wood[w.parent].p);
            Vec3 axis = up * 1.6f + along + r.unit_sphere() * .3f;
            Vec3 across = r.unit_sphere();
            InstanceState st;
            st.instance_id = uint32_t(i);
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            float size = r.range(1.1f, 1.5f);
            bool open = r.chance(bloom);
            out.instances[open ? flower : cone].add(orient(w.p + axis * .05f, axis, across, size), st);
        }
    }

    // --- Ground -------------------------------------------------------------

    // Bare humus over the root plate. Its ragged rim dips below grade.
    void humus() {
        Mesh m;
        m.name = "Root plate humus";
        m.default_part = litter;
        m.default_material = mat_id(B::PineDuffLitter);
        constexpr int grid = 110;
        float extent = std::max(1.f, radius * 6.5f);
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                Vec3 p{extent * (2.f * i / grid - 1), extent * (2.f * j / grid - 1), 0};
                float edge = length(p) / extent + .30f * fbm(p * 1.3f + offset, 3);
                p.z = lerpf(.035f + .05f * fbm(p * 2.3f + offset, 3), -.05f, smoothstep(.42f, .92f, edge));
                float wet = .5f + .5f * gradient_noise(p * 3 + offset);
                uint32_t k = vertex(m, p, {}, 2.2f * fbm(p * 8, 3), 0);
                m.vertex_albedo.emplace_back(lerp({.074f, .046f, .024f}, {.043f, .029f, .017f}, wet), .16f);
                if (i && j) m.indices.insert(m.indices.end(), {k - grid - 2, k - grid - 1, k, k, k - 1, k - grid - 2});
            }
        geom_ops::compute_normals(m);
        m.uvs = {};
        out.meshes.push_back(std::move(m));
    }

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .47f;
        h.preferred_camera_dist = height * 1.6f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material = mat_id(B::MossLichen);
        h.accent_radius = std::max(12.f, reach * 2.2f);
        h.grass_density = 3.1f;
        humus();

        uint32_t tuft = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("tuft", i));
            auto blades = strands("Grass blades", turf, grass);
            for (int j = 0; j < 60; ++j) {
                Vec2 d = r.disk();
                Vec3 foot{d.x * .16f, d.y * .16f, -.012f};
                float len = r.range(.045f, .125f), w = r.range(.0011f, .0024f), tint = r.range(-.8f, .5f);
                float heading = r.uniform() * kTwoPi, droop = r.range(.2f, .85f);
                Vec3 tip = radial(heading) * (len * droop);
                blades.add_strand({foot, foot + tip * .3f + up * (len * .62f), foot + tip + up * (len * .9f)},
                                  {w, w * .8f, .0002f}, tint);
            }
            Prototype p;
            p.name = "Shade grass";
            p.curves.push_back(std::move(blades));
            prototype(std::move(p));
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("sward", i));
            if (r.chance(1.2f * env.snow_load)) continue;
            float a = r.uniform() * kTwoPi;
            float d = radius * 1.6f + (reach * 1.12f - radius) * std::pow(r.uniform(), .62f);
            Vec3 p = radial(a) * d;
            // Shade thins the sward by the bole and it frays out by the dripline.
            float cover = smoothstep(radius * 2, reach * .45f, d) * (1 - smoothstep(reach * .45f, reach * 1.1f, d));
            float thin = r.uniform();
            if (thin > .12f + cover + .7f * gradient_noise(p * .9f)) continue;
            InstanceState st;
            float shade = r.range(.72f, 1.18f);
            st.tint_scale = Vec3{r.range(.85f, 1.35f), 1, r.range(.7f, 1.1f)} * shade;
            float size = r.range(.8f, 1.5f), yaw = r.uniform() * kTwoPi;
            out.instances[tuft + i % 4].add(orient(p, up, radial(yaw), size), st);
        }

        uint32_t drift = uint32_t(out.prototypes.size());
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Fallen tulip leaves";
            Mesh m;
            m.name = p.name;
            m.default_part = litter;
            m.double_sided = true;
            auto sticks = strands("Shed twigs", periderm, litter);
            for (int j = 0; j < 9; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk();
                Vec3 base{d.x * .30f, d.y * .30f, r.range(.004f, .022f)};
                float size = r.range(.09f, .14f);
                Vec3 facing = up + r.unit_sphere() * .3f;
                bool fresh = r.chance(.10f + .75f * autumn);
                MaterialId mat = fresh ? leaf[r.range_int(0, 3)] : mould;
                tulip_leaf(m, key.child("leaf", j), base, radial(r.uniform() * kTwoPi), facing, size, mat, true);
                if (j % 4 == 0) {
                    float heading = r.uniform() * kTwoPi, span = r.range(.05f, .16f);
                    Vec3 dir = radial(heading) * span;
                    sticks.add_strand({base, base + dir * .5f + up * .004f, base + dir}, {.0024f, .002f, .0012f});
                }
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(sticks));
            prototype(std::move(p));
        }
        for (int i = 0; i < int(620 + 2400 * autumn); ++i) {
            Rng r(seed.child("drift", i));
            float a = r.uniform() * kTwoPi;
            float d = radius * 1.2f + reach * 1.15f * std::pow(r.uniform(), .72f);
            // Leaves lodge against the root flare, where no mower reaches them.
            if (i % 4 == 0) d = radius * (1.2f + 2.9f * d / reach);
            // Wind scatters the outer leaves, so the carpet has no clean rim.
            float thin = r.uniform();
            if (thin < smoothstep(.35f, 1.1f, d / reach + .45f * gradient_noise(radial(a) * (d * .7f) + offset))) continue;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.55f, 1.2f));
            float size = r.range(.85f, 1.15f), yaw = r.uniform() * kTwoPi;
            out.instances[drift + i % 5].add(orient(radial(a) * d + up * .003f, up, radial(yaw), size), st);
        }
    }

    void grow() {
        for (int i = 0; i < spray_types; ++i) spray(i);
        frame();
        size_t first = size_t((base_z + .45f) / .24f);
        colonise(.27f, .50f, .55f, up * .16f, first);
        thicken(.0062f);
        relax();
        timber();
        dress();
        fruiting();
        ground();
        TubeGraph skeleton;
        skeleton.name = "Liriodendron tulipifera";
        for (auto& w : wood)
            skeleton.add_node({w.p, w.r, w.parent, bark, w.order ? limbs : trunk, w.order, env.age});
        out.skeletons.push_back(std::move(skeleton));
        std::erase_if(out.instances, [](const InstanceGroup& g) { return g.transforms.empty(); });
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 720 * kPi * radius * radius * height * .52;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "tuliptree";
    out.category = "vegetation.tree";
    Tuliptree(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("tuliptree", "vegetation.tree", "Forest-grown tuliptree (Liriodendron tulipifera) with a clear columnar bole", generate)
