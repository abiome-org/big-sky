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
constexpr int plate_types = 6;
constexpr int apple_types = 6;
constexpr float mesh_limit = .010f; // Thinner wood is drawn as native curves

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

// Broad oval blade folded along the midrib. Alternate rows step in and out
// to form the blunt teeth.
void oval_leaf(Mesh& m, Seed key, Vec3 base, Vec3 axis, Vec3 facing, float size, MaterialId mat, bool shed) {
    Rng r(key);
    axis = normalize(axis);
    Vec3 side = normalize(cross(facing, axis));
    Vec3 n = cross(axis, side);
    float tint = r.range(-.75f, .75f);
    float bow = shed ? r.range(-.5f, .6f) : r.range(-.42f, -.04f);
    float fold = shed ? r.range(.2f, .9f) : r.range(.14f, .46f);
    float width = r.range(.255f, .325f);
    float twist = r.range(-.35f, .35f);
    float sway = r.range(-.12f, .12f);
    auto place = [&](float x, float y) {
        Vec3 p = axis * y + side * (x + sway * y * y) + n * (fold * std::abs(x) + bow * y * y + twist * x * y);
        return vertex(m, base + p * size, {.5f + 2 * x, y}, tint + r.range(-.12f, .12f), shed ? .01f : 1.f);
    };
    auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(mat);
    };
    constexpr int rows = 6;
    uint32_t rib = place(0, 0), left = rib, right = rib;
    for (int i = 1; i < rows; ++i) {
        float y = float(i) / rows;
        float w = width * std::pow(std::sin(kPi * std::pow(y, .80f)), .72f) * (i % 2 ? 1.05f : .95f);
        uint32_t l = place(-w, y + .03f), c = place(0, y), h = place(w, y + .03f);
        face(rib, c, l);
        face(rib, h, c);
        if (i > 1) {
            face(rib, l, left);
            face(rib, right, h);
        }
        left = l;
        rib = c;
        right = h;
    }
    uint32_t tip = place(0, 1.06f);
    face(rib, tip, left);
    face(rib, right, tip);
}

struct Wood {
    Vec3 p;
    int parent;
    uint8_t order;
    float r = 0;
    int tips = 0;
    int next = -1;
};

struct AppleTree {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Gnarled bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Scaffold limbs", "tree.branch");
    PartId twig = out.register_part("Fruiting spurs", "tree.twig");
    PartId foliage = out.register_part("Apple leaves", "tree.foliage");
    PartId flake = out.register_part("Loose bark scales", "tree.bark");
    PartId scar = out.register_part("Pruning wounds", "tree.deadwood");
    PartId fruit = out.register_part("Apples", "tree.fruit");
    PartId litter = out.register_part("Leaf litter and windfalls", "ground.litter");
    PartId grass = out.register_part("Orchard turf", "ground.grass");
    MaterialId bark, scale, periderm, heartwood, vein, skin, petal, mould, turf;
    std::array<MaterialId, 5> leaf;
    float height, radius, reach, base_z, fork_z, phase, autumn, spring, retention;
    Vec3 lean, offset;
    std::vector<Wood> wood;
    uint32_t plate_base = 0;
    float fruit_load;

    AppleTree(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        float h = r.range(5.2f, 5.9f) * (.80f + .30f * env.age);
        height = clampf(params.get_float("height", h), 2.2f, 9);
        float dbh = r.range(.050f, .058f) * height * (.72f + .43f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .05f, .8f);
        fork_z = height * r.range(.145f, .175f);
        reach = .5f * params.get_float("spread", height * r.range(1.06f, 1.18f));
        base_z = height * r.range(.20f, .23f);
        fruit_load = clampf(params.get_float("fruit_load", 1), 0, 3);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * height * (r.range(.020f, .045f) + .07f * env.wind_damage);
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
        m.name = "Apple scaly bark";
        m.reflectance = spectrum({.092f, .076f, .062f}, .230f);
        m.roughness = .93f;
        m.ior = 1.38f;
        m.bump_strength = .62f;
        m.bump_scale = 130;
        m.weathering_tint = {.026f, .024f, .019f};
        m.density_kg_m3 = 640;
        m.combustibility = .50f;
        bark = lib.register_material(m);
        m.name = "Apple twig periderm";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.066f, .046f, .036f}, .22f);
        m.bump_strength = .2f;
        periderm = lib.register_material(m);
        m.name = "Healed pruning cut";
        m.reflectance = spectrum({.168f, .138f, .104f}, .33f);
        heartwood = lib.register_material(m);
        m.name = "Apple bark scale";
        m.micro_detail = MicroDetailType::BarkFissure;
        m.reflectance = spectrum({.108f, .092f, .077f}, .24f);
        m.roughness = .82f;
        m.bump_strength = .3f;
        m.bump_scale = 210;
        scale = lib.register_material(m);

        auto f = lib.get(mat_id(B::PonderosaNeedleLive));
        f.roughness = .72f;
        f.roughness_variation = .10f;
        f.coat_weight = .025f;
        f.coat_roughness = .46f;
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
        // Orchard leaves turn a dull yellow and brown late in the season.
        struct Hue {
            const char* name;
            Vec3 green, young, fall;
            float nir;
        };
        const std::array<Hue, 5> hues{{{"Apple sun leaf", {.046f, .092f, .016f}, {.098f, .168f, .032f}, {.360f, .260f, .036f}, .50f},
                                       {"Apple shade leaf", {.034f, .076f, .015f}, {.080f, .148f, .030f}, {.200f, .195f, .030f}, .51f},
                                       {"Apple pale leaf", {.064f, .114f, .024f}, {.130f, .188f, .052f}, {.420f, .290f, .050f}, .50f},
                                       {"Apple worn leaf", {.062f, .092f, .017f}, {.108f, .158f, .030f}, {.240f, .125f, .030f}, .47f},
                                       {"Apple inner leaf", {.038f, .084f, .018f}, {.086f, .152f, .032f}, {.150f, .165f, .028f}, .52f}}};
        for (size_t i = 0; i < hues.size(); ++i) {
            const Hue& h = hues[i];
            Vec3 c = lerp(lerp(h.green, h.young, spring), h.fall, autumn);
            Vec3 through = c * lerp({.66f, .92f, .50f}, {1.05f, .92f, .52f}, autumn);
            leaf[i] = pigment(h.name, c, through, lerpf(h.nir, .46f, autumn), lerpf(.41f, .38f, autumn));
        }
        vein = pigment("Apple petiole", lerp({.125f, .150f, .058f}, {.30f, .095f, .035f}, autumn),
                       {.05f, .06f, .015f}, .45f, .25f);
        f.roughness = .88f;
        f.coat_weight = .02f;
        mould = pigment("Apple leaf litter", {.118f, .058f, .022f}, {.030f, .015f, .006f}, .27f, .10f);

        auto peel = lib.get(mat_id(B::DefaultNeutral));
        peel.name = "Apple skin";
        peel.reflectance = spectrum({.300f, .040f, .022f}, .52f);
        peel.roughness = .40f;
        peel.coat_weight = .30f;
        peel.coat_roughness = .20f;
        peel.weathering_tint = {.16f, .09f, .04f};
        skin = lib.register_material(peel);
        f.name = "Apple blossom";
        f.reflectance = spectrum({.70f, .60f, .60f}, .76f);
        f.transmittance = spectrum({.20f, .15f, .15f}, .18f);
        petal = lib.register_material(f);

        auto blade = lib.get(mat_id(B::LiveGrass));
        blade.name = "Orchard turf";
        blade.reflectance = spectrum({.046f, .092f, .016f}, .49f);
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
        float shoulder = .42f + .58f * smoothstep(-.05f, .36f, t);
        return reach * shoulder * std::pow(1 - std::pow(t, 3.f), .62f);
    }

    Vec3 axis_at(float z) const {
        float t = z / height;
        return up * z + lean * (t * t) + Vec3{gradient_noise(up * (z * 1.4f) + offset), gradient_noise(up * (z * 1.4f) - offset), 0}
               * (.16f * smoothstep(0, .12f, t));
    }

    int bole_top = 0;

    int node(Vec3 p, int parent, uint8_t order) {
        wood.push_back({p, parent, order});
        return int(wood.size()) - 1;
    }

    // Winter pruning removed the leader and left five spreading scaffolds.
    // Every heading cut kinks a limb where a side bud took over.
    void frame() {
        constexpr float step = .085f;
        int tip = -1;
        for (float z = -.30f; z < fork_z; z += step) tip = node(axis_at(z), tip, 0);
        bole_top = tip;
        constexpr int scaffolds = 5;
        for (int i = 0; i < scaffolds; ++i) {
            Seed key = seed.child("scaffold", i);
            Rng r(key);
            Vec3 dir = radial(phase + kTwoPi * i / scaffolds + r.range(-.32f, .32f));
            Vec3 across = cross(up, dir);
            float run = reach * r.range(.58f, .74f);
            float top = height * r.range(.60f, .76f);
            int from = std::max(0, bole_top - r.range_int(0, 3));
            Vec3 origin = wood[from].p;
            float bend = r.range(-.22f, .22f), wave = r.uniform() * kTwoPi;
            int count = int(std::hypot(run, top - origin.z) / .115f), prev = from;
            std::vector<int> spine;
            for (int j = 1; j <= count; ++j) {
                float s = float(j) / count;
                float outward = run * (1.05f * s - .05f * s * s);
                Vec3 p = origin + dir * outward + across * (run * bend * s * s + (.09f * std::sin(7.5f * s + wave) + .045f * std::sin(17 * s + 2 * wave)) * smoothstep(0, .3f, s));
                p.z = lerpf(origin.z, top, s * (.80f + .20f * s));
                prev = node(p, prev, 1);
                spine.push_back(prev);
            }
            // Secondary limbs alternate sides and reach for the open flank.
            for (int j = int(count * .30f), k = 0; j < count - 2; j += r.range_int(3, 6), ++k) {
                float sign = k % 2 ? 1.f : -1.f;
                float side = r.range(.75f, 1.25f), ahead = r.range(.25f, .9f), rise = r.range(.25f, 1.1f);
                Vec3 heading = normalize(dir * ahead + across * (sign * side) + up * rise);
                int limb = spine[j], length_n = r.range_int(5, 9);
                Vec3 p = wood[limb].p;
                for (int q = 0; q < length_n; ++q) {
                    p += normalize(heading + up * (.05f * q)) * .115f;
                    limb = node(p, limb, 2);
                }
            }
        }
    }

    std::vector<Vec3> light_sites() const {
        Rng r(seed.child("light"));
        std::vector<Vec3> sites;
        int wanted = int(3600 * std::pow(height / 5.5f, 2.f) * reach / (.56f * height));
        for (int guard = 0; int(sites.size()) < wanted && guard < wanted * 40; ++guard) {
            float t = r.range(-.02f, 1);
            float angle = r.uniform() * kTwoPi;
            float depth = std::pow(r.uniform(), .40f);
            float keep = r.uniform();
            float z = lerpf(base_z, height, t);
            Vec3 dir = radial(angle);
            float lobe = 1 + .50f * gradient_noise(dir * 1.7f + up * (z * 1.0f) + offset)
                           + .34f * gradient_noise(dir * 3.6f + up * (z * 2.1f) - offset);
            float edge = profile(std::max(.004f, t)) * lobe;
            // Large radii get proportionally more sites per unit of height.
            if (keep > edge / (1.25f * reach)) continue;
            Vec3 p = axis_at(z) + dir * (edge * depth);
            // The pruned centre stays open to the sky.
            if (t > .42f && edge * depth < .17f * reach * smoothstep(.42f, .75f, t)) continue;
            // Voids between the boughs admit sky and deep shadow.
            if (gradient_noise(p * Vec3{1.4f, 1.4f, 1.9f} + offset) + .45f * gradient_noise(p * 3.4f - offset) < -.10f) continue;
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
                    float cost = dist + .55f * std::max(0.f, -d.z) + (wood[i].order ? 0.f : .4f);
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
        // The bole keeps its girth up to the crotch, and each fork swells where
        // the limbs fuse instead of stepping down at once.
        for (size_t i = 0; i < wood.size(); ++i) {
            auto& w = wood[i];
            if (int(i) <= bole_top) w.r = std::max(w.r, radius * lerpf(1.04f, .84f, saturate(w.p.z / fork_z)));
            else if (wood[w.parent].r > .03f) w.r = std::max(w.r, .80f * std::min(wood[w.parent].r, 3.2f * w.r));
        }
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
            if (w.order) w.p += turbulence(w.p * 4.2f + offset) * .035f - up * (.07f * env.snow_load);
    }

    // --- Bark ---------------------------------------------------------------

    // Burls and old wound wood swell the bole under a skin of small scales.
    // Young limbs stay smooth and carry pale horizontal lenticels.
    void bark_relief(Mesh& m, const TubeGraph& path, PartId part, Vec3 shift) {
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
            float mature = smoothstep(.018f, .085f, r);
            if (part == trunk) {
                float flare = 1 - smoothstep(-.1f, .42f, p.z);
                Vec3 h = flat(m.normals[i]);
                float lobe = 0;
                for (int j = 0; j < root_count; ++j)
                    lobe += std::pow(saturate(dot(h, radial(root_angle(j)))), 16.f);
                p += h * (r * flare * flare * (.10f + .38f * lobe));
            }
            float burl = gradient_noise(p * 7.5f + shift) + .5f * gradient_noise(p * 17 + shift);
            float gnarl = std::sin(3 * kTwoPi * uv.x + 5 * uv.y + shift.x) * .4f;
            p += m.normals[i] * (r * mature * (.20f * burl + .09f * gnarl));
            Vec3 q = dir * (r * 34) + up * (uv.y * 19) + shift;
            q += turbulence(q * .7f) * .42f;
            Vec2 cell = worley_noise(q);
            float seam = cell.y - cell.x;
            float crest = smoothstep(.02f, .30f, seam);
            float rim = smoothstep(.62f, .16f, seam) * crest;
            float slab = gradient_noise(q * .45f + Vec3{4, 9, 1});
            float grain = gradient_noise(dir * (r * 95) + up * (uv.y * 60) + shift);
            float relief = crest * (.55f + .75f * rim + .55f * slab) - .55f + .14f * grain;
            p += m.normals[i] * (std::min(.0065f, r * .07f) * mature * relief);

            float dash = gradient_noise(dir * (r * 34) + up * (uv.y * 210) + shift);
            float lenticel = smoothstep(.22f, .42f, dash) * (1 - mature);
            float damp = 1 - smoothstep(.05f, .8f, p.z);
            float lichen = smoothstep(.12f, .42f, fbm(p * 3.1f + shift, 3) + .10f * crest) * (.30f + .4f * damp);
            Vec3 plate = lerp({.060f, .050f, .042f}, {.122f, .106f, .090f}, saturate(.45f + 1.3f * slab + .4f * grain));
            plate = lerp(plate, {.165f, .148f, .126f}, .45f * rim);
            Vec3 color = lerp({.036f, .023f, .016f}, plate, smoothstep(.15f, .75f, crest));
            Vec3 young = lerp({.056f, .037f, .031f}, {.175f, .140f, .112f}, lenticel);
            color = lerp(young, color, mature);
            color = lerp(color, {.128f, .142f, .092f}, lichen * (.45f + .5f * env.moisture));
            m.vertex_albedo.emplace_back(color, lerpf(.12f, .225f, crest));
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
        const float bulk = std::max(1.f, height / 7);
        float widest = 0;
        for (size_t i = 0; i + 1 < n.size(); ++i) {
            Vec3 a = n[i ? i - 1 : 0].pos, b = n[i].pos, c = n[i + 1].pos, d = n[std::min(i + 2, n.size() - 1)].pos;
            float r = n[i].radius;
            widest = std::max(widest, r);
            float pitch = bulk * (part == trunk ? .008f : clampf(r * .32f, .009f, .03f));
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
        opts.radial_segments_base = std::clamp(int(kTwoPi * widest / (bulk * (part == trunk ? .0075f : .009f))), 9, 210);
        opts.radial_segments_min = 7;
        opts.subdivisions_per_segment = 1;
        Mesh m = geom_ops::mesh_tube_graph(path, opts, key);
        m.name = out.parts[part].name;
        m.default_part = part;
        m.default_material = bark;
        m.face_parts = {};
        m.face_materials = {};
        geom_ops::ensure_attrs(m);
        bark_relief(m, path, part, Rng(key).unit_sphere() * 23);
        geom_ops::compute_normals(m);
        m.uvs = {};
        m.tangents = {};
        if (part != roots) shingle(m, coarse, key);
        out.meshes.push_back(std::move(m));
    }

    // Curled plate, hinged along its upper middle. Local +Z leaves the stem.
    void plates() {
        plate_base = uint32_t(out.prototypes.size());
        for (int i = 0; i < plate_types; ++i) {
            Rng r(seed.child("plate", i));
            Mesh m;
            m.name = "Loose bark scale";
            m.default_part = flake;
            m.default_material = scale;
            m.double_sided = true;
            float curl = r.range(.20f, .42f), roll = r.range(.15f, .55f), aspect = r.range(.62f, 1.05f);
            std::array<float, 12> rim;
            for (float& f : rim) f = r.range(.74f, 1.1f);
            auto place = [&](float dist, int k, float rise) {
                Vec3 d = radial(kTwoPi * k / 12);
                float reach_out = dist * rim[k];
                Vec3 p{d.x * reach_out * aspect, d.y * reach_out, 0};
                p.z = rise + curl * p.x * p.x + roll * std::pow(saturate(-p.y + .25f), 2.f) - .05f;
                uint32_t v = vertex(m, p * .5f, {0, dist}, 1.5f * (dist - .6f));
                m.attrs[v].curvature = dist > .9f ? .35f : -.1f;
                return v;
            };
            for (int layer = 0; layer < 2; ++layer) {
                uint32_t hub = place(0, 0, layer * -.07f);
                uint32_t first = uint32_t(m.positions.size());
                for (int k = 0; k < 12; ++k) place(.58f, k, layer * -.07f);
                for (int k = 0; k < 12; ++k) place(1, k, layer * -.05f);
                auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
                    if (layer) std::swap(b, c);
                    m.indices.insert(m.indices.end(), {a, b, c});
                };
                for (uint32_t k = 0; k < 12; ++k) {
                    uint32_t a = first + k, b = first + (k + 1) % 12;
                    face(hub, a, b);
                    face(a, a + 12, b + 12);
                    face(a, b + 12, b);
                }
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = m.name;
            p.meshes.push_back(std::move(m));
            prototype(std::move(p));
        }
    }

    // Scatter the lifted plates by area on wood old enough to flake.
    void shingle(const Mesh& m, const TubeGraph& path, Seed key) {
        Vec3 along = normalize(path.nodes.back().pos - path.nodes.front().pos);
        float widest = 0;
        for (auto& n : path.nodes) widest = std::max(widest, n.radius);
        if (widest < .06f) return;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 a = m.positions[m.indices[i]], b = m.positions[m.indices[i + 1]], c = m.positions[m.indices[i + 2]];
            if (a.z < -.02f) continue;
            Vec3 n = cross(b - a, c - a);
            float area = .5f * length(n);
            Rng r(key.child("flake", i));
            // The bare lower bole shows the plates best and grows the largest.
            float density = 900 * (.35f + .65f * env.age) * (1 - .6f * smoothstep(1.2f, 3, a.z));
            if (!r.chance(area * density)) continue;
            n = normalize(n);
            Vec3 axis = tangent_axis(along, n) + r.unit_sphere() * .28f;
            Vec3 tilt = n + r.unit_sphere() * .11f;
            InstanceState st;
            st.instance_id = uint32_t(key.child(i).value);
            float tone = r.range(.62f, 1.35f);
            st.tint_scale = Vec3{tone * r.range(.98f, 1.12f), tone, tone};
            float size = r.range(.013f, .034f) * std::min(1.f, .55f + 2 * widest);
            int type = r.range_int(0, plate_types - 1);
            Vec3 y = normalize(axis - tilt * dot(axis, tilt) / dot(tilt, tilt));
            Vec3 z = normalize(tilt);
            out.instances[plate_base + type].add(
                Mat4::from_basis(cross(y, z) * size, y * size, z * size, (a + b + c) / 3 + n * .001f), st);
        }
    }

    static Vec3 tangent_axis(Vec3 along, Vec3 n) { return normalize(along - n * dot(along, n)); }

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
                p.z = start * std::exp(-5.2f * t) - .07f * t - width * .62f * smoothstep(.1f, .5f, t);
                path.add_node({p, width * (1 - .80f * t), j - 1, bark, roots, 1, env.age});
            }
            limb_mesh(path, roots, key);
        }
    }

    // --- Foliage ------------------------------------------------------------

    static bool paired(Rng& r) { return r.chance(.35f); }

    // Local +Z follows the shoot and +X faces the light. Short
    // spurs crowd their leaves into rosettes.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Apple shoot " + std::to_string(variant);
        auto stems = strands("Shoots", periderm, twig, Type::RoundBSpline);
        auto petioles = strands("Petioles", vein, foliage);
        Mesh leaves;
        leaves.name = "Apple leaves";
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
                Vec3 dir = normalize(axis + side * (.10f * sign) + Vec3{.12f * t, 0, 0} + wobble);
                Vec3 at = pts.back() + dir * (len / count);
                pts.push_back(at);
                radii.push_back(lerpf(thick, .0016f, t));
                if (t < bare) continue;
                int whorl = i == count ? 3 : paired(b) ? 2 : 1;
                for (int k = 0; k < whorl; ++k) {
                    Seed bud = s.child("bud", i * 8 + k);
                    Rng l(bud);
                    if (!l.chance(retention)) continue;
                    float spread = whorl == 3 ? float(k - 1) : k ? -sign : sign;
                    float forward = whorl < 3 ? l.range(.25f, .75f) : l.range(.75f, 1.2f);
                    float lift = l.range(-.10f, .55f);
                    Vec3 out_dir = normalize(dir * forward + side * (spread * l.range(.75f, 1.05f)) + Vec3{lift, 0, 0});
                    float size = l.range(.062f, .094f) * (1 - .15f * t) * (1 - .38f * spring);
                    float stalk = size * l.range(.28f, .46f);
                    Vec3 knee = at + out_dir * (stalk * .55f);
                    Vec3 foot = at + out_dir * stalk - Vec3{.14f * stalk, 0, 0};
                    petioles.add_strand({at, knee, foot}, {.0012f, .0009f, .0008f}, l.range(-.5f, .5f));
                    Vec3 hang = normalize(out_dir + Vec3{l.range(-.60f, .12f), 0, 0});
                    Vec3 facing = Vec3{1, 0, 0} + l.unit_sphere() * .50f;
                    MaterialId mat = l.chance(.74f) ? dominant : leaf[l.range_int(0, 4)];
                    oval_leaf(leaves, bud, foot, hang, facing, size, mat, false);
                }
            }
            stems.add_strand(pts, radii, b.range(-.4f, .4f));
            return pts;
        };
        float len = r.range(.26f, .38f);
        auto main = shoot(key.child("axis"), {}, normalize(Vec3{.12f, 0, 1}), len, .0034f, 8, .12f);
        for (int j = 0; j < 4; ++j) {
            Rng f(key.child("fork", j));
            float sign = j % 2 ? 1.f : -1.f;
            float lift = f.range(-.12f, .42f), side = f.range(.62f, 1.05f), ahead = f.range(.45f, .95f);
            float l = len * f.range(.36f, .56f);
            shoot(key.child("lateral", j), main[1 + j], normalize(Vec3{lift, sign * side, ahead}),
                  l, .0026f, 5, .10f);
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
            if (!w.order || w.tips > 4 || w.r > .012f) continue;
            Seed key = seed.child("foliage", i);
            Rng r(key);
            bool tip = w.next < 0;
            Vec3 along = normalize(w.p - wood[w.parent].p);
            Vec3 out_dir = w.p - axis_at(w.p.z);
            float edge = profile(saturate((w.p.z - base_z) / (height - base_z)));
            float sun = saturate(length(out_dir) / std::max(.2f, edge));
            out_dir = flat(out_dir);
            int count = tip ? 2 : r.chance(.45f + .3f * sun) ? 1 : 0;
            for (int k = 0; k < count; ++k) {
                Seed ks = key.child("shoot", k);
                Rng q(ks);
                float damage = .4f * env.wind_damage + env.burn_severity * (1.05f - .45f * w.p.z / height);
                if (q.chance(damage)) continue;
                Vec3 spread = q.unit_sphere();
                float bend = k ? .85f : .38f;
                Vec3 dir = along * (tip ? 1.f : .45f) + spread * bend + out_dir * .38f + up * q.range(.05f, .65f);
                Vec3 face = up + out_dir * .55f + q.unit_sphere() * .35f;
                float bright = q.range(.80f, 1.16f) * (.66f + .44f * sun);
                InstanceState st;
                st.instance_id = uint32_t(ks.value);
                float warm = q.range(.90f, 1.14f);
                st.tint_scale = Vec3{warm, 1, q.range(.84f, 1.1f)} * bright;
                // Neighbouring shoots turn colour together.
                float patch = gradient_noise(w.p * 1.1f - offset) + .55f * gradient_noise(w.p * 3.8f);
                int hue = std::clamp(int((patch * .85f + .5f) * spray_types + q.range(-2.4f, 2.4f)), 0, spray_types - 1);
                out.instances[hue].add(orient(w.p, dir, face, q.range(.86f, 1.16f)), st);
            }
        }
    }

    // Dimpled body of revolution, broadest above the middle, with a faint
    // five-fold crown at the calyx and russet spreading from the stalk.
    void apple(int variant) {
        Rng r(seed.child("apple", uint64_t(variant)));
        Mesh m;
        m.name = "Apple";
        m.default_part = fruit;
        m.default_material = skin;
        constexpr int rows = 16, sides = 20;
        float blush = r.range(.35f, 1.f) * smoothstep(.42f, .60f, env.season + .06f);
        float skew = r.range(-.09f, .09f);
        Vec3 shift = r.unit_sphere() * 9, sunny = radial(r.uniform() * kTwoPi);
        for (int j = 0; j <= rows; ++j)
            for (int i = 0; i <= sides; ++i) {
                float a = kPi * j / rows, b = kTwoPi * (i % sides) / sides;
                Vec3 d = radial(b);
                float girth = std::sin(a) * (1 + .11f * std::cos(a)) * (1 + .035f * std::cos(5 * b) * smoothstep(1.9f, 2.9f, a));
                float z = .90f * std::cos(a);
                z -= .40f * std::exp(-std::pow(a / .34f, 2.f));
                z += .26f * std::exp(-std::pow((kPi - a) / .36f, 2.f));
                Vec3 p = d * girth + up * (z + skew * d.x * girth);
                uint32_t v = vertex(m, p, {float(i) / sides, float(j) / rows}, 0);
                float stripe = gradient_noise(Vec3{d.x * 7, d.y * 7, z * .7f} + shift);
                float sun = .5f + .5f * dot(d, sunny) + .25f * z;
                float red = smoothstep(.05f, .75f, blush * (.55f + .75f * sun) + .35f * stripe);
                Vec3 color = lerp({.245f, .270f, .045f}, {.285f, .028f, .018f}, red);
                float russet = saturate(std::exp(-std::pow(a / .42f, 2.f)) + .4f * smoothstep(.2f, .5f, gradient_noise(p * 3 + shift)));
                color = lerp(color, {.215f, .118f, .042f}, .75f * russet);
                m.vertex_albedo.emplace_back(color, lerpf(.54f, .46f, russet));
                m.attrs[v].ao = a < .4f || a > 2.8f ? .35f : 1;
                if (i && j) m.indices.insert(m.indices.end(), {v - sides - 2, v - 1, v, v - sides - 2, v, v - sides - 1});
            }
        geom_ops::compute_normals(m);
        auto stalk = strands("Apple stalk", periderm, fruit, Type::RoundBSpline);
        float bend = r.range(-.18f, .18f);
        stalk.add_strand({Vec3{0, 0, .45f}, Vec3{0, 0, .7f}, Vec3{bend * .4f, 0, .95f}, Vec3{bend, .05f, 1.25f}}, {.030f, .028f, .030f, .044f});
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stalk));
        prototype(std::move(p));
    }

    // Five cupped petals around yellow anthers, pink in bud and white open.
    uint32_t blossom() {
        Rng r(seed.child("blossom"));
        Mesh m;
        m.name = "Apple blossom cluster";
        m.default_part = fruit;
        m.default_material = petal;
        m.double_sided = true;
        for (int i = 0; i < 5; ++i) {
            Vec3 d = normalize(radial(i * golden_angle) * (i ? .8f : .1f) + up);
            Vec3 at = d * .035f;
            Basis b = Basis::from_normal(d);
            for (int k = 0; k < 5; ++k) {
                float a = kTwoPi * k / 5 + i, len = r.range(.017f, .021f), tint = r.range(-.4f, .4f);
                auto rim = [&](float x, float w) { return at + (b.tangent * std::cos(a + w) + b.bitangent * std::sin(a + w)) * x + d * (9 * x * x); };
                uint32_t v = vertex(m, at, {.5f, 0}, .9f);
                vertex(m, rim(len * .6f, -.55f), {0, .6f}, tint);
                vertex(m, rim(len, -.20f), {.3f, 1}, tint);
                vertex(m, rim(len, .20f), {.7f, 1}, tint);
                vertex(m, rim(len * .6f, .55f), {1, .6f}, tint);
                m.indices.insert(m.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3, v, v + 3, v + 4});
            }
        }
        geom_ops::compute_normals(m);
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    void fruiting() {
        float bloom = smoothstep(.27f, .31f, env.season) * (1 - smoothstep(.37f, .41f, env.season));
        float crop = smoothstep(.44f, .50f, env.season) * (1 - smoothstep(.78f, .86f, env.season));
        float mature = smoothstep(.15f, .45f, env.age);
        float swell = lerpf(.55f, 1.f, smoothstep(.44f, .56f, env.season));
        if (bloom > 0) {
            uint32_t flower = blossom();
            for (size_t i = 0; i < wood.size(); ++i) {
                const auto& w = wood[i];
                if (!w.order || w.r > .014f) continue;
                Rng r(seed.child("bloom", i));
                for (int k = 0; k < 4; ++k) {
                    if (!r.chance(.8f * bloom * mature)) continue;
                    Vec3 off = r.unit_sphere() * .16f;
                    Vec3 axis = off * 5 + up;
                    Vec3 across = r.unit_sphere();
                    float size = r.range(.8f, 1.2f);
                    out.instances[flower].add(orient(w.p + off, axis, across, size), {});
                }
            }
        }
        if (crop <= 0) return;
        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < apple_types; ++i) apple(i);
        for (size_t i = 0; i < wood.size(); ++i) {
            const auto& w = wood[i];
            if (!w.order || w.r > .012f || w.p.z < .5f) continue;
            Seed key = seed.child("fruit", i);
            Rng r(key);
            float load = fruit_load * crop * mature * (.55f + .9f * smoothstep(-.3f, .3f, gradient_noise(w.p * 1.9f + offset)));
            if (!r.chance(.33f * load)) continue;
            int count = r.chance(.3f) ? 2 : 1;
            Vec3 outward = flat(w.p - axis_at(w.p.z));
            for (int k = 0; k < count; ++k) {
                float size = r.range(.032f, .040f) * swell;
                Vec3 side = radial(r.uniform() * kTwoPi);
                Vec3 at = w.p + outward * r.range(.02f, .12f) + side * (size * (count > 1 ? (k ? 1.05f : -1.05f) : .3f)) - up * (size * 1.3f + .03f);
                Vec3 axis = up + r.unit_sphere() * .30f;
                Vec3 across = r.unit_sphere();
                InstanceState st;
                st.instance_id = uint32_t(key.child(k).value);
                st.tint_scale = Vec3{r.range(.80f, 1.12f), r.range(.75f, 1.25f), 1};
                out.instances[first + r.range_int(0, apple_types - 1)].add(orient(at, axis, across, size), st);
            }
        }
        int windfalls = int(fruit_load * crop * mature * (14 + 60 * autumn));
        for (int i = 0; i < windfalls; ++i) {
            Rng r(seed.child("windfall", i));
            float a = r.uniform() * kTwoPi, d = reach * std::sqrt(r.range(.08f, .95f));
            float size = r.range(.030f, .038f);
            Vec3 axis = r.unit_sphere(), across = r.unit_sphere();
            InstanceState st;
            float rot = r.range(.45f, 1.05f);
            st.tint_scale = Vec3{rot, rot * rot, rot};
            out.instances[first + i % apple_types].add(orient(radial(a) * d + up * (size * .80f), axis, across, size), st);
        }
    }

    // Saw cuts on the scaffolds: a weathered face ringed by rolled callus.
    void wounds() {
        Mesh m;
        m.name = "Healed pruning cuts";
        m.default_part = scar;
        for (int i = 0; i < 16; ++i) {
            Rng r(seed.child("wound", i));
            int at = -1;
            for (int tries = 0; tries < 60 && at < 0; ++tries) {
                int k = r.range_int(3, int(wood.size()) - 1);
                if (wood[k].r > .032f && wood[k].p.z > .35f) at = k;
            }
            if (at < 0) continue;
            const auto& w = wood[at];
            Vec3 along = normalize(w.p - wood[w.parent].p);
            Vec3 n = r.unit_sphere() + up * .35f;
            n = normalize(n - along * dot(n, along));
            Basis b = Basis::from_normal(normalize(n + along * .35f));
            float size = std::min(.038f, w.r * r.range(.45f, .75f)), stub = w.r * .92f + r.range(.006f, .022f);
            constexpr int sides = 18;
            constexpr std::array<Vec2, 7> section{{{1.55f, -1.1f}, {1.30f, -.35f}, {1.18f, .10f}, {1.0f, .26f}, {.84f, .12f}, {.74f, -.10f}, {.02f, -.14f}}};
            for (size_t j = 0; j < section.size(); ++j)
                for (int k = 0; k <= sides; ++k) {
                    float a = kTwoPi * (k % sides) / sides;
                    float wobble = 1 + .09f * std::sin(3 * a + i) + .05f * std::sin(7 * a);
                    Vec3 p = w.p + b.normal * (stub + section[j].y * size)
                           + (b.tangent * std::cos(a) + b.bitangent * std::sin(a)) * (section[j].x * size * wobble);
                    uint32_t v = vertex(m, p, {}, .5f * std::sin(9 * a + j), p.z);
                    m.attrs[v].ao = j == 5 ? .4f : .9f;
                    if (j && k) {
                        m.indices.insert(m.indices.end(), {v - sides - 2, v - sides - 1, v, v - sides - 2, v, v - 1});
                        m.face_materials.insert(m.face_materials.end(), 2, j > 4 ? heartwood : bark);
                    }
                }
        }
        if (m.empty()) return;
        geom_ops::compute_normals(m);
        m.uvs = {};
        out.meshes.push_back(std::move(m));
    }

    // --- Ground -------------------------------------------------------------

    // Bark mulch over the herbicide strip. Its ragged rim dips below grade.
    void humus() {
        Mesh m;
        m.name = "Mulch ring";
        m.default_part = litter;
        m.default_material = mat_id(B::PineDuffLitter);
        constexpr int grid = 110;
        float extent = std::max(.8f, .52f * reach);
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                Vec3 p{extent * (2.f * i / grid - 1), extent * (2.f * j / grid - 1), 0};
                float edge = length(p) / extent + .30f * fbm(p * 2.6f + offset, 3);
                p.z = lerpf(.030f + .035f * fbm(p * 9 + offset, 4), -.04f, smoothstep(.62f, .92f, edge));
                float wet = .5f + .5f * gradient_noise(p * 3 + offset);
                uint32_t k = vertex(m, p, {}, 2.2f * fbm(p * 8, 3), 0);
                m.vertex_albedo.emplace_back(lerp({.098f, .060f, .034f}, {.050f, .032f, .019f}, wet), .16f);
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
        h.accent_radius = std::max(12.f, reach * 3.6f);
        h.grass_density = 3.2f;
        humus();

        uint32_t tuft = uint32_t(out.prototypes.size());
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("tuft", i));
            auto blades = strands("Grass blades", turf, grass);
            for (int j = 0; j < 70; ++j) {
                Vec2 d = r.disk();
                Vec3 foot{d.x * .11f, d.y * .11f, -.012f};
                float len = r.range(.035f, .070f), w = r.range(.0011f, .0024f), tint = r.range(-.8f, .5f);
                float heading = r.uniform() * kTwoPi, droop = r.range(.2f, .85f);
                Vec3 tip = radial(heading) * (len * droop);
                blades.add_strand({foot, foot + tip * .3f + up * (len * .62f), foot + tip + up * (len * .9f)},
                                  {w, w * .8f, .0002f}, tint);
            }
            Prototype p;
            p.name = "Mown turf";
            p.curves.push_back(std::move(blades));
            prototype(std::move(p));
        }
        for (int i = 0; i < 4200; ++i) {
            Rng r(seed.child("sward", i));
            if (r.chance(1.2f * env.snow_load)) continue;
            float a = r.uniform() * kTwoPi;
            float d = radius * 1.6f + (reach * 1.12f - radius) * std::pow(r.uniform(), .55f);
            Vec3 p = radial(a) * d;
            // Mown turf closes up beyond the mulch and frays past the dripline.
            float cover = smoothstep(.34f * reach, reach * .52f, d) * (1 - .8f * smoothstep(reach * .75f, reach * 1.12f, d));
            float thin = r.uniform();
            if (thin > .02f + cover + .35f * gradient_noise(p * 2.2f) * cover) continue;
            InstanceState st;
            float shade = r.range(.72f, 1.18f);
            st.tint_scale = Vec3{r.range(.85f, 1.35f), 1, r.range(.7f, 1.1f)} * shade;
            float size = r.range(.8f, 1.5f), yaw = r.uniform() * kTwoPi;
            out.instances[tuft + i % 4].add(orient(p, up, radial(yaw), size), st);
        }

        uint32_t chips = uint32_t(out.prototypes.size());
        for (int i = 0; i < 3; ++i) {
            Mesh m;
            m.name = "Bark mulch";
            m.default_part = litter;
            m.default_material = scale;
            m.double_sided = true;
            for (int j = 0; j < 46; ++j) {
                Rng r(seed.child("chip", uint64_t(i * 64 + j)));
                Vec2 d = r.disk();
                Vec3 at{d.x * .16f, d.y * .16f, r.range(.001f, .013f)};
                float heading = r.uniform() * kTwoPi, tip_up = r.range(-.25f, .25f);
                Vec3 along = radial(heading) + up * tip_up;
                Vec3 side = normalize(cross(up + r.unit_sphere() * .4f, along));
                Vec3 thick = normalize(cross(along, side)) * r.range(.002f, .005f);
                along = along * r.range(.010f, .030f);
                side = side * r.range(.004f, .011f);
                float tint = r.range(-1, 1);
                uint32_t v = vertex(m, at - along - side * .6f, {}, tint, 0);
                vertex(m, at - along * .8f + side, {}, tint, 0);
                vertex(m, at + along + side * .7f, {}, tint, 0);
                vertex(m, at + along * .9f - side, {}, tint, 0);
                vertex(m, at + thick, {}, tint, 0);
                for (uint32_t k = 0; k < 4; ++k) m.indices.insert(m.indices.end(), {v + (k + 1) % 4, v + k, v + 4});
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = m.name;
            p.meshes.push_back(std::move(m));
            prototype(std::move(p));
        }
        for (int i = 0; i < 620; ++i) {
            Rng r(seed.child("mulch", i));
            float a = r.uniform() * kTwoPi, d = radius + .40f * reach * std::sqrt(r.uniform());
            Vec3 p = radial(a) * d;
            float edge = d / std::max(.8f, .52f * reach) + .30f * fbm(p * 2.6f + offset, 3);
            if (edge > .80f) continue;
            p.z = .028f + .035f * fbm(p * 9 + offset, 4);
            InstanceState st;
            st.tint_scale = Vec3{r.range(.55f, 1.25f), .72f, .56f};
            float size = r.range(.8f, 1.3f), yaw = r.uniform() * kTwoPi;
            out.instances[chips + i % 3].add(orient(p, up, radial(yaw), size), st);
        }

        uint32_t drift = uint32_t(out.prototypes.size());
        for (int i = 0; i < 5; ++i) {
            Seed key = seed.child("litter", i);
            Prototype p;
            p.name = "Fallen apple leaves";
            Mesh m;
            m.name = p.name;
            m.default_part = litter;
            m.double_sided = true;
            auto sticks = strands("Shed twigs", periderm, litter);
            for (int j = 0; j < 9; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk();
                Vec3 base{d.x * .17f, d.y * .17f, r.range(.004f, .022f)};
                float size = r.range(.05f, .08f);
                Vec3 facing = up + r.unit_sphere() * .3f;
                bool fresh = r.chance(.10f + .75f * autumn);
                MaterialId mat = fresh ? leaf[r.range_int(0, 3)] : mould;
                oval_leaf(m, key.child("leaf", j), base, radial(r.uniform() * kTwoPi), facing, size, mat, true);
                if (j % 4 == 0) {
                    float heading = r.uniform() * kTwoPi, span = r.range(.04f, .11f);
                    Vec3 dir = radial(heading) * span;
                    sticks.add_strand({base, base + dir * .5f + up * .004f, base + dir}, {.0024f, .002f, .0012f});
                }
            }
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(sticks));
            prototype(std::move(p));
        }
        for (int i = 0; i < int(260 + 900 * autumn); ++i) {
            Rng r(seed.child("drift", i));
            float a = r.uniform() * kTwoPi;
            float d = radius * 1.2f + reach * 1.15f * std::pow(r.uniform(), .72f);
            // Wind scatters the outer leaves, so the carpet has no clean rim.
            float thin = r.uniform();
            if (thin < smoothstep(.35f, 1.1f, d / reach + .45f * gradient_noise(radial(a) * (d * 2) + offset))) continue;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.55f, 1.2f));
            float size = r.range(.85f, 1.15f), yaw = r.uniform() * kTwoPi;
            out.instances[drift + i % 5].add(orient(radial(a) * d + up * .003f, up, radial(yaw), size), st);
        }
    }

    void grow() {
        for (int i = 0; i < spray_types; ++i) spray(i);
        plates();
        frame();
        size_t first = size_t(bole_top);
        colonise(.115f, .20f, .45f, up * .22f, first);
        thicken(.0036f);
        relax();
        timber();
        dress();
        wounds();
        fruiting();
        ground();
        TubeGraph skeleton;
        skeleton.name = "Malus domestica";
        for (auto& w : wood)
            skeleton.add_node({w.p, w.r, w.parent, bark, w.order ? limbs : trunk, w.order, env.age});
        out.skeletons.push_back(std::move(skeleton));
        std::erase_if(out.instances, [](const InstanceGroup& g) { return g.transforms.empty(); });
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 820 * kPi * radius * radius * height * .95;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "apple_orchard_tree";
    out.category = "vegetation.tree";
    AppleTree(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("apple_orchard_tree", "vegetation.tree", "Pruned open-center orchard apple (Malus domestica) bearing red fruit", generate)
