#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr int spray_types = 9;
constexpr int root_count = 6;
constexpr int plate_types = 6;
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

// Leaflet pairs along one axis. Large leaflets get a shouldered outline,
// small ones on doubly divided leaves reduce to folded lozenges.
void pinna(Mesh& m, CurveSet& ribs, Rng& r, Vec3 base, Vec3 axis, Vec3 facing, float len, int pairs, float leaflet,
           MaterialId mat, float tint, bool shed) {
    axis = normalize(axis);
    Vec3 side = normalize(cross(facing, axis));
    Vec3 n = cross(axis, side);
    float bow = r.range(-.36f, -.06f), sway = r.range(-.14f, .14f), shut = r.range(.05f, .55f);
    auto spine = [&](float t) { return base + (axis * t + n * (bow * t * t) + side * (sway * t * t)) * len; };
    ribs.add_strand({spine(0), spine(.35f), spine(.7f), spine(1)}, {.0008f, .0007f, .0005f, .0003f}, tint);
    bool fine = leaflet < .024f;
    for (int i = 0; i < 2 * pairs; ++i) {
        float t = lerpf(.14f, .99f, (i / 2 + .3f * (i % 2)) / pairs);
        float drop = r.uniform();
        if (drop < .04f) continue;
        float sign = i % 2 ? 1.f : -1.f;
        float ahead = r.range(.22f, .52f) + .5f * t, lift = shut + r.range(-.22f, .22f);
        Vec3 dir = normalize(side * sign + axis * ahead + n * lift);
        Vec3 across = normalize(cross(n + side * (-sign * lift), dir));
        float size = leaflet * r.range(.86f, 1.12f) * (1 - .35f * t * t), wide = size * (fine ? .21f : .175f);
        Vec3 at = spine(t);
        float shade = tint + r.range(-.22f, .22f), height = shed ? .01f : 1.f;
        uint32_t v = vertex(m, at, {.5f, 0}, shade, height);
        auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
            m.indices.insert(m.indices.end(), {v + a, v + b, v + c});
            m.face_materials.push_back(mat);
        };
        if (fine) {
            vertex(m, at + dir * (size * .5f) + across * wide, {1, .5f}, shade, height);
            vertex(m, at + dir * size, {.5f, 1}, shade, height);
            vertex(m, at + dir * (size * .5f) - across * wide, {0, .5f}, shade, height);
            face(0, 1, 2);
            face(0, 2, 3);
            continue;
        }
        Vec3 dip = n * (-.05f * size);
        vertex(m, at + dir * (size * .24f) + across * wide, {1, .25f}, shade, height);
        vertex(m, at + dir * (size * .74f) + across * (wide * .92f) + dip, {1, .75f}, shade, height);
        vertex(m, at + dir * size + dip * 2, {.5f, 1}, shade, height);
        vertex(m, at + dir * (size * .74f) - across * (wide * .92f) + dip, {0, .75f}, shade, height);
        vertex(m, at + dir * (size * .24f) - across * wide, {0, .25f}, shade, height);
        face(0, 1, 5);
        face(1, 2, 5);
        face(2, 4, 5);
        face(2, 3, 4);
    }
}

// Old spurs bear once-divided leaves and vigorous shoots twice-divided ones.
void frond(Mesh& m, CurveSet& ribs, Seed key, Vec3 base, Vec3 axis, Vec3 facing, float size, bool twice,
           MaterialId mat, bool shed) {
    Rng r(key);
    float tint = r.range(-.7f, .7f);
    if (!twice) {
        int pairs = r.range_int(10, 13);
        float leaflet = r.range(.031f, .040f);
        pinna(m, ribs, r, base, axis, facing, size, pairs, leaflet, mat, tint, shed);
        return;
    }
    axis = normalize(axis);
    Vec3 side = normalize(cross(facing, axis));
    Vec3 n = cross(axis, side);
    float bow = r.range(-.4f, -.1f);
    auto spine = [&](float t) { return base + (axis * t + n * (bow * t * t)) * size; };
    ribs.add_strand({spine(0), spine(.35f), spine(.7f), spine(1)}, {.0011f, .001f, .0008f, .0005f}, tint);
    int pairs = r.range_int(4, 6);
    for (int i = 0; i < 2 * pairs; ++i) {
        float t = lerpf(.28f, .98f, float(i / 2) / (pairs - 1));
        float sign = i % 2 ? 1.f : -1.f, ahead = r.range(.35f, .8f), lift = r.range(-.15f, .3f);
        float len = size * r.range(.40f, .52f) * (1 - .25f * t);
        Vec3 dir = side * sign + axis * ahead + n * lift;
        Vec3 face = n + side * r.range(-.3f, .3f);
        int count = r.range_int(7, 9);
        float leaflet = r.range(.018f, .0225f);
        pinna(m, ribs, r, spine(t), dir, face, len, count, leaflet, mat, tint, shed);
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

struct Honeylocust {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Plated bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId twig = out.register_part("Zigzag twigs", "tree.twig");
    PartId foliage = out.register_part("Pinnate leaves", "tree.foliage");
    PartId flake = out.register_part("Lifting bark plates", "tree.bark");
    PartId fruit = out.register_part("Twisted pods", "tree.fruit");
    PartId litter = out.register_part("Leaflet and pod litter", "ground.litter");
    PartId grass = out.register_part("Shade grass", "ground.grass");
    MaterialId bark, scale, periderm, vein, pod, mould, turf;
    std::array<MaterialId, 5> leaf;
    float height, radius, reach, base_z, fork_z, phase, autumn, spring, retention;
    Vec3 lean, offset;
    std::vector<Wood> wood;
    uint32_t plate_base = 0;

    Honeylocust(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        float h = r.range(16.f, 18.4f) * (.72f + .43f * env.age);
        height = clampf(params.get_float("height", h), 5, 40);
        float dbh = r.range(.027f, .031f) * height * (.72f + .43f * env.age);
        radius = .5f * clampf(params.get_float("dbh", dbh), .1f, 1.6f);
        fork_z = height * r.range(.15f, .185f);
        reach = .5f * params.get_float("spread", height * r.range(.86f, .96f));
        base_z = height * r.range(.29f, .33f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase) * height * (r.range(.008f, .024f) + .07f * env.wind_damage);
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
        m.name = "Honeylocust plated bark";
        m.reflectance = spectrum({.112f, .097f, .080f}, .162f);
        m.roughness = .93f;
        m.ior = 1.38f;
        m.bump_strength = .62f;
        m.bump_scale = 130;
        m.weathering_tint = {.026f, .024f, .019f};
        m.density_kg_m3 = 600;
        m.combustibility = .46f;
        bark = lib.register_material(m);
        m.name = "Honeylocust twig periderm";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = spectrum({.074f, .050f, .032f}, .20f);
        m.bump_strength = .2f;
        periderm = lib.register_material(m);
        m.name = "Honeylocust bark plate";
        m.micro_detail = MicroDetailType::BarkFissure;
        m.reflectance = spectrum({.124f, .106f, .088f}, .175f);
        m.roughness = .82f;
        m.bump_strength = .3f;
        m.bump_scale = 210;
        scale = lib.register_material(m);

        auto f = lib.get(mat_id(B::PonderosaNeedleLive));
        f.roughness = .76f;
        f.roughness_variation = .10f;
        f.coat_weight = .02f;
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
        // Leaflets turn an even clear yellow and drop early.
        struct Hue {
            const char* name;
            Vec3 green, young, fall;
            float nir;
        };
        const std::array<Hue, 5> hues{{{"Locust sun leaflet", {.038f, .100f, .007f}, {.118f, .195f, .026f}, {.520f, .360f, .026f}, .50f},
                                       {"Locust shade leaflet", {.028f, .080f, .007f}, {.094f, .172f, .024f}, {.430f, .315f, .028f}, .51f},
                                       {"Locust new leaflet", {.064f, .134f, .009f}, {.150f, .220f, .030f}, {.590f, .430f, .036f}, .49f},
                                       {"Locust bright leaflet", {.050f, .114f, .008f}, {.132f, .205f, .027f}, {.480f, .300f, .024f}, .49f},
                                       {"Locust inner leaflet", {.031f, .088f, .008f}, {.100f, .180f, .026f}, {.270f, .260f, .028f}, .51f}}};
        for (size_t i = 0; i < hues.size(); ++i) {
            const Hue& h = hues[i];
            Vec3 c = lerp(lerp(h.green, h.young, spring), h.fall, autumn);
            Vec3 through = c * lerp({.66f, .92f, .50f}, {1.05f, .92f, .52f}, autumn);
            leaf[i] = pigment(h.name, c, through, lerpf(h.nir, .46f, autumn), lerpf(.41f, .38f, autumn));
        }
        vein = pigment("Locust rachis", lerp({.120f, .150f, .045f}, {.30f, .095f, .035f}, autumn),
                       {.05f, .06f, .015f}, .45f, .25f);
        f.roughness = .88f;
        f.coat_weight = .02f;
        mould = pigment("Locust leaf litter", {.190f, .120f, .040f}, {.050f, .030f, .010f}, .27f, .10f);

        auto hull = lib.get(mat_id(B::PineCone));
        hull.name = "Leathery pod";
        hull.micro_detail = MicroDetailType::WoodGrain;
        hull.reflectance = spectrum({.050f, .024f, .014f}, .20f);
        hull.roughness = .46f;
        hull.coat_weight = .12f;
        hull.coat_roughness = .32f;
        hull.bump_strength = .12f;
        pod = lib.register_material(hull);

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
        float shoulder = .30f + .70f * smoothstep(-.05f, .58f, t);
        return reach * shoulder * std::pow(1 - std::pow(t, 3.3f), .60f);
    }

    Vec3 axis_at(float z) const {
        float t = z / height;
        return up * z + lean * (t * t) + Vec3{gradient_noise(up * (z * .23f) + offset), gradient_noise(up * (z * .23f) - offset), 0}
               * (.45f * smoothstep(0, .35f, t));
    }

    int bole_top = 0;

    int node(Vec3 p, int parent, uint8_t order) {
        wood.push_back({p, parent, order});
        return int(wood.size()) - 1;
    }

    // The short bole divides into a handful of arching scaffolds. Each keeps
    // climbing outward and forks again, which opens the crown into a vase.
    void frame() {
        constexpr float step = .24f;
        int tip = -1;
        for (float z = -.45f; z < fork_z; z += step) tip = node(axis_at(z), tip, 0);
        bole_top = tip;
        int scaffolds = 5;
        for (int i = 0; i <= scaffolds; ++i) {
            Seed key = seed.child("scaffold", i);
            Rng r(key);
            bool leader = i == scaffolds;
            Vec3 dir = radial(phase + kTwoPi * i / scaffolds + r.range(-.32f, .32f));
            Vec3 across = cross(up, dir);
            float run = reach * (leader ? r.range(.10f, .22f) : r.range(.56f, .74f));
            float top = height * (leader ? .84f : r.range(.66f, .80f));
            int from = std::max(0, bole_top - (leader ? 0 : r.range_int(0, 4)));
            Vec3 origin = wood[from].p;
            float bend = r.range(-.22f, .22f), wave = r.uniform() * kTwoPi;
            int count = int(std::hypot(run, top - origin.z) / .26f), prev = from;
            std::vector<int> spine;
            for (int j = 1; j <= count; ++j) {
                float s = float(j) / count;
                float outward = run * (.42f * s + .58f * s * s);
                Vec3 p = origin + dir * outward + across * (run * bend * s * s + .16f * std::sin(6.5f * s + wave) * smoothstep(0, .3f, s));
                p.z = lerpf(origin.z, top, s * (1.18f - .18f * s));
                prev = node(p, prev, leader ? 0 : 1);
                spine.push_back(prev);
            }
            // Secondary limbs alternate sides and reach for the open flank.
            for (int j = int(count * .30f), k = 0; j < count - 2; j += r.range_int(5, 9), ++k) {
                float sign = k % 2 ? 1.f : -1.f;
                float side = r.range(.75f, 1.25f), ahead = r.range(.25f, .9f), rise = r.range(.35f, .95f);
                Vec3 heading = normalize(dir * ahead + across * (sign * side) + up * rise);
                int limb = spine[j], length_n = r.range_int(6, 11);
                Vec3 p = wood[limb].p;
                for (int q = 0; q < length_n; ++q) {
                    p += normalize(heading + up * (.05f * q)) * .27f;
                    limb = node(p, limb, 2);
                }
            }
        }
    }

    std::vector<Vec3> light_sites() const {
        Rng r(seed.child("light"));
        std::vector<Vec3> sites;
        int wanted = int(3300 * std::pow(height / 17, 2.f) * reach / (.45f * height));
        for (int guard = 0; int(sites.size()) < wanted && guard < wanted * 40; ++guard) {
            float t = r.range(-.02f, 1);
            float angle = r.uniform() * kTwoPi;
            float depth = std::pow(r.uniform(), t > .60f ? .52f : .34f);
            float keep = r.uniform();
            float z = lerpf(base_z, height, t);
            Vec3 dir = radial(angle);
            float lobe = 1 + .80f * gradient_noise(dir * 1.7f + up * (z * .27f) + offset)
                           + .45f * gradient_noise(dir * 3.6f + up * (z * .58f) - offset);
            float edge = profile(std::max(.004f, t)) * lobe;
            // Large radii get proportionally more sites per unit of height.
            if (keep > edge / (1.25f * reach)) continue;
            Vec3 p = axis_at(z) + dir * (edge * depth);
            // Voids between the boughs admit sky and deep shadow.
            if (gradient_noise(p * Vec3{.38f, .38f, .85f} + offset) + .45f * gradient_noise(p * Vec3{.8f, .8f, 1.5f} - offset) < .02f) continue;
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
        // The bole keeps its girth up to the crotch, and each fork swells where
        // the limbs fuse instead of stepping down at once.
        for (size_t i = 0; i < wood.size(); ++i) {
            auto& w = wood[i];
            if (int(i) <= bole_top) w.r = std::max(w.r, radius * lerpf(1.04f, .84f, saturate(w.p.z / fork_z)));
            else if (wood[w.parent].r > .05f) w.r = std::max(w.r, .80f * std::min(wood[w.parent].r, 3.2f * w.r));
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
            if (w.order) w.p += turbulence(w.p * 1.35f + offset) * .085f - up * (.09f * env.snow_load);
    }

    // --- Bark ---------------------------------------------------------------

    // Long firm plates separate along vertical fissures and curl outward at
    // their edges. Young limbs stay smooth, dotted with pale lenticels.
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
            float mature = smoothstep(.035f, .19f, r);
            if (part == trunk) {
                float flare = 1 - smoothstep(-.2f, 1.35f, p.z);
                Vec3 h = flat(m.normals[i]);
                float lobe = 0;
                for (int j = 0; j < root_count; ++j)
                    lobe += std::pow(saturate(dot(h, radial(root_angle(j)))), 16.f);
                p += h * (r * flare * flare * (.10f + .38f * lobe));
            }
            Vec3 q = dir * (r * 17) + up * (uv.y * 3.7f) + shift;
            q += turbulence(q * Vec3{.8f, .8f, 1.6f}) * .34f;
            Vec2 cell = worley_noise(q);
            float seam = cell.y - cell.x + .10f * gradient_noise(q * Vec3{2.6f, 2.6f, 1.2f});
            float crest = smoothstep(.02f, .30f, seam);
            float rim = smoothstep(.62f, .16f, seam) * crest;
            float slab = gradient_noise(q * .45f + Vec3{4, 9, 1});
            float grain = gradient_noise(dir * (r * 95) + up * (uv.y * 13) + shift);
            float relief = crest * (.60f + .45f * rim + .60f * slab) - .55f + .14f * grain;
            p += m.normals[i] * (std::min(.0125f, r * .06f) * mature * relief);

            float dash = gradient_noise(dir * (r * 34) + up * (uv.y * 210) + shift);
            float lenticel = smoothstep(.22f, .42f, dash) * (1 - mature);
            float damp = 1 - smoothstep(.1f, 1.7f, p.z);
            float lichen = smoothstep(.12f, .42f, fbm(p * 3.1f + shift, 3) + .10f * crest) * (.30f + .4f * damp);
            Vec3 plate = lerp({.078f, .066f, .054f}, {.142f, .126f, .108f}, saturate(.45f + 1.3f * slab + .4f * grain));
            plate = lerp(plate, {.185f, .166f, .142f}, .5f * rim);
            Vec3 color = lerp({.044f, .026f, .016f}, plate, smoothstep(.15f, .75f, crest));
            Vec3 young = lerp({.082f, .064f, .046f}, {.190f, .160f, .128f}, lenticel);
            color = lerp(young, color, mature);
            color = lerp(color, {.092f, .112f, .062f}, lichen * (.10f + .4f * env.moisture));
            m.vertex_albedo.emplace_back(color, lerpf(.10f, .180f, crest));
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
        const float bulk = std::max(1.f, height / 20);
        float widest = 0;
        for (size_t i = 0; i + 1 < n.size(); ++i) {
            Vec3 a = n[i ? i - 1 : 0].pos, b = n[i].pos, c = n[i + 1].pos, d = n[std::min(i + 2, n.size() - 1)].pos;
            float r = n[i].radius;
            widest = std::max(widest, r);
            float pitch = bulk * (part == trunk ? (b.z < 3.2f ? .017f : b.z < 9 ? .030f : .048f) : clampf(r * .55f, .030f, .085f));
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
        opts.radial_segments_base = std::clamp(int(kTwoPi * widest / (bulk * (part == trunk ? .0115f : .0135f))), 9, 210);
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
            m.name = "Lifting bark plate";
            m.default_part = flake;
            m.default_material = scale;
            m.double_sided = true;
            float curl = r.range(.25f, .60f), roll = r.range(.06f, .24f), aspect = r.range(.26f, .46f);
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
            if (a.z < -.05f) continue;
            Vec3 n = cross(b - a, c - a);
            float area = .5f * length(n);
            Rng r(key.child("flake", i));
            // The bare lower bole shows the plates best and grows the largest.
            float density = 130 * (.35f + .65f * env.age) * (1 - .55f * smoothstep(3, 11, a.z));
            if (!r.chance(area * density)) continue;
            n = normalize(n);
            Vec3 axis = tangent_axis(along, n) + r.unit_sphere() * .10f;
            Vec3 tilt = n + r.unit_sphere() * .06f;
            InstanceState st;
            st.instance_id = uint32_t(key.child(i).value);
            float tone = r.range(.62f, 1.35f);
            st.tint_scale = Vec3{tone * r.range(.98f, 1.12f), tone, tone};
            float size = r.range(.07f, .17f) * std::min(1.f, .55f + 2 * widest);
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
                p.z = start * std::exp(-5.2f * t) - .10f * t - width * .62f * smoothstep(.1f, .5f, t);
                path.add_node({p, width * (1 - .80f * t), j - 1, bark, roots, 1, env.age});
            }
            limb_mesh(path, roots, key);
        }
    }

    // --- Foliage ------------------------------------------------------------

    // Local +Z follows the shoot and +X faces the light. Sprays spread
    // into flat tiers with a slight droop.
    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Locust spray " + std::to_string(variant);
        auto stems = strands("Shoots", periderm, twig, Type::RoundBSpline);
        auto petioles = strands("Petioles", vein, foliage);
        Mesh leaves;
        leaves.name = "Pinnate leaves";
        leaves.default_part = foliage;
        leaves.double_sided = true;
        // Three quarters of the leaves share the palette of the shoot.
        MaterialId dominant = leaf[std::array{0, 1, 3, 0, 2, 4, 0, 1, 2}[variant]];
        auto shoot = [&](Seed s, Vec3 base, Vec3 axis, float len, float thick, int count, float bare) {
            Rng b(s);
            Vec3 side = normalize(cross(Vec3{1, 0, 0}, axis));
            std::vector<Vec3> pts{base};
            std::vector<float> radii{thick};
            for (int i = 1; i <= count; ++i) {
                float t = float(i) / count, sign = i % 2 ? 1.f : -1.f;
                Vec3 wobble = b.unit_sphere() * .10f;
                Vec3 dir = normalize(axis + side * (.30f * sign) - Vec3{.45f * t * t, 0, 0} + wobble);
                Vec3 at = pts.back() + dir * (len / count);
                pts.push_back(at);
                radii.push_back(lerpf(thick, .0016f, t));
                if (t < bare) continue;
                int whorl = i == count ? 2 : b.chance(.42f) ? 2 : 1;
                for (int k = 0; k < whorl; ++k) {
                    Seed bud = s.child("bud", i * 8 + k);
                    Rng l(bud);
                    if (!l.chance(retention)) continue;
                    float spread = k ? -sign : sign;
                    float forward = l.range(.30f, 1.1f), lift = l.range(-.15f, .45f), out_side = l.range(.65f, 1.05f);
                    Vec3 hang = normalize(dir * forward + side * (spread * out_side) + Vec3{lift, 0, 0});
                    Vec3 facing = Vec3{1, 0, 0} + l.unit_sphere() * .34f;
                    bool twice = l.chance(.10f + .45f * t);
                    float size = (twice ? l.range(.19f, .27f) : l.range(.15f, .22f)) * (1 - .3f * spring);
                    MaterialId mat = l.chance(.74f) ? dominant : leaf[l.range_int(0, 4)];
                    frond(leaves, petioles, bud, at, hang, facing, size, twice, mat, false);
                }
            }
            stems.add_strand(pts, radii, b.range(-.4f, .4f));
            return pts;
        };
        float len = r.range(.66f, .92f);
        auto main = shoot(key.child("axis"), {}, normalize(Vec3{.12f, 0, 1}), len, .0046f, 8, .20f);
        for (int j = 0; j < 4; ++j) {
            Rng f(key.child("fork", j));
            float sign = j % 2 ? 1.f : -1.f;
            float lift = f.range(-.12f, .42f), side = f.range(.62f, 1.05f), ahead = f.range(.45f, .95f);
            float l = len * f.range(.36f, .56f);
            shoot(key.child("lateral", j), main[1 + j + j / 2], normalize(Vec3{lift, sign * side, ahead}),
                  l, .0026f, 4, .10f);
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
            int count = tip ? 2 : r.chance(.45f + .35f * sun) ? 1 : 0;
            for (int k = 0; k < count; ++k) {
                Seed ks = key.child("shoot", k);
                Rng q(ks);
                float damage = .4f * env.wind_damage + env.burn_severity * (1.05f - .45f * w.p.z / height);
                if (q.chance(damage)) continue;
                Vec3 spread = q.unit_sphere();
                float bend = k ? .85f : .38f;
                Vec3 dir = along * (tip ? 1.f : .45f) + spread * bend + out_dir * .38f + up * q.range(-.20f, .25f);
                Vec3 face = up + out_dir * .25f + q.unit_sphere() * .28f;
                float bright = q.range(.80f, 1.16f) * (.50f + .58f * sun);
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

    // Flat pod with a swollen seed line, coiled along its length.
    void pods(int variant) {
        Rng r(seed.child("pod", uint64_t(variant)));
        Mesh m;
        m.name = "Twisted pod";
        m.default_part = fruit;
        m.default_material = pod;
        m.double_sided = true;
        float len = r.range(.21f, .33f), wide = r.range(.012f, .016f);
        float hand = r.chance(.5f) ? 1.f : -1.f;
        float coil = hand * r.range(2.2f, 5.6f), arc = r.range(.12f, .34f);
        constexpr int rows = 26;
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            Vec3 mid{arc * len * std::sin(kPi * t), .10f * len * std::sin(5 * t + variant), -len * t - .02f};
            Vec3 across = radial(coil * t);
            Vec3 face = cross(up, across);
            float w = wide * std::pow(std::sin(kPi * clampf(.04f + .93f * t, 0, 1)), .34f);
            float bulge = .0028f + .0016f * std::sin(t * 62);
            for (int k = 0; k <= 6; ++k) {
                float a = kTwoPi * k / 6;
                uint32_t v = vertex(m, mid + across * (w * std::cos(a)) + face * (bulge * std::sin(a)), {k / 6.f, t},
                                    k == 1 || k == 2 ? .7f * std::sin(t * 62) : 0);
                if (i && k) m.indices.insert(m.indices.end(), {v - 8, v - 1, v, v - 8, v, v - 7});
            }
        }
        geom_ops::compute_normals(m);
        auto stalk = strands("Pod stalk", periderm, fruit, Type::RoundBSpline);
        stalk.add_strand({Vec3{0, 0, .02f}, Vec3{0, 0, 0}, Vec3{0, 0, -.03f}}, {.0012f, .0012f, .0015f});
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stalk));
        prototype(std::move(p));
    }

    // Pods ripen by late summer and persist into winter, then litter the turf.
    void fruiting() {
        uint32_t first = uint32_t(out.prototypes.size());
        for (int i = 0; i < 5; ++i) pods(i);
        float crop = smoothstep(.42f, .52f, env.season) + 1 - smoothstep(.05f, .22f, env.season);
        for (size_t i = 0; i < wood.size(); ++i) {
            const auto& w = wood[i];
            if (!w.order || w.tips > 3) continue;
            Seed key = seed.child("fruit", i);
            Rng r(key);
            // Pods hang in bunches on a few heavily laden limbs.
            float laden = smoothstep(-.05f, .4f, gradient_noise(w.p * .45f + offset * 2));
            if (!r.chance(.62f * crop * laden * smoothstep(.25f, .55f, env.age + .1f))) continue;
            int count = r.range_int(1, 4);
            for (int k = 0; k < count; ++k) {
                Vec3 off = r.unit_sphere() * .09f;
                Vec3 axis = up + r.unit_sphere() * .28f;
                Vec3 across = r.unit_sphere();
                InstanceState st;
                st.instance_id = uint32_t(key.child(k).value);
                float tone = r.range(.75f, 1.5f);
                st.tint_scale = Vec3{tone, tone * r.range(.9f, 1.2f), tone};
                float size = r.range(.82f, 1.2f);
                out.instances[first + r.range_int(0, 4)].add(orient(w.p + off, axis, across, size), st);
            }
        }
        for (int i = 0; i < 80; ++i) {
            Rng r(seed.child("fallen pod", i));
            float a = r.uniform() * kTwoPi, d = reach * std::pow(r.uniform(), .6f);
            if (d < 2 * radius) continue;
            Vec3 axis = radial(r.uniform() * kTwoPi) + up * .05f;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.7f, 1.4f));
            out.instances[first + i % 5].add(orient(radial(a) * d + up * .018f, axis, up, r.range(.8f, 1.15f)), st);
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
            p.name = "Fallen locust leaves";
            Mesh m;
            m.name = p.name;
            m.default_part = litter;
            m.double_sided = true;
            auto sticks = strands("Shed twigs", periderm, litter);
            for (int j = 0; j < 9; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk();
                Vec3 base{d.x * .30f, d.y * .30f, r.range(.004f, .022f)};
                float size = r.range(.10f, .16f);
                Vec3 facing = up + r.unit_sphere() * .3f;
                bool fresh = r.chance(.10f + .75f * autumn);
                MaterialId mat = fresh ? leaf[r.range_int(0, 3)] : mould;
                Vec3 dir = radial(r.uniform() * kTwoPi);
                frond(m, sticks, key.child("leaf", j), base, dir, facing, size, false, mat, true);
                if (j % 4 == 0) {
                    float heading = r.uniform() * kTwoPi, span = r.range(.05f, .16f);
                    Vec3 stick = radial(heading) * span;
                    sticks.add_strand({base, base + stick * .5f + up * .004f, base + stick}, {.0024f, .002f, .0012f});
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
        plates();
        frame();
        size_t first = size_t(bole_top);
        colonise(.27f, .52f, .50f, up * .10f, first);
        thicken(.0052f);
        relax();
        timber();
        dress();
        fruiting();
        ground();
        TubeGraph skeleton;
        skeleton.name = "Gleditsia triacanthos";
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
    out.asset_name = "honeylocust";
    out.category = "vegetation.tree";
    Honeylocust(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("honeylocust", "vegetation.tree", "Open-grown honeylocust (Gleditsia triacanthos) with feathery foliage and twisted pods", generate)
