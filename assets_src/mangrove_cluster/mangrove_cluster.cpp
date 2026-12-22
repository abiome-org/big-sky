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
constexpr float golden = 2.39996323f;
constexpr int shoot_kinds = 9;
constexpr float tide = -.075f; // Still water level; the mud flat averages z = 0

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
float sq(float x) { return x * x; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mesh sheet(const char* name, MaterialId mat, PartId part, bool two_sided = true) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    m.double_sided = two_sided;
    return m;
}

uint32_t vertex(Mesh& m, Vec3 p, Vec3 n, Vec2 uv, Vec4 albedo, float jitter, float ao, float height = 6) {
    uint32_t id = uint32_t(m.positions.size());
    m.positions.push_back(p);
    m.normals.push_back(n);
    m.uvs.push_back(uv);
    m.vertex_albedo.push_back(albedo);
    SurfaceAttrs a;
    a.color_jitter = jitter;
    a.ao = ao;
    a.sky_exposure = .45f + .5f * std::abs(n.z);
    a.height_above_ground = height;
    m.attrs.push_back(a);
    return id;
}

void tri(Mesh& m, uint32_t a, uint32_t b, uint32_t c) {
    Vec3 face = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
    if (dot(face, m.normals[a] + m.normals[b] + m.normals[c]) < 0)
        std::swap(b, c);
    m.indices.insert(m.indices.end(), {a, b, c});
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    tri(m, a, b, c);
    tri(m, a, c, d);
}

// Thick elliptic blade: blunt apex, slightly revolute margins, raised midrib.
void leaf(Mesh& m, Vec3 foot, Vec3 dir, Vec3 face, float len, float width, float fold, float bow, Vec4 color,
          float jitter) {
    constexpr int segments = 5;
    constexpr float outline[segments + 1] = {.05f, .69f, .99f, .95f, .66f, .07f};
    Vec3 p = foot, d = normalize(dir);
    uint32_t last[4]{};
    for (int j = 0; j <= segments; ++j) {
        float t = float(j) / segments;
        Vec3 side = normalize(cross(face, d));
        face = cross(d, side);
        float w = width * outline[j];
        float c = std::cos(fold), s = std::sin(fold);
        Vec3 nl = normalize(face * c - side * s), nr = normalize(face * c + side * s);
        Vec4 rib = color * .72f + Vec4{.15f, .17f, .05f, .5f} * .28f;
        uint32_t v[4] = {vertex(m, p + (side * c + face * s) * w, nl, {1, t}, color, jitter, 1),
                         vertex(m, p, nl, {.5f, t}, rib, jitter, .9f), vertex(m, p, nr, {.5f, t}, rib, jitter, .9f),
                         vertex(m, p + (face * s - side * c) * w, nr, {0, t}, color, jitter, 1)};
        if (j) {
            quad(m, last[0], last[1], v[1], v[0]);
            quad(m, last[2], last[3], v[3], v[2]);
        }
        std::copy(v, v + 4, last);
        d = normalize(d - face * (bow / segments));
        p += d * (len / segments);
    }
}

// Round sweep through explicit points, used for propagules and petioles.
template <class Radius, class Color>
void rod(Mesh& m, const std::vector<Vec3>& path, int sides, Radius&& radius, Color&& color, float height = 6) {
    uint32_t base = uint32_t(m.positions.size());
    int n = int(path.size());
    for (int j = 0; j < n; ++j) {
        float t = float(j) / (n - 1);
        Basis b = Basis::from_normal(path[std::min(j + 1, n - 1)] - path[std::max(j - 1, 0)]);
        for (int i = 0; i < sides; ++i) {
            Vec3 v = b.to_world(radial(kTwoPi * i / sides));
            vertex(m, path[j] + v * radius(t), v, {float(i) / sides, t}, color(t), .2f * v.z, .95f, height);
        }
    }
    for (int j = 0; j + 1 < n; ++j)
        for (int i = 0; i < sides; ++i) {
            uint32_t a = base + j * sides + i, b = base + j * sides + (i + 1) % sides;
            quad(m, a, b, b + sides, a + sides);
        }
}

struct Mangrove {
    AssetGeometry& out;
    Seed seed;
    const AssetParams& params;
    const EnvState& env;
    TubeGraph tree;
    PartId trunk = out.register_part("Stems", "tree.trunk");
    PartId prop = out.register_part("Stilt roots", "tree.root");
    PartId aerial = out.register_part("Descending aerial roots", "tree.root");
    PartId limb = out.register_part("Boughs", "tree.branch");
    PartId twig = out.register_part("Scarred twigs", "tree.twig");
    PartId foliage = out.register_part("Leaf rosettes", "tree.foliage");
    PartId fruit = out.register_part("Viviparous propagules", "tree.fruit");
    PartId shell = out.register_part("Mangrove oysters", "fauna.oyster");
    PartId mud = out.register_part("Tidal mud", "ground.mud");
    PartId water = out.register_part("Tidal shallows", "water.tidal");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId sprout = out.register_part("Rooted seedlings", "vegetation.seedling");
    MaterialId bark, green, stem, pod, oyster, ooze, shallows;
    std::array<uint32_t, shoot_kinds> shoot_id{};
    uint32_t pod_id = 0, oyster_id = 0;
    float height, spread, phase;
    std::vector<Vec4> anchors; // Points on submerged root surfaces for encrusting shells

    Mangrove(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), params(params), env(env) {
        Rng r(seed.child("habit"));
        float natural = r.range(6.7f, 7.9f) * (.61f + .6f * env.age);
        float ratio = r.range(.53f, .58f);
        phase = r.uniform() * kTwoPi;
        height = clampf(params.get_float("height", natural), 3, 14);
        spread = clampf(params.get_float("spread", 2 * ratio * height), 2.5f, 16) * .5f;
        tree.name = "Rhizophora mangle";

        auto material = [&](B base, const char* name, Vec3 color, float nir, float rough, float bump, float scale) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = color * .55f;
            return m;
        };
        auto add = [&](PhysicalMaterial m) { return out.custom_materials.register_material(std::move(m)); };
        auto m = material(B::PonderosaBarkOuter, "Red mangrove bark", {.16f, .093f, .062f}, .29f, .82f, .3f, 88);
        m.density_kg_m3 = 1050;
        m.moisture_darkening = .5f;
        bark = add(m);
        m = material(B::LiveGrass, "Rhizophora leaf", {.03f, .061f, .015f}, .47f, .3f, .035f, 120);
        m.transmittance = Spectrum12::from_rgb_and_nir({.016f, .041f, .003f}, .33f);
        m.coat_weight = .4f;
        m.coat_roughness = .17f;
        m.weathering_tint = {.055f, .058f, .025f};
        green = add(m);
        m = material(B::DefaultNeutral, "Leaf-scarred shoot", {.11f, .072f, .04f}, .36f, .66f, .08f, 140);
        m.micro_detail = MicroDetailType::WoodGrain;
        stem = add(m);
        m = material(B::DefaultNeutral, "Propagule", {.085f, .098f, .028f}, .42f, .4f, .06f, 240);
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.coat_weight = .22f;
        pod = add(m);
        oyster = add(material(B::LimeMortar, "Oyster shell", {.235f, .22f, .195f}, .3f, .8f, .3f, 150));
        m = material(B::DampSoil, "Tidal ooze", {.046f, .035f, .025f}, .07f, .5f, .3f, 40);
        m.coat_weight = .28f;
        m.coat_roughness = .3f;
        ooze = add(m);
        m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "Tannin-stained shallows";
        m.transmittance = Spectrum12::from_rgb_and_nir({.31f, .22f, .085f}, .03f); // Per metre
        m.bump_strength = .05f;
        shallows = add(m);

        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .44f;
        h.preferred_camera_dist = height * 1.75f;
        h.slope_deg = 0;
        h.relief_amplitude = 0; // Relief comes from the mud sheet so that the shoreline is reproducible.
        h.ground_material = mat_id(B::DampSoil);
        h.accent_material = mat_id(B::DampSoil);
        h.scatter_grass = false;
        // Two overlapping scour pools hold water at low tide.
        for (int i = 0; i < 2; ++i) {
            CutoutVolume c;
            c.kind = CutoutVolume::Kind::ChannelTrough;
            float a = phase + .5f + 2.3f * i;
            c.axis_x = radial(a);
            c.axis_y = cross(up, c.axis_x);
            c.center = (c.axis_x * .13f + c.axis_y * .06f) * spread;
            c.half_extents = Vec3{.62f - .16f * i, .42f + .1f * i, .5f} * spread;
            c.target_z = -.4f;
            c.blend_width = .52f * spread;
            c.surface_material = mat_id(B::DampSoil);
            out.cutouts.push_back(c);
        }
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }
    float bed(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed.child("ground"));
    }
    float flat_radius() const { return 1.62f * spread; }
    // Mud piles against the root mass and is cut by drainage runnels.
    float grade(float x, float y) const {
        Vec3 q{x, y, .8f};
        float d = length(Vec2{x, y}) / flat_radius();
        float hummock = fbm(q * .62f + Vec3(3), 4), crumb = gradient_noise(q * 6.1f);
        float runnel = 1 - smoothstep(0, .11f, std::abs(gradient_noise(q * .55f + Vec3(8))));
        float edge = 1 - smoothstep(.62f, 1, d);
        return bed(x, y) - .05f + edge * (.15f + .27f * hummock + .02f * crumb - .07f * runnel);
    }
    Vec3 ground(Vec3 p) const {
        p.z = std::max(grade(p.x, p.y), bed(p.x, p.y));
        return p;
    }

    int node(int parent, Vec3 p, float radius, PartId part, int order) {
        return tree.add_node({p, radius, parent, bark, part, uint8_t(order), env.age, 0});
    }

    // A stilt root leaves the stem almost level, arches under its own weight and
    // forks where the tip was grazed, so later loops spring from earlier ones.
    void stilt(Seed key, int base, float bearing, float reach, float width, int depth) {
        Rng r(key);
        Vec3 start = tree.nodes[base].pos;
        Vec3 out_dir = radial(bearing), side = cross(up, out_dir);
        float bow = r.range(-.2f, .2f) * reach;
        float lift = r.range(.02f, .16f) * reach;
        float wobble = r.uniform() * kTwoPi;
        float power = r.range(2.1f, 3.1f);
        Vec3 land = start + out_dir * reach;
        float sole = std::min(grade(land.x, land.y), bed(land.x, land.y)) - .34f;
        constexpr int steps = 11;
        int parent = base;
        int fork_a = r.range_int(4, 6), fork_b = r.range_int(6, 8);
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            float along = 1 - std::pow(1 - t, 1.45f);
            Vec3 p = start + out_dir * (reach * along) + side * (bow * std::sin(kPi * t) + .024f * std::sin(9 * t + wobble));
            float rise = lift * std::sin(kPi * std::min(1.f, 1.6f * t));
            p.z = lerpf(start.z, sole, std::pow(t, power)) + rise * (1 - t);
            float w = width * (1 - .38f * t) * (1 + .1f * std::sin(13 * t + wobble));
            parent = node(parent, p, w, prop, 1 + depth);
            if (p.z < .3f && p.z > -.2f)
                anchors.emplace_back(p, w);
            bool splits = depth < 2 && (j == fork_a || j == fork_b) && p.z > .28f;
            if (splits && r.chance(depth ? .42f : .8f)) {
                float turn = (j == fork_a ? 1.f : -1.f) * r.range(.35f, .95f);
                float next = clampf(p.z * r.range(.5f, .95f), .2f, 1.5f);
                float thin = w * r.range(.66f, .86f);
                stilt(key.child("fork", j), parent, bearing + turn, next, thin, depth + 1);
            }
        }
    }

    // Roots let down from the boughs, many still short of the water.
    void dangle(Seed key, int base) {
        Rng r(key);
        Vec3 p = tree.nodes[base].pos;
        bool landed = r.chance(.45f);
        float floor_z = grade(p.x, p.y) - .3f;
        float end = landed ? floor_z : lerpf(p.z, floor_z, r.range(.3f, .75f));
        float drift = r.uniform() * kTwoPi;
        float sway = r.range(.03f, .16f);
        float width = r.range(.009f, .017f);
        int parent = base;
        constexpr int steps = 7;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 q = p + radial(drift) * (sway * std::sin(2.6f * t)) + radial(drift * 3) * (.02f * std::sin(11 * t));
            q.z = lerpf(p.z, end, t);
            float club = !landed && j == steps ? 1.35f : 1; // Swollen pink root cap
            parent = node(parent, q, width * (1 - .22f * t) * club, aerial, 3);
        }
    }

    std::vector<int> hang_points;
    struct Tip {
        Vec3 p, dir;
        float vigor;
    };
    std::vector<Tip> tips;

    // Crown envelope: a lumpy dome that comes low on the seaward margin.
    Vec3 envelope(Vec3 dir, float lump) const {
        float base = .5f * height;
        float skirt = dir.z < 0 ? .52f : 1;
        float bulge = 1 + .2f * gradient_noise(dir * 2.1f + Vec3(lump));
        return Vec3{dir.x * spread * bulge, dir.y * spread * bulge, base + dir.z * (height - base) * bulge * skirt};
    }

    int grow_axis(Seed key, int base, Vec3 target, float w0, float w1, int steps, int order, float wander, float lift) {
        Rng r(key);
        Vec3 a = tree.nodes[base].pos, delta = target - a;
        float span = length(delta);
        Vec3 off1 = r.unit_sphere() * (wander * span), off2 = r.unit_sphere() * (wander * span);
        int parent = base;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Vec3 p = a + delta * t + off1 * std::sin(kPi * t) + off2 * (.5f * std::sin(kTwoPi * t)) -
                     up * (lift * span * std::sin(kPi * t));
            parent = node(parent, p, lerpf(w0, w1, std::pow(t, .8f)), order ? limb : trunk, order);
        }
        return parent;
    }

    void frame() {
        Rng habit(seed.child("frame"));
        int natural = 5 + habit.range_int(0, 2);
        int stems = std::clamp(int(params.get_float("stems", float(natural))), 1, 12);
        std::vector<int> crowns;
        for (int i = 0; i < stems; ++i) {
            Seed key = seed.child("stem", i);
            Rng r(key);
            float a = phase + i * kTwoPi / stems + r.range(-.35f, .35f);
            float ring = (i ? r.range(.16f, .5f) : .04f) * spread;
            float foot_z = r.range(.13f, .27f) * height;
            float width = r.range(.058f, .088f) * std::sqrt(height / 7) * (i ? 1 : 1.25f);
            Vec3 foot = radial(a) * ring + up * foot_z;
            int first = node(-1, foot, width * 1.1f, trunk, 0);
            int second = node(first, foot + radial(a) * .02f + up * .1f, width * 1.12f, trunk, 0);
            float veer = r.range(-.4f, .4f);
            float splay = r.range(.12f, .26f);
            float crotch = r.range(.54f, .68f);
            Vec3 head = radial(a + veer) * (ring + splay * spread) + up * (height * crotch);
            int steps = 9;
            int start = int(tree.nodes.size());
            int top = grow_axis(key.child("bole"), second, head, width, width * .52f, steps, 0, .07f, -.03f);
            // Two tiers of stilts: old thick ones low down, young ones from the bole.
            int count = i ? r.range_int(9, 13) : 15;
            for (int j = 0; j < count; ++j) {
                Seed root = key.child("stilt", j);
                Rng b(root);
                int from = j < 5 ? first : j < 9 ? second : start + b.range_int(0, 3);
                float z = tree.nodes[from].pos.z;
                float bearing = a + j * golden + b.range(-.3f, .3f);
                // Roots splay away from the thicket rather than back through it.
                if (i && std::cos(bearing - a) < -.45f)
                    bearing = a + (std::cos(bearing - a) < -.8f ? 1.f : -1.f) * b.range(.6f, 1.6f);
                float reach = clampf(z * b.range(.42f, .92f) + .18f, .35f, .62f * spread);
                stilt(root, from, bearing, reach, b.range(.021f, .037f) * std::sqrt(height / 7), 0);
            }
            for (int j = 4; j < steps; ++j)
                crowns.push_back(start + j);
            crowns.push_back(top);
        }
        // Boughs run from the nearest leader to evenly spread shares of the dome.
        constexpr int boughs = 52;
        for (int i = 0; i < boughs; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float level = lerpf(1, -.6f, std::pow((i + .3f) / boughs, 1.35f)); // Sun leaves crowd the top
            float around = i * golden + phase + r.range(-.15f, .15f);
            Vec3 dir = normalize(radial(around) * std::sqrt(1 - level * level) + up * level);
            if (r.chance(env.wind_damage * (.35f + .4f * std::cos(around))))
                continue;
            Vec3 goal = envelope(dir, 3) * Vec3{.76f, .76f, 1} - up * (.3f * std::max(0.f, dir.z));
            int base = crowns.front();
            float best = 1e9f;
            for (int c : crowns) {
                Vec3 d = goal - tree.nodes[c].pos;
                float cost = length(d) + 1.6f * std::max(0.f, .25f - d.z);
                if (cost < best) {
                    best = cost;
                    base = c;
                }
            }
            float w = std::min(.62f * tree.nodes[base].radius, .014f + .011f * best);
            int start = int(tree.nodes.size());
            int end = grow_axis(key, base, goal, w, .011f, 7, 1, .1f, .05f);
            if (goal.z < .62f * height && i % 2 == 0)
                hang_points.push_back(start + 3);
            for (int j = 0; j < 7; ++j) {
                Seed fork = key.child("branch", j);
                Rng b(fork);
                int from = j < 2 ? end : start + 1 + b.range_int(0, 5);
                Vec3 jitter = b.unit_sphere();
                float out_r = j < 5 ? b.range(.9f, 1.04f) : b.range(.62f, .84f);
                Vec3 facing = normalize(dir + jitter * .42f);
                Vec3 q = envelope(facing, 3);
                Vec3 mid = up * (.5f * height);
                q = mid + (q - mid) * out_r;
                int branch = int(tree.nodes.size());
                int tip = grow_axis(fork, from, q, std::min(.011f, .8f * tree.nodes[from].radius), .0045f, 5, 2, .1f, .04f);
                Vec3 grain = normalize(q - tree.nodes[from].pos);
                tips.push_back({q, grain, b.range(.9f, 1.12f)});
                for (int k = 0; k < 7; ++k) {
                    Rng c(fork.child("twig", k));
                    int joint = std::min(branch + 1 + k / 2 + c.range_int(0, 1), tip);
                    Vec3 stray = c.unit_sphere();
                    Vec3 d = normalize(grain * .5f + stray + up * .45f + facing * .4f);
                    Vec3 foot = tree.nodes[joint].pos;
                    Vec3 e = foot + d * c.range(.12f, .34f);
                    node(joint, e, .0042f, limb, 3);
                    tips.push_back({e, d, c.range(.82f, 1.1f)});
                }
            }
        }
        for (size_t i = 0; i < hang_points.size(); ++i)
            for (int j = 0; j < 2; ++j)
                dangle(seed.child("dangle", 2 * i + j), hang_points[i] + j);
    }

    // Internodes shorten at each growth pause, so leaves crowd into terminal
    // rosettes above a length of bare, ring-scarred twig.
    Prototype shoot(Seed key, int variant) {
        Prototype p;
        p.name = "Rosette shoot " + std::to_string(variant);
        Mesh leaves = sheet("Leaves", green, foliage);
        auto wood = strands("Twigs", stem, twig, Type::RoundBSpline);
        Rng r(key);
        int heads = 4 + variant % 3;
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < heads; ++i) {
            Rng h(key.child("head", i));
            Vec3 lean = radial(turn + i * golden) * (i ? h.range(.45f, 1.05f) : .1f);
            Vec3 axis = normalize(up + lean);
            float len = h.range(.1f, .19f) * (i ? 1 : 1.25f);
            Vec3 tip = axis * len;
            wood.add_strand({-up * .02f, axis * (.4f * len) + up * .008f, tip, tip + axis * .035f},
                            {.0048f, .0044f, .0038f, .0012f}, h.range(-.5f, .5f));
            Basis b = Basis::from_normal(axis);
            float spin = h.uniform() * kTwoPi;
            int pairs = h.range_int(4, 6);
            for (int j = 0; j < pairs; ++j) {
                float age = float(j) / (pairs - 1); // 0 is the newest pair
                for (int s = 0; s < 2; ++s) {
                    Rng l(key.child("leaf", i * 64 + j * 2 + s));
                    Vec3 side = b.to_world(radial(spin + j * kHalfPi * 1.07f + s * kPi + l.range(-.16f, .16f)));
                    float open = lerpf(.42f, 1.42f, std::pow(age, .75f)) + l.range(-.14f, .14f);
                    Vec3 d = axis * std::cos(open) + side * std::sin(open);
                    Vec3 face = axis * std::sin(open) - side * std::cos(open);
                    Vec3 foot = tip - axis * (.052f * age) + side * .004f;
                    Vec3 blade = foot + d * .014f;
                    wood.add_strand({foot, blade}, {.0017f, .0014f}, .6f);
                    float size = lerpf(.066f, .108f, smoothstep(0, .5f, age)) * l.range(.86f, 1.12f);
                    Vec4 color{.03f, .061f, .015f, .47f};
                    float fresh = 1 - smoothstep(0, .4f, age);
                    color = color * (1 - .6f * fresh) + Vec4{.072f, .125f, .025f, .52f} * (.6f * fresh);
                    float fate = l.uniform();
                    if (age > .7f && fate < .1f + .1f * env.weathering)
                        color = fate < .05f ? Vec4{.31f, .16f, .025f, .5f} : Vec4{.36f, .29f, .035f, .54f};
                    float tone = l.range(.84f, 1.17f);
                    float fold = l.range(.12f, .34f);
                    float bow = l.range(.1f, .55f);
                    float jitter = l.range(-.6f, .5f);
                    leaf(leaves, blade, d, face, size, size * l.range(.23f, .275f), fold, bow, color * tone, jitter);
                }
            }
            // Pointed stipule sheathing the bud.
            wood.add_strand({tip, tip + axis * .024f, tip + axis * .046f}, {.0032f, .0026f, .0004f}, .9f);
        }
        p.meshes.push_back(std::move(leaves));
        p.curves.push_back(std::move(wood));
        return p;
    }

    void canopy() {
        for (int k = 0; k < shoot_kinds; ++k)
            shoot_id[k] = prototype(shoot(seed.child("shoot", k), k));
        Prototype p;
        p.name = "Hanging propagule";
        Mesh m = sheet("Hypocotyl", pod, fruit, false);
        std::vector<Vec3> path;
        for (int j = 0; j <= 16; ++j) {
            float t = j / 16.f;
            path.push_back({.018f * t * t, .004f * std::sin(5 * t), -.255f * t});
        }
        rod(m, path, 9,
            [](float t) {
                float calyx = std::exp(-sq((t - .07f) / .045f));
                return .0025f + .0058f * smoothstep(.06f, .72f, t) * (1 - .97f * smoothstep(.86f, 1, t)) + .0068f * calyx;
            },
            [](float t) {
                Vec4 calyx{.2f, .13f, .045f, .43f}, body{.085f, .105f, .028f, .45f}, tip{.09f, .052f, .03f, .33f};
                float a = smoothstep(.08f, .17f, t), b = smoothstep(.6f, .97f, t);
                return calyx * (1 - a) + (body * (1 - b) + tip * b) * a;
            });
        p.meshes.push_back(std::move(m));
        pod_id = prototype(std::move(p));

        float bearing = smoothstep(.2f, .5f, env.season) * (1 - .6f * smoothstep(.8f, 1, env.season));
        for (size_t i = 0; i < tips.size(); ++i) {
            Rng r(seed.child("flush", i));
            const Tip& tip = tips[i];
            float level = saturate(tip.p.z / height);
            if (r.chance(.62f * env.wind_damage * level) || r.chance(.92f * env.burn_severity))
                continue;
            Vec3 rim = normalize((tip.p - up * (.45f * height)) / Vec3{spread, spread, .55f * height});
            Vec3 stray = r.unit_sphere();
            Vec3 axis = normalize(tip.dir * .5f + rim * .55f + up * .75f + stray * .32f);
            float size = tip.vigor * r.range(.95f, 1.2f);
            float light = r.range(.82f, 1.14f);
            float warm = r.range(.9f, 1.16f);
            float roll = r.uniform() * kTwoPi;
            InstanceState st;
            st.instance_id = uint32_t(i + 1);
            st.tint_scale = Vec3{warm, 1, .95f} * light;
            out.instances[shoot_id[r.range_int(0, shoot_kinds - 1)]].add(orient(tip.p, axis, roll, size), st);
            if (r.chance(.17f * bearing)) {
                int cluster = r.range_int(1, 3);
                for (int j = 0; j < cluster; ++j) {
                    float yaw = r.uniform() * kTwoPi;
                    float tilt = r.range(-.18f, .18f);
                    float grown = r.range(.6f, 1.08f);
                    Vec3 at = tip.p + axis * (.09f * size) + radial(yaw) * .03f;
                    out.instances[pod_id].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) *
                                              Mat4::scale(grown));
                }
            }
        }
    }

    // Colour the woody network by the tide: silt and algae to the waterline,
    // a pale barnacle zone in the splash, then clean red-brown lenticelled bark.
    void woodwork() {
        TubeMeshOptions opts;
        opts.radial_segments_base = 26;
        opts.radial_segments_min = 5;
        opts.subdivisions_per_segment = 2;
        opts.bark_ridge_depth = .045f;
        opts.bark_ridge_freq = 6;
        opts.branch_collar = .5f;
        opts.cap_tips = true;
        Mesh m = geom_ops::mesh_tube_graph(tree, opts, seed.child("wood"));
        m.name = "Stems, boughs and stilt roots";
        m.default_material = bark;
        m.default_part = trunk;
        m.face_materials.clear();
        m.tangents.clear();
        m.vertex_albedo.reserve(m.positions.size());
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], n = m.normals[i];
            float grain = gradient_noise(p * Vec3{34, 34, 11}), blotch = fbm(p * 3.1f, 3);
            float lenticel = smoothstep(.33f, .5f, gradient_noise(p * Vec3{41, 41, 97}));
            float high = smoothstep(.35f, .85f, p.z / height);
            Vec3 c = lerp({.172f, .092f, .056f}, {.125f, .079f, .058f}, saturate(.5f + blotch));
            c = lerp(c, {.185f, .165f, .14f}, .62f * high + .28f * smoothstep(.1f, .4f, blotch));
            c = lerp(c, {.255f, .2f, .15f}, .4f * lenticel);
            c = c * (1 + .3f * grain);
            float level = p.z + .09f * blotch;
            float splash = smoothstep(.02f, .12f, level) * (1 - smoothstep(.26f, .46f, level));
            float crust = smoothstep(-.05f, .28f, gradient_noise(p * 27) + .4f * blotch);
            c = lerp(c, {.215f, .2f, .172f}, .62f * splash * crust);
            float wet = 1 - smoothstep(.04f, .2f, level);
            c = lerp(c, {.038f, .034f, .02f}, .82f * wet);
            m.vertex_albedo.emplace_back(c, lerpf(c.x * 1.5f + .05f, .08f, wet));
            auto& a = m.attrs[i];
            a.color_jitter = grain;
            a.height_above_ground = std::max(.0f, p.z);
            a.ao = saturate(.93f - .35f * std::max(0.f, -n.z) + .3f * grain);
            a.curvature = .2f * grain;
            a.sky_exposure = saturate(.3f + .35f * n.z);
            a.moisture = .75f * wet;
            a.drip_factor = .3f * splash;
        }
        out.meshes.push_back(std::move(m));
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    void oysters() {
        Prototype p;
        p.name = "Oyster cluster";
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("valve", i));
            RockOptions opts;
            opts.subdivisions = 1;
            opts.fracture_strength = .3f;
            opts.flatten_bottom = 0;
            opts.material = oyster;
            opts.part = shell;
            Mesh valve = geom_ops::make_displaced_rock(seed.child("valve", i), {1, .66f, .34f}, opts);
            Vec3 off = r.unit_sphere() * .8f;
            Vec3 tilt = r.unit_sphere() + up;
            float roll = r.uniform() * kTwoPi;
            Mat4 xf = orient(off, tilt, roll, r.range(.7f, 1.1f));
            Mesh placed;
            geom_ops::append_mesh(placed, valve, xf);
            if (p.meshes.empty())
                p.meshes.push_back(std::move(placed));
            else
                geom_ops::append_mesh(p.meshes[0], placed);
        }
        for (auto& a : p.meshes[0].attrs)
            a.height_above_ground = 1;
        oyster_id = prototype(std::move(p));
        for (size_t i = 0; i < anchors.size(); ++i) {
            Rng r(seed.child("spat", i));
            int count = r.range_int(0, 3);
            for (int j = 0; j < count; ++j) {
                Vec3 v = radial(r.uniform() * kTwoPi);
                float z = r.range(-.05f, .07f);
                float size = r.range(.008f, .019f);
                float light = r.range(.5f, 1.15f);
                float roll = r.uniform() * kTwoPi;
                InstanceState st;
                st.tint_scale = Vec3(light);
                Vec3 at = anchors[i].xyz() + v * (anchors[i].w + .3f * size) + up * z;
                out.instances[oyster_id].add(orient(at, v, roll, size), st);
            }
        }
    }

    void tidal_flat() {
        constexpr int sides = 192, rings = 110;
        float rim = flat_radius();
        Mesh m = sheet("Tidal mud", ooze, mud, false);
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float d = .04f + rim * std::pow(float(j) / rings, 1.15f);
                Vec3 v = radial(kTwoPi * (i % sides) / sides) * d;
                v.z = grade(v.x, v.y);
                float tone = fbm(v * 1.7f, 4), grit = gradient_noise(v * 19);
                float dry = smoothstep(.0f, .17f, v.z + .06f * tone);
                float film = smoothstep(.1f, .42f, fbm(v * 1.1f + Vec3(12), 4)) * dry; // Diatom and algal mat
                Vec3 c = lerp({.03f, .023f, .016f}, {.068f, .054f, .04f}, dry) * (1 + .3f * tone + .2f * grit);
                c = lerp(c, {.052f, .056f, .025f}, .55f * film);
                c = lerp(c, {.046f, .032f, .018f}, .8f * smoothstep(.72f, 1, float(j) / rings));
                uint32_t id = vertex(m, v, up, {v.x, v.y}, {c, c.x * (1.2f + 1.3f * film)}, .5f * tone,
                                     saturate(.9f + .3f * grit), .05f);
                m.attrs[id].moisture = .75f - .45f * dry * (1 - env.moisture);
            }
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sides; ++i) {
                uint32_t a = j * (sides + 1) + i;
                quad(m, a, a + 1, a + sides + 2, a + sides + 1);
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // The still surface stops under the banks, so terrain draws the shoreline.
        Mesh w = sheet("Tidal shallows", shallows, water, false);
        float reach = 1.42f * spread;
        vertex(w, up * tide, up, {0, 0}, {}, 0, 1, 1);
        for (int i = 0; i < 96; ++i) {
            Vec3 v = radial(kTwoPi * i / 96) * reach;
            vertex(w, v + up * tide, up, {v.x, v.y}, {}, 0, 1, 1);
        }
        w.vertex_albedo.clear();
        for (uint32_t i = 0; i < 96; ++i)
            tri(w, 0, 1 + i, 1 + (i + 1) % 96);
        out.meshes.push_back(std::move(w));

        Prototype cast;
        cast.name = "Fallen leaf";
        Mesh blade = sheet("Fallen leaf", green, litter);
        leaf(blade, {-.05f, 0, .004f}, {1, 0, .05f}, up, .1f, .025f, .1f, .12f, {.3f, .2f, .035f, .5f}, 0);
        cast.meshes.push_back(std::move(blade));
        uint32_t cast_id = prototype(std::move(cast));
        for (int i = 0; i < 950; ++i) {
            Rng r(seed.child("fallen", i));
            float a = r.uniform() * kTwoPi;
            float d = spread * 1.15f * std::sqrt(r.uniform());
            Vec3 p = ground(radial(a) * d);
            bool afloat = p.z < tide;
            if (afloat && r.chance(.82f))
                continue;
            p.z = afloat ? tide + .0015f : p.z + .004f;
            float light = std::pow(r.uniform(), 1.8f);
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.75f, 1.12f);
            float tilt_x = afloat ? 0 : r.range(-.22f, .22f);
            float tilt_y = afloat ? 0 : r.range(-.22f, .22f);
            InstanceState st;
            st.tint_scale = lerp(Vec3{.27f, .25f, .45f}, Vec3{1, 1, 1}, light);
            out.instances[cast_id].add(orient(p, Vec3{tilt_x, tilt_y, 1}, roll, size), st);
        }

        // Dropped propagules lodge upright and strike in the soft mud.
        Prototype young;
        young.name = "Seedling";
        Mesh stalk = sheet("Seedling axis", pod, sprout, false), leaves = sheet("Seedling leaves", green, sprout);
        rod(stalk, {{0, 0, -.09f}, {.002f, 0, .05f}, {.006f, .002f, .17f}, {.01f, 0, .24f}, {.012f, .002f, .36f}}, 8,
            [](float t) { return t < .7f ? .0068f : .0034f; },
            [](float t) { return Vec4{.1f, .078f, .035f, .38f} * (1 - t) + Vec4{.075f, .11f, .028f, .46f} * t; });
        for (int j = 0; j < 6; ++j) {
            Vec3 side = radial(j / 2 * kHalfPi + (j % 2) * kPi);
            float open = .55f + .3f * float(2 - j / 2);
            Vec3 d = up * std::cos(open) + side * std::sin(open);
            leaf(leaves, Vec3{.012f, .002f, .355f - .035f * float(2 - j / 2)}, d, up * std::sin(open) - side * std::cos(open),
                 .095f, .024f, .2f, .3f, {.045f, .092f, .02f, .5f}, .2f);
        }
        young.meshes.push_back(std::move(stalk));
        young.meshes.push_back(std::move(leaves));
        uint32_t young_id = prototype(std::move(young));
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("seedling", i));
            float a = r.uniform() * kTwoPi;
            float d = spread * r.range(.55f, 1.3f);
            Vec3 p = ground(radial(a) * d);
            if (p.z < tide - .14f)
                continue;
            float roll = r.uniform() * kTwoPi;
            float size = r.range(.7f, 1.5f);
            Vec3 lean = up + radial(roll) * r.range(0, .22f);
            float light = r.range(.8f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(light);
            out.instances[young_id].add(orient(p, lean, roll, size), st);
        }
    }

    static void compact(Mesh& m) {
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_parts.shrink_to_fit();
    }

    void grow() {
        frame();
        canopy();
        woodwork();
        oysters();
        tidal_flat();
        for (auto& m : out.meshes)
            compact(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                compact(m);
        double wood = 0;
        for (const auto& n : out.skeletons.front().nodes)
            if (n.parent >= 0)
                wood += kPi * n.radius * n.radius * length(n.pos - out.skeletons.front().nodes[n.parent].pos);
        out.estimated_mass_kg = 1050 * wood + .9 * double(tips.size()) * .05;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "mangrove_cluster";
    out.category = "vegetation.tree";
    Mangrove(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mangrove_cluster", "vegetation.tree",
                    "Red mangrove thicket (Rhizophora mangle) on arching stilt roots in tidal shallows", generate)
