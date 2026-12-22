#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int shapes = 4;    // Spray shapes within each light class
constexpr int classes = 3;   // Shade, half-lit and sun foliage
constexpr int root_count = 7;
constexpr float wire = .024f; // Branches below this radius are native curves

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec3 flat(Vec3 v) { return {v.x, v.y, 0}; }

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
    return m;
}

// Local +Z follows the shoot and local +X turns toward the light.
Mat4 orient(Vec3 p, Vec3 axis, Vec3 light, float scale) {
    Vec3 z = normalize(axis);
    Vec3 y = cross(z, light);
    y = length_sq(y) > 1e-6f ? normalize(y) : Basis::from_normal(z).tangent;
    return Mat4::from_basis(cross(y, z) * scale, y * scale, z * scale, p);
}

Spectrum12 blend(const Spectrum12& a, const Spectrum12& b, float t) {
    Spectrum12 s;
    for (int i = 0; i < Spectrum12::kBands; ++i) s.v[i] = lerpf(a.v[i], b.v[i], t);
    return s;
}

// Right half of an Acer rubrum blade: petiole at the origin, tip at y = 1.
// Shallow V-shaped sinuses part three strong lobes above two weak basal ones,
// and the whole margin is cut into irregular double teeth.
constexpr Vec2 blade_edge[] = {{.12f, -.015f}, {.24f, .03f},  {.25f, .085f}, {.36f, .10f},   {.34f, .16f},
                               {.42f, .20f},   {.36f, .26f},  {.33f, .31f},  {.45f, .37f},   {.44f, .42f},
                               {.555f, .50f},  {.50f, .535f}, {.51f, .615f}, {.42f, .60f},   {.37f, .635f},
                               {.23f, .55f},   {.27f, .66f},  {.21f, .70f},  {.225f, .78f},  {.14f, .81f},
                               {.13f, .88f},   {.06f, .91f}};
constexpr Vec2 blade_hub{0, .25f};

void palmate(Mesh& m, CurveSet& ribs, Seed key, Vec3 foot, Vec3 axis, Vec3 facing, float size, MaterialId mat,
             float curl) {
    Rng r(key);
    Vec3 side = normalize(cross(axis, facing));
    Vec3 n = cross(side, axis);
    float fold = r.range(-.05f, .30f) + .5f * curl;
    float droop = r.range(.10f, .38f) + .8f * curl;
    float ripple = r.range(.02f, .055f) + .10f * curl;
    float wave = r.range(0, kTwoPi);
    float wide = r.range(.86f, 1.02f);
    float tint = r.range(-.85f, .85f);
    float skew = r.range(-.05f, .05f);
    auto place = [&](Vec2 q) {
        float lateral = std::abs(q.x);
        float z = fold * lateral - droop * (q.y * q.y * .55f + lateral * lateral * .62f) +
                  ripple * std::sin(9 * q.y + 7 * q.x + wave);
        return foot + (side * (q.x * wide + skew * q.y) + axis * q.y + n * z) * size;
    };
    auto vertex = [&](Vec2 q, float rim) {
        SurfaceAttrs a;
        a.color_jitter = clampf(tint + .34f * rim + r.range(-.12f, .12f), -1, 1);
        a.ao = .80f + .20f * rim;
        a.sky_exposure = .8f;
        m.positions.push_back(place(q));
        m.attrs.push_back(a);
        return uint32_t(m.positions.size() - 1);
    };
    constexpr int half = std::size(blade_edge);
    constexpr int rim = 2 * half + 2;
    uint32_t hub = vertex(blade_hub, 0);
    for (int i = 0; i < rim; ++i) {
        Vec2 q;
        if (i == 0) q = {0, .015f};
        else if (i <= half) q = blade_edge[i - 1];
        else if (i == half + 1) q = {0, 1};
        else {
            q = blade_edge[rim - 1 - i];
            q.x = -q.x;
        }
        Vec2 d = (q - blade_hub) * r.range(.95f, 1.05f);
        vertex(blade_hub + d * .54f, .4f);
        vertex(blade_hub + d, 1);
    }
    for (uint32_t i = 0; i < uint32_t(rim); ++i) {
        uint32_t a = hub + 1 + 2 * i, b = hub + 1 + 2 * ((i + 1) % rim);
        m.indices.insert(m.indices.end(), {hub, a, b, a, a + 1, b + 1, a, b + 1, b});
        m.face_materials.insert(m.face_materials.end(), 3, mat);
    }
    float w = .0052f * size;
    for (Vec2 tip : {Vec2{0, .96f}, Vec2{.50f, .54f}, Vec2{-.50f, .54f}}) {
        Vec3 mid = place(tip * .5f), end = place(tip * .93f);
        ribs.add_strand({foot, mid + n * .0002f, end}, {w, w * .7f, w * .2f}, tint);
    }
}

struct Maple {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Furrowed bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Scaffold limbs", "tree.branch");
    PartId dead = out.register_part("Pruned stubs", "tree.deadwood");
    PartId twigs = out.register_part("Twigs", "tree.twig");
    PartId foliage = out.register_part("Maple leaves", "tree.foliage");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId soil = out.register_part("Humus", "ground.soil");
    PartId grass = out.register_part("Shade grass", "ground.grass");
    MaterialId bark, twig, petiole, flower, dry, mould, humus, snow;
    std::array<MaterialId, classes> leaf;
    Vec3 bark_rgb;
    float bark_nir;

    TubeGraph tree;
    std::vector<uint8_t> grown; // Colonised twigs, as opposed to explicit wood
    float height, radius, reach, base, phase, density;
    float spring, autumn, retention;
    Vec3 lean;
    int bole_end = 0;
    std::array<Vec3, root_count> flutes;

    Maple(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state) {
        Rng r(seed.child("habit"));
        float typical = r.range(18.8f, 21.4f) * (.62f + .56f * env.age);
        height = clampf(params.get_float("height", typical), 5, 34);
        float girth = r.range(.58f, .70f) * (.45f + .84f * env.age) * height / typical;
        radius = .5f * clampf(params.get_float("dbh", girth), .10f, 1.8f);
        float spread = height * r.range(.70f, .78f);
        reach = .5f * clampf(params.get_float("spread", spread), .3f * height, 1.3f * height);
        density = clampf(params.get_float("density", 1), .2f, 1.6f);
        base = height * r.range(.19f, .23f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase + 1.1f) * (height * (r.range(.006f, .016f) + .07f * env.wind_damage));
        for (int i = 0; i < root_count; ++i)
            flutes[i] = radial(phase + kTwoPi * i / root_count + r.range(-.24f, .24f));
        spring = 1 - smoothstep(.27f, .43f, env.season);
        autumn = smoothstep(.58f, .72f, env.season);
        retention = smoothstep(.15f, .28f, env.season) * (1 - smoothstep(.77f, .92f, env.season));
        tree.name = "Acer rubrum";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto rgb = Spectrum12::from_rgb_and_nir;
        const Spectrum12 cork({.08976f, .10284f, .11523f, .12741f, .14012f, .15254f,
                               .16370f, .17531f, .18901f, .21043f, .23692f, .27751f});
        bark_rgb = cork.to_linear_srgb();
        bark_nir = cork.nir_850nm();
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Red maple bark";
        m.reflectance = cork;
        m.roughness = .92f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_scale = 120;
        m.bump_strength = .55f;
        m.weathering_tint = {.040f, .038f, .029f};
        m.density_kg_m3 = 560;
        m.combustibility = .41f;
        bark = lib.register_material(m);
        m.name = "Red maple twig";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = rgb({.125f, .050f, .038f}, .26f);
        m.roughness = .66f;
        m.bump_strength = .16f;
        twig = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.roughness = .72f;
        m.coat_weight = .03f;
        m.coat_roughness = .52f;
        m.ior = 1.36f;
        m.bump_scale = 210;
        m.bump_strength = .09f;
        m.moisture_darkening = .12f;
        m.weathering_tint = {.085f, .070f, .022f};
        m.density_kg_m3 = 780;
        const Spectrum12 live({.03925f, .03977f, .04101f, .10025f, .13330f, .07616f,
                               .05319f, .03617f, .31110f, .50860f, .51087f, .50122f});
        const Spectrum12 through({.00053f, .00082f, .00717f, .10844f, .14937f, .07727f,
                               .04243f, .00617f, .34085f, .43180f, .42910f, .42749f});
        const Spectrum12 flush = rgb({.140f, .140f, .032f}, .49f); // New leaves unfold bronze-green
        // Shade foliage lingers yellow-green while the sunlit rim turns first.
        const Vec3 fall[classes] = {{.44f, .200f, .020f}, {.42f, .072f, .013f}, {.33f, .022f, .012f}};
        const char* names[classes] = {"Maple shade leaf", "Maple leaf", "Maple sun leaf"};
        for (int c = 0; c < classes; ++c) {
            float turn = smoothstep(.67f - .05f * c, .79f - .05f * c, env.season);
            float gain = .74f + .13f * c;
            m.name = names[c];
            m.reflectance = blend(blend(live, flush, .7f * spring), rgb(fall[c], .50f), turn);
            m.transmittance = blend(blend(through, flush, .5f * spring), rgb(fall[c] * .72f, .40f), turn);
            // Cell shadows within the shoot deepen the blue end most.
            for (int i = 0; i < 8; ++i) m.reflectance.v[i] *= gain * (i < 3 ? .55f : i < 5 ? .96f : .92f);
            leaf[c] = lib.register_material(m);
        }
        m.name = "Maple petiole";
        m.reflectance = rgb(lerp({.27f, .055f, .035f}, {.33f, .045f, .025f}, autumn), .42f);
        m.transmittance = Spectrum12(.03f);
        petiole = lib.register_material(m);
        m.name = "Maple flower";
        m.reflectance = rgb({.34f, .028f, .022f}, .45f);
        m.transmittance = rgb({.16f, .012f, .010f}, .30f);
        flower = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.roughness = .88f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_strength = .08f;
        m.name = "Maple cast leaf";
        m.reflectance = rgb(lerp({.20f, .105f, .038f}, {.36f, .145f, .026f}, autumn), .44f);
        m.transmittance = rgb({.11f, .055f, .014f}, .25f);
        dry = lib.register_material(m);
        m.name = "Maple leaf mould";
        m.reflectance = rgb({.098f, .056f, .027f}, .25f);
        m.transmittance = rgb({.018f, .010f, .005f}, .08f);
        mould = lib.register_material(m);

        m = lib.get(mat_id(B::PineDuffLitter));
        m.name = "Maple humus";
        m.reflectance = rgb({.060f, .039f, .022f}, .15f);
        m.weathering_tint = {.035f, .027f, .015f};
        m.roughness = .98f;
        m.coat_roughness = .96f;
        m.moisture_darkening = .3f;
        m.bump_scale = 48;
        m.bump_strength = .6f;
        humus = lib.register_material(m);
        m = lib.get(mat_id(B::DefaultNeutral));
        m.name = "Lying snow";
        m.reflectance = rgb({.83f, .86f, .90f}, .74f);
        m.roughness = .84f;
        m.subsurface = .7f;
        snow = lib.register_material(m);
    }

    void prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
    }

    // Opposite buds put leaves and side shoots in crossed pairs. Long
    // petioles swing each blade out until it lies across the light.
    void spray(int index) {
        Seed key = seed.child("spray", index);
        Rng r(key);
        int light = index / shapes;
        Prototype p;
        p.name = "Maple spray " + std::to_string(index);
        auto wood = strands("Paired shoots", twig, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and veins", petiole, foliage);
        auto flowers = strands("Red flowers", flower, foliage);
        float bloom = smoothstep(.13f, .19f, env.season) * (1 - smoothstep(.24f, .31f, env.season));
        Mesh leaves = surface("Palmate leaves", leaf[light], foliage);
        leaves.double_sided = true;
        float size = (.108f - .007f * light) * (1 - .42f * spring);
        auto hang = [&](Seed bud, Vec3 node, Vec3 dir) {
            Rng b(bud);
            if (!b.chance(retention)) return;
            float stalk = size * b.range(.55f, 1.05f);
            Vec3 foot = node + normalize(dir + Vec3{.28f, 0, 0} + b.unit_sphere() * .22f) * stalk;
            Vec3 stray = b.unit_sphere() * .42f;
            Vec3 axis = normalize(dir + stray - Vec3{b.range(.05f, .55f), 0, 0});
            Vec3 facing = Vec3{1, 0, 0} + b.unit_sphere() * .55f;
            ribs.add_strand({node, lerp(node, foot, .55f) + Vec3{.10f * stalk, 0, 0}, foot},
                            {.0011f, .0009f, .0008f}, b.range(-.6f, .6f));
            float pick = b.uniform();
            MaterialId mat = pick < .025f + .10f * autumn ? dry : leaf[light];
            if (pick > .90f) mat = leaf[light ? light - 1 : 1];
            palmate(leaves, ribs, bud.child("blade"), foot, axis, facing, size * b.range(.68f, 1.14f), mat,
                    mat == dry ? .5f : 0);
        };
        auto shoot = [&](auto&& self, Seed k, Vec3 from, Vec3 axis, float len, float thick, int order) -> void {
            Rng s(k);
            int nodes = order ? 4 : 5;
            Vec3 side = normalize(cross(axis, Vec3{1, 0, 0}));
            std::vector<Vec3> pts{from};
            std::vector<float> radii{thick};
            for (int i = 1; i <= nodes; ++i) {
                axis = normalize(axis + s.unit_sphere() * .15f + Vec3{.07f, 0, 0});
                pts.push_back(pts.back() + axis * (len / nodes * s.range(.85f, 1.15f)));
                radii.push_back(lerpf(thick, .0011f, float(i) / nodes));
            }
            wood.add_strand(pts, radii, s.range(-.5f, .5f));
            for (int i = 1; i <= nodes; ++i) {
                bool last = i == nodes;
                Vec3 rail = i % 2 ? side : normalize(Vec3{1, 0, 0} * .85f + side * s.range(-.6f, .6f));
                for (int pair = 0; pair < 2; ++pair) {
                    float sign = pair ? 1.f : -1.f;
                    Seed bud = k.child("bud", 2 * i + pair);
                    Vec3 out_dir = normalize(rail * sign + axis * s.range(.45f, .95f));
                    if (!order && !last && i % 2) {
                        float reach_side = len * s.range(.40f, .62f) * (1.12f - .13f * i);
                        self(self, bud, pts[i], out_dir, reach_side, thick * .55f, 1);
                    } else
                        hang(bud, pts[i], out_dir);
                }
                if (last) hang(k.child("terminal"), pts[i], axis);
                // Scarlet flower clusters open on bare wood before the leaves.
                for (int j = 0; j < 14 && bloom > 0; ++j) {
                    if (!s.chance(bloom)) continue;
                    Vec3 stalk = normalize(s.unit_sphere() + axis * .4f);
                    stalk *= s.range(.008f, .022f);
                    flowers.add_strand({pts[i], pts[i] + stalk * .6f, pts[i] + stalk}, {.0007f, .0016f, .0022f},
                                       s.range(-.8f, .8f));
                }
            }
        };
        Vec3 lead{r.range(-.05f, .15f), 0, 1};
        float len = r.range(.62f, .82f);
        shoot(shoot, key.child("axis"), {}, normalize(lead), len, .0052f, 0);
        for (int i = 0; i < 2; ++i) {
            float sign = i ? 1.f : -1.f;
            Vec3 dir = normalize(Vec3{r.range(-.1f, .5f), sign * r.range(.75f, 1.1f), r.range(.25f, .6f)});
            shoot(shoot, key.child("spur", i), up * .03f, dir, r.range(.34f, .50f), .0036f, 1);
        }
        p.curves.push_back(std::move(wood));
        if (!flowers.empty()) p.curves.push_back(std::move(flowers));
        if (!leaves.empty()) {
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Broad oval crown carried on steep limbs, with a looser, broken outline.
    float envelope(float t, Vec3 dir) const {
        constexpr float belt = .44f;
        float r = t < belt ? std::sqrt(std::max(0.f, 1 - .70f * std::pow((belt - t) / belt, 2.f)))
                           : std::pow(std::max(0.f, 1 - std::pow((t - belt) / (1 - belt), 2.15f)), 1 / 2.15f);
        return reach * r * (1 + .42f * gradient_noise(dir * 1.15f + up * (2.1f * t + phase)));
    }

    Vec3 axis_at(float z) const {
        float t = saturate(z / height);
        Vec3 side = cross(up, radial(phase + 1.1f));
        return up * z + lean * (t * t) + side * (.12f * std::sin(5.1f * t + phase) * t) * (height / 22);
    }

    int extend(int parent, Vec3 p, PartId part, int order, bool colonised = false) {
        grown.push_back(colonised);
        return tree.add_node({p, 0, parent, bark, part, uint8_t(order), env.age});
    }

    int at(float z) const {
        int i = 0;
        while (i < bole_end && tree.nodes[i].pos.z < z) ++i;
        return i;
    }

    void bole() {
        float top = height * .52f;
        int node = -1;
        for (float z = -.5f; z < top; z += .25f) node = extend(node, axis_at(z), trunk, 0);
        bole_end = node;
    }

    void scaffold(Seed key, int from, Vec3 dir, float level) {
        Rng r(key);
        Vec3 start = tree.nodes[from].pos;
        Vec3 side = cross(up, dir);
        float t = saturate((level - base) / (height - base));
        float run = envelope(t, dir) * r.range(.58f, .72f);
        Vec3 end = axis_at(level) + dir * run;
        end.z = level;
        float len = length(end - start);
        int steps = std::max(5, int(len / .45f));
        float bend = r.range(-.10f, .10f), wave = r.range(0, kTwoPi), knee = r.range(.02f, .10f);
        int node = from;
        for (int j = 1; j <= steps; ++j) {
            float s = float(j) / steps;
            // Leave the bole at an open angle, then sweep upward to the light.
            float rise = lerpf(s, s * s, .12f);
            Vec3 p = start + flat(end - start) * lerpf(s, std::sqrt(s), .30f) + up * ((end.z - start.z) * rise);
            float arc = std::sin(kPi * s);
            p += side * (len * (bend * arc + .022f * std::sin(6.5f * s + wave) * s));
            p += up * (len * knee * .35f * arc) + r.unit_sphere() * (.030f * std::min(1.f, 3 * s));
            node = extend(node, p, limbs, 1);
        }
    }

    // Branches compete for points of light scattered through billowing lobes.
    // Every round the nearest shoot grows one step toward the points it leads.
    void colonize() {
        struct Light {
            Vec3 pos;
            int near;
            float d2;
        };
        float scale = clampf(height / 22, .35f, 1.5f);
        std::vector<Light> field;
        int lobes = 60;
        for (int i = 0; i < lobes; ++i) {
            Seed key = seed.child("lobe", i);
            Rng r(key);
            float t = .05f + .92f * std::pow((i + r.uniform()) / lobes, .92f);
            Vec3 dir = radial(phase + i * golden + r.range(-.25f, .25f));
            float size = r.range(1.35f, 2.15f) * scale * (1 - .18f * t);
            float shell = std::max(0.f, envelope(t, dir) - .72f * size);
            Vec3 c = axis_at(lerpf(base, height - .45f * size, t)) + dir * shell;
            if (r.chance(env.wind_damage * (.45f + .30f * dot(dir, radial(phase + 1.1f))))) continue;
            int count = int(135 * density * r.range(.8f, 1.2f));
            Vec3 outward = normalize(dir * .75f + up * (.35f + t));
            for (int j = 0; j < count; ++j) {
                Vec3 d = normalize(r.unit_sphere() + outward * .72f);
                float shellwise = std::pow(r.uniform(), .42f);
                Vec3 q = c + d * Vec3{1, 1, .78f} * (size * shellwise);
                if (q.z > 2.1f) field.push_back({q, -1, 1e9f});
            }
        }
        Rng inner(seed.child("inner light"));
        for (int i = 0; i < int(420 * density); ++i) {
            float t = inner.range(.12f, .85f);
            Vec3 dir = radial(inner.uniform() * kTwoPi);
            float where = std::sqrt(inner.uniform()) * .72f;
            field.push_back({axis_at(lerpf(base, height, t)) + dir * (envelope(t, dir) * where), -1, 1e9f});
        }
        // A column of light over the last bole node draws the leader up through
        // the dome instead of leaving it as a blunt pole.
        float crest = tree.nodes[bole_end].pos.z;
        for (int i = 0; i < 30; ++i) {
            Vec2 d = inner.disk() * (.75f * scale);
            field.push_back({axis_at(lerpf(crest + .5f, .95f * height, i / 29.f)) + Vec3{d.x, d.y, 0}, -1, 1e9f});
        }

        auto lead = [&](int first) {
            for (int i = first; i < int(tree.nodes.size()); ++i) {
                Vec3 p = tree.nodes[i].pos;
                for (auto& l : field) {
                    // Light below a shoot is costly to reach, so lower limbs claim it.
                    float drop = std::max(0.f, p.z - l.pos.z);
                    float d2 = length_sq(l.pos - p) + 4 * drop * drop;
                    if (d2 < l.d2) {
                        l.d2 = d2;
                        l.near = i;
                    }
                }
            }
        };
        lead(at(base * 1.35f));
        float step = .30f * scale, kill = .40f * scale;
        std::vector<Vec3> pull;
        std::vector<uint8_t> forks(tree.nodes.size());
        for (int round = 0; round < 80 && !field.empty(); ++round) {
            std::erase_if(field, [&](const Light& l) { return l.d2 < kill * kill || forks[l.near] > 2; });
            int before = tree.nodes.size();
            pull.assign(before, {});
            for (auto& l : field) pull[l.near] += normalize(l.pos - tree.nodes[l.near].pos);
            for (int i = 0; i < before; ++i) {
                if (length_sq(pull[i]) < 1e-6f) continue;
                auto node = tree.nodes[i];
                Rng r(seed.child("shoot", i).child(round));
                Vec3 heading = normalize(node.pos - tree.nodes[node.parent].pos);
                Vec3 dir = normalize(pull[i]) + heading * (grown[i] ? .42f : .12f) + up * .10f;
                dir = normalize(dir + r.unit_sphere() * .20f - up * (.12f * env.snow_load));
                ++forks[i];
                extend(i, node.pos + dir * step, limbs, 2, true);
                forks.push_back(0);
            }
            if (int(tree.nodes.size()) == before) break;
            lead(before);
        }
        // Relax the stepwise elbows, leaving the explicit scaffold in place.
        int n = tree.nodes.size();
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<Vec3> sum(n);
            std::vector<int> count(n);
            for (int i = 0; i < n; ++i)
                if (int q = tree.nodes[i].parent; q >= 0) {
                    sum[q] += tree.nodes[i].pos;
                    ++count[q];
                }
            for (int i = 0; i < n; ++i) {
                auto& node = tree.nodes[i];
                if (grown[i] && count[i])
                    node.pos = node.pos * .5f + (sum[i] / float(count[i]) + tree.nodes[node.parent].pos) * .25f;
            }
        }
    }

    // da Vinci's rule: the girth below a fork carries the wood above it. The
    // exponent follows from the measured bole and the number of living tips.
    void thicken() {
        int n = tree.nodes.size();
        constexpr float tip = .0080f;
        auto solve = [&](float power) {
            std::vector<float> area(n);
            for (int i = n - 1; i >= 0; --i) {
                auto& node = tree.nodes[i];
                float r = std::max(tip, std::pow(area[i], 1 / power));
                if (node.parent >= 0) {
                    r *= 1 + .014f * length(node.pos - tree.nodes[node.parent].pos);
                    area[node.parent] += std::pow(r, power);
                }
                node.radius = r;
            }
            return tree.nodes[at(1.37f)].radius;
        };
        float lo = 1.3f, hi = 4;
        for (int i = 0; i < 24; ++i) {
            float mid = .5f * (lo + hi);
            (solve(mid) > radius ? lo : hi) = mid;
        }
        solve(hi);
        for (auto& node : tree.nodes)
            if (node.order > 1) {
                if (node.radius < .010f) {
                    node.part = twigs;
                    node.material = twig;
                    node.order = 3;
                }
            }
    }

    void clothe() {
        int n = tree.nodes.size();
        std::vector<int> forks(n);
        for (auto& node : tree.nodes)
            if (node.parent >= 0) ++forks[node.parent];
        float scale = clampf(height / 22, .55f, 1.12f);
        auto place = [&](Seed key, Vec3 p, Vec3 axis, float vigor) {
            Rng r(key);
            float t = saturate((p.z - base) / (height - base));
            Vec3 off = flat(p - axis_at(p.z));
            Vec3 outward = length_sq(off) > .01f ? normalize(off) : radial(r.uniform() * kTwoPi);
            float depth = length(off) / std::max(.5f, envelope(t, outward));
            float fire = saturate(1.5f * env.burn_severity - .8f * t);
            if (r.chance(.85f * fire)) return;
            float lit = .62f * depth + .55f * t + r.range(-.24f, .24f) + .35f * gradient_noise(p * .55f);
            int light = lit > .82f ? 2 : lit > .50f ? 1 : 0;
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            float hue = r.range(-1, 1);
            st.tint_scale = Vec3{1 + .17f * hue, 1 + .04f * hue, 1 - .13f * hue} * r.range(.84f, 1.10f);
            st.scorch = .5f * fire;
            st.moisture = .22f * env.moisture;
            st.snow = env.snow_load;
            int index = light * shapes + r.range_int(0, shapes - 1);
            float tilt = r.range(.15f, .75f);
            Vec3 toward = up + outward * tilt + r.unit_sphere() * .30f;
            axis = axis - up * (.35f * env.snow_load);
            out.instances[index].add(orient(p, axis, toward, vigor * scale * r.range(.86f, 1.14f)), st);
        };
        for (int i = 0; i < n; ++i) {
            auto& node = tree.nodes[i];
            if (i <= bole_end || node.radius > .019f) continue;
            Seed key = seed.child("bud", i);
            Rng r(key);
            Vec3 heading = normalize(node.pos - tree.nodes[node.parent].pos);
            if (!forks[i]) {
                place(key.child("tip"), node.pos, heading + up * .15f, 1.06f);
                continue;
            }
            Vec3 side = cross(heading, up);
            side = length_sq(side) > .01f ? normalize(side) : radial(r.uniform() * kTwoPi);
            for (int k = 0; k < 2; ++k) {
                float sign = k ? 1.f : -1.f;
                float want = r.uniform();
                float ahead = r.range(.35f, .9f), rise = r.range(-.1f, .55f);
                Vec3 dir = heading * ahead + side * sign + up * rise;
                if (want < .42f * density) place(key.child("side", k), node.pos, dir, .92f);
            }
        }
    }

    struct Cork {
        float height;   // Metres above the mean surface
        float open;     // 0 at the root of a furrow, 1 on a plate
        Vec3 tone;
        float nir;
    };

    // Smooth silver periderm breaks up with age. Narrow scaly plates climb the
    // bole from the root collar, their free ends lifting clear of the wood.
    Cork carve(Vec3 dir, float s, float girth, Vec3 p, Vec3 offset, bool main) const {
        float count = std::max(5.f, std::round(kTwoPi * girth / .050f));
        float turn = std::atan2(dir.y, dir.x) / kTwoPi;
        Vec3 q = dir * (girth * 9) + up * (s * 1.3f) + offset;
        float drift = gradient_noise(q) + .30f * gradient_noise(q * 2.7f);
        float f = turn * count + 1.1f * drift + 200;
        float column = std::floor(f);
        float u = f - column;
        column -= count * std::floor(column / count);
        float v = s / .23f + 5 * value_noise({column * 7.3f, 3.1f, 1.7f}) + .4f * gradient_noise(q * 4);
        v -= std::floor(v);
        float plate = smoothstep(.0f, .17f, u) * smoothstep(1.f, .86f, u) * smoothstep(.0f, .07f, v);
        plate *= .52f + .48f * std::pow(std::abs(2 * v - 1), 1.5f);
        float climb = p.z / height + .11f * gradient_noise(dir * 1.7f + offset + up * (p.z * .5f));
        float mature = main ? (1 - smoothstep(.13f, .31f, climb)) * smoothstep(.1f, .55f, env.age) : 0;
        float grain = gradient_noise(p * Vec3{42, 42, 12} + offset);
        float ring = gradient_noise(p * Vec3{9, 9, 55} + offset);
        Cork c;
        c.open = lerpf(.93f, plate, mature);
        c.height = std::min(.017f, girth * .055f) * (mature * (plate - .6f + .15f * grain) + .07f * ring);
        // The young bark is the pale one: silver, blotched with crustose lichen.
        Vec3 silver = bark_rgb * Vec3{1.26f, 1.40f, 1.56f} * (1 + .13f * ring + .09f * grain);
        float blotch = smoothstep(.10f, .32f, fbm(p * 2.6f + offset, 4));
        silver = lerp(silver, {.330f, .345f, .305f}, .55f * blotch);
        Vec3 scaly = bark_rgb * lerpf(.20f, .86f, smoothstep(.05f, .65f, plate)) * (1 + .22f * grain);
        c.tone = lerp(silver, scaly, mature);
        c.nir = bark_nir * lerpf(1.25f, lerpf(.42f, .95f, plate), mature);
        return c;
    }

    // Sweep one load-bearing axis and carve its bark in arc-length coordinates.
    void sweep(const std::vector<int>& chain, Seed key) {
        auto first = tree.nodes[chain[0]];
        auto part = tree.nodes[chain[1]].part;
        bool main = part == trunk;
        float girth = main ? radius : tree.nodes[chain[1]].radius;
        TubeGraph path;
        first.radius = main ? first.radius : std::min(first.radius, girth * 1.28f);
        first.parent = -1;
        path.add_node(first);
        for (size_t i = 1; i < chain.size(); ++i) {
            auto n = tree.nodes[chain[i]];
            n.parent = int(i) - 1;
            n.order = 0;
            path.add_node(n);
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = main ? 350 : std::clamp(int(270 * girth), 9, 64);
        opts.radial_segments_min = 6;
        opts.subdivisions_per_segment = main ? 9 : girth > .10f ? 6 : girth > .055f ? 2 : 1;
        opts.cap_tips = false;
        Mesh m = geom_ops::mesh_tube_graph(path, opts, key);
        m.name = out.parts[part].name;
        m.default_part = part;
        m.default_material = bark;
        m.face_parts = {};
        m.face_materials = {};
        Vec3 offset = Rng(key).unit_sphere() * 15;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec3 normal = m.normals[i];
            Vec2 uv = m.uvs[i];
            Vec3 dir = radial(uv.x == 1 ? 0 : kTwoPi * uv.x);
            if (main) {
                Vec3 h = normalize(flat(normal));
                float lobe = 0;
                for (Vec3 axis : flutes) lobe += std::pow(saturate(dot(h, axis)), 22.f);
                float flare = 1 - smoothstep(-.25f, 1.45f, p.z);
                float swell = .050f * gradient_noise(dir * 1.6f + offset + up * (p.z * .55f));
                p += h * (radius * (flare * flare * (.10f + .55f * lobe) + swell));
            }
            Cork cork = carve(dir, uv.y, girth, p, offset, main);
            p += normal * cork.height;
            float damp = 1 - smoothstep(.05f, .95f, p.z);
            float moss = damp * smoothstep(.10f, .45f, fbm(p * 5 + offset, 3) + .30f * env.moisture + .22f * normal.y);
            Vec3 tone = lerp(cork.tone, {.036f, .052f, .014f}, .72f * moss);
            float nir = lerpf(cork.nir, .36f, .72f * moss);
            float burnt = saturate(3 * (env.burn_severity * (.70f + .35f * cork.open) - p.z / (.55f * height)));
            tone = lerp(tone, {.013f, .011f, .010f}, burnt);
            nir = lerpf(nir, .03f, burnt);
            float cap = env.snow_load * smoothstep(.30f, .75f, normal.z);
            p += up * (cap * std::min(.07f, .7f * girth));
            tone = lerp(tone, {.83f, .86f, .90f}, cap);
            nir = lerpf(nir, .74f, cap);
            m.vertex_albedo.emplace_back(tone, nir);
            SurfaceAttrs& a = m.attrs[i];
            a.ao = .35f + .65f * cork.open;
            a.curvature = .5f * (cork.open - .6f);
            a.color_jitter = clampf(1.3f * fbm(p * 2.3f + offset, 3), -1, 1);
            a.height_above_ground = p.z;
            a.sky_exposure = .45f + .45f * saturate(normal.z);
            a.drip_factor = .35f * (1 - cork.open) * (main ? 1.f : .3f);
            a.moisture = .30f * damp * env.moisture;
            a.wear = .55f * env.weathering * (1 - cork.open);
        }
        uint32_t tip = m.positions.size(), ring = tip - 1;
        while (ring && m.uvs[ring].x > 0) --ring;
        m.positions.push_back(path.nodes.back().pos);
        m.attrs.push_back(m.attrs[ring]);
        m.vertex_albedo.push_back(m.vertex_albedo[ring]);
        for (uint32_t j = ring; j + 1 < tip; ++j) m.indices.insert(m.indices.end(), {tip, j, j + 1});
        geom_ops::compute_normals(m);
        m.tangents = {};
        m.uvs = {};
        out.meshes.push_back(std::move(m));
    }

    void buttress() {
        for (int i = 0; i < root_count; ++i) {
            Seed key = seed.child("root", i);
            Rng r(key);
            Vec3 dir = flutes[i], side = cross(up, dir);
            float len = radius * r.range(2.9f, 4.7f);
            float width = radius * r.range(.27f, .40f);
            float bend = r.range(-.30f, .30f);
            float crest = radius * r.range(.85f, 1.25f);
            std::vector<int> chain{at(crest)};
            for (int j = 1; j <= 14; ++j) {
                float t = j / 14.f;
                Vec3 p = dir * (len * t) + side * (len * t * (bend * t + .07f * std::sin(8 * t + i)));
                p.z = crest * std::exp(-3.7f * t) - .025f - .19f * t * t + .022f * std::sin(9 * t + 2 * i);
                int node = extend(chain.back(), p, roots, 1);
                tree.nodes[node].radius = width * (1 - .86f * std::pow(t, .8f)) * r.range(.92f, 1.08f);
                chain.push_back(node);
            }
            sweep(chain, key);
        }
    }

    void wood() {
        int n = tree.nodes.size();
        std::vector<int> next(n, -1);
        for (int i = 0; i < n; ++i) {
            int q = tree.nodes[i].parent;
            if (q < 0) continue;
            auto rank = [&](int k) { return tree.nodes[k].radius + (tree.nodes[k].part == trunk ? 9.f : 0.f); };
            if (next[q] < 0 || rank(i) > rank(next[q])) next[q] = i;
        }
        auto fine = strands("Branchlets", twig, twigs, Type::RoundBSpline);
        auto drift = strands("Snow on branchlets", snow, twigs, Type::RoundBSpline);
        for (int i = 0; i < n; ++i) {
            int q = tree.nodes[i].parent;
            if (q < 0 || (next[q] == i && tree.nodes[q].parent >= 0)) continue;
            std::vector<int> stout{q};
            int k = i;
            while (k >= 0 && tree.nodes[k].radius >= wire) {
                stout.push_back(k);
                k = next[k];
            }
            if (stout.size() > 1) sweep(stout, seed.child("bark", i));
            if (k < 0) continue;
            std::vector<Vec3> pts;
            std::vector<float> radii;
            if (stout.size() > 1 && stout.size() > 2) pts.push_back(tree.nodes[stout[stout.size() - 2]].pos);
            pts.push_back(tree.nodes[stout.back()].pos);
            for (; k >= 0; k = next[k]) pts.push_back(tree.nodes[k].pos);
            int at_node = i;
            float girth = tree.nodes[at_node].radius;
            for (size_t j = 0; j < pts.size(); ++j)
                radii.push_back(lerpf(std::min(girth, wire), .0045f, std::pow(float(j) / (pts.size() - 1), .8f)));
            fine.add_strand(pts, radii, Rng(seed.child("strand", i)).range(-.6f, .4f));
            if (env.snow_load > .04f) {
                for (size_t j = 0; j < pts.size(); ++j) {
                    pts[j].z += radii[j] * .9f;
                    radii[j] *= .4f + .6f * env.snow_load;
                }
                drift.add_strand(pts, radii);
            }
        }
        // Self-pruned stubs persist on the shaded bole below the live crown.
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("stub", i);
            Rng r(key);
            int from = at(base * r.range(.62f, 1.25f));
            float turn = phase + 1.9f * i + r.range(-.4f, .4f);
            Vec3 dir = normalize(radial(turn) + up * r.range(.1f, .5f));
            float len = radius + r.range(.10f, .55f);
            std::vector<int> chain{from};
            for (int j = 1; j <= 4; ++j) {
                Vec3 p = tree.nodes[from].pos + dir * (len * j / 4) + r.unit_sphere() * .018f;
                int node = extend(chain.back(), p, dead, 2);
                tree.nodes[node].radius = .034f - .005f * j;
                chain.push_back(node);
            }
            sweep(chain, key);
        }
        out.curves.push_back(std::move(fine));
        if (!drift.empty()) out.curves.push_back(std::move(drift));
    }

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .40f;
        h.preferred_camera_dist = height * 1.4f;
        h.patch_radius = std::max(28.f, 1.7f * height);
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = .42f * reach;
        h.grass_density = 1.1f;
        float extent = radius * 6.5f;
        Vec3 offset = Rng(seed.child("ground")).unit_sphere() * 6;
        auto lie = [&](Vec3 p) {
            float edge = length(flat(p)) / extent + .24f * gradient_noise(flat(p) * 1.5f + offset);
            float mound = .050f + .050f * fbm(flat(p) * 2 + offset, 4) + .014f * gradient_noise(flat(p) * 19);
            p.z = lerpf(mound, -.045f, smoothstep(.48f, .95f, edge));
            return p;
        };
        Mesh m = surface("Root humus", humus, soil);
        constexpr int grid = 96;
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                Vec3 p = lie({extent * (2.f * i / grid - 1), extent * (2.f * j / grid - 1), 0});
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.color_jitter = clampf(2.4f * fbm(p * 7, 3), -1, 1);
                a.moisture = .4f * env.moisture;
                uint32_t k = m.positions.size();
                m.positions.push_back(p);
                m.attrs.push_back(a);
                if (i && j)
                    m.indices.insert(m.indices.end(), {k - grid - 2, k - grid - 1, k, k, k - 1, k - grid - 2});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        uint32_t first = out.prototypes.size();
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("cast", i);
            Prototype p;
            p.name = "Cast maple leaves";
            Mesh cast = surface("Curled leaves", mould, litter);
            cast.double_sided = true;
            auto stalks = strands("Dry petioles", dry, litter);
            for (int j = 0; j < 7; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk() * .20f;
                Vec3 foot{d.x, d.y, r.range(.006f, .020f)};
                Vec3 dir = radial(r.uniform() * kTwoPi);
                float pick = r.uniform();
                MaterialId mat = pick < .10f + .55f * autumn ? leaf[r.range_int(0, 2)] : pick < .74f ? dry : mould;
                if (autumn < .3f && mat != mould) mat = dry;
                Vec3 facing = up + r.unit_sphere() * .35f;
                float size = r.range(.085f, .125f), curl = r.range(.0f, .45f);
                palmate(cast, stalks, key.child("blade", j), foot, dir, facing, size, mat, curl);
            }
            geom_ops::compute_normals(cast);
            p.meshes.push_back(std::move(cast));
            p.curves.push_back(std::move(stalks));
            prototype(std::move(p));
        }
        float fallen = saturate(autumn + (env.season < .2f ? 1.f : 0.f));
        for (int i = 0; i < int(1300 + 3600 * fallen); ++i) {
            Seed key = seed.child("drift", i);
            Rng r(key);
            float dist = radius * 1.1f + 1.18f * reach * std::pow(r.uniform(), .85f);
            Vec3 p = lie(radial(r.uniform() * kTwoPi) * dist);
            // Wind sweeps the cast into loose drifts that thin past the drip line.
            float hold = 1.55f - 1.35f * dist / reach + 1.2f * fbm(flat(p) * .55f - offset, 3);
            if (!r.chance(saturate(hold) * (1 - .85f * env.snow_load))) continue;
            p.z = std::max(0.f, p.z);
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            st.tint_scale = Vec3(r.range(.50f, 1.08f));
            st.snow = env.snow_load;
            st.moisture = .4f * env.moisture;
            Vec3 heading = radial(r.uniform() * kTwoPi);
            out.instances[first + i % 4].add(orient(p, up, heading, r.range(.8f, 1.2f)), st);
        }

        auto sticks = strands("Fallen twigs", twig, litter, Type::RoundBSpline);
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("stick", i));
            Vec3 at_dir = radial(r.uniform() * kTwoPi);
            Vec3 p = at_dir * r.range(radius * 1.2f, .9f * reach);
            Vec3 dir = radial(r.uniform() * kTwoPi);
            float w = r.range(.0018f, .0075f), len = r.range(.10f, .55f);
            std::vector<Vec3> pts;
            for (int j = 0; j < 4; ++j) {
                Vec3 q = lie(p + dir * (len * j / 3) + r.unit_sphere() * .02f);
                q.z = std::max(q.z, 0.f) + w;
                pts.push_back(q);
            }
            sticks.add_strand(pts, {w, w * .9f, w * .7f, w * .3f}, r.range(-1, .5f));
        }
        out.curves.push_back(std::move(sticks));

        uint32_t tufts = out.prototypes.size();
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("tuft", i);
            Prototype p;
            p.name = "Shade grass tuft";
            auto green = strands("Green blades", mat_id(B::LiveGrass), grass);
            auto straw = strands("Straw blades", mat_id(B::DryGrass), grass);
            for (int j = 0; j < 54; ++j) {
                Rng r(key.child(j));
                Vec3 dir = radial(r.uniform() * kTwoPi);
                Vec3 foot = dir * r.range(0, .10f) - up * .015f;
                float len = r.range(.07f, .21f);
                Vec3 lay = dir * (len * r.range(.2f, .9f));
                float w = r.range(.0012f, .0028f);
                auto& set = r.chance(.12f + .50f * std::max(autumn, 1 - smoothstep(.1f, .25f, env.season)))
                                ? straw : green;
                set.add_strand({foot, foot + lay * .3f + up * (.62f * len), foot + lay + up * (.86f * len)},
                               {w, w * .8f, .0001f}, r.range(-.9f, .6f));
            }
            for (auto* c : {&green, &straw})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            prototype(std::move(p));
        }
        for (int i = 0; i < 3600; ++i) {
            Seed key = seed.child("stand", i);
            Rng r(key);
            float dist = reach * lerpf(.16f, 1.22f, std::sqrt(r.uniform()));
            Vec3 p = lie(radial(r.uniform() * kTwoPi) * dist);
            float patch = .5f + 1.3f * fbm(flat(p) * .7f + offset, 3);
            float cover = smoothstep(.12f, .7f, dist / reach) * (1 - smoothstep(.70f, 1.2f, dist / reach));
            if (!r.chance(saturate(patch) * cover * (1 - .9f * env.snow_load))) continue;
            p.z = std::max(0.f, p.z);
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            st.tint_scale = Vec3(r.range(.45f, .95f));
            st.snow = env.snow_load;
            Vec3 heading = radial(r.uniform() * kTwoPi);
            out.instances[tufts + i % 4].add(orient(p, up, heading, r.range(.6f, 1.25f)), st);
        }
    }

    void grow() {
        for (int i = 0; i < shapes * classes; ++i) spray(i);
        bole();
        // The bole soon divides among steep, competing leaders. Opposite buds
        // leave the limbs in crossed pairs.
        constexpr int tiers = 5;
        for (int i = 0; i < tiers; ++i)
            for (int pair = 0; pair < 2; ++pair) {
                Seed key = seed.child("scaffold", 2 * i + pair);
                Rng r(key);
                float t = i / (tiers - 1.f);
                float from = lerpf(base, .46f * height, t) + r.range(-.40f, .40f);
                float level = lerpf(base + .36f * (height - base), .93f * height, t) + r.range(-.7f, .7f);
                float turn = phase + i * (kHalfPi + .22f) + pair * kPi + r.range(-.34f, .34f);
                scaffold(key, at(from), radial(turn), level);
            }
        colonize();
        thicken();
        clothe();
        wood();
        buttress();
        ground();
        finish();
    }

    void finish() {
        auto compact = [](auto& g) {
            for (auto& c : g.curves) {
                c.vertices.shrink_to_fit();
                c.indices.shrink_to_fit();
                c.vertex_v.shrink_to_fit();
                c.vertex_tints.shrink_to_fit();
            }
            for (auto& m : g.meshes) {
                m.positions.shrink_to_fit();
                m.normals.shrink_to_fit();
                m.attrs.shrink_to_fit();
                m.indices.shrink_to_fit();
                m.face_materials.shrink_to_fit();
                m.vertex_albedo.shrink_to_fit();
            }
        };
        compact(out);
        for (auto& p : out.prototypes) compact(p);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        std::erase_if(out.instances, [](const InstanceGroup& g) { return g.transforms.empty(); });
        double volume = 0;
        for (auto& n : tree.nodes)
            if (n.parent >= 0) volume += kPi * n.radius * n.radius * length(n.pos - tree.nodes[n.parent].pos);
        out.estimated_mass_kg = 1050 * volume; // Green sapwood
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "red_maple";
    out.category = "vegetation.tree";
    Maple(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("red_maple", "vegetation.tree",
                    "Mature red maple (Acer rubrum) with silvery limbs and serrated foliage",
                    generate)
