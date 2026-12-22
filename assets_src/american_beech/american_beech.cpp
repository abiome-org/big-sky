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
constexpr int root_count = 6;
constexpr float wire = .028f; // Branches below this radius are native curves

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

// Fagus grandifolia blade: parallel veins run straight to a small forward tooth
// each, and the lamina pleats between them.
void elliptic(Mesh& m, CurveSet& ribs, Seed key, Vec3 foot, Vec3 axis, Vec3 facing, float size, MaterialId mat,
              float curl) {
    Rng r(key);
    Vec3 side = normalize(cross(axis, facing));
    Vec3 n = cross(side, axis);
    float width = r.range(.235f, .285f);
    float fold = r.range(.02f, .22f) + 1.1f * curl;
    float bow = r.range(-.02f, .22f) + .5f * curl;
    float twist = r.range(-.18f, .18f) * (1 + 3 * curl);
    float tint = r.range(-.85f, .85f);
    float wave = r.range(0, kTwoPi);
    auto place = [&](float x, float y, float pleat) {
        float z = fold * std::abs(x) - bow * y * y + twist * x * y + pleat + .10f * curl * std::sin(8 * y + wave);
        return foot + (side * x + axis * y + n * z) * size;
    };
    auto vertex = [&](float x, float y, float pleat, float rim) {
        SurfaceAttrs a;
        a.color_jitter = clampf(tint + .28f * rim + 14 * pleat + r.range(-.08f, .08f), -1, 1);
        a.ao = .84f + .16f * rim;
        a.sky_exposure = .8f;
        m.positions.push_back(place(x, y, pleat));
        m.attrs.push_back(a);
        return uint32_t(m.positions.size() - 1);
    };
    auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(mat);
    };
    float w = .0052f * size;
    ribs.add_strand({foot, place(0, .5f, .001f), place(0, .98f, .001f)}, {w, w * .7f, w * .2f}, tint);
    uint32_t mid = vertex(0, 0, 0, 0), left = mid, right = mid;
    constexpr int rows = 20;
    for (int i = 1; i < rows; ++i) {
        float t = float(i) / rows;
        bool tooth = i % 2;
        float half = width * std::pow(std::sin(kPi * std::pow(t, .88f)), .78f) * (tooth ? 1.06f : .95f);
        float lead = t + .62f * half * (1 - t) + (tooth ? .012f : 0.f);
        float pleat = tooth ? -.010f : .010f;
        uint32_t c = vertex(0, t, 0, 0), l = vertex(-half, lead, pleat, 1), h = vertex(half, lead, pleat, 1);
        if (i % 4 == 3)
            for (float sign : {-1.f, 1.f})
                ribs.add_strand({place(0, t, .001f), place(sign * half * .97f, lead, pleat)}, {w * .4f, w * .12f},
                                tint);
        face(mid, c, l);
        face(mid, h, c);
        if (left != mid) {
            face(mid, l, left);
            face(mid, right, h);
        }
        left = l;
        mid = c;
        right = h;
    }
    uint32_t tip = vertex(0, 1.03f, 0, .6f);
    face(mid, tip, left);
    face(mid, right, tip);
}

struct Beech {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Smooth bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Scaffold limbs", "tree.branch");
    PartId dead = out.register_part("Pruned stubs", "tree.deadwood");
    PartId twigs = out.register_part("Twigs", "tree.twig");
    PartId foliage = out.register_part("Beech leaves", "tree.foliage");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId soil = out.register_part("Humus", "ground.soil");
    PartId grass = out.register_part("Shade grass", "ground.grass");
    MaterialId bark, twig, petiole, dry, mould, humus, snow;
    std::array<MaterialId, classes> leaf;
    std::array<float, classes> marcescent; // Dead foliage held through the winter
    Vec3 bark_rgb;
    float bark_nir;

    TubeGraph tree;
    std::vector<uint8_t> grown; // Colonised twigs, as opposed to explicit wood
    float height, radius, reach, base, phase, density;
    float spring, autumn, retention;
    Vec3 lean;
    int bole_end = 0;
    std::array<Vec3, root_count> flutes;

    Beech(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state) {
        Rng r(seed.child("habit"));
        float typical = r.range(20.2f, 23.0f) * (.62f + .56f * env.age);
        height = clampf(params.get_float("height", typical), 5, 34);
        float girth = r.range(.86f, 1.02f) * (.45f + .84f * env.age) * height / typical;
        radius = .5f * clampf(params.get_float("dbh", girth), .10f, 1.8f);
        float spread = height * r.range(.92f, 1.0f);
        reach = .5f * clampf(params.get_float("spread", spread), .3f * height, 1.3f * height);
        density = clampf(params.get_float("density", 1), .2f, 1.6f);
        base = height * r.range(.155f, .18f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase + 1.1f) * (height * (r.range(.006f, .016f) + .07f * env.wind_damage));
        for (int i = 0; i < root_count; ++i)
            flutes[i] = radial(phase + kTwoPi * i / root_count + r.range(-.24f, .24f));
        spring = 1 - smoothstep(.27f, .43f, env.season);
        autumn = smoothstep(.62f, .78f, env.season);
        marcescent = {.60f, .24f, .02f};
        retention = smoothstep(.15f, .28f, env.season) * (1 - smoothstep(.83f, .97f, env.season));
        tree.name = "Fagus grandifolia";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto rgb = Spectrum12::from_rgb_and_nir;
        const Spectrum12 cork({.10555f, .12093f, .13550f, .14982f, .16477f, .17937f,
                               .19249f, .20615f, .22226f, .24745f, .27860f, .32633f});
        bark_rgb = cork.to_linear_srgb();
        bark_nir = cork.nir_850nm();
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Beech bark";
        m.micro_detail = MicroDetailType::None; // Smooth periderm; carve() supplies every mark
        m.reflectance = cork;
        m.roughness = .74f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_scale = 60;
        m.bump_strength = .06f;
        m.weathering_tint = {.040f, .038f, .029f};
        m.density_kg_m3 = 560;
        m.combustibility = .37f;
        bark = lib.register_material(m);
        m.name = "Beech twig";
        m.micro_detail = MicroDetailType::WoodGrain;
        m.reflectance = rgb({.082f, .055f, .036f}, .24f);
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
        const Spectrum12 live({.03921f, .03971f, .04020f, .09029f, .12169f, .06847f,
                               .04858f, .03555f, .30229f, .51367f, .51593f, .50633f});
        const Spectrum12 through({.00016f, .00026f, .00343f, .08177f, .11783f, .05517f,
                               .02746f, .00282f, .30605f, .41877f, .41612f, .41459f});
        const Spectrum12 flush = rgb({.125f, .195f, .035f}, .49f);
        // Shade foliage lingers yellow-green while the sunlit rim turns first.
        const Vec3 fall[classes] = {{.38f, .265f, .036f}, {.40f, .200f, .032f}, {.34f, .130f, .026f}};
        const char* names[classes] = {"Beech shade leaf", "Beech leaf", "Beech sun leaf"};
        for (int c = 0; c < classes; ++c) {
            float turn = smoothstep(.71f - .045f * c, .83f - .045f * c, env.season);
            float gain = .74f + .13f * c;
            m.name = names[c];
            m.reflectance = blend(blend(live, flush, .7f * spring), rgb(fall[c], .50f), turn);
            m.transmittance = blend(blend(through, flush, .5f * spring), rgb(fall[c] * .72f, .40f), turn);
            // Cell shadows within the shoot deepen the blue end most.
            for (int i = 0; i < 8; ++i) m.reflectance.v[i] *= gain * (i < 3 ? .55f : i < 5 ? .96f : .92f);
            leaf[c] = lib.register_material(m);
        }
        m.name = "Beech petiole";
        m.reflectance = rgb(lerp({.17f, .15f, .050f}, {.30f, .17f, .050f}, autumn), .42f);
        m.transmittance = Spectrum12(.03f);
        petiole = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.roughness = .88f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_strength = .08f;
        m.name = "Beech dry leaf";
        m.reflectance = rgb(lerp({.33f, .225f, .125f}, {.32f, .165f, .052f}, autumn), .44f);
        m.transmittance = rgb({.11f, .055f, .014f}, .25f);
        dry = lib.register_material(m);
        m.name = "Beech leaf mould";
        m.reflectance = rgb({.098f, .056f, .027f}, .25f);
        m.transmittance = rgb({.018f, .010f, .005f}, .08f);
        mould = lib.register_material(m);

        m = lib.get(mat_id(B::PineDuffLitter));
        m.name = "Beech humus";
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

    // Zigzag shoots carry leaves in two ranks, so each spray lies in one flat
    // plane across the light. Lance-shaped buds close every shoot.
    void spray(int index) {
        Seed key = seed.child("spray", index);
        Rng r(key);
        int light = index / shapes;
        Prototype p;
        p.name = "Beech spray " + std::to_string(index);
        auto wood = strands("Zigzag shoots", twig, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and veins", petiole, foliage);
        auto buds = strands("Lance buds", dry, twigs);
        Mesh leaves = surface("Two-ranked leaves", leaf[light], foliage);
        leaves.double_sided = true;
        float size = (.108f - .008f * light) * (1 - .42f * spring);
        auto shoot = [&](auto&& self, Seed k, Vec3 from, Vec3 axis, float len, float thick, int order) -> void {
            Rng s(k);
            int nodes = std::max(4, int(len / .062f));
            std::vector<Vec3> pts{from};
            std::vector<float> radii{thick};
            for (int i = 1; i <= nodes; ++i) {
                Vec3 rank = normalize(cross(Vec3{1, 0, 0}, axis)) * (i % 2 ? 1.f : -1.f);
                axis = normalize(axis + rank * .10f + s.unit_sphere() * .07f - Vec3{.02f, 0, 0});
                axis.x *= .92f;
                pts.push_back(pts.back() + axis * (len / nodes));
                radii.push_back(lerpf(thick, .0009f, float(i) / nodes));
            }
            wood.add_strand(pts, radii, s.range(-.5f, .5f));
            Vec3 tip = pts.back();
            buds.add_strand({tip, tip + axis * .009f, tip + axis * .021f}, {.0009f, .0018f, .0002f});
            for (int i = 1; i <= nodes; ++i) {
                Seed bud = k.child("node", i);
                Rng b(bud);
                float sign = i % 2 ? 1.f : -1.f;
                Vec3 rank = normalize(cross(Vec3{1, 0, 0}, axis)) * sign;
                float t = float(i) / nodes;
                if (order < 2 && t < .86f && b.chance(order ? .34f : .78f)) {
                    float out_rate = b.range(.75f, 1.1f), forward = b.range(.6f, .95f);
                    Vec3 dir = normalize(rank * out_rate + axis * forward + b.unit_sphere() * .12f);
                    self(self, bud.child("side"), pts[i], dir, len * (.70f - .42f * t) * b.range(.8f, 1.15f),
                         thick * .6f, order + 1);
                }
                float fate = b.uniform();
                bool withered = fate > retention;
                if (withered && fate > retention + (1 - retention) * marcescent[light]) continue;
                float forward = b.range(.45f, .85f);
                Vec3 dir = normalize(rank + axis * forward + b.unit_sphere() * .16f);
                if (i == nodes) dir = axis;
                if (withered) dir = normalize(dir - Vec3{.45f, 0, 0});
                Vec3 foot = pts[i] + dir * b.range(.004f, .009f);
                ribs.add_strand({pts[i], foot}, {.0009f, .0008f}, 0);
                float pick = b.uniform();
                bool brown = withered || pick < .015f + .12f * autumn;
                MaterialId mat = brown ? dry : pick > .90f ? leaf[light ? light - 1 : 1] : leaf[light];
                dir = normalize(dir - Vec3{b.range(.0f, .30f), 0, 0});
                Vec3 facing = Vec3{1, 0, 0} + b.unit_sphere() * .34f;
                float grown_size = size * b.range(.72f, 1.14f);
                float curl = brown ? b.range(.15f, .5f) : 0;
                elliptic(leaves, ribs, bud.child("blade"), foot, dir, facing, grown_size, mat, curl);
            }
        };
        Vec3 lead{r.range(-.05f, .08f), 0, 1};
        float len = r.range(.66f, .86f);
        shoot(shoot, key.child("axis"), {}, normalize(lead), len, .0050f, 0);
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(buds));
        if (!leaves.empty()) {
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Wide dome with a full skirt; foliage lies in level shelves inside it.
    float envelope(float t, Vec3 dir) const {
        constexpr float belt = .27f;
        float r = t < belt ? std::sqrt(std::max(0.f, 1 - .50f * std::pow((belt - t) / belt, 2.f)))
                           : std::pow(std::max(0.f, 1 - std::pow((t - belt) / (1 - belt), 1.75f)), 1 / 1.75f);
        return reach * r * (1 + .28f * gradient_noise(dir * 1.15f + up * (2.1f * t + phase)));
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
        float top = height * .72f;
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
            // Low limbs rise from the bole, then level off into long shelves.
            float rise = lerpf(s, s * s, -.45f * (1 - t));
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
        int lobes = 112;
        for (int i = 0; i < lobes; ++i) {
            Seed key = seed.child("lobe", i);
            Rng r(key);
            float t = .05f + .92f * std::pow((i + r.uniform()) / lobes, .92f);
            Vec3 dir = radial(phase + i * golden + r.range(-.25f, .25f));
            float size = r.range(1.35f, 2.15f) * scale * (1 - .18f * t);
            float shell = std::max(0.f, envelope(t, dir) - .72f * size);
            Vec3 c = axis_at(lerpf(base, height - .45f * size, t)) + dir * shell;
            if (r.chance(env.wind_damage * (.45f + .30f * dot(dir, radial(phase + 1.1f))))) continue;
            int count = int(88 * density * r.range(.8f, 1.2f));
            Vec3 outward = normalize(dir * .75f + up * (.35f + t));
            for (int j = 0; j < count; ++j) {
                Vec3 d = normalize(r.unit_sphere() + outward * .72f);
                float shellwise = std::pow(r.uniform(), .42f);
                Vec3 q = c + d * Vec3{1.22f, 1.22f, .40f} * (size * shellwise);
                if (q.z > .135f * height) field.push_back({q, -1, 1e9f});
            }
        }
        Rng inner(seed.child("inner light"));
        for (int i = 0; i < int(620 * density); ++i) {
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
                    float d2 = length_sq(l.pos - p) + 9 * drop * drop;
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
                Vec3 dir = normalize(pull[i] * Vec3{1, 1, .75f}) + heading * (grown[i] ? .42f : .12f) + up * .03f;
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
            float tilt = r.range(.0f, .35f);
            Vec3 toward = up + outward * tilt + r.unit_sphere() * .16f;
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
                place(key.child("tip"), node.pos, heading * Vec3{1, 1, .6f} + up * .04f, 1.06f);
                continue;
            }
            Vec3 side = cross(heading, up);
            side = length_sq(side) > .01f ? normalize(side) : radial(r.uniform() * kTwoPi);
            for (int k = 0; k < 2; ++k) {
                float sign = k ? 1.f : -1.f;
                float want = r.uniform();
                float ahead = r.range(.45f, .9f), rise = r.range(-.12f, .20f);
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

    // Elephant hide: no plates at any age, only fine creases across the grain,
    // healed limb scars, grey-white lichen and dark run-off below the crotches.
    Cork carve(Vec3 dir, float s, float girth, Vec3 p, Vec3 offset, bool main) const {
        Vec3 q = dir * girth + up * s;
        float crease = gradient_noise(q * Vec3{4, 4, 17} + offset + Vec3(.8f * gradient_noise(q * 6 + offset)));
        float fold = 1 - smoothstep(.0f, .10f, std::abs(crease));
        fold *= smoothstep(.05f, .35f, gradient_noise(q * 2.3f - offset) + (main ? .30f * env.age : 0));
        // A shed limb leaves a closed oval under a drooping, raised brow.
        float eye = 0, brow = 0;
        for (int i = 0; main && i < 11; ++i) {
            Rng r(seed.child("scar", i));
            float level = r.range(.09f, .46f) * height;
            float size = r.range(.045f, .085f);
            Vec3 face = radial(r.uniform() * kTwoPi);
            Vec3 d = p - axis_at(level);
            if (dot(d, face) < 0 || std::abs(d.z) > .5f) continue;
            float x = dot(d, cross(up, face)) / size, z = d.z / size;
            eye = std::max(eye, std::exp(-1.6f * (x * x + 1.9f * z * z)));
            float arch = z - 1.05f + .34f * std::abs(x);
            brow = std::max(brow, std::exp(-9 * arch * arch - .22f * x * x));
        }
        float grain = gradient_noise(p * Vec3{31, 31, 24} + offset);
        Cork c;
        c.open = 1 - .55f * fold - .30f * std::max(eye, brow);
        c.height = std::min(.0032f, girth * .02f) * (.3f * grain - fold) + .012f * brow - .006f * eye;
        float cloud = fbm(p * Vec3{2.4f, 2.4f, 1.3f} + offset, 4);
        c.tone = bark_rgb * Vec3{1.02f, 1.10f, 1.20f} * (1 + .42f * cloud + .07f * grain);
        float lichen = smoothstep(.08f, .30f, fbm(p * 3.4f - offset, 4));
        c.tone = lerp(c.tone, {.355f, .370f, .335f}, (.18f + .32f * env.weathering) * lichen);
        float algae = smoothstep(.02f, .40f, fbm(p * Vec3{2.6f, 2.6f, .5f} + offset * 2, 3) + .16f * dir.y);
        c.tone = lerp(c.tone, {.098f, .112f, .070f}, .42f * algae * (.3f + env.moisture));
        c.tone = c.tone * (1 - .17f * fold) * (1 - .34f * eye) * (1 - .22f * brow);
        c.nir = bark_nir * (1 + .25f * cloud) * (1 - .3f * fold);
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
        opts.radial_segments_base = main ? 224 : std::clamp(int(270 * girth), 9, 64);
        opts.radial_segments_min = 6;
        opts.subdivisions_per_segment = main ? 8 : girth > .10f ? 6 : girth > .055f ? 2 : 1;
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
                for (Vec3 axis : flutes) lobe += std::pow(saturate(dot(h, axis)), 11.f);
                float flare = 1 - smoothstep(-.35f, 1.9f, p.z);
                // Sinews of reaction wood run up from the roots under the skin.
                float swell = .085f * gradient_noise(dir * 1.9f + offset + up * (p.z * .30f));
                p += h * (radius * (flare * flare * (.14f + .92f * lobe) + swell));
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
            float len = radius * r.range(4.0f, 6.4f);
            float width = radius * r.range(.36f, .52f);
            float bend = r.range(-.30f, .30f);
            float crest = radius * r.range(1.0f, 1.45f);
            std::vector<int> chain{at(crest)};
            for (int j = 1; j <= 14; ++j) {
                float t = j / 14.f;
                Vec3 p = dir * (len * t) + side * (len * t * (bend * t + .07f * std::sin(8 * t + i)));
                p.z = crest * std::exp(-4.6f * t) - .010f - .24f * t * t + .022f * std::sin(9 * t + 2 * i);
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
        float extent = radius * 7.5f;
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
            p.name = "Cast beech leaves";
            Mesh cast = surface("Curled leaves", mould, litter);
            cast.double_sided = true;
            auto stalks = strands("Dry petioles", dry, litter);
            for (int j = 0; j < 11; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk() * .20f;
                Vec3 foot{d.x, d.y, r.range(.006f, .020f)};
                Vec3 dir = radial(r.uniform() * kTwoPi);
                float pick = r.uniform();
                MaterialId mat = pick < .10f + .55f * autumn ? leaf[r.range_int(0, 2)] : pick < .74f ? dry : mould;
                if (autumn < .3f && mat != mould) mat = dry;
                Vec3 facing = up + r.unit_sphere() * .35f;
                float size = r.range(.075f, .115f), curl = r.range(.05f, .4f);
                elliptic(cast, stalks, key.child("blade", j), foot, dir, facing, size, mat, curl);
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
        // Many slender limbs in level tiers all the way up a persistent leader.
        constexpr int count = 18;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("scaffold", i);
            Rng r(key);
            float t = i / (count - 1.f);
            float from = lerpf(base, .69f * height, t) + r.range(-.25f, .25f);
            float level = from + lerpf(.10f, .17f, t) * height + r.range(-.4f, .4f);
            scaffold(key, at(from), radial(phase + golden * i + r.range(-.22f, .22f)), level);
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
    out.asset_name = "american_beech";
    out.category = "vegetation.tree";
    Beech(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("american_beech", "vegetation.tree",
                    "Stately American beech (Fagus grandifolia) with smooth silver bark and muscular roots",
                    generate)
