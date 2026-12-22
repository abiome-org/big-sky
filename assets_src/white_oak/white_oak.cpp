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
constexpr int root_count = 8;
constexpr float wire = .040f; // Branches below this radius are native curves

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

// Quercus alba margin from the petiole to the tip: margin x, margin y and the
// matching height on the midrib. Rounded fingers, no bristles.
constexpr Vec3 blade_edge[] = {
    {.035f, .06f, .04f}, {.060f, .13f, .10f},  {.130f, .20f, .15f},  {.165f, .245f, .18f}, {.150f, .275f, .21f},
    {.070f, .27f, .25f}, {.190f, .37f, .30f},  {.255f, .425f, .34f}, {.250f, .47f, .38f},  {.200f, .475f, .42f},
    {.085f, .45f, .45f}, {.240f, .57f, .50f},  {.320f, .635f, .55f}, {.315f, .69f, .60f},  {.250f, .695f, .64f},
    {.105f, .65f, .67f}, {.210f, .78f, .72f},  {.265f, .845f, .77f}, {.250f, .89f, .82f},  {.190f, .89f, .86f},
    {.105f, .85f, .875f}, {.120f, .93f, .90f}, {.100f, .98f, .94f},  {.040f, .995f, .97f}};
constexpr Vec3 blade_veins[] = {{.21f, .41f, .31f}, {.27f, .63f, .51f}, {.21f, .84f, .73f}};

// Triangulate between the midrib and the margin so deep sinuses stay open.
void lobed(Mesh& m, CurveSet& ribs, Seed key, Vec3 foot, Vec3 axis, Vec3 facing, float size, MaterialId mat,
           float curl) {
    Rng r(key);
    Vec3 side = normalize(cross(axis, facing));
    Vec3 n = cross(side, axis);
    float fold = r.range(.04f, .34f) + .7f * curl;
    float bow = r.range(-.04f, .30f) + .7f * curl;
    float twist = r.range(-.30f, .30f) * (1 + 2 * curl);
    float wide = r.range(.88f, 1.14f);
    float wave = r.range(0, kTwoPi);
    float tint = r.range(-.85f, .85f);
    float skew = r.range(-.09f, .09f);
    auto place = [&](float x, float y) {
        float a = std::abs(x);
        float z = fold * a - bow * y * y + twist * x * y + (.025f + .07f * curl) * std::sin(11 * y + 5 * x + wave);
        return foot + (side * (x * wide + skew * y * y) + axis * y + n * z) * size;
    };
    auto vertex = [&](float x, float y, float rim) {
        SurfaceAttrs a;
        a.color_jitter = clampf(tint + .30f * rim + r.range(-.12f, .12f), -1, 1);
        a.ao = .82f + .18f * rim;
        a.sky_exposure = .8f;
        m.positions.push_back(place(x, y));
        m.attrs.push_back(a);
        return uint32_t(m.positions.size() - 1);
    };
    auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(mat);
    };
    uint32_t mid = vertex(0, 0, 0), left = mid, right = mid;
    for (Vec3 e : blade_edge) {
        float j0 = r.range(.92f, 1.08f), j1 = r.range(.92f, 1.08f);
        uint32_t c = vertex(0, e.z, 0), l = vertex(-e.x * j0, e.y, 1), h = vertex(e.x * j1, e.y, 1);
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
    uint32_t tip = vertex(0, 1, .6f);
    face(mid, tip, left);
    face(mid, right, tip);
    float w = .0050f * size;
    ribs.add_strand({foot, place(0, .5f), place(0, .96f)}, {w, w * .7f, w * .2f}, tint);
    for (Vec3 v : blade_veins)
        for (float sign : {-1.f, 1.f})
            ribs.add_strand({place(0, v.z), place(sign * v.x, v.y)}, {w * .5f, w * .15f}, tint);
}

// Lathe a nut and its cupule in millimetres about the stalk axis.
void acorn(Mesh& nut, Mesh& cup, Vec3 p, Vec3 axis, float scale) {
    Mat4 xf = orient(p, axis, {1, 0, 0}, .001f * scale);
    auto lathe = [&](Mesh& m, std::initializer_list<Vec2> profile, float bumps) {
        constexpr uint32_t sides = 14;
        bool first = true;
        int row = 0;
        for (Vec2 h : profile) {
            uint32_t k = m.positions.size();
            for (uint32_t i = 0; i < sides; ++i) {
                float scale_edge = 1 + ((i + row) % 2 ? bumps : -bumps);
                m.positions.push_back(xf.transform_point(radial(i * kTwoPi / sides) * (h.x * scale_edge) + up * h.y));
                SurfaceAttrs a;
                a.color_jitter = bumps > 0 ? ((i + row) % 2 ? .6f : -.6f) : 0;
                m.attrs.push_back(a);
                if (first) continue;
                uint32_t a0 = k + i, b0 = k + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a0 - sides, b0 - sides, a0, a0, b0 - sides, b0});
            }
            first = false;
            ++row;
        }
    };
    lathe(nut, {{.1f, 3}, {6.2f, 5}, {7.6f, 10}, {7.6f, 17}, {6.4f, 22}, {3.6f, 25.5f}, {.8f, 27.5f}, {.1f, 28}}, 0);
    lathe(cup, {{.8f, -1}, {4.5f, .5f}, {7.6f, 3}, {8.9f, 6.5f}, {8.9f, 9}, {7.7f, 9.6f}}, .055f);
}

struct Oak {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId trunk = out.register_part("Furrowed bole", "tree.trunk");
    PartId roots = out.register_part("Root flare", "tree.root");
    PartId limbs = out.register_part("Scaffold limbs", "tree.branch");
    PartId dead = out.register_part("Pruned stubs", "tree.deadwood");
    PartId twigs = out.register_part("Twigs", "tree.twig");
    PartId foliage = out.register_part("Oak leaves", "tree.foliage");
    PartId fruit = out.register_part("Acorns", "tree.fruit");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId soil = out.register_part("Humus", "ground.soil");
    PartId grass = out.register_part("Shade grass", "ground.grass");
    MaterialId bark, twig, petiole, shell, cap, dry, mould, humus, snow;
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

    Oak(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state) {
        Rng r(seed.child("habit"));
        float typical = r.range(19.6f, 22.2f) * (.62f + .56f * env.age);
        height = clampf(params.get_float("height", typical), 5, 34);
        float girth = r.range(1.12f, 1.32f) * (.45f + .84f * env.age) * height / typical;
        radius = .5f * clampf(params.get_float("dbh", girth), .10f, 1.8f);
        float spread = height * r.range(1.26f, 1.38f);
        reach = .5f * clampf(params.get_float("spread", spread), .4f * height, 1.7f * height);
        density = clampf(params.get_float("density", 1), .2f, 1.6f);
        base = height * r.range(.13f, .16f);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase + 1.1f) * (height * (r.range(.006f, .016f) + .07f * env.wind_damage));
        for (int i = 0; i < root_count; ++i)
            flutes[i] = radial(phase + kTwoPi * i / root_count + r.range(-.24f, .24f));
        spring = 1 - smoothstep(.27f, .43f, env.season);
        autumn = smoothstep(.64f, .80f, env.season);
        marcescent = {.62f, .38f, .07f};
        retention = smoothstep(.15f, .28f, env.season) * (1 - smoothstep(.83f, .97f, env.season));
        tree.name = "Quercus alba";
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto rgb = Spectrum12::from_rgb_and_nir;
        const Spectrum12 cork({.11303f, .12950f, .14510f, .16044f, .17645f, .19209f,
                               .20614f, .22076f, .23801f, .26498f, .29834f, .34945f});
        bark_rgb = cork.to_linear_srgb();
        bark_nir = cork.nir_850nm();
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "White oak bark";
        m.reflectance = cork;
        m.roughness = .92f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_scale = 120;
        m.bump_strength = .55f;
        m.weathering_tint = {.040f, .038f, .029f};
        m.density_kg_m3 = 600;
        m.combustibility = .49f;
        bark = lib.register_material(m);
        m.name = "White oak twig";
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
        const Spectrum12 live({.05887f, .05800f, .05904f, .11512f, .15427f, .09503f,
                               .07169f, .05475f, .34671f, .58129f, .58873f, .58271f});
        const Spectrum12 through({.00008f, .00019f, .00266f, .06880f, .10000f, .04578f,
                               .02240f, .00221f, .26527f, .33891f, .33225f, .32876f});
        const Spectrum12 flush = rgb({.200f, .165f, .085f}, .50f); // Silver-pink down on new leaves
        // Shade foliage lingers yellow-green while the sunlit rim turns first.
        const Vec3 fall[classes] = {{.27f, .165f, .036f}, {.28f, .090f, .030f}, {.23f, .042f, .026f}};
        const char* names[classes] = {"Oak shade leaf", "Oak leaf", "Oak sun leaf"};
        for (int c = 0; c < classes; ++c) {
            float turn = smoothstep(.72f - .04f * c, .84f - .04f * c, env.season);
            float gain = .62f + .12f * c;
            m.name = names[c];
            m.reflectance = blend(blend(live, flush, .7f * spring), rgb(fall[c], .50f), turn);
            m.transmittance = blend(blend(through, flush, .5f * spring), rgb(fall[c] * .72f, .40f), turn);
            // Cell shadows within the shoot deepen the blue end most.
            for (int i = 0; i < 8; ++i) m.reflectance.v[i] *= gain * (i < 3 ? .55f : i < 5 ? .96f : .92f);
            leaf[c] = lib.register_material(m);
        }
        m.name = "Oak petiole";
        m.reflectance = rgb(lerp({.17f, .15f, .050f}, {.22f, .10f, .035f}, autumn), .42f);
        m.transmittance = Spectrum12(.03f);
        petiole = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.roughness = .88f;
        m.coat_weight = 0;
        m.coat_roughness = .80f;
        m.bump_strength = .08f;
        m.name = "Oak dry leaf";
        m.reflectance = rgb({.225f, .125f, .058f}, .44f);
        m.transmittance = rgb({.11f, .055f, .014f}, .25f);
        dry = lib.register_material(m);
        m.name = "Oak leaf mould";
        m.reflectance = rgb({.098f, .056f, .027f}, .25f);
        m.transmittance = rgb({.018f, .010f, .005f}, .08f);
        mould = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.micro_detail = MicroDetailType::WoodGrain;
        m.coat_weight = 0;
        m.bump_scale = 170;
        m.bump_strength = .05f;
        m.roughness = .40f;
        m.name = "Acorn shell";
        float ripe = smoothstep(.62f, .74f, env.season);
        m.reflectance = rgb(lerp({.105f, .125f, .030f}, {.150f, .068f, .020f}, ripe), .33f);
        shell = lib.register_material(m);
        m.roughness = .86f;
        m.name = "Acorn cupule";
        m.reflectance = rgb({.130f, .092f, .055f}, .28f);
        cap = lib.register_material(m);

        m = lib.get(mat_id(B::PineDuffLitter));
        m.name = "Oak humus";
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

    // Alternate buds crowd toward the end of each shoot, so the leaves open in
    // rosettes with bare wood between them.
    void spray(int index) {
        Seed key = seed.child("spray", index);
        Rng r(key);
        int light = index / shapes;
        Prototype p;
        p.name = "Oak spray " + std::to_string(index);
        auto wood = strands("Alternate shoots", twig, twigs, Type::RoundBSpline);
        auto ribs = strands("Petioles and veins", petiole, foliage);
        Mesh leaves = surface("Lobed leaves", leaf[light], foliage);
        leaves.double_sided = true;
        Mesh nuts = surface("Acorns", shell, fruit), cups = surface("Cupules", cap, fruit);
        float size = (.158f - .012f * light) * (1 - .45f * spring);
        bool mast = env.age > .35f && env.season > .47f && env.season < .80f;
        auto hang = [&](Seed bud, Vec3 node, Vec3 dir) {
            Rng b(bud);
            float fate = b.uniform();
            bool withered = fate > retention;
            if (withered && fate > retention + (1 - retention) * marcescent[light]) return;
            float stalk = size * b.range(.08f, .16f);
            Vec3 foot = node + normalize(dir + Vec3{.22f, 0, 0} + b.unit_sphere() * .15f) * stalk;
            Vec3 stray = b.unit_sphere() * .34f;
            Vec3 axis = normalize(dir + stray - Vec3{b.range(.0f, .50f), 0, 0});
            if (withered) axis = normalize(axis - Vec3{.55f, 0, 0});
            Vec3 facing = Vec3{1, 0, 0} + b.unit_sphere() * .50f;
            ribs.add_strand({node, lerp(node, foot, .5f), foot}, {.0013f, .0011f, .0009f}, b.range(-.6f, .6f));
            float pick = b.uniform();
            bool brown = withered || pick < .02f + .16f * autumn;
            MaterialId mat = brown ? dry : pick > .90f ? leaf[light ? light - 1 : 1] : leaf[light];
            float grown_size = size * b.range(.66f, 1.14f);
            float curl = brown ? b.range(.3f, .8f) : 0;
            lobed(leaves, ribs, bud.child("blade"), foot, axis, facing, grown_size, mat, curl);
        };
        auto shoot = [&](Seed k, Vec3 from, Vec3 axis, float len, float thick, int rosette) {
            Rng s(k);
            constexpr int nodes = 5;
            std::vector<Vec3> pts{from};
            std::vector<float> radii{thick};
            for (int i = 1; i <= nodes; ++i) {
                axis = normalize(axis + s.unit_sphere() * .24f + Vec3{.06f, 0, 0});
                pts.push_back(pts.back() + axis * (len / nodes));
                radii.push_back(lerpf(thick, .0016f, float(i) / nodes));
            }
            wood.add_strand(pts, radii, s.range(-.5f, .5f));
            Basis frame = Basis::from_normal(axis);
            float roll = s.uniform() * kTwoPi;
            for (int i = 0; i < rosette; ++i) {
                float back = std::pow((i + s.uniform()) / rosette, 1.7f) * .62f;
                float at_node = nodes * (1 - back);
                int j = std::min(nodes - 1, int(at_node));
                Vec3 node = lerp(pts[j], pts[j + 1], at_node - j);
                Vec3 lateral = frame.to_world(radial(roll + golden * i));
                hang(k.child("bud", i), node, normalize(lateral * (.55f + back) + axis * s.range(.25f, .85f)));
            }
            if (mast && s.chance(.16f)) {
                Vec3 hangs = normalize(frame.to_world(radial(roll)) * .6f - Vec3{1, 0, 0});
                Vec3 neck = pts[2] + hangs * .02f;
                wood.add_strand({pts[2], neck}, {.0018f, .0016f});
                acorn(nuts, cups, neck, hangs, s.range(.85f, 1.1f));
            }
            return pts;
        };
        float len = r.range(.58f, .80f);
        auto stem = shoot(key.child("axis"), {}, normalize(Vec3{r.range(-.05f, .15f), 0, 1}), len, .0062f, 9);
        int laterals = r.range_int(5, 6);
        for (int i = 0; i < laterals; ++i) {
            Seed fork = key.child("fork", i);
            Rng f(fork);
            float sign = i % 2 ? 1.f : -1.f;
            Vec3 dir = normalize(Vec3{f.range(-.25f, .65f), sign * f.range(.65f, 1.1f), f.range(.25f, .95f)});
            float side_len = len * f.range(.42f, .68f);
            shoot(fork, stem[i * 4 / laterals], dir, side_len, .0040f, f.range_int(5, 8));
        }
        p.curves.push_back(std::move(wood));
        for (Mesh* m : {&leaves, &nuts, &cups}) {
            if (m->empty()) continue;
            geom_ops::compute_normals(*m);
            p.meshes.push_back(std::move(*m));
        }
        if (!ribs.empty()) p.curves.push_back(std::move(ribs));
        prototype(std::move(p));
    }

    // Low, wide dome: open-grown limbs run out as far as the tree is tall.
    float envelope(float t, Vec3 dir) const {
        constexpr float belt = .26f;
        float r = t < belt ? std::sqrt(std::max(0.f, 1 - .45f * std::pow((belt - t) / belt, 2.f)))
                           : std::pow(std::max(0.f, 1 - std::pow((t - belt) / (1 - belt), 2.4f)), 1 / 2.4f);
        return reach * r * (1 + .44f * gradient_noise(dir * 1.15f + up * (2.1f * t + phase)));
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
        float top = height * .40f;
        int node = -1;
        for (float z = -.5f; z < top; z += .25f) node = extend(node, axis_at(z), trunk, 0);
        bole_end = node;
    }

    void scaffold(Seed key, int from, Vec3 dir, float level, float share) {
        Rng r(key);
        Vec3 start = tree.nodes[from].pos;
        Vec3 side = cross(up, dir);
        float t = saturate((level - base) / (height - base));
        Vec3 end = axis_at(level) + dir * (envelope(t, dir) * share);
        end.z = level;
        float len = length(end - start);
        int steps = std::max(6, int(len / .42f));
        float sag = std::max(0.f, 1 - 1.6f * (level - start.z) / len) * r.range(.03f, .075f);
        int node = from;
        // Crooked elbows mark every leader lost to shade or storm.
        Vec3 crook, turn = r.unit_sphere();
        float calm = r.range(3, 5), bend = r.range(-.11f, .11f);
        for (int j = 1; j <= steps; ++j) {
            float s = float(j) / steps, arc = std::sin(kPi * s);
            if ((calm -= 1) < 0) {
                float across = r.range(-1.f, 1.f);
                turn = normalize(side * across + up * r.range(-.8f, .9f));
                calm = r.range(2, 5);
            }
            crook = crook * .84f + turn * (.105f * height / 21);
            Vec3 p = lerp(start, end, s) + side * (bend * len * arc) - up * (sag * len * std::sin(kPi * std::sqrt(s)));
            p += crook * smoothstep(0, .22f, s) + up * (len * .10f * s * s * s);
            node = extend(node, p, limbs, 1);
            // Heavy laterals fork off outside the shaded core of the crown.
            if (len > 5 && (j == steps * 2 / 5 || j == steps * 13 / 20)) {
                float sign = (j == steps * 2 / 5) == (bend > 0) ? 1.f : -1.f;
                float splay = sign * r.range(.7f, 1.f);
                Vec3 heading = normalize(dir * .75f + side * splay + up * r.range(.10f, .55f));
                Vec3 q = p, kink;
                int fork = node;
                for (int k = 1; k <= 8; ++k) {
                    kink = kink * .6f + r.unit_sphere() * .10f;
                    q += (heading + kink + up * (.035f * k)) * (len * .042f);
                    fork = extend(fork, q, limbs, 1);
                }
            }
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
            float t = .04f + .93f * std::pow((i + r.uniform()) / lobes, 1.10f);
            Vec3 dir = radial(phase + i * golden + r.range(-.25f, .25f));
            float size = r.range(1.35f, 2.15f) * scale * (1 - .18f * t);
            float shell = std::max(0.f, envelope(t, dir) - .72f * size);
            Vec3 c = axis_at(lerpf(.21f * height, height - .45f * size, t)) + dir * shell;
            if (r.chance(env.wind_damage * (.45f + .30f * dot(dir, radial(phase + 1.1f))))) continue;
            int count = int(126 * density * r.range(.8f, 1.2f));
            Vec3 outward = normalize(dir * .75f + up * (.35f + t));
            for (int j = 0; j < count; ++j) {
                Vec3 d = normalize(r.unit_sphere() + outward * .72f);
                float shellwise = std::pow(r.uniform(), .42f);
                Vec3 q = c + d * Vec3{1, 1, .78f} * (size * shellwise);
                if (q.z > .155f * height) field.push_back({q, -1, 1e9f});
            }
        }
        Rng inner(seed.child("inner light"));
        for (int i = 0; i < int(800 * density); ++i) {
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

    // Loose ash-grey scales hang in overlapping courses, each one free along
    // its lower edge. High on the bole they lengthen into shaggy strips.
    Cork carve(Vec3 dir, float s, float girth, Vec3 p, Vec3 offset, bool main) const {
        float count = std::max(5.f, std::round(kTwoPi * girth / .068f));
        float turn = std::atan2(dir.y, dir.x) / kTwoPi;
        Vec3 q = dir * (girth * 9) + up * (s * 2.f) + offset;
        float drift = gradient_noise(q * .9f) + .40f * gradient_noise(q * 2.4f);
        float f = turn * count + 1.0f * drift + 200;
        float column = std::floor(f);
        float u = f - column;
        column -= count * std::floor(column / count);
        float shag = main ? smoothstep(.12f, .30f, p.z / height) : .5f;
        float v = s / lerpf(.17f, .42f, shag) +
                  5 * value_noise({column * 7.3f, 3.1f, 1.7f}) + .55f * gradient_noise(q * 3.1f);
        float row = std::floor(v);
        v -= row;
        float loose = value_noise({column * 5.7f, row * 3.9f, 8.2f});
        float side = smoothstep(.0f, .15f, u) * smoothstep(1.f, .88f, u);
        float scale = side * smoothstep(.0f, .06f, v) * (.50f + .50f * (1 - v)) * (.72f + .42f * loose);
        float mature = main ? 1.f : .30f + .70f * saturate((girth - .04f) / .14f);
        float grain = gradient_noise(p * Vec3{44, 44, 13} + offset);
        Cork c;
        c.open = saturate(1.25f * scale);
        c.height = std::min(.020f, girth * .055f) * (.4f + .8f * env.age) * mature * (scale - .55f + .15f * grain);
        c.tone = bark_rgb * Vec3{.92f, 1.f, 1.10f} * lerpf(.30f, 1.20f, smoothstep(.05f, .52f, scale)) *
                 (.88f + .26f * loose + .20f * grain);
        c.nir = bark_nir * lerpf(.45f, 1.1f, c.open);
        float lichen = smoothstep(.12f, .42f, fbm(p * 2.8f + offset, 4));
        c.tone = lerp(c.tone, {.235f, .260f, .190f}, lichen * c.open * (.12f + .30f * env.weathering));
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
        opts.radial_segments_base = main ? 310 : std::clamp(int(270 * girth), 9, 64);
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
                p += h * (radius * (flare * flare * (.12f + .62f * lobe) + swell));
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
            float len = radius * r.range(2.6f, 4.0f);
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
        h.preferred_target_z = height * .38f;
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
            p.name = "Cast oak leaves";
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
                float size = r.range(.10f, .16f), curl = r.range(.0f, .7f);
                lobed(cast, stalks, key.child("blade", j), foot, dir, facing, size, mat, curl);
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

        Prototype mast;
        mast.name = "Shed acorn";
        Mesh nut = surface("Shed nut", shell, litter), cup = surface("Shed cupule", cap, litter);
        acorn(nut, cup, {}, up, 1);
        for (Mesh* part : {&nut, &cup}) {
            geom_ops::compute_normals(*part);
            mast.meshes.push_back(std::move(*part));
        }
        uint32_t shed = out.prototypes.size();
        prototype(std::move(mast));
        for (int i = 0; i < int(420 * (.25f + .75f * fallen) * (1 - env.snow_load)); ++i) {
            Rng r(seed.child("mast", i));
            float dist = radius * 1.2f + .95f * reach * std::sqrt(r.uniform());
            Vec3 p = lie(radial(r.uniform() * kTwoPi) * dist);
            float size = r.range(.8f, 1.2f);
            p.z = std::max(0.f, p.z) + .008f * size;
            Vec3 lay = radial(r.uniform() * kTwoPi);
            out.instances[shed].add(orient(p, lay + up * r.range(-.15f, .2f), up, size));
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
        // Massive lower limbs leave almost level, then ever steeper ones above.
        constexpr int count = 11;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("scaffold", i);
            Rng r(key);
            float t = i / (count - 1.f);
            float from = lerpf(base * .92f, .39f * height, std::pow(t, .8f)) + r.range(-.2f, .2f);
            float level = height * lerpf(.245f, .90f, std::pow(t, 1.12f)) + r.range(-.5f, .5f);
            float turn = phase + golden * i + r.range(-.25f, .25f);
            float share = r.range(.66f, .80f) * (1 - .22f * t);
            scaffold(key, at(from), radial(turn), level, share);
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
    out.asset_name = "white_oak";
    out.category = "vegetation.tree";
    Oak(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("white_oak", "vegetation.tree",
                    "Monumental spreading white oak (Quercus alba) with ash-grey scaly bark",
                    generate)
