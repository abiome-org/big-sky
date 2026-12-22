#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int leaf_variants = 8;
constexpr int stone_variants = 9;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis b = Basis::from_normal(axis);
    Vec3 x = b.to_world(radial(roll)) * scale;
    return Mat4::from_basis(x, cross(b.normal, x), b.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

// Sampled centreline of a cane. Laterals attach to the same points that the
// spline is built from, so no shoot leaves its parent.
struct Cane {
    std::vector<Vec3> points;
    std::vector<float> radii;

    Vec3 at(float t) const {
        float x = saturate(t) * float(points.size() - 1);
        size_t i = std::min(size_t(x), points.size() - 2);
        return lerp(points[i], points[i + 1], x - float(i));
    }
    float radius(float t) const {
        float x = saturate(t) * float(points.size() - 1);
        size_t i = std::min(size_t(x), points.size() - 2);
        return lerpf(radii[i], radii[i + 1], x - float(i));
    }
    Vec3 direction(float t) const {
        float x = saturate(t) * float(points.size() - 1);
        size_t i = std::min(size_t(x), points.size() - 2);
        return normalize(points[i + 1] - points[i]);
    }
};

struct Thicket {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId stem_part = out.register_part("Clonal canes", "tree.trunk");
    PartId twig_part = out.register_part("Leafy shoots", "tree.twig");
    PartId foliage = out.register_part("Linear leaves", "tree.foliage");
    PartId catkin_part = out.register_part("Catkins", "tree.flower");
    PartId bar = out.register_part("Point bar sand", "ground.soil");
    PartId cobble_part = out.register_part("River cobbles", "ground.rock");
    PartId litter = out.register_part("Flood wrack", "ground.litter");
    PartId sedge_part = out.register_part("Bank sedge", "ground.grass");
    MaterialId old_bark, young_bark, dead_bark, green, silver, yellow, catkin, sand, stone, wrack, sedge;
    float height, half_length, half_width, slope, flow, leaf_cover, autumn;
    std::array<uint32_t, leaf_variants> sprays{};
    CurveSet old_canes, young_canes, dead_canes, laterals;

    Thicket(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(3.35f, 3.85f) * (.72f + .43f * env.age)), 1.2f, 6);
        half_length = .5f * clampf(params.get_float("length", 5.0f), 2, 12);
        half_width = .5f * clampf(params.get_float("width", 3.0f), 1.2f, 8);
        flow = r.range(-.16f, .16f);
        slope = 1.6f;
        // Leaf-out runs from early spring to the first hard frosts.
        leaf_cover = smoothstep(.12f, .3f, env.season) * (1 - smoothstep(.8f, .97f, env.season));
        leaf_cover *= 1 - .92f * env.burn_severity;
        autumn = smoothstep(.62f, .82f, env.season);
        materials();
        old_canes = strands("Grey canes", old_bark, stem_part, Type::RoundBSpline);
        young_canes = strands("Red-brown canes", young_bark, stem_part, Type::RoundBSpline);
        dead_canes = strands("Dead canes", dead_bark, stem_part, Type::RoundBSpline);
        laterals = strands("Lateral branches", young_bark, twig_part, Type::RoundBSpline);
        auto& h = out.terrain_hint;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 3.4f;
        h.slope_deg = slope;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = height * .46f;
        h.preferred_camera_dist = height * 1.8f;
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto opaque = [&](B base, const char* name, Vec3 color, float nir, float rough, float bump, float scale) {
            auto m = lib.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = color * .55f;
            return m;
        };
        auto bark = opaque(B::PonderosaBarkOuter, "Sandbar willow grey bark", {.142f, .116f, .096f}, .225f, .74f, .16f, 90);
        bark.density_kg_m3 = 405;
        old_bark = lib.register_material(bark);
        bark = opaque(B::PonderosaBarkOuter, "Sandbar willow red shoot", {.152f, .062f, .036f}, .27f, .52f, .06f, 150);
        bark.coat_weight = .16f;
        bark.coat_roughness = .34f;
        young_bark = lib.register_material(bark);
        dead_bark = lib.register_material(
            opaque(B::WeatheredTimber, "Dead willow cane", {.245f, .222f, .196f}, .34f, .9f, .2f, 120));

        auto leaf = lib.get(mat_id(B::LiveGrass));
        leaf.name = "Salix exigua leaf";
        leaf.reflectance = {
            {.04504f, .04565f, .04907f, .10317f, .13217f, .08396f, .0627f, .0453f, .31644f, .45946f, .45966f, .45253f}};
        leaf.transmittance = {
            {.0003f, .0005f, .0054f, .0688f, .0953f, .0476f, .0252f, .0046f, .2415f, .3765f, .3855f, .3801f}};
        leaf.roughness = .47f;
        leaf.coat_weight = .22f;
        leaf.coat_roughness = .36f;
        leaf.bump_strength = .03f;
        leaf.weathering_tint = {.052f, .062f, .034f};
        leaf.density_kg_m3 = 760;
        // Leaves turn a clear lemon yellow while the red edge collapses.
        Spectrum12 turned = Spectrum12::from_rgb_and_nir({.37f, .262f, .034f}, .47f);
        Spectrum12 turned_through = Spectrum12::from_rgb_and_nir({.28f, .19f, .016f}, .39f);
        for (int i = 0; i < Spectrum12::kBands; ++i) {
            leaf.reflectance.v[i] = lerpf(leaf.reflectance.v[i], turned.v[i], .62f * autumn);
            leaf.transmittance.v[i] = lerpf(leaf.transmittance.v[i], turned_through.v[i], .62f * autumn);
        }
        green = lib.register_material(leaf);
        auto felt = leaf;
        felt.name = "Salix exigua silky leaf";
        for (int i = 0; i < Spectrum12::kBands; ++i) {
            // Appressed hairs scatter all visible bands before the pigment.
            felt.reflectance.v[i] = leaf.reflectance.v[i] + (i < 9 ? .062f : .018f);
            felt.transmittance.v[i] *= .74f;
        }
        felt.roughness = .62f;
        felt.coat_weight = .1f;
        felt.weathering_tint = {.095f, .108f, .08f};
        silver = lib.register_material(felt);
        auto old = leaf;
        old.name = "Senescent willow leaf";
        old.reflectance = turned;
        old.transmittance = turned_through;
        old.weathering_tint = {.17f, .1f, .03f};
        yellow = lib.register_material(old);

        catkin = lib.register_material(
            opaque(B::MossLichen, "Willow catkin", {.36f, .31f, .13f}, .47f, .9f, .1f, 400));
        // vertex_albedo supplies the mean colour of both ground materials.
        sand = lib.register_material(
            opaque(B::GravelRoad, "Damp point bar sand", {.168f, .139f, .105f}, .215f, .88f, .3f, 260));
        auto pebble = opaque(B::SierraGranite, "Tumbled river cobble", {.212f, .194f, .168f}, .25f, .63f, .05f, 70);
        pebble.micro_detail = MicroDetailType::StuccoTrowel;
        pebble.moisture_darkening = .52f;
        stone = lib.register_material(pebble);
        wrack = lib.register_material(
            opaque(B::PonderosaNeedleDry, "Flood wrack", {.182f, .122f, .072f}, .33f, .85f, .05f, 200));
        auto blade = lib.get(mat_id(B::LiveGrass));
        blade.name = "Bank sedge";
        blade.weathering_tint = {.05f, .06f, .02f};
        sedge = lib.register_material(blade);
    }

    // -- Ground ---------------------------------------------------------

    float plane(float x, float y) const { return std::tan(deg_to_rad(slope)) * (.8f * x + .6f * y); }

    // Distance from the clump, with an irregular margin so that no outline
    // of the authored bar is legible against the surrounding terrain.
    float reach(Vec3 p) const {
        Vec2 q{p.x / (half_length + 1.0f), p.y / (half_width + 1.25f)};
        return length(q) + .17f * fbm(p * .9f + Vec3{4, 7, 1}, 3);
    }

    // The bar aggrades where canes slow the flood and is scoured in chutes
    // on both sides of the clump.
    float bar_height(float x, float y) const {
        Vec3 p{x, y, 0};
        float d = reach(p);
        float inside = 1 - smoothstep(.72f, 1.04f, d);
        Vec3 along = radial(flow), across = cross(up, along);
        float s = dot(p, along), n = dot(p, across);
        float mound = .15f * std::exp(-(s * s / (half_length * half_length) + n * n / (half_width * half_width)));
        float chute = .05f * std::exp(-9 * (n - half_width * .93f) * (n - half_width * .93f));
        float phase = 24 * s + 5.5f * fbm(p * Vec3{.8f, .8f, 1}, 3);
        float ripple = .0045f * std::sin(phase) * smoothstep(-.1f, .35f, gradient_noise(p * .9f));
        float lumps = .034f * fbm(p * 1.7f, 4) + .007f * gradient_noise(p * 9);
        return plane(x, y) + inside * (.028f + mound - chute + lumps + ripple) - .075f * (1 - inside);
    }

    Vec3 on_bar(Vec3 p) const { return {p.x, p.y, std::max(bar_height(p.x, p.y), plane(p.x, p.y))}; }

    void sandbar() {
        Mesh m;
        m.name = "Sandbar";
        m.default_material = sand;
        m.default_part = bar;
        float ex = half_length + 1.45f, ey = half_width + 1.6f;
        constexpr float step = .034f;
        int nx = int(2 * ex / step), ny = int(2 * ey / step);
        std::vector<int> ids(size_t(nx + 1) * (ny + 1), -1);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = -ex + 2 * ex * i / nx, y = -ey + 2 * ey * j / ny;
                Vec3 p{x, y, bar_height(x, y)};
                if (p.z < plane(x, y) - .06f)
                    continue;
                ids[size_t(j) * (nx + 1) + i] = int(m.positions.size());
                m.positions.push_back(p);
                float d = reach({x, y, 0});
                float across_bar = dot(Vec3{x, y, 0}, cross(up, radial(flow))) / half_width;
                float chute = smoothstep(.45f, 1.05f, across_bar) * (1 - smoothstep(1.35f, 1.8f, across_bar));
                float wet = saturate(.1f + .7f * env.moisture + .75f * chute + 1.1f * fbm({x * .55f, y * .9f, 3}, 3));
                float silt = smoothstep(-.12f, .4f, fbm({x * 1.3f, y * 1.3f, 9}, 4));
                Vec3 c = lerp({.176f, .146f, .11f}, {.094f, .076f, .056f}, silt * .8f);
                c = lerp(c, {.171f, .149f, .122f}, smoothstep(.78f, 1.02f, d));
                c *= 1 - .3f * wet * (1 - smoothstep(.8f, 1, d));
                m.vertex_albedo.emplace_back(c, c.x * 1.24f);
                SurfaceAttrs a;
                a.moisture = wet * .72f * (1 - smoothstep(.66f, .95f, d));
                a.color_jitter = clampf(.8f * gradient_noise({x * 6, y * 6, 2}), -1, 1);
                a.height_above_ground = .5f;
                m.attrs.push_back(a);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                size_t k = size_t(j) * (nx + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + nx + 1], c = ids[k + nx + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0)
                    continue;
                for (int v : {a, b, c, a, c, d})
                    m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    void cobbles() {
        std::array<uint32_t, stone_variants> ids{};
        constexpr Vec3 lithology[] = {{.215f, .198f, .174f}, {.142f, .136f, .13f},  {.262f, .235f, .19f},
                                      {.176f, .116f, .086f}, {.088f, .088f, .087f}, {.298f, .283f, .258f},
                                      {.166f, .156f, .13f},  {.196f, .157f, .118f}, {.121f, .127f, .115f}};
        for (int i = 0; i < stone_variants; ++i) {
            Seed key = seed.child("cobble", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 7;
            o.fracture_strength = .17f;
            o.ridge_strength = .13f;
            o.micro_roughness = .006f;
            o.flatten_bottom = .05f;
            o.material = stone;
            o.part = cobble_part;
            float wide = r.range(.64f, .92f);
            float thick = r.range(.4f, .64f);
            Mesh m = geom_ops::make_displaced_rock(key, {1, wide, thick}, o);
            geom_ops::ensure_attrs(m);
            Vec3 vein_axis = r.unit_sphere();
            bool veined = r.chance(.35f);
            m.vertex_albedo.clear();
            for (size_t v = 0; v < m.positions.size(); ++v) {
                Vec3 p = m.positions[v];
                float tone = 1 + .34f * fbm(p * 2.6f + vein_axis * 9, 4);
                float vein = std::abs(dot(p, vein_axis) + .1f * fbm(p * 3, 3) - .16f);
                Vec3 c = lithology[i] * tone;
                if (veined)
                    c = lerp(c, {.42f, .4f, .37f}, 1 - smoothstep(.012f, .034f, vein));
                m.vertex_albedo.emplace_back(c, luminance(c) * 1.17f);
                auto& a = m.attrs[v];
                a.height_above_ground = 1;
                a.sky_exposure = saturate(.5f + .5f * m.normals[v].z);
                a.ao = saturate(.62f + .6f * p.z);
            }
            m.uvs.clear();
            m.tangents.clear();
            Prototype p;
            p.name = "Cobble " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            ids[i] = out.add_prototype(std::move(p));
            out.instances.push_back({ids[i], {}, {}});
        }
        float ex = half_length + 1.45f, ey = half_width + 1.7f;
        // Imbricated coarse lag first, then the gravel that fills between it.
        struct Class {
            const char* tag;
            int count;
            float small, large, bias;
        };
        float area = ex * ey / 11.5f;
        const Class classes[] = {{"boulder", int(30 * area), .08f, .17f, 1.9f},
                                 {"lag", int(1000 * area), .026f, .088f, 2.1f},
                                 {"gravel", int(6400 * area), .0085f, .03f, 1.9f}};
        for (const auto& grade : classes)
            for (int i = 0; i < grade.count; ++i) {
                Rng r(seed.child(grade.tag, i));
                Vec2 d = r.disk();
                Vec3 p{d.x * ex, d.y * ey, 0};
                float edge = reach(p);
                // Sheltered sand among the canes, a stony lag on the scoured flanks.
                // Flood threads stretch the patches along the channel and let
                // the lag thin out gradually into the surrounding bar.
                float s = dot(p, radial(flow)), n = dot(p, cross(up, radial(flow)));
                float thread = fbm(Vec3{s * .42f, n * 1.35f, 5}, 4);
                float lag = .2f + .52f * smoothstep(.36f, .82f, edge) + 1.5f * thread;
                lag *= 1 - smoothstep(.8f, 1.5f, edge + .6f * thread);
                lag *= .3f + .95f * smoothstep(-.7f, .75f, n / half_width - .45f * s / half_length);
                bool keep = r.chance(saturate(lag));
                float size = lerpf(grade.small, grade.large, std::pow(r.uniform(), grade.bias));
                float bury = r.range(-.12f, .3f);
                Vec3 lean = up + radial(flow + kPi) * r.range(.0f, .34f);
                lean += radial(r.uniform() * kTwoPi) * .13f;
                float yaw = r.uniform() * kTwoPi;
                float shade = r.range(.72f, 1.16f);
                int kind = r.range_int(0, stone_variants - 1);
                if (!keep)
                    continue;
                p = on_bar(p) + up * (size * bury);
                InstanceState st;
                st.instance_id = uint32_t(i);
                st.tint_scale = Vec3(shade);
                st.moisture = .45f * saturate(.35f - p.z * 1.6f) * (.3f + env.moisture);
                out.instances[ids[kind]].add(orient(p, lean, yaw, size), st);
            }
    }

    // -- Plant ----------------------------------------------------------

    // A shallow V-section blade, recurved along its length.
    void leaf(Mesh& m, Vec3 base, Vec3 axis, Vec3 face, float len, float width, float curl, float tint,
              MaterialId mat) const {
        constexpr std::array<float, 6> ts{0, .14f, .36f, .62f, .84f, 1};
        constexpr std::array<float, 6> ws{.12f, .72f, 1, .86f, .42f, 0};
        Vec3 side = normalize(cross(axis, face));
        Vec3 normal = cross(side, axis);
        uint32_t first = uint32_t(m.positions.size());
        for (size_t i = 0; i < ts.size(); ++i) {
            float t = ts[i], w = .5f * width * ws[i];
            Vec3 mid = base + axis * (len * t * (1 - .22f * curl * curl * t)) - normal * (len * curl * t * t);
            int columns = i + 1 == ts.size() ? 1 : 3;
            for (int k = 0; k < columns; ++k) {
                float s = columns == 1 ? 0 : float(k - 1);
                m.positions.push_back(mid + side * (w * s) + normal * (.34f * w * std::abs(s)));
                m.uvs.push_back({.5f + .5f * s, t});
                SurfaceAttrs a;
                a.color_jitter = tint;
                a.ao = .86f;
                a.sky_exposure = .72f;
                a.height_above_ground = 2;
                m.attrs.push_back(a);
            }
        }
        for (uint32_t i = 0; i + 1 < ts.size(); ++i) {
            uint32_t a = first + 3 * i;
            if (i + 2 == ts.size()) {
                m.indices.insert(m.indices.end(), {a, a + 1, a + 3, a + 1, a + 2, a + 3});
                m.face_materials.insert(m.face_materials.end(), 2, mat);
            } else {
                m.indices.insert(m.indices.end(), {a, a + 1, a + 4, a, a + 4, a + 3, a + 1, a + 2, a + 5, a + 1,
                                                   a + 5, a + 4});
                m.face_materials.insert(m.face_materials.end(), 4, mat);
            }
        }
    }

    void leaf_run(Mesh& leaves, Rng& r, const Cane& stem, float from, float spacing, float vigor, float len) {
        float phase = r.uniform() * kTwoPi;
        int count = std::max(3, int(len * (1 - from) / spacing));
        for (int i = 0; i < count; ++i) {
            float jitter = r.uniform();
            float t = from + (1 - from) * (i + .7f * jitter) / count;
            Vec3 along = stem.direction(t);
            float turn = phase + golden * i + r.range(-.3f, .3f);
            Vec3 out_dir = Basis::from_normal(along).to_world(radial(turn));
            float open = r.range(.42f, 1.0f) * (1.25f - .62f * t);
            Vec3 axis = normalize(along * std::cos(open) + out_dir * std::sin(open));
            Vec3 face = normalize(along - axis * dot(along, axis) + r.unit_sphere() * .34f);
            // Blades are longest just below the tip bud cluster.
            float size = vigor * lerpf(.066f, .104f, smoothstep(0, .55f, t)) * (1 - .5f * smoothstep(.8f, 1, t));
            size *= r.range(.78f, 1.18f);
            float width = size * r.range(.074f, .098f);
            float curl = r.range(-.04f, .33f);
            float tint = r.range(-.75f, .65f);
            float pick = r.uniform();
            MaterialId mat = pick < .55f ? green : silver;
            if (pick > .985f - .2f * autumn * (1.3f - t))
                mat = yellow;
            if (!r.chance(leaf_cover))
                continue;
            leaf(leaves, stem.at(t), axis, face, size, width, curl, tint, mat);
        }
    }

    void shoots() {
        for (int v = 0; v < leaf_variants; ++v) {
            Seed key = seed.child("shoot", v);
            Rng r(key);
            Prototype p;
            p.name = "Willow shoot " + std::to_string(v);
            auto wood = strands("Shoot", young_bark, twig_part, Type::RoundBSpline);
            auto fuzz = strands("Catkins", catkin, catkin_part, Type::FlatLinear);
            Mesh leaves;
            leaves.name = "Linear leaves";
            leaves.default_material = green;
            leaves.default_part = foliage;
            float len = r.range(.34f, .5f);
            Vec3 bow = radial(r.uniform() * kTwoPi);
            bow *= r.range(.03f, .075f);
            Cane stem;
            for (int i = 0; i <= 8; ++i) {
                float t = i / 8.f;
                stem.points.push_back(up * (len * t) + bow * (t * t));
                stem.radii.push_back(lerpf(.0021f, .0007f, t));
            }
            wood.add_strand(stem.points, stem.radii);
            leaf_run(leaves, r, stem, .05f, .0098f, 1, len);
            int forks = 2 + v % 3;
            for (int k = 0; k < forks; ++k) {
                float t = .14f + .5f * (k + r.uniform()) / forks;
                Vec3 along = stem.direction(t);
                Vec3 side = Basis::from_normal(along).to_world(radial(golden * k + v));
                Vec3 dir = normalize(along + side * r.range(.4f, .72f));
                float reach_len = len * r.range(.34f, .56f);
                Cane fork;
                for (int i = 0; i <= 5; ++i) {
                    float u = i / 5.f;
                    fork.points.push_back(stem.at(t) + dir * (reach_len * u) + along * (.16f * reach_len * u * u));
                    fork.radii.push_back(lerpf(.0014f, .0005f, u));
                }
                wood.add_strand(fork.points, fork.radii);
                leaf_run(leaves, r, fork, .12f, .0112f, .82f, reach_len);
            }
            // Catkins open with the leaves on short lateral spurs.
            float bloom = 1 - smoothstep(.0f, .17f, std::abs(env.season - .3f));
            for (int k = 0; k < 4; ++k) {
                float t = .3f + .16f * k;
                Vec3 side = Basis::from_normal(stem.direction(t)).to_world(radial(golden * k + 1.1f * v));
                Vec3 dir = normalize(side + up * r.range(.4f, 1.1f));
                float size = r.range(.022f, .038f);
                bool open = r.chance(bloom);
                if (!open)
                    continue;
                Vec3 foot = stem.at(t) + dir * .008f;
                wood.add_strand({stem.at(t), foot, foot + dir * size}, {.0008f, .0011f, .0006f});
                for (int s = 0; s < 70; ++s) {
                    Vec3 q = foot + dir * (size * s / 70);
                    Vec3 d = Basis::from_normal(dir).to_world(radial(golden * s));
                    fuzz.add_strand({q, q + (d + dir * .4f) * .0052f}, {.0006f, .0004f});
                }
            }
            if (!leaves.empty()) {
                geom_ops::compute_normals(leaves);
                p.meshes.push_back(std::move(leaves));
            }
            p.curves.push_back(std::move(wood));
            if (!fuzz.empty())
                p.curves.push_back(std::move(fuzz));
            sprays[v] = out.add_prototype(std::move(p));
            out.instances.push_back({sprays[v], {}, {}});
        }
    }

    void place_shoot(Rng& r, Vec3 p, Vec3 dir, float scale, float top) {
        int kind = r.range_int(0, leaf_variants - 1);
        float roll = r.uniform() * kTwoPi;
        float light = r.range(.8f, 1.14f) * lerpf(.86f, 1.06f, top);
        float warm = r.range(.93f, 1.1f);
        InstanceState st;
        st.instance_id = uint32_t(r.next_u64());
        st.tint_scale = Vec3{light * warm, light, light * (1.9f - warm)};
        for (auto& g : out.instances)
            if (g.prototype_index == sprays[kind])
                g.add(orient(p, dir, roll, scale), st);
    }

    void cane(Seed key, Vec3 base, Vec3 lean, float tall, bool sucker) {
        Rng r(key);
        bool dead = r.chance(.045f + .1f * env.weathering * env.age);
        bool snapped = r.chance(.75f * env.wind_damage);
        float girth = clampf(.0042f * tall * r.range(.8f, 1.25f), .003f, .026f);
        // Canes flex downstream and splay towards light as they load up.
        float sag = r.range(.1f, .27f) * tall + .5f * tall * env.snow_load;
        Vec3 drift = radial(flow) * (r.range(-.05f, .2f) * tall);
        Vec3 wander = radial(r.uniform() * kTwoPi) * (.026f * tall);
        float phase = r.uniform() * kTwoPi;
        float visible = snapped ? r.range(.35f, .7f) : 1;
        Cane stem;
        constexpr int steps = 15;
        for (int i = 0; i <= steps; ++i) {
            float t = visible * i / steps;
            Vec3 p = base + lean * (tall * t * (.36f + .64f * t)) + drift * (t * t);
            p += wander * std::sin(5.2f * t + phase) * t;
            p.z = base.z - .1f + (tall + .1f) * t - sag * length(lean) * t * t * t;
            stem.points.push_back(p);
            stem.radii.push_back(std::max(.0012f, girth * std::pow(1 - .93f * t, .82f)));
        }
        bool grey = girth > .0105f;
        auto& set = dead ? dead_canes : grey ? old_canes : young_canes;
        set.add_strand(stem.points, stem.radii, r.range(-.8f, .8f));
        float first = sucker ? .1f : r.range(.1f, .36f);
        int count = std::max(4, int(tall * (1 - first) * (dead ? 2.2f : 6.6f)));
        float turn = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            Rng b(key.child("lateral", i));
            float t = first + (1 - first) * (i + b.uniform()) / count;
            Vec3 along = stem.direction(t);
            Vec3 side = Basis::from_normal(along).to_world(radial(turn + golden * i));
            float open = b.range(.36f, .78f);
            Vec3 dir = normalize(along * std::cos(open) + side * std::sin(open) + up * .16f);
            float len = tall * lerpf(.25f, .06f, t) * b.range(.6f, 1.25f);
            Cane twig;
            Vec3 foot = stem.at(t);
            float droop = b.range(.02f, .16f) + .4f * env.snow_load;
            for (int k = 0; k <= 5; ++k) {
                float u = k / 5.f;
                twig.points.push_back(foot + dir * (len * u) + up * (len * (.22f * u * u - droop * u * u * u)));
                twig.radii.push_back(lerpf(std::min(.0042f, stem.radius(t) * .62f), .0011f, u));
            }
            (dead ? dead_canes : laterals).add_strand(twig.points, twig.radii, b.range(-.8f, .8f));
            if (dead)
                continue;
            float scale = b.range(.84f, 1.16f);
            float top = saturate(foot.z / height);
            place_shoot(b, twig.at(.97f), twig.direction(.9f), scale, top);
            int extra = std::clamp(int(len / .125f), 1, 4);
            for (int k = 0; k < extra; ++k) {
                float u = .18f + .72f * (k + b.uniform()) / extra;
                Vec3 local = twig.direction(u);
                Vec3 off = Basis::from_normal(local).to_world(radial(golden * k + turn));
                Vec3 aim = normalize(local + off * b.range(.4f, .95f) + up * .2f);
                place_shoot(b, twig.at(u), aim, scale * b.range(.68f, .95f), top);
            }
        }
        if (!dead && !snapped)
            place_shoot(r, stem.points.back(), stem.direction(.98f), 1.05f, 1);
    }

    void clump() {
        // Root suckers rise in patches from a shared lateral root system.
        struct Genet {
            float x, y, vigor;
        };
        constexpr Genet genets[] = {{-.66f, .1f, .84f}, {-.34f, -.4f, .9f}, {-.28f, .36f, .98f}, {.02f, -.05f, 1.06f},
                                    {.3f, .42f, .9f},   {.36f, -.34f, 1},   {.66f, .06f, .82f},  {.86f, -.24f, .56f},
                                    {-.9f, -.22f, .52f}};
        Vec3 along = radial(flow), across = cross(up, along);
        int id = 0;
        for (const auto& g : genets) {
            Rng r(seed.child("genet", id));
            Vec3 center = along * (g.x * half_length * .82f) + across * (g.y * half_width * .8f);
            int canes = int(r.range(11, 17) * (.6f + .5f * g.vigor));
            float vigor = g.vigor * r.range(.93f, 1.06f);
            for (int i = 0; i < canes; ++i) {
                Seed key = seed.child("cane", id * 64 + i);
                Rng c(key.child("site"));
                Vec2 d = c.disk();
                Vec3 offset = along * (d.x * .56f) + across * (d.y * .44f);
                Vec3 base = on_bar(center + offset);
                Vec3 from_middle{base.x / half_length, base.y / half_width, 0};
                Vec3 lean = offset * c.range(.2f, .5f);
                lean += from_middle * c.range(.04f, .2f);
                float edge = length(d);
                float vary = c.uniform();
                float tall = .87f * height * vigor * (1.04f - .4f * edge * edge) * lerpf(.52f, 1.06f, std::sqrt(vary));
                cane(key, base, lean, tall, false);
            }
            ++id;
        }
        for (int i = 0; i < 58; ++i) {
            Seed key = seed.child("sucker", i);
            Rng r(key.child("site"));
            float a = i * golden;
            float ring = r.range(.58f, 1.12f);
            Vec3 p = along * (std::cos(a) * half_length * ring) + across * (std::sin(a) * half_width * ring);
            Vec3 lean = normalize(p) * r.range(.05f, .3f);
            cane(key, on_bar(p), lean, height * r.range(.12f, .38f), true);
        }
    }

    // -- Litter ---------------------------------------------------------

    void debris() {
        auto twigs = strands("Stranded wood", dead_bark, litter, Type::RoundBSpline);
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("wrack", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * half_length * 1.15f, d.y * half_width * 1.2f, 0};
            // Floods strand wood along the flow against the upstream canes.
            Vec3 dir = radial(flow + kHalfPi + r.normal(0, .5f));
            float len = r.range(.16f, .95f);
            float w = len * r.range(.007f, .017f);
            Vec3 bend = cross(up, dir) * (len * r.range(-.12f, .12f));
            std::vector<Vec3> pts;
            std::vector<float> radii;
            for (int k = 0; k <= 5; ++k) {
                float u = k / 5.f;
                Vec3 q = on_bar(p + dir * (len * (u - .5f)) + bend * (4 * u * (1 - u)));
                pts.push_back(q + up * (w * .7f + .008f * std::sin(9 * u + i)));
                radii.push_back(w * (1 - .55f * u));
            }
            twigs.add_strand(pts, radii, r.range(-.8f, .5f));
        }
        out.curves.push_back(std::move(twigs));

        Prototype cast;
        cast.name = "Shed willow leaves";
        Mesh fallen;
        fallen.default_material = wrack;
        fallen.default_part = litter;
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 d = r.disk() * .2f;
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis = normalize(axis + up * r.range(-.02f, .1f));
            Vec3 face = normalize(up + r.unit_sphere() * .4f);
            float size = r.range(.045f, .09f);
            float curl = r.range(-.15f, .2f);
            float tint = r.range(-.9f, .8f);
            bool fresh = r.chance(.14f + .4f * autumn);
            leaf(fallen, {d.x, d.y, .004f}, axis, face, size, size * .085f, curl, tint, fresh ? yellow : wrack);
        }
        geom_ops::compute_normals(fallen);
        cast.meshes.push_back(std::move(fallen));
        uint32_t id = out.add_prototype(std::move(cast));
        InstanceGroup group{id, {}, {}};
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("cast", i));
            Vec2 d = r.disk();
            Vec3 p = on_bar({d.x * half_length * 1.08f, d.y * half_width * 1.12f, 0});
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.05f));
            float yaw = r.uniform() * kTwoPi;
            group.add(orient(p, up, yaw, r.range(.75f, 1.2f)), st);
        }
        out.instances.push_back(std::move(group));

        auto blades = strands("Bank sedge", sedge, sedge_part, Type::FlatLinear);
        auto straw = strands("Sedge thatch", mat_id(B::DryGrass), sedge_part, Type::FlatLinear);
        for (int i = 0; i < 58; ++i) {
            Seed key = seed.child("sedge", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            float ring = r.range(.62f, 1.16f);
            Vec3 base{std::cos(a) * half_length * ring, std::sin(a) * half_width * ring, 0};
            float size = r.range(.1f, .34f);
            int count = r.range_int(26, 80);
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("blade", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 p = on_bar(base + splay * (.2f * size)) - up * .01f;
                float tall = size * b.range(.55f, 1.15f);
                Vec3 lean = splay * (tall * .7f) + radial(flow) * (.12f * tall);
                float w = b.range(.0011f, .0021f);
                float bend = length(d);
                bool dry = b.chance(.24f + .55f * autumn);
                (dry ? straw : blades)
                    .add_strand({p, p + lean * .22f + up * (tall * .52f), p + lean * .68f + up * (tall * .88f),
                                 p + lean * 1.2f + up * (tall * (1.02f - .4f * bend))},
                                {w, w * .95f, w * .6f, .0001f}, b.range(-.8f, .8f));
            }
        }
        out.curves.push_back(std::move(blades));
        out.curves.push_back(std::move(straw));
    }

    // Occlusion from the canopy belongs on the bar. The shared prototypes
    // carry authored attributes, so bake a view that omits their meshes.
    void bake_ground() {
        std::vector<std::vector<std::vector<SurfaceAttrs>>> authored;
        for (auto& p : out.prototypes) {
            auto& list = authored.emplace_back();
            for (auto& m : p.meshes)
                list.push_back(m.attrs);
        }
        AttrBakeOptions o;
        o.ao_radius = .16f;
        o.compute_height = false;
        o.compute_curvature = false;
        geom_ops::populate_surface_attrs(out, o);
        for (size_t i = 0; i < authored.size(); ++i)
            for (size_t j = 0; j < authored[i].size(); ++j)
                out.prototypes[i].meshes[j].attrs = std::move(authored[i][j]);
    }

    void grow() {
        shoots();
        sandbar();
        cobbles();
        clump();
        debris();
        for (auto* c : {&old_canes, &young_canes, &dead_canes, &laterals})
            if (!c->empty())
                out.curves.push_back(std::move(*c));
        bake_ground();
        double wood = 0;
        for (const auto& c : out.curves)
            if (c.part == stem_part || c.part == twig_part)
                for (uint32_t i : c.indices)
                    wood += length(c.vertices[i + 2].xyz() - c.vertices[i + 1].xyz()) * kPi * c.vertices[i + 1].w *
                            c.vertices[i + 1].w;
        out.estimated_mass_kg = wood * 780;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "sandbar_willow_thicket";
    out.category = "vegetation.shrub";
    Thicket(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("sandbar_willow_thicket", "vegetation.shrub",
                    "Sandbar willow (Salix exigua) clonal thicket on a wet cobble point bar", generate)
