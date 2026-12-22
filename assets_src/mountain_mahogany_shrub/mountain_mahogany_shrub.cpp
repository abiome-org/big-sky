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
constexpr int spray_variants = 10;
constexpr int fertile_variants = 5;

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

struct Mahogany {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph frame;
    PartId stem = out.register_part("Gnarled stems", "tree.trunk");
    PartId branch = out.register_part("Crooked branches", "tree.branch");
    PartId twig = out.register_part("Spur twigs", "tree.twig");
    PartId foliage = out.register_part("Wedge-toothed leaves", "tree.foliage");
    PartId fruit = out.register_part("Plumed achenes", "tree.fruit");
    PartId soil_part = out.register_part("Stony colluvium", "ground.soil");
    PartId rock_part = out.register_part("Sandstone clasts", "ground.rock");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    PartId grass_part = out.register_part("Blue grama", "ground.grass");
    MaterialId ash_bark, young_bark, snag_wood, leaf_green, leaf_pale, leaf_turned, plume, achene, soil, rock, cast;
    float height, spread, slope, leaf_cover, autumn, prevailing;
    std::array<uint32_t, spray_variants> sprays{};
    CurveSet twigs, dead_twigs;

    struct Clast {
        Vec3 p;
        float radius;
    };
    std::vector<Clast> clasts;

    Mahogany(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(2.6f, 3.1f) * (.76f + .37f * env.age)), .8f, 5);
        spread = clampf(params.get_float("spread", height * r.range(.94f, 1.1f)), .8f, 6);
        prevailing = r.uniform() * kTwoPi;
        slope = 4;
        leaf_cover = smoothstep(.14f, .31f, env.season) * (1 - .93f * smoothstep(.8f, .97f, env.season));
        leaf_cover *= 1 - .9f * env.burn_severity;
        autumn = smoothstep(.62f, .84f, env.season);
        materials();
        frame.name = "Cercocarpus montanus";
        twigs = strands("Rigid twigs", young_bark, twig, Type::RoundBSpline);
        dead_twigs = strands("Dead twigs", snag_wood, twig, Type::RoundBSpline);
        auto& h = out.terrain_hint;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 3;
        h.slope_deg = slope;
        h.relief_amplitude = 0;
        h.scatter_grass = true;
        h.grass_density = .55f;
        h.preferred_target_z = .47f * height;
        h.preferred_camera_dist = 1.4f * height;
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
            m.weathering_tint = color * .6f;
            return m;
        };
        auto bark = opaque(B::PonderosaBarkOuter, "Ash-grey mahogany bark", {.158f, .143f, .127f}, .26f, .89f, .55f, 48);
        bark.density_kg_m3 = 850;
        ash_bark = lib.register_material(bark);
        young_bark = lib.register_material(
            opaque(B::PonderosaBarkOuter, "Mahogany spur bark", {.138f, .098f, .074f}, .26f, .76f, .14f, 130));
        snag_wood = lib.register_material(
            opaque(B::WeatheredTimber, "Weathered mahogany heartwood", {.252f, .233f, .208f}, .34f, .9f, .2f, 95));

        auto leaf = lib.get(mat_id(B::LiveGrass));
        leaf.bump_scale = 700;
        leaf.bump_strength = .06f;
        leaf.roughness = .48f;
        leaf.coat_weight = .2f;
        leaf.coat_roughness = .33f;
        // Alder-leaf mahogany is a deep green above and felted below.
        Spectrum12 upper{{.0251f, .0257f, .0272f, .0616f, .0826f, .0492f, .0372f, .0262f, .315f, .5242f, .5316f, .5258f}};
        Spectrum12 through{{.0001f, .0002f, .003f, .0452f, .0672f, .0315f, .0165f, .0026f, .2193f, .3231f, .3167f, .3135f}};
        Spectrum12 turned = Spectrum12::from_rgb_and_nir({.262f, .146f, .042f}, .46f);
        Spectrum12 turned_through = Spectrum12::from_rgb_and_nir({.17f, .083f, .016f}, .33f);
        for (int i = 0; i < Spectrum12::kBands; ++i) {
            upper.v[i] = lerpf(upper.v[i], turned.v[i], .6f * autumn);
            through.v[i] = lerpf(through.v[i], turned_through.v[i], .6f * autumn);
        }
        leaf.name = "Cercocarpus montanus leaf";
        leaf.reflectance = upper;
        leaf.transmittance = through;
        leaf.weathering_tint = {.047f, .056f, .028f};
        leaf_green = lib.register_material(leaf);
        auto felt = leaf;
        felt.name = "Cercocarpus felted leaf";
        for (int i = 0; i < 9; ++i)
            felt.reflectance.v[i] += .043f;
        felt.roughness = .66f;
        felt.coat_weight = .06f;
        felt.weathering_tint = {.084f, .092f, .062f};
        leaf_pale = lib.register_material(felt);
        auto old = leaf;
        old.name = "Senescent mahogany leaf";
        old.reflectance = turned;
        old.transmittance = turned_through;
        old.weathering_tint = {.14f, .08f, .035f};
        leaf_turned = lib.register_material(old);

        auto silk = lib.get(mat_id(B::DryGrass));
        silk.name = "Silver achene plume";
        silk.micro_detail = MicroDetailType::None;
        silk.reflectance = Spectrum12::from_rgb_and_nir({.43f, .405f, .35f}, .55f);
        silk.transmittance = Spectrum12::from_rgb_and_nir({.27f, .25f, .21f}, .3f);
        silk.roughness = .5f;
        silk.coat_weight = .2f;
        silk.weathering_tint = {.38f, .35f, .29f};
        plume = lib.register_material(silk);
        achene = lib.register_material(
            opaque(B::PonderosaBarkOuter, "Achene hull", {.16f, .082f, .043f}, .3f, .7f, .05f, 300));

        soil = lib.register_material(
            opaque(B::SierraSoil, "Foothill colluvium", {.132f, .088f, .058f}, .19f, .94f, .42f, 74));
        auto stone = opaque(B::SierraGranite, "Lichened foothill sandstone", {.232f, .172f, .131f}, .29f, .9f, .16f, 34);
        stone.micro_detail = MicroDetailType::StuccoTrowel;
        rock = lib.register_material(stone);
        cast = lib.register_material(
            opaque(B::PonderosaNeedleDry, "Mahogany leaf litter", {.157f, .095f, .052f}, .32f, .88f, .05f, 240));
    }

    // -- Ground ---------------------------------------------------------

    float plane(float x, float y) const { return std::tan(deg_to_rad(slope)) * (.8f * x + .6f * y); }
    float apron() const { return .5f * spread + .85f; }

    float soil_height(float x, float y) const {
        Vec3 p{x, y, 0};
        float edge = length(p) / apron() + .34f * fbm(p * 1.1f + Vec3(6), 4);
        float inside = 1 - smoothstep(.55f, .98f, edge);
        float lumps = .055f * fbm(p * 1.9f, 5) + .008f * gradient_noise(p * 11);
        float mound = .075f * std::exp(-dot(p, p) / .3f);
        return plane(x, y) + inside * (.035f + mound + lumps) - .03f * (1 - inside);
    }

    Vec3 on_soil(Vec3 p) const { return {p.x, p.y, std::max(plane(p.x, p.y), soil_height(p.x, p.y))}; }

    void soil_sheet() {
        Mesh m;
        m.name = "Colluvial soil";
        m.default_material = soil;
        m.default_part = soil_part;
        float e = apron() + .25f;
        int n = int(2 * e / .027f);
        std::vector<int> ids(size_t(n + 1) * (n + 1), -1);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{-e + 2 * e * i / n, -e + 2 * e * j / n, 0};
                p.z = soil_height(p.x, p.y);
                if (p.z < plane(p.x, p.y) - .025f)
                    continue;
                ids[size_t(j) * (n + 1) + i] = int(m.positions.size());
                float d = length(Vec2{p.x, p.y});
                float humus = 1 - smoothstep(.2f, .44f * spread, d + .5f * fbm(p * 1.8f, 3));
                float grit = smoothstep(-.1f, .4f, fbm(p * 3.1f + Vec3(4), 4));
                Vec3 c = lerp({.127f, .086f, .057f}, {.178f, .132f, .095f}, grit);
                c = lerp(c, {.072f, .049f, .032f}, .72f * humus);
                c = lerp(c, {.094f, .064f, .038f}, smoothstep(.6f, .98f, d / apron()));
                m.vertex_albedo.emplace_back(c, c.x * 1.5f);
                SurfaceAttrs a;
                a.color_jitter = clampf(.9f * gradient_noise(p * 7), -1, 1);
                a.moisture = .25f * env.moisture;
                m.attrs.push_back(a);
                m.positions.push_back(p);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                size_t k = size_t(j) * (n + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + n + 1], c = ids[k + n + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0)
                    continue;
                for (int v : {a, b, c, a, c, d})
                    m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Tabular sandstone: strong bedding, two joint sets, rounded arrises and
    // grey-green crustose lichen on the faces that see the sky.
    Mesh clast(Seed key, Vec3 radii, int level) const {
        RockOptions o;
        o.subdivisions = level;
        o.fracture_planes = 15;
        o.fracture_strength = .74f;
        o.ridge_strength = .07f;
        o.micro_roughness = .022f;
        o.material = rock;
        o.part = rock_part;
        Mesh m = geom_ops::make_displaced_rock(key, radii, o);
        Rng r(key.child("bed"));
        float phase = r.uniform() * kTwoPi;
        float iron = r.range(0, 1);
        float size = max_component(radii);
        for (auto& p : m.positions) {
            float bed = p.z / size * 9 + .5f * fbm(p / size * 3, 3);
            float notch = smoothstep(.72f, 1, std::sin(bed * 2.1f + phase));
            Vec3 side{p.x, p.y, 0};
            p -= side * (.055f * notch);
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        m.vertex_albedo.clear();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i], q = p / size;
            float band = .5f + .5f * std::sin(q.z * 13 + 2.6f * fbm(q * 2, 3) + phase);
            Vec3 c = lerp({.248f, .192f, .144f}, {.205f, .118f, .078f}, iron * (.35f + .5f * band));
            c *= 1 + .33f * fbm(q * 5, 4);
            float crust = fbm(q * 4.2f + Vec3(phase), 4) + .34f * m.normals[i].z;
            float lichen = smoothstep(.34f, .46f, crust);
            Vec3 pale = lerp({.205f, .213f, .168f}, {.07f, .068f, .058f}, smoothstep(-.1f, .18f, fbm(q * 9, 2)));
            c = lerp(c, pale, .78f * lichen);
            m.vertex_albedo.emplace_back(c, luminance(c) * (1.3f + .5f * lichen));
            m.attrs[i].sky_exposure = saturate(.5f + .5f * m.normals[i].z);
            m.attrs[i].height_above_ground = 1;
            m.attrs[i].ao = saturate(.7f + .5f * q.z);
        }
        m.uvs.clear();
        m.tangents.clear();
        return m;
    }

    void rocks() {
        constexpr int large = 24;
        for (int i = 0; i < large; ++i) {
            Seed key = seed.child("ledge", i);
            Rng r(key);
            float a = golden * i + r.range(-.4f, .4f);
            float ring = lerpf(.42f, 1, std::sqrt((i + .5f) / large)) * apron() * .86f;
            float size = i < 5 ? r.range(.22f, .37f) : r.range(.07f, .2f);
            float wide = r.range(.6f, .88f);
            float thick = r.range(.34f, .58f);
            Mesh m = clast(key, Vec3{1, wide, thick} * size, i < 5 ? 5 : 3);
            Vec3 p = on_soil(radial(a) * ring);
            Vec3 tilt = up + r.unit_sphere() * .28f;
            float yaw = r.uniform() * kTwoPi;
            Mat4 xf = orient(p + up * (size * thick * .22f), tilt, yaw, 1);
            for (auto& q : m.positions)
                q = xf.transform_point(q);
            for (auto& n : m.normals)
                n = xf.transform_vector(n);
            clasts.push_back({p, size});
            out.meshes.push_back(std::move(m));
        }
        constexpr int kinds = 7;
        std::array<InstanceGroup, kinds> groups;
        for (int i = 0; i < kinds; ++i) {
            Seed key = seed.child("chip", i);
            Rng r(key);
            float wide = r.range(.55f, .9f);
            float thick = r.range(.3f, .6f);
            Prototype p;
            p.name = "Sandstone chip " + std::to_string(i);
            p.meshes.push_back(clast(key, {1, wide, thick}, 2));
            groups[i].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 6200; ++i) {
            Rng r(seed.child("scree", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * apron() * 1.12f, d.y * apron() * 1.12f, 0};
            float patch = .42f + 1.3f * fbm(p * 1.3f + Vec3(9), 3);
            patch *= 1 - smoothstep(.7f, 1.12f, length(d) * 1.12f);
            float size = .005f + .062f * std::pow(r.uniform(), 4.4f);
            bool keep = r.chance(patch);
            Vec3 tilt = up + r.unit_sphere() * .5f;
            float yaw = r.uniform() * kTwoPi;
            float shade = r.range(.55f, 1.08f);
            float bury = r.range(-.1f, .25f);
            int kind = r.range_int(0, kinds - 1);
            if (!keep)
                continue;
            InstanceState st;
            st.tint_scale = Vec3(shade);
            groups[kind].add(orient(on_soil(p) + up * (size * bury), tilt, yaw, size), st);
        }
        for (auto& g : groups)
            out.instances.push_back(std::move(g));
    }

    // -- Leaves and fruit -----------------------------------------------

    // Obovate blade: entire along the wedge, coarsely toothed round the apex,
    // pleated between the parallel lateral veins.
    void leaf(Mesh& m, Rng& r, Vec3 base, Vec3 axis, Vec3 face, float len, MaterialId mat) const {
        constexpr std::array<Vec2, 10> margin{{{.05f, .04f}, {.2f, .3f},  {.41f, .56f}, {.5f, .7f},  {.42f, .74f},
                                               {.44f, .85f}, {.31f, .85f}, {.27f, .95f}, {.13f, .92f}, {0, 1}}};
        constexpr std::array<float, 5> rib{0, .3f, .58f, .78f, 1};
        constexpr std::array<int, 10> anchor{0, 1, 2, 2, 3, 3, 3, 3, 3, 4};
        Vec3 side = normalize(cross(axis, face));
        Vec3 normal = cross(side, axis);
        float width = len * r.range(.52f, .72f);
        float fold = r.range(.1f, .5f);
        float curl = r.range(-.1f, .3f);
        float tint = r.range(-.8f, .7f);
        uint32_t first = uint32_t(m.positions.size());
        auto add = [&](float x, float t, float lift) {
            Vec3 p = base + axis * (len * t) - normal * (len * curl * t * t);
            m.positions.push_back(p + side * (width * x) + normal * (width * (fold * std::abs(x) + lift)));
            m.uvs.push_back({.5f + x, t});
            SurfaceAttrs a;
            a.color_jitter = tint;
            a.ao = .85f;
            a.sky_exposure = .7f;
            a.height_above_ground = 2;
            m.attrs.push_back(a);
        };
        for (float t : rib)
            add(0, t, 0);
        for (float s : {-1.f, 1.f})
            for (size_t i = 0; i + 1 < margin.size(); ++i)
                add(s * margin[i].x, margin[i].y, i % 2 ? .035f : -.015f);
        size_t before = m.indices.size();
        for (uint32_t s = 0; s < 2; ++s) {
            uint32_t edge = first + 5 + s * 9;
            auto id = [&](uint32_t i) { return i == 9 ? first + 4 : edge + i; };
            auto tri = [&](uint32_t a, uint32_t b, uint32_t c) {
                if (a == b || b == c || a == c)
                    return;
                if (s)
                    std::swap(b, c);
                m.indices.insert(m.indices.end(), {a, b, c});
            };
            for (uint32_t i = 0; i < 9; ++i) {
                uint32_t a = first + uint32_t(anchor[i]), b = first + uint32_t(anchor[i + 1]);
                tri(a, id(i + 1), id(i));
                tri(a, b, id(i + 1));
            }
        }
        m.face_materials.insert(m.face_materials.end(), (m.indices.size() - before) / 3, mat);
    }

    // The persistent style lengthens into a coiled tail with spreading hairs.
    void tail(CurveSet& hairs, CurveSet& hulls, Rng& r, Vec3 base, Vec3 axis) const {
        Vec3 dir = axis;
        Vec3 hull = base + dir * .009f;
        hulls.add_strand({base, base + dir * .005f, hull}, {.0009f, .0015f, .0008f});
        Vec3 bend = Basis::from_normal(dir).to_world(radial(r.uniform() * kTwoPi));
        float len = r.range(.064f, .108f);
        float coil = r.range(1.6f, 4.6f);
        std::vector<Vec3> pts{hull};
        std::vector<float> widths{.00042f};
        constexpr int steps = 12;
        Vec3 axis_of_turn = normalize(cross(dir, bend) + dir * r.range(-.55f, .55f));
        Vec3 q = hull;
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            dir = normalize(Mat4::rotation_axis(axis_of_turn, coil * t * 2 / steps).transform_vector(dir));
            Vec3 next = q + dir * (len / steps);
            for (int k = 0; k < 7; ++k) {
                Vec3 foot = lerp(q, next, k / 7.f);
                Vec3 side = Basis::from_normal(dir).to_world(radial(golden * (7 * i + k)));
                float reach = .0062f * (1 - .45f * t) * (.75f + .5f * r.uniform());
                hairs.add_strand({foot, foot + side * reach + dir * (reach * .75f)}, {.0002f, .00007f});
            }
            q = next;
            pts.push_back(q);
            widths.push_back(lerpf(.0004f, .00016f, t));
        }
        hairs.add_strand(pts, widths);
    }

    void spray_library() {
        // Tails ripen in midsummer and hang on until the winter gales.
        float ripe = smoothstep(.36f, .5f, env.season) * (1 - .8f * smoothstep(.82f, 1, env.season));
        ripe *= 1 - env.burn_severity;
        for (int v = 0; v < spray_variants; ++v) {
            Seed key = seed.child("spray", v);
            Rng r(key);
            Prototype p;
            p.name = "Mahogany spray " + std::to_string(v);
            auto wood = strands("Zigzag shoot", young_bark, twig, Type::RoundBSpline);
            auto silk = strands("Achene plumes", plume, fruit, Type::FlatLinear);
            auto hulls = strands("Achenes", achene, fruit, Type::RoundBSpline);
            Mesh leaves;
            leaves.name = "Wedge leaves";
            leaves.default_material = leaf_green;
            leaves.default_part = foliage;
            bool fertile = v < fertile_variants;
            auto shoot = [&](Seed branch_key, Vec3 start, Vec3 heading, float len, float width) {
                Rng b(branch_key);
                int nodes = std::max(4, int(len / .019f));
                Vec3 q = start, dir = heading;
                Vec3 bend = Basis::from_normal(dir).to_world(radial(b.uniform() * kTwoPi));
                std::vector<Vec3> pts{q};
                std::vector<float> radii{width};
                for (int i = 0; i < nodes; ++i) {
                    float t = float(i + 1) / nodes;
                    float kink = b.range(.13f, .36f) * (i % 2 ? -1 : 1);
                    Vec3 step = normalize(dir + bend * kink + up * .02f);
                    q += step * (len / nodes);
                    dir = normalize(dir + b.unit_sphere() * .1f);
                    pts.push_back(q);
                    radii.push_back(lerpf(width, .0006f, t));
                    // Leaves crowd in fascicles on ringed short shoots.
                    Vec3 out_dir = Basis::from_normal(dir).to_world(radial(golden * i));
                    Vec3 spur = q + out_dir * b.range(.004f, .013f);
                    wood.add_strand({q, lerp(q, spur, .6f), spur}, {.0013f, .0013f, .0011f});
                    int count = i + 1 == nodes ? 5 : b.range_int(3, 5);
                    for (int k = 0; k < count; ++k) {
                        Vec3 fan = Basis::from_normal(out_dir).to_world(radial(golden * k + i));
                        Vec3 axis = normalize(out_dir * b.range(.35f, 1.1f) + fan * .85f + dir * .55f + up * .2f);
                        Vec3 face = normalize(up * .8f + dir * .4f + b.unit_sphere() * .55f);
                        float size = b.range(.015f, .029f);
                        float side_up = b.uniform();
                        bool present = b.chance(leaf_cover);
                        MaterialId mat = side_up < .74f ? leaf_green : leaf_pale;
                        if (side_up > .985f - .24f * autumn)
                            mat = leaf_turned;
                        if (!present)
                            continue;
                        Vec3 foot = spur + axis * .0035f;
                        wood.add_strand({spur, foot}, {.0004f, .00035f});
                        leaf(leaves, b, foot, axis, face, size, mat);
                    }
                    int tails = fertile ? b.range_int(0, 3) / 2 : 0;
                    for (int k = 0; k < tails; ++k) {
                        Vec3 fan = Basis::from_normal(out_dir).to_world(radial(2.1f * k + 1.3f * i));
                        Vec3 axis = normalize(out_dir + fan * .7f + up * b.range(-.1f, .7f));
                        bool held = b.chance(ripe);
                        if (held)
                            tail(silk, hulls, b, spur, axis);
                    }
                }
                wood.add_strand(pts, radii);
                return pts;
            };
            float len = r.range(.15f, .235f);
            auto leader = shoot(key.child("leader"), {}, up, len, .0024f);
            int forks = 1 + v % 3;
            for (int k = 0; k < forks; ++k) {
                size_t at = 1 + size_t((leader.size() - 3) * (.2f + .5f * k / forks));
                Vec3 side = radial(golden * k + v) * r.range(.7f, 1.2f);
                shoot(key.child("fork", k), leader[at], normalize(side + up), len * r.range(.38f, .66f), .0017f);
            }
            if (!leaves.empty()) {
                geom_ops::compute_normals(leaves);
                p.meshes.push_back(std::move(leaves));
            }
            p.curves.push_back(std::move(wood));
            if (!silk.empty()) {
                p.curves.push_back(std::move(silk));
                p.curves.push_back(std::move(hulls));
            }
            sprays[v] = out.add_prototype(std::move(p));
            out.instances.push_back({sprays[v], {}, {}});
        }
    }

    // -- Woody frame ----------------------------------------------------

    void flush(Rng& r, Vec3 p, Vec3 dir, float scale) {
        int kind = r.range_int(0, spray_variants - 1);
        float roll = r.uniform() * kTwoPi;
        float high = saturate(p.z / height);
        float light = r.range(.8f, 1.12f) * lerpf(.88f, 1.08f, high);
        float warm = r.range(.92f, 1.12f);
        InstanceState st;
        st.instance_id = uint32_t(r.next_u64());
        st.tint_scale = Vec3{light * warm, light, light * (1.92f - warm)};
        for (auto& g : out.instances)
            if (g.prototype_index == sprays[kind])
                g.add(orient(p, dir, roll, scale), st);
    }

    void twiggery(Seed key, Vec3 p, Vec3 dir, float len, float width, bool dead) {
        Rng r(key);
        Vec3 bend = Basis::from_normal(dir).to_world(radial(r.uniform() * kTwoPi));
        std::vector<Vec3> pts{p};
        std::vector<float> radii{width};
        constexpr int steps = 6;
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            float kink = r.range(.15f, .5f) * (i % 2 ? 1 : -1);
            dir = normalize(dir + bend * kink + r.unit_sphere() * .2f + up * (.07f - .2f * env.snow_load));
            p += dir * (len / steps);
            pts.push_back(p);
            radii.push_back(lerpf(width, .0019f, t));
            if (dead) {
                Vec3 side = Basis::from_normal(dir).to_world(radial(golden * i));
                Vec3 tip = p + normalize(dir + side) * (len * r.range(.1f, .32f));
                dead_twigs.add_strand({p, lerp(p, tip, .5f) + bend * .006f, tip}, {.0016f, .0012f, .0005f});
                continue;
            }
            Vec3 side = Basis::from_normal(dir).to_world(radial(golden * i));
            Vec3 aim = normalize(dir * .55f + side * r.range(.45f, 1.1f) + up * .35f);
            float scale = r.range(.76f, 1.16f);
            if (i > 2 && r.chance(.44f))
                flush(r, p, aim, scale);
            if (i == steps)
                flush(r, p, dir, scale * 1.06f);
        }
        (dead ? dead_twigs : twigs).add_strand(pts, radii, r.range(-.8f, .8f));
    }

    void grow_axis(Seed key, int parent, Vec3 dir, float len, float width, uint8_t order, bool dead) {
        Rng r(key);
        Vec3 p = frame.nodes[parent].pos;
        int steps = std::max(4, int(len / (order == 1 ? .115f : .075f)));
        Vec3 plane = Basis::from_normal(dir).to_world(radial(r.uniform() * kTwoPi));
        float phase = r.uniform() * kTwoPi;
        float freq = r.range(6.5f, 10.5f);
        float amp = order == 1 ? .46f : .5f;
        float turn = r.uniform() * kTwoPi;
        bool broken = order == 1 && r.chance(.7f * env.wind_damage);
        if (broken)
            steps = std::max(3, steps / 2);
        for (int i = 1; i <= steps; ++i) {
            float t = float(i) / steps;
            // Sharp elbows remain where browsed leaders were replaced by laterals.
            float elbow = r.chance(.24f) ? .46f : .17f;
            Vec3 jag = plane * (amp * std::sin(freq * t + phase)) + r.unit_sphere() * elbow;
            float lift = order == 1 ? .11f : .08f;
            Vec3 step = normalize(dir + jag + up * (lift * t - .16f * env.snow_load * t));
            dir = normalize(lerp(dir, step, .3f));
            p += step * (len / steps);
            float knot = 1 + (r.chance(.2f) ? r.range(.08f, .24f) : 0);
            float radius = std::max(.0028f, width * (1 - .76f * std::pow(t, .85f)) * knot);
            TubeGraph::Node n;
            n.pos = p;
            n.radius = radius;
            n.parent = parent;
            n.material = dead || broken ? snag_wood : ash_bark;
            n.part = order == 1 ? stem : branch;
            n.order = order;
            n.age = env.age;
            parent = frame.add_node(n);
            Vec3 side = Basis::from_normal(step).to_world(radial(turn + golden * i));
            float forward = r.range(.4f, .95f);
            Vec3 fork = normalize(step * forward + side + up * r.range(-.05f, .5f));
            Seed bud = key.child("bud", i);
            if (order < 3 && t > (order == 1 ? .24f : .18f)) {
                bool strong = r.chance(order == 1 ? .82f : .55f);
                bool dying = dead || r.chance(.05f + .1f * env.weathering * (1 - t));
                float size = len * r.range(.26f, .5f) * (1.12f - .55f * t);
                if (strong && i < steps)
                    grow_axis(bud, parent, fork, size, radius * r.range(.4f, .6f), uint8_t(order + 1), dying);
            }
            float bare = order == 1 ? .56f : .36f;
            if (t > bare) {
                float size = r.range(.13f, .27f);
                bool dying = dead || r.chance(.06f);
                twiggery(bud.child("twig"), p, normalize(fork + step * .4f), size, std::min(.0042f, radius * .7f), dying);
            }
        }
        if (!broken)
            twiggery(key.child("tip"), p, dir, r.range(.16f, .28f), std::min(.0042f, width * .3f), dead);
    }

    void shrub() {
        Rng r(seed.child("crown"));
        int stems = r.range_int(8, 10);
        for (int i = 0; i < stems; ++i) {
            Seed key = seed.child("stem", i);
            Rng s(key.child("site"));
            float a = golden * i + s.range(-.35f, .35f);
            float ring = .035f + .13f * std::sqrt(float(i) / stems);
            Vec3 base = on_soil(radial(a) * ring);
            float outer = std::sqrt((i + .4f) / stems);
            Vec3 dir = normalize(up + radial(a) * (outer * s.range(.55f, .85f)) + radial(prevailing) * .12f);
            float girth = s.range(.026f, .043f) * (height / 2.9f) * (.65f + .55f * env.age);
            float len = height * lerpf(1.0f, .92f, outer) * s.range(.9f, 1.06f);
            TubeGraph::Node foot;
            foot.pos = base - up * .28f - radial(a) * .02f;
            foot.radius = girth * 1.8f;
            foot.material = ash_bark;
            foot.part = stem;
            foot.order = 1;
            int root = frame.add_node(foot);
            foot.pos = base - up * .015f;
            foot.radius = girth * 1.42f;
            foot.parent = root;
            root = frame.add_node(foot);
            grow_axis(key, root, dir, len, girth, 1, i == stems - 2 && env.age > .4f);
        }
        TubeMeshOptions o;
        o.radial_segments_base = 26;
        o.radial_segments_min = 6;
        o.subdivisions_per_segment = 3;
        o.bark_ridge_depth = .3f;
        o.bark_ridge_freq = 7;
        o.bark_vertical_scale = .09f;
        o.branch_collar = .2f;
        o.cap_tips = true;
        Mesh m = geom_ops::mesh_tube_graph(frame, o, seed.child("bark"));
        m.name = "Mahogany frame";
        m.uvs.clear();
        m.tangents.clear();
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            // Grey bark carries pale crustose patches and a soil-stained foot.
            float crust = smoothstep(.08f, .3f, fbm(p * 13, 3));
            m.attrs[i].color_jitter = clampf(1.5f * fbm(p * 7, 3) + .5f * crust, -1, 1);
            m.attrs[i].wear = .3f * env.weathering * (1 - smoothstep(0, .3f, p.z));
        }
        out.meshes.push_back(std::move(m));
        out.curves.push_back(std::move(twigs));
        if (!dead_twigs.empty())
            out.curves.push_back(std::move(dead_twigs));
    }

    // -- Understorey ----------------------------------------------------

    void understorey() {
        Prototype drift;
        drift.name = "Leaf litter";
        Mesh fallen;
        fallen.default_material = cast;
        fallen.default_part = litter;
        for (int i = 0; i < 64; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 d = r.disk() * .17f;
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis = normalize(axis + up * r.range(-.1f, .25f));
            Vec3 face = normalize(up + r.unit_sphere() * .5f);
            float size = r.range(.014f, .026f);
            leaf(fallen, r, {d.x, d.y, .004f}, axis, face, size, r.chance(.2f) ? leaf_turned : cast);
        }
        geom_ops::compute_normals(fallen);
        auto sticks = strands("Fallen twigs", snag_wood, litter, Type::RoundBSpline);
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("stick", i));
            Vec2 d = r.disk() * .15f;
            Vec3 p{d.x, d.y, .004f};
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis *= r.range(.03f, .11f);
            Vec3 kink = cross(up, axis) * r.range(-.2f, .2f) + up * .004f;
            sticks.add_strand({p, p + axis * .5f + kink, p + axis}, {.0016f, .0014f, .0008f});
        }
        drift.meshes.push_back(std::move(fallen));
        drift.curves.push_back(std::move(sticks));
        InstanceGroup group{out.add_prototype(std::move(drift)), {}, {}};
        Vec3 normal = normalize(Vec3{-std::tan(deg_to_rad(slope)) * .8f, -std::tan(deg_to_rad(slope)) * .6f, 1});
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("litter", i));
            float a = r.uniform() * kTwoPi;
            float ring = .5f * spread * std::pow(r.uniform(), .7f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.1f));
            float yaw = r.uniform() * kTwoPi;
            group.add(orient(on_soil(radial(a) * ring), normal, yaw, r.range(.75f, 1.2f)), st);
        }
        out.instances.push_back(std::move(group));

        auto live = strands("Blue grama", mat_id(B::LiveGrass), grass_part, Type::FlatLinear);
        auto dry = strands("Cured grama", mat_id(B::DryGrass), grass_part, Type::FlatLinear);
        for (int i = 0; i < 46; ++i) {
            Seed key = seed.child("grama", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi;
            Vec3 base = radial(a) * (apron() * r.range(.42f, .98f));
            float size = r.range(.08f, .24f);
            int count = r.range_int(50, 130);
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("blade", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 p = on_soil(base + splay * (.3f * size)) - up * .008f;
                float tall = size * b.range(.5f, 1.15f);
                Vec3 lean = splay * (tall * .72f) + radial(prevailing) * (.14f * tall);
                float w = b.range(.0006f, .0012f);
                bool cured = b.chance(.68f + .3f * autumn);
                (cured ? dry : live)
                    .add_strand({p, p + lean * .3f + up * (.58f * tall), p + lean * 1.05f + up * (.96f * tall)},
                                {w, w * .8f, .0001f}, b.range(-.85f, .7f));
                if (j % 23 == 0) {
                    // One-sided flag spikelets sit almost level above the culm.
                    Vec3 top = p + lean * .7f + up * (1.35f * tall);
                    Vec3 flag = normalize(radial(b.uniform() * kTwoPi) + up * .2f);
                    dry.add_strand({p, top}, {.0005f, .0004f});
                    dry.add_strand({top, top + flag * .013f, top + flag * .026f}, {.0008f, .0021f, .0006f}, -.5f);
                }
            }
        }
        out.curves.push_back(std::move(live));
        out.curves.push_back(std::move(dry));
    }

    void bake() {
        std::vector<std::vector<SurfaceAttrs>> authored;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                authored.push_back(m.attrs);
        AttrBakeOptions o;
        o.ao_radius = .12f;
        geom_ops::populate_surface_attrs(out, o);
        size_t k = 0;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                m.attrs = std::move(authored[k++]);
    }

    void grow() {
        spray_library();
        soil_sheet();
        rocks();
        shrub();
        understorey();
        bake();
        double volume = 0;
        for (const auto& n : frame.nodes)
            if (n.parent >= 0)
                volume += kPi * n.radius * n.radius * length(n.pos - frame.nodes[n.parent].pos);
        out.estimated_mass_kg = volume * 1150 + 4;
        out.skeletons.push_back(std::move(frame));
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "mountain_mahogany_shrub";
    out.category = "vegetation.shrub";
    Mahogany(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("mountain_mahogany_shrub", "vegetation.shrub",
                    "Alderleaf mountain mahogany (Cercocarpus montanus) with plumed achenes on stony foothill soil",
                    generate)
