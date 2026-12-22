#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z follows `axis`, spun by `roll`.
Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
}

// Local +X follows `along` and +Z stays as close to `face` as that allows.
Mat4 lay(Vec3 base, Vec3 along, Vec3 face, float scale) {
    Vec3 x = normalize(along);
    Vec3 y = normalize(cross(face, x));
    return Mat4::from_basis(x * scale, y * scale, cross(x, y) * scale, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool round) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    if (round) c.type = CurveSet::CurveType::RoundBSpline;
    return c;
}

// A uniform cubic B-spline only reaches its ends when they are repeated.
void thread(CurveSet& c, std::vector<Vec3> pts, std::vector<float> width, float tint = 0) {
    pts.insert(pts.begin(), pts.front());
    pts.push_back(pts.back());
    width.insert(width.begin(), width.front());
    width.push_back(width.back());
    c.add_strand(pts, width, tint);
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d, MaterialId mat) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    m.face_materials.insert(m.face_materials.end(), {mat, mat});
}

uint32_t vertex(Mesh& m, Vec3 p, Vec2 uv, float tint, float ao = 1) {
    m.positions.push_back(p);
    m.uvs.push_back(uv);
    SurfaceAttrs a;
    a.color_jitter = clampf(tint, -1, 1);
    a.ao = ao;
    m.attrs.push_back(a);
    return uint32_t(m.positions.size() - 1);
}

float outside(Vec2 half, float x, float y) {
    return length(Vec2{std::max(std::abs(x) - half.x, 0.f), std::max(std::abs(y) - half.y, 0.f)});
}

// Broken aggregates of mixed size. Slicing the noise volume along an oblique
// plane and warping it hides the lattice behind the cells.
float aggregates(Vec3 p, float frequency) {
    p = {.80f * p.x - .58f * p.y, .55f * p.x + .79f * p.y, p.z + .43f * p.x + .31f * p.y};
    Vec3 q = p * (.55f * frequency);
    Vec3 warp{gradient_noise(q), gradient_noise(q + Vec3(7.3f)), 0};
    float size = .35f + 1.3f * value_noise(p * (.43f * frequency) + Vec3(3.1f));
    return size * std::max(0.f, .62f - worley_noise(p * frequency + warp * 1.5f).x);
}

// Tilled ground laid over the graded pad. The rim dives below grade along a
// ragged line, so no straight seam shows against the surrounding field.
template <class Relief, class Tone>
Mesh tilth(Vec2 half, float margin, float step, Vec3 offset, MaterialId mat, PartId part, Vec4 verge,
           Relief relief, Tone tone) {
    Mesh m;
    m.name = "Tilled soil";
    m.default_material = mat;
    m.default_part = part;
    int nx = int(std::ceil(2 * (half.x + margin) / step));
    int ny = int(std::ceil(2 * (half.y + margin) / step));
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float x = (float(i) / nx * 2 - 1) * (half.x + margin);
            float y = (float(j) / ny * 2 - 1) * (half.y + margin);
            float d = outside(half, x, y) / margin * (1 + 1.3f * fbm(offset + Vec3{x, y, 0} * 1.9f, 3));
            float z = relief(x, y);
            Vec4 c = tone(x, y);
            float k = smoothstep(0, .62f, d);
            z = z * (1 - smoothstep(0, .66f, d)) - .12f * smoothstep(.55f, 1, d);
            m.positions.push_back({x, y, z});
            m.vertex_albedo.push_back(c * (1 - k) + verge * k);
        }
    m.attrs.resize(m.positions.size());
    auto at = [&](int i, int j) {
        return m.positions[std::clamp(j, 0, ny) * (nx + 1) + std::clamp(i, 0, nx)].z;
    };
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            uint32_t k = j * (nx + 1) + i;
            float hollow = .25f * (at(i - 2, j) + at(i + 2, j) + at(i, j - 2) + at(i, j + 2)) - at(i, j);
            auto& a = m.attrs[k];
            a.curvature = clampf(-32 * hollow, -1, 1);
            a.ao = clampf(1 - 38 * hollow, .3f, 1);
            a.height_above_ground = .2f;
            a.color_jitter = clampf(1.2f * gradient_noise(offset + m.positions[k] * 7), -1, 1);
            if (i < nx && j < ny)
                m.indices.insert(m.indices.end(), {k, k + 1, k + nx + 2, k, k + nx + 2, k + nx + 1});
        }
    geom_ops::compute_normals(m);
    return m;
}

constexpr int leaf_forms = 9;
constexpr int bunch_forms = 5;
constexpr int clod_forms = 5;
constexpr float fruit_wire = .84f;
constexpr float drip_height = .43f;
constexpr std::array<float, 3> catch_wires{1.14f, 1.43f, 1.72f};

struct Vineyard {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId bark = out.register_part("Trunks and cordons", "crop.vine.trunk");
    PartId canes = out.register_part("Fruiting canes", "crop.vine.shoot");
    PartId leaves = out.register_part("Grape leaves", "crop.vine.foliage");
    PartId fruit = out.register_part("Grape bunches", "crop.vine.fruit");
    PartId posts = out.register_part("End and line posts", "structure.trellis.post");
    PartId wires = out.register_part("Trellis wires", "structure.trellis.wire");
    PartId drip = out.register_part("Drip irrigation", "infrastructure.irrigation");
    PartId soil = out.register_part("Undervine strip", "ground.soil");
    PartId sod = out.register_part("Midrow sward", "ground.grass");
    PartId litter = out.register_part("Leaf fall", "ground.litter");
    MaterialId vine_bark, cane, petiole, timber, steel, wire, hose, loam, berry, stem;
    std::array<MaterialId, 4> pigments;
    std::array<uint32_t, leaf_forms> leaf_groups;
    std::array<uint32_t, bunch_forms> bunch_groups;
    std::array<uint32_t, clod_forms> clod_groups;
    Vec3 offset;
    Vec4 loam_tone{.086f, .057f, .034f, .142f};
    Vec4 verge;
    float half, spacing, top;
    int vines;
    float foliage, turning, ripe;

    Vineyard(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed), offset(Rng(seed.child("ground")).unit_sphere() * 23) {
        half = .5f * clampf(params.get_float("length", 12), 5, 40);
        spacing = clampf(params.get_float("vine_spacing", 1.45f), .8f, 2.6f);
        top = clampf(params.get_float("height", 1.98f), 1.6f, 2.4f);
        vines = std::max(2, int(std::round(2 * (half - .28f) / spacing)));
        spacing = 2 * (half - .28f) / vines;
        // Budbreak in early spring, closed canopy by early summer, leaf fall
        // at the end of autumn.
        float emerged = smoothstep(.20f, .40f, env.season);
        foliage = emerged * (1 - smoothstep(.84f, .93f, env.season));
        turning = smoothstep(.70f, .86f, env.season);
        ripe = smoothstep(.45f, .53f, env.season);
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto derive = [&](B base, const char* name, Vec3 rgb, float nir) {
            auto m = lib.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            return m;
        };
        auto m = derive(B::PonderosaBarkOuter, "Shaggy vine bark", {.108f, .079f, .055f}, .22f);
        m.weathering_tint = {.071f, .064f, .051f};
        m.bump_scale = 95;
        m.bump_strength = .52f;
        vine_bark = lib.register_material(m);

        m = derive(B::WeatheredTimber, "Lignifying cane", lerp({.13f, .15f, .043f}, {.21f, .105f, .045f}, .35f + .6f * turning), .36f);
        m.bump_scale = 140;
        m.bump_strength = .12f;
        m.roughness = .58f;
        cane = lib.register_material(m);
        m = derive(B::WeatheredTimber, "Red petiole", {.24f, .125f, .055f}, .42f);
        m.micro_detail = MicroDetailType::None;
        m.roughness = .5f;
        petiole = lib.register_material(m);
        m = derive(B::WeatheredTimber, "Bunch stem", {.13f, .15f, .045f}, .40f);
        m.micro_detail = MicroDetailType::None;
        stem = lib.register_material(m);

        m = derive(B::WeatheredTimber, "Treated pine post", {.178f, .153f, .108f}, .30f);
        m.weathering_tint = {.155f, .149f, .134f};
        m.bump_scale = 34;
        m.bump_strength = .20f;
        timber = lib.register_material(m);
        m = lib.get(mat_id(B::GalvanizedSteel));
        m.name = "Roll-formed vineyard post";
        m.roughness = .52f;
        m.metallic = .62f;
        m.reflectance = Spectrum12::from_rgb_and_nir({.27f, .275f, .275f}, .22f);
        m.weathering_tint = {.15f, .092f, .055f};
        steel = lib.register_material(m);
        m = lib.get(mat_id(B::GalvanizedSteel));
        m.name = "High-tensile wire";
        m.micro_detail = MicroDetailType::None;
        m.roughness = .43f;
        m.anisotropy = 0;
        wire = lib.register_material(m);
        m = derive(B::DarkPaintedWood, "Polyethylene drip hose", {.022f, .021f, .020f}, .045f);
        m.micro_detail = MicroDetailType::None;
        m.roughness = .47f;
        m.density_kg_m3 = 930;
        m.combustibility = .5f;
        m.weathering_tint = {.095f, .076f, .056f};
        hose = lib.register_material(m);

        m = derive(B::SierraSoil, "Vineyard clay loam", loam_tone.xyz(), loam_tone.w);
        m.bump_scale = 74;
        m.bump_strength = .46f;
        loam = lib.register_material(m);

        // Epicuticular bloom scatters blue light over the anthocyanin skin.
        // Anthocyanin is transparent beyond 750 nm, so ripe fruit stays bright
        // in the near infrared.
        Vec3 skin = lerp({.13f, .19f, .055f}, {.021f, .0175f, .031f}, ripe);
        m = derive(B::DefaultNeutral, "Bloomed grape skin", skin, .33f);
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_scale = 170;
        m.bump_strength = .03f;
        m.roughness = .52f;
        m.coat_weight = .16f;
        m.coat_roughness = .34f;
        m.subsurface = .3f;
        m.weathering_tint = skin * 1.5f;
        m.moisture_darkening = .05f;
        m.density_kg_m3 = 1080;
        berry = lib.register_material(m);

        // Vitis vinifera hemispherical spectra: weak blue and red absorption
        // troughs, a sharp red edge at 715 nm and a 48% plateau at 850 nm.
        Spectrum12 green{{.041f, .043f, .047f, .083f, .116f, .069f, .053f, .043f, .286f, .468f, .482f, .468f}};
        Spectrum12 light{{.002f, .003f, .009f, .076f, .119f, .057f, .032f, .008f, .291f, .428f, .437f, .425f}};
        constexpr std::array<Vec3, 4> autumn{Vec3{.47f, .31f, .025f}, {.39f, .17f, .022f}, {.27f, .045f, .017f},
                                             {.43f, .36f, .052f}};
        for (int i = 0; i < 4; ++i) {
            auto leaf = lib.get(mat_id(B::LiveGrass));
            leaf.name = "Grape lamina " + std::to_string(i);
            float t = saturate(turning * 1.5f - .17f * i);
            auto reflect = Spectrum12::from_rgb_and_nir(autumn[i], .44f);
            auto transmit = Spectrum12::from_rgb_and_nir(autumn[i] * .7f, .40f);
            float tone = .60f + .09f * i;
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                float visible = k < 3 ? .6f * tone : k < 8 ? tone : 1;
                leaf.reflectance.v[k] = lerpf(green.v[k] * visible, reflect.v[k], t);
                leaf.transmittance.v[k] = lerpf(light.v[k] * visible, transmit.v[k], t);
            }
            leaf.weathering_tint = lerp({.050f, .068f, .018f}, {.24f, .13f, .035f}, t);
            leaf.roughness = .74f;
            leaf.ior = 1.35f;
            leaf.coat_weight = .05f;
            leaf.coat_roughness = .47f;
            leaf.bump_scale = 210;
            leaf.bump_strength = .09f;
            pigments[i] = lib.register_material(leaf);
        }
    }

    // Returns the index of the instance group that places the new prototype.
    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return uint32_t(out.instances.size() - 1);
    }

    // Five palmate lobes around the petiolar sinus. A smooth maximum of the
    // lobes leaves rounded sinuses, and serrations ride on the outline.
    static float lobe_radius(float theta, const std::array<float, 7>& reach) {
        constexpr std::array<float, 7> center{0, .92f, -.92f, 1.86f, -1.86f, 2.62f, -2.62f};
        float sum = 0;
        for (int i = 0; i < 7; ++i) {
            float d = theta - center[i];
            float c = std::cos(std::min(kHalfPi, std::abs(d) * 1.52f));
            sum += std::pow(reach[i] * std::pow(std::max(c, 0.f), .98f), 5.f);
        }
        return std::pow(sum, .2f);
    }

    void leaf_prototype(int variant, bool dry) {
        Prototype p;
        p.name = dry ? "Shed grape leaf" : "Palmate grape leaf";
        Rng r(seed.child(dry ? "dry-leaf" : "leaf", variant));
        std::array<float, 7> reach{1, .9f, .9f, .69f, .69f, .47f, .47f};
        for (auto& v : reach) v *= r.range(.92f, 1.08f);
        float cup = dry ? r.range(.18f, .5f) : r.range(-.10f, .17f);
        float droop = dry ? -r.range(.05f, .3f) : r.range(.08f, .34f);
        float puff = r.range(.010f, .030f);
        float phase = r.uniform() * kTwoPi;
        float ripple = dry ? .075f : r.range(.018f, .045f);
        float notch = r.range(.8f, 1.2f);
        MaterialId mat = dry ? mat_id(variant % 2 ? B::PonderosaNeedleDry : B::DryGrass) : pigments[variant % 4];
        Mesh m;
        m.name = "Lobed blade";
        m.default_part = dry ? litter : leaves;
        m.default_material = mat;
        m.double_sided = true;
        constexpr int around = 112;
        constexpr std::array<float, 5> rings{.22f, .46f, .69f, .87f, 1.f};
        auto shape = [&](float theta, float t, float edge) {
            float rad = edge * t;
            float x = rad * std::cos(theta), y = rad * std::sin(theta);
            // Interveinal tissue bulges upward between the five main veins.
            float vein = 1;
            for (float c : {0.f, .92f, 1.86f, 2.62f}) vein = std::min(vein, std::abs(std::abs(theta) - c) / .46f);
            float z = puff * std::sqrt(vein) * t * (1.6f - t) + cup * y * y - droop * x * std::abs(x)
                    + ripple * t * t * std::sin(7 * theta + phase) + .016f * std::sin(9 * x + 7 * y + phase);
            return Vec3{x, y, z};
        };
        uint32_t hub = vertex(m, {}, {.5f, .35f}, .5f);
        for (size_t k = 0; k < rings.size(); ++k)
            for (int i = 0; i < around; ++i) {
                float theta = kTwoPi * i / around - kPi;
                int saw = i % 4;
                float tooth = 1 + notch * (saw == 0 ? .052f : saw == 1 ? .010f : saw == 2 ? -.034f : -.006f);
                float edge = lobe_radius(theta, reach) * lerpf(1, tooth, smoothstep(.7f, 1, rings[k]));
                float vein = 1;
                for (float c : {0.f, .92f, 1.86f, 2.62f})
                    vein = std::min(vein, std::abs(std::abs(theta) - c) / .46f);
                float tint = .30f - .62f * std::sqrt(vein) + .25f * rings[k] + r.range(-.13f, .13f);
                uint32_t v = vertex(m, shape(theta, rings[k], edge), {.5f, .35f + .45f * rings[k]}, tint,
                                    .82f + .18f * std::sqrt(vein));
                uint32_t n = i + 1 == around ? v + 1 - around : v + 1;
                if (k) quad(m, v - around, v, n, n - around, mat);
                else {
                    m.indices.insert(m.indices.end(), {hub, v, n});
                    m.face_materials.push_back(mat);
                }
            }
        geom_ops::compute_normals(m);
        auto ribs = strands("Main veins", dry ? mat_id(B::DryGrass) : petiole, dry ? litter : leaves, false);
        for (int i = 0; i < 7; ++i) {
            constexpr std::array<float, 7> center{0, .92f, -.92f, 1.86f, -1.86f, 2.62f, -2.62f};
            float edge = lobe_radius(center[i], reach);
            std::vector<Vec3> pts;
            for (float t : {0.f, .3f, .6f, .93f}) pts.push_back(shape(center[i], t, edge));
            float w = i < 3 ? .0085f : .006f;
            ribs.add_strand(pts, {w, w * .7f, w * .42f, w * .12f}, .5f);
        }
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(ribs));
        uint32_t id = prototype(std::move(p));
        if (!dry) leaf_groups[variant] = id;
        else dry_groups[variant] = id;
    }
    std::array<uint32_t, 4> dry_groups{};

    void berries() {
        // A shared berry keeps thousands of grapes at the cost of one sphere.
        Prototype single;
        single.name = "Grape berry";
        Mesh ball;
        ball.name = "Berry skin";
        ball.default_part = fruit;
        ball.default_material = berry;
        constexpr int rings = 9, sides = 14;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float lat = kPi * j / rings, lon = kTwoPi * i / sides;
                Vec3 d{std::sin(lat) * std::cos(lon), std::sin(lat) * std::sin(lon), std::cos(lat)};
                // The bloom is rubbed thin where neighbours touch the equator.
                uint32_t v = vertex(ball, d * Vec3{1, 1, 1.07f}, {float(i) / sides, float(j) / rings},
                                    .7f * std::cos(lat));
                ball.normals.push_back(d);
                if (i && j) quad(ball, v - sides - 2, v - 1, v, v - sides - 1, berry);
            }
        single.meshes.push_back(std::move(ball));
        uint32_t berry_id = out.add_prototype(std::move(single));

        for (int k = 0; k < bunch_forms; ++k) {
            Seed key = seed.child("bunch", k);
            Rng r(key);
            Prototype p;
            p.name = "Grape bunch";
            float len = r.range(.145f, .195f);
            float girth = r.range(.032f, .042f);
            float size = lerpf(.0045f, .0074f, ripe);
            auto rachis = strands("Rachis and pedicels", stem, fruit, true);
            Vec3 bend{r.range(-.018f, .018f), r.range(-.018f, .018f), 0};
            auto axis_at = [&](float t) { return Vec3{0, 0, -.038f - len * t} + bend * (t * t); };
            rachis.add_strand({{}, {0, 0, -.03f}, axis_at(.4f), axis_at(.95f)}, {.0021f, .002f, .0016f, .0007f}, 0);
            InstanceGroup group;
            group.prototype_index = berry_id;
            std::vector<Vec3> centers;
            bool wing = k % 2 == 0;
            float wing_angle = r.uniform() * kTwoPi;
            for (int i = 0; i < 1700 && centers.size() < 118; ++i) {
                Rng q(key.child("berry", i));
                float t = q.uniform();
                float a = q.uniform() * kTwoPi;
                float shoulder = girth * std::sqrt(smoothstep(-.05f, .16f, t)) * std::pow(1.02f - t, .52f);
                float fill = q.uniform();
                Vec3 c = axis_at(t) + radial(a) * (shoulder * std::sqrt(fill));
                if (wing && t < .3f) c = axis_at(t * .7f) + radial(wing_angle) * (.03f + .035f * q.uniform())
                                        + radial(a) * (.019f * std::sqrt(fill));
                float s = size * q.range(.84f, 1.12f);
                bool free = std::none_of(centers.begin(), centers.end(),
                                         [&](Vec3 o) { return length(o - c) < 1.72f * size; });
                if (!free) continue;
                centers.push_back(c);
                InstanceState state;
                state.instance_id = uint32_t(i);
                float bloom = q.range(.55f, 1.9f);
                state.tint_scale = Vec3{bloom * q.range(.8f, 1.25f), bloom, bloom * q.range(.95f, 1.2f)};
                Vec3 tilt = normalize(up + q.unit_sphere() * .6f);
                float roll = q.uniform() * kTwoPi;
                group.add(orient(c, tilt, roll, s), state);
                if (i % 2) rachis.add_strand({axis_at(std::max(0.f, t - .08f)), c}, {.0008f, .0005f}, 0);
            }
            p.curves.push_back(std::move(rachis));
            p.sub_instances.push_back(std::move(group));
            bunch_groups[k] = prototype(std::move(p));
        }
    }

    float relief(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float berm = .062f * std::exp(-y * y / .10f);
        float broad = .022f * fbm(p * 1.3f, 3);
        float tilled = 1 - smoothstep(.50f, .86f, std::abs(y) + .16f * gradient_noise(p * 2));
        return .036f + berm + broad
             + (.3f + .7f * tilled) * (.062f * aggregates(p, 10) + .024f * aggregates(p, 25)
                                       + .010f * gradient_noise(Vec3{p.x + .7f * p.y, p.y - .7f * p.x, p.z + .4f * p.y} * 21));
    }

    Vec4 soil_tone(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float tone = 1 + .55f * fbm(p * 1.7f, 4) + .25f * gradient_noise(p * 9);
        // Emitters drip a dark damp chain below the hose.
        float drop = (x + half) / .5f;
        float dx = (drop - std::round(drop)) * .5f;
        float reach = length(Vec2{dx, y - .02f});
        float damp = 1 - smoothstep(.06f, .19f, reach + .07f * gradient_noise(p * 11));
        // Thatch between the tufts carries the sward colour into the soil.
        float thatch = .85f * smoothstep(.54f, .88f, std::abs(y) + .30f * fbm(p * 2.6f, 3));
        return loam_tone * (tone * (1 - .48f * damp) * (1 - thatch)) + verge * (tone * thatch);
    }

    void ground() {
        Vec2 extent{half + .45f, 1.22f};
        constexpr float margin = .95f;
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.half_extents = {extent.x + .5f * margin, extent.y + .5f * margin, 1};
        pad.blend_width = 1.6f;
        pad.target_z = 0;
        out.cutouts.push_back(pad);
        const auto& field = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        verge = Vec4(field.to_linear_srgb(), field.nir_850nm());
        out.meshes.push_back(tilth(extent, margin, .026f, offset, loam, soil, verge,
                                   [&](float x, float y) { return relief(x, y); },
                                   [&](float x, float y) { return soil_tone(x, y); }));
        for (int i = 0; i < clod_forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.material = loam;
            o.part = soil;
            o.fracture_planes = 14;
            o.fracture_strength = .46f;
            o.ridge_strength = .22f;
            o.micro_roughness = .16f;
            Prototype p;
            p.name = "Soil clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", i), {1, .8f, .62f}, o));
            clod_groups[i] = prototype(std::move(p));
        }
        int count = int(4 * extent.x * extent.y * 800);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("crumb", i));
            float x = r.range(-extent.x - .3f, extent.x + .3f);
            float y = extent.y * r.normal(0, .42f);
            float d = outside(extent, x, y);
            if (d > .22f) continue;
            float size = .0035f + .019f * std::pow(r.uniform(), 5.f);
            int form = r.range_int(0, clod_forms - 1);
            float roll = r.uniform() * kTwoPi;
            Vec4 c = soil_tone(x, y);
            InstanceState state;
            state.tint_scale = Vec3(c.x / loam_tone.x * r.range(.72f, 1.08f));
            Vec3 pos{x, y, relief(x, y) * std::max(0.f, 1 - 1.7f * d) + size * .08f};
            Vec3 tilt = normalize(up + r.unit_sphere() * .35f);
            out.instances[clod_groups[form]].add(orient(pos, tilt, roll, size), state);
        }
        sward(extent);
        fallen(extent);
    }

    void sward(Vec2 extent) {
        auto live = strands("Mown cover crop", mat_id(B::LiveGrass), sod, false);
        auto cured = strands("Cured cover crop", mat_id(B::DryGrass), sod, false);
        float dry = clampf(.62f - .5f * env.moisture + .2f * turning, .08f, .9f);
        int tufts = int(extent.x * 1250);
        for (int i = 0; i < tufts; ++i) {
            Seed key = seed.child("tuft", i);
            Rng r(key);
            float x = r.range(-extent.x - .8f, extent.x + .8f);
            float y = r.range(-extent.y - .9f, extent.y + .9f);
            Vec3 at{x, y, 0};
            float patch = gradient_noise(offset + at * 1.6f);
            // Mowing keeps the alley closed up to the herbicide band. Outward
            // it thins into the surrounding field.
            float cover = smoothstep(.46f, .82f, std::abs(y) + .16f * patch)
                        * (1 - smoothstep(-.15f, .75f, outside(extent, x, y) - .5f * patch));
            float weed = .035f + .05f * smoothstep(.1f, .4f, patch);
            if (!r.chance(std::max(cover, weed))) continue;
            float d = outside(extent, x, y);
            float z = lerpf(relief(x, y), 0, smoothstep(0, .3f, d));
            float len = r.range(.035f, .085f) * (1 + .7f * patch);
            if (r.chance(.05f)) len *= 2.6f;
            int blades = r.range_int(9, 17);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("blade", j));
                Vec3 dir = radial(b.uniform() * kTwoPi);
                float spread = b.uniform();
                float h = len * b.range(.6f, 1.25f);
                Vec3 root = at + dir * (.03f * spread) + up * (z - .012f);
                float w = b.range(.0009f, .0021f);
                Vec3 tip = root + dir * (h * b.range(.25f, .95f)) + up * h;
                Vec3 mid = lerp(root, tip, .55f) + up * (.16f * h);
                float tint = b.range(-.9f, .9f);
                (b.chance(dry) ? cured : live).add_strand({root, mid, tip}, {w, w * .85f, .0001f}, tint);
            }
        }
        out.curves.push_back(std::move(live));
        out.curves.push_back(std::move(cured));
    }

    void fallen(Vec2 extent) {
        int count = int(extent.x * (22 + 260 * smoothstep(.76f, .95f, env.season)));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("fall", i));
            float x = r.range(-extent.x, extent.x);
            float y = .36f * r.normal();
            if (std::abs(y) > extent.y) continue;
            float size = r.range(.045f, .075f);
            float roll = r.uniform() * kTwoPi;
            int form = r.range_int(0, 3);
            Vec3 tilt = normalize(up + r.unit_sphere() * .3f);
            InstanceState state;
            state.tint_scale = Vec3(r.range(.45f, 1.1f));
            out.instances[dry_groups[form]].add(orient({x, y, relief(x, y) + .010f}, tilt, roll, size), state);
        }
    }

    void end_post(float sign) {
        // Driven well below grade and raked away from the pull of the wires.
        Vec3 foot{sign * (half - .12f), 0, 0};
        Vec3 axis = normalize(Vec3{sign * .10f, 0, 1});
        float len = 2.02f, buried = .62f;
        Mesh m = geom_ops::make_cylinder(.064f, .058f, len + buried, 36, 60, timber, posts, true);
        m.name = "End post";
        AABB box = geom_ops::compute_mesh_bounds(m);
        Vec3 shift{0, 0, -box.min.z - buried};
        Basis f = Basis::from_normal(axis);
        Vec3 key = Rng(seed.child("post", sign > 0)).unit_sphere() * 9;
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i] + shift;
            Vec3 side = normalize(Vec3{p.x, p.y, 0});
            float check = smoothstep(.24f, .42f, gradient_noise(key + Vec3{side.x * 8, side.y * 8, p.z * .16f}));
            p += side * (length(Vec2{p.x, p.y}) * (.04f * gradient_noise(key + side + up * p.z) - .09f * check));
            m.attrs[i].ao = 1 - .62f * check;
            m.attrs[i].curvature = -.5f * check;
            m.attrs[i].height_above_ground = p.z;
            m.attrs[i].drip_factor = .4f;
            m.attrs[i].moisture = .5f * (1 - smoothstep(0, .22f, p.z));
            m.attrs[i].color_jitter = clampf(1.5f * gradient_noise(key + p * 6), -1, 1);
            m.positions[i] = foot + f.to_world(p);
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // Guy wire to a buried screw anchor, with an in-line ratchet.
        auto guy = strands("Anchor guy", wire, wires, true);
        Vec3 head = foot + axis * 1.66f;
        Vec3 eye{sign * (half + .72f), .02f, .02f};
        for (float s : {-.012f, .012f})
            guy.add_strand({head + Vec3{0, s * 5, 0}, lerp(head, eye, .5f) + Vec3{0, s, -.004f}, eye},
                           {.0016f, .0016f, .0016f});
        guy.add_strand({eye + up * .05f, eye, eye - up * .3f}, {.008f, .008f, .008f}, -.7f);
        for (int turn = 0; turn < 3; ++turn)
            for (float h : {fruit_wire, catch_wires[2], 1.66f}) {
                std::vector<Vec3> loop;
                Vec3 c = foot + axis * (h + .004f * turn);
                for (int k = 0; k <= 12; ++k) loop.push_back(c + f.to_world(radial(kTwoPi * k / 12)) * .0655f);
                guy.add_strand(loop, std::vector<float>(13, .0014f));
            }
        out.curves.push_back(std::move(guy));
        Mesh drum = geom_ops::make_cylinder(.021f, .021f, .045f, 18, 1, steel, wires, true);
        Mat4 at = lay(lerp(head, eye, .34f), {0, 1, 0}, head - eye, 1);
        geom_ops::append_mesh(out.meshes.back(), drum, at);
    }

    void line_post(float x, int index) {
        // Roll-formed open section with punched hooks for the catch wires.
        Rng r(seed.child("line-post", index));
        float lean_x = r.range(-.012f, .012f), lean_y = r.range(-.014f, .014f);
        constexpr std::array<Vec2, 12> section{Vec2{-.026f, .017f}, {-.026f, -.017f}, {-.010f, -.017f}, {-.006f, -.010f},
            {.006f, -.010f}, {.010f, -.017f}, {.026f, -.017f}, {.026f, .017f}, {.0235f, .017f}, {.0235f, -.0145f},
            {-.0235f, -.0145f}, {-.0235f, .017f}};
        std::vector<SweepKnot> path;
        for (int i = 0; i <= 12; ++i) {
            float z = -.6f + i * (top - .02f + .6f) / 12;
            path.push_back({{x + lean_x * z, lean_y * z, z}});
        }
        SweepOptions o;
        o.up = {0, 1, 0};
        o.steps_per_span = 1;
        o.material = steel;
        o.part = posts;
        Mesh m = geom_ops::sweep_profile(section, path, o);
        m.name = "Steel line post";
        m.double_sided = true;
        for (float z = .5f; z < top - .1f; z += .095f)
            for (float s : {-1.f, 1.f}) {
                Mesh hook = geom_ops::make_beveled_box({.004f, .007f, .009f}, .0015f, steel, posts);
                Vec3 c{x + lean_x * z + s * .0275f, lean_y * z + .010f, z};
                geom_ops::append_mesh(m, hook, Mat4::translation(c) * Mat4::rotation_x(.35f));
            }
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto& a = m.attrs[i];
            a.height_above_ground = m.positions[i].z;
            a.wear = env.weathering * .55f * (1 - smoothstep(.02f, .45f, m.positions[i].z));
            a.color_jitter = clampf(gradient_noise(m.positions[i] * 9), -1, 1);
        }
        out.meshes.push_back(std::move(m));
    }

    Vec3 wire_point(float x, float y, float z, Seed key) const {
        float bay = std::cos(kPi * x / 1.5f);
        return {x, y + .012f * gradient_noise(offset + Vec3{x * 1.4f, z * 9, y * 40}), z - .009f * bay * bay};
    }

    void trellis() {
        end_post(-1);
        end_post(1);
        int bays = std::max(2, int(std::round(2 * half / 3.f)));
        for (int i = 1; i < bays; ++i) line_post(-half + 2 * half * i / bays, i);
        auto set = strands("Galvanized trellis wires", wire, wires, true);
        auto run = [&](float y, float z, float radius) {
            std::vector<Vec3> pts;
            float reach = half - .12f + .17f * z;
            int steps = int(reach * 4);
            for (int i = 0; i <= steps; ++i)
                pts.push_back(wire_point(lerpf(-reach, reach, float(i) / steps), y, z, seed));
            set.add_strand(pts, std::vector<float>(pts.size(), radius));
        };
        run(0, fruit_wire, .0016f);
        run(.004f, drip_height + .013f, .0013f);
        for (float z : catch_wires) {
            run(.052f, z, .00125f);
            run(-.052f, z, .00125f);
        }
        run(0, top - .05f, .00125f);
        out.curves.push_back(std::move(set));

        auto tube = strands("Drip hose", hose, drip, true);
        std::vector<Vec3> pts;
        int steps = int(half * 8);
        for (int i = 0; i <= steps; ++i) {
            float x = lerpf(-half + .02f, half - .02f, float(i) / steps);
            float sag = .5f + .5f * std::cos(kTwoPi * x / .5f);
            pts.push_back({x, .004f * gradient_noise({x * 3, 1, 7}), drip_height - .011f * sag});
        }
        // The hose drops down the end post to the buried lateral.
        pts.push_back({half + .015f, .075f, drip_height - .05f});
        pts.push_back({half - .03f, .082f, .2f});
        pts.push_back({half - .05f, .08f, -.12f});
        tube.add_strand(pts, std::vector<float>(pts.size(), .0083f));
        for (float x = -half + .25f; x < half - .1f; x += .5f) {
            float z = drip_height - .011f * (.5f + .5f * std::cos(kTwoPi * x / .5f));
            tube.add_strand({{x - .012f, .001f, z}, {x + .012f, .001f, z}}, {.0117f, .0117f}, .3f);
            tube.add_strand({{x, .001f, z - .007f}, {x, .001f, z - .019f}}, {.0034f, .0028f}, .6f);
        }
        for (float x = -half + .5f; x < half - .3f; x += .5f) {
            std::vector<Vec3> clip;
            for (int k = 0; k <= 8; ++k)
                clip.push_back({x, .0098f * std::sin(kTwoPi * k / 8), drip_height - .002f + .0165f * std::cos(kTwoPi * k / 8)});
            tube.add_strand(clip, std::vector<float>(clip.size(), .0014f), .9f);
        }
        out.curves.push_back(std::move(tube));
    }

    void leaf(Rng& r, CurveSet& stalks, Vec3 node, Vec3 reach, float size, float inner) {
        Vec3 joint = node + reach;
        Vec3 bow = lerp(node, joint, .5f) + up * (.018f + .1f * length(reach));
        thread(stalks, {node, bow, joint}, {.0015f, .0012f, .0011f});
        float side = reach.y >= 0 ? 1.f : -1.f;
        // Blades shingle the canopy wall: tips hang while faces meet the sky.
        float hang = r.range(.42f, 1.25f), yaw = r.normal(0, .48f), tilt = r.range(.18f, 1.05f);
        Vec3 along{yaw + reach.x * 2, side * r.range(.18f, .8f), -hang};
        Vec3 face{r.normal(0, .3f), side * (1 - .35f * inner), tilt + .5f * inner};
        int form = r.range_int(0, leaf_forms - 1);
        InstanceState state;
        state.instance_id = uint32_t(r.next_u64());
        float sun = r.range(.80f, 1.17f);
        state.tint_scale = Vec3{sun * r.range(.9f, 1.13f), sun, sun * r.range(.82f, 1.05f)};
        state.weathering = env.weathering * .25f * r.uniform();
        // Older basal leaves carry a little chlorosis even in midsummer.
        if (joint.z < 1.1f && r.chance(.13f)) state.tint_scale = {2.3f, 1.55f, .75f};
        state.scorch = saturate(env.burn_severity * r.range(.6f, 1.5f));
        out.instances[leaf_groups[form]].add(lay(joint, along, face, size), state);
    }

    void tendril(Rng& r, CurveSet& set, Vec3 node, float side) {
        Vec3 d{r.range(-.6f, .6f), side, r.range(.1f, .9f)};
        d = normalize(d);
        float coil = r.range(.006f, .012f);
        std::vector<Vec3> pts;
        std::vector<float> w;
        Basis f = Basis::from_normal(d);
        for (int i = 0; i <= 14; ++i) {
            float t = i / 14.f;
            Vec3 spin = f.to_world(radial(t * t * 15)) * (coil * smoothstep(.35f, .7f, t));
            pts.push_back(node + d * (.12f * t) + spin - up * (.04f * t * t));
            w.push_back(lerpf(.0010f, .0004f, t));
        }
        set.add_strand(pts, w, .4f);
    }

    void shoot(Seed key, Vec3 spur, CurveSet& wood, CurveSet& stalks) {
        Rng r(key);
        float vigor = r.range(.9f, 1.07f);
        bool stray = r.chance(.16f);
        float growth = clampf(foliage + (env.season > .84f ? 1.f : 0.f), .12f, 1);
        float tip = lerpf(spur.z, top * vigor + (stray ? r.range(.05f, .22f) : 0), growth);
        float wander = r.uniform() * kTwoPi;
        float lean = r.range(-.10f, .10f);
        float lane = r.range(-.05f, .05f);
        float nod = stray ? r.range(.12f, .3f) : 0;
        if (r.chance(.5f)) nod = -nod;
        int steps = std::max(2, int((tip - spur.z) / .066f));
        std::vector<Vec3> pts;
        std::vector<float> width;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float z = lerpf(spur.z, tip, t);
            float settle = smoothstep(0, .28f, t);
            float over = std::max(0.f, z - catch_wires[2]);
            Vec3 p{spur.x + lean * t + .022f * std::sin(5 * t + wander) + env.wind_damage * .5f * over,
                   lerpf(spur.y, lane, settle) + .02f * std::sin(7 * t + wander) + nod * over * 2,
                   z - (stray ? .55f * over * over : 0)};
            pts.push_back(p);
            width.push_back(lerpf(.0048f, .0019f, t));
        }
        thread(wood, pts, width, r.range(-.6f, .6f));
        if (foliage < .02f) return;
        float first = r.chance(.5f) ? 1.f : -1.f;
        for (int i = 1; i <= steps; ++i) {
            Rng n(key.child("node", i));
            float t = float(i) / steps;
            Vec3 at = pts[i];
            float side = (i % 2 ? first : -first);
            // Crews strip the fruit zone to open the bunches to air and light.
            float keep = lerpf(.36f, .97f, smoothstep(.88f, 1.12f, at.z));
            keep *= smoothstep(0, .12f, foliage) * (1 - .5f * env.wind_damage);
            if (n.chance(keep)) {
                float len = n.range(.06f, .20f) * (1 - .3f * t);
                Vec3 reach{n.normal(0, .06f), side * len, n.range(-.015f, .06f)};
                float size = n.range(.066f, .096f) * (1 - .42f * smoothstep(.72f, 1, t)) * lerpf(.45f, 1, foliage);
                leaf(n, stalks, at, reach, size, 0);
            }
            // Lateral shoots thicken the wall with smaller, deeper leaves.
            int extra = at.z > .95f && t < .97f ? (n.chance(.72f) ? 2 : 1) : 0;
            for (int k = 0; k < extra; ++k) {
                if (!n.chance(keep)) continue;
                float away = n.chance(.5f) ? 1.f : -1.f;
                Vec3 reach{n.normal(0, .075f), away * n.range(.03f, .27f), n.range(-.05f, .07f)};
                float size = n.range(.045f, .08f) * lerpf(.45f, 1, foliage);
                leaf(n, stalks, at, reach, size, .6f);
            }
            if (at.z > 1.05f && n.chance(.1f)) tendril(n, stalks, at, side);
        }
        bool bearing = env.season > .34f && env.season < .84f;
        int count = bearing ? (r.chance(.68f) ? 2 : 1) : 0;
        for (int k = 0; k < count; ++k) {
            Rng n(key.child("fruit", k));
            Vec3 at = pts[std::min(steps, n.range_int(1, 2) + 2 * k)];
            float side = n.chance(.62f) ? 1.f : -1.f;
            Vec3 hang = at + Vec3{n.range(-.045f, .045f), side * n.range(.035f, .10f), n.range(-.05f, .015f)};
            thread(stalks, {at, lerp(at, hang, .5f) + up * .012f, hang}, {.0021f, .002f, .002f}, .2f);
            int form = n.range_int(0, bunch_forms - 1);
            float roll = n.uniform() * kTwoPi;
            float size = n.range(.86f, 1.18f);
            Vec3 tilt = normalize(up + n.unit_sphere() * .13f);
            InstanceState state;
            state.instance_id = uint32_t(n.next_u64());
            state.tint_scale = Vec3(n.range(.82f, 1.2f));
            out.instances[bunch_groups[form]].add(orient(hang, tilt, roll, size), state);
        }
    }

    void vine(int index, CurveSet& wood, CurveSet& stalks, CurveSet& strips) {
        Seed key = seed.child("vine", index);
        Rng r(key);
        float x0 = (index - .5f * (vines - 1)) * spacing + r.range(-.05f, .05f);
        float y0 = r.range(-.03f, .03f);
        float thick = r.range(.026f, .036f) * (.62f + .55f * env.age);
        TubeGraph g;
        g.name = "Vitis vinifera";
        int node = -1;
        float twist = r.uniform() * kTwoPi, sway = r.range(.025f, .06f);
        float grade = relief(x0, y0);
        constexpr int rise = 22;
        for (int i = 0; i <= rise; ++i) {
            float t = float(i) / rise;
            float z = lerpf(grade - .16f, fruit_wire - .06f, t);
            float open = smoothstep(.1f, .4f, t) * (1 - .6f * t);
            Vec3 p{x0 + sway * open * std::sin(6.1f * t + twist), y0 * (1 - t) + sway * open * std::cos(4.7f * t + twist), z};
            float knot = 1 + .30f * gradient_noise({twist * 3, z * 9, 1}) + .16f * gradient_noise({twist, z * 24, 5});
            float swell = 1 + .55f * std::exp(-40 * (1 - t) * (1 - t)) + .5f * std::exp(-90 * std::max(0.f, t - .12f) * t);
            node = g.add_node({p, thick * knot * swell * (1 - .18f * t), node, vine_bark, bark, 0, 1});
        }
        const int head = node;
        for (float side : {-1.f, 1.f}) {
            Seed arm = key.child("cordon", side > 0);
            Rng a(arm);
            node = head;
            int first = int(g.nodes.size());
            float reach = .5f * spacing - a.range(.01f, .05f);
            float wave = a.uniform() * kTwoPi;
            int steps = 18;
            Vec3 base = g.nodes[head].pos;
            for (int i = 1; i <= steps; ++i) {
                float t = float(i) / steps;
                float x = base.x + side * reach * t;
                float z = lerpf(base.z, fruit_wire - .017f, smoothstep(0, .22f, t)) + .011f * std::sin(9 * t + wave);
                float y = lerpf(base.y, 0, smoothstep(0, .3f, t)) + .011f * std::sin(12 * t + wave);
                float knot = 1 + .34f * gradient_noise({wave * 3, t * 11, side});
                float rad = thick * lerpf(.72f, .36f, t) * knot;
                node = g.add_node({{x, y, z}, rad, node, vine_bark, bark, 1, 1 - t});
            }
            int spurs = std::max(3, int(reach / .098f));
            for (int i = 0; i < spurs; ++i) {
                Rng s(arm.child("spur", i));
                float t = (i + .35f + .4f * s.uniform()) / spurs;
                int parent = first + std::min(steps - 1, int(t * steps));
                Vec3 p = g.nodes[parent].pos;
                Vec3 q = p + Vec3{s.range(-.015f, .015f), s.range(-.02f, .02f), s.range(.035f, .06f)};
                spur_nodes.push_back({parent, q});
                shoot(arm.child("shoot", i), q, wood, stalks);
                if (s.chance(.36f)) {
                    Vec3 q2 = q + Vec3{s.range(-.03f, .03f), s.range(-.015f, .015f), -.01f};
                    shoot(arm.child("twin", i), q2, wood, stalks);
                }
            }
            // Old spurs swell into knuckles where last year's canes were cut.
            for (auto& [parent, q] : spur_nodes) {
                int k = g.add_node({lerp(g.nodes[parent].pos, q, .6f), .0125f, parent, vine_bark, bark, 2, .5f});
                g.add_node({q, .0085f, k, cane, bark, 2, .2f});
            }
            spur_nodes.clear();
        }
        // Exfoliating bark hangs in narrow vertical ribbons.
        for (int i = 0; i < 70; ++i) {
            Rng s(key.child("strip", i));
            int k = s.range_int(4, rise - 4);
            int span = s.range_int(2, 4);
            float a = s.uniform() * kTwoPi;
            float lift = s.range(1.0f, 1.12f);
            std::vector<Vec3> pts;
            std::vector<float> w;
            for (int j = 0; j <= span; ++j) {
                auto& n = g.nodes[k + j];
                float peel = j == 0 || j == span ? s.range(0, .006f) : 0;
                pts.push_back(n.pos + radial(a + .1f * j) * (n.radius * lift + peel));
                w.push_back(j == span ? .0003f : s.range(.0012f, .0032f));
            }
            strips.add_strand(pts, w, s.range(-1, 1));
        }
        TubeMeshOptions o;
        o.radial_segments_base = 22;
        o.radial_segments_min = 7;
        o.subdivisions_per_segment = 2;
        o.bark_ridge_depth = .17f;
        o.bark_ridge_freq = 9;
        o.bark_vertical_scale = .16f;
        Mesh m = geom_ops::mesh_tube_graph(g, o, key.child("rind"));
        m.name = "Gnarled vine";
        m.tangents = {};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto& a = m.attrs[i];
            Vec3 p = m.positions[i];
            float furrow = gradient_noise(p * Vec3{140, 140, 17});
            a.height_above_ground = p.z;
            a.ao = clampf(.86f + .8f * furrow, .35f, 1);
            a.color_jitter = clampf(1.6f * gradient_noise(p * Vec3{60, 60, 9}), -1, 1);
        }
        out.meshes.push_back(std::move(m));
        out.skeletons.push_back(std::move(g));
    }
    std::vector<std::pair<int, Vec3>> spur_nodes;

    void grow() {
        auto& h = out.terrain_hint;
        h.slope_deg = 1.5f;
        h.relief_amplitude = .12f;
        h.patch_radius = 24;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = h.ground_material;
        h.accent_radius = 7;
        h.grass_density = 1.7f;
        h.preferred_target_z = 1.0f;
        h.preferred_camera_dist = half * 2.4f;
        for (int i = 0; i < leaf_forms; ++i) leaf_prototype(i, false);
        for (int i = 0; i < 4; ++i) leaf_prototype(i, true);
        berries();
        ground();
        trellis();
        auto wood = strands("Green canes", cane, canes, true);
        auto stalks = strands("Petioles, peduncles and tendrils", petiole, leaves, true);
        auto strips = strands("Peeling bark", vine_bark, bark, false);
        for (int i = 0; i < vines; ++i) vine(i, wood, stalks, strips);
        out.curves.push_back(std::move(wood));
        out.curves.push_back(std::move(stalks));
        out.curves.push_back(std::move(strips));
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = vines * (9.0 + 11 * env.age) + 34 * half + 2 * 21;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "vineyard_trellis_row";
    out.category = "vegetation.crop";
    Vineyard(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("vineyard_trellis_row", "vegetation.crop",
                    "Trellised wine grape row (Vitis vinifera) with drip irrigation", generate)
