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
constexpr float divergence = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z follows `axis`, spun by `roll`.
Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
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

constexpr int spray_forms = 12;
constexpr int fruit_forms = 4;
constexpr int litter_forms = 4;
constexpr int clod_forms = 4;

struct Citrus {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId bole = out.register_part("Trunk and scaffold limbs", "tree.trunk");
    PartId limbs = out.register_part("Fruiting branches", "tree.branch");
    PartId leaves = out.register_part("Glossy evergreen leaves", "tree.foliage");
    PartId fruit = out.register_part("Oranges", "tree.fruit");
    PartId flowers = out.register_part("Orange blossom", "tree.flower");
    PartId soil = out.register_part("Irrigation basin", "ground.soil");
    PartId litter = out.register_part("Fallen leaves", "ground.litter");
    PartId weeds = out.register_part("Basin weeds", "ground.grass");
    PartId line = out.register_part("Microsprinkler", "infrastructure.irrigation");
    MaterialId bark, twig, button, petal, earth, plastic;
    std::array<MaterialId, 4> lamina;
    std::array<MaterialId, 2> rind;
    std::array<uint32_t, spray_forms> sprays;
    std::array<uint32_t, fruit_forms> oranges;
    std::array<uint32_t, litter_forms> shed;
    std::array<uint32_t, clod_forms> clods;
    Vec3 offset;
    Vec4 soil_colour{.105f, .071f, .044f, .165f}, verge;
    float height, radius, skirt, trunk;
    float ripe, bloom, basin;
    int crop;

    Citrus(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed), offset(Rng(seed.child("ground")).unit_sphere() * 23) {
        Rng r(seed.child("habit"));
        float natural = r.range(4.3f, 4.9f) * (.66f + .52f * env.age);
        height = clampf(params.get_float("height", natural), 1.6f, 6.5f);
        float aspect = r.range(.455f, .49f);
        radius = clampf(params.get_float("crown_radius", height * aspect), .7f, 3.6f);
        skirt = clampf(params.get_float("skirt_height", .40f), .15f, 1.4f);
        trunk = .021f * height * r.range(.96f, 1.12f);
        // Valencia fruit hangs through the following summer. The autumn crop
        // is still green and colours again as nights cool toward winter.
        float autumn = smoothstep(.66f, .74f, env.season) * (1 - smoothstep(.84f, .97f, env.season));
        ripe = clampf(params.get_float("ripeness", 1 - .8f * autumn), 0, 1);
        bloom = smoothstep(.17f, .24f, env.season) * (1 - smoothstep(.31f, .38f, env.season));
        crop = int(clampf(params.get_float("fruit_count", 760 * (radius * radius) / (2.15f * 2.15f)), 0, 2500));
        basin = radius + .28f;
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
        auto m = derive(B::PonderosaBarkOuter, "Smooth citrus bark", {.072f, .058f, .043f}, .22f);
        m.micro_detail = MicroDetailType::LimeMortar;
        m.weathering_tint = {.082f, .080f, .062f};
        m.bump_scale = 62;
        m.bump_strength = .22f;
        m.roughness = .84f;
        m.density_kg_m3 = 780;
        bark = lib.register_material(m);
        m = derive(B::WeatheredTimber, "Green citrus twig", {.062f, .088f, .028f}, .42f);
        m.micro_detail = MicroDetailType::None;
        twig = lib.register_material(m);
        m = derive(B::WeatheredTimber, "Fruit button", {.115f, .125f, .048f}, .38f);
        m.micro_detail = MicroDetailType::None;
        button = lib.register_material(m);
        m = derive(B::LiveGrass, "Orange blossom petal", {.64f, .63f, .55f}, .68f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.2f, .2f, .17f}, .25f);
        m.roughness = .5f;
        petal = lib.register_material(m);
        m = derive(B::DarkPaintedWood, "Irrigation polyethylene", {.024f, .023f, .022f}, .05f);
        m.micro_detail = MicroDetailType::None;
        plastic = lib.register_material(m);
        m = derive(B::SierraSoil, "Orchard sandy loam", soil_colour.xyz(), soil_colour.w);
        m.bump_scale = 74;
        m.bump_strength = .44f;
        earth = lib.register_material(m);

        // Carotenoids cut everything below 520 nm. Flavedo has no absorber in
        // the near infrared, so fruit nearly vanishes from the CIR red band.
        Spectrum12 gold{{.010f, .010f, .011f, .028f, .162f, .420f, .580f, .625f, .640f, .652f, .655f, .610f}};
        Spectrum12 young{{.030f, .032f, .036f, .085f, .125f, .076f, .055f, .040f, .290f, .490f, .510f, .480f}};
        for (int i = 0; i < 2; ++i) {
            m = derive(B::DefaultNeutral, i ? "Valencia rind, shaded" : "Valencia rind", {.5f, .2f, .02f}, .6f);
            float t = saturate(ripe - .16f * i);
            for (int k = 0; k < Spectrum12::kBands; ++k) m.reflectance.v[k] = lerpf(young.v[k], gold.v[k], t);
            // Oil glands pit the flavedo at roughly one per millimetre.
            m.micro_detail = MicroDetailType::LimeMortar;
            m.bump_scale = 230;
            m.bump_strength = .055f;
            m.roughness = .43f;
            m.coat_weight = .12f;
            m.coat_roughness = .33f;
            m.subsurface = .35f;
            m.moisture_darkening = .05f;
            m.weathering_tint = lerp({.06f, .09f, .02f}, {.45f, .125f, .008f}, t);
            m.density_kg_m3 = 900;
            rind[i] = lib.register_material(m);
        }
        // Citrus sinensis: thick palisade keeps visible reflectance low and the
        // near-infrared shoulder high. The cuticle adds a sharp highlight.
        Spectrum12 green{{.020f, .021f, .022f, .044f, .066f, .034f, .026f, .021f, .205f, .455f, .492f, .468f}};
        Spectrum12 light{{.001f, .001f, .002f, .030f, .056f, .019f, .008f, .002f, .160f, .335f, .352f, .338f}};
        constexpr std::array<float, 4> tone{.82f, 1.0f, 1.22f, 2.05f};
        for (int i = 0; i < 4; ++i) {
            auto leaf = lib.get(mat_id(B::LiveGrass));
            leaf.name = i == 3 ? "Citrus flush leaf" : "Citrus lamina " + std::to_string(i);
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                float v = k < 8 ? tone[i] : 1;
                leaf.reflectance.v[k] = green.v[k] * v;
                leaf.transmittance.v[k] = light.v[k] * (k < 8 ? v * v : 1);
            }
            leaf.weathering_tint = {.034f, .046f, .015f};
            leaf.roughness = .54f;
            leaf.ior = 1.38f;
            leaf.coat_weight = .10f;
            leaf.coat_roughness = .33f;
            leaf.bump_scale = 170;
            leaf.bump_strength = .05f;
            lamina[i] = lib.register_material(leaf);
        }
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return uint32_t(out.instances.size() - 1);
    }

    // Elliptic blade folded along the midrib, tip recurved, margin crenulate.
    void blade(Mesh& m, Rng& r, Vec3 base, Vec3 along, Vec3 face, float len, MaterialId mat, bool dry = false) {
        Vec3 x = normalize(along), y = normalize(cross(face, x)), z = cross(x, y);
        float width = len * r.range(.23f, .285f);
        float fold = dry ? r.range(.3f, 1.1f) : r.range(.14f, .5f);
        float curl = dry ? r.range(-.5f, .5f) : r.range(-.42f, -.02f);
        float wave = r.range(.01f, .045f), phase = r.uniform() * kTwoPi;
        float tint = r.range(-.7f, .7f);
        constexpr int steps = 11;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float w = width * std::pow(std::max(0.f, std::sin(kPi * std::pow(t, .87f))), .74f) * (1 - .16f * t) + .0006f;
            for (int j = -2; j <= 2; ++j) {
                float u = j * .5f, a = std::abs(u);
                float h = fold * a * w * (1.25f - .55f * a) + curl * len * t * t + wave * len * a * std::sin(9 * t + phase + u);
                uint32_t k = vertex(m, base + x * (len * t) + y * (u * w) + z * h, {.5f + .5f * u, t},
                                    tint + (j == 0 ? .55f : 0.f) + r.range(-.08f, .08f), j == 0 ? .85f : 1);
                if (i && j > -2) quad(m, k - 6, k - 1, k, k - 5, mat);
            }
        }
    }

    void spray(int form) {
        Seed key = seed.child("spray", form);
        Rng r(key);
        Prototype p;
        p.name = "Orange leaf spray";
        Mesh m;
        m.name = "Elliptic blades";
        m.default_part = leaves;
        m.double_sided = true;
        auto wood = strands("Angled twigs", twig, limbs, true);
        // Up to a sixth of the sprays carry a pale new flush.
        bool young = form % 6 == 5;
        int shoots = r.range_int(2, 3);
        for (int s = 0; s < shoots; ++s) {
            Rng q(key.child("shoot", s));
            float bearing = s * 2.3f + q.uniform(), open = q.range(.55f, 1.2f);
            Vec3 dir = s ? normalize(up + radial(bearing) * open) : up;
            float len = q.range(.15f, .24f) * (s ? .82f : 1.f);
            Vec3 start = s ? up * q.range(.015f, .06f) : Vec3{0, 0, -.12f};
            Vec3 end = start + dir * (len + (s ? 0 : .12f));
            Vec3 bend = q.unit_sphere() * .016f;
            auto at = [&](float t) { return lerp(start, end, t) + bend * (4 * t * (1 - t)); };
            thread(wood, {at(0), at(.33f), at(.67f), at(1)}, {.0031f, .0027f, .0021f, .0012f}, q.range(-.5f, .5f));
            Basis f = Basis::from_normal(dir);
            int count = q.range_int(8, 11);
            float first = s ? .12f : .42f;
            for (int i = 0; i < count; ++i) {
                float t = lerpf(first, 1, (i + .5f * q.uniform()) / count);
                float a = i * divergence + s;
                Vec3 side = f.to_world(radial(a));
                float open = lerpf(1.35f, .55f, t) + q.range(-.2f, .2f);
                Vec3 along = normalize(dir * std::cos(open) + side * std::sin(open) + q.unit_sphere() * .16f);
                Vec3 face = normalize(dir * .9f + side * -.25f + q.unit_sphere() * .34f);
                Vec3 node = at(t);
                Vec3 joint = node + along * q.range(.010f, .018f);
                wood.add_strand({node, joint}, {.0011f, .0009f}, .3f);
                float size = q.range(.062f, .098f) * (young && t > .7f ? .74f : 1.f);
                int tone = q.range_int(0, 2);
                blade(m, q, joint, along, face, size, lamina[young && t > .55f ? 3 : tone]);
            }
            if (bloom > .05f && q.chance(bloom)) blossom(m, q, end, dir);
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        sprays[form] = prototype(std::move(p));
    }

    void blossom(Mesh& m, Rng& r, Vec3 at, Vec3 dir) {
        m.face_parts.resize(m.triangle_count(), leaves);
        for (int k = 0; k < 4; ++k) {
            Vec3 axis = normalize(dir + r.unit_sphere() * .8f);
            Vec3 c = at + axis * r.range(.008f, .022f);
            Basis f = Basis::from_normal(axis);
            for (int i = 0; i < 5; ++i) {
                Vec3 side = f.to_world(radial(kTwoPi * i / 5));
                blade(m, r, c, side + axis * .35f, axis, .017f, petal);
            }
        }
        m.face_parts.resize(m.triangle_count(), flowers);
    }

    void orange(int form) {
        Rng r(seed.child("orange", form));
        Prototype p;
        p.name = "Valencia orange";
        Mesh m;
        m.name = "Rind";
        m.default_part = fruit;
        m.default_material = rind[form % 2];
        constexpr int rings = 20, sides = 30;
        float squash = r.range(.92f, 1.03f), phase = r.uniform() * kTwoPi;
        Vec3 key = r.unit_sphere() * 9;
        for (int j = 0; j <= rings; ++j)
            for (int i = 0; i <= sides; ++i) {
                float lat = kPi * j / rings, lon = kTwoPi * (i % sides) / sides;
                Vec3 d{std::sin(lat) * std::cos(lon), std::sin(lat) * std::sin(lon), std::cos(lat)};
                float dimple = .10f * std::exp(-24 * lat * lat) + .045f * std::exp(-60 * (kPi - lat) * (kPi - lat));
                float ribs = .012f * std::cos(8 * lon + phase) * std::exp(-7 * lat * lat);
                float lump = .022f * gradient_noise(key + d * 1.5f);
                Vec3 q = d * Vec3{1, 1, squash} * (1 - dimple + ribs + lump);
                // Shift so the button sits at the origin and the fruit hangs.
                uint32_t k = vertex(m, q - up * (.90f * squash), {float(i) / sides, float(j) / rings},
                                    .9f * gradient_noise(key + d * 2) - 1.1f * std::exp(-12 * lat * lat));
                if (i && j) quad(m, k - sides - 2, k - 1, k, k - sides - 1, m.default_material);
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rings; ++j) {
            Vec3& a = m.normals[j * (sides + 1)];
            Vec3& b = m.normals[j * (sides + 1) + sides];
            a = b = normalize(a + b);
        }
        p.meshes.push_back(std::move(m));
        auto stem = strands("Fruit stalk", button, fruit, true);
        thread(stem, {{0, 0, -.03f}, {.02f, 0, .3f}, {.1f, .06f, .95f}, {.22f, .05f, 1.7f}}, {.075f, .055f, .05f, .055f});
        for (int i = 0; i < 5; ++i) {
            Vec3 d = radial(i * kTwoPi / 5);
            stem.add_strand({{0, 0, .005f}, d * .09f + up * .015f, d * .17f - up * .012f}, {.05f, .045f, .015f}, -.4f);
        }
        p.curves.push_back(std::move(stem));
        oranges[form] = prototype(std::move(p));
    }

    // Clipped globe with a flat skirt. Lumps are the outlines of major limbs.
    Vec3 crown(Vec3 d, float depth) const {
        float mid = lerpf(skirt, height, .47f);
        float tall = d.z > 0 ? height - mid : mid - skirt;
        float lump = 1 + .19f * gradient_noise(offset + d * 2.2f) + .085f * gradient_noise(offset + d * 5.4f);
        lump = clampf(lump, .84f, 1.13f);
        float shoulder = std::pow(std::abs(d.z), .92f) * (d.z > 0 ? 1.f : -1.f);
        // Below the equator the wall drops almost straight to the skirt.
        float z4 = d.z * d.z * d.z * d.z;
        float wall = d.z < 0 ? std::sqrt((1 - z4) / std::max(.02f, 1 - d.z * d.z)) : 1;
        return Vec3{d.x * radius * lump * wall, d.y * radius * lump * wall, mid + shoulder * tall * (d.z > 0 ? lerpf(1, lump, .7f) : 1)}
               * depth + Vec3{0, 0, mid} * (1 - depth);
    }

    void frame() {
        TubeGraph g;
        g.name = "Citrus sinensis";
        Rng r(seed.child("frame"));
        float phase = r.uniform() * kTwoPi;
        float fork = clampf(.16f * height, .35f, .85f);
        int node = -1;
        Vec3 lean = radial(phase) * r.range(.03f, .09f);
        for (int i = 0; i <= 14; ++i) {
            float t = float(i) / 14;
            float z = lerpf(-.30f, fork, t);
            // The bud union bulges a hand above the soil.
            float union_bulge = .16f * std::exp(-120 * (z - .19f) * (z - .19f));
            float flare = 1 + .55f * std::exp(-9 * std::max(0.f, z + .02f)) + union_bulge;
            node = g.add_node({lean * std::max(0.f, z) + up * z, trunk * flare * (1 - .10f * t), node, bark, bole, 0, 1, .10f});
        }
        int head = node;
        std::vector<int> level{head};
        // Each generation reaches a set of evenly spread targets in the crown
        // and forks from the nearest limb of the generation before it.
        auto extend = [&](int count, float depth, float width, float tip, int order, int steps, float lift) {
            std::vector<int> next;
            Seed key = seed.child("order", order);
            for (int i = 0; i < count; ++i) {
                Rng q(key.child("limb", i));
                float z = 1 - 1.72f * (i + .5f) / count + q.range(-.05f, .05f);
                z = clampf(z, -.80f, .98f);
                if (order == 1) z = q.range(-.10f, .55f);
                float a = phase + i * divergence + q.range(-.22f, .22f);
                Vec3 d = radial(a) * std::sqrt(1 - z * z) + up * z;
                Vec3 goal = crown(d, depth * q.range(.93f, 1.06f));
                int best = level.front();
                float nearest = 1e9f;
                for (int id : level) {
                    float away = length(g.nodes[id].pos - goal);
                    if (away < nearest) { nearest = away; best = id; }
                }
                Vec3 from = g.nodes[best].pos;
                float w = std::min(width * q.range(.82f, 1.15f), g.nodes[best].radius * .88f);
                Vec3 arc = up * (lift * nearest) + q.unit_sphere() * (.10f * nearest);
                int at = best;
                for (int k = 1; k <= steps; ++k) {
                    float t = float(k) / steps;
                    Vec3 p = lerp(from, goal, t) + arc * (4 * t * (1 - t)) + q.unit_sphere() * (.022f * nearest);
                    at = g.add_node({p, lerpf(w, tip, std::pow(t, .8f)), at, bark, order < 2 ? bole : limbs, uint8_t(order), 1 - t});
                    if (k * 2 >= steps) next.push_back(at);
                }
            }
            level = std::move(next);
        };
        extend(5, .46f, trunk * .72f, trunk * .40f, 1, 7, -.05f);
        extend(34, .68f, trunk * .36f, .012f, 2, 6, .05f);
        extend(190, .84f, .0135f, .0062f, 3, 5, .07f);
        extend(760, .93f, .0065f, .0028f, 4, 3, .06f);
        TubeMeshOptions o;
        o.radial_segments_base = 34;
        o.radial_segments_min = 4;
        o.subdivisions_per_segment = 1;
        o.bark_ridge_depth = .022f;
        o.bark_ridge_freq = 3;
        o.bark_vertical_scale = .5f;
        o.root_flare_height = .3f;
        o.branch_collar = .22f;
        Mesh m = geom_ops::mesh_tube_graph(g, o, seed.child("rind"));
        m.name = "Trunk and branch frame";
        m.uvs = {};
        m.tangents = {};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            auto& a = m.attrs[i];
            Vec3 p = m.positions[i];
            a.height_above_ground = p.z;
            a.sky_exposure = .35f;
            a.moisture = .5f * (1 - smoothstep(.02f, .22f, p.z));
            a.color_jitter = clampf(1.5f * fbm(offset + p * Vec3{11, 11, 4}, 3), -1, 1);
        }
        out.meshes.push_back(std::move(m));
        out.skeletons.push_back(std::move(g));
    }

    void canopy() {
        float area = 4 * kPi * radius * (radius + .5f * height) * .5f;
        int count = int(area * 118 * (1 - .45f * env.wind_damage));
        Seed key = seed.child("canopy");
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("site", i));
            float z = 1 - 1.93f * (i + r.uniform()) / count;
            float a = i * divergence + r.range(-.06f, .06f);
            Vec3 d = radial(a) * std::sqrt(std::max(0.f, 1 - z * z)) + up * z;
            // Shade kills interior leaves, so foliage packs the outer shell.
            float depth = 1 - .30f * std::pow(r.uniform(), 1.7f);
            float scorch = saturate(1.25f * env.burn_severity - .35f * saturate(.5f + .5f * z) + r.range(-.1f, .1f));
            if (r.chance(.9f * scorch * scorch)) continue;
            // Small sky gaps open between the lobes of neighbouring limbs.
            float hollow = gradient_noise(offset + d * 5.8f);
            if (depth > .88f && hollow < -.26f && r.chance(.8f)) continue;
            Vec3 pos = crown(d, depth) + r.unit_sphere() * .06f;
            if (pos.z < .16f) continue;
            float sag = smoothstep(.25f, -.75f, z);
            Vec3 axis = normalize(d * Vec3{1, 1, .8f} + up * (.52f - .95f * sag - .7f * env.snow_load) + r.unit_sphere() * .55f);
            int form = r.range_int(0, spray_forms - 1);
            if (form % 6 == 5 && r.chance(.45f)) form = r.range_int(0, 4);
            float roll = r.uniform() * kTwoPi, size = r.range(.86f, 1.17f);
            InstanceState state;
            state.instance_id = uint32_t(r.next_u64());
            float tone = r.range(.80f, 1.18f) * lerpf(.72f, 1.04f, smoothstep(.72f, 1, depth));
            state.tint_scale = Vec3{tone * r.range(.92f, 1.14f), tone, tone * .82f};
            state.weathering = .2f * env.weathering * r.uniform();
            state.scorch = scorch;
            out.instances[sprays[form]].add(orient(pos, axis, roll, size), state);
        }
    }

    void fruit_set() {
        for (int i = 0; i < crop; ++i) {
            Seed key = seed.child("fruit", i);
            Rng r(key);
            float z = 1 - 1.80f * std::pow(r.uniform(), .82f);
            float a = r.uniform() * kTwoPi;
            Vec3 d = radial(a) * std::sqrt(std::max(0.f, 1 - z * z)) + up * z;
            // Bearing wood is patchy, so the load gathers in drifts.
            if (r.chance(saturate(.32f - 1.3f * gradient_noise(offset + d * 3.1f)))) continue;
            // Weight swings the fruit out through the leaf wall.
            Vec3 at = crown(d, r.range(.985f, 1.055f)) + Vec3{d.x, d.y, 0} * .045f;
            int bunch = r.chance(.24f) ? r.range_int(2, 3) : 1;
            for (int k = 0; k < bunch; ++k) {
                Rng q(key.child("one", k));
                float size = q.range(.0350f, .0430f) * (.72f + .28f * ripe);
                Vec3 pos = at + (k ? radial(k * 2.4f + a) * .062f - up * (.018f * k) : Vec3{});
                if (pos.z < .2f) continue;
                Vec3 tilt = normalize(up + q.unit_sphere() * .32f - d * .15f);
                float roll = q.uniform() * kTwoPi;
                InstanceState state;
                state.instance_id = uint32_t(q.next_u64());
                float tone = q.range(.86f, 1.12f);
                state.tint_scale = Vec3{tone, tone * q.range(.82f, 1.12f), tone};
                state.scorch = saturate(.8f * env.burn_severity);
                int form = q.range_int(0, fruit_forms - 1);
                out.instances[oranges[form]].add(orient(pos + up * size, tilt, roll, size), state);
            }
        }
    }

    float relief(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float rim = basin + .16f * fbm(p * .9f, 3);
        float d = length(Vec2{x, y});
        float ring = std::exp(-(d - rim) * (d - rim) / .035f);
        float mound = .055f * std::exp(-d * d / .16f);
        float outer = 1 - smoothstep(rim + .1f, rim + .75f, d);
        float rough = .5f + .5f * smoothstep(rim - .6f, rim - .1f, d);
        return outer * (.016f + mound + .125f * ring + .014f * fbm(p * 1.5f, 3)
                        + rough * (.044f * aggregates(p, 10) + .020f * aggregates(p, 24)) + .006f * gradient_noise(Vec3{p.x + .7f * p.y, p.y - .7f * p.x, p.z + .4f * p.y} * 21));
    }

    Vec4 soil_tone(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float d = length(Vec2{x, y});
        float tone = 1 + .5f * fbm(p * 1.6f, 4) + .2f * gradient_noise(p * 8);
        // Water stands longest in the low ground just inside the ring.
        float wet = (1 - smoothstep(basin - .5f, basin - .05f, d + .5f * fbm(p * 1.2f, 3))) * smoothstep(.2f, .6f, d);
        float k = smoothstep(basin + .22f, basin + .62f, d + .4f * fbm(p * 1.8f, 3));
        return soil_colour * (tone * (1 - .40f * wet) * (1 - k)) + verge * k;
    }

    void ground() {
        Vec2 extent{basin + .45f, basin + .45f};
        constexpr float margin = .5f;
        CutoutVolume pad;
        pad.half_extents = {basin + .25f, basin + .25f, 1};
        pad.blend_width = 2;
        out.cutouts.push_back(pad);
        const auto& field = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        verge = Vec4(field.to_linear_srgb(), field.nir_850nm());
        out.meshes.push_back(tilth(extent, margin, .026f, offset, earth, soil, verge,
                                   [&](float x, float y) { return relief(x, y) + .004f; },
                                   [&](float x, float y) { return soil_tone(x, y); }));
        for (int i = 0; i < clod_forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 14;
            o.fracture_strength = .46f;
            o.ridge_strength = .22f;
            o.micro_roughness = .16f;
            o.material = earth;
            o.part = soil;
            Prototype p;
            p.name = "Basin clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", i), {1, .8f, .66f}, o));
            clods[i] = prototype(std::move(p));
        }
        for (int i = 0; i < int(basin * basin * 1500); ++i) {
            Rng r(seed.child("crumb", i));
            float d = basin * std::sqrt(r.uniform()) * 1.12f;
            Vec3 at = radial(r.uniform() * kTwoPi) * d;
            if (r.chance(.55f * (1 - smoothstep(basin - .7f, basin - .2f, d)))) continue;
            float size = .004f + .024f * std::pow(r.uniform(), 5.f);
            int form = r.range_int(0, clod_forms - 1);
            float roll = r.uniform() * kTwoPi;
            InstanceState state;
            state.tint_scale = Vec3(soil_tone(at.x, at.y).x / soil_colour.x * r.range(.72f, 1.12f));
            Vec3 tilt = normalize(up + r.unit_sphere() * .35f);
            out.instances[clods[form]].add(orient(at + up * (relief(at.x, at.y) + size * .1f), tilt, roll, size), state);
        }
        for (int i = 0; i < litter_forms; ++i) {
            Rng r(seed.child("shed", i));
            Prototype p;
            p.name = "Fallen citrus leaf";
            Mesh m;
            m.name = "Dry leaf";
            m.default_part = litter;
            m.double_sided = true;
            blade(m, r, {-.04f, 0, 0}, {1, 0, 0}, up, .08f, mat_id(i % 2 ? B::PonderosaNeedleDry : B::DryGrass), true);
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            shed[i] = prototype(std::move(p));
        }
        for (int i = 0; i < int(basin * basin * 210); ++i) {
            Rng r(seed.child("leaf-fall", i));
            float d = basin * std::sqrt(r.uniform()) * 1.05f;
            Vec3 at = radial(r.uniform() * kTwoPi) * d;
            Vec3 tilt = normalize(up + r.unit_sphere() * .3f);
            int form = r.range_int(0, litter_forms - 1);
            float roll = r.uniform() * kTwoPi, size = r.range(.75f, 1.15f), tone = r.range(.4f, 1.05f);
            InstanceState state;
            state.tint_scale = Vec3{tone, tone * r.range(.85f, 1.1f), tone};
            out.instances[shed[form]].add(orient(at + up * (relief(at.x, at.y) + .008f), tilt, roll, size), state);
        }
        // Windfalls roll to the inner foot of the ring.
        for (int i = 0; i < crop / 62; ++i) {
            Rng r(seed.child("windfall", i));
            float d = r.range(.55f, .97f) * basin;
            Vec3 at = radial(r.uniform() * kTwoPi) * d;
            float size = r.range(.033f, .039f);
            Vec3 tilt = r.unit_sphere();
            float roll = r.uniform() * kTwoPi;
            int form = r.range_int(0, fruit_forms - 1);
            // The prototype hangs below its button, so recentre it on the soil.
            Vec3 pos = at + up * (relief(at.x, at.y) + .92f * size) + tilt * (.93f * size);
            InstanceState state;
            state.tint_scale = Vec3(r.range(.7f, 1.05f));
            out.instances[oranges[form]].add(orient(pos, tilt, roll, size), state);
        }
        sward();
    }

    void sward() {
        auto live = strands("Orchard sward", mat_id(B::LiveGrass), weeds, false);
        auto dry = strands("Cured sward", mat_id(B::DryGrass), weeds, false);
        float cured = clampf(.55f - .45f * env.moisture, .08f, .8f);
        for (int i = 0; i < int(basin * 1250); ++i) {
            Seed key = seed.child("tuft", i);
            Rng r(key);
            float d = basin * r.range(.55f, 1.62f);
            Vec3 at = radial(r.uniform() * kTwoPi) * d;
            float patch = gradient_noise(offset + at * 1.5f);
            float cover = smoothstep(basin + .02f, basin + .45f, d + .5f * patch) * (1 - smoothstep(1.35f, 1.6f, d / basin));
            if (!r.chance(std::max(cover, .05f + .15f * patch))) continue;
            float z = relief(at.x, at.y);
            float len = r.range(.035f, .10f) * (1 + .6f * patch);
            int blades = r.range_int(8, 16);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("blade", j));
                Vec3 dir = radial(b.uniform() * kTwoPi);
                float h = len * b.range(.6f, 1.25f);
                Vec3 root = at + dir * (.03f * b.uniform()) + up * (z - .012f);
                Vec3 tip = root + dir * (h * b.range(.25f, .95f)) + up * h;
                float w = b.range(.0009f, .0021f);
                float tint = b.range(-.9f, .9f);
                (b.chance(cured) ? dry : live).add_strand({root, lerp(root, tip, .55f) + up * (.16f * h), tip},
                                                         {w, w * .85f, .0001f}, tint);
            }
        }
        out.curves.push_back(std::move(live));
        out.curves.push_back(std::move(dry));

        // Spaghetti tube, stake and spinner feed the basin from the row lateral.
        auto pipe = strands("Microsprinkler", plastic, line, true);
        float a = Rng(seed.child("sprinkler")).uniform() * kTwoPi;
        Vec3 stake = radial(a) * (.62f * basin);
        float z = relief(stake.x, stake.y);
        thread(pipe, {stake + up * (z - .15f), stake + up * (z + .1f), stake + up * (z + .24f)}, {.0035f, .0035f, .003f});
        pipe.add_strand({stake + up * (z + .235f), stake + up * (z + .262f)}, {.0085f, .006f}, .5f);
        std::vector<Vec3> run;
        Vec3 across = radial(a + kHalfPi);
        for (int i = 0; i <= 14; ++i) {
            float t = i / 14.f;
            Vec3 p = radial(a) * (.62f * basin + .55f * basin * t) + across * (.13f * std::sin(5 * t) * t);
            float lift = t < .12f ? .20f * (1 - t / .12f) : 0;
            run.push_back(p + up * (relief(p.x, p.y) + .005f + lift));
        }
        thread(pipe, run, std::vector<float>(run.size(), .0032f), .2f);
        out.curves.push_back(std::move(pipe));
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.slope_deg = 1;
        h.relief_amplitude = .08f;
        h.patch_radius = 22;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = h.ground_material;
        h.accent_radius = 5;
        h.grass_density = 1.8f;
        h.preferred_target_z = .48f * height;
        h.preferred_camera_dist = 2.6f * height;
        for (int i = 0; i < spray_forms; ++i) spray(i);
        for (int i = 0; i < fruit_forms; ++i) orange(i);
        ground();
        frame();
        canopy();
        fruit_set();
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 21.0 * radius * radius * height + .19 * crop;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "citrus_grove_tree";
    out.category = "vegetation.crop";
    Citrus(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("citrus_grove_tree", "vegetation.crop",
                    "Skirted sweet orange orchard tree (Citrus sinensis) in an irrigation basin", generate)
