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

constexpr int plant_forms = 12;
constexpr int clod_forms = 5;

struct Corn {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId stalks = out.register_part("Stalks and sheaths", "crop.corn.stalk");
    PartId leaves = out.register_part("Arching leaves", "crop.corn.foliage");
    PartId ears = out.register_part("Husked ears", "crop.corn.ear");
    PartId silks = out.register_part("Silk", "crop.corn.silk");
    PartId tassels = out.register_part("Tassels", "crop.corn.tassel");
    PartId roots = out.register_part("Brace roots", "crop.corn.root");
    PartId soil = out.register_part("Furrowed loam", "ground.soil");
    PartId residue = out.register_part("Crop residue", "ground.litter");
    MaterialId stalk, sheath, midrib, husk, silk, tassel, root, loam, straw;
    std::array<MaterialId, 3> green;
    std::array<uint32_t, clod_forms> clods;
    Vec3 offset;
    Vec4 loam_tone{.052f, .036f, .024f, .098f}, verge;
    Vec2 half;
    float height, pitch, gap;
    int rows;
    float growth, cured;
    bool stubble;

    Corn(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed), offset(Rng(seed.child("ground")).unit_sphere() * 23) {
        half = {.5f * clampf(params.get_float("width", 4), 2, 16), .5f * clampf(params.get_float("length", 4), 2, 16)};
        pitch = clampf(params.get_float("row_spacing", .74f), .45f, 1.1f);
        gap = clampf(params.get_float("plant_spacing", .175f), .12f, .4f);
        height = clampf(params.get_float("height", 2.38f), 1, 3.4f);
        rows = std::max(1, int(2 * half.x / pitch + .6f));
        // Emergence in spring, tasselled by midsummer, combined after dry-down.
        growth = smoothstep(.24f, .47f, env.season);
        cured = smoothstep(.62f, .76f, env.season);
        stubble = env.season < .25f || env.season > .86f;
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
        // Zea mays canopy leaf at R4: C4 blades hold a deep red trough and a
        // plateau near 50%. Curing collapses the chlorophyll bands to straw.
        Spectrum12 live{{.022f, .023f, .025f, .058f, .088f, .046f, .033f, .025f, .252f, .468f, .489f, .462f}};
        Spectrum12 pass{{.002f, .002f, .005f, .060f, .100f, .043f, .021f, .005f, .270f, .415f, .425f, .405f}};
        auto dead = Spectrum12::from_rgb_and_nir({.31f, .212f, .098f}, .46f);
        auto glow = Spectrum12::from_rgb_and_nir({.21f, .145f, .06f}, .33f);
        auto foliage = [&](const char* name, float tone, float dry) {
            auto m = lib.get(mat_id(B::LiveGrass));
            m.name = name;
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                float v = k < 8 ? tone : 1;
                m.reflectance.v[k] = lerpf(live.v[k] * v, dead.v[k], dry);
                m.transmittance.v[k] = lerpf(pass.v[k] * v, glow.v[k], dry);
            }
            m.weathering_tint = lerp({.045f, .062f, .017f}, {.24f, .17f, .085f}, dry);
            m.roughness = .58f;
            m.ior = 1.37f;
            m.coat_weight = .07f;
            m.coat_roughness = .42f;
            m.bump_scale = 190;
            m.bump_strength = .07f;
            m.combustibility = lerpf(.3f, .96f, dry);
            return lib.register_material(m);
        };
        green[0] = foliage("Maize blade, lower", .92f, clampf(cured * 1.25f, 0, 1));
        green[1] = foliage("Maize blade, middle", 1.0f, cured);
        green[2] = foliage("Maize blade, upper", 1.12f, cured * .92f);
        straw = foliage("Senesced maize blade", 1, 1);
        midrib = foliage("Maize midrib", 2.5f, clampf(.10f + cured, 0, 1));
        husk = foliage("Ear husk", 1.75f, clampf(.14f + 1.1f * cured, 0, 1));
        sheath = foliage("Leaf sheath", 1.35f, clampf(.05f + cured, 0, 1));

        auto m = derive(B::WeatheredTimber, "Maize stalk rind", lerp({.115f, .15f, .042f}, {.36f, .25f, .11f}, cured), .42f);
        m.bump_scale = 90;
        m.bump_strength = .06f;
        m.roughness = .5f;
        m.density_kg_m3 = 750;
        m.weathering_tint = {.13f, .11f, .05f};
        stalk = lib.register_material(m);
        m = derive(B::WeatheredTimber, "Brace root", {.16f, .115f, .062f}, .30f);
        m.micro_detail = MicroDetailType::None;
        root = lib.register_material(m);
        m = derive(B::DryGrass, "Drying silk", lerp({.27f, .115f, .038f}, {.075f, .035f, .017f}, cured), .30f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.14f, .055f, .016f}, .2f);
        silk = lib.register_material(m);
        m = derive(B::DryGrass, "Shedding tassel", lerp({.36f, .285f, .105f}, {.38f, .26f, .12f}, cured), .47f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.15f, .115f, .035f}, .3f);
        tassel = lib.register_material(m);

        m = derive(B::DampSoil, "Dark prairie loam", loam_tone.xyz(), loam_tone.w);
        m.roughness = .93f;
        m.bump_scale = 82;
        m.bump_strength = .5f;
        loam = lib.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return uint32_t(out.instances.size() - 1);
    }

    struct Arc {
        float rise = 1.2f;  // Elevation where the blade leaves the collar
        float fall = -1.1f; // Elevation at the tip
        float bend = 1.4f;
        float twist = 0;
        float sweep = 0;
        float wave = .012f;
        float dead = 0; // Senesced length measured back from the tip
        bool ribbed = true;
    };

    // Strap blade that arches under its own weight. Its keel stiffens the base,
    // while the longer margins buckle into waves.
    void ribbon(Mesh& m, Seed key, Vec3 base, float azimuth, float len, float width, const Arc& arc,
                MaterialId mat, PartId part, int steps = 30) {
        Rng r(key);
        constexpr std::array<float, 8> cross_at{-1, -.62f, -.27f, -.055f, .055f, .27f, .62f, 1};
        constexpr int columns = int(cross_at.size());
        float phase = r.uniform() * kTwoPi, phase2 = r.uniform() * kTwoPi;
        float tone = r.range(-.35f, .35f);
        float torn = r.range(.35f, .85f);
        std::array<float, 8> stripe;
        for (auto& s : stripe) s = r.range(-.2f, .2f);
        Vec3 pos = base;
        uint32_t start = uint32_t(m.positions.size());
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float slope = lerpf(arc.rise, arc.fall, std::pow(t, arc.bend));
            float bearing = azimuth + arc.sweep * t * t;
            Vec3 dir = radial(bearing) * std::cos(slope) + up * std::sin(slope);
            if (i) pos += dir * (len / steps);
            Vec3 side = cross(up, radial(bearing));
            Vec3 face = cross(dir, side);
            float roll = arc.twist * t * t + .10f * std::sin(5 * t + phase);
            Vec3 s = side * std::cos(roll) + face * std::sin(roll);
            Vec3 n = cross(dir, s);
            float w = .5f * width * (.52f + .48f * smoothstep(0, .24f, t)) * std::pow(1 - std::pow(t, 2.6f), .8f) + .0006f;
            float keel = lerpf(.62f, .13f, smoothstep(0, .5f, t));
            for (int j = 0; j < columns; ++j) {
                float u = cross_at[j], a = std::abs(u);
                float buckle = arc.wave * a * a * smoothstep(.03f, .25f, t) * std::sin(t * len * 52 + (u > 0 ? phase : phase2));
                float notch = j == 0 || j == columns - 1 ? r.range(-.05f, .03f) : 0;
                Vec3 p = pos + s * (u * w * (1 + notch)) + n * (keel * a * w + buckle);
                float edge = .16f * a * a;
                vertex(m, p, {.5f + .5f * u, t}, tone + stripe[j] + edge + r.range(-.08f, .08f), .75f + .25f * smoothstep(0, .12f, t));
                if (i && j) {
                    uint32_t k = start + i * columns + j;
                    bool rib = arc.ribbed && j == 4 && t < .86f;
                    bool scorched = t > 1 - arc.dead * (1 - torn * .4f * (1 - a) + .1f * std::sin(9 * u + phase));
                    quad(m, k - columns - 1, k - 1, k, k - columns, scorched ? straw : rib ? midrib : mat);
                    m.face_parts.insert(m.face_parts.end(), {part, part});
                }
            }
        }
    }

    void ring_surface(Mesh& m, const std::vector<std::pair<Vec3, float>>& path, int sides, MaterialId mat, PartId part,
                      const std::vector<float>& tint) {
        uint32_t start = uint32_t(m.positions.size());
        for (size_t i = 0; i < path.size(); ++i)
            for (int j = 0; j <= sides; ++j) {
                Vec3 d = radial(kTwoPi * j / sides);
                Vec3 axis = i + 1 < path.size() ? path[i + 1].first - path[i].first : path[i].first - path[i - 1].first;
                Basis f = Basis::from_normal(normalize(axis));
                vertex(m, path[i].first + f.to_world(d) * path[i].second, {float(j) / sides, float(i) / path.size()},
                       tint[i] + .22f * std::sin(9.f * j));
                if (i && j) {
                    uint32_t k = start + uint32_t(i) * (sides + 1) + j;
                    quad(m, k - sides - 2, k - sides - 1, k, k - 1, mat);
                    m.face_parts.insert(m.face_parts.end(), {part, part});
                }
            }
    }

    void ear(Mesh& m, CurveSet& hairs, Seed key, Vec3 node, float azimuth) {
        Rng r(key);
        float lean = r.range(.30f, .52f);
        lean += .9f * cured * r.uniform();
        Vec3 axis = normalize(up * std::cos(lean) + radial(azimuth) * std::sin(lean));
        Basis f = Basis::from_normal(axis);
        float len = r.range(.215f, .265f) * (.4f + .6f * growth), girth = r.range(.0255f, .031f) * (.45f + .55f * growth);
        Vec3 base = node + radial(azimuth) * .012f;
        float phase = r.uniform() * kTwoPi;
        constexpr int around = 40, along = 26;
        for (int i = 0; i <= along; ++i)
            for (int j = 0; j <= around; ++j) {
                float t = float(i) / along, a = kTwoPi * (j % around) / around;
                float body = girth * std::pow(std::sin(kPi * std::pow(.04f + .95f * t, .78f)), .62f);
                // Three overlapping husks wind around the ear. The outer edge
                // steps down onto the leaf beneath it.
                float wind = (a + phase + 1.3f * t) / kTwoPi * 3;
                float step = wind - std::floor(wind);
                float vein = .018f * std::sin(26 * a + 3 * std::sin(4 * t));
                float rad = body * (.93f + .12f * step + vein) + .0008f;
                Vec3 p = base + axis * (len * t) + f.to_world(radial(a)) * rad;
                float lap = smoothstep(.93f, 1, step) + 1 - smoothstep(0, .06f, step);
                uint32_t k = vertex(m, p, {float(j) / around, t}, -.45f + .8f * t - .5f * lap + 9 * vein, 1 - .45f * lap);
                if (i && j) {
                    quad(m, k - around - 2, k - around - 1, k, k - 1, husk);
                    m.face_parts.insert(m.face_parts.end(), {ears, ears});
                }
            }
        Vec3 tip = base + axis * (len * .985f);
        for (int i = 0; i < 6; ++i) {
            float a = phase + i * divergence;
            Rng q(key.child("flag", i));
            Arc arc;
            float open = q.range(.12f, .5f) + .6f * cured;
            arc.rise = kHalfPi - lean * .6f - open;
            arc.fall = arc.rise - q.range(.3f, 1.4f);
            arc.wave = .002f;
            arc.ribbed = false;
            float flag_len = q.range(.05f, .13f);
            ribbon(m, key.child("flag", i), tip - axis * .035f + f.to_world(radial(a)) * (.008f), a, flag_len,
                   .021f, arc, husk, ears, 8);
        }
        int count = growth > .7f ? 95 : 0;
        for (int i = 0; i < count; ++i) {
            Rng q(key.child("silk", i));
            Vec3 d = f.to_world(radial(q.uniform() * kTwoPi));
            float reach = q.range(.035f, .10f);
            Vec3 a = tip - axis * .012f + d * .004f;
            Vec3 b = tip + axis * (reach * .42f) + d * (reach * q.range(.12f, .45f));
            float drift = q.range(.2f, .5f), fall = q.range(.1f, .6f), hang = q.range(.15f, .6f);
            Vec3 c = b + d * (reach * drift) + radial(azimuth) * (.25f * reach) - up * (reach * fall);
            Vec3 e = c + q.unit_sphere() * .011f - up * (reach * hang);
            hairs.add_strand({a, b, c, e}, {.0006f, .00055f, .0005f, .0003f}, q.range(-.9f, .9f));
        }
    }

    void plume(CurveSet& set, Seed key, Vec3 base) {
        Rng r(key);
        auto spike = [&](Seed s, Vec3 from, Vec3 dir, float len, float droop, bool central) {
            Rng q(s);
            std::vector<Vec3> pts;
            std::vector<float> w;
            constexpr int steps = 7;
            Vec3 p = from, d = dir;
            for (int i = 0; i <= steps; ++i) {
                pts.push_back(p);
                w.push_back(lerpf(central ? .0021f : .0013f, .0006f, float(i) / steps));
                d = normalize(d - up * (droop / steps) + q.unit_sphere() * .035f);
                p += d * (len / steps);
            }
            thread(set, pts, w, -.2f);
            // Paired spikelets clasp the rachis, their anthers dangling below.
            int pairs = int(len / (central ? .0037f : .0046f));
            for (int i = 0; i < pairs; ++i) {
                float t = .10f + .9f * (i + q.uniform()) / pairs;
                float at = t * steps;
                int k = std::min(steps - 1, int(at));
                Vec3 c = lerp(pts[k], pts[k + 1], at - k);
                Vec3 along = normalize(pts[k + 1] - pts[k]);
                Vec3 out_dir = Basis::from_normal(along).to_world(radial(i * divergence));
                float forward = q.range(.7f, 1.0f), spread = q.range(.35f, .85f);
                Vec3 e = c + (along * forward + out_dir * spread) * .0095f;
                float tint = q.range(-.8f, .8f);
                set.add_strand({c, lerp(c, e, .5f) + out_dir * .0008f, e}, {.0006f, .0017f, .0003f}, tint);
                if (cured < .5f && q.chance(.36f)) {
                    float dangle = q.range(.004f, .009f);
                    Vec3 h = e - up * dangle + q.unit_sphere() * .0015f;
                    set.add_strand({e, h}, {.0003f, .0008f}, .9f);
                }
            }
        };
        float lean = r.uniform() * kTwoPi;
        Vec3 axis = normalize(up + radial(lean) * r.range(.02f, .16f));
        spike(key.child("central"), base, axis, r.range(.27f, .36f), .14f, true);
        int count = r.range_int(9, 15);
        for (int i = 0; i < count; ++i) {
            Seed b = key.child("branch", i);
            Rng q(b);
            float t = float(i) / count;
            Vec3 from = base + axis * (.005f + .095f * t);
            float open = q.range(.42f, 1.05f) * (1.1f - .4f * t);
            Vec3 dir = normalize(axis * std::cos(open) + radial(lean + i * divergence) * std::sin(open));
            float len = q.range(.15f, .24f) * (1.1f - .3f * t), droop = q.range(.35f, 1.25f);
            spike(b, from, dir, len, droop, false);
        }
    }

    uint32_t plant(int form) {
        Seed key = seed.child("plant", form);
        Rng r(key);
        Prototype p;
        p.name = "Zea mays plant";
        Mesh m;
        m.name = "Stalk, blades and ear";
        m.double_sided = true;
        float size = .32f + .68f * growth;
        // Overall height includes the tassel, so reserve its spike here.
        float tall = (height - .34f) * size * r.range(.95f, 1.045f);
        int nodes = 15;
        std::vector<float> node_z{.0f};
        for (int i = 1; i <= nodes; ++i) {
            float t = float(i) / nodes;
            node_z.push_back(node_z.back() + .16f + .84f * smoothstep(0, .42f, t) - .22f * smoothstep(.75f, 1, t));
        }
        for (auto& z : node_z) z *= tall / node_z.back();
        float bow = r.range(-.05f, .05f), bow_dir = r.uniform() * kTwoPi;
        auto centre = [&](float z) {
            float t = std::max(0.f, z) / tall;
            return radial(bow_dir) * (bow * t * t) + up * z;
        };
        auto thickness = [&](float z) { return lerpf(.0135f, .0046f, std::pow(saturate(z / tall), 1.25f)) * (.55f + .45f * size); };
        float plane = r.uniform() * .5f;
        float cut = stubble ? r.range(.16f, .27f) : tall + .03f;

        std::vector<std::pair<Vec3, float>> path;
        std::vector<float> tint;
        path.push_back({centre(-.07f), thickness(0)});
        tint.push_back(-.7f);
        for (int i = 0; i <= nodes; ++i) {
            for (float dz : {-.006f, 0.f, .006f}) {
                float z = node_z[i] + dz;
                if (z > cut) continue;
                path.push_back({centre(z), thickness(z) * (dz == 0 ? 1.17f : 1.f)});
                tint.push_back(dz == 0 ? -.75f : .05f);
            }
        }
        path.push_back({centre(cut), thickness(cut) * .95f});
        tint.push_back(.2f);
        ring_surface(m, path, 12, stalk, stalks, tint);

        auto hairs = strands("Silk", silk, silks, false);
        auto plume_set = strands("Tassel", tassel, tassels, false);
        auto props = strands("Brace roots", root, roots, true);
        for (int whorl = 0; whorl < 2; ++whorl) {
            int count = whorl ? 9 : 11;
            for (int i = 0; i < count; ++i) {
                Rng q(key.child("prop", whorl * 32 + i));
                float a = kTwoPi * (i + .6f * q.uniform()) / count;
                float z = node_z[1 + whorl] - .004f;
                float reach = (whorl ? .115f : .068f) * q.range(.8f, 1.2f) * (.5f + .5f * size);
                Vec3 top = centre(z) + radial(a) * (thickness(z) * .8f);
                Vec3 knee = top + radial(a) * (reach * .55f) - up * (z * .32f);
                Vec3 toe = radial(a) * (reach + .013f) + up * -.05f;
                float w = q.range(.0021f, .0034f);
                thread(props, {top, knee, toe}, {w, w * .95f, w * .8f}, q.range(-.8f, .5f));
            }
        }
        if (!stubble) {
            int ear_node = 7;
            for (int i = 2; i < nodes; ++i) {
                Seed leaf = key.child("leaf", i);
                Rng q(leaf);
                float t = float(i) / nodes;
                float azimuth = plane + (i % 2) * kPi + q.range(-.28f, .28f);
                float z0 = node_z[i];
                float collar = std::min(z0 + .82f * (node_z[std::min(nodes, i + 1)] - z0), tall);
                // The sheath wraps the internode above its node.
                std::vector<std::pair<Vec3, float>> wrap;
                for (int k = 0; k <= 4; ++k) {
                    float z = lerpf(z0, collar, k / 4.f);
                    wrap.push_back({centre(z), thickness(z) * 1.13f + .0007f + .0016f * (k == 4)});
                }
                float old = smoothstep(.40f, .16f, t) + .9f * cured * q.uniform();
                bool withered = q.chance(saturate(old * .62f)) && env.season > .4f;
                ring_surface(m, wrap, 12, withered ? straw : sheath, stalks, {-.2f, 0, .1f, .15f, .4f});
                // Lower blades wither first. The longest sit around the ear.
                float bell = std::exp(-5.2f * (t - .50f) * (t - .50f));
                float len = (.36f + .58f * bell) * q.range(.9f, 1.1f) * size;
                float width = (.045f + .055f * bell) * q.range(.9f, 1.1f) * (.6f + .4f * size);
                Arc arc;
                arc.rise = lerpf(.92f, 1.28f, t) + q.range(-.13f, .13f) - .25f * env.snow_load;
                arc.fall = lerpf(-1.36f, -.62f, t * t) + q.range(-.3f, .3f) - .45f * cured;
                arc.bend = q.range(.95f, 1.6f);
                arc.twist = q.range(-.95f, .95f);
                arc.sweep = q.range(-.4f, .4f);
                arc.wave = q.range(.005f, .013f);
                arc.dead = q.chance(.4f) ? q.range(.02f, .12f) : 0;
                MaterialId mat = green[t < .4f ? 0 : t < .72f ? 1 : 2];
                if (withered) {
                    arc.rise -= .7f;
                    arc.fall = -1.5f;
                    arc.bend = .42f;
                    arc.twist *= 2.4f;
                    width *= .55f;
                    arc.wave *= 1.4f;
                    mat = straw;
                }
                if (q.chance(.55f * env.wind_damage)) len *= q.range(.25f, .7f);
                Vec3 base = centre(collar) + radial(azimuth) * (thickness(collar) * .8f);
                ribbon(m, leaf.child("blade"), base, azimuth, len, width, arc, mat, leaves);
                if (i == ear_node || (i == ear_node - 1 && form % 4 == 0))
                    if (growth > .45f) ear(m, hairs, leaf.child("ear"), centre(z0 + .02f), azimuth);
            }
            if (growth > .55f) plume(plume_set, key.child("tassel"), centre(tall));
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(props));
        if (!hairs.empty()) p.curves.push_back(std::move(hairs));
        if (!plume_set.empty()) p.curves.push_back(std::move(plume_set));
        return prototype(std::move(p));
    }

    float row_x(int row) const { return (row - .5f * (rows - 1)) * pitch; }

    float relief(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        // Cultivation throws soil from the wheel middles onto the rows.
        float phase = x / pitch - .5f * ((rows - 1) % 2);
        float ridge = .5f + .5f * std::cos(kTwoPi * phase + .5f * gradient_noise(p * 1.1f));
        return .022f + .092f * std::pow(ridge, 1.35f) + .012f * fbm(p * 1.4f, 3)
             + .058f * aggregates(p, 9.5f) + .024f * aggregates(p, 24)
             + .009f * gradient_noise(Vec3{p.x + .7f * p.y, p.y - .7f * p.x, p.z + .4f * p.y} * 21);
    }

    Vec4 soil_tone(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float tone = 1 + .5f * fbm(p * 1.9f, 4) + .22f * gradient_noise(p * 8);
        // Crests dry out paler than the furrows between them.
        tone *= 1 + 2.6f * (relief(x, y) - .085f);
        return loam_tone * std::max(.35f, tone);
    }

    void ground() {
        Vec2 extent{half.x + .12f, half.y + .12f};
        constexpr float margin = .85f;
        CutoutVolume pad;
        pad.half_extents = {extent.x + .5f * margin, extent.y + .5f * margin, 1};
        pad.blend_width = 1.6f;
        out.cutouts.push_back(pad);
        const auto& field = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        verge = Vec4(field.to_linear_srgb(), field.nir_850nm());
        out.meshes.push_back(tilth(extent, margin, .021f, offset, loam, soil, verge,
                                   [&](float x, float y) { return relief(x, y); },
                                   [&](float x, float y) { return soil_tone(x, y); }));
        for (int i = 0; i < clod_forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 14;
            o.fracture_strength = .46f;
            o.ridge_strength = .22f;
            o.micro_roughness = .16f;
            o.material = loam;
            o.part = soil;
            Prototype p;
            p.name = "Loam clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", i), {1, .8f, .66f}, o));
            clods[i] = prototype(std::move(p));
        }
        int count = int(4 * extent.x * extent.y * 900);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("crumb", i));
            float x = r.range(-extent.x - .3f, extent.x + .3f);
            float y = r.range(-extent.y - .3f, extent.y + .3f);
            float d = outside(extent, x, y);
            if (r.chance(d * 2.4f)) continue;
            float size = .004f + .024f * std::pow(r.uniform(), 5.f);
            int form = r.range_int(0, clod_forms - 1);
            float roll = r.uniform() * kTwoPi;
            InstanceState state;
            state.tint_scale = Vec3(soil_tone(x, y).x / loam_tone.x * r.range(.72f, 1.12f));
            Vec3 pos{x, y, relief(x, y) * std::max(0.f, 1 - 1.9f * d) + size * .1f};
            Vec3 tilt = normalize(up + r.unit_sphere() * .35f);
            out.instances[clods[form]].add(orient(pos, tilt, roll, size), state);
        }
        trash(extent);
    }

    void trash(Vec2 extent) {
        // Last year's chopped stalks and shed leaf scraps on the surface.
        Mesh m;
        m.name = "Residue";
        m.double_sided = true;
        m.default_part = residue;
        int count = int(4 * extent.x * extent.y * (stubble ? 26 : 9));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("scrap", i);
            Rng r(key);
            float x = r.range(-extent.x, extent.x), y = 0;
            y = r.range(-extent.y, extent.y);
            Arc arc;
            arc.rise = r.range(.1f, .5f);
            arc.fall = -arc.rise;
            arc.bend = 1;
            arc.twist = r.range(-1.2f, 1.2f);
            arc.wave = .004f;
            arc.ribbed = false;
            float azimuth = r.uniform() * kTwoPi;
            float len = r.range(.06f, .28f), width = r.range(.012f, .04f);
            ribbon(m, key.child("strip"), {x, y, relief(x, y) + .004f}, azimuth, len, width, arc, straw, residue, 9);
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
        auto stems = strands("Stalk fragments", straw, residue, true);
        for (int i = 0; i < count / 3; ++i) {
            Rng r(seed.child("stem", i));
            float x = r.range(-extent.x, extent.x);
            float y = r.range(-extent.y, extent.y);
            float bearing = r.uniform() * kTwoPi, reach = r.range(.03f, .13f);
            Vec3 d = radial(bearing) * reach;
            Vec3 a{x - d.x, y - d.y, relief(x - d.x, y - d.y) + .007f}, b{x + d.x, y + d.y, relief(x + d.x, y + d.y) + .007f};
            float w = r.range(.005f, .0095f);
            thread(stems, {a, lerp(a, b, .5f), b}, {w, w, w * .9f}, r.range(-.9f, .3f));
        }
        out.curves.push_back(std::move(stems));
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.slope_deg = 1;
        h.relief_amplitude = .1f;
        h.patch_radius = 20;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = h.ground_material;
        h.accent_radius = 5;
        h.grass_density = 2;
        h.preferred_target_z = 1.15f;
        h.preferred_camera_dist = 9;
        ground();
        std::array<uint32_t, plant_forms> forms;
        for (int i = 0; i < plant_forms; ++i) forms[i] = plant(i);
        int per_row = int(2 * half.y / gap);
        int planted = 0;
        for (int row = 0; row < rows; ++row)
            for (int i = 0; i < per_row; ++i) {
                Rng r(seed.child("hill", row * 1009 + i));
                if (r.chance(.025f)) continue; // Planter skip
                float x = row_x(row) + .013f * r.normal();
                float y = -half.y + (i + .5f) * gap + .017f * r.normal();
                Vec3 at{x, y, relief(x, y) - .012f};
                // Gusts tilt neighbours together, so the lean field is smooth.
                float gust = gradient_noise(offset + at * .6f);
                Vec3 lean = Vec3{.8f, .45f, 0} * (.055f * gust + .02f + .5f * env.wind_damage * (.6f + gust))
                          + r.unit_sphere() * .035f;
                float size = r.range(.955f, 1.035f);
                if (r.chance(.05f)) size *= .84f;
                float roll = r.range(-1.15f, 1.15f);
                if (r.chance(.5f)) roll += kPi;
                int form = r.range_int(0, plant_forms - 1);
                InstanceState state;
                state.instance_id = uint32_t(row * 1009 + i + 1);
                float tone = r.range(.88f, 1.13f);
                state.tint_scale = Vec3{tone * r.range(.94f, 1.08f), tone, tone * .8f};
                state.scorch = saturate(env.burn_severity * r.range(.7f, 1.4f));
                Vec3 axis = normalize(up + lean);
                out.instances[forms[form]].add(orient(at, axis, roll, size), state);
                ++planted;
            }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = planted * lerpf(.95f, .38f, cured) * (.2f + .8f * growth);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cornfield_stalk_patch";
    out.category = "vegetation.crop";
    Corn(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cornfield_stalk_patch", "vegetation.crop",
                    "Six-row stand of mature field corn (Zea mays) on furrowed loam", generate)
