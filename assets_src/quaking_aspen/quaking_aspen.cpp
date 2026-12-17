#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
constexpr float divergence = 2.39996323f;
constexpr int variants = 8;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool flat = false) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    if (!flat) c.type = CurveSet::CurveType::RoundBSpline;
    return c;
}

// CurveSet pads each endpoint once. Repeat it here too so a uniform cubic
// B-spline passes through the twig and leaf attachment points exactly.
void shoot(CurveSet& c, Vec3 a, Vec3 mid, Vec3 b, float width, float tip, float tint = 0) {
    c.add_strand({a, a, mid, b, b},
                 {width, width, (width + tip) * .5f, tip, tip}, tint);
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d, MaterialId mat) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    m.face_materials.insert(m.face_materials.end(), {mat, mat});
}

// Walk the blade from the sinus to the acuminate tip. Two rounded shoulders
// extend behind the petiole. The halves fold and twist about a stiffer rib.
void blade(Mesh& m, CurveSet& ribs, Seed seed, Vec3 base, Vec3 axis, Vec3 side,
           float len, MaterialId mat, bool fallen = false) {
    Rng r(seed);
    Vec3 normal = cross(axis, side);
    float width = len * r.range(.405f, .525f);
    float cup = fallen ? r.range(.07f, .28f) : r.range(-.12f, .12f);
    float curl = fallen ? .04f : r.range(-.24f, .13f);
    float twist = fallen ? .06f : r.range(-.32f, .32f);
    float phase = r.uniform() * kTwoPi;
    float tint = r.range(-.89f, .82f);
    constexpr int rows = 22;
    uint32_t start = m.positions.size();
    for (int i = 0; i <= rows; ++i) {
        float t = float(i) / rows;
        float span = std::sqrt(std::max(.0002f, 4 * t * (1 - t))) * (1.14f - .39f * t)
                   * (1 - .71f * smoothstep(.71f, 1, t));
        for (int j = -2; j <= 2; ++j) {
            float u = j * .5f, v = std::abs(u);
            float tooth = (i % 2 ? .031f : -.017f) + r.range(-.015f, .015f);
            float y = u * span * width * (1 + v * tooth + .074f * u);
            float x = t - .224f * v * span * (1 - smoothstep(0, .39f, t));
            float fold = cup * v + twist * u * (t - .44f)
                       + .022f * v * v * std::sin(17 * t + phase + u);
            Vec3 p = base + axis * (x * len) + side * y + normal * (len * (curl * t * t + span * fold));
            m.positions.push_back(p);
            SurfaceAttrs a;
            a.color_jitter = clampf(tint + .21f * t + .31f * (1 - v) + r.range(-.16f, .16f), -1, 1);
            a.ao = .85f + .15f * t;
            if (fallen) a.height_above_ground = .005f;
            m.attrs.push_back(a);
            if (i && j > -2) {
                uint32_t k = m.positions.size() - 1;
                quad(m, k - 6, k - 1, k, k - 5, mat);
            }
        }
    }
    auto point = [&](int i, int j) { return m.positions[start + i * 5 + j + 2]; };
    ribs.add_strand({point(0, 0), point(6, 0), point(12, 0), point(18, 0), point(21, 0)},
                    {.00048f, .00034f, .00023f, .00014f, .00005f}, tint);
    if (!fallen) {
        for (int i = 1; i < 16; i += 3)
            for (int j : {-1, 1})
                ribs.add_strand({point(i, 0), point(i + 2, j), point(i + 5, 2 * j)},
                                {.00015f, .00010f, .000025f}, tint);
    }
}

struct Aspen {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId bole = out.register_part("Powdery bark and branch scars", "tree.trunk");
    PartId roots = out.register_part("Buttress roots", "tree.root");
    PartId limbs = out.register_part("Ascending limbs", "tree.branch");
    PartId snags = out.register_part("Self-pruned stubs", "tree.deadwood");
    PartId twigs = out.register_part("Annual shoots", "tree.twig");
    PartId leaves = out.register_part("Trembling leaves", "tree.foliage");
    PartId duff = out.register_part("Leaf fall and windfall", "ground.litter");
    PartId grass = out.register_part("Bunchgrass", "ground.grass");
    PartId stone = out.register_part("Granite", "ground.rock");
    MaterialId chalk, cork, scar, wood, petiole;
    std::array<MaterialId, 5> pigments;
    float height, radius, ratio;
    int stems;

    Aspen(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(13.5f, 16.8f) * (.48f + .8f * env.age)), 3, 32);
        radius = .5f * clampf(params.get_float("dbh", r.range(.26f, .36f) * (.22f + 1.2f * env.age)), .06f, .85f);
        ratio = clampf(params.get_float("crown_ratio", r.range(.49f, .57f) - .11f * env.age), .23f, .84f);
        stems = int(std::round(clampf(params.get_float("stems", 1), 1, 7)));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto bark = [&](const char* name, Vec3 rgb, float nir, float scale, float bump, MicroDetailType detail) {
            auto m = lib.get(mat_id(B::PonderosaBarkFissure));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * Vec3{.32f, .35f, .23f};
            m.bump_scale = scale;
            m.bump_strength = bump;
            m.micro_detail = detail;
            m.roughness = .91f;
            m.coat_roughness = .57f;
            m.density_kg_m3 = 350;
            m.combustibility = .35f;
            return lib.register_material(m);
        };
        chalk = bark("Aspen bloom", {.696f, .72f, .598f}, .56f, 123, .18f, MicroDetailType::LimeMortar);
        cork = bark("Old aspen periderm", {.116f, .082f, .059f}, .21f, 146, .66f, MicroDetailType::BarkFissure);
        scar = bark("Aspen branch wound", {.026f, .018f, .014f}, .09f, 220, .43f, MicroDetailType::BarkFissure);
        wood = bark("Olive grey shoots", {.117f, .101f, .064f}, .26f, 86, .29f, MicroDetailType::WoodGrain);
        float fall = smoothstep(.54f, .76f, env.season);
        petiole = bark("Aspen petiole", lerp({.23f, .25f, .045f}, {.50f, .20f, .032f}, fall),
                       .42f, 0, 0, MicroDetailType::None);
        // Populus tremuloides live spectra from the species index. Chlorophyll
        // loss opens the red absorption band before the blade dries out.
        Spectrum12 green{{.04508f,.04573f,.04788f,.11168f,.14604f,.08664f,.06184f,.04294f,.32523f,.46021f,.46047f,.45423f}};
        Spectrum12 light{{.00067f,.00105f,.0084f,.11399f,.15528f,.08229f,.04627f,.00731f,.34205f,.47451f,.4736f,.46977f}};
        for (int i = 0; i < int(pigments.size()); ++i) {
            auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
            leaf.name = "Aspen lamina " + std::to_string(i);
            float t = env.season + .024f * (i - 2);
            float yellow = smoothstep(.56f, .743f, t);
            float amber = smoothstep(.77f, .937f, t);
            Vec3 gold = lerp({.624f, .426f, .012f}, {.61f, .143f, .009f}, amber);
            auto reflect = Spectrum12::from_rgb_and_nir(gold, .45f);
            auto transmit = Spectrum12::from_rgb_and_nir(gold * .76f, .425f);
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                leaf.reflectance.v[k] = lerpf(green.v[k], reflect.v[k], yellow);
                leaf.transmittance.v[k] = lerpf(light.v[k], transmit.v[k], yellow);
            }
            leaf.weathering_tint = lerp({.038f, .094f, .009f}, {.31f, .118f, .009f}, yellow);
            leaf.roughness = .39f;
            leaf.coat_roughness = .41f;
            pigments[i] = lib.register_material(leaf);
        }
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void spray(int variant) {
        Prototype p;
        p.name = "Aspen short shoots " + std::to_string(variant);
        auto twig = strands("Terminal twigs", wood, twigs);
        auto petioles = strands("Flattened petioles", petiole, leaves);
        auto veins = strands("Pinnate veins", petiole, leaves, true);
        Mesh m;
        m.name = "Orbicular blades";
        m.default_part = leaves;
        m.double_sided = true;
        Seed key = seed.child("spray", variant);
        Rng r(key);
        float phase = r.uniform() * kTwoPi;
        Vec3 joint = up * r.range(.17f, .26f);
        shoot(twig, {}, joint * .5f, joint, .0046f, .0026f);
        int forks = 3 + variant % 3;
        for (int j = 0; j <= forks; ++j) {
            Seed bud = key.child("bud", j);
            Rng b(bud);
            float angle = phase + j * divergence;
            float reach = j ? b.range(.13f, .26f) : b.range(.23f, .34f);
            Vec3 start = j ? joint * (.33f + .62f * j / forks) : joint;
            Vec3 axis = normalize(up + radial(angle) * (j ? b.range(.76f, 2.4f) : .18f));
            Basis frame = Basis::from_normal(axis);
            Vec3 end = start + axis * reach;
            shoot(twig, start, (start + end) * .5f, end, .0024f, .00087f);
            int count = b.range_int(6, 10);
            for (int k = 0; k < count; ++k) {
                Seed leaf = bud.child("leaf", k);
                Rng q(leaf);
                float t = .21f + .78f * (k + q.uniform()) / count;
                Vec3 pos = lerp(start, end, t);
                Vec3 dir = frame.to_world(radial(k * divergence + angle + q.range(-.28f, .28f)));
                Vec3 stalk = normalize(dir + axis * q.range(.11f, 1.35f));
                Vec3 foot = pos + stalk * q.range(.033f, .061f) - up * q.range(.003f, .019f);
                shoot(petioles, pos, (pos + foot) * .5f + up * .008f, foot, .00067f, .00043f);
                Vec3 along = normalize(stalk - up * q.range(.14f, 1.31f));
                Vec3 across = normalize(cross(along, up + q.unit_sphere() * .81f));
                int tone = std::clamp(variant / 2 + q.range_int(-1, 1), 0, 4);
                blade(m, veins, leaf.child("blade"), foot, along, across, q.range(.044f, .074f), pigments[tone]);
            }
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(twig));
        p.curves.push_back(std::move(petioles));
        p.curves.push_back(std::move(veins));
        prototype(std::move(p));
    }

    Vec3 ground(Vec3 p) const {
        p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
        return p;
    }

    struct Stem {
        Aspen& a;
        Seed seed;
        Vec3 foot, lean;
        float height, radius, crown, phase, cork_height, autumn;
        TubeGraph tree;
        int leader;
        Mesh trunk;
        int sides;

        Stem(Aspen& a, int index) : a(a), seed(a.seed.child("ramet", index)) {
            Rng r(seed.child("form"));
            float bearing = Rng(a.seed.child("clone")).uniform() * kTwoPi + index * divergence;
            float distance = index ? std::sqrt(float(index)) * r.range(1.39f, 1.94f) : 0;
            foot = a.ground(radial(bearing) * distance);
            float size = index ? r.range(.69f, 1.06f) : 1;
            height = a.height * size;
            radius = a.radius * size * (index ? r.range(.83f, 1.02f) : 1);
            crown = height * (1 - a.ratio);
            phase = r.uniform() * kTwoPi;
            lean = (radial(phase) * r.range(.02f, .059f) + radial(bearing) * (index ? .047f : 0)
                   + Vec3{.135f * a.env.wind_damage, 0, 0}) * height;
            cork_height = r.range(1.29f, 1.72f) * (.28f + 1.08f * a.env.age) * size;
            autumn = r.range(-.034f, .034f);
            sides = a.stems > 3 ? 112 : 168;
            tree.name = "Populus tremuloides";
            trunk.name = "Aspen bole";
            trunk.default_part = a.bole;
        }

        int node_at(float z) const {
            auto it = std::lower_bound(tree.nodes.begin(), tree.nodes.begin() + leader, z + foot.z,
                                       [](auto& n, float h) { return n.pos.z < h; });
            return int(it - tree.nodes.begin());
        }

        void leader_growth() {
            float top = height - std::min(.49f, .14f * height);
            Vec3 side = radial(phase + 1.57f);
            for (float z = -.34f; ; ) {
                float t = std::max(0.f, z) / top;
                float drift = .21f * std::sin(t * 9) + .083f * std::sin(t * 18 + phase);
                Vec3 pos = foot + up * z + lean * (t * (.63f + .37f * t)) + side * (drift * t);
                float taper = (1 - t) / (1 - 1.37f / top);
                float size = radius * std::pow(taper, .68f) * (1 + .29f * std::exp(-4 * std::max(0.f, z)));
                float flare = .48f * (1 - smoothstep(-.11f, .74f, z));
                leader = tree.add_node({pos, std::max(.005f, size), int(tree.nodes.size()) - 1,
                                        a.chalk, a.bole, 0, a.env.age * (1 - t), flare});
                if (z == top) break;
                float step = z < 2.45f ? .012f : z < 5 ? .055f : .143f;
                z = z + 1.35f * step >= top ? top : z + step;
            }
        }

        // Split only faces crossed by the advancing front of old bark. Share
        // the cut vertices across triangles so light cannot leak at the seam.
        void divide_bark(const std::vector<float>& front) {
            auto& m = trunk;
            std::unordered_map<uint64_t, uint32_t> edges;
            auto cut = [&](uint32_t i, uint32_t j) {
                uint64_t key = uint64_t(std::min(i, j)) << 32 | std::max(i, j);
                auto [it, added] = edges.try_emplace(key, m.positions.size());
                if (added) {
                    float t = front[i] / (front[i] - front[j]);
                    m.positions.push_back(lerp(m.positions[i], m.positions[j], t));
                    auto attr = [&](float SurfaceAttrs::*v) { return lerpf(m.attrs[i].*v, m.attrs[j].*v, t); };
                    m.attrs.push_back({attr(&SurfaceAttrs::curvature), attr(&SurfaceAttrs::ao),
                        m.positions.back().z - foot.z, attr(&SurfaceAttrs::sky_exposure),
                        attr(&SurfaceAttrs::drip_factor), attr(&SurfaceAttrs::moisture),
                        attr(&SurfaceAttrs::color_jitter), attr(&SurfaceAttrs::wear)});
                }
                return it->second;
            };
            auto face = [&](uint32_t i, uint32_t j, uint32_t k, bool old) {
                float ao = (m.attrs[i].ao + m.attrs[j].ao + m.attrs[k].ao) / 3;
                m.indices.insert(m.indices.end(), {i, j, k});
                m.face_materials.push_back(old ? (ao < .41f ? a.scar : a.cork) : a.chalk);
            };
            auto triangle = [&](uint32_t i, uint32_t j, uint32_t k) {
                auto old = [&](uint32_t v) { return front[v] > 0; };
                if (old(i) == old(j) && old(i) == old(k)) {
                    face(i, j, k, old(i));
                    return;
                }
                if (old(i) == old(j)) { std::swap(i, k); std::swap(j, k); }
                else if (old(i) == old(k)) { std::swap(i, j); std::swap(j, k); }
                auto ij = cut(i, j), ik = cut(i, k);
                face(i, ij, ik, old(i));
                face(ij, j, k, old(j));
                face(ij, k, ik, old(j));
            };
            for (int i = 0; i < leader; ++i) {
                for (int j = 0; j < sides; ++j) {
                    int u = i * sides + j, v = i * sides + (j + 1) % sides;
                    triangle(u, v, v + sides);
                    triangle(u, v + sides, u + sides);
                }
            }
        }

        void bark() {
            std::vector<float> front;
            Vec3 offset = Rng(seed.child("rind")).unit_sphere() * 31;
            for (int i = 0; i <= leader; ++i) {
                auto& n = tree.nodes[i];
                float z = n.pos.z - foot.z;
                for (int j = 0; j < sides; ++j) {
                    float angle = kTwoPi * j / sides;
                    Vec3 d = radial(angle);
                    float lobe = .5f + .5f * std::cos(5 * (angle - phase) + .36f * std::sin(3 * angle + z));
                    Vec3 p = n.pos + d * (n.radius * (1 + n.flare * lobe * lobe));
                    Vec3 q = offset + p * Vec3{17, 17, 3.7f};
                    float grain = fbm(q * 2.4f, 3);
                    float stain = fbm(q * .29f, 3);
                    float boundary = cork_height * (1 + .96f * stain + .63f * grain) - z;
                    float burn = a.env.burn_severity > 0
                               ? a.env.burn_severity * height * (.25f + .21f * stain) - z : -height;
                    front.push_back(std::max(boundary, burn));
                    float old = smoothstep(-.14f, .13f, boundary);
                    float ridge = 1;
                    if (old > 0) {
                        Vec2 cell = worley_noise(q + Vec3{.39f * grain});
                        ridge = smoothstep(.025f, .22f, cell.y - cell.x);
                        ridge *= 1 - .71f * smoothstep(.12f, .51f, gradient_noise(q * Vec3{3, 3, 1.4f}));
                    }
                    float relief = std::min(n.radius * .109f, .017f) * old * (ridge - .61f + .43f * grain);
                    p += d * (relief + n.radius * (.023f * stain + .016f * grain));
                    trunk.positions.push_back(p);
                    SurfaceAttrs s;
                    s.height_above_ground = z;
                    s.ao = burn > 0 ? .22f : lerpf(1, ridge, old);
                    s.curvature = -.84f * (1 - s.ao);
                    s.sky_exposure = .46f + .42f * z / height;
                    s.drip_factor = .68f * (1 - s.ao);
                    s.wear = a.env.weathering * (.12f + .68f * (1 - s.ao) + .34f * std::abs(stain));
                    s.moisture = a.env.moisture * (1 - smoothstep(.02f, .71f, z));
                    s.color_jitter = clampf(1.49f * stain + .99f * grain + old * (ridge - .52f + grain), -1, 1);
                    trunk.attrs.push_back(s);
                }
            }
            divide_bark(front);
            // Close the two ends without pulling the wall normals inwards.
            for (int ring : {0, leader}) {
                uint32_t center = trunk.positions.size();
                trunk.positions.push_back(tree.nodes[ring].pos);
                for (int j = 0; j < sides; ++j)
                    trunk.positions.push_back(trunk.positions[ring * sides + j]);
                trunk.attrs.resize(trunk.positions.size());
                for (int j = 0; j < sides; ++j) {
                    uint32_t u = center + 1 + j, v = center + 1 + (j + 1) % sides;
                    if (!ring) std::swap(u, v);
                    trunk.indices.insert(trunk.indices.end(), {center, u, v});
                    trunk.face_materials.push_back(ring ? a.wood : a.cork);
                }
            }
        }

        // Sample the same diagonal as the bole triangles. Narrow lenticels
        // can then wrap over a curved, displaced face without floating.
        Vec3 surface(float angle, float z) const {
            int i = std::max(1, node_at(z));
            float x = (angle / kTwoPi - std::floor(angle / kTwoPi)) * sides;
            int j = int(x) % sides;
            float u = x - int(x);
            float v = saturate((z + foot.z - tree.nodes[i - 1].pos.z) /
                               (tree.nodes[i].pos.z - tree.nodes[i - 1].pos.z));
            int lo = (i - 1) * sides + j, hi = (i - 1) * sides + (j + 1) % sides;
            auto& p = trunk.positions;
            return p[lo] * (1 - std::max(u, v)) + p[hi + sides] * std::min(u, v)
                 + (u > v ? p[hi] : p[lo + sides]) * std::abs(u - v);
        }

        void marks() {
            int count = int(std::min(height * .72f, 12.f) * 187);
            for (int i = 0; i < count; ++i) {
                Rng r(seed.child("pore", i));
                float z = r.range(cork_height * .72f, height * .78f);
                float angle = r.uniform() * kTwoPi;
                float span = .003f + .042f * std::pow(r.uniform(), 3.f);
                float arc = std::min(.48f, span / tree.nodes[node_at(z)].radius);
                float half = r.range(.00065f, .0026f) + .048f * span;
                float slope = r.range(-.085f, .085f);
                MaterialId mat = r.chance(.38f) ? a.scar : a.cork;
                int steps = 3 + int(arc * 32);
                for (int k = 0; k <= steps; ++k) {
                    float u = 2.f * k / steps - 1;
                    float theta = angle + u * arc;
                    float h = z + u * span * slope + half * r.range(-.34f, .34f);
                    float w = half * (1.08f - u * u) * r.range(.59f, 1.34f);
                    for (int side : {-1, 1}) {
                        trunk.positions.push_back(surface(theta, h + w * side) + radial(theta) * .00071f);
                        trunk.attrs.push_back({.height_above_ground = h, .color_jitter = r.range(-.7f, .74f)});
                    }
                    uint32_t n = trunk.positions.size();
                    if (k) quad(trunk, n - 4, n - 2, n - 1, n - 3, mat);
                }
            }
        }

        void wound(Seed key, float z, float angle, float half, float stub) {
            Rng r(key);
            float rad = tree.nodes[node_at(z)].radius;
            float depth = half * r.range(.23f, .43f);
            float bow = r.range(.42f, 1.36f);
            float tilt = r.range(-.14f, .14f);
            float closure = r.range(.58f, 1.51f);
            float arc = std::min(half / rad, 1.28f);
            // The closing seam trails out into two swept wings. Roll the
            // pale lips up above a dark, recessed heart of exposed wood.
            constexpr int steps = 34;
            for (int i = 0; i <= steps; ++i) {
                float u = 2.f * i / steps - 1, v = std::abs(u);
                float theta = angle + u * arc;
                float edge = .018f + (1 - v * v) * (.11f + .89f * std::exp(-8 * v * v));
                float h = z + depth * (bow * std::pow(v, 1.46f) + r.range(-.063f, .063f)) + tilt * u * half;
                float w = depth * edge * r.range(.81f, 1.18f);
                float lip = std::min(.0085f, .36f * depth) * std::sqrt(edge);
                constexpr float profile[] = {-1.66f, -1.14f, -.89f, -.47f, .41f, .76f, 1.08f, 1.61f};
                constexpr float rise[] = {-.12f, .74f, .83f, .33f, .25f, 1, 1.06f, -.12f};
                for (int j = 0; j < 8; ++j) {
                    float y = h + w * profile[j] * (j < 4 ? closure : 1);
                    trunk.positions.push_back(surface(theta, y) + radial(theta) * (lip * rise[j] + .00057f));
                    trunk.attrs.push_back({.ao = j == 3 || j == 4 ? .28f : .85f, .height_above_ground = y,
                                           .color_jitter = r.range(-.86f, .64f)});
                    uint32_t k = trunk.positions.size() - 1;
                    if (i && j) {
                        MaterialId mat = j == 1 || j == 7 ? a.chalk : j == 2 || j == 6 ? a.cork : a.scar;
                        quad(trunk, k - 9, k - 1, k, k - 8, mat);
                    }
                }
            }
            if (stub <= 0) return;
            Vec3 p = surface(angle, z);
            Vec3 dir = normalize(radial(angle) + up * r.range(-.28f, .53f));
            int node = tree.add_node({p, depth * .85f, node_at(z), a.scar, a.snags, 1});
            for (int i = 1; i <= 4; ++i) {
                dir = normalize(dir + r.unit_sphere() * .22f);
                p += dir * (.25f * stub);
                node = tree.add_node({p, depth * (.64f - .11f * i), node, i == 4 ? a.cork : a.scar, a.snags, 1});
            }
        }

        void roots_and_scars() {
            for (int i = 0; i < 5; ++i) {
                Rng r(seed.child("root", i));
                Vec3 dir = radial(phase + kTwoPi * i / 5);
                float reach = radius * r.range(3.2f, 5.6f);
                float thick = radius * r.range(.37f, .57f);
                float turn = r.range(-.23f, .23f);
                int node = node_at(.32f);
                for (int j = 1; j <= 7; ++j) {
                    float t = j / 7.f;
                    Vec3 p = foot + (dir + cross(up, dir) * (turn * t + r.range(-.035f, .035f))) * (reach * t);
                    p = a.ground(p) + up * (.22f * std::exp(-4 * t) - .19f * t * t * t + r.range(-.018f, .018f));
                    node = tree.add_node({p, thick * (1 - .9f * t), node, a.cork, a.roots, 1});
                }
            }
            int count = int(crown * 4.46f);
            for (int i = 0; i < count; ++i) {
                Seed key = seed.child("wound", i);
                Rng r(key);
                float t = (i + r.uniform()) / count;
                float z = lerpf(std::min(.95f * cork_height, .42f * crown), crown, t);
                float angle = phase + i * divergence + r.range(-.37f, .37f);
                float size = std::min(.146f, radius * r.range(.29f, 1.01f));
                float stub = t > .38f && r.chance(.64f) ? .018f + r.range(.07f, .55f) * t * t * t : 0;
                wound(key, z, angle, size, stub);
            }
        }

        void foliage(Seed key, Vec3 pos, Vec3 dir, float vigor, float shift) {
            Rng r(key);
            float t = saturate((pos.z - foot.z - crown) / (height - crown));
            float scorch = smoothstep(.1f, .88f, a.env.burn_severity - .47f * t);
            if (r.chance(scorch * .94f)) return;
            float date = a.env.season + shift;
            float turning = smoothstep(.48f, .65f, date);
            float orange = smoothstep(.74f, .91f, date);
            InstanceState state;
            state.instance_id = uint32_t(key.value);
            state.scorch = scorch;
            state.moisture = a.env.moisture * (1 - t) * .12f;
            state.tint_scale = Vec3{lerpf(.72f, 1.11f, turning), 1.32f - .46f * orange, .51f}
                             * r.range(.85f, 1.16f) * (.92f + .14f * t);
            // Neighboring buds turn together. Keep identical shoots and
            // flutter angles when the season changes between acquisitions.
            int variant = r.chance(.69f) ? std::clamp(int(4 + shift * 53 + r.range(-2, 2)), 0, variants - 1)
                                         : r.range_int(0, variants - 1);
            auto& group = a.out.instances[variant];
            group.add(orient(pos, dir, r.uniform() * kTwoPi, vigor * r.range(.79f, 1.16f)), state);
        }

        void lateral(Seed key, int parent, Vec3 dir, float reach, float vigor, float shift) {
            Rng r(key);
            int node = parent;
            int steps = 2 + int(reach * 2.7f);
            float width = std::min(tree.nodes[node].radius * .71f, .006f + reach * .006f);
            float lift = r.range(.04f, .31f) - .24f * a.env.snow_load;
            Vec3 pos = tree.nodes[node].pos;
            Vec3 side = normalize(cross(dir, up));
            for (int i = 1; i <= steps; ++i) {
                float t = float(i) / steps;
                dir = normalize(dir + r.unit_sphere() * .31f + up * lift);
                pos += dir * (reach / steps);
                node = tree.add_node({pos, lerpf(width, .003f, t), node, a.wood, a.limbs, 2, 1 - t});
                if (i == steps) foliage(key.child("tip"), pos, dir, vigor, shift);
                if (t < .43f && r.chance(.66f)) continue;
                Vec3 fork = dir * r.range(.16f, 1.06f) + side * (i % 2 ? 1.f : -1.f) + up * r.range(-.53f, .97f);
                foliage(key.child("bud", i), pos, fork, vigor * .89f, shift);
            }
        }

        void branch(Seed key, float z, float level, float angle, float reach) {
            Rng r(key);
            int node = node_at(z);
            Vec3 axis = radial(angle), side = cross(up, axis);
            float width = std::min(tree.nodes[node].radius * .57f, .009f + reach * .012f);
            float damage = .037f + a.env.wind_damage * (.49f + .32f * axis.x);
            if (r.chance(damage)) {
                wound(key.child("break"), z, angle, width * 2, reach * r.range(.06f, .58f));
                return;
            }
            float shift = autumn + r.range(-.064f, .064f) + (level - .5f) * .042f;
            float sweep = r.range(-.47f, .47f);
            float rise = r.range(.17f, .85f) + .72f * level - .54f * a.env.snow_load;
            float upturn = r.range(.33f, 1.58f);
            float vigor = r.range(.83f, 1.15f);
            Vec3 pos = tree.nodes[node].pos;
            int steps = std::clamp(3 + int(reach * 2.48f), 4, 13);
            for (int i = 1; i <= steps; ++i) {
                Seed bud = key.child("extension", i);
                Rng b(bud);
                float t = float(i) / steps;
                float slope = rise + upturn * t * t - .24f * std::sin(t * 3.14f);
                Vec3 dir = normalize(axis + side * (sweep * t + b.range(-.24f, .24f))
                                   + up * (slope + b.range(-.21f, .21f)));
                pos += dir * (reach / steps);
                float rad = lerpf(.0041f, width, std::pow(1 - t, .79f));
                node = tree.add_node({pos, rad, node, a.wood, a.limbs, 1, 1 - t});
                if (i == steps) foliage(bud, pos, dir, vigor, shift);
                if (t < .21f || (t < .53f && b.chance(.43f))) continue;
                int forks = b.chance(.34f) ? 2 : 1;
                for (int j = 0; j < forks; ++j) {
                    Seed fork = bud.child("fork", j);
                    Rng f(fork);
                    Vec3 lateral_dir = normalize(dir * f.range(.27f, 1.23f) + side * ((i + j) % 2 ? 1.f : -1.f)
                                               + up * f.range(-.65f, .87f));
                    float len = reach * f.range(.26f, .61f) * (1.32f - 1.03f * t);
                    lateral(fork, node, lateral_dir, len, vigor, shift);
                }
            }
        }

        void canopy() {
            float span = height - crown;
            int count = std::clamp(int(span * 5.5f), 9, 51);
            float width = std::min(height * .226f, radius * 23);
            for (int i = 0; i < count; ++i) {
                Seed key = seed.child("limb", i);
                Rng r(key);
                float t = (i + r.uniform()) / count;
                float angle = phase + i * divergence + r.range(-.41f, .41f);
                float z = crown + (span - std::min(.61f, span * .8f)) * t;
                float oval = std::sqrt(1 - t * t) * (.64f + .36f * smoothstep(0, .34f, t));
                float room = 1 + .15f * std::cos(angle - phase) + .11f * dot(normalize(foot), radial(angle));
                float reach = width * oval * room * r.range(.65f, 1.17f);
                branch(key, z, t, angle, std::min(reach, (height - z - .39f) * 1.16f));
            }
            foliage(seed.child("tip"), tree.nodes[leader].pos, up, 1, autumn);
        }

        void grow() {
            leader_growth();
            bark();
            marks();
            roots_and_scars();
            canopy();
            geom_ops::compute_normals(trunk);
            a.out.meshes.push_back(std::move(trunk));

            // Keep a connected skeleton but tessellate only the branches and
            // roots here. The stem already has its own wrapped bark surface.
            TubeGraph branches;
            std::vector<int> mapped(tree.nodes.size());
            for (int i = leader + 1; i < int(tree.nodes.size()); ++i) {
                auto n = tree.nodes[i];
                if (n.parent <= leader) {
                    auto start = n;
                    start.pos = tree.nodes[n.parent].pos;
                    start.parent = -1;
                    n.parent = branches.add_node(start);
                } else n.parent = mapped[n.parent];
                mapped[i] = branches.add_node(n);
            }
            TubeMeshOptions opts;
            opts.radial_segments_base = 16;
            opts.radial_segments_min = 5;
            opts.subdivisions_per_segment = 1;
            opts.bark_ridge_depth = .072f;
            Mesh m = geom_ops::mesh_tube_graph(branches, opts, seed.child("limbs"));
            m.name = "Aspen branches and lateral roots";
            m.uvs = {};
            m.tangents = {};
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i];
                auto& s = m.attrs[i];
                s.height_above_ground = p.z - foot.z;
                s.moisture = a.env.moisture * (1 - smoothstep(.05f, .48f, s.height_above_ground));
                s.color_jitter = clampf(1.48f * gradient_noise(p * 5), -1, 1);
            }
            a.out.meshes.push_back(std::move(m));
            a.out.skeletons.push_back(std::move(tree));
            a.floor(seed.child("floor"), foot, radius);
        }
    };

    void leaf_fall() {
        for (int i = 0; i < 6; ++i) {
            Prototype p;
            p.name = "Curled leaf litter";
            Mesh m;
            m.name = "Shed aspen blade";
            m.double_sided = true;
            m.default_part = duff;
            auto vein = strands("Dry petioles", mat_id(B::DryGrass), duff, true);
            Seed key = seed.child("litter", i);
            vein.add_strand({{-.039f, .006f, 0}, {0, 0, 0}}, {.00072f, .00044f});
            blade(m, vein, key, {}, {1, 0, 0}, {0, 1, 0}, .062f,
                  mat_id(i < 3 ? B::PonderosaNeedleDry : B::DryGrass), true);
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(vein));
            prototype(std::move(p));
        }
    }

    void floor(Seed key, Vec3 foot, float radius) {
        auto scatter = [&](Rng& r, float distance) {
            return ground(foot + radial(r.uniform() * kTwoPi) * (radius + distance));
        };
        Vec3 normal = normalize(cross(ground({1, 0, 0}), ground({0, 1, 0})));
        float fall = smoothstep(.59f, .82f, env.season);
        for (int i = 0; i < 1050 + 860 * fall; ++i) {
            Rng r(key.child("cast", i));
            Vec3 p = scatter(r, 2.67f * std::pow(r.uniform(), 1.63f));
            InstanceState state;
            state.tint_scale = Vec3{1.24f, .94f, .49f} * r.range(.46f, 1.32f);
            state.weathering = env.weathering * r.uniform();
            int id = r.range_int(0, 2) + (r.chance(.19f + .48f * fall) ? 3 : 0);
            out.instances[variants + id].add(orient(p + up * r.range(.0004f, .007f), normal,
                                                  kTwoPi * r.uniform(), r.range(.63f, 1.23f)), state);
        }
        auto windfall = strands("Windfall", mat_id(B::WeatheredTimber), duff);
        for (int i = 0; i < 61; ++i) {
            Rng r(key.child("stick", i));
            Vec3 p = scatter(r, r.range(.11f, 2.4f));
            Vec3 q = ground(p + radial(r.uniform() * kTwoPi) * r.range(.09f, .52f));
            Vec3 mid = ground((p + q) * .5f + r.unit_sphere() * .036f) + up * .018f;
            shoot(windfall, p, mid, q, r.range(.0021f, .009f), .0013f, r.range(-.9f, .4f));
        }
        out.curves.push_back(std::move(windfall));
        auto green = strands("Mountain bunchgrass", mat_id(B::LiveGrass), grass, true);
        auto straw = strands("Cured blades", mat_id(B::DryGrass), grass, true);
        for (int i = 0; i < 234; ++i) {
            Seed tuft = key.child("tuft", i);
            Rng r(tuft);
            Vec3 p = scatter(r, r.range(.13f, 3.5f));
            float cover = smoothstep(radius + .13f, radius + .93f, length(p - foot));
            float len = r.range(.054f, .315f) * (.48f + .52f * cover) * (1 + .57f * gradient_noise(p * 1.5f));
            float dry = r.uniform() * .63f + .32f * fall - .21f * env.moisture;
            // Panicles stand above the arching blades on older tussocks.
            if (len > .18f && r.chance(.57f)) {
                for (int j = 0; j < 5; ++j) {
                    Rng b(tuft.child("culm", j));
                    Vec3 d = radial(b.uniform() * kTwoPi);
                    Vec3 head = p + (up * b.range(1.1f, 1.8f) + d * b.range(.22f, .89f)) * len;
                    straw.add_strand({p - up * .009f, lerp(p, head, .52f) - d * .016f, head},
                                     {.0011f, .00087f, .00042f});
                    for (int k = 0; k < 11; ++k) {
                        Vec3 q = lerp(p, head, 1 - k * .015f);
                        Vec3 ear = up * b.range(.011f, .034f) + radial(k * divergence) * (.002f + k * .0011f);
                        straw.add_strand({q, q + ear * .62f, q + ear}, {.00047f, .00185f, .00017f});
                    }
                }
            }
            for (int j = 0; j < 49; ++j) {
                Rng b(tuft.child("blade", j));
                Vec3 d = radial(b.uniform() * kTwoPi);
                Vec3 base = ground(p + d * b.range(0, .071f)) - up * .012f;
                Vec3 rise = up * (len * b.range(.46f, 1.14f));
                Vec3 arc = d * (len * b.range(.21f, 1.19f));
                auto& set = b.chance(dry) ? straw : green;
                set.add_strand({base, base + rise * .57f + arc * .21f, base + rise * .91f + arc * .46f,
                                base + rise * b.range(.16f, 1.16f) + arc},
                               {.0016f, .00184f, .00132f, .00012f}, b.range(-.93f, .91f));
            }
        }
        // Low broad-leaved rosettes gather in patches between the tufts.
        auto forbs = strands("Meadow forbs", mat_id(B::LiveGrass), grass, true);
        for (int i = 0; i < 102; ++i) {
            Seed patch = key.child("forbs", i);
            Rng r(patch);
            Vec3 center = scatter(r, r.range(.18f, 3.28f));
            for (int j = 0; j < 6; ++j) {
                Rng b(patch.child("rosette", j));
                Vec3 p = ground(center + b.unit_sphere() * .19f) - up * .009f;
                float len = b.range(.051f, .16f);
                for (int k = 0; k < 9; ++k) {
                    Vec3 d = radial(k * divergence + b.range(-.31f, .31f));
                    Vec3 tip = p + (d * b.range(.41f, 1.09f) + up * b.range(.17f, .79f)) * len;
                    float w = len * b.range(.038f, .102f);
                    forbs.add_strand({p, lerp(p, tip, .36f) + up * (.24f * len),
                                      lerp(p, tip, .72f) + up * (.21f * len), tip},
                                     {.0011f, w * .41f, w, .00022f}, b.range(-.87f, .84f));
                }
            }
        }
        out.curves.push_back(std::move(forbs));
        out.curves.push_back(std::move(green));
        out.curves.push_back(std::move(straw));
        for (int i = 0; i < 17; ++i) {
            Seed rock = key.child("stone", i);
            Rng r(rock);
            float s = .036f + .208f * std::pow(r.uniform(), 2.f);
            RockOptions opts;
            opts.part = stone;
            opts.subdivisions = 2;
            opts.fracture_strength = .43f;
            Vec3 pos = scatter(r, r.range(s, 2.37f)) - up * (.09f * s);
            Mesh m = geom_ops::make_displaced_rock(rock, {s, s * r.range(.5f, .94f), s * r.range(.31f, .8f)}, opts);
            for (size_t j = 0; j < m.positions.size(); ++j) {
                m.attrs[j].height_above_ground = m.positions[j].z;
                m.attrs[j].color_jitter = r.range(-.66f, .51f);
                m.positions[j] += pos;
            }
            out.meshes.push_back(std::move(m));
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .51f;
        h.preferred_camera_dist = height * 1.52f;
        h.slope_deg = 3;
        // Leaf litter and terrain have independent seeds but share the slope.
        h.relief_amplitude = 0;
        h.accent_radius = stems == 1 ? 2.4f : 4.1f;
        h.grass_density = 3.7f;
        for (int i = 0; i < variants; ++i) spray(i);
        leaf_fall();
        for (int i = 0; i < stems; ++i) Stem(*this, i).grow();
        for (auto& m : out.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.tangents.shrink_to_fit();
        }
        for (auto& c : out.curves) {
            c.indices.shrink_to_fit();
            c.vertices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "quaking_aspen";
    out.category = "vegetation.tree";
    Aspen(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("quaking_aspen", "vegetation.tree", "Rocky Mountain quaking aspen (Populus tremuloides)", generate)
