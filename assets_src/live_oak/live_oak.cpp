#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int sprays = 8;

Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

Mat4 orient(Vec3 p, Vec3 axis, float roll, float scale) {
    Basis basis = Basis::from_normal(axis);
    Vec3 x = basis.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(basis.normal, x) * scale, basis.normal * scale, p);
}

CurveSet strands(const char* name, MaterialId mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    c.type = CurveSet::CurveType::RoundBSpline;
    return c;
}

// A uniform cubic B-spline starts one sixth of the way to its second
// control point with the SDK's endpoint padding. Extend both ends so that
// even hairline petioles meet the stem and the base of the blade.
void shoot(CurveSet& c, Vec3 a, Vec3 b, float r0, float r1, float tint = 0) {
    Vec3 d = (b - a) * .1f;
    c.add_strand({a - d, a + d * 4, b - d * 4, b + d}, {r0, r0 * .8f, r1 * 1.2f, r1}, tint);
}

Mesh surface(const char* name, MaterialId mat, PartId part) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    return m;
}

struct Palette {
    MaterialId bark, cleft, lichen, charred, upper, lower, dry, twig, vein, shell, cap;

    explicit Palette(MaterialLibrary& lib) {
        // Quercus agrifolia, 400–950 nm, from the plant index. Keeping the
        // bands here also permits loading the standalone plugin outside a project.
        auto m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Oak periderm";
        m.reflectance = Spectrum12({.05984f, .06856f, .07682f, .08494f, .09341f, .10169f, .10913f, .11687f,
                                    .12601f, .14028f, .15795f, .185f});
        m.density_kg_m3 = 590;
        m.roughness = .88f;
        m.coat_roughness = .62f;
        m.bump_scale = 95;
        m.bump_strength = .84f;
        m.weathering_tint = {.037f, .034f, .023f};
        bark = lib.register_material(m);
        auto pigment = [&](const char* name, Vec3 rgb, float nir) {
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            return lib.register_material(m);
        };
        cleft = pigment("Oak bark cleft", {.031f, .018f, .009f}, .082f);
        lichen = pigment("Oak crustose lichen", {.124f, .162f, .055f}, .32f);
        m.weathering_tint = {.017f, .015f, .013f};
        charred = pigment("Oak charcoal", {.013f, .011f, .009f}, .023f);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.bump_scale = 173;
        m.bump_strength = .32f;
        twig = pigment("Oak young wood", {.135f, .081f, .034f}, .24f);
        m.micro_detail = MicroDetailType::BarkFissure;
        m.bump_scale = 810;
        cap = pigment("Acorn scales", {.192f, .127f, .066f}, .27f);
        m.micro_detail = MicroDetailType::WoodGrain;
        m.roughness = .42f;
        m.bump_strength = .055f;
        shell = pigment("Acorn testa", {.162f, .061f, .014f}, .31f);
        vein = pigment("Oak midrib", {.148f, .143f, .041f}, .43f);

        m = lib.get(mat_id(B::PonderosaNeedleLive));
        m.name = "Live oak cuticle";
        m.reflectance = Spectrum12({.05884f, .05796f, .05854f, .10809f, .14567f, .0898f, .06868f, .05437f,
                                    .33712f, .57939f, .58676f, .58f});
        m.transmittance = Spectrum12({.00001f, .00004f, .00103f, .04614f, .07095f, .02878f, .01252f, .00082f,
                                      .21928f, .30357f, .29752f, .29329f});
        // Transmission traverses two distinct skins. Split the optical
        // depth over them, leaving headroom for the NIR red edge.
        for (int i = 0; i < Spectrum12::kBands; ++i) {
            m.transmittance.v[i] = std::sqrt(m.transmittance.v[i]);
            if (i >= 8) m.reflectance.v[i] *= .76f;
        }
        m.bump_strength = .124f;
        m.bump_scale = 512;
        m.roughness = .41f;
        m.coat_weight = .31f;
        m.coat_roughness = .42f;
        m.moisture_darkening = .12f;
        m.weathering_tint = {.092f, .097f, .033f};
        upper = lib.register_material(m);
        m.name = "Live oak abaxial felt";
        for (int i = 0; i < 8; ++i)
            m.reflectance.v[i] *= 1.32f;
        m.coat_weight = .04f;
        m.roughness = .64f;
        lower = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "Oak marcescent leaf";
        m.reflectance = Spectrum12({.04518f, .13485f, .18373f, .20187f, .224f, .25672f, .29226f, .3308f,
                                    .3746f, .43203f, .47928f, .51147f});
        // Anthocyanin and tannin deepen the dry leaf proxy toward russet.
        for (int i = 0; i < 8; ++i)
            m.reflectance.v[i] *= .26f + .62f * smoothstep(510, 650, Spectrum12::kWavelengthsNm[i]);
        m.weathering_tint = {.081f, .032f, .012f};
        dry = lib.register_material(m);
    }
};

// Alternating scallops follow the lateral veins. Each half blade rolls
// down from a raised midrib, with a separate twist along the petiole axis.
void blade(Mesh& face, Mesh* back, CurveSet& ribs, Seed key, Vec3 foot, Vec3 axis, Vec3 normal, float len,
           bool dry) {
    Rng r(key);
    Vec3 side = normalize(cross(normal, axis));
    normal = cross(axis, side);
    float width = len * r.range(.244f, .347f);
    float bow = len * r.range(.05f, .14f);
    float twist = r.range(-.54f, .54f);
    float cup = r.range(.12f, .33f) * (dry ? -1.6f : 1);
    float lobing = r.range(.16f, .41f);
    float tint = r.range(-.92f, .83f);
    float tooth_offset = r.range(-.046f, .046f);
    constexpr int rows = 17;
    std::vector<Vec3> vein;
    std::vector<float> radii;
    auto strip = [&](Mesh& m, Vec3 center, Vec3 left, Vec3 right, int j, bool underside) {
        uint32_t k = m.positions.size();
        m.positions.insert(m.positions.end(), {left, center, right});
        SurfaceAttrs a;
        float tip = float(j) / (rows - 1);
        a.color_jitter = clampf(tint + .37f * tip + (j % 4 == 3 ? .18f : -.12f), -1, 1);
        a.sky_exposure = .86f;
        m.attrs.resize(k + 3, a);
        m.attrs[k + 1].color_jitter = tint - .13f;
        if (!j) return;
        for (uint32_t i = k - 3; i < k - 1; ++i) {
            if (underside)
                m.indices.insert(m.indices.end(), {i, i + 1, i + 3, i + 1, i + 4, i + 3});
            else
                m.indices.insert(m.indices.end(), {i, i + 3, i + 1, i + 1, i + 3, i + 4});
        }
    };
    for (int j = 0; j < rows; ++j) {
        float t = float(j) / (rows - 1);
        t += tooth_offset * std::sin(kPi * t);
        float arc = 4 * t * (1 - t);
        Vec3 center = foot + axis * (len * t) + normal * (bow * arc);
        Vec3 lateral = normalize(side + normal * (twist * t));
        Vec3 n = normalize(cross(axis, lateral));
        bool tooth = j % 4 == 3;
        float w = width * (.013f + std::pow(arc, .61f)) * (1 + .18f * (.5f - t));
        auto edge = [&](float sign) {
            float notch = j % 4 == 0 ? lobing : (tooth ? -.16f : 0);
            return center +
                   (lateral * sign - n * (cup + r.range(-.034f, .034f))) *
                       (w * (1 - notch) * r.range(.92f, 1.08f)) +
                   axis * (w * (tooth ? .102f : r.range(-.054f, .055f)));
        };
        Vec3 left = edge(-1), right = edge(1);
        strip(face, center, left, right, j, false);
        if (back) strip(*back, center - n * .00029f * arc, left, right, j, true);
        if (tooth) {
            // Follow the actual two-triangle panel at each tooth.
            // The diagonal falls on opposite sides of the midrib.
            size_t k = face.positions.size() - 6;
            Vec3 fork = face.positions[k + 1];
            for (int edge : {0, 2}) {
                Vec3 end = lerp(center, face.positions[k + 3 + edge], .89f);
                Vec3 mid = edge ? lerp(center, face.positions[k + edge], .47f) : lerp(fork, end, .53f);
                ribs.add_strand({fork, fork, mid, mid, end, end},
                                {.00021f, .0002f, .00015f, .00014f, .00007f, .00003f}, tint);
            }
        }
        if (j % 2 == 0) {
            vein.push_back(center - n * .0001f);
            radii.push_back(.00055f - .00046f * t);
        }
    }
    ribs.add_strand(vein, radii, tint);
}

// The cup overlaps the shoulder of the nut. Roof-like bracts are staggered
// between rows so their raised points shade the bases of the next row.
void acorn(Mesh& nut, Mesh& cup, Seed key, Vec3 p, Vec3 axis, float scale) {
    Mat4 xf = orient(p, axis, 0, scale * .001f);
    auto lathe = [&](Mesh& m, std::initializer_list<Vec2> profile) {
        constexpr uint32_t sides = 16;
        bool first = true;
        for (Vec2 h : profile) {
            uint32_t k = m.positions.size();
            for (uint32_t i = 0; i < sides; ++i) {
                Vec3 point = radial(i * kTwoPi / sides) * h.x + up * h.y;
                m.positions.push_back(xf.transform_point(point));
                if (first) continue;
                uint32_t a = k + i, b = k + (i + 1) % sides;
                m.indices.insert(m.indices.end(), {a - sides, b - sides, a, a, b - sides, b});
            }
            first = false;
        }
        m.attrs.resize(m.positions.size());
    };
    lathe(nut, {{.1f, 4}, {6, 6}, {8, 11}, {8.1f, 16}, {7.4f, 22}, {5, 28}, {1, 32}, {.15f, 33}});
    lathe(cup, {{.1f, 0}, {4, 1}, {7, 3}, {8.8f, 7}, {9, 11}, {8, 12}, {7.5f, 10}});
    for (int i = 0; i < 60; ++i) {
        Rng r(key.child("bract", i));
        float t = i / 60.f;
        Vec3 x = radial(i * golden), y = cross(up, x);
        Vec3 a = x * (4 + 5 * std::sin(t * 1.57f)) + up * (1 + 8 * t);
        Vec3 b = a + x * (2 - t) + up * 3;
        uint32_t k = cup.positions.size();
        for (Vec3 v : {a, a - y * 1.7f + up, a + y * 1.7f + up, b, (a + b) * .5f + x * .8f})
            cup.positions.push_back(xf.transform_point(v));
        for (uint32_t j : {0, 4, 1, 0, 2, 4, 4, 2, 3, 4, 3, 1})
            cup.indices.push_back(k + j);
        SurfaceAttrs s;
        s.color_jitter = r.range(-1, .88f);
        cup.attrs.resize(k + 5, s);
    }
}

struct Oak {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    Palette mat{out.custom_materials};
    PartId stem = out.register_part("Fissured bole", "tree.trunk");
    PartId roots = out.register_part("Root buttresses", "tree.root");
    PartId branches = out.register_part("Scaffold", "tree.branch");
    PartId dead = out.register_part("Fractured limbs", "tree.deadwood");
    PartId twigs = out.register_part("Annual wood", "tree.twig");
    PartId leaves = out.register_part("Oak leaves", "tree.foliage");
    PartId fruit = out.register_part("Acorns", "tree.fruit");
    PartId litter = out.register_part("Oak litter", "ground.litter");
    PartId grass = out.register_part("Bunchgrass", "ground.grass");
    PartId stone = out.register_part("Granite cobbles", "ground.rock");
    TubeGraph tree;
    float height, radius, spread, phase, autumn;
    int top;

    Oak(AssetGeometry& asset, Seed key, const EnvState& state, const AssetParams& params)
        : out(asset), seed(key), env(state) {
        Rng r(seed.child("habit"));
        height = clampf(params.get_float("height", r.range(11.6f, 13.6f) * (.61f + .6f * env.age)), 5, 27);
        radius = .5f * clampf(params.get_float("dbh", r.range(.91f, 1.19f) * (.35f + env.age)), .16f, 2.4f);
        spread = clampf(params.get_float("spread", height * r.range(1.17f, 1.25f)), 5, 31);
        phase = r.uniform() * kTwoPi;
        autumn = smoothstep(.57f, .75f, env.season) * (1 - smoothstep(.80f, .99f, env.season));
        tree.name = "Quercus agrifolia";
    }

    uint32_t prototype(Prototype p) {
        for (auto& m : p.meshes) {
            m.positions.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.attrs.shrink_to_fit();
        }
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void spray(int variant) {
        Seed key = seed.child("spray", variant);
        Rng r(key);
        Prototype p;
        p.name = "Oak spray " + std::to_string(variant);
        auto wood = strands("Bud shoots", mat.twig, twigs);
        auto ribs = strands("Petioles and midribs", mat.vein, leaves);
        Mesh upper = surface("Cuticle", mat.upper, leaves);
        Mesh lower = surface("Felted underside", mat.lower, leaves);
        Mesh dry = surface("Retained leaves", mat.dry, leaves);
        Mesh nut = surface("Nut", mat.shell, fruit);
        Mesh cup = surface("Cupule", mat.cap, fruit);
        float length = r.range(.29f, .43f);
        float start = r.uniform() * kTwoPi;
        shoot(wood, {}, up * length, .0054f, .0016f);
        int count = 4 + variant % 4;
        for (int j = 0; j <= count; ++j) {
            Seed bud = key.child("bud", j);
            Rng b(bud);
            Vec3 side = radial(start + golden * j);
            Vec3 axis = j ? normalize(side + up * b.range(.38f, 1.6f)) : up;
            Vec3 base = up * (length * (j ? (.18f + .69f * j / count) : .5f));
            float reach = j ? b.range(.125f, .246f) : length * .5f;
            if (j) shoot(wood, base, base + axis * reach, .0024f, .0009f, b.range(-.6f, .7f));
            int n = b.range_int(9, 15);
            float roll = b.uniform() * kTwoPi;
            float dry_rate = .014f + .041f * (1 - env.moisture) + autumn * b.range(.23f, .69f);
            for (int i = 0; i < n; ++i) {
                Seed leaf = bud.child("leaf", i);
                Rng g(leaf);
                float t = (i + g.uniform()) / n;
                Vec3 node = base + axis * (reach * (.17f + .83f * t));
                Vec3 lateral =
                    Basis::from_normal(axis).to_world(radial(roll + golden * i + g.range(-.34f, .34f)));
                bool old = g.chance(dry_rate * (1.44f - .88f * t));
                Vec3 dir = normalize(lateral + axis * (t + g.range(-.51f, .64f)) - up * (old ? .69f : .16f));
                Vec3 foot = node + dir * g.range(.006f, .016f);
                shoot(ribs, node, foot, .00074f, .0005f);
                Vec3 normal = up + axis * .32f + g.unit_sphere() * .63f;
                float len = g.range(.05f, .089f) * (1 - .17f * t);
                blade(old ? dry : upper, old ? nullptr : &lower, ribs, leaf, foot, dir, normal, len, old);
            }
            if (j == 2 && variant % 3 == 1 && env.age > .28f) {
                Vec3 axil = base + axis * (reach * .21f);
                for (int i = 0; i < 2; ++i) {
                    Vec3 dir = normalize(side * .63f - up + cross(up, side) * (i ? .57f : -.57f));
                    Vec3 neck = axil + dir * b.range(.012f, .019f);
                    shoot(wood, axil, neck, .0015f, .0011f);
                    acorn(nut, cup, bud.child("nut", i), neck, dir, b.range(.82f, 1.15f));
                }
            }
        }
        // Each blade has its own vertices, so normals never blend across leaves.
        for (Mesh* m : {&upper, &lower, &dry, &nut, &cup}) {
            if (m->empty()) continue;
            geom_ops::compute_normals(*m);
            p.meshes.push_back(std::move(*m));
        }
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(ribs));
        prototype(std::move(p));
    }

    void foliage(Seed key, Vec3 p, Vec3 axis, float vigor) {
        Rng r(key);
        float level = p.z / height;
        float fire = saturate(1.64f * env.burn_severity - level);
        if (r.chance(.86f * fire)) return;
        float hue = r.uniform();
        float sun = (.58f + .31f * level) * r.range(.73f, 1.19f);
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        st.tint_scale =
            lerp(Vec3{.72f + .56f * hue, 1.02f, .32f + .26f * hue}, {2.14f, .88f, .41f}, autumn * hue) * sun;
        st.scorch = fire * .46f;
        int variant = r.range_int(0, sprays - 1);
        auto xf =
            orient(p, axis - up * (.43f * env.snow_load), r.uniform() * kTwoPi, vigor * r.range(.82f, 1.15f));
        out.instances[variant].add(xf, st);
    }

    int extend(int parent, Vec3 p, float width, uint8_t order, PartId part, MaterialId material) {
        return tree.add_node({p, width, parent, material, part, order, env.age});
    }

    int at(float z) const {
        auto it = std::lower_bound(tree.nodes.begin(), tree.nodes.begin() + top, z,
                                   [](const auto& n, float h) { return n.pos.z < h; });
        return int(it - tree.nodes.begin());
    }

    float root_angle(int i) const {
        return phase + kTwoPi * i / 7 + Rng(seed.child("toe", i)).range(-.21f, .21f);
    }

    void trunk() {
        float fork = height * .278f;
        Vec3 lean = radial(phase) * (.093f + .18f * env.wind_damage);
        Vec3 across = cross(up, radial(phase));
        top = -1;
        for (int i = 0; i <= 500; ++i) {
            float z = lerpf(-.45f, fork, i / 500.f);
            float t = std::max(z, 0.f) / fork;
            Vec3 center = up * z + lean * (z * t) + across * (radius * .32f * std::sin(t * 5.4f) * t);
            float size = radius * (1 + .27f * (1 - smoothstep(0, 1.15f, z)) -
                                   .46f * smoothstep(.56f, 1.03f, t) + .068f * std::sin(t * 10));
            top = extend(top, center, size, 0, stem, mat.bark);
        }
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("root", i));
            Vec3 x = radial(root_angle(i)), y = cross(up, x);
            float reach = radius * r.range(3.31f, 5.59f);
            float girth = radius * r.range(.38f, .66f);
            float curl = r.range(-.32f, .32f);
            int node = at(.78f);
            for (int j = 1; j <= 14; ++j) {
                float t = j / 14.f;
                Vec3 p = x * (t * reach) + y * (reach * t * (curl * t + .061f * std::sin(9 * t)));
                p.z = .74f * std::exp(-5 * t) + .054f * std::sin(11 * t + i) - .46f * t * t * t * t;
                node = extend(node, p, girth * (1 - .91f * t), 1, roots, mat.bark);
                if (j == 7) {
                    int fork = node;
                    Vec3 d = normalize(x + y * (i % 2 ? 1.2f : -1.2f));
                    for (int k = 0; k < 5; ++k) {
                        p += d * (.08f * reach) + r.unit_sphere() * .041f - up * .046f;
                        fork = extend(fork, p, girth * (.32f - .06f * k), 2, roots, mat.bark);
                    }
                }
            }
        }
    }

    void snag(Seed key, int base, Vec3 axis, float size, float len) {
        Rng r(key);
        int node = base;
        Vec3 p = tree.nodes[node].pos;
        for (int j = 1; j <= 6; ++j) {
            axis = normalize(axis + r.unit_sphere() * .32f);
            p += axis * (len / 6);
            node = extend(node, p, size * (1.2f - .12f * j), 2, dead,
                          j < 5 ? mat.bark : mat_id(B::WeatheredTimber));
            if (j == 4) {
                Vec3 spur = normalize(axis * .42f + r.unit_sphere());
                int fork = extend(node, p + spur * .19f, size * .33f, 3, dead, mat.cleft);
                extend(fork, p + spur * .36f, .012f, 3, dead, mat_id(B::WeatheredTimber));
            }
        }
    }

    // The outermost growth is a fan of crooked, pencil-thick extensions.
    // Suppression acts on a whole fan, leaving windows between crowns.
    void fan(Seed key, int parent, Vec3 axis, float vigor) {
        Rng r(key);
        Vec3 p = tree.nodes[parent].pos;
        float scale = clampf(spread / 14, .55f, 1.72f);
        float roll = r.uniform() * kTwoPi;
        int n = r.range_int(4, 7);
        for (int i = 0; i < n; ++i) {
            Seed spur = key.child("spur", i);
            Rng g(spur);
            Vec3 side = Basis::from_normal(axis).to_world(radial(roll + i * golden));
            Vec3 dir = normalize(axis * g.range(.18f, 1.31f) + side + up * g.range(-.12f, .57f));
            float reach = g.range(.42f, .94f) * scale;
            Vec3 mid = p + dir * (.48f * reach);
            Vec3 end = mid + normalize(dir + g.unit_sphere() * .57f + up * .22f) * (.52f * reach);
            int a = extend(parent, mid, .011f * scale, 4, twigs, mat.twig);
            extend(a, end, .005f * scale, 4, twigs, mat.twig);
            foliage(spur.child("tip"), end, dir + up * .22f, vigor);
            for (int j = 0; j < 4; ++j) {
                Vec3 spur_dir = normalize(dir * .52f + g.unit_sphere() + up * .32f);
                Vec3 joint = (j < 2 ? mid : end);
                Vec3 bud = joint + spur_dir * (g.range(.105f, .39f) * scale);
                shoot(out.curves.front(), joint, bud, .006f, .0033f);
                foliage(spur.child("shoot", j), bud, spur_dir, vigor);
            }
        }
    }

    // Different orders have independently seeded elbows. Fork diameters
    // taper with remaining branch length and swell locally at the collars.
    void limb(Seed key, int base, Vec3 end, float width, int order, float vigor) {
        Rng r(key);
        Vec3 start = tree.nodes[base].pos;
        Vec3 span = end - start;
        Vec3 axis = normalize(span);
        Vec3 side = normalize(cross(up, axis));
        float len = length(span);
        float sweep = r.range(-.18f, .18f);
        float sag = r.range(-.075f, .12f) + .047f * env.snow_load;
        int steps = order == 1 ? 12 : (order == 2 ? 8 : 5);
        int node = base;
        Vec3 last = start;
        float twist = r.uniform() * kTwoPi;
        for (int j = 1; j <= steps; ++j) {
            float t = float(j) / steps;
            Seed joint = key.child("elbow", j);
            Rng g(joint);
            float bow = 4 * t * (1 - t);
            Vec3 bend = side * (sweep + .06f * std::sin(twist + t * 9)) - up * sag;
            if (order == 1) bend += up * (.07f * std::sin(t * 7 + .43f));
            Vec3 pos = start + span * t + (bend + g.unit_sphere() * .029f) * (len * bow);
            Vec3 dir = normalize(pos - last);
            last = pos;
            float tip = order == 1 ? .072f : (order == 2 ? .031f : .015f);
            float size = lerpf(tip, width, std::pow(1 - t, .79f)) * g.range(.94f, 1.08f);
            if (j == 1 && order < 3) size *= 1.12f;
            node = extend(node, pos, size, order, branches, mat.bark);
            // Short epicormic shoots break up old bare elbows, especially
            // after crown damage. Keep them sparse under the upper canopy.
            if (order == 1 && j >= 3 && j <= 9) {
                Seed spur = joint.child("epicormic");
                Rng e(spur);
                if (e.chance(.38f + .25f * env.wind_damage)) {
                    Vec3 d = normalize(side * (e.chance(.5f) ? 1 : -1) + up * e.range(-.54f, 1.56f));
                    Vec3 a = pos + d * (size + e.range(.09f, .34f));
                    int stub = extend(node, a, .018f, 3, twigs, mat.bark);
                    for (int k = 0; k < 3; ++k) {
                        Vec3 shoot_dir = normalize(d + e.unit_sphere() + up * .41f);
                        Vec3 b = a + shoot_dir * e.range(.13f, .37f);
                        extend(stub, b, .004f, 4, twigs, mat.twig);
                        if (e.chance(.57f)) foliage(spur.child("tip", k), b, shoot_dir, .66f);
                    }
                }
            }
            if (order == 3) {
                if ((j == steps || (j == 3 && g.chance(.55f))) && pos.z > 1.4f)
                    fan(joint, node, normalize(dir + up * .28f), vigor);
                continue;
            }
            if (order == 1 ? (j < 3 || (j % 2 == 0 && j != steps && j < 8)) : j < 4) continue;
            if (j != steps && g.chance(.094f + .28f * env.wind_damage)) {
                snag(joint, node, normalize(dir + side), size * .41f, len * .17f);
                continue;
            }
            float sign = ((order == 1 ? j / 2 : j) % 2) ? -1 : 1;
            Vec3 outwards = normalize(Vec3{pos.x, pos.y, 0});
            float radial_dist = saturate(length(Vec3{pos.x, pos.y, 0}) / (spread * .5f));
            float level = pos.z / height;
            float rise = g.range(-.54f, 1.22f) + (1 - radial_dist) * .63f;
            if (level < .32f) rise += .52f;
            Vec3 direction =
                normalize(axis * g.range(.08f, .81f) + side * sign + up * rise + g.unit_sphere() * .4f);
            float reach = (order == 1 ? g.range(2.28f, 3.95f) : g.range(.94f, 2.27f));
            Vec3 dest = pos + direction * Vec3{spread / 14, spread / 14, height / 12.5f} * reach;
            // Light competition turns peripheral branches up and spreads
            // leaders sideways. Maintain separate, uneven lobes at the rim.
            float limit = .5f * spread * (.935f - .167f * smoothstep(.56f, .95f, level));
            float over = std::max(0.f, length(Vec3{dest.x, dest.y, 0}) - limit);
            dest -= outwards * (over * .82f);
            dest.z = clampf(dest.z, .23f * height, height * (.893f - .15f * radial_dist * radial_dist));
            if (length(dest - pos) < .25f) dest += side * (sign * .49f);
            limb(joint.child("fork"), node, dest, size * (j == steps ? .99f : .59f), order + 1,
                 vigor * g.range(.88f, 1.06f));
        }
    }

    void canopy() {
        out.curves.push_back(strands("Fruit spurs", mat.twig, twigs));
        snag(seed.child("snag"), at(height * .142f), normalize(radial(phase + 1.31f) + up * .16f),
             radius * .225f, radius * 2.27f);
        int n = Rng(seed.child("leaders")).range_int(6, 8);
        for (int i = 0; i < n; ++i) {
            Seed key = seed.child("bough", i);
            Rng r(key);
            float t = float(i) / (n - 1);
            float angle = phase + i * golden + r.range(-.29f, .29f);
            Vec3 dir = radial(angle);
            int base = at(height * (.152f + .126f * t));
            float width = radius * r.range(.415f, .53f);
            if (i < n - 1 && r.chance(env.wind_damage * (.3f - .25f * dot(dir, radial(phase))))) {
                snag(key, base, normalize(dir + up * .31f), width, spread * r.range(.11f, .24f));
                continue;
            }
            float reach = (.439f - .312f * t * t * t) * spread * r.range(.87f, 1.1f);
            Vec3 end = dir * reach + up * (height * (.345f + .489f * t + r.range(-.048f, .04f)));
            end += radial(phase) * (spread * (.033f + .088f * env.wind_damage));
            limb(key, base, end, width, 1, r.range(.91f, 1.15f));
        }
    }

    void finish_wood(Mesh m, int layer) {
        m.name = layer == 0 ? "Buttressed trunk" : "Oak limbs";
        m.uvs.clear();
        m.tangents.clear();
        m.uvs.shrink_to_fit();
        m.tangents.shrink_to_fit();
        Vec3 offset = Rng(seed.child("fissures")).unit_sphere() * 13;
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec3 normal = m.normals[i];
            if (layer == 0) {
                int k = std::max(1, at(p.z));
                Vec3 lo = tree.nodes[k - 1].pos, hi = tree.nodes[k].pos;
                Vec3 d = p - lerp(lo, hi, saturate((p.z - lo.z) / (hi.z - lo.z)));
                d.z = 0;
                float angle = std::atan2(d.y, d.x);
                float swell = 0;
                for (int j = 0; j < 7; ++j) {
                    float x = std::cos(angle - root_angle(j) + .065f * std::sin(p.z * 4 + j));
                    swell += std::pow(saturate(x), 39.f);
                }
                p += d * (.58f * swell * (1 - smoothstep(-.08f, 1.33f, p.z)));
            }
            auto& a = m.attrs[i];
            float low = 1 - smoothstep(.1f, 1.14f, p.z);
            float shade = saturate(.43f + .41f * normal.y - .31f * normal.z + .17f * low);
            float relief = .82f;
            float grain = gradient_noise(p * 6);
            if (layer <= 1) {
                Vec3 q = p * Vec3{14.2f, 14.2f, 4.7f} + offset;
                grain = fbm(q * 2.1f, 3);
                Vec2 cell = worley_noise(q + Vec3(.31f * grain));
                float plate = smoothstep(.021f, .143f, cell.y - cell.x);
                float cut = smoothstep(.14f, .46f, gradient_noise(q * Vec3{3, 3, .85f}));
                relief = plate * (1 - .69f * cut);
                float depth = std::min(.024f, radius * .051f) * (.41f + .69f * env.age);
                p += normal * (depth * (relief - .81f + .87f * grain) * (layer ? .49f : 1));
            }
            a.height_above_ground = p.z;
            a.ao = relief;
            a.curvature = relief - .83f;
            a.sky_exposure = 1 - shade;
            a.drip_factor = (1 - relief) * shade;
            a.color_jitter = clampf(3.1f * grain + 1.43f * relief - 1.39f, -1, 1);
            a.wear = env.weathering * shade;
            a.moisture = env.moisture * (.32f * shade + .68f * low);
        }
        for (size_t i = 0; i < m.triangle_count(); ++i) {
            MaterialId& material = m.face_materials[i];
            if (material != mat.bark) continue;
            auto a = m.indices[3 * i], b = m.indices[3 * i + 1], c = m.indices[3 * i + 2];
            Vec3 p = (m.positions[a] + m.positions[b] + m.positions[c]) / 3;
            if (env.burn_severity > 0 &&
                p.z < height * env.burn_severity * (.24f + .39f * value_noise(p * Vec3{3, 3, .5f})))
                material = mat.charred;
            else if (m.attrs[a].ao + m.attrs[b].ao + m.attrs[c].ao < 1.24f)
                material = mat.cleft;
            else if (p.z < 3.8f) {
                float growth = m.attrs[a].wear + .42f * m.attrs[a].moisture;
                if (growth + .73f * fbm(p * 7, 4) > .53f) material = mat.lichen;
            }
        }
        geom_ops::compute_normals(m);
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void wood() {
        // Partition at order changes for tessellation only. The simulation
        // keeps the original parent links all the way from roots to twigs.
        for (int layer = 0; layer < 3; ++layer) {
            TubeGraph batch;
            std::vector<int> index(tree.nodes.size(), -1);
            for (int i = 0; i < int(tree.nodes.size()); ++i) {
                auto n = tree.nodes[i];
                int level = !n.order ? 0 : (n.order == 1 || n.part == roots ? 1 : 2);
                if (level != layer) continue;
                if (n.parent >= 0) {
                    int parent = index[n.parent];
                    if (parent < 0) {
                        auto start = n;
                        start.pos = tree.nodes[n.parent].pos;
                        start.radius = std::min(tree.nodes[n.parent].radius, n.radius * 1.21f);
                        start.parent = -1;
                        parent = batch.add_node(start);
                    }
                    n.parent = parent;
                }
                index[i] = batch.add_node(n);
            }
            TubeMeshOptions options;
            options.radial_segments_base = layer == 0 ? 516 : layer == 1 ? 108 : 15;
            options.subdivisions_per_segment = layer == 1 ? 19 : 1;
            options.bark_ridge_depth = layer == 0 ? .039f : .085f;
            options.bark_ridge_freq = layer == 0 ? 23 : 8;
            options.bark_vertical_scale = .47f;
            finish_wood(geom_ops::mesh_tube_graph(batch, options, seed.child("wood", layer)), layer);
        }
        tree.nodes.shrink_to_fit();
        out.skeletons.push_back(std::move(tree));
    }

    void floor() {
        auto& h = out.terrain_hint;
        h.preferred_camera_dist = 1.89f * height;
        h.preferred_target_z = .51f * height;
        h.slope_deg = 3.4f;
        // Litter and the renderer's independently seeded terrain share
        // this plane. Displaced cobbles and drifts break up its surface.
        h.relief_amplitude = 0;
        float dripline = spread * .34f;
        h.accent_radius = std::min(9.2f, dripline * 1.94f);
        h.grass_density = 2.88f;
        auto ground = [&](Vec3 p) {
            p.z = geom_ops::sample_terrain_height(p.x, p.y, h, out.cutouts, seed.child("floor"));
            return p;
        };
        Vec3 normal = normalize(cross(ground({1, 0, 0}), ground({0, 1, 0})));
        for (int i = 0; i < 3; ++i) {
            Seed key = seed.child("drift", i);
            Prototype p;
            p.name = "Cast leaves";
            Mesh dry = surface("Curled leaf litter", mat.dry, litter);
            CurveSet ribs = strands("Dry midribs", mat.twig, litter);
            for (int j = 0; j < 14; ++j) {
                Seed fallen = key.child("leaf", j);
                Rng r(fallen);
                Vec2 xy = r.disk() * .157f;
                Vec3 foot{xy.x, xy.y, r.range(-.002f, .004f)};
                Vec3 dir = radial(r.uniform() * kTwoPi);
                blade(dry, nullptr, ribs, fallen, foot, dir, up + r.unit_sphere() * .42f,
                      r.range(.046f, .099f), true);
            }
            p.meshes.push_back(std::move(dry));
            p.curves.push_back(std::move(ribs));
            auto id = prototype(std::move(p));
            for (int j = 0; j < 482; ++j) {
                Rng r(key.child("patch", j));
                float dist = radius + std::pow(r.uniform(), 1.44f) * dripline;
                Vec3 pos = ground(radial(r.uniform() * kTwoPi) * dist);
                InstanceState st;
                st.tint_scale = Vec3{1, .77f, .59f} * r.range(.26f, .97f);
                out.instances[id].add(orient(pos, normal, r.uniform() * kTwoPi, r.range(.68f, 1.22f)), st);
            }
        }
        Prototype p;
        p.name = "Fallen acorn";
        Mesh nut = surface("Fallen nut", mat.shell, litter);
        Mesh cup = surface("Dry cupule", mat.cap, litter);
        acorn(nut, cup, seed.child("fallen nut"), {}, up, 1);
        geom_ops::compute_normals(nut);
        geom_ops::compute_normals(cup);
        p.meshes.push_back(std::move(nut));
        p.meshes.push_back(std::move(cup));
        auto id = prototype(std::move(p));
        for (int i = 0; i < 276; ++i) {
            Rng r(seed.child("mast", i));
            Vec3 pos = ground(radial(r.uniform() * kTwoPi) * r.range(1.27f * radius, dripline));
            Vec3 dir = ground(radial(r.uniform() * kTwoPi));
            float size = r.range(.71f, 1.24f);
            out.instances[id].add(
                orient(pos + normal * (.009f * size), dir - normal * .071f, r.uniform() * kTwoPi, size));
        }
        for (int i = 0; i < 47; ++i) {
            Seed key = seed.child("cobble", i);
            Rng r(key);
            Vec3 pos = ground(radial(r.uniform() * kTwoPi) * r.range(1.58f * radius, 3.47f));
            float size = .026f + .197f * std::pow(r.uniform(), 3.1f);
            RockOptions opt;
            opt.part = stone;
            if (r.chance(.66f)) opt.material = mat_id(B::SierraGraniteMossy);
            opt.subdivisions = 2;
            opt.fracture_strength = .47f;
            auto rock = geom_ops::make_displaced_rock(
                key, {size, size * r.range(.51f, 1), size * r.range(.38f, .77f)}, opt);
            for (auto& point : rock.positions)
                point += pos - up * (.11f * size);
            out.meshes.push_back(std::move(rock));
        }
        // A tuft is compact enough to reuse intact. Position and vigor
        // follow patches of shade and moisture across the drip line.
        for (int i = 0; i < 6; ++i) {
            auto straw = strands("Dry culms", mat_id(B::DryGrass), grass);
            auto live = strands("Green tillers", mat_id(B::LiveGrass), grass);
            live.type = straw.type = CurveSet::CurveType::FlatLinear;
            Seed key = seed.child("clump", i);
            float len = .141f + .049f * (i % 3);
            float wet = env.moisture + .15f * (i - 2);
            // The seed heads rise above the shorter, bent basal leaves.
            for (int j = 0; j < 5; ++j) {
                Rng g(key.child("awn", j));
                Vec3 foot = radial(g.uniform() * kTwoPi) * .035f - up * .009f;
                Vec3 bend = radial(g.uniform() * kTwoPi) * g.range(.03f, .12f);
                Vec3 end = foot + up * (len * g.range(1.27f, 1.94f)) + bend;
                Vec3 mid = lerp(foot, end, .62f) - bend * .29f;
                straw.add_strand({foot, mid, end}, {.0011f, .00086f, .00041f});
                for (int k = 0; k < 7; ++k) {
                    Vec3 socket = lerp(mid, end, .46f + .09f * k);
                    Vec3 tip = socket + radial(golden * k) * .009f + up * .026f;
                    straw.add_strand({socket, lerp(socket, tip, .39f), tip}, {.00058f, .0022f, .00009f});
                }
            }
            for (int j = 0; j < 64; ++j) {
                Rng g(key.child("culm", j));
                Vec3 dir = radial(g.uniform() * kTwoPi);
                Vec3 start = dir * g.range(0, .086f) - up * .008f;
                float h = len * g.range(.49f, 1.15f);
                Vec3 bend = dir * (h * g.range(.18f, 1.1f));
                auto& tuft = g.chance(wet) ? live : straw;
                tuft.add_strand({start, start + up * (.53f * h) + bend * .23f,
                                 start + up * (h * g.range(.43f, 1)) + bend},
                                {.0018f, .0012f, .00009f}, g.range(-.89f, .82f));
            }
            Prototype clump;
            clump.name = "Bunchgrass";
            if (!live.empty()) clump.curves.push_back(std::move(live));
            if (!straw.empty()) clump.curves.push_back(std::move(straw));
            auto tuft = prototype(std::move(clump));
            for (int j = 0; j < 1200; ++j) {
                Rng r(key.child("stand", j));
                Vec2 xy = r.disk() * (dripline * 1.69f);
                Vec3 pos = ground({xy.x, xy.y, 0});
                float d = length(xy);
                float patch = fbm(pos * .76f, 3);
                float edge = 1 - smoothstep(.59f, 1.7f, d / dripline + patch * .69f);
                float vigor = smoothstep(radius, 2.74f, d) * saturate(.69f + 1.37f * patch);
                if (!r.chance(edge * vigor)) continue;
                float scale = (.37f + .63f * vigor) * r.range(.41f, 1.21f) * (.48f + .52f * edge);
                InstanceState st;
                st.tint_scale = Vec3(r.range(.21f, .71f));
                out.instances[tuft].add(orient(pos, normal, r.uniform() * kTwoPi, scale), st);
            }
        }
    }

    void grow() {
        for (int i = 0; i < sprays; ++i)
            spray(i);
        trunk();
        canopy();
        wood();
        floor();
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "live_oak";
    out.category = "vegetation.tree";
    Oak(out, seed, env, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("live_oak", "vegetation.tree", "Mature spreading coast live oak (Quercus agrifolia)",
                    generate)
