#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;
constexpr int spray_types = 7;
constexpr int root_count = 7;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type = Type::FlatLinear) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

Mat4 orient(Vec3 p, Vec3 axis, Vec3 across, float scale) {
    Vec3 z = normalize(axis);
    Vec3 y = normalize(cross(z, across));
    return Mat4::from_basis(cross(y, z) * scale, y * scale, z * scale, p);
}

// Both halves follow one midrib. The longer half wraps back past the petiole,
// and each lateral vein ends in a forward-pointing tooth.
void blade(Mesh& m, CurveSet& ribs, Seed key, Vec3 base, Vec3 axis, Vec3 facing,
           float size, float rank, MaterialId mat, bool shed = false) {
    Rng r(key);
    Vec3 side = normalize(cross(facing, axis));
    Vec3 n = cross(axis, side);
    float width = size * r.range(.24f, .315f);
    float bow = shed ? r.range(-.25f, -.03f) : r.range(.05f, .28f);
    float fold = shed ? r.range(.40f, .94f) : r.range(.12f, .38f);
    float twist = r.range(-.34f, .34f);
    float tint = r.range(-.85f, .8f);
    float skew = rank * r.range(.055f, .115f);
    auto spine = [&](float t) {
        return base + size * (axis * (.071f + t) + n * (t * (.065f - bow * t)));
    };
    std::vector<Vec3> rib{base};
    std::vector<float> radii{.00075f};
    for (int i = 0; i <= 8; ++i) {
        float t = i / 8.f;
        rib.push_back(spine(t) + n * (.00017f * (1 - t)));
        radii.push_back(lerpf(.00056f, .00007f, t));
    }
    ribs.add_strand(rib, radii, tint);
    auto vertex = [&](Vec3 pos, float t, float v) {
        m.positions.push_back(pos);
        m.uvs.push_back({.5f + .5f * v, t});
        SurfaceAttrs a;
        a.color_jitter = clampf(tint + .38f * t - .15f + r.range(-.22f, .22f), -1, 1);
        a.ao = .84f + .16f * t;
        a.sky_exposure = .78f;
        a.height_above_ground = shed ? .01f : 1.f;
        m.attrs.push_back(a);
        return uint32_t(m.positions.size() - 1);
    };
    auto face = [&](uint32_t a, uint32_t b, uint32_t c) {
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(mat);
    };
    uint32_t mid = vertex(spine(0), 0, 0);
    uint32_t left = mid, right = mid;
    int rows = 2 * r.range_int(10, 14);
    for (int i = 1; i < rows; ++i) {
        float t = (i + r.range(-.11f, .11f)) / rows;
        float tooth = i % 2 ? r.range(.026f, .082f) : -.013f;
        float w = width * std::pow(std::sin(kPi * t), .64f) * (1.46f - t + tooth);
        float crease = fold + (i % 2 ? .004f : -.003f) + .044f * std::sin(8 * t + tint);
        auto edge = [&](float sign) {
            float u = t + (sign * skew * (1 - t) + .074f) * (1 - t) + .115f * tooth;
            return vertex(spine(u) + w * (side * sign + n * (crease + sign * twist * t)), u, sign);
        };
        uint32_t l = edge(-1), c = vertex(spine(t), t, 0), h = edge(1);
        if (i % 2 && i > 2 && i < rows - 1) {
            for (uint32_t edge_id : {l, h}) {
                Vec3 root = m.positions[mid] + n * .00008f;
                ribs.add_strand({root, lerp(root, m.positions[edge_id], .94f)}, {.00018f, .000038f}, tint);
            }
        }
        face(mid, c, l);
        face(mid, h, c);
        if (i > 1) {
            face(mid, l, left);
            face(mid, right, h);
        }
        left = l;
        mid = c;
        right = h;
    }
    uint32_t tip = vertex(spine(1), 1, 0);
    face(mid, tip, left);
    face(mid, right, tip);
}

struct Elm {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    TubeGraph tree, branches;
    PartId trunk = out.register_part("Ridged bole", "tree.trunk");
    PartId roots = out.register_part("Buttress roots", "tree.root");
    PartId limbs = out.register_part("Arching boughs", "tree.branch");
    PartId dead = out.register_part("Pruned spurs", "tree.deadwood");
    PartId twig = out.register_part("Twigs", "tree.twig");
    PartId foliage = out.register_part("Leaves", "tree.foliage");
    PartId litter = out.register_part("Leaf fall", "ground.litter");
    PartId soil = out.register_part("Humus", "ground.soil");
    PartId grass = out.register_part("Wild grass", "ground.grass");
    PartId moss = out.register_part("Cushion moss", "ground.moss");
    MaterialId bark, wood, live, light, vein, dry, fallen, loam;
    float height, radius, reach, phase, spring, gold, retention;
    Vec3 lean;
    int last;
    std::array<Vec3, root_count> flutes;

    Elm(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& e)
        : out(asset), seed(key), env(e) {
        Rng r(seed.child("habit"));
        float h = r.range(18.5f, 21.f) * (.72f + .42f * env.age);
        height = clampf(params.get_float("height", h), 6, 38);
        float dbh = r.range(.82f, 1.03f) * (.54f + .72f * env.age) * height / h;
        radius = .5f * clampf(params.get_float("dbh", dbh), .16f, 2.2f);
        float spread = params.get_float("spread", height * r.range(.86f, 1.02f));
        reach = .5f * clampf(spread, .45f * height, 1.45f * height);
        phase = r.uniform() * kTwoPi;
        lean = radial(phase + .7f) * height * (r.range(.014f, .031f) + .074f * env.wind_damage);
        for (int i = 0; i < root_count; ++i)
            flutes[i] = radial(phase + kTwoPi * i / root_count + r.range(-.19f, .19f));
        tree.name = "Ulmus americana";
        spring = 1 - smoothstep(.26f, .44f, env.season);
        gold = smoothstep(.64f, .815f, env.season);
        retention = smoothstep(.135f, .265f, env.season) * (1 - smoothstep(.82f, .96f, env.season));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto spectrum = Spectrum12::from_rgb_and_nir;
        auto cork = lib.get(mat_id(B::PonderosaBarkOuter));
        cork.name = "American elm ash-brown cork";
        cork.reflectance = spectrum({.086f, .066f, .048f}, .253f);
        cork.roughness = .94f;
        cork.ior = 1.36f;
        cork.coat_roughness = .86f;
        cork.bump_strength = .65f;
        cork.bump_scale = 143;
        cork.weathering_tint = {.028f, .022f, .013f};
        cork.density_kg_m3 = 460;
        cork.combustibility = .45f;
        bark = lib.register_material(cork);
        cork.name = "Elm twig periderm";
        cork.micro_detail = MicroDetailType::WoodGrain;
        cork.reflectance = spectrum({.062f, .041f, .022f}, .19f);
        cork.bump_strength = .22f;
        wood = lib.register_material(cork);

        auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
        leaf.roughness = .76f;
        leaf.roughness_variation = .09f;
        leaf.coat_weight = .024f;
        leaf.coat_roughness = .68f;
        leaf.ior = 1.32f;
        leaf.weathering_tint = {.059f, .056f, .014f};
        leaf.bump_strength = .075f;
        leaf.bump_scale = 228;
        auto pigment = [&](const char* name, Vec3 reflect, Vec3 transmit, float nir, float through) {
            leaf.name = name;
            leaf.reflectance = spectrum(reflect, nir);
            leaf.transmittance = spectrum(transmit, through);
            return lib.register_material(leaf);
        };
        Vec3 green = lerp({.055f, .115f, .028f}, {.086f, .166f, .022f}, spring);
        Vec3 back = lerp({.030f, .075f, .018f}, {.057f, .122f, .015f}, spring);
        live = pigment("Elm lamina", lerp(green, {.37f, .257f, .021f}, gold),
                       lerp(back, {.27f, .182f, .012f}, gold), .518f, .406f);
        light = pigment("Elm extension leaf", lerp(green * Vec3{1.37f, 1.25f, .81f}, {.43f, .29f, .019f}, gold),
                        lerp(back * 1.34f, {.30f, .20f, .012f}, gold), .509f, .397f);
        vein = pigment("Elm veins", lerp({.136f, .204f, .048f}, {.46f, .32f, .057f}, gold),
                       {.046f, .077f, .017f}, .46f, .28f);
        leaf.roughness = .90f;
        leaf.coat_weight = 0;
        dry = pigment("Elm senescent leaf", {.231f, .106f, .022f}, {.111f, .052f, .016f}, .42f, .24f);
        fallen = pigment("Elm leaf mould", {.105f, .051f, .017f}, {.021f, .013f, .006f}, .23f, .088f);

        auto humus = lib.get(mat_id(B::PineDuffLitter));
        humus.name = "Elm humus";
        humus.reflectance = spectrum({.057f, .035f, .018f}, .139f);
        humus.weathering_tint = {.039f, .029f, .014f};
        humus.roughness = .99f;
        humus.ior = 1.30f;
        humus.coat_roughness = .97f;
        humus.bump_scale = 56;
        humus.bump_strength = .60f;
        loam = lib.register_material(humus);
    }

    void prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
    }

    // Local +Z follows the shoot. +X faces the light on ascending fans and
    // points out of the crown on hanging shoots.
    void spray(int variant, bool hanging) {
        Seed key = seed.child(hanging ? "pendant" : "fan", variant);
        Rng r(key);
        Prototype p;
        p.name = std::string(hanging ? "Pendant " : "Fan ") + std::to_string(variant);
        auto stems = strands("Elm branchlets", wood, twig, Type::RoundBSpline);
        auto ribs = strands("Petioles and midribs", vein, foliage);
        Mesh leaves;
        leaves.name = "Alternate elm leaves";
        leaves.default_part = foliage;
        leaves.double_sided = true;
        float size = r.range(.90f, 1.11f) * (1 - .28f * spring);
        auto shoot = [&](Seed shoot_seed, Vec3 base, Vec3 axis, float len, float thick, float bare) {
            Rng sr(shoot_seed);
            int count = std::max(4, int(len / sr.range(.036f, .052f)));
            Vec3 face = normalize(Vec3{1, sr.range(-.48f, .48f), -.20f});
            Vec3 side = normalize(cross(axis, face));
            std::vector<Vec3> pts{base, base};
            std::vector<float> radii{thick, thick};
            for (int i = 1; i <= count; ++i) {
                float t = float(i) / count;
                float sign = i % 2 ? 1.f : -1.f;
                Vec3 dir = normalize(axis + face * ((hanging ? -.72f : -.40f) * t)
                                    + side * (.13f * sign) + sr.unit_sphere() * .12f);
                pts.push_back(pts.back() + dir * (len / count));
                radii.push_back(lerpf(thick, .00084f, t));
            }
            stems.add_strand(pts, radii, sr.range(-.5f, .5f));
            // A cubic B-spline passes through the weighted knots, offset
            // from its control polygon. Seat buds and forks on the curve.
            std::vector<Vec3> knots{base};
            for (int i = 1; i <= count; ++i) {
                float t = float(i) / count;
                float sign = i % 2 ? 1.f : -1.f;
                Vec3 next = pts[std::min(i + 2, count + 1)];
                knots.push_back((pts[i] + pts[i + 1] * 4 + next) / 6);
                Vec3 dir = normalize(next - pts[i]);
                Seed bud = shoot_seed.child("bud", i);
                Rng b(bud);
                if (t < bare || !b.chance(retention)) continue;
                Vec3 lateral = i == count ? dir : normalize(dir * b.range(.34f, .90f)
                             + side * sign + face * b.range(-.39f, .46f));
                float blade_len = size * b.range(.084f, .132f) * (.82f + .26f * std::sin(kPi * t));
                MaterialId mat = b.chance(.017f + .12f * gold) ? dry :
                                 b.chance(.06f + .39f * t * t) ? light : live;
                blade(leaves, ribs, bud, knots.back(), lateral, face + b.unit_sphere() * .53f,
                      blade_len, sign, mat);
            }
            return knots;
        };

        float len = hanging ? r.range(1.24f, 1.86f) : r.range(.91f, 1.31f);
        auto stem = shoot(key.child("axis"), {}, normalize(Vec3{hanging ? .78f : .18f, 0, 1}),
                          len, .008f, .45f);
        int laterals = hanging ? 5 : 7;
        for (int j = 0; j < laterals; ++j) {
            Seed fork = key.child("fork", j);
            Rng f(fork);
            float t = .12f + .74f * (j + f.uniform()) / laterals;
            float sign = j % 2 ? 1.f : -1.f;
            Vec3 dir = normalize(Vec3{f.range(-.24f, .67f), sign * f.range(.72f, 1.14f),
                                      hanging ? f.range(1.2f, 2.3f) : f.range(.34f, 1.03f)});
            float side_len = len * (.78f - .39f * t) * f.range(.76f, 1.13f);
            auto branch = shoot(fork, stem[size_t(t * (stem.size() - 1))], dir, side_len, .004f, .10f);
            if (j < 4 && f.chance(.80f))
                shoot(fork.child("spur"), branch[branch.size() / 3],
                      normalize(dir + Vec3{.67f, -sign * .71f, .16f}), side_len * .55f, .0022f, 0);
        }
        p.curves.push_back(std::move(stems));
        if (!leaves.empty()) {
            geom_ops::compute_normals(leaves);
            p.meshes.push_back(std::move(leaves));
            p.curves.push_back(std::move(ribs));
        }
        prototype(std::move(p));
    }

    // Mesh the load-bearing axes individually. Use arc length and a periodic
    // cross-section for the grain so fissures turn with the roots and elbows.
    void ridges(Seed key, int base, int tip, float width, int sides, int steps) {
        TubeGraph path;
        auto first = tree.nodes[base];
        auto part = tree.nodes[base + 1].part;
        bool bole = part == trunk;
        first.radius = width;
        first.parent = -1;
        first.part = part;
        path.add_node(first);
        for (int i = base + 1; i <= tip; ++i) {
            auto n = tree.nodes[i];
            n.parent = int(path.nodes.size()) - 1;
            path.add_node(n);
        }
        TubeMeshOptions opts;
        opts.radial_segments_base = sides;
        opts.subdivisions_per_segment = steps;
        opts.cap_tips = false;
        Mesh m = geom_ops::mesh_tube_graph(path, opts, key);
        m.name = out.parts[part].name;
        m.default_part = part;
        m.default_material = bark;
        m.face_parts = {};
        m.face_materials = {};
        Vec3 offset = Rng(key).unit_sphere() * 14;
        float depth = std::min(.011f, width * .058f);
        auto velvet = strands("Cushion moss", mat_id(B::MossLichen), moss);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3& p = m.positions[i];
            Vec3 normal = m.normals[i];
            Vec2 uv = m.uvs[i];
            Vec3 dir = radial(uv.x == 1 ? 0 : kTwoPi * uv.x);
            if (bole) {
                Vec3 h = normalize(Vec3{normal.x, normal.y, 0});
                float lobe = 0;
                for (Vec3 axis : flutes) {
                    float align = saturate(dot(h, axis));
                    lobe += std::pow(align, 28.f);
                }
                float flare = 1 - smoothstep(-.22f, 1.83f, p.z);
                float twist = gradient_noise(dir * 4 + offset + up * (p.z * .71f));
                p += h * (radius * (flare * flare * (.08f + .77f * lobe) + .069f * twist));
            }
            // Two meandering families of checks meet and separate along the
            // grain. Cut along their zero crossings rather than punching out
            // discrete cells. Around the flare the grain follows the flutes.
            Vec3 q = dir * (width * 19.f) + up * (uv.y * 2.9f) + offset;
            Vec3 tangent = cross(up, dir);
            q += tangent * (.88f * fbm(q * .54f, 3) + .17f * gradient_noise(q * 2.43f));
            float fibre = gradient_noise(q) + .27f * gradient_noise(q * 2.05f);
            float crest = smoothstep(.004f, .235f, std::abs(fibre));
            Vec3 grain = bole ? p * Vec3{39, 39, 6.8f} + offset : q * 2.2f;
            float split = gradient_noise(grain + Vec3(.33f * fbm(grain * .7f, 3)));
            float line = 1 - smoothstep(.014f, .21f, std::abs(split));
            float exposure = (.23f + .77f * crest) * (1 - .64f * line);
            float old = bole ? 1.f : 1 - .70f * smoothstep(.4f, 4.f, uv.y);
            float relief = exposure - .55f + .52f * fbm(grain * 1.72f, 3) + .83f * gradient_noise(q * .48f);
            p += normal * (depth * old * relief);

            float damp = 1 - smoothstep(.05f, .72f, p.z);
            float growth = damp * smoothstep(.15f, .55f, fbm(p * 6, 3) + .21f * (1 - crest)
                                           + .15f * normal.z + .22f * env.moisture);
            Vec3 color = lerp({.024f, .016f, .010f}, {.081f, .062f, .047f}, exposure);
            color = lerp(color, {.039f, .066f, .014f}, growth);
            m.vertex_albedo.emplace_back(color, lerpf(.103f + .16f * exposure, .39f, growth));
            SurfaceAttrs& a = m.attrs[i];
            a.ao = .25f + .75f * exposure;
            a.curvature = exposure - .72f;
            a.color_jitter = clampf(.62f * fibre + 1.8f * fbm(q * 1.3f, 3), -1, 1);
            a.height_above_ground = p.z;
            a.sky_exposure = .36f + .36f * saturate(normal.z);
            a.drip_factor = .43f * (1 - exposure);
            a.moisture = .28f * damp * env.moisture;
            a.wear = env.weathering * (1 - exposure);
        }
        // Seal the last ring after displacement so even a leafless
        // scaffold cannot expose a hollow tube at its tip.
        uint32_t tip_id = m.positions.size();
        uint32_t ring = tip_id - 1;
        while (ring && m.uvs[ring].x > 0) --ring;
        m.positions.push_back(tree.nodes[tip].pos);
        m.attrs.push_back(m.attrs[ring]);
        m.vertex_albedo.push_back(m.vertex_albedo[ring]);
        for (uint32_t j = ring; j + 1 < tip_id; ++j)
            m.indices.insert(m.indices.end(), {tip_id, j, j + 1});

        // Scatter within triangles so moss follows the furrows even on
        // steep root faces where the axial sample spacing is quite wide.
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            uint32_t a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
            Vec3 p = m.positions[a];
            if (p.z < 0 || p.z > .56f || m.vertex_albedo[a].w < .28f) continue;
            Rng r(key.child("moss", i));
            Vec3 u = m.positions[b] - p, v = m.positions[c] - p;
            Vec3 n = normalize(cross(u, v));
            float count = length(cross(u, v)) * 34000 + r.uniform();
            for (int j = 0; j < int(count); ++j) {
                float x = r.uniform(), y = r.uniform();
                if (x + y > 1) { x = 1 - x; y = 1 - y; }
                Vec3 foot = p + u * x + v * y;
                velvet.add_strand({foot - n * .001f, foot + n * r.range(.002f, .011f) + up * .004f},
                                  {.00165f, .00042f}, r.range(-.93f, .55f));
            }
        }
        geom_ops::compute_normals(m);
        m.tangents = {};
        m.uvs = {};
        out.meshes.push_back(std::move(m));
        if (!velvet.empty()) out.curves.push_back(std::move(velvet));
    }

    int at(float z) const {
        auto end = tree.nodes.begin() + last;
        return int(std::lower_bound(tree.nodes.begin(), end, z,
                   [](const auto& n, float h) { return n.pos.z < h; }) - tree.nodes.begin());
    }

    // Contiguous runs in the tree share their parent node, but each lateral
    // needs its own starting girth where it emerges from the parent.
    int start(int parent, float width, PartId part, uint8_t order) {
        auto n = tree.nodes[parent];
        return tree.add_node({n.pos, width, parent, bark, part, order, env.age});
    }

    void foundation() {
        float top = .34f * height;
        Vec3 side = cross(up, normalize(lean));
        for (float z = -.42f; ; ) {
            float t = saturate(z / top);
            Vec3 p = up * z + lean * (t * (.71f + .29f * t))
                   + side * (.095f * std::sin(t * 6.8f + phase) * t);
            float w = radius * (1.03f - .15f * t + .25f * std::exp(-3 * std::max(0.f, z))
                                - .44f * smoothstep(.61f, 1.f, t));
            last = tree.add_node({p, w, int(tree.nodes.size()) - 1, bark, trunk, 0, env.age});
            if (z >= top) break;
            z = std::min(top, z + (z < 2.4f ? .009f : .027f));
        }
        ridges(seed.child("bole"), 0, last, tree.nodes[0].radius, 852, 1);

        for (int i = 0; i < root_count; ++i) {
            Seed key = seed.child("buttress", i);
            Rng r(key);
            Vec3 dir = flutes[i], across = cross(up, dir);
            float len = radius * r.range(3.7f, 5.65f);
            float width = radius * r.range(.38f, .60f);
            float bend = r.range(-.23f, .23f);
            int base = start(at(radius * r.range(1.48f, 2.4f)), width, roots, 1);
            int node = base;
            Vec3 origin = tree.nodes[base].pos;
            for (int j = 1; j <= 14; ++j) {
                float t = j / 14.f;
                Vec3 p = origin + len * t * (dir + across * (bend * t + .065f * std::sin(7 * t + i)));
                p.z = origin.z * std::exp(-5.55f * t) - .22f * t * t
                    + radius * (.11f * std::sin(t * 11 + i) + r.range(-.037f, .037f));
                node = tree.add_node({p, width * (1 - .92f * t), node, bark, roots, 1, env.age});
            }
            ridges(key, base, node, width, 190, 14);
            int joint = base + r.range_int(5, 8);
            int fork = start(joint, .34f * width, roots, 2);
            Vec3 p = tree.nodes[joint].pos;
            for (int j = 1; j <= 5; ++j) {
                p += (dir + across * (i % 2 ? 1.f : -1.f)) * (len * .085f);
                p.z += r.range(-.065f, .019f);
                tree.add_node({p, width * (.34f - .057f * j), fork + j - 1, bark, roots, 2, env.age});
            }
            ridges(key.child("fork"), fork, fork + 5, width * .34f, 52, 6);
        }
    }

    void foliage_at(Seed key, Vec3 p, Vec3 dir, bool hanging) {
        Rng r(key);
        float level = saturate((p.z / height - .36f) * 1.56f);
        float damage = .37f * env.wind_damage + env.burn_severity * (1 - .64f * level);
        if (r.chance(damage)) return;
        float vigor = r.range(.78f, 1.19f) * clampf(height / 19, .58f, 1.14f);
        float sun = r.range(.70f, 1.12f) * (.74f + .31f * level);
        InstanceState st;
        st.instance_id = uint32_t(key.value);
        st.tint_scale = Vec3{r.range(.69f, 1.15f), r.range(.92f, 1.14f), r.range(.69f, 1.04f)} * sun;
        st.tint_scale = lerp(st.tint_scale, Vec3{1.16f, r.range(.82f, 1.12f), .74f} * sun, gold);
        int index = r.range_int(0, spray_types - 1);
        Vec3 outward = normalize(Vec3{dir.x, dir.y, 0});
        Vec3 across = up + r.unit_sphere() * .54f;
        if (hanging) {
            index += spray_types;
            dir = -up + outward * r.range(-.16f, .27f) + r.unit_sphere() * .21f;
            across = outward;
        }
        out.instances[index].add(orient(p, dir, across, vigor), st);
    }

    void fine_wood(int first, int end) {
        int parent = -1;
        for (int i = first; i <= end; ++i) {
            auto n = tree.nodes[i];
            n.parent = parent;
            parent = branches.add_node(n);
        }
    }

    void spur(Seed key, int base, Vec3 axis, float width) {
        Rng r(key);
        int first = start(base, width, dead, 2);
        Vec3 p = tree.nodes[base].pos;
        for (int j = 1; j <= 4; ++j) {
            p += (axis + r.unit_sphere() * .24f) * width * (j == 1 ? 3.6f : r.range(.52f, 1.9f));
            auto mat = j == 4 ? mat_id(B::WeatheredTimber) : bark;
            tree.add_node({p, width * (1.28f - .22f * j), first + j - 1, mat, dead, 2, 1});
        }
        fine_wood(first, first + 4);
    }

    void branchlet(Seed key, int parent, Vec3 dir, float len, bool cascade) {
        Rng r(key);
        float width = std::min(tree.nodes[parent].radius * .78f, .019f * len);
        int first = start(parent, width, limbs, 3);
        Vec3 p = tree.nodes[first].pos;
        float droop = (cascade ? .29f : .09f) + .09f * env.snow_load;
        for (int j = 1; j <= 5; ++j) {
            dir = normalize(dir + r.unit_sphere() * .26f - up * droop);
            p += dir * (len / 5);
            tree.add_node({p, lerpf(width, .005f, j / 5.f), first + j - 1, wood, limbs, 3, .32f});
            if (j == 1) continue;
            Seed bud = key.child("shoot", j);
            Vec3 side = normalize(cross(up, dir)) * (j % 2 ? 1.f : -1.f);
            Vec3 fan = dir * .77f + side * r.range(.41f, .98f) + up * r.range(.13f, .73f);
            foliage_at(bud, p, fan, cascade && j > 3);
            if (j == 5 || r.chance(.65f))
                foliage_at(bud.child("opposite"), p, dir - side * .58f + up * .52f, false);
        }
        fine_wood(first, first + 5);
    }

    // Each fork seeks its own patch of light. The convex rise leaves sky
    // between the lower arches even where the upper fans overlap in plan.
    void bough(Seed key, int parent, Vec3 target, bool outer) {
        Rng r(key);
        Vec3 origin = tree.nodes[parent].pos;
        Vec3 delta = target - origin;
        Vec3 across = normalize(cross(up, delta));
        float width = std::min(.79f * tree.nodes[parent].radius, .031f * length(delta));
        int first = start(parent, width, limbs, 2);
        float sweep = r.range(-.21f, .21f);
        float arch = r.range(.09f, .28f);
        for (int j = 1; j <= 8; ++j) {
            float t = j / 8.f;
            Vec3 p = origin + delta * t + length(delta) * std::sin(kPi * t) *
                     (up * arch + across * sweep + r.unit_sphere() * .045f);
            float w = lerpf(width, .014f, t) * (j == 1 ? 1.21f : 1.f);
            tree.add_node({p, w, first + j - 1, bark, limbs, 2, 1 - .62f * t});
        }
        fine_wood(first, first + 8);
        Vec3 outward = normalize(Vec3{delta.x, delta.y, 0});
        for (int j = 3; j <= 8; ++j) {
            Seed fork = key.child("fork", j);
            Rng f(fork);
            bool cascade = outer && j >= 5 && f.chance(.74f);
            float sign = j % 2 ? 1.f : -1.f;
            Vec3 dir = outward * f.range(.18f, .84f) + across * (sign * f.range(.54f, 1.14f))
                     + up * (cascade ? f.range(.20f, .69f) : f.range(.48f, 1.55f));
            float extent = f.range(.062f, .126f) * height * (1.27f - .056f * j);
            branchlet(fork, first + j, normalize(dir), extent, cascade);
            if (j == 8 || f.chance(.28f))
                branchlet(fork.child("tip"), first + j, normalize(outward + f.unit_sphere() * .69f + up * .52f),
                          extent * .82f, outer && j == 8);
        }
    }

    int scaffold(Seed key, int parent, Vec3 dir, bool high) {
        Rng r(key);
        Vec3 origin = tree.nodes[parent].pos;
        Vec3 side = cross(up, dir);
        float width = radius * (high ? r.range(.29f, .355f) : r.range(.34f, .43f));
        int first = start(parent, width * 1.32f, limbs, 1);
        float rise = height * (high ? r.range(.79f, .865f) : r.range(.605f, .72f)) - origin.z;
        float run = reach * (high ? r.range(.09f, .21f) : r.range(.53f, .72f));
        float bend = r.range(-.14f, .14f);
        float turn = r.range(0, kTwoPi);
        for (int j = 1; j <= 12; ++j) {
            float t = j / 12.f;
            float arc = std::sin(kPi * t);
            float sweep = bend * t + .069f * std::sin(7.5f * t + turn) * arc;
            float reach_t = t * (.62f + .38f * t) + .052f * arc * std::sin(9 * t + turn);
            Vec3 p = origin + dir * (run * reach_t) + side * (reach * sweep)
                   + up * (rise * (t + (high ? .029f : .115f) * arc))
                   + r.unit_sphere() * (.016f * height * arc);
            float w = width * (1 - .82f * std::pow(t, 1.36f)) * r.range(.95f, 1.06f);
            w *= 1 + .32f * std::exp(-11 * t);
            tree.add_node({p, w, first + j - 1, bark, limbs, 1, 1 - .64f * t});
        }
        ridges(key, first, first + 12, width * 1.32f, 90, 13);
        spur(key.child("spur"), first + 3, normalize(dir + side * 1.12f + up * .37f), width * .24f);
        for (int j = 5; j <= 12; ++j) {
            Seed fork = key.child("bough", j);
            Rng f(fork);
            float sign = j % 2 ? 1.f : -1.f;
            bool inward = !high && (j == 7 || j == 10);
            float extension = high ? f.range(.08f, .54f) : inward ? f.range(.12f, .32f)
                                      : f.range(.58f, .82f) + .012f * (j - 9);
            float level = high ? f.range(.752f, .909f) : inward ? f.range(.72f, .85f)
                                 : f.range(.54f, .69f) + .013f * (j - 7);
            float lateral = sign * (high ? f.range(.03f, .29f) : f.range(.09f, .345f));
            Vec3 target = lean + (dir * extension + side * lateral) * reach + up * (height * level);
            bough(fork, first + j, target, !high && !inward && level < .69f);
        }
        return first;
    }

    void crown() {
        std::array<int, 6> forks;
        for (int i = 0; i < int(forks.size()); ++i) {
            Seed key = seed.child("scaffold", i);
            Rng r(key);
            float z = height * (.21f + .025f * i + r.range(-.006f, .006f));
            Vec3 dir = radial(phase + i * golden_angle + r.range(-.24f, .24f));
            forks[i] = scaffold(key, at(z), dir, false);
        }
        // A continuation of the bole and two competing uprights borne on
        // separate scaffolds support the high central crown.
        scaffold(seed.child("leader"), last, radial(phase + 1.04f), true);
        scaffold(seed.child("leader", 1), forks[0] + 4, radial(phase + 3.3f), true);
        scaffold(seed.child("leader", 2), forks[4] + 3, radial(phase + 5.16f), true);
        spur(seed.child("scar"), at(height * .18f), radial(phase + 2.9f), radius * .18f);
        TubeMeshOptions opts;
        opts.radial_segments_base = 17;
        opts.radial_segments_min = 5;
        opts.subdivisions_per_segment = 2;
        opts.bark_ridge_depth = .084f;
        opts.bark_ridge_freq = 8;
        auto m = geom_ops::mesh_tube_graph(branches, opts, seed.child("twigs"));
        m.name = "Secondary boughs and branchlets";
        m.uvs = {};
        m.tangents = {};
        out.meshes.push_back(std::move(m));
    }

    void ground() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = height * .49f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.accent_material = h.ground_material;
        h.accent_radius = std::min(9.f, .98f * reach);
        h.grass_density = .41f;
        float extent = radius * 7;
        Vec3 offset = Rng(seed.child("ground")).unit_sphere() * 5;
        auto surface = [&](Vec3 p) {
            p.z = 0;
            float edge = length(p) / extent + .21f * gradient_noise(p * 1.7f + offset);
            float mound = .041f + .054f * fbm(p * 2 + offset, 4) + .015f * gradient_noise(p * 21);
            p.z = lerpf(mound, -.042f, smoothstep(.52f, .97f, edge));
            return p;
        };
        Mesh m;
        m.name = "Root humus";
        m.default_part = soil;
        m.default_material = loam;
        constexpr int grid = 194;
        for (int j = 0; j <= grid; ++j)
            for (int i = 0; i <= grid; ++i) {
                Vec3 p = surface({extent * (2.f * i / grid - 1), extent * (2.f * j / grid - 1), 0});
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.color_jitter = clampf(2.6f * fbm(p * 8, 3), -1, 1);
                m.attrs.push_back(a);
                uint32_t k = m.positions.size();
                m.positions.push_back(p);
                if (i && j)
                    m.indices.insert(m.indices.end(), {k - grid - 2, k - grid - 1, k, k, k - 1, k - grid - 2});
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        auto stems = strands("Fallen twigs", wood, litter, Type::RoundBSpline);
        auto meadow = out.custom_materials.get(mat_id(B::LiveGrass));
        meadow.name = "Shade grass";
        meadow.reflectance = Spectrum12::from_rgb_and_nir({.048f, .082f, .015f}, .51f);
        meadow.transmittance = Spectrum12::from_rgb_and_nir({.027f, .048f, .009f}, .36f);
        meadow.coat_roughness = .78f;
        meadow.coat_weight = .01f;
        meadow.roughness = .75f;
        auto green = strands("Wild grass", out.custom_materials.register_material(meadow), grass);
        auto straw = strands("Senescent grass", dry, grass);
        for (int i = 0; i < 420; ++i) {
            Seed key = seed.child("duff", i);
            Rng r(key);
            Vec3 p = surface(radial(kTwoPi * r.uniform()) * r.range(radius * 1.26f, extent * 1.16f));
            Vec3 dir = radial(r.uniform() * kTwoPi);
            if (i % 3) {
                float w = r.range(.0016f, .0067f);
                Vec3 step = dir * r.range(.038f, .165f);
                auto tip = [&](Vec3 v) { return surface(v) + up * w; };
                stems.add_strand({p, tip(p + step), tip(p + step * 2 + r.unit_sphere() * .032f),
                                  tip(p + step * 3)}, {w, w * .88f, w * .64f, w * .22f}, r.range(-1, 1));
                continue;
            }
            float tall = r.range(.075f, .24f);
            for (int j = 0; j < 23; ++j) {
                Rng b(key.child("blade", j));
                Vec3 lean_dir = radial(b.uniform() * kTwoPi);
                Vec3 foot = surface(p + lean_dir * b.range(0, .065f)) - up * .018f;
                float len = tall * b.range(.46f, 1.27f);
                Vec3 spread = (dir * .18f + lean_dir * b.range(.24f, .96f)) * len;
                float w = b.range(.0012f, .0039f);
                auto& set = b.chance(.22f + .43f * gold) ? straw : green;
                set.add_strand({foot, foot + spread * .22f + up * (.6f * len),
                               foot + spread + up * (len - .47f * length(spread))},
                               {w, w * .76f, .00009f}, b.range(-1, .32f));
            }
        }
        out.curves.push_back(std::move(stems));
        out.curves.push_back(std::move(green));
        out.curves.push_back(std::move(straw));

        uint32_t drift = out.prototypes.size();
        for (int i = 0; i < 4; ++i) {
            Seed key = seed.child("leaf fall", i);
            Prototype p;
            p.name = "Curled leaf litter";
            Mesh cast;
            cast.name = p.name;
            cast.default_part = litter;
            cast.double_sided = true;
            auto veins = strands("Dry petioles", fallen, litter);
            for (int j = 0; j < 8; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk() * .14f;
                Vec3 base{d.x, d.y, r.range(-.004f, .005f)};
                MaterialId mat = r.chance(.22f + .52f * gold) ? (gold > .5f ? light : dry) : fallen;
                blade(cast, veins, key.child(j), base, radial(r.uniform() * kTwoPi), up,
                      r.range(.074f, .124f), j % 2 ? 1.f : -1.f, mat, true);
            }
            geom_ops::compute_normals(cast);
            p.meshes.push_back(std::move(cast));
            p.curves.push_back(std::move(veins));
            prototype(std::move(p));
        }
        for (int i = 0; i < int(500 + 960 * gold); ++i) {
            Seed key = seed.child("drift", i);
            Rng r(key);
            float dist = radius + (reach - radius) * std::pow(r.uniform(), 1.36f);
            Vec3 p = surface(radial(r.uniform() * kTwoPi) * dist);
            p.z = std::max(0.f, p.z) + .001f;
            InstanceState st;
            st.instance_id = uint32_t(key.value);
            st.tint_scale = Vec3(r.range(.43f, 1.12f));
            out.instances[drift + i % 4].add(orient(p, up, radial(kTwoPi * r.uniform()), r.range(.74f, 1.18f)), st);
        }
    }

    void grow() {
        for (bool hanging : {false, true})
            for (int i = 0; i < spray_types; ++i) spray(i, hanging);
        foundation();
        crown();
        ground();
        // Each sweep begins with a collar of its own radius at a shared
        // joint. Keep only one node for that joint in the structural graph.
        std::vector<int> remap;
        TubeGraph skeleton;
        skeleton.name = tree.name;
        for (auto n : tree.nodes) {
            if (n.parent >= 0) n.parent = remap[n.parent];
            bool joint = n.parent >= 0 && length_sq(n.pos - skeleton.nodes[n.parent].pos) < 1e-12f;
            remap.push_back(joint ? n.parent : skeleton.add_node(n));
        }
        out.skeletons.push_back(std::move(skeleton));
        auto compact = [](auto& geometry) {
            for (auto& c : geometry.curves) {
                c.vertices.shrink_to_fit();
                c.indices.shrink_to_fit();
                c.vertex_v.shrink_to_fit();
                c.vertex_tints.shrink_to_fit();
            }
            for (auto& m : geometry.meshes) {
                m.positions.shrink_to_fit();
                m.normals.shrink_to_fit();
                m.tangents.shrink_to_fit();
                m.uvs.shrink_to_fit();
                m.attrs.shrink_to_fit();
                m.indices.shrink_to_fit();
                m.face_materials.shrink_to_fit();
                m.face_parts.shrink_to_fit();
                m.vertex_albedo.shrink_to_fit();
            }
        };
        compact(out);
        for (auto& p : out.prototypes) compact(p);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 460 * kPi * radius * radius * height * .42;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "american_elm";
    out.category = "vegetation.tree";
    Elm(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("american_elm", "vegetation.tree", "Mature American elm (Ulmus americana)", generate)
