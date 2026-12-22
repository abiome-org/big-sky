#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;

constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// -- Fractured solids ---------------------------------------------------

// Convex solid bounded by cleavage planes. Faces keep their own vertices so
// arrises stay crisp, while displacement depends only on position and leaves
// no cracks between them.
struct Solid {
    struct Plane {
        Vec3 n;
        float d;
    };
    std::vector<std::vector<Vec3>> faces;
    std::vector<Plane> planes;

    explicit Solid(Vec3 h) {
        for (int axis = 0; axis < 3; ++axis)
            for (float side : {-1.f, 1.f}) {
                Vec3 n;
                n[axis] = side;
                Vec3 u, v;
                u[(axis + 1) % 3] = h[(axis + 1) % 3];
                v[(axis + 2) % 3] = h[(axis + 2) % 3] * side;
                Vec3 c = n * h[axis];
                faces.push_back({c - u - v, c + u - v, c + u + v, c - u + v});
                planes.push_back({n, h[axis]});
            }
    }

    void clip(Vec3 normal, float d) {
        Vec3 n = normalize(normal);
        std::vector<Vec3> cap;
        std::vector<std::vector<Vec3>> kept;
        for (const auto& face : faces) {
            std::vector<Vec3> poly;
            for (size_t i = 0; i < face.size(); ++i) {
                Vec3 a = face[i], b = face[(i + 1) % face.size()];
                float da = dot(n, a) - d, db = dot(n, b) - d;
                if (da <= 0) poly.push_back(a);
                if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                    // Both faces sharing the edge must cut it at the same bits.
                    bool swap = std::array{a.x, a.y, a.z} > std::array{b.x, b.y, b.z};
                    Vec3 lo = swap ? b : a, hi = swap ? a : b;
                    float dl = swap ? db : da, dh = swap ? da : db;
                    Vec3 p = lerp(lo, hi, dl / (dl - dh));
                    poly.push_back(p);
                    cap.push_back(p);
                }
            }
            if (poly.size() >= 3) kept.push_back(std::move(poly));
        }
        if (cap.size() < 3) return;
        std::vector<Vec3> ring;
        for (Vec3 p : cap)
            if (std::none_of(ring.begin(), ring.end(), [&](Vec3 q) { return length_sq(p - q) < 1e-10f; }))
                ring.push_back(p);
        if (ring.size() < 3) return;
        Vec3 mid;
        for (Vec3 p : ring) mid += p / float(ring.size());
        Basis b = Basis::from_normal(n);
        auto angle = [&](Vec3 p) { return std::atan2(dot(p - mid, b.bitangent), dot(p - mid, b.tangent)); };
        std::vector<std::pair<float, Vec3>> keyed;
        keyed.reserve(ring.size());
        for (Vec3 p : ring) {
            float a = angle(p);
            keyed.push_back({std::isfinite(a) ? a : 0.f, p});
        }
        std::sort(keyed.begin(), keyed.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
        ring.clear();
        for (const auto& kv : keyed) ring.push_back(kv.second);
        kept.push_back(std::move(ring));
        faces = std::move(kept);
        planes.push_back({n, d});
    }

    // Arris wear: distance to the second-nearest plane tells edges from faces.
    Vec3 worn(Vec3 p, float bevel) const {
        Vec3 pull;
        float weight = 0;
        for (const auto& q : planes) {
            float w = smoothstep(-bevel, 0, dot(q.n, p) - q.d);
            pull += q.n * w;
            weight += w;
        }
        return weight > 1 ? p - normalize(pull) * (bevel * .42f * std::min(weight - 1, 1.6f)) : p;
    }

    Mesh mesh(float spacing, float bevel, float rough, Vec3 offset, MaterialId mat, PartId part) const {
        Mesh out;
        out.default_material = mat;
        out.default_part = part;
        for (const auto& face : faces) {
            Mesh m;
            m.default_material = mat;
            m.default_part = part;
            Vec3 mid;
            for (Vec3 p : face) mid += p / float(face.size());
            m.positions = face;
            m.positions.push_back(mid);
            std::unordered_map<uint64_t, uint32_t> edges;
            auto split = [&](auto&& self, uint32_t a, uint32_t b, uint32_t c) -> void {
                float ab = length_sq(m.positions[a] - m.positions[b]);
                float bc = length_sq(m.positions[b] - m.positions[c]);
                float ca = length_sq(m.positions[c] - m.positions[a]);
                if (std::max({ab, bc, ca}) <= spacing * spacing) {
                    m.indices.insert(m.indices.end(), {a, b, c});
                    return;
                }
                if (bc >= ab && bc >= ca) {
                    uint32_t t = a;
                    a = b, b = c, c = t;
                } else if (ca > ab) {
                    uint32_t t = c;
                    c = b, b = a, a = t;
                }
                uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
                auto [it, fresh] = edges.try_emplace(key, uint32_t(m.positions.size()));
                if (fresh) m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
                uint32_t k = it->second;
                self(self, a, k, c);
                self(self, k, b, c);
            };
            uint32_t n = uint32_t(face.size());
            for (uint32_t i = 0; i < n; ++i) split(split, i, (i + 1) % n, n);
            for (Vec3& p : m.positions) {
                Vec3 q = p + offset;
                float chip = 1 + 1.4f * gradient_noise(q * (.55f / std::max(.02f, bevel)));
                p = worn(p, bevel * std::max(.15f, chip));
                Vec3 warp{fbm(q * 2.1f, 4), fbm(q * 2.1f + Vec3(17), 4), fbm(q * 2.1f + Vec3(41), 4)};
                p += warp * rough;
            }
            geom_ops::compute_normals(m);
            for (Vec3 p : m.positions) m.uvs.push_back({p.x, p.y});
            geom_ops::append_mesh(out, m);
        }
        return out;
    }
};

Solid joint_block(Seed key, Vec3 half, int spalls) {
    Rng r(key);
    Solid s(half);
    for (int i = 0; i < spalls; ++i) {
        Vec3 n = r.unit_sphere();
        Vec3 scaled{n.x / half.x, n.y / half.y, n.z / half.z};
        Vec3 dir = normalize(scaled);
        float support = std::abs(dir.x) * half.x + std::abs(dir.y) * half.y + std::abs(dir.z) * half.z;
        s.clip(dir, support * r.range(.5f, .8f));
    }
    return s;
}

// -- Debris cone --------------------------------------------------------

struct Cone {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId deposit_part = out.register_part("Avalanche deposit", "snow.avalanche");
    PartId clod_part = out.register_part("Compressed snow clods", "snow.debris");
    PartId ball_part = out.register_part("Rolled snowballs", "snow.debris");
    PartId trunk_part = out.register_part("Snapped conifer trunks", "vegetation.deadwood");
    PartId splinter_part = out.register_part("Splintered sapwood", "vegetation.deadwood");
    PartId bough_part = out.register_part("Torn conifer boughs", "vegetation.branch");
    PartId rock_part = out.register_part("Entrained rock", "geology.talus");
    MaterialId snow, bark, wood, twig, needle, stone;
    float half_length, half_width, height, dirt, timber;
    Vec3 shift;

    Cone(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        half_length = .5f * clampf(params.get_float("length", 18), 6, 60);
        half_width = .5f * clampf(params.get_float("width", 12), 4, 40);
        height = clampf(params.get_float("height", 3.2f), .8f, 10) * (.95f + .2f * env.snow_load);
        float ripened = smoothstep(.2f, .5f, env.season) * (1 - smoothstep(.62f, .85f, env.season));
        // Melt lowers the snow and leaves its dirt behind on the surface.
        dirt = clampf(params.get_float("dirt", .36f + .3f * env.weathering + .2f * ripened), 0, 1.2f);
        timber = clampf(params.get_float("timber", .8f + .5f * env.wind_damage), 0, 3);
        shift = Rng(seed.child("habit")).unit_sphere() * 39;
        materials();
        auto& h = out.terrain_hint;
        h.patch_radius = 30;
        h.slope_deg = 0;
        h.relief_amplitude = .06f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = half_length * .9f;
        h.scatter_grass = false;
        h.preferred_target_z = .4f * height;
        h.preferred_camera_dist = 1.6f * half_length;
    }

    void materials() {
        auto& lib = out.custom_materials;
        PhysicalMaterial s;
        s.name = "Pressure-hardened avalanche snow";
        s.micro_detail = D::SnowSparkle;
        // Sintered and wetted by friction: coarser grained than a fresh pack.
        s.reflectance = Spectrum12({.8f, .81f, .81f, .805f, .795f, .78f, .762f, .742f, .72f, .688f, .638f, .47f});
        s.roughness = .8f;
        s.ior = 1.31f;
        s.bump_strength = .45f;
        s.bump_scale = 75;
        s.subsurface = .68f;
        s.weathering_tint = {.42f, .37f, .31f};
        s.moisture_darkening = .14f;
        s.thermal_emissivity = .98f;
        s.density_kg_m3 = 520;
        s.specific_heat_j_kgk = 2090;
        snow = lib.register_material(s);

        auto b = lib.get(mat_id(B::PonderosaBarkOuter));
        b.name = "Subalpine fir bark";
        b.reflectance = Spectrum12::from_rgb_and_nir({.118f, .096f, .078f}, .21f);
        bark = lib.register_material(b);
        auto w = lib.get(mat_id(B::PonderosaSapwood));
        w.name = "Freshly torn sapwood";
        w.reflectance = Spectrum12::from_rgb_and_nir({.47f, .325f, .175f}, .55f);
        wood = lib.register_material(w);
        b.name = "Snapped twig";
        b.reflectance = Spectrum12::from_rgb_and_nir({.092f, .066f, .046f}, .2f);
        twig = lib.register_material(b);
        auto n = lib.get(mat_id(B::PonderosaNeedleLive));
        n.name = "Torn fir needle";
        n.reflectance = Spectrum12({.024f, .027f, .031f, .05f, .071f, .047f, .034f, .026f, .18f, .36f, .4f, .35f});
        needle = lib.register_material(n);

        auto g = lib.get(mat_id(B::SierraGranite));
        g.name = "Chute rock";
        g.reflectance = Spectrum12::from_rgb_and_nir({.142f, .128f, .112f}, .18f);
        g.weathering_tint = {.06f, .052f, .042f};
        stone = lib.register_material(g);
    }

    // -- Deposit --------------------------------------------------------

    // The flow enters at -X and spreads downslope toward +X. Positive inside
    // the lobate margin, reaching one on the axis.
    float inside(Vec3 p) const {
        float u = .5f + .5f * p.x / half_length;
        float axis = .1f * std::sin(3.2f * u + .7f);
        float v = p.y / half_width - axis;
        float spread = lerpf(.36f, .84f, smoothstep(.02f, .6f, u));
        float nose = std::max(0.f, (u - .5f) / .46f), tail = std::max(0.f, (.16f - u) / .17f);
        float r = std::sqrt(square(v / spread) + nose * nose + tail * tail);
        // Fingers push ahead where the flow stayed dense longest.
        float lobes = .3f * fbm(p * .34f + shift, 3) + .13f * fbm(p * 1.15f + shift, 3);
        float edge = std::max(std::abs(p.x) / half_length, std::abs(p.y) / half_width);
        return std::min(1 - r + lobes, 4 * (.965f - edge));
    }
    static float square(float x) { return x * x; }

    float surface(Vec3 p) const {
        float e = inside(p);
        if (e <= 0) return .8f * e;
        float u = .5f + .5f * p.x / half_length, v = p.y / half_width;
        float front = std::pow(smoothstep(0, .42f, e + .02f), .72f);
        float crest = .44f + .56f * std::exp(-square((u - .42f) / .3f)) * std::exp(-square(v / .5f));
        // Shear planes leave long levees, crossed by compression waves that
        // piled up when the front stopped.
        float levee = ridged_fbm(Vec3{p.x * .11f, p.y * .55f, 3} + shift, 3) - .5f;
        float wave = fbm(Vec3{p.x * .62f + .3f * fbm(p * .5f, 2), p.y * .2f, 9} + shift, 3);
        float mound = fbm(p * .75f + shift, 4);
        float z = height * front * crest * .86f;
        z += smoothstep(.02f, .3f, e) * height * (.15f * levee + .2f * wave + .16f * mound);
        z += smoothstep(0, .12f, e) * (.13f * fbm(p * 2.6f + shift, 3) + .06f * gradient_noise(p * 6.5f));
        return std::max(z, .05f * std::min(1.f, e * 12));
    }

    // Earth is dragged down in streaks parallel to the flow.
    float smear(Vec3 p) const {
        Vec3 q{p.x * .16f, p.y * .82f + .3f * fbm(p * .4f + shift, 2), p.z * .5f};
        float streak = fbm(q + shift + Vec3(5), 4);
        float patch = fbm(p * .5f + shift + Vec3(11), 3), fleck = gradient_noise(p * 7);
        float margin = .2f * (1 - smoothstep(0, .3f, inside(p)));
        return saturate(smoothstep(.27f, -.27f, .43f - dirt * .55f - 1.15f * streak - .4f * patch - margin -
                                                     .12f * fleck));
    }

    static Vec3 stained(float g) { return lerp({.775f, .787f, .795f}, {.142f, .098f, .064f}, g); }
    static float stained_nir(float g) { return lerpf(.655f, .185f, g); }

    void deposit() {
        float step = .055f * std::max(1.f, half_length / 9);
        int nx = int(2 * half_length / step), ny = int(2 * half_width / step);
        Mesh m;
        m.name = "Deposit surface";
        m.default_material = snow;
        m.default_part = deposit_part;
        std::vector<int> ids(size_t(nx + 1) * (ny + 1), -1);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{-half_length + step * i, -half_width + step * j, 0};
                p.z = surface(p);
                if (p.z < -.22f) continue;
                ids[size_t(j) * (nx + 1) + i] = int(m.positions.size());
                float g = smear(p);
                m.positions.push_back(p);
                // Fines collect in the gaps between clods.
                g = saturate(g + .2f * dirt);
                m.vertex_albedo.emplace_back(stained(g), stained_nir(g));
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                size_t k = size_t(j) * (nx + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + nx + 1], c = ids[k + nx + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0) continue;
                for (int v : {a, b, c, a, c, d}) m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        // Crushed grains between the clods never form a glassy sheet.
        for (size_t i = 0; i < m.normals.size(); ++i) {
            Vec3 f = Rng(seed.child("facet", i)).unit_sphere();
            m.normals[i] = normalize(m.normals[i] + f * .22f);
        }
        out.meshes.push_back(std::move(m));
    }

    void clods() {
        constexpr int sharp = 9, round = 5, variants = sharp + round;
        std::array<InstanceGroup, variants> coarse, fine;
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("clod shape", v));
            bool ball = v >= sharp;
            float hy = ball ? r.range(.88f, .98f) : r.range(.72f, .98f);
            float hz = ball ? r.range(.84f, .96f) : r.range(.6f, .92f);
            // Compressed snow parts into stubby blocks. It has no cleavage to
            // split along, so corners are lost evenly in every direction.
            Solid s({1, hy, hz});
            int spalls = ball ? 34 : 11;
            for (int k = 0; k < spalls; ++k) {
                Vec3 n = r.unit_sphere();
                float reach = ball ? r.range(.84f, .95f) : r.range(.78f, 1.04f);
                s.clip(n, reach * std::sqrt(square(n.x) + square(n.y * hy) + square(n.z * hz)));
            }
            for (bool detail : {true, false}) {
                Prototype p;
                p.name = (ball ? "Snowball " : "Snow clod ") + std::to_string(v) + (detail ? "" : " small");
                Mesh m = s.mesh(detail ? .2f : .6f, ball ? .3f : .2f, detail ? .15f : .1f, shift + Vec3(float(v) * 2),
                                snow, ball ? ball_part : clod_part);
                // Broken grain clusters roughen every face.
                for (Vec3& q : m.positions) q += normalize(q) * (.05f * gradient_noise(q * 5.5f + shift) + .09f * fbm(q * 1.8f + shift, 3));
                p.meshes.push_back(std::move(m));
                (detail ? coarse : fine)[v].prototype_index = out.add_prototype(std::move(p));
            }
        }
        struct Class {
            int count;
            float lo, hi, power;
        };
        float area = half_length * half_width / 54;
        const std::array<Class, 3> sizes{{{int(620 * area), 0.15f, .37f, 2.2f},
                                          {int(6800 * area), 0.07f, .15f, 1.5f},
                                          {int(14000 * area), .022f, .075f, 1.3f}}};
        for (size_t c = 0; c < sizes.size(); ++c)
            for (int i = 0; i < sizes[c].count; ++i) {
                Rng r(seed.child("clod", (c + 1) * 1000003 + i));
                float x = r.range(-1, 1), y = r.range(-1, 1);
                Vec3 p{x * half_length, y * half_width, 0};
                float e = inside(p), size = lerpf(sizes[c].lo, sizes[c].hi, std::pow(r.uniform(), sizes[c].power));
                // Big blocks ride to the top and the nose. A few outrun it.
                float want = e > 0 ? (c ? 1 : .45f + .6f * smoothstep(-.1f, .8f, x)) : .32f * std::exp(e * 11);
                if (!r.chance(want)) continue;
                if (std::abs(p.x) + size > half_length || std::abs(p.y) + size > half_width) continue;
                float z = surface(p), sink = e > 0 ? r.range(-.18f, .5f) : r.range(.4f, .75f);
                p.z = std::max(0.f, z) + size * sink;
                float turn = r.uniform() * kTwoPi, tip = r.range(-1.1f, 1.1f), roll = r.range(-1.1f, 1.1f);
                float g = saturate(smear(p) * r.range(.35f, 1.1f) + (r.chance(.09f) ? r.range(.1f, .5f) : 0));
                Vec3 base = stained(0), tone = stained(g) * r.range(.9f, 1.06f);
                InstanceState st;
                st.tint_scale = tone / base;
                st.nir_scale = stained_nir(g) / stained_nir(0);
                int v = r.chance(e > 0 ? .24f : .65f) ? sharp + r.range_int(0, round - 1) : r.range_int(0, sharp - 1);
                (c == 2 ? fine : coarse)[v].add(Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::rotation_x(tip) *
                                                    Mat4::rotation_y(roll) * Mat4::scale(size),
                                                st);
            }
        for (auto* set : {&coarse, &fine})
            for (auto& g : *set)
                if (g.count()) out.instances.push_back(std::move(g));
    }

    // -- Timber ---------------------------------------------------------

    void trunks() {
        Mesh shards;
        shards.name = "Splintered breaks";
        shards.default_material = wood;
        shards.default_part = splinter_part;
        int count = int(std::round(12 * timber));
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("trunk", i);
            Rng r(key);
            float length_m = r.range(2.2f, 6.2f), butt = r.range(.1f, .22f) * (.75f + .08f * length_m);
            Vec3 p;
            for (int tries = 0; tries < 24; ++tries) {
                float x = r.range(-.62f, .82f), y = r.range(-.66f, .66f);
                p = {x * half_length, y * half_width, 0};
                if (inside(p) > .14f) break;
            }
            // Logs swing broadside near the nose and trail elsewhere.
            float heading = r.normal(0, .5f) + (p.x > .35f * half_length ? 1.15f : .1f);
            Vec3 dir = radial(heading), side = cross(up, dir);
            Vec3 a = p - dir * (.5f * length_m), b = p + dir * (.5f * length_m);
            float za = std::max(.05f, surface(a)), zb = std::max(.05f, surface(b)), zm = surface(p);
            float bias = std::max(0.f, zm - .5f * (za + zb));
            float jut = r.chance(.4f) ? r.range(.3f, 1.1f) : r.range(-.1f, .2f);
            a.z = za + .8f * bias + butt * r.range(.7f, 1.5f) - .2f * jut;
            b.z = zb + .8f * bias + butt * r.range(.7f, 1.5f) + jut;
            TubeGraph g;
            g.name = "Broken trunk " + std::to_string(i);
            constexpr int segments = 11;
            float bow = r.range(-.08f, .08f);
            std::vector<Vec3> axis;
            for (int k = 0; k <= segments; ++k) {
                float t = float(k) / segments;
                Vec3 q = lerp(a, b, t) + side * (bow * std::sin(kPi * t) + .018f * gradient_noise(Vec3{t * 6, float(i), 1}));
                axis.push_back(q);
                TubeGraph::Node n;
                n.pos = q;
                n.radius = butt * (1 - .52f * t);
                n.parent = k - 1;
                n.material = bark;
                n.part = trunk_part;
                n.age = .7f;
                g.add_node(n);
            }
            int stubs = int(length_m * r.range(3, 5.5f));
            for (int k = 0; k < stubs; ++k) {
                Rng q(key.child("stub", k));
                int at = q.range_int(1, segments - 1);
                float turn = q.uniform() * kTwoPi, reach = q.range(.08f, .55f), thick = q.range(.008f, .022f);
                Vec3 out_dir = normalize(side * std::cos(turn) + cross(dir, side) * std::sin(turn) + dir * .5f);
                int parent = at;
                for (int s = 1; s <= 3; ++s) {
                    TubeGraph::Node n;
                    n.pos = axis[at] + out_dir * (reach * s / 3 + g.nodes[at].radius * .8f) -
                            up * (.05f * reach * s * s / 9);
                    n.radius = thick * (1 - .22f * s);
                    n.parent = parent;
                    n.material = bark;
                    n.part = trunk_part;
                    n.order = 1;
                    parent = g.add_node(n);
                }
            }
            TubeMeshOptions o;
            o.radial_segments_base = 18;
            o.radial_segments_min = 5;
            o.subdivisions_per_segment = 4;
            o.bark_ridge_depth = .06f;
            o.bark_ridge_freq = 13;
            Mesh m = geom_ops::mesh_tube_graph(g, o, key.child("bark"));
            // Bark is scoured off in long strips on the upstream side.
            m.face_materials.resize(m.triangle_count(), bark);
            for (size_t f = 0; f < m.triangle_count(); ++f) {
                Vec3 c = m.positions[m.indices[3 * f]];
                Vec3 local{dot(c, dir) * .8f, dot(c, side) * 9, c.z * 9};
                if (fbm(local + shift + Vec3(float(i)), 3) > .2f) m.face_materials[f] = wood;
            }
            out.meshes.push_back(std::move(m));

            for (int end = 0; end < 2; ++end) {
                Vec3 tip = end ? axis.back() : axis.front();
                Vec3 away = normalize(end ? axis.back() - axis[segments - 1] : axis.front() - axis[1]);
                float rad = end ? butt * .48f : butt;
                Basis frame = Basis::from_normal(away);
                int fibres = 11 + int(rad * 60);
                for (int k = 0; k < fibres; ++k) {
                    Rng q(key.child("splinter", end * 512 + k));
                    float turn = q.uniform() * kTwoPi, from_axis = rad * .8f * std::sqrt(q.uniform());
                    float len = rad * q.range(.7f, 3.2f), wx = rad * q.range(.08f, .24f), wy = rad * q.range(.04f, .11f);
                    Solid s({wx, wy, len});
                    for (float sx : {-1.f, 1.f}) {
                        float slope = q.range(.06f, .22f) * wx / (.1f * rad);
                        s.clip({sx, 0, slope * .5f}, wx * .7f);
                        s.clip({0, sx, slope * .3f}, wy * .8f);
                    }
                    Mesh shard = s.mesh(.09f, .004f, .006f, shift + Vec3(float(k)), wood, splinter_part);
                    float flare = q.range(-.05f, .32f), spin = q.uniform() * kPi;
                    Vec3 off = frame.tangent * std::cos(turn) + frame.bitangent * std::sin(turn);
                    Vec3 z = normalize(away + off * flare), x = normalize(cross(Vec3{.31f, .52f, .8f}, z));
                    Mat4 xf = Mat4::from_basis(x, cross(z, x), z, tip + off * from_axis + z * (len * .32f));
                    geom_ops::append_mesh(shards, shard, xf * Mat4::rotation_z(spin));
                }
            }
        }
        if (!shards.empty()) out.meshes.push_back(std::move(shards));
    }

    void boughs() {
        constexpr int variants = 6;
        std::array<InstanceGroup, variants> torn, bare;
        for (int v = 0; v < variants; ++v)
            for (bool green : {true, false}) {
                Seed key = seed.child(green ? "bough" : "stick", v);
                Rng r(key);
                Prototype p;
                p.name = (green ? "Fir bough " : "Bare branch ") + std::to_string(v);
                CurveSet stems, leaves;
                stems.name = "Broken stems";
                stems.type = CurveSet::CurveType::RoundBSpline;
                stems.material = twig;
                stems.part = leaves.part = bough_part;
                leaves.name = "Needles";
                leaves.material = needle;
                auto grow = [&](auto&& self, Seed s, Vec3 base, Vec3 dir, float len, float thick, int order) -> void {
                    Rng q(s);
                    constexpr int n = 7;
                    std::vector<Vec3> pts;
                    std::vector<float> w;
                    Vec3 bend = q.unit_sphere() * .32f;
                    for (int k = 0; k < n; ++k) {
                        float t = k / float(n - 1);
                        pts.push_back(base + dir * (len * t) + bend * (len * t * t * .5f));
                        w.push_back(thick * (1 - .62f * t));
                    }
                    stems.add_strand(pts, w, q.range(-.5f, .5f));
                    if (order < 2) {
                        int sides = order ? 5 : 9;
                        float plane = q.range(-.3f, .3f);
                        for (int k = 0; k < sides; ++k) {
                            float t = q.range(.18f, .95f), turn = q.range(.6f, 1.05f) * (k % 2 ? 1 : -1);
                            if (q.chance(green ? .14f : .45f)) continue;
                            int at = std::min(n - 2, int(t * (n - 1)));
                            Vec3 axis = normalize(up + cross(dir, up) * plane);
                            Vec3 d = Mat4::rotation_axis(axis, turn).transform_vector(dir);
                            float droop = q.range(-.12f, .12f), share = q.range(.3f, .55f) * (1.15f - .6f * t);
                            self(self, s.child("side", k), pts[at], normalize(d + up * droop), len * share, thick * .45f,
                                 order + 1);
                        }
                    }
                    if (!green || !order) return;
                    int count = int(len * 520);
                    for (int k = 0; k < count; ++k) {
                        float t = q.uniform(), turn = q.uniform() * kTwoPi, l = q.range(.013f, .024f);
                        float at = t * (n - 1);
                        int j = std::min(n - 2, int(at));
                        Vec3 b = lerp(pts[j], pts[j + 1], at - j);
                        Basis f = Basis::from_normal(dir);
                        Vec3 d = normalize(f.tangent * std::cos(turn) + f.bitangent * std::sin(turn) + dir * .7f);
                        leaves.add_strand({b, b + d * l}, {.0011f, .0005f}, q.range(-.7f, .7f));
                    }
                };
                float len = green ? r.range(.55f, 1) : r.range(.5f, 1.3f);
                grow(grow, key.child("axis"), {-.5f * len, 0, 0}, normalize(Vec3{1, 0, .06f}), len,
                     r.range(.007f, .015f), 0);
                p.curves.push_back(std::move(stems));
                if (!leaves.empty()) p.curves.push_back(std::move(leaves));
                (green ? torn : bare)[v].prototype_index = out.add_prototype(std::move(p));
            }
        int count = int(460 * timber * half_length * half_width / 54);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("litter", i));
            float x = r.range(-.95f, .95f), y = r.range(-.95f, .95f);
            Vec3 p{x * half_length, y * half_width, 0};
            // Wood floats up and rafts together in tangles.
            float mat = fbm(p * .42f + shift + Vec3(23), 3);
            if (inside(p) < .02f || !r.chance(smoothstep(-.2f, .32f, mat))) continue;
            p.z = surface(p) + r.range(.08f, .24f);
            float turn = r.normal(.2f, 1), pitch = r.range(-.5f, .35f), roll = r.range(-1.2f, 1.2f);
            float size = r.range(.8f, 1.9f);
            auto& set = r.chance(.6f) ? torn : bare;
            set[r.range_int(0, variants - 1)].add(Mat4::translation(p) * Mat4::rotation_z(turn) *
                                                  Mat4::rotation_y(pitch) * Mat4::rotation_x(roll) * Mat4::scale(size));
        }
        for (auto* set : {&torn, &bare})
            for (auto& g : *set)
                if (g.count()) out.instances.push_back(std::move(g));
    }

    void rocks() {
        constexpr int variants = 7;
        std::array<InstanceGroup, variants> groups;
        for (int v = 0; v < variants; ++v) {
            Prototype p;
            p.name = "Chute clast " + std::to_string(v);
            Solid s = joint_block(seed.child("clast", v), {1, .76f, .55f}, 8);
            p.meshes.push_back(s.mesh(.3f, .09f, .08f, shift + Vec3(float(v)), stone, rock_part));
            groups[v].prototype_index = out.add_prototype(std::move(p));
        }
        int count = int(2600 * half_length * half_width / 54);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("rock", i));
            float x = r.range(-.98f, .98f), y = r.range(-.98f, .98f);
            Vec3 p{x * half_length, y * half_width, 0};
            float e = inside(p), size = .014f + .36f * std::pow(r.uniform(), 12.f);
            if (e < -.22f || !r.chance(e < 0 ? .3f : .12f + .85f * smear(p))) continue;
            if (std::abs(p.y) + size > half_width) continue;
            float turn = r.uniform() * kTwoPi, tip = r.range(-.6f, .6f);
            p.z = std::max(0.f, surface(p)) + size * (e > 0 ? r.range(.1f, .6f) : r.range(0, .3f));
            InstanceState st;
            float t = r.range(.55f, 1.4f), warm = r.range(-.04f, .16f);
            st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * t;
            st.nir_scale = t;
            groups[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::rotation_x(tip) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    bool build() {
        deposit();
        clods();
        trunks();
        boughs();
        rocks();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .5f;
        geom_ops::populate_surface_attrs(out, bake);
        auto settle = [&](Mesh& m) {
            for (size_t i = 0; i < m.attrs.size(); ++i) {
                auto& a = m.attrs[i];
                a.height_above_ground = std::max(a.height_above_ground, .75f);
                a.color_jitter = .3f * gradient_noise(m.positions[i] * 2.7f + shift);
                if (m.default_material == snow) {
                    a.ao = lerpf(1, a.ao, .45f);
                    a.curvature *= .3f;
                    a.drip_factor = 0;
                    a.color_jitter *= .4f;
                }
            }
        };
        for (auto& m : out.meshes) settle(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) settle(m);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 520.0 * .33 * 4 * half_length * half_width * height * .7;
        return true;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "avalanche_debris_cone";
    out.category = "geology.snow";
    return Cone(out, seed, params, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("avalanche_debris_cone", "geology.snow",
                    "Snow-avalanche runout fan of hardened clods, snapped conifer timber, dragged earth and rock",
                    generate_asset)
