#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Cut = CutoutVolume;
constexpr Vec3 up{0, 0, 1};

Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}
Vec4 tone(Vec4 a, float gain) {
    return a * std::max(.08f, gain);
}
float bell(float x) {
    return std::exp(-x * x);
}
Vec4 reflectance(const PhysicalMaterial& m) {
    return {m.reflectance.to_linear_srgb(), m.reflectance.nir_850nm()};
}

// Nearest jittered site. Each site carries one planar break surface, so a
// displaced sheet resolves into flat facets with sharp intersections.
struct Site {
    Vec3 delta;
    Seed key;
    float edge;
};
Site nearest(Seed seed, Vec3 p) {
    Vec3 base{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    float d1 = 1e9f, d2 = 1e9f;
    Site s{};
    for (int k = -1; k <= 1; ++k)
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                Vec3 c = base + Vec3(i, j, k);
                Seed key = seed.child(uint64_t(int(c.x) + 4096) << 40 | uint64_t(int(c.y) + 4096) << 20 |
                                      uint64_t(int(c.z) + 4096));
                Rng r(key);
                float x = r.uniform();
                float y = r.uniform();
                float z = r.uniform();
                Vec3 d = p - c - Vec3{x, y, z};
                float l = length(d);
                if (l < d1) {
                    d2 = d1;
                    d1 = l;
                    s.delta = d;
                    s.key = key;
                } else
                    d2 = std::min(d2, l);
            }
    s.edge = d2 - d1;
    return s;
}
float facet(Seed seed, Vec3 p, float tilt) {
    Site s = nearest(seed, p);
    Rng r(s.key.child("plane"));
    float h = r.range(-1, 1);
    return h + tilt * dot(r.unit_sphere(), s.delta);
}

// Convex joint block: a box truncated by random cleavage planes. Vertices are
// shared within a face and split between faces, leaving fresh, sharp arrises.
Mesh shard(Seed seed, int cuts, int levels, MaterialId mat, PartId part) {
    Rng r(seed);
    std::vector<std::vector<Vec3>> faces;
    Vec3 e{1, r.range(.55f, .95f), 0};
    e.z = r.range(.32f, .72f);
    for (int a = 0; a < 3; ++a)
        for (float s : {-1.f, 1.f}) {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            std::vector<Vec3> f;
            for (auto [u, v] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, 1.f}}) {
                Vec3 p;
                p[a] = s * e[a];
                p[b] = u * s * e[b];
                p[c] = v * e[c];
                f.push_back(p);
            }
            faces.push_back(f);
        }
    for (int i = 0; i < cuts; ++i) {
        Vec3 n = r.unit_sphere();
        float d = r.range(.52f, .92f) * length(n * e);
        std::vector<Vec3> rim;
        std::vector<std::vector<Vec3>> next;
        for (auto& f : faces) {
            std::vector<Vec3> kept;
            for (size_t k = 0; k < f.size(); ++k) {
                Vec3 p = f[k], q = f[(k + 1) % f.size()];
                float a = dot(n, p) - d, b = dot(n, q) - d;
                if (a <= 0) kept.push_back(p);
                if ((a < 0) != (b < 0)) {
                    Vec3 x = lerp(p, q, a / (a - b));
                    kept.push_back(x);
                    rim.push_back(x);
                }
            }
            if (kept.size() > 2) next.push_back(std::move(kept));
        }
        if (rim.size() > 2) {
            Vec3 c;
            for (Vec3 p : rim) c += p / float(rim.size());
            Basis basis = Basis::from_normal(n);
            std::vector<std::pair<float, Vec3>> keyed;
            keyed.reserve(rim.size());
            for (Vec3 p : rim) {
                float ang = std::atan2(dot(p - c, basis.bitangent), dot(p - c, basis.tangent));
                keyed.push_back({std::isfinite(ang) ? ang : 0.f, p});
            }
            std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            rim.clear();
            for (const auto& kv : keyed) rim.push_back(kv.second);
            next.push_back(std::move(rim));
        }
        faces = std::move(next);
    }
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto split = [&](auto&& self, Vec3 a, Vec3 b, Vec3 c, int level) -> void {
        if (level) {
            Vec3 d = (a + b) * .5f, f = (b + c) * .5f, g = (c + a) * .5f;
            self(self, a, d, g, level - 1);
            self(self, d, b, f, level - 1);
            self(self, g, f, c, level - 1);
            self(self, d, f, g, level - 1);
            return;
        }
        uint32_t base = m.positions.size();
        Vec3 n = normalize(cross(b - a, c - a));
        for (Vec3 p : {a, b, c}) {
            float rough = .045f * gradient_noise(p * 3.1f) + .02f * gradient_noise(p * 8);
            m.positions.push_back(p * (1 + rough));
            m.normals.push_back(n);
            m.uvs.push_back({p.x, p.y});
        }
        m.indices.insert(m.indices.end(), {base, base + 1, base + 2});
    };
    for (auto& f : faces) {
        Vec3 c;
        for (Vec3 p : f) c += p / float(f.size());
        for (size_t k = 0; k < f.size(); ++k) split(split, c, f[k], f[(k + 1) % f.size()], levels);
    }
    return m;
}

struct Slide {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float drop;
    Vec3 offset;
    static constexpr float grade = 16;                  // Hillside angle, degrees
    static constexpr float half_l = 10.6f, half_w = 7.6f; // Sheet half-extents down and across the slope
    // The engine's terrain plane falls along this bearing.
    static constexpr Vec3 down{.8f, .6f, 0}, across{-.6f, .8f, 0};
    float fall = std::tan(deg_to_rad(grade));
    std::vector<float> lawn; // Turf cover at each vertex of the ground sheet
    Vec4 turf, loam, ochre, gravel, mud;
    MaterialId sod, earth, rock, bark, water;
    PartId scarp_part = out.register_part("Arcuate headscarp", "geology.disturbed.headscarp");
    PartId block_part = out.register_part("Rotated slump blocks", "geology.disturbed.slump_block");
    PartId debris_part = out.register_part("Debris-flow toe", "geology.disturbed.debris_flow");
    PartId boulder_part = out.register_part("Transported boulders", "geology.disturbed.boulder");
    PartId tree_part = out.register_part("Uprooted tree snags", "vegetation.dead_tree");
    PartId root_part = out.register_part("Snapped roots", "vegetation.root");
    PartId turf_part = out.register_part("Hillside turf", "vegetation.grass");
    PartId water_part = out.register_part("Sag pond", "water.pond");

    Slide(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), drop(clampf(params.get_float("scarp_height", 2.5f), 1, 3.6f)) {
        offset = Rng(seed.child("slip")).unit_sphere() * 21;
        auto& t = out.terrain_hint;
        t.slope_deg = -grade;
        t.relief_amplitude = 0;
        t.patch_radius = 30;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 14;
        t.grass_density = 1.3f;
        t.preferred_camera_dist = 14;
        t.preferred_target_z = 0;
        Cut bed;
        bed.kind = Cut::Kind::ChannelTrough;
        // Step the hidden excavation down the hill beneath the sculpted sheet.
        constexpr int steps = 8;
        float pitch = 2 * (half_l - 1.5f) / steps;
        for (int i = 0; i < steps; ++i) {
            float s = -half_l + 1.5f + (i + .5f) * pitch;
            bed.center = down * s;
            bed.axis_x = down;
            bed.axis_y = across;
            bed.half_extents = {pitch * .5f, half_w - 1.5f, 2};
            bed.target_z = -fall * (s + pitch) - drop - .9f;
            bed.blend_width = .7f;
            bed.surface_material = mat_id(B::SierraSoil);
            out.cutouts.push_back(bed);
        }
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        sod = mat_id(B::MossLichen);
        turf = reflectance(lib.get(sod));
        auto m = lib.get(mat_id(B::SierraSoil));
        m.name = "Ochre colluvial clay";
        m.reflectance = Spectrum12::from_rgb_and_nir({.232f, .135f, .06f}, .3f);
        m.weathering_tint = {.15f, .088f, .043f};
        m.bump_scale = 33;
        m.bump_strength = .48f;
        ochre = reflectance(m);
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::LimeMortar));
        m.name = "Mud-coated sandstone";
        m.reflectance = Spectrum12::from_rgb_and_nir({.178f, .144f, .1f}, .23f);
        m.weathering_tint = {.135f, .087f, .046f};
        m.bump_scale = 24;
        m.bump_strength = .45f;
        m.density_kg_m3 = 2450;
        rock = lib.register_material(m);
        m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Weathered snag bark";
        m.reflectance = Spectrum12::from_rgb_and_nir({.122f, .096f, .073f}, .25f);
        m.weathering_tint = {.1f, .086f, .07f};
        m.bump_scale = 26;
        bark = lib.register_material(m);
        m = lib.get(mat_id(B::ShallowWater));
        m.name = "Turbid seepage";
        m.reflectance = Spectrum12::from_rgb_and_nir({.2f, .125f, .06f}, .05f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.13f, .07f, .025f}, .004f);
        m.bump_strength = .015f;
        water = lib.register_material(m);
        loam = {.068f, .047f, .028f, .125f};
        gravel = {.215f, .158f, .1f, .27f};
        mud = {.112f, .068f, .036f, .13f};
    }

    float natural(float s) const { return -fall * s; }
    Vec3 world(float s, float c, float z) const { return down * s + across * c + up * z; }

    float head(float c) const {
        return -7.35f + .088f * c * c + .62f * fbm(Vec3{c * .6f, 2, 0} + offset, 3);
    }
    float flank(float s) const {
        return 5.75f + .055f * (s + 4) + .8f * fbm(Vec3{s * .55f, 5, 0} + offset, 3);
    }
    float toe(float c) const {
        float s = -9;
        const float at[]{-3.5f, .5f, 4.1f}, reach[]{7.5f, 9.3f, 6.9f}, breadth[]{2.9f, 3.4f, 2.5f};
        for (int i = 0; i < 3; ++i) {
            float q = (c - at[i]) / breadth[i];
            s = std::max(s, q * q < 1 ? 2.5f + (reach[i] - 2.5f) * std::sqrt(1 - q * q) : 2.5f - 6 * (std::abs(q) - 1));
        }
        return s + .32f * fbm(Vec3{c * .9f, 8, 0} + offset, 3);
    }

    struct Ground {
        float rel;     // Height above the original hillside
        float turf, scarp, wet, debris;
        Vec4 color;
    };
    Ground ground(float s, float c) const {
        Vec3 p{s, c, 0};
        float n = fbm(p * .8f + offset, 4), fine = gradient_noise(p * 5.3f + offset);
        float in = std::min(s - head(c), flank(s) - std::abs(c));
        float front = toe(c) - s;
        float inside = std::min(in, .75f * front);
        Ground g{};
        g.turf = 1;
        if (inside <= 0) {
            float above = -in, gape = 0, settle = 0;
            // Retrogressive cracks above the crown mark the next slice to go.
            if (s < -1 && above > 0) {
                for (int k = 0; k < 2; ++k) {
                    float at = .55f + .8f * k + .5f * fbm(Vec3{c * .7f, 11.f + k, 0} + offset, 4);
                    float open = smoothstep(-.12f, .15f, fbm(Vec3{c * .5f, 17.f + 4 * k, 0} + offset, 2));
                    float w = (.032f - .012f * k) * open;
                    gape = std::max(gape, open * (1 - smoothstep(w, w + .05f, std::abs(above - at))));
                    settle += open * (.09f - .04f * k) * (1 - smoothstep(-.03f, .04f, above - at));
                }
            }
            g.rel = -settle - .3f * gape + .012f + .035f * std::max(0.f, n + .3f * fine);
            g.color = mix(tone(turf, 1 + .22f * n), loam, gape);
            g.turf = 1 - gape;
            // Splash and rolled fragments fringe the lobate margin.
            float spatter = front < 0 && s > 1 ? bell(front / .5f) * smoothstep(0, .35f, n + .5f * fine) : 0;
            g.color = mix(g.color, mud, .8f * spatter);
            g.turf *= 1 - .8f * spatter;
        } else {
            float bow = s - .062f * c * c + .95f * fbm(Vec3{c * .6f, s * .16f, 3} + offset, 4);
            const float cuts[]{-9, -4.25f, -2.1f, .15f, 2.1f}, level[]{1.f, .84f, .62f, .4f};
            int k = 0;
            while (k < 4 && bow > cuts[k + 1]) ++k;
            float body, cap = 0, riser = 0, depth;
            if (k < 4) {
                // Rotation tips each tread back toward the scarp behind it.
                float start = k ? cuts[k] : -6.6f, span = cuts[k + 1] - start;
                float t = saturate((bow - start) / span);
                float stagger = .12f * facet(seed.child("graben", k), Vec3{c * .5f + 1.1f * n, bow * .4f + .8f * fine, 0}, .8f);
                depth = -drop * level[k] + (fall + .13f) * span * t + stagger;
                // The tread breaks into its own riser at the downslope end.
                riser = smoothstep(.8f, .97f, t);
                float next = -drop * (k < 3 ? level[k + 1] : .22f);
                body = lerpf(depth, std::min(depth, next), riser * riser);
                float split = smoothstep(.27f, .4f, gradient_noise({c * .8f, bow * .9f, k * 3.f}));
                body -= .1f * split * (1 - riser);
                cap = smoothstep(.09f, .2f, t) * (1 - smoothstep(.72f, .84f, t)) * (1 - split) *
                      smoothstep(-.44f, -.24f, n - .06f * k + .13f * fine);
                body += .11f * n + .05f * std::abs(facet(seed.child("lump"), p * 2.2f, .9f)) * (1 - cap);
            } else {
                float t = smoothstep(2.1f, 5.2f, bow);
                float hummock = .42f * n + .19f * std::abs(facet(seed.child("hummock"), p * .95f, 1));
                // Compression ridges bow downslope through the stalled mud.
                float ridge = .11f * std::sin(3.3f * bow + 1.4f * n + 2) * t;
                body = lerpf(-.5f, .62f, t) + hummock * lerpf(1.15f, .6f, t) + ridge;
                body += .055f * std::abs(facet(seed.child("lump"), p * 2.4f, .9f)) + .03f * fine;
                body += .26f * bell((flank(s) - std::abs(c) - .45f) / .38f);
                g.debris = t;
                cap = (1 - t) * smoothstep(.34f, .5f, gradient_noise(p * .9f + offset) + .12f * fine);
            }
            // Head and flank scarps: steep raw faces fluted by sliding blocks.
            float flute = fbm(Vec3{c * 2.3f + .8f * n, s * 1.3f, 2} + offset, 4);
            float run = .34f + .19f * std::abs(body) + .1f * flute;
            float edge = saturate(in / run);
            float nose = std::sqrt(saturate(front / 1.05f));
            float rel = body * edge * (k == 4 ? nose : 1);
            g.scarp = in < run * 1.25f && rel < -.12f ? 1 - smoothstep(run, run * 1.25f, in) : 0;
            rel += g.scarp * edge * (.16f * facet(seed.child("slab"), Vec3{c, s * 1.4f, 0} * 1.5f, .9f) + .17f * flute + .05f * fine);
            g.rel = rel;
            float bare = std::max(g.scarp, 1 - edge);
            g.turf = saturate(cap * (1 - bare));
            // Colluvial profile: dark loam, ochre clay, then stony matrix.
            float under = -rel + .14f * n;
            Vec4 strata = mix(loam, ochre, smoothstep(.16f, .42f, under));
            strata = mix(strata, gravel, smoothstep(1.05f, 1.55f, under) * (.55f + .5f * fine));
            strata = tone(strata, 1 + .2f * flute + .16f * gradient_noise({c * 2, under * 9, 0}));
            Vec4 churn = mix(ochre, loam, saturate(.3f + 1.2f * n + .35f * fine));
            churn = mix(churn, tone(ochre, .8f), riser);
            Vec4 flow = mix(mud, tone(ochre, .6f), saturate(.18f + 1.4f * n));
            g.wet = saturate(g.debris * (.25f + .7f * env.moisture) * (.55f + n) +
                             (k == 0 ? .8f * smoothstep(-5.7f, -6.7f, bow) : 0));
            Vec4 col = mix(mix(churn, flow, g.debris), strata, std::max(g.scarp, 1 - edge));
            col = tone(col, 1 + .2f * n + .16f * fine);
            col = mix(col, mud, .5f * g.wet);
            g.color = mix(col, tone(turf, .94f + .3f * n), smoothstep(.35f, .65f, g.turf));
        }
        float rim = std::min(half_l - std::abs(s), half_w - std::abs(c));
        float in_sheet = smoothstep(0, .8f, rim);
        g.rel = lerpf(-.012f, g.rel, in_sheet);
        g.color = mix(turf, g.color, smoothstep(0, .4f, rim));
        return g;
    }
    float surface(float s, float c) const { return natural(s) + ground(s, c).rel; }

    void sheet() {
        // Space rows by arc length down every fall line, so the steep scarp
        // receives the same sampling as the treads.
        constexpr int cols = 262, rows = 380, probe = 520;
        Mesh m;
        m.name = "Landslide surface";
        m.default_material = earth;
        m.default_part = block_part;
        std::vector<Ground> field;
        std::vector<Vec2> at;
        for (int i = 0; i < cols; ++i) {
            float c = lerpf(-half_w, half_w, float(i) / (cols - 1));
            std::vector<float> arc(probe + 1);
            float step = 2 * half_l / probe, last = ground(-half_l, c).rel;
            for (int j = 1; j <= probe; ++j) {
                float r = ground(-half_l + j * step, c).rel;
                float rise = clampf(r - last, -.4f, .4f);
                arc[j] = arc[j - 1] + std::hypot(step, 1.25f * rise);
                last = r;
            }
            int j = 0;
            for (int k = 0; k < rows; ++k) {
                float target = arc.back() * k / (rows - 1);
                while (j + 1 < probe && arc[j + 1] < target) ++j;
                float t = saturate((target - arc[j]) / (arc[j + 1] - arc[j]));
                float s = k + 1 == rows ? half_l : -half_l + (j + t) * step;
                Ground g = ground(s, c);
                m.positions.push_back(world(s, c, natural(s) + g.rel));
                m.uvs.push_back({s, c});
                m.vertex_albedo.push_back(g.color);
                SurfaceAttrs a;
                a.moisture = .75f * g.wet;
                a.color_jitter = .5f * gradient_noise(Vec3{s, c, 0} * 2.5f + offset);
                m.attrs.push_back(a);
                field.push_back(g);
                lawn.push_back(g.turf);
                at.push_back({s, c});
            }
        }
        for (uint32_t i = 0; i + 1 < cols; ++i)
            for (uint32_t k = 0; k + 1 < rows; ++k) {
                uint32_t a = i * rows + k, b = a + rows, c = b + 1, d = a + 1;
                if ((i + k) & 1)
                    m.indices.insert(m.indices.end(), {a, d, b, b, d, c});
                else
                    m.indices.insert(m.indices.end(), {a, c, b, a, d, c});
                const Ground& g = field[a];
                bool grass = g.turf > .5f;
                PartId part = g.scarp > .4f ? scarp_part : g.debris > .4f ? debris_part : grass ? turf_part : block_part;
                for (int t = 0; t < 2; ++t) {
                    m.face_materials.push_back(grass ? sod : earth);
                    m.face_parts.push_back(part);
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // Seepage ponds against the headscarp behind the first rotated block.
        Mesh w;
        w.default_material = water;
        w.default_part = water_part;
        float low = 1e9f;
        for (int i = -20; i <= 20; ++i)
            for (int j = 0; j < 30; ++j) low = std::min(low, surface(-6.9f + .05f * j, .1f * i));
        float level = low + .1f + .28f * env.moisture;
        constexpr float cell = .11f;
        for (int i = -38; i < 38; ++i)
            for (int j = 0; j < 27; ++j) {
                float c = i * cell, s = -7.2f + j * cell;
                float z = 1e9f;
                for (int q = 0; q < 4; ++q) z = std::min(z, surface(s + cell * (q & 1), c + cell * (q >> 1)));
                if (z > level) continue;
                uint32_t base = w.positions.size();
                for (Vec2 q : {Vec2{0, 0}, {cell, 0}, {cell, cell}, {0, cell}}) {
                    w.positions.push_back(world(s + q.x, c + q.y, level));
                    w.normals.push_back(up);
                    w.uvs.push_back({s + q.x, c + q.y});
                }
                w.indices.insert(w.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            }
        if (!w.indices.empty()) out.meshes.push_back(std::move(w));
    }

    // Leafless broadleaf with a torn root plate. The root crown is at z = 0.
    uint32_t snag(int k) {
        Seed key = seed.child("snag", k);
        Rng r(key);
        TubeGraph g;
        auto node = [&](Vec3 p, float radius, int parent, int order) {
            TubeGraph::Node n;
            n.pos = p;
            n.radius = radius;
            n.parent = parent;
            n.order = order;
            n.material = bark;
            n.part = order == 9 ? root_part : tree_part;
            if (order == 9) n.order = 2;
            n.flare = order ? 0 : .5f;
            return g.add_node(n);
        };
        float height = r.range(3.9f, 5.1f), base = .021f * height + .035f;
        bool snapped = k == 2;
        CurveSet twigs;
        twigs.type = CurveSet::CurveType::RoundBSpline;
        twigs.material = bark;
        twigs.part = tree_part;
        auto twig = [&](Vec3 p, Vec3 d, float len) {
            std::vector<Vec3> pts{p};
            std::vector<float> radii{.0052f};
            for (int i = 1; i < 4; ++i) {
                Vec3 kick = r.unit_sphere();
                d = normalize(d + kick * .38f + up * .06f);
                p += d * (len / 3);
                pts.push_back(p);
                radii.push_back(.0052f * (1 - .27f * i));
            }
            twigs.add_strand(pts, radii, r.range(-.5f, .5f));
        };
        std::vector<int> trunk{node({}, base * 1.2f, -1, 0)};
        Vec3 p, d = up;
        int n = snapped ? 6 : 10;
        for (int i = 1; i <= n; ++i) {
            Vec3 kick = r.unit_sphere();
            d = normalize(d + kick * .12f + up * .1f);
            p += d * (height / 10);
            float t = i / 10.f;
            trunk.push_back(node(p, base * (1 - .84f * t), trunk.back(), 0));
        }
        auto grow = [&](auto&& self, int parent, Vec3 dir, float len, float radius, int order) -> void {
            Vec3 q = g.nodes[parent].pos, v = dir;
            int prev = parent;
            bool broken = r.chance(.22f + .3f * env.wind_damage);
            int segments = broken ? 2 : 4;
            for (int i = 1; i <= segments; ++i) {
                Vec3 kick = r.unit_sphere();
                v = normalize(v + kick * .27f + up * .09f);
                q += v * (len / 4);
                float t = i / 4.f;
                prev = node(q, radius * (1 - .74f * t), prev, order);
                if (order < 3 && i > 1 - (order > 1)) {
                    int forks = order == 1 ? 1 + r.range_int(0, 1) : 1;
                    for (int f = 0; f < forks; ++f) {
                        Vec3 side = r.unit_sphere();
                        Vec3 out_dir = normalize(v * .85f + side * .85f);
                        float scale = r.range(.4f, .62f);
                        self(self, prev, out_dir, len * scale, radius * (1 - .7f * t) * .72f, order + 1);
                    }
                }
                if (order >= 2)
                    for (int f = 0; f < 2; ++f) {
                        Vec3 side = r.unit_sphere();
                        float l = r.range(.12f, .34f);
                        twig(q, normalize(v + side * .9f), l);
                    }
            }
        };
        int limbs = snapped ? 4 : 13;
        for (int i = 0; i < limbs; ++i) {
            int from = snapped ? 3 + i % 3 : 3 + i * 7 / limbs;
            float t = from / 10.f, a = i * 2.4f + r.range(-.4f, .4f), lift = r.range(.5f, 1.05f);
            Vec3 dir = normalize(Vec3{std::cos(a), std::sin(a), lift});
            grow(grow, trunk[from], dir, height * (.46f - .3f * t) * r.range(.75f, 1.15f),
                 g.nodes[trunk[from]].radius * .5f, 1);
        }
        // Main laterals tear out with ragged ends; fine roots hang below.
        for (int i = 0; i < 11; ++i) {
            float a = kTwoPi * i / 11 + r.range(-.25f, .25f), len = r.range(.5f, 1.35f), rad = base * r.range(.25f, .55f);
            Vec3 v = normalize(Vec3{std::cos(a), std::sin(a), r.range(-.75f, -.12f)});
            Vec3 q;
            int prev = trunk[0];
            for (int s = 1; s <= 5; ++s) {
                Vec3 kick = r.unit_sphere();
                v = normalize(v + kick * .33f);
                q += v * (len / 5);
                prev = node(q, rad * (1 - .15f * s), prev, 9);
                for (int f = 0; f < 3; ++f) {
                    Vec3 side = r.unit_sphere();
                    float l = r.range(.1f, .32f);
                    twig(q, normalize(v + side - up * .3f), l);
                }
            }
        }
        TubeMeshOptions o;
        o.radial_segments_base = 18;
        o.radial_segments_min = 4;
        o.bark_ridge_depth = .07f;
        o.bark_ridge_freq = 11;
        o.root_flare_height = .5f;
        o.branch_collar = .25f;
        Prototype proto;
        proto.name = "Uprooted snag";
        proto.meshes.push_back(geom_ops::mesh_tube_graph(g, o, key));
        RockOptions c;
        c.subdivisions = 3;
        c.ridge_strength = .45f;
        c.micro_roughness = .16f;
        c.flatten_bottom = 0;
        c.material = earth;
        c.part = root_part;
        Mesh plate = geom_ops::make_displaced_rock(key.child("plate"), {.52f, .46f, .21f}, c);
        for (auto& v : plate.positions) v.z -= .16f;
        proto.meshes.push_back(std::move(plate));
        proto.curves.push_back(std::move(twigs));
        return out.add_prototype(std::move(proto));
    }

    void trees() {
        std::array<InstanceGroup, 3> groups;
        for (int k = 0; k < 3; ++k) groups[k].prototype_index = snag(k);
        struct Place {
            int kind;
            float s, c, bearing, lean, lift, size;
        };
        // Bearing is measured from downslope. Rotated blocks throw their trees
        // back uphill, while those on the scarp and toe pitch forward.
        const Place places[]{{0, -4.9f, 2.3f, 2.75f, 31, .05f, 1},      {1, -2.7f, -2.6f, -1.95f, 47, .05f, .92f},
                             {1, -7.1f, -2.7f, .25f, 54, -.12f, .95f},  {0, 5.2f, 2.5f, .55f, 84, .3f, .95f},
                             {2, -.4f, 1.2f, -.7f, 38, .02f, .95f},     {2, 3.4f, -3.8f, -.5f, 79, .24f, .9f},
                             {2, -5.3f, -.9f, 2.9f, 22, .02f, .7f}};
        int id = 0;
        for (auto& q : places) {
            Rng r(seed.child("tree", id));
            float bearing = q.bearing + r.range(-.12f, .12f);
            Vec3 lean = down * std::cos(bearing) + across * std::sin(bearing);
            float spin = r.range(0, kTwoPi);
            Vec3 p = world(q.s, q.c, surface(q.s, q.c) + q.lift);
            InstanceState st;
            st.instance_id = 70000 + id++;
            st.weathering = env.weathering;
            groups[q.kind].add(Mat4::translation(p) * Mat4::rotation_axis(cross(up, lean), deg_to_rad(q.lean)) *
                                   Mat4::rotation_z(spin) * Mat4::scale(q.size), st);
        }
        for (auto& g : groups) out.instances.push_back(std::move(g));

        CurveSet roots;
        roots.name = "Scarp roots";
        roots.type = CurveSet::CurveType::RoundBSpline;
        roots.material = bark;
        roots.part = root_part;
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("root", i));
            float c = r.range(-5.3f, 5.3f), depth = r.range(.12f, .5f);
            bool stout = r.chance(.12f);
            float len = stout ? r.range(.4f, 1.1f) : r.range(.1f, .45f);
            float w = stout ? r.range(.007f, .017f) : r.range(.0013f, .0036f);
            float s = head(c) + .13f * depth;
            Vec3 p = world(s, c, natural(s) - depth);
            float swing = r.range(-.4f, .4f), jut = r.range(.35f, .75f);
            std::vector<Vec3> pts;
            std::vector<float> radii;
            for (int k = 0; k < 6; ++k) {
                float t = k / 5.f;
                float kink = .1f * gradient_noise({t * 4, float(i), 1});
                pts.push_back(p + down * (jut * len * t + .1f * t) + across * ((swing * t + kink) * len) -
                              up * (len * (.25f * t + .75f * t * t)));
                radii.push_back(w * (1 - (stout ? .45f : .8f) * t));
            }
            roots.add_strand(pts, radii, r.range(-.6f, .6f));
        }
        out.curves.push_back(std::move(roots));
    }

    void debris() {
        constexpr int kinds = 9, lumps = 5;
        std::array<InstanceGroup, kinds> stones;
        std::array<InstanceGroup, lumps> clods;
        for (int k = 0; k < kinds; ++k) {
            Prototype p;
            p.name = "Transported boulder";
            Mesh m = shard(seed.child("shard", k), 15 + k % 6, k < 5 ? 2 : 1, rock, boulder_part);
            // Tumbling in the flow blunts the corners.
            for (auto& v : m.positions) v *= 1 - .2f * smoothstep(.72f, 1.05f, length(v));
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
            stones[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int k = 0; k < lumps; ++k) {
            RockOptions o;
            o.subdivisions = 2;
            o.ridge_strength = .4f;
            o.micro_roughness = .15f;
            o.fracture_strength = .32f;
            o.flatten_bottom = 0;
            o.material = earth;
            o.part = debris_part;
            Prototype p;
            p.name = "Clay clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", k), {1, .84f, .68f}, o));
            clods[k].prototype_index = out.add_prototype(std::move(p));
        }
        double mass = 0;
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("clast", i));
            float s = r.range(-half_l + .4f, half_l - .3f), c = r.range(-half_w + .4f, half_w - .4f);
            Ground g = ground(s, c);
            float in = std::min(s - head(c), flank(s) - std::abs(c)), front = toe(c) - s;
            bool outside = std::min(in, front) < 0;
            // The snout carries the coarsest load; the scarp foot collects talus.
            float snout = smoothstep(2.4f, .2f, std::abs(front - .5f)) * g.debris;
            float foot = in > .35f && in < 1.4f && s < -1 ? .6f : 0;
            float keep = outside ? .16f * bell((front - .2f) / .55f) * (s > 1) : (1 - g.turf) * (.16f + .4f * g.debris + .3f * snout + foot);
            if (g.scarp > .5f) keep *= .12f;
            if (!r.chance(saturate(keep))) continue;
            bool stone = r.chance(.3f + .3f * g.debris);
            float size = .018f + (stone ? .2f + .2f * snout : .17f) * std::pow(r.uniform(), 4.2f);
            float sink = r.range(-.35f, .3f);
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-1.1f, 1.1f), yaw = r.range(0, kTwoPi);
            InstanceState st;
            st.instance_id = i;
            float v = r.range(.66f, 1.2f), coat = r.uniform();
            st.tint_scale = stone ? Vec3{v, v * (1 - .16f * coat), v * (1 - .36f * coat)} : Vec3(v);
            st.nir_scale = v;
            st.moisture = .4f * g.wet;
            Mat4 xf = Mat4::translation(world(s, c, natural(s) + g.rel + sink * size)) * Mat4::rotation_axis(axis, angle) *
                      Mat4::rotation_z(yaw) * Mat4::scale(size);
            if (stone)
                stones[size > .1f ? r.range_int(0, 4) : r.range_int(5, kinds - 1)].add(xf, st);
            else
                clods[r.range_int(0, lumps - 1)].add(xf, st);
            mass += 2000.0 * 2 * size * size * size;
        }
        for (int i = 0; i < 52; ++i) {
            Rng r(seed.child("boulder", i));
            float c = r.range(-5.6f, 5.8f), u = r.uniform();
            float s = toe(c) - .1f - 5.2f * u * u;
            if (s < 1.4f) continue;
            float size = r.range(.2f, .34f) + .38f * std::pow(r.uniform(), 3.f);
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-.6f, .6f), yaw = r.range(0, kTwoPi), coat = r.uniform(), v = r.range(.78f, 1.15f);
            InstanceState st;
            st.instance_id = 30000 + i;
            st.tint_scale = Vec3{v, v * (1 - .14f * coat), v * (1 - .3f * coat)};
            st.nir_scale = v;
            stones[i % 5].add(Mat4::translation(world(s, c, surface(s, c) + .12f * size)) * Mat4::rotation_axis(axis, angle) *
                                  Mat4::rotation_z(yaw) * Mat4::scale(size), st);
            mass += 2450.0 * 2 * size * size * size;
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& g : clods)
            if (g.count()) out.instances.push_back(std::move(g));
        out.estimated_mass_kg = mass + 1850.0 * 16 * 11.5 * 1.3;
    }

    void grass() {
        std::array<InstanceGroup, 4> groups;
        float cured = saturate(.42f + 1.5f * std::abs(env.season - .4f) - .3f * env.moisture);
        for (int k = 0; k < 4; ++k) {
            CurveSet green, dry;
            green.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            green.part = dry.part = turf_part;
            Rng r(seed.child("tuft", k));
            for (int i = 0; i < 46; ++i) {
                Vec2 d = r.disk();
                float h = r.range(.08f, .27f), w = r.range(.0012f, .0026f);
                Vec3 base{d.x * .11f, d.y * .11f, -.03f};
                Vec3 lean = Vec3{d.x * .6f + .2f, d.y * .6f, 0} * h;
                auto& set = r.chance(cured) ? dry : green;
                float tint = r.range(-.8f, .8f);
                set.add_strand({base, base + lean * .25f + up * (h * .6f), base + lean + up * (h * .93f)},
                               {w, w * .8f, .0002f}, tint);
            }
            Prototype p;
            p.name = "Hillside grass";
            if (!green.empty()) p.curves.push_back(std::move(green));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        int tries = int(9500 * (1 - .9f * env.burn_severity));
        for (int i = 0; i < tries; ++i) {
            Rng r(seed.child("sward", i));
            float s = r.range(-half_l + .1f, half_l - .1f), c = r.range(-half_w + .1f, half_w - .1f);
            Ground g = ground(s, c);
            float rim = std::min(half_l - std::abs(s), half_w - std::abs(c)) - 1.6f * std::abs(fbm(Vec3{s, c, 5} * .5f + offset, 2));
            bool inside = std::min(s - head(c), flank(s) - std::abs(c)) > 0;
            float patch = fbm(Vec3{s, c, 2} * 1.1f + offset, 3);
            float keep = inside ? .85f + patch : saturate(.42f + 1.3f * patch) * smoothstep(0, 1.8f, rim);
            if (g.turf < .5f || !r.chance(saturate(keep))) continue;
            float yaw = r.range(0, kTwoPi), size = r.range(.6f, 1.45f);
            InstanceState st;
            st.instance_id = 40000 + i;
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            groups[r.range_int(0, 3)].add(Mat4::translation(world(s, c, natural(s) + g.rel)) * Mat4::rotation_z(yaw) *
                                              Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        sheet();
        trees();
        debris();
        grass();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "landslide_headscarp_slump";
    out.category = "geology.disturbed";
    Slide asset(out, seed, params, env);
    asset.build();
    geom_ops::populate_surface_attrs(out);
    // Terrain beyond the sheet carries open-sky attributes. Match them on turf
    // so the two surfaces shade alike where they meet.
    for (size_t i = 0; i < asset.lawn.size(); ++i) {
        auto& a = out.meshes[0].attrs[i];
        a.ao = lerpf(a.ao, 1, asset.lawn[i]);
        a.sky_exposure = lerpf(a.sky_exposure, 1, asset.lawn[i]);
        a.height_above_ground = lerpf(a.height_above_ground, 0, asset.lawn[i]);
        a.drip_factor *= 1 - asset.lawn[i];
    }
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("landslide_headscarp_slump", "geology.disturbed",
                    "Rotational landslide with an arcuate headscarp, tilted slump blocks and a bouldery debris toe",
                    generate_asset)
