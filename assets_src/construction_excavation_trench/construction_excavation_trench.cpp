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

struct Trench {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float depth;
    Vec3 offset;
    static constexpr float u_half = 8.9f, v_lo = -6.4f, v_hi = 4.8f;
    static constexpr float half_width = 1.12f;           // Clear half-width at the trench floor
    static constexpr float pipe_ro = .56f, pipe_ri = .455f, pipe_len = 2.4f;
    Vec3 along, side;                                   // Trench frame in the ground plane
    std::vector<float> lawn;                            // Turf cover at each vertex of the ground sheet
    Vec4 turf, loam, clay, sand, stone_col, spoil_col;
    MaterialId sod, earth, crushed, paint, bare_steel, concrete, orange, post_paint, alloy, timber;
    PartId wall_part = out.register_part("Excavated trench wall", "geology.disturbed.trench");
    PartId spoil_part = out.register_part("Excavated spoil berm", "geology.disturbed.spoil");
    PartId bedding_part = out.register_part("Crushed-stone pipe bedding", "ground.gravel");
    PartId work_part = out.register_part("Trafficked working strip", "geology.disturbed.worksite");
    PartId box_part = out.register_part("Steel trench box", "structure.shoring");
    PartId strut_part = out.register_part("Spreader strut", "structure.shoring");
    PartId pipe_part = out.register_part("Precast storm-sewer pipe", "infrastructure.pipe");
    PartId ladder_part = out.register_part("Access ladder", "equipment.ladder");
    PartId fence_part = out.register_part("Orange barrier mesh", "structure.fence");
    PartId post_part = out.register_part("Steel T-post", "structure.fence_post");
    PartId turf_part = out.register_part("Surrounding turf", "vegetation.grass");

    Trench(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), depth(clampf(params.get_float("depth", 2.7f), 2, 3.4f)) {
        offset = Rng(seed.child("ground")).unit_sphere() * 25;
        float a = deg_to_rad(63);
        along = {std::cos(a), std::sin(a), 0};
        side = {-std::sin(a), std::cos(a), 0};
        auto& t = out.terrain_hint;
        t.slope_deg = -4;
        t.relief_amplitude = 0;
        t.patch_radius = 27;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 14;
        t.grass_density = 1.3f;
        t.preferred_camera_dist = 14;
        t.preferred_target_z = 0;
        Cut pit;
        pit.kind = Cut::Kind::ChannelTrough;
        pit.center = side * ((v_lo + v_hi) * .5f);
        pit.axis_x = along;
        pit.axis_y = side;
        pit.half_extents = {u_half - 1.5f, (v_hi - v_lo) * .5f - 1.5f, depth};
        pit.target_z = -depth - 1.6f;
        pit.blend_width = .7f;
        pit.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pit);
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        sod = mat_id(B::MossLichen);
        turf = reflectance(lib.get(sod));
        auto m = lib.get(mat_id(B::SierraSoil));
        m.name = "Excavated clay loam";
        m.reflectance = Spectrum12::from_rgb_and_nir({.158f, .098f, .053f}, .235f);
        m.weathering_tint = {.115f, .074f, .042f};
        m.bump_scale = 34;
        m.bump_strength = .48f;
        clay = reflectance(m);
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Crushed bedding stone";
        m.reflectance = Spectrum12::from_rgb_and_nir({.24f, .232f, .215f}, .27f);
        m.weathering_tint = {.15f, .125f, .092f};
        m.bump_scale = 42;
        m.bump_strength = .55f;
        stone_col = reflectance(m);
        crushed = lib.register_material(m);
        PhysicalMaterial p;
        p.name = "Safety yellow enamel on steel";
        p.reflectance = Spectrum12::from_rgb_and_nir({.56f, .315f, .022f}, .6f);
        p.micro_detail = MicroDetailType::StuccoTrowel;
        p.bump_scale = 40;
        p.bump_strength = .06f;
        p.roughness = .52f;
        p.coat_weight = .12f;
        p.coat_roughness = .35f;
        p.weathering_tint = {.2f, .115f, .05f};
        p.moisture_darkening = .06f;
        p.density_kg_m3 = 7850;
        paint = lib.register_material(p);
        p.name = "Orange polyethylene mesh";
        p.reflectance = Spectrum12::from_rgb_and_nir({.68f, .135f, .014f}, .68f);
        p.micro_detail = MicroDetailType::None;
        p.weathering_tint = {.5f, .16f, .05f};
        p.roughness = .5f;
        p.density_kg_m3 = 950;
        p.combustibility = .5f;
        orange = lib.register_material(p);
        p.name = "Green post enamel";
        p.reflectance = Spectrum12::from_rgb_and_nir({.022f, .06f, .033f}, .09f);
        p.weathering_tint = {.12f, .06f, .03f};
        p.density_kg_m3 = 7850;
        p.combustibility = 0;
        post_paint = lib.register_material(p);
        auto s = lib.get(mat_id(B::GalvanizedSteel));
        s.name = "Ladder aluminium";
        s.reflectance = Spectrum12::from_rgb_and_nir({.56f, .565f, .57f}, .6f);
        s.metallic = .7f;
        s.roughness = .42f;
        s.micro_detail = MicroDetailType::None;
        s.weathering_tint = {.3f, .28f, .25f};
        alloy = lib.register_material(s);
        s = lib.get(mat_id(B::RustedSteel));
        s.name = "Scuffed strut steel";
        s.reflectance = Spectrum12::from_rgb_and_nir({.13f, .085f, .057f}, .17f);
        bare_steel = lib.register_material(s);
        auto c = lib.get(mat_id(B::CastConcrete));
        // The cast-concrete detail grows moss on damp faces. New pipe is clean.
        c.name = "Fresh precast concrete";
        c.micro_detail = MicroDetailType::LimeMortar;
        c.reflectance = Spectrum12::from_rgb_and_nir({.335f, .325f, .3f}, .36f);
        c.weathering_tint = {.2f, .16f, .11f};
        c.bump_scale = 55;
        c.bump_strength = .16f;
        concrete = lib.register_material(c);
        timber = mat_id(B::WeatheredTimber);
        loam = {.066f, .046f, .028f, .122f};
        sand = {.22f, .152f, .085f, .28f};
        spoil_col = {.142f, .09f, .05f, .215f};
    }

    Vec3 world(float u, float v, float z) const { return along * u + side * v + up * z; }
    float natural(float u, float v) const {
        Vec3 p = world(u, v, 0);
        return geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, {}, seed);
    }
    // Floor grade is laid level. A ramp climbs out at the open end.
    float floor(float u) const { return -depth + (depth + .15f) * smoothstep(3.3f, 7.9f, u); }

    float spoil(float u, float v) const {
        // Overlapping bucket dumps at the angle of repose.
        float z = 0;
        for (int row = 0; row < 2; ++row)
            for (int i = 0; i < 11; ++i) {
                Rng r(seed.child("dump", row * 32 + i));
                float cu = -7.1f + 1.32f * i + r.range(-.35f, .35f);
                float cv = -4.55f + (row ? .5f : -.35f) + r.range(-.2f, .2f);
                float h = r.range(1.05f, 1.62f) * (1 - .3f * smoothstep(4, 7, std::abs(cu)));
                float d = std::hypot(u - cu, 1.06f * (v - cv));
                float cone = h - .74f * std::hypot(d, .22f);
                float k = saturate(.5f + .5f * (cone - z) / .24f);
                z = lerpf(z, cone, k) + .24f * k * (1 - k);
            }
        return std::max(0.f, z);
    }

    struct Ground {
        float z, turf, bedding, spoil, wall;
        Vec4 color;
        float wet;
    };
    Ground ground(float u, float v) const {
        Vec3 p{u, v, 0};
        float n = fbm(p * .85f + offset, 4), fine = gradient_noise(p * 5.5f + offset);
        float plane = natural(u, v);
        Ground g{};
        // The formation is laid level, then rejoins the hillside up the ramp.
        float low = floor(u) - plane * (1 - smoothstep(3.6f, 7.4f, u));
        // The dig narrows onto the ramp and closes with a cut face at the head.
        float head = -7.05f + .16f * fbm(Vec3{v * .9f, 4, 0} + offset, 3);
        float a = std::abs(v) + .15f * fbm(Vec3{u * .9f, v > 0 ? 3.f : 7.f, 0} + offset, 4);
        float tooth = .016f * std::sin(u * 37 + 2 * n);
        a += tooth;
        float cut_v = lerpf(low, -.62f, smoothstep(half_width, half_width + .17f, a));
        cut_v = lerpf(cut_v, -.55f + .03f * n, smoothstep(half_width + .17f, half_width + .26f, a));
        cut_v = lerpf(cut_v, 0, smoothstep(half_width + .72f, half_width + 1.02f, a));
        cut_v = std::max(cut_v, low);
        if (a > half_width + 1.02f) cut_v = 0;
        float cut_u = lerpf(-.7f, low, smoothstep(head, head + .24f, u + .8f * tooth));
        cut_u = lerpf(0, cut_u, smoothstep(head - .75f, head - .45f, u));
        float cut = std::min(0.f, std::max(cut_v, cut_u));
        float dug = smoothstep(-.02f, -.12f, cut);
        g.wall = smoothstep(.1f, .5f, cut - low) * dug;
        float z = plane + cut;
        // Sloughed crumbs soften the foot of every cut.
        float slough = dug * bell((a - half_width + .03f) / .16f) * (.13f + .16f * n);
        z += slough + dug * (.045f * n + .012f * fine);
        g.bedding = dug * (1 - smoothstep(half_width - .22f, half_width - .02f, a + .18f * n)) *
                    (1 - smoothstep(4, 4.7f, u + .7f * n)) * smoothstep(head + .1f, head + .4f, u);
        // Haunching stone rises around the pipe already laid.
        float laid = 1 - smoothstep(2.1f, 3.4f, u);
        z += g.bedding * (.12f + laid * .27f * smoothstep(.2f, .6f, std::abs(v)) + .03f * std::abs(facet(seed.child("stone"), p * 9, .8f)));

        float heap = spoil(u, v);
        g.spoil = smoothstep(.02f, .22f, heap);
        z += heap + g.spoil * (.13f * n + .07f * std::abs(facet(seed.child("crumb"), p * 3.1f, .9f)) + .025f * fine);

        // Worked ground: a trampled margin and the excavator's running strip.
        float reach = std::max(std::abs(v - .1f) - 3.3f, std::abs(u) - 7.7f);
        float worn = 1 - smoothstep(-.5f, .5f, reach + 2.4f * n + .3f * fine);
        worn = std::max(worn, 1 - smoothstep(0, .6f, std::abs(v + 4.4f) - 1.6f + .8f * n) * 1.f);
        if (std::abs(u) > 7.6f) worn *= 1 - smoothstep(7.6f, 9, std::abs(u) + .9f * n);
        float open_ground = (1 - dug) * (1 - g.spoil);
        float tint = 0;
        for (float c : {2.62f, 3.9f}) {
            float x = v - c - .1f * std::sin(u * .3f);
            float pad = 1 - smoothstep(.2f, .26f, std::abs(x));
            float cleat = smoothstep(-.2f, .5f, std::sin(kTwoPi * u / .19f));
            float keep = open_ground * smoothstep(-.32f, .02f, n) * (1 - smoothstep(6, 7.8f, std::abs(u)));
            z += keep * pad * (-.034f + .026f * cleat) + keep * .022f * bell((std::abs(x) - .3f) / .06f);
            tint += keep * pad * (.24f * cleat - .16f);
            worn = std::max(worn, .9f * keep * pad);
        }
        z += open_ground * (.014f + .025f * std::max(0.f, n) + .012f * fine * worn);
        g.turf = open_ground * (1 - smoothstep(.35f, .65f, worn));

        float under = plane - z + .12f * n;
        Vec4 strata = mix(loam, clay, smoothstep(.2f, .42f, under));
        strata = mix(strata, sand, smoothstep(1.35f, 1.7f, under));
        strata = tone(strata, 1 + .2f * gradient_noise({u * .6f, under * 8, 1}) + .16f * fine + 6 * tooth);
        Vec4 soil = mix(clay, loam, saturate(.42f + 1.3f * n));
        Vec4 heaped = mix(spoil_col, mix(loam, sand, saturate(.5f + 2 * fine)), saturate(.25f + 1.1f * n));
        Vec4 col = mix(soil, strata, dug);
        col = mix(col, heaped, g.spoil);
        col = tone(col, 1 + .22f * n + .15f * fine + tint);
        // Seepage darkens the sump end of the formation.
        g.wet = dug * smoothstep(-depth + .55f, -depth + .1f, z) * saturate(.3f + env.moisture + .8f * n);
        col = tone(col, 1 - .45f * g.wet);
        col = mix(col, tone(stone_col, 1 + .3f * fine), g.bedding);
        g.color = mix(col, tone(turf, 1 + .15f * n), g.turf);
        float rim = std::min({u_half - std::abs(u), v_hi - v, v - v_lo});
        g.color = mix(turf, g.color, smoothstep(0, .5f, rim));
        g.turf = std::max(g.turf, 1 - smoothstep(.1f, .5f, rim));
        g.z = lerpf(plane - .01f, z, smoothstep(0, .8f, rim));
        return g;
    }

    void sheet() {
        std::vector<float> us, vs;
        auto fill = [](std::vector<float>& xs, float lo, float hi, float step) {
            int n = std::max(1, int(std::round((hi - lo) / step)));
            for (int i = 0; i < n; ++i) xs.push_back(lo + (hi - lo) * i / n);
        };
        // Vertical cuts need closely spaced lines across their small run.
        fill(us, -u_half, -7.2f, .05f);
        fill(us, -7.2f, -6.65f, .014f);
        fill(us, -6.65f, u_half, .058f);
        us.push_back(u_half);
        fill(vs, v_lo, -2.35f, .062f);
        fill(vs, -2.35f, -1.34f, .042f);
        fill(vs, -1.34f, -1.06f, .0085f);
        fill(vs, -1.06f, 1.06f, .062f);
        fill(vs, 1.06f, 1.34f, .0085f);
        fill(vs, 1.34f, 2.35f, .042f);
        fill(vs, 2.35f, v_hi, .06f);
        vs.push_back(v_hi);
        Mesh m;
        m.name = "Trench and worksite ground";
        m.default_material = earth;
        m.default_part = wall_part;
        std::vector<Ground> g;
        for (float v : vs)
            for (float u : us) {
                Ground q = ground(u, v);
                m.positions.push_back(world(u, v, q.z));
                m.uvs.push_back({u, v});
                m.vertex_albedo.push_back(q.color);
                SurfaceAttrs a;
                a.moisture = .8f * q.wet;
                a.color_jitter = .5f * gradient_noise(Vec3{u, v, q.z} * 2.6f + offset);
                m.attrs.push_back(a);
                g.push_back(q);
                lawn.push_back(q.turf);
            }
        uint32_t nu = us.size();
        for (uint32_t j = 0; j + 1 < vs.size(); ++j)
            for (uint32_t i = 0; i + 1 < nu; ++i) {
                uint32_t a = j * nu + i, b = a + 1, c = b + nu, d = a + nu;
                if ((i + j) & 1)
                    m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
                else
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                const Ground& q = g[a];
                MaterialId mat = q.turf > .5f ? sod : q.bedding > .5f ? crushed : earth;
                PartId part = q.turf > .5f      ? turf_part
                              : q.bedding > .5f ? bedding_part
                              : q.spoil > .5f   ? spoil_part
                              : q.wall > .2f    ? wall_part
                                                : work_part;
                for (int t = 0; t < 2; ++t) {
                    m.face_materials.push_back(mat);
                    m.face_parts.push_back(part);
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Append a box whose faces are tessellated finely enough to carry chipped
    // enamel, abrasion along edges and mud splashed up from the formation.
    void plate(Mesh& m, Vec3 lo, Vec3 hi, float cell, float mud_top, Seed key) const {
        Vec3 shift = Rng(key).unit_sphere() * 13;
        const Vec4 yellow{.56f, .315f, .022f, .6f}, rust{.17f, .062f, .024f, .19f}, primer{.21f, .19f, .165f, .23f};
        for (int f = 0; f < 6; ++f) {
            int ax = f / 2, bx = (ax + 1) % 3, cx = (ax + 2) % 3;
            bool top = f % 2;
            int nb = std::max(1, int(std::ceil((hi[bx] - lo[bx]) / cell)));
            int nc = std::max(1, int(std::ceil((hi[cx] - lo[cx]) / cell)));
            uint32_t base = m.positions.size();
            for (int j = 0; j <= nc; ++j)
                for (int i = 0; i <= nb; ++i) {
                    Vec3 p, n;
                    p[ax] = top ? hi[ax] : lo[ax];
                    p[bx] = lerpf(lo[bx], hi[bx], float(i) / nb);
                    p[cx] = lerpf(lo[cx], hi[cx], float(j) / nc);
                    n[ax] = top ? 1 : -1;
                    float edge = std::min({p[bx] - lo[bx], hi[bx] - p[bx], p[cx] - lo[cx], hi[cx] - p[cx]});
                    float q = fbm(p * 2.6f + shift, 4), s = gradient_noise(p * Vec3{2.2f, 6, 15} + shift);
                    float age = .3f + .5f * env.weathering + .2f * env.age;
                    float chip = smoothstep(.34f, .5f, q + .3f * s + .22f * age + .16f * bell(edge / .05f) - .06f);
                    Vec4 c = tone(yellow, 1 + .16f * q);
                    c = mix(c, mix(rust, primer, saturate(.5f + 2 * s)), chip);
                    float streak = smoothstep(.1f, .5f, fbm(Vec3{p.x * 7, p.y * 7, p.z * .5f} + shift, 3));
                    c = mix(c, rust, .3f * streak * age);
                    float splash = 1 - smoothstep(mud_top - .55f, mud_top + .25f, p.z + .5f * q);
                    c = mix(c, tone(clay, 1.05f + .5f * s), .82f * splash);
                    m.positions.push_back(p);
                    m.normals.push_back(n);
                    m.uvs.push_back({p[bx], p[cx]});
                    m.vertex_albedo.push_back(c);
                }
            for (int j = 0; j < nc; ++j)
                for (int i = 0; i < nb; ++i) {
                    uint32_t a = base + j * (nb + 1) + i, b = a + 1, c = b + nb + 1, d = c - 1;
                    if (top)
                        m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                    else
                        m.indices.insert(m.indices.end(), {a, c, b, a, d, c});
                }
        }
    }

    static constexpr float box_len = 4.3f;
    // Double-skinned side panel. Local x runs along the trench and +y faces in.
    uint32_t panel(int kind, float height) {
        Seed key = seed.child("panel", kind);
        Mesh m;
        m.default_material = paint;
        m.default_part = box_part;
        float l = box_len * .5f, mud = .95f;
        plate(m, {-l + .05f, -.035f, .1f}, {l - .05f, .035f, height - .06f}, .075f, mud, key);
        // Knife edge, top rail, end posts and horizontal ribs on both faces.
        plate(m, {-l, -.05f, 0}, {l, .05f, .16f}, .1f, mud, key.child("shoe"));
        plate(m, {-l, -.065f, height - .13f}, {l, .065f, height}, .08f, mud, key.child("rail"));
        for (float x : {-l + .075f, l - .075f})
            plate(m, {x - .075f, -.075f, .02f}, {x + .075f, .085f, height + .015f}, .08f, mud, key.child("post", x > 0));
        for (int i = 1; i <= 3; ++i) {
            float z = height * i / 4.1f;
            plate(m, {-l + .15f, .035f, z - .055f}, {l - .15f, .072f, z + .055f}, .1f, mud, key.child("rib", i));
        }
        // Collared sockets, lifting eyes and pull lugs.
        for (float x : {-l + .34f, l - .34f}) {
            for (float z : {1.52f, height - .38f})
                plate(m, {x - .13f, .035f, z - .15f}, {x + .13f, .11f, z + .15f}, .07f, mud, key.child("socket", z > 2));
            plate(m, {x - .1f, -.02f, height}, {x - .055f, .02f, height + .14f}, .05f, mud, key.child("eye"));
            plate(m, {x + .055f, -.02f, height}, {x + .1f, .02f, height + .14f}, .05f, mud, key.child("eye", 1));
            plate(m, {x - .1f, -.02f, height + .105f}, {x + .1f, .02f, height + .15f}, .05f, mud, key.child("eye", 2));
        }
        Prototype p;
        p.name = "Trench box panel";
        p.meshes.push_back(std::move(m));
        return out.add_prototype(std::move(p));
    }

    Mat4 frame(float u, float v, float z, float yaw = 0) const {
        return Mat4::translation(world(u, v, z)) * Mat4::rotation_z(std::atan2(along.y, along.x) + yaw);
    }
    void place(uint32_t proto, const Mat4& xf, uint32_t id, float tint = 1) {
        InstanceGroup g;
        g.prototype_index = proto;
        InstanceState st;
        st.instance_id = id;
        st.tint_scale = Vec3(tint);
        g.add(xf, st);
        out.instances.push_back(std::move(g));
    }

    void shoring() {
        constexpr float inset = .96f; // Panel centreline offset from the trench axis
        // The second box is one lift lower, so the shield tops step with the grade.
        const float height[]{3.3f, 3}, at[]{-4.42f, .16f};
        Mesh tube = geom_ops::make_cylinder(.075f, .075f, 2 * inset - .22f, 24, 6, bare_steel, strut_part);
        Mesh collar = geom_ops::make_cylinder(.105f, .105f, .13f, 24, 1, paint, strut_part);
        Mesh flange = geom_ops::make_beveled_box({.125f, .125f, .014f}, .003f, paint, strut_part);
        Mesh pin = geom_ops::make_cylinder(.014f, .014f, .27f, 10, 1, bare_steel, strut_part);
        Prototype sp;
        sp.name = "Spreader strut";
        Mesh body;
        float l = 2 * inset - .22f;
        geom_ops::append_mesh(body, tube);
        for (float z : {0.f, l - .13f}) geom_ops::append_mesh(body, collar, Mat4::translation({0, 0, z}));
        for (float z : {.012f, l - .012f}) geom_ops::append_mesh(body, flange, Mat4::translation({0, 0, z}));
        for (float z : {.09f, l - .09f})
            geom_ops::append_mesh(body, pin, Mat4::translation({-.135f, 0, z}) * Mat4::rotation_y(kHalfPi));
        sp.meshes.push_back(std::move(body));
        uint32_t strut = out.add_prototype(std::move(sp));
        for (int b = 0; b < 2; ++b) {
            uint32_t p = panel(b, height[b]);
            float base = -depth - .06f;
            for (int s = 0; s < 2; ++s) {
                float sgn = s ? 1.f : -1.f;
                // Flip the panel so its ribbed face always looks into the box.
                place(p, frame(at[b], sgn * inset, base, s ? kPi : 0), 60000 + b * 8 + s, s ? .96f : 1.04f);
            }
            int id = 0;
            for (float x : {-box_len * .5f + .34f, box_len * .5f - .34f})
                for (float z : {1.52f, height[b] - .38f}) {
                    Mat4 xf = Mat4::translation(world(at[b] + x, -inset + .11f, base + z)) *
                              Mat4::from_basis(along, up * -1.f, side, {});
                    place(strut, xf, 60100 + b * 8 + id++);
                }
        }
    }

    // Bell-and-spigot reinforced pipe. The section is revolved about local x.
    uint32_t pipe() {
        const std::array<Vec2, 15> ring{Vec2{0, pipe_ri},        {2.28f, pipe_ri}, {2.3f, pipe_ri + .02f},
                                        {2.3f, pipe_ri + .045f}, {2.4f, pipe_ri + .052f}, {2.41f, pipe_ri + .062f},
                                        {2.41f, pipe_ro + .055f}, {2.4f, pipe_ro + .066f}, {2.2f, pipe_ro + .066f},
                                        {2.06f, pipe_ro},        {.12f, pipe_ro},  {.105f, pipe_ro - .012f},
                                        {.1f, pipe_ri + .043f},  {.012f, pipe_ri + .036f}, {0, pipe_ri + .02f}};
        constexpr int around = 84;
        Mesh m;
        m.default_material = concrete;
        m.default_part = pipe_part;
        for (size_t k = 0; k < ring.size(); ++k) {
            Vec2 a = ring[k], b = ring[(k + 1) % ring.size()];
            Vec2 d = b - a;
            float len = length(d);
            Vec2 n{d.y / len, -d.x / len};
            int cuts = std::max(1, int(len / .09f));
            uint32_t base = m.positions.size();
            for (int j = 0; j <= cuts; ++j)
                for (int i = 0; i <= around; ++i) {
                    float t = kTwoPi * i / around, c = std::cos(t), s = std::sin(t);
                    Vec2 q = a + d * (float(j) / cuts);
                    Vec3 p{q.x, q.y * c, q.y * s};
                    m.positions.push_back(p);
                    m.normals.push_back({-n.x, -n.y * c, -n.y * s});
                    m.uvs.push_back({t, q.x});
                    float cast = gradient_noise({q.x * 9, s, c}), blot = fbm(p * 2.3f + offset, 3);
                    Vec4 col = tone({.335f, .325f, .3f, .36f}, 1 + .2f * blot + .07f * cast);
                    float soiled = smoothstep(-.1f, -.42f, p.z + .16f * blot) * (n.y > 0 ? .4f : .85f);
                    m.vertex_albedo.push_back(mix(col, tone(clay, .95f), .6f * soiled));
                }
            for (int j = 0; j < cuts; ++j)
                for (int i = 0; i < around; ++i) {
                    uint32_t v = base + j * (around + 1) + i, w = v + around + 1;
                    m.indices.insert(m.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
                }
        }
        Prototype p;
        p.name = "Storm-sewer pipe section";
        p.meshes.push_back(std::move(m));
        return out.add_prototype(std::move(p));
    }

    void pipes() {
        uint32_t proto = pipe();
        InstanceGroup g;
        g.prototype_index = proto;
        auto add = [&](const Mat4& xf, int id, float tint) {
            InstanceState st;
            st.instance_id = 61000 + id;
            st.tint_scale = Vec3(tint);
            g.add(xf, st);
        };
        float axis_z = -depth + .13f + pipe_ro;
        // Laid run, bell end leading. The last section waits a hand's width off.
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("laid", i));
            float tint = r.range(.93f, 1.06f), roll = r.range(-.12f, .12f);
            float gap = i == 3 ? .34f : 0;
            add(frame(-6.62f + 2.31f * i + gap, 0, axis_z, i == 3 ? .02f : 0) * Mat4::rotation_x(roll), i, tint);
        }
        // Stock strung beside the open end, chocked on timber.
        Mesh sleeper = geom_ops::make_beveled_box({.09f, .62f, .06f}, .008f, timber, pipe_part);
        Prototype sp;
        sp.name = "Timber dunnage";
        sp.meshes.push_back(std::move(sleeper));
        uint32_t dunnage = out.add_prototype(std::move(sp));
        for (int i = 0; i < 2; ++i) {
            float u = 4.6f + .16f * i, v = 2.9f + 1.3f * i, yaw = .06f - .11f * i;
            float ground_z = natural(u + 1.2f, v);
            Mat4 base = frame(u, v, ground_z, yaw);
            add(base * Mat4::translation({0, 0, .15f + pipe_ro}) * Mat4::rotation_x(1.2f + 2 * i), 10 + i, 1 + .05f * i);
            for (float x : {.45f, 1.8f}) place(dunnage, base * Mat4::translation({x, 0, .07f}), 61100 + i * 4 + (x > 1));
        }
        out.instances.push_back(std::move(g));
    }

    void ladder() {
        constexpr float len = 4.5f, half = .21f;
        Mesh m;
        Mesh rail = geom_ops::make_beveled_box({.014f, .036f, len * .5f}, .004f, alloy, ladder_part);
        Mesh rung = geom_ops::make_cylinder(.016f, .016f, 2 * half, 12, 1, alloy, ladder_part);
        Mesh foot = geom_ops::make_beveled_box({.024f, .055f, .03f}, .006f, mat_id(B::DarkInterior), ladder_part);
        for (float s : {-1.f, 1.f}) {
            geom_ops::append_mesh(m, rail, Mat4::translation({s * half, 0, len * .5f}));
            geom_ops::append_mesh(m, foot, Mat4::translation({s * half, 0, .01f}));
        }
        for (int i = 0; i < 14; ++i)
            geom_ops::append_mesh(m, rung, Mat4::translation({-half, 0, .3f + .305f * i}) * Mat4::rotation_y(kHalfPi));
        Prototype p;
        p.name = "Extension ladder";
        p.meshes.push_back(std::move(m));
        uint32_t proto = out.add_prototype(std::move(p));
        // Standing on the formation just past the open box, leaning on the cut.
        float u = 3.05f;
        Vec3 base = world(u, .5f, -depth + .1f), top = world(u + .06f, 1.62f, -depth + .1f + 4.3f);
        Vec3 z = normalize(top - base), x = normalize(cross(side, z)), y = cross(z, x);
        place(proto, Mat4::from_basis(x, y, z, base), 62000);
    }

    // T-post with studs and a white tip, its flange toward the mesh.
    uint32_t post() {
        Mesh m;
        geom_ops::append_mesh(m, geom_ops::make_beveled_box({.018f, .003f, .93f}, .0008f, post_paint, post_part), Mat4::translation({0, 0, .53f}));
        geom_ops::append_mesh(m, geom_ops::make_beveled_box({.003f, .017f, .93f}, .0008f, post_paint, post_part), Mat4::translation({0, -.018f, .53f}));
        for (int i = 0; i < 20; ++i)
            geom_ops::append_mesh(m, geom_ops::make_box({.006f, .004f, .007f}, post_paint, post_part), Mat4::translation({0, .006f, .12f + .065f * i}));
        geom_ops::append_mesh(m, geom_ops::make_cylinder(.036f, .029f, .075f, 14, 1, orange, post_part), Mat4::translation({0, -.004f, 1.42f}));
        Prototype p;
        p.name = "Steel T-post";
        p.meshes.push_back(std::move(m));
        return out.add_prototype(std::move(p));
    }

    void fence() {
        uint32_t proto = post();
        CurveSet mesh;
        mesh.name = "Barrier mesh";
        mesh.type = CurveSet::CurveType::FlatLinear;
        mesh.material = orange;
        mesh.part = fence_part;
        InstanceGroup posts;
        posts.prototype_index = proto;
        int id = 0;
        auto run = [&](std::vector<Vec2> line) {
            std::vector<Vec3> foot;
            for (Vec2 q : line) {
                Rng r(seed.child("post", id));
                float z = natural(q.x, q.y), lx = r.range(-.07f, .07f), ly = r.range(-.07f, .07f);
                float knock = env.wind_damage * r.range(0, .8f);
                Mat4 xf = frame(q.x, q.y, z) * Mat4::rotation_x(lx + knock) * Mat4::rotation_y(ly);
                InstanceState st;
                st.instance_id = 63000 + id++;
                posts.add(xf, st);
                foot.push_back(xf.transform_point({0, .012f, 0}));
                foot.push_back(xf.transform_point({0, .012f, 1.24f}));
            }
            for (size_t b = 0; b + 1 < line.size(); ++b) {
                Seed key = seed.child("bay", id * 16 + b);
                Vec3 a0 = foot[2 * b], a1 = foot[2 * b + 1], b0 = foot[2 * b + 2], b1 = foot[2 * b + 3];
                float width = length(b0 - a0), sag = Rng(key).range(.06f, .17f);
                Vec3 normal = normalize(cross(b0 - a0, up));
                Vec3 shift = Rng(key.child("warp")).unit_sphere() * 9;
                auto point = [&](float s, float t) {
                    float belly = 4 * s * (1 - s);
                    Vec3 p = lerp(lerp(a0, b0, s), lerp(a1, b1, s), .07f + .93f * t);
                    p.z -= sag * belly * (.25f + .75f * t);
                    float puff = .1f * gradient_noise(Vec3{s * 2.2f, t * 1.5f, 0} + shift) + .03f * gradient_noise(Vec3{s * 8, t * 3, 2} + shift);
                    return p + normal * (belly * 1.6f * puff);
                };
                // Diamond-oval openings: warp strands pinch together in pairs.
                int nu = int(width / .074f), nt = 24;
                for (int i = 0; i <= nu; ++i) {
                    std::vector<Vec3> pts;
                    std::vector<float> w;
                    for (int j = 0; j <= nt; ++j) {
                        float pinch = ((i + j) & 1 ? .19f : -.19f) / nu;
                        pts.push_back(point(clampf(float(i) / nu + pinch, 0, 1), float(j) / nt));
                        w.push_back(.0032f);
                    }
                    mesh.add_strand(pts, w, .25f * gradient_noise(Vec3{i * .4f, 0, 0} + shift));
                }
                for (int j = 0; j <= nt; ++j) {
                    std::vector<Vec3> pts;
                    std::vector<float> w;
                    int n = 22;
                    for (int i = 0; i <= n; ++i) {
                        pts.push_back(point(float(i) / n, float(j) / nt));
                        w.push_back(j % 12 ? .0034f : .012f);
                    }
                    mesh.add_strand(pts, w, 0);
                }
            }
        };
        run({{-7.8f, 2.55f}, {-5.6f, 2.5f}, {-3.4f, 2.46f}, {-1.3f, 2.5f}});
        run({{-8.35f, 1.8f}, {-8.45f, -.4f}, {-8.35f, -2.4f}});
        out.instances.push_back(std::move(posts));
        out.curves.push_back(std::move(mesh));
    }

    void scatter() {
        constexpr int kinds = 6, lumps = 6;
        std::array<InstanceGroup, kinds> stones;
        std::array<InstanceGroup, lumps> clods;
        for (int k = 0; k < kinds; ++k) {
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(shard(seed.child("shard", k), 9 + k, 0, crushed, bedding_part));
            stones[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int k = 0; k < lumps; ++k) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 9;
            o.fracture_strength = .42f;
            o.ridge_strength = .5f;
            o.micro_roughness = .13f;
            o.flatten_bottom = 0;
            o.material = earth;
            o.part = spoil_part;
            Prototype p;
            p.name = "Spoil clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", k), {1, .84f, .7f}, o));
            clods[k].prototype_index = out.add_prototype(std::move(p));
        }
        auto drop = [&](Rng& r, auto& groups, float u, float v, float z, float size, float tint, int id) {
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-1.2f, 1.2f), yaw = r.range(0, kTwoPi), lift = r.range(-.45f, .2f);
            InstanceState st;
            st.instance_id = id;
            st.tint_scale = Vec3(tint);
            st.nir_scale = tint;
            groups[r.range_int(0, int(groups.size()) - 1)].add(
                Mat4::translation(world(u, v, z + lift * size)) * Mat4::rotation_axis(axis, angle) *
                    Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        };
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("ballast", i));
            float u = r.range(-7, 4.9f), v = r.range(-1.05f, 1.05f);
            Ground g = ground(u, v);
            if (!r.chance(g.bedding)) continue;
            float size = r.range(.011f, .032f), tint = r.range(.62f, 1.25f);
            drop(r, stones, u, v, g.z, size, tint, i);
        }
        for (int i = 0; i < 9500; ++i) {
            Rng r(seed.child("spoil", i));
            float u = r.range(-u_half + .5f, u_half - .5f), v = i % 3 ? r.range(v_lo + .3f, -2.3f) : r.range(v_lo + .3f, v_hi - .4f);
            Ground g = ground(u, v);
            float foot = g.spoil > .05f ? 1 - .45f * smoothstep(.3f, 1, spoil(u, v)) : 0;
            float keep = g.spoil * (.25f + .5f * foot) + (1 - g.turf) * .13f + .02f;
            if (g.bedding > .3f) keep = 0;
            if (!r.chance(keep)) continue;
            float size = .014f + (g.spoil > .1f ? .13f : .06f) * std::pow(r.uniform(), 6.f);
            float tint = r.range(.62f, 1.2f);
            drop(r, clods, u, v, g.z, size, tint, 10000 + i);
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& g : clods)
            if (g.count()) out.instances.push_back(std::move(g));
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
            for (int i = 0; i < 44; ++i) {
                Vec2 d = r.disk();
                float h = r.range(.07f, .22f), w = r.range(.0012f, .0026f);
                Vec3 base{d.x * .11f, d.y * .11f, -.03f};
                Vec3 lean = Vec3{d.x * .7f + .16f, d.y * .7f, 0} * h;
                auto& set = r.chance(cured) ? dry : green;
                float tint = r.range(-.8f, .8f);
                set.add_strand({base, base + lean * .25f + up * (h * .6f), base + lean + up * (h * .93f)},
                               {w, w * .8f, .0002f}, tint);
            }
            Prototype p;
            p.name = "Verge grass";
            if (!green.empty()) p.curves.push_back(std::move(green));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        int tries = int(7000 * (1 - .9f * env.burn_severity));
        for (int i = 0; i < tries; ++i) {
            Rng r(seed.child("sward", i));
            float u = r.range(-u_half + .1f, u_half - .1f), v = r.range(v_lo + .1f, v_hi - .1f);
            Ground g = ground(u, v);
            float rim = std::min({u_half - std::abs(u), v_hi - v, v - v_lo});
            float patch = fbm(Vec3{u, v, 2} * 1.1f + offset, 3);
            if (g.turf < .5f || !r.chance(saturate(.42f + 1.3f * patch) * smoothstep(0, 1.6f, rim))) continue;
            float yaw = r.range(0, kTwoPi), size = r.range(.6f, 1.4f);
            InstanceState st;
            st.instance_id = 40000 + i;
            st.tint_scale = Vec3(r.range(.72f, 1.2f));
            groups[r.range_int(0, 3)].add(Mat4::translation(world(u, v, g.z)) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        sheet();
        shoring();
        pipes();
        ladder();
        fence();
        scatter();
        grass();
        // Pipe, shoring steel and the loose spoil heap.
        double pipe_kg = 2380 * kPi * (pipe_ro * pipe_ro - pipe_ri * pipe_ri) * pipe_len;
        out.estimated_mass_kg = 6 * pipe_kg + 2 * 2900.0 + 1450.0 * 15 * 3.1 * .62;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "construction_excavation_trench";
    out.category = "geology.disturbed";
    Trench asset(out, seed, params, env);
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

SIERRA_DEFINE_ASSET("construction_excavation_trench", "geology.disturbed",
                    "Shored utility trench with storm-sewer pipe on stone bedding, spoil berm and barrier fence",
                    generate_asset)
