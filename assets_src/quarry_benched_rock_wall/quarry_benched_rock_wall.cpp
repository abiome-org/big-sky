#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;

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

struct Quarry {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float bench_h, bench_w;
    static constexpr float hole_pitch = .92f, hole_r = .056f;
    static constexpr float half_span = 16;
    Vec3 offset;
    float arc, skew, dip;
    std::array<float, 3> rise, batter;
    std::vector<float> beds;
    Vec4 rock, dust, iron, damp;
    MaterialId stone, broken, fines;
    PartId face_part = out.register_part("Blasted rock face", "geology.disturbed.quarry_face");
    PartId floor_part = out.register_part("Haulage bench and pit floor", "geology.disturbed.quarry_floor");
    PartId rubble_part = out.register_part("Blasted rubble", "geology.disturbed.rubble");
    Quarry(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), bench_h(clampf(params.get_float("bench_height", 3.3f), 2, 4)),
          bench_w(clampf(params.get_float("bench_width", 2.35f), 2, 2.8f)) {
        offset = Rng(seed.child("strata")).unit_sphere() * 23;
        auto& t = out.terrain_hint;
        t.slope_deg = 0;
        t.relief_amplitude = 0;
        t.patch_radius = 34;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.accent_radius = 17;
        t.scatter_grass = false;
        t.preferred_camera_dist = 30;
        t.preferred_target_z = 4.1f;
        materials();
        layout();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::LimeMortar));
        m.name = "Fresh blasted dolomite";
        m.reflectance = Spectrum12::from_rgb_and_nir({.268f, .25f, .218f}, .305f);
        m.bump_scale = 21;
        m.bump_strength = .42f;
        m.roughness = .9f;
        m.density_kg_m3 = 2710;
        m.weathering_tint = {.15f, .118f, .078f};
        m.moisture_darkening = .4f;
        rock = reflectance(m);
        stone = lib.register_material(m);
        m.name = "Broken dolomite";
        m.bump_scale = 34;
        broken = lib.register_material(m);
        auto g = lib.get(mat_id(B::GravelRoad));
        g.name = "Crusher fines";
        g.reflectance = Spectrum12::from_rgb_and_nir({.262f, .232f, .184f}, .3f);
        g.bump_strength = .5f;
        g.weathering_tint = {.17f, .14f, .1f};
        dust = reflectance(g);
        fines = lib.register_material(g);
        iron = {.215f, .122f, .055f, .27f};
        damp = {.088f, .077f, .06f, .1f};
    }

    void layout() {
        Rng plan(seed.child("blast plan"));
        arc = plan.range(.8f, 3.8f);
        skew = plan.range(-1.4f, 1.4f);
        dip = plan.range(-.22f, .22f);
        for (int i = 0; i < 3; ++i) {
            rise[i] = bench_h * plan.range(.76f, 1.22f);
            batter[i] = plan.range(.12f, .30f);
        }
        Rng r(seed.child("beds"));
        for (float z = -3; z < 5 * bench_h;) {
            beds.push_back(z);
            z += .24f + .92f * std::pow(r.uniform(), 1.6f);
        }
    }

    float toe(float x) const {
        float u = x / half_span;
        return 2 + arc * u * u + skew * u + 1.06f * fbm(Vec3{x * .14f, 0, 0} + offset, 3);
    }

    // The section dies into the ground at both ends. Neighbouring walls
    // overlap on the shoulders, without a vertical end cap.
    float shoulder(float x) const {
        float start = 9.5f + 2.6f * gradient_noise(Vec3{x * .12f, 0, 0} + offset);
        return smoothstep(start, half_span, std::abs(x));
    }

    float talus(float x, float d) const {
        float pile = .75f + 1.15f * fbm(Vec3{x * .37f, d * .22f, 0} + offset, 3);
        return std::max(.14f, pile) * (1 - smoothstep(-.22f, 2.1f, d)) +
               .10f * gradient_noise(Vec3{x, d, 0} * 3 + offset) - .14f * d -
               2.6f * shoulder(x);
    }

    struct Break {
        float depth, crack, tone;
    };
    // Joint-bounded blocks between throughgoing beds, then conchoidal chips.
    Break fracture(float s, float z, int level) const {
        size_t row = std::upper_bound(beds.begin(), beds.end(), z + .05f * fbm(Vec3{s * .4f, 0, 1} + offset, 3)) -
                     beds.begin();
        row = std::clamp<size_t>(row, 1, beds.size() - 1);
        float lo = beds[row - 1], hi = beds[row], thick = hi - lo;
        Seed layer = seed.child("layer", row);
        float width = .55f + .95f * thick;
        float u = (s + z * dip) / width + Rng(layer).uniform() + .06f * gradient_noise(Vec3{s, z, 0} * 1.9f);
        float cell = std::floor(u);
        // Unequal joint spacing: merge some neighbouring cells.
        if (Rng(layer.child("merge", uint64_t(int(cell) / 2 + 64))).chance(.45f)) cell = 2 * std::floor(cell / 2);
        Seed key = layer.child("block", uint64_t(int(cell) + 128));
        Rng r(key);
        float protrude = r.range(-.17f, .15f);
        float yaw = r.range(-.31f, .31f);
        float pitch = r.range(-.29f, .26f);
        float fu = (u - cell - .5f) * width, fz = z - .5f * (lo + hi);
        float joint = std::min(u - std::floor(u), std::floor(u) + 1 - u) * width;
        float seam = std::min(z - lo, hi - z);
        Break b;
        b.depth = protrude + yaw * fu + pitch * fz;
        b.crack = std::max(1 - smoothstep(.005f, .05f, seam), .8f * (1 - smoothstep(.005f, .045f, joint)));
        b.tone = r.range(-.16f, .13f);
        Vec3 p{s, z, level * 4.f};
        b.depth += .062f * facet(seed.child("chip"), p * 2.1f, .95f);
        b.depth += .013f * facet(seed.child("spall"), p * Vec3{6.1f, 6.7f, 1}, .9f);
        b.depth += .1f * fbm(p * .5f + offset, 3) + .007f * gradient_noise(p * 11);
        return b;
    }

    // Sweep a single indexed cross section from buried scree across all
    // three risers and benches to the far side of the rocky crest. Sharing
    // each break line keeps the tread sealed to the irregular blast face.
    void faces() {
        Mesh m;
        m.name = "Blasted dolomite and scree";
        m.default_material = stone;
        m.default_part = face_part;
        constexpr int columns = 720, steps = 64;
        uint32_t stride = 0;
        for (int i = 0; i <= columns; ++i) {
            float x = half_span * (2.f * i / columns - 1);
            float edge = shoulder(x);
            float y = toe(x);
            auto vertex = [&](float at, float z, Vec4 color, MaterialId mat, PartId part) {
                uint32_t a = m.positions.size();
                // Weathering cuts gullies across the slumped ends. Keep their
                // displacement off the toe so the clasts stay bedded.
                float slump = edge * (1 - edge) * 3.6f * smoothstep(0, 1.4f, z);
                Vec3 q = Vec3{x, at, z} + offset;
                float erosion = .92f * fbm(q * Vec3{.55f, .84f, .43f}, 4);
                m.positions.emplace_back(x, at, z + slump * erosion);
                m.vertex_albedo.push_back(color);
                if (!i || a % stride == 0) return;
                uint32_t b = a - stride;
                m.indices.insert(m.indices.end(), {b - 1, b, a, b - 1, a, a - 1});
                m.face_materials.insert(m.face_materials.end(), 2, mat);
                m.face_parts.insert(m.face_parts.end(), 2, part);
            };
            for (int j = 36; j >= 0; --j) {
                float d = j * .092f;
                float z = talus(x, d) - 1.9f * smoothstep(1.9f, 3.3f, d);
                vertex(y + d, z, tone(dust, .88f + .33f * gradient_noise({x, d, 0})), fines, rubble_part);
            }
            float base = talus(x, 0);
            for (int k = 0; k < 3; ++k) {
                float local = fbm(Vec3{.19f * x, float(k) * 5, 0} + offset, 3);
                float high = (rise[k] + 1.12f * local) * (1 - .94f * edge);
                float hole = std::round((x + half_span) / hole_pitch);
                Rng drill(seed.child("hole", k * 100 + int(hole)));
                float drift = drill.range(-.045f, .045f);
                float start = drill.range(.04f, .52f);
                bool cast = drill.chance(.68f);
                float lip = y;
                for (int j = 1; j <= steps; ++j) {
                    float t = float(j) / steps, z = base + high * t;
                    Break b = fracture(x + half_span, z, k);
                    float du = x + half_span - hole * hole_pitch - drift * (t - .5f) * high;
                    float bore = cast ? smoothstep(start, start + .1f, t) *
                                           std::sqrt(std::max(0.f, hole_r * hole_r - du * du)) : 0;
                    float relief = (b.depth - .05f * b.crack - bore) * smoothstep(0, .12f, t);
                    lip = y - high * batter[k] * t + relief;
                    float seep = smoothstep(.12f, .5f, fbm(Vec3{x * 2, z * .19f, 1} + offset, 3));
                    Vec4 col = tone(rock, 1 + b.tone + .18f * gradient_noise({x, z, 6}) - .5f * b.crack);
                    col = mix(col, iron, (.3f + .35f * env.weathering) * b.crack);
                    col = mix(col, damp, seep * (.19f + .57f * env.moisture));
                    vertex(lip, z, col, stone, face_part);
                }
                base += high;
                y -= high * batter[k] + bench_w * (1 + .64f * local) * (1 - .51f * edge);
                for (int j = 1; j <= 24; ++j) {
                    float t = j / 24.f, at = lerpf(lip, y, t);
                    float debris = .16f * bell((t - .19f) * 8) + .22f * fbm(Vec3{x, at, base} + offset, 3);
                    vertex(at, base + debris * std::sin(kPi * t), tone(dust, 1 + debris), fines, floor_part);
                }
            }
            float run = 4.6f + 3.3f * fbm(Vec3{x * .26f, 0, 8} + offset, 3);
            for (int j = 1; j <= 52; ++j) {
                float t = j / 52.f;
                float z = lerpf(base, -2.6f, smoothstep(0, 1, t));
                Break b = fracture(x + half_span, z, 3);
                vertex(y - run * t + 1.8f * b.depth * std::sin(kPi * t), z, tone(rock, .83f + b.tone), stone, face_part);
            }
            if (!i) stride = m.positions.size();
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    void rubble() {
        constexpr int kinds = 10;
        std::array<InstanceGroup, kinds> stones;
        for (int k = 0; k < kinds; ++k) {
            Prototype p;
            p.name = "Blast fragment";
            p.meshes.push_back(shard(seed.child("shard", k), 11 + k % 6, k < 5 ? 2 : 1, broken, rubble_part));
            stones[k].prototype_index = out.add_prototype(std::move(p));
        }
        double mass = 0;
        for (int i = 0; i < 10800; ++i) {
            Rng r(seed.child("clast", i));
            float x = r.range(-half_span, half_span);
            float d = r.range(.02f, 1.9f);
            float y = toe(x) + d;
            float z = talus(x, d);
            if (z < -.36f || r.chance(.45f * d)) continue;
            float u = r.uniform();
            float size = .019f + (.34f - .13f * d) * std::pow(u, 5.f);
            float bury = r.range(.05f, .42f);
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-.75f, .75f);
            float yaw = r.range(0, kTwoPi);
            Mat4 xf = Mat4::translation({x, y, z + size * (.38f - bury)}) * Mat4::rotation_axis(axis, angle) *
                      Mat4::rotation_z(yaw) * Mat4::scale(size);
            InstanceState st;
            st.instance_id = i;
            float v = r.range(.74f, 1.2f);
            float rust = r.chance(.2f) ? r.range(.1f, .4f) : 0;
            st.tint_scale = Vec3{1 + .12f * rust, 1 - .3f * rust, 1 - .62f * rust} * v;
            st.nir_scale = v;
            st.weathering = .5f * env.weathering;
            int kind = size > .13f ? r.range_int(0, 4) : r.range_int(5, kinds - 1);
            stones[kind].add(xf, st);
            mass += 2710.0 * 2.2 * size * size * size;
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
        out.estimated_mass_kg = mass + 2710.0 * 22 * 6 * 5;
    }

};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "quarry_benched_rock_wall";
    out.category = "geology.disturbed";
    Quarry asset(out, seed, params, env);
    asset.faces();
    asset.rubble();
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("quarry_benched_rock_wall", "geology.disturbed",
                    "Three-bench blasted quarry wall with half-cast drill holes, broken crest and talus",
                    generate_asset)
