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

struct Crater {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float radius, depth, half;
    Vec3 offset;
    std::vector<float> lawn; // Turf cover at each vertex of the ground sheet
    Vec4 turf, loam, subsoil, gravel, soot, ash;
    MaterialId sod, earth, scorched, rock, steel, sheet_metal;
    PartId pit_part = out.register_part("Scorched pit floor", "geology.disturbed.crater_floor");
    PartId wall_part = out.register_part("Excavated crater wall", "geology.disturbed.crater_wall");
    PartId rim_part = out.register_part("Raised ejecta rim", "geology.disturbed.crater_rim");
    PartId ray_part = out.register_part("Radial ejecta blanket", "geology.disturbed.ejecta");
    PartId clod_part = out.register_part("Thrown dirt clods", "geology.disturbed.clod");
    PartId rock_part = out.register_part("Shattered rock", "geology.disturbed.rubble");
    PartId metal_part = out.register_part("Twisted charred metal", "debris.metal");
    PartId turf_part = out.register_part("Surrounding turf", "vegetation.grass");

    Crater(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state), radius(.5f * clampf(params.get_float("diameter", 10), 4, 20)),
          depth(clampf(params.get_float("depth", 2.4f), .8f, 5)), half(radius * 2) {
        offset = Rng(seed.child("blast")).unit_sphere() * 27;
        auto& t = out.terrain_hint;
        t.slope_deg = -9;
        t.relief_amplitude = 0;
        t.patch_radius = 26;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.accent_radius = 13;
        t.grass_density = 1.3f;
        t.preferred_camera_dist = 12;
        t.preferred_target_z = -.3f;
        Cut pit;
        pit.kind = Cut::Kind::ChannelTrough;
        pit.half_extents = {half - 1.6f, half - 1.6f, depth};
        pit.target_z = -depth - 1.2f;
        pit.blend_width = .8f;
        pit.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pit);

        auto& lib = out.custom_materials;
        sod = mat_id(B::MossLichen);
        turf = reflectance(lib.get(sod));
        auto m = lib.get(mat_id(B::SierraSoil));
        m.name = "Ejected subsoil";
        m.reflectance = Spectrum12::from_rgb_and_nir({.17f, .115f, .066f}, .24f);
        m.weathering_tint = {.12f, .083f, .05f};
        m.bump_scale = 36;
        m.bump_strength = .5f;
        subsoil = reflectance(m);
        earth = lib.register_material(m);
        m.name = "Scorched earth";
        m.reflectance = Spectrum12::from_rgb_and_nir({.0125f, .0118f, .011f}, .016f);
        m.weathering_tint = {.016f, .014f, .012f};
        m.moisture_darkening = .1f;
        m.roughness = .97f;
        m.ior = 1.2f;
        scorched = lib.register_material(m);
        m = lib.get(mat_id(B::LimeMortar));
        m.name = "Shattered greywacke";
        m.reflectance = Spectrum12::from_rgb_and_nir({.17f, .162f, .148f}, .2f);
        m.weathering_tint = {.1f, .08f, .055f};
        m.bump_scale = 30;
        m.bump_strength = .42f;
        m.density_kg_m3 = 2690;
        rock = lib.register_material(m);
        m = lib.get(mat_id(B::RustedSteel));
        m.name = "Fire-scaled steel";
        m.reflectance = Spectrum12::from_rgb_and_nir({.082f, .042f, .026f}, .1f);
        m.metallic = .12f;
        m.weathering_tint = {.075f, .036f, .02f};
        steel = lib.register_material(m);
        m.name = "Charred sheet metal";
        m.reflectance = Spectrum12::from_rgb_and_nir({.05f, .043f, .038f}, .055f);
        m.metallic = .3f;
        m.roughness = .66f;
        sheet_metal = lib.register_material(m);
        loam = {.07f, .048f, .029f, .125f};
        gravel = {.245f, .205f, .15f, .3f};
        soot = {.0125f, .0118f, .011f, .016f};
        ash = {.2f, .19f, .175f, .2f};
    }

    float natural(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, {}, seed);
    }
    float outline(Vec3 dir) const {
        return radius * (1 + .085f * fbm(dir * 1.6f + offset, 3)) +
               .16f * facet(seed.child("notch"), dir * 3.4f + Vec3(5), .8f);
    }
    // Discrete ejecta jets. Each has its own bearing, breadth and throw, so
    // the rays stay unequal and separate with distance.
    float rays(Vec3 dir, float beyond) const {
        float w = 0;
        float a = std::atan2(dir.y, dir.x);
        for (int i = 0; i < 27; ++i) {
            Rng r(seed.child("ray", i));
            float bearing = kTwoPi * (i + r.range(-.42f, .42f)) / 27;
            float spread = r.range(.028f, .09f);
            float run = radius * (.34f + .74f * std::pow(r.uniform(), 1.4f));
            float gain = r.range(.45f, 1);
            float d = std::remainder(a - bearing + .035f * std::sin(beyond * 1.3f + i), kTwoPi);
            w = std::max(w, gain * bell(d / spread) * (1 - smoothstep(.55f * run, run, beyond)));
        }
        return w;
    }

    struct Ground {
        float z;
        Vec4 color;
        float turf, char_, ejecta, wall;
    };
    Ground ground(float x, float y) const {
        Vec3 p{x, y, 0};
        float r = std::hypot(x, y);
        Vec3 dir = r > 1e-4f ? p / r : Vec3{1, 0, 0};
        float edge = outline(dir), q = r / edge, beyond = r - edge;
        float n = fbm(p * .9f + offset, 4), fine = gradient_noise(p * 5.7f + offset);
        // Blast-parallel streaks: slow along the radius, quick across it.
        Vec3 fan = dir * 5.5f + up * (r * .42f);
        float streak = fbm(fan + offset, 4);
        float plane = natural(x, y);
        float jet = rays(dir, std::max(0.f, beyond));
        float rough = std::abs(facet(seed.child("lump"), p * 2.3f, .9f));
        float lump = std::abs(facet(seed.child("crumb"), p * 5.1f, .9f));
        float crest = .56f * (1 + .55f * fbm(dir * 3.2f + offset, 3)) + .24f * jet;
        Ground g{};
        float z;
        if (q < 1) {
            float bowl = std::pow(q, 2.5f);
            z = -depth + (depth + crest) * bowl;
            // Slumped terraces and rills on the freshly oversteepened wall.
            float steep = smoothstep(.3f, .62f, q) * smoothstep(1, .86f, q);
            z += steep * (.12f * streak + .055f * facet(seed.child("slump"), Vec3{dir.x * 5, dir.y * 5, r * 1.1f}, .8f));
            z += .1f * n + .055f * rough + .025f * lump + .012f * fine;
            // Secondary scour cone at the point of detonation.
            z -= .3f * bell(std::hypot(x - .35f, y + .25f) / 1.05f);
            g.wall = smoothstep(.4f, .6f, q);
        } else {
            float decay = std::pow(q, -5.2f) * (1 - smoothstep(.25f, .8f, q - 1));
            float blanket = saturate(1.15f * decay + .85f * jet + .25f * streak * decay);
            z = crest * decay + blanket * (.055f * rough + .035f * lump) + .11f * jet * decay;
            z += .018f + .02f * std::max(0.f, n) + .014f * fine * blanket;
            g.ejecta = blanket;
        }
        float bury = q < 1 ? 1 : smoothstep(.12f, .34f, g.ejecta + .22f * fine + .2f * n);
        g.turf = 1 - bury;
        // Soil horizons exposed in the wall, buried by overturned subsoil at the rim.
        float below = z;
        Vec4 horizon = mix(gravel, subsoil, smoothstep(-1.7f, -.95f, below + .35f * n));
        horizon = mix(horizon, loam, smoothstep(-.42f, -.12f, below + .16f * n) * (1 - smoothstep(.1f, .4f, below)));
        Vec4 thrown = mix(subsoil, loam, saturate(.66f + 1.5f * n + .4f * streak));
        thrown = mix(thrown, gravel, .5f * smoothstep(.15f, .5f, streak));
        Vec4 col = mix(horizon, thrown, smoothstep(.86f, 1.02f, q));
        col = tone(col, 1 + .3f * n + .2f * fine - .25f * (lump - .5f));
        // Soot concentrates in the pit and feathers outward between the jets.
        float reach = .8f + .5f * streak + .22f * n;
        g.char_ = q < 1 ? 1 - smoothstep(reach - .08f, reach + .26f, q) : 0;
        float singe = .74f * smoothstep(-.15f, .32f, streak + .3f * jet) * std::exp(-2.1f * std::max(0.f, q - .7f));
        g.char_ = std::max(g.char_, singe);
        float smudge = smoothstep(.1f, .5f, gradient_noise(p * 1.7f + offset) + .4f * fine);
        Vec4 burnt = mix(soot, ash, .05f * smudge * smoothstep(.05f, .4f, q));
        col = mix(col, tone(burnt, 1 + .5f * n + .4f * fine), .985f * smoothstep(0, .62f, g.char_));
        Vec4 field = mix(turf, tone(loam, .8f), .5f * std::exp(-1.2f * beyond) * (q < 1 ? 0 : 1));
        col = mix(col, field, g.turf);
        float rim = std::min(half - std::abs(x), half - std::abs(y));
        float in = smoothstep(0, .8f, rim);
        g.color = mix(turf, col, smoothstep(0, .5f, rim));
        g.turf = std::max(g.turf, 1 - smoothstep(.1f, .5f, rim));
        g.z = plane + lerpf(-.018f, z, in);
        return g;
    }

    void sheet() {
        std::vector<float> axis;
        // Fine cells over the crater, relaxing across the outlying turf.
        for (float t = 0; t < half;) {
            axis.push_back(t);
            t += t < radius * 1.25f ? .053f : .085f;
        }
        axis.push_back(half);
        std::vector<float> xs;
        for (size_t i = axis.size() - 1; i > 0; --i) xs.push_back(-axis[i]);
        xs.insert(xs.end(), axis.begin(), axis.end());
        uint32_t n = xs.size();
        Mesh m;
        m.name = "Crater surface";
        m.default_material = earth;
        m.default_part = pit_part;
        m.positions.reserve(n * n);
        std::vector<Ground> g;
        for (float y : xs)
            for (float x : xs) {
                Ground v = ground(x, y);
                // Shear the grid nodes a little so slopes do not show its axes.
                m.positions.push_back({x, y, v.z});
                m.uvs.push_back({x, y});
                m.vertex_albedo.push_back(v.color);
                SurfaceAttrs a;
                a.color_jitter = .6f * gradient_noise(Vec3{x, y, 0} * 2.7f + offset);
                a.moisture = .25f * env.moisture * v.wall;
                m.attrs.push_back(a);
                g.push_back(v);
                lawn.push_back(v.turf);
            }
        for (uint32_t j = 0; j + 1 < n; ++j)
            for (uint32_t i = 0; i + 1 < n; ++i) {
                uint32_t a = j * n + i, b = a + 1, c = b + n, d = a + n;
                if ((i + j) & 1)
                    m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
                else
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                bool grass = g[a].turf > .5f;
                bool burnt = g[a].char_ + .25f * gradient_noise(m.positions[a] * 9) > .5f;
                float r = length(Vec2{m.positions[a].x, m.positions[a].y});
                PartId part = grass ? turf_part : g[a].wall > .5f ? wall_part : r < radius * .6f ? pit_part
                              : r < radius * 1.28f                ? rim_part
                                                                  : ray_part;
                for (int k = 0; k < 2; ++k) {
                    m.face_materials.push_back(grass ? sod : burnt ? scorched : earth);
                    m.face_parts.push_back(part);
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Tumbled pieces fall along the jets and thin out with range.
    void ejecta() {
        constexpr int kinds = 9, lumps = 6;
        std::array<InstanceGroup, kinds> stones;
        std::array<InstanceGroup, lumps> clods;
        for (int k = 0; k < kinds; ++k) {
            Prototype p;
            p.name = "Rock fragment";
            p.meshes.push_back(shard(seed.child("shard", k), 10 + k % 6, k < 5 ? 2 : 1, rock, rock_part));
            stones[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int k = 0; k < lumps; ++k) {
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 16;
            o.fracture_strength = .22f;
            o.ridge_strength = .34f;
            o.micro_roughness = .07f;
            o.flatten_bottom = 0;
            o.material = earth;
            o.part = clod_part;
            Prototype p;
            p.name = "Earth clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", k), {1, .82f, .66f}, o));
            clods[k].prototype_index = out.add_prototype(std::move(p));
        }
        double mass = 0;
        for (int i = 0; i < 17000; ++i) {
            Rng r(seed.child("throw", i));
            float a = r.range(0, kTwoPi);
            Vec3 dir{std::cos(a), std::sin(a), 0};
            float edge = outline(dir);
            float u = r.uniform();
            float rr = i % 4 ? edge * (.93f + .8f * u * u) : edge * std::sqrt(u);
            float x = dir.x * rr, y = dir.y * rr;
            if (std::max(std::abs(x), std::abs(y)) > half - .3f) continue;
            float beyond = std::max(0.f, rr - edge);
            float jet = rays(dir, beyond);
            float keep = rr < edge * .9f ? .34f : saturate(.72f * std::exp(-1.5f * beyond) + .8f * jet + .05f);
            if (!r.chance(keep)) continue;
            bool stone = r.chance(rr < edge * .9f ? .55f : .36f);
            float v = r.uniform();
            float size = .016f + (stone ? .17f : .2f) * std::pow(v, 5.5f);
            if (i < 34) size = r.range(.16f, .4f), stone = i % 3 != 0;
            Ground g = ground(x, y);
            Vec3 p{x, y, g.z + size * r.range(-.1f, .38f)};
            Vec3 axis = r.unit_sphere();
            float angle = r.range(-1.2f, 1.2f), yaw = r.range(0, kTwoPi);
            Mat4 xf = Mat4::translation(p) * Mat4::rotation_axis(axis, angle) * Mat4::rotation_z(yaw) * Mat4::scale(size);
            InstanceState st;
            st.instance_id = i;
            float scorch = saturate(1.3f * g.char_ * r.range(.55f, 1.2f));
            float value = r.range(.62f, 1.25f) * (1 - .9f * scorch);
            st.tint_scale = Vec3(value);
            st.nir_scale = value;
            if (stone)
                stones[size > .1f ? r.range_int(0, 4) : r.range_int(5, kinds - 1)].add(xf, st);
            else
                clods[r.range_int(0, lumps - 1)].add(xf, st);
            mass += (stone ? 2690.0 : 1450.0) * 2 * size * size * size;
        }
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& g : clods)
            if (g.count()) out.instances.push_back(std::move(g));
        out.estimated_mass_kg = mass + 1500.0 * kPi * radius * radius * depth * .45;
    }

    // Plate torn along ragged edges, then curled and crumpled by the blast.
    Mesh plate(Seed key) const {
        Rng r(key);
        constexpr int nx = 34, ny = 24;
        float w = 1, l = r.range(.5f, .85f), curl = r.range(1.1f, 2.7f), twist = r.range(-1.1f, 1.1f);
        float fold = r.range(-.4f, .4f), crease = r.range(.5f, 1.2f);
        Vec3 shift = r.unit_sphere() * 9;
        std::vector<Vec3> mid;
        std::vector<uint8_t> keep;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = 2.f * i / nx - 1, v = 2.f * j / ny - 1;
                float torn = .8f + .3f * fbm(Vec3{u, v, 0} * 2.2f + shift, 4) +
                             .14f * facet(key, Vec3{u, v, 0} * 3.3f, .8f);
                keep.push_back(std::max(std::abs(u), std::abs(v)) < torn);
                float a = u * curl * .5f;
                Vec3 p{std::sin(a) / (curl * .5f) * w, v * l, (1 - std::cos(a)) / (curl * .5f)};
                float d = v - fold - .4f * u;
                p.z += crease * std::max(0.f, d) * l;
                p.y -= .3f * crease * std::max(0.f, d) * l;
                p.z += .11f * fbm(Vec3{u, v, 0} * 2.6f + shift, 3) + .035f * std::abs(gradient_noise(Vec3{u, v, 0} * 7 + shift));
                p = Mat4::rotation_y(twist * v).transform_point(p);
                mid.push_back(p);
            }
        Mesh top;
        top.positions = mid;
        auto cell = [&](int i, int j) {
            if (i < 0 || j < 0 || i >= nx || j >= ny) return false;
            int a = j * (nx + 1) + i;
            return keep[a] && keep[a + 1] && keep[a + nx + 1] && keep[a + nx + 2];
        };
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i)
                if (cell(i, j)) {
                    uint32_t a = j * (nx + 1) + i, b = a + 1, c = b + nx + 1, d = c - 1;
                    top.indices.insert(top.indices.end(), {a, b, c, a, c, d});
                }
        geom_ops::compute_normals(top);
        Mesh m;
        m.default_material = sheet_metal;
        m.default_part = metal_part;
        uint32_t n = mid.size();
        for (float side : {.007f, -.007f})
            for (uint32_t i = 0; i < n; ++i) {
                m.positions.push_back(mid[i] + top.normals[i] * side);
                m.uvs.push_back({mid[i].x, mid[i].y});
                float blister = smoothstep(.02f, .4f, fbm(mid[i] * 3 + shift, 4));
                m.vertex_albedo.push_back(mix({.03f, .027f, .025f, .034f}, {.074f, .036f, .021f, .09f}, blister));
            }
        for (size_t i = 0; i < top.indices.size(); i += 3) {
            uint32_t a = top.indices[i], b = top.indices[i + 1], c = top.indices[i + 2];
            m.indices.insert(m.indices.end(), {a, b, c, a + n, c + n, b + n});
        }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                if (!cell(i, j)) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, c = b + nx + 1, d = c - 1;
                auto wall = [&](uint32_t p, uint32_t q) {
                    m.indices.insert(m.indices.end(), {q, p, p + n, q, p + n, q + n});
                };
                if (!cell(i, j - 1)) wall(a, b);
                if (!cell(i + 1, j)) wall(b, c);
                if (!cell(i, j + 1)) wall(c, d);
                if (!cell(i - 1, j)) wall(d, a);
            }
        geom_ops::compute_normals(m);
        return m;
    }
    // Rolled section bent through plastic hinges and sheared at the ends.
    Mesh bar(Seed key, bool angle) const {
        Rng r(key);
        std::vector<SweepKnot> path;
        Vec3 p, d{1, 0, 0};
        for (int i = 0; i < 6; ++i) {
            path.push_back({p, Vec2(1)});
            Vec3 kick = r.unit_sphere();
            d = normalize(d + kick * (i == 2 ? .95f : .3f));
            p += d * .36f;
        }
        std::vector<Vec2> profile;
        if (angle)
            profile = {{-.035f, -.035f}, {.035f, -.035f}, {.035f, -.027f}, {-.027f, -.027f}, {-.027f, .035f}, {-.035f, .035f}};
        else
            for (int i = 0; i < 12; ++i)
                profile.push_back({.024f * std::cos(kTwoPi * i / 12), .024f * std::sin(kTwoPi * i / 12)});
        SweepOptions o;
        o.up = {.1f, .2f, 1};
        o.steps_per_span = 6;
        o.cap_ends = !angle;
        o.material = steel;
        o.part = metal_part;
        Mesh m = geom_ops::sweep_profile(profile, path, o);
        Vec3 mid;
        for (auto& k : path) mid += k.position / 6.f;
        for (auto& q : m.positions) q -= mid;
        return m;
    }

    void metal() {
        std::array<InstanceGroup, 9> groups;
        for (int k = 0; k < 9; ++k) {
            Prototype p;
            p.name = k < 5 ? "Torn plate" : "Bent section";
            Seed key = seed.child("wreck", k);
            p.meshes.push_back(k < 5 ? plate(key) : bar(key, k % 2));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("wreckage", i));
            float a = r.range(0, kTwoPi), u = r.uniform();
            float rr = i < 9 ? radius * r.range(.15f, .72f) : radius * r.range(.92f, 1.62f);
            // Keep several of the larger plates on the open near rim.
            if (i >= 9 && i < 15) a = r.range(.6f, 2.6f), rr = radius * r.range(.98f, 1.25f);
            float x = rr * std::cos(a), y = rr * std::sin(a);
            if (std::max(std::abs(x), std::abs(y)) > half - .5f) continue;
            int kind = i % 9;
            bool flat = kind < 5;
            float size = flat ? .07f + .36f * u * u : r.range(.35f, .8f);
            if (i < 15 && flat) size = r.range(.3f, .52f);
            Vec3 axis = r.unit_sphere();
            float tilt = r.range(-.8f, .8f), yaw = r.range(0, kTwoPi);
            Vec3 p{x, y, ground(x, y).z + size * (flat ? .2f : .1f)};
            InstanceState st;
            st.instance_id = 40000 + i;
            st.tint_scale = Vec3(r.range(.7f, 1.35f));
            groups[kind].add(Mat4::translation(p) * Mat4::rotation_axis(axis, tilt) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void grass() {
        // Three states: standing sward, blast-flattened and singed stubble.
        std::array<InstanceGroup, 9> groups;
        float cured = saturate(.42f + 1.5f * std::abs(env.season - .4f) - .3f * env.moisture);
        for (int k = 0; k < 9; ++k) {
            int state = k / 3;
            CurveSet green, dry;
            green.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            green.part = dry.part = turf_part;
            Rng r(seed.child("tuft", k));
            for (int i = 0; i < 44; ++i) {
                Vec2 d = r.disk();
                float h = r.range(.08f, .25f) * (state == 2 ? .5f : 1), w = r.range(.0012f, .0026f);
                float push = state == 0 ? .14f : state == 1 ? 1.25f : .7f;
                float rise = state == 1 ? .42f : .93f;
                Vec3 base{d.x * .11f, d.y * .11f, -.03f};
                Vec3 lean = Vec3{d.x * .5f + push, d.y * .5f, 0} * h;
                bool brown = r.chance(state ? .85f : cured);
                float tint = r.range(-.8f, .8f);
                (brown ? dry : green).add_strand({base, base + lean * .3f + up * (h * .62f * rise), base + lean + up * (h * rise)},
                                                 {w, w * .8f, .0002f}, tint);
            }
            Prototype p;
            p.name = state == 0 ? "Standing grass" : state == 1 ? "Flattened grass" : "Singed grass";
            if (!green.empty()) p.curves.push_back(std::move(green));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            groups[k].prototype_index = out.add_prototype(std::move(p));
        }
        int tries = int(11000 * (1 - .9f * env.burn_severity));
        for (int i = 0; i < tries; ++i) {
            Rng r(seed.child("sward", i));
            float x = r.range(-half + .1f, half - .1f);
            float y = r.range(-half + .1f, half - .1f);
            float rr = std::hypot(x, y);
            if (rr < radius) continue;
            Ground g = ground(x, y);
            float rim = half - rr - .9f * fbm(Vec3{x, y, 5} * .5f + offset, 2);
            float patch = fbm(Vec3{x, y, 2} * 1.1f + offset, 3);
            if (g.turf < .5f || !r.chance(saturate(.5f + .6f * patch) * smoothstep(0, 2.4f, rim))) continue;
            float beyond = rr / radius - 1;
            int state = beyond < .2f + .25f * r.uniform() ? 2 : beyond < .4f + .45f * r.uniform() ? 1 : 0;
            float yaw = state ? std::atan2(y, x) + r.range(-.25f, .25f) : r.range(0, kTwoPi);
            float size = r.range(.6f, 1.45f), v = r.range(.72f, 1.2f) * (state == 2 ? .22f : 1);
            InstanceState st;
            st.instance_id = 50000 + i;
            st.tint_scale = Vec3(v);
            st.nir_scale = state == 2 ? .3f : 1;
            groups[state * 3 + r.range_int(0, 2)].add(Mat4::translation({x, y, g.z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        sheet();
        ejecta();
        metal();
        grass();
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "impact_blast_crater";
    out.category = "geology.disturbed";
    Crater asset(out, seed, params, env);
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

SIERRA_DEFINE_ASSET("impact_blast_crater", "geology.disturbed",
                    "Excavated blast crater with a rayed ejecta rim, scorched floor and thrown debris", generate_asset)
