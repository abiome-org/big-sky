#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Detail = MicroDetailType;
constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
float gauss(float x) { return std::exp(-x * x); }

// Uniform cells across the subject. Outside it they grow geometrically.
std::vector<float> stations(float lo, float hi, float cell, float before, float after, float growth) {
    std::vector<float> s;
    for (float d = 0, step = cell; d < before;) s.push_back(lo - (d = std::min(before, d + (step *= growth))));
    std::reverse(s.begin(), s.end());
    int n = int(std::ceil((hi - lo) / cell));
    for (int i = 0; i <= n; ++i) s.push_back(lerpf(lo, hi, float(i) / n));
    for (float d = 0, step = cell; d < after;) s.push_back(hi + (d = std::min(after, d + (step *= growth))));
    return s;
}

// +Y is seaward. Cordgrass marsh ends in a low eroding scarp at -Y, and the flat drains to the estuary.
struct Mudflat {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("estuary")).unit_sphere() * 33;
    PartId flat = out.register_part("Tidal mud and marsh peat", "terrain.mudflat");
    PartId pools = out.register_part("Rill and estuary water", "water.tidal");
    PartId logs = out.register_part("Stranded driftwood", "vegetation.deadwood");
    PartId weed = out.register_part("Wrack seaweed", "vegetation.algae");
    PartId pebbles = out.register_part("Stranded pebbles and shell", "ground.litter");
    PartId marsh = out.register_part("Smooth cordgrass", "vegetation.saltmarsh");
    MaterialId mud, water, silver, kelp, stone, blade, thatch;
    float half_length, half_width, tide, lush;

    static constexpr Vec4 wet{.058f, .047f, .034f, .068f}, drained{.118f, .096f, .07f, .14f}, peat{.05f, .038f, .024f, .1f}, native{.046f, .032f, .018f, .075f};

    struct Reach { // One step of a drainage channel, seaward to landward
        Vec2 a, b;
        float width, depth, bed;
    };
    std::vector<Reach> network;
    std::unordered_map<int64_t, std::vector<uint32_t>> lookup;

    Mudflat(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state) : out(asset), seed(key), env(state) {
        half_length = .5f * clampf(params.get_float("length", 14), 7, 36);
        half_width = .5f * clampf(params.get_float("width", 10), 6, 24);
        tide = -.7f + .1f * (env.moisture - .25f) + params.get_float("stage", 0);
        lush = smoothstep(.05f, .32f, env.season) * (1 - .85f * smoothstep(.6f, .85f, env.season));
        materials();
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::DampSoil);
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.patch_radius = 74;
        h.preferred_camera_dist = 2.6f * half_length;
        h.preferred_target_z = 0;
        CutoutVolume basin;
        basin.kind = CutoutVolume::Kind::ChannelTrough;
        basin.center = {0, 27, 0};
        basin.half_extents = {60, 34, 1};
        basin.target_z = -2.2f;
        basin.blend_width = 3;
        basin.surface_material = mat_id(B::DampSoil);
        out.cutouts.push_back(basin);
    }

    MaterialId mineral(const char* name, Detail detail, Vec4 c, float rough, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
        m.roughness = rough;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = c.xyz() * .75f;
        return out.custom_materials.register_material(m);
    }

    void materials() {
        auto& lib = out.custom_materials;
        mud = mineral("saturated_tidal_mud", Detail::LimeMortar, wet, .4f, .16f, 26);
        auto m = lib.get(mud);
        m.ior = 1.36f;
        m.coat_weight = .22f;
        m.coat_roughness = .13f;
        m.moisture_darkening = .3f;
        m.density_kg_m3 = 1650;
        m.thermal_emissivity = .97f;
        lib.set_material(m);
        silver = mineral("silvered_driftwood", Detail::LimeMortar, {.36f, .34f, .3f, .45f}, .86f, .15f, 75);
        m = lib.get(silver);
        m.density_kg_m3 = 430;
        m.combustibility = .55f;
        lib.set_material(m);
        stone = mineral("stranded_pebble", Detail::LimeMortar, {.17f, .158f, .138f, .2f}, .6f, .1f, 60);
        auto w = lib.get(mat_id(B::ShallowWater));
        w.name = "silty_tidal_water";
        w.reflectance = Spectrum12::from_rgb_and_nir({.034f, .034f, .023f}, .006f);
        w.transmittance = Spectrum12::from_rgb_and_nir({.14f, .16f, .1f}, .01f);
        w.bump_strength = .035f;
        w.bump_scale = 5;
        water = lib.register_material(w);
        auto leaf = [&](const char* name, Vec3 c, float nir, Vec3 t, float nir_t, float coat) {
            auto g = lib.get(mat_id(B::LiveGrass));
            g.name = name;
            g.reflectance = Spectrum12::from_rgb_and_nir(c, nir);
            g.transmittance = Spectrum12::from_rgb_and_nir(t, nir_t);
            g.coat_weight = coat;
            return lib.register_material(g);
        };
        kelp = leaf("dark_wrack", {.03f, .021f, .009f}, .2f, {.018f, .011f, .003f}, .1f, .5f);
        blade = leaf("spartina_blade", lerp({.24f, .185f, .085f}, {.082f, .112f, .034f}, lush), lerpf(.42f, .49f, lush), lerp({.11f, .085f, .03f}, {.05f, .078f, .014f}, lush), .32f, .2f);
        thatch = leaf("spartina_thatch", {.27f, .22f, .135f}, .42f, {.12f, .095f, .05f}, .27f, .06f);
    }

    float noise(Vec3 p, float f, int octaves = 4) const { return fbm(p * f + offset, octaves); }
    float scarp(float x) const { return -.42f * half_width + 1.5f * noise({x, 0, 3}, .2f, 3) + .5f * noise({x, 0, 5}, .9f, 3); }

    // Accretionary surface before drainage cuts it.
    float plain(float x, float y) const {
        Vec3 p{x, y, 0};
        float d = y - scarp(x), z = -.05f - .058f * std::max(0.f, d);
        z -= .12f * smoothstep(half_width, 3 * half_width, y) + .9f * smoothstep(2 * half_width, 7 * half_width, y);
        z += .11f * noise(p, .22f, 3) * smoothstep(0, 2, d) + .035f * noise(p, .9f, 3);
        float platform = .23f + .1f * noise(p, .35f, 3) + .035f * noise(p, 2.2f, 3);
        return lerpf(platform, z, smoothstep(-.32f, .26f, d + .12f * noise(p, 3, 2)));
    }

    // Headward-eroding tree: tributaries leave at acute angles and thin until they die out.
    void drain(Vec2 p, float heading, float width, float run, Seed key, int order) {
        Rng r(key);
        float step = .26f, side = r.chance(.5f) ? 1.f : -1.f, until = r.range(.5f, 1.3f), sway = r.uniform() * 9;
        for (float s = 0; s < run; s += step) {
            float t = s / run, w = width * (1 - .74f * t);
            if (w < .028f) return;
            float turn = heading + (.55f + .2f * order) * std::sin(1.5f * s / std::sqrt(width) * .55f + sway) + .24f * r.normal();
            Vec2 q = p + Vec2{std::cos(turn), std::sin(turn)} * step;
            if (q.y < scarp(q.x) - 1.6f + .5f * order) return;
            float depth = clampf(.6f * w + .035f, .03f, .26f);
            network.push_back({p, q, w, depth, plain(p.x, p.y) - depth});
            p = q;
            if ((until -= step) < 0 && order < 4) {
                float angle = turn + side * r.range(.5f, 1.05f), child = w * r.range(.42f, .7f), length = (run - s) * r.range(.4f, .85f);
                drain(p, angle, child, length, key.child("fork", uint64_t(s * 100)), order + 1);
                side = r.chance(.8f) ? -side : side;
                until = r.range(.45f, 1.35f) * std::sqrt(w / .2f + .35f);
            }
        }
    }

    static int64_t bucket(int i, int j) { return (int64_t(i) << 32) ^ uint32_t(j); }
    void drainage() {
        float mouth = half_width + 4.5f;
        drain({.24f * half_length, mouth}, -kHalfPi - .1f, .44f, 2 * half_width + 4, seed.child("trunk", 0), 0);
        drain({-.6f * half_length, mouth}, -kHalfPi + .16f, .27f, 1.7f * half_width + 3, seed.child("trunk", 1), 1);
        drain({1.15f * half_length, mouth}, -kHalfPi + .22f, .3f, 1.8f * half_width + 3, seed.child("trunk", 2), 1);
        drain({-1.5f * half_length, mouth}, -kHalfPi - .1f, .36f, 1.8f * half_width + 3, seed.child("trunk", 3), 1);
        for (uint32_t k = 0; k < network.size(); ++k) {
            const Reach& c = network[k];
            float pad = 2.6f * c.width + .15f;
            for (int j = int(std::floor(std::min(c.a.y, c.b.y) - pad)); j <= int(std::floor(std::max(c.a.y, c.b.y) + pad)); ++j)
                for (int i = int(std::floor(std::min(c.a.x, c.b.x) - pad)); i <= int(std::floor(std::max(c.a.x, c.b.x) + pad)); ++i) lookup[bucket(i, j)].push_back(k);
        }
    }

    struct Surface {
        float z, level, rill; // Bed, free-water stage (-9 when drained), incision mask
    };
    Surface sample(float x, float y) const {
        Vec3 p{x, y, 0};
        float base = plain(x, y), cutting = 0, stage = -9, d = y - scarp(x);
        if (auto it = lookup.find(bucket(int(std::floor(x)), int(std::floor(y)))); it != lookup.end())
            for (uint32_t k : it->second) {
                const Reach& c = network[k];
                Vec2 ab = c.b - c.a, ap = Vec2{x, y} - c.a;
                float t = saturate(dot(ap, ab) / dot(ab, ab));
                float r = length(ap - ab * t) / c.width + .3f * noise(p, 4, 2);
                cutting = std::max(cutting, c.depth * (1 - smoothstep(.3f, 1.35f, r)));
                if (r < 1.6f) stage = std::max(stage, c.bed + .42f * c.depth);
            }
        float open = smoothstep(.1f, .9f, d);
        // Ebb ripples: short-crested, steeper seaward.
        float warp = .35f * noise(p, .9f, 3) + .1f * noise(p, 3.1f, 2);
        float phase = kTwoPi * (y + .22f * x + warp) / .21f;
        float wave = (std::sin(phase) + .3f * std::sin(2 * phase + .8f)) * smoothstep(-.2f, .14f, noise({x, y, 11}, .45f, 3));
        float rill = saturate(cutting / .05f);
        float z = base - cutting + open * (.0085f * wave * (1 - rill) + .012f * noise(p, 4.5f, 3));
        // Standing films lie between ripple crests where the flat drains poorly.
        float film = smoothstep(-.02f, .2f, noise({x, y, 13}, .33f, 3)) * open;
        if (film > 0) stage = std::max(stage, base - .017f + .0145f * film);
        stage = std::max(stage, tide + .008f * noise({x * .6f, y * 1.4f, 17}, .9f, 3));
        for (const auto& s : sockets) { // Scour moats and settling around the logs
            float e = length(Vec2{x - s.x, y - s.y}) / s.z;
            if (e < 2.5f) z -= .035f * gauss(e - .9f) * open;
        }
        float hem = std::max(smoothstep(58, 63, std::abs(x)), std::max(smoothstep(-44, -50, y), smoothstep(58, 63, y)));
        z = lerpf(z, -.05f, hem);
        return {z, stage, rill};
    }
    std::vector<Vec3> sockets; // x, y, radius
    float ground(float x, float y) const { return sample(x, y).z; }

    void shore() {
        auto xs = stations(-half_length - 1.5f, half_length + 1.5f, .064f, 63 - half_length - 1.5f, 63 - half_length - 1.5f, 1.14f);
        auto ys = stations(-half_width - .8f, half_width + 1.8f, .064f, 45, 63 - half_width - 1.8f, 1.14f);
        size_t row = xs.size();
        std::vector<Surface> field;
        field.reserve(row * ys.size());
        for (float y : ys)
            for (float x : xs) field.push_back(sample(x, y));
        Mesh m;
        m.name = "Mudflat and marsh platform";
        m.default_material = mud;
        m.default_part = flat;
        for (size_t j = 0; j < ys.size(); ++j)
            for (size_t i = 0; i < row; ++i) {
                m.positions.push_back({xs[i], ys[j], field[j * row + i].z});
                if (!i || !j) continue;
                uint32_t c = j * row + i, d = c - 1, b = c - row, a = b - 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            const Surface& s = field[i];
            float d = p.y - scarp(p.x), high = smoothstep(.35f, -.25f, d);
            float dry = saturate(smoothstep(-.02f, .24f, noise({p.x, p.y, 19}, .4f, 4)) * (1 - s.rill) + .5f * smoothstep(1.4f, .2f, d)) * (1 - smoothstep(-.004f, -.02f, p.z - s.level));
            Vec4 c = mix(wet, drained, .8f * dry) * (1 + .4f * noise(p, 1.6f, 4));
            // Benthic diatom and green algal films tint the firmer flats.
            c = mix(c, {.062f, .068f, .022f, .24f}, .55f * smoothstep(.06f, .3f, noise({p.x, p.y, 23}, .7f, 4)) * (1 - s.rill));
            c = mix(c, {.034f, .029f, .023f, .042f}, .6f * s.rill);
            c = mix(c, peat * (1 + .7f * noise(p, 2.5f, 3)), high);
            c = mix(c, native, std::max(smoothstep(40, 58, std::abs(p.x)), smoothstep(-32, -44, p.y)));
            m.vertex_albedo.push_back(c);
            m.attrs[i].moisture = lerpf(lerpf(.85f, .3f, dry), .15f, high);
            m.attrs[i].color_jitter = .35f * gradient_noise(p * 6 + offset);
        }
        out.meshes.push_back(std::move(m));

        Mesh w;
        w.name = "Tidal water";
        w.default_material = water;
        w.default_part = pools;
        std::vector<int> id(field.size(), -1);
        for (size_t j = 1; j < ys.size(); ++j)
            for (size_t i = 1; i < row; ++i) {
                size_t c = j * row + i, corner[] = {c - row - 1, c - row, c, c - 1};
                bool wetted = false, bounded = true;
                for (size_t k : corner) {
                    wetted |= field[k].z < field[k].level - .001f;
                    bounded &= field[k].level > -8 && field[k].z < field[k].level + .16f;
                }
                if (!wetted || !bounded || ys[j] > 57 || std::abs(xs[i]) > 57) continue;
                uint32_t v[4];
                for (int k = 0; k < 4; ++k) {
                    int& slot = id[corner[k]];
                    if (slot < 0) {
                        slot = w.positions.size();
                        w.positions.push_back({xs[corner[k] % row], ys[corner[k] / row], field[corner[k]].level});
                    }
                    v[k] = slot;
                }
                w.indices.insert(w.indices.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
            }
        geom_ops::compute_normals(w);
        geom_ops::ensure_attrs(w);
        water_sheet = std::move(w);
    }
    Mesh water_sheet;

    uint32_t add_prototype(Prototype p) {
        uint32_t slot = out.instances.size(), id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        return slot;
    }

    // -- Driftwood -------------------------------------------------------

    struct Trunk {
        float x, off, yaw, len, r0, r1, lift, rise; // Offset seaward of the scarp; lift at the root and at the tip
        bool rooted;
    };
    static constexpr Trunk raft[] = {
        {-.38f, 1.35f, .13f, 5.6f, .235f, .1f, .13f, .06f, true},
        {.06f, .85f, .72f, 3.9f, .16f, .075f, .06f, .42f, false},
        {-.12f, 2.5f, -.42f, 3.4f, .13f, .055f, .05f, .3f, true},
        {.36f, 2.6f, .3f, 2.5f, .1f, .05f, .04f, .02f, false},
        {-.75f, 1.0f, -.25f, 2.3f, .11f, .06f, .05f, .03f, false},
        {.72f, 1.2f, .1f, 2.1f, .085f, .035f, .05f, .02f, true},
    };

    // Longitudinal checks and spiral grain in the relief as well as the tone.
    void limb(Mesh& m, std::vector<Vec3> path, float r0, float r1, Seed key, int sides, bool splintered = true) const {
        Rng r(key);
        float phase = r.range(0, 40), twist = r.range(-1.2f, 1.2f);
        int spans = path.size() - 1, steps = int(clampf(length(path[1] - path[0]) / std::max(.012f, .16f * r0), 3, 24));
        auto at = [&](float t) {
            t = clampf(t, 0, spans - .0001f);
            int i = int(t);
            float f = t - i;
            Vec3 a = path[std::max(0, i - 1)], b = path[i], c = path[i + 1], d = path[std::min(spans, i + 2)];
            return (b * 2 + (c - a) * f + (a * 2 - b * 5 + c * 4 - d) * (f * f) + (b * 3 - a - c * 3 + d) * (f * f * f)) * .5f;
        };
        int rings = spans * steps;
        uint32_t base = m.positions.size();
        Vec3 side = Basis::from_normal(normalize(at(.01f) - at(0))).tangent;
        for (int j = 0; j <= rings; ++j) {
            float t = float(j) / rings, s = t * spans;
            Vec3 c = at(s), dir = normalize(at(s + .02f) - at(s - .02f));
            side = normalize(side - dir * dot(side, dir));
            Vec3 other = cross(dir, side);
            float rad = lerpf(r0, r1, std::pow(t, .8f));
            if (splintered) rad *= 1 - .9f * smoothstep(1 - 1.6f * r1 / (spans * .4f), 1, t);
            for (int i = 0; i <= sides; ++i) {
                float a = kTwoPi * i / sides, spin = a + twist * t;
                Vec3 ring{std::cos(spin) * 2.4f, std::sin(spin) * 2.4f, t * spans * .45f + phase};
                float check = smoothstep(.12f, .42f, gradient_noise(ring * Vec3{2.3f, 2.3f, 1}));
                float fibre = gradient_noise(ring * Vec3{5, 5, 2}), knot = fbm(ring * .6f, 3);
                float k = 1 + .3f * knot + .07f * fibre - .2f * check;
                m.positions.push_back(c + (side * std::cos(a) + other * std::sin(a)) * (rad * k));
                m.uvs.push_back({float(i) / sides, t});
                float grey = 1 + .5f * fibre + .5f * knot - .62f * check;
                m.vertex_albedo.push_back((mix({.29f, .272f, .243f, .4f}, {.19f, .158f, .118f, .33f}, saturate(.35f + 1.5f * knot)) * clampf(grey, .22f, 1.35f)));
                if (i && j) {
                    uint32_t q = base + j * (sides + 1) + i;
                    m.indices.insert(m.indices.end(), {q - sides - 2, q - sides - 1, q, q - sides - 2, q, q - 1});
                }
            }
        }
    }

    void settle() {
        for (const auto& t : raft)
            for (float s = 0; s < t.len; s += .35f) {
                float x = t.x * half_length, y = scarp(x) + t.off;
                Vec3 p = Vec3{x, y, 0} + radial(t.yaw) * s;
                if (t.lift + (t.rise - t.lift) * s / t.len < .2f) sockets.push_back({p.x, p.y, 1.5f * t.r0});
            }
    }

    void driftwood() {
        Mesh m;
        m.name = "Driftwood tangle";
        m.default_material = silver;
        m.default_part = logs;
        for (size_t i = 0; i < std::size(raft); ++i) {
            const Trunk& t = raft[i];
            Rng r(seed.child("log", i));
            Vec3 dir = radial(t.yaw), across = cross(up, dir), root{t.x * half_length, 0, 0};
            root.y = scarp(root.x) + t.off;
            std::vector<Vec3> stem;
            float bow = r.range(-.3f, .3f), kink = r.range(1.5f, 4);
            for (int k = 0; k <= 8; ++k) {
                float s = k / 8.f;
                Vec3 p = root + dir * (t.len * s) + across * (bow * std::sin(kink * s) + .035f * r.normal());
                p.z = ground(p.x, p.y) + lerpf(t.lift, t.rise, s) + .35f * lerpf(t.r0, t.r1, s);
                stem.push_back(p);
            }
            limb(m, stem, t.r0, t.r1, seed.child("stem", i), int(clampf(230 * t.r0, 20, 48)));
            auto branch = [&](Vec3 p, Vec3 heading, float reach, float thick, float wander, uint64_t tag) {
                std::vector<Vec3> path{p};
                for (int k = 0; k < 5; ++k) {
                    heading = normalize(heading + r.unit_sphere() * wander);
                    p += heading * (reach / 5);
                    p.z = std::max(p.z, ground(p.x, p.y) + .3f * thick);
                    path.push_back(p);
                }
                limb(m, path, thick, thick * .22f, seed.child("limb", i * 64 + tag), int(clampf(230 * thick, 8, 20)));
            };
            int count = t.rooted ? 17 : 3;
            for (int k = 0; k < count; ++k) { // Root plate, or torn stubs at a snapped butt
                float a = kTwoPi * (k + .8f * r.uniform()) / count, reach = t.r0 * r.range(1.6f, 4.6f), thick = t.r0 * r.range(.16f, .4f);
                Vec3 radialwise = across * std::cos(a) + up * std::sin(a);
                branch(stem[0] + radialwise * (.35f * t.r0), normalize(radialwise - dir * r.range(.05f, .8f)), t.rooted ? reach : .4f * reach, thick, .4f, k);
            }
            for (int k = 0; k < 7; ++k) {
                float s = r.range(1.2f, 7.7f), a = r.range(.1f, 3.04f), reach = t.len * r.range(.05f, .27f), thick = t.r1 * r.range(.3f, .8f);
                Vec3 p = lerp(stem[int(s)], stem[int(s) + 1], s - int(s));
                branch(p, normalize(across * std::cos(a) + up * (.8f * std::sin(a)) + dir * r.range(.3f, 1.2f)), reach, thick, .3f, 32 + k);
            }
        }
        for (int i = 0; i < 46; ++i) { // Loose sticks in the drift line
            Rng r(seed.child("stick", i));
            float x = 1.25f * half_length * r.range(-1, 1), y = scarp(x) + .9f + .75f * r.normal(), len = r.range(.25f, 1.1f), rad = r.range(.009f, .027f), a = .7f * r.normal();
            std::vector<Vec3> path;
            for (int k = 0; k < 5; ++k) {
                Vec3 p = Vec3{x, y, 0} + radial(a + .09f * k * r.range(-1, 1)) * (len * k / 4.f);
                p.z = ground(p.x, p.y) + rad * .7f + .02f * r.uniform();
                path.push_back(p);
            }
            limb(m, path, rad, rad * .5f, seed.child("stick form", i), 8);
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    // -- Litter and plants -------------------------------------------------

    void wrack() {
        CurveSet c;
        c.name = "Wrack fronds";
        c.material = kelp;
        c.part = weed;
        for (int i = 0; i < 6200; ++i) {
            Rng r(seed.child("frond", i));
            bool line = i < 5000;
            float x = 1.5f * half_length * r.range(-1, 1), y = line ? scarp(x) + .75f + .5f * noise({x, 0, 29}, .5f, 3) * 3 + .2f * r.normal() : half_width * r.range(-.2f, 1.1f);
            if (noise({x, y, 31}, line ? .9f : .7f, 3) < (line ? -.08f : .2f)) continue;
            float a = r.uniform() * kTwoPi, len = r.range(.08f, .4f), w = r.range(.003f, .011f), curl = r.range(-1.2f, 1.2f);
            Vec3 p{x, y, 0};
            std::vector<Vec3> path;
            for (int k = 0; k < 6; ++k) {
                path.push_back({p.x, p.y, ground(p.x, p.y) + .008f + (line ? .045f : .01f) * r.uniform()});
                p += radial(a + curl * k * .4f) * (len / 5);
            }
            c.add_strand(path, {w * .4f, w, w * 1.2f, w, w * .8f, w * .2f}, r.range(-.9f, .9f));
        }
        out.curves.push_back(std::move(c));
        constexpr int forms = 5;
        uint32_t first = 0;
        for (int i = 0; i < forms; ++i) {
            Seed key = seed.child("pebble", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 4;
            o.fracture_strength = .12f;
            o.ridge_strength = .12f;
            o.micro_roughness = .01f;
            o.flatten_bottom = 0;
            o.material = stone;
            o.part = pebbles;
            float b = r.range(.65f, .9f), h = r.range(.35f, .6f);
            Prototype p;
            p.name = "Pebble";
            p.meshes.push_back(geom_ops::make_displaced_rock(key, {1, b, h}, o));
            geom_ops::ensure_attrs(p.meshes[0]);
            uint32_t slot = add_prototype(std::move(p));
            if (!i) first = slot;
        }
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("lag", i));
            float x = 1.3f * half_length * r.range(-1, 1), y = 1.25f * half_width * r.range(-.5f, 1), u = r.uniform(), size = .007f + .05f * u * u * u * u;
            Surface s = sample(x, y);
            float d = y - scarp(x), cover = noise({x, y, 37}, .55f, 3) + .32f * gauss((d - .8f) / .8f) + .16f * s.rill;
            if (d < .15f || cover < r.range(.02f, .34f)) continue;
            bool shell = r.chance(.12f);
            float yaw = r.uniform() * kTwoPi, tilt = r.range(-.35f, .35f), tone = shell ? r.range(2.4f, 3.4f) : r.range(.35f, 1.35f);
            InstanceState st;
            st.tint_scale = {tone, tone * .96f, tone * r.range(.84f, .98f)};
            st.nir_scale = tone;
            st.moisture = shell ? 0 : .35f;
            out.instances[first + r.range_int(0, forms - 1)].add(Mat4::translation({x, y, s.z + .1f * size}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt) * Mat4::scale({size, size, shell ? .5f * size : size}), st);
        }
    }

    void cordgrass() {
        constexpr int variants = 5;
        uint32_t first = 0;
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("cordgrass", v));
            CurveSet green, dead;
            green.name = "Cordgrass blades";
            dead.name = "Cordgrass thatch";
            green.material = blade;
            dead.material = thatch;
            green.part = dead.part = marsh;
            for (int i = 0; i < 150; ++i) { // Stiff culms, each carrying alternate arching leaves
                Vec2 d = r.disk();
                Vec3 root{d.x * .13f, d.y * .13f, -.06f}, lean = Vec3{d.x + .2f + .16f * r.normal(), d.y - .12f + .16f * r.normal(), 0} * .22f;
                float h = r.range(.38f, .86f) * (1 - .25f * length(d)), w = r.range(.0021f, .0038f), tint = r.range(-.8f, .8f);
                auto& set = r.chance(lerpf(.9f, .2f, lush)) ? dead : green;
                Vec3 tip = root + lean * h + up * (.78f * h);
                set.add_strand({root, root + lean * (.4f * h) + up * (.42f * h), tip, tip + lean * (.6f * h) + up * (.2f * h)}, {w, w, w * .8f, .0004f}, tint);
                for (int k = 0; k < 2; ++k) {
                    float s = r.range(.25f, .8f), a = r.uniform() * kTwoPi, len = h * r.range(.32f, .6f);
                    Vec3 q = lerp(root, tip, s), dir = radial(a);
                    set.add_strand({q, q + dir * (.3f * len) + up * (.55f * len), q + dir * (.85f * len) + up * (r.range(.35f, .75f) * len)}, {w * .9f, w * .8f, .0003f}, tint);
                }
            }
            Prototype p;
            p.name = "Cordgrass tussock";
            for (auto* c : {&green, &dead})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            uint32_t slot = add_prototype(std::move(p));
            if (!v) first = slot;
        }
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("stand", i));
            bool near = i < 5200, pioneer = i % 40 == 0;
            float x = near ? 1.5f * half_length * r.range(-1, 1) : 44 * r.range(-1, 1), u = r.uniform();
            float y = scarp(x) + (pioneer ? 1.6f * u : near ? .12f - 5.5f * u : -.3f - 38 * std::pow(u, 1.25f));
            float cover = noise({x, y, 43}, .38f, 3), edge = gauss((y - scarp(x) + .3f) / .6f);
            // Salt pans open inside the platform. The creek edge grows tallest.
            if (cover < (pioneer ? .1f : -.2f) - .2f * edge) continue;
            Surface s = sample(x, y);
            if (s.rill > .5f) continue;
            float yaw = r.range(-.7f, .7f), size = (pioneer ? r.range(.45f, .75f) : r.range(.7f, 1.15f)) * (1 + .22f * edge + .5f * cover), tone = r.range(.78f, 1.18f);
            InstanceState st;
            st.tint_scale = Vec3{tone * r.range(.94f, 1.14f), tone, tone};
            out.instances[first + r.range_int(0, variants - 1)].add(Mat4::translation({x, y, s.z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
    }

    void build() {
        drainage();
        settle();
        shore();
        driftwood();
        AttrBakeOptions bake;
        bake.ao_radius = .8f;
        geom_ops::populate_surface_attrs(out, bake);
        // Wetness is painted. The library's own ground damp would repeat it by absolute height.
        for (auto& m : out.meshes)
            for (auto& a : m.attrs) a.height_above_ground = 1;
        wrack();
        cordgrass();
        out.meshes.push_back(std::move(water_sheet));
        for (auto& m : out.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        out.bounds.min = {-half_length, -half_width, tide};
        out.bounds.max = {half_length, half_width, 1};
        out.estimated_mass_kg = 1650. * 4 * half_length * half_width * .5 + 480;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "tidal_mudflat_driftwood_bank";
    out.category = "geology.coastal";
    Mudflat bank(out, seed, params, env);
    bank.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("tidal_mudflat_driftwood_bank", "geology.coastal",
                    "Rippled estuarine mudflat with dendritic water-filled rills, driftwood tangle, wrack and cordgrass",
                    generate_asset)
