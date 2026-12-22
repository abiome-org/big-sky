#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;

constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec3 flat(Vec3 p) { return {p.x, p.y, 0}; }

struct Tundra {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId rim_part = out.register_part("Raised peat rims", "ground.peat");
    PartId basin_part = out.register_part("Polygon centres", "ground.tundra");
    PartId trough_part = out.register_part("Ice-wedge troughs", "ground.wetland");
    PartId water_part = out.register_part("Trough and thaw-pool water", "water.pool");
    PartId sedge_part = out.register_part("Arctic sedge", "vegetation.sedge");
    PartId cotton_part = out.register_part("Cottongrass", "vegetation.sedge");
    PartId lichen_part = out.register_part("Caribou lichen", "vegetation.lichen");
    PartId shrub_part = out.register_part("Dwarf birch", "vegetation.shrub");
    MaterialId mat, water, live, cured, cotton, lichen, stem, leaf;
    float radius, relief, trough_level, wet, autumn, winter;
    Vec3 shift;

    struct Cell {
        Vec3 c;
        float lift, pool;
    };
    std::vector<Cell> cells;

    struct Sample {
        int cell;
        float edge;    // metres to the nearest wedge axis
        float junction; // metres to the second-nearest wedge axis
    };

    Tundra(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        radius = .5f * clampf(params.get_float("diameter", 14), 6, 60);
        relief = clampf(params.get_float("relief", 1), .3f, 2);
        float spacing = clampf(params.get_float("polygon_size", 4.6f), 2.5f, 14);
        wet = saturate(.45f + .8f * env.moisture);
        autumn = smoothstep(.56f, .78f, env.season);
        winter = 1 - smoothstep(.04f, .2f, env.season);
        trough_level = -.13f + .08f * env.moisture;
        shift = r.unit_sphere() * 33;
        lattice(spacing);
        materials();
        auto& h = out.terrain_hint;
        h.patch_radius = 24;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = radius;
        h.scatter_grass = true;
        h.grass_density = .45f;
        h.preferred_target_z = .1f;
        h.preferred_camera_dist = 2 * radius;
        for (Vec2 e : {Vec2{.76f, .3f}, Vec2{.67f, .48f}, Vec2{.48f, .67f}, Vec2{.3f, .76f}}) {
            CutoutVolume c;
            c.kind = CutoutVolume::Kind::ChannelTrough;
            c.half_extents = {e.x * radius, e.y * radius, 2};
            c.target_z = -1.1f;
            c.blend_width = .1f * radius;
            c.surface_material = mat_id(B::DampSoil);
            out.cutouts.push_back(c);
        }
    }

    // Contraction cracks meet mostly at three-way junctions, so relaxed
    // hexagonal seeds give the right mix of five- and six-sided cells.
    void lattice(float spacing) {
        int n = int(std::ceil(radius / spacing)) + 2;
        Rng o(seed.child("origin"));
        float ox = o.range(-.5f, .5f) * spacing, oy = o.range(-.5f, .5f) * spacing, tilt = o.range(0, kPi / 3);
        Vec3 u = radial(tilt), v = radial(tilt + kHalfPi);
        for (int j = -n; j <= n; ++j)
            for (int i = -n; i <= n; ++i) {
                Rng r(seed.child("cell", uint64_t((j + 64) * 256 + i + 64)));
                float jx = r.range(-.24f, .24f), jy = r.range(-.24f, .24f);
                float x = (i + .5f * (j & 1) + jx) * spacing + ox, y = (j * .866f + jy) * spacing + oy;
                Cell c;
                c.c = u * x + v * y;
                c.lift = (r.range(-.02f, .06f) + .1f * std::exp(-square(length(c.c) / (.6f * radius)))) * relief;
                // Some basins hold a thaw pool, others have drained.
                c.pool = r.chance(.68f) ? r.range(.11f, .19f) : 0;
                cells.push_back(c);
            }
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::MossLichen));
        m.name = "Tundra peat and moss mat";
        m.weathering_tint = {.05f, .038f, .024f};
        m.bump_strength = .42f;
        m.bump_scale = 70;
        m.moisture_darkening = .4f;
        // Fibrous moss has no continuous interface to reflect the sky.
        m.ior = 1.18f;
        mat = lib.register_material(m);

        auto w = lib.get(mat_id(B::ShallowWater));
        w.name = winter > .5f ? "Frozen tannin water" : "Tannin-stained thaw water";
        w.reflectance = Spectrum12({.006f, .008f, .011f, .014f, .017f, .018f, .017f, .015f, .011f, .005f, .003f, .001f});
        w.transmittance = Spectrum12({.0002f, .0006f, .002f, .005f, .006f, .008f, .009f, .009f, .008f, .005f, .004f, .0003f});
        w.bump_strength = .02f;
        if (winter > .5f) {
            w.ior = 1.31f;
            w.bump_strength = 0;
        }
        water = lib.register_material(w);

        auto grass = lib.get(mat_id(B::LiveGrass));
        float turn = saturate(autumn + winter);
        grass.name = "Water sedge blade";
        grass.reflectance = Spectrum12::from_rgb_and_nir(lerp({.074f, .098f, .034f}, {.23f, .098f, .034f}, turn), .44f);
        grass.transmittance = Spectrum12::from_rgb_and_nir(lerp({.045f, .07f, .017f}, {.14f, .058f, .016f}, turn), .3f);
        live = lib.register_material(grass);
        auto dry = lib.get(mat_id(B::DryGrass));
        dry.name = "Cured sedge blade";
        dry.reflectance = Spectrum12::from_rgb_and_nir({.262f, .18f, .083f}, .41f);
        cured = lib.register_material(dry);
        dry.name = "Cottongrass bristle";
        dry.reflectance = Spectrum12::from_rgb_and_nir({.64f, .62f, .57f}, .68f);
        dry.transmittance = Spectrum12::from_rgb_and_nir({.24f, .235f, .22f}, .24f);
        cotton = lib.register_material(dry);
        dry.name = "Cladonia caribou lichen";
        dry.reflectance = Spectrum12({.18f, .215f, .25f, .295f, .325f, .33f, .325f, .31f, .36f, .44f, .48f, .49f});
        dry.transmittance = Spectrum12(.06f);
        dry.roughness = .9f;
        dry.coat_weight = 0;
        lichen = lib.register_material(dry);
        auto bark = lib.get(mat_id(B::PonderosaBarkFissure));
        bark.name = "Dwarf birch stem";
        bark.reflectance = Spectrum12::from_rgb_and_nir({.07f, .043f, .03f}, .19f);
        stem = lib.register_material(bark);
        grass.name = "Dwarf birch leaf";
        grass.reflectance = Spectrum12::from_rgb_and_nir(lerp({.05f, .074f, .022f}, {.27f, .05f, .02f}, turn), .46f);
        grass.transmittance = Spectrum12::from_rgb_and_nir(lerp({.04f, .066f, .014f}, {.2f, .04f, .01f}, turn), .32f);
        leaf = lib.register_material(grass);
    }

    // -- Ground ---------------------------------------------------------

    Sample locate(Vec3 p) const {
        Vec3 q = flat(p);
        q += Vec3{fbm(q * .62f + shift, 4), fbm(q * .62f + shift + Vec3(7), 4), 0} * .62f;
        q += Vec3{gradient_noise(q * 2.9f + shift), gradient_noise(q * 2.9f + shift + Vec3(5)), 0} * .09f;
        int best = 0;
        float d = 1e9f;
        for (size_t i = 0; i < cells.size(); ++i) {
            float e = length_sq(q - cells[i].c);
            if (e < d) d = e, best = int(i);
        }
        float a = 1e6f, b = 1e6f;
        for (size_t i = 0; i < cells.size(); ++i) {
            if (int(i) == best) continue;
            Vec3 n = cells[i].c - cells[best].c;
            float e = dot((cells[i].c + cells[best].c) * .5f - q, n) / length(n);
            if (e < a) b = a, a = e;
            else if (e < b) b = e;
        }
        return {best, a, b};
    }

    // One inside the mound, falling to zero along an uneven outer margin.
    float presence(Vec3 p) const {
        float r = length(flat(p)) / radius;
        return 1 - smoothstep(.65f, .86f, r + .24f * fbm(flat(p) * .42f + shift + Vec3(13), 4));
    }

    float trough_half(Vec3 p, const Sample& s) const {
        // Wedges widen where they intersect, and vary along their length.
        return .27f + .18f * fbm(p * .8f + shift + Vec3(19), 3) + .22f * std::exp(-s.junction * s.junction / .32f);
    }

    float rim(const Sample& s, float half) const {
        float d = (s.edge - half - .55f) / (s.edge < half + .55f ? .36f : .5f);
        return std::exp(-d * d);
    }

    float ground(Vec3 p, const Sample& s) const {
        p = flat(p);
        float on = presence(p), half = trough_half(p, s), r = length(p) / radius;
        const Cell& c = cells[s.cell];
        float bank = smoothstep(half * .4f, half + .78f, s.edge);
        float hollow = smoothstep(half + .85f, half + 1.45f, s.edge + .22f * fbm(p * 1.1f + shift + Vec3(17), 3));
        float interior = c.lift - (.03f + c.pool) * hollow;
        float crest = (.235f + .12f * fbm(p * .9f + shift, 3)) * relief * rim(s, half);
        float z = lerpf(trough_level - .22f - .1f * fbm(p * 1.7f + shift, 3), interior + crest, bank);
        // Moss cushions swell between dilation cracks. Submerged mud is flat.
        Vec2 cushion = worley_noise(p * 3.1f + shift);
        float dry = smoothstep(half + .02f, half + .5f, s.edge) * (1 - .65f * hollow * smoothstep(0, .08f, c.pool));
        z += dry * (.075f * std::max(0.f, 1 - 1.35f * cushion.x) + .05f * fbm(p * 2.4f + shift, 4) +
                    .014f * gradient_noise(p * 13));
        float crack = std::abs(gradient_noise(p * 1.15f + shift + Vec3(31)));
        z -= .06f * dry * rim(s, half) * (1 - smoothstep(0, .035f, crack));
        float rest = .03f + .02f * fbm(p * 1.3f + shift, 3);
        z = lerpf(rest, z, on);
        return z - .085f * smoothstep(.9f, 1, r + .07f * fbm(p * .9f + shift, 3));
    }
    static float square(float x) { return x * x; }

    float pool_level(const Sample& s) const {
        const Cell& c = cells[s.cell];
        if (c.pool <= 0) return -9;
        return c.lift - .1f + .1f * env.moisture;
    }

    float water_over(Vec3 p, const Sample& s) const {
        float half = trough_half(p, s);
        if (presence(p) < .55f) return -9;
        return s.edge < half + .7f ? trough_level : pool_level(s);
    }

    float lichen_cover(Vec3 p, const Sample& s, float half) const {
        float patch = fbm(p * 1.05f + shift + Vec3(3), 4) + .35f * fbm(p * 4.2f + shift, 3);
        return smoothstep(.1f, .3f, patch + .2f * rim(s, half) - .27f) * smoothstep(half + .22f, half + .5f, s.edge) *
               presence(p);
    }

    void surface() {
        float step = .046f * std::max(1.f, radius / 7);
        int n = int(2 * radius / step);
        Mesh m;
        m.name = "Patterned ground";
        m.default_material = mat;
        m.default_part = basin_part;
        std::vector<int> ids(size_t(n + 1) * (n + 1), -1);
        std::vector<float> level(ids.size(), -9);
        std::vector<Sample> where(ids.size());
        std::vector<PartId> part;
        const PhysicalMaterial field = out.custom_materials.get(mat_id(B::MossLichen));
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{-radius + step * i, -radius + step * j, 0};
                if (length(p) > radius) continue;
                size_t k = size_t(j) * (n + 1) + i;
                Sample s = locate(p);
                float half = trough_half(p, s), on = presence(p);
                p.z = ground(p, s);
                where[k] = s;
                level[k] = water_over(p, s);
                ids[k] = int(m.positions.size());
                m.positions.push_back(p);
                part.push_back(s.edge < half + .1f ? trough_part : s.edge < half + .85f ? rim_part : basin_part);

                float crown = rim(s, half);
                float moss = smoothstep(-.1f, .24f, fbm(p * 1.25f + shift, 4) + .05f);
                float russet = smoothstep(-.12f, .3f, fbm(p * .85f + shift + Vec3(9), 3) + .2f * crown);
                Vec3 peat{.024f, .016f, .011f};
                Vec3 green = lerp({.044f, .046f, .018f}, {.085f, .055f, .022f}, saturate(autumn + winter));
                Vec3 red = lerp({.098f, .033f, .012f}, {.13f, .031f, .012f}, autumn);
                Vec3 c = lerp(green, red, russet);
                float nir = lerpf(.31f, .27f, russet);
                // Bare frost-churned peat shows along the outer rim faces.
                float bare = saturate(1.25f * smoothstep(half + .42f, half + .1f, s.edge) + .92f * (1 - moss));
                c = lerp(c, peat, bare);
                nir = lerpf(nir, .065f, bare);
                float l = lichen_cover(p, s, half);
                c = lerp(c, {.29f, .285f, .22f}, .6f * l);
                nir = lerpf(nir, .45f, .6f * l);
                float litter = smoothstep(.15f, .5f, gradient_noise(p * 11) + .4f * gradient_noise(p * 31));
                c = lerp(c, {.12f, .082f, .04f}, .3f * litter * (1 - .6f * bare));
                float soaked = level[k] > -5 ? 1 - smoothstep(-.02f, .1f, p.z - level[k]) : 0;
                c = lerp(c, {.021f, .016f, .011f}, soaked);
                nir = lerpf(nir, .035f, soaked);
                c = lerp(field.reflectance.to_linear_srgb(), c, smoothstep(0, .6f, on));
                nir = lerpf(field.reflectance.nir_850nm(), nir, smoothstep(0, .6f, on));
                m.vertex_albedo.emplace_back(c, nir);
            }
        Mesh w;
        w.name = "Standing water";
        w.default_material = water;
        w.default_part = water_part;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                size_t k = size_t(j) * (n + 1) + i;
                const std::array<size_t, 4> at{k, k + 1, k + n + 2, k + n + 1};
                bool whole = true, flooded = false;
                float z = -9;
                for (size_t a : at) {
                    whole &= ids[a] >= 0;
                    if (ids[a] >= 0 && level[a] > m.positions[ids[a]].z) flooded = true, z = std::max(z, level[a]);
                }
                if (!whole) continue;
                for (int a : {0, 1, 2, 0, 2, 3}) m.indices.push_back(uint32_t(ids[at[a]]));
                m.face_parts.insert(m.face_parts.end(), 2, part[ids[k]]);
                // The feathered margin is the terrain's own moss.
                m.face_materials.insert(m.face_materials.end(), 2,
                                        presence(m.positions[ids[k]]) > .12f ? mat : mat_id(B::MossLichen));
                if (!flooded) continue;
                // Quads extend one sample past the waterline, below ground.
                uint32_t base = uint32_t(w.positions.size());
                for (size_t a : at) {
                    Vec3 p = m.positions[ids[a]];
                    w.positions.push_back({p.x, p.y, z});
                    w.normals.push_back(up);
                    w.uvs.push_back({p.x, p.y});
                }
                w.indices.insert(w.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
            }
        geom_ops::compute_normals(m);
        for (Vec3 p : m.positions) m.uvs.push_back({p.x, p.y});
        out.meshes.push_back(std::move(m));
        if (!w.empty()) out.meshes.push_back(std::move(w));
    }

    // -- Plants ---------------------------------------------------------

    static CurveSet curves(const char* name, MaterialId m, PartId part, CurveSet::CurveType type) {
        CurveSet c;
        c.name = name;
        c.material = m;
        c.part = part;
        c.type = type;
        return c;
    }

    template <size_t N> void commit(std::array<InstanceGroup, N>& groups) {
        for (auto& g : groups)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void sedges() {
        constexpr int variants = 8, heads = 4;
        std::array<InstanceGroup, variants> tufts;
        std::array<InstanceGroup, heads> cottons;
        for (int v = 0; v < variants + heads; ++v) {
            bool cottongrass = v >= variants;
            Seed key = seed.child("tuft", v);
            Prototype p;
            p.name = (cottongrass ? "Cottongrass " : "Sedge tuft ") + std::to_string(v);
            auto fresh = curves("Live blades", live, sedge_part, CurveSet::CurveType::FlatLinear);
            auto old = curves("Cured blades", cured, sedge_part, CurveSet::CurveType::FlatLinear);
            auto fluff = curves("Seed bristles", cotton, cotton_part, CurveSet::CurveType::FlatLinear);
            int blades = cottongrass ? 34 : 46;
            for (int k = 0; k < blades; ++k) {
                Rng r(key.child("blade", k));
                Vec2 d = r.disk();
                Vec3 dir{d.x, d.y, 0};
                float len = r.range(.06f, .19f), half = r.range(.0009f, .0018f), bend = r.range(.2f, .9f);
                float tint = r.range(-.8f, .8f);
                Vec3 lean = normalize(dir + radial(r.uniform() * kTwoPi) * .35f + Vec3{.25f, .1f, 0});
                std::vector<Vec3> pts;
                std::vector<float> w;
                for (int q = 0; q < 4; ++q) {
                    float t = q / 3.f, arch = bend * t * t;
                    pts.push_back(dir * .05f - up * .015f + lean * (len * (.15f * t + .6f * arch)) +
                                  up * (len * (t - .4f * arch * t)));
                    w.push_back(half * (1 - .85f * t * t));
                }
                bool dead = r.chance(.3f + .4f * autumn + .3f * winter);
                (dead ? old : fresh).add_strand(pts, w, tint);
            }
            for (int k = 0; cottongrass && k < 4; ++k) {
                Rng r(key.child("culm", k));
                Vec2 d = r.disk();
                float tall = r.range(.17f, .28f), lx = r.range(-.05f, .09f), ly = r.range(-.05f, .05f);
                Vec3 foot{d.x * .05f, d.y * .05f, -.01f}, top = foot + Vec3{lx, ly, tall};
                old.add_strand({foot, lerp(foot, top, .5f) + Vec3{0, 0, .01f}, top}, {.0011f, .001f, .0008f});
                for (int q = 0; q < 90; ++q) {
                    Vec3 u = r.unit_sphere();
                    float l = r.range(.011f, .019f);
                    Vec3 tip = top + (u + Vec3{.45f, .1f, -.05f}) * l;
                    fluff.add_strand({top, tip}, {.0006f, .0003f}, r.range(-.3f, .3f));
                }
            }
            for (auto* c : {&fresh, &old, &fluff})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            uint32_t id = out.add_prototype(std::move(p));
            if (cottongrass) cottons[v - variants].prototype_index = id;
            else tufts[v].prototype_index = id;
        }
        int count = int(460 * radius * radius);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sedge", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * radius * .98f, d.y * radius * .98f, 0};
            Sample s = locate(p);
            float half = trough_half(p, s), z = ground(p, s), level = water_over(p, s);
            float depth = level - z;
            // Emergent fringe at every waterline, sparser on dry crowns.
            float shore = level > -5 ? std::exp(-square((depth + .015f) / .055f)) : 0;
            float meadow = .09f + .55f * smoothstep(-.05f, .35f, fbm(p * .95f + shift + Vec3(27), 3));
            meadow *= 1 - .8f * lichen_cover(p, s, half);
            float thin = 1 - smoothstep(.72f, .97f, length(p) / radius + .3f * fbm(p * .6f + shift, 3));
            if (depth > .075f || !r.chance(saturate(.85f * shore + meadow) * thin)) continue;
            p.z = z;
            float size = r.range(.55f, 1.2f) * (1 + .3f * shore), turn = r.range(-.9f, .9f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.15f));
            Mat4 xf = Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::scale(size);
            if (winter < .5f && s.edge > half + .1f && r.chance(.07f))
                cottons[r.range_int(0, heads - 1)].add(xf, st);
            else
                tufts[r.range_int(0, variants - 1)].add(xf, st);
        }
        commit(tufts);
        commit(cottons);
    }

    // Reindeer lichen grows as interlocking, repeatedly forked podetia.
    void lichens() {
        constexpr int variants = 5;
        std::array<InstanceGroup, variants> groups;
        for (int v = 0; v < variants; ++v) {
            Seed key = seed.child("cladonia", v);
            Prototype p;
            p.name = "Lichen cushion " + std::to_string(v);
            auto c = curves("Podetia", lichen, lichen_part, CurveSet::CurveType::FlatLinear);
            for (int k = 0; k < 110; ++k) {
                Rng r(key.child("stalk", k));
                Vec2 d = r.disk();
                float rr = length(d), tall = .034f * std::sqrt(std::max(.08f, 1 - rr * rr));
                Vec3 foot{d.x * .058f, d.y * .058f, -.006f};
                float hx = r.range(-.006f, .006f), hy = r.range(-.006f, .006f), tint = r.range(-.6f, .6f);
                Vec3 fork = foot + Vec3{hx + d.x * .006f, hy + d.y * .006f, tall};
                c.add_strand({foot, fork}, {.0016f, .0013f}, tint);
                for (int q = 0; q < 4; ++q) {
                    Vec3 u = r.unit_sphere();
                    u.z = std::abs(u.z) * .8f;
                    c.add_strand({fork, fork + u * r.range(.006f, .013f)}, {.0013f, .0005f}, tint);
                }
            }
            p.curves.push_back(std::move(c));
            groups[v].prototype_index = out.add_prototype(std::move(p));
        }
        int count = int(230 * radius * radius);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("lichen", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * radius * .95f, d.y * radius * .95f, 0};
            Sample s = locate(p);
            float half = trough_half(p, s), cover = lichen_cover(p, s, half);
            if (!r.chance(1.1f * cover)) continue;
            p.z = ground(p, s);
            if (p.z < water_over(p, s) + .02f) continue;
            float size = r.range(.6f, 1.5f), turn = r.uniform() * kTwoPi;
            InstanceState st;
            float t = r.range(.78f, 1.12f);
            st.tint_scale = Vec3(t);
            st.nir_scale = t;
            groups[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::scale(size), st);
        }
        commit(groups);
    }

    // Prostrate Betula nana hugging the better-drained rims.
    void shrubs() {
        constexpr int variants = 4;
        std::array<InstanceGroup, variants> groups;
        for (int v = 0; v < variants; ++v) {
            Seed key = seed.child("birch", v);
            Prototype p;
            p.name = "Dwarf birch " + std::to_string(v);
            auto wood = curves("Creeping stems", stem, shrub_part, CurveSet::CurveType::RoundBSpline);
            Mesh leaves;
            leaves.name = "Round leaves";
            leaves.default_material = leaf;
            leaves.default_part = shrub_part;
            leaves.double_sided = true;
            for (int k = 0; k < 13; ++k) {
                Rng r(key.child("stem", k));
                Vec3 dir = radial(kTwoPi * k / 13 + r.range(-.3f, .3f));
                float len = r.range(.1f, .24f), rise = r.range(.03f, .1f);
                std::vector<Vec3> pts;
                std::vector<float> w;
                for (int q = 0; q < 5; ++q) {
                    float t = q / 4.f;
                    float wander = .02f * gradient_noise(Vec3{t * 3, float(k), float(v)} + shift);
                    pts.push_back(dir * (len * t) + cross(up, dir) * wander + up * (rise * std::sqrt(t) - .01f));
                    w.push_back(.0032f * (1 - .7f * t));
                }
                wood.add_strand(pts, w);
                int count = winter > .5f ? 0 : 17;
                for (int q = 0; q < count; ++q) {
                    float t = r.range(.25f, 1) * 3.999f;
                    int j = int(t);
                    Vec3 at = lerp(pts[j], pts[j + 1], t - j);
                    float turn = r.uniform() * kTwoPi, size = r.range(.0045f, .008f), tilt = r.range(.1f, .8f);
                    Vec3 x = normalize(radial(turn) + up * tilt * .5f), n = normalize(up + r.unit_sphere() * .7f);
                    Vec3 y = normalize(cross(n, x));
                    uint32_t base = uint32_t(leaves.positions.size());
                    Vec3 c = at + x * size * 1.1f;
                    constexpr int sides = 7;
                    for (int a = 0; a < sides; ++a) {
                        Vec3 e = radial(kTwoPi * a / sides);
                        leaves.positions.push_back(c + (x * e.x + y * e.y) * size);
                        leaves.uvs.push_back({.5f + .5f * e.y, .5f + .5f * e.x});
                    }
                    for (uint32_t a = 1; a + 1 < sides; ++a)
                        leaves.indices.insert(leaves.indices.end(), {base, base + a, base + a + 1});
                }
            }
            p.curves.push_back(std::move(wood));
            if (!leaves.empty()) {
                geom_ops::compute_normals(leaves);
                p.meshes.push_back(std::move(leaves));
            }
            groups[v].prototype_index = out.add_prototype(std::move(p));
        }
        int count = int(45 * radius * radius);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("shrub", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * radius * .93f, d.y * radius * .93f, 0};
            Sample s = locate(p);
            float half = trough_half(p, s), z = ground(p, s);
            float want = rim(s, half) * smoothstep(-.05f, .3f, fbm(p * .7f + shift + Vec3(35), 3));
            if (z < water_over(p, s) + .1f || !r.chance(.8f * want * presence(p))) continue;
            p.z = z;
            float size = r.range(.65f, 1.4f), turn = r.uniform() * kTwoPi;
            InstanceState st;
            st.tint_scale = Vec3(r.range(.75f, 1.15f));
            groups[r.range_int(0, variants - 1)].add(
                Mat4::translation(p) * Mat4::rotation_z(turn) * Mat4::scale(size), st);
        }
        commit(groups);
    }

    bool build() {
        surface();
        sedges();
        lichens();
        shrubs();
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .35f;
        geom_ops::populate_surface_attrs(out, bake);
        Mesh& soil = out.meshes.front();
        for (size_t i = 0; i < soil.attrs.size(); ++i) {
            auto& a = soil.attrs[i];
            Vec3 p = soil.positions[i];
            a.color_jitter = .5f * gradient_noise(p * 3.3f + shift);
            a.moisture = saturate(wet * .4f * smoothstep(.1f, -.2f, p.z)) * presence(p);
            a.height_above_ground = 0;
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 900.0 * kPi * radius * radius * .6;
        return true;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "permafrost_patterned_mound";
    out.category = "geology.tundra";
    return Tundra(out, seed, params, env).build();
}
} // namespace

SIERRA_DEFINE_ASSET("permafrost_patterned_mound", "geology.tundra",
                    "Arctic ice-wedge polygons with raised peat rims, flooded troughs, thaw pools, sedge and lichen",
                    generate_asset)
