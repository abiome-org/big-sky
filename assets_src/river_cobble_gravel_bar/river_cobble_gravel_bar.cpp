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
Vec4 shade(Vec4 c, float s) { return c * s; }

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

// X follows the current. The bar divides the main channel (+Y) from a shallow chute (-Y).
struct GravelBar {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("reach")).unit_sphere() * 37;
    PartId bed = out.register_part("Bar gravel and channel bed", "terrain.gravel");
    PartId creek = out.register_part("Creek water", "water.stream");
    PartId clasts = out.register_part("Rounded river cobbles", "geology.cobble");
    PartId shingle = out.register_part("Pebble pavement", "geology.gravel");
    PartId snag = out.register_part("Stranded driftwood snag", "vegetation.deadwood");
    PartId sedge = out.register_part("Riparian sedge", "vegetation.sedge");
    PartId wrack = out.register_part("Flood wrack twigs", "ground.litter");
    MaterialId gravel, water, stone, bleached, twig, blade, straw;
    float half_length, half_width, crest, level, lush;

    // Dry, freshly wetted and submerged fines between the clasts, linear RGB and 850 nm.
    static constexpr Vec4 dry{.215f, .185f, .144f, .25f}, damp{.062f, .052f, .039f, .08f},
        silt{.115f, .1f, .066f, .13f}, floodplain{.185f, .162f, .134f, .219f};

    GravelBar(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state)
        : out(asset), seed(key), env(state) {
        half_length = .5f * clampf(params.get_float("length", 16), 7, 30);
        half_width = .5f * clampf(params.get_float("width", 9), 4, 16);
        crest = clampf(params.get_float("height", .62f), .25f, 1.4f);
        // Stage follows the wetness of the catchment.
        level = -.52f + .22f * (env.moisture - .25f) + params.get_float("stage", 0);
        lush = smoothstep(.05f, .3f, env.season) * (1 - .75f * smoothstep(.66f, .9f, env.season));
        materials();
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.patch_radius = 48;
        h.accent_radius = 3;
        h.preferred_camera_dist = 22;
        h.preferred_target_z = level + .3f;
        CutoutVolume cut;
        cut.kind = CutoutVolume::Kind::ChannelTrough;
        cut.center = {0, half_width - 1.6f, 0};
        cut.half_extents = {46, half_width + 6.3f, 1};
        cut.target_z = level - 1.3f;
        cut.blend_width = 1.1f;
        cut.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(cut);
    }

    MaterialId mineral(const char* name, Detail detail, Vec4 c, float rough, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(B::GravelRoad));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
        m.roughness = rough;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = c.xyz() * .72f;
        return out.custom_materials.register_material(m);
    }

    void materials() {
        auto& lib = out.custom_materials;
        gravel = mineral("bar_gravel_fines", Detail::SoilGravel, dry, .9f, .5f, 42);
        stone = mineral("river_worn_clast", Detail::LimeMortar, {.3f, .29f, .27f, .33f}, .74f, .11f, 60);
        bleached = mineral("sun_bleached_driftwood", Detail::LimeMortar, {.34f, .315f, .275f, .44f}, .86f, .16f, 75);
        twig = mineral("flood_wrack", Detail::None, {.15f, .115f, .08f, .27f}, .9f, 0, 1);
        for (auto id : {bleached, twig}) {
            auto m = lib.get(id);
            m.density_kg_m3 = 420;
            m.combustibility = .72f;
            lib.set_material(m);
        }
        auto w = lib.get(mat_id(B::ShallowWater));
        w.name = "clear_creek_water";
        w.reflectance = Spectrum12::from_rgb_and_nir({.012f, .019f, .015f}, .002f);
        w.transmittance = Spectrum12::from_rgb_and_nir({.5f, .64f, .56f}, .035f);
        w.bump_strength = .085f;
        w.bump_scale = 6.5f;
        water = lib.register_material(w);
        auto leaf = [&](const char* name, Vec3 c, float nir, Vec3 t, float nir_t) {
            auto g = lib.get(mat_id(B::LiveGrass));
            g.name = name;
            g.reflectance = Spectrum12::from_rgb_and_nir(c, nir);
            g.transmittance = Spectrum12::from_rgb_and_nir(t, nir_t);
            g.coat_roughness = .35f;
            return lib.register_material(g);
        };
        blade = leaf("sedge_blade", lerp({.2f, .165f, .085f}, {.058f, .092f, .026f}, lush), lerpf(.42f, .5f, lush),
                     lerp({.1f, .08f, .035f}, {.04f, .075f, .012f}, lush), .32f);
        straw = leaf("sedge_thatch", {.29f, .225f, .12f}, .44f, {.13f, .1f, .045f}, .28f);
    }

    float noise(Vec3 p, float f, int octaves = 4) const { return fbm(p * f + offset, octaves); }
    float terrain(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
    }

    // Teardrop planform: blunt head upstream, drawn-out tail. One marks the low-water margin.
    float planform(Vec3 p) const {
        float u = .88f * p.x / half_length, v = .84f * p.y / half_width;
        v += .13f * std::sin(2.3f * u + .5f) + .34f * noise({p.x, p.y, 3}, .22f, 3);
        float body = u < 0 ? 1 : 1 + .85f * u * u;
        return std::pow(std::pow(std::abs(u), 2.5f) + std::pow(std::abs(v) * body, 2.1f), .44f) +
               .16f * noise({p.x, p.y, 9}, .8f, 3);
    }

    float bank_line(float x, float side) const { // Lateral position of the bank toe
        float bend = 1.6f * noise({x, side * 20, 1}, .09f, 3) + .5f * noise({x, side * 9, 1}, .5f, 3);
        return side > 0 ? 2 * half_width + 3.7f + bend : -half_width - 4.1f + bend;
    }

    float height(float x, float y) const {
        Vec3 p{x, y, 0};
        float r = planform(p);
        // Thalweg against the +Y side, riffle in the chute, second-order bars up and downstream.
        float main = smoothstep(-.5f, 4, y), away = smoothstep(half_length + 2, half_length + 13, std::abs(x));
        float floor = level - lerpf(.13f, .5f, main) + .2f * noise({x, y * 1.7f, 5}, .3f);
        floor += away * (1.15f * noise({x * .55f, y * 1.4f, 7}, .16f, 3) + .06f);
        float top = level + crest * (1.02f - .22f * x / half_length);
        float z = lerpf(top, floor, smoothstep(.05f, 1.42f, r));
        // Flow-parallel gravel ribs and scour swales across the crest.
        z += .24f * noise({x * .4f, y * 1.6f, 11}, .52f, 3) * smoothstep(1.1f, .5f, r);
        z += .035f * noise(p, 2.4f, 3) + .016f * noise(p, 7, 2);
        for (float side : {-1.f, 1.f}) {
            float d = side * (y - bank_line(x, side));
            z = std::max(z, lerpf(z, .02f + .16f * noise(p, .55f, 3), smoothstep(-1.5f, .9f, d)));
        }
        z = lerpf(z, .02f, smoothstep(38, 44, std::abs(x)));
        return z;
    }

    // Above the footprint of the graded trough, sink the hem just below the terrain.
    float ground(float x, float y) const {
        float edge = std::max(smoothstep(43, 50, std::abs(x)), smoothstep(half_width + 32, half_width + 42, std::abs(y)));
        return lerpf(std::max(height(x, y), terrain(x, y) + .012f), terrain(x, y) - .035f, edge);
    }

    // Splash and capillary rise leave an irregular dark band above the waterline.
    float wetness(Vec3 p) const {
        float h = p.z - level + .13f * noise({p.x, p.y, 15}, 1.1f, 4);
        return 1 - smoothstep(.085f, .2f + .2f * env.moisture, h);
    }

    Vec4 bed_tone(Vec3 p) const {
        float wet = wetness(p), below = smoothstep(.01f, -.06f, p.z - level);
        float sorting = noise({p.x, p.y * 1.5f, 19}, .9f, 4);
        Vec4 c = shade(dry, 1 + .55f * sorting);
        // Silt and organic drapes settle in the swales and on the wooded banks.
        c = mix(c, {.142f, .11f, .074f, .19f}, .75f * smoothstep(.02f, .26f, noise({p.x * .5f, p.y, 23}, .7f, 3)));
        c = mix(c, damp, wet);
        c = mix(c, shade(silt, 1 + .8f * noise(p, .8f, 3)), below);
        float bank = std::max(smoothstep(-1.9f, -.5f, bank_line(p.x, -1) - p.y), smoothstep(-1.9f, -.5f, p.y - bank_line(p.x, 1)));
        c = mix(c, shade({.088f, .072f, .044f, .16f}, 1 + .7f * sorting), .92f * bank);
        float margin = std::max(smoothstep(half_width + 20, half_width + 38, std::abs(p.y)), smoothstep(34, 45, std::abs(p.x)));
        return mix(c, floodplain, margin);
    }

    void substrate() {
        auto xs = stations(-half_length - 3, half_length + 3, .09f, 42, 42, 1.06f);
        auto ys = stations(-half_width - 5, half_width + 7, .09f, 40, 40, 1.065f);
        Mesh m;
        m.name = "Bar and channel bed";
        m.default_material = gravel;
        m.default_part = bed;
        for (size_t j = 0; j < ys.size(); ++j)
            for (size_t i = 0; i < xs.size(); ++i) {
                m.positions.push_back({xs[i], ys[j], ground(xs[i], ys[j])});
                m.uvs.push_back({xs[i], ys[j]});
                quad(m, i, j, xs.size());
            }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            m.vertex_albedo.push_back(bed_tone(p));
            auto& a = m.attrs[i];
            a.moisture = .75f * wetness(p);
            a.color_jitter = .7f * gradient_noise(p * 5 + offset);
        }
        out.meshes.push_back(std::move(m));
    }

    static void quad(Mesh& m, size_t i, size_t j, size_t row) {
        if (!i || !j) return;
        uint32_t c = j * row + i, d = c - 1, b = c - row, a = b - 1;
        m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    }

    float surface(float x, float y) const {
        Vec3 p{x, y, 0};
        float depth = saturate((level - height(x, y)) / .4f);
        // Standing wavelets are steepest over the shallow riffles, and lean across the current.
        float riffle = .4f + .6f * smoothstep(.75f, .15f, depth);
        float train = std::sin(9.5f * x + 3 * y + 9 * noise(p, .5f, 3)) * smoothstep(-.12f, .25f, noise({x, y, 31}, .35f, 3));
        return level + riffle * (.0065f * train + .034f * noise({x * 1.3f, y * .8f, 27}, 1.7f, 3)) * smoothstep(0, .2f, depth);
    }

    void stream() {
        auto xs = stations(-half_length - 3, half_length + 3, .145f, 40, 40, 1.08f);
        auto ys = stations(-half_width - 5, half_width + 7, .145f, 3, half_width + 4, 1.08f);
        Mesh m;
        m.name = "Creek surface";
        m.default_material = water;
        m.default_part = creek;
        std::vector<int> id(xs.size() * ys.size(), -1);
        std::vector<char> flooded(id.size());
        for (size_t j = 0; j < ys.size(); ++j)
            for (size_t i = 0; i < xs.size(); ++i) flooded[j * xs.size() + i] = ground(xs[i], ys[j]) < level + .02f;
        for (size_t j = 1; j < ys.size(); ++j)
            for (size_t i = 1; i < xs.size(); ++i) {
                size_t c = j * xs.size() + i, corner[] = {c - xs.size() - 1, c - xs.size(), c, c - 1};
                if (std::none_of(corner, corner + 4, [&](size_t k) { return flooded[k]; })) continue;
                uint32_t v[4];
                for (int k = 0; k < 4; ++k) {
                    int& slot = id[corner[k]];
                    if (slot < 0) {
                        float x = xs[corner[k] % xs.size()], y = ys[corner[k] / xs.size()];
                        slot = m.positions.size();
                        m.positions.push_back({x, y, surface(x, y)});
                        m.uvs.push_back({x, y});
                    }
                    v[k] = slot;
                }
                m.indices.insert(m.indices.end(), {v[0], v[1], v[2], v[0], v[2], v[3]});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    // -- Clasts ----------------------------------------------------------

    static constexpr int forms = 9;
    uint32_t cobble_group = 0, pebble_group = 0;

    void add_prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
    }

    void clast_forms() {
        for (int coarse = 1; coarse >= 0; --coarse) {
            (coarse ? cobble_group : pebble_group) = out.instances.size();
            for (int i = 0; i < forms; ++i) {
                Seed key = seed.child(coarse ? "cobble" : "pebble", i);
                Rng r(key);
                RockOptions o;
                o.subdivisions = coarse ? 3 : 2;
                o.fracture_planes = 5;
                o.fracture_strength = .13f;
                o.ridge_strength = .17f;
                o.micro_roughness = .012f;
                o.flatten_bottom = 0;
                o.material = stone;
                o.part = coarse ? clasts : shingle;
                float b = r.range(.62f, .9f), c = r.range(.34f, .6f);
                Prototype p;
                p.name = coarse ? "Cobble" : "Pebble";
                p.meshes.push_back(geom_ops::make_displaced_rock(key, {1, b, c}, o));
                Mesh& m = p.meshes.front();
                // Quartz veins and foliation bands survive abrasion.
                Vec3 grain = r.unit_sphere();
                float vein = r.range(-.4f, .4f), banding = r.range(0, .3f);
                bool veined = r.chance(.45f);
                geom_ops::ensure_attrs(m);
                for (size_t k = 0; k < m.positions.size(); ++k) {
                    Vec3 q = m.positions[k];
                    float d = dot(q, grain) + .12f * fbm(q * 2 + offset, 3);
                    Vec4 tone = shade({.3f, .29f, .27f, .33f}, 1 + banding * std::sin(17 * d) + .5f * fbm(q * 3 + offset, 3));
                    if (veined && coarse) tone = mix(tone, {.52f, .49f, .44f, .55f}, .8f * smoothstep(.09f, .03f, std::abs(d - vein)));
                    m.vertex_albedo.push_back(tone);
                    m.attrs[k].height_above_ground = 1;
                }
                add_prototype(std::move(p));
            }
        }
    }

    // Mixed upland provenance: granitoid, greywacke, basalt, sandstone, quartzite, jasper.
    static Vec3 lithology(Rng& r) {
        static constexpr Vec3 rocks[] = {{.86f, .84f, .82f}, {.62f, .61f, .6f}, {.33f, .335f, .35f},
                                         {.98f, .8f, .59f},  {1.38f, 1.32f, 1.22f}, {.68f, .44f, .34f}, {.6f, .64f, .54f}};
        static constexpr float share[] = {.3f, .24f, .15f, .14f, .07f, .04f, .06f};
        float u = r.uniform();
        int i = 0;
        while (i < 6 && u > share[i]) u -= share[i++];
        return rocks[i] * r.range(.78f, 1.2f);
    }

    struct Spacing { // Rejects clasts that would interpenetrate their neighbours
        float cell = .5f;
        std::unordered_map<int64_t, std::vector<Vec3>> cells;
        static int64_t key(int i, int j) { return (int64_t(i) << 32) ^ uint32_t(j); }
        bool claim(float x, float y, float r) {
            int i = int(std::floor(x / cell)), j = int(std::floor(y / cell));
            for (int b = -1; b <= 1; ++b)
                for (int a = -1; a <= 1; ++a)
                    for (Vec3 q : cells[key(i + a, j + b)])
                        if (std::hypot(q.x - x, q.y - y) < .74f * (q.z + r)) return false;
            cells[key(i, j)].push_back({x, y, r});
            return true;
        }
    };

    void lay(Rng& r, float x, float y, float size, uint32_t group) {
        Vec3 foot{x, y, ground(x, y)};
        // Discs shingle against each other and dip upstream.
        float yaw = kHalfPi + .55f * r.normal();
        float dip = -clampf(.33f + .2f * r.normal(), -.15f, .85f);
        float roll = .16f * r.normal(), stretch = r.range(.82f, 1.2f);
        int form = r.range_int(0, forms - 1);
        InstanceState s;
        s.tint_scale = lithology(r);
        float lift = size * r.range(.02f, .26f);
        foot.z += lift;
        float wet = wetness({x, y, foot.z}), below = smoothstep(0, -.08f, foot.z - level);
        // Dust and desiccated biofilm bleach the exposed pavement.
        s.tint_scale = lerp(lerp(s.tint_scale, Vec3{.95f, .87f, .74f}, .22f), s.tint_scale * .42f, wet);
        s.tint_scale = lerp(s.tint_scale, s.tint_scale * Vec3{.95f, .93f, .62f}, below);
        s.nir_scale = luminance(s.tint_scale);
        s.moisture = .56f * wet;
        s.weathering = -.35f * wet;
        out.instances[group + form].add(Mat4::translation(foot) * Mat4::rotation_y(dip) * Mat4::rotation_x(roll) *
                                            Mat4::rotation_z(yaw) * Mat4::scale({size * stretch, size, size}), s);
    }

    void clast_cover() {
        clast_forms();
        Spacing space;
        // Head-of-bar armour is coarsest. Clasts fine downstream and upslope.
        for (int i = 0; i < 24000; ++i) {
            Rng r(seed.child("armour", i));
            float x = r.range(-half_length - 4, half_length + 4), y = r.range(-half_width - 4.5f, half_width + 7);
            float u = r.uniform(), q = planform({x, y, 0});
            float head = smoothstep(.6f, -1, x / half_length), rim = std::exp(-std::pow((q - .95f) / .3f, 2.f));
            float patch = noise({x * .6f, y * 1.3f, 41}, .55f, 3);
            float size = lerpf(.04f, .1f + .17f * head, u * u * u) * (1 + .5f * rim);
            if (!r.chance(saturate(.62f + .3f * rim + .3f * head + 1.7f * patch - .25f * smoothstep(1.15f, 1.5f, q)))) continue;
            if (space.claim(x, y, size)) lay(r, x, y, size, cobble_group);
        }
        for (int i = 0; i < 62000; ++i) {
            Rng r(seed.child("shingle", i));
            float x = r.range(-half_length - 2, half_length + 2), y = r.range(-half_width - 2.5f, half_width + 2.5f);
            float u = r.uniform(), size = .012f + .036f * u * u;
            if (planform({x, y, 0}) > 1.15f) continue;
            if (!r.chance(saturate(.66f + 1.6f * noise({x, y, 47}, 1.2f, 3)))) continue;
            lay(r, x, y, size, pebble_group);
        }
        // Lag stones in the channel and on both cut banks.
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("lag", i));
            float spread = r.range(-1, 1), x = 34 * spread * std::abs(spread), y = r.range(-half_width - 8, 2 * half_width + 6);
            float u = r.uniform(), size = .035f + .2f * u * u * u * u;
            if (std::abs(x) < half_length + 4 && y > -half_width - 4 && y < half_width + 7) continue;
            if (space.claim(x, y, size)) lay(r, x, y, size, cobble_group);
        }
    }

    // -- Driftwood -------------------------------------------------------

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
                m.vertex_albedo.push_back(shade(mix({.35f, .325f, .285f, .45f}, {.25f, .2f, .145f, .38f}, saturate(.35f + 1.5f * knot)), clampf(grey, .22f, 1.35f)));
                if (i && j) {
                    uint32_t q = base + j * (sides + 1) + i;
                    m.indices.insert(m.indices.end(), {q - sides - 2, q - sides - 1, q, q - sides - 2, q, q - 1});
                }
            }
        }
    }

    void driftwood() {
        Rng r(seed.child("snag"));
        Mesh m;
        m.name = "Driftwood snag";
        m.default_material = bleached;
        m.default_part = snag;
        // The root wad grounds first and the stem swings downstream.
        float yaw = r.range(-.52f, -.34f), len = .29f * half_length * 2;
        Vec3 dir = radial(yaw), root = Vec3{-.39f * half_length, .3f * half_width, 0};
        std::vector<Vec3> stem;
        for (int i = 0; i <= 7; ++i) {
            float t = i / 7.f;
            Vec3 p = root + dir * (len * t) + cross(up, dir) * (.24f * std::sin(3.4f * t) + .05f * r.normal());
            p.z = ground(p.x, p.y) + lerpf(.21f, .035f, smoothstep(0, .75f, t)) + .035f * r.normal();
            stem.push_back(p);
        }
        limb(m, stem, .19f, .085f, seed.child("stem"), 44);
        for (int i = 0; i < 15; ++i) {
            Rng b(seed.child("root", i));
            float a = kTwoPi * (i + .7f * b.uniform()) / 15, reach = b.range(.34f, .82f);
            Vec3 out_dir = cross(up, dir) * std::cos(a) + up * std::sin(a);
            Vec3 p = stem[0] - dir * .02f + out_dir * .05f, heading = normalize(out_dir - dir * b.range(.1f, .75f));
            std::vector<Vec3> path{p};
            for (int k = 0; k < 4; ++k) {
                heading = normalize(heading + b.unit_sphere() * .42f - dir * .08f);
                p += heading * (reach / 4);
                path.push_back(p);
            }
            float thick = b.range(.035f, .08f);
            limb(m, path, thick, thick * .2f, seed.child("root form", i), 14);
        }
        for (int i = 0; i < 6; ++i) {
            Rng b(seed.child("stub", i));
            float t = b.range(1.6f, 6.6f), f = t - int(t), a = b.range(.25f, 2.9f), reach = b.range(.18f, .95f);
            Vec3 p = lerp(stem[int(t)], stem[int(t) + 1], f);
            Vec3 heading = normalize(cross(up, dir) * std::cos(a) + up * (.75f * std::sin(a)) + dir * b.range(.35f, 1.1f));
            std::vector<Vec3> path{p};
            for (int k = 0; k < 4; ++k) {
                heading = normalize(heading + b.unit_sphere() * .3f);
                p += heading * (reach / 4);
                path.push_back(p);
            }
            float thick = b.range(.024f, .05f);
            limb(m, path, thick, thick * .35f, seed.child("stub form", i), 14);
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.estimated_mass_kg += 95;
        out.meshes.push_back(std::move(m));
    }

    // -- Vegetation ------------------------------------------------------

    void tussocks() {
        constexpr int variants = 5;
        uint32_t first = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("sedge", v));
            CurveSet green, dead;
            green.name = "Sedge blades";
            dead.name = "Sedge thatch";
            green.material = blade;
            dead.material = straw;
            green.part = dead.part = sedge;
            int count = v < 3 ? 210 : 95;
            for (int i = 0; i < count; ++i) {
                Vec2 d = r.disk();
                float h = r.range(.24f, .56f) * (1 - .35f * length(d)), width = r.range(.0016f, .0034f), shade = r.range(-.8f, .8f);
                float splay = r.range(.28f, .75f);
                Vec3 stray{r.normal(), r.normal(), 0}, lean = (Vec3{d.x + .22f, d.y, 0} * splay + stray * .06f) * h;
                Vec3 root{d.x * .095f, d.y * .095f, -.04f};
                bool old = r.chance(lerpf(.85f, .2f, lush));
                float droop = old ? .5f : r.range(.72f, .98f);
                (old ? dead : green).add_strand({root, root + lean * .2f + up * (.42f * h), root + lean * .62f + up * (.82f * h), root + lean * 1.2f + up * (droop * h)},
                                                {width, width, width * .7f, .0003f}, shade);
            }
            Prototype p;
            p.name = "Sedge tussock";
            for (auto* c : {&green, &dead})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            add_prototype(std::move(p));
        }
        auto plant = [&](Rng& r, float x, float y, float size) {
            float z = ground(x, y);
            if (z < level + .04f) return;
            float yaw = r.range(-.7f, .7f), tone = r.range(.72f, 1.2f);
            InstanceState s;
            s.tint_scale = Vec3{tone * r.range(.92f, 1.12f), tone, tone};
            out.instances[first + r.range_int(0, variants - 1)].add(
                Mat4::translation({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        };
        for (int i = 0; i < 520; ++i) { // Colonies in the lee of the crest, thinning toward the head
            Rng r(seed.child("colony", i));
            float x = half_length * r.range(-.55f, 1), y = half_width * r.range(-1, .55f);
            float cover = noise({x, y, 53}, .55f, 3) + .13f * x / half_length - .1f * y / half_width;
            if (planform({x, y, 0}) < .95f && cover > .16f) plant(r, x, y, r.range(.5f, 1.1f));
        }
        for (int i = 0; i < 14000; ++i) {
            Rng r(seed.child("bank", i));
            float side = r.chance(.62f) ? -1.f : 1.f, spread = r.range(-1, 1), t = r.uniform();
            float x = 36 * spread * std::pow(std::abs(spread), .6f), y = bank_line(x, side) + side * (.1f + 26 * t * t);
            float cover = noise({x, y, 59}, .3f, 3) + .45f * (1 - smoothstep(0, 3, std::abs(y - bank_line(x, side))));
            if (cover > r.range(-.3f, .16f)) plant(r, x, y, r.range(.65f, 1.45f));
        }
    }

    void flood_wrack() {
        CurveSet c;
        c.name = "Wrack twigs";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = twig;
        c.part = wrack;
        for (int i = 0; i < 1500; ++i) { // Strandline left by the last recession
            Rng r(seed.child("twig", i));
            float x = half_length * r.range(-1, 1), y = half_width * r.range(-1, 1);
            float z = ground(x, y), line = z - level - .33f + .2f * noise({x, y, 61}, .5f, 3);
            if (std::abs(line) > .055f || z < level + .1f) continue;
            float a = .8f * r.normal(), len = r.range(.05f, .34f), rad = r.range(.0015f, .006f);
            std::vector<Vec3> path;
            for (int k = 0; k < 4; ++k) {
                Vec3 p = Vec3{x, y, 0} + radial(a + .22f * k * r.range(-1, 1)) * (len * k / 3.f);
                path.push_back({p.x, p.y, ground(p.x, p.y) + .03f + .02f * r.uniform()});
            }
            c.add_strand(path, {rad, rad * .9f, rad * .7f, rad * .4f}, r.range(-.8f, .8f));
        }
        if (!c.empty()) out.curves.push_back(std::move(c));
    }

    void build() {
        substrate();
        driftwood();
        AttrBakeOptions bake;
        bake.ao_radius = .9f;
        geom_ops::populate_surface_attrs(out, bake);
        // Wetness is painted. The library's own ground damp would repeat it by absolute height.
        for (auto& m : out.meshes)
            for (auto& a : m.attrs) a.height_above_ground = 1;
        clast_cover();
        tussocks();
        flood_wrack();
        stream();
        out.bounds.min = {-half_length, -half_width, level - .15f};
        out.bounds.max = {half_length, half_width, level + crest + .5f};
        out.estimated_mass_kg += 1900. * 4 * half_length * half_width * .55 * crest;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "river_cobble_gravel_bar";
    out.category = "geology.fluvial";
    GravelBar bar(out, seed, params, env);
    bar.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("river_cobble_gravel_bar", "geology.fluvial",
                    "Braided-stream cobble bar with imbricated clasts, wet shoreline, driftwood snag and sedge",
                    generate_asset)
