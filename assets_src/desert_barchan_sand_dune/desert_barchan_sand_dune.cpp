#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Detail = MicroDetailType;
constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

// Uniform cells across the subject. Outside it they grow geometrically.
std::vector<float> stations(float lo, float hi, float cell, float skirt, float growth) {
    std::vector<float> s;
    for (float d = 0, step = cell; d < skirt;) s.push_back(lo - (d = std::min(skirt, d + (step *= growth))));
    std::reverse(s.begin(), s.end());
    int n = int(std::ceil((hi - lo) / cell));
    for (int i = 0; i <= n; ++i) s.push_back(lerpf(lo, hi, float(i) / n));
    for (float d = 0, step = cell; d < skirt;) s.push_back(hi + (d = std::min(skirt, d + (step *= growth))));
    return s;
}

struct Barchan {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("erg")).unit_sphere() * 41;
    PartId dune = out.register_part("Barchan sand body", "geology.sand_dune");
    PartId pavement = out.register_part("Interdune lag pebbles", "geology.gravel");
    PartId grass = out.register_part("Drought bunchgrass", "vegetation.grass");
    PartId shrub = out.register_part("Horn saltbush", "vegetation.shrub");
    MaterialId sand, varnish, straw, live, bark, leaf;
    float half_span, height, repose, windward, sweep, toe, lush;
    Vec3 wind, across;
    static constexpr float skirt = 34;

    // Golden quartz with iron-oxide coatings. Heavy minerals and the pale interdune floor.
    static constexpr Vec4 ochre{.41f, .212f, .073f, .48f}, heavy{.215f, .128f, .07f, .28f}, playa{.325f, .268f, .192f, .37f},
        plain{.344f, .307f, .246f, .365f};

    struct Bush {
        Vec3 p;
        float radius;
        bool woody;
    };
    std::vector<Bush> bushes;

    Barchan(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state) : out(asset), seed(key), env(state) {
        half_span = .5f * clampf(params.get_float("width", 28), 10, 80);
        height = clampf(params.get_float("height", 5.5f), .8f, .22f * 2 * half_span);
        repose = std::tan(deg_to_rad(clampf(params.get_float("slip_angle", 33), 28, 35)));
        float yaw = deg_to_rad(params.get_float("wind_deg", 24));
        wind = radial(yaw);
        across = cross(up, wind);
        windward = .96f * half_span;
        // Flanks migrate faster than the summit and sweep the planform into a parabola.
        sweep = .9f / half_span;
        toe = height / repose + .03f * half_span;
        lush = smoothstep(.06f, .3f, env.season) * (1 - smoothstep(.36f, .6f, env.season));
        materials();
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::LimeMortar);
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.patch_radius = 1.4f * half_span + skirt + 4;
        h.preferred_camera_dist = 2.6f * half_span;
        h.preferred_target_z = .42f * height;
        CutoutVolume pad;
        pad.center = {0, 0, 0};
        pad.half_extents = {1.4f * half_span + skirt - 6, 1.4f * half_span + skirt - 6, 1};
        pad.target_z = -.12f;
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::LimeMortar);
        out.cutouts.push_back(pad);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::LimeMortar));
        m.name = "golden_aeolian_sand";
        m.reflectance = Spectrum12::from_rgb_and_nir(ochre.xyz(), ochre.w);
        m.roughness = .94f;
        m.coat_roughness = .6f;
        // Grain-scale facets scatter the sheen of any damp film.
        m.bump_strength = 1.5f;
        m.bump_scale = 620;
        m.weathering_tint = {.31f, .168f, .068f};
        m.moisture_darkening = .5f;
        m.density_kg_m3 = 1620;
        sand = lib.register_material(m);
        m.name = "varnished_lag_pebble";
        m.reflectance = Spectrum12::from_rgb_and_nir({.17f, .115f, .078f}, .2f);
        m.weathering_tint = {.09f, .06f, .042f};
        m.roughness = .62f;
        m.bump_strength = .1f;
        m.bump_scale = 60;
        m.density_kg_m3 = 2600;
        varnish = lib.register_material(m);
        auto wood = lib.get(mat_id(B::PonderosaBarkOuter));
        wood.name = "saltbush_stem";
        wood.reflectance = Spectrum12::from_rgb_and_nir({.18f, .145f, .11f}, .29f);
        bark = lib.register_material(wood);
        auto foliage = [&](const char* name, Vec3 c, float nir, Vec3 t, float nir_t) {
            auto g = lib.get(mat_id(B::LiveGrass));
            g.name = name;
            g.reflectance = Spectrum12::from_rgb_and_nir(c, nir);
            g.transmittance = Spectrum12::from_rgb_and_nir(t, nir_t);
            g.coat_weight = .08f;
            g.roughness = .7f;
            return lib.register_material(g);
        };
        straw = foliage("cured_bunchgrass", {.36f, .27f, .135f}, .46f, {.15f, .11f, .045f}, .28f);
        live = foliage("ricegrass_blade", {.165f, .17f, .075f}, .45f, {.07f, .08f, .025f}, .3f);
        leaf = foliage("saltbush_leaf", lerp({.24f, .225f, .15f}, {.165f, .19f, .115f}, lush), .48f, {.05f, .06f, .03f}, .24f);
    }

    float noise(Vec3 p, float f, int octaves = 4) const { return fbm(p * f + offset, octaves); }
    Vec3 local(float x, float y) const {
        Vec3 p{x + wind.x * drift(), y + wind.y * drift(), 0};
        return {dot(p, wind), dot(p, across), 0};
    }
    // Centres the crescent on the origin. Local x = 0 is the summit of the unbroken mound.
    float drift() const { return .12f * half_span; }

    // Concave toe, straight mid slope, rounded summit.
    static float profile(float t) {
        constexpr float toe = .24f, top = .3f, m = 1 / (1 - .5f * (toe + top));
        t = saturate(t);
        if (t < toe) return .5f * m * t * t / toe;
        if (t > 1 - top) return 1 - .5f * m * (1 - t) * (1 - t) / top;
        return m * (t - .5f * toe);
    }

    struct Form {
        float z, brink, slip; // Height, signed distance up the slip plane from the brink, slip mask
    };
    Form form(Vec3 q) const {
        float s = q.x, n = q.y;
        // The planform leans and one horn outruns the other, as under a seasonal oblique wind.
        float skew = n + .045f * s + .35f * noise({s, n, 2}, .11f, 2);
        // Both limbs follow the swept axis. Beyond the half width it straightens into the horns.
        float bow = std::sqrt(1 + 4 * sweep * sweep * n * n);
        float axis = s - sweep * n * n * (n > 0 ? 1.08f : .88f);
        float r = std::hypot(axis / ((axis < 0 ? windward : 1.12f * half_span) * std::sqrt(bow)), skew / half_span);
        r += .07f * noise({s, n, 5}, .11f, 2);
        float mound = height * profile(1 - r);
        // Broad proto-ripples travel up the stoss slope.
        mound += .055f * std::sin(.95f * s + 4 * noise({s, n, 7}, .16f, 2)) * smoothstep(.95f, .5f, r) * smoothstep(-.02f, -.35f, axis / windward);
        float bend = .85f * std::sin(.38f * n + .6f) + 1.0f * noise({0, n, 11}, .16f, 2);
        float plane = std::max(0.f, repose * (toe - axis + bend) / bow);
        plane += .025f * noise({s, n, 13}, .5f, 2) * saturate(plane);
        return {std::min(mound, plane), (mound - plane), smoothstep(-.02f, .05f, mound - plane)};
    }

    float ripple(Vec3 q, float mound_z) const {
        // Impact ripples run normal to the near-bed wind, which the dune deflects round its flanks.
        float warp = .65f * noise({q.x, q.y, 17}, .35f, 3) + .1f * noise({q.x, q.y, 19}, 1.9f, 3) - .011f * q.y * q.y + .28f * mound_z;
        float phase = kTwoPi * (q.x + warp) / .3f;
        return std::sin(phase) + .33f * std::sin(2 * phase + 1.1f) + .1f * std::sin(3 * phase + 2);
    }

    struct Surface {
        float z, crest, slip, cover; // Ripple crest signal, slip-face mask, sand cover over the interdune floor
    };
    Surface sample(float x, float y) const {
        Vec3 q = local(x, y), p{x, y, 0};
        Form f = form(q);
        float dist = std::hypot(x, y) / half_span;
        // Streamers trail from the horns. Elsewhere the floor is deflated.
        float streak = noise({q.x * .13f, q.y, 23}, .55f, 4) + .5f * noise({q.x, q.y, 29}, .09f, 2);
        float lee = smoothstep(0, 12, q.x) * smoothstep(.25f * half_span, .6f * half_span, std::abs(q.y)) * smoothstep(half_span * 1.3f, half_span * .8f, std::abs(q.y));
        float sheet = smoothstep(.02f, .32f, streak + .35f * lee + .22f - .23f * std::max(0.f, dist - 1));
        float cover = std::max(smoothstep(.015f, .2f, f.z), sheet * smoothstep(2.8f, 1.7f, dist));
        float strength = smoothstep(-.32f, .12f, noise({q.x, q.y, 31}, .4f, 3)) * smoothstep(3, 1.5f, dist);
        float wave = ripple(q, f.z) * (1 - f.slip) * strength * (.25f + .75f * cover);
        float z = f.z + .0095f * wave + .03f * cover + .05f * noise(p, .28f, 3) * smoothstep(.5f, .1f, f.z) + .006f * noise(p, 5, 2) * (1 - f.slip);
        if (f.slip > 0) {
            // Grainflow tongues: narrow chutes under the brink feed overlapping lobes near the toe.
            float along = q.y * std::exp(2 * sweep * (q.x - .5f * toe)), down = saturate(f.brink / (.7f * height));
            float tongue = noise({along * 1.5f + 17, 1.1f * down, 37}, 1.1f, 3);
            z += f.slip * (.026f * tongue * smoothstep(0, .3f, f.brink) * smoothstep(0, .6f, f.z) - .035f * smoothstep(.14f, .02f, f.brink) * smoothstep(-.05f, .22f, tongue));
        }
        for (const auto& b : bushes) { // Shadow dunes behind each plant
            Vec3 d = p - Vec3{b.p.x, b.p.y, 0};
            float s = dot(d, wind) / (b.radius * (dot(d, wind) > 0 ? 3.2f : 1)), n = dot(d, across) / b.radius;
            float e = s * s + n * n;
            if (e < 7) z += .3f * b.radius * std::exp(-1.3f * e), cover = std::max(cover, std::exp(-.8f * e));
        }
        float edge = smoothstep(1.4f * half_span + skirt - 9, 1.4f * half_span + skirt - 1, std::max(std::abs(x), std::abs(y)));
        z = lerpf(z + .012f, -.03f, edge);
        return {z, wave, f.slip, cover * (1 - edge)};
    }
    float ground(float x, float y) const { return sample(x, y).z; }

    void body() {
        float reach = 1.02f * half_span;
        auto xs = stations(-reach, reach, .0026f * 2 * half_span, .4f * half_span + skirt, 1.1f);
        Mesh m;
        m.name = "Barchan and interdune floor";
        m.default_material = sand;
        m.default_part = dune;
        size_t row = xs.size();
        m.positions.reserve(row * row);
        for (size_t j = 0; j < row; ++j)
            for (size_t i = 0; i < row; ++i) {
                float x = xs[i], y = xs[j];
                Surface s = sample(x, y);
                Vec3 p{x, y, s.z};
                m.positions.push_back(p);
                Vec4 c = mix(playa, ochre, s.cover);
                // Magnetite and garnet lag concentrates in ripple troughs and scoured flanks.
                float lag = smoothstep(-.08f, .3f, noise({x, y, 43}, .33f, 4));
                c = mix(c, heavy, saturate(.42f * lag * smoothstep(-.1f, -1.1f, s.crest) + .05f * lag) * (1 - .8f * s.slip) * s.cover);
                c = mix(c, {.44f, .235f, .086f, .51f}, .55f * s.slip);
                float mottle = 1 + .2f * noise({x, y, 47}, .19f, 4) + .13f * noise(p, 1.7f, 3);
                float dist = std::hypot(x, y) / half_span;
                float margin = smoothstep(1.7f, 3.2f, dist + .6f * noise({x, y, 51}, .08f, 3));
                m.vertex_albedo.push_back(mix(c * mottle, plain, margin));
                SurfaceAttrs a;
                a.color_jitter = .3f * gradient_noise(p * 4 + offset);
                // Capillary moisture survives on the shaded lower slip face.
                a.moisture = .55f * smoothstep(.35f, .9f, env.moisture) * smoothstep(1.4f, .1f, s.z) * (1 - margin);
                m.attrs.push_back(a);
                if (i && j) {
                    // Hand over to the terrain's own mineral in dithered cells so no outline shows.
                    bool native = margin > .1f + .85f * hash_float(uint32_t(j * row + i));
                    m.face_materials.insert(m.face_materials.end(), 2, native ? mat_id(B::LimeMortar) : sand);
                    uint32_t c3 = j * row + i, d = c3 - 1, b = c3 - row, a0 = b - 1;
                    m.indices.insert(m.indices.end(), {a0, b, c3, a0, c3, d});
                }
            }
        geom_ops::compute_normals(m);
        m.vertex_albedo.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        out.meshes.push_back(std::move(m));
    }

    void add_prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
    }

    void lag_pavement() {
        constexpr int forms = 6;
        uint32_t first = out.instances.size();
        for (int i = 0; i < forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 9; // Ventifact facets
            o.fracture_strength = .34f;
            o.ridge_strength = .08f;
            o.micro_roughness = .012f;
            o.material = varnish;
            o.part = pavement;
            Seed key = seed.child("ventifact", i);
            Rng r(key);
            float flat = r.range(.4f, .7f);
            Prototype p;
            p.name = "Ventifact";
            p.meshes.push_back(geom_ops::make_displaced_rock(key, {1, .78f, flat}, o));
            geom_ops::ensure_attrs(p.meshes[0]);
            add_prototype(std::move(p));
        }
        for (int i = 0; i < 26000; ++i) {
            Rng r(seed.child("lag", i));
            Vec2 d = r.disk();
            float x = d.x * 2.1f * half_span, y = d.y * 2.1f * half_span;
            float u = r.uniform(), size = .009f + .06f * u * u * u * u * u;
            Surface s = sample(x, y);
            if (s.z > .16f || !r.chance(saturate(1.05f - 1.25f * s.cover))) continue;
            float yaw = r.uniform() * kTwoPi, tilt = r.range(-.3f, .3f), tone = r.range(.55f, 1.6f), warm = r.range(.85f, 1.12f);
            InstanceState st;
            st.tint_scale = {tone * warm, tone, tone / warm};
            out.instances[first + r.range_int(0, forms - 1)].add(
                Mat4::translation({x, y, s.z + .12f * size}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt) * Mat4::scale(size), st);
        }
    }

    // Plants hold on where the horns thin over the damp floor.
    void choose_sites() {
        for (int i = 0; i < 1500 && bushes.size() < 24; ++i) {
            Rng r(seed.child("site", i));
            float s = r.range(.75f, 1.5f) * half_span, side = r.chance(.5f) ? 1.f : -1.f, n = side * r.range(.42f, .98f) * half_span;
            Form f = form({s, n, 0});
            if (f.z > .55f) continue;
            Vec3 p = wind * (s - drift()) + across * n;
            bool woody = r.chance(.34f), clear = true;
            float radius = woody ? r.range(.34f, .62f) : r.range(.16f, .32f);
            for (const auto& b : bushes) clear &= length(b.p - p) > 1.4f * (b.radius + radius);
            if (clear) bushes.push_back({p, radius, woody});
        }
    }

    void vegetation() {
        constexpr int variants = 3;
        uint32_t tufts = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("tuft", v));
            CurveSet cured, green;
            cured.name = "Cured blades";
            green.name = "Live blades";
            cured.material = straw;
            green.material = live;
            cured.part = green.part = grass;
            for (int i = 0; i < 260; ++i) {
                Vec2 d = r.disk();
                float len = r.range(.75f, 1.75f), w = r.range(.004f, .0085f), tint = r.range(-.8f, .8f);
                float splay = r.range(.35f, .95f);
                Vec3 stray{r.normal(), r.normal(), 0}, lean = (Vec3{d.x, d.y, 0} * splay + wind * .16f + stray * .07f) * len;
                Vec3 root{d.x * .3f, d.y * .3f, -.2f};
                float droop = r.range(.45f, .95f);
                (r.chance(.12f + .5f * lush) ? green : cured)
                    .add_strand({root, root + lean * .25f + up * (.5f * len), root + lean * .66f + up * (.8f * len), root + lean * 1.15f + up * (droop * len)},
                                {w, w, w * .6f, .0008f}, tint);
            }
            Prototype p;
            p.name = "Ricegrass tuft";
            p.curves = {std::move(cured), std::move(green)};
            add_prototype(std::move(p));
        }
        uint32_t shrubs = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Seed key = seed.child("saltbush", v);
            Rng r(key);
            CurveSet wood, leaves;
            wood.name = "Saltbush stems";
            wood.type = CurveSet::CurveType::RoundBSpline;
            wood.material = bark;
            leaves.name = "Saltbush leaves";
            leaves.material = leaf;
            wood.part = leaves.part = shrub;
            for (int i = 0; i < 85; ++i) {
                float a = r.uniform() * kTwoPi, tilt = r.range(.15f, 1.35f), len = r.range(.6f, 1.15f);
                Vec3 dir = normalize(radial(a) * std::sin(tilt) + up * std::cos(tilt)), p = radial(a) * .07f - up * .12f;
                std::vector<Vec3> path{p};
                std::vector<float> rad{.018f};
                for (int k = 1; k <= 6; ++k) {
                    dir = normalize(dir + r.unit_sphere() * .33f + up * .06f);
                    p += dir * (len / 6);
                    path.push_back(p);
                    rad.push_back(lerpf(.016f, .003f, k / 6.f));
                    if (k < 3) continue;
                    for (int j = 0; j < 16; ++j) {
                        float node = r.uniform(), stalk = r.range(0, .1f);
                        Vec3 twig = normalize(r.unit_sphere() + dir * .6f), q = lerp(path[k - 1], p, node) + twig * stalk;
                        float size = r.range(.022f, .05f), wide = size * r.range(.2f, .34f);
                        leaves.add_strand({q, q + twig * (.5f * size), q + twig * size}, {wide * .4f, wide, wide * .15f}, r.range(-.8f, .8f));
                    }
                }
                wood.add_strand(path, rad, r.range(-.6f, .6f));
            }
            Prototype p;
            p.name = "Saltbush";
            p.curves = {std::move(wood), std::move(leaves)};
            add_prototype(std::move(p));
        }
        for (size_t i = 0; i < bushes.size(); ++i) {
            Rng r(seed.child("plant", i));
            const auto& b = bushes[i];
            float yaw = r.range(-.6f, .6f), tone = r.range(.8f, 1.15f), size = b.radius * r.range(.9f, 1.15f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            out.instances[(b.woody ? shrubs : tufts) + r.range_int(0, variants - 1)].add(
                Mat4::translation({b.p.x, b.p.y, ground(b.p.x, b.p.y) - .02f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
    }

    void build() {
        choose_sites();
        body();
        lag_pavement();
        vegetation();
        out.bounds.min = {-half_span, -.95f * half_span, -.1f};
        out.bounds.max = {half_span, 1.05f * half_span, height};
        out.estimated_mass_kg = 1620. * .31 * 4 * half_span * half_span * height;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "desert_barchan_sand_dune";
    out.category = "geology.arid";
    Barchan dune(out, seed, params, env);
    dune.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("desert_barchan_sand_dune", "geology.arid",
                    "Crescentic barchan with wind-rippled stoss slope, crisp brink and 33-degree avalanche slip face",
                    generate_asset)
