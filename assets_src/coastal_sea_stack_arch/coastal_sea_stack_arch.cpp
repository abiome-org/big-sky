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
float gauss(float x) { return std::exp(-x * x); }
// Polynomial blends of signed fields, k metres wide.
float join(float a, float b, float k) {
    float h = saturate(.5f + .5f * (a - b) / k);
    return lerpf(b, a, h) + k * h * (1 - h);
}
float cut(float a, float b, float k) { return -join(-a, -b, k); }

std::vector<float> stations(float lo, float hi, float cell, float skirt, float growth) {
    std::vector<float> s;
    for (float d = 0, step = cell; d < skirt;) s.push_back(lo - (d = std::min(skirt, d + (step *= growth))));
    std::reverse(s.begin(), s.end());
    int n = int(std::ceil((hi - lo) / cell));
    for (int i = 0; i <= n; ++i) s.push_back(lerpf(lo, hi, float(i) / n));
    for (float d = 0, step = cell; d < skirt;) s.push_back(hi + (d = std::min(skirt, d + (step *= growth))));
    return s;
}

// Naive surface nets. Positive samples are solid. A coarse pass skips blocks whose
// corners all lie further than `slack` from the surface on the same side.
template <class F> Mesh skin(Vec3 lo, Vec3 hi, float cell, float slack, F field) {
    constexpr int block = 5;
    int n[3], b[3];
    for (int a = 0; a < 3; ++a) {
        b[a] = int(std::ceil((hi[a] - lo[a]) / (cell * block))) + 1;
        n[a] = (b[a] - 1) * block + 1;
    }
    size_t sx = 1, sy = n[0], sz = size_t(n[0]) * n[1];
    auto sample = [&](int i, int j, int k) { return field(lo + Vec3{float(i), float(j), float(k)} * cell); };
    std::vector<float> coarse;
    for (int k = 0; k < b[2]; ++k)
        for (int j = 0; j < b[1]; ++j)
            for (int i = 0; i < b[0]; ++i) coarse.push_back(sample(i * block, j * block, k * block));
    std::vector<float> v(sz * n[2], NAN);
    for (int k = 0; k + 1 < b[2]; ++k)
        for (int j = 0; j + 1 < b[1]; ++j)
            for (int i = 0; i + 1 < b[0]; ++i) {
                float least = 99, most = -99;
                for (int q = 0; q < 8; ++q) {
                    float f = coarse[size_t((k + (q >> 2)) * b[1] + j + (q >> 1 & 1)) * b[0] + i + (q & 1)];
                    least = std::min(least, f), most = std::max(most, f);
                }
                bool far = least > slack || most < -slack;
                for (int w = 0; w <= block; ++w)
                    for (int u = 0; u <= block; ++u)
                        for (int t = 0; t <= block; ++t) {
                            int x = i * block + t, y = j * block + u, z = k * block + w;
                            float& f = v[z * sz + y * sy + x];
                            if (std::isnan(f)) f = far ? least : sample(x, y, z);
                        }
            }
    std::vector<uint32_t> id(v.size(), ~0u);
    Mesh m;
    for (int k = 0; k + 1 < n[2]; ++k)
        for (int j = 0; j + 1 < n[1]; ++j)
            for (int i = 0; i + 1 < n[0]; ++i) {
                size_t c = k * sz + j * sy + i;
                float d[8];
                int solid = 0;
                for (int q = 0; q < 8; ++q) solid += (d[q] = v[c + (q & 1) * sx + (q >> 1 & 1) * sy + (q >> 2) * sz]) > 0;
                if (solid == 0 || solid == 8) continue;
                Vec3 sum;
                int hits = 0;
                for (int q = 0; q < 8; ++q)
                    for (int a = 0; a < 3; ++a) {
                        int w = q | 1 << a;
                        if (w == q || (d[q] > 0) == (d[w] > 0)) continue;
                        Vec3 p{float(q & 1), float(q >> 1 & 1), float(q >> 2)};
                        p[a] = d[q] / (d[q] - d[w]);
                        sum += p;
                        ++hits;
                    }
                id[c] = m.positions.size();
                m.positions.push_back(lo + (Vec3{float(i), float(j), float(k)} + sum / float(hits)) * cell);
            }
    size_t step[3] = {sx, sy, sz};
    for (int k = 1; k + 1 < n[2]; ++k)
        for (int j = 1; j + 1 < n[1]; ++j)
            for (int i = 1; i + 1 < n[0]; ++i) {
                size_t c = k * sz + j * sy + i;
                for (int a = 0; a < 3; ++a) {
                    bool in = v[c] > 0;
                    if (in == (v[c + step[a]] > 0)) continue;
                    size_t s = step[(a + 1) % 3], t = step[(a + 2) % 3];
                    uint32_t q[4] = {id[c - s - t], id[c - t], id[c], id[c - s]};
                    if (!in) std::swap(q[1], q[3]);
                    m.indices.insert(m.indices.end(), {q[0], q[1], q[2], q[0], q[2], q[3]});
                }
            }
    return m;
}

// z = 0 is mean water. The passage opens along Y, square to the incoming swell.
struct SeaArch {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("coast")).unit_sphere() * 43;
    PartId cliff = out.register_part("Bedded sandstone arch", "geology.bedrock");
    PartId shelf = out.register_part("Wave-cut platform", "geology.seabed");
    PartId block = out.register_part("Fallen blocks", "geology.boulder");
    PartId kelp = out.register_part("Intertidal rockweed", "vegetation.algae");
    PartId shells = out.register_part("Barnacle and mussel crust", "fauna.intertidal");
    PartId turf = out.register_part("Crown turf", "vegetation.grass");
    PartId sea = out.register_part("Coastal water", "water.marine");
    PartId surf = out.register_part("Surf foam", "water.foam");
    MaterialId rock, seabed, water, froth, weed, crust, thrift;
    float length, width, height, scale, rough_sea;
    Vec3 dip;

    struct Bed {
        float base, recess;
        Vec4 tone;
    };
    std::vector<Bed> beds;

    SeaArch(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state) : out(asset), seed(key), env(state) {
        length = clampf(params.get_float("length", 14), 8, 30);
        width = clampf(params.get_float("width", 8), 4, 18);
        height = clampf(params.get_float("height", 10), 5, 22);
        scale = height / 10;
        rough_sea = clampf(params.get_float("swell", .8f + .6f * env.wind_damage), 0, 2);
        Rng r(seed.child("dip"));
        float strike = r.range(-.09f, -.055f), cross_dip = r.range(.03f, .07f);
        dip = {strike, cross_dip, 1};
        materials();
        stratigraphy();
        out.terrain_hint.enabled = false;
        out.terrain_hint.preferred_camera_dist = 1.9f * length;
        out.terrain_hint.preferred_target_z = .45f * height;
    }

    MaterialId mineral(const char* name, Detail detail, Vec4 c, float rough, float bump, float frequency) {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
        m.roughness = rough;
        m.bump_strength = bump;
        m.bump_scale = frequency;
        m.weathering_tint = c.xyz() * .55f;
        m.coat_roughness = .5f;
        m.ior = 1.24f; // Open pores trap most of the first-surface reflection
        m.density_kg_m3 = 2450;
        return out.custom_materials.register_material(m);
    }

    void materials() {
        auto& lib = out.custom_materials;
        rock = mineral("dark_marine_greywacke", Detail::SoilGravel, {.08f, .066f, .051f, .11f}, .9f, 1.1f, 17);
        seabed = mineral("algal_wave_platform", Detail::SoilGravel, {.09f, .085f, .05f, .12f}, .9f, .3f, 9);
        crust = mineral("barnacle_shell", Detail::LimeMortar, {.3f, .28f, .235f, .33f}, .8f, .2f, 90);
        auto w = lib.get(mat_id(B::ShallowWater));
        w.name = "turquoise_shelf_water";
        w.reflectance = Spectrum12::from_rgb_and_nir({.0065f, .028f, .031f}, .003f);
        w.transmittance = Spectrum12::from_rgb_and_nir({.5f, .75f, .73f}, .03f);
        w.bump_strength = .11f;
        w.bump_scale = 4.2f;
        w.roughness = .05f;
        water = lib.register_material(w);
        auto f = lib.get(mat_id(B::DefaultNeutral));
        f.name = "sea_foam";
        f.reflectance = Spectrum12::from_rgb_and_nir({.62f, .65f, .64f}, .5f);
        f.roughness = .92f;
        f.weathering_tint = {.45f, .48f, .47f};
        f.moisture_darkening = 0;
        f.density_kg_m3 = 60;
        froth = lib.register_material(f);
        auto leaf = [&](const char* name, Vec3 c, float nir, Vec3 t, float nir_t, float coat) {
            auto g = lib.get(mat_id(B::LiveGrass));
            g.name = name;
            g.reflectance = Spectrum12::from_rgb_and_nir(c, nir);
            g.transmittance = Spectrum12::from_rgb_and_nir(t, nir_t);
            g.coat_weight = coat;
            return lib.register_material(g);
        };
        weed = leaf("bladder_wrack", {.05f, .043f, .012f}, .27f, {.03f, .022f, .004f}, .16f, .6f);
        float lush = smoothstep(.05f, .3f, env.season) * (1 - .7f * smoothstep(.6f, .9f, env.season));
        thrift = leaf("sea_cliff_fescue", lerp({.25f, .2f, .1f}, {.1f, .125f, .042f}, lush), .47f, {.07f, .085f, .025f}, .3f, .15f);
    }

    // Turbidite rhythm: resistant sandstone ribs between recessive shale partings.
    void stratigraphy() {
        Rng r(seed.child("beds"));
        static constexpr Vec4 sandstones[] = {{.092f, .071f, .05f, .12f}, {.071f, .059f, .046f, .095f}, {.108f, .08f, .052f, .14f}, {.058f, .052f, .044f, .078f}};
        bool shale = false;
        for (float z = -4; z < height + 4;) {
            float u = r.uniform();
            float thick = (shale ? r.range(.06f, .17f) : .2f + 1.7f * u * u) * std::sqrt(scale);
            float recess = shale ? r.range(.08f, .3f) : r.range(-.13f, .13f);
            int facies = r.range_int(0, 3);
            Vec4 tone = shale ? Vec4{.034f, .032f, .029f, .046f} : sandstones[facies] * r.range(.8f, 1.12f);
            beds.push_back({z, recess, tone});
            z += thick;
            shale = !shale && r.chance(.62f);
        }
    }

    float noise(Vec3 p, float f, int octaves = 4) const { return fbm(p * f + offset, octaves); }

    float level(Vec3 p) const { // Stratigraphic height with gentle rolls
        return dot(p, dip) + .16f * noise({p.x, p.y, 3}, .23f, 2) + .025f * noise(p, 1.3f, 2);
    }
    size_t bed_index(float s) const {
        auto it = std::upper_bound(beds.begin(), beds.end(), s, [](float v, const Bed& b) { return v < b.base; });
        return it == beds.begin() ? 0 : size_t(it - beds.begin()) - 1;
    }
    float recess(float s) const {
        size_t i = bed_index(s);
        float below = i ? beds[i - 1].recess : beds[i].recess;
        return lerpf(below, beds[i].recess, smoothstep(0, .055f, s - beds[i].base));
    }

    // Unweathered mass in design space, 14 x 8 x 10 metres.
    float mass(Vec3 q) const {
        auto tower = [&](float cx, float cy, float rx, float ry, float top, float batter, float square) {
            float t = saturate(q.z / top), spread = 1 + batter * (1 - t) - .1f * t * t;
            float u = std::abs(q.x - cx) / (rx * spread), v = std::abs(q.y - cy) / (ry * spread);
            float side = (1 - std::pow(std::pow(u, square) + std::pow(v, square), 1 / square)) * std::min(rx, ry);
            return cut(side, top - q.z, .45f);
        };
        // Crowns slope with the bedding toward the open sea.
        float stack = tower(-2.95f, -.1f, 2.45f, 2.5f, 9.7f + .42f * (q.x + 3) - .16f * q.y, .42f, 2.9f);
        float shoulder = tower(-4.9f, .55f, 1.55f, 2.1f, 6.1f + .75f * (q.x + 5), .42f, 2.4f);
        float buttress = tower(-3.4f, 2.4f, 1.3f, 1.15f, 3.9f - .5f * q.y, .5f, 2.2f);
        stack = join(stack, buttress, .4f);
        float pier = tower(4.6f, .15f, 1.25f, 1.65f, 7.7f - .55f * (q.x - 4.6f), .62f, 2.6f);
        // The lintel sags toward the thinner pier.
        float axis = 7.05f - .1f * (q.x - .5f), half = 1.45f + .05f * std::abs(q.x - 1.5f);
        float lintel = cut(half - std::abs(q.z - axis), 1.85f - std::abs(q.y - .05f), .5f);
        lintel = std::min(lintel, std::min(q.x + 4, 5.2f - q.x));
        float f = join(join(stack, shoulder, .5f), join(pier, lintel, .6f), .7f);
        // Bell-shaped passage, wider at both mouths and at the wave-swept base.
        float flare = 1 + .045f * q.y * q.y + .16f * gauss((q.z - .5f) / 1.2f);
        float u = (q.x - 1.15f - .09f * q.z) / (2.05f * flare), w = (q.z + .6f) / (6.05f + .06f * q.y * q.y);
        float passage = (std::pow(std::pow(std::abs(u), 2.3f) + std::pow(std::abs(w), 2.6f), .41f) - 1) * 2;
        return cut(f, passage, .22f);
    }

    float platform(float x, float y) const {
        Vec3 p{x, y, 0};
        float r = std::hypot(x / (.5f * length), y / (.52f * width));
        float z = -.42f - 1.05f * smoothstep(.85f, 1.9f, r) - 3.2f * smoothstep(1.7f, 5.5f, r);
        // Joint-bounded ledges and scour channels, some just awash.
        float ledge = noise({x, y, 5}, .42f, 3);
        z += .55f * (std::floor(ledge * 9) / 9 + .1f) * smoothstep(3.4f, 1.2f, r) + .3f * noise(p, .8f, 4);
        return z;
    }

    float solid(Vec3 p, float shelf_z) const {
        float s = scale;
        Vec3 stretch{14 / length, 8 / width, 1 / s};
        Vec3 q = p * stretch;
        float metric = std::min({1 / stretch.x, 1 / stretch.y, s}), ground = shelf_z - p.z;
        // The relief below never moves the face this far. Most lattice nodes stop here.
        float rough = mass(q) * metric;
        if (rough < -1.8f) return std::max(rough + .6f, ground);
        if (rough > 2) return rough;
        Vec3 warp{.55f * noise(p, .28f, 3), .55f * noise(p + Vec3(7), .28f, 3), .3f * noise(p + Vec3(13), .3f, 2)};
        float f = mass(q + warp) * metric;
        if (f < -.95f) return std::max(f, ground);
        if (f > 1.15f) return f;
        float strat = level(p);
        // Master joints trend across and along the headland. Each breaks into steps at bed contacts.
        float hop = .3f * hash_float(uint32_t(bed_index(strat)) * 7919u + 13u);
        auto joint = [&](Vec3 n, float spacing, float shift) {
            float t = dot(p, n) / spacing + shift + .3f * noise({p.x, p.y, p.z * .35f + shift * 9}, .45f, 2) + hop;
            return std::abs(t - std::round(t)) * spacing;
        };
        float open = smoothstep(-.12f, .22f, noise(p + Vec3(21), .33f, 2));
        float cracks = .34f * open * smoothstep(.13f, .01f, joint({.94f, .34f, .06f}, 1.75f, .2f)) + .24f * smoothstep(.1f, .01f, joint({-.3f, .95f, -.08f}, 1.5f, .7f));
        // Blocky spalls leave square re-entrants along the ribs.
        auto block_id = [&](Vec3 n, float spacing, float shift) { return std::floor(dot(p, n) / spacing + shift + .3f * noise({p.x, p.y, p.z * .35f + shift * 9}, .45f, 2) + hop); };
        float bu = block_id({.94f, .34f, .06f}, 1.75f, .7f), bv = block_id({-.3f, .95f, -.08f}, 1.5f, 1.2f), bw = float(bed_index(strat) / 2);
        float spall = .52f * (hash_float(uint32_t(int(bu) * 73856093 ^ int(bv) * 19349663 ^ int(bw) * 83492791)) - .5f);
        float rugged = .55f * noise(p, .38f, 3) + .2f * noise(p, 1.6f, 3) + .13f * (ridged_fbm(p * 1.9f + offset, 4) - .72f) + .05f * noise(p, 6.5f, 2);
        float exposed = smoothstep(.35f, 2.6f, p.z);
        f += rugged - recess(strat) * (.35f + .65f * exposed) - cracks - spall;
        // Hydraulic notch at the reach of the highest tides.
        f -= .5f * gauss((p.z - .75f - .2f * noise(p, .4f, 2)) / .55f) * (.7f + noise(p, .6f, 2));
        // Swash polishes the lowest metre.
        return std::max(f, ground);
    }

    Vec4 stone_tone(Vec3 p, Vec3 n, SurfaceAttrs& a) const {
        float strat = level(p);
        size_t i = bed_index(strat);
        Vec4 c = beds[i].tone;
        float lamina = noise({p.x * .25f, p.y * .25f, strat * 9}, 1, 3);
        c = c * .82f * (1 + .5f * lamina + .35f * noise(p, .7f, 3) + .3f * noise(p, 5, 3));
        // Iron staining bleeds from the shale partings.
        c = mix(c, {.17f, .085f, .035f, .2f}, .45f * smoothstep(.12f, .4f, noise({p.x, p.y, p.z * .4f + 30}, .9f, 3)));
        float open = saturate(a.sky_exposure);
        float ragged = p.z + .55f * noise(p, .9f, 4) + .2f * noise(p, 4, 3);
        float high = smoothstep(1.7f, 4.5f, p.z);
        // Salt bleaching above the spray line, black Verrucaria and cyanobacteria below it.
        c = mix(c, c * 1.15f + Vec4{.008f, .0075f, .0065f, .009f}, high * (.35f + .5f * open));
        float drip = noise({p.x * 3.2f, p.y * 3.2f, p.z * .22f + 9}, 1, 3);
        c = mix(c, {.027f, .026f, .023f, .04f}, .7f * smoothstep(.06f, .3f, drip) * (1 - .6f * high));
        c = mix(c, {.013f, .0125f, .01f, .03f}, .94f * smoothstep(3.7f, 2.7f, ragged));
        float speckle = noise(p, 15, 2);
        c = mix(c, {.15f, .138f, .11f, .19f}, .6f * smoothstep(1.85f, 1.6f, ragged) * smoothstep(1.02f, 1.3f, ragged) * smoothstep(.02f, .2f, speckle + .4f * noise(p, 2.3f, 2)));
        Vec4 algae = mix({.018f, .022f, .005f, .18f}, {.03f, .052f, .008f, .32f}, smoothstep(0, .28f, noise(p, 1.4f, 3)));
        c = mix(c, algae, .92f * smoothstep(1.2f, .85f, ragged) * saturate(.75f + .5f * n.z));
        c = mix(c, {.012f, .0095f, .004f, .11f}, .8f * smoothstep(.55f, .25f, ragged));
        // Orange Xanthoria favours sunny, nutrient-rich ledges under the roosts.
        float bloom = noise(p + Vec3(51), 2.6f, 4);
        c = mix(c, {.36f, .15f, .02f, .34f}, .75f * high * smoothstep(.13f, .3f, bloom + .1f * n.z) * open);
        c = mix(c, {.24f, .25f, .2f, .33f}, .6f * high * smoothstep(.1f, .26f, noise(p + Vec3(77), 4.5f, 3)));
        // Guano caps the crown and runs down in tapering streaks.
        float crown = smoothstep(.68f, .9f, (p.z + .8f * noise(p, .5f, 2)) / height);
        float cap = smoothstep(.45f, .85f, n.z) * smoothstep(0, .24f, noise(p, .9f, 4));
        float run = smoothstep(.16f, .36f, noise({p.x * 4.5f, p.y * 4.5f, p.z * .3f}, 1, 3) + .12f * crown) * (1 - smoothstep(.35f, .75f, n.z));
        c = mix(c, {.6f, .58f, .52f, .62f}, crown * saturate(.95f * cap + .85f * run) * open);
        a.moisture = std::max(.45f * smoothstep(1.1f, .4f, ragged), .1f * smoothstep(2.7f, 1.6f, ragged));
        a.wear = 0;
        a.height_above_ground = std::max(1.f, p.z);
        return c;
    }

    // Jointing can isolate slivers in the field. Only the connected landform stands.
    static void keep_largest(Mesh& m) {
        std::vector<uint32_t> root(m.positions.size()), count(m.positions.size());
        for (uint32_t i = 0; i < root.size(); ++i) root[i] = i;
        auto find = [&](uint32_t i) {
            while (root[i] != i) i = root[i] = root[root[i]];
            return i;
        };
        for (size_t i = 0; i < m.indices.size(); i += 3)
            for (int k = 1; k < 3; ++k) root[find(m.indices[i + k])] = find(m.indices[i]);
        for (uint32_t i = 0; i < root.size(); ++i) ++count[find(i)];
        uint32_t best = std::max_element(count.begin(), count.end()) - count.begin();
        std::vector<uint32_t> remap(root.size()), kept;
        std::vector<Vec3> points;
        for (uint32_t i = 0; i < root.size(); ++i)
            if (find(i) == best) remap[i] = points.size(), points.push_back(m.positions[i]);
        for (uint32_t v : m.indices)
            if (find(v) == best) kept.push_back(remap[v]);
        m.positions = std::move(points);
        m.indices = std::move(kept);
    }

    void bedrock() {
        float cell = .08f * std::sqrt(length * width * height / 1120);
        Vec3 half{.5f * length + 1.6f, .5f * width + 1.4f, 0};
        // Lattice rows share a shelf column, so evaluate each one once.
        int row = int(2 * half.x / cell) + 8;
        std::vector<float> columns;
        for (int j = 0; j < int(2 * half.y / cell) + 8; ++j)
            for (int i = 0; i < row; ++i) columns.push_back(platform(-half.x + i * cell, -half.y + j * cell));
        Mesh m = skin(Vec3{-half.x, -half.y, -1.35f}, Vec3{half.x, half.y, height + 1.1f}, cell, .8f, [&](Vec3 p) {
            // Close the block below the seabed skirt.
            float hem = std::min({half.x - std::abs(p.x), half.y - std::abs(p.y), p.z + 1.2f}) - 1.5f * cell;
            size_t column = size_t(std::lround((p.y + half.y) / cell)) * row + std::lround((p.x + half.x) / cell);
            return std::min(solid(p, columns[column]), hem);
        });
        keep_largest(m);
        m.name = "Arch bedrock";
        m.default_material = rock;
        m.default_part = cliff;
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) // Granular pitting finer than the lattice
            m.positions[i] += m.normals[i] * (.026f * noise(m.positions[i], 11, 2));
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        crown_z = 0;
        for (Vec3 p : m.positions) crown_z = std::max(crown_z, p.z);
        out.meshes.push_back(std::move(m));
    }
    float crown_z = 0;

    void shelf_floor() {
        auto s = stations(-.75f * length, .75f * length, .16f, 90, 1.16f);
        Mesh m;
        m.name = "Shelf seabed";
        m.default_material = seabed;
        m.default_part = shelf;
        for (size_t j = 0; j < s.size(); ++j)
            for (size_t i = 0; i < s.size(); ++i) {
                float x = s[i], y = s[j];
                Vec3 p{x, y, platform(x, y) - .015f};
                m.positions.push_back(p);
                float sandy = smoothstep(-.02f, .2f, noise({x, y, 57}, .3f, 3)) * smoothstep(-.6f, -1.3f, p.z);
                Vec4 c = mix(Vec4{.05f, .052f, .026f, .1f} * (1 + .9f * noise(p, 1.3f, 4)), {.27f, .235f, .165f, .32f}, .85f * sandy);
                m.vertex_albedo.push_back(c);
                if (i && j) {
                    uint32_t c3 = j * s.size() + i, d = c3 - 1, b = c3 - s.size(), a = b - 1;
                    m.indices.insert(m.indices.end(), {a, b, c3, a, c3, d});
                }
            }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (auto& a : m.attrs) a.moisture = .5f;
        out.meshes.push_back(std::move(m));
    }

    uint32_t add_prototype(Prototype p) {
        uint32_t slot = out.instances.size(), id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        return slot;
    }

    void fallen_blocks() {
        constexpr int forms = 6;
        uint32_t first = out.instances.size();
        for (int i = 0; i < forms; ++i) {
            Seed key = seed.child("block", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = 4;
            o.fracture_planes = 11;
            o.fracture_strength = .42f;
            o.ridge_strength = .13f;
            o.micro_roughness = .02f;
            o.material = rock;
            o.part = block;
            float flat = r.range(.48f, .75f);
            Mesh m = geom_ops::make_displaced_rock(key, {1, .78f, flat}, o);
            geom_ops::ensure_attrs(m);
            for (size_t k = 0; k < m.positions.size(); ++k) {
                Vec3 q = m.positions[k];
                float band = noise({q.x * .4f, q.y * .4f, q.z * 6}, 1, 3), film = smoothstep(.35f, -.1f, q.z + .5f * noise(q, 2, 3));
                m.vertex_albedo.push_back(mix(Vec4{.062f, .054f, .042f, .085f} * (1 + band), {.03f, .037f, .01f, .22f}, .85f * film));
                m.attrs[k].moisture = .8f;
            }
            Prototype p;
            p.name = "Fallen block";
            p.meshes.push_back(std::move(m));
            add_prototype(std::move(p));
        }
        for (int i = 0; i < 150; ++i) {
            Rng r(seed.child("rockfall", i));
            float a = r.uniform() * kTwoPi, u = r.uniform(), reach = r.range(.86f, 1.5f);
            Vec3 p = radial(a) * Vec3{.5f * length, .5f * width, 0} * reach;
            float size = (.16f + .85f * u * u * u) * (1.25f - .45f * reach);
            p.z = platform(p.x, p.y) + .25f * size;
            float yaw = r.uniform() * kTwoPi, tilt = r.range(-.4f, .4f), tone = r.range(.75f, 1.25f);
            InstanceState s;
            s.tint_scale = Vec3(tone);
            out.instances[first + r.range_int(0, forms - 1)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt) * Mat4::scale(size), s);
        }
    }

    // Growth is rooted on sampled faces of the finished rock, so none of it floats.
    void intertidal() {
        const Mesh& m = out.meshes.front();
        uint32_t cluster = 0;
        for (int v = 0; v < 3; ++v) {
            Mesh c;
            c.name = "Barnacle cluster";
            c.default_material = crust;
            c.default_part = shells;
            Rng r(seed.child("barnacles", v));
            for (int i = 0; i < 34; ++i) {
                Vec2 d = r.disk();
                float rad = r.range(.09f, .2f), tall = rad * r.range(.7f, 1.2f);
                geom_ops::append_mesh(c, geom_ops::make_cylinder(rad, rad * .45f, tall, 6, 1, crust, shells, true),
                                      Mat4::translation({d.x, d.y, -.02f}), r.range(-.5f, .5f));
            }
            geom_ops::ensure_attrs(c);
            Prototype p;
            p.name = "Barnacle cluster";
            p.meshes.push_back(std::move(c));
            uint32_t slot = add_prototype(std::move(p));
            if (!v) cluster = slot;
        }
        CurveSet fronds;
        fronds.name = "Rockweed fronds";
        fronds.material = weed;
        fronds.part = kelp;
        size_t faces = m.triangle_count();
        for (int i = 0; i < 60000; ++i) {
            Rng r(seed.child("spat", i));
            const uint32_t* t = &m.indices[3 * size_t(r.uniform() * faces)];
            Vec3 a = m.positions[t[0]], b = m.positions[t[1]], c = m.positions[t[2]], p = (a + b + c) / 3;
            Vec3 n = normalize(cross(b - a, c - a));
            float ragged = p.z + .55f * noise(p, .9f, 4);
            if (n.z < -.3f || p.z < -.25f) continue;
            if (ragged > 1.05f && ragged < 1.95f && r.chance(.35f)) {
                auto f = Basis::from_normal(n);
                float size = r.range(.035f, .1f), tone = r.range(.6f, 1.15f);
                InstanceState s;
                s.tint_scale = Vec3(tone);
                out.instances[cluster + r.range_int(0, 2)].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p - n * .008f) * Mat4::scale(size), s);
            } else if (ragged < .85f && noise(p, .8f, 3) > -.12f && r.chance(.5f)) {
                for (int k = 0; k < 4; ++k) {
                    Vec3 q = p, dir = normalize(n * .8f + r.unit_sphere() * .6f);
                    float len = r.range(.14f, .42f), w = r.range(.006f, .014f);
                    std::vector<Vec3> path{q - n * .01f};
                    for (int j = 0; j < 4; ++j) {
                        dir = normalize(dir - up * .75f + r.unit_sphere() * .25f);
                        float into = dot(dir, n);
                        if (into < .04f) dir = normalize(dir + n * (.04f - into));
                        q += dir * (len / 4);
                        path.push_back(q);
                    }
                    fronds.add_strand(path, {w * .5f, w, w * 1.15f, w, w * .4f}, r.range(-.8f, .8f));
                }
            }
        }
        out.curves.push_back(std::move(fronds));
        CurveSet blades;
        blades.name = "Crown fescue";
        blades.material = thrift;
        blades.part = turf;
        for (int i = 0; i < 26000; ++i) {
            Rng r(seed.child("turf", i));
            const uint32_t* t = &m.indices[3 * size_t(r.uniform() * faces)];
            Vec3 a = m.positions[t[0]], b = m.positions[t[1]], c = m.positions[t[2]], p = (a + b + c) / 3, n = normalize(cross(b - a, c - a));
            if (p.z < .62f * height || n.z < .62f || noise(p + Vec3(91), .8f, 3) < .05f) continue;
            for (int k = 0; k < 20; ++k) {
                Vec2 d = r.disk();
                float h = r.range(.07f, .24f), w = r.range(.0016f, .003f);
                Vec3 root = p + Vec3{d.x * .07f, d.y * .07f, -.05f}, lean = (Vec3{d.x, d.y, 0} * .7f + Vec3{.1f, -.4f, 0}) * h;
                blades.add_strand({root, root + lean * .35f + up * (.6f * h), root + lean + up * (.8f * h)}, {w, w * .8f, .0004f}, r.range(-.8f, .8f));
            }
        }
        if (!blades.empty()) out.curves.push_back(std::move(blades));
    }

    // -- Sea -------------------------------------------------------------

    // Metres to the nearest dry rock at the waterline, by two chamfer passes.
    struct Shoreline {
        float lo_x, lo_y, cell;
        int nx, ny;
        std::vector<float> d;
        float at(float x, float y) const {
            float u = clampf((x - lo_x) / cell, 0, nx - 1.01f), v = clampf((y - lo_y) / cell, 0, ny - 1.01f);
            int i = int(u), j = int(v);
            auto f = [&](int a, int b) { return d[size_t(j + b) * nx + i + a]; };
            return lerpf(lerpf(f(0, 0), f(1, 0), u - i), lerpf(f(0, 1), f(1, 1), u - i), v - j);
        }
    } shore;

    void trace_shore() {
        float ex = .5f * length + 7, ey = .5f * width + 7;
        shore = {-ex, -ey, .1f, int(20 * ex), int(20 * ey), {}};
        auto& d = shore.d;
        d.assign(size_t(shore.nx) * shore.ny, 99);
        for (Vec3 p : out.meshes.front().positions)
            if (std::abs(p.z - .1f) < .12f) {
                int i = int((p.x + ex) * 10), j = int((p.y + ey) * 10);
                d[size_t(j) * shore.nx + i] = 0;
            }
        auto relax = [&](int i, int j, int a, int b, float w) {
            if (i + a < 0 || j + b < 0 || i + a >= shore.nx || j + b >= shore.ny) return;
            float& q = d[size_t(j) * shore.nx + i];
            q = std::min(q, d[size_t(j + b) * shore.nx + i + a] + w * shore.cell);
        };
        for (int j = 0; j < shore.ny; ++j)
            for (int i = 0; i < shore.nx; ++i)
                relax(i, j, -1, 0, 1), relax(i, j, 0, -1, 1), relax(i, j, -1, -1, 1.41f), relax(i, j, 1, -1, 1.41f);
        for (int j = shore.ny - 1; j >= 0; --j)
            for (int i = shore.nx - 1; i >= 0; --i)
                relax(i, j, 1, 0, 1), relax(i, j, 0, 1, 1), relax(i, j, 1, 1, 1.41f), relax(i, j, -1, 1, 1.41f);
    }

    // Swell approaches from +Y. Wavelengths the local mesh cannot carry fade out.
    float swell(float x, float y, float gap) const {
        static constexpr float waves[][4] = {// Wavelength, amplitude, heading, phase
                                             {17, .13f, -1.45f, 0},   {9.3f, .085f, -1.72f, 1.7f}, {5.1f, .055f, -1.2f, 4.1f}, {3.1f, .034f, -2.0f, 2.2f},
                                             {1.9f, .02f, -1.05f, .6f}, {1.15f, .011f, -2.2f, 5.2f}, {.7f, .006f, -1.5f, 3.3f}};
        float bend = .9f * noise({x, y, 61}, .11f, 2), z = 0;
        for (const auto& w : waves) {
            float keep = smoothstep(.5f, .2f, gap / w[0]);
            if (keep <= 0) continue;
            Vec3 h = radial(w[2]);
            float s = std::sin(kTwoPi * (h.x * x + h.y * y) / w[0] + w[3] + bend * (1.2f + 4 / w[0]));
            // Sharpen crests, flatten troughs.
            z += keep * w[1] * (1.6f * std::pow(.5f + .5f * s, 1.7f) - .62f);
        }
        z += .09f * smoothstep(.9f, .2f, gap) * noise({x * 1.2f, y * 1.7f, 63}, .9f, 4);
        return z * rough_sea;
    }
    float sea_level(float x, float y, float gap) const {
        float d = shore.at(x, y), pile = gauss(d / .9f);
        // Waves pile up against the rock, higher on the exposed face.
        return swell(x, y, gap) + rough_sea * pile * (.05f + .09f * smoothstep(-2, 3, y) + .16f * noise({x, y, 67}, .9f, 3));
    }

    void ocean() {
        float half = .75f * length;
        auto s = stations(-half, half, .125f, 3000, 1.14f);
        Mesh m;
        m.name = "Sea surface";
        m.default_material = water;
        m.default_part = sea;
        auto gap = [&](size_t i) { return i + 1 < s.size() ? s[i + 1] - s[i] : s[i] - s[i - 1]; };
        for (size_t j = 0; j < s.size(); ++j)
            for (size_t i = 0; i < s.size(); ++i) {
                m.positions.push_back({s[i], s[j], sea_level(s[i], s[j], std::max(gap(i), gap(j)))});
                if (i && j) {
                    uint32_t c = j * s.size() + i, d = c - 1, b = c - s.size(), a = b - 1;
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                }
            }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    float foam_density(float x, float y) const {
        float d = shore.at(x, y);
        Vec3 p{x, y, 0};
        // Backwash drags the lace away from the rock and down the swell.
        Vec3 q = p + Vec3{noise({x, y, 71}, .8f, 3), noise({x, y, 73}, .8f, 3), 0} * .8f;
        q.y *= .72f;
        Vec2 big = worley_noise(q * 1.5f + offset), mid = worley_noise(q * 3.7f + offset), small = worley_noise(q * 9 + offset);
        float web = std::max({1 - 2.9f * (big.y - big.x), .9f - 2.6f * (mid.y - mid.x), .66f - 2.4f * (small.y - small.x)});
        float reach = 3.4f + 2.6f * noise({x, y, 79}, .24f, 3) + .8f * smoothstep(-1, 3, y);
        float field = 1.0f * smoothstep(.55f, 0, d + .3f * noise(p, 1.7f, 3)) + .78f * smoothstep(reach, .1f, d);
        // Broken crests leave detached streaks offshore.
        float streak = smoothstep(.06f, .3f, noise({x * .5f, y * 1.6f, 83}, .34f, 4)) * smoothstep(9, 4, d);
        return web * (.35f + .65f * std::max(field, .72f * streak)) + .85f * field - .86f + .42f * streak + .5f * noise(p, 5, 3);
    }

    void whitewater() {
        constexpr float cell = .042f;
        float ex = .5f * length + 5, ey = .5f * width + 5.6f;
        int nx = int(2 * ex / cell), ny = int(2 * ey / cell);
        Mesh m;
        m.name = "Whitewater";
        m.default_material = froth;
        m.default_part = surf;
        m.double_sided = true;
        std::vector<uint32_t> above(nx + 1, ~0u), below(nx + 1, ~0u);
        for (int j = 0; j < ny; ++j) {
            std::swap(above, below);
            std::fill(above.begin(), above.end(), ~0u);
            for (int i = 0; i < nx; ++i) {
                float x = -ex + (i + .5f) * cell, y = -ey + (j + .5f) * cell;
                float density = foam_density(x, y);
                // Dithered cells read as thinning bubbles once a pixel covers several.
                if (smoothstep(-.05f, .5f, density) <= hash_float(uint32_t(i * 15731 + j * 789221))) continue;
                auto vertex = [&](std::vector<uint32_t>& row, int a, int b) {
                    if (row[a] != ~0u) return row[a];
                    float px = -ex + a * cell, py = -ey + b * cell;
                    row[a] = m.positions.size();
                    float froth_top = .05f * smoothstep(.5f, 1.3f, density) * (.6f + noise({px, py, 87}, 6, 2));
                    m.positions.push_back({px, py, sea_level(px, py, .115f) + .013f + froth_top});
                    float thick = smoothstep(.0f, .85f, density), bubble = .84f + .26f * hash_float(uint32_t(a * 7919 + b * 104729));
                    m.vertex_albedo.push_back(mix({.2f, .28f, .275f, .16f}, {.62f, .65f, .64f, .5f}, thick) * bubble);
                    return row[a];
                };
                uint32_t a = vertex(below, i, j), b = vertex(below, i + 1, j), c = vertex(above, i + 1, j + 1), d = vertex(above, i, j + 1);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void build(bool afloat) {
        bedrock();
        AttrBakeOptions bake;
        bake.ao_radius = 2.2f;
        geom_ops::populate_surface_attrs(out, bake);
        Mesh& m = out.meshes.front();
        for (size_t i = 0; i < m.positions.size(); ++i)
            m.vertex_albedo.push_back(stone_tone(m.positions[i], m.normals[i], m.attrs[i]));
        out.bounds.min = {-.5f * length, -.5f * width, -.4f};
        out.bounds.max = {.5f * length, .5f * width, crown_z};
        trace_shore();
        intertidal();
        fallen_blocks();
        shelf_floor();
        if (afloat) {
            ocean();
            whitewater();
        }
        for (auto& g : out.meshes) {
            g.positions.shrink_to_fit();
            g.indices.shrink_to_fit();
            g.vertex_albedo.shrink_to_fit();
            g.attrs.shrink_to_fit();
        }
        out.estimated_mass_kg = 2450. * .42 * length * width * height;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "coastal_sea_stack_arch";
    out.category = "geology.coastal";
    SeaArch arch(out, seed, params, env);
    // A tile that supplies its own sea can switch this one off.
    arch.build(params.get_float("water_plane", 1) > .5f);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coastal_sea_stack_arch", "geology.coastal",
                    "Wave-carved bedded sea arch with tidal zonation, guano-streaked crown and foaming surf line",
                    generate_asset)
