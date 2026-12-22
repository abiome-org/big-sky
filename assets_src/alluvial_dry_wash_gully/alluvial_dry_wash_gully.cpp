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
std::vector<float> stations(float lo, float hi, float cell, float skirt, float growth) {
    std::vector<float> s;
    for (float d = 0, step = cell; d < skirt;) s.push_back(lo - (d = std::min(skirt, d + (step *= growth))));
    std::reverse(s.begin(), s.end());
    int n = int(std::ceil((hi - lo) / cell));
    for (int i = 0; i <= n; ++i) s.push_back(lerpf(lo, hi, float(i) / n));
    for (float d = 0, step = cell; d < skirt;) s.push_back(hi + (d = std::min(skirt, d + (step *= growth))));
    return s;
}

// Naive surface nets on a rectilinear lattice. Positive samples are solid.
template <class F> Mesh skin(const std::vector<float>& xs, const std::vector<float>& ys, const std::vector<float>& zs, F field) {
    const std::vector<float>* axes[3] = {&xs, &ys, &zs};
    size_t nx = xs.size(), ny = ys.size(), nz = zs.size(), step[3] = {1, nx, nx * ny};
    std::vector<float> v(step[2] * nz);
    for (size_t k = 0; k < nz; ++k)
        for (size_t j = 0; j < ny; ++j)
            for (size_t i = 0; i < nx; ++i) v[k * step[2] + j * step[1] + i] = field(i, j, zs[k]);
    std::vector<uint32_t> id(v.size(), ~0u);
    Mesh m;
    for (size_t k = 0; k + 1 < nz; ++k)
        for (size_t j = 0; j + 1 < ny; ++j)
            for (size_t i = 0; i + 1 < nx; ++i) {
                size_t c = k * step[2] + j * step[1] + i, at[3] = {i, j, k};
                float d[8];
                int solid = 0;
                for (int q = 0; q < 8; ++q) solid += (d[q] = v[c + (q & 1) + (q >> 1 & 1) * step[1] + (q >> 2) * step[2]]) > 0;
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
                Vec3 p;
                for (int a = 0; a < 3; ++a) p[a] = lerpf((*axes[a])[at[a]], (*axes[a])[at[a] + 1], sum[a] / hits);
                id[c] = m.positions.size();
                m.positions.push_back(p);
            }
    for (size_t k = 1; k + 1 < nz; ++k)
        for (size_t j = 1; j + 1 < ny; ++j)
            for (size_t i = 1; i + 1 < nx; ++i) {
                size_t c = k * step[2] + j * step[1] + i;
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

// X follows the wash. The outer bend undercuts the -Y bank; an inset terrace steps up on +Y.
struct Arroyo {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("basin")).unit_sphere() * 39;
    PartId earth = out.register_part("Alluvial cutbank and wash floor", "terrain.arroyo");
    PartId clasts = out.register_part("Flash-flood cobble bars", "geology.cobble");
    PartId gravel = out.register_part("Exposed gravel lenses", "geology.gravel");
    PartId curls = out.register_part("Desiccated mud curls", "terrain.mud");
    PartId deadwood = out.register_part("Stranded flood branches", "vegetation.deadwood");
    PartId roots = out.register_part("Exposed rootlets", "vegetation.root");
    PartId grass = out.register_part("Desert bunchgrass", "vegetation.grass");
    PartId shrub = out.register_part("Rim scrub", "vegetation.shrub");
    MaterialId alluvium, stone, mud, bleached, rootlet, straw, live, bark, leaf;
    float half_length, half_width, depth, phase, lush;
    static constexpr float skirt = 34;

    static constexpr Vec4 loam{.225f, .136f, .073f, .29f}, wash{.3f, .215f, .132f, .36f}, plain{.344f, .307f, .246f, .365f};

    struct Bed {
        float base, recess;
        Vec4 tone;
        bool gravelly;
    };
    std::vector<Bed> beds;

    Arroyo(AssetGeometry& asset, Seed key, const AssetParams& params, const EnvState& state) : out(asset), seed(key), env(state) {
        half_length = .5f * clampf(params.get_float("length", 18), 8, 40);
        half_width = .5f * clampf(params.get_float("width", 10), 6, 20);
        depth = clampf(params.get_float("depth", 2.2f), .9f, 4);
        phase = Rng(seed.child("meander")).range(-.5f, .5f);
        lush = smoothstep(.06f, .3f, env.season) * (1 - smoothstep(.36f, .62f, env.season)) * (.6f + .4f * env.moisture);
        materials();
        stratigraphy();
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::LimeMortar);
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.patch_radius = std::max(half_length + skirt, 4.4f * half_width + 6) + 6;
        h.preferred_camera_dist = 2.5f * half_length;
        h.preferred_target_z = -.55f * depth;
        CutoutVolume cut;
        cut.kind = CutoutVolume::Kind::ChannelTrough;
        cut.center = {0, 1.2f * half_width, 0};
        cut.half_extents = {half_length + skirt - 8, 3.8f * half_width, 1};
        cut.target_z = -depth - .8f;
        cut.blend_width = 1.6f;
        cut.surface_material = mat_id(B::LimeMortar);
        out.cutouts.push_back(cut);
        // The sculpted rim replaces the terrain skin out to the hem.
        CutoutVolume pad;
        pad.half_extents = {half_length + skirt - 8, 4.4f * half_width + 3, 1};
        pad.target_z = -.3f;
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::LimeMortar);
        out.cutouts.push_back(pad);
    }

    MaterialId mineral(const char* name, Detail detail, Vec4 c, float rough, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(B::LimeMortar));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
        m.roughness = rough;
        m.coat_roughness = .55f; // Pores break up any moisture film
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = c.xyz() * .72f;
        return out.custom_materials.register_material(m);
    }

    void materials() {
        auto& lib = out.custom_materials;
        alluvium = mineral("desert_alluvium", Detail::LimeMortar, loam, .94f, .5f, 44);
        stone = mineral("fanglomerate_clast", Detail::LimeMortar, {.24f, .2f, .16f, .28f}, .84f, .2f, 55);
        mud = mineral("cracked_mud_film", Detail::LimeMortar, {.29f, .205f, .13f, .35f}, .82f, .08f, 40);
        bleached = mineral("sun_bleached_branch", Detail::LimeMortar, {.31f, .27f, .22f, .42f}, .88f, .15f, 75);
        rootlet = mineral("dry_rootlet", Detail::None, {.13f, .085f, .05f, .24f}, .9f, 0, 1);
        for (auto id : {bleached, rootlet}) {
            auto m = lib.get(id);
            m.density_kg_m3 = 430;
            m.combustibility = .8f;
            lib.set_material(m);
        }
        auto wood = lib.get(mat_id(B::PonderosaBarkOuter));
        wood.name = "rabbitbrush_stem";
        wood.reflectance = Spectrum12::from_rgb_and_nir({.17f, .135f, .1f}, .28f);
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
        straw = foliage("cured_grama", {.35f, .262f, .13f}, .46f, {.15f, .11f, .045f}, .28f);
        live = foliage("green_grama", {.15f, .16f, .065f}, .45f, {.07f, .08f, .025f}, .3f);
        leaf = foliage("rabbitbrush_leaf", lerp({.2f, .19f, .115f}, {.125f, .15f, .075f}, lush), .47f, {.05f, .06f, .025f}, .24f);
    }

    // Fining-upward flood units: gravel sheets, cross-bedded sand, overbank silt and paleosols.
    void stratigraphy() {
        Rng r(seed.child("beds"));
        static constexpr Vec4 fines[] = {{.285f, .183f, .102f, .35f}, {.35f, .25f, .155f, .41f}, {.2f, .105f, .055f, .26f}, {.245f, .165f, .1f, .31f}};
        for (float z = -depth - 1; z < 1;) {
            bool pebbly = r.chance(.36f);
            float thick = r.range(.1f, pebbly ? .24f : .44f), hollow = pebbly ? r.range(-.09f, .02f) : r.range(-.02f, .13f);
            Vec4 tone = pebbly ? Vec4{.215f, .168f, .122f, .26f} : fines[r.range_int(0, 3)];
            beds.push_back({z, hollow, tone * r.range(.88f, 1.1f), pebbly});
            z += thick;
        }
    }

    float noise(Vec3 p, float f, int octaves = 4) const { return fbm(p * f + offset, octaves); }
    float strat(Vec3 p) const { return p.z + .014f * p.x + .16f * noise({p.x, p.y, 3}, .3f, 2); }
    size_t bed_index(float s) const {
        auto it = std::upper_bound(beds.begin(), beds.end(), s, [](float v, const Bed& b) { return v < b.base; });
        return it == beds.begin() ? 0 : size_t(it - beds.begin()) - 1;
    }

    float centre(float x) const { return .23f * half_width * std::sin(.31f * x + phase) + .9f * noise({x, 0, 7}, .12f, 3) + .12f * half_width; }

    struct Column {
        float floor, top, wall; // Bed level, rim level, metres from the cutbank face into the channel
        float x, y;
    };
    Column column(float x, float y) const {
        Vec3 p{x, y, 0};
        float t = y - centre(x), half = .52f * half_width + .8f * noise({x, 5, 9}, .2f, 3) + .32f * noise({x, 5, 11}, .75f, 2);
        Column c{0, 0, t + half, x, y};
        // Braid threads weave between low gravel bars.
        float braid = noise({x * .32f, t * 1.15f, 13}, .8f, 3);
        c.floor = -depth + .010f * x + .34f * braid + .03f * noise(p, 1.8f, 3);
        c.floor += .008f * std::sin(17 * x + 9 * noise(p, .7f, 3)) * smoothstep(.02f, -.1f, braid);
        // Slump cones bury the toe of the bank in places.
        float cone = smoothstep(-.04f, .3f, noise({x, 1, 17}, .42f, 3));
        c.floor += (.95f * cone * depth * .5f + .1f) * std::exp(-std::max(0.f, c.wall + .15f) / (.36f + .5f * cone)) * (1 + .7f * noise(p, 2.3f, 3));
        // Inner bank: a cut step, an abandoned terrace, then the graded valley side.
        float bend = t + .55f * noise({x, 2, 19}, .5f, 3) + .14f * noise(p, 1.9f, 3), terrace = -.71f * depth + .13f * noise(p, .5f, 3);
        c.floor = lerpf(c.floor, terrace, .25f * smoothstep(.4f * half_width, .62f * half_width, bend) + .75f * smoothstep(.62f * half_width, .69f * half_width, bend));
        float rim = .07f * noise(p, .45f, 3) + .02f * noise(p, 2.6f, 2);
        c.floor = lerpf(c.floor, rim, smoothstep(1.9f * half_width, 4.4f * half_width, bend));
        c.top = rim - .05f * smoothstep(-1.4f, 0, c.wall);
        // Rills notch the rim where sheetwash spills over.
        float rill = std::abs(noise({x + .5f * noise(p, .8f, 2), y * .35f, 23}, .42f, 2)) + .3f * smoothstep(-.02f, -.2f, noise({x, 4, 25}, .16f, 2));
        c.top -= .55f * smoothstep(.1f, .0f, rill) * smoothstep(-2.4f, .1f, c.wall);
        float end = smoothstep(half_length + skirt - 7, half_length + skirt - 2, std::abs(x));
        c.floor = lerpf(c.floor, rim, end);
        float hem = std::max(smoothstep(half_length + skirt - 6, half_length + skirt - 1, std::abs(x)), smoothstep(4.4f * half_width + 4.5f, 4.4f * half_width + 6, std::abs(y)));
        c.floor = lerpf(c.floor + .015f * float(c.wall > 0), -.04f, hem);
        c.top = lerpf(c.top + .015f, -.04f, hem);
        return c;
    }

    float solid(const Column& c, float z) const {
        float bed = c.floor - z;
        if (c.wall > 1.4f) return bed;
        float roof = c.top - z;
        if (c.wall < -1.9f) return roof;
        Vec3 p{c.x, c.y, z};
        float over = z + depth, below_rim = c.top - z;
        const Bed& b = beds[bed_index(strat(p))];
        float face = -c.wall - .13f * over;
        // Vertical flutes and pipes in the silt. Loose sand recedes, armoured gravel stands proud.
        face += .3f * noise({p.x, p.y, z * .22f}, 1.05f, 3) + .1f * noise(p, 3.4f, 3) + .035f * noise(p, 9, 2) - b.recess;
        // Flood scour undermines the toe, leaving a root-bound cornice.
        face -= .62f * gauss((over - .42f) / .4f) * smoothstep(-.3f, .12f, noise({p.x, 0, 29}, .33f, 3));
        face += .2f * smoothstep(.34f, .1f, below_rim) * smoothstep(-.25f, .2f, noise({p.x, 0, 31}, .8f, 3));
        return std::max(std::min(face, roof), bed);
    }

    // Undercutting can isolate crumbs in the field. Only the connected ground stands.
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

    float ground(float x, float y) const { // Highest walkable surface
        Column c = column(x, y);
        return c.wall < -.55f ? c.top : c.floor;
    }

    Vec4 tone(Vec3 p, Vec3 n, const Column& c) const {
        float s = strat(p);
        const Bed& b = beds[bed_index(s)];
        Vec4 bank = b.tone * (1 + .45f * noise({p.x * .3f, p.y * .3f, s * 13}, 1, 3) + .25f * noise(p, 2.2f, 3));
        // Calcite rind and drips of redeposited silt.
        bank = mix(bank, {.43f, .37f, .29f, .47f}, .42f * smoothstep(.16f, .36f, noise({p.x * 2.5f, p.y * 2.5f, p.z * .35f}, 1, 3)));
        float braid = noise({p.x * .32f, (p.y - centre(p.x)) * 1.15f, 13}, .8f, 3);
        Vec4 bed = mix(Vec4{.43f, .35f, .252f, .47f}, wash * .8f, smoothstep(-.06f, .16f, braid + .3f * noise(p, 1.5f, 3)));
        bed = mix(bed, {.215f, .142f, .088f, .28f}, .7f * smoothstep(-.16f, -.3f, braid));
        Vec4 soil = mix(loam, wash, saturate(.45f + 1.5f * noise(p, .6f, 4)));
        float high = smoothstep(-.9f * depth, -.74f * depth, p.z);
        Vec4 flat = mix(bed, soil, high) * (1 + .3f * noise(p, .9f, 4));
        float steep = smoothstep(.86f, .6f, n.z) * smoothstep(1.1f, .5f, c.wall);
        Vec4 r = mix(flat, bank, std::max(steep, .55f * smoothstep(.9f, .7f, n.z)));
        float dist = std::hypot(p.x / half_length, .45f * p.y / half_width);
        float margin = smoothstep(2, 3.3f, dist + .5f * noise({p.x, p.y, 37}, .1f, 3)) * smoothstep(-.6f, -.1f, p.z);
        return mix(r, plain, margin);
    }

    void landform() {
        constexpr float cell = .068f;
        auto xs = stations(-half_length - 1.5f, half_length + 1.5f, cell, skirt - 1.5f, 1.09f);
        auto ys = stations(-half_width - 1, half_width + 1.5f, cell, 3.4f * half_width + 5, 1.075f);
        std::vector<float> zs;
        for (float z = -depth - .75f; z < .42f; z += cell) zs.push_back(z);
        std::vector<Column> columns;
        columns.reserve(xs.size() * ys.size());
        for (float y : ys)
            for (float x : xs) columns.push_back(column(x, y));
        Mesh m = skin(xs, ys, zs, [&](size_t i, size_t j, float z) { return solid(columns[j * xs.size() + i], z); });
        keep_largest(m);
        m.name = "Incised alluvium";
        m.default_material = alluvium;
        m.default_part = earth;
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        out.meshes.push_back(std::move(m));
    }

    void paint() {
        Mesh& m = out.meshes.front();
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            Column c = column(p.x, p.y);
            m.vertex_albedo.push_back(tone(p, m.normals[i], c));
            auto& a = m.attrs[i];
            a.height_above_ground = 1;
            a.color_jitter = .4f * gradient_noise(p * 5 + offset);
            // The deepest threads hold the last of the flood.
            a.moisture = smoothstep(.3f, .9f, env.moisture) * smoothstep(-.75f * depth, -1.05f * depth, p.z) + .28f * smoothstep(.6f, .1f, a.sky_exposure) * smoothstep(-.6f * depth, -.9f * depth, p.z);
        }
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            Vec3 p = m.positions[m.indices[f]];
            float far = std::max(std::abs(p.x) - half_length - 9, 1.2f * (std::abs(p.y) - half_width - 7)) / 8;
            // Hand over to the terrain's own mineral in dithered cells so no outline shows.
            m.face_materials.push_back(p.z > -.2f && far > hash_float(uint32_t(f)) ? mat_id(B::LimeMortar) : alluvium);
        }
    }

    // -- Clasts ----------------------------------------------------------

    static constexpr int forms = 7;
    uint32_t stones = 0;

    uint32_t add_prototype(Prototype p) {
        uint32_t slot = out.instances.size(), id = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = id;
        return slot;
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

    static Vec3 lithology(Rng& r) {
        static constexpr Vec3 rocks[] = {{1, .92f, .84f}, {.62f, .56f, .52f}, {1.35f, 1.28f, 1.15f}, {1.02f, .68f, .48f}, {.42f, .4f, .4f}};
        static constexpr float share[] = {.36f, .24f, .12f, .18f, .1f};
        float u = r.uniform();
        int i = 0;
        while (i < 4 && u > share[i]) u -= share[i++];
        return rocks[i] * r.range(.75f, 1.2f);
    }

    void cobble_bars() {
        for (int i = 0; i < forms; ++i) {
            Seed key = seed.child("clast", i);
            Rng r(key);
            RockOptions o;
            o.subdivisions = i < 4 ? 3 : 2;
            o.fracture_planes = 9; // Short transport leaves clasts subangular
            o.fracture_strength = .3f;
            o.ridge_strength = .14f;
            o.micro_roughness = .015f;
            o.flatten_bottom = 0;
            o.material = stone;
            o.part = clasts;
            float b = r.range(.66f, .92f), c = r.range(.45f, .72f);
            Prototype p;
            p.name = "Subangular clast";
            p.meshes.push_back(geom_ops::make_displaced_rock(key, {1, b, c}, o));
            geom_ops::ensure_attrs(p.meshes[0]);
            uint32_t slot = add_prototype(std::move(p));
            if (!i) stones = slot;
        }
        auto lay = [&](Rng& r, float x, float y, float size) {
            float z = ground(x, y) + size * r.range(-.05f, .25f), yaw = kHalfPi + .6f * r.normal(), dip = -clampf(.3f + .22f * r.normal(), -.2f, .8f), roll = .2f * r.normal();
            InstanceState s;
            s.tint_scale = lerp(lithology(r), {1.2f, .94f, .68f}, .3f); // Dust film
            s.nir_scale = luminance(s.tint_scale);
            int form = size > .055f ? r.range_int(0, 3) : r.range_int(4, forms - 1);
            out.instances[stones + form].add(Mat4::translation({x, y, z}) * Mat4::rotation_y(dip) * Mat4::rotation_x(roll) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        };
        Spacing space;
        for (int i = 0; i < 18000; ++i) {
            Rng r(seed.child("cobble", i));
            float x = (half_length + 5) * r.range(-1, 1), t = half_width * r.range(-.6f, 1.9f), y = centre(x) + t, u = r.uniform();
            Column c = column(x, y);
            if (c.wall < .1f) continue;
            float bar = noise({x * .32f, t * 1.15f, 13}, .8f, 3) + .22f * noise({x, y, 41}, 1.1f, 3);
            float size = .032f + .21f * std::pow(u, 4.f) * (1 + smoothstep(.05f, .25f, bar));
            if (!r.chance(saturate(.1f + 4.2f * bar + .3f * smoothstep(.7f, .1f, c.wall)) * (t > .66f * half_width ? .22f : 1))) continue;
            if (space.claim(x, y, size)) lay(r, x, y, size);
        }
        for (int i = 0; i < 34000; ++i) {
            Rng r(seed.child("granule", i));
            float x = (half_length + 3) * r.range(-1, 1), y = r.range(-half_width - 2, half_width + 8), u = r.uniform(), size = .01f + .034f * u * u;
            Column c = column(x, y);
            if (std::abs(c.wall + .2f) < .35f) continue;
            float patch = noise({x, y, 43}, .9f, 3) + (c.wall > 0 ? 1.1f * noise({x * .32f, (y - centre(x)) * 1.15f, 13}, .8f, 3) + .5f * smoothstep(.7f * half_width, .9f * half_width, y - centre(x)) : .08f);
            if (r.chance(saturate(.4f + 2.2f * patch))) lay(r, x, y, size);
        }
        // Clasts weathering out of the gravel lenses, bedded in the actual face.
        const Mesh& m = out.meshes.front();
        size_t faces = m.triangle_count();
        for (int i = 0; i < 90000; ++i) {
            Rng r(seed.child("lens", i));
            const uint32_t* t = &m.indices[3 * size_t(r.uniform() * faces)];
            Vec3 a = m.positions[t[0]], b = m.positions[t[1]], c = m.positions[t[2]], p = (a + b + c) / 3, n = normalize(cross(b - a, c - a));
            if (n.z > .62f || p.z > -.12f || std::abs(p.x) > half_length + 3 || !beds[bed_index(strat(p))].gravelly) continue;
            float u = r.uniform(), size = .014f + .062f * u * u * u, yaw = r.uniform() * kTwoPi;
            InstanceState s;
            s.tint_scale = lerp(lithology(r), {1.15f, .9f, .68f}, .4f);
            s.nir_scale = luminance(s.tint_scale);
            s.part_override = gravel;
            out.instances[stones + r.range_int(4, forms - 1)].add(Mat4::translation(p - n * (.2f * size)) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        }
    }

    // Polygons are true Voronoi cells of the drying slurry, dished as the surface shrinks faster.
    void mud_curls() {
        constexpr float pitch = .17f;
        Mesh m;
        m.name = "Mud polygons";
        m.default_material = mud;
        m.default_part = curls;
        m.double_sided = true;
        auto site = [&](int i, int j) {
            Rng r(seed.child("crack", uint64_t(i + 5000) * 10007 + j + 5000));
            float a = r.uniform(), b = r.uniform();
            return Vec3{(i + a) * pitch, (j + b) * pitch, 0};
        };
        int ni = int((half_length + 2) / pitch), nj = int((half_width + 1) / pitch);
        for (int j = -nj; j <= nj; ++j)
            for (int i = -ni; i <= ni; ++i) {
                Vec3 s = site(i, j);
                Column c = column(s.x, s.y);
                float braid = noise({s.x * .32f, (s.y - centre(s.x)) * 1.15f, 13}, .8f, 3);
                Rng r(seed.child("curl", uint64_t(i + 5000) * 10007 + j + 5000));
                if (c.wall < .5f || c.floor > -.8f * depth || braid > -.07f + .07f * r.uniform()) continue;
                std::vector<Vec3> poly{{-.3f, -.3f, 0}, {.3f, -.3f, 0}, {.3f, .3f, 0}, {-.3f, .3f, 0}};
                for (int b = -2; b <= 2; ++b)
                    for (int a = -2; a <= 2; ++a) {
                        if (!a && !b) continue;
                        Vec3 d = site(i + a, j + b) - s;
                        float limit = .5f * dot(d, d) - .011f * length(d);
                        std::vector<Vec3> kept;
                        for (size_t k = 0; k < poly.size(); ++k) {
                            Vec3 p = poly[k], q = poly[(k + 1) % poly.size()];
                            float dp = dot(p, d) - limit, dq = dot(q, d) - limit;
                            if (dp <= 0) kept.push_back(p);
                            if ((dp < 0) != (dq < 0)) kept.push_back(lerp(p, q, dp / (dp - dq)));
                        }
                        poly = std::move(kept);
                    }
                if (poly.size() < 3) continue;
                float curl = r.range(.1f, .42f), shade = r.range(.78f, 1.2f);
                Vec4 tone = mix(Vec4{.33f, .238f, .15f, .39f}, {.225f, .15f, .092f, .29f}, r.uniform()) * shade;
                uint32_t base = m.positions.size();
                auto put = [&](Vec3 q, float t) {
                    float x = s.x + q.x * t, y = s.y + q.y * t;
                    m.positions.push_back({x, y, column(x, y).floor + .01f + curl * dot(q, q) * t * t * 1.8f});
                    m.vertex_albedo.push_back(tone * (t > .9f ? 1.12f : 1));
                };
                put({}, 0);
                uint32_t n = poly.size();
                for (float t : {.6f, 1.f})
                    for (Vec3 q : poly) put(q, t);
                for (uint32_t k = 0; k < n; ++k) {
                    uint32_t a = base + 1 + k, b = base + 1 + (k + 1) % n, c2 = b + n, d = a + n;
                    m.indices.insert(m.indices.end(), {base, a, b, a, d, c2, a, c2, b});
                }
            }
        if (m.empty()) return;
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (auto& a : m.attrs) a.height_above_ground = 1;
        out.meshes.push_back(std::move(m));
    }

    // -- Wood and plants -------------------------------------------------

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
                m.vertex_albedo.push_back((mix({.35f, .325f, .285f, .45f}, {.25f, .2f, .145f, .38f}, saturate(.35f + 1.5f * knot)) * clampf(grey, .22f, 1.35f)));
                if (i && j) {
                    uint32_t q = base + j * (sides + 1) + i;
                    m.indices.insert(m.indices.end(), {q - sides - 2, q - sides - 1, q, q - sides - 2, q, q - 1});
                }
            }
        }
    }

    void flood_debris() {
        Mesh m;
        m.name = "Stranded branches";
        m.default_material = bleached;
        m.default_part = deadwood;
        struct Drift {
            float x, t, yaw, len, rad;
        };
        // The largest limb lodged against the bar and snared the rest.
        const Drift drifts[] = {{-.12f * half_length, .1f * half_width, .34f, 4.1f, .088f}, {-.02f * half_length, .19f * half_width, -.62f, 2.9f, .058f}, {.4f * half_length, -.12f * half_width, .2f, 2.5f, .052f}, {-.62f * half_length, .3f * half_width, -.18f, 2.2f, .045f}};
        int count = 4 + int(3 * env.wind_damage);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("drift", i));
            Drift d = drifts[i % 4];
            if (i >= 4) d.x += r.range(-3, 3), d.yaw += r.range(-1, 1);
            Vec3 dir = radial(d.yaw + r.range(-.12f, .12f)), root{d.x, centre(d.x) + d.t, 0};
            std::vector<Vec3> stem;
            for (int k = 0; k <= 7; ++k) {
                float s = k / 7.f;
                Vec3 p = root + dir * (d.len * s) + cross(up, dir) * (.2f * std::sin(4.2f * s + i) + .05f * r.normal());
                p.z = ground(p.x, p.y) + d.rad * .6f + (i == 1 ? .16f * gauss((s - .3f) / .3f) : 0) + .28f * d.rad * std::abs(r.normal()) + .22f * s * s * float(i == 0);
                stem.push_back(p);
            }
            limb(m, stem, d.rad, d.rad * .3f, seed.child("drift stem", i), 26);
            for (int k = 0; k < 9; ++k) {
                float s = r.range(1.4f, 6.8f), a = r.range(.2f, 2.95f), reach = d.len * r.range(.12f, .34f), thick = d.rad * r.range(.24f, .5f);
                Vec3 p = lerp(stem[int(s)], stem[int(s) + 1], s - int(s));
                Vec3 heading = normalize(cross(up, dir) * std::cos(a) + up * (.6f * std::sin(a)) + dir * r.range(.4f, 1.3f));
                std::vector<Vec3> path{p};
                for (int q = 0; q < 4; ++q) {
                    heading = normalize(heading + r.unit_sphere() * .36f);
                    p += heading * (reach / 4);
                    p.z = std::max(p.z, ground(p.x, p.y) + thick * .4f);
                    path.push_back(p);
                }
                limb(m, path, thick, thick * .25f, seed.child("drift twig", i * 16 + k), 10);
            }
        }
        geom_ops::compute_normals(m);
        geom_ops::ensure_attrs(m);
        for (auto& a : m.attrs) a.height_above_ground = 1;
        out.meshes.push_back(std::move(m));
        // Fine flood litter combed onto the upstream side of the bars.
        CurveSet c;
        c.name = "Flood litter";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rootlet;
        c.part = deadwood;
        for (int i = 0; i < 1100; ++i) {
            Rng r(seed.child("litter", i));
            float x = i < 520 ? -.1f * half_length + .9f * r.normal() : half_length * r.range(-1, 1);
            float y = centre(x) + (i < 520 ? .16f * half_width + .5f * r.normal() : half_width * r.range(-.5f, .55f));
            float a = .5f * r.normal(), len = r.range(.06f, .42f), rad = r.range(.0016f, .006f);
            std::vector<Vec3> path;
            for (int k = 0; k < 4; ++k) {
                Vec3 p = Vec3{x, y, 0} + radial(a + .2f * k * r.range(-1, 1)) * (len * k / 3.f);
                path.push_back({p.x, p.y, ground(p.x, p.y) + .02f + (i < 520 ? .1f : .015f) * r.uniform()});
            }
            c.add_strand(path, {rad, rad, rad * .8f, rad * .5f}, r.range(-.8f, .8f));
        }
        out.curves.push_back(std::move(c));
    }

    void rootlets() {
        CurveSet c;
        c.name = "Rim rootlets";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = rootlet;
        c.part = roots;
        const Mesh& m = out.meshes.front();
        size_t faces = m.triangle_count();
        for (int i = 0; i < 60000 && c.indices.size() < 6000; ++i) {
            Rng r(seed.child("root", i));
            const uint32_t* t = &m.indices[3 * size_t(r.uniform() * faces)];
            Vec3 a = m.positions[t[0]], b = m.positions[t[1]], d = m.positions[t[2]], p = (a + b + d) / 3, n = normalize(cross(b - a, d - a));
            if (n.z > .45f || p.z < -.42f || std::abs(p.x) > half_length + 1) continue;
            float len = r.range(.08f, .55f), rad = r.range(.0009f, .0042f);
            Vec3 q = p - n * .03f, dir = normalize(n + r.unit_sphere() * .4f);
            std::vector<Vec3> path{q};
            for (int k = 0; k < 5; ++k) {
                dir = normalize(dir - up * .55f + r.unit_sphere() * .4f);
                q += dir * (len / 5);
                path.push_back(q);
            }
            c.add_strand(path, {rad, rad, rad * .85f, rad * .7f, rad * .5f, rad * .3f}, r.range(-.8f, .8f));
        }
        if (!c.empty()) out.curves.push_back(std::move(c));
    }

    void vegetation() {
        constexpr int variants = 4;
        uint32_t tufts = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("tuft", v));
            CurveSet cured, green;
            cured.name = "Cured blades";
            green.name = "Live blades";
            cured.material = straw;
            green.material = live;
            cured.part = green.part = grass;
            for (int i = 0; i < 230; ++i) {
                Vec2 d = r.disk();
                float h = r.range(.16f, .46f) * (1 - .3f * length(d)), w = r.range(.0011f, .0024f), tint = r.range(-.8f, .8f);
                float splay = r.range(.4f, 1.05f);
                Vec3 stray{r.normal(), r.normal(), 0}, lean = (Vec3{d.x, d.y, 0} * splay + stray * .08f) * h;
                Vec3 root{d.x * .085f, d.y * .085f, -.05f};
                float droop = r.range(.5f, .97f);
                (r.chance(.1f + .6f * lush) ? green : cured)
                    .add_strand({root, root + lean * .25f + up * (.5f * h), root + lean * .66f + up * (.82f * h), root + lean * 1.15f + up * (droop * h)}, {w, w, w * .6f, .0003f}, tint);
            }
            Prototype p;
            p.name = "Bunchgrass";
            for (auto* c : {&cured, &green})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            add_prototype(std::move(p));
        }
        uint32_t shrubs = out.instances.size();
        for (int v = 0; v < variants; ++v) {
            Rng r(seed.child("brush", v));
            CurveSet wood, leaves;
            wood.name = "Rabbitbrush stems";
            wood.type = CurveSet::CurveType::RoundBSpline;
            wood.material = bark;
            leaves.name = "Rabbitbrush leaves";
            leaves.material = leaf;
            wood.part = leaves.part = shrub;
            for (int i = 0; i < 95; ++i) {
                float a = r.uniform() * kTwoPi, tilt = r.range(.08f, 1.15f), len = r.range(.3f, .62f);
                Vec3 dir = normalize(radial(a) * std::sin(tilt) + up * std::cos(tilt)), p = radial(a) * .05f - up * .08f;
                std::vector<Vec3> path{p};
                std::vector<float> rad{.008f};
                for (int k = 1; k <= 6; ++k) {
                    dir = normalize(dir + r.unit_sphere() * .3f + up * .1f);
                    p += dir * (len / 6);
                    path.push_back(p);
                    rad.push_back(lerpf(.007f, .0014f, k / 6.f));
                    if (k < 3) continue;
                    for (int j = 0; j < 17; ++j) {
                        float node = r.uniform(), stalk = r.range(0, .035f);
                        Vec3 twig = normalize(r.unit_sphere() + dir * 1.1f), q = lerp(path[k - 1], p, node) + twig * stalk;
                        float size = r.range(.018f, .046f), wide = r.range(.0012f, .0028f);
                        leaves.add_strand({q, q + twig * (.5f * size), q + twig * size}, {wide * .5f, wide, wide * .2f}, r.range(-.8f, .8f));
                    }
                }
                wood.add_strand(path, rad, r.range(-.6f, .6f));
            }
            Prototype p;
            p.name = "Rabbitbrush";
            p.curves = {std::move(wood), std::move(leaves)};
            add_prototype(std::move(p));
        }
        for (int i = 0; i < 8200; ++i) {
            Rng r(seed.child("plant", i));
            bool woody = i % 6 == 0, near = i % 4 == 0;
            float x = (near ? half_length : half_length + 24) * r.range(-1, 1), y = (near ? half_width + 1 : half_width + 18) * r.range(-1, 1);
            Column c = column(x, y);
            // Roots need stable ground: the rim, the terrace and the valley side.
            float z = ground(x, y);
            if ((c.wall > -.5f && z < -.88f * depth) || std::abs(c.wall + .15f) < .42f) continue;
            float lip = .3f * gauss((c.wall + .9f) / .7f), cover = noise({x, y, 53}, .28f, 3) + lip + r.range(-.2f, .2f);
            if (cover < (woody ? .2f : .1f)) continue;
            float yaw = r.uniform() * kTwoPi, size = woody ? r.range(.65f, 1.45f) : r.range(.6f, 1.35f), tone = r.range(.75f, 1.2f);
            InstanceState s;
            s.tint_scale = Vec3(tone);
            out.instances[(woody ? shrubs : tufts) + r.range_int(0, variants - 1)].add(Mat4::translation({x, y, z - .015f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        }
    }

    void build() {
        landform();
        AttrBakeOptions bake;
        bake.ao_radius = 1.3f;
        geom_ops::populate_surface_attrs(out, bake);
        paint();
        cobble_bars();
        mud_curls();
        flood_debris();
        rootlets();
        vegetation();
        for (auto& m : out.meshes) {
            m.positions.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
        }
        out.bounds.min = {-half_length, -half_width, -depth - .1f};
        out.bounds.max = {half_length, half_width, .55f};
        out.estimated_mass_kg = 1650. * 4 * half_length * half_width * .7 * depth;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "alluvial_dry_wash_gully";
    out.category = "geology.arid";
    Arroyo wash(out, seed, params, env);
    wash.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("alluvial_dry_wash_gully", "geology.arid",
                    "Incised arroyo with undercut stratified cutbank, braided cobble bed, flood debris and rim scrub",
                    generate_asset)
