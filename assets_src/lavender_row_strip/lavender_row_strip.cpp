#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
constexpr float divergence = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z follows `axis`, spun by `roll`.
Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool round) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    if (round) c.type = CurveSet::CurveType::RoundBSpline;
    return c;
}

// A uniform cubic B-spline only reaches its ends when they are repeated.
void thread(CurveSet& c, std::vector<Vec3> pts, std::vector<float> width, float tint = 0) {
    pts.insert(pts.begin(), pts.front());
    pts.push_back(pts.back());
    width.insert(width.begin(), width.front());
    width.push_back(width.back());
    c.add_strand(pts, width, tint);
}

float outside(Vec2 half, float x, float y) {
    return length(Vec2{std::max(std::abs(x) - half.x, 0.f), std::max(std::abs(y) - half.y, 0.f)});
}

// Broken aggregates of mixed size. Slicing the noise volume along an oblique
// plane and warping it hides the lattice behind the cells.
float aggregates(Vec3 p, float frequency) {
    p = {.80f * p.x - .58f * p.y, .55f * p.x + .79f * p.y, p.z + .43f * p.x + .31f * p.y};
    Vec3 q = p * (.55f * frequency);
    Vec3 warp{gradient_noise(q), gradient_noise(q + Vec3(7.3f)), 0};
    float size = .35f + 1.3f * value_noise(p * (.43f * frequency) + Vec3(3.1f));
    return size * std::max(0.f, .62f - worley_noise(p * frequency + warp * 1.5f).x);
}

// Tilled ground laid over the graded pad. The rim dives below grade along a
// ragged line, so no straight seam shows against the surrounding field.
template <class Relief, class Tone>
Mesh tilth(Vec2 half, float margin, float step, Vec3 offset, MaterialId mat, PartId part, Vec4 verge,
           Relief relief, Tone tone) {
    Mesh m;
    m.name = "Tilled soil";
    m.default_material = mat;
    m.default_part = part;
    int nx = int(std::ceil(2 * (half.x + margin) / step));
    int ny = int(std::ceil(2 * (half.y + margin) / step));
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float x = (float(i) / nx * 2 - 1) * (half.x + margin);
            float y = (float(j) / ny * 2 - 1) * (half.y + margin);
            float d = outside(half, x, y) / margin * (1 + 1.3f * fbm(offset + Vec3{x, y, 0} * 1.9f, 3));
            float z = relief(x, y);
            Vec4 c = tone(x, y);
            float k = smoothstep(0, .62f, d);
            z = z * (1 - smoothstep(0, .66f, d)) - .12f * smoothstep(.55f, 1, d);
            m.positions.push_back({x, y, z});
            m.vertex_albedo.push_back(c * (1 - k) + verge * k);
        }
    m.attrs.resize(m.positions.size());
    auto at = [&](int i, int j) {
        return m.positions[std::clamp(j, 0, ny) * (nx + 1) + std::clamp(i, 0, nx)].z;
    };
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            uint32_t k = j * (nx + 1) + i;
            float hollow = .25f * (at(i - 2, j) + at(i + 2, j) + at(i, j - 2) + at(i, j + 2)) - at(i, j);
            auto& a = m.attrs[k];
            a.curvature = clampf(-32 * hollow, -1, 1);
            a.ao = clampf(1 - 38 * hollow, .3f, 1);
            a.height_above_ground = .2f;
            a.color_jitter = clampf(1.2f * gradient_noise(offset + m.positions[k] * 7), -1, 1);
            if (i < nx && j < ny)
                m.indices.insert(m.indices.end(), {k, k + 1, k + nx + 2, k, k + nx + 2, k + nx + 1});
        }
    geom_ops::compute_normals(m);
    return m;
}

constexpr int spike_forms = 14;
constexpr int sprig_forms = 9;
constexpr int stone_forms = 6;

struct Lavender {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId wood = out.register_part("Woody crowns", "crop.lavender.stem");
    PartId leaves = out.register_part("Silver foliage", "crop.lavender.foliage");
    PartId stems = out.register_part("Flower stems", "crop.lavender.peduncle");
    PartId bloom = out.register_part("Flower spikes", "crop.lavender.flower");
    PartId soil = out.register_part("Calcareous soil", "ground.soil");
    PartId stone = out.register_part("Limestone fragments", "ground.rock");
    PartId weeds = out.register_part("Dry weeds and litter", "ground.grass");
    MaterialId bark, leaf, stalk, calyx, corolla, earth, lime;
    std::array<uint32_t, spike_forms> spikes;
    std::array<uint32_t, sprig_forms> sprigs;
    std::array<uint32_t, stone_forms> stones;
    Vec3 offset;
    Vec4 soil_colour{.235f, .188f, .126f, .315f}, verge;
    Vec2 half;
    float row_gap, plant_gap, spread, height;
    int rows;
    float flower, spent, flush;

    Lavender(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed), offset(Rng(seed.child("ground")).unit_sphere() * 23) {
        half = {.5f * clampf(params.get_float("length", 8), 2, 30), .5f * clampf(params.get_float("width", 3), 1.2f, 12)};
        row_gap = clampf(params.get_float("row_spacing", 1.5f), .9f, 2.4f);
        plant_gap = clampf(params.get_float("plant_spacing", .76f), .35f, 1.2f);
        spread = clampf(params.get_float("bush_radius", .33f), .15f, .55f) * (.55f + .69f * env.age);
        height = clampf(params.get_float("height", .74f), .35f, 1.1f);
        rows = std::max(1, int(2 * half.y / row_gap + .2f));
        flower = smoothstep(.36f, .48f, env.season) * (1 - smoothstep(.80f, .90f, env.season));
        spent = smoothstep(.62f, .74f, env.season);
        flush = smoothstep(.2f, .36f, env.season) * (1 - smoothstep(.76f, .95f, env.season));
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto thin = [&](const char* name, Vec3 rgb, float nir, Vec3 through, float glow) {
            auto m = lib.get(mat_id(B::LiveGrass));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.transmittance = Spectrum12::from_rgb_and_nir(through, glow);
            m.weathering_tint = rgb * Vec3{.72f, .72f, .68f};
            m.roughness = .82f;
            m.coat_weight = .02f;
            m.coat_roughness = .6f;
            m.ior = 1.36f;
            return m;
        };
        // Stellate hairs raise the whole visible spectrum and mute the green
        // peak, yet the red edge survives beneath them.
        Vec3 silver = lerp({.128f, .128f, .096f}, {.094f, .118f, .066f}, flush);
        auto m = thin("Tomentose lavender leaf", silver, lerpf(.37f, .47f, flush), {.030f, .046f, .016f}, .25f);
        m.combustibility = .6f;
        leaf = lib.register_material(m);
        stalk = lib.register_material(thin("Lavender peduncle", lerp({.105f, .135f, .056f}, {.26f, .20f, .105f}, spent), .46f,
                                           {.03f, .045f, .012f}, .25f));
        // Delphinidin absorbs from 500 to 620 nm, leaving blue and deep red.
        Spectrum12 violet{{.205f, .232f, .172f, .078f, .056f, .083f, .150f, .232f, .355f, .455f, .478f, .462f}};
        Spectrum12 cup{{.112f, .118f, .094f, .056f, .045f, .058f, .092f, .130f, .275f, .405f, .432f, .418f}};
        auto faded = Spectrum12::from_rgb_and_nir({.185f, .152f, .142f}, .43f);
        m = thin("Lavender corolla", {.2f, .1f, .3f}, .47f, {.085f, .032f, .15f}, .34f);
        for (int k = 0; k < Spectrum12::kBands; ++k) m.reflectance.v[k] = lerpf(violet.v[k], faded.v[k], spent * .85f);
        m.weathering_tint = lerp({.12f, .07f, .21f}, {.15f, .125f, .11f}, spent);
        corolla = lib.register_material(m);
        m = thin("Lavender calyx", {.1f, .07f, .16f}, .43f, {.028f, .013f, .05f}, .24f);
        for (int k = 0; k < Spectrum12::kBands; ++k) m.reflectance.v[k] = lerpf(cup.v[k], faded.v[k] * .82f, spent * .85f);
        m.weathering_tint = lerp({.075f, .048f, .125f}, {.125f, .105f, .095f}, spent);
        calyx = lib.register_material(m);

        m = lib.get(mat_id(B::PonderosaBarkOuter));
        m.name = "Lavender wood";
        m.reflectance = Spectrum12::from_rgb_and_nir({.125f, .098f, .073f}, .25f);
        m.bump_scale = 120;
        m.bump_strength = .4f;
        bark = lib.register_material(m);
        m = lib.get(mat_id(B::GravelRoad));
        m.name = "Pale calcareous soil";
        m.reflectance = Spectrum12::from_rgb_and_nir(soil_colour.xyz(), soil_colour.w);
        m.weathering_tint = {.20f, .165f, .115f};
        m.bump_scale = 66;
        m.bump_strength = .42f;
        earth = lib.register_material(m);
        m = lib.get(mat_id(B::SierraGranite));
        m.name = "Plateau limestone";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.reflectance = Spectrum12::from_rgb_and_nir({.385f, .345f, .272f}, .43f);
        m.weathering_tint = {.23f, .205f, .16f};
        m.bump_scale = 58;
        m.bump_strength = .3f;
        m.roughness = .88f;
        lime = lib.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return uint32_t(out.instances.size() - 1);
    }

    // Unit frame: the foot of the stem sits at the origin inside the foliage.
    void spike(int form) {
        Seed key = seed.child("spike", form);
        Rng r(key);
        Prototype p;
        p.name = "Lavender flower stem";
        auto rod = strands("Square peduncle", stalk, stems, true);
        auto cups = strands("Calyx whorls", calyx, bloom, true);
        auto lips = strands("Open corollas", corolla, bloom, false);
        float len = r.range(.25f, .37f);
        float bow = r.range(-.035f, .045f), bow2 = r.range(-.02f, .02f);
        auto at = [&](float z) {
            float t = z / len;
            return Vec3{bow * t * t, bow2 * std::sin(3 * t), z};
        };
        float head = r.range(.042f, .072f);
        thread(rod, {at(0), at(.35f * len), at(.7f * len), at(len), at(len + head * .9f)},
               {.00115f, .00105f, .00095f, .0009f, .0005f}, r.range(-.5f, .5f));
        // A pair of narrow leaves marks the lowest node.
        for (float s : {-1.f, 1.f}) {
            Vec3 a = at(.16f * len);
            rod.add_strand({a, a + Vec3{s * .012f, .003f, .012f}, a + Vec3{s * .026f, .004f, .017f}}, {.0008f, .0011f, .0002f}, .3f);
        }
        int whorls = std::max(5, int(head / .0072f));
        bool apart = r.chance(.45f);
        for (int w = -int(apart); w < whorls; ++w) {
            float t = w < 0 ? 0 : float(w) / (whorls - 1);
            float z = w < 0 ? len - r.range(.018f, .034f) : len + head * t;
            float plump = w < 0 ? .72f : .62f + .55f * std::sin(kPi * (.16f + .72f * t));
            int florets = w < 0 ? 5 : t > .92f ? 4 : 8;
            for (int k = 0; k < florets; ++k) {
                Rng q(key.child("floret", (w + 1) * 16 + k));
                float a = kTwoPi * (k + .5f * (w & 1)) / florets + q.range(-.22f, .22f);
                Vec3 c = at(z) + up * q.range(-.0016f, .0016f);
                Vec3 dir = normalize(radial(a) + up * lerpf(.55f, 1.7f, t) + q.unit_sphere() * .18f);
                float l = .0078f * plump * q.range(.88f, 1.12f);
                Vec3 tip = c + dir * l;
                float tone = q.range(-.8f, .55f);
                cups.add_strand({c, c + dir * (.45f * l), c + dir * (.8f * l), tip},
                                {.0009f, .00185f * plump, .0017f * plump, .0011f}, tone);
                // Corollas open a few at a time from midsummer onward.
                if (!q.chance(.58f * (1 - .8f * spent))) continue;
                for (int petal = 0; petal < 3; ++petal) {
                    float b = petal * 2.1f + q.uniform();
                    Vec3 open = Basis::from_normal(dir).to_world(radial(b));
                    Vec3 lip = tip + dir * .0016f + open * q.range(.0024f, .0042f);
                    lips.add_strand({tip - dir * .001f, lerp(tip, lip, .6f) + dir * .0012f, lip},
                                    {.0007f, .00165f, .0007f}, q.range(-.4f, .9f));
                }
            }
        }
        p.curves.push_back(std::move(rod));
        p.curves.push_back(std::move(cups));
        if (!lips.empty()) p.curves.push_back(std::move(lips));
        spikes[form] = prototype(std::move(p));
    }

    void sprig(int form) {
        Seed key = seed.child("sprig", form);
        Rng r(key);
        Prototype p;
        p.name = "Lavender leafy shoot";
        auto twig = strands("Leafy shoot", leaf, leaves, true);
        auto needle = strands("Linear leaves", leaf, leaves, false);
        float len = r.range(.085f, .135f);
        Vec3 bend{r.range(-.02f, .02f), r.range(-.02f, .02f), 0};
        auto at = [&](float t) { return up * (len * t) + bend * (t * t); };
        thread(twig, {at(0), at(.5f), at(1)}, {.0013f, .0011f, .0006f}, -.3f);
        int pairs = 11;
        for (int i = 0; i < pairs; ++i)
            for (int k = 0; k < 2; ++k) {
                Rng q(key.child("leaf", i * 2 + k));
                float t = .12f + .88f * i / (pairs - 1);
                float a = i * kHalfPi + k * kPi + q.range(-.35f, .35f);
                float l = q.range(.026f, .046f) * (1.1f - .42f * t * t);
                float open = lerpf(1.15f, .32f, t) * q.range(.8f, 1.2f);
                Vec3 dir = radial(a) * std::sin(open) + up * std::cos(open);
                Vec3 c = at(t);
                Vec3 tip = c + dir * l + up * (.10f * l);
                float w = q.range(.00125f, .0019f);
                needle.add_strand({c, lerp(c, tip, .45f) + radial(a) * (.06f * l), tip}, {.0007f, w, .0003f}, q.range(-.7f, .8f));
            }
        p.curves.push_back(std::move(twig));
        p.curves.push_back(std::move(needle));
        sprigs[form] = prototype(std::move(p));
    }

    float row_y(int row) const { return (row - .5f * (rows - 1)) * row_gap; }

    float relief(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float bed = 0;
        for (int i = 0; i < rows; ++i) {
            float d = (y - row_y(i)) / .34f;
            bed += std::exp(-d * d);
        }
        return .020f + .058f * bed + .016f * fbm(p * 1.3f, 3) + .040f * aggregates(p, 9)
             + .020f * aggregates(p, 23) + .008f * gradient_noise(Vec3{p.x + .7f * p.y, p.y - .7f * p.x, p.z + .4f * p.y} * 21);
    }

    Vec4 soil_tone(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        return soil_colour * (1 + .42f * fbm(p * 1.6f, 4) + .20f * gradient_noise(p * 8));
    }

    void ground() {
        Vec2 extent = half;
        constexpr float margin = 1.0f;
        CutoutVolume pad;
        pad.half_extents = {extent.x + .4f * margin, extent.y + .4f * margin, 1};
        pad.blend_width = 1.6f;
        out.cutouts.push_back(pad);
        const auto& field = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        verge = Vec4(field.to_linear_srgb(), field.nir_850nm());
        out.meshes.push_back(tilth(extent, margin, .024f, offset, earth, soil, verge,
                                   [&](float x, float y) { return relief(x, y); },
                                   [&](float x, float y) { return soil_tone(x, y); }));
        for (int i = 0; i < stone_forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 13;
            o.fracture_strength = .42f;
            o.ridge_strength = .15f;
            o.micro_roughness = .07f;
            o.material = i < 4 ? lime : earth;
            o.part = i < 4 ? stone : soil;
            Rng r(seed.child("stone-form", i));
            float flat = r.range(.42f, .72f), wide = r.range(.62f, .92f);
            Prototype p;
            p.name = i < 4 ? "Limestone fragment" : "Marl clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), {1, wide, flat}, o));
            stones[i] = prototype(std::move(p));
        }
        int count = int(4 * extent.x * extent.y * 1050);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("pebble", i));
            float x = r.range(-extent.x - .8f, extent.x + .8f);
            float y = r.range(-extent.y - .8f, extent.y + .8f);
            float d = outside(extent, x, y);
            if (r.chance(d * 1.15f)) continue;
            bool clod = r.chance(.35f);
            float patch = gradient_noise(offset + Vec3{x, y, 0} * 1.4f);
            if (!clod && r.chance(.32f - .8f * patch)) continue;
            // Tillage rolls the larger stones into the wheel middles.
            float size = .0045f + (clod ? .018f : .052f) * std::pow(r.uniform(), clod ? 5.f : 4.8f);
            int form = clod ? r.range_int(4, stone_forms - 1) : r.range_int(0, 3);
            float roll = r.uniform() * kTwoPi;
            float tone = r.range(.62f, 1.18f);
            InstanceState state;
            state.tint_scale = Vec3{tone, tone * r.range(.94f, 1.01f), tone * r.range(.82f, 1.02f)};
            Vec3 pos{x, y, relief(x, y) * std::max(0.f, 1 - 1.5f * d) + size * .16f};
            Vec3 tilt = normalize(up + r.unit_sphere() * .3f);
            out.instances[stones[form]].add(orient(pos, tilt, roll, size), state);
        }
        litter(extent);
    }

    void litter(Vec2 extent) {
        auto dry = strands("Dry annual weeds", mat_id(B::DryGrass), weeds, false);
        auto live = strands("Green weeds", mat_id(B::LiveGrass), weeds, false);
        int tufts = int(4 * extent.x * extent.y * 5);
        for (int i = 0; i < tufts; ++i) {
            Seed key = seed.child("weed", i);
            Rng r(key);
            float x = r.range(-extent.x - .5f, extent.x + .5f);
            float y = r.range(-extent.y - .5f, extent.y + .5f);
            if (gradient_noise(offset + Vec3{x, y, 0} * 1.7f) < .02f) continue;
            float d = outside(extent, x, y);
            float z = relief(x, y) * std::max(0.f, 1 - 1.5f * d);
            float len = r.range(.025f, .10f);
            bool green = r.chance(.25f + .5f * env.moisture);
            int blades = r.range_int(6, 16);
            for (int j = 0; j < blades; ++j) {
                Rng b(key.child("blade", j));
                Vec3 dir = radial(b.uniform() * kTwoPi);
                float h = len * b.range(.5f, 1.2f);
                Vec3 root = Vec3{x, y, z - .008f} + dir * (.016f * b.uniform());
                Vec3 tip = root + dir * (h * b.range(.2f, .9f)) + up * h;
                float w = b.range(.0006f, .0014f);
                (green ? live : dry).add_strand({root, lerp(root, tip, .55f) + up * (.13f * h), tip}, {w, w * .8f, .0001f}, b.range(-.9f, .9f));
            }
        }
        // Shed leaves and cut stems gather beneath the skirts of the bushes.
        for (int i = 0; i < int(extent.x * rows * 330); ++i) {
            Rng r(seed.child("shed", i));
            int row = r.range_int(0, rows - 1);
            float x = r.range(-extent.x, extent.x);
            float y = row_y(row) + .26f * r.normal();
            if (std::abs(y) > extent.y) continue;
            float bearing = r.uniform() * kTwoPi, reach = r.range(.008f, .035f);
            Vec3 dir = radial(bearing) * reach;
            Vec3 c{x, y, relief(x, y) + .005f};
            float w = r.range(.0005f, .0011f);
            dry.add_strand({c - dir, c + up * .002f, c + dir}, {w, w, w * .6f}, r.range(-1, .3f));
        }
        out.curves.push_back(std::move(dry));
        if (!live.empty()) out.curves.push_back(std::move(live));
    }

    void bush(int id, Vec3 foot, TubeGraph& g) {
        Seed key = seed.child("bush", id);
        Rng r(key);
        float vigor = r.range(.82f, 1.15f);
        float wide = spread * vigor;
        float dome = wide * r.range(.80f, .95f);
        float hue = r.range(-1, 1);
        Vec3 heart = foot + up * .035f;
        Vec3 lump = r.unit_sphere() * 17;
        auto mound = [&](Vec3 d) {
            // Clipping leaves a cushion. Uneven regrowth breaks its outline.
            float swell = 1 + .26f * gradient_noise(lump + d * 2.1f) + .09f * gradient_noise(lump + d * 6);
            return Vec3{d.x * wide, d.y * wide, d.z * dome} * swell;
        };
        for (int i = 0; i < 9; ++i) {
            Rng q(key.child("trunk", i));
            float a = i * divergence + q.range(-.3f, .3f);
            float open = .35f + .95f * std::sqrt((i + .5f) / 9);
            Vec3 dir = radial(a) * std::sin(open) + up * std::cos(open);
            float w = q.range(.0065f, .0125f) * (.5f + .8f * env.age);
            int node = g.add_node({foot - up * .09f + radial(a) * .012f, w * 1.25f, -1, bark, wood, 0, 1});
            for (int k = 1; k <= 5; ++k) {
                float t = k / 5.f;
                Vec3 p = heart + mound(dir) * (.72f * t) + q.unit_sphere() * (.018f * t) - up * (.03f * (1 - t));
                node = g.add_node({p, w * (1 - .68f * t), node, bark, wood, 0, 1 - t});
            }
        }
        float full = .55f + .45f * flush;
        int shoots = int(620 * vigor * vigor * full * (1 - .4f * env.wind_damage));
        for (int i = 0; i < shoots; ++i) {
            Rng q(key.child("shoot", i));
            float z = 1 - 1.06f * (i + q.uniform()) / shoots;
            float a = i * divergence + q.range(-.2f, .2f);
            Vec3 d = radial(a) * std::sqrt(std::max(0.f, 1 - z * z)) + up * z;
            float depth = q.range(.60f, .90f);
            Vec3 pos = heart + mound(d) * depth;
            if (pos.z < foot.z + .012f) pos.z = foot.z + .012f;
            float lift = q.range(.15f, .85f);
            Vec3 axis = normalize(d + up * lift + q.unit_sphere() * .33f - up * (.5f * env.snow_load));
            int form = q.range_int(0, sprig_forms - 1);
            float roll = q.uniform() * kTwoPi, size = q.range(.8f, 1.18f);
            InstanceState state;
            state.instance_id = uint32_t(q.next_u64());
            float tone = q.range(.82f, 1.16f) * (.72f + .42f * depth);
            state.tint_scale = Vec3{tone * (1 + .06f * hue), tone, tone * (1 - .05f * hue)};
            state.scorch = saturate(env.burn_severity * q.range(.7f, 1.4f));
            out.instances[sprigs[form]].add(orient(pos, axis, roll, size), state);
        }
        // Stems leave the cushion almost normal to it, then turn to the light.
        int count = int(560 * vigor * vigor * flower * (1 - .45f * env.wind_damage));
        for (int i = 0; i < count; ++i) {
            Rng q(key.child("stem", i));
            float z = 1 - .93f * (i + q.uniform()) / count;
            float a = i * divergence + q.range(-.25f, .25f);
            Vec3 d = radial(a) * std::sqrt(1 - z * z) + up * z;
            Vec3 pos = heart + mound(d) * q.range(.66f, .86f);
            float lift = q.range(.42f, .92f);
            Vec3 axis = normalize(d * Vec3{.92f, .92f, .6f} + up * lift + q.unit_sphere() * .13f
                                  + Vec3{.8f, .4f, 0} * (.06f + .45f * env.wind_damage));
            float scale = (height - dome) / .42f * q.range(.78f, 1.15f) * (.92f + .16f * vigor) * (.82f + .18f * z);
            scale = std::min(scale, 1.45f);
            int form = q.range_int(0, spike_forms - 1);
            float roll = q.uniform() * kTwoPi;
            InstanceState state;
            state.instance_id = uint32_t(q.next_u64());
            float tone = q.range(.78f, 1.22f);
            state.tint_scale = Vec3{tone * (1 + .09f * hue + q.range(-.06f, .06f)), tone, tone * (1 - .03f * hue)};
            state.scorch = saturate(env.burn_severity * q.range(.8f, 1.6f));
            out.instances[spikes[form]].add(orient(pos, axis, roll, scale), state);
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.slope_deg = 1.5f;
        h.relief_amplitude = .1f;
        h.patch_radius = 22;
        h.ground_material = mat_id(B::GravelRoad);
        h.accent_material = h.ground_material;
        h.accent_radius = 5;
        h.grass_density = .45f;
        h.preferred_target_z = .4f;
        h.preferred_camera_dist = 11;
        for (int i = 0; i < spike_forms; ++i) spike(i);
        for (int i = 0; i < sprig_forms; ++i) sprig(i);
        ground();
        TubeGraph g;
        g.name = "Lavandula x intermedia";
        int per_row = std::max(1, int(2 * (half.x - .12f) / plant_gap));
        int plants = 0;
        for (int row = 0; row < rows; ++row)
            for (int i = 0; i < per_row; ++i) {
                Rng r(seed.child("site", row * 1009 + i));
                float x = (i - .5f * (per_row - 1)) * plant_gap + r.range(-.045f, .045f);
                float y = row_y(row) + r.range(-.04f, .04f);
                bush(row * 1009 + i, {x, y, relief(x, y)}, g);
                ++plants;
            }
        TubeMeshOptions o;
        o.radial_segments_base = 9;
        o.radial_segments_min = 5;
        o.subdivisions_per_segment = 1;
        o.bark_ridge_depth = .14f;
        o.bark_ridge_freq = 6;
        o.bark_vertical_scale = .1f;
        Mesh m = geom_ops::mesh_tube_graph(g, o, seed.child("rind"));
        m.name = "Woody crowns";
        m.tangents = {};
        out.meshes.push_back(std::move(m));
        out.skeletons.push_back(std::move(g));
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = plants * 1.9 * (.35 + env.age);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "lavender_row_strip";
    out.category = "vegetation.crop";
    Lavender(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("lavender_row_strip", "vegetation.crop",
                    "Two flowering lavandin rows on stony calcareous soil", generate)
