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


Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z follows `axis`, spun by `roll`.
Mat4 orient(Vec3 base, Vec3 axis, float roll, float scale) {
    Basis f = Basis::from_normal(axis);
    Vec3 x = f.to_world(radial(roll));
    return Mat4::from_basis(x * scale, cross(f.normal, x) * scale, f.normal * scale, base);
}

// Local +X follows `along` and +Z stays as close to `face` as that allows.
Mat4 lay(Vec3 base, Vec3 along, Vec3 face, float scale) {
    Vec3 x = normalize(along);
    Vec3 y = normalize(cross(face, x));
    return Mat4::from_basis(x * scale, y * scale, cross(x, y) * scale, base);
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

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d, MaterialId mat) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    m.face_materials.insert(m.face_materials.end(), {mat, mat});
}

uint32_t vertex(Mesh& m, Vec3 p, Vec2 uv, float tint, float ao = 1) {
    m.positions.push_back(p);
    m.uvs.push_back(uv);
    SurfaceAttrs a;
    a.color_jitter = clampf(tint, -1, 1);
    a.ao = ao;
    m.attrs.push_back(a);
    return uint32_t(m.positions.size() - 1);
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

constexpr int bends = 5;
constexpr int forms_per_bend = 7;
constexpr int clod_forms = 4;

struct Wheat {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId culms = out.register_part("Straw culms", "crop.wheat.culm");
    PartId heads = out.register_part("Bearded grain heads", "crop.wheat.head");
    PartId blades = out.register_part("Flag leaves", "crop.wheat.foliage");
    PartId soil = out.register_part("Drilled seedbed", "ground.soil");
    PartId chaff = out.register_part("Chaff and broken straw", "ground.litter");
    MaterialId straw, glume, awn, flag, loam, duff;
    std::array<uint32_t, clod_forms> clods;
    Vec3 offset;
    Vec4 loam_tone{.098f, .068f, .043f, .160f}, verge;
    Vec2 half;
    float height, drill, density;
    float growth, gold;
    bool stubble;

    Wheat(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed), offset(Rng(seed.child("ground")).unit_sphere() * 23) {
        half = {.5f * clampf(params.get_float("width", 4), 1.5f, 12), .5f * clampf(params.get_float("length", 4), 1.5f, 12)};
        height = clampf(params.get_float("height", .86f), .4f, 1.4f);
        drill = clampf(params.get_float("row_spacing", .15f), .1f, .3f);
        density = clampf(params.get_float("heads_per_m2", 540), 80, 800);
        // Winter wheat jointing in spring, ripe by midsummer, then combined.
        growth = smoothstep(.12f, .40f, env.season);
        gold = smoothstep(.38f, .49f, env.season);
        stubble = env.season > .69f || env.season < .04f;
        if (stubble) gold = 1;
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        // Triticum aestivum from anthesis to hard dough: chlorophyll bleaches
        // to a smooth ramp while cellulose keeps the 850 nm plateau.
        Spectrum12 live{{.026f, .028f, .032f, .062f, .094f, .054f, .040f, .029f, .240f, .452f, .478f, .455f}};
        Spectrum12 pass{{.002f, .003f, .006f, .058f, .098f, .046f, .024f, .006f, .250f, .390f, .400f, .382f}};
        auto tissue = [&](const char* name, Vec3 ripe, float nir, float tone, float through) {
            auto m = lib.get(mat_id(B::DryGrass));
            m.name = name;
            auto dead = Spectrum12::from_rgb_and_nir(ripe, nir);
            auto glow = Spectrum12::from_rgb_and_nir(ripe * through, nir * .72f);
            for (int k = 0; k < Spectrum12::kBands; ++k) {
                m.reflectance.v[k] = lerpf(live.v[k] * (k < 8 ? tone : 1), dead.v[k], gold);
                m.transmittance.v[k] = lerpf(pass.v[k], glow.v[k], gold);
            }
            m.weathering_tint = lerp({.05f, .07f, .02f}, ripe * Vec3{.52f, .50f, .52f}, gold);
            m.roughness = .56f;
            m.coat_weight = .06f;
            m.coat_roughness = .4f;
            m.combustibility = lerpf(.35f, .98f, gold);
            return lib.register_material(m);
        };
        straw = tissue("Ripe wheat straw", {.41f, .272f, .088f}, .49f, 1.35f, .22f);
        glume = tissue("Wheat glumes", {.315f, .178f, .050f}, .46f, 1.15f, .20f);
        awn = tissue("Wheat awns", {.47f, .318f, .118f}, .50f, 1.6f, .55f);
        flag = tissue("Wheat flag leaf", {.33f, .222f, .083f}, .45f, 1, .45f);
        duff = tissue("Weathered chaff", {.27f, .19f, .092f}, .37f, 1, .2f);
        auto m = lib.get(mat_id(B::SierraSoil));
        m.name = "Wheat seedbed loam";
        m.reflectance = Spectrum12::from_rgb_and_nir(loam_tone.xyz(), loam_tone.w);
        m.bump_scale = 78;
        m.bump_strength = .45f;
        loam = lib.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return uint32_t(out.instances.size() - 1);
    }

    void withered_leaf(Mesh& m, Seed key, Vec3 base, float azimuth, float len, float width, float limp) {
        Rng r(key);
        float curl = r.range(1.5f, 4.2f) * (.25f + .75f * gold);
        if (r.chance(.5f)) curl = -curl;
        float rise = r.range(.75f, 1.25f), firm = r.range(-.7f, .2f), slack = r.range(-1.5f, -.9f);
        float fall = lerpf(firm, slack, limp);
        float tone = r.range(-.5f, .5f);
        constexpr int steps = 12;
        Vec3 p = base;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            float slope = lerpf(rise, fall, std::pow(t, .7f));
            Vec3 dir = radial(azimuth + .5f * t * t) * std::cos(slope) + up * std::sin(slope);
            if (i) p += dir * (len / steps);
            Vec3 side = normalize(cross(dir, radial(azimuth + 1.57f)));
            Vec3 flat = cross(dir, side);
            float roll = curl * t * t;
            Vec3 s = flat * std::cos(roll) + side * std::sin(roll);
            Vec3 n = cross(dir, s);
            float w = .5f * width * std::min(1.f, .5f + 3 * t) * std::sqrt(1 - t * t) + .0002f;
            for (int j = -1; j <= 1; ++j) {
                uint32_t k = vertex(m, p + s * (j * w) + n * (std::abs(j) * w * .55f), {.5f + .5f * j, t},
                                    tone + .25f * std::abs(j) + r.range(-.12f, .12f));
                if (i && j > -1) quad(m, k - 4, k - 1, k, k - 3, flag);
            }
        }
    }

    uint32_t culm(int bend, int form) {
        Seed key = seed.child("culm", bend * 64 + form);
        Rng r(key);
        Prototype p;
        p.name = "Bearded wheat tiller";
        auto stem = strands("Culm and nodes", straw, culms, true);
        auto grain = strands("Spikelets", glume, heads, true);
        auto beard = strands("Awns", awn, heads, false);
        Mesh m;
        m.name = "Leaf blades";
        m.double_sided = true;
        m.default_part = blades;
        m.default_material = flag;

        float size = .22f + .78f * growth;
        float tall = (height - .085f) * size * r.range(.92f, 1.05f);
        if (stubble) tall = r.range(.11f, .16f);
        float strength = (bend + r.range(.0f, .9f)) / bends;
        // Culms bow slightly. The peduncle carries most of the bend, and ripe
        // heads tip over as the grain fills.
        float arch = .10f + .28f * strength;
        float nod = (.10f + 1.45f * strength) * (.35f + .65f * gold) * growth;
        std::vector<Vec3> pts;
        std::vector<float> w;
        Vec3 pos{0, 0, -.03f};
        float sway = r.range(-.05f, .05f);
        constexpr int steps = 9;
        float tilt = 0;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            pts.push_back(pos);
            w.push_back(lerpf(.00195f, .00105f, t));
            tilt = arch * t + (stubble ? 0 : .42f * nod * smoothstep(.62f, 1, t));
            pos += Vec3{std::sin(tilt), sway * t, std::cos(tilt)} * ((tall + .03f) / steps);
        }
        thread(stem, pts, w, r.range(-.4f, .4f));
        for (int i : {2, 4, 6}) {
            if (stubble && i > 2) break;
            Vec3 a = pts[i], d = normalize(pts[i + 1] - pts[i]) * .0035f;
            stem.add_strand({a - d, a, a + d}, {w[i], w[i] * 1.75f, w[i]}, -1);
        }
        if (!stubble) {
            for (int i : {2, 4, 6}) {
                Rng q(key.child("blade", i));
                if (q.chance(.18f + .35f * gold * (i < 5))) continue;
                float len = q.range(.13f, .22f) * (.4f + .6f * growth);
                float azimuth = q.uniform() * kTwoPi, width = q.range(.008f, .012f);
                withered_leaf(m, key.child("leaf", i), lerp(pts[i], pts[i + 1], .75f), azimuth, len, width, gold);
            }
        }
        if (!stubble && growth > .6f) {
            float len = r.range(.078f, .102f);
            int count = int(len / .0048f);
            Vec3 at = pts.back();
            float angle = tilt;
            float plane = r.uniform() * kPi;
            Vec3 binormal{0, 1, 0};
            std::vector<Vec3> rachis{at};
            for (int i = 0; i < count; ++i) {
                Rng q(key.child("spikelet", i));
                float t = float(i) / count;
                angle += .58f * nod / count;
                Vec3 along{std::sin(angle), 0, std::cos(angle)};
                Vec3 normal = cross(binormal, along);
                Vec3 side = binormal * std::cos(plane) + normal * std::sin(plane);
                Vec3 across = cross(along, side);
                at += along * (len / count);
                rachis.push_back(at);
                float s = i % 2 ? 1.f : -1.f;
                float fat = std::sqrt(std::sin(kPi * (.14f + .80f * t))) * (.55f + .45f * smoothstep(.6f, 1, growth));
                for (int k = -1; k <= 1; ++k) {
                    Vec3 open = side * (s * (k ? .42f : .30f)) + across * (.44f * k);
                    Vec3 dir = normalize(along + open * q.range(.75f, 1.1f));
                    Vec3 foot = at + side * (s * .0011f);
                    float l = .0118f * (.72f + .28f * fat);
                    Vec3 tip = foot + dir * l;
                    float tone = q.range(-.75f, .65f) + .25f * k;
                    grain.add_strand({foot, foot + dir * (.42f * l), foot + dir * (.76f * l), tip},
                                     {.0009f, .0024f * fat, .0018f * fat, .0003f}, tone);
                    // Awns fan away from the rachis, longest at mid head.
                    if (k == 0 && q.chance(.45f)) continue;
                    float reach = q.range(.044f, .068f) * (.65f + .5f * std::sin(kPi * std::min(1.f, .2f + t)));
                    float fan = q.range(.42f, .85f);
                    Vec3 flare = normalize(along + open * fan + q.unit_sphere() * .05f);
                    Vec3 end = tip + flare * reach + open * (.10f * reach);
                    beard.add_strand({tip - dir * .002f, tip + flare * (.5f * reach), end},
                                     {.00031f, .00022f, .00008f}, q.range(-.6f, .8f));
                }
            }
            grain.add_strand(rachis, std::vector<float>(rachis.size(), .0011f), -.4f);
        }
        if (!m.positions.empty()) {
            geom_ops::compute_normals(m);
            p.meshes.push_back(std::move(m));
        }
        p.curves.push_back(std::move(stem));
        if (!grain.empty()) p.curves.push_back(std::move(grain));
        if (!beard.empty()) p.curves.push_back(std::move(beard));
        return prototype(std::move(p));
    }

    float relief(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        float furrow = .5f - .5f * std::cos(kTwoPi * (x / drill + .5f) + .7f * gradient_noise(p * 1.4f));
        // Rain slakes the tilth in patches, so clods survive unevenly.
        float patch = smoothstep(-.12f, .38f, gradient_noise(p * 2.3f + Vec3(5.7f)));
        return .012f + .013f * furrow + .010f * fbm(p * 1.5f, 3) + patch * .038f * aggregates(p, 9)
             + .021f * aggregates(p, 26)
             + .008f * gradient_noise(Vec3{p.x + .7f * p.y, p.y - .7f * p.x, p.z + .4f * p.y} * 23);
    }

    Vec4 soil_tone(float x, float y) const {
        Vec3 p = offset + Vec3{x, y, 0};
        return loam_tone * (1 + .5f * fbm(p * 1.8f, 4) + .24f * gradient_noise(p * 9));
    }

    void ground() {
        Vec2 extent{half.x + .05f, half.y + .05f};
        constexpr float margin = .8f;
        CutoutVolume pad;
        pad.half_extents = {extent.x + .4f * margin, extent.y + .4f * margin, 1};
        pad.blend_width = 1.6f;
        out.cutouts.push_back(pad);
        const auto& field = out.custom_materials.get(out.terrain_hint.ground_material).reflectance;
        verge = Vec4(field.to_linear_srgb(), field.nir_850nm());
        out.meshes.push_back(tilth(extent, margin, .023f, offset, loam, soil, verge,
                                   [&](float x, float y) { return relief(x, y); },
                                   [&](float x, float y) { return soil_tone(x, y); }));
        for (int i = 0; i < clod_forms; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 14;
            o.fracture_strength = .46f;
            o.ridge_strength = .22f;
            o.micro_roughness = .16f;
            o.material = loam;
            o.part = soil;
            Prototype p;
            p.name = "Seedbed clod";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clod", i), {1, .8f, .66f}, o));
            clods[i] = prototype(std::move(p));
        }
        int count = int(4 * extent.x * extent.y * 800);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("crumb", i));
            float x = r.range(-extent.x - .35f, extent.x + .35f);
            float y = r.range(-extent.y - .35f, extent.y + .35f);
            float d = outside(extent, x, y);
            if (r.chance(d * 2.4f)) continue;
            float size = .0035f + .021f * std::pow(r.uniform(), 6.f);
            int form = r.range_int(0, clod_forms - 1);
            float roll = r.uniform() * kTwoPi;
            InstanceState state;
            state.tint_scale = Vec3(soil_tone(x, y).x / loam_tone.x * r.range(.7f, 1.12f));
            Vec3 pos{x, y, relief(x, y) * std::max(0.f, 1 - 1.9f * d) + size * .1f};
            Vec3 tilt = normalize(up + r.unit_sphere() * .35f);
            out.instances[clods[form]].add(orient(pos, tilt, roll, size), state);
        }
        // Broken straw collects between the drill rows and drifts off the edge.
        auto scraps = strands("Broken straw", duff, chaff, true);
        int pieces = int(4 * extent.x * extent.y * lerpf(70, 230, stubble ? 1.f : .3f * gold));
        for (int i = 0; i < pieces; ++i) {
            Rng r(seed.child("scrap", i));
            float x = r.range(-extent.x - .4f, extent.x + .4f);
            float y = r.range(-extent.y - .4f, extent.y + .4f);
            float d = outside(extent, x, y);
            if (r.chance(d * 2)) continue;
            float bearing = r.uniform() * kTwoPi, reach = r.range(.015f, .085f);
            Vec3 dir = radial(bearing) * reach;
            float z = relief(x, y) * std::max(0.f, 1 - 1.9f * d) + r.range(.006f, .02f);
            float dip = r.range(-.12f, .12f);
            Vec3 a = Vec3{x, y, z} - dir - up * (dip * length(dir));
            Vec3 b = Vec3{x, y, z} + dir + up * (dip * length(dir));
            float wide = r.range(.0011f, .0021f);
            scraps.add_strand({a, lerp(a, b, .5f), b}, {wide, wide, wide}, r.range(-1, .8f));
        }
        out.curves.push_back(std::move(scraps));
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.slope_deg = 1;
        h.relief_amplitude = .1f;
        h.patch_radius = 20;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = h.ground_material;
        h.accent_radius = 4;
        h.grass_density = 2.2f;
        h.preferred_target_z = .45f;
        h.preferred_camera_dist = 7.5f;
        ground();
        std::array<std::array<uint32_t, forms_per_bend>, bends> forms;
        for (int i = 0; i < bends; ++i)
            for (int j = 0; j < forms_per_bend; ++j) forms[i][j] = culm(i, j);

        int rows = std::max(1, int(2 * half.x / drill + .5f));
        int per_row = int(density * drill * 2 * half.y);
        Vec3 wind = normalize(Vec3{.86f, -.42f, 0});
        float bearing = std::atan2(wind.y, wind.x);
        int stand = 0;
        for (int row = 0; row < rows; ++row)
            for (int i = 0; i < per_row; ++i) {
                Rng r(seed.child("tiller", uint64_t(row) * 100003 + i));
                float x = (row - .5f * (rows - 1)) * drill + .017f * r.normal();
                float y = lerpf(-half.y, half.y, (i + r.uniform()) / per_row);
                Vec3 at{x, y, 0};
                float vigor = fbm(offset + at * .75f, 3);
                // Tillers from the same crown leave small gaps along the drill.
                if (gradient_noise(offset + Vec3{x * 3, y * 13, 0}) < -.30f) continue;
                at.z = relief(x, y) - .006f;
                // Travelling gusts: crests bow over and troughs spring back.
                float crest = dot(at, wind) * kTwoPi / 1.75f + 2.6f * fbm(offset + at * .8f, 2);
                float gust = saturate(.5f + .40f * std::sin(crest) + .35f * vigor + .4f * env.wind_damage);
                int bend = std::clamp(int(gust * bends + r.range(-.85f, .85f)), 0, bends - 1);
                int form = r.range_int(0, forms_per_bend - 1);
                float lean = .03f + .17f * gust + .85f * env.wind_damage * gust + .22f * env.snow_load + .045f * r.normal();
                float a = bearing + .55f * r.normal();
                // The outer rows lose their neighbours' support and splay out.
                Vec3 along = radial(a) * std::cos(lean) - up * std::sin(lean);
                float size = (1 + .20f * vigor) * r.range(.88f, 1.07f);
                if (r.chance(.09f)) size *= .8f;
                InstanceState state;
                state.instance_id = uint32_t(stand + 1);
                float tone = r.range(.80f, 1.14f) * (1 + .22f * vigor);
                float unripe = smoothstep(.1f, .42f, vigor) * .12f * r.uniform();
                state.tint_scale = Vec3{tone * (1 - unripe), tone * (1 + .3f * unripe), tone * r.range(.8f, 1.08f)};
                state.scorch = saturate(env.burn_severity * r.range(.7f, 1.4f));
                out.instances[forms[bend][form]].add(lay(at, along, up, size), state);
                ++stand;
            }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = stand * (stubble ? .0006 : .0031 * (.25 + .75 * growth));
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "wheat_crop_patch";
    out.category = "vegetation.crop";
    Wheat(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("wheat_crop_patch", "vegetation.crop",
                    "Drilled stand of ripe bearded wheat (Triticum aestivum)", generate)
