#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden = 2.39996323f;
constexpr int tiller_variants = 10;
constexpr int panicle_variants = 6;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

CurveSet strands(const char* name, MaterialId mat, PartId part, Type type) {
    CurveSet c;
    c.name = name;
    c.type = type;
    c.material = mat;
    c.part = part;
    return c;
}

// Frame with +Z along the axis and +X turned as far downwind as possible, so
// that prototypes bent along +X all stream the same way.
Mat4 stream(Vec3 p, Vec3 axis, Vec3 lee, float scale) {
    Vec3 z = normalize(axis);
    Vec3 x = normalize(lee - z * dot(lee, z));
    return Mat4::from_basis(x * scale, cross(z, x) * scale, z * scale, p);
}

struct Dune {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId sand_part = out.register_part("Dune sand", "ground.sand");
    PartId blade_part = out.register_part("Sea oats blades", "vegetation.grass");
    PartId thatch_part = out.register_part("Basal thatch", "vegetation.litter");
    PartId culm_part = out.register_part("Flowering culms", "vegetation.stem");
    PartId seed_part = out.register_part("Seed panicles", "vegetation.seedhead");
    PartId root_part = out.register_part("Exposed rhizomes", "vegetation.root");
    PartId shell_part = out.register_part("Shell hash", "ground.litter");
    MaterialId sand, live, bleached, straw, oat, rhizome, shell;
    float half_length, half_width, crest, tall, wind, cured;
    Vec3 lee, across;

    struct Tussock {
        Vec3 p;
        float radius, vigor;
    };
    std::vector<Tussock> tussocks;

    Dune(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        half_length = .5f * clampf(params.get_float("length", 5), 2.5f, 12);
        half_width = .5f * clampf(params.get_float("width", 4), 2, 10);
        crest = clampf(params.get_float("dune_height", r.range(.94f, 1.12f)), .2f, 2.2f);
        tall = clampf(params.get_float("height", r.range(1.35f, 1.55f) * (.78f + .3f * env.age)), .6f, 2.4f);
        // The onshore breeze runs mostly along the hummock.
        wind = r.range(.22f, .5f);
        lee = radial(wind);
        across = cross(up, lee);
        cured = smoothstep(.66f, .95f, env.season) + (1 - smoothstep(.03f, .22f, env.season));
        materials();
        auto& h = out.terrain_hint;
        // Quartz sand matches the fine calibrated mineral surface.
        h.ground_material = h.accent_material = mat_id(B::LimeMortar);
        h.accent_radius = 1.5f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.scatter_grass = false;
        h.preferred_target_z = .5f * (crest + tall);
        h.preferred_camera_dist = 5;
        // The backshore under the hummock is graded sand without gravel.
        CutoutVolume pad;
        pad.half_extents = {half_length + 2.6f, half_width + 3.1f, 1};
        pad.blend_width = 3;
        pad.surface_material = mat_id(B::LimeMortar);
        out.cutouts.push_back(pad);
    }

    void materials() {
        auto& lib = out.custom_materials;
        auto m = lib.get(mat_id(B::LimeMortar));
        m.name = "Pale quartz dune sand";
        m.reflectance = Spectrum12::from_rgb_and_nir({.365f, .318f, .243f}, .43f);
        m.roughness = .93f;
        // Grain-scale relief breaks the damp film into sparkle on steep faces.
        m.bump_strength = 2.6f;
        m.bump_scale = 700;
        m.weathering_tint = {.28f, .24f, .18f};
        m.moisture_darkening = .5f;
        m.density_kg_m3 = 1600;
        sand = lib.register_material(m);

        auto blade = lib.get(mat_id(B::LiveGrass));
        auto grass = [&](const char* name, Vec3 color, float nir, Vec3 through, float nir_through, float rough) {
            auto g = blade;
            g.name = name;
            g.reflectance = Spectrum12::from_rgb_and_nir(color, nir);
            g.transmittance = Spectrum12::from_rgb_and_nir(through, nir_through);
            g.roughness = rough;
            g.coat_weight = .13f;
            g.coat_roughness = .4f;
            g.weathering_tint = color * .6f;
            return g;
        };
        float dry = saturate(.85f * cured);
        live = lib.register_material(
            grass("Uniola paniculata blade", lerp({.158f, .169f, .082f}, {.3f, .235f, .125f}, dry), lerpf(.47f, .45f, dry),
                  lerp({.083f, .096f, .034f}, {.17f, .125f, .05f}, dry), .33f, .5f));
        bleached = lib.register_material(
            grass("Bleached sea oats thatch", {.335f, .272f, .176f}, .47f, {.15f, .115f, .064f}, .27f, .8f));
        straw = lib.register_material(
            grass("Sea oats culm", {.318f, .255f, .118f}, .49f, {.1f, .076f, .03f}, .22f, .52f));
        auto spikelet = grass("Golden spikelet", {.415f, .292f, .132f}, .54f, {.235f, .15f, .053f}, .33f, .58f);
        spikelet.micro_detail = MicroDetailType::None;
        spikelet.coat_weight = .1f;
        oat = lib.register_material(spikelet);
        auto wood = lib.get(mat_id(B::WeatheredTimber));
        wood.name = "Exhumed rhizome";
        wood.reflectance = Spectrum12::from_rgb_and_nir({.192f, .136f, .086f}, .32f);
        wood.weathering_tint = {.2f, .17f, .13f};
        rhizome = lib.register_material(wood);
        auto chip = lib.get(mat_id(B::LimeMortar));
        chip.name = "Shell hash";
        chip.reflectance = Spectrum12::from_rgb_and_nir({.56f, .5f, .43f}, .6f);
        chip.roughness = .46f;
        chip.bump_strength = .03f;
        chip.weathering_tint = {.4f, .34f, .27f};
        shell = lib.register_material(chip);
    }

    // -- Sand -----------------------------------------------------------

    // Shadow dune: a rounded windward flank, two coalesced crests over the
    // oldest tussocks and a streamlined tail settling behind the grass.
    float mass(Vec3 p) const {
        float s = dot(p, lee) / half_length, n = dot(p, across) / half_width;
        s += .12f * fbm(p * .7f, 3);
        n += .15f * fbm(p * .8f + Vec3(8), 3);
        auto dome = [](float x, float y, float back, float front, float side) {
            float a = x < 0 ? x / back : x / front;
            return std::exp(-(a * a + y * y / (side * side)));
        };
        float main = dome(s + .12f, n - .04f, .54f, .5f, .56f);
        float second = .52f * dome(s - .4f, n + .3f, .3f, .4f, .36f);
        float shoulder = .33f * dome(s + .42f, n + .46f, .24f, .36f, .28f);
        return std::max(main, .8f * main + second) + .6f * shoulder * (1 - main);
    }

    float ripples(Vec3 p, float smooth_height) const {
        // Asymmetric impact ripples bend round the dune and fork where the
        // near-bed wind slows. Their spacing stays close to a decimetre.
        float s = dot(p, lee), n = dot(p, across);
        float warp = .42f * fbm(p * .8f + Vec3(3), 3) + .075f * fbm(p * 3.3f, 3) + .2f * smooth_height;
        float phase = kTwoPi * (s + warp + .05f * std::sin(n * 1.7f)) / .098f;
        float wave = std::sin(phase) + .34f * std::sin(2 * phase + .9f);
        float strength = smoothstep(-.42f, .16f, fbm(p * 1.05f + Vec3(12), 3));
        return wave * strength;
    }

    float rim(Vec3 p) const { return length(Vec2{p.x / (half_length + .8f), p.y / (half_width + .85f)}); }

    float dune_height(float x, float y) const {
        Vec3 p{x, y, 0};
        float h = mass(p);
        float edge = rim(p) + .3f * fbm(p * .9f + Vec3(2), 4);
        // Ripples die out before the sheet feathers into the flat backshore.
        float inside = 1 - smoothstep(.52f, .98f, edge);
        float lumps = .038f * fbm(p * 1.4f, 4) + .008f * fbm(p * 6, 2);
        float z = crest * h * (1 - smoothstep(.5f, 1, rim(p)));
        z += inside * (.026f + lumps + .006f * ripples(p, crest * h)) - .021f * (1 - inside);
        // Sand banks up against each tussock and is scoured just beside it.
        for (const auto& t : tussocks) {
            Vec3 d = p - Vec3{t.p.x, t.p.y, 0};
            float r2 = dot(d, d) / (t.radius * t.radius);
            if (r2 < 9)
                z += .062f * t.vigor * std::exp(-r2 * .9f);
        }
        return z;
    }

    Vec3 on_dune(Vec3 p) const { return {p.x, p.y, std::max(0.f, dune_height(p.x, p.y))}; }

    void sand_sheet() {
        Mesh m;
        m.name = "Dune surface";
        m.default_material = sand;
        m.default_part = sand_part;
        float ex = half_length + .95f, ey = half_width + 1;
        constexpr float step = .0225f;
        int nx = int(2 * ex / step), ny = int(2 * ey / step);
        std::vector<int> ids(size_t(nx + 1) * (ny + 1), -1);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{-ex + 2 * ex * i / nx, -ey + 2 * ey * j / ny, 0};
                p.z = dune_height(p.x, p.y);
                if (p.z < -.017f)
                    continue;
                ids[size_t(j) * (nx + 1) + i] = int(m.positions.size());
                float h = crest * mass(p);
                // Ilmenite and garnet collect in the troughs and on eroding flanks.
                float trough = smoothstep(.15f, 1.1f, -ripples(p, h));
                float lag = smoothstep(-.02f, .42f, fbm(p * Vec3{1.1f, 1.1f, 1} + Vec3(21), 4));
                Vec3 c = lerp({.378f, .33f, .253f}, {.232f, .197f, .152f}, trough * (.2f + .5f * lag));
                c *= 1 + .1f * fbm(p * 2.3f, 3);
                float margin = smoothstep(.5f, .88f, rim(p));
                c = lerp(c, {.344f, .307f, .246f}, margin);
                m.vertex_albedo.emplace_back(c, c.x * 1.16f);
                SurfaceAttrs a;
                a.color_jitter = clampf(.55f * gradient_noise(p * 5), -1, 1);
                a.moisture = .6f * smoothstep(.45f, 1, env.moisture) * (1 - smoothstep(0, .35f, p.z)) * (1 - margin);
                m.attrs.push_back(a);
                m.positions.push_back(p);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                size_t k = size_t(j) * (nx + 1) + i;
                int a = ids[k], b = ids[k + 1], d = ids[k + nx + 1], c = ids[k + nx + 2];
                if (a < 0 || b < 0 || c < 0 || d < 0)
                    continue;
                for (int v : {a, b, c, a, c, d})
                    m.indices.push_back(uint32_t(v));
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // -- Grass ----------------------------------------------------------

    // Each tiller is an open sheath with five to nine long involute blades.
    // Blades leave the culm in two ranks, arch over and trail a curled thread.
    void tillers(std::array<uint32_t, tiller_variants>& ids) {
        for (int v = 0; v < tiller_variants; ++v) {
            Seed key = seed.child("tiller", v);
            Rng r(key);
            Prototype p;
            p.name = "Sea oats tiller " + std::to_string(v);
            auto fresh = strands("Arching blades", live, blade_part, Type::FlatLinear);
            auto old = strands("Bleached blades", bleached, thatch_part, Type::FlatLinear);
            int blades = r.range_int(6, 9);
            float plane = r.uniform() * kTwoPi;
            for (int i = 0; i < blades; ++i) {
                Rng b(key.child("blade", i));
                float age = 1 - float(i) / (blades - 1);
                float len = lerpf(.82f, .6f, age) * b.range(.74f, 1.22f);
                float side = plane + (i % 2 ? kPi : 0) + b.range(-.85f, .85f);
                Vec3 out_dir = normalize(radial(side) + Vec3{.55f, 0, 0});
                bool dead = b.chance(.14f + .7f * age * age);
                float pitch = lerpf(1.5f, 1.02f, age) + b.range(-.16f, .14f);
                float bend = lerpf(1.35f, 2.35f, age) * b.range(.75f, 1.25f) + .8f * env.snow_load;
                float half = b.range(.0028f, .0043f) * (dead ? .72f : 1);
                float curl = b.range(-1.8f, 2.6f);
                Vec3 q = out_dir * .004f + up * (.05f * (1 - age));
                std::vector<Vec3> pts{q - up * .06f};
                std::vector<float> widths{half * .8f};
                constexpr int steps = 11;
                float twist = 0;
                for (int k = 0; k <= steps; ++k) {
                    float t = float(k) / steps;
                    pts.push_back(q);
                    // Drought rolls the outer half of the lamina into a thread.
                    float taper = std::pow(1 - t, .7f);
                    widths.push_back(std::max(.0004f, half * taper * (t < .12f ? .82f + 1.5f * t : 1)));
                    float angle = pitch - bend * t * t - (dead ? .9f * t : 0);
                    angle -= curl * smoothstep(.78f, 1, t);
                    twist += b.range(-.13f, .13f);
                    Vec3 dir = normalize(out_dir + cross(up, out_dir) * twist);
                    q += (dir * std::cos(angle) + up * std::sin(angle)) * (len / steps);
                }
                (dead ? old : fresh).add_strand(pts, widths, b.range(-.85f, .75f));
            }
            p.curves.push_back(std::move(fresh));
            if (!old.empty())
                p.curves.push_back(std::move(old));
            ids[v] = out.add_prototype(std::move(p));
            out.instances.push_back({ids[v], {}, {}});
        }
    }

    // Flat ovate spikelet of ten to sixteen overlapping keeled lemmas.
    void spikelet(Mesh& m, Rng& r, Vec3 base, Vec3 axis, Vec3 flat) const {
        Vec3 side = normalize(cross(axis, flat));
        Vec3 normal = cross(side, axis);
        float len = r.range(.017f, .031f);
        float half = len * r.range(.19f, .25f);
        int pairs = std::clamp(int(len / .0036f), 5, 8);
        float tint = r.range(-.8f, .7f);
        for (int i = 0; i < pairs; ++i) {
            float t = (i + .3f) / (pairs + .55f);
            float reach = half * std::sin(kPi * std::pow(.12f + .88f * t, .74f));
            for (float s : {-1.f, 1.f}) {
                float offset = t + (s > 0 ? .5f / pairs : 0);
                Vec3 root = base + axis * (len * .86f * offset);
                Vec3 tip = root + side * (s * (reach + .0026f)) + axis * (len * .21f);
                Vec3 inner = root + axis * (len * .27f) + normal * (.0006f * s);
                Vec3 shoulder = root + side * (s * reach * .6f) + axis * (len * .02f);
                uint32_t id = uint32_t(m.positions.size());
                for (Vec3 q : {root, shoulder + normal * .0007f, tip, inner}) {
                    m.positions.push_back(q);
                    SurfaceAttrs a;
                    a.color_jitter = clampf(tint + (i % 2 ? .4f : -.4f), -1, 1);
                    a.ao = .84f;
                    a.sky_exposure = .8f;
                    a.height_above_ground = 1.5f;
                    m.attrs.push_back(a);
                }
                m.indices.insert(m.indices.end(), {id, id + 1, id + 2, id, id + 2, id + 3});
            }
        }
    }

    void panicles(std::array<uint32_t, panicle_variants>& ids) {
        for (int v = 0; v < panicle_variants; ++v) {
            Seed key = seed.child("panicle", v);
            Rng r(key);
            Prototype p;
            p.name = "Nodding panicle " + std::to_string(v);
            auto rachis = strands("Panicle branches", straw, seed_part, Type::RoundBSpline);
            Mesh grain;
            grain.name = "Spikelets";
            grain.default_material = oat;
            grain.default_part = seed_part;
            float len = r.range(.27f, .4f);
            float nod = r.range(1.25f, 2.05f);
            auto trail = [&](float t) {
                // Integral of a rotating heading, closed form for steady curvature.
                float a = nod * t;
                return Vec3{len * (1 - std::cos(a)) / nod, 0, len * std::sin(a) / nod};
            };
            std::vector<Vec3> axis_pts;
            std::vector<float> axis_radii;
            for (int i = 0; i <= 9; ++i) {
                axis_pts.push_back(trail(i / 9.f));
                axis_radii.push_back(lerpf(.0015f, .0005f, i / 9.f));
            }
            rachis.add_strand(axis_pts, axis_radii);
            int branches = r.range_int(17, 23);
            for (int i = 0; i < branches; ++i) {
                Rng b(key.child("branch", i));
                float t = .02f + .96f * (i + b.uniform() * .6f) / branches;
                Vec3 foot = trail(t);
                Vec3 heading = normalize(trail(t + .02f) - foot);
                Vec3 side = Basis::from_normal(heading).to_world(radial(golden * i));
                float reach = lerpf(.135f, .045f, t) * b.range(.72f, 1.2f);
                Vec3 dir = normalize(heading * 1.1f + side * .5f + Vec3{.3f, 0, 0});
                std::vector<Vec3> pts;
                std::vector<float> radii;
                Vec3 q = foot;
                for (int k = 0; k <= 5; ++k) {
                    pts.push_back(q);
                    radii.push_back(lerpf(.00075f, .00035f, k / 5.f));
                    dir = normalize(dir - up * .25f);
                    q += dir * (reach / 5);
                }
                rachis.add_strand(pts, radii);
                int count = std::max(2, int(reach / .0175f));
                for (int k = 0; k < count; ++k) {
                    float u = .2f + .8f * float(k) / (count - 1);
                    float x = u * 5;
                    int seg = std::min(int(x), 4);
                    Vec3 node = lerp(pts[seg], pts[seg + 1], x - seg);
                    Vec3 along = normalize(pts[seg + 1] - pts[seg]);
                    Vec3 off = Basis::from_normal(along).to_world(radial(kPi * k + b.range(-.6f, .6f)));
                    // Ripe spikelets hang from capillary pedicels.
                    Vec3 hang = normalize(along * .8f + off * .75f - up * .45f);
                    Vec3 joint = node + hang * b.range(.003f, .008f);
                    rachis.add_strand({node, joint}, {.0003f, .00026f});
                    Vec3 flat = normalize(cross(hang, b.unit_sphere()));
                    spikelet(grain, b, joint, hang, flat);
                }
            }
            geom_ops::compute_normals(grain);
            p.meshes.push_back(std::move(grain));
            p.curves.push_back(std::move(rachis));
            ids[v] = out.add_prototype(std::move(p));
            out.instances.push_back({ids[v], {}, {}});
        }
    }

    InstanceGroup& group(uint32_t id) {
        return *std::find_if(out.instances.begin(), out.instances.end(),
                             [&](const auto& g) { return g.prototype_index == id; });
    }

    void plan_tussocks() {
        // Dense on the crest, breaking into separate plants down the tail.
        constexpr int attempts = 420;
        for (int i = 0; i < attempts && tussocks.size() < 42; ++i) {
            Rng r(seed.child("site", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * half_length * .97f, d.y * half_width * .95f, 0};
            float h = mass(p);
            float vigor = clampf(.5f + .62f * h + r.range(-.2f, .2f), .3f, 1.2f);
            float radius = lerpf(.1f, .23f, saturate(vigor - .25f)) * r.range(.8f, 1.15f);
            // The stoss face is swept too often for seedlings to establish.
            float s = dot(p, lee) / half_length;
            float swept = 1 - smoothstep(-.62f, -.2f, s + .3f * fbm(p * 1.1f + Vec3(31), 3));
            bool rooted = r.chance((.16f + 1.05f * h) * (1 - .8f * swept));
            for (const auto& t : tussocks)
                rooted &= length(t.p - p) > .95f * (radius + t.radius);
            if (rooted)
                tussocks.push_back({p, radius, vigor});
        }
    }

    void grass() {
        std::array<uint32_t, tiller_variants> tiller_ids{};
        std::array<uint32_t, panicle_variants> panicle_ids{};
        tillers(tiller_ids);
        panicles(panicle_ids);
        auto culms = strands("Culms", straw, culm_part, Type::RoundBSpline);
        auto flags = strands("Culm leaves", live, blade_part, Type::FlatLinear);
        auto thatch = strands("Collapsed thatch", bleached, thatch_part, Type::FlatLinear);
        float burned = 1 - .85f * env.burn_severity;
        float bloom = smoothstep(.36f, .5f, env.season) + .55f * (1 - smoothstep(.05f, .2f, env.season));
        for (size_t i = 0; i < tussocks.size(); ++i) {
            const auto& site = tussocks[i];
            Seed key = seed.child("tussock", i);
            Rng r(key);
            float hue = r.range(-1, 1);
            int count = int((10 + 46 * site.vigor * site.radius / .24f) * burned * (.75f + .4f * env.age));
            for (int j = 0; j < count; ++j) {
                Rng b(key.child("tiller", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 p = on_dune(site.p + splay * site.radius) - up * .012f;
                Vec3 axis = normalize(up + splay * .62f + lee * (.2f + .32f * env.wind_damage));
                Vec3 heading = normalize(splay * .85f + lee * .75f + radial(b.uniform() * kTwoPi) * .55f);
                float scale = lerpf(.7f, 1.16f, site.vigor / 1.2f) * b.range(.76f, 1.16f) * tall / 1.45f;
                float light = b.range(.78f, 1.17f);
                InstanceState st;
                st.instance_id = uint32_t(i * 512 + j);
                float cure = b.range(-.05f, .2f);
                st.tint_scale = Vec3{light * (1 + .1f * hue + cure), light, light * (1 - .1f * hue)};
                int kind = b.range_int(0, tiller_variants - 1);
                group(tiller_ids[kind]).add(stream(p, axis, heading, scale), st);
            }
            int straws = int(60 * site.radius / .2f);
            for (int j = 0; j < straws; ++j) {
                Rng b(key.child("thatch", j));
                float a = b.uniform() * kTwoPi;
                Vec3 dir = normalize(radial(a) + lee * .5f);
                Vec3 base = site.p + radial(a) * (site.radius * b.range(.2f, .95f));
                float len = b.range(.12f, .46f);
                Vec3 sway = cross(up, dir) * (len * b.range(-.4f, .4f));
                std::vector<Vec3> pts;
                std::vector<float> widths;
                float w = b.range(.0012f, .0029f);
                for (int k = 0; k <= 5; ++k) {
                    float t = k / 5.f;
                    Vec3 q = on_dune(base + dir * (len * t) + sway * (t * t));
                    pts.push_back(q + up * (.006f + .075f * len * 4 * t * (1 - t)));
                    widths.push_back(w * (1 - .85f * t));
                }
                thatch.add_strand(pts, widths, b.range(-.9f, .7f));
            }
            int stalks = int(r.range(1.4f, 9.5f) * site.vigor * saturate(bloom) * burned);
            for (int j = 0; j < stalks; ++j) {
                Rng b(key.child("culm", j));
                Vec2 d = b.disk();
                Vec3 splay{d.x, d.y, 0};
                Vec3 foot = on_dune(site.p + splay * (.7f * site.radius)) - up * .03f;
                float size = tall * lerpf(.72f, 1, saturate(site.vigor)) * b.range(.72f, 1.06f);
                Vec3 lean = splay * .16f + lee * (b.range(.1f, .27f) + .3f * env.wind_damage);
                auto point = [&](float t) {
                    return foot + up * (size * t * (1 - .06f * t)) + lean * (size * t * t);
                };
                std::vector<Vec3> pts;
                std::vector<float> radii;
                for (int k = 0; k <= 8; ++k) {
                    pts.push_back(point(k / 8.f));
                    radii.push_back(lerpf(.0033f, .0015f, k / 8.f));
                }
                culms.add_strand(pts, radii, b.range(-.6f, .6f));
                for (int k = 0; k < 3; ++k) {
                    float t = .22f + .2f * k;
                    Vec3 node = point(t);
                    Vec3 out_dir = normalize(radial(golden * k + j) + lee * .7f);
                    float len = b.range(.24f, .42f);
                    flags.add_strand({node, node + out_dir * (.16f * len) + up * (.38f * len),
                                      node + out_dir * (.5f * len) + up * (.52f * len),
                                      node + out_dir * (.86f * len) + up * (.34f * len),
                                      node + out_dir * (1.04f * len) + up * (.05f * len)},
                                     {.0026f, .0031f, .0024f, .0012f, .0003f}, b.range(-.6f, .8f));
                }
                Vec3 end = point(1);
                Vec3 axis = normalize(end - point(.95f));
                Vec3 heading = normalize(lee + radial(b.uniform() * kTwoPi) * .5f);
                float light = b.range(.8f, 1.16f);
                InstanceState st;
                st.instance_id = uint32_t(100000 + i * 64 + j);
                st.tint_scale = Vec3{light, light * b.range(.94f, 1.03f), light * .97f};
                int kind = b.range_int(0, panicle_variants - 1);
                float scale = b.range(.82f, 1.14f) * tall / 1.45f;
                group(panicle_ids[kind]).add(stream(end - axis * .004f, axis, heading, scale), st);
            }
        }
        out.curves.push_back(std::move(culms));
        out.curves.push_back(std::move(flags));
        out.curves.push_back(std::move(thatch));
    }

    // -- Beach detail ---------------------------------------------------

    void rhizomes() {
        auto roots = strands("Rhizomes", rhizome, root_part, Type::RoundBSpline);
        auto hairs = strands("Fibrous roots", rhizome, root_part, Type::FlatLinear);
        for (int i = 0; i < 20; ++i) {
            Rng r(seed.child("rhizome", i));
            const auto& site = tussocks[size_t(r.range_int(0, int(tussocks.size()) - 1))];
            Vec3 dir = normalize(radial(r.uniform() * kTwoPi) - lee * .7f);
            float len = r.range(.25f, .8f);
            Vec3 sway = cross(up, dir) * (len * r.range(-.25f, .25f));
            std::vector<Vec3> pts;
            std::vector<float> radii;
            float w = r.range(.0022f, .0045f);
            for (int k = 0; k <= 7; ++k) {
                float t = k / 7.f;
                Vec3 q = on_dune(site.p + dir * (site.radius * .8f + len * t) + sway * std::sin(3 * t));
                q.z += .011f * std::sin(7 * t + i) - .03f * smoothstep(.75f, 1, t);
                pts.push_back(q);
                radii.push_back(w * (1 - .4f * t));
                for (int h = 0; h < 4; ++h) {
                    Vec3 d = r.unit_sphere();
                    d *= r.range(.02f, .06f);
                    d.z = -std::abs(d.z) * .4f;
                    hairs.add_strand({q, q + d * .6f + up * .003f, q + d}, {.0005f, .0004f, .0001f});
                }
            }
            roots.add_strand(pts, radii, r.range(-.6f, .6f));
        }
        out.curves.push_back(std::move(roots));
        out.curves.push_back(std::move(hairs));
    }

    void shell_hash() {
        std::array<uint32_t, 3> ids{};
        for (int v = 0; v < 3; ++v) {
            // Broken bivalve: a shallow ribbed cap with a jagged margin.
            Rng r(seed.child("shell", v));
            Mesh m;
            m.default_material = shell;
            m.default_part = shell_part;
            constexpr int rays = 18, rings = 4;
            float phase = r.uniform() * kTwoPi;
            for (int j = 0; j <= rings; ++j)
                for (int i = 0; i <= rays; ++i) {
                    float a = -1.25f + 2.5f * i / rays;
                    float broken = 1 - .34f * smoothstep(.1f, .8f, std::sin(a * 2.3f + phase));
                    float t = float(j) / rings * broken;
                    float rib = .035f * std::cos(i * kPi) * t;
                    m.positions.push_back({t * std::cos(a) - .4f, t * std::sin(a), .34f * (1 - t * t) - .1f + rib});
                    SurfaceAttrs s;
                    s.color_jitter = std::cos(j * 2.1f + phase) * .6f;
                    m.attrs.push_back(s);
                }
            for (uint32_t j = 0; j < rings; ++j)
                for (uint32_t i = 0; i < rays; ++i) {
                    uint32_t a = j * (rays + 1) + i, d = a + rays + 1;
                    m.indices.insert(m.indices.end(), {a, d, d + 1, a, d + 1, a + 1});
                }
            m.double_sided = true;
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Shell fragment " + std::to_string(v);
            p.meshes.push_back(std::move(m));
            ids[v] = out.add_prototype(std::move(p));
            out.instances.push_back({ids[v], {}, {}});
        }
        for (int i = 0; i < 520; ++i) {
            Rng r(seed.child("hash", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * (half_length + .9f), d.y * (half_width + .95f), 0};
            float h = mass(p);
            bool swept = r.chance(saturate(.95f - 1.7f * h));
            float size = .0035f + .017f * std::pow(r.uniform(), 4);
            Vec3 tilt = up + r.unit_sphere() * .55f;
            Vec3 heading = radial(r.uniform() * kTwoPi);
            float shade = r.range(.55f, 1.08f);
            float warm = r.range(.82f, 1.02f);
            int kind = r.range_int(0, 2);
            if (!swept)
                continue;
            InstanceState st;
            st.tint_scale = Vec3{1, warm, warm * warm} * shade;
            group(ids[kind]).add(stream(on_dune(p) + up * (size * .05f), tilt, heading, size), st);
        }
    }

    void bake_ground() {
        // Shared shoots keep their authored occlusion. Only the sand needs
        // the contact shadow of every rooted tiller.
        std::vector<std::vector<SurfaceAttrs>> authored;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                authored.push_back(m.attrs);
        AttrBakeOptions o;
        o.ao_radius = .14f;
        o.compute_curvature = false;
        geom_ops::populate_surface_attrs(out, o);
        size_t k = 0;
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                m.attrs = std::move(authored[k++]);
        // Loose sand is free of the damp foot that masonry and bark show.
        for (auto& a : out.meshes.front().attrs)
            a.height_above_ground = 1 + a.height_above_ground;
    }

    void grow() {
        plan_tussocks();
        sand_sheet();
        grass();
        rhizomes();
        shell_hash();
        bake_ground();
        out.estimated_mass_kg = 1600.0 * crest * half_length * half_width * .9 + 1.8 * double(tussocks.size());
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "coastal_sea_oats_dune";
    out.category = "vegetation.grass";
    Dune(out, seed, params, env).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coastal_sea_oats_dune", "vegetation.grass",
                    "Sea oats (Uniola paniculata) stabilizing a wind-rippled coastal dune hummock", generate)
