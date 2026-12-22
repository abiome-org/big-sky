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
constexpr float golden_angle = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
float sq(float x) { return x * x; }
float wrap(float a) { return a - kTwoPi * std::round(a / kTwoPi); }

// One draw per array slot keeps the stream order independent of the compiler.
template <size_t N> std::array<float, N> draws(Rng& r) {
    std::array<float, N> v;
    for (float& x : v) x = r.uniform();
    return v;
}

Mat4 orient(Vec3 base, Vec3 axis, float roll, Vec3 scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale.x, cross(frame.normal, x) * scale.y, frame.normal * scale.z, base);
}

// Linear RGB plus 850 nm reflectance.
constexpr Vec4 fresh_cut{.400f, .245f, .115f, .56f};
constexpr Vec4 heart_cut{.235f, .115f, .050f, .46f};
constexpr Vec4 grey_cut{.235f, .208f, .170f, .39f};
constexpr Vec4 silver{.215f, .190f, .158f, .36f};
constexpr Vec4 stain_dark{.048f, .040f, .032f, .13f};
constexpr Vec4 check_dark{.024f, .017f, .012f, .07f};
constexpr Vec4 cube_rot{.110f, .043f, .017f, .25f};
constexpr Vec4 bark_ridge{.096f, .060f, .038f, .20f};
constexpr Vec4 bark_flank{.128f, .052f, .024f, .24f};
constexpr Vec4 bark_furrow{.026f, .015f, .010f, .075f};
constexpr Vec4 moss_deep{.017f, .030f, .006f, .24f};
constexpr Vec4 moss_bright{.052f, .084f, .013f, .44f};
constexpr Vec4 lichen_grey{.200f, .228f, .176f, .42f};
constexpr Vec4 humus{.040f, .025f, .015f, .085f};
constexpr Vec4 sawdust{.330f, .195f, .088f, .52f};
constexpr Vec4 sawdust_old{.165f, .098f, .050f, .32f};
constexpr Vec4 rim_tone{.115f, .059f, .025f, .185f}; // Matches PineDuffLitter at the outer rim.

struct Vert {
    Vec3 p;
    Vec4 color;
    SurfaceAttrs attrs{};
    MaterialId material = 0;
};

// Rectangular vertex sheet. eval(s, t) runs over the unit square and dP/ds x dP/dt
// points out of the solid. A closed sheet wraps around in t.
template <class Eval> Mesh sheet(const char* name, int ns, int nt, bool closed, PartId part, Eval eval) {
    Mesh m;
    m.name = name;
    m.default_part = part;
    std::vector<MaterialId> mats;
    const uint32_t cols = closed ? nt : nt + 1;
    size_t count = size_t(ns + 1) * cols;
    m.positions.reserve(count);
    m.attrs.reserve(count);
    m.vertex_albedo.reserve(count);
    mats.reserve(count);
    for (int i = 0; i <= ns; ++i)
        for (uint32_t j = 0; j < cols; ++j) {
            Vert v = eval(float(i) / ns, float(j) / nt);
            m.positions.push_back(v.p);
            m.attrs.push_back(v.attrs);
            m.vertex_albedo.push_back(v.color);
            mats.push_back(v.material);
        }
    m.indices.reserve(size_t(ns) * nt * 6);
    m.face_materials.reserve(size_t(ns) * nt * 2);
    for (uint32_t i = 0; i < uint32_t(ns); ++i)
        for (uint32_t j = 0; j < uint32_t(nt); ++j) {
            uint32_t next = (j + 1) % cols;
            uint32_t a = i * cols + j, b = a + cols, d = i * cols + next, c = d + cols;
            if ((i + j) % 2) m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            else m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
            m.face_materials.insert(m.face_materials.end(), {mats[a], mats[c]});
        }
    m.default_material = mats.front();
    geom_ops::compute_normals(m);
    return m;
}

struct Root {
    float angle, reach, width, bend, height;
};
struct Check {
    float angle, inner, gap, wander;
};

struct Stump {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId cut = out.register_part("Sawn growth-ring face", "tree.deadwood");
    PartId stem = out.register_part("Weathered stump wood", "tree.trunk");
    PartId bark = out.register_part("Bark slabs", "tree.bark");
    PartId moss = out.register_part("Moss", "vegetation.moss");
    PartId duff = out.register_part("Sawdust and duff", "ground.litter");
    float radius, height, weathered, decay, moss_cover, bark_cover, fell;
    Vec3 noise;
    std::vector<Root> roots;
    std::vector<Check> checks;
    MaterialId cut_mat, wood_mat, rot_mat, bark_mat, moss_mat, tuft_mat, chip_mat;

    Stump(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        auto d = draws<4>(r);
        radius = .5f * clampf(params.get_float("diameter", lerpf(1.36f, 1.46f, d[0])), .3f, 4);
        height = clampf(params.get_float("height", radius * lerpf(1.08f, 1.32f, d[1])), .15f, 3);
        weathered = saturate(.12f + .72f * env.weathering + .30f * env.age);
        decay = saturate(.15f + .75f * env.age);
        float alive = 1 - smoothstep(.08f, .5f, env.burn_severity);
        moss_cover = saturate(.10f + .30f * env.age + .55f * env.moisture) * alive;
        bark_cover = clampf(params.get_float("bark", .92f - .38f * decay - .12f * env.weathering), 0, 1);
        fell = lerpf(1.0f, 1.9f, d[2]); // The undercut faces the way the tree went down.
        noise = r.unit_sphere() * 21;
        int count = 7;
        for (int i = 0; i < count; ++i) {
            Rng q(seed.child("root", i));
            auto e = draws<5>(q);
            roots.push_back({(i + .55f * (e[0] - .5f)) * kTwoPi / count + d[3], radius * lerpf(.95f, 1.65f, e[1]),
                             radius * lerpf(.24f, .37f, e[2]), lerpf(-.42f, .42f, e[3]), height * lerpf(.10f, .24f, e[4])});
        }
        for (int i = 0; i < 17; ++i) {
            Rng q(seed.child("check", i));
            auto e = draws<4>(q);
            bool major = i % 6 == 0;
            checks.push_back({(i + .8f * (e[0] - .5f)) * kTwoPi / 17, major ? .05f : lerpf(.30f, .82f, e[1]),
                              radius * (major ? .017f : lerpf(.0035f, .0095f, e[2])) * (.5f + .7f * weathered),
                              lerpf(-.09f, .09f, e[3])});
        }
        materials();
        TerrainHint& h = out.terrain_hint;
        h.preferred_camera_dist = radius * 9.5f;
        h.preferred_target_z = height * .45f;
        h.slope_deg = 2;
        h.relief_amplitude = 0; // Relief has its own seed, so only the plane can be matched exactly.
        h.ground_material = mat_id(B::PineDuffLitter);
        h.accent_radius = 0;
        h.grass_density = .30f;
        h.patch_radius = 14;
    }

    void materials() {
        auto derive = [&](B base, const char* name, Vec4 c, float rough, float bump, float scale, Vec3 stain) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = stain;
            m.coat_roughness = .72f; // Damp wood scatters; it never forms a film.
            m.combustibility = .7f;
            return m;
        };
        cut_mat = out.custom_materials.register_material(
            derive(B::LimeMortar, "Weathered saw cut", grey_cut, .86f, .10f, 95, {.13f, .115f, .092f}));
        wood_mat = out.custom_materials.register_material(
            derive(B::WeatheredTimber, "Silvered stump wood", silver, .86f, .20f, 60, {.10f, .09f, .072f}));
        rot_mat = out.custom_materials.register_material(
            derive(B::SierraSoil, "Cubical brown rot", cube_rot, .95f, .42f, 48, {.045f, .021f, .011f}));
        bark_mat = out.custom_materials.register_material(
            derive(B::PonderosaBarkOuter, "Deep furrowed bark", bark_ridge, .94f, .50f, 44, {.036f, .029f, .019f}));
        moss_mat = out.custom_materials.register_material(
            derive(B::MossLichen, "Moss cushion", moss_bright, .97f, .5f, 150, {.026f, .034f, .010f}));
        chip_mat = out.custom_materials.register_material(
            derive(B::LimeMortar, "Weathered saw chips", mix(sawdust, sawdust_old, weathered), .9f, .12f, 120, {.12f, .08f, .05f}));
        auto t = out.custom_materials.get(mat_id(B::PonderosaNeedleLive));
        t.name = "Moss shoots";
        t.reflectance = Spectrum12::from_rgb_and_nir({.047f, .078f, .012f}, .44f);
        t.transmittance = Spectrum12::from_rgb_and_nir({.030f, .055f, .007f}, .24f);
        t.coat_weight = .03f;
        t.coat_roughness = t.roughness = .85f;
        tuft_mat = out.custom_materials.register_material(t);
    }

    float terrain(float x, float y) const {
        return std::tan(deg_to_rad(out.terrain_hint.slope_deg)) * (.8f * x + .6f * y);
    }

    // Strength of the nearest root crest at one bearing, w running 0 at the cut
    // to 1 at the buried root ends.
    struct Buttress {
        float crest = 0, reach = 0, height = 0;
    };
    Buttress buttress(float angle, float w) const {
        Buttress b;
        float total = 1e-4f;
        for (auto& root : roots) {
            float rho = radius + root.reach * std::pow(w, 1.6f);
            float width = root.width * lerpf(1.25f, .24f, smoothstep(.05f, .95f, w)) / rho;
            float off = wrap(angle - root.angle - root.bend * w * w) / width;
            float g = std::exp(-off * off);
            total += g;
            b.reach += g * root.reach;
            b.height += g * root.height;
            b.crest = std::max(b.crest, g);
        }
        b.reach /= total;
        b.height /= total;
        return b;
    }

    // Smooth form of the stump side, before bark and cracking.
    Vec3 flank(float w, float angle) const {
        Buttress b = buttress(angle, w);
        float oval = 1 + .045f * std::cos(2 * angle + noise.x) + .022f * std::cos(3 * angle + noise.y);
        float flute = .055f * (b.crest - .5f) * smoothstep(0, .35f, w);
        float body = radius * (oval + flute);
        float valley_z = height - (height + .22f) * w, valley_r = body + .10f * radius * w * w;
        float crest_z = height * std::pow(1 - w, 2.4f) + 4 * b.height * w * (1 - w) * w - .20f * std::pow(w, 4.f);
        float crest_r = body + b.reach * std::pow(w, 1.6f);
        float c = b.crest * smoothstep(.0f, .30f, w);
        Vec3 p = radial(angle) * lerpf(valley_r, crest_r, c);
        p.z = lerpf(valley_z, crest_z, c) + terrain(p.x, p.y) * smoothstep(0, .6f, w);
        return p;
    }

    static float furrows(Vec3 q) {
        q.x += .55f * gradient_noise(q * Vec3{.45f, 2.1f, 1} + Vec3(3));
        float line = std::abs(gradient_noise(q)) + .18f * std::abs(gradient_noise(q * Vec3{2.6f, 2.4f, 1} + Vec3(4)));
        float notch = std::abs(gradient_noise(q * Vec3{.33f, 3.4f, 1} + Vec3(9)));
        return smoothstep(.04f, .20f, line) * (.6f + .4f * smoothstep(.01f, .07f, notch));
    }

    struct Skin {
        float bark, thick, moss;
        Vec4 color;
        MaterialId mat;
    };
    Skin skin(float w, float angle, Vec3 p) const {
        Skin s{};
        Vec3 ring = radial(angle);
        Vec3 q = noise + p;
        float along = w * (height + 1.2f * radius), arc = radius * 1.12f;
        // Arc coordinates come from the bearing vector so nothing breaks at the seam.
        float broad = fbm(q * 1.9f, 4), mid = fbm(q * 8, 3), fine = fbm(q * 31, 3);
        float cling = fbm(noise + ring * 1.55f + up * (along * 1.7f), 4);
        s.bark = bark_cover - .44f + 1.25f * cling + .10f * mid + .12f * smoothstep(.1f, .6f, w) - .16f * (1 - smoothstep(0, .12f, w));
        Vec3 fibre_pos = noise + ring * (arc * 30) + up * (along * 1.6f);
        float grain = gradient_noise(fibre_pos * 1.9f), rib = gradient_noise(fibre_pos * .42f + up * (along * 1.9f) + Vec3(.8f * mid));
        float split = std::abs(gradient_noise(noise + ring * (arc * 12.5f) + up * (along * 1.1f)));
        float crack = (1 - smoothstep(0, .085f, split)) * smoothstep(-.45f, .05f, broad + .5f * rib);
        s.thick = .009f * rib + .0032f * grain - .038f * crack + .012f * broad;
        s.color = mix({.150f, .098f, .058f, .31f}, silver, weathered) * (1 + .34f * rib + .50f * grain);
        s.color = mix(s.color, stain_dark, .68f * smoothstep(-.02f, .30f, broad + .4f * rib + .3f * mid));
        s.color = mix(s.color, check_dark, .92f * crack);
        s.mat = wood_mat;
        float rot = smoothstep(.06f, .18f, broad * .9f + .5f * decay - .34f + .35f * w) * (1 - smoothstep(-.02f, .02f, s.bark));
        if (rot > 0) {
            Vec2 cell = worley_noise(q * Vec3{22, 22, 15});
            float gap = 1 - smoothstep(.03f, .2f, cell.y - cell.x);
            s.thick = lerpf(s.thick, -.022f - .024f * gap + .02f * mid, rot);
            s.color = mix(s.color, mix(cube_rot * (1 + .9f * mid + .4f * fine), check_dark, .8f * gap), rot);
            if (rot > .5f) s.mat = rot_mat;
        }
        if (s.bark > 0) {
            // Corky ridges run down the stem and out along each root.
            float ridge = furrows(noise + ring * (arc * 11.5f) + up * (along * 2.3f));
            float lamina = std::floor(4 * value_noise(noise + ring * (arc * 34) + up * (along * 14))) / 4;
            float edge = smoothstep(0, .03f, s.bark), curl = 1 - smoothstep(0, .16f, s.bark);
            float thick = radius * (.026f + .050f * ridge + .010f * lamina * ridge * smoothstep(0, .08f, w) + .012f * mid + .020f * curl) + .004f * fine;
            thick *= lerpf(1, .42f, smoothstep(.35f, .95f, w));
            s.thick = lerpf(s.thick, thick, edge);
            Vec4 c = mix(bark_furrow, mix(bark_flank, bark_ridge, smoothstep(.4f, .9f, ridge)) * (.75f + .5f * lamina + .7f * mid + .5f * fine), ridge);
            c = mix(c, lichen_grey, .40f * ridge * smoothstep(.16f, .40f, fbm(q * 9 + Vec3(3), 3)));
            s.color = mix(bark_flank * (1 + fine), c, smoothstep(.01f, .06f, s.bark));
            s.mat = s.bark > .012f ? bark_mat : s.mat;
        }
        float shade = .5f - .5f * std::cos(angle - .4f); // Moss keeps to the side away from the sun.
        float low = 1 - smoothstep(.05f, .42f * height, p.z);
        s.moss = smoothstep(0, .22f, 1.05f * moss_cover - .80f + .34f * shade + .42f * low + .75f * broad + .4f * mid);
        if (s.moss > 0) {
            float cushion = .5f + .5f * gradient_noise(q * 17), tuft = gradient_noise(q * 53);
            s.thick += s.moss * (.006f + .014f * cushion + .004f * tuft);
            s.color = mix(s.color, mix(moss_deep, moss_bright, saturate(.1f + .75f * cushion + .5f * tuft)), smoothstep(.1f, .55f, s.moss));
            if (s.moss > .4f) s.mat = moss_mat;
        }
        s.color = mix(s.color, humus, .55f * (1 - smoothstep(-.02f, .13f, p.z - terrain(p.x, p.y) + .06f * mid)) * (1 - .6f * s.moss));
        return s;
    }

    struct Side {
        Vec3 p;
        Skin skin;
    };
    Side side_point(float w, float angle) const {
        constexpr float e = .004f;
        Vec3 p = flank(w, angle);
        Vec3 dw = flank(w + e, angle) - flank(std::max(0.f, w - e), angle), da = flank(w, angle + e) - flank(w, angle - e);
        Vec3 n = normalize(cross(dw, da));
        Skin s = skin(w, angle, p);
        // The saw severed bark and wood in one plane, so relief leaves the rim level.
        n = normalize(lerp(Vec3{n.x, n.y, 0}, n, smoothstep(0, .06f, w)));
        return {p + n * s.thick, s};
    }

    void flanks() {
        out.meshes.push_back(sheet("Flared stump", 185, 620, true, stem, [&](float s, float t) {
            float w = lerpf(s, s * s, .35f);
            Side side = side_point(w, t * kTwoPi);
            Vert v;
            v.p = side.p;
            if (s == 0) v.p.z = top_height(v.p, 1, t * kTwoPi).z;
            v.color = side.skin.color;
            v.material = side.skin.mat;
            v.attrs.moisture = .25f * env.moisture * (1 - smoothstep(0, .35f, v.p.z));
            v.attrs.wear = .4f * env.weathering;
            return v;
        }));
        auto& m = out.meshes.back();
        m.face_parts.reserve(m.face_materials.size());
        for (auto id : m.face_materials) m.face_parts.push_back(id == bark_mat ? bark : id == moss_mat ? moss : stem);
    }

    struct Top {
        float z, crack, rot, hinge, notch;
    };
    // Height of the felled face: back cut, torn hinge and the lower undercut.
    Top top_height(Vec3 p, float rho, float angle) const {
        Top t{};
        Vec3 dir = radial(fell), across = cross(up, dir);
        float x = dot(p, dir) / radius, y = dot(p, across) / radius;
        Vec3 q = noise + Vec3{p.x, p.y, 0};
        t.notch = smoothstep(.505f, .52f, x + .012f * gradient_noise(q * 24));
        float torn = x + .030f * gradient_noise(noise + Vec3{y * 9, 1, 3});
        t.hinge = smoothstep(.41f, .45f, torn) * (1 - smoothstep(.505f, .53f, x));
        float kerf = std::sin(length(p - dir * (radius * 2.6f) - across * (radius * .8f)) * 480 / std::max(.4f, radius / .7f));
        float swerve = std::sin(5.1f * y + 3 * x + noise.z);
        float z = height + .010f * swerve + .0011f * kerf * (1 - .5f * weathered) + .014f * x;
        z -= t.notch * radius * (.082f + .17f * (x - .5f));
        // Fibres on the hinge tore out as the stem tipped over.
        float teeth = gradient_noise(noise + Vec3{y * 38, x * 17, 5}), slab = gradient_noise(noise + Vec3{y * 4.1f, x * 3, 5});
        float pulled = smoothstep(-.12f, .30f, slab); // Whole slabs held on while the rest snapped short.
        z += t.hinge * radius * (-.035f + pulled * std::max(0.f, .075f + .11f * slab + .10f * teeth) + .022f * teeth);
        for (auto& c : checks) {
            float off = std::abs(wrap(angle - c.angle - c.wander * std::sin(6 * rho + c.angle))) * rho * radius;
            float open = smoothstep(c.inner, 1.f, rho);
            float gap = c.gap * (.18f + .82f * open) * (1 + .5f * gradient_noise(q * 60));
            t.crack = std::max(t.crack, (rho > c.inner ? 1.f : 0.f) * (1 - smoothstep(.35f * gap, gap + .0012f, off)));
        }
        // Rot starts at the pith and follows the radial checks outwards.
        Vec3 pith = radial(noise.x) * (.10f * radius);
        float core = length(p - pith) / radius + .20f * fbm(q * 5, 3);
        t.rot = 1 - smoothstep(.10f + .16f * decay, .15f + .20f * decay, core);
        Vec2 cell = worley_noise(q * Vec3{38, 38, 1});
        z -= t.rot * (.045f + .075f * decay * saturate(1.4f - 4 * core) + .025f * (1 - smoothstep(.03f, .25f, cell.y - cell.x)));
        z -= .055f * t.crack;
        t.z = z;
        return t;
    }

    void face() {
        out.meshes.push_back(sheet("Growth-ring face", 190, 620, true, cut, [&](float s, float t) {
            float angle = t * kTwoPi;
            Side rim = side_point(0, angle);
            Vec3 edge{rim.p.x, rim.p.y, 0};
            float rho = std::pow(s, .82f) * .998f + .002f;
            Vec3 p = edge * rho;
            float r = length(edge) * rho;
            float wood_r = length(edge) - std::max(0.f, rim.skin.bark > 0 ? rim.skin.thick : 0.f);
            Top top = top_height(p, rho, angle);
            Vec3 q = noise + Vec3{p.x, p.y, 0};
            float wood = 1 - smoothstep(0, .004f, r - wood_r);
            // Annual increments narrow outwards. Their width follows wet and dry decades.
            float f = r / std::max(wood_r, .01f);
            float year = 52 * std::pow(f, .80f) + .9f * gradient_noise(Vec3{f * 9, 3, 1} + noise) + .35f * gradient_noise(q * 5);
            float phase = year - std::floor(year);
            float late = smoothstep(.45f, .86f, phase) * (1 - smoothstep(.93f, 1.f, phase));
            float vigor = value_noise(noise + Vec3{std::floor(year) * .73f, 1, 2});
            float blotch = fbm(q * 4.3f, 4), speck = gradient_noise(q * 95);
            float ray = gradient_noise(noise + radial(angle) * 21 + up * (f * 3));
            Vec4 base = mix(heart_cut, fresh_cut, smoothstep(.62f, .74f, f + .05f * blotch));
            base = mix(base, grey_cut * (1 + .35f * blotch), saturate(.66f * weathered + .55f * blotch));
            Vec4 c = base * (1.20f - .74f * late * (.40f + .85f * vigor) + .28f * ray + .16f * speck);
            // Fungal stain enters through the sapwood in wedges.
            float wedge = smoothstep(.02f, .32f, gradient_noise(noise + radial(angle) * 2.7f + up * 4) + .5f * (f - .8f));
            c = mix(c, stain_dark, .62f * wedge * smoothstep(.42f, .92f, f) * weathered);
            float rough = top.hinge * (.35f + .4f * gradient_noise(q * 60));
            c = mix(c, silver * 1.1f, saturate(rough));
            Vec4 rot = cube_rot * (1 + 1.1f * blotch + .6f * speck);
            c = mix(c, rot, top.rot);
            c = mix(c, check_dark, .95f * top.crack);
            // Cork annulus outside the cambium, split from the wood as it dried.
            Vec4 cork = mix(bark_flank, bark_furrow, saturate(.45f + 1.1f * gradient_noise(q * 38)));
            c = mix(cork, c, wood);
            float seam = std::exp(-sq((r - wood_r) / .0045f)) * (rim.skin.bark > .02f ? 1 : 0);
            c = mix(c, check_dark, .9f * seam);
            float litter = smoothstep(.12f, .34f, fbm(q * 3.1f + Vec3(8), 4)) * moss_cover;
            c = mix(c, mix(moss_deep, moss_bright, saturate(.5f + 1.2f * speck)), .8f * litter);
            Vert v;
            v.p = {p.x, p.y, top.z - .022f * seam - .010f * (1 - wood) * (1 + gradient_noise(q * 21)) + .006f * litter};
            if (s == 1) v.p.z = top.z;
            v.color = c;
            v.material = top.rot > .5f ? rot_mat : wood > .5f ? cut_mat : bark_mat;
            v.attrs.moisture = .3f * env.moisture * top.rot;
            v.attrs.wear = .35f * env.weathering;
            return v;
        }));
    }

    // Long triangular shards still attached along the torn hinge.
    void splinters() {
        Mesh m;
        m.name = "Hinge splinters";
        m.default_material = wood_mat;
        m.default_part = cut;
        Vec3 dir = radial(fell), across = cross(up, dir);
        for (int i = 0; i < 44; ++i) {
            Rng r(seed.child("splinter", i));
            auto d = draws<7>(r);
            float y = radius * .80f * (2 * d[0] - 1);
            Vec3 foot = dir * (radius * lerpf(.42f, .51f, d[1])) + across * y + up * (height - .03f);
            Vec3 axis = normalize(up + dir * lerpf(-.15f, .55f, d[2]) + across * lerpf(-.22f, .22f, d[3]));
            float len = radius * lerpf(.06f, .26f, d[4] * d[4]), w = radius * lerpf(.006f, .018f, d[5]);
            Basis f = Basis::from_normal(axis);
            uint32_t k = m.positions.size();
            for (int ring = 0; ring < 3; ++ring) {
                float t = ring * .42f;
                for (int j = 0; j < 3; ++j) {
                    float a = j * kTwoPi / 3 + 6 * d[6];
                    Vec3 side = f.tangent * (std::cos(a) * w) + f.bitangent * (std::sin(a) * w * .45f);
                    m.positions.push_back(foot + axis * (len * t) + dir * (len * .12f * t * t) + side * (1 - .75f * t));
                    m.vertex_albedo.push_back(mix(mix(fresh_cut, silver, weathered), sawdust, .3f * d[5]) * (.7f + .5f * d[2]));
                }
            }
            m.positions.push_back(foot + axis * len + dir * (len * .12f));
            m.vertex_albedo.push_back(silver);
            for (uint32_t ring = 0; ring < 2; ++ring)
                for (uint32_t j = 0; j < 3; ++j) {
                    uint32_t a = k + ring * 3 + j, b = k + ring * 3 + (j + 1) % 3;
                    m.indices.insert(m.indices.end(), {a, b, b + 3, a, b + 3, a + 3});
                }
            for (uint32_t j = 0; j < 3; ++j) m.indices.insert(m.indices.end(), {k + 6 + j, k + 6 + (j + 1) % 3, k + 9});
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    // Plate of shed bark. Local +z is the corky face, +x runs with the grain.
    void slab(Seed key, Mat4 xf, float len, float width) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 17;
        float bend = lerpf(.35f, .8f, r.uniform());
        for (int face = 0; face < 2; ++face)
            out.meshes.push_back(sheet(face ? "Bark slab, inner face" : "Bark slab", 52, 34, false, bark, [&](float s, float t) {
                float b = face ? 1 - t : t, u = 2 * s - 1, w = 2 * b - 1;
                Vec3 q = shift + Vec3{u * len * 3, w * width * 6, 0};
                float ragged = 1 + .24f * gradient_noise(q * 1.6f) + .12f * gradient_noise(q * 6);
                float rim = 1 - smoothstep(.92f, 1.f, std::max(std::abs(u), std::abs(w)));
                float ridge = furrows(shift + Vec3{w * width * 6.5f, u * len * 1.4f, 0}), grit = fbm(q * 4, 3);
                float lift = face ? 0 : rim * (.016f + .026f * ridge + .010f * grit);
                float a = w * bend, rr = .5f * width / bend * ragged + lift;
                Vec3 local{u * len * .5f * ragged, rr * std::sin(a), rr * std::cos(a) - .5f * width / bend};
                local.z += .05f * len * gradient_noise(q * .35f);
                Vert v;
                v.p = xf.transform_point(local);
                Vec4 outer = mix(bark_furrow, bark_ridge * (1 + 1.1f * grit), ridge);
                outer = mix(outer, moss_bright, .7f * moss_cover * smoothstep(0, .3f, grit));
                v.color = face ? bark_flank * (1 + grit) : outer;
                v.material = bark_mat;
                return v;
            }));
    }

    void bark_slabs() {
        for (int i = 0; i < 9; ++i) {
            Seed key = seed.child("slab", i);
            Rng r(key);
            auto d = draws<7>(r);
            float a = i * golden_angle + d[0], len = radius * lerpf(.35f, .95f, d[1]), width = radius * lerpf(.18f, .36f, d[2]);
            bool leaning = i % 3 == 0;
            if (leaning) {
                // Peeled away from the stump, foot in the duff, head resting on the wood.
                float gap = lerpf(.09f, .20f, d[3]), w = .36f;
                len = height * lerpf(.70f, .95f, d[1]);
                Vec3 wall = flank(w, a), outward = radial(a);
                Vec3 foot{wall.x, wall.y, 0};
                foot += outward * (gap + .05f);
                Vec3 head = flank(.05f, a) + outward * .055f;
                Vec3 grain = normalize(head - foot);
                Vec3 face = normalize(outward - grain * dot(outward, grain));
                Vec3 mid = foot + grain * (.48f * len) - up * .03f;
                slab(key.child("shape"), Mat4::from_basis(grain, cross(face, grain), face, mid), len, width);
                continue;
            }
            float dist = radius * lerpf(1.25f, 2.35f, d[3]);
            Vec3 p = radial(a) * dist;
            p.z = floor_height(p.x, p.y) + .012f + .10f * width;
            float yaw = d[4] * kTwoPi, roll = lerpf(-.25f, .25f, d[5]) + (d[6] < .3f ? kPi : 0);
            slab(key.child("shape"), Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll), len * .7f, width);
        }
    }

    // Saw chips landed behind the back cut and at both ends of the bar.
    float sawdust_depth(float x, float y) const {
        Vec3 p{x, y, 0}, dir = radial(fell), across = cross(up, dir);
        float d = 0;
        for (float side : {-1.f, 1.f}) {
            Vec3 c = across * (side * radius * 1.45f) - dir * (radius * (.10f + .25f * side));
            Vec3 e = p - c;
            d = std::max(d, std::exp(-(sq(dot(e, dir)) / sq(.62f * radius) + sq(dot(e, across)) / sq(.44f * radius))));
        }
        return d * (1 + .5f * fbm(noise + p * 4.5f, 3));
    }
    float floor_height(float x, float y) const {
        Vec3 q = noise + Vec3{x, y, 0};
        float gap = std::max(0.f, std::hypot(x, y) - radius);
        float bank = .085f * std::exp(-gap / .22f) + .11f * radius * sawdust_depth(x, y);
        return terrain(x, y) + bank + .010f + .026f * fbm(q * 2.6f, 4) + .010f * gradient_noise(q * 15);
    }

    void forest_floor() {
        const float reach = radius * 3.75f;
        out.meshes.push_back(sheet("Duff mound", 170, 170, false, duff, [&](float s, float t) {
            float x = reach * (2 * s - 1), y = reach * (2 * t - 1);
            Vec3 q = noise + Vec3{x, y, 0};
            float rim = std::hypot(x, y) / reach;
            float fade = 1 - smoothstep(.40f, .95f, rim + .30f * fbm(q * 1.2f, 4));
            float mottle = fbm(q * 5.1f, 4), speck = gradient_noise(q * 34), dust = sawdust_depth(x, y);
            Vec4 c = mix({.098f, .053f, .026f, .19f}, humus, saturate(.40f + 1.5f * mottle)) * (1 + .5f * speck);
            float mossy = moss_cover * smoothstep(.12f, .34f, fbm(q * 1.8f + Vec3(6), 4));
            c = mix(c, mix(moss_deep, moss_bright, saturate(.5f + speck)), .85f * mossy);
            Vec4 chips = mix(sawdust, sawdust_old, saturate(weathered + .5f * mottle)) * (1 + .75f * speck);
            c = mix(c, chips, smoothstep(.16f, .50f, dust + .35f * mottle));
            Vert v;
            v.p = {x, y, lerpf(terrain(x, y) - .012f, floor_height(x, y), fade)};
            v.color = mix(rim_tone, c, fade);
            v.material = mat_id(B::PineDuffLitter);
            return v;
        }));
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }
    InstanceState tinted(Rng& r, float lo, float hi, float warm = .1f) const {
        float gain = lerpf(lo, hi, r.uniform()), hue = lerpf(-warm, warm, r.uniform());
        InstanceState st;
        st.tint_scale = {gain * (1 + hue), gain, gain * (1 - hue)};
        return st;
    }
    Vec3 on_floor(float angle, float dist, float lift) const {
        Vec3 p = radial(angle) * dist;
        p.z = floor_height(p.x, p.y) + lift;
        return p;
    }

    void litter() {
        // Curled and flat saw chips, a few millimetres thick.
        Prototype chips;
        chips.name = "Saw chips";
        Mesh cm;
        cm.name = "Chips";
        cm.default_material = chip_mat;
        cm.default_part = duff;
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("chip", i));
            Vec2 xy = r.disk() * .11f;
            auto d = draws<7>(r);
            Vec3 c{xy.x, xy.y, .004f + .010f * d[0]};
            Vec3 a = normalize(radial(d[1] * kTwoPi) + up * lerpf(-.4f, .4f, d[2]));
            Vec3 b = normalize(cross(a, normalize(up + radial(d[3] * kTwoPi) * .6f)));
            float l = lerpf(.004f, .017f, sq(d[4])), w = lerpf(.002f, .006f, d[5]);
            Vec3 n = normalize(cross(a, b));
            uint32_t k = cm.positions.size();
            cm.positions.insert(cm.positions.end(), {c - a * l - b * w, c - a * l + b * w, c + n * (.3f * l) - b * w, c + n * (.3f * l) + b * w,
                                                     c + a * l - b * w, c + a * l + b * (w * .5f)});
            SurfaceAttrs at;
            at.color_jitter = 1.8f * d[6] - .9f;
            cm.attrs.resize(cm.positions.size(), at);
            cm.indices.insert(cm.indices.end(), {k, k + 1, k + 2, k + 1, k + 3, k + 2, k + 2, k + 3, k + 4, k + 3, k + 5, k + 4});
        }
        cm.double_sided = true;
        geom_ops::compute_normals(cm);
        chips.meshes.push_back(std::move(cm));
        uint32_t chip_id = prototype(std::move(chips));
        for (int i = 0; i < 900; ++i) {
            Rng r(seed.child("chip site", i));
            auto d = draws<4>(r);
            Vec3 p = on_floor(d[0] * kTwoPi, radius * (1.05f + 1.75f * d[1]), 0);
            if (sawdust_depth(p.x, p.y) < .10f + .5f * sq(d[2])) continue;
            auto st = tinted(r, .62f, 1.35f, .10f);
            out.instances[chip_id].add(orient(p, up, d[3] * kTwoPi, Vec3(1)), st);
        }
        std::array<uint32_t, 4> flakes;
        for (int k = 0; k < 4; ++k) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 12;
            o.fracture_strength = .5f;
            o.material = k < 3 ? bark_mat : rot_mat;
            o.part = k < 3 ? bark : stem;
            Prototype p;
            p.name = k < 3 ? "Bark flake " + std::to_string(k) : "Rot cube";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("flake", k), k < 3 ? Vec3{1, .55f, .17f} : Vec3{1, .8f, .7f}, o));
            p.meshes.back().uvs.clear();
            p.meshes.back().tangents.clear();
            flakes[k] = prototype(std::move(p));
        }
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("flake site", i));
            auto d = draws<6>(r);
            float size = lerpf(.008f, .065f, std::pow(d[0], 3.f));
            Vec3 p = on_floor(d[1] * kTwoPi, radius * (1.05f + 1.9f * std::pow(d[2], 1.5f)), .10f * size);
            float yaw = d[3] * kTwoPi;
            auto st = tinted(r, .6f, 1.5f, .12f);
            out.instances[flakes[i % 4]].add(orient(p, normalize(up + radial(yaw) * (.45f * d[4])), yaw * 3, Vec3(i % 4 == 3 ? size * .45f : size)), st);
        }
        Prototype mat;
        mat.name = "Shed needles";
        CurveSet fallen;
        fallen.name = "Needles";
        fallen.material = mat_id(B::PonderosaNeedleDry);
        fallen.part = duff;
        for (int i = 0; i < 80; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .15f;
            auto d = draws<4>(r);
            Vec3 p{xy.x, xy.y, lerpf(-.003f, .009f, d[0])}, dir = radial(d[1] * kTwoPi) * lerpf(.012f, .05f, sq(d[2]));
            fallen.add_strand({p - dir, p + up * .004f, p + dir}, {.0008f, .0008f, .0003f}, 1.5f * d[3] - 1);
        }
        mat.curves.push_back(std::move(fallen));
        uint32_t needles = prototype(std::move(mat));
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("mat", i));
            auto d = draws<5>(r);
            Vec3 p = on_floor(d[0] * kTwoPi, radius * (1.02f + 2.6f * std::pow(d[1], .8f)), 0);
            if (i % 60 == 0) {
                // Needles caught on the cut face itself.
                float rho = .9f * std::sqrt(d[1]);
                p = radial(d[0] * kTwoPi) * (rho * radius);
                p.z = top_height(p, rho, d[0] * kTwoPi).z + .003f;
            } else if (sawdust_depth(p.x, p.y) > .55f) {
                continue;
            }
            auto st = tinted(r, .42f, 1.05f, .12f);
            out.instances[needles].add(orient(p, up, d[2] * kTwoPi, Vec3(lerpf(.6f, 1.15f, d[3]))), st);
        }
        CurveSet twigs;
        twigs.name = "Windfall twigs";
        twigs.type = Type::RoundBSpline;
        twigs.material = mat_id(B::WeatheredTimber);
        twigs.part = duff;
        for (int i = 0; i < 70; ++i) {
            Rng r(seed.child("twig", i));
            auto d = draws<6>(r);
            Vec3 a = on_floor(d[0] * kTwoPi, radius * (1.35f + 1.9f * d[1]), .004f), dir = radial(d[2] * kTwoPi);
            float len = lerpf(.08f, .42f, sq(d[3])), w = lerpf(.002f, .0075f, sq(d[4]));
            auto lay = [&](Vec3 p, float lift) {
                p.z = floor_height(p.x, p.y) + lift;
                return p;
            };
            Vec3 b = lay(a + (dir * .5f + cross(up, dir) * (.24f * d[5] - .12f)) * len, .012f), c = lay(a + dir * len, .004f);
            if (length(Vec3{c.x, c.y, 0}) < radius * 1.2f || length(Vec3{b.x, b.y, 0}) < radius * 1.2f) continue;
            twigs.add_strand({a, b, c}, {w, w * .8f, w * .3f}, 1.6f * d[4] - 1.1f);
        }
        out.curves.push_back(std::move(twigs));
    }

    void moss_fur() {
        Prototype p;
        p.name = "Moss tuft";
        CurveSet set;
        set.name = "Shoots";
        set.material = tuft_mat;
        set.part = moss;
        for (int i = 0; i < 380; ++i) {
            Rng r(seed.child("moss shoot", i));
            Vec2 disk = r.disk() * .045f;
            auto d = draws<4>(r);
            Vec3 foot{disk.x, disk.y, -.005f};
            Vec3 lean = radial(d[0] * kTwoPi) * lerpf(.003f, .010f, d[1]) + Vec3{disk.x, disk.y, 0} * .2f;
            float h = lerpf(.006f, .015f, d[2]), w = lerpf(.0006f, .0010f, d[3]);
            set.add_strand({foot, foot + lean * .4f + up * (.7f * h), foot + lean + up * h}, {w * .7f, w, w * .25f}, 1.3f * d[1] - .75f);
        }
        p.curves.push_back(std::move(set));
        uint32_t id = prototype(std::move(p));
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("moss site", i));
            auto d = draws<4>(r);
            float w = lerpf(.02f, .85f, d[0]), a = d[1] * kTwoPi;
            Side at = side_point(w, a);
            if (at.skin.moss < .30f || at.p.z < terrain(at.p.x, at.p.y) - .01f) continue;
            constexpr float e = .02f;
            Vec3 n = normalize(cross(flank(w + e, a) - flank(w - e, a), flank(w, a + e) - flank(w, a - e)));
            auto st = tinted(r, .55f, 1.25f, .16f);
            out.instances[id].add(orient(at.p, n, d[2] * kTwoPi, Vec3((.5f + .6f * at.skin.moss) * lerpf(.7f, 1.2f, d[3]))), st);
        }
    }

    void build() {
        flanks();
        face();
        splinters();
        bark_slabs();
        forest_floor();
        if (moss_cover > .02f) moss_fur();
        litter();
        AttrBakeOptions bake;
        bake.ao_samples = 20;
        bake.ao_radius = .35f;
        geom_ops::populate_surface_attrs(out, bake);
        std::erase_if(out.instances, [](const InstanceGroup& g) { return !g.count(); });
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        for (auto& p : out.prototypes)
            for (auto& c : p.curves) {
                c.vertices.shrink_to_fit();
                c.indices.shrink_to_fit();
                c.vertex_tints.shrink_to_fit();
                c.vertex_v.shrink_to_fit();
            }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = kPi * sq(radius) * (height * 1.25f + .35f) * lerpf(520, 340, decay) * (1 + .5f * env.moisture);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "weathered_tree_stump";
    out.category = "vegetation.deadwood";
    Stump(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("weathered_tree_stump", "vegetation.deadwood",
                    "Logged conifer stump with flared roots, saw-cut growth rings, drying checks and sloughing bark", generate)
