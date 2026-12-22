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
Vec3 jitter(Rng& r) {
    auto d = draws<3>(r);
    return {2 * d[0] - 1, 2 * d[1] - 1, 2 * d[2] - 1};
}

Mat4 orient(Vec3 base, Vec3 axis, float roll, Vec3 scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale.x, cross(frame.normal, x) * scale.y, frame.normal * scale.z, base);
}

// Linear RGB plus 850 nm reflectance. Char stays dark into the infrared.
constexpr Vec4 char_black{.0150f, .0135f, .0125f, .026f};
constexpr Vec4 char_sheen{.034f, .033f, .033f, .046f};
constexpr Vec4 char_crack{.0055f, .0050f, .0048f, .010f};
constexpr Vec4 scorched_bark{.070f, .040f, .024f, .15f};
constexpr Vec4 bark_edge{.125f, .056f, .028f, .24f};
constexpr Vec4 silver{.268f, .244f, .210f, .41f};
constexpr Vec4 bleached{.355f, .328f, .286f, .50f};
constexpr Vec4 tan_wood{.215f, .150f, .092f, .39f};
constexpr Vec4 torn_wood{.330f, .215f, .115f, .50f};
constexpr Vec4 check_dark{.026f, .021f, .017f, .07f};
constexpr Vec4 ash_white{.330f, .315f, .290f, .37f};
constexpr Vec4 ash_grey{.135f, .126f, .115f, .16f};
constexpr Vec4 baked_soil{.140f, .058f, .028f, .20f};
constexpr Vec4 rim_tone{.094f, .064f, .038f, .149f}; // Matches SierraSoil at the outer rim.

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

struct Cavity {
    float z, angle, half_width, half_height;
};

struct Snag {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId bole = out.register_part("Checked silver bole", "tree.trunk");
    PartId charred = out.register_part("Alligator char", "tree.bark");
    PartId limbs = out.register_part("Broken limbs", "tree.branch");
    PartId twigs = out.register_part("Dead twigs", "tree.twig");
    PartId crown = out.register_part("Shattered top", "tree.deadwood");
    PartId ash = out.register_part("Ash and charred litter", "ground.litter");
    float height, radius, char_height, bleach, bark_left, lee, scar;
    Vec3 noise, lean;
    std::array<Cavity, 6> cavities;
    std::array<float, 7> root_angle;
    std::array<float, 7> root_size;
    MaterialId wood_mat, char_mat, bark_mat, twig_mat, coal_mat;

    Snag(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        auto d = draws<7>(r);
        height = clampf(params.get_float("height", lerpf(17.2f, 21.2f, d[0]) * (1 - .24f * env.wind_damage)), 4, 45);
        radius = .5f * clampf(params.get_float("dbh", height * lerpf(.035f, .041f, d[1])), .12f, 2.2f);
        char_height = height * clampf(params.get_float("char_fraction", lerpf(.25f, .33f, d[2]) + .42f * env.burn_severity), 0, 1.2f);
        bleach = saturate(.28f + .55f * env.weathering + .25f * env.age);
        bark_left = clampf(.60f - .55f * env.age + .10f * env.moisture, .05f, .6f);
        lee = lerpf(-2.4f, -1.2f, d[3]); // Flames climbed highest in the eddy behind the stem.
        scar = lerpf(1.15f, 1.75f, d[4]);
        lean = radial(d[5] * kTwoPi) * (height * lerpf(.012f, .028f, d[6]) * (1 + 2.5f * env.wind_damage));
        noise = r.unit_sphere() * 23;
        for (int i = 0; i < int(cavities.size()); ++i) {
            Rng q(seed.child("cavity", i));
            auto e = draws<3>(q);
            cavities[i] = {height * (.44f + .48f * (i + e[0]) / cavities.size()), .4f + 1.6f * e[1] + (i % 3 == 2 ? 2.4f : 0),
                           lerpf(.032f, .050f, e[2]), lerpf(.055f, .085f, e[2])};
        }
        for (int i = 0; i < int(root_angle.size()); ++i) {
            Rng q(seed.child("root", i));
            auto e = draws<2>(q);
            root_angle[i] = (i + .5f * e[0]) * kTwoPi / root_angle.size();
            root_size[i] = lerpf(.55f, 1.15f, e[1]);
        }
        materials();
        TerrainHint& h = out.terrain_hint;
        h.preferred_camera_dist = height * 1.5f;
        h.preferred_target_z = .46f * height;
        h.slope_deg = 3;
        h.relief_amplitude = 0; // Relief has its own seed, so only the plane can be matched exactly.
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_radius = 0;
        h.grass_density = .22f;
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
            return m;
        };
        auto w = derive(B::WeatheredTimber, "Bleached snag wood", silver, .83f, .22f, 52, {.150f, .140f, .122f});
        w.density_kg_m3 = 410;
        w.combustibility = .8f;
        wood_mat = out.custom_materials.register_material(w);
        auto c = derive(B::PonderosaBarkFissure, "Alligator char", char_black, .74f, .50f, 58, {.020f, .019f, .018f});
        c.roughness_variation = .2f;
        c.density_kg_m3 = 280;
        c.combustibility = .5f;
        c.moisture_darkening = .15f;
        char_mat = out.custom_materials.register_material(c);
        bark_mat = out.custom_materials.register_material(
            derive(B::PonderosaBarkOuter, "Scorched bark", scorched_bark, .93f, .50f, 60, {.030f, .025f, .021f}));
        twig_mat = out.custom_materials.register_material(
            derive(B::WeatheredTimber, "Dead twig wood", {.180f, .160f, .134f, .33f}, .85f, .1f, 80, {.10f, .09f, .08f}));
        coal_mat = out.custom_materials.register_material(
            derive(B::LimeMortar, "Charcoal", char_black, .66f, .25f, 70, {.020f, .019f, .018f}));
    }

    float terrain(float x, float y) const {
        return std::tan(deg_to_rad(out.terrain_hint.slope_deg)) * (.8f * x + .6f * y);
    }
    Vec3 axis_point(float z) const {
        float t = std::max(0.f, z) / height;
        Vec3 side = cross(up, normalize(lean));
        return up * z + lean * (t * (.55f + .45f * t)) + side * (radius * (.45f * std::sin(4.3f * t) + .16f * std::sin(11 * t + noise.x)) * t);
    }
    float stem_radius(float z) const {
        float t = std::max(0.f, z) / (height * 1.42f);
        return radius * std::pow(std::max(.02f, 1 - t), .82f);
    }
    // The top failed in tall slivers standing on one side of the stem.
    float break_height(float angle) const {
        Vec3 q = noise + radial(angle) * 1.15f;
        float slab = gradient_noise(q), sliver = gradient_noise(q * 4.2f), fibre = gradient_noise(q * 13);
        float spire = std::exp(-sq(wrap(angle - lee - 1.9f) / .62f));
        return height + radius * (1.9f * spire + 2.4f * slab + 1.9f * std::max(-.15f, sliver) + .8f * std::max(0.f, fibre));
    }
    float char_line(float angle) const {
        Vec3 ring = radial(angle);
        float tongue = fbm(noise + ring * 2.1f, 3), lick = std::max(0.f, gradient_noise(noise + ring * 5.5f + Vec3(3)));
        return char_height * (1 + .34f * std::cos(angle - lee) + 1.05f * tongue + .75f * lick);
    }

    struct Skin {
        float relief;
        Vec4 color;
        MaterialId mat;
    };
    Skin skin(float z, float angle) const {
        Skin s{};
        Vec3 ring = radial(angle);
        float r = stem_radius(z), arc = r + .35f * radius;
        Vec3 q = noise + ring * arc + up * z;
        float broad = fbm(q * Vec3{1.6f, 1.6f, .55f}, 4), mid = fbm(q * Vec3{7, 7, 3.5f}, 3), fine = fbm(q * 29, 3);

        // Spiral grain: checks run up the stem while drifting around it.
        float turn = angle + .17f * z / std::max(.2f, r * 3);
        Vec3 spiral = noise + radial(turn) * arc;
        float grain = gradient_noise(spiral * 46 + up * (z * 1.5f)), rib = gradient_noise(spiral * 15 + up * (z * .8f));
        float split = std::abs(gradient_noise(spiral * 9.5f + up * (z * .33f)));
        float open = smoothstep(-.30f, .12f, gradient_noise(spiral * 3.1f + up * (z * .5f) + Vec3(7)));
        float check = (1 - smoothstep(0, .070f, split)) * open;
        float hair = 1 - smoothstep(0, .12f, std::abs(gradient_noise(spiral * 27 + up * (z * .8f))));
        s.relief = .007f * rib + .0025f * grain - .040f * check * std::min(1.f, r / .16f) - .004f * hair + .012f * broad;
        float sun = saturate(bleach + .55f * broad + .10f * std::sin(angle + 1));
        s.color = mix(tan_wood, mix(silver, bleached, smoothstep(.55f, 1.1f, sun)), smoothstep(.15f, .55f, sun));
        s.color = s.color * (1 + .26f * rib + .38f * grain);
        float streak = smoothstep(.10f, .40f, gradient_noise(spiral * 6 + up * (z * .28f) + Vec3(11)) + .4f * broad);
        s.color = mix(s.color, {.070f, .062f, .054f, .17f}, .62f * streak);
        s.color = mix(s.color, check_dark, saturate(.94f * check + .38f * hair));
        s.mat = wood_mat;

        // Remnant scorched bark clings above the flame line and thins out upwards.
        float line = char_line(angle), above = z - line;
        float cling = bark_left - .62f - .16f * std::max(0.f, above) / std::max(1.f, height * .05f) + 1.45f * fbm(noise + ring * 1.5f + up * (z * .75f) + Vec3(17), 4);
        cling = std::max(cling, lerpf(.22f + .9f * mid, -1, smoothstep(-.6f, .8f, above + 1.5f * mid)));
        if (cling > 0) {
            float furrow = std::abs(gradient_noise(noise + ring * (arc * 17) + up * (z * 2.7f)));
            float ridge = smoothstep(.03f, .17f, furrow) * (.6f + .4f * smoothstep(.01f, .07f, std::abs(gradient_noise(q * Vec3{8, 8, 13}))));
            float curl = 1 - smoothstep(0, .13f, cling);
            s.relief = lerpf(s.relief, radius * (.030f + .055f * ridge + .030f * curl + .02f * mid), smoothstep(0, .03f, cling));
            Vec4 c = mix(char_crack, scorched_bark * (1 + .8f * mid + .6f * fine), ridge);
            c = mix(bark_edge * (1 + fine), c, smoothstep(.005f, .06f, cling));
            s.color = mix(s.color, c, smoothstep(0, .02f, cling));
            s.mat = bark_mat;
        }

        float burnt = smoothstep(.55f, -.35f, above + 1.7f * mid + .9f * fine);
        if (burnt > 0) {
            // Shrinkage cracks cut the char into raised rectangular scales.
            Vec3 cell_pos = noise + ring * (arc * 12.5f) + up * (z * 8.6f) + Vec3(.45f * mid);
            Vec2 cell = worley_noise(cell_pos);
            float gap = cell.y - cell.x;
            float scale = smoothstep(.03f, .13f, gap);
            Vec2 small = worley_noise(cell_pos * 2.9f);
            float craze = smoothstep(.02f, .13f, small.y - small.x);
            float fallen = smoothstep(.13f, .22f, fbm(q * Vec3{2.6f, 2.6f, 1.5f} + Vec3(5), 4)); // Scales already shed.
            float relief = radius * (.020f + .085f * scale + .018f * craze * scale + .03f * mid) * (1 - .85f * fallen);
            relief -= fallen * (.030f * check + .008f * hair);
            s.relief = lerpf(s.relief, relief, burnt);
            Vec4 c = mix(char_crack, mix(char_black, char_sheen, saturate(.35f + 1.3f * fine + .5f * craze)), scale * (.55f + .45f * craze));
            c = mix(c, ash_grey, .34f * smoothstep(.12f, .40f, fbm(q * 5.5f + Vec3(2), 3)) * scale);
            Vec4 bared = mix({.030f, .025f, .021f, .055f}, {.085f, .066f, .050f, .15f}, saturate(.4f + rib + bleach * .3f));
            c = mix(c, mix(bared, char_crack, check), fallen);
            // Smoke staining feathers out above the solid char.
            s.color = mix(s.color, c, burnt);
            if (burnt > .4f) s.mat = char_mat;
        }
        float soot = .72f * smoothstep(2.2f, .2f, above + 1.2f * mid) * (1 - burnt);
        s.color = mix(s.color, s.color * .16f, soot);
        return s;
    }

    Vec3 surface(float z, float angle, float relief, float* hollow = nullptr) const {
        float r = stem_radius(z);
        float low = std::exp(-std::max(0.f, z + .1f) / (.75f * radius / .35f));
        float flare = .24f * low;
        for (size_t i = 0; i < root_angle.size(); ++i) {
            float off = wrap(angle - root_angle[i]) / .30f;
            flare += root_size[i] * std::exp(-off * off) * (.24f * low + .85f * std::exp(-std::max(0.f, z + .22f) / (.24f * radius / .35f)));
        }
        r = r + radius * flare + relief;
        // Fire-scarred cat face: a tapered hollow with rolled callus lips.
        float top = 6.6f * radius, lift = saturate(z / top);
        float half = .74f * std::pow(1 - lift, .62f) + .001f;
        float off = std::abs(wrap(angle - scar - .10f * std::sin(5 * lift))) / half;
        float depth = z < top ? 1 - smoothstep(.62f, 1.f, off) : 0;
        r -= depth * radius * .56f * std::pow(1 - lift, .45f);
        if (z < top) r += radius * .11f * std::exp(-sq((off - 1.14f) / .16f)) * (1 - lift);
        if (hollow) *hollow = depth;
        for (auto& c : cavities) {
            float da = wrap(angle - c.angle) * stem_radius(z) / c.half_width, dz = (z - c.z) / c.half_height;
            float hole = 1 - smoothstep(.75f, 1.05f, std::hypot(da, dz));
            r -= hole * std::min(.09f, .7f * stem_radius(z));
            if (hollow) *hollow = std::max(*hollow, hole);
        }
        return axis_point(z) + radial(angle) * r;
    }

    void stem() {
        const float foot = -.45f;
        out.meshes.push_back(sheet("Standing bole", 640, 220, true, bole, [&](float s, float t) {
            float angle = -t * kTwoPi;
            float z = lerpf(foot, break_height(angle), std::pow(s, 1.18f));
            Skin k = skin(z, angle);
            float hollow = 0;
            Vert v;
            v.p = surface(z, angle, k.relief, &hollow);
            v.color = mix(k.color, z < 7 * radius ? char_black * (1 + 1.2f * gradient_noise(v.p * 30)) : check_dark, .95f * hollow);
            v.material = hollow > .5f && z < 7 * radius ? char_mat : k.mat;
            // Freshly split fibres near the break have not greyed yet.
            float torn = smoothstep(1.3f * radius, 0, break_height(angle) - z) * (1 - .55f * bleach);
            v.color = mix(v.color, torn_wood, .7f * torn);
            v.attrs.moisture = .25f * env.moisture * (1 - smoothstep(0, .5f, z));
            v.attrs.wear = .35f * env.weathering;
            return v;
        }));
        auto& m = out.meshes.back();
        m.face_parts.reserve(m.face_materials.size());
        for (auto id : m.face_materials) m.face_parts.push_back(id == wood_mat ? bole : charred);
        out.meshes.push_back(sheet("Torn heartwood", 24, 220, true, crown, [&](float s, float t) {
            float angle = -t * kTwoPi, rim_z = break_height(angle);
            Vec3 rim = surface(rim_z, angle, skin(rim_z, angle).relief);
            float rho = 1 - .97f * s;
            Vec3 q = noise + radial(angle) * (rho * 3.4f);
            float needle = std::max(0.f, gradient_noise(q * 3.2f)) + .6f * std::max(0.f, gradient_noise(q * 7.5f));
            Vec3 core = axis_point(height - 1.6f * radius);
            Vec3 p = lerp(core, rim, rho);
            p.z = lerpf(rim_z, height - 1.7f * radius, smoothstep(0, .55f, s)) + radius * 2.6f * needle * smoothstep(.04f, .3f, s);
            Vert v;
            v.p = p;
            float fibre = gradient_noise(q * 14);
            v.color = mix(mix(torn_wood, silver, bleach), check_dark, .8f * smoothstep(.1f, .7f, s) * (1 - saturate(1.8f * needle))) * (1 + .6f * fibre);
            v.material = wood_mat;
            return v;
        }));
    }

    // Wedge-shaped slivers, two to ten times taller than the hand-width they broke from.
    void slivers() {
        for (int i = 0; i < 15; ++i) {
            Rng r(seed.child("sliver", i));
            auto d = draws<6>(r);
            float angle = lee + 1.9f + (d[0] - .5f) * (i % 3 ? 2.2f : 6.0f);
            float z = break_height(angle) - radius * lerpf(.4f, 1.8f, d[1]);
            float rr = stem_radius(z) * lerpf(.55f, .98f, d[2]);
            Vec3 foot = axis_point(z) + radial(angle) * rr;
            Vec3 lean_out = normalize(up + radial(angle) * lerpf(-.06f, .26f, d[3]) + cross(up, radial(angle)) * (.16f * d[4] - .08f));
            float len = radius * lerpf(1.0f, 4.2f, sq(d[5])), wide = radius * lerpf(.07f, .22f, d[2]), thin = wide * .32f;
            Vec3 tangent = normalize(cross(lean_out, radial(angle))), face = cross(tangent, lean_out);
            Vec3 key = noise + Vec3(3.7f * i);
            out.meshes.push_back(sheet("Sliver", 16, 10, true, crown, [&](float s, float t) {
                float a = -t * kTwoPi;
                float w = std::pow(1 - s, .8f) * (1 + .35f * gradient_noise(key + Vec3{t * 4, s * 5, 0}));
                Vert v;
                v.p = foot + lean_out * (len * s) + radial(angle) * (.10f * len * s * s) - tangent * (std::cos(a) * wide * w) - face * (std::sin(a) * thin * w);
                float fibre = gradient_noise(key + Vec3{std::cos(a) * 5, std::sin(a) * 5, s * 2});
                v.color = mix(torn_wood, silver, saturate(bleach + fibre)) * (1 + .6f * fibre);
                v.material = wood_mat;
                return v;
            }));
        }
    }

    // Sweep one dead limb. burn drives colour from silver to charcoal.
    void limb(Seed key, const std::vector<Vec3>& path, float r0, float r1, float burn, PartId part, int sides) {
        Vec3 shift = noise + Rng(key).unit_sphere() * 9;
        int spans = int(path.size()) - 1;
        out.meshes.push_back(sheet("Limb", spans * 3 + 2, sides, true, part, [&](float s, float t) {
            float close = 1 - smoothstep(.955f, 1.f, s);
            float u = std::min(1.f, s / .965f) * spans;
            int i = std::min(spans - 1, int(u));
            float f = u - i;
            Vec3 a = path[std::max(0, i - 1)], b = path[i], c = path[i + 1], e = path[std::min(spans, i + 2)];
            Vec3 p = (b * 2 + (c - a) * f + (a * 2 - b * 5 + c * 4 - e) * (f * f) + (b * 3 - a - c * 3 + e) * (f * f * f)) * .5f;
            Vec3 dir = normalize(c - a + (e - b) * f);
            Basis frame = Basis::from_normal(dir);
            float ang = -t * kTwoPi;
            Vec3 side = frame.to_world(radial(ang));
            Vec3 q = shift + side * 1.3f + dir * (u * .4f);
            float fibre = gradient_noise(q * 6), knot = gradient_noise(q * 1.7f);
            float split = 1 - smoothstep(0, .10f, std::abs(gradient_noise(q * 2.6f + Vec3(5))));
            float r = lerpf(r0, r1, std::pow(u / spans, .85f)) * (1 + .16f * knot + .10f * fibre - .22f * split * (1 - .5f * burn));
            Vert v;
            v.p = p + side * (r * std::max(.03f, close)) + dir * ((1 - close) * r * (.30f + 2.6f * std::max(0.f, fibre)));
            Vec4 wood = mix(mix(tan_wood, silver, saturate(bleach + .2f + knot)), check_dark, .75f * split) * (1 + .45f * fibre);
            float b_local = saturate(burn * 1.5f + .5f * knot - .1f);
            v.color = mix(wood, mix(char_black, char_sheen, saturate(.5f + fibre)), b_local);
            v.material = b_local > .5f ? coal_mat : wood_mat;
            return v;
        }));
    }

    void branches() {
        CurveSet fine;
        fine.name = "Dead twigs";
        fine.type = Type::RoundBSpline;
        fine.material = twig_mat;
        fine.part = twigs;
        float z = .17f * height;
        int whorl = 0;
        while (z < height - 1.2f * radius) {
            Rng w(seed.child("whorl", whorl));
            auto g = draws<3>(w);
            int count = 2 + int(3.2f * g[0]);
            for (int i = 0; i < count; ++i) {
                Seed key = seed.child("limb", whorl * 10 + i);
                Rng r(key);
                auto d = draws<8>(r);
                float level = z / height;
                float angle = whorl * golden_angle + i * kTwoPi / count + .7f * (d[0] - .5f);
                float at = z + .22f * (d[1] - .5f);
                float burn = smoothstep(1.4f, -.8f, at - char_line(angle));
                float reach = height * .138f * (.40f + .60f * smoothstep(.12f, .52f, level)) * (1 - .55f * smoothstep(.58f, 1.f, level));
                // Few limbs survive whole; most snapped off somewhere along their length.
                float kept = d[2] < .38f ? lerpf(.06f, .25f, d[3]) : lerpf(.35f, 1.12f, d[3]);
                kept *= (1 - .80f * burn) * (1 - .55f * env.wind_damage * d[4]);
                float len = std::max(.07f, reach * kept), r0 = stem_radius(at) * lerpf(.13f, .24f, d[5]) + .008f;
                Vec3 out_dir = radial(angle), across = cross(up, out_dir);
                float pitch = lerpf(-.50f, .42f, level) + .34f * (d[6] - .5f) - .22f * env.snow_load, sweep = .6f * (d[7] - .5f);
                int steps = std::clamp(int(3 + len * 3), 3, 9);
                std::vector<Vec3> path{axis_point(at) + out_dir * (stem_radius(at) * .55f)};
                Vec3 p = axis_point(at) + out_dir * (stem_radius(at) * 1.02f);
                path.push_back(p);
                std::vector<Vec3> dirs;
                for (int k = 1; k <= steps; ++k) {
                    float t = float(k) / steps;
                    Vec3 dir = normalize(out_dir + across * (sweep * t) + up * (pitch - .35f * t + .75f * t * t) + jitter(r) * .20f);
                    p += dir * (len / steps);
                    path.push_back(p);
                    dirs.push_back(dir);
                }
                float r1 = lerpf(r0, .006f, saturate(kept * .85f));
                limb(key.child("skin"), path, r0 * 1.25f, r1, burn, limbs, r0 > .03f ? 12 : 9);
                if (len < .35f) continue;
                int shoots = int(len * lerpf(3.2f, 6.5f, d[4]) * (1 - .5f * env.wind_damage));
                for (int k = 0; k < shoots; ++k) {
                    Rng q(key.child("shoot", k));
                    auto e = draws<6>(q);
                    float t = lerpf(.22f, 1.f, (k + e[0]) / shoots) * (steps - .001f);
                    int j = int(t);
                    Vec3 base = lerp(path[j + 1], path[j + 2], t - j), along = dirs[j];
                    Vec3 side = normalize(cross(along, up)) * (k % 2 ? 1.f : -1.f);
                    Vec3 dir = normalize(along * lerpf(.35f, 1.0f, e[1]) + side + up * lerpf(-.45f, .5f, e[2]));
                    float l = lerpf(.10f, .52f, e[3]) * std::min(1.f, .5f + .35f * len), rad = lerpf(.0035f, .0090f, e[4]);
                    if (e[5] < .55f * burn) continue;
                    Vec3 mid = base + dir * (.5f * l) + jitter(q) * (.07f * l), tip = base + dir * l + up * (.12f * l * (e[2] - .3f));
                    float tint = burn > .5f ? -1.f : 1.4f * e[1] - .7f;
                    fine.add_strand({base, mid, tip}, {rad, rad * .72f, rad * .28f}, tint);
                    int forks = 1 + int(3.4f * e[5]);
                    for (int f = 0; f < forks; ++f) {
                        Vec3 bud = lerp(mid, tip, (f + .3f) / forks);
                        Vec3 spur = normalize(dir + cross(dir, up) * (f % 2 ? .9f : -.9f) + jitter(q) * .5f);
                        fine.add_strand({bud, bud + spur * (l * .20f), bud + spur * (l * .38f) + up * (.03f * l)}, {rad * .5f, rad * .38f, rad * .15f}, tint);
                    }
                }
            }
            z += lerpf(.24f, .52f, g[1]) * std::max(.7f, height / 20);
            ++whorl;
        }
        out.curves.push_back(std::move(fine));
    }

    float floor_height(float x, float y) const {
        Vec3 q = noise + Vec3{x, y, 0};
        float gap = std::max(0.f, std::hypot(x, y) - 1.25f * radius);
        return terrain(x, y) + .07f * std::exp(-gap / .30f) + .010f + .030f * fbm(q * 2.2f, 4) + .009f * gradient_noise(q * 15);
    }
    Vec3 on_floor(float angle, float dist, float lift) const {
        Vec3 p = radial(angle) * dist;
        p.z = floor_height(p.x, p.y) + lift;
        return p;
    }

    void ash_bed() {
        const float reach = 3.1f + 1.2f * radius;
        out.meshes.push_back(sheet("Ash bed", 170, 170, false, ash, [&](float s, float t) {
            float x = reach * (2 * s - 1), y = reach * (2 * t - 1), dist = std::hypot(x, y);
            Vec3 q = noise + Vec3{x, y, 0};
            float fade = 1 - smoothstep(.34f, .95f, dist / reach + .42f * fbm(q * 1.1f, 4));
            float mottle = fbm(q * 3.4f, 4), speck = gradient_noise(q * 31), crumb = gradient_noise(q * 62);
            Vec4 c = mix({.024f, .020f, .017f, .040f}, {.052f, .041f, .031f, .080f}, saturate(.45f + 1.5f * mottle)) * (1 + .5f * speck);
            float hot = smoothstep(.10f, .30f, fbm(q * 1.5f + Vec3(4), 4) + .16f * std::exp(-sq((dist - 2.2f * radius) / .7f)));
            c = mix(c, baked_soil * (1 + .4f * speck), .65f * hot);
            // Complete combustion of small logs leaves pale ash in their outline.
            float white = smoothstep(.13f, .30f, fbm(q * Vec3{1.3f, 2.8f, 1} + Vec3(9), 5) + .05f * crumb);
            c = mix(c, mix(ash_grey, ash_white, saturate(.45f + 1.6f * mottle)), .85f * white * (1 - .55f * env.weathering) * (1 - .5f * env.moisture));
            Vert v;
            v.p = {x, y, lerpf(terrain(x, y) - .012f, floor_height(x, y), fade)};
            v.color = mix(rim_tone, c, fade);
            v.material = mat_id(B::SierraSoil);
            return v;
        }));
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    void debris() {
        // The lost crown lies broken where it landed.
        Rng r(seed.child("fallen top"));
        auto d = draws<4>(r);
        float bearing = lee + 1.9f + .5f * (d[0] - .5f), r0 = stem_radius(height) * .92f;
        Vec3 a = on_floor(bearing, 1.05f + 1.6f * radius, .62f * r0), dir = radial(bearing + lerpf(1.7f, 2.3f, d[1]));
        std::vector<Vec3> path;
        for (int i = 0; i <= 8; ++i) {
            Vec3 p = a + dir * ((i - 3) * .33f) + cross(up, dir) * (.05f * std::sin(i * 1.3f + d[2] * 6));
            p.z = floor_height(p.x, p.y) + r0 * lerpf(.62f, .40f, i / 8.f);
            path.push_back(p);
        }
        limb(seed.child("fallen top skin"), path, r0, r0 * .55f, .12f, crown, 34);
        for (int i = 0; i < 26; ++i) {
            Seed key = seed.child("fallen limb", i);
            Rng q(key);
            auto e = draws<7>(q);
            float len = lerpf(.30f, 1.5f, sq(e[0])), rad = lerpf(.010f, .038f, e[1]);
            Vec3 p = on_floor(e[2] * kTwoPi, 1.6f * radius + 2.3f * e[3], 0), along = radial(e[4] * kTwoPi);
            std::vector<Vec3> line;
            for (int k = 0; k <= 4; ++k) {
                Vec3 c = p + along * (len * (k / 4.f - .5f)) + cross(up, along) * (.06f * len * std::sin(2.1f * k + 6 * e[5]));
                c.z = floor_height(c.x, c.y) + .75f * rad;
                line.push_back(c);
            }
            if (std::any_of(line.begin(), line.end(), [&](Vec3 c) { return std::hypot(c.x, c.y) < 1.45f * radius; })) continue;
            limb(key.child("skin"), line, rad, rad * .45f, e[6] < .7f ? 1.f : .1f, ash, 9);
        }
        // Shed char scales and lumps of charcoal.
        std::array<uint32_t, 4> coals;
        for (int k = 0; k < 4; ++k) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 11;
            o.fracture_strength = .46f;
            o.material = k == 3 ? bark_mat : coal_mat;
            o.part = ash;
            Prototype p;
            p.name = "Char fragment " + std::to_string(k);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("coal", k), {1, .62f, k < 2 ? .55f : .20f}, o));
            p.meshes.back().uvs.clear();
            p.meshes.back().tangents.clear();
            coals[k] = prototype(std::move(p));
        }
        for (int i = 0; i < 1500; ++i) {
            Rng q(seed.child("coal site", i));
            auto e = draws<7>(q);
            float size = lerpf(.005f, .055f, std::pow(e[0], 4.f)), yaw = e[1] * kTwoPi;
            Vec3 p = on_floor(e[2] * kTwoPi, 1.3f * radius + 2.5f * std::pow(e[3], 1.35f), .12f * size);
            InstanceState st;
            st.tint_scale = Vec3(lerpf(.6f, 1.9f, e[4]));
            out.instances[coals[i % 4]].add(orient(p, normalize(up + radial(yaw) * (.7f * e[5])), yaw * 3, Vec3(size)), st);
        }
        // Bark plates sloughed off the upper stem.
        for (int i = 0; i < 12; ++i) {
            Rng q(seed.child("plate", i));
            auto e = draws<6>(q);
            float len = lerpf(.16f, .52f, e[0]), width = lerpf(.07f, .16f, e[1]), bend = lerpf(.4f, .9f, e[2]);
            Vec3 at = on_floor(e[3] * kTwoPi, 1.7f * radius + 1.5f * e[4], .008f), shift = q.unit_sphere() * 13;
            Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(e[5] * kTwoPi) * Mat4::rotation_x(.3f * (e[1] - .5f));
            for (int face = 0; face < 2; ++face)
                out.meshes.push_back(sheet("Shed bark plate", 26, 16, false, ash, [&](float s, float t) {
                    float b = face ? 1 - t : t, u = 2 * s - 1, w = 2 * b - 1;
                    Vec3 g = shift + Vec3{u * len * 4, w * width * 9, 0};
                    float ragged = 1 + .26f * gradient_noise(g * 1.6f) + .12f * gradient_noise(g * 5);
                    float rim = 1 - smoothstep(.9f, 1.f, std::max(std::abs(u), std::abs(w)));
                    float ridge = smoothstep(.03f, .17f, std::abs(gradient_noise(shift + Vec3{u * len * 3, w * width * 13, 1})));
                    float rr = .5f * width / bend * ragged + (face ? 0 : rim * (.010f + .016f * ridge)), a = w * bend;
                    Vert v;
                    v.p = xf.transform_point({u * len * .5f * ragged, rr * std::sin(a), rr * std::cos(a) - .5f * width / bend * std::cos(bend)});
                    v.color = face ? bark_edge * (1 + gradient_noise(g * 3)) : mix(char_crack, mix(char_black, scorched_bark, saturate(.4f + gradient_noise(g))), ridge);
                    v.material = bark_mat;
                    return v;
                }));
        }
        CurveSet sticks;
        sticks.name = "Charred twigs";
        sticks.type = Type::RoundBSpline;
        sticks.material = coal_mat;
        sticks.part = ash;
        for (int i = 0; i < 240; ++i) {
            Rng q(seed.child("stick", i));
            auto e = draws<6>(q);
            Vec3 p = on_floor(e[0] * kTwoPi, 1.6f * radius + 2.5f * e[1], .004f), along = radial(e[2] * kTwoPi);
            float len = lerpf(.05f, .34f, sq(e[3])), w = lerpf(.0018f, .0065f, sq(e[4]));
            Vec3 m = p + along * (.5f * len) + cross(up, along) * (.2f * len * (e[5] - .5f)), c = p + along * len;
            m.z = floor_height(m.x, m.y) + .012f;
            c.z = floor_height(c.x, c.y) + .004f;
            sticks.add_strand({p, m, c}, {w, w * .8f, w * .4f}, 1.8f * e[5] - .9f);
        }
        out.curves.push_back(std::move(sticks));
    }

    // Collapse the per-limb sheets of one part into a single buffer.
    void merge(PartId part, const char* name) {
        Mesh all;
        all.name = name;
        all.default_part = part;
        all.default_material = wood_mat;
        std::erase_if(out.meshes, [&](Mesh& m) {
            if (m.default_part != part || m.positions.size() > 20000) return false;
            uint32_t base = all.positions.size();
            all.positions.insert(all.positions.end(), m.positions.begin(), m.positions.end());
            all.normals.insert(all.normals.end(), m.normals.begin(), m.normals.end());
            all.attrs.insert(all.attrs.end(), m.attrs.begin(), m.attrs.end());
            all.vertex_albedo.insert(all.vertex_albedo.end(), m.vertex_albedo.begin(), m.vertex_albedo.end());
            all.face_materials.insert(all.face_materials.end(), m.face_materials.begin(), m.face_materials.end());
            for (auto i : m.indices) all.indices.push_back(base + i);
            return true;
        });
        all.positions.shrink_to_fit();
        all.normals.shrink_to_fit();
        all.attrs.shrink_to_fit();
        all.vertex_albedo.shrink_to_fit();
        all.face_materials.shrink_to_fit();
        all.indices.shrink_to_fit();
        out.meshes.push_back(std::move(all));
    }

    void build() {
        stem();
        slivers();
        branches();
        debris();
        merge(limbs, "Broken limbs");
        merge(ash, "Charred windfall");
        merge(crown, "Shattered top");
        ash_bed();
        AttrBakeOptions bake;
        bake.ao_samples = 20;
        bake.ao_radius = .4f;
        geom_ops::populate_surface_attrs(out, bake);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        for (auto& c : out.curves) {
            c.vertices.shrink_to_fit();
            c.indices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        float top = stem_radius(height);
        out.estimated_mass_kg = kPi * height * (sq(radius) + radius * top + sq(top)) / 3 * 400 * (1.12f + .3f * env.moisture);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "wildfire_burned_snag";
    out.category = "vegetation.deadwood";
    Snag(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("wildfire_burned_snag", "vegetation.deadwood",
                    "Fire-killed standing conifer with alligator-charred base, bleached checked bole and snapped top", generate)
