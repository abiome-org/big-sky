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

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet set;
    set.name = name;
    set.type = type;
    set.material = material;
    set.part = part;
    return set;
}

// Linear RGB plus 850 nm reflectance.
constexpr Vec4 silver{.232f, .208f, .176f, .37f};
constexpr Vec4 sapwood_brown{.150f, .098f, .058f, .31f};
constexpr Vec4 check_dark{.030f, .022f, .016f, .085f};
constexpr Vec4 cube_rot{.128f, .049f, .018f, .27f};
constexpr Vec4 bark_ridge{.092f, .059f, .038f, .20f};
constexpr Vec4 bark_inner{.118f, .049f, .024f, .23f};
constexpr Vec4 bark_furrow{.028f, .018f, .012f, .080f};
constexpr Vec4 moss_deep{.017f, .030f, .006f, .24f};
constexpr Vec4 moss_bright{.052f, .084f, .013f, .44f};
constexpr Vec4 lichen_grey{.215f, .245f, .190f, .42f};
constexpr Vec4 humus{.040f, .025f, .015f, .085f};
constexpr Vec4 duff_tone{.098f, .053f, .026f, .19f};
constexpr Vec4 rim_tone{.115f, .059f, .025f, .185f}; // Matches PineDuffLitter at the outer rim.

struct Vert {
    Vec3 p;
    Vec4 color;
    SurfaceAttrs attrs{};
    MaterialId material = 0;
};

// Rectangular vertex sheet. eval(s, t) runs over the unit square and dP/ds x dP/dt
// points out of the solid.
template <class Eval> Mesh sheet(const char* name, int ns, int nt, PartId part, Eval eval) {
    Mesh m;
    m.name = name;
    m.default_part = part;
    std::vector<MaterialId> mats;
    size_t count = size_t(ns + 1) * (nt + 1);
    m.positions.reserve(count);
    m.attrs.reserve(count);
    m.vertex_albedo.reserve(count);
    mats.reserve(count);
    for (int i = 0; i <= ns; ++i)
        for (int j = 0; j <= nt; ++j) {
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
            uint32_t a = i * (nt + 1) + j, b = a + nt + 1, c = b + 1, d = a + 1;
            if ((i + j) % 2) m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            else m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
            m.face_materials.insert(m.face_materials.end(), {mats[a], mats[c]});
        }
    m.default_material = mats.front();
    geom_ops::compute_normals(m);
    return m;
}

// State of the bole surface at one point: which tissue is exposed there, and
// how far it stands off the smooth stem radius.
struct Skin {
    float bark = 0, moss = 0, rot = 0, relief = 0;
    Vec4 color;
};

struct NurseLog {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId wood = out.register_part("Checked heartwood", "tree.deadwood");
    PartId bark = out.register_part("Sloughing bark", "tree.bark");
    PartId moss = out.register_part("Feather moss", "vegetation.moss");
    PartId fungi = out.register_part("Bracket fungi", "vegetation.fungus");
    PartId sprout = out.register_part("Hemlock seedlings", "tree.foliage");
    PartId fern = out.register_part("Sword ferns", "vegetation.fern");
    PartId duff = out.register_part("Forest duff", "ground.litter");
    float half_length, butt, tip, decay, wet, moss_cover, bark_cover, green;
    Vec3 noise;
    MaterialId wood_mat, rot_mat, bark_mat, moss_mat, tuft_mat, conk_mat, frond_mat, frond_dry_mat, needle_mat;

    NurseLog(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        Rng r(seed.child("habit"));
        auto d = draws<4>(r);
        half_length = .5f * clampf(params.get_float("length", lerpf(9.5f, 10.5f, d[0])), 3, 24);
        butt = .5f * clampf(params.get_float("diameter", lerpf(.94f, 1.06f, d[1])), .3f, 2.4f);
        tip = butt * lerpf(.60f, .68f, d[2]);
        decay = clampf(.22f + .72f * env.age, 0, 1);
        wet = env.moisture;
        float alive = 1 - smoothstep(.08f, .5f, env.burn_severity);
        moss_cover = saturate(params.get_float("moss", .27f + .30f * env.age + .34f * wet)) * alive;
        bark_cover = clampf(1.02f - .62f * decay - .18f * env.weathering, .12f, .95f);
        green = alive * (1 - .35f * smoothstep(.66f, .9f, env.season));
        noise = r.unit_sphere() * 23;

        auto derive = [&](B base, const char* name, Vec4 c, float rough, float bump, float scale, Vec3 stain) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = stain;
            m.coat_roughness = .72f; // Damp wood and bark scatter; they never form a film.
            return m;
        };
        // ForestDuff relief is drawn out along X, which here is the grain of the bole.
        auto w = derive(B::PineDuffLitter, "Silvered heartwood", silver, .84f, .30f, 46, {.105f, .094f, .076f});
        w.density_kg_m3 = 310;
        w.combustibility = .78f;
        wood_mat = out.custom_materials.register_material(w);
        auto rot = derive(B::SierraSoil, "Cubical brown rot", cube_rot, .95f, .42f, 34, {.052f, .024f, .012f});
        rot.density_kg_m3 = 170;
        rot.combustibility = .85f;
        rot_mat = out.custom_materials.register_material(rot);
        auto b = derive(B::PineDuffLitter, "Loose furrowed bark", bark_ridge, .93f, .46f, 62, {.038f, .034f, .022f});
        b.density_kg_m3 = 330;
        bark_mat = out.custom_materials.register_material(b);
        auto mm = derive(B::MossLichen, "Moss cushion", moss_bright, .97f, .55f, 150, {.026f, .034f, .010f});
        moss_mat = out.custom_materials.register_material(mm);
        auto conk = derive(B::LimeMortar, "Conk crust", {.12f, .09f, .06f, .3f}, .62f, .12f, 90, {.07f, .055f, .035f});
        conk.density_kg_m3 = 420;
        conk.moisture_darkening = .2f;
        conk_mat = out.custom_materials.register_material(conk);

        auto leaf = [&](const char* name, Vec4 c, Vec4 t, float coat) {
            auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleLive));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
            m.transmittance = Spectrum12::from_rgb_and_nir(t.xyz(), t.w);
            m.coat_weight = coat;
            m.roughness = coat > .1f ? .44f : .85f;
            m.coat_roughness = coat > .1f ? .28f : .8f;
            m.bump_scale = 190;
            return out.custom_materials.register_material(m);
        };
        tuft_mat = leaf("Moss shoots", {.047f, .078f, .012f, .44f}, {.030f, .055f, .007f, .24f}, .04f);
        frond_mat = leaf("Sword fern pinna", {.030f, .066f, .016f, .50f}, {.022f, .060f, .010f, .36f}, .26f);
        frond_dry_mat = leaf("Dead fern pinna", {.150f, .080f, .032f, .38f}, {.070f, .036f, .012f, .22f}, .02f);
        needle_mat = leaf("Hemlock needle", {.032f, .070f, .017f, .48f}, {.018f, .045f, .008f, .28f}, .28f);

        TerrainHint& h = out.terrain_hint;
        h.preferred_camera_dist = half_length * 2.5f;
        h.preferred_target_z = .34f;
        h.slope_deg = 2;
        h.relief_amplitude = 0; // Relief has its own seed, so only the plane can be matched exactly.
        h.ground_material = mat_id(B::PineDuffLitter);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = 0;
        h.grass_density = .22f;
        h.patch_radius = std::max(16.f, half_length * 2.4f);
    }

    float terrain(float x, float y) const {
        return std::tan(deg_to_rad(out.terrain_hint.slope_deg)) * (.8f * x + .6f * y);
    }
    Vec3 axis_point(float x) const {
        float u = x / half_length;
        Vec3 c{x, .11f * std::sin(1.9f * u + .4f), 0};
        c.z = terrain(c.x, c.y) + radius(x) * (.34f - .09f * decay) + .025f * std::sin(5.1f * u + noise.x);
        return c;
    }
    float radius(float x) const {
        float t = saturate(.5f + .5f * x / half_length);
        return lerpf(butt, tip, t) + butt * .13f * std::exp(-6.5f * t);
    }

    // Longitudinal drying checks follow the zero set of noise stretched along
    // the grain, so they start, fork and pinch out like real splits.
    float checks(float x, float arc, float frequency, float width) const {
        float spiral = arc + .085f * x;
        Vec3 q = noise + Vec3{x * .55f, spiral * frequency, .3f};
        float line = std::abs(gradient_noise(q) + .22f * gradient_noise(q * Vec3{4.6f, 2.1f, 1}));
        float open = smoothstep(-.28f, .22f, gradient_noise(q * Vec3{1.7f, .34f, 1} + Vec3(5.1f)));
        return open * (1 - smoothstep(0, width, line));
    }

    // Flat-topped bark plates in long interlacing ridges, 0 in the furrows.
    static float plates(Vec3 shift, float x, float arc) {
        Vec3 q = shift + Vec3{x * 2.1f, arc * 20, 2};
        q.y += .62f * gradient_noise(Vec3{x * 4.5f, arc * 7, 3} + shift);
        float furrow = std::abs(gradient_noise(q)) + .16f * std::abs(gradient_noise(q * Vec3{2.7f, 2.2f, 1} + Vec3(4)));
        float cross_break = std::abs(gradient_noise(shift + Vec3{x * 9, arc * 4.2f, 6}));
        return smoothstep(.05f, .19f, furrow) * (.55f + .65f * smoothstep(.012f, .06f, cross_break));
    }

    Skin skin(float x, float angle) const {
        Skin s;
        float r = radius(x), arc = angle * r;
        float top = std::cos(angle);
        Vec3 q = noise + Vec3{x, r * std::sin(angle), r * top};
        float broad = fbm(q * 1.15f, 4), mid = fbm(q * 5.2f, 3), fine = fbm(q * 21, 3);

        // Bark hangs on longest along the flanks and rots off the exposed crown.
        float cling = fbm(noise + Vec3{x * .62f, arc * 1.9f, 4}, 4) + .15f * mid;
        s.bark = bark_cover - .52f + .30f * (1 - sq(top)) - .16f * std::max(0.f, top) + 1.35f * cling;
        float rot_zone = fbm(noise + Vec3{x * .75f, arc * 1.5f, 9}, 3) + .34f * decay - .30f;
        s.rot = smoothstep(.02f, .10f, rot_zone) * (1 - smoothstep(-.02f, .03f, s.bark));

        float check = checks(x, arc, 12, .085f), hair = checks(x + 7, arc, 34, .16f);
        float grain = gradient_noise(q * Vec3{2.2f, 58, 58});
        float rib = gradient_noise(q * Vec3{.9f, 15, 15});
        s.relief = .011f * rib + .0030f * grain - .034f * check - .008f * hair + .022f * broad;
        float weathered = saturate(.35f + .65f * env.weathering + .5f * broad);
        s.color = mix(sapwood_brown, silver, weathered);
        s.color = s.color * (1 + .30f * rib + .42f * grain);
        s.color = mix(s.color, check_dark, saturate(.92f * check + .52f * hair));

        if (s.rot > 0) {
            // Brown rot shrinks across all three wood directions and breaks into cubes.
            Vec2 cell = worley_noise(noise + Vec3{x * 17, arc * 24, .5f + .4f * mid});
            float gap = 1 - smoothstep(.03f, .20f, cell.y - cell.x);
            float missing = smoothstep(.12f, .42f, gradient_noise(q * 13));
            s.relief = lerpf(s.relief, -.030f - .024f * gap - .026f * missing, s.rot);
            Vec4 c = cube_rot * (1 + .75f * mid + .45f * fine - .28f * missing);
            s.color = mix(s.color, mix(c, check_dark, .82f * gap), s.rot);
        }
        if (s.bark > 0) {
            float plate = plates(noise, x, arc);
            float edge = smoothstep(0, .022f, s.bark);
            float curl = 1 - smoothstep(0, .17f, s.bark);
            float flake = gradient_noise(q * Vec3{26, 48, 48});
            // Each plate is a stack of papery laminae broken off at different depths.
            float lamina = std::floor(4 * (value_noise(noise + Vec3{x * 13, arc * 31, 7}) + .4f * fine)) / 4;
            float thick = .018f + .027f * plate + .009f * lamina * plate + .010f * mid + .0045f * flake + .015f * curl;
            s.relief = lerpf(s.relief, thick, edge);
            Vec4 c = mix(bark_furrow, bark_ridge * (.72f + .5f * lamina + .55f * mid + .6f * flake + .25f * broad), plate);
            c = mix(c, lichen_grey, .38f * smoothstep(.18f, .42f, fbm(q * 7 + Vec3(3), 3)) * plate);
            s.color = mix(bark_inner * (1 + .6f * fine), c, smoothstep(.006f, .05f, s.bark));
        }
        // Moss drapes the rain-fed saddle, thickest where bark still holds water.
        float saddle = .58f * top + .9f * broad + .42f * mid + .16f * saturate(s.bark * 6) - .22f * s.rot;
        s.moss = smoothstep(0, .20f, saddle + 1.05f * moss_cover - 1.02f);
        if (s.moss > 0) {
            float cushion = .5f + .5f * gradient_noise(q * 14), tuft = gradient_noise(q * 47);
            s.relief += s.moss * (.009f + .026f * cushion + .006f * tuft);
            Vec4 c = mix(moss_deep, moss_bright, saturate(.05f + .75f * cushion + .55f * tuft + .3f * top));
            float dry = .30f * (1 - wet) * smoothstep(-.05f, .35f, broad);
            c = mix(c, {.120f, .106f, .030f, .38f}, dry);
            s.color = mix(s.color, c, smoothstep(.12f, .55f, s.moss));
        }
        // Splash and humus stain the wood where it settles into the floor.
        float buried = (1 - smoothstep(-.25f, .38f, top)) * (.55f + .5f * mid);
        s.color = mix(s.color, humus, .72f * saturate(buried) * (1 - .6f * s.moss));
        // Collapsed pocket in the crown of the rotten midsection.
        float pocket = std::exp(-sq((x - .28f * half_length) / .52f) - sq((angle + .25f) / .55f));
        s.relief -= .12f * decay * pocket * (.8f + .7f * mid);
        return s;
    }

    static Vec3 rim_dir(float angle) { return {0, std::sin(angle), std::cos(angle)}; }

    // The stem snapped rather than being sawn: fibres part at different stations.
    float break_line(float angle, int end) const {
        Vec3 q = noise + rim_dir(angle) * Vec3{0, 1.7f, 1.7f} + Vec3(8.f * end);
        float slabs = gradient_noise(q * 1.6f), teeth = gradient_noise(q * 7.5f), spikes = gradient_noise(q * 21);
        return .16f * slabs + .11f * std::max(0.f, teeth) + .06f * std::max(0.f, spikes);
    }

    Vec3 surface(float x, float angle, float relief) const {
        Vec3 dir = rim_dir(angle);
        Vec3 c = axis_point(x);
        // The settled underside spreads slightly under its own weight.
        return c + dir * (radius(x) * (1 + .05f * std::abs(dir.y) * decay) + relief);
    }

    Vert bole_vertex(float s, float t) const {
        float angle = (2 * t - 1) * 2.55f;
        float x0 = -half_length - break_line(angle, 0), x1 = half_length + break_line(angle, 1);
        float x = lerpf(x0, x1, s);
        Skin k = skin(x, angle);
        Vert v;
        v.p = surface(x, angle, k.relief);
        v.color = k.color;
        v.material = k.moss > .34f ? moss_mat : k.bark > .008f ? bark_mat : k.rot > .5f ? rot_mat : wood_mat;
        v.attrs.wear = .5f * env.weathering;
        v.attrs.moisture = .22f * wet * (1 - smoothstep(-.1f, .4f, v.p.z));
        return v;
    }

    void bole() {
        out.meshes.push_back(sheet("Prostrate bole", 560, 300, wood,
                                   [&](float s, float t) { return bole_vertex(s, t); }));
        auto& m = out.meshes.back();
        m.face_parts.reserve(m.face_materials.size());
        for (auto id : m.face_materials) m.face_parts.push_back(id == bark_mat ? bark : id == moss_mat ? moss : wood);
        for (int end = 0; end < 2; ++end) {
            float side = end ? 1 : -1;
            out.meshes.push_back(sheet(end ? "Shattered top" : "Hollow butt", 26, 300, wood, [&](float s, float t) {
                // Traverse the angle in opposite senses so both faces point outwards.
                float angle = (2 * (end ? t : 1 - t) - 1) * 2.55f;
                float x = side * (half_length + break_line(angle, end));
                Skin k = skin(x, angle);
                float rho = 1 - s * .985f;
                Vec3 q = noise + rim_dir(angle) * (rho * 4) + Vec3(5.f * end);
                float hollow = smoothstep(.86f, .30f, rho + .22f * gradient_noise(q)) * (end ? .22f : .55f);
                float ring = std::sin(rho * 92 + 3 * gradient_noise(q * .7f));
                float fibre = gradient_noise(rim_dir(angle) * (rho * radius(x) * 62) + noise);
                float recess = hollow + (rho < 1 ? .030f * ring * rho + .075f * std::abs(fibre) : 0);
                Vert v;
                Vec3 rim = surface(x, angle, k.relief), core = axis_point(x);
                v.p = lerp(core, rim, rho);
                v.p.x = x - side * recess * smoothstep(0, .06f, s);
                Vec4 c = mix(sapwood_brown, cube_rot, smoothstep(.95f, .55f, rho));
                c = c * (1 + .28f * ring + .75f * fibre);
                v.color = mix(mix(k.color, c, smoothstep(0, .07f, s)), check_dark, smoothstep(.04f, .42f, recess));
                v.material = rho > .97f ? wood_mat : rot_mat;
                v.attrs.moisture = .4f * wet;
                return v;
            }));
        }
    }

    // Tapered limb remnant with a torn, angled tip.
    void stubs() {
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("stub", i));
            auto d = draws<6>(r);
            float x = half_length * (-.62f + 1.5f * (i + d[0]) / 9);
            float angle = (i % 3 == 0 ? -1 : 1) * lerpf(.15f, 1.35f, d[1]);
            float len = lerpf(.07f, .40f, sq(d[2])), r0 = lerpf(.024f, .052f, d[3]);
            Vec3 foot = surface(x, angle, -.03f);
            Vec3 dir = normalize(rim_dir(angle) + Vec3{lerpf(.15f, .75f, d[4]), 0, 0});
            Basis f = Basis::from_normal(dir);
            Vec3 key = noise + Vec3(3.1f * i);
            out.meshes.push_back(sheet("Branch stub", 22, 28, wood, [&](float s, float t) {
                Vec3 side = f.to_world(radial(t * kTwoPi));
                Vec3 q = key + side * 1.4f;
                float tear = .55f + .45f * smoothstep(-.35f, .4f, gradient_noise(q * 1.3f));
                float h = std::min(s * 1.12f, 1.f), close = 1 - smoothstep(.94f, 1.f, s);
                float fibre = gradient_noise(q * 9 + dir * (h * 2));
                float rad = r0 * (1 + 1.1f * std::exp(-9 * h)) * (1 - .32f * h) * (1 + .20f * fibre);
                Vert v;
                v.p = foot + dir * (h * len * lerpf(1, tear, h)) + side * (rad * std::max(.04f, close));
                v.color = mix(silver * (1 + .7f * fibre), check_dark, .55f * smoothstep(.1f, .4f, -fibre));
                if (close < 1) v.color = sapwood_brown;
                v.material = wood_mat;
                return v;
            }));
        }
    }

    // Loose slab of bark lying concave side down, or propped against the bole.
    void slab(Seed key, Vec3 foot, Mat4 pose, float len, float width) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 17;
        float bend = lerpf(.5f, 1.1f, r.uniform());
        Mat4 xf = Mat4::translation(foot) * pose;
        for (int face = 0; face < 2; ++face) {
            out.meshes.push_back(sheet(face ? "Bark slab, inner face" : "Bark slab", 46, 30, bark, [&](float s, float t) {
                float b = face ? 1 - t : t;
                float u = 2 * s - 1, w = 2 * b - 1;
                Vec3 q = shift + Vec3{u * len * 3, w * width * 6, 0};
                float ragged = 1 + .20f * gradient_noise(q * 1.7f) + .10f * gradient_noise(q * 6);
                float edge = saturate(std::max(std::abs(u), std::abs(w)));
                float rim = 1 - smoothstep(.93f, 1.f, edge);
                float plate = plates(shift, .5f * u * len, .5f * w * width), grit = fbm(q * 4, 3);
                float x = u * len * .5f * ragged, a = w * bend;
                float lift = face ? 0 : rim * (.014f + .020f * plate + .010f * grit);
                float rr = .5f * width / bend * ragged + lift;
                Vec3 local{x, rr * std::sin(a), rr * std::cos(a) - .5f * width / bend * std::cos(bend)};
                local.z += .04f * len * gradient_noise(q * .35f);
                Vert v;
                v.p = xf.transform_point(local);
                Vec4 outer = mix(bark_furrow, bark_ridge * (1 + .9f * grit), plate);
                float mossy = moss_cover * smoothstep(-.05f, .3f, grit + .25f * gradient_noise(q * .6f));
                outer = mix(outer, moss_bright * (.7f + grit), .75f * mossy);
                v.color = face ? bark_inner * (1 + grit) : outer;
                v.material = bark_mat;
                v.attrs.moisture = .3f * wet;
                return v;
            }));
        }
    }

    void sloughed_bark() {
        int count = 7 + int(6 * decay);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("slab", i);
            Rng r(key);
            auto d = draws<7>(r);
            float x = half_length * lerpf(-.88f, .82f, (i + d[0]) / count);
            float side = i % 3 == 1 ? -1 : 1;
            float len = lerpf(.24f, .78f, d[1]), width = lerpf(.12f, .27f, d[2]);
            bool propped = d[3] < .42f;
            float reach = radius(x) * (propped ? 1.10f : 1.22f) + (propped ? 0 : .5f * d[4]);
            Vec3 foot = axis_point(x);
            foot.y += side * reach;
            foot.z = floor_height(foot.x, foot.y) + (propped ? .10f : -.004f);
            float yaw = lerpf(-.45f, .45f, d[5]);
            Mat4 pose = Mat4::rotation_z(yaw) * Mat4::rotation_x(-side * (propped ? lerpf(.75f, 1.15f, d[6]) : .12f));
            slab(key.child("shape"), foot, pose, len, width);
        }
    }

    // Duff banks against the bole and thins into the surrounding mineral soil.
    float berm(float x, float y) const {
        Vec3 c = axis_point(clampf(x, -half_length, half_length));
        float along = std::max(0.f, std::abs(x) - half_length);
        float gap = std::hypot(std::max(0.f, std::abs(y - c.y) - .80f * radius(c.x)), along);
        return .135f * std::exp(-gap / .24f) + .032f * std::exp(-sq(gap / .85f));
    }
    float floor_height(float x, float y) const {
        Vec3 q = noise + Vec3{x, y, 0};
        return terrain(x, y) + berm(x, y) + .030f * fbm(q * 2.3f, 4) + .010f + .012f * gradient_noise(q * 13);
    }

    void forest_floor() {
        float rx = half_length + 1.0f, ry = 2.35f;
        out.meshes.push_back(sheet("Duff bank", 230, 110, duff, [&](float s, float t) {
            float u = 2 * s - 1, w = 2 * t - 1;
            float x = u * rx, y = w * ry;
            Vec3 q = noise + Vec3{x, y, 0};
            float rim = std::pow(std::pow(std::abs(u), 5.f) + std::pow(std::abs(w), 3.f), .3f);
            float fade = 1 - smoothstep(.42f, .98f, rim + .38f * fbm(q * 1.1f, 4));
            float damp = std::exp(-6 * std::max(0.f, .135f - berm(x, y)));
            float mottle = fbm(q * 4.7f, 4), speck = gradient_noise(q * 29);
            Vert v;
            v.p = {x, y, lerpf(terrain(x, y) - .012f, floor_height(x, y), fade)};
            Vec4 c = mix(duff_tone, humus, saturate(.35f + 1.5f * mottle + .25f * damp));
            c = c * (1 + .55f * speck);
            float mossy = moss_cover * smoothstep(.10f, .32f, fbm(q * 1.7f + Vec3(6), 4) + .10f * damp);
            c = mix(c, mix(moss_deep, moss_bright, saturate(.5f + speck)), .9f * mossy);
            v.color = mix(rim_tone, c, fade);
            v.material = mat_id(B::PineDuffLitter);
            v.attrs.moisture = .2f * wet * damp;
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

    Vec3 bole_normal(float x, float angle) const {
        float e = .05f;
        Vec3 dx = surface(x + e, angle, skin(x + e, angle).relief) - surface(x - e, angle, skin(x - e, angle).relief);
        Vec3 da = surface(x, angle + .1f, skin(x, angle + .1f).relief) - surface(x, angle - .1f, skin(x, angle - .1f).relief);
        return normalize(cross(dx, da));
    }

    // Overlapping feather-moss shoots hide the cushion mesh's silhouette.
    void moss_fur() {
        std::array<uint32_t, 3> ids;
        for (int k = 0; k < 3; ++k) {
            Prototype p;
            p.name = "Moss tuft " + std::to_string(k);
            auto set = strands("Shoots", tuft_mat, moss);
            for (int i = 0; i < 460; ++i) {
                Rng r(seed.child("moss shoot", k * 1000 + i));
                Vec2 disk = r.disk() * .052f;
                auto d = draws<4>(r);
                Vec3 foot{disk.x, disk.y, -.006f};
                Vec3 lean = radial(d[0] * kTwoPi) * lerpf(.004f, .015f, d[1]) + Vec3{disk.x, disk.y, 0} * .25f;
                float h = lerpf(.007f, .017f, d[2]) * (1 - 9 * length(disk) * length(disk) / .05f);
                float w = lerpf(.0006f, .0011f, d[3]);
                set.add_strand({foot, foot + lean * .4f + up * (.7f * h), foot + lean + up * h},
                               {w * .7f, w, w * .25f}, 1.3f * d[1] - .75f);
            }
            p.curves.push_back(std::move(set));
            ids[k] = prototype(std::move(p));
        }
        int target = int(6800 * moss_cover);
        for (int i = 0; i < target; ++i) {
            Rng r(seed.child("moss site", i));
            auto d = draws<6>(r);
            Vec3 p, n;
            float grow = 1;
            if (d[0] < .80f) {
                float x = lerpf(-half_length, half_length, d[1]), angle = lerpf(-1.75f, 1.75f, d[2]);
                Skin k = skin(x, angle);
                if (k.moss < .30f) continue;
                grow = .55f + .6f * k.moss;
                p = surface(x, angle, k.relief);
                n = bole_normal(x, angle);
            } else {
                float x = lerpf(-half_length, half_length, d[1]);
                float side = d[2] < .5f ? -1 : 1;
                Vec3 c = axis_point(x);
                p = {x, c.y + side * (radius(x) * .88f + .95f * sq(d[3])), 0};
                if (fbm(noise + p * 1.7f + Vec3(6), 4) < .02f) continue;
                p.z = floor_height(p.x, p.y);
                n = up;
            }
            auto st = tinted(r, .52f, 1.22f, .16f);
            float scale = grow * lerpf(.70f, 1.25f, d[4]);
            out.instances[ids[i % 3]].add(orient(p, n, d[5] * kTwoPi, Vec3(scale)), st);
        }
    }

    // Shelf attached along x = 0 and growing towards +x. rho runs from the
    // attachment out to the margin, then back underneath to the pore layer.
    Prototype conk(int variant) {
        Prototype p;
        p.name = "Bracket " + std::to_string(variant);
        bool turkey_tail = variant >= 3;
        Vec3 shift = Rng(seed.child("conk", variant)).unit_sphere() * 9;
        float thick = turkey_tail ? .035f : .36f;
        p.meshes.push_back(sheet("Shelf", 34, 40, fungi, [&](float s, float t) {
            float a = (t - .5f) * kPi * 1.04f;
            bool upper = s < .62f;
            float rho = upper ? s / .62f : 1 - (s - .62f) / .38f;
            Vec3 dir = radial(a);
            float lobes = 1 + .10f * gradient_noise(shift + dir * 2.1f) + (turkey_tail ? .09f * std::sin(9 * a) : 0);
            float zone = rho * (turkey_tail ? 34 : 21) + gradient_noise(shift + dir * 3) * 1.4f;
            float ridge = std::sin(zone);
            float z = upper ? thick * std::sqrt(std::max(0.f, 1 - std::pow(rho, 2.6f))) + (turkey_tail ? .008f : .024f) * ridge * rho * (1 - rho)
                            : -thick * .42f * (1 - rho) - (turkey_tail ? .004f : .03f);
            if (s > .60f && s < .64f) z = -.01f;
            Vert v;
            v.p = Vec3{dir.x * rho * lobes, dir.y * rho * lobes * 1.18f, z};
            if (turkey_tail) v.p.z += .10f * rho * std::sin(5 * a + shift.x);
            Vec4 crust = mix({.052f, .040f, .032f, .17f}, {.135f, .110f, .086f, .31f}, saturate(.5f + .4f * ridge));
            Vec4 belt{.245f, .060f, .014f, .43f}, margin{.52f, .425f, .275f, .63f};
            if (turkey_tail) {
                crust = mix({.070f, .046f, .032f, .22f}, {.215f, .150f, .090f, .42f}, saturate(.5f + .5f * ridge));
                belt = {.150f, .115f, .088f, .38f};
            }
            v.color = mix(crust, belt, smoothstep(.60f, .76f, rho));
            v.color = mix(v.color, margin, smoothstep(.86f, .96f, rho));
            if (!upper) v.color = {.47f, .385f, .260f, .60f};
            v.material = conk_mat;
            return v;
        }));
        return p;
    }

    void brackets() {
        std::array<uint32_t, 5> ids;
        for (int k = 0; k < 5; ++k) ids[k] = prototype(conk(k));
        int placed = 0;
        for (int i = 0; i < 160 && placed < 17; ++i) {
            Rng r(seed.child("conk site", i));
            auto d = draws<6>(r);
            float x = half_length * lerpf(-.93f, .9f, d[0]);
            float angle = (d[1] < .72f ? 1 : -1) * lerpf(.85f, 1.38f, d[2]);
            Skin k = skin(x, angle);
            if (k.moss > .35f) continue;
            Vec3 dir = rim_dir(angle);
            Vec3 out_dir = normalize(Vec3{lerpf(-.25f, .25f, d[3]), dir.y, 0});
            float size = lerpf(.055f, .155f, sq(d[4]));
            Vec3 p = surface(x, angle, std::min(k.relief, 0.f) - .012f);
            Mat4 frame = Mat4::from_basis(out_dir, cross(up, out_dir), up, p) * Mat4::scale(size);
            auto st = tinted(r, .72f, 1.12f, .07f);
            out.instances[ids[i % 3]].add(frame, st);
            if (d[5] < .4f) {
                Vec3 q = surface(x + size * .6f, angle + .28f, -.01f);
                out.instances[ids[(i + 1) % 3]].add(Mat4::translation(q - p) * frame * Mat4::scale(.62f), st);
            }
            ++placed;
        }
        // Tiered turkey-tail colonies follow the open checks.
        for (int c = 0; c < 6; ++c) {
            Rng r(seed.child("colony", c));
            auto d = draws<2>(r);
            float cx = half_length * lerpf(-.85f, .8f, (c + d[0]) / 6), ca = lerpf(.55f, 1.25f, d[1]) * (c % 4 == 3 ? -1 : 1);
            for (int i = 0; i < 22; ++i) {
                Rng q(seed.child("tier", c * 100 + i));
                auto e = draws<5>(q);
                float x = cx + lerpf(-.27f, .27f, e[0]), angle = ca + lerpf(-.26f, .26f, e[1]);
                Skin k = skin(x, angle);
                if (k.moss > .5f) continue;
                Vec3 dir = rim_dir(angle);
                Vec3 out_dir = normalize(Vec3{lerpf(-.4f, .4f, e[2]), dir.y, .1f});
                Vec3 lift = normalize(cross(out_dir, cross(up, out_dir)));
                Mat4 frame = Mat4::from_basis(out_dir, cross(lift, out_dir), lift, surface(x, angle, k.relief - .006f));
                auto st = tinted(q, .65f, 1.15f, .12f);
                out.instances[ids[3 + i % 2]].add(frame * Mat4::scale(lerpf(.018f, .045f, e[4])), st);
            }
        }
    }

    // Two-ranked flat needles on a drooping leader distinguish young hemlock.
    Prototype seedling(int variant) {
        Prototype p;
        p.name = "Hemlock seedling " + std::to_string(variant);
        auto stem = strands("Stems", mat_id(B::PonderosaBarkOuter), sprout, Type::RoundBSpline);
        auto needles = strands("Needles", needle_mat, sprout);
        Rng r(seed.child("seedling", variant));
        float height = .17f + .13f * variant;
        Vec3 nod = radial(r.uniform() * kTwoPi);
        auto spine = [&](float t) { return up * (height * t) + nod * (height * (.05f * t + .24f * std::pow(t, 5.f))) - up * (.07f * height * std::pow(t, 6.f)); };
        float w = .0016f + .0022f * variant;
        stem.add_strand({spine(-.15f), spine(.25f), spine(.55f), spine(.82f), spine(1)}, {w * 1.4f, w, w * .7f, w * .4f, .0005f});
        auto comb = [&](Seed key, Vec3 a, Vec3 dir, float len) {
            Vec3 side = normalize(cross(dir, up));
            Vec3 tip = a + dir * len - up * (.24f * len);
            Vec3 mid = lerp(a, tip, .5f) + up * (.05f * len);
            stem.add_strand({a, mid, tip}, {.0011f, .0008f, .0004f});
            int n = int(len / .0013f);
            for (int i = 0; i < n; ++i) {
                Rng q(key.child("needle", i));
                auto d = draws<4>(q);
                float t = (i + .6f) / n;
                Vec3 foot = lerp(lerp(a, mid, std::min(1.f, 2 * t)), tip, std::max(0.f, 2 * t - 1));
                Vec3 out_dir = normalize(side * (i % 2 ? 1.f : -1.f) + dir * lerpf(.15f, .65f, d[0]) + up * lerpf(-.1f, .3f, d[1]));
                float l = lerpf(.009f, .019f, d[2]) * (1 - .35f * t);
                needles.add_strand({foot, foot + out_dir * l}, {.0011f, .0007f}, .9f * d[3] - .35f + .5f * t);
            }
        };
        int tiers = 9 + 6 * variant;
        for (int i = 0; i < tiers; ++i) {
            Seed key = seed.child("tier", variant * 100 + i);
            Rng q(key);
            auto d = draws<4>(q);
            float t = .22f + .74f * (i + d[0]) / tiers;
            float a = i * golden_angle + d[1];
            Vec3 dir = normalize(radial(a) + up * lerpf(.05f, .45f, d[2]));
            float len = height * lerpf(.38f, .60f, d[3]) * (1.12f - .82f * t);
            comb(key, spine(t), dir, len);
            Vec3 cross_dir = cross(up, dir);
            for (int k = 1; k <= variant; ++k) {
                Vec3 at = spine(t) + dir * (len * .3f * k) - up * (.03f * len * k);
                comb(key.child("fork", 2 * k), at, normalize(dir + cross_dir * .95f), len * .40f);
                comb(key.child("fork", 2 * k + 1), at, normalize(dir - cross_dir * .95f), len * .36f);
            }
        }
        comb(seed.child("leader", variant), spine(.8f), normalize(spine(1) - spine(.8f)), height * .24f);
        p.curves.push_back(std::move(stem));
        p.curves.push_back(std::move(needles));
        return p;
    }

    void seedlings() {
        if (green < .2f) return;
        std::array<uint32_t, 3> ids;
        for (int k = 0; k < 3; ++k) ids[k] = prototype(seedling(k));
        int count = 9 + int(13 * decay);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("sprout", i));
            auto d = draws<6>(r);
            float x = half_length * lerpf(-.93f, .93f, (i + d[0]) / count), angle = lerpf(-.6f, .6f, d[1]);
            Vec3 p = surface(x, angle, skin(x, angle).relief);
            Vec3 lean = normalize(up + Vec3{lerpf(-.13f, .13f, d[2]), lerpf(-.13f, .13f, d[3]), 0});
            auto st = tinted(r, .82f, 1.22f, .10f);
            int kind = i % 5 == 2 ? 2 : i % 2;
            out.instances[ids[kind]].add(orient(p, lean, d[4] * kTwoPi, Vec3(lerpf(.72f, 1.25f, d[5]))), st);
        }
    }

    // Pinnate frond arching out of +z towards +x. Pinnae are folded along the
    // midvein so grazing light separates the two halves.
    Prototype frond(int variant) {
        Prototype p;
        p.name = "Sword fern frond " + std::to_string(variant);
        bool dead = variant == 3;
        float arch = std::array<float, 4>{1.05f, 1.45f, 1.9f, 2.55f}[variant], start = dead ? .55f : .12f;
        auto rachis = [&](float t) {
            Vec3 q;
            constexpr int steps = 24;
            for (int i = 0; i < steps; ++i) {
                float a = start + arch * t * (i + .5f) / steps;
                q += Vec3{std::sin(a), 0, std::cos(a)} * (t / steps);
            }
            return q;
        };
        auto stalk = strands("Rachis", mat_id(B::PineCone), fern, Type::RoundBSpline);
        std::vector<Vec3> line;
        std::vector<float> widths;
        for (int i = 0; i <= 8; ++i) {
            line.push_back(rachis(i / 8.f));
            widths.push_back(.0052f * (1 - .85f * i / 8.f));
        }
        stalk.add_strand(line, widths, .3f);
        Mesh m;
        m.name = "Pinnae";
        m.default_part = fern;
        m.default_material = dead ? frond_dry_mat : frond_mat;
        m.double_sided = true;
        constexpr int pairs = 44;
        for (int i = 0; i < pairs; ++i) {
            float t = .15f + .85f * i / pairs;
            Vec3 foot = rachis(t), dir = normalize(rachis(t + .01f) - rachis(t - .01f));
            for (int s = -1; s <= 1; s += 2) {
                Rng r(seed.child("pinna", variant * 1000 + 2 * i + (s > 0)));
                auto d = draws<4>(r);
                if (d[3] < (dead ? .16f : .025f)) continue;
                Vec3 side{0, float(s), 0}, face = normalize(cross(dir, side) * float(s));
                float len = .135f * std::pow(std::sin(kPi * std::pow(t, .78f)), .72f) * lerpf(.88f, 1.08f, d[0]) + .006f;
                Vec3 axis = normalize(side + dir * lerpf(.16f, .42f, d[1]) + face * lerpf(-.28f, .12f, d[2]));
                Vec3 across = normalize(dir - axis * dot(dir, axis));
                float w = .0098f * (.45f + .55f * len / .135f);
                uint32_t k = m.positions.size();
                for (int j = 0; j <= 4; ++j) {
                    float u = j / 4.f, taper = w * std::pow(1 - u, .55f) * (j == 0 ? .55f : 1);
                    Vec3 c = foot + axis * (len * u) - face * ((dead ? .035f : .012f) * u * u);
                    m.positions.insert(m.positions.end(), {c - across * taper, c - face * (.22f * w), c + across * taper});
                    SurfaceAttrs a;
                    a.color_jitter = 1.1f * d[0] - .6f + .3f * u;
                    m.attrs.insert(m.attrs.end(), {a, a, a});
                    for (float v : {0.f, .5f, 1.f}) m.uvs.push_back({v, .8f * u});
                }
                for (uint32_t j = 0; j < 4; ++j)
                    for (uint32_t e = 0; e < 2; ++e) {
                        uint32_t a = k + 3 * j + e, b = a + 3;
                        m.indices.insert(m.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
                    }
            }
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(stalk));
        return p;
    }

    void ferns() {
        std::array<uint32_t, 4> ids;
        for (int k = 0; k < 4; ++k) ids[k] = prototype(frond(k));
        int crowns = 5 + int(5 * wet);
        for (int i = 0; i < crowns; ++i) {
            Rng r(seed.child("fern", i));
            auto d = draws<5>(r);
            bool perched = i == 1;
            float x = half_length * lerpf(-.95f, .95f, (i + .2f + .6f * d[0]) / crowns);
            float side = i % 2 ? 1 : -1;
            Vec3 c = axis_point(x);
            c.y += side * (radius(x) + lerpf(.10f, .58f, d[1]));
            c.z = floor_height(c.x, c.y) - .01f;
            float size = lerpf(.44f, .78f, d[2]) * (.62f + .38f * green);
            if (perched) {
                c = surface(x, .25f, skin(x, .25f).relief - .01f);
                size *= .52f;
            }
            int count = 11 + int(10 * d[3]);
            for (int j = 0; j < count; ++j) {
                Rng q(seed.child("frond", i * 100 + j));
                auto e = draws<5>(q);
                float yaw = j * golden_angle + .5f * e[0] + kTwoPi * d[4];
                // The bole blocks fronds on its side, which grow steeper instead.
                float toward = perched ? 0 : std::max(0.f, -side * std::sin(yaw));
                bool dead = e[1] < .10f + .55f * (1 - green);
                int kind = dead ? 3 : toward > .35f ? 0 : int(3 * e[2]);
                float tilt = lerpf(.05f, .62f, e[3]) * (1 - .8f * toward) + .3f * env.snow_load;
                float scale = size * lerpf(.72f, 1.12f, e[4]) * (1 - .3f * toward);
                auto st = tinted(q, .78f, 1.28f, .12f);
                Mat4 xf = Mat4::translation(c + radial(yaw) * .025f) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) *
                          Mat4::scale(scale);
                out.instances[ids[kind]].add(xf, st);
            }
        }
    }

    // Closed hemlock cone: a small egg of overlapped scales.
    Prototype cone() {
        Prototype p;
        p.name = "Seed cone";
        Mesh m;
        m.name = "Scales";
        m.default_material = mat_id(B::PineCone);
        m.default_part = duff;
        for (int i = 0; i < 46; ++i) {
            float t = (i + .5f) / 46;
            Vec3 x = radial(i * golden_angle), y = cross(up, x);
            float bulge = std::sqrt(4 * t * (1 - t)) * .0125f + .001f;
            Vec3 c = up * (.030f * t) + x * (.4f * bulge), end = up * (.030f * t + .007f) + x * bulge;
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(), {c - y * .003f, c + y * .003f, end + y * .0042f, end + up * .0028f, end - y * .0042f});
            m.indices.insert(m.indices.end(), {k, k + 4, k + 3, k, k + 3, k + 1, k + 1, k + 3, k + 2});
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        return p;
    }

    void litter() {
        Prototype mat;
        mat.name = "Shed needles";
        auto fallen = strands("Needles", mat_id(B::PonderosaNeedleDry), duff);
        for (int i = 0; i < 95; ++i) {
            Rng r(seed.child("fallen", i));
            Vec2 xy = r.disk() * .15f;
            auto d = draws<4>(r);
            Vec3 p{xy.x, xy.y, lerpf(-.004f, .010f, d[0])};
            Vec3 dir = radial(d[1] * kTwoPi) * lerpf(.012f, .042f, sq(d[2]));
            fallen.add_strand({p - dir, p + up * .004f, p + dir}, {.0008f, .0008f, .0003f}, 1.5f * d[3] - 1);
        }
        mat.curves.push_back(std::move(fallen));
        uint32_t needles = prototype(std::move(mat)), cones = prototype(cone());
        std::array<uint32_t, 3> crumbs;
        for (int k = 0; k < 3; ++k) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 9;
            o.fracture_strength = .42f;
            o.material = rot_mat;
            o.part = wood;
            Prototype p;
            p.name = "Rot cube " + std::to_string(k);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("cube", k), {1, .72f, .6f}, o));
            p.meshes.back().uvs.clear();
            p.meshes.back().tangents.clear();
            crumbs[k] = prototype(std::move(p));
        }
        auto beside = [&](const std::array<float, 6>& d, float spread) {
            float x = (half_length + .45f) * (2 * d[0] - 1);
            Vec3 c = axis_point(clampf(x, -half_length, half_length));
            float y = c.y + (d[1] < .5f ? -1 : 1) * (.80f * radius(c.x) + spread * std::pow(d[2], 1.6f));
            return Vec3{x, y, floor_height(x, y)};
        };
        for (int i = 0; i < 2300; ++i) {
            Rng r(seed.child("mat", i));
            auto d = draws<6>(r);
            Vec3 p = beside(d, 1.9f);
            if (i % 4 == 0) {
                // Needles also lodge in the moss and bark on top of the bole.
                float x = half_length * (2 * d[0] - 1), angle = lerpf(-.9f, .9f, d[1]);
                p = surface(x, angle, skin(x, angle).relief + .004f);
            }
            auto st = tinted(r, .42f, 1.05f, .12f);
            out.instances[needles].add(orient(p, up, d[3] * kTwoPi, Vec3(lerpf(.6f, 1.15f, d[4]))), st);
        }
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("cone", i));
            auto d = draws<6>(r);
            Vec3 axis = radial(d[3] * kTwoPi) + up * .2f;
            auto st = tinted(r, .5f, 1.1f);
            out.instances[cones].add(orient(beside(d, 1.5f) + up * .006f, axis, d[4] * kTwoPi, Vec3(lerpf(.8f, 1.3f, d[5]))), st);
        }
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("crumb", i));
            auto d = draws<6>(r);
            float size = lerpf(.006f, .034f, std::pow(d[3], 3.f));
            Vec3 p = beside(d, .55f) + up * (.3f * size);
            auto st = tinted(r, .55f, 1.3f);
            float yaw = d[4] * kTwoPi;
            out.instances[crumbs[i % 3]].add(orient(p, normalize(up + radial(yaw) * d[5]), yaw, Vec3(size)), st);
        }
        auto twigs = strands("Windfall twigs", mat_id(B::WeatheredTimber), duff, Type::RoundBSpline);
        for (int i = 0; i < 130; ++i) {
            Rng r(seed.child("twig", i));
            auto d = draws<6>(r);
            auto e = draws<4>(r);
            Vec3 a = beside(d, 1.5f), dir = radial(d[3] * kTwoPi);
            float len = lerpf(.10f, .62f, sq(d[4])), w = lerpf(.0022f, .0085f, sq(d[5]));
            auto on_floor = [&](Vec3 p, float lift) {
                Vec3 c = axis_point(clampf(p.x, -half_length, half_length));
                float inside = radius(c.x) - std::abs(p.y - c.y);
                p.z = floor_height(p.x, p.y) + lift + std::max(0.f, inside);
                return p;
            };
            Vec3 kink = cross(up, dir) * lerpf(-.12f, .12f, e[0]);
            Vec3 b = on_floor(a + (dir * .5f + kink) * len, .010f), c = on_floor(a + dir * len, .004f);
            twigs.add_strand({on_floor(a, .004f), b, c}, {w, w * .8f, w * .3f}, 1.6f * e[1] - 1.1f);
            if (e[2] < .5f) {
                Vec3 f = on_floor(b + (dir + cross(up, dir) * (e[3] < .5f ? .9f : -.9f)) * (len * .3f), .005f);
                twigs.add_strand({b, f}, {w * .5f, w * .2f}, 1.6f * e[1] - 1.1f);
            }
        }
        out.curves.push_back(std::move(twigs));
    }

    void build() {
        bole();
        stubs();
        sloughed_bark();
        forest_floor();
        if (moss_cover > .02f) moss_fur();
        brackets();
        seedlings();
        ferns();
        litter();
        AttrBakeOptions bake;
        bake.ao_samples = 20;
        bake.ao_radius = .45f;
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
        double volume = kPi * 2 * half_length * (sq(butt) + butt * tip + sq(tip)) / 3;
        out.estimated_mass_kg = volume * lerpf(430, 230, decay) * (1 + .8f * wet);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "fallen_nurse_log";
    out.category = "vegetation.deadwood";
    NurseLog(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("fallen_nurse_log", "vegetation.deadwood",
                    "Decaying conifer nurse log with sloughing bark, moss, bracket fungi, ferns and seedlings", generate)
