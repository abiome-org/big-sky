#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;

template <class T> T mix(T a, T b, float t) {
    return a * (1 - t) + b * t;
}

// Accumulates one named mesh. Every primitive is authored in the current frame.
struct Kit {
    Mesh mesh;
    PartId part;
    Mat4 frame{};

    Kit(const char* name, PartId id) : part(id) {
        mesh.name = name;
        mesh.default_part = id;
    }
    void add(Mesh m, const Mat4& xf = {}, float jitter = 0) {
        m.default_part = part;
        geom_ops::append_mesh(mesh, m, frame * xf, jitter);
    }
    void box(Vec3 center, Vec3 size, Mat mat, float bevel = .003f, const Mat4& rot = {}, float jitter = 0) {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(center) * rot, jitter);
    }
    static Mat4 along(Vec3 p, Vec3 q) {
        Basis b = Basis::from_normal(q - p);
        return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
    }
    // Box beam between two points with its section's second axis nearest `side`.
    void beam(Vec3 p, Vec3 q, float w, float h, Mat mat, Vec3 side = {0, 0, 1}, float bevel = .002f) {
        Vec3 x = normalize(q - p), y = normalize(cross(side, x)), z = cross(x, y);
        add(geom_ops::make_beveled_box({length(q - p) * .5f, w * .5f, h * .5f}, bevel, mat, part),
            Mat4::from_basis(x, y, z, (p + q) * .5f));
    }
    void rod(Vec3 p, Vec3 q, float r0, float r1, Mat mat, int n = 12) {
        add(geom_ops::make_cylinder(r0, r1, length(q - p), n, 1, mat, part), along(p, q));
    }
    void tube(const std::vector<Vec3>& path, float r, Mat mat, int n = 10, int steps = 4) {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) {
            float a = kTwoPi * i / n;
            ring.push_back({r * std::cos(a), r * std::sin(a)});
        }
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2(1)});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
    // Revolve (radius, z) points about +Z. Corners sharper than ~35 degrees keep a hard edge.
    void lathe(const std::vector<Vec2>& prof, int n, Mat mat, const Mat4& xf = {}) {
        Mesh m;
        m.default_material = mat;
        auto dir = [&](size_t i) {
            Vec2 d = prof[i + 1] - prof[i];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        for (size_t s = 0; s + 1 < prof.size(); ++s) {
            Vec2 own = dir(s);
            for (int end = 0; end < 2; ++end) {
                Vec2 nrm = own;
                if (end ? s + 2 < prof.size() : s > 0) {
                    Vec2 other = dir(end ? s + 1 : s - 1);
                    if (dot(own, other) > .82f) nrm = own + other;
                }
                Vec2 p = prof[s + end];
                for (int i = 0; i <= n; ++i) {
                    float a = i == n ? 0 : kTwoPi * i / n;
                    m.positions.push_back({p.x * std::cos(a), p.x * std::sin(a), p.y});
                    m.normals.push_back(normalize(Vec3{nrm.x * std::cos(a), nrm.x * std::sin(a), nrm.y}));
                    m.uvs.push_back({float(i) / n, float(s + end)});
                }
            }
            uint32_t base = m.positions.size() - 2 * (n + 1);
            for (int i = 0; i < n; ++i) {
                uint32_t a = base + i, d = a + n + 1;
                if (prof[s].x > 0) m.indices.insert(m.indices.end(), {a, a + 1, d + 1});
                if (prof[s + 1].x > 0) m.indices.insert(m.indices.end(), {a, d + 1, d});
            }
        }
        add(std::move(m), xf);
    }
    template <class F> void sheet(int nu, int nv, Mat mat, F point, bool flip = false) {
        Mesh m;
        m.default_material = mat;
        for (int j = 0; j <= nv; ++j)
            for (int i = 0; i <= nu; ++i) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + nu + 1, c = d + 1;
                Vec2 uv{float(i) / nu, float(j) / nv};
                m.positions.push_back(point(uv.x, uv.y));
                m.uvs.push_back(uv);
                if (i == nu || j == nv) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        add(std::move(m));
    }
    void polygon(const std::vector<Vec3>& p, Mat mat) {
        if (p.size() < 3) return;
        Mesh m;
        m.default_material = mat;
        m.positions = p;
        for (uint32_t i = 2; i < p.size(); ++i) m.indices.insert(m.indices.end(), {0, i - 1, i});
        add(std::move(m));
    }
};

constexpr Vec3 kUp{0, 0, 1};
float gauss(float x) {
    return std::exp(-x * x);
}

// Station X runs nose (-) to tail (+). Heights are after the tyres burned away and the
// springs lost their temper, so the wheels stand on bare rims.
struct Shell {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    float scale;
    Vec3 offset = Rng(seed.child("fire")).unit_sphere() * 43;
    Mat4 car = Mat4::rotation_z(Rng(seed.child("yaw")).range(.12f, .2f)) * Mat4::scale(scale);

    PartId panel = out.register_part("Oxidized body panels", "vehicle.body");
    PartId frame = out.register_part("Pillars and window frames", "vehicle.frame");
    PartId cabin = out.register_part("Gutted cabin structure", "vehicle.interior");
    PartId seat = out.register_part("Seat frames and springs", "vehicle.seat");
    PartId wheel = out.register_part("Bare rims and brake rotors", "vehicle.wheel");
    PartId cord = out.register_part("Tyre bead and belt wire", "vehicle.tire_residue");
    PartId engine = out.register_part("Engine and radiator", "vehicle.engine");
    PartId slag = out.register_part("Resolidified aluminum and glass", "debris.slag");
    PartId earth = out.register_part("Ash halo", "ground.burned_soil");
    PartId debris = out.register_part("Charred debris", "debris.char");
    PartId plants = out.register_part("Singed grass", "vegetation.grass");

    static constexpr float kFront = -1.38f, kRear = 1.32f, kRim = .222f, kArch = .375f;
    static constexpr float kCowl = -.93f, kSill = .135f, kNose = -2.06f, kTail = 2.14f;

    Mat burnt(const char* name, Vec3 rgb, float nir, float rough, float metal, MicroDetailType detail, float bump, float freq) {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = mix(rgb, Vec3{.13f, .06f, .03f}, .5f);
        m.roughness = rough;
        m.roughness_variation = .08f;
        m.metallic = metal;
        m.bump_strength = bump;
        m.bump_scale = freq;
        m.moisture_darkening = .25f;
        m.density_kg_m3 = 7800;
        m.thermal_emissivity = .9f;
        return out.custom_materials.register_material(m);
    }
    using D = MicroDetailType;
    Mat skin = burnt("heat_scaled_sheet_steel", {.105f, .043f, .022f}, .155f, .92f, .04f, D::LimeMortar, .13f, 62);
    Mat scale_ = burnt("structural_mill_scale", {.062f, .031f, .02f}, .1f, .9f, .08f, D::LimeMortar, .15f, 70);
    Mat casting = burnt("scorched_casting", {.088f, .072f, .062f}, .12f, .85f, .2f, D::LimeMortar, .2f, 48);
    Mat rotor = burnt("flash_rusted_rotor", {.24f, .1f, .042f}, .3f, .72f, .25f, D::None, 0, 1);
    Mat alloy = burnt("resolidified_aluminum", {.4f, .4f, .395f}, .46f, .46f, .72f, D::LimeMortar, .1f, 36);
    Mat glass = burnt("fused_window_glass", {.2f, .235f, .225f}, .22f, .3f, 0, D::None, 0, 1);
    Mat spring = burnt("annealed_spring_wire", {.13f, .062f, .034f}, .2f, .85f, .15f, D::None, 0, 1);
    Mat bead = burnt("tyre_belt_wire", {.105f, .062f, .042f}, .16f, .85f, .15f, D::None, 0, 1);
    Mat copper = burnt("bare_harness_copper", {.21f, .095f, .05f}, .36f, .7f, .4f, D::None, 0, 1);
    Mat soot = burnt("carbon_soot", {.014f, .013f, .012f}, .017f, .97f, 0, D::LimeMortar, .1f, 60);
    Mat ash = burnt("mineral_ash", {.36f, .345f, .32f}, .4f, .97f, 0, D::LimeMortar, .3f, 80);
    Mat soil = [&] {
        auto m = out.custom_materials.get(mat_id(B::SierraSoil));
        m.name = "scorched_earth";
        return out.custom_materials.register_material(m);
    }();

    Mat cinder = [&] {
        auto m = out.custom_materials.get(soil);
        m.name = "carbonized_topsoil";
        m.ior = 1.18f;
        m.roughness = .98f;
        return out.custom_materials.register_material(m);
    }();

    // One displacement field deforms every panel, so adjoining parts stay attached as they buckle.
    Vec3 warp(Vec3 p) const {
        auto field = [&](float freq, float amp, float id) {
            Vec3 q = p * freq + offset + Vec3(id);
            return Vec3{gradient_noise(q), gradient_noise(q + Vec3(17)), gradient_noise(q + Vec3(31))} * amp;
        };
        Vec3 d = field(1.15f, .034f, 0) + field(3.4f, .0125f, 5) + field(10, .0032f, 9);
        // Unequal spring collapse leaves the shell down on one front corner.
        d.z += -.022f * smoothstep(.6f, -2, p.x) * smoothstep(-.6f, .9f, p.y);
        return p + d * smoothstep(.02f, .3f, p.z);
    }
    float halfWidth(float x) const { return .905f * (1 - .17f * std::pow(std::abs(x - .04f) / 2.2f, 6.f)); }
    float belt(float x) const {
        if (x < kCowl) return lerpf(.695f, .845f, smoothstep(-2.5f, kCowl + .25f, x));
        return .845f + .05f * smoothstep(kCowl, 1.9f, x);
    }
    float sideY(float x, float z) const {
        float t = saturate((z - kSill) / (belt(x) - kSill));
        float flare = 0;
        for (float hub : {kFront, kRear}) flare += .03f * gauss((std::hypot(x - hub, z - .225f) - kArch - .02f) / .075f);
        return halfWidth(x) * (.945f + .055f * std::sin(kHalfPi * std::min(1.f, t * 1.25f))) + .014f * gauss((t - .76f) / .06f) -
               .036f * std::pow(t, 9.f) - .012f * gauss((t - .3f) / .13f) + flare;
    }
    float arch(float x) const {
        float d = std::min(std::abs(x - kFront), std::abs(x - kRear));
        return d < kArch ? std::max(kSill, .225f + std::sqrt(kArch * kArch - d * d)) : kSill;
    }
    float roofZ(float x) const { return 1.44f - .05f * smoothstep(.5f, 1.8f, x) - .035f * smoothstep(.3f, -.35f, x); }
    float greenhouse(float x, float z) const {
        float t = saturate((z - belt(x)) / (roofZ(x) - belt(x)));
        return lerpf(sideY(x, belt(x)) - .012f, .655f, t * (.72f + .28f * t));
    }
    // Upper structure points: s selects the side, t climbs from beltline to cant rail.
    Vec3 up(float x0, float x1, float t, float s, float inset = 0) const {
        float x = lerpf(x0, x1, t), z = lerpf(belt(x0), roofZ(x1) - .012f, t);
        return {x, s * (greenhouse(x, z) - inset), z};
    }

    // Pressed box section following warped control points.
    void rail(Kit& k, std::vector<Vec3> path, float w, float d, Mat mat, Vec3 face, int steps = 3) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < 16; ++i) {
            float a = kTwoPi * i / 16;
            auto pw = [](float t) { return std::copysign(std::pow(std::abs(t), .42f), t); };
            ring.push_back({.5f * w * pw(std::cos(a)), .5f * d * pw(std::sin(a))});
        }
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({warp(p), Vec2(1)});
        SweepOptions o;
        o.up = face;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        k.add(geom_ops::sweep_profile(ring, knots, o));
    }

    // Fire colours: carbon where flame was starved, orange scale where it was hot, white
    // calcined filler and zinc oxide on the surfaces that burned longest.
    void tint(Kit& k, float ashy = 1) const {
        Mesh& m = k.mesh;
        geom_ops::compute_normals(m);
        m.albedo_blend = 1;
        m.vertex_albedo.assign(m.positions.size(), {});
        Mat4 local = car.inverse_affine();
        for (size_t f = 0; f < m.triangle_count(); ++f)
            for (int j = 0; j < 3; ++j) {
                uint32_t v = m.indices[3 * f + j];
                Mat id = m.face_materials[f];
                const auto& r = out.custom_materials.get(id).reflectance;
                Vec4 c{r.to_linear_srgb(), r.nir_850nm()};
                Vec3 p = local.transform_point(m.positions[v]);
                if (id == skin || id == scale_) c = scaled(p, m.normals[v], c, id == skin ? ashy : .45f * ashy);
                else c = c * (1 + .4f * fbm(p * 9 + offset, 3));
                m.vertex_albedo[v] = c;
            }
    }
    Vec4 scaled(Vec3 p, Vec3 n, Vec4 base, float ashy) const {
        Vec3 o = offset;
        float broad = fbm(p * 1.25f + o, 4), mid = fbm(p * 4.2f + o * 2, 4), fine = gradient_noise(p * 31 + o) + .6f * gradient_noise(p * 74 + o);
        float streak = gradient_noise(p * Vec3{15, 15, 1.7f} + o);
        Vec4 c = mix(base * .55f, base, smoothstep(-.25f, .25f, broad + .4f * mid));
        c = mix(c, Vec4{.21f, .078f, .027f, .28f}, .72f * smoothstep(.02f, .42f, mid + .28f * streak + .25f * broad));
        // Blued and greyed bare steel
        c = mix(c, Vec4{.1f, .094f, .093f, .12f}, .82f * smoothstep(.02f, .3f, fbm(p * 1.05f + o * 3, 4) + .22f * mid));
        float heat = 0;
        for (float hub : {kFront, kRear}) heat += gauss((std::hypot(p.x - hub, p.z - .25f) - .5f) / .17f);
        float top = smoothstep(.25f, .95f, n.z);
        float level = .62f * top + .3f * heat + .22f * smoothstep(.45f, .85f, p.z) + 1.05f * mid + .55f * broad - .32f;
        float white = ashy * smoothstep(.0f, .34f, level);
        float ring = ashy * gauss((level + .015f) / .055f);
        c = mix(c, Vec4{.25f, .096f, .034f, .32f}, .6f * ring);
        c = mix(c, Vec4{.44f, .425f, .395f, .47f}, .88f * white * (1 - .35f * smoothstep(.0f, .5f, streak)));
        // Flakes shed from the ash leave dark pits
        c = mix(c, Vec4{.075f, .05f, .037f, .1f}, .75f * smoothstep(.42f, .74f, fine) * (.3f + white));
        // Smoke stains lick upward out of the openings; everything near the soil stays sooty.
        float lick = gauss((p.z - belt(p.x) + .05f - .05f * streak) / .075f) * smoothstep(kCowl, kCowl + .25f, p.x) * (1 - top);
        float low = 1 - smoothstep(.12f, .4f, p.z + .22f * mid);
        c = mix(c, Vec4{.021f, .018f, .016f, .026f}, saturate(.8f * lick + .8f * low * (1 - .6f * white)));
        return c * clampf(1 + .3f * fine, .5f, 1.5f);
    }

    // A pressed panel: outer skin, return flange and inner skin, all from one outline function.
    template <class F> void pressing(Kit& k, int nu, int nv, F at, Vec3 inward, bool flip) {
        k.sheet(nu, nv, skin, at, flip);
        k.sheet(std::max(4, nu / 3), std::max(4, nv / 3), scale_, [&](float u, float v) { return at(u, v) + inward * (.7f + .3f * std::sin(9 * u) * std::sin(5 * v)); }, !flip);
        for (float e : {0.f, 1.f}) {
            k.sheet(nu, 1, skin, [&](float u, float w) { return at(u, e) + inward * w; }, flip);
            k.sheet(nv, 1, skin, [&](float v, float w) { return at(e, v) + inward * w; }, flip);
        }
    }

    void sides() {
        for (float s : {-1.f, 1.f}) {
            Kit k(s < 0 ? "Left body side" : "Right body side", panel);
            k.frame = car;
            auto body = [&](Kit& kit, float x0, float x1, int nu, float shrink0, float shrink1) {
                pressing(kit, nu, 38, [&, s](float u, float v) {
                    float x = lerpf(x0, x1, u), lo = arch(x), hi = belt(x) - .004f;
                    // Fender and quarter leading edges sweep back around the lamp apertures.
                    float z = lerpf(lo, hi, v);
                    x += shrink0 * (1 - u) * smoothstep(.62f, .36f, v) + shrink1 * u * smoothstep(.5f, .8f, v);
                    return warp({x, s * sideY(x, z), z});
                }, {0, -s * .028f, 0}, s > 0);
            };
            const float g = .0045f;
            body(k, kNose + .03f, kFront - kArch, 14, .1f, 0);
            body(k, kFront - kArch, kFront + kArch, 60, 0, 0);
            body(k, kFront + kArch, kCowl + .06f - g, 10, 0, 0);
            body(k, 1.09f + g, kRear + kArch, 60, 0, 0);
            body(k, kRear + kArch, kTail, 30, 0, -.03f);
            // Wheel-house liners
            for (float hub : {kFront, kRear})
                k.sheet(40, 6, scale_, [&](float u, float v) {
                    float a = kPi * u, r = kArch + .004f;
                    float x = hub - r * std::cos(a), z = .225f + r * std::sin(a);
                    return warp({x, s * lerpf(sideY(x, z) - .02f, .56f, v), z});
                }, s < 0);
            rail(k, {{kFront + kArch, s * .815f, .125f}, {0, s * .84f, .12f}, {kRear - kArch, s * .82f, .125f}}, .1f, .11f, scale_, kUp, 10);
            tint(k);
            out.meshes.push_back(std::move(k.mesh));

            // Doors hang on relaxed hinges; the right front one has swung ajar.
            auto door = [&](const char* name, float x0, float x1, float swing, float droop, int nu) {
                Kit d(name, panel);
                Vec3 hinge = warp({x0, s * sideY(x0, .5f), .5f});
                d.frame = car * Mat4::translation(hinge) * Mat4::rotation_z(s * swing) * Mat4::rotation_y(droop) * Mat4::translation(-hinge);
                body(d, x0 + g, x1 - g, nu, 0, 0);
                // Side-impact beam and window channel bridge the hollow shell.
                rail(d, {{x0 + .04f, s * (sideY(x0, .42f) - .045f), .42f}, {x1 - .04f, s * (sideY(x1, .38f) - .045f), .38f}}, .05f, .03f, scale_, {0, s, 0}, 8);
                float b0 = x0 + .02f, b1 = x1 - .03f;
                bool front = x0 < 0;
                std::vector<Vec3> loop;
                if (front) {
                    for (float t : {0.f, .35f, .7f, .96f}) loop.push_back(up(b0 + .05f, -.2f, t, s, .008f));
                } else {
                    for (float t : {0.f, .5f, .96f}) loop.push_back(up(b0 + .01f, b0 + .01f, t, s, .008f));
                }
                for (float t : {.25f, .6f, .95f}) loop.push_back(up(lerpf(front ? -.2f : b0, b1, t), lerpf(front ? -.2f : b0, b1, t), .965f, s, .008f));
                for (float t : {.6f, 0.f}) loop.push_back(up(b1, b1, t, s, .008f));
                rail(d, loop, .026f, .03f, skin, {0, s, 0}, 4);
                // Handle bezel: a scorched recess with the lever's steel bracket
                float hx = x1 - .13f, hz = belt(hx) - .13f;
                d.box(warp({hx, s * (sideY(hx, hz) - .001f), hz}), {.15f, .008f, .042f}, soot, .003f);
                d.box(warp({hx, s * (sideY(hx, hz) + .007f), hz}), {.11f, .012f, .012f}, scale_, .003f);
                tint(d);
                out.meshes.push_back(std::move(d.mesh));
            };
            door(s < 0 ? "Left front door" : "Right front door", kCowl + .06f, .245f, s > 0 ? .2f : .015f, s > 0 ? .012f : 0, 70);
            door(s < 0 ? "Left rear door" : "Right rear door", .275f, 1.085f, .01f, -.004f, 64);
        }
    }

    void upper() {
        Kit k("Pillars and rails", frame);
        k.frame = car;
        for (float s : {-1.f, 1.f}) {
            std::vector<Vec3> a;
            for (float t : {-.06f, .25f, .5f, .75f, 1.f}) a.push_back(up(kCowl + .03f, -.24f, t, s, .035f));
            for (float x : {.1f, .5f, .95f, 1.35f}) a.push_back(up(x, x, 1, s, .035f - .008f * std::sin(x * 3)));
            for (float t : {1.f, .66f, .33f, -.04f}) a.push_back(up(2.06f, 1.66f, t, s, .03f));
            rail(k, a, .062f, .07f, skin, {0, s, 0}, 6);
            rail(k, {{.26f, s * .8f, .13f}, {.265f, s * (sideY(.26f, .5f) - .07f), .5f}, up(.262f, .262f, .05f, s, .045f), up(.262f, .262f, .55f, s, .045f), up(.262f, .262f, 1, s, .035f)}, .085f, .05f, skin, {0, s, 0}, 5);
            rail(k, {up(1.12f, 1.1f, -.05f, s, .04f), up(1.12f, 1.1f, .5f, s, .042f), up(1.12f, 1.1f, 1, s, .035f)}, .07f, .045f, skin, {0, s, 0}, 6);
            // Solid D-pillar gusset behind the quarter window
            k.sheet(14, 30, skin, [&](float u, float v) {
                Vec3 q = mix(up(1.62f, 1.52f, v, s, .004f), up(2.07f, 1.68f, v, s, .02f), u);
                q.y += s * .02f * std::sin(kPi * u) * (1 - v);
                return warp(q);
            }, s < 0);
        }
        auto across = [&](float x, float z, float half, float bow, float dx, float w, float d, Mat m) {
            std::vector<Vec3> p;
            for (float v : {-1.f, -.6f, -.2f, .2f, .6f, 1.f}) p.push_back({x + dx * v * v, half * v, z + bow * (1 - v * v)});
            rail(k, p, w, d, m, {-1, 0, 0}, 5);
        };
        across(-.29f, roofZ(-.25f) - .018f, .63f, .03f, .06f, .06f, .035f, skin);
        for (float x : {.3f, .78f, 1.2f}) across(x, roofZ(x) - .042f, .62f, .028f, 0, .045f, .02f, scale_);
        across(1.67f, roofZ(1.65f) - .02f, .62f, .025f, -.03f, .06f, .035f, skin);
        across(kCowl - .02f, belt(kCowl) - .03f, .8f, .04f, .1f, .09f, .05f, scale_);
        tint(k);
        out.meshes.push_back(std::move(k.mesh));

        // The roof skin draped between its bows once it lost stiffness.
        Kit r("Collapsed roof", panel);
        r.frame = car;
        auto roof = [&](float u, float v) {
            float w = 2 * v - 1, x = lerpf(-.3f + .06f * w * w, 1.69f - .03f * w * w, u);
            float half = .672f, z = roofZ(x) + .035f * (1 - w * w) - .02f * std::pow(std::abs(w), 14.f);
            float inner = 1 - std::pow(std::abs(w), 4.f), sag = 0;
            const float bows[5]{-.29f, .3f, .78f, 1.2f, 1.67f}, depth[4]{.085f, .13f, .1f, .045f};
            for (int i = 0; i < 4; ++i)
                if (x > bows[i] && x < bows[i + 1]) sag = depth[i] * std::sin(kPi * (x - bows[i]) / (bows[i + 1] - bows[i]));
            float drape = 1 + .7f * gradient_noise(Vec3{x * 1.7f, w * 1.3f, 4} + offset);
            // Tension folds radiate where the sheet still hangs from the cant rail.
            float fold = .009f * std::sin(24 * x + 5 * w + 5 * gradient_noise(Vec3{x * 2, w * 2, 1} + offset)) * smoothstep(.45f, .85f, std::abs(w)) * inner * 2;
            return warp({x, half * w, z - sag * inner * drape + fold});
        };
        r.sheet(130, 90, skin, roof);
        for (float e : {0.f, 1.f}) {
            r.sheet(150, 1, skin, [&](float u, float w) { return roof(u, e) - kUp * (.022f * w); }, e > .5f);
            r.sheet(110, 1, skin, [&](float v, float w) { return roof(e, v) - kUp * (.022f * w); }, e < .5f);
        }
        tint(r);
        out.meshes.push_back(std::move(r.mesh));

        // Hood: heat-bowed, sprung from its latch, creased across the crumple line.
        Kit h("Warped hood", panel);
        h.frame = car;
        auto hood = [&](float u, float v) {
            float w = 2 * v - 1, x = lerpf(kNose - .015f + .12f * w * w, kCowl - .035f + .07f * w * w, u);
            float half = halfWidth(x) - .085f, open = std::pow(1 - u, 1.3f);
            float z = belt(x) + .012f + .055f * (1 - w * w) + .095f * open + .05f * open * w;
            z += .042f * std::sin(kPi * u) * (1 - .8f * w * w) - .05f * gauss((u - .47f - .1f * w) / .055f) * (1 - .5f * w * w);
            z += .02f * std::sin(5.2f * w + 6 * u) * (1 - u) + .024f * gauss((std::abs(w) - .52f + .1f * u) / .09f);
            return warp({x, half * w, z});
        };
        pressing(h, 80, 100, hood, {0, 0, -.024f}, false);
        for (int i = 0; i < 3; ++i)
            for (float d : {-1.f, 1.f}) {
                std::vector<Vec3> rib;
                for (int j = 0; j <= 5; ++j) {
                    float t = j / 5.f;
                    rib.push_back(hood(.08f + .82f * t, clampf(.5f + d * (.1f + .26f * t) + (i - 1) * .02f, .04f, .96f)) - kUp * .035f);
                }
                if (i == 1) rail(h, rib, .05f, .018f, scale_, kUp, 4);
            }
        tint(h, 1.1f);
        out.meshes.push_back(std::move(h.mesh));
    }

    void ends() {
        Kit k("Nose and tail structure", frame);
        k.frame = car;
        auto across = [&](float x, float z, float half, float bow, float w, float d, Mat m) {
            std::vector<Vec3> p;
            for (float v : {-1.f, -.75f, -.35f, 0.f, .35f, .75f, 1.f}) p.push_back({x + bow * v * v, half * v, z});
            rail(k, p, w, d, m, {0, 0, 1}, 4);
        };
        // Bumper covers and lamps burned off, leaving the crash beams and radiator support.
        across(kNose - .05f, .33f, .7f, .14f, .055f, .12f, skin);
        across(kNose + .05f, .665f, .72f, .1f, .07f, .035f, skin);
        across(kNose + .1f, .17f, .62f, .05f, .06f, .05f, scale_);
        for (float s : {-1.f, 1.f}) {
            rail(k, {{kNose + .1f, s * .43f, .16f}, {kNose + .09f, s * .44f, .42f}, {kNose + .09f, s * .43f, .67f}}, .06f, .04f, scale_, {-1, 0, 0});
            rail(k, {{kNose - .01f, s * .47f, .33f}, {-1.7f, s * .47f, .33f}, {-1.05f, s * .44f, .3f}}, .07f, .1f, scale_, kUp, 5);
            // Lamp bucket: a shallow scorched cup ahead of the inner fender
            Mat4 cup = Mat4::translation(warp({kNose + .17f, s * .605f, .54f})) * Mat4::rotation_z(s * -.3f) * Mat4::rotation_y(-kHalfPi);
            k.lathe({{0, -.06f}, {.05f, -.055f}, {.078f, -.02f}, {.084f, .02f}, {.09f, .022f}, {.09f, .0f}, {.082f, -.03f}, {.05f, -.07f}}, 30, scale_, cup);
            k.sheet(20, 16, scale_, [&](float u, float v) {
                float x = lerpf(kNose + .2f, kCowl, u);
                return warp({x, s * lerpf(.6f, halfWidth(x) - .06f, v), belt(x) - .035f - .015f * std::sin(6 * v)});
            });
        }
        // Tail: gate below the glass, empty lamp apertures and rear beam
        auto tail = [&](float w, float z) {
            float t = (z - .3f) / (belt(2) - .3f);
            return warp({kTail + .05f - .1f * w * w - .03f * t + .018f * gauss((t - .45f) / .12f), (halfWidth(2) - .13f) * w, z});
        };
        k.sheet(80, 44, skin, [&](float u, float v) { return tail(2 * u - 1, lerpf(.3f, belt(2) - .005f, v)); }, false);
        k.sheet(30, 12, scale_, [&](float u, float v) { return tail(2 * u - 1, lerpf(.3f, belt(2) - .01f, v)) - Vec3{.05f, 0, 0}; }, true);
        k.sheet(20, 8, soot, [&](float u, float v) { return tail(.36f * (2 * u - 1), lerpf(.47f, .6f, v)) + Vec3{.0035f, 0, 0}; }, false);
        across(kTail + .06f, .24f, .68f, -.1f, .055f, .11f, skin);
        std::vector<Vec3> sill;
        for (float v : {-1.f, -.5f, 0.f, .5f, 1.f}) sill.push_back({2.09f - .05f * v * v, .7f * v, belt(2) + .005f});
        rail(k, sill, .05f, .06f, skin, kUp, 5);
        for (float s : {-1.f, 1.f}) {
            k.sheet(8, 20, scale_, [&](float u, float v) {
                float z = lerpf(.5f, belt(2) - .015f, v);
                return warp({lerpf(kTail - .02f, kTail + .0f, u) - .075f * std::sin(kPi * v) - .02f, s * lerpf(.69f, sideY(kTail, z) - .01f, u), z});
            }, s > 0);
            k.lathe({{0, 0}, {.035f, .003f}, {.045f, .012f}, {.048f, .012f}}, 20, soot, Mat4::translation(warp({kTail - .035f, s * .76f, .68f})) * Mat4::rotation_y(kHalfPi));
        }
        tint(k);
        out.meshes.push_back(std::move(k.mesh));

        Kit e("Engine and radiator", engine);
        e.frame = car;
        auto fins = [&](float x, float z0, float z1, float half) {
            e.sheet(60, 24, casting, [&](float u, float v) {
                float y = half * (2 * u - 1), z = lerpf(z0, z1, v);
                float melt = .07f * smoothstep(.4f, 1, v) * std::max(0.f, gradient_noise(Vec3{y * 5, 2, z * 2} + offset) + .2f);
                return warp({x + .012f * std::sin(u * 90) + melt, y, z - .16f * smoothstep(.6f, 1, v) * std::max(0.f, gradient_noise(Vec3{y * 4, 7, 1} + offset) + .15f)});
            });
        };
        fins(kNose + .13f, .2f, .64f, .42f);
        e.box({-1.42f, -.05f, .38f}, {.5f, .52f, .34f}, casting, .03f, Mat4::rotation_y(.05f));
        e.box({-1.45f, -.05f, .575f}, {.4f, .2f, .07f}, casting, .018f);
        for (int i = 0; i < 4; ++i) {
            float y = -.2f + .1f * i;
            e.tube({{-1.3f, y, .56f}, {-1.2f, y, .62f}, {-1.12f, y, .56f}, {-1.12f, y + .01f, .42f}}, .021f, scale_, 12);
            e.rod({-1.45f, y, .6f}, {-1.45f, y, .625f}, .016f, .013f, scale_, 10);
        }
        e.lathe({{0, 0}, {.085f, 0}, {.09f, .01f}, {.075f, .016f}, {.09f, .024f}, {.03f, .034f}, {0, .034f}}, 28, scale_, Mat4::translation({-1.68f, -.12f, .36f}) * Mat4::rotation_y(-kHalfPi));
        e.lathe({{.09f, -.05f}, {.09f, .05f}, {.07f, .055f}, {0, .055f}}, 24, casting, Mat4::translation({-1.62f, .22f, .42f}) * Mat4::rotation_y(-kHalfPi));
        e.box({-1.2f, .52f, .47f}, {.23f, .17f, .02f}, scale_, .004f);
        for (int i = 0; i < 6; ++i) e.box({-1.28f + .032f * i, .52f, .5f}, {.004f, .13f, .07f}, casting, .001f, Mat4::rotation_y(.2f * std::sin(i * 2.f)));
        tint(e);
        out.meshes.push_back(std::move(e.mesh));
    }

    void interior() {
        Kit k("Cabin structure", cabin);
        k.frame = car;
        // Corrugated floor pan under a drift of ash and carpet residue
        k.sheet(96, 50, scale_, [&](float u, float v) {
            float x = lerpf(kCowl, 2.05f, u), y = .79f * (2 * v - 1);
            float tunnel = .13f * gauss(y / .12f) * (1 - smoothstep(.9f, 1.3f, x));
            float kick = .2f * smoothstep(1.15f, 1.35f, x) + .3f * smoothstep(-.62f, kCowl, x);
            return warp({x, y, .115f + tunnel + kick + .006f * std::sin(x * 40) * (1 - tunnel * 7)});
        });
        k.sheet(64, 50, ash, [&](float u, float v) {
            float x = lerpf(kCowl + .1f, 2, u), y = .76f * (2 * v - 1);
            Vec3 q{x, y, 0};
            float tunnel = .13f * gauss(y / .12f) * (1 - smoothstep(.9f, 1.3f, x)), kick = .2f * smoothstep(1.15f, 1.35f, x);
            return warp({x, y, .112f + tunnel + kick + .07f * fbm(q * 3.4f + offset, 4) + .02f * gradient_noise(q * 17 + offset)});
        });
        k.sheet(40, 24, scale_, [&](float u, float v) {
            float y = .78f * (2 * u - 1);
            return warp({kCowl + .02f - .04f * std::sin(kPi * v), y, lerpf(.3f, belt(kCowl) - .03f, v)});
        });
        // Cross-car beam, knee brackets, steering column and bare wheel ring
        k.tube({warp({-.66f, -.76f, .7f}), warp({-.68f, -.3f, .71f}), warp({-.67f, .2f, .7f}), warp({-.66f, .76f, .7f})}, .024f, scale_, 16, 6);
        for (float y : {-.6f, -.16f, .1f, .56f}) {
            k.beam(warp({-.67f, y, .69f}), warp({-.88f, y, .74f}), .035f, .006f, scale_);
            k.beam(warp({-.67f, y, .69f}), warp({-.74f, y + .03f, .3f}), .03f, .006f, scale_, {1, 0, 0});
        }
        k.box(warp({-.72f, .03f, .52f}), {.16f, .25f, .13f}, casting, .012f, Mat4::rotation_y(.18f));
        const Vec3 c0 = warp({-.86f, -.37f, .5f}), c1 = warp({-.42f, -.37f, .73f}), ax = normalize(c1 - c0);
        k.rod(c0, c1, .019f, .017f, scale_, 14);
        k.rod(lerp(c0, c1, .42f), lerp(c0, c1, .78f), .034f, .03f, casting, 16);
        for (float s : {-1.f, 1.f}) k.rod(lerp(c0, c1, .74f), lerp(c0, c1, .74f) + Vec3{0, s * .15f, .045f}, .0045f, .004f, scale_, 8);
        Basis b = Basis::from_normal(ax);
        auto rim = [&](float a) { return c1 + (b.tangent * std::cos(a) + b.bitangent * std::sin(a)) * .183f - ax * (.02f * std::max(0.f, std::sin(a - .6f))); };
        std::vector<Vec3> ring;
        for (int i = 0; i <= 28; ++i) ring.push_back(rim(kTwoPi * i / 28.6f));
        k.tube(ring, .0075f, scale_, 10, 3);
        for (float a : {.35f, 2.4f, 3.75f, 5.6f}) k.rod(c1 - ax * .02f, rim(a), .007f, .0055f, scale_, 8);
        k.rod(c1 - ax * .03f, c1 + ax * .012f, .036f, .03f, casting, 18);
        k.rod(warp({-.2f, .02f, .24f}), warp({-.26f, .02f, .46f}), .008f, .007f, scale_, 10);
        tint(k, .8f);
        out.meshes.push_back(std::move(k.mesh));

        CurveSet loom;
        loom.name = "Hanging harness wire";
        loom.type = CurveSet::CurveType::RoundBSpline;
        loom.material = copper;
        loom.part = cabin;
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("loom", i));
            float y0 = r.range(-.68f, .68f), y1 = y0 + r.normal(0, .2f), drop = r.range(.08f, .36f), x = r.range(-.72f, -.6f), swing = r.range(-.05f, .12f);
            std::vector<Vec3> p{{x, y0, .7f}, {x + .02f, mix(y0, y1, .3f), .7f - .6f * drop}, {x + swing, mix(y0, y1, .6f), .7f - drop}, {x + swing, y1, .7f - .5f * drop - .1f}};
            for (Vec3& q : p) q = car.transform_point(warp(q));
            float radius = r.range(.0011f, .0022f) * scale, tint = r.range(-.5f, .5f);
            loom.add_strand(p, std::vector<float>(4, radius), tint);
        }
        out.curves.push_back(std::move(loom));
        seats();
    }

    void seats() {
        Kit k("Seat frames", seat);
        k.frame = car;
        CurveSet w;
        w.name = "Seat springs";
        w.type = CurveSet::CurveType::RoundBSpline;
        w.material = spring;
        w.part = seat;
        auto wire = [&](std::vector<Vec3> p, float r, float tone) {
            for (Vec3& q : p) q = car.transform_point(q);
            w.add_strand(p, std::vector<float>(p.size(), r * scale), tone);
        };
        auto frameSet = [&](float x, float y, float half, float z, float height, float lean, int cx, int cy, Seed key) {
            Rng r(key);
            float sag = r.range(-.04f, .05f), roll = r.range(-.05f, .05f);
            auto at = [&](float u, float v, float h) { return Vec3{x + u, y + v, z + h + sag * u + roll * v}; };
            const float dx = .235f;
            k.tube({at(-dx, -half, 0), at(-dx - .02f, -half * .5f, .012f), at(-dx - .02f, half * .5f, .012f), at(-dx, half, 0), at(0, half, -.015f), at(dx, half, .01f), at(dx, -half, .01f), at(0, -half, -.015f), at(-dx, -half + .004f, 0)}, .0125f, scale_, 10, 4);
            for (float s : {-1.f, 1.f}) {
                k.beam(at(-dx, s * half * .8f, -.09f), at(dx + .04f, s * half * .8f, -.09f), .035f, .022f, scale_);
                for (float u : {-.17f, .17f}) k.beam(at(u, s * half * .8f, -.085f), at(u + .03f, s * half * .9f, .0f), .03f, .007f, scale_, {1, 0, 0});
            }
            // Backrest loop leans on the recliner plates
            auto back = [&](float t, float v) { return at(dx + .02f + lean * t * height, v, .02f + t * height); };
            std::vector<Vec3> loop{back(0, -half), back(.35f, -half * 1.02f), back(.75f, -half * .92f), back(.97f, -half * .6f), back(1, 0), back(.97f, half * .6f), back(.75f, half * .92f), back(.35f, half * 1.02f), back(0, half)};
            k.tube(loop, .0125f, scale_, 10, 4);
            k.tube({back(.06f, -half), back(.05f, 0), back(.06f, half)}, .009f, scale_, 8, 4);
            for (float s : {-1.f, 1.f}) k.beam(back(-.06f, s * (half + .012f)), back(.2f, s * (half + .012f)), .09f, .006f, scale_, {0, 1, 0});
            for (float s : {-1.f, 1.f}) k.rod(back(.98f, s * .055f * (half > .4f ? 5 : 1)), back(1.24f, s * .055f * (half > .4f ? 5 : 1)), .0055f, .0055f, scale_, 8);
            // Zig-zag suspension across the back
            for (int i = 0; i < 6; ++i) {
                float t = .16f + .13f * i;
                std::vector<Vec3> zig;
                int n = int(half * 2 / .024f);
                for (int j = 0; j <= n; ++j) {
                    float v = lerpf(-half * .96f, half * .96f, float(j) / n), sagb = .035f * std::sin(kPi * j / n) + r.range(-.003f, .003f);
                    zig.push_back(back(t + (j % 2 ? .026f : -.026f) / height * .55f, v) + Vec3{sagb, 0, 0});
                }
                wire(zig, .0021f, r.range(-.5f, .5f));
            }
            // Pocket coils, softened and leaning after the foam burned out
            for (int i = 0; i < cx; ++i)
                for (int j = 0; j < cy; ++j) {
                    float u = lerpf(-dx + .05f, dx - .05f, (i + .5f) / cx), v = lerpf(-half + .04f, half - .04f, (j + .5f) / cy);
                    float tall = r.range(.035f, .1f), lx = r.range(-.03f, .03f), ly = r.range(-.03f, .03f), ph = r.uniform() * kTwoPi;
                    std::vector<Vec3> coil;
                    const int n = 40;
                    for (int q = 0; q <= n; ++q) {
                        float t = float(q) / n, a = ph + t * kTwoPi * 4.5f, rr = .031f * (1 - .3f * std::sin(kPi * t));
                        coil.push_back(at(u + rr * std::cos(a) + lx * t, v + rr * std::sin(a) + ly * t, -.03f + tall * t));
                    }
                    wire(coil, .0019f, r.range(-.6f, .6f));
                }
            for (int i = 0; i <= cx; ++i) {
                float u = lerpf(-dx, dx, float(i) / cx);
                wire({at(u, -half, .0f), at(u + .01f, -half * .4f, -.035f), at(u, half * .4f, -.04f), at(u, half, 0)}, .0023f, 0);
            }
        };
        frameSet(.02f, -.37f, .235f, .345f, .52f, .4f, 5, 5, seed.child("driver"));
        frameSet(.05f, .37f, .235f, .335f, .5f, .55f, 5, 5, seed.child("passenger"));
        frameSet(.98f, 0, .6f, .36f, .5f, .36f, 4, 13, seed.child("bench"));
        tint(k, .5f);
        out.meshes.push_back(std::move(k.mesh));
        out.curves.push_back(std::move(w));
    }

    void wheels() {
        Kit rim("Bare steel rim", wheel);
        // Outer flange, bead seats and drop centre. Axis +Z faces outboard.
        rim.lathe({{.2f, -.1f}, {.222f, -.104f}, {.224f, -.096f}, {.206f, -.088f}, {.203f, -.06f}, {.178f, -.045f}, {.178f, .02f}, {.202f, .05f}, {.205f, .082f}, {.223f, .09f}, {.222f, .098f},
                   {.2f, .092f}, {.196f, .06f}, {.172f, .022f}, {.172f, -.045f}, {.197f, -.07f}, {.2f, -.1f}}, 80, skin);
        for (int i = 0; i < 5; ++i) {
            float a = i * kTwoPi / 5;
            Vec3 d{std::cos(a), std::sin(a), 0}, t{-d.y, d.x, 0};
            rim.sheet(14, 10, skin, [&](float u, float v) {
                float r = lerpf(.045f, .19f, u), w = lerpf(.034f, .052f, std::abs(u - .35f) * 1.4f);
                float s = 2 * v - 1;
                return d * r + t * (w * s) + kUp * (.05f - .018f * s * s + .014f * std::sin(kPi * u));
            });
            rim.sheet(14, 4, scale_, [&](float u, float v) {
                float r = lerpf(.045f, .19f, u), w = lerpf(.034f, .052f, std::abs(u - .35f) * 1.4f);
                float s = 2 * v - 1;
                return d * r + t * (w * s) + kUp * (.022f + .01f * s * s);
            }, true);
            for (float s : {-1.f, 1.f})
                rim.sheet(14, 1, scale_, [&](float u, float v) {
                    float r = lerpf(.045f, .19f, u), w = lerpf(.034f, .052f, std::abs(u - .35f) * 1.4f);
                    return d * r + t * (w * s) + kUp * lerpf(.032f, .032f + .014f * std::sin(kPi * u), v);
                });
            rim.rod(d * .03f + kUp * .045f, d * .03f + kUp * .067f, .0095f, .009f, scale_, 6);
        }
        rim.lathe({{.056f, .02f}, {.058f, .05f}, {.048f, .056f}, {.02f, .056f}, {.02f, .07f}, {.0f, .072f}}, 32, skin);
        Kit hub("Brake rotor and hub", wheel);
        auto rotorDisk = [&](float z) {
            hub.lathe({{.082f, z}, {.148f, z}, {.15f, z + .0015f}, {.15f, z + .0085f}, {.148f, z + .01f}, {.082f, z + .01f}}, 72, rotor);
        };
        rotorDisk(-.036f);
        rotorDisk(-.018f);
        for (int i = 0; i < 36; ++i) {
            float a = i * kTwoPi / 36;
            hub.beam({.086f * std::cos(a), .086f * std::sin(a), -.022f}, {.145f * std::cos(a), .145f * std::sin(a), -.022f}, .005f, .009f, scale_, kUp, 0);
        }
        hub.lathe({{.084f, -.008f}, {.08f, .016f}, {.07f, .02f}, {.05f, .02f}}, 40, scale_);
        hub.box({.118f, .02f, -.022f}, {.075f, .15f, .085f}, casting, .012f);
        hub.rod({0, 0, -.36f}, {0, 0, .01f}, .03f, .04f, scale_, 16);

        // Colour is baked in wheel space, so mount a neutral frame while shading.
        Mat4 keep = car;
        car = Mat4{};
        tint(rim, .55f);
        tint(hub, .4f);
        car = keep;
        Prototype p, q;
        p.name = "Rim";
        q.name = "Brake";
        p.meshes.push_back(std::move(rim.mesh));
        q.meshes.push_back(std::move(hub.mesh));
        uint32_t ip = out.add_prototype(std::move(p)), iq = out.add_prototype(std::move(q));
        InstanceGroup rims{ip, {}, {}}, hubs{iq, {}, {}};

        CurveSet wire;
        wire.name = "Tyre belt wire";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = bead;
        wire.part = cord;
        int n = 0;
        for (float x : {kFront, kRear})
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("wheel", n++));
                float steer = x < 0 ? .2f : 0, camber = r.range(.02f, .07f), spin = r.uniform() * kTwoPi, y = .735f;
                Mat4 pose = car * Mat4::translation({x, s * y, kRim - .008f}) * Mat4::rotation_z(steer) * Mat4::rotation_x(-s * (kHalfPi - camber));
                InstanceState st;
                float tone = r.range(.75f, 1.05f);
                st.tint_scale = Vec3(tone);
                hubs.add(pose * Mat4::rotation_z(s > 0 ? 0 : kPi), st);
                rims.add(pose * Mat4::rotation_z(spin), st);
                // Bead bundles hug the rim; belt cords slumped into loose hoops on the soil.
                for (int i = 0; i < 74; ++i) {
                    bool hugging = i < 26;
                    float z0 = hugging ? (i % 2 ? .1f : -.1f) + r.normal(0, .006f) : r.normal(.02f, .075f);
                    float rr = hugging ? .226f + r.range(0, .012f) : r.range(.236f, .3f), ph = r.uniform() * kTwoPi, wob = hugging ? .003f : r.range(.008f, .035f);
                    float start = r.uniform() * kTwoPi, span = hugging ? kTwoPi * 1.02f : kTwoPi * r.range(.35f, 1.f), slump = hugging ? 0 : r.range(.03f, .1f);
                    int m = hugging ? 40 : 30;
                    std::vector<Vec3> path;
                    for (int j = 0; j <= m; ++j) {
                        float a = start + span * j / m;
                        Vec3 local{rr * std::cos(a), rr * std::sin(a), z0 + wob * std::sin(3 * a + ph)};
                        Vec3 v = pose.transform_point(local);
                        v.z -= slump * scale;
                        float g = ground(v.x, v.y) + .002f;
                        if (v.z < g) {
                            // Excess hoop length lies outward along the ground.
                            float over = g - v.z;
                            Vec3 dirn = car.transform_vector({0, s * (.4f + z0 * 3), 0});
                            v += dirn * over;
                            v.z = ground(v.x, v.y) + .003f + .012f * std::abs(std::sin(5 * a + ph));
                        }
                        path.push_back(v);
                    }
                    float radius = r.range(.0008f, .0014f) * scale, tint = r.range(-.7f, .7f);
                    wire.add_strand(path, std::vector<float>(path.size(), radius), tint);
                }
            }
        out.instances.push_back(std::move(rims));
        out.instances.push_back(std::move(hubs));
        out.curves.push_back(std::move(wire));
    }

    // Aluminum and window glass flowed, then froze: pools on the soil and drips over the sills.
    void melt() {
        Kit k("Resolidified slag", slag);
        auto pool = [&](float x, float y, float rx, float ry, float turn, Mat mat, uint64_t id) {
            Vec3 c = car.transform_point({x, y, 0});
            Vec3 o = offset + Vec3(float(id) * 9);
            k.sheet(72, 14, mat, [&](float u, float v) {
                float a = kTwoPi * (u == 1 ? 0 : u);
                float lobe = 1 + .8f * fbm(Vec3{std::cos(a) * 1.4f, std::sin(a) * 1.4f, float(id)} + o, 4) + .3f * std::pow(std::max(0.f, std::sin(2.5f * a + id)), 6.f);
                float px = rx * lobe * v * std::cos(a), py = ry * lobe * v * std::sin(a);
                Vec3 p = c + Vec3{px * std::cos(turn) - py * std::sin(turn), px * std::sin(turn) + py * std::cos(turn), 0};
                p.z = ground(p.x, p.y) + .016f * std::sqrt(std::max(0.f, 1 - v * v)) * (1 + .7f * gradient_noise(p * 19 + o)) - (v == 1 ? .006f : 0);
                return p;
            });
        };
        pool(-1.5f, 1.0f, .2f, .1f, .4f, alloy, 1);
        pool(-1.18f, 1.09f, .12f, .055f, -.5f, alloy, 2);
        pool(-1.92f, .42f, .24f, .11f, 1.3f, alloy, 3);
        pool(-2.22f, .12f, .13f, .06f, .3f, alloy, 4);
        pool(1.28f, 1.04f, .15f, .07f, .2f, alloy, 5);
        pool(-1.42f, -1.02f, .18f, .08f, -.3f, alloy, 6);
        pool(1.55f, -1.02f, .11f, .06f, .5f, alloy, 7);
        k.frame = car;
        for (float s : {-1.f, 1.f})
            for (int run = 0; run < 3; ++run) {
                const float from[3]{-.62f, .36f, 1.2f}, to[3]{.16f, 1.0f, 1.56f};
                if (s > 0 && run == 0) continue; // That door swung clear of its glass.
                k.sheet(90, 9, run == 1 ? alloy : glass, [&](float u, float v) {
                    float x = lerpf(from[run], to[run], u);
                    float taper = smoothstep(0, .08f, u) * smoothstep(1, .92f, u);
                    float drip = (.012f + .13f * std::pow(saturate(.35f + 1.3f * gradient_noise(Vec3{x * 13, s, float(run)} + offset)), 3.f)) * taper;
                    float over = v * 1.6f - .6f; // Negative on the sill, positive down the outer skin
                    float z = belt(x) + .006f * taper - (over > 0 ? over * drip : 0) + .004f * std::sin(kPi * v);
                    float y = over > 0 ? sideY(x, z) + .004f + .005f * taper * std::sin(kPi * over) : sideY(x, belt(x)) + over * .05f;
                    return warp({x, s * y, z});
                }, s > 0);
            }
        geom_ops::compute_normals(k.mesh);
        k.mesh.albedo_blend = 1;
        for (size_t i = 0; i < k.mesh.positions.size(); ++i) k.mesh.vertex_albedo.push_back({});
        for (size_t f = 0; f < k.mesh.triangle_count(); ++f)
            for (int j = 0; j < 3; ++j) {
                uint32_t v = k.mesh.indices[3 * f + j];
                Mat id = k.mesh.face_materials[f];
                const auto& r = out.custom_materials.get(id).reflectance;
                Vec3 p = k.mesh.positions[v];
                float dross = smoothstep(-.05f, .35f, fbm(p * 11 + offset, 4));
                k.mesh.vertex_albedo[v] = mix(Vec4{r.to_linear_srgb(), r.nir_850nm()}, Vec4{.1f, .095f, .088f, .12f}, .8f * dross);
            }
        out.meshes.push_back(std::move(k.mesh));

        // Crazed glass granules, clinker and charred lumps
        std::vector<uint32_t> kinds;
        for (int i = 0; i < 6; ++i) {
            RockOptions o;
            o.subdivisions = i < 4 ? 2 : 1;
            o.fracture_strength = .4f;
            o.material = i < 2 ? soot : i == 2 ? ash : i == 3 ? scale_ : i == 4 ? glass : mat_id(B::SierraGranite);
            o.part = i == 4 ? slag : debris;
            Prototype p;
            p.name = "Fire debris";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("clinker", i), Vec3(1), o));
            kinds.push_back(out.add_prototype(std::move(p)));
            out.instances.push_back({kinds.back(), {}, {}});
        }
        size_t first = out.instances.size() - kinds.size();
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("litter", i));
            float x = r.range(-3.4f, 3.4f), y = r.range(-2.1f, 2.1f);
            Vec3 w = car.transform_point({x, y, 0});
            float d = away(w.x, w.y);
            float keep = d < 0 ? .45f : std::exp(-d / .33f);
            int kind = r.range_int(0, 4);
            if (r.uniform() > keep) {
                if (margin(w.x, w.y) > .2f || !r.chance(.3f)) continue;
                kind = 5;
            }
            float size = kind == 4 ? r.range(.003f, .007f) : .004f + .026f * std::pow(r.uniform(), 3.2f);
            float yaw = r.uniform() * kTwoPi, sy = r.range(.5f, 1), sz = r.range(.35f, .8f), tone = r.range(.5f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            out.instances[first + kind].add(Mat4::translation({w.x, w.y, ground(w.x, w.y) + .25f * size}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * sy, size * sz}), st);
        }
        // Inside, larger lumps sit on the floor pan.
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("cabinlitter", i));
            float x = r.range(-.8f, 1.95f), y = r.range(-.72f, .72f), size = .008f + .035f * std::pow(r.uniform(), 2.5f);
            float z = .14f + .13f * gauss(y / .12f) * (1 - smoothstep(.9f, 1.3f, x)) + .2f * smoothstep(1.15f, 1.35f, x);
            Vec3 w = car.transform_point(warp({x, y, z}));
            float yaw = r.uniform() * kTwoPi, tip = r.range(-.4f, .4f), tone = r.range(.5f, 1.2f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            out.instances[first + r.range_int(0, 4)].add(Mat4::translation(w) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) * Mat4::scale({size, size * .7f, size * .5f}), st);
        }
    }

    float ground(float x, float y) const {
        Vec3 p{x, y, 0};
        return .016f * fbm(p * 1.1f + offset, 4) + .004f * gradient_noise(p * 11 + offset) + .006f;
    }
    // Distance beyond the car's plan outline.
    float away(float x, float y) const {
        Vec3 p = car.inverse_affine().transform_point({x, y, 0});
        Vec2 d{std::max(0.f, std::abs(p.x - .02f) - 1.85f), std::max(0.f, std::abs(p.y) - .6f)};
        float in = std::max(std::abs(p.x - .02f) - 1.85f, std::abs(p.y) - .6f);
        return ((d.x > 0 || d.y > 0) ? length(d) : in) - .32f;
    }
    float margin(float x, float y) const { return away(x, y) - 1.75f + .75f * fbm(Vec3{x, y, 5} * .85f + offset, 4); }

    void burnScar() {
        Kit k("Ash halo", earth);
        const float ex = 4.8f * scale, ey = 3.8f * scale;
        k.sheet(290, 226, soil, [&](float u, float v) {
            Vec3 p{lerpf(-ex, ex, u), lerpf(-ey, ey, v), 0};
            float drift = .012f * std::max(0.f, fbm(p * 3.1f + offset * 2, 4)) * (1 - smoothstep(.1f, .8f, away(p.x, p.y)));
            p.z = ground(p.x, p.y) + drift - .1f * smoothstep(0, 1.f, margin(p.x, p.y));
            return p;
        });
        Mesh& m = k.mesh;
        m.albedo_blend = 1;
        const auto& native = out.custom_materials.get(soil).reflectance;
        Vec4 base{native.to_linear_srgb(), native.nir_850nm()};
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            float d = away(p.x, p.y), n = fbm(p * 1.3f + offset, 5), f = fbm(p * 5.5f + offset * 2, 4);
            // Wind-drawn heat carried the scar downwind (+X).
            float reach = d - .3f * smoothstep(-2, 3, p.x) + .75f * n;
            Vec4 c = mix(Vec4{.02f, .0175f, .0155f, .026f}, base, smoothstep(.42f, 1.5f, reach + .25f * f));
            c = mix(c, Vec4{.115f, .058f, .03f, .17f}, .5f * gauss((reach - .98f) / .26f)); // Baked iron-red soil rim
            float white = smoothstep(.02f, .34f, f + .45f * n + .1f) * (1 - smoothstep(.12f, .62f, d + .5f * n));
            c = mix(c, Vec4{.31f, .298f, .278f, .34f}, .8f * white);
            float stain = smoothstep(.1f, .45f, gradient_noise(p * 2.3f + offset * 3)) * (1 - smoothstep(-.1f, .4f, d));
            c = mix(c, Vec4{.12f, .055f, .028f, .17f}, .5f * stain);
            m.vertex_albedo.push_back(c);
            m.attrs[i].color_jitter = clampf(gradient_noise(p * 2.37f + offset), -1, 1);
        }
        // Loose carbon traps light between its flakes, so it lacks the sheen of wetted mineral soil.
        for (size_t f = 0; f < m.triangle_count(); ++f) {
            Vec4 c = m.vertex_albedo[m.indices[3 * f]];
            m.face_materials[f] = c.y < .6f * base.y || c.y > 1.6f * base.y ? cinder : soil;
        }
        out.meshes.push_back(std::move(m));

        CurveSet singed, dry;
        singed.name = "Charred stubble";
        dry.name = "Surviving grass";
        singed.material = soot;
        dry.material = mat_id(B::DryGrass);
        singed.part = dry.part = plants;
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("tuft", i));
            float x = r.range(-ex, ex), y = r.range(-ey, ey), d = away(x, y);
            if (d < .12f || margin(x, y) > .3f) continue;
            float alive = smoothstep(.75f, 1.5f, d + .75f * fbm(Vec3{x, y, 0} * 1.3f + offset, 5) - .3f * smoothstep(-2, 3, x));
            float patchy = gradient_noise(Vec3{x, y, 2} * 1.4f + offset);
            if (!r.chance(saturate(.4f + patchy))) continue;
            float size = lerpf(.025f, .12f, alive) * r.range(.6f, 1.4f);
            int blades = r.range_int(9, 24);
            bool burned = !r.chance(alive);
            for (int j = 0; j < blades; ++j) {
                Vec2 q = r.disk();
                Vec3 b{x + q.x * .035f, y + q.y * .035f, 0}, lean{q.x, q.y, 0};
                b.z = ground(b.x, b.y) - .015f;
                float h = size * r.range(.4f, 1.2f), w = r.range(.0008f, .0018f), tone = r.range(-.8f, .5f);
                (burned ? singed : dry).add_strand({b, b + lean * (.25f * h) + kUp * (.6f * h), b + lean * (.8f * h) + kUp * h}, {w, w * .8f, burned ? w * .4f : .0001f}, tone);
            }
        }
        for (auto* set : {&singed, &dry})
            if (!set->empty()) out.curves.push_back(std::move(*set));
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "burned_vehicle_shell_wreck";
    out.category = "prop.hazard";
    Shell s{out, seed, env, clampf(params.get_float("scale", 1), .85f, 1.2f)};
    s.sides();
    s.upper();
    s.ends();
    s.interior();
    s.wheels();
    s.melt();
    s.burnScar();

    CutoutVolume pad;
    pad.half_extents = {2.75f * s.scale, 1.55f * s.scale, 1};
    pad.target_z = -.075f;
    pad.blend_width = .5f;
    out.cutouts.push_back(pad);

    auto& h = out.terrain_hint;
    h.patch_radius = 16;
    h.slope_deg = 0;
    h.relief_amplitude = .03f;
    h.ground_material = h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 0;
    h.scatter_grass = true;
    h.grass_density = .45f;
    h.preferred_camera_dist = 9;
    h.preferred_target_z = .6f;

    geom_ops::populate_surface_attrs(out);
    for (auto& m : out.meshes)
        if (m.default_part == s.earth)
            for (auto& a : m.attrs) a.curvature = a.drip_factor = 0;
    // Authoring leaves geometric growth slack in every buffer.
    auto trim = [](Mesh& m) {
        m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit(), m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit(), m.indices.shrink_to_fit(), m.vertex_albedo.shrink_to_fit();
        m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
    };
    for (auto& m : out.meshes) trim(m);
    for (auto& p : out.prototypes)
        for (auto& m : p.meshes) trim(m);
    out.bounds = geom_ops::compute_asset_bounds(out);
    out.estimated_mass_kg = 1120;
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("burned_vehicle_shell_wreck", "prop.hazard",
                    "Gutted crossover shell after wildfire: scaled and ash-whitened steel, bare rims, seat springs, slag and ash halo",
                    generate_asset)
