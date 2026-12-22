#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto granite = mat_id(B::SierraGranite);
constexpr Vec3 Z{0, 0, 1};
constexpr float eighth = kTwoPi / 8, facet = .41421356f; // tan(22.5 deg)

// Finished levels above the plaza.
constexpr float treadZ = .165f, copingZ = .665f, waterZ = .535f, floorZ = .12f;
constexpr float plinthTop = .99f;

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
float sq(float x) { return x * x; }

// Apothem scale at a bearing: 1 across the flats, 1.082 at the arrises.
float octagon(float angle) {
    float a = angle - eighth * std::round(angle / eighth);
    return 1 / std::cos(a);
}

// Cross-section in (radius, height), running up the outer face, in over the
// top and down the inner face.
using Section = std::vector<Vec2>;

// Round a corner list, spending `n` chords on every arris.
Section eased(const Section& s, float radius, int n = 4) {
    Section r;
    size_t count = s.size();
    for (size_t i = 0; i < count; i++) {
        if (i == 0 || i + 1 == count) {
            r.push_back(s[i]);
            continue;
        }
        Vec2 a = s[i - 1] - s[i], b = s[i + 1] - s[i];
        float la = length(a), lb = length(b), k = std::min({radius, .45f * la, .45f * lb});
        Vec2 p = s[i] + a * (k / la), q = s[i] + b * (k / lb);
        for (int j = 0; j <= n; j++) {
            float t = float(j) / n, u = 1 - t;
            r.push_back(p * (u * u) + s[i] * (2 * u * t) + q * (t * t));
        }
    }
    return r;
}

// Cubic interpolation through moulding points for turned work.
Section turned(const Section& s, int n = 6) {
    Section r;
    for (size_t i = 0; i + 1 < s.size(); i++) {
        Vec2 a = s[i ? i - 1 : 0], b = s[i], c = s[i + 1], d = s[std::min(i + 2, s.size() - 1)];
        for (int j = 0; j < n; j++) {
            float t = float(j) / n, t2 = t * t, t3 = t2 * t;
            r.push_back((b * 2.f + (c - a) * t + (a * 2.f - b * 5.f + c * 4.f - d) * t2 + (b * 3.f - a - c * 3.f + d) * t3) * .5f);
        }
    }
    r.push_back(s.back());
    return r;
}

struct Fountain {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float reach = .5f * clampf(params.get_float("diameter", 6.5f), 5.2f, 9.f); // Apothem of the lowest step.
    float field = clampf(params.get_float("plaza_radius", reach + 2.1f), reach + .8f, reach + 4.f);
    float wall = reach - .40f, basin = wall - .44f;
    bool flowing = params.get_float("flowing", 1) > .5f && env.snow_load < .5f;
    float wear = saturate(.35f * env.age + .65f * env.weathering);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 27;

    PartId paving = out.register_part("Radial granite setts", "ground.paving");
    PartId joint = out.register_part("Jointing sand", "ground.paving_joint");
    PartId step = out.register_part("Step and basin wall", "fountain.basin");
    PartId coping = out.register_part("Coping", "fountain.coping");
    PartId bed = out.register_part("Basin floor", "fountain.floor");
    PartId statue = out.register_part("Tiered pedestal and bowls", "fountain.pedestal");
    PartId bronze = out.register_part("Bronze spouts and lights", "fountain.spout");
    PartId water = out.register_part("Pool", "water.pool");
    PartId fall = out.register_part("Falling water", "water.jet");
    PartId litter = out.register_part("Coins and leaves", "ground.litter");

    MaterialId finish(MaterialId from, const char* name, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
        auto m = out.custom_materials.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = lerp(rgb * .42f, {.082f, .078f, .055f}, .5f);
        return out.custom_materials.register_material(m);
    }
    MaterialId stone = finish(mat_id(B::LimeMortar), "buff_cast_stone",
                              {params.get_float("stone_r", .345f), params.get_float("stone_g", .295f), params.get_float("stone_b", .222f)},
                              .43f, .80f, D::LimeMortar, .17f, 64);
    MaterialId pointing = finish(mat_id(B::LimeMortar), "dark_pointing", {.125f, .11f, .088f}, .16f, .92f, D::LimeMortar, .2f, 110);
    MaterialId sand = finish(mat_id(B::LimeMortar), "joint_sand", {.155f, .13f, .098f}, .20f, .94f, D::LimeMortar, .3f, 120);
    MaterialId grey = finish(granite, "flamed_grey_granite", {.232f, .226f, .212f}, .255f, .80f, D::GraniteMineral, .2f, 95);
    MaterialId rose = finish(granite, "flamed_rose_granite", {.275f, .205f, .165f}, .30f, .80f, D::GraniteMineral, .2f, 95);
    MaterialId charcoal = finish(granite, "charcoal_granite", {.066f, .066f, .068f}, .085f, .74f, D::GraniteMineral, .2f, 95);
    MaterialId render = finish(mat_id(B::LimeMortar), "basin_render", {.115f, .205f, .195f}, .20f, .74f, D::LimeMortar, .12f, 70);
    MaterialId patina = metal("patinated_bronze", {.075f, .086f, .058f}, .52f, .35f);
    MaterialId polished = metal("rubbed_bronze", {.37f, .225f, .095f}, .30f, .9f);
    MaterialId silver = metal("nickel_coin", {.46f, .44f, .40f}, .28f, .9f);
    MaterialId lens = metal("light_lens", {.32f, .34f, .33f}, .12f, 0);
    MaterialId pool = liquid();
    MaterialId spray = aerated();
    MaterialId leaf = foliage();

    MaterialId metal(const char* name, Vec3 rgb, float rough, float metallic) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, 1.15f * luminance(rgb));
        m.roughness = rough;
        m.metallic = metallic;
        m.anisotropy = 0;
        m.weathering_tint = {.052f, .083f, .062f};
        m.density_kg_m3 = 8800;
        return out.custom_materials.register_material(m);
    }
    MaterialId liquid() {
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "fountain_water";
        m.reflectance = Spectrum12::from_rgb_and_nir({.008f, .017f, .017f}, .001f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.52f, .78f, .77f}, .013f);
        m.roughness = .018f;
        m.bump_strength = .06f;
        m.bump_scale = 13;
        return out.custom_materials.register_material(m);
    }
    // Entrained air makes thin falls scatter light instead of refracting it.
    MaterialId aerated() {
        auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        m.name = "aerated_water";
        m.micro_detail = D::None;
        m.reflectance = Spectrum12::from_rgb_and_nir({.34f, .37f, .38f}, .20f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.46f, .50f, .51f}, .24f);
        m.roughness = .16f;
        m.roughness_variation = 0;
        m.coat_weight = .65f;
        m.coat_roughness = .05f;
        m.ior = 1.333f;
        m.density_kg_m3 = 998;
        m.combustibility = 0;
        return out.custom_materials.register_material(m);
    }
    MaterialId foliage() {
        auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
        m.name = "fallen_leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.215f, .115f, .035f}, .41f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.10f, .045f, .01f}, .3f);
        return out.custom_materials.register_material(m);
    }

    Mesh& mesh(const char* name) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return m;
    }
    size_t repeat(Prototype p) {
        auto& g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }

    template <class Point> static Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point, bool closed = false) {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float u = float(i) / nx, v = float(j) / ny;
                SurfaceAttrs a;
                m.positions.push_back(point(u, v, a));
                m.attrs.push_back(a);
                m.uvs.push_back({u, v});
                if (i == nx || j == ny) continue;
                uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
                m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
            }
        geom_ops::compute_normals(m);
        if (closed)
            for (int j = 0; j <= ny; j++) {
                Vec3 &a = m.normals[j * (nx + 1)], &b = m.normals[j * (nx + 1) + nx];
                a = b = normalize(a + b);
            }
        geom_ops::compute_tangents(m);
        return m;
    }

    // Stains read from the finished position, so they pass across block joints.
    void soil(Vec3 p, Vec2 section, float tint, SurfaceAttrs& a, bool splashed) const {
        float grime = fbm(phase + p * 2.3f, 4), run = fbm(phase + p * Vec3{9, 9, .8f}, 3);
        float line = std::exp(-sq((p.z - waterZ - .01f) / .05f));
        float inside = splashed ? 1.f : 0.f;
        a.color_jitter = clampf(tint + .95f * grime - wear * (.75f * saturate(run + .15f) + .45f * std::exp(-9 * std::abs(p.z - treadZ))), -1, 1);
        a.drip_factor = saturate(wear * (.25f + .9f * run));
        a.moisture = saturate(inside * (.32f + .5f * line + .5f * run) * (flowing ? 1 : .3f));
        a.wear = saturate(wear * (.25f + .7f * std::max(0.f, run) + .55f * inside * line));
    }

    // Lathe or octagonal sweep. The section splits at arrises for crisp shading.
    template <class Place>
    void loft(Mesh& m, const Section& s, int nx, MaterialId id, PartId part, Place place, float tint, bool splashed, bool closed) {
        size_t start = 0;
        for (size_t i = 1; i < s.size(); i++) {
            bool end = i + 1 == s.size();
            if (!end) {
                Vec2 a = s[i] - s[i - 1], b = s[i + 1] - s[i];
                if (dot(a, b) > .80f * length(a) * length(b)) continue;
            }
            int ny = int(i - start);
            size_t base = start;
            append_mesh(m, grid(nx, ny, id, part, [&](float u, float v, SurfaceAttrs& a) {
                Vec2 q = s[base + std::lround(v * ny)];
                Vec3 p = place(u, q);
                soil(p, q, tint, a, splashed);
                return p;
            }, closed));
            start = i;
        }
    }

    // Mitred eight-sided course of separately cast units over a recessed bed.
    void course(Mesh& m, const Section& s, int units, MaterialId id, PartId part, Seed key, float gap = .007f, bool splashed = false) {
        for (int k = 0; k < 8; k++) {
            float bearing = eighth * k;
            Vec3 o{std::cos(bearing), std::sin(bearing), 0}, t{-o.y, o.x, 0};
            auto place = [&](float u, Vec2 q, float t0, float t1, float inset) {
                float half = q.x * facet;
                return o * (q.x - inset) + t * lerpf(t0 * half + gap / 2, t1 * half - gap / 2, u) + Z * (q.y - inset);
            };
            for (int i = 0; i < units; i++) {
                Rng r(key.child("unit", k * units + i));
                float t0 = 2.f * i / units - 1, t1 = 2.f * (i + 1) / units - 1;
                float tint = r.range(-.36f, .36f), lift = r.range(-.0022f, .0022f);
                loft(m, s, 9, id, part, [&](float u, Vec2 q) { return place(u, q, t0, t1, 0) + Z * lift; }, tint, splashed, false);
            }
            loft(m, s, 1, pointing, part, [&](float u, Vec2 q) { return place(u, q, -1, 1, .006f) + t * ((u - .5f) * gap); }, 0, splashed, false);
        }
    }

    void pavers() {
        auto& m = mesh("Radial setts");
        append_mesh(m, geom_ops::make_cylinder(field + .02f, field + .02f, .27f, 160, 1, sand, joint), at(0, 0, -.245f));
        constexpr float depth = .182f;
        float inner = reach - .12f;
        int rings = int(std::lround((field - inner) / depth));
        for (int j = 0; j < rings; j++) {
            float r0 = inner + (field - inner) * j / rings, r1 = inner + (field - inner) * (j + 1) / rings, mid = (r0 + r1) / 2;
            bool border = j + 1 == rings, band = border || (rings - 1 - j) % 5 == 0;
            int count = 8 * std::max(1, int(std::lround(kTwoPi * mid / (8 * (border ? .30f : .232f)))));
            for (int i = 0; i < count; i++) {
                Rng r(seed.child("sett", j * 1000 + i));
                float a = kTwoPi * (i + (band ? .5f : .5f * (j & 1))) / count;
                float width = kTwoPi * mid / count - r.range(.007f, .011f), length = r1 - r0 - r.range(.007f, .010f);
                float tint = r.range(-.62f, .62f), sink = .032f + r.range(-.0035f, .0025f), yaw = r.range(-.012f, .012f);
                float tilt = r.range(-.006f, .006f);
                // Dark spokes run out from every arris of the basin.
                float spoke = std::abs(a - eighth * (std::round(a / eighth - .5f) + .5f)) * mid;
                if (std::hypot(mid, 0.f) < reach * .98f) continue;
                auto id = band || spoke < .13f ? charcoal : r.chance(.24f) ? rose : grey;
                auto b = geom_ops::make_beveled_box({length / 2, width / 2, .045f}, .006f, id, paving);
                for (size_t k = 0; k < b.positions.size(); k++) {
                    Vec3& p = b.positions[k];
                    p.y *= (mid + p.x) / mid;
                    float n = gradient_noise(p * 31 + phase + Vec3{a * 40, mid * 7, 0});
                    if (p.z > 0) p.z += .0016f * n;
                    b.attrs[k].wear = wear * .4f * saturate(.5f + n);
                }
                append_mesh(m, b, Mat4::rotation_z(a) * at(mid, 0, sink - .045f) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt), tint);
            }
        }
    }

    void masonry() {
        auto& m = mesh("Octagonal step and basin");
        Section tread = eased({{reach - .02f, -.35f}, {reach - .02f, .09f}, {reach, .105f}, {reach, treadZ}, {wall - .06f, treadZ + .008f}}, .016f);
        course(m, tread, 3, stone, step, seed.child("tread"));
        Section face = eased({{wall + .05f, treadZ - .05f}, {wall + .05f, treadZ + .075f}, {wall + .01f, treadZ + .11f},
                              {wall, treadZ + .125f}, {wall, copingZ - .16f}, {wall + .022f, copingZ - .125f},
                              {wall + .045f, copingZ - .085f}, {wall - .1f, copingZ - .085f}}, .014f);
        course(m, face, 3, stone, step, seed.child("face"), .006f);
        // Raised field panels between the joints of the wall.
        for (int k = 0; k < 8; k++)
            for (int i = 0; i < 3; i++) {
                float w = 2 * wall * facet / 3 - .20f, u = (i - 1) * 2 * wall * facet / 3;
                Rng r(seed.child("panel", k * 3 + i));
                Mat4 xf = Mat4::rotation_z(eighth * k) * at(wall + .002f, u, .5f * (treadZ + copingZ) + .012f);
                append_mesh(m, geom_ops::make_beveled_box({.013f, w / 2, .088f}, .011f, stone, step), xf, r.range(-.22f, .22f));
            }
        auto& c = mesh("Bullnosed coping");
        Section cap = eased({{wall - .02f, copingZ - .088f}, {wall + .085f, copingZ - .082f}, {wall + .098f, copingZ - .05f},
                             {wall + .088f, copingZ - .008f}, {wall + .05f, copingZ}, {basin - .01f, copingZ - .006f},
                             {basin - .05f, copingZ - .018f}, {basin - .055f, copingZ - .07f}, {basin + .02f, copingZ - .085f}}, .022f, 5);
        course(c, cap, 3, stone, coping, seed.child("cap"), .006f);
        Section inner = eased({{basin + .05f, copingZ - .08f}, {basin, copingZ - .085f}, {basin, floorZ + .06f}, {basin - .07f, floorZ - .01f}}, .02f);
        course(c, inner, 1, render, bed, seed.child("lining"), .001f, true);
        auto& f = mesh("Basin floor");
        append_mesh(f, grid(160, 26, render, bed, [&](float u, float v, SurfaceAttrs& a) {
            float bearing = kTwoPi * u, r = lerpf(basin, .3f, v) * octagon(bearing);
            Vec3 p{r * std::cos(bearing), r * std::sin(bearing), floorZ + .012f * fbm(phase + Vec3{r, bearing, 0}, 2)};
            float silt = fbm(phase + p * 1.6f, 4);
            a.color_jitter = clampf(.9f * silt - .3f, -1, 1);
            a.wear = wear * saturate(.4f + silt + .6f * std::exp(-v * 9));
            return p;
        }, true));
        // Coping dowel covers and overflow slot.
        for (int k = 0; k < 8; k++) {
            Mat4 xf = Mat4::rotation_z(eighth * k + eighth / 2) * at((basin - .012f) * 1.0824f, 0, waterZ + .012f);
            append_mesh(c, geom_ops::make_beveled_box({.012f, .10f, .02f}, .004f, patina, bronze), xf);
        }
    }

    // Bowl or stem turned on the lathe, optionally with gadroons on its belly.
    void turn(Mesh& m, const Section& s, MaterialId id, int lobes, float depth, float lo, float hi, float tint, bool wet = true) {
        auto place = [&](float u, Vec2 q) {
            float a = kTwoPi * u;
            float mask = lobes ? smoothstep(lo, lo + .05f, q.y) * (1 - smoothstep(hi - .03f, hi, q.y)) : 0;
            float r = q.x * (1 + depth * mask * (std::abs(std::sin(.5f * lobes * a)) - .55f));
            return Vec3{r * std::cos(a), r * std::sin(a), q.y};
        };
        loft(m, s, lobes ? lobes * 10 : 96, id, statue, place, tint, wet, true);
    }

    struct Bowl {
        float radius, lip, level;
    };
    static constexpr Bowl lower{1.17f, 1.690f, 1.666f}, upper{.66f, 2.385f, 2.365f};

    void pedestal() {
        auto& m = mesh("Tiered pedestal");
        // Octagonal die with base and cap mouldings.
        Section die = eased({{.80f, floorZ - .05f}, {.80f, floorZ + .14f}, {.74f, floorZ + .20f}, {.72f, floorZ + .25f}, {.62f, .47f},
                             {.60f, .52f}, {.60f, plinthTop - .15f}, {.65f, plinthTop - .10f}, {.70f, plinthTop - .075f},
                             {.70f, plinthTop - .02f}, {.66f, plinthTop}, {.05f, plinthTop + .012f}}, .02f);
        course(m, die, 1, stone, statue, seed.child("die"), .001f, true);
        turn(m, turned({{.44f, plinthTop - .02f}, {.45f, 1.02f}, {.40f, 1.06f}, {.31f, 1.075f}, {.27f, 1.10f}, {.235f, 1.18f}, {.25f, 1.27f},
                        {.32f, 1.335f}, {.36f, 1.355f}, {.33f, 1.385f}}), stone, 16, .055f, 1.10f, 1.32f, .1f);
        turn(m, turned({{.27f, 1.37f}, {.42f, 1.385f}, {.66f, 1.43f}, {.90f, 1.505f}, {1.06f, 1.59f}, {1.13f, 1.645f}, {1.172f, 1.655f},
                        {1.20f, 1.675f}, {1.185f, 1.70f}, {1.15f, 1.702f}, {1.11f, 1.675f}, {1.0f, 1.62f}, {.75f, 1.545f}, {.4f, 1.50f}, {.1f, 1.49f}}),
             stone, 32, .032f, 1.385f, 1.64f, -.05f);
        turn(m, turned({{.27f, 1.47f}, {.28f, 1.70f}, {.24f, 1.735f}, {.18f, 1.755f}, {.145f, 1.82f}, {.165f, 1.92f}, {.195f, 1.99f},
                        {.165f, 2.055f}, {.125f, 2.09f}, {.15f, 2.12f}, {.20f, 2.135f}, {.18f, 2.16f}}), stone, 12, .06f, 1.78f, 2.03f, .14f);
        turn(m, turned({{.15f, 2.15f}, {.26f, 2.165f}, {.42f, 2.215f}, {.56f, 2.29f}, {.625f, 2.345f}, {.66f, 2.355f}, {.68f, 2.373f},
                        {.668f, 2.394f}, {.64f, 2.394f}, {.60f, 2.365f}, {.48f, 2.31f}, {.25f, 2.27f}, {.06f, 2.26f}}),
             stone, 24, .036f, 2.165f, 2.34f, -.08f);
        // Bronze bud finial with imbricated scales.
        auto& f = mesh("Finial and spouts");
        Section bud = turned({{.09f, 2.25f}, {.10f, 2.40f}, {.07f, 2.43f}, {.055f, 2.46f}, {.085f, 2.49f}, {.118f, 2.55f}, {.112f, 2.62f},
                              {.075f, 2.70f}, {.035f, 2.755f}, {.018f, 2.77f}, {.002f, 2.772f}}, 7);
        loft(f, bud, 96, patina, bronze, [&](float u, Vec2 q) {
            float a = kTwoPi * u, k = (q.y - 2.48f) / .031f, row = std::floor(k);
            float scale = q.y > 2.48f && q.y < 2.74f ? .13f * (1 - (k - row)) * std::abs(std::cos(6 * a + kHalfPi * std::fmod(row, 2.f))) : 0;
            float r = q.x * (1 + scale);
            return Vec3{r * std::cos(a), r * std::sin(a), q.y};
        }, 0, true, true);
        for (int k = 0; k < 8; k++) spout(f, Mat4::rotation_z(eighth * k) * at(.60f, 0, .70f));
        // Submerged lights around the die.
        for (int k = 0; k < 8; k++) {
            Mat4 xf = Mat4::rotation_z(eighth * (k + .5f)) * at(1.55f, 0, floorZ) * Mat4::rotation_y(-.42f);
            append_mesh(f, geom_ops::make_cylinder(.085f, .085f, .075f, 28, 1, patina, bronze), xf);
            append_mesh(f, geom_ops::make_hollow_cylinder(.068f, .09f, .02f, 28, 1, polished, bronze), xf * at(0, 0, .07f));
            append_mesh(f, geom_ops::make_cylinder(.068f, .068f, .012f, 28, 1, lens, bronze), xf * at(0, 0, .072f));
        }
    }

    // Petalled mask and a flared pipe, facing +X.
    void spout(Mesh& m, const Mat4& xf) {
        Mat4 face = xf * Mat4::rotation_y(kHalfPi);
        Section boss = turned({{.118f, -.01f}, {.12f, .008f}, {.105f, .020f}, {.085f, .017f}, {.068f, .030f}, {.050f, .043f}, {.03f, .05f}, {.002f, .052f}}, 4);
        append_mesh(m, grid(72, int(boss.size()) - 1, patina, bronze, [&](float u, float v, SurfaceAttrs& a) {
            Vec2 q = boss[std::lround(v * (boss.size() - 1))];
            float t = kTwoPi * u, petal = 1 + .13f * smoothstep(.05f, .1f, q.x) * std::abs(std::cos(5 * t));
            a.wear = wear * .6f;
            a.drip_factor = .7f;
            return Vec3{q.x * petal * std::cos(t), q.x * petal * std::sin(t), q.y};
        }, true), face);
        std::vector<Vec2> ring;
        for (int i = 0; i < 14; i++) ring.push_back({.021f * std::cos(kTwoPi * i / 14), .021f * std::sin(kTwoPi * i / 14)});
        std::vector<SweepKnot> path{{{.02f, 0, 0}, Vec2(1.15f)}, {{.09f, 0, .022f}, Vec2(1)}, {{.16f, 0, .020f}, Vec2(.92f)}, {{.205f, 0, -.004f}, Vec2(1.05f)}, {{.222f, 0, -.022f}, Vec2(1.32f)}};
        SweepOptions o;
        o.material = polished;
        o.part = bronze;
        append_mesh(m, geom_ops::sweep_profile(ring, path, o), xf);
        append_mesh(m, geom_ops::make_hollow_cylinder(.020f, .031f, .016f, 20, 1, patina, bronze), face * at(0, 0, .055f));
    }

    struct Splash {
        Vec2 p;
        float strength;
    };
    std::vector<Splash> plunge{};

    float ripple(Vec2 p, float level, float z) const {
        float h = .0018f * gradient_noise(phase + Vec3{p.x * 5.3f, p.y * 4.1f, z}) + .0011f * gradient_noise(phase + Vec3{p.x * 13, p.y * 15, z});
        if (!flowing) return level + h;
        for (auto& s : plunge) {
            float d = length(p - s.p);
            h += s.strength * .0085f * std::exp(-1.9f * d) * std::cos(43 * d - s.p.x * 9) / (1 + 2.2f * d);
        }
        return level + h * (1 + env.wind_damage);
    }

    // Parcels leave the lip horizontally, then fall and break into beads.
    void stream(CurveSet& c, Seed key, Vec3 from, Vec3 speed, float land, float width, int strands) {
        float drop = from.z - land, time = (speed.z + std::sqrt(sq(speed.z) + 2 * 9.81f * drop)) / 9.81f;
        Vec3 side = normalize(cross(speed + Vec3{0, 0, 1e-4f}, Z));
        Vec3 breeze = Vec3{.10f, -.05f, 0} * (.25f + env.wind_damage);
        for (int i = 0; i < strands; i++) {
            Rng r(key.child(i));
            float offset = r.range(-1, 1), pace = r.range(.90f, 1.09f), phaseShift = r.uniform() * kTwoPi;
            float start = i < strands / 3 ? 0 : r.range(0, .55f), end = i < strands / 3 ? 1 : std::min(1.f, start + r.range(.18f, .5f));
            std::vector<Vec3> path;
            std::vector<float> radius;
            int n = 14;
            for (int j = 0; j <= n; j++) {
                float t = time * lerpf(start, end, float(j) / n), k = t / time;
                Vec3 p = from + speed * (t * pace) - Z * (.5f * 9.81f * t * t) + breeze * (t * t * 4);
                // Surface tension draws the sheet into a cord below the lip.
                p += side * (offset * width * (1 - .62f * smoothstep(0, .45f, k) + .3f * k * k) + .0045f * k * std::sin(17 * k + phaseShift));
                p.z = std::max(p.z, land - .004f);
                path.push_back(p);
                radius.push_back((.0036f - .0014f * k) * (1 + .38f * std::sin(29 * k + phaseShift)) * std::sqrt(std::max(.03f, std::sin(kPi * (.06f + .88f * j / n)))));
            }
            c.add_strand(path, radius, r.range(-.3f, .3f));
        }
    }

    void hydraulics() {
        CurveSet c;
        c.name = "Falling water";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = spray;
        c.part = fall;
        std::vector<std::pair<Vec3, float>> hits;
        auto lip = [&](const Bowl& b, int count, float land, float turnBy, int strands) {
            for (int i = 0; i < count; i++) {
                Rng r(seed.child("lip", count * 100 + i));
                float a = kTwoPi * (i + turnBy) / count, gain = r.range(.72f, 1.15f), out_speed = r.range(.24f, .33f);
                Vec3 d{std::cos(a), std::sin(a), 0};
                stream(c, seed.child("fall", count * 100 + i), d * (b.radius + .012f) + Z * (b.lip + .006f), d * out_speed, land, .034f * gain, int(strands * gain));
                float time = std::sqrt(2 * (b.lip - land) / 9.81f);
                Vec3 hit = d * (b.radius + .012f + out_speed * time);
                hits.push_back({{hit.x, hit.y, land}, gain});
            }
        };
        if (flowing) {
            lip(lower, 16, waterZ, .5f, 26);
            lip(upper, 8, lower.level, .5f, 20);
            for (int k = 0; k < 8; k++) {
                float a = eighth * k;
                Vec3 d{std::cos(a), std::sin(a), 0};
                stream(c, seed.child("jet", k), d * .828f + Z * .672f, d * .95f - Z * .35f, waterZ, .010f, 16);
                hits.push_back({{d.x * .97f, d.y * .97f, waterZ}, .8f});
            }
            // Low bubbling head over the bud.
            for (int i = 0; i < 90; i++) {
                Rng r(seed.child("crown", i));
                float a = r.uniform() * kTwoPi, lift = r.range(.9f, 1.75f), spread = r.range(.15f, .55f);
                stream(c, seed.child("crown strand", i), {0, 0, 2.77f}, {std::cos(a) * spread, std::sin(a) * spread, lift}, upper.level, .004f, 2);
            }
        }
        for (auto& [p, gain] : hits)
            if (p.z == waterZ) plunge.push_back({{p.x, p.y}, gain});
        auto& w = mesh("Pool surface");
        w = grid(440, 96, pool, water, [&](float u, float v, SurfaceAttrs&) {
            float a = -kTwoPi * u, r = lerpf(.55f, basin + .006f, std::pow(v, .8f)) * octagon(a);
            Vec2 p{r * std::cos(a), r * std::sin(a)};
            return Vec3{p.x, p.y, ripple(p, waterZ, 0)};
        }, true);
        w.name = "Pool surface";
        for (const Bowl& b : {lower, upper}) {
            plunge.clear();
            if (b.level == lower.level)
                for (auto& [p, gain] : hits)
                    if (p.z == lower.level) plunge.push_back({{p.x, p.y}, gain});
            auto& s = mesh("Bowl water");
            s = grid(150, 34, pool, water, [&](float u, float v, SurfaceAttrs&) {
                float a = -kTwoPi * u, r = lerpf(.09f, b.radius - .055f, v);
                Vec2 p{r * std::cos(a), r * std::sin(a)};
                return Vec3{p.x, p.y, ripple(p, b.level, b.level)};
            }, true);
            s.name = "Bowl water";
        }
        if (c.empty()) return;
        out.curves.push_back(std::move(c));
        // Beads thrown up where each fall lands.
        Prototype bead;
        bead.name = "Splash bead";
        RockOptions o;
        o.subdivisions = 1;
        o.fracture_planes = 0;
        o.ridge_strength = o.micro_roughness = o.flatten_bottom = 0;
        o.material = spray;
        o.part = fall;
        bead.meshes.push_back(geom_ops::make_displaced_rock(seed.child("bead"), Vec3(1), o));
        size_t id = repeat(std::move(bead));
        for (size_t h = 0; h < hits.size(); h++)
            for (int i = 0; i < 90; i++) {
                Rng r(seed.child("splash", h * 100 + i));
                Vec2 d = r.disk();
                float reachOut = .024f + .12f * std::pow(r.uniform(), 2.2f), up = std::pow(r.uniform(), 3.f);
                float size = .0016f + .0042f * std::pow(r.uniform(), 2.f);
                Vec3 p = hits[h].first + Vec3{d.x * reachOut, d.y * reachOut, .003f + .075f * up};
                out.instances[id].add(Mat4::translation(p) * Mat4::scale({size, size, size * (p.z < hits[h].first.z + .008f ? .5f : 1.2f)}));
            }
    }

    void traces() {
        Prototype coin;
        coin.name = "Coin";
        coin.meshes.push_back(geom_ops::make_cylinder(.0125f, .0125f, .0018f, 18, 1, polished, litter));
        size_t copper = repeat(std::move(coin));
        Prototype nickel;
        nickel.name = "Silver coin";
        nickel.meshes.push_back(geom_ops::make_cylinder(.0115f, .0115f, .0018f, 18, 1, silver, litter));
        size_t white = repeat(std::move(nickel));
        for (int i = 0; i < 260; i++) {
            Rng r(seed.child("coin", i));
            float a = r.uniform() * kTwoPi, d = lerpf(1.0f, basin - .1f, std::sqrt(r.uniform())), tone = r.range(.35f, 1.f);
            float tilt = r.range(-.12f, .12f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            out.instances[r.chance(.55f) ? copper : white].add(at(d * std::cos(a), d * std::sin(a), floorZ + .013f) * Mat4::rotation_x(tilt), st);
        }
        std::array<size_t, 3> leaves;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .5f);
            Prototype p;
            p.name = "Fallen leaf";
            auto m = grid(6, 8, leaf, litter, [&](float u, float v, SurfaceAttrs&) {
                float s = 2 * u - 1, w = .027f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .7f))), .85f);
                return Vec3{s * w, .078f * (v - .5f), .004f + .015f * curl * (s * s + sq(2 * v - 1))};
            });
            m.double_sided = true;
            p.meshes.push_back(std::move(m));
            leaves[i] = repeat(std::move(p));
        }
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        for (int i = 0; i < int(55 + 500 * autumn); i++) {
            Rng r(seed.child("leaf", i));
            float a = r.uniform() * kTwoPi, tone = r.range(.5f, 1.3f), hue = r.range(.8f, 1.4f), yaw = r.uniform() * kTwoPi, k = r.range(.6f, 1.2f);
            bool afloat = r.chance(.22f);
            float d = afloat ? (basin - .05f - std::abs(r.normal(0, .14f))) * octagon(a)
                             : r.chance(.45f) ? (reach + .03f + std::abs(r.normal(0, .10f))) * octagon(a) : lerpf(reach * 1.09f, field, r.uniform());
            InstanceState st;
            st.tint_scale = {tone, tone * hue, tone};
            out.instances[leaves[i % 3]].add(at(d * std::cos(a), d * std::sin(a), afloat ? waterZ + .003f : .036f) * Mat4::rotation_z(yaw) * Mat4::scale(k), st);
        }
    }

    void build() {
        out.meshes.reserve(96); // Frames hold references into this list.
        pavers();
        masonry();
        pedestal();
        hydraulics();
        traces();
        CutoutVolume pad;
        pad.half_extents = {field - .3f, field - .3f, 1};
        pad.blend_width = 1.6f;
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 40;
        hint.slope_deg = 0;
        hint.relief_amplitude = .03f;
        hint.ground_material = hint.accent_material = mat_id(B::GravelRoad);
        hint.accent_radius = 4.5f;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 8;
        hint.preferred_target_z = 1.0f;
        out.estimated_mass_kg = 2300. * 8 * facet * (reach * reach - basin * basin) * .4 + 2300 * 1.4 + 998 * 8 * facet * basin * basin * (waterZ - floorZ);
        geom_ops::populate_surface_attrs(out);
        // Setts shed water into the joints; keep ground damp to the masonry foot.
        for (auto& m : out.meshes) {
            if (m.name == "Radial setts")
                for (auto& a : m.attrs) a.height_above_ground = .75f;
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "pedestrian_plaza_fountain";
    out.category = "structure.urban";
    Fountain{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pedestrian_plaza_fountain", "structure.urban",
                    "Octagonal tiered cast-stone fountain with rippled pool, bronze spouts and radial granite paving",
                    generate)
