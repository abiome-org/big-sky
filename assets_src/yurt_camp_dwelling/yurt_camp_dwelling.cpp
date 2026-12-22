#include "sierra/structure_gen.hpp"

#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
constexpr Vec3 Z{0, 0, 1};
constexpr int kRafters = 42;
constexpr float kDoorHalf = .53f, kStove = -2.5f; // stove azimuth
constexpr float kBelts[]{.42f, 1.08f, 1.72f};

float sq(float x) { return x * x; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
// Tints and highlights stay below total reflection.
Vec4 matte(Vec4 c) { return {std::min(c.x, .92f), std::min(c.y, .92f), std::min(c.z, .92f), std::min(c.w, .92f)}; }
// Azimuth is measured from the door (+Y), increasing toward +X.
Vec3 radial(float a) { return {std::sin(a), std::cos(a), 0}; }
float crown_radius(float R) { return .245f * R; }
float eave_radius(float R) { return R + .13f; }

struct Yurt {
    StructureKit& kit;
    const float stove_chance, solar, tarp;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const Vec3 phase = kit.phase;
    const float wear = kit.wear, R = p.width / 2, deckR = R + .95f, deckZ = p.foundation_height, tall = p.eave_height - deckZ - .03f;
    const float crownR = crown_radius(R), eaveR = eave_radius(R), eaveZ = p.eave_height, crownZ = p.ridge_height;
    const float pitch = (crownZ - eaveZ) / (eaveR - crownR); // rise over run
    const bool flue = Rng(seed.child("stove")).chance(stove_chance);

    const PartId webbing = kit.asset.register_part("Tension webbing", "building.fastener");
    const PartId crown = kit.asset.register_part("Crown ring and dome", "building.skylight");
    const PartId window = kit.asset.register_part("Clear vinyl windows", "building.window");
    const PartId deck = kit.asset.register_part("Round timber deck", "building.deck");
    const PartId camp = kit.asset.register_part("Firewood and camp goods", "object.camp");

    Vec4 albedo(MaterialId id) const {
        auto& r = kit.materials.get(id).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }
    const MaterialId web = kit.materials.finish(B::DarkInterior, "polyester_webbing", {.1f, .078f, .048f}, .27f, .9f);
    const MaterialId clear = kit.materials.finish(B::DarkInterior, "window_vinyl", {.03f, .033f, .031f}, .06f, .16f);
    const MaterialId lath = kit.materials.finish(B::WeatheredTimber, "khana_lath", {.33f, .215f, .115f}, .46f, .7f);
    const MaterialId cedar = kit.materials.finish(B::WeatheredTimber, "deck_cedar", {.225f, .152f, .092f}, .38f, .8f);
    const MaterialId frame = kit.materials.finish(B::WeatheredTimber, "treated_framing", {.17f, .128f, .078f}, .32f, .86f);
    const MaterialId stain = kit.materials.finish(B::WeatheredTimber, "door_fir", {.215f, .095f, .04f}, .36f, .5f);
    const MaterialId bark = kit.materials.finish(B::PonderosaBarkOuter, "split_bark", {.09f, .06f, .038f}, .2f, .92f);
    const MaterialId split = kit.materials.finish(B::PonderosaSapwood, "split_heartwood", {.36f, .235f, .12f}, .48f, .82f);
    const MaterialId steel = kit.materials.finish(B::GalvanizedSteel, "stainless_flue", {.36f, .36f, .355f}, .35f, .36f);
    const MaterialId iron = kit.materials.finish(B::DarkInterior, "black_iron", {.024f, .023f, .022f}, .033f, .55f);
    const MaterialId dome = kit.materials.finish(B::ArchitecturalGlass, "acrylic_dome", {.045f, .045f, .045f}, .045f, .04f);

    // Fabric stands proud over crossed lath and dishes inward between it. `shade` returns rib, belt nip and wrinkle.
    float skin(float a, float z, Vec3* shade = nullptr) const {
        float s = a * R, nip = 0;
        float d = std::remainder((s + .8f * z) / .31f, 1.f), e = std::remainder((s - .8f * z) / .31f, 1.f), rib = std::exp(-sq(d) / .012f) + std::exp(-sq(e) / .012f);
        for (float b : kBelts) nip = std::max(nip, std::exp(-sq((z - b) / .06f)));
        Vec3 q = phase + Vec3{s, 0, z};
        float slack = std::exp(-z / .13f) + .7f * std::exp(-(tall - z) / .1f);
        float wrinkle = gradient_noise(q * Vec3{8, 1, 1.4f}) * (.0055f + .014f * slack) + .005f * gradient_noise(q * Vec3{3, 1, 2.4f});
        if (shade) *shade = {rib, nip, wrinkle};
        return R + .0085f * std::min(rib, 1.25f) - .011f * nip + wrinkle + .012f * std::exp(-z / .05f);
    }

    void walls() {
        const float gap = std::asin((kDoorHalf + .02f) / R);
        const Vec4 cloth = albedo(kit.mat.wall);
        std::vector<Vec4> color;
        // Descending azimuth keeps the cloth normal outside.
        auto g = make_grid(int((kTwoPi - 2 * gap) * R / .034f), 50, kit.mat.wall, kit.parts.wall, [&](float u, float v, SurfaceAttrs& t) {
            float a = lerpf(kTwoPi - gap, gap, u), z = tall * v;
            Vec3 k, q = phase + Vec3{a * R, 0, z};
            float r = skin(a, z, &k), seam = std::exp(-sq(std::remainder(a * R, 1.62f) / .012f));
            float run = std::max(0.f, fbm(q * Vec3{7, 1, .5f}, 3));
            float dirt = saturate(wear * (.7f * std::exp(-z / .2f) * (.7f + fbm(q * 3.f, 3)) + .55f * run + .12f));
            color.push_back(matte(mix(cloth * (1 + .085f * k.x - .1f * k.y - .13f * seam), {.13f, .11f, .068f, .22f}, dirt)));
            t.color_jitter = .25f * fbm(q * 1.1f, 3);
            return radial(a) * (r + .003f * seam) + Z * (deckZ + z);
        });
        g.vertex_albedo = std::move(color);
        kit.group("Canvas wall", kit.parts.wall).add(g);

        auto b = kit.group("Tension bands", webbing);
        for (float z : kBelts) {
            b.add(make_grid(420, 3, web, webbing, [&](float u, float v, SurfaceAttrs& t) {
                float a = lerpf(kTwoPi - gap, gap, u), lift = v == 0 || v == 1 ? 0 : .0105f;
                t.color_jitter = .4f * gradient_noise(phase + Vec3{a * 40, z, v * 3});
                return radial(a) * (skin(a, z) + lift) + Z * (deckZ + z + (v - .5f) * .06f + .006f * std::sin(a * 5 + z * 9));
            }));
            // Ratchets draw every belt against the door jamb.
            for (float s : {-1.f, 1.f}) {
                auto k = b.facing(radial(s * (gap + .1f)) * (R + .008f) + Z * (deckZ + z), radial(s * (gap + .1f)));
                k.box({0, 0, .018f}, {.1f, .058f, .026f}, steel, .004f);
                k.rod({0, -.036f, .03f}, {0, .036f, .03f}, .013f, iron);
                k.box({s * .025f, 0, .043f}, {.07f, .05f, .008f}, steel, .003f);
                k.box({-s * .05f, -.09f, .012f}, {.04f, .18f, .003f}, web, .001f);
            }
        }
        // window_ratio sets how many stock openings share the wall behind the door.
        constexpr float wide = .95f, high = .82f;
        const float first = std::max(.82f, (kDoorHalf + .9f) / R);
        const int most = 1 + int((kTwoPi - 2 * first) * R / (wide + .45f));
        const int n = std::clamp(int(std::lround(p.window_ratio * kTwoPi * R * tall / (wide * high))), 0, most);
        for (int i = 0; i < n; ++i) glaze(n > 1 ? lerpf(first, kTwoPi - first, float(i) / (n - 1)) : kPi, .62f * tall, wide / 2, high / 2, i);
    }

    // Vinyl light with a welded border. The storm flap is rolled above it, or let down with style=closed.
    void glaze(float azimuth, float mid, float w, float h, int id) {
        auto f = kit.group("Window assembly", window);
        const bool closed = p.style == "closed";
        auto around = [&](float s, float r, float z) { return radial(azimuth + s / R) * (R + r) + Z * (deckZ + z); };
        auto patch = [&](float w0, float w1, float z0, float z1, float lift, MaterialId m, int nx, int nz, float amp) {
            f.add(make_grid(nx, nz, m, window, [&](float u, float v, SurfaceAttrs& t) {
                float s = lerpf(w1, w0, u), z = lerpf(z0, z1, v), n = gradient_noise(phase + Vec3{(azimuth * R + s) * 4, float(id), z * 4});
                t.color_jitter = .3f * n;
                return around(s, .013f + lift + amp * n, z);
            }));
        };
        patch(-w - .06f, w + .06f, mid - h - .06f, mid - h, .006f, web, 30, 2, .002f);
        patch(-w - .06f, w + .06f, mid + h, mid + h + .06f, .006f, web, 30, 2, .002f);
        patch(-w - .06f, -w, mid - h, mid + h, .006f, web, 2, 24, .002f);
        patch(w, w + .06f, mid - h, mid + h, .006f, web, 2, 24, .002f);
        patch(-w, w, mid - h, mid + h, -.003f, clear, 40, 30, .005f);
        if (closed) patch(-w - .08f, w + .08f, mid - h - .09f, mid + h + .1f, .026f, kit.mat.wall, 44, 40, .013f);
        else lattice(f, azimuth, mid, w, h);
        f.add(make_grid(60, 26, kit.mat.wall, window, [&](float u, float v, SurfaceAttrs& t) {
            float s = lerpf(-w - .07f, w + .07f, u), th = v * kTwoPi, thick = closed ? .016f : .034f;
            float r = thick + .006f * gradient_noise(phase + Vec3{s * 9, th, float(id)}) - .006f * std::exp(-sq(std::remainder(s + .28f, .56f) / .02f));
            t.color_jitter = -.2f + .4f * gradient_noise(phase + Vec3{s * 30, th * 3, float(id)});
            return around(s, .018f + thick + r * std::cos(th), mid + h + .095f + r * std::sin(th) - .012f * std::cos(s * 6));
        }));
        for (float s : {-.28f, .28f}) {
            auto t = f.facing(around(s, .052f, mid + h + .09f), radial(azimuth + s / R));
            t.box({0, 0, closed ? -.002f : .034f}, {.022f, .066f, .004f}, web, .001f);
            if (!closed) t.box({-.004f, -.08f, .03f}, {.016f, .12f, .003f}, web, .001f, -.2f);
        }
    }
    // Wall lath silhouetted behind the film. Short chords follow the curve instead of cutting through it.
    void lattice(Frame f, float azimuth, float mid, float w, float h) {
        const Vec3 n = radial(azimuth);
        for (float side : {-1.f, 1.f})
            for (int i = -8; i <= 8; ++i) {
                float reach = (w - .012f) / .8f, center = -side * i * .31f / .8f, lo = std::max(-h, center - reach), hi = std::min(h, center + reach);
                auto on_wall = [&](float z) { return radial(azimuth + (i * .31f + side * .8f * z) / R) * (R + .0115f) + Z * (deckZ + mid + z); };
                for (int j = 0; j < 6 && hi - lo > .03f; ++j) {
                    Vec3 a = on_wall(lerpf(lo, hi, j / 6.f)), b = on_wall(lerpf(lo, hi, (j + 1) / 6.f)), d = normalize(b - a);
                    f.beam(a + n * .005f - d * .001f, b + n * .005f + d * .001f, .03f, .01f, lath, n, .002f, .2f);
                }
            }
    }

    float roof_z(float r) const { return eaveZ + (eaveR - r) * pitch; }
    float drape(float a, float r) const {
        float rib = std::pow(std::abs(std::cos(a * kRafters / 2)), 5.f), t = saturate((r - crownR) / (eaveR - crownR));
        float belly = std::sin(kPi * std::min(1.f, t * 1.05f)) * .05f;
        return -.017f * t * (1 - rib) - belly + .012f * gradient_noise((phase + radial(a) * r) * 2.4f) * t + .004f * gradient_noise(Vec3{a * 60, r * 1.5f, 2} + phase) * t;
    }

    void roof() {
        const Vec4 cloth = albedo(kit.mat.roof);
        std::vector<Vec4> color;
        constexpr int nu = kRafters * 10;
        auto g = make_grid(nu, 44, kit.mat.roof, kit.parts.roof, [&](float u, float v, SurfaceAttrs& t) {
            float a = u * kTwoPi, r = lerpf(crownR - .06f, eaveR, v);
            Vec3 e = radial(a);
            float seam = std::exp(-sq(std::remainder(a, kTwoPi / 14) * r / .017f)), rib = std::pow(std::abs(std::cos(a * kRafters / 2)), 9.f);
            float run = fbm(phase + Vec3{a * 17, r * .55f, 1}, 4), blot = fbm((phase + e * r) * 1.15f, 4);
            float soot = flue ? std::exp(-length_sq(e * r - radial(kStove) * .54f * R) / .28f) : 0, collar = std::exp(-(r - crownR) / .1f);
            float dirt = saturate(wear * (.2f + .85f * std::max(0.f, run) + .65f * std::max(0.f, blot) + .4f * soot + .3f * collar));
            color.push_back(matte(mix(cloth * (1 - .14f * seam + .05f * rib), {.185f, .165f, .115f, .27f}, dirt)));
            t.color_jitter = .25f * blot;
            return e * r + Z * (roof_z(r) + drape(a, r) + .004f * seam);
        });
        g.vertex_albedo = std::move(color);
        kit.group("Conical roof canvas", kit.parts.roof).add(g);
        // Weighted valance falls outside the wall and scallops between lacing.
        auto drop = [&](float a, float v) {
            float pull = std::abs(std::sin(a * kRafters / 2)), fold = gradient_noise(phase + Vec3{a * 14, v, 5});
            float r = eaveR + .004f + v * (.022f + .02f * fold) - .018f * v * (1 - pull);
            return radial(a) * r + Z * (eaveZ + drape(a, eaveR) - v * (.2f - .02f * pull));
        };
        kit.group("Eave valance", kit.parts.trim).add(make_grid(nu, 7, kit.mat.trim, kit.parts.trim, [&](float u, float v, SurfaceAttrs& t) {
            float a = u * kTwoPi;
            t.color_jitter = .45f * gradient_noise(phase + Vec3{a * 22, v * 2, 8}) + .25f * float(v > .85f);
            return drop(-a, v);
        }));
        CurveSet cord;
        cord.name = "Roof lacing cord";
        cord.type = CurveSet::CurveType::RoundBSpline;
        cord.material = web;
        cord.part = webbing;
        std::vector<Vec3> zig, rope;
        for (int i = 0; i <= 2 * kRafters; ++i) {
            float a = i * kPi / kRafters;
            if (std::min(a, kTwoPi - a) * R < kDoorHalf + .2f) continue;
            zig.push_back(i & 1 ? radial(a) * (R + .035f) + Z * (deckZ + kBelts[2] + .03f) : drop(a, .97f) + radial(a) * .006f);
        }
        for (int i = 0; i <= 240; ++i) rope.push_back(drop(i * kTwoPi / 240, .9f) + radial(i * kTwoPi / 240) * .006f);
        cord.add_strand(zig, std::vector<float>(zig.size(), .0034f));
        cord.add_strand(rope, std::vector<float>(rope.size(), .005f));
        kit.asset.curves.push_back(std::move(cord));
        skylight();
        if (kit.env.snow_load < .05f) return;
        kit.group("Roof snow", kit.parts.roof).add(make_grid(180, 34, kit.mat.snow, kit.parts.roof, [&](float u, float v) {
            float a = u * kTwoPi, r = lerpf(crownR + .07f, eaveR - .02f, v), rim = saturate(std::min(v, 1 - v) * 9);
            return radial(a) * r + Z * (roof_z(r) + drape(a, r) - .008f + .2f * kit.env.snow_load * std::sqrt(rim) * (.8f + .5f * fbm(phase + radial(a) * r, 3)));
        }));
    }

    void skylight() {
        auto f = kit.group("Crown ring and dome", crown);
        auto torus = [&](float r, float z, Vec2 half, MaterialId m, float power) {
            f.add(make_grid(96, 16, m, crown, [&](float u, float v, SurfaceAttrs& t) {
                float a = u * kTwoPi, b = v * kTwoPi, c = std::cos(b), s = std::sin(b);
                float k = 1 / std::pow(std::pow(std::abs(c), power) + std::pow(std::abs(s), power), 1 / power);
                t.color_jitter = .3f * gradient_noise(phase + Vec3{a * 9, b, r});
                return radial(-a) * (r + half.x * c * k) + Z * (z + half.y * s * k);
            }));
        };
        torus(crownR, crownZ + .01f, {.055f, .05f}, kit.mat.roof, 4);
        torus(crownR - .012f, crownZ + .07f, {.036f, .032f}, lath, 6);
        torus(crownR - .004f, crownZ + .108f, {.027f, .008f}, steel, 3);
        torus(crownR - .13f, crownZ - .03f, {.04f, .05f}, lath, 6);
        float rise = .3f * crownR / .8f, rad = crownR - .015f, sphere = (sq(rad) + sq(rise)) / (2 * rise);
        f.add(make_grid(96, 22, dome, crown, [&](float u, float v) {
            float r = rad * (1 - v) + 1e-4f;
            return radial(-u * kTwoPi) * r + Z * (crownZ + .112f + std::sqrt(sq(sphere) - sq(r)) - sphere + rise);
        }));
        // Crossed spokes brace the compression ring under the dome.
        for (int i = 0; i < 4; ++i) {
            Vec3 d = radial(i * kPi / 4 + .2f) * (crownR - .02f), z = Z * (crownZ + .03f);
            f.rod(z - d, z + d, .016f, lath, 8);
        }
        for (int i = 0; i < 12; ++i) {
            Vec3 at = radial(i * kTwoPi / 12) * (crownR - .008f) + Z * (crownZ + .114f);
            f.rod(at, at + Z * .008f, .009f, iron, 8);
        }
        // Rafters show faintly through the dome and end in the ring.
        auto r = kit.group("Radial rafters", kit.parts.frame);
        for (int i = 0; i < kRafters; ++i) {
            Vec3 e = radial(i * kTwoPi / kRafters);
            r.rod(e * (crownR - .06f) + Z * (crownZ - .075f), e * (R - .02f) + Z * (roof_z(R) - .1f), .02f, lath, 6);
        }
    }

    // Insulated flue with a flashed boot, storm collar, spark screen and two stays.
    void stove() {
        auto f = kit.group("Stovepipe", kit.parts.chimney);
        const float r = .54f * R;
        const Vec3 base = radial(kStove) * r + Z * (roof_z(r) - .07f);
        const float top = crownZ + .72f - base.z;
        auto q = f.offset(base.x, base.y, base.z), boot = f.slope(base + Z * .055f, radial(kStove), pitch);
        boot.box({}, {.52f, .56f, .008f}, iron, .003f);
        boot.rod({}, {0, 0, .03f}, .2f, iron, 32, 0, .8f);
        q.rod({0, 0, -.05f}, {0, 0, .27f}, .165f, steel, 36, 0, .68f);
        q.rod({0, 0, .2f}, {0, 0, top}, .102f, steel, 36);
        for (float z = .33f; z < top - .1f; z += .62f) q.rod({0, 0, z}, {0, 0, z + .045f}, .108f, steel, 36, -.35f);
        q.rod({0, 0, top}, {0, 0, top + .09f}, .078f, iron, 24);
        q.rod({0, 0, top + .08f}, {0, 0, top + .1f}, .16f, steel, 36);
        q.rod({0, 0, top + .1f}, {0, 0, top + .16f}, .16f, steel, 36, 0, .18f);
        for (int i = 0; i < 28; ++i) q.rod(radial(i * kTwoPi / 28) * .112f + Z * (top - .01f), radial(i * kTwoPi / 28) * .112f + Z * (top + .09f), .0022f, iron, 5);
        q.rod({0, 0, top - .57f}, {0, 0, top - .53f}, .11f, iron, 30);
        for (float s : {-.66f, .66f}) {
            Vec3 foot = radial(kStove + s) * (.77f * R) + Z * (roof_z(.77f * R) + .01f);
            f.rod(base + Z * (top - .55f), foot, .006f, steel, 7);
            f.box(foot, {.06f, .06f, .012f}, iron, .002f);
        }
    }

    void rooftop() {
        auto f = kit.group("Roof attachments", kit.parts.solar);
        std::vector<Vec3> taken{{0, 0, crownR + .3f}}; // x, y and clearance
        if (flue) {
            stove();
            Vec3 at = radial(kStove) * (.54f * R);
            taken.push_back({at.x, at.y, .55f});
        }
        RoofSurface open;
        open.z = [this](float x, float y) {
            float r = length(Vec2{x, y});
            return roof_z(r) + drape(std::atan2(x, y), r);
        };
        open.n = [this](float x, float y) { return normalize(Vec3{x, y, 0} * (pitch / std::max(1e-3f, length(Vec2{x, y}))) + Z); };
        open.bounds = {{-.72f * eaveR, -.72f * eaveR}, {.72f * eaveR, .72f * eaveR}};
        const float run = eaveR - crownR, middle = crownR + .52f * run;
        // Lashed modules fan around the slope beside the flue.
        Rng r(seed.child("solar"));
        const float half = std::min(.55f, .33f * run), step = .74f / (middle - half);
        if (r.chance(solar))
            for (int i = 0, n = std::clamp(int(std::lround(solar * R)), 1, std::max(1, int(1.9f / step))); i < n; ++i) {
                float a = 2.1f + (i - .5f * (n - 1)) * step;
                Vec3 e = radial(a), at = e * middle + Z * (roof_z(middle) + .012f);
                auto seat = f.slope(at, e, pitch);
                add_solar_panel(kit, seat, .7f, 2 * half);
                for (float s : {-1.f, 1.f})
                    for (float t : {-1.f, 1.f}) seat.rod({s * .33f, t * half, .02f}, {s * .4f, t * (half + .16f), -.03f}, .004f, kit.mat.cord, 6);
                taken.push_back({at.x, at.y, half + .3f});
            }
        Rng q(seed.child("tarp"));
        if (q.chance(tarp)) {
            float side = lerpf(.55f, .8f, tarp) * run, a = q.range(-1.1f, .7f);
            Vec3 at = radial(a) * middle;
            add_repair_tarp(kit, f, open, seed.child("sheet"), {at.x, at.y}, {side * 1.25f, side}, -a, p.roof_weights > 0);
            taken.push_back({at.x, at.y, .7f * side});
        }
        auto surface = open;
        surface.n = [taken, open, rim = eaveR - .3f](float x, float y) {
            bool blocked = length(Vec2{x, y}) > rim;
            for (Vec3 t : taken) blocked |= length(Vec2{x - t.x, y - t.y}) < t.z;
            return blocked ? Z * -1 : open.n(x, y); // no seat here
        };
        scatter_roof_clutter(kit, f, surface, seed.child("clutter"));
    }

    // Half-glazed fir door in a deep jamb that joins the round wall.
    void entry() {
        constexpr float h = 2.03f, w = .92f;
        const float scale = std::min(1.f, (tall - .06f) / 2.06f);
        auto f = kit.group("Entry door", kit.parts.door).facing({0, std::sqrt(sq(R) - sq(kDoorHalf)) + .035f, deckZ}, {0, 1, 0}).local(Mat4::scale(Vec3{1, scale, 1}));
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w / 2 + .035f), (h + .06f) / 2, 0}, {.07f, h + .06f, .19f}, frame, .005f, .2f * s);
            f.box({s * (w / 2 + .075f), (h + .1f) / 2, .1f}, {.11f, h + .1f, .024f}, lath, .004f, -.25f);
            // Canvas return laced to the jamb.
            f.box({s * (w / 2 + .115f), 1.05f, -.055f}, {.05f, 2.1f, .1f}, kit.mat.wall, .012f, -.1f);
        }
        f.box({0, h + .045f, 0}, {w + .14f, .07f, .19f}, frame, .005f);
        f.box({0, h + .085f, .1f}, {w + .3f, .12f, .028f}, lath, .004f, -.1f);
        f.box({0, .018f, .055f}, {w + .1f, .036f, .28f}, frame, .006f, -.5f);
        if (tall > h + .2f) f.box({0, (h + .1f + tall) / 2, -.03f}, {w + .28f, tall - h - .1f, .02f}, kit.mat.wall, .004f);
        // Drip cap keeps roof runoff off the door head.
        f.offset(0, h + .165f, .16f).local(Mat4::rotation_x(.3f)).box({}, {w + .4f, .02f, .2f}, frame, .004f);
        auto d = f.offset(0, .045f, .02f);
        kit.record(StructureKit::Fixture::Kind::Door, f, {w, h});
        const MaterialId stain = kit.street_door(f, {.material = this->stain}).material;
        constexpr float H = h - .06f, stile = .115f, field = w - .016f - 2 * stile, gh = H - .13f - .995f, gy = .995f + gh / 2;
        for (float s : {-1.f, 1.f}) d.box({s * (w / 2 - .008f - stile / 2), H / 2, 0}, {stile, H, .044f}, stain, .004f, .15f * s);
        for (Vec2 rail : {Vec2{.12f, .24f}, Vec2{.92f, .15f}, Vec2{H - .065f, .13f}}) d.box({0, rail.x, 0}, {field, rail.y, .044f}, stain, .004f, -.15f);
        for (int i = 0; i < 6; ++i) d.box({(i - 2.5f) * field / 6, .54f, -.004f}, {field / 6 - .005f, .61f, .02f}, stain, .003f, Rng(seed.child("bead", i)).range(-.5f, .5f));
        d.box({0, gy, 0}, {.026f, gh, .034f}, stain, .003f);
        d.box({0, gy, 0}, {field, .026f, .034f}, stain, .003f);
        d.as(kit.parts.glass).offset(0, gy, .004f).pane(field, gh, kit.mat.glass);
        for (float y : {.25f, 1.f, 1.75f}) d.rod({w / 2 - .003f, y - .05f, .026f}, {w / 2 - .003f, y + .05f, .026f}, .009f, iron, 10);
        constexpr float k = .066f - w / 2;
        d.box({k, .97f, .025f}, {.045f, .19f, .007f}, iron, .003f);
        d.rod({k, .995f, .02f}, {k, .995f, .068f}, .009f, iron);
        d.rod({k - .004f, .995f, .068f}, {k + .105f, .985f, .068f}, .0085f, iron);
        d.rod({k, .92f, .022f}, {k, .92f, .034f}, .016f, iron, 14);
        // Enamel lantern on a wrought hook.
        auto l = f.offset(-w / 2 - .3f, 1.72f, .02f);
        l.rod({0, .22f, -.07f}, {0, .24f, .13f}, .006f, iron, 8);
        l.rod({0, .24f, .13f}, {0, .15f, .13f}, .0035f, iron, 6);
        l.rod({0, -.1f, .13f}, {0, -.04f, .13f}, .07f, iron, 20, 0, .85f);
        l.rod({0, -.04f, .13f}, {0, .09f, .13f}, .046f, kit.mat.glass, 20);
        l.rod({0, .09f, .13f}, {0, .155f, .13f}, .062f, iron, 20, 0, .4f);
    }

    void platform() {
        Prototype s;
        s.name = "Countersunk deck screw";
        Frame{s.meshes.emplace_back(), deck}.rod({0, 0, -.003f}, {0, 0, .0006f}, .0048f, iron, 8);
        const size_t screw = kit.repeat(std::move(s));
        auto f = kit.group("Deck boards", deck);
        constexpr float cover = .146f, joist = .61f;
        for (int n = int(deckR / cover) + 1, i = -n; i <= n; ++i) {
            Rng r(seed.child("board", i + 200));
            float y0 = i * cover, y1 = y0 + cover - .007f, tint = r.range(-.75f, .6f), z = deckZ + r.range(-.0025f, .0015f);
            if (std::min(std::abs(y0), std::abs(y1)) > deckR - .04f) continue;
            Vec3 q = r.unit_sphere() * 27;
            float joint = r.range(-.45f, .45f) * deckR;
            auto edge = [&](float y) { return std::sqrt(std::max(.0016f, sq(deckR) - sq(y))); };
            for (bool right : {false, true}) {
                float tone = tint + r.range(-.35f, .35f);
                auto lo = [&](float y) { return right ? joint + .002f : -edge(y); };
                auto hi = [&](float y) { return right ? edge(y) : joint - .002f; };
                f.add(make_grid(34, 4, cedar, deck, [&](float u, float v, SurfaceAttrs& t) {
                    float y = lerpf(y0, y1, v);
                    Vec3 at{lerpf(lo(y), hi(y), u), y, 0};
                    float grain = gradient_noise(q + at * Vec3{1.6f, 60, 1}), knot = smoothstep(.5f, .62f, gradient_noise(q + at * Vec3{4, 9, 1}));
                    float walk = std::exp(-sq(at.x / .55f)) * float(y > R), drip = std::exp(-sq((length(at) - eaveR) / .07f));
                    t.color_jitter = clampf(.55f * grain - .7f * knot - .4f * drip + .35f * walk, -1, 1);
                    t.wear = .4f * wear * drip;
                    at.z = z - .0014f * sq(2 * v - 1) + .0012f * grain - .004f * float(v == 0 || v == 1);
                    return at;
                }), tone);
                // The exposed board edges and rounded ends close the walking surface.
                for (int side = 0; side < 4; ++side)
                    f.add(make_grid(side < 2 ? 12 : 3, 1, cedar, deck, [&](float u, float v) {
                        float y = side == 0 ? y0 : side == 1 ? y1 : lerpf(y0, y1, side == 2 ? 1 - u : u);
                        float t = side == 0 ? u : side == 1 ? 1 - u : side == 2 ? 0.f : 1.f;
                        return Vec3{lerpf(lo(y), hi(y), t), y, z - .005f - .033f * (1 - v)};
                    }), tone - .2f);
                float ym = (y0 + y1) / 2;
                for (float x = -std::floor(deckR / joist) * joist; x < deckR; x += joist)
                    if (x > lo(ym) + .05f && x < hi(ym) - .05f && length(Vec2{x, ym}) > R - .1f)
                        for (float o : {-.036f, .036f}) kit.asset.instances[screw].add(Mat4::translation({x, ym + o, z - .0004f}));
            }
        }
        auto u = kit.group("Deck framing and footings", kit.parts.foundation);
        u.add(make_grid(180, 4, frame, u.part, [&](float s, float v, SurfaceAttrs& t) {
            float a = s * kTwoPi, z = deckZ - .2f + .16f * v, butt = std::exp(-sq(std::remainder(a, kTwoPi / 12) * deckR / .006f));
            t.color_jitter = .5f * gradient_noise(phase + Vec3{a * 3, z * 60, 0}) - .7f * butt;
            return radial(-a) * (deckR - .035f) + Z * z;
        }));
        for (float x = -std::floor(deckR / joist) * joist; x < deckR - .05f; x += joist)
            if (float half = std::sqrt(sq(deckR) - sq(x)) - .05f; half > .1f) u.box({x, 0, deckZ - .115f}, {.04f, 2 * half, .15f}, frame, .003f, .3f * std::sin(x * 7));
        for (float k : {-.72f, -.24f, .24f, .72f}) {
            float y = k * deckR, half = std::sqrt(sq(deckR) - sq(y)) - .12f;
            for (float o : {-.022f, .022f}) u.box({0, y + o, deckZ - .28f}, {2 * half, .04f, .18f}, frame, .003f, 8 * o);
            for (int i = 0, posts = std::max(2, int(std::ceil(2 * half / 1.9f))); i <= posts; ++i) {
                float x = lerpf(-half + .18f, half - .18f, float(i) / posts);
                if (deckZ > .5f) u.box({x, y, (deckZ - .27f) / 2}, {.12f, .12f, deckZ - .43f}, frame, .005f, -.2f);
                u.rod({x, y, -.6f}, {x, y, .1f}, .16f, kit.mat.concrete, 24, 0, .78f);
                u.box({x, y, .108f}, {.14f, .14f, .016f}, steel, .002f);
            }
        }
    }

    void stair() {
        auto f = kit.group("Entry steps", kit.parts.stairs);
        constexpr float run = .3f;
        const int n = std::max(2, int(std::round(deckZ / .185f)));
        const float rise = deckZ / n, y0 = deckR - .02f, low = y0 + run * (n - 1);
        for (int i = 1; i < n; ++i)
            for (int b : {0, 1})
                f.box({0, y0 + (i - .5f) * run + (b - .5f) * .147f + .02f, deckZ - i * rise - .019f}, {1.7f, .14f, .038f}, cedar, .005f, Rng(seed.child("tread", i * 2 + b)).range(-.5f, .6f));
        for (float x : {-.74f, 0.f, .74f}) f.beam({x, y0 - .06f, deckZ - .145f}, {x, y0 + run * n - .04f, -.055f}, .045f, .2f, frame, Z, .004f, .2f * x);
        f.box({0, y0 + run * n + .05f, .01f}, {1.8f, .6f, .1f}, kit.mat.concrete, .02f);
        // Peeled log newels carry one hand rail on each side.
        for (float s : {-1.f, 1.f}) {
            float x = s * .9f;
            auto log = [&](const char* tag, Vec3 a, Vec3 b, float r, float bow) { f.weathered_timber(seed.child(tag, int(s + 1)), a, b, {r, r}, lath, true, bow); };
            log("newel", {x, y0 - .12f, deckZ - .22f}, {x, y0 - .12f, deckZ + .98f}, .052f, .006f);
            log("low newel", {x, low, -.3f}, {x, low, rise + .95f}, .05f, .006f);
            log("handrail", {x, y0 - .24f, deckZ + .96f}, {x, low + .16f, rise + .79f}, .036f, .01f);
            log("midrail", {x, y0 - .12f, deckZ + .5f}, {x, low, rise + .47f}, .026f, .008f);
        }
    }

    // Two low plank chairs angled toward the view, and a door mat.
    void furniture() {
        auto f = kit.group("Deck furniture", camp);
        for (float a : {.66f, -.62f}) {
            Vec3 at = radial(a) * (R + .53f);
            auto c = f.offset(at.x, at.y, deckZ).local(Mat4::rotation_z(-a * .8f) * Mat4::scale(.86f));
            for (float s : {-1.f, 1.f}) {
                c.box({s * .25f, .2f, .19f}, {.028f, .09f, .4f}, lath, .004f);
                c.offset(s * .22f, -.02f, .24f).local(Mat4::rotation_x(.27f)).box({}, {.026f, .64f, .09f}, lath, .004f, .2f);
                c.box({s * .285f, -.02f, .5f}, {.1f, .6f, .02f}, lath, .006f, -.2f);
                c.box({s * .25f, -.24f, .35f}, {.028f, .05f, .3f}, lath, .004f);
            }
            for (int i = 0; i < 5; ++i) c.box({0, .22f - .098f * i, .37f - .027f * i}, {.48f, .086f, .018f}, lath, .004f, .25f * float(i % 3 - 1));
            for (int i = -2; i <= 2; ++i)
                c.offset(i * .092f, -.3f, .29f).local(Mat4::rotation_x(.36f) * Mat4::rotation_y(i * .035f))
                    .box({0, 0, .36f - .012f * i * i}, {.084f, .017f, .74f - .024f * i * i}, lath, .006f, .2f * float((i + 4) % 3 - 1));
        }
        f.box({0, R + .48f, deckZ + .008f}, {.82f, .5f, .016f}, iron, .005f);
        for (int i = -9; i <= 9; ++i) f.box({i * .041f, R + .48f, deckZ + .018f}, {.026f, .46f, .006f}, web, .002f, -.6f);
    }

    void firewood() {
        const size_t kinds = kit.asset.instances.size();
        for (int k = 0; k < 4; ++k) {
            Prototype billet;
            billet.name = "Split stove billet";
            Rng r(seed.child("billet", k));
            float spread = r.range(.95f, 1.6f), rad = r.range(.075f, .1f);
            Vec3 n = r.unit_sphere() * 13;
            Frame f{billet.meshes.emplace_back(), camp};
            // Bark follows the round face. Two riven planes meet at the pith.
            f.add(make_grid(12, 10, bark, camp, [&](float u, float v) {
                float a = (u - .5f) * 2 * spread, y = (v - .5f) * .4f, q = rad * (1 + .1f * gradient_noise(n + Vec3{a * 3, y * 14, 0}));
                return Vec3{q * std::sin(a), -y, q * std::cos(a)};
            }));
            for (float s : {-1.f, 1.f}) {
                f.add(make_grid(6, 12, split, camp, [&](float u, float v, SurfaceAttrs& t) {
                    float q = (s > 0 ? 1 - u : u) * rad, y = (v - .5f) * .4f, fray = .005f * gradient_noise(n + Vec3{q * 90, y * 9, s}) * float(u > 0 && u < 1);
                    t.color_jitter = .5f * gradient_noise(n + Vec3{q * 120, y * 5, s});
                    return Vec3{s * q * std::sin(spread) + fray * s, -y, q * std::cos(spread) - fray};
                }));
                f.add(make_grid(12, 3, split, camp, [&](float u, float v, SurfaceAttrs& t) {
                    float a = (u - .5f) * 2 * spread * s, q = rad * std::max(.001f, 1 - v);
                    t.color_jitter = .3f - .5f * float(v == 0);
                    return Vec3{q * std::sin(a), -s * .2f, q * std::cos(a)};
                }));
            }
            kit.repeat(std::move(billet));
        }
        // Rick stands on two rails beyond the west edge of the deck.
        const float cx = -deckR - .38f, cy = .35f;
        auto f = kit.group("Wood rick rails", camp);
        for (float o : {-1.f, 1.f}) {
            f.weathered_timber(seed.child("rick", int(o + 1)), {cx + .12f * o, cy - 1.15f, .04f}, {cx + .12f * o, cy + 1.15f, .04f}, {.045f, .045f}, bark, true);
            for (float e : {-1.f, 1.f})
                f.weathered_timber(seed.child("stake", int(2 * e + o + 3)), {cx + .13f * o, cy + e * 1.16f, -.25f}, {cx + .13f * o, cy + e * 1.19f, 1.05f}, {.03f, .03f}, bark, true);
        }
        int id = 0;
        for (int row = 0; row < 8; ++row)
            for (float y = -1.06f + .05f * (row & 1); y < 1.07f; y += .128f) {
                Rng r(seed.child("log", id++));
                if (row == 7 && r.chance(.55f)) continue;
                float roll = r.range(-3.1f, 3.1f), yaw = r.range(-.06f, .06f), dx = r.range(-.025f, .025f), dz = r.range(-.008f, .008f);
                float k = r.range(.9f, 1.12f), tone = r.range(.55f, 1.12f);
                InstanceState s;
                s.tint_scale = Vec3{1, .98f, .94f} * tone;
                s.nir_scale = tone;
                kit.asset.instances[kinds + r.range_int(0, 3)].add(
                    Mat4::translation({cx + dx, cy + y, .135f + row * .118f + dz}) * Mat4::rotation_z(kHalfPi + yaw) * Mat4::rotation_y(roll) * Mat4::scale(k), s);
            }
        // Chopping round, loose splits and a splitting maul.
        const Vec3 c{-deckR - .25f, 2.35f, 0}, head = c + Vec3{.02f, .03f, .43f};
        f.weathered_timber(seed.child("round"), c - Z * .06f, c + Z * .4f, {.2f, .19f}, bark, true, 0);
        f.rod(c + Z * .398f, c + Z * .405f, .188f, split, 28);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("loose", i));
            Vec2 d = r.disk() * .62f;
            float yaw = r.range(0, kTwoPi), roll = r.range(1.4f, 4.4f);
            if (length(d) > .3f)
                kit.asset.instances[kinds + i % 4].add(Mat4::translation(c + Vec3{d.x, d.y, .055f}) * Mat4::rotation_z(yaw) * Mat4::rotation_y(roll));
        }
        f.rod(head, c + Vec3{-.32f, .62f, .86f}, .0155f, lath, 12);
        f.local(Mat4::translation(head) * Mat4::rotation_z(.45f)).box({}, {.05f, .19f, .055f}, iron, .008f);
    }

    void ground() {
        const float site = p.site_context, core = .6f * deckR, reach = deckR - core + 2 * site;
        add_flatten_cutout(kit.asset, {{-deckR, -deckR}, {deckR, deckR}}, site > .01f ? -.045f : 0, lerpf(.2f, 1.3f, site), lerpf(1.8f, 2.6f, site));
        auto& h = kit.asset.terrain_hint;
        h.patch_radius = std::max(26.f, 4.3f * p.width);
        h.accent_radius = 0;
        h.slope_deg = 1.6f;
        h.relief_amplitude = .4f;
        h.grass_density = 2;
        h.scatter_grass = site > .01f;
        h.preferred_camera_dist = 2.15f * p.width;
        h.preferred_target_z = .53f * crownZ;
        // The apron drains around a rectangle. This one is small enough for the round deck to hide its groove.
        if (!add_feathered_apron(kit, {{-core, -core}, {core, core}}, {.margin = reach / std::max(site, .01f), .cell = .05f, .grass = .5f})) return;
        const size_t rocks = kit.asset.instances.size();
        for (int i = 0; i < 5; ++i) {
            Prototype rock;
            rock.name = "Field stone";
            add_field_stone({rock.meshes.emplace_back(), kit.parts.ground}, seed.child("rock", i), 1);
            kit.repeat(std::move(rock));
        }
        auto stone = [&](Rng& r, Vec3 at, Vec3 size) {
            float k = r.range(.45f, 1.05f), yaw = r.range(0, kTwoPi);
            InstanceState s;
            s.tint_scale = Vec3{1.05f, .97f, .86f} * k;
            s.nir_scale = k;
            kit.asset.instances[rocks + r.range_int(0, 4)].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        };
        for (int i = 0, n = int(26 * kTwoPi * deckR * site); i < n; ++i) {
            Rng r(seed.child("grit", i));
            float a = r.range(0, kTwoPi), d = r.range(deckR - .25f, deckR + .1f + 1.2f * site), size = .007f + .045f * std::pow(r.uniform(), 4.f);
            stone(r, radial(a) * d + Z * (.012f - .15f * size), Vec3(size));
        }
        if (site < .5f) return;
        firewood();
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("paver", i));
            float px = r.range(-.12f, .12f) + (i % 2 ? .17f : -.17f), k = r.range(.24f, .31f);
            stone(r, {px, deckR + .02f + .3f * std::max(2.f, std::round(deckZ / .185f)) + .36f * (i + .55f), .012f}, {k, k * .8f, .05f});
        }
        // Fire ring sits clear of the canvas.
        const Vec3 pit{deckR * .72f, deckR + .85f, 0};
        auto f = kit.group("Fire ring", camp);
        const MaterialId ash = kit.materials.finish(B::SierraSoil, "fire_ash", {.045f, .042f, .038f}, .055f, .95f);
        const Vec2 heap[]{{.46f, -.02f}, {.4f, .035f}, {.2f, .055f}, {0, .06f}};
        f.offset(pit.x, pit.y, 0).lathe(heap, ash, 40);
        for (int i = 0; i < 13; ++i) {
            Rng r(seed.child("ring", i));
            float size = r.range(.095f, .14f);
            stone(r, pit + radial(i * kTwoPi / 13) * .48f, Vec3(size));
        }
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("ember", i));
            float a = r.range(0, kTwoPi), k = r.range(.16f, .26f);
            f.weathered_timber(seed.child("char", i), pit - radial(a) * k + Z * .07f, pit + radial(a) * k + Z * (.09f + .02f * i), {.028f, .025f}, kit.mat.dark, true);
        }
    }

    bool build() {
        for (auto [id, tag, bump] : {std::tuple{kit.mat.wall, &p.wall_material, .07f}, {kit.mat.roof, &p.roof_material, .03f}, {kit.mat.trim, &p.trim_material, .07f}, {web, nullptr, .07f}})
            if (!tag || covering_of(*tag) == Covering::Cloth)
                kit.materials.tune(id, [&](PhysicalMaterial& m) {
                    m.micro_detail = MicroDetailType::MembraneRoof;
                    m.bump_scale = 110;
                    m.bump_strength = bump;
                    m.weathering_tint = {.11f, .092f, .056f};
                    m.thermal_emissivity = .9f;
                    m.density_kg_m3 = 640;
                    m.combustibility = .6f;
                });
        kit.materials.tune(clear, [](PhysicalMaterial& m) { m.coat_weight = .7f, m.coat_roughness = .05f; });
        kit.materials.tune(stain, [](PhysicalMaterial& m) { m.coat_weight = .2f; });
        kit.materials.tune(steel, [](PhysicalMaterial& m) { m.weathering_tint = {.2f, .17f, .13f}; });
        platform();
        stair();
        walls();
        roof();
        rooftop();
        entry();
        furniture();
        ground();
        dress_facade(kit, {.sheltered = true, .front = deckR, .keep_clear = {{Vec2(-deckR), Vec2(deckR)}}, .plain_front = false, .plain_sides = false, .canvas = true});
        return kit.finish(123 * sq(p.width), {.ao_samples = 28, .ao_radius = 1.1f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "yurt_camp_dwelling";
    asset.category = "building.shelter";
    auto p = StructureParams::from_asset_params(
        params,
        {.width = 6.5f, .depth = 6.5f, .eave_height = 2.77f, .roof_pitch_deg = 25, .roof_type = RoofType::Conical, .foundation_height = .62f,
         .wall_material = "canvas", .roof_material = "canvas", .trim_material = "olive_canvas",
         .window_ratio = .09f, .roof_chimney = 1},
        {.width = {4, 11}, .depth = {4, 11}, .stories = {1, 1}, .eave_height = {2.2f, 4.2f}});
    // Caller tints multiply the stock colors, so 1 is neutral. A material chosen by the caller shows its own finish.
    if (!p.has("wall_material")) p.wall_tint = p.wall_tint * Vec3{.7f, .613f, .507f};
    if (!p.has("roof_material")) p.roof_tint = p.roof_tint * Vec3{.94f, .968f, 1.04f};
    if (!p.has("trim_material")) p.trim_tint = p.trim_tint * Vec3{.51f, .78f, .92f};
    // The plan is round, so either dimension is the diameter.
    if (!p.has("width")) p.width = p.depth;
    p.depth = p.width;
    p.foundation_height = clampf(p.foundation_height, std::max(.3f, p.eave_height - 2.83f), std::max(.3f, p.eave_height - 1.88f));
    // The cone stops at the crown ring rather than at a point.
    const float run = eave_radius(p.width / 2) - crown_radius(p.width / 2);
    float pitch = p.has("ridge_height") ? (p.ridge_height - p.eave_height) / run : std::tan(p.roof_pitch_deg * kPi / 180);
    p.ridge_height = p.eave_height + clampf(pitch, .25f, .78f) * run;
    // Flue, modules and tarp follow the cone, so they are placed here instead of by the shared scatter.
    float chimney = std::exchange(p.roof_chimney, 0.f), solar = std::exchange(p.roof_solar, 0.f), tarp = std::exchange(p.roof_tarp_patch, 0.f);
    StructureKit kit(asset, p, seed, env);
    // Tints leave the infrared alone, so the stock coatings state their own 850 nm reflectance.
    for (auto [name, id, nir] : {std::tuple{"wall_material", kit.mat.wall, .48f}, {"roof_material", kit.mat.roof, .54f}, {"trim_material", kit.mat.trim, .27f}})
        if (!p.has(name)) kit.materials.tune(id, [nir](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(m.reflectance.to_linear_srgb(), nir); });
    return Yurt{.kit = kit, .stove_chance = chimney, .solar = solar, .tarp = tarp}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("yurt_camp_dwelling", "building.shelter",
                    "Canvas yurt with lattice wall, tension bands and acrylic crown on a round timber deck", generate)
