#include "sierra/structure_gen.hpp"

#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

float sq(float x) { return x * x; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
// Tints and highlights stay below total reflection.
Vec4 matte(Vec4 c) { return {std::min(c.x, .92f), std::min(c.y, .92f), std::min(c.z, .92f), std::min(c.w, .92f)}; }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

struct Tent {
    Mat4 xf;
    Vec2 center;
    Seed key;
    int id;
    float slack;
    bool fly, overlay; // whole roof under relief sheeting, or a patch lashed across the ridge
};

// Each tent has its ridge along Y and its entrance toward +Y, so width and depth are the footprint of one tent.
struct Camp {
    StructureKit& kit;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const int count;
    const float sheeting, solar; // chance per tent
    const Vec3 phase = kit.phase;
    const float half = p.width / 2, reach = p.depth / 2, eave = p.eave_height, ridge = p.ridge_height;
    const float brim = half + .17f; // plan distance from ridge to roof edge
    const float bay = 2 * reach / std::max(2.f, std::round(2 * reach / 1.5f)); // spacing of the guys
    const float open = p.style == "closed" ? 0 : .56f; // half width of the entrance

    const PartId flap = kit.asset.register_part("Rolled entrance flap", "building.door");
    const PartId rope = kit.asset.register_part("Guy ropes", "building.guy_rope");
    const PartId peg = kit.asset.register_part("Iron stakes", "building.fastener");
    const PartId goods = kit.asset.register_part("Water and cooking goods", "object.household");
    const PartId wash = kit.asset.register_part("Drying laundry", "object.textile");

    MaterialId coated(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = kit.materials.finish(B::DarkInterior, name, rgb, nir, rough);
        kit.materials.tune(id, [](PhysicalMaterial& m) {
            m.micro_detail = MicroDetailType::MembraneRoof;
            m.bump_strength = .025f;
            m.weathering_tint = {.15f, .11f, .07f};
        });
        return id;
    }
    const MaterialId canvas = kit.mat.wall, steel = kit.mat.metal, iron = kit.mat.rust, wood = kit.mat.timber;
    const MaterialId black = coated("tent_shade", {.02f, .018f, .015f}, .03f, .95f);
    const MaterialId cord = coated("polypropylene_rope", {.44f, .4f, .29f}, .52f, .8f);
    const MaterialId floor = coated("groundsheet", {.12f, .125f, .125f}, .16f, .6f);
    const MaterialId yellow = coated("yellow_polyethylene", {.42f, .27f, .035f}, .53f, .5f);
    const MaterialId white = coated("milky_polyethylene", {.46f, .46f, .43f}, .52f, .5f);
    const MaterialId basin = coated("teal_basin", {.03f, .2f, .19f}, .37f, .45f);
    const MaterialId soot = coated("sooted_pot", {.03f, .028f, .026f}, .035f, .75f);

    std::vector<Tent> tents{};
    float row_y(int row) const { return (.5f * ((count + 1) / 2 - 1) - row) * (2 * reach + 2.4f); }

    // Tension folds fan out from each eyelet across the unsupported cloth.
    float folds(Vec3 n, float y, float depth, float slack) const {
        float k = std::remainder(y, bay), d = std::sqrt(k * k + depth * depth) + .04f;
        float fan = std::sin(13 * std::atan2(k, depth + .06f) + 2 * gradient_noise(n + Vec3{y, depth, 0}));
        return slack * .017f * (fan * std::exp(-d / .42f) + fbm(n + Vec3{y * 1.7f, depth * 2.4f, 1}, 3));
    }
    float ridge_z(const Tent& t, float y) const {
        // Three uprights carry the ridge while cloth hangs between them.
        return ridge - .115f * t.slack * sq(std::sin(kPi * y / reach)) + .012f * gradient_noise(phase + Vec3{y, float(t.id), 0});
    }
    // s runs down the slope from ridge (0) to the free edge (1).
    Vec3 slope(const Tent& t, float side, float y, float s) const {
        Vec3 n = phase + Vec3{side * 9, float(t.id) * 7, 0};
        float pull = .5f + .5f * std::cos(kTwoPi * y / bay);
        float x = brim * s + (.1f * pull - .07f) * s * s;
        float z = lerpf(ridge_z(t, y), eave - .05f + .03f * pull, s) -
                  .075f * t.slack * std::sin(kPi * s) * (.75f + .5f * fbm(n + Vec3{y * .6f, s, 0}, 2));
        return {side * x, y, z + folds(n, y, (1 - s) * brim, t.slack) * smoothstep(0, .16f, s) + .006f * std::exp(-s / .04f)};
    }
    RoofSurface surface(const Tent& t) const {
        auto z = [this, t](float x, float y) { return slope(t, x < 0 ? -1.f : 1.f, y, std::abs(x) / brim).z + .006f; };
        auto n = [z](float x, float y) {
            constexpr float e = .03f;
            return normalize(Vec3{z(x - e, y) - z(x + e, y), z(x, y - e) - z(x, y + e), 2 * e});
        };
        return {z, n, {{-half, -reach}, {half, reach}}};
    }

    Vec4 albedo(MaterialId id) const {
        auto& r = kit.materials.get(id).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }
    Vec4 soiled(Vec4 c, Vec3 q, float low, float run) const {
        float cloud = fbm(q * 1.4f, 4);
        float dust = saturate(kit.wear * (.22f + .75f * std::max(0.f, cloud) + .8f * low * (.7f + cloud) + .6f * run));
        // Smooth coated tarpaulin sheds the dust that woven canvas traps.
        return mix(c * (1 + .1f * cloud), {.215f, .158f, .1f, .27f}, (c.x < .1f ? .38f : .85f) * dust);
    }

    void roof_cloth(const Tent& t) {
        const MaterialId cloth = t.fly ? kit.mat.tarp_blue : kit.mat.roof;
        const Vec4 clean = albedo(cloth);
        auto f = kit.group("Tent roof", kit.parts.roof).local(t.xf), hem = kit.group("Tent eave hem", kit.parts.roof).local(t.xf);
        float lap = reach + .16f;
        int nu = std::clamp(int(2 * lap / .053f), 40, 240);
        for (float side : {-1.f, 1.f}) {
            std::vector<Vec4> color;
            auto g = make_grid(nu, 40, cloth, f.part, [&](float u, float v, SurfaceAttrs& a) {
                float y = side * lerpf(-lap, lap, u);
                Vec3 q = phase + Vec3{y, v * half + side * 5, float(t.id) * 3};
                float seam = std::exp(-sq(std::remainder(y, bay) / .02f)) + std::exp(-sq((v - .035f) / .012f)) + std::exp(-sq((v - .965f) / .01f));
                float run = std::max(0.f, fbm(q * Vec3{7, .7f, 1}, 3));
                // Reinforcement patches at the eaves show as paler squares.
                float patch = float(std::abs(std::remainder(y, bay)) < .095f && v > .88f);
                color.push_back(matte(soiled(clean * (1 - .17f * std::min(1.f, seam) + .09f * patch), q, .35f * std::exp(-v / .05f) + .25f * v, run)));
                a.color_jitter = .2f * gradient_noise(q * 2.3f);
                return slope(t, side, y, v) + Vec3{0, .012f * gradient_noise(q * 3) * float(u == 0 || u == 1), 0};
            });
            g.vertex_albedo = std::move(color);
            f.add(g);
            // A doubled hem hangs from the roof edge and sheds rain outside the wall.
            hem.add(make_grid(nu, 4, cloth, hem.part, [&](float u, float v, SurfaceAttrs& a) {
                float y = side * lerpf(-lap, lap, u), wave = gradient_noise(phase + Vec3{y * 5, v, side + t.id * 3.f});
                a.color_jitter = -.25f + .3f * wave;
                return slope(t, side, y, 1) + Vec3{side * v * (.012f + .025f * wave), 0, -.1f * v + .008f * wave * v};
            }));
        }
    }

    void walls(const Tent& t) {
        auto f = kit.group("Tent walls", kit.parts.wall).local(t.xf);
        const Vec4 clean = albedo(canvas) * .96f;
        auto panel = [&](int nx, int nz, auto place) {
            std::vector<Vec4> color;
            auto g = make_grid(nx, nz, canvas, f.part, [&](float u, float v, SurfaceAttrs& a) {
                Vec3 at = place(u, v), q = phase + at + Vec3{0, 0, t.id * 3.f};
                float low = std::exp(-std::max(0.f, at.z) / .2f), run = std::max(0.f, fbm(q * Vec3{8, 8, .6f}, 3));
                color.push_back(matte(soiled(clean * (1 - .18f * std::exp(-sq((at.z - .13f) / .012f))), q, 1.15f * low, .8f * run)));
                a.color_jitter = .2f * gradient_noise(q * 2);
                return at;
            });
            g.vertex_albedo = std::move(color);
            f.add(g);
        };
        // Wall cloth bellies between guys, then turns outward as a buried mud flap. Returns (out, z).
        auto profile = [&](float along, float v, float top, float key) {
            float z = lerpf(-.045f, top, safe_pow(v, 1.25f));
            Vec3 n = phase + Vec3{along, key, float(t.id) * 5};
            float hang = std::sin(9 * along + 4 * gradient_noise(n * 1.3f)) * .017f + .02f * gradient_noise(n * Vec3{4, 1, 1} + Z * z);
            float out = t.slack * (hang * (1 - .75f * v) + .045f * std::sin(kPi * v) * gradient_noise(n * .7f + Z * z));
            out += 1.35f * std::max(0.f, .13f - z) + .02f * gradient_noise(n * 6);
            return Vec2{out, z + .024f * std::max(0.f, gradient_noise(n * 3)) * float(z < .1f)};
        };
        for (float s : {-1.f, 1.f})
            panel(std::clamp(int(reach / .025f), 40, 240), 22, [&](float u, float v) {
                float y = s * lerpf(-reach, reach, u);
                Vec2 k = profile(y, v, slope(t, s, y, half / brim).z - .02f, s * 3);
                return Vec3{s * (half - .02f + k.x), y, k.y};
            });
        const float head = std::min(1.74f, ridge - .25f);
        auto gable = [&](float x) { return slope(t, x < 0 ? -1.f : 1.f, reach, std::abs(x) / brim).z - .016f; };
        for (float e : {-1.f, 1.f}) {
            float gap = e > 0 ? open : 0;
            for (float s : {-1.f, 1.f})
                panel(34, 30, [&](float u, float v) {
                    // Both leaves face away from the tent whichever end they close.
                    float x = s * e > 0 ? lerpf(s * half, s * gap, u) : lerpf(s * gap, s * half, u);
                    Vec2 k = profile(x + e * 11, v, gable(x), e * 5);
                    return Vec3{x, e * (reach - .01f + k.x), k.y};
                });
            if (gap > 0)
                panel(20, 8, [&](float u, float v) {
                    float x = lerpf(gap, -gap, u), z = lerpf(head - .04f * (1 - sq(x / gap)), gable(x), v);
                    return Vec3{x, reach + .012f * gradient_noise(phase + Vec3{x * 7, z * 2, float(t.id)}), z};
                });
        }
        if (open > 0) {
            auto g = kit.group("Door flaps", flap).local(t.xf);
            for (float s : {-1.f, 1.f}) {
                Rng r(t.key.child("flap", int(s + 1)));
                float drop = r.range(-.03f, .04f), lean = r.range(-.03f, .03f);
                roll(g, {s * (open + .02f), reach + .075f, .12f + drop}, {s * (open - .015f + lean), reach + .05f, head - .02f}, .066f, t.key.child("roll", int(s + 1)));
            }
        }
        vents(t);
    }

    // A loosely wound cloth roll cinched by two webbing ties.
    void roll(Frame f, Vec3 a, Vec3 b, float radius, Seed key, int nu = 30, int nv = 44) {
        Vec3 n = Rng(key).unit_sphere() * 13;
        Basis e = Basis::from_normal(b - a);
        float len = length(b - a);
        f.add(make_grid(nu, nv, canvas, f.part, [&](float u, float v, SurfaceAttrs& t) {
            float th = u * kTwoPi, waist = std::exp(-sq((v - .3f) / .022f)) + std::exp(-sq((v - .72f) / .022f)), spiral = std::fmod(u + .1f, 1.f);
            float r = radius * (.92f + .16f * spiral + .3f * gradient_noise(n + Vec3{std::cos(th) * 1.4f, std::sin(th) * 1.4f, v * 5}) +
                                .1f * std::sin(th * 7 + 6 * v)) * (1 - .3f * waist) * (v == 0 || v == 1 ? .35f : 1);
            t.color_jitter = .35f * gradient_noise(n + Vec3{th, v * 8, 1}) - .45f * std::exp(-spiral / .05f);
            return a + e.tangent * (r * std::cos(th)) + e.bitangent * (r * std::sin(th)) + e.normal * (v * len);
        }));
        for (float v : {.3f, .72f}) f.rod(a + e.normal * (v * len - .012f), a + e.normal * (v * len + .012f), radius * .82f, cord, 20, -.3f);
    }

    // Framed vents interrupt both long walls beneath the eave. window_ratio sets their number.
    void vents(const Tent& t) {
        int n = std::clamp(int(std::lround(p.window_ratio * p.depth * eave / .14f)), 0, int(p.depth));
        auto f = kit.group("Wall vents", kit.parts.wall).local(t.xf);
        for (int i = 0; i < 2 * n; ++i) {
            float s = i % 2 ? 1.f : -1.f;
            auto w = f.facing({s * (half + .026f), reach * (2 * (i / 2 + .5f) / n - 1), .67f * eave}, X * s);
            w.box({0, 0, .004f}, {.44f, .32f, .012f}, black, .003f);
            for (float k : {-1.f, 1.f}) {
                w.box({k * .225f, 0, .012f}, {.04f, .36f, .012f}, white, .003f, -.3f);
                w.box({0, k * .165f, .012f}, {.49f, .04f, .012f}, white, .003f, -.3f);
            }
            roll(w.as(flap), {-.25f, .215f, .05f}, {.25f, .21f, .05f}, .032f, t.key.child("vent", i), 16, 20);
        }
    }

    void inside(const Tent& t) {
        auto g = kit.group("Interior furnishing", kit.parts.interior).local(t.xf);
        g.add(make_grid(20, 30, floor, g.part, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q{lerpf(-half + .04f, half - .04f, u), lerpf(-reach + .04f, reach - .05f, v), 0};
            a.color_jitter = .5f * fbm(phase + q * 2, 3);
            return q + Z * (.035f + .012f * gradient_noise(phase + q * 4));
        }));
        auto bed = g.offset(.5f * -half, .23f * reach, .08f).local(Mat4::rotation_z(Rng(t.key.child("bed")).range(-.08f, .08f)));
        bed.box({}, {.8f, 1.8f, .07f}, t.id % 2 ? basin : white, .025f, -.4f);
        bed.box({0, -.2f, .055f}, {.76f, 1.1f, .06f}, t.id % 2 ? canvas : kit.mat.tarp_blue, .025f, -.5f);
        g.box({.62f * half, .45f * reach, .24f}, {.6f, .45f, .4f}, wood, .01f, -.3f);
        auto f = kit.group("Ridge poles", kit.parts.frame).local(t.xf);
        for (float e : {-1.f, 0.f, 1.f}) {
            float y = e * reach, top = ridge_z(t, y), out = y + .035f * e;
            f.rod({0, out, -.1f}, {0, out, top + (e == 0 ? -.03f : .11f)}, .019f, steel, 14);
            if (e != 0) f.rod({0, out, top + .02f}, {0, out, top + .03f}, .036f, steel, 16);
        }
        f.rod({0, -reach, ridge - .045f}, {0, reach, ridge - .045f}, .017f, steel, 12);
        for (float x : {-half + .05f, half - .05f})
            for (float y : {-reach + .05f, reach - .05f}) f.rod({x, y, -.05f}, {x, y, eave - .03f}, .016f, steel, 12);
    }

    size_t stake = 0;
    void stakes() {
        Prototype s;
        s.name = "Bent iron stake";
        Frame f{s.meshes.emplace_back(), peg};
        f.rod({0, 0, -.22f}, {0, 0, .13f}, .0085f, iron, 9);
        f.rod({0, 0, .124f}, {.045f, 0, .137f}, .0075f, iron, 8);
        f.rod({.045f, 0, .137f}, {.052f, 0, .108f}, .0068f, iron, 8);
        stake = kit.repeat(std::move(s));
    }

    void guy(CurveSet& set, Frame hardware, Vec3 a, Vec3 b, Seed key) {
        Rng r(key);
        float sag = r.range(.01f, .045f), tint = r.range(-.45f, .35f), dx = r.range(-.09f, .09f), dy = r.range(-.09f, .09f);
        b += Vec3{dx, dy, 0};
        Vec3 out = normalize(Vec3{b.x - a.x, b.y - a.y, 0}), tie = b + Z * .095f;
        auto strand = [&](const std::vector<Vec3>& path, float radius, float tone) { set.add_strand(path, std::vector<float>(path.size(), radius), tone); };
        std::vector<Vec3> line, loop;
        for (int i = 0; i <= 12; ++i) line.push_back(lerp(a, tie, i / 12.f) - Z * (sag * 4 * i / 12.f * (1 - i / 12.f)));
        strand(line, .0062f, tint);
        // The free tail returns through a wooden tension toggle.
        Vec3 slide = lerp(a, tie, .68f) - Z * (sag * .87f), d = normalize(tie - a);
        hardware.rod(slide - d * .035f, slide + d * .035f, .011f, wood, 8);
        strand({tie, lerp(tie, slide, .5f) - Z * .035f, slide, slide + Vec3{.012f, .02f, -.07f}, slide + Vec3{.02f, .012f, -.13f}}, .005f, tint - .1f);
        for (int i = 0; i <= 8; ++i) loop.push_back(tie + radial(i * kPi / 4) * .017f - Z * (.003f * i));
        strand(loop, .0036f, tint);
        // Stakes lean away from the pull.
        Vec3 up = normalize(Z + out * .32f), side = normalize(cross(up, out));
        float turn = r.range(-.25f, .25f), depth = r.range(-.025f, .015f);
        kit.asset.instances[stake].add(Mat4::from_basis(cross(side, up), side, up, b + Z * depth) * Mat4::rotation_z(turn));
    }

    CurveSet cordage(const char* name) const {
        CurveSet set;
        set.name = name;
        set.type = CurveSet::CurveType::RoundBSpline;
        set.material = cord;
        set.part = rope;
        return set;
    }
    void rigging(const Tent& t) {
        auto set = cordage("Guy ropes");
        auto h = kit.group("Rope toggles", rope);
        auto place = [&](Vec3 q) { return t.xf.transform_point(q); };
        int id = 0, bays = int(std::lround(reach / bay));
        for (float s : {-1.f, 1.f})
            for (int i = -bays; i <= bays; ++i) {
                float y = bay * i, splay = std::abs(i) == bays ? .28f * i / float(bays) : 0;
                Vec3 a = slope(t, s, y, .985f);
                guy(set, h, place(a), place({s * (half + 1.12f), y + splay, 0}), t.key.child("guy", id++));
                h.local(t.xf * Mat4::translation(a)).rod({0, 0, -.004f}, {0, 0, .006f}, .016f, steel, 12);
            }
        for (float e : {-1.f, 1.f})
            for (float s : {-1.f, 1.f})
                guy(set, h, place({0, e * (reach + .035f), ridge_z(t, e * reach) + .06f}), place({s * .88f * half, e * (reach + 1.35f), 0}), t.key.child("ridgeguy", id++));
        kit.asset.curves.push_back(std::move(set));
    }

    void attachments(const Tent& t) {
        auto site = kit.group("Roof attachments", kit.parts.tarpaulin).local(t.xf);
        auto roof = surface(t);
        Rng r(t.key.child("attachments"));
        float shift = r.range(-.22f, .22f), wide = r.range(.66f, .78f), yaw = r.range(-.05f, .05f), side = r.chance(.5f) ? 1.f : -1.f;
        if (t.overlay) add_repair_tarp(kit, site, roof, t.key.child("sheet"), {0, shift * reach}, {2 * wide * half, 1.36f * reach}, yaw, p.roof_weights > 0);
        if (r.chance(solar)) {
            // Lantern-sized panel near the door, with its lead running down to a lamp under the ridge.
            float x = side * .42f * half, y = .68f * reach;
            Vec3 n = roof.n(x, y), u = normalize(cross(Vec3{0, 1, 0}, n)), at{x, y, roof.z(x, y)}, lamp{side * .16f, reach + .13f, ridge - .42f};
            add_solar_panel(kit, site.local(Mat4::from_basis(u, cross(n, u), n, at)), .46f, .4f);
            const Vec3 lead[]{at + n * .03f, {x * .8f, reach * .9f, roof.z(x * .8f, reach * .9f) + .012f}, {x * .5f, reach + .17f, roof.z(x * .5f, reach) - .01f}, lamp + Z * .1f};
            auto l = site.as(kit.parts.solar);
            l.pipe(lead, .0035f, kit.mat.cord, 6);
            const Vec2 body[]{{0, -.07f}, {.045f, -.07f}, {.05f, .03f}, {.03f, .05f}, {.03f, .08f}, {0, .085f}};
            l.offset(lamp.x, lamp.y, lamp.z).lathe(body, yellow, 18);
        }
        scatter_roof_clutter(kit, site, roof, t.key.child("clutter"));
    }

    void jerrycan(Frame f, MaterialId id, float tint) {
        f.box({0, 0, .16f}, {.17f, .3f, .32f}, id, .028f, tint);
        for (float s : {-1.f, 1.f}) f.box({s * .083f, 0, .15f}, {.008f, .2f, .19f}, id, .003f, tint - .3f);
        f.box({0, .02f, .335f}, {.03f, .17f, .025f}, id, .009f, tint);
        for (float y : {-.055f, .1f}) f.box({0, y, .322f}, {.03f, .025f, .04f}, id, .006f, tint);
        f.rod({0, -.105f, .31f}, {0, -.112f, .36f}, .026f, black, 16);
    }
    void bowl(Frame f, float r, float h, MaterialId id) {
        const Vec2 profile[]{{0, 0}, {.68f * r, 0}, {.99f * r, h - .012f}, {1.05f * r, h - .008f}, {1.05f * r, h}, {.96f * r, h}, {.66f * r, .01f}, {0, .01f}};
        f.lathe(profile, id, 44);
    }

    void household() {
        auto f = kit.group("Water and cooking", goods);
        for (auto& t : tents) {
            // Cans and a basin wait beside each entrance.
            Rng r(t.key.child("goods"));
            float side = r.chance(.5f) ? 1.f : -1.f;
            auto door = f.local(t.xf).offset(side * r.range(.95f, 1.25f), reach, .004f);
            for (int i = 0, n = r.range_int(1, 3); i < n; ++i) {
                float x = side * .27f * i, y = r.range(.4f, .75f), yaw = r.range(-.6f, 1.2f), tone = r.range(-.45f, .3f);
                jerrycan(door.offset(x, y, 0).local(Mat4::rotation_z(yaw)), r.chance(.6f) ? yellow : white, tone);
            }
            float away = r.range(.3f, .6f);
            bool teal = r.chance(.6f);
            if (r.chance(.6f)) bowl(door.offset(side * away, 1.05f, .004f), .25f, .16f, teal ? basin : white);
        }
        if (count > 1) kitchen(f, {.15f, row_y(0) + .75f * reach, 0});
        if (count > 2) laundry();
    }

    // Three-stone hearth and fuel in the lane between the front tents.
    void kitchen(Frame f, Vec3 h) {
        auto g = f.offset(h.x, h.y, 0);
        const Vec2 ash[]{{.62f, -.03f}, {.45f, .012f}, {.2f, .026f}, {0, .03f}};
        g.lathe(ash, soot, 28);
        for (int i = 0; i < 3; ++i) {
            Vec3 at = radial(i * kTwoPi / 3 + .4f) * .2f;
            add_field_stone(g.offset(at.x, at.y, -.01f), seed.child("hearth", i), .12f);
        }
        bowl(g.offset(0, 0, .165f), .17f, .17f, soot);
        g.rod({0, 0, .3f}, {0, 0, .306f}, .16f, soot, 32);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("fuel", i));
            float a = r.range(0, kTwoPi), l = r.range(.35f, .6f), d = r.range(.1f, .16f);
            g.weathered_timber(seed.child("stick", i), radial(a) * d + Z * .03f, radial(a) * (d + l) + Z * .045f, {.014f, .013f}, wood, true, .02f);
        }
        for (int i = 0; i < 15; ++i) {
            Rng r(seed.child("bundle", i));
            float y = r.range(-.12f, .12f), z = r.range(.03f, .17f), turn = r.range(-.09f, .09f);
            Vec3 c{.4f + y, -1.7f, z}, d{turn, .55f, turn * .2f};
            g.weathered_timber(seed.child("faggot", i), c - d, c + d, {.015f, .014f}, wood, true, .025f);
        }
    }

    void laundry() {
        Vec3 a{-.28f, row_y(1) + 1.85f * reach, 1.78f}, b{.32f, row_y(1) - .13f * reach, 1.72f};
        auto line = [&](float t) { return lerp(a, b, t) - Z * (.8f * t * (1 - t)); };
        auto f = kit.group("Laundry props", kit.parts.frame);
        auto c = cordage("Clothesline");
        std::vector<Vec3> path;
        for (int i = 0; i <= 24; ++i) path.push_back(line(i / 24.f));
        c.add_strand(path, std::vector<float>(path.size(), .003f));
        for (float s : {1.f, -1.f}) {
            Vec3 q = s > 0 ? a : b;
            f.weathered_timber(seed.child("prop", int(s + 1)), {q.x + .04f, q.y, -.2f}, q + Z * .06f, {.024f, .024f}, wood, true, .02f);
            c.add_strand({q, q + Vec3{0, s * .4f, -.8f}, q + Vec3{0, s * .8f, -1.7f}}, {.003f, .003f, .003f});
        }
        kit.asset.curves.push_back(std::move(c));
        constexpr Vec3 dyes[]{{.26f, .035f, .03f}, {.42f, .4f, .35f}, {.045f, .07f, .16f}, {.4f, .24f, .05f}, {.09f, .15f, .09f}, {.36f, .13f, .15f}};
        auto g = kit.group("Drying cloth", wash);
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("garment", i));
            float t0 = .08f + .15f * i + r.range(0, .02f), wide = r.range(.085f, .125f), drop = r.range(.55f, 1.05f), sway = r.range(-.05f, .05f);
            float back = drop * r.range(.35f, .8f);
            auto dye = kit.materials.cloth("laundry_" + std::to_string(i), dyes[i], .42f, dyes[i] * .25f, .14f);
            Vec3 n = r.unit_sphere() * 21;
            for (float side : {-1.f, 1.f})
                g.add(make_grid(28, 24, dye, wash, [&](float u, float v, SurfaceAttrs& q) {
                    float s = side > 0 ? 1 - u : u;
                    float gather = std::sin(s * 24 + 3 * gradient_noise(n + Vec3{s * 3, v, 0})) * .02f * (.35f + v) + .05f * gradient_noise(n + Vec3{s * 2.3f, v * 1.6f, side}) * v;
                    q.color_jitter = .3f * gradient_noise(n + Vec3{s * 5, v * 5, 1});
                    return line(t0 + wide * s) + Vec3{side * (.006f + .012f * v) + gather + sway * v * v, 0, .004f - (side < 0 ? drop : back) * v * (1 - .04f * std::cos(s * 9))};
                }));
        }
    }

    void ground() {
        float site = p.site_context;
        Rect2D plot{Vec2(INFINITY), Vec2(-INFINITY)};
        for (auto& t : tents) {
            plot.lo = {std::min(plot.lo.x, t.center.x - half), std::min(plot.lo.y, t.center.y - reach)};
            plot.hi = {std::max(plot.hi.x, t.center.x + half), std::max(plot.hi.y, t.center.y + reach)};
        }
        add_flatten_cutout(kit.asset, plot, site > .01f ? -.06f : 0, lerpf(.3f, 2, site), lerpf(1, 3, site));
        auto& h = kit.asset.terrain_hint;
        Vec2 size = plot.size();
        h.patch_radius = std::max(24.f, 1.3f * length(size) + 14);
        h.accent_radius = 0;
        h.slope_deg = .8f;
        h.relief_amplitude = .3f;
        h.scatter_grass = site > .01f;
        h.preferred_camera_dist = 1.35f * length(size);
        h.preferred_target_z = 1.1f;
        if (site <= .01f) return;
        // Each tent stands in its own trodden pad with a hand-dug drip trench around it.
        for (auto& t : tents) add_feathered_apron(kit, {t.center - Vec2{half, reach}, t.center + Vec2{half, reach}}, {.margin = 2.35f, .cell = .085f, .grass = .16f});
        if (site >= .5f) household();
        size_t rocks = kit.asset.instances.size();
        for (int i = 0; i < 5; ++i) {
            Prototype rock;
            rock.name = "Field stone";
            add_field_stone({rock.meshes.emplace_back(), kit.parts.ground}, seed.child("rock", i), 1);
            kit.repeat(std::move(rock));
        }
        auto stone = [&](Rng& r, Vec3 at, float radius) {
            float k = r.range(.5f, 1.05f), yaw = r.range(0, kTwoPi);
            InstanceState s;
            s.tint_scale = Vec3{1.05f, .97f, .86f} * k;
            s.nir_scale = k;
            kit.asset.instances[rocks + r.range_int(0, 4)].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::scale(radius), s);
        };
        for (auto& t : tents) {
            for (int i = 0; i < int(330 * site); ++i) {
                Rng r(t.key.child("grit", i));
                float x = r.range(-half - 1.6f, half + 1.6f), y = r.range(-reach - 1.2f, reach + 1.7f), radius = .008f + .05f * std::pow(r.uniform(), 5.f);
                float path = std::exp(-sq(x / .6f)) * float(y > 0);
                if ((std::abs(x) < half + .12f && std::abs(y) < reach + .12f) || r.chance(.7f * path)) continue;
                stone(r, t.xf.transform_point({x, y, .006f - .2f * radius}), radius);
            }
            // Stones weigh the mud flap where stakes lost their bite.
            for (int i = 0; i < int(17 * site); ++i) {
                Rng r(t.key.child("toe", i));
                bool flank = r.chance(.72f);
                float s = r.chance(.5f) ? 1.f : -1.f, u = r.range(-1, 1), radius = r.range(.055f, .115f);
                if (!flank && s > 0 && std::abs(u * half) < .75f) continue;
                stone(r, t.xf.transform_point(flank ? Vec3{s * (half + .16f), u * reach, .02f} : Vec3{u * half, s * (reach + .16f), .02f}), radius);
            }
        }
    }

    bool build() {
        // Relief sheeting comes in one color. The second shade has bleached in the sun.
        kit.materials.tune(kit.mat.tarp_orange, [](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir({.045f, .125f, .3f}, .38f); });
        stakes();
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("plot", i));
            float dx = r.range(-.1f, .1f), dy = r.range(-.12f, .12f), yaw = r.range(-.05f, .05f), slack = r.range(.8f, 1.25f) + .5f * kit.env.wind_damage;
            bool sheeted = r.chance(sheeting), whole = r.chance(.4f);
            // A lone tent sits exactly on its footprint, and an odd one closes the last row.
            Vec2 at{(i % 2 ? 1.f : -1.f) * (half + 1.62f) + dx, row_y(i / 2) + dy};
            if (count == 1) at = {}, yaw = 0;
            tents.push_back({Mat4::translation({at.x, at.y, 0}) * Mat4::rotation_z(yaw), at, seed.child("tent", i), i, slack, sheeted && whole, sheeted && !whole});
        }
        auto pads = kit.group("Trodden earth pads", kit.parts.foundation);
        for (auto& t : tents) {
            // The floor stays seated where the ground falls away under it.
            pads.local(t.xf).box({0, 0, -.27f}, {2 * half + .16f, 2 * reach + .16f, .5f}, kit.mat.soil, .04f);
            roof_cloth(t);
            walls(t);
            inside(t);
            rigging(t);
            attachments(t);
        }
        ground();
        // Goods stand in the lane in front of the first row.
        kit.house = {{INFINITY, INFINITY}, {-INFINITY, -INFINITY}};
        for (auto& t : tents) {
            Vec2 r{half + .3f, reach + .3f};
            kit.house = {{std::min(kit.house.lo.x, t.center.x - r.x), std::min(kit.house.lo.y, t.center.y - r.y)}, {std::max(kit.house.hi.x, t.center.x + r.x), std::max(kit.house.hi.y, t.center.y + r.y)}};
        }
        dress_facade(kit, {.sheltered = true, .plain_front = false, .plain_sides = false, .canvas = true});
        return kit.finish(160 * count * p.width * p.depth / 24, {.ao_samples = 28, .ao_radius = 1.1f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "refugee_relief_tent_cluster";
    asset.category = "building.shelter";
    auto p = StructureParams::from_asset_params(
        params,
        {.width = 4, .depth = 6, .eave_height = 1.38f, .ridge_height = 2.28f, .roof_type = RoofType::Tent, .foundation_height = 0,
         .wall_material = "canvas", .roof_material = "canvas", .window_ratio = .034f, .style = "open", .roof_tarp_patch = .5f},
        {.width = {2.4f, 8}, .depth = {2.4f, 18}, .stories = {1, 1}, .eave_height = {.9f, 2.4f}});
    // The ridge runs along the depth here, so the pitch spans half the width.
    if (!p.has("ridge_height")) p.ridge_height = p.eave_height + .5f * p.width * (p.has("roof_pitch_deg") ? std::tan(deg_to_rad(p.roof_pitch_deg)) : .45f);
    p.ridge_height = std::max(p.ridge_height, p.eave_height + .25f);
    // Sheeting and lantern panels are fitted per tent below rather than scattered.
    float sheeting = std::exchange(p.roof_tarp_patch, 0.f), solar = std::exchange(p.roof_solar, 0.f);
    StructureKit kit(asset, p, seed, env);
    int count = std::clamp(int(std::lround(params.get_float("count", 4))), 1, 6);
    return Camp{.kit = kit, .count = count, .sheeting = sheeting, .solar = solar}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("refugee_relief_tent_cluster", "building.shelter",
                    "One to six canvas ridge relief tents with tensioned guys, rolled entrances and trodden pads", generate)
