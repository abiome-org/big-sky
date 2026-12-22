#include "sierra/structure_gen.hpp"

#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float kPitch = .1333f, kDepth = .0165f, kSheet = 5 * kPitch; // arch corrugation and cover width

float sq(float x) { return x * x; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
// Tints and highlights stay below total reflection.
Vec4 matte(Vec4 c) { return {std::min(c.x, .92f), std::min(c.y, .92f), std::min(c.z, .92f), std::min(c.w, .92f)}; }

// The arch spans X and springs from concrete stem walls at eave_height. The doors face +Y.
struct Quonset {
    StructureKit& kit;
    const float solar, tarp;
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const Vec3 phase = kit.phase;
    const float wear = kit.wear, R = p.width / 2, L = p.depth / 2, stem = p.eave_height;
    const float spring = stem + .02f, rise = p.ridge_height - spring, girth = kPi * (R + rise) / 2;
    static constexpr float recess = .42f;
    const bool ribbed = covering_of(p.roof_material) == Covering::Corrugated;

    const PartId anchor = kit.asset.register_part("Base channel and anchors", "building.fastener");
    const PartId vent = kit.asset.register_part("Ridge turbine vents", "building.ventilation");
    const PartId service = kit.asset.register_part("Service entrance and light", "building.electrical");
    const PartId stock = kit.asset.register_part("Yard stores", "object.industrial");

    MaterialId enamel(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = kit.materials.finish(B::DarkInterior, name, rgb, nir, rough);
        kit.materials.tune(id, [](PhysicalMaterial& m) {
            m.micro_detail = MicroDetailType::MembraneRoof;
            m.bump_strength = .025f;
            m.weathering_tint = {.15f, .1f, .065f};
        });
        return id;
    }
    Vec4 albedo(MaterialId id) const {
        auto& r = kit.materials.get(id).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }
    const Vec4 door_paint = kit.facade.doors[0] ? albedo(kit.facade.doors[0]) : albedo(kit.mat.trim) * 1.6f;
    const MaterialId zinc = kit.materials.finish(B::GalvanizedSteel, "aged_galvanizing", {.29f, .295f, .29f}, .24f, .6f);
    const MaterialId bolt = kit.materials.finish(B::GalvanizedSteel, "bolt_zinc", {.24f, .235f, .22f}, .2f, .5f);
    const MaterialId cast = kit.materials.finish(B::LimeMortar, "stem_concrete", {.225f, .212f, .185f}, .255f, .9f);
    const MaterialId slab = kit.materials.finish(B::LimeMortar, "broomed_slab", {.215f, .203f, .177f}, .245f, .92f);
    const MaterialId paint = enamel("door_enamel", door_paint.xyz(), door_paint.w, .55f);
    const MaterialId safety = enamel("bollard_yellow", {.52f, .32f, .025f}, .56f, .55f);
    const MaterialId drum_blue = enamel("drum_blue", {.035f, .075f, .16f}, .12f, .5f);
    const MaterialId drum_rust = enamel("drum_oxide", {.13f, .06f, .036f}, .18f, .82f);
    const MaterialId pallet = kit.materials.finish(B::WeatheredTimber, "pallet_board", {.2f, .15f, .1f}, .36f, .88f);
    const MaterialId pane = kit.materials.finish(B::ArchitecturalGlass, "dusty_sash_glass", {.05f, .052f, .048f}, .055f, .05f);
    const MaterialId frame = kit.mat.trim, dark = kit.mat.dark, rust = kit.mat.rust;

    // The section is half an ellipse. `a` runs from the +X springing over the crown.
    Vec3 normal(float a) const { return normalize(Vec3{std::cos(a) / R, 0, std::sin(a) / rise}); }
    Vec3 arch(float a, float y, float out = 0) const { return Vec3{R * std::cos(a), y, spring + rise * std::sin(a)} + normal(a) * out; }
    float top(float x) const { return spring + rise * std::sqrt(std::max(0.f, 1 - sq(x / R))); }
    float ceiling(float x) const { return top(x * R / (R - .035f)) - .055f; } // upper edge of the end wall sheets

    size_t fixing = 0;
    void fixings() {
        Prototype b;
        b.name = "Hex bolt and sealing washer";
        Frame f{b.meshes.emplace_back(), anchor};
        f.rod({0, 0, -.002f}, {0, 0, .003f}, .016f, bolt, 14);
        f.rod({0, 0, .003f}, {0, 0, .012f}, .0095f, wear > .55f ? rust : bolt, 6);
        fixing = kit.repeat(std::move(b));
    }
    void bolted(Vec3 at, Vec3 n, float size = 1) {
        Basis b = Basis::from_normal(n);
        kit.asset.instances[fixing].add(Mat4::from_basis(b.tangent, b.bitangent, b.normal, at) * Mat4::scale(size));
    }

    // Zinc carbonate, runoff and red rust share one flow direction.
    Vec4 galvanizing(Vec4 base, Vec3 q, Vec2 flow, float lap, float foot, float panel) const {
        float spangle = value_noise(q * 23) - .5f, cloud = fbm(q * .9f, 4);
        float run = fbm(Vec3{flow.x * 9, flow.y * .5f, 3} + phase, 4);
        Vec4 c = base * (1 + .62f * panel + .13f * spangle + .34f * cloud);
        c = mix(c, base * 1.41f, saturate(wear * 1.7f * std::max(0.f, run + .06f)));
        c = mix(c, {.17f, .145f, .115f, .17f}, saturate(wear * (1.05f * lap * (.75f + run) + .6f * foot + .8f * std::max(0.f, cloud))));
        float scab = smoothstep(.3f, .6f, .75f * run + .55f * lap + .75f * foot + .3f * spangle - .13f + .35f * (wear - .55f));
        return mix(c, mix({.07f, .036f, .024f, .11f}, {.165f, .082f, .044f, .2f}, value_noise(q * 6)), scab);
    }

    void barrel() {
        const Vec4 base = albedo(kit.mat.roof);
        std::vector<Vec4> color;
        // Curvature is fixed at the mill. Field laps step alternate rows outward.
        auto g = make_grid(int(std::round(2 * L / kPitch)) * (ribbed ? 6 : 2), 54, kit.mat.roof, kit.parts.roof, [&](float u, float v, SurfaceAttrs& t) {
            float y = lerpf(-L, L, u), s = v * girth, foot = std::min(s, girth - s);
            float row = std::floor(v * 4.9999f), at = v * 5 - row, panel = value_noise({std::floor((y + L) / kSheet) * 3.7f + 1, row * 5.3f, 9}) - .5f;
            Vec3 q = phase + Vec3{y, s, 0};
            float dent = .011f * fbm(q * .75f, 3) + .0045f * gradient_noise(q * 4.6f);
            if (!ribbed) {
                t.color_jitter = .4f * fbm(q * Vec3{2.1f, .4f, 1}, 4);
                return arch(v * kPi, y, dent);
            }
            float side = std::exp(-std::abs(std::remainder(y + L, kSheet)) / .024f), end = std::exp(-std::min(at, 1 - at) * girth / 5 / .05f);
            float lap = std::max(side, v == 0 || v == 1 ? 0 : end);
            color.push_back(matte(galvanizing(base, q, {y, foot}, lap, std::exp(-foot / .22f), panel)));
            t.color_jitter = .25f * panel;
            return arch(v * kPi, y, kDepth * std::cos(kTwoPi * (y + L) / kPitch) + dent + .004f * (int(row) & 1));
        });
        g.vertex_albedo = std::move(color);
        kit.group("Arch panels", kit.parts.roof).add(g);
        if (ribbed) {
            for (int c = 0; c * kSheet <= 2 * L + .01f; ++c)
                for (int k = 1; k < 40; ++k) bolted(arch(kPi * k / 40, clampf(-L + c * kSheet, -L + .02f, L - .02f), kDepth + .004f), normal(kPi * k / 40));
            for (int row = 1; row < 5; ++row)
                for (float y = -L + 2 * kPitch; y < L; y += 2 * kPitch) bolted(arch(kPi * row / 5, y, kDepth + .004f), normal(kPi * row / 5), .9f);
        }
        // Closure angles stiffen the free edges of the first and last arches.
        auto e = kit.group("Arch end closure", kit.parts.roof);
        for (float s : {-1.f, 1.f})
            for (bool lip : {false, true})
                e.add(make_grid(2, 90, zinc, e.part, [&](float u, float v, SurfaceAttrs& t) {
                    float k = s > 0 ? u : 1 - u;
                    t.color_jitter = .5f * gradient_noise(phase + Vec3{0, v * 22, s});
                    return arch(v * kPi, s * (L + .004f - (lip ? .075f * (1 - k) : 0)), lip ? .022f : lerpf(-.055f, .024f, k));
                }));
        if (kit.env.snow_load < .05f) return;
        kit.group("Crown snow", kit.parts.roof).add(make_grid(150, 60, kit.mat.snow, kit.parts.roof, [&](float u, float v) {
            float y = lerpf(-L + .02f, L - .02f, u), a = lerpf(.28f, .72f, v) * kPi;
            float rim = saturate(std::min(std::min(u, 1 - u) * 2 * L, std::min(v, 1 - v) * 5) / .5f);
            return arch(a, y, -.02f + kit.env.snow_load * .24f * std::sqrt(rim) * (.8f + .5f * fbm(phase + Vec3{y, a * 3, 0}, 3)));
        }));
    }

    // Sheeting scribed to the underside of the arch.
    void sheeting(Frame f, Seed key, const std::vector<Opening>& holes) {
        constexpr float pitch = .0762f;
        const float r = R - .045f, foot = stem - .2f;
        if (covering_of(p.wall_material) != Covering::Corrugated) {
            Polygon2D outline{{-r, foot}, {r, foot}};
            for (int i = 0; i <= 40; ++i) outline.push_back({r * std::cos(kPi * i / 40), ceiling(r * std::cos(kPi * i / 40))});
            add_wall(kit, f, key, {{outline}}, {.thickness = .06f}, holes);
            return;
        }
        const Vec3 n = Rng(key).unit_sphere() * 23;
        const Vec4 base = albedo(kit.mat.wall);
        std::vector<float> cuts{-r, r};
        for (auto& o : holes) cuts.insert(cuts.end(), {o.rect.lo.x, o.rect.hi.x});
        std::sort(cuts.begin(), cuts.end());
        auto run = [&](float a, float b, float lo, float hi) { // an infinite `hi` follows the arch
            if (b - a < .004f || hi - lo < .01f) return;
            std::vector<Vec4> color;
            auto g = make_grid(std::max(3, int((b - a) / pitch * 6)), 26, kit.mat.wall, f.part, [&](float u, float v, SurfaceAttrs& t) {
                float x = lerpf(a, b, u), head = std::max(lo, std::min(hi, ceiling(x))), y = lerpf(lo, head, v);
                Vec3 q = n + Vec3{x, 0, y};
                float lap = std::exp(-std::abs(std::remainder(x + .4f, .762f)) / .012f);
                for (auto& o : holes)
                    if (o.kind == Opening::Kind::Window && x > o.rect.lo.x - .05f && x < o.rect.hi.x + .05f && y < o.rect.lo.y)
                        lap = std::max(lap, .6f * std::exp(-(o.rect.lo.y - y) / .45f));
                color.push_back(matte(galvanizing(base, q, {x + 9, head - y}, lap, std::exp(-(y - foot) / .16f), value_noise({std::floor((x + .4f) / .762f), 4, n.x}) - .5f)));
                t.color_jitter = .2f * gradient_noise(q * 2);
                return Vec3{x, y, .008f * std::cos(kTwoPi * x / pitch) + .008f * fbm(q * 1.1f, 3)};
            });
            g.vertex_albedo = std::move(color);
            f.add(g);
        };
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            float mid = (cuts[i] + cuts[i + 1]) / 2, from = foot;
            for (auto& o : holes) // listed bottom to top
                if (o.rect.lo.x < mid && o.rect.hi.x > mid) {
                    run(cuts[i], cuts[i + 1], from, o.rect.lo.y);
                    from = o.rect.hi.y;
                }
            run(cuts[i], cuts[i + 1], from, INFINITY);
        }
        for (float y = stem + .25f; y < p.ridge_height; y += .82f)
            for (float x = -r; x < r; x += pitch * 3) {
                Vec2 at{std::round(x / pitch) * pitch, y};
                if (y < ceiling(at.x) - .04f && std::none_of(holes.begin(), holes.end(), [&](auto& o) { return o.rect.contains(at, .06f); }))
                    bolted(f.xf.transform_point({at.x, at.y, .012f}), f.xf.transform_vector(Z), .62f);
            }
    }

    // Rolled steel sash. The central four lights tilt out as one ventilator.
    void sashes(Frame f, Seed key, const Rect2D& o) {
        Rng r(key);
        const float w = o.size().x, h = o.size().y;
        const int nx = 2 * std::max(1, int(std::lround(w / .56f))), ny = 4;
        const float cw = w / nx, ch = h / ny;
        auto g = f.offset(o.center().x, o.center().y, 0).as(kit.parts.trim);
        for (float s : {-1.f, 1.f}) {
            g.box({s * w / 2, 0, .012f}, {.05f, h + .05f, .085f}, frame, .003f);
            g.box({0, s * h / 2, .012f}, {w + .05f, .05f, .085f}, frame, .003f);
        }
        g.offset(0, -h / 2 - .025f, .075f).local(Mat4::rotation_x(.16f)).box({}, {w + .14f, .022f, .13f}, cast, .004f);
        g.box({0, h / 2 + .035f, .055f}, {w + .12f, .012f, .07f}, zinc, .002f);
        auto hopper = g.offset(0, ch, .02f).local(Mat4::rotation_x(-.3f)).offset(0, -ch, 0);
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < ny; ++j) {
                auto& host = std::abs(i + .5f - nx / 2) < 1 && (j == 1 || j == 2) ? hopper : g;
                float tx = r.range(-.007f, .007f), ty = r.range(-.007f, .007f);
                auto cell = host.offset((i + .5f - nx / 2) * cw, (j + .5f - ny / 2) * ch, 0).local(Mat4::rotation_x(tx) * Mat4::rotation_y(ty));
                if (r.chance(.07f)) cell.box({}, {cw - .01f, ch - .01f, .006f}, pallet, 0, -.3f);
                else cell.as(kit.parts.glass).pane(cw - .012f, ch - .012f, pane);
            }
        // Bars that cross the ventilator are split around it.
        for (int i = 1; i < nx; ++i) {
            float x = (i - nx / 2) * cw;
            if (i != nx / 2) g.box({x, 0, .004f}, {.024f, h, .038f}, frame, .001f);
            else for (float s : {-1.f, 1.f}) g.box({x, s * 1.5f * ch, .004f}, {.018f, ch, .034f}, frame, .001f);
        }
        for (int j = 1; j < ny; ++j) {
            float y = (j - ny / 2) * ch, side = w / 2 - cw;
            if (j != ny / 2) g.box({0, y, .004f}, {w, .024f, .038f}, frame, .001f);
            else if (side > .01f) for (float s : {-1.f, 1.f}) g.box({s * (cw + side / 2), y, .004f}, {side, .018f, .034f}, frame, .001f);
        }
        hopper.box({0, 0, .004f}, {.018f, 2 * ch, .034f}, frame, .001f);
        hopper.box({0, 0, .004f}, {2 * cw, .018f, .034f}, frame, .001f);
        for (float s : {-1.f, 1.f}) {
            hopper.box({s * (cw - .02f), 0, .008f}, {.024f, 2 * ch, .03f}, frame, .001f);
            hopper.box({0, s * (ch - .02f), .008f}, {2 * cw, .024f, .03f}, frame, .001f);
        }
    }

    void louver(Frame f, const Rect2D& o) {
        float w = o.size().x, h = o.size().y;
        auto g = f.offset(o.center().x, o.center().y, 0).as(vent);
        for (float s : {-1.f, 1.f}) {
            g.box({s * w / 2, 0, .015f}, {.045f, h + .04f, .1f}, zinc, .003f);
            g.box({0, s * h / 2, .015f}, {w + .04f, .045f, .1f}, zinc, .003f);
        }
        g.box({0, 0, -.07f}, {w, h, .01f}, dark);
        for (float y = -h / 2 + .05f; y < h / 2 - .02f; y += .062f)
            g.offset(0, y, .012f).local(Mat4::rotation_x(.72f)).box({}, {w - .03f, .0035f, .088f}, zinc, 0, .2f);
    }

    // Pressed steel pair with raised stiles around three recessed fields.
    void doors(Frame f, const Rect2D& o) {
        const float w = o.size().x, h = o.size().y, half = w / 2, lw = half - .075f, top = h - .09f;
        const bool open = p.style == "open";
        auto g = f.offset(o.center().x, o.lo.y, 0).as(kit.parts.door), skins = kit.group("Door leaf skins", kit.parts.door);
        for (float s : {-1.f, 1.f}) g.box({s * (half - .03f), h / 2, .015f}, {.075f, h + .04f, .15f}, frame, .004f);
        g.box({0, h - .02f, .015f}, {w, .08f, .15f}, frame, .004f);
        g.box({0, h + .06f, .12f}, {w + .16f, .012f, .19f}, zinc, .003f);
        for (float s : {-1.f, 1.f}) {
            auto d = g.offset(s * (half - .07f), .02f, .006f).local(Mat4::rotation_y(open ? s * 1.75f : s > 0 ? .012f : .006f)).offset(-s * lw / 2, 0, 0);
            std::vector<Vec4> color;
            auto skin = make_grid(48, 100, paint, d.part, [&](float u, float v, SurfaceAttrs& t) {
                Vec3 at{(u - .5f) * (lw - .01f), v * top, .024f};
                float cell = v * 3 - std::floor(std::min(v, .9999f) * 3), cy = std::min(cell, 1 - cell) * top / 3, cx = lw / 2 - std::abs(at.x);
                Vec3 q = phase + at + X * (s * 4);
                float knock = fbm(q * 9, 4) + .38f * std::exp(-at.y / .16f) + .3f * std::exp(-std::min(cx, at.y) / .012f) +
                              .28f * std::exp(-std::abs(at.y - 1.05f) / .12f - std::abs(at.x + s * lw * .36f) / .09f);
                float chip = smoothstep(.36f, .47f, knock * (.6f + .7f * wear)), fade = fbm(q * Vec3{4, 1.1f, 1}, 3);
                Vec4 c = mix(door_paint * (1 + .4f * fade), {.17f, .135f, .095f, .21f}, saturate(.6f * std::exp(-at.y / .24f) * wear * (1 + fade)));
                color.push_back(matte(mix(c, mix({.075f, .036f, .024f, .11f}, {.15f, .072f, .038f, .19f}, value_noise(q * 30)), chip)));
                t.wear = .4f * chip;
                at.z -= .011f * smoothstep(.085f, .1f, std::min(cy, cx)) - .003f * gradient_noise(q * 2.2f);
                return at;
            });
            skin.vertex_albedo = std::move(color);
            geom_ops::append_mesh(skins.mesh, skin, d.xf);
            d.box({0, top / 2, 0}, {lw, top, .044f}, frame, .003f);
            for (float y : {.3f, top / 2, top - .28f}) {
                float hx = s * (lw / 2 + .012f);
                d.rod({hx, y - .07f, .034f}, {hx, y + .07f, .034f}, .014f, bolt, 14);
                d.box({hx - s * .06f, y, .028f}, {.11f, .1f, .006f}, bolt, .001f);
            }
            float k = -s * (lw / 2 - .1f);
            for (float y : {.98f, 1.24f}) d.rod({k, y, .012f}, {k, y, .085f}, .009f, bolt);
            d.rod({k, .95f, .085f}, {k, 1.27f, .085f}, .011f, bolt, 14);
        }
        if (open) return;
        // Surface bolt and padlocked hasp cross the meeting stile.
        g.box({.02f, 1.44f, .05f}, {.24f, .045f, .008f}, bolt, .002f);
        g.box({-.05f, 1.385f, .068f}, {.052f, .05f, .024f}, safety, .005f, -.6f);
        for (float x : {-.034f, -.066f}) g.rod({x, 1.4f, .068f}, {x, 1.446f, .068f}, .0036f, bolt, 8);
        g.box({0, h / 2 - .04f, .035f}, {.045f, h - .12f, .008f}, frame, .001f);
    }

    void endwalls() {
        const float leaf = std::min(1.22f, .36f * R), head = std::min(2.62f, ceiling(leaf + .1f) - .12f), sill = std::max(1.2f, stem + .2f);
        auto sheets = kit.group("End wall sheets", kit.parts.wall), trim = kit.group("End wall openings", kit.parts.trim);
        auto curb = kit.group("End curb", kit.parts.foundation);
        for (int k : {0, 1}) {
            Vec3 out = Y * (k ? -1 : 1);
            auto wall = sheets.facing(out * (L - recess), out), fit = trim.facing(out * (L - recess), out), c = curb.facing(out * (L - recess), out);
            std::vector<Opening> holes;
            auto cut = [&](Opening::Kind kind, float a, float b, float lo, float hi) { holes.push_back({kind, {{a, lo}, {b, hi}}}); };
            // window_ratio widens the sashes by whole pairs of lights until the arch cuts them off.
            float from = std::max(1.66f * R / 3.75f, leaf + .44f);
            int lights = p.window_ratio < .02f ? 0 : std::clamp(int(std::lround(p.window_ratio * girth * R * .23f)), 1, 4);
            while (lights && std::min(2.4f, ceiling(from + .56f * lights) - .12f) < sill + .7f) --lights;
            if (lights) {
                float wide = .56f * lights, high = std::min(2.4f, ceiling(from + wide) - .12f);
                for (float s : {-1.f, 1.f}) cut(Opening::Kind::Window, s * (from + wide / 2) - wide / 2, s * (from + wide / 2) + wide / 2, sill, high);
                if (k) cut(Opening::Kind::Window, -.56f, .56f, sill, std::max(sill + .7f, std::min(2.4f, high + .2f)));
            }
            if (!k) cut(Opening::Kind::Door, -leaf, leaf, .06f, head);
            if (ceiling(.5f) > head + 1.2f) cut(Opening::Kind::Void, -.5f, .5f, head + .48f, head + 1.1f);
            // Hand the shared wall plain voids. The sash and leaves here are fitted below.
            sheeting(wall, seed.child("end", k), holes);
            for (size_t i = 0; i < holes.size(); ++i) {
                auto& o = holes[i];
                if (o.kind == Opening::Kind::Door) {
                    kit.record(StructureKit::Fixture::Kind::Door, fit.offset(0, o.rect.lo.y, 0), o.rect.size());
                    doors(fit, o.rect);
                }
                else if (o.kind == Opening::Kind::Window) sashes(fit, seed.child("sash", 8 * k + i), o.rect);
                else louver(fit, o.rect);
            }
            if (k) c.box({0, stem / 2 - .4f, -.06f}, {2 * R - .2f, stem + .4f, .28f}, cast, .015f);
            else
                for (float s : {-1.f, 1.f}) {
                    float w = R - .11f - leaf;
                    c.box({s * (leaf + .01f + w / 2), stem / 2 - .4f, -.06f}, {w, stem + .4f, .28f}, cast, .015f);
                }
            if (!k) utilities(fit.as(service), leaf, head);
        }
    }

    void utilities(Frame f, float leaf, float head) {
        // Gooseneck barn light above the head.
        const float lamp = head + .12f;
        f.box({0, lamp + .12f, .04f}, {.11f, .11f, .08f}, bolt, .008f);
        const Vec3 neck[]{{0, lamp + .12f, .06f}, {0, lamp + .23f, .2f}, {0, lamp + .25f, .4f}, {0, lamp + .14f, .5f}};
        f.pipe(neck, .013f, frame);
        f.add(make_grid(40, 8, frame, f.part, [&](float u, float v) {
            float a = -u * kTwoPi, r = .19f - .15f * std::pow(v, .6f);
            return Vec3{r * std::cos(a), lamp + .13f * v, .5f + r * std::sin(a)};
        }));
        f.rod({0, lamp + .01f, .5f}, {0, lamp + .1f, .5f}, .035f, slab, 14);
        const float x = -leaf - .22f, mast = std::min(3.2f, ceiling(x) - .15f);
        f.box({x, 1.62f, .06f}, {.27f, .4f, .11f}, bolt, .008f, -.2f);
        f.rod({x, 1.98f, .11f}, {x, 1.98f, .16f}, .08f, bolt, 24);
        f.box({x, 1.96f, .055f}, {.2f, .22f, .1f}, bolt, .008f);
        f.rod({x, .02f, .05f}, {x, 1.44f, .05f}, .019f, bolt, 12);
        f.rod({x, 2.06f, .05f}, {x, mast, .05f}, .021f, bolt, 12);
        f.offset(x, mast + .02f, .1f).local(Mat4::rotation_x(-.6f)).box({}, {.06f, .08f, .12f}, bolt, .018f);
    }

    void foundation() {
        auto f = kit.group("Stem walls", kit.parts.foundation), a = kit.group("Base channel", anchor);
        const int n = std::max(3, int(std::round(2 * L / 2.4f)));
        const float pour = (2 * L + .16f) / n;
        for (float s : {-1.f, 1.f}) {
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("pour", i + (s > 0 ? 40 : 0)));
                float y = -L - .08f + (i + .5f) * pour, tint = r.range(-.4f, .35f);
                Vec3 q = r.unit_sphere() * 17;
                f.box({s * (R + .015f), y, stem / 2 - .32f}, {.29f, pour - .012f, stem + .62f}, cast, .012f, tint);
                // Exposed face carries board marks, pour line, bug holes and splash.
                auto face = f.facing({s * (R + .161f), y, 0}, X * s);
                face.add(make_grid(56, 16, cast, f.part, [&](float u, float v, SurfaceAttrs& t) {
                    Vec3 at{(u - .5f) * (pour - .03f), lerpf(-.08f, stem - .013f, v), 0};
                    float board = std::exp(-sq(std::remainder(at.y, .19f) / .005f)), pit = smoothstep(.36f, .55f, gradient_noise(q + at * 21));
                    float splash = std::exp(-std::max(0.f, at.y) / .13f), run = fbm(q + at * Vec3{9, .8f, 1}, 3);
                    t.color_jitter = clampf(.5f * run - .65f * splash - .5f * pit, -1, 1);
                    t.wear = saturate(wear * (.6f * splash + .7f * std::max(0.f, run)));
                    at.z = .002f + .0035f * gradient_noise(q + at * 5) + .003f * board - .006f * pit;
                    return at;
                }), tint);
                for (float u : {-.3f, .3f}) face.rod({u * pour, stem * .6f, 0}, {u * pour, stem * .6f, .0045f}, .014f, dark, 14);
            }
            a.box({s * (R + .005f), 0, stem + .008f}, {.15f, 2 * L + .04f, .012f}, bolt, .002f);
            for (float t : {-.062f, .062f}) a.box({s * R + t, 0, stem + .035f}, {.007f, 2 * L + .04f, .06f}, bolt, .001f);
            for (float y = -L + .2f; y < L; y += .6667f) {
                Vec3 at{s * (R + .11f), y, stem + .004f};
                a.box(at + Z * .006f, {.085f, .09f, .01f}, bolt, .002f);
                bolted(at + Z * .012f, Z, 1.25f);
                a.rod(at, at + Z * .055f, .007f, rust, 8);
            }
        }
        f.box({0, 0, -.14f}, {2 * R - .24f, 2 * L - .1f, .36f}, slab, .01f);
    }

    // The shared attachments expect a ridge along X, so this surface lives in a frame turned a quarter turn.
    RoofSurface saddle() const {
        RoofSurface s;
        s.z = [this](float, float v) { return top(v) + (ribbed ? kDepth : 0); };
        s.n = [this](float, float v) { return normalize(Vec3{0, v / sq(R), std::sqrt(std::max(0.f, 1 - sq(v / R))) / rise}); };
        s.bounds = {{-L + .1f, -.62f * R}, {L - .1f, .62f * R}};
        return s;
    }

    void rooftop() {
        Prototype unit;
        unit.name = "Twelve inch turbine ventilator";
        Frame f{unit.meshes.emplace_back(), vent};
        // Saddle flashing follows the crown before meeting the round throat.
        f.add(make_grid(48, 10, zinc, vent, [&](float u, float v, SurfaceAttrs& t) {
            float a = u * kTwoPi, c = std::cos(a), s = std::sin(a), r = lerpf(.36f / std::max(std::abs(c), std::abs(s)), .165f, v);
            t.wear = .3f * (1 - v);
            return Vec3{r * c, r * s, lerpf(top(r * c) - top(0) + .022f, .1f, smoothstep(.45f, 1, v))};
        }));
        f.rod({0, 0, .08f}, {0, 0, .27f}, .163f, zinc, 40, -.2f);
        f.rod({0, 0, .262f}, {0, 0, .285f}, .18f, zinc, 40);
        f.rod({0, 0, .27f}, {0, 0, .62f}, .01f, bolt, 8);
        f.rod({0, 0, .285f}, {0, 0, .29f}, .13f, dark, 32);
        for (int i = 0; i < 22; ++i)
            f.add(make_grid(5, 16, zinc, vent, [&](float u, float v, SurfaceAttrs& t) {
                float belly = .15f + .085f * std::sin(kPi * std::pow(v, .85f));
                float a = i * kTwoPi / 22 + .33f * u + .42f * v, r = belly - .034f * u - .012f * std::sin(kPi * u);
                t.color_jitter = .35f * (float(i % 3) - 1);
                return Vec3{r * std::cos(a), r * std::sin(a), .285f + .3f * v};
            }));
        f.rod({0, 0, .578f}, {0, 0, .6f}, .158f, zinc, 40);
        f.rod({0, 0, .6f}, {0, 0, .628f}, .15f, zinc, 40, 0, .35f);
        size_t g = kit.repeat(std::move(unit));
        std::vector<Vec3> taken; // x, y and clearance around fixed equipment
        for (int i = 0, n = std::max(2, int(std::round(2 * L / 3.7f))); i < n; ++i) {
            Rng r(seed.child("turbine", i));
            float spin = r.range(-.05f, .05f), lean = r.range(-.02f, .02f), k = r.range(.8f, 1.05f), y = lerpf(-L, L, (i + .5f) / n);
            InstanceState s;
            s.tint_scale = Vec3(k);
            s.nir_scale = k;
            kit.asset.instances[g].add(Mat4::translation({0, y, top(0)}) * Mat4::rotation_z(spin) * Mat4::rotation_x(lean), s);
            taken.push_back({0, y, .85f});
        }
        auto roof = kit.group("Roof attachments", kit.parts.hvac);
        panels(roof, taken);
        patches(roof, taken);
        auto surface = saddle();
        surface.n = [taken, open = surface.n](float u, float v) {
            for (Vec3 t : taken)
                if (length(Vec2{-v - t.x, u - t.y}) < t.z) return Z * -1; // no seat here
            return open(u, v);
        };
        scatter_roof_clutter(kit, roof.local(Mat4::rotation_z(kHalfPi)), surface, seed.child("clutter"));
    }

    // Repair sheet lashed over one bay, clear of the vents on either side.
    void patches(Frame f, std::vector<Vec3>& taken) {
        Rng r(seed.child("tarp"));
        if (!r.chance(tarp)) return;
        const size_t vents = std::max(2, int(std::round(2 * L / 3.7f))), bay = r.range_int(0, int(vents) - 2);
        const float pitch = 2 * L / vents, u = -L + (bay + 1) * pitch, v = r.range(-.12f, .12f) * R;
        const Vec2 size{pitch - 1.f, lerpf(.75f, 1.05f, tarp) * R};
        add_repair_tarp(kit, f.local(Mat4::rotation_z(kHalfPi)), saddle(), seed.child("sheet"), {u, v}, size, r.range(-.05f, .05f), p.roof_weights > 0);
        for (float t : {-.3f, 0.f, .3f}) taken.push_back({-v + t * size.y, u, .5f * size.x + .3f});
    }

    // One row of modules on rails, tangent to a flank of the arch.
    void panels(Frame f, std::vector<Vec3>& taken) {
        Rng r(seed.child("solar"));
        if (!r.chance(solar)) return;
        const float side = r.chance(.5f) ? 1.f : -1.f, a = kHalfPi - side * .66f;
        const int n = std::clamp(int(std::lround(solar * (2 * L - 1) / 1.05f)), 1, std::max(1, int((2 * L - 1) / 1.05f)));
        const Vec3 up = normal(a), climb = normalize(Vec3{-side * up.z, 0, side * up.x}), along = cross(climb, up);
        // Clears the bulge of the arch under a flat module.
        const float lift = kDepth + .05f + sq(.87f) / (2 * std::min(R, sq(rise) / R));
        for (int i = 0; i < n; ++i) {
            Vec3 at = arch(a, (i + .5f - n / 2.f) * 1.05f, lift);
            add_solar_panel(kit, f.local(Mat4::from_basis(along, climb, up, at)));
            for (float t : {-.45f, .45f}) taken.push_back({at.x + climb.x * t, at.y, .75f});
        }
        for (float t : {-.55f, .55f}) {
            Vec3 at = arch(a, 0, lift - .025f) + climb * t;
            f.as(kit.parts.solar).beam(at - Y * (n * .525f), at + Y * (n * .525f), .04f, .04f, kit.mat.metal, up);
            for (int i = 0; i <= n; ++i) {
                Vec3 foot = at + Y * ((i - n / 2.f) * 1.02f);
                f.as(kit.parts.solar).rod(foot, {foot.x - up.x * .2f, foot.y, top(foot.x - up.x * .2f) - .02f}, .014f, kit.mat.metal, 8);
            }
        }
    }

    // Broom-finished loading slab in two pours, with bollards guarding the doors.
    void loading() {
        auto f = kit.group("Loading slab", kit.parts.foundation);
        for (float s : {-1.f, 1.f}) {
            auto pad = f.offset(s * .98f, L + .78f, -.078f);
            pad.box({}, {1.94f, 2.42f, .26f}, slab, .014f, .2f * s);
            pad.add(make_grid(80, 100, slab, f.part, [&](float u, float v, SurfaceAttrs& t) {
                Vec3 q{(u - .5f) * 1.9f, (v - .5f) * 2.38f, .131f}, w = phase + q + X * s * 5;
                float oil = smoothstep(.12f, .45f, fbm(w * 1.7f, 4)), wheel = std::exp(-sq((q.x - s * .1f) / .17f));
                q.z += .0012f * std::sin(q.y * 240) + .0015f * gradient_noise(w * 6);
                t.color_jitter = clampf(-.75f * oil - .3f * wheel + .3f * gradient_noise(w * 3), -1, 1);
                return q;
            }), .2f * s);
        }
        CurveSet cracks;
        cracks.name = "Slab shrinkage cracks";
        cracks.material = dark;
        cracks.part = f.part;
        for (int i = 0; i < int(wear * 6); ++i) {
            Rng r(seed.child("crack", i));
            float px = r.range(-1.6f, 1.6f), py = L + r.range(-.2f, 1.7f);
            Vec2 d = r.disk() * .06f;
            for (int j = 0; j < 26; ++j) {
                Vec2 q = Vec2{px, py} + d + r.disk() * .032f;
                if (std::abs(q.x) > 1.88f || q.y > L + 1.9f || q.y < L - .36f) break;
                cracks.add_strand({{px, py, .0555f}, {q.x, q.y, .0555f}}, {.0022f, .0018f});
                px = q.x, py = q.y;
            }
        }
        if (!cracks.empty()) kit.asset.curves.push_back(std::move(cracks));
        auto b = kit.group("Bollards", stock);
        for (float s : {-1.f, 1.f}) {
            Vec3 at{s * 1.72f, L + .55f, -.3f};
            b.rod(at, at + Z * 1.32f, .084f, safety, 28);
            b.rod(at + Z * 1.32f, at + Z * 1.36f, .084f, cast, 28, 0, .55f);
            for (float z : {.62f, .96f}) b.rod(at + Z * z, at + Z * (z + .12f), .0848f, dark, 28);
        }
    }

    void stores() {
        auto f = kit.group("Drums and pallets", stock);
        const float px = -R - .95f, py = L - 2.1f;
        for (int k : {0, 1})
            for (int j = 0; j < (k ? 4 : 1); ++j) skid(f.offset(px, py - 1.35f * k, .015f + .145f * j), seed.child("skid", k * 8 + j));
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("drum", i));
            float ox = r.range(-.02f, .02f), turn = r.range(0, 6);
            drum(f.offset(px + (i % 2 ? .3f : -.3f) + ox, py + (i / 2 ? .3f : -.3f), .16f).local(Mat4::rotation_z(turn)), i == 1 || i == 2 ? drum_rust : drum_blue, i);
        }
        // An arch offcut leans against the shell.
        std::vector<Vec4> color;
        auto g = make_grid(90, 26, zinc, stock, [&](float u, float v) {
            float y = (u - .5f) * 1.1f, z = 1.75f * v;
            color.push_back(matte(galvanizing(albedo(zinc), phase + Vec3{y, z, 7}, {y + 20, z}, 0, .8f * std::exp(-z / .2f), .3f)));
            return Vec3{-R - .56f + .34f * v + .1f * v * v + .012f * std::cos(y * kTwoPi / .1f), -.27f * L + y, z - .01f};
        });
        g.vertex_albedo = std::move(color);
        kit.group("Spare sheet", stock).add(g);
    }
    void skid(Frame f, Seed key) {
        Rng r(key);
        auto s = f.local(Mat4::rotation_z(r.range(-.05f, .05f)));
        for (int i = 0; i < 7; ++i) {
            float tint = r.range(-.9f, .6f), shift = r.range(-.012f, .012f);
            s.box({shift, (i - 3) * .165f, .124f}, {1.16f, .098f, .018f}, pallet, .002f, tint);
        }
        for (float x : {-.55f, 0.f, .55f}) s.box({x, 0, .069f}, {.038f, 1.1f, .09f}, pallet, .003f, -.4f);
        for (float y : {-.48f, 0.f, .48f}) s.box({0, y, .011f}, {1.16f, .098f, .018f}, pallet, .002f, -.6f);
    }
    void drum(Frame f, MaterialId id, int k) {
        f.add(make_grid(36, 40, id, f.part, [&](float u, float v, SurfaceAttrs& t) {
            float a = u * kTwoPi, z = v * .88f, hoop = std::exp(-sq((z - .29f) / .013f)) + std::exp(-sq((z - .59f) / .013f));
            float dent = .012f * fbm(phase + Vec3{2 * std::cos(a), 2 * std::sin(a), 3 * z + k * 9}, 3), r = .286f + .011f * hoop + .007f * float(v < .02f || v > .98f) + dent;
            t.color_jitter = .5f * fbm(phase + Vec3{a * 2, z * 3, float(k)}, 3) - .4f * std::exp(-z * 9);
            return Vec3{r * std::cos(a), r * std::sin(a), z};
        }));
        f.rod({0, 0, .85f}, {0, 0, .864f}, .282f, id, 40, -.2f);
        f.rod({.18f, .05f, .864f}, {.18f, .05f, .877f}, .032f, bolt, 14);
        f.rod({-.19f, -.06f, .864f}, {-.19f, -.06f, .874f}, .016f, bolt, 12);
    }

    void ground() {
        const float site = p.site_context;
        const Rect2D footprint{{-R - .16f, -L}, {R + .16f, L + .5f * std::min(1.f, 2 * site)}}; // reaches under the loading slab
        add_flatten_cutout(kit.asset, footprint, site > .01f ? -.045f : 0, lerpf(.3f, 2, site), lerpf(1, 2.8f, site));
        auto& h = kit.asset.terrain_hint;
        h.patch_radius = std::max(26.f, 2.8f * std::max(p.width, p.depth));
        h.accent_radius = 0;
        h.slope_deg = 1;
        h.relief_amplitude = .3f;
        h.scatter_grass = site > .01f;
        h.preferred_camera_dist = 1.33f * length(Vec2{p.width, p.depth});
        h.preferred_target_z = .45f * p.ridge_height;
        if (!add_feathered_apron(kit, footprint, {.cover = ApronCover::Gravel, .margin = 2.4f, .grass = .35f})) return;
        if (site >= .5f) {
            loading();
            stores();
        }
        const size_t rocks = kit.asset.instances.size();
        for (int i = 0; i < 5; ++i) {
            Prototype rock;
            rock.name = "Field stone";
            add_field_stone({rock.meshes.emplace_back(), kit.parts.ground}, seed.child("rock", i), 1);
            kit.repeat(std::move(rock));
        }
        const float hx = R + .16f + 1.8f * site, hy = L + 1.8f * site;
        for (int i = 0, n = int(22 * 4 * hx * hy * site); i < n; ++i) {
            Rng r(seed.child("ballast", i));
            Vec2 at{r.range(-1, 1) * hx, 0};
            at.y = r.range(-1, 1) * hy;
            float radius = r.range(.01f, .034f), rim = std::min(hx - std::abs(at.x), hy - std::abs(at.y)), k = r.range(.45f, 1.05f), yaw = r.range(0, kTwoPi);
            if (footprint.contains(at, .02f) || (std::abs(at.x) < 1.98f && at.y > 0) || !r.chance(saturate(.15f + .6f * rim))) continue;
            InstanceState s;
            s.tint_scale = Vec3{1.05f, .97f, .86f} * k;
            s.nir_scale = k;
            kit.asset.instances[rocks + r.range_int(0, 4)].add(Mat4::translation({at.x, at.y, .012f - .2f * radius}) * Mat4::rotation_z(yaw) * Mat4::scale(radius), s);
        }
    }

    bool build() {
        for (auto id : {kit.mat.roof, kit.mat.wall, zinc, bolt})
            if (id == zinc || id == bolt || covering_of(id == kit.mat.roof ? p.roof_material : p.wall_material) == Covering::Corrugated)
                kit.materials.tune(id, [&](PhysicalMaterial& m) {
                    m.micro_detail = kit.materials.get(mat_id(B::GalvanizedSteel)).micro_detail; // the ribs are modelled
                    m.metallic = id == bolt ? .5f : .26f;
                    if (id != bolt) m.roughness = .6f;
                    m.weathering_tint = {.17f, .135f, .1f};
                });
        kit.materials.tune(slab, [](PhysicalMaterial& m) { m.moisture_darkening = .3f; });
        fixings();
        foundation();
        barrel();
        endwalls();
        rooftop();
        ground();
        dress_facade(kit, {.eave = std::min(3.1f, .8f * p.ridge_height), .front = L, .plain_front = false, .plain_sides = false});
        return kit.finish(350 * p.width * p.depth, {.ao_samples = 28, .ao_radius = 1.1f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "quonset_hut";
    asset.category = "building.utility";
    auto p = StructureParams::from_asset_params(
        params,
        {.width = 7.5f, .depth = 12, .eave_height = .52f, .roof_type = RoofType::Arched, .wall_material = "corrugated_metal",
         .roof_material = "corrugated_metal", .trim_material = "dark_trim", .window_ratio = .2f},
        {.width = {5, 14}, .depth = {5, 40}, .stories = {1, 1}, .eave_height = {.2f, 1.6f}});
    // Caller tints multiply the stock colors, so 1 is neutral. A material chosen by the caller shows its own finish.
    if (!p.has("wall_material")) p.wall_tint = p.wall_tint * Vec3{1.16f, 1.157f, 1.17f};
    if (!p.has("roof_material")) p.roof_tint = p.roof_tint * Vec3{1.16f, 1.157f, 1.17f};
    if (!p.has("trim_material")) p.trim_tint = p.trim_tint * Vec3{1.16f, 1.86f, 1.68f};
    // The ridge runs along Y here, so the rise follows half the width. A semicircle is the stock section.
    const float half = p.width / 2, spring = p.eave_height + .02f;
    float rise = p.has("ridge_height") ? p.ridge_height - spring : p.has("roof_pitch_deg") ? half * std::tan(p.roof_pitch_deg * kPi / 180) : half;
    p.ridge_height = spring + clampf(rise, .6f * half, 1.3f * half);
    // Modules follow the curve of the arch and are placed here instead of by the shared scatter. So are tarps, which must miss the vents.
    float solar = std::exchange(p.roof_solar, 0.f), tarp = std::exchange(p.roof_tarp_patch, 0.f);
    StructureKit kit(asset, p, seed, env);
    // Tints leave the infrared alone, so the stock coatings state their own 850 nm reflectance.
    for (auto [name, id, nir] : {std::tuple{"wall_material", kit.mat.wall, .24f}, {"roof_material", kit.mat.roof, .24f}, {"trim_material", kit.mat.trim, .13f}})
        if (!p.has(name)) kit.materials.tune(id, [nir](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(m.reflectance.to_linear_srgb(), nir); });
    return Quonset{.kit = kit, .solar = solar, .tarp = tarp}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("quonset_hut", "building.utility",
                    "Corrugated galvanized arch hut on concrete stem walls with recessed ends, steel sash and turbine vents", generate)
