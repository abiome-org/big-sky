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

// Length runs along X with the hitch at +X. The floor stands foundation_height above grade.
struct Trailer {
    StructureKit& kit;
    const float cooling; // chance of the packaged rooftop unit
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed;
    const Vec3 phase = kit.phase;
    const float wear = kit.wear, x = p.width / 2, y = p.depth / 2, floor = p.foundation_height, eave = p.eave_height;
    const float crown = std::max(.02f, p.ridge_height - eave - .11f);
    const float door_x = .17f * x + .48f;
    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        s.overhang = s.rake = .08f;
        s.fascia = .16f;
        s.soffit = false;
        s.gutter = Gutter::None;
        return s;
    }();
    const bool bowed = roof.type == RoofType::Arched; // the factory roof, one coated membrane over a slight crown
    const bool ribbed_siding = bowed && covering_of(p.wall_material) == Covering::Corrugated;

    const PartId bars = kit.asset.register_part("Security bars", "building.security_grille");
    const PartId chassis = kit.asset.register_part("Chassis and drawbar", "vehicle.chassis");
    const PartId wheels = kit.asset.register_part("Transport axles", "vehicle.wheel");
    const PartId power = kit.asset.register_part("Temporary service", "building.electrical");
    const PartId goods = kit.asset.register_part("Site safety goods", "object.construction");

    MaterialId enamel(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = kit.materials.finish(B::DarkInterior, name, rgb, nir, rough);
        kit.materials.tune(id, [](PhysicalMaterial& m) {
            m.micro_detail = MicroDetailType::MembraneRoof;
            m.bump_strength = .02f;
            m.weathering_tint = {.16f, .125f, .085f};
        });
        return id;
    }
    const MaterialId black = enamel("chassis_enamel", {.024f, .023f, .022f}, .035f, .6f);
    const MaterialId cabinet = enamel("condenser_enamel", {.4f, .385f, .33f}, .43f, .5f);
    const MaterialId leaf = enamel("door_enamel", {.13f, .15f, .16f}, .2f, .48f);
    const MaterialId white = enamel("white_enamel", {.52f, .51f, .47f}, .55f, .52f);
    const MaterialId orange = enamel("cone_orange", {.6f, .085f, .012f}, .58f, .5f);
    const MaterialId yellow = enamel("sign_yellow", {.6f, .36f, .02f}, .6f, .45f);
    const MaterialId pine = kit.materials.finish(B::WeatheredTimber, "construction_pine", {.29f, .2f, .115f}, .43f, .8f);
    const MaterialId alu = kit.materials.named("aluminum"), zinc = kit.mat.metal, rust = kit.mat.rust;

    Vec4 albedo(MaterialId id) const {
        auto& r = kit.materials.get(id).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }

    // Folded siding with streaks below the openings, splash above the rim rail and rust at the fixings.
    size_t screw = 0;
    void ribbed(Frame f, Seed key, float half, const std::vector<Opening>& holes) {
        constexpr float pitch = .1524f;
        const Vec4 paint = albedo(kit.mat.wall);
        const Vec3 n = Rng(key).unit_sphere() * 31;
        std::vector<float> cuts{-half, half};
        for (auto& o : holes) cuts.insert(cuts.end(), {o.rect.lo.x, o.rect.hi.x});
        std::sort(cuts.begin(), cuts.end());
        auto fold = [&](float u) {
            float d = std::abs(std::remainder(u, pitch));
            return .0135f * (1 - smoothstep(.013f, .026f, d)) + .003f * (1 - smoothstep(.003f, .007f, std::abs(d - .051f)));
        };
        auto run = [&](float a, float b, float lo, float hi) {
            if (b - a < .004f || hi - lo < .01f) return;
            std::vector<Vec4> color;
            auto g = make_grid(int((b - a) / .0127f), int((hi - lo) / .075f), kit.mat.wall, f.part, [&](float u, float v, SurfaceAttrs& t) {
                float px = lerpf(a, b, u), py = lerpf(lo, hi, v), up = py - floor;
                Vec3 q = n + Vec3{px, 0, py};
                float streak = std::max(0.f, fbm(n + Vec3{px * 13, 0, py * .55f}, 3) + .16f), drop = 0;
                for (auto& o : holes)
                    if (o.kind == Opening::Kind::Window && py < o.rect.lo.y && px > o.rect.lo.x - .06f && px < o.rect.hi.x + .06f) {
                        float corner = std::min(std::abs(px - o.rect.lo.x), std::abs(px - o.rect.hi.x));
                        drop = std::max(drop, std::exp(-(o.rect.lo.y - py) / .5f) * (.35f + .9f * std::exp(-corner / .06f)));
                    }
                float splash = std::exp(-std::max(0.f, up) / .16f) * (.6f + .7f * fbm(q * 4.f, 3));
                float dirt = saturate(wear * (.75f * streak + .7f * drop * (.5f + 2 * streak) + 1.1f * splash + .35f * std::exp(-(eave - py) / .1f)));
                float scab = smoothstep(.36f, .5f, fbm(q * Vec3{8, 1, 5}, 4) + .3f * std::exp(-up / .07f) - .27f * (1 - wear));
                color.push_back(matte(mix(mix(paint, {.215f, .17f, .115f, .25f}, .75f * dirt), {.135f, .058f, .03f, .16f}, scab)));
                t.color_jitter = .2f * gradient_noise(q * 1.4f);
                // Oil canning between fixings bends the sky reflection.
                return Vec3{px, py, fold(px) + .0025f * gradient_noise(q * Vec3{3.1f, 1, 1.7f})};
            });
            g.vertex_albedo = std::move(color);
            f.add(g);
        };
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            float mid = (cuts[i] + cuts[i + 1]) / 2, from = floor - .06f;
            for (auto& o : holes)
                if (o.rect.lo.x < mid && o.rect.hi.x > mid) {
                    run(cuts[i], cuts[i + 1], from, o.rect.lo.y);
                    from = o.rect.hi.y;
                }
            run(cuts[i], cuts[i + 1], from, eave);
        }
        for (float px = -half + pitch * 1.5f; px < half; px += pitch * 2)
            for (float py : {floor - .03f, floor + 1.23f, eave - .045f}) {
                Vec2 at{std::round(px / pitch - .5f) * pitch + pitch / 2, py};
                if (std::none_of(holes.begin(), holes.end(), [&](auto& o) { return o.rect.contains(at, .06f); }))
                    kit.asset.instances[screw].add(f.xf * Mat4::translation({at.x, at.y, .001f}));
            }
    }
    void screws() {
        Prototype s;
        s.name = "Gasketed siding screw";
        Frame f{s.meshes.emplace_back(), kit.parts.wall};
        f.rod({}, {0, 0, .003f}, .0085f, kit.mat.rubber, 10);
        f.rod({0, 0, .002f}, {0, 0, .008f}, .0056f, wear > .7f ? rust : zinc, 6);
        screw = kit.repeat(std::move(s));
    }

    void grille(Frame wall, const Rect2D& r) {
        auto f = wall.offset(r.center().x, r.center().y, 0).as(bars);
        float w = r.size().x, h = r.size().y;
        for (float v : {-h / 2 - .035f, 0.f, h / 2 + .045f}) f.box({0, v, .105f}, {w + .1f, .03f, .006f}, black, .001f);
        int n = std::max(5, int(w / .125f));
        for (int i = 0; i <= n; ++i) {
            float u = (float(i) / n - .5f) * (w + .06f);
            f.rod({u, -h / 2 - .06f, .112f}, {u, h / 2 + .075f, .112f}, .0065f, black, 8);
        }
        for (float s : {-1.f, 1.f})
            for (float v : {-h / 2 - .035f, h / 2 + .045f}) {
                f.box({s * (w / 2 + .055f), v, .058f}, {.026f, .03f, .1f}, black, .002f);
                f.box({s * (w / 2 + .065f), v, .02f}, {.06f, .07f, .007f}, black, .001f);
            }
    }

    void envelope() {
        const WindowSpec slider{.width = 1.15f, .height = 1, .sash = Sash::Sliding, .columns = 1, .rows = 1, .recess = .03f, .casing = .035f,
                                .header = Header::None, .cover = WindowCover::Blind, .room = .55f, .frame = alu};
        const DoorSpec entry{.width = .96f, .height = 2.06f, .leaf = DoorLeaf::Flush, .recess = .015f, .casing = .04f, .header = Header::None,
                             .room = .8f, .material = leaf};
        // window_ratio sets how many stock sliders each long wall carries.
        const float per_wall = p.window_ratio * p.width * (eave - floor) / (slider.width * slider.height);
        auto fill = [&](std::vector<Opening>& holes, float a, float b, float want) {
            int n = std::min(int(std::lround(want)), int((b - a) / (slider.width + .2f)));
            for (int i = 0; i < n; ++i) holes.push_back(window_opening(lerpf(a, b, (i + .5f) / n), floor + .92f, slider));
        };
        auto skin = kit.group("Siding", kit.parts.wall), fittings = kit.group("Doors and windows", kit.parts.trim);
        for (auto side : kWallSides) {
            std::vector<Opening> holes;
            if (side == WallSide::Front) {
                float near = door_x + .75f, away = door_x - 1.f, span = 2 * x - 2.35f; // seen from outside, +X is on the left
                fill(holes, -x + .35f, -near, per_wall * (x - near) / span);
                fill(holes, -away, x - .35f, per_wall * (x + away) / span);
                holes.push_back(door_opening(-door_x, floor - .01f, entry));
            } else if (side == WallSide::Rear) fill(holes, -x + .35f, x - .35f, per_wall);
            else if (side == WallSide::Right && per_wall > .5f) holes.push_back(window_opening(0, floor + .92f, slider));
            auto wall = wall_frame(skin, roof, side), trim = wall_frame(fittings, roof, side);
            bool front = side == WallSide::Front || side == WallSide::Rear;
            holes = arrange_openings(kit, wall, WallArea::rectangle({{front ? -x : -y, floor - .06f}, {front ? x : y, eave}}), std::move(holes));
            if (ribbed_siding) {
                ribbed(wall, seed.child("wall", int(side)), front ? x : y, holes);
                for (size_t i = 0; i < holes.size(); ++i) {
                    auto& o = holes[i];
                    auto f = trim.offset(o.rect.center().x, o.rect.lo.y, 0);
                    if (o.kind == Opening::Kind::Door) add_door_assembly(kit, f, seed.child("entry"), o.door);
                    else if (o.kind == Opening::Kind::Shop) add_shopfront(kit, f, seed.child("shop"), o.shop);
                    else add_recessed_window(kit, f, seed.child("window", 16 * int(side) + i), o.window);
                }
            } else {
                auto area = bowed ? WallArea::rectangle({{front ? -x : -y, floor - .06f}, {front ? x : y, eave}}) : roof_wall_area(roof, side, floor - .06f);
                add_wall(kit, wall, seed.child("wall", int(side)), area, {.thickness = .08f}, holes);
            }
            if (p.style != "open")
                for (auto& o : holes)
                    if (o.kind == Opening::Kind::Window) grille(trim, o.rect);
        }
        auto front = wall_frame(fittings, roof, WallSide::Front).offset(-door_x, floor, 0);
        // Narrow wired light let into the steel leaf, kick plate and a caged lamp.
        auto light = front.offset(.08f, 1.46f, .008f).as(kit.parts.door);
        light.box({}, {.27f, .5f, .004f}, kit.mat.dark);
        for (float s : {-1.f, 1.f}) {
            light.box({s * .14f, 0, .004f}, {.026f, .53f, .014f}, black, .002f);
            light.box({0, s * .255f, .004f}, {.3f, .026f, .014f}, black, .002f);
        }
        light.as(kit.parts.glass).offset(0, 0, .006f).pane(.26f, .49f, kit.mat.glass);
        front.box({0, .16f, .009f}, {.82f, .24f, .004f}, alu, .001f);
        auto lamp = front.offset(-.72f, 1.94f, 0).as(power);
        lamp.box({0, 0, .03f}, {.13f, .18f, .06f}, black, .012f);
        lamp.offset(0, -.02f, .068f).local(Mat4::rotation_x(.35f)).box({}, {.1f, .12f, .035f}, white, .012f);
        // Unlettered hazard and notice panels are color cues at survey scale.
        front.box({.86f, 1.7f, .025f}, {.36f, .5f, .006f}, yellow, .001f);
        front.box({.86f, 1.88f, .029f}, {.33f, .1f, .002f}, black);
        for (int i = 0; i < 5; ++i) front.box({.86f, 1.78f - .055f * i, .029f}, {.27f - .03f * (i % 3), .014f, .002f}, black);
        front.box({-.93f, 1.5f, .025f}, {.3f, .42f, .006f}, white, .001f);
        front.box({-.93f, 1.65f, .029f}, {.28f, .1f, .002f}, orange);
        trim();
    }

    void trim() {
        auto t = kit.group("Corner trim and fascia", kit.parts.trim);
        const MaterialId edge = kit.mat.trim;
        float mid = (floor + eave) / 2, tall = eave - floor + .1f;
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) {
                t.box({sx * (x + .008f), sy * (y - .035f), mid}, {.022f, .1f, tall}, edge, .003f);
                t.box({sx * (x - .035f), sy * (y + .008f), mid}, {.1f, .022f, tall}, edge, .003f);
            }
        for (float s : {-1.f, 1.f}) {
            t.box({0, s * (y + .012f), floor - .075f}, {2 * x + .04f, .025f, .055f}, zinc, .003f);
            t.box({s * (x + .012f), 0, floor - .075f}, {.025f, 2 * y + .04f, .055f}, zinc, .003f);
            t.rod({-x + .1f, s * (y + .066f), eave + .02f}, {-x + .1f, s * (y + .066f), .2f}, .03f, kit.mat.wall, 14);
            for (float z : {eave - .2f, .6f * eave, 1.f}) t.box({-x + .1f, s * (y + .04f), z}, {.09f, .06f, .022f}, zinc, .002f);
            if (!bowed) continue;
            t.box({0, s * (y + .022f), eave + .045f}, {2 * x + .1f, .045f, .16f}, edge, .006f);
            t.box({0, s * (y + .05f), eave + .118f}, {2 * x + .13f, .075f, .014f}, alu, .003f);
            t.box({s * (x + .022f), 0, eave + .045f}, {.045f, 2 * y + .08f, .16f}, edge, .006f);
            // The end cap closes the crown above the fascia.
            std::vector<Vec3> cap{{-y, eave + .1f, .02f}, {y, eave + .1f, .02f}};
            for (int i = 0; i <= 16; ++i) cap.push_back({y * (1 - i / 8.f), bow(y * (1 - i / 8.f)), .02f});
            t.facing({s * x, 0, 0}, X * s).poly(cap, edge);
        }
    }

    float bow(float py) const { return eave + .11f + crown * (1 - sq(py / y)); }
    void roofing() {
        auto cover = kit.group("Coated roof sheets", kit.parts.roof), top = kit.group("Rooftop equipment", kit.parts.hvac);
        RoofSurface surface;
        if (bowed) {
            coated_roof(cover);
            surface.z = [this](float, float py) { return bow(py) + .008f; };
            surface.n = [this](float, float py) { return normalize(Vec3{0, 2 * crown * py / sq(y), 1}); };
            surface.bounds = {{-x, -y}, {x, y}};
        } else surface = add_roof_envelope(kit, cover, roof, seed.child("roof"));
        // Plumbing stack, exhaust hood and condensers claim their places before anything loose.
        std::vector<Vec3> taken{{.55f * x, .34f * y, .25f}, {.3f * x, -.44f * y, .45f}};
        auto stack = top.offset(taken[0].x, taken[0].y, surface.z(taken[0].x, taken[0].y)), hood = top.offset(taken[1].x, taken[1].y, surface.z(taken[1].x, taken[1].y));
        const Vec2 pipe[]{{.1f, -.02f}, {.05f, .06f}, {.04f, .06f}, {.04f, .34f}, {.032f, .34f}, {.032f, .2f}, {0, .2f}};
        stack.lathe(pipe, black, 22);
        hood.box({0, 0, .06f}, {.34f, .34f, .18f}, zinc, .02f);
        hood.box({0, 0, .18f}, {.46f, .46f, .05f}, zinc, .018f);
        if (Rng(seed.child("cooling")).chance(cooling))
            for (int i = 0, n = std::max(1, int(std::lround(cooling * p.width * p.depth / 40))); i < n; ++i) {
                Vec2 at{lerpf(-.42f * x, -.42f * x + .55f * p.width, n > 1 ? float(i) / (n - 1) : 0), i % 2 ? .1f : -.1f};
                condenser(top.offset(at.x, at.y, surface.z(at.x, at.y) - .01f));
                taken.push_back({at.x, at.y, .95f});
            }
        surface.n = [taken, open = surface.n](float px, float py) {
            for (Vec3 t : taken)
                if (length(Vec2{px - t.x, py - t.y}) < t.z) return Z * -1; // no seat here
            return open(px, py);
        };
        scatter_roof_clutter(kit, top, surface, seed.child("clutter"));
    }

    void coated_roof(Frame f) {
        std::vector<Vec4> color;
        const Vec4 coat = albedo(kit.mat.roof);
        auto g = make_grid(std::clamp(int(p.width * 20), 60, 400), 64, kit.mat.roof, f.part, [&](float u, float v, SurfaceAttrs& t) {
            Vec3 q{lerpf(-x - .03f, x + .03f, u), lerpf(-y - .03f, y + .03f, v), 0}, n = phase + q;
            float seam = std::abs(std::remainder(q.x + .6f, 1.2f)), lap = std::exp(-sq(seam / .045f));
            float pond = smoothstep(.02f, .32f, fbm(n * Vec3{.55f, .9f, 1}, 4)), grime = fbm(n * Vec3{4.2f, 1.5f, 3}, 4);
            float brush = fbm(n * Vec3{1.3f, 18, 1}, 2), rim = std::exp(-(y - std::abs(q.y)) / .09f);
            Vec4 c = mix(coat, {.27f, .235f, .18f, .3f}, saturate(wear * (.85f * pond + .75f * grime + .6f * rim + .16f)));
            c = mix(c, coat * 1.1f, .7f * lap * float(brush > -.12f)); // fresh coating rolled along the laps
            color.push_back(matte(c * (1 - .42f * wear * std::exp(-sq((seam - .075f) / .022f)))));
            t.color_jitter = .35f * grime;
            q.z = bow(q.y) + .0045f * lap + .003f * brush * lap + .01f * fbm(n * 1.1f, 3);
            return q;
        });
        g.vertex_albedo = std::move(color);
        f.add(g);
        if (kit.env.snow_load < .05f) return;
        kit.group("Roof snow", kit.parts.roof).add(make_grid(160, 50, kit.mat.snow, f.part, [&](float u, float v) {
            Vec3 q{lerpf(-x, x, u), lerpf(-y, y, v), 0};
            float rim = saturate(std::min(x - std::abs(q.x), y - std::abs(q.y)) / .12f);
            q.z = bow(q.y) - .01f + .3f * kit.env.snow_load * std::sqrt(rim) * (.8f + .35f * fbm(phase + q * .8f, 3));
            return q;
        }));
    }

    // Packaged unit with louvered coil guards and an open fan on top.
    void condenser(Frame curb) {
        constexpr float w = 1.32f, d = .94f, h = .78f, throat = .34f;
        for (float s : {-1.f, 1.f}) curb.box({0, s * .36f, .03f}, {1.5f, .09f, .09f}, pine, .004f);
        auto f = curb.offset(0, 0, .08f);
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) f.box({sx * (w / 2 - .03f), sy * (d / 2 - .03f), h / 2}, {.06f, .06f, h}, cabinet, .004f);
        f.box({0, 0, h / 2}, {w - .13f, d - .13f, h - .04f}, black);
        f.box({0, 0, .03f}, {w, d, .06f}, cabinet, .004f);
        for (int i = 0; i < 17; ++i) {
            float z = .1f + i * .036f;
            for (float s : {-1.f, 1.f})
                f.offset(-.2f, s * (d / 2 - .02f), z).local(Mat4::rotation_x(s * -.65f)).box({}, {w - .5f, .034f, .003f}, cabinet, 0, .1f);
            f.offset(-w / 2 + .02f, 0, z).local(Mat4::rotation_y(-.65f)).box({}, {.034f, d - .1f, .003f}, cabinet, 0, .1f);
        }
        for (float s : {-1.f, 1.f}) f.box({w / 2 - .24f, s * (d / 2 - .012f), h / 2}, {.38f, .02f, h - .08f}, cabinet, .004f, .15f);
        f.box({w / 2 - .01f, 0, h / 2}, {.02f, d - .1f, h - .08f}, cabinet, .004f, -.2f);
        f.box({w / 2 - .19f, 0, h}, {.38f, d, .014f}, cabinet, .003f);
        auto fan = f.offset(-.19f, 0, h);
        fan.add(make_grid(72, 3, cabinet, f.part, [&](float u, float v) {
            Vec3 o = radial(u * kTwoPi);
            float square = std::min((w / 2 - .19f) / std::max(1e-4f, std::abs(o.x)), (d / 2) / std::max(1e-4f, std::abs(o.y)));
            return o * lerpf(square, throat, v) + Z * (.025f * float(v == 1) - .012f * float(v == 0));
        }));
        fan.rod({0, 0, -.12f}, {0, 0, -.115f}, throat, kit.mat.dark, 36);
        fan.rod({0, 0, -.1f}, {0, 0, -.01f}, .065f, black, 20);
        for (int i = 0; i < 4; ++i)
            fan.local(Mat4::rotation_z(i * kHalfPi + .3f) * Mat4::translation({.17f, 0, -.055f}) * Mat4::rotation_x(.42f)).box({}, {.27f, .17f, .004f}, zinc, .001f);
        for (int i = 1; i < 9; ++i)
            fan.offset(0, 0, .037f - .0015f * i).add(geom_ops::make_hollow_cylinder(i * .0415f - .002f, i * .0415f + .002f, .004f, 40, 1, black, f.part));
        for (int i = 0; i < 8; ++i) fan.rod({0, 0, .041f}, radial(i * kPi / 4) * .345f + Z * .028f, .0028f, black, 6);
    }

    // Rolled section with a web and two flanges.
    void girder(Frame f, Vec3 a, Vec3 b, float depth, float width) {
        f.beam(a, b, .06f * width, depth, black, Z, 0);
        for (float s : {-1.f, 1.f}) f.beam(a + Z * (s * (depth / 2 - .006f)), b + Z * (s * (depth / 2 - .006f)), width, .012f, black, Z, .002f);
    }

    void undercarriage() {
        auto f = kit.group("I-beam chassis", chassis);
        const float rail = .51f * y, depth = std::min(.26f, .4f * floor), top = floor - .13f;
        f.box({0, 0, floor - .07f}, {2 * x - .03f, 2 * y - .03f, .1f}, black, .004f);
        for (float s : {-1.f, 1.f}) girder(f, {-x + .05f, s * rail, top - depth / 2}, {x - .05f, s * rail, top - depth / 2}, depth, .13f);
        for (float px = -x + .25f; px < x; px += 1.22f) {
            girder(f, {px, -rail, top - .055f}, {px, rail, top - .055f}, .1f, .06f);
            for (float s : {-1.f, 1.f}) {
                // Outriggers taper from beam depth to the rim rail.
                f.rod({px, s * rail, top - .1f}, {px, s * (y - .08f), top - .03f}, .028f, black, 4, 0, .8f);
                f.box({px, s * (rail + y) / 2, top - .015f}, {.06f, y - rail, .016f}, black);
            }
        }
        // The drawbar converges on the ball coupler, with a screw jack behind it.
        Vec3 nose{x + 1.35f, 0, top - depth + .05f};
        for (float s : {-1.f, 1.f}) f.beam({x - .9f, s * rail, nose.z}, nose + Vec3{0, s * .05f, 0}, .06f, .13f, black, Z, .004f);
        auto hitch = f.offset(nose.x, 0, nose.z);
        hitch.box({.02f, 0, .02f}, {.22f, .12f, .1f}, black, .012f);
        hitch.box({.2f, 0, .045f}, {.22f, .085f, .06f}, zinc, .02f);
        hitch.rod({.27f, 0, -.03f}, {.27f, 0, .05f}, .05f, zinc, 20);
        hitch.box({.15f, 0, .095f}, {.13f, .03f, .025f}, rust, .004f);
        hitch.rod({-.22f, 0, .02f - nose.z}, {-.22f, 0, .5f}, .028f, zinc, 16);
        hitch.rod({-.22f, 0, .02f}, {-.22f, 0, .4f}, .038f, black, 16);
        hitch.rod({-.22f, 0, .46f}, {-.22f, .17f, .46f}, .009f, zinc, 8);
        hitch.rod({-.22f, .17f, .46f}, {-.22f, .17f, .56f}, .012f, black, 8);
        hitch.rod({-.22f, 0, -nose.z - .05f}, {-.22f, 0, .03f - nose.z}, .09f, rust, 18);
        axles(rail);

        auto pad = kit.group("Stacked piers", kit.parts.foundation);
        CurveSet straps;
        straps.name = "Tie-down straps";
        straps.material = zinc;
        straps.part = chassis;
        int n = std::max(3, int(std::round(2 * x / 2.35f)));
        for (int i = 0; i <= n; ++i)
            for (float s : {-1.f, 1.f}) {
                pier(pad.offset(lerpf(-x + .42f, x - .42f, float(i) / n), s * rail, 0), seed.child("pier", 2 * i + int(s > 0)), top - depth);
                if (i == n) continue;
                // Ground anchors restrain the frame between piers.
                float px = lerpf(-x + .42f, x - .42f, (i + .5f) / n), py = s * (y - .05f);
                straps.add_strand({{px, s * rail, top - .02f}, {px + .03f, py, .04f}}, {.016f, .016f});
                f.rod({px + .03f, py, -.5f}, {px + .03f, py, .07f}, .018f, rust, 10);
            }
        kit.asset.curves.push_back(std::move(straps));
        if (p.style == "skirted") add_foundation_skirt(kit, {{-x, -y}, {x, y}}, floor - .1f, .5f, -.03f, kit.mat.wall);
    }

    // Dry-stacked hollow block, alternate courses turned, with a timber cap and wedges under the beam.
    void pier(Frame f, Seed key, float top) {
        Rng r(key);
        f.box({0, 0, -.235f}, {.62f, .56f, .53f}, kit.mat.concrete, .012f, r.range(-.4f, .3f));
        int courses = std::max(0, int((top - .09f) / .193f));
        float z = .03f + courses * .193f;
        for (int j = 0; j < courses; ++j)
            for (float s : {-1.f, 1.f}) {
                float yaw = r.range(-.03f, .03f) + (j & 1 ? kHalfPi : 0), dx = r.range(-.008f, .008f), dy = r.range(-.008f, .008f);
                add_concrete_block(kit, f.offset(dx, dy, .03f + j * .193f).local(Mat4::rotation_z(yaw)).offset(0, s * .099f, 0), key.child("block", 2 * j + int(s > 0)));
            }
        int planks = std::max(1, int((top - z - .02f) / .042f));
        for (int i = 0; i < planks; ++i, z += .042f)
            f.offset(0, 0, z + .02f).local(Mat4::rotation_z(kHalfPi * (i % 2))).box({}, {.42f, .39f, .04f}, pine, .004f, r.range(-.8f, -.3f));
        for (float s : {-1.f, 1.f})
            f.offset(s * .07f, 0, (z + top) / 2).local(Mat4::rotation_y(s * .05f)).box({}, {.24f, .09f, std::max(.012f, top - z)}, pine, .002f, -.3f);
    }

    void axles(float rail) {
        auto f = kit.group("Tandem transport axles", wheels);
        const float outer = std::min(.365f, .4f * floor), hub = outer - .012f;
        constexpr float wide = .2f;
        for (float px : {-.2f * x - 1.18f * outer, -.2f * x + 1.18f * outer}) {
            f.rod({px, -y + .28f, hub}, {px, y - .28f, hub}, .045f, black, 14);
            for (float s : {-1.f, 1.f}) {
                f.rod({px - .34f, s * rail, hub + .11f}, {px + .34f, s * rail, hub + .11f}, .022f, rust, 4);
                auto w = f.offset(px, s * (y - .2f), hub).local(Mat4::rotation_x(-s * kHalfPi));
                add_tire(kit, w.offset(0, 0, -wide / 2), seed.child("tire", int(px * 100 + 5000) + int(s > 0)), outer, wide);
                float rim = .59f * outer;
                const Vec2 dish[]{{rim, -.08f}, {rim, .085f}, {.92f * rim, .085f}, {.86f * rim, .03f}, {.45f * rim, .035f}, {.3f * rim, .06f}, {.24f * rim, .09f}, {0, .095f}};
                w.lathe(dish, white, 36, -.2f);
                for (int i = 0; i < 6; ++i) w.rod(radial(i * kTwoPi / 6) * (.42f * rim) + Z * .03f, radial(i * kTwoPi / 6) * (.42f * rim) + Z * .056f, .011f, rust, 6);
                for (int i = 0; i < 5; ++i) w.rod(radial(i * kTwoPi / 5 + .3f) * (.67f * rim) + Z * .03f, radial(i * kTwoPi / 5 + .3f) * (.67f * rim) + Z * .0365f, .025f, kit.mat.dark, 14);
            }
        }
    }

    // Landing with a stair on one side and a guarded ramp running back along the wall.
    void access() {
        auto f = kit.group("Timber stair and ramp", kit.parts.stairs);
        const float y0 = y + .05f, deep = 1.45f, wide = 1.62f, top = floor - .03f, left = door_x - wide / 2, right = door_x + wide / 2, y1 = y0 + deep;
        int id = 0;
        auto piece = [&](Vec3 a, Vec3 b, Vec2 s) { f.beam(a, b, s.x, s.y, pine, Z, .003f, Rng(seed.child("lumber", id++)).range(-.8f, .7f)); };
        constexpr Vec2 stud{.038f, .089f}, joist{.038f, .14f}, plank{.139f, .038f}, post{.089f, .089f};
        for (float py = y0 + .075f; py < y1; py += .145f) piece({left, py, top - .019f}, {right, py, top - .019f}, plank);
        for (float px : {left + .02f, door_x, right - .02f}) piece({px, y0, top - .11f}, {px, y1, top - .11f}, joist);
        for (float px : {left, right})
            for (float py : {y0 + .08f, y1 - .05f}) piece({px, py, -.12f}, {px, py, top + 1}, post);
        const int steps = std::max(2, int(std::ceil(top / .185f)));
        const float rise = top / steps, tread = .28f, foot = y1 + tread * (steps - 1);
        for (float px : {door_x - .02f, right - .06f, (door_x + right) / 2 - .04f}) piece({px, y1 - .02f, top - .15f}, {px, foot + .1f, -.02f}, {.038f, .235f});
        for (int i = 1; i < steps; ++i)
            for (float o : {-.068f, .072f}) {
                float py = y1 + (i - .5f) * tread + o, z = top - i * rise - .019f;
                piece({door_x - .06f, py, z}, {right, py, z}, {.135f, .038f});
            }
        for (float px : {door_x - .06f, right}) {
            piece({px, foot - .05f, -.12f}, {px, foot - .05f, rise + .95f}, stud);
            for (float h : {.94f, .48f}) piece({px, y1 - .05f, top + h}, {px, foot + .01f, rise + h - .08f}, stud);
        }
        const float run = std::min(5.4f * floor, left + x + .9f), start = left - run, ry0 = y0 + .08f, ry1 = y0 + 1.22f;
        auto level = [&](float px) { return lerpf(.03f, top, saturate((px - start) / run)); };
        const int n = int(run / .1445f);
        for (int i = 0; i < n; ++i) {
            float px = start + (i + .5f) * run / n;
            Rng r(seed.child("ramp", i));
            float tint = r.range(-.8f, .7f), shift = r.range(-.012f, .012f), warp = r.range(-.003f, .003f);
            auto b = f.offset(px, (ry0 + ry1) / 2 + shift, level(px) - .019f + warp).local(Mat4::rotation_y(-std::atan2(top - .03f, run)));
            b.box({}, {.139f, ry1 - ry0, .038f}, pine, .003f, tint);
            if (i % 2 == 0) b.box({0, 0, .021f}, {.05f, ry1 - ry0 - .16f, .003f}, black, 0, .3f); // grip strip
        }
        for (float py : {ry0 + .03f, ry1 - .03f}) piece({start + .06f, py, level(start) - .09f}, {left, py, top - .11f}, joist);
        for (int i = 0; i <= 4; ++i) {
            float px = lerpf(start + .12f, left - .1f, i / 4.f);
            for (float py : {ry0, ry1}) piece({px, py, -.12f}, {px, py, level(px) + (py == ry1 ? .98f : -.05f)}, post);
        }
        for (float h : {.93f, .5f, .11f}) piece({start + .06f, ry1 + .064f, level(start) + h}, {left - .03f, ry1 + .064f, top + h}, stud);
        for (float h : {.94f, .5f}) {
            piece({left, y1 - .005f, top + h}, {door_x - .03f, y1 - .005f, top + h}, stud);
            piece({right + .06f, y0, top + h}, {right + .06f, y1, top + h}, stud);
        }
        f.box({door_x, y0 + .4f, top + .004f}, {.86f, .52f, .012f}, black, .003f);
    }

    // Meter, disconnect and weatherhead on the end wall away from the hitch.
    void service() {
        auto f = wall_frame(kit.group("Temporary service", power), roof, WallSide::Left).offset(-.31f * y, 0, 0);
        float mid = .56f * eave, head = p.ridge_height + .85f;
        f.box({0, mid, .075f}, {.36f, .62f, .13f}, cabinet, .012f, -.5f);
        f.box({0, mid - .02f, .143f}, {.31f, .54f, .008f}, cabinet, .003f, -.2f);
        f.rod({0, mid + .55f, .02f}, {0, mid + .55f, .16f}, .095f, cabinet, 28, -.3f);
        f.rod({0, mid + .55f, .15f}, {0, mid + .55f, .21f}, .075f, kit.mat.glass, 28);
        f.rod({0, mid + .31f, .06f}, {0, head, .06f}, .027f, zinc, 14);
        f.rod({0, .05f, .06f}, {0, mid - .3f, .06f}, .024f, zinc, 14);
        f.offset(0, head, .1f).local(Mat4::rotation_x(.7f)).box({}, {.075f, .09f, .13f}, zinc, .02f);
        for (float v : {1.1f, .82f * eave, eave - .1f}) f.box({0, v, .035f}, {.09f, .02f, .05f}, zinc, .002f);
    }

    void yard() {
        auto f = kit.group("Cones and offcuts", goods);
        for (Vec3 c : {Vec3{x + .75f, .95f, .1f}, Vec3{x + 1.8f, -.45f, -.7f}, Vec3{x + 1.75f, .6f, .5f}}) {
            auto g = f.offset(c.x, c.y, .012f).local(Mat4::rotation_z(c.z));
            g.box({0, 0, .015f}, {.36f, .36f, .03f}, black, .008f);
            const Vec2 cone[]{{.135f, .028f}, {.027f, .7f}, {0, .708f}}, sleeve[]{{.0755f, .4f}, {.0533f, .54f}};
            g.lathe(cone, orange, 36);
            g.lathe(sleeve, white, 36);
        }
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("cut", i));
            float px = -x - r.range(.3f, .7f), py = r.range(-.8f, .2f), z = .02f + .038f * (i / 3), skew = r.range(-.1f, .1f), len = r.range(.9f, 1.7f);
            f.beam({px, py, z}, {px + skew, py + len, z}, .089f, .036f, pine, Z, .003f, r.range(-.8f, .7f));
        }
    }

    void ground() {
        float site = p.site_context;
        const Rect2D footprint{{-x, -y}, {x, y}};
        add_flatten_cutout(kit.asset, footprint, site > .01f ? -.045f : 0, lerpf(.3f, 2.2f, site), lerpf(1, 2.5f, site));
        auto& h = kit.asset.terrain_hint;
        h.patch_radius = std::max(26.f, 2.7f * p.width);
        h.accent_radius = 0;
        h.slope_deg = .9f;
        h.relief_amplitude = .28f;
        h.scatter_grass = site > .01f;
        h.preferred_camera_dist = 1.42f * p.width;
        h.preferred_target_z = .49f * eave;
        if (!add_feathered_apron(kit, footprint, {.cover = ApronCover::Gravel, .margin = 2.3f, .cell = .065f, .grass = .4f})) return;
        if (site >= .5f) yard();
        size_t rocks = kit.asset.instances.size();
        for (int i = 0; i < 5; ++i) {
            Prototype rock;
            rock.name = "Crushed stone";
            add_field_stone({rock.meshes.emplace_back(), kit.parts.ground}, seed.child("rock", i), 1);
            kit.repeat(std::move(rock));
        }
        float hx = x + 1.8f * site, hy = y + 1.8f * site;
        for (int i = 0, n = int(52 * 4 * hx * hy * site); i < n; ++i) {
            Rng r(seed.child("ballast", i));
            Vec2 at{r.range(-1, 1) * hx, 0};
            at.y = r.range(-1, 1) * hy;
            float radius = r.range(.011f, .034f), rim = std::min(hx - std::abs(at.x), hy - std::abs(at.y)), k = r.range(.5f, 1.05f), yaw = r.range(0, kTwoPi);
            if (!r.chance(saturate(.12f + .7f * rim))) continue;
            InstanceState s;
            s.tint_scale = Vec3{1.05f, .97f, .86f} * k;
            s.nir_scale = k;
            kit.asset.instances[rocks + r.range_int(0, 4)].add(Mat4::translation({at.x, at.y, .014f - .2f * radius}) * Mat4::rotation_z(yaw) * Mat4::scale(radius), s);
        }
    }

    bool build() {
        kit.materials.tune(kit.mat.wall, [](PhysicalMaterial& m) { m.metallic = std::min(m.metallic, .1f); });
        screws();
        envelope();
        roofing();
        undercarriage();
        access();
        service();
        ground();
        dress_facade(kit, {.front = y, .keep_clear = {{{door_x - 2, y}, {door_x + 2, y + 2.6f}}}, .plain_front = false, .plain_sides = false});
        return kit.finish(203 * p.width * p.depth, {.ao_samples = 28, .ao_radius = 1.1f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "construction_site_trailer";
    asset.category = "building.temporary";
    auto p = StructureParams::from_asset_params(
        params,
        {.width = 12, .depth = 3.2f, .eave_height = 3.47f, .ridge_height = 3.67f, .roof_type = RoofType::Arched, .foundation_height = .92f,
         .wall_material = "painted_metal", .roof_material = "membrane", .trim_material = "dark_trim",
         .window_ratio = .113f, .style = "barred", .roof_hvac = 1, .roof_antenna = 1},
        {.width = {5.5f, 24}, .depth = {2.2f, 5}, .stories = {1, 1}, .eave_height = {2.7f, 5}});
    // Caller tints multiply the stock colors, so 1 is neutral. A material chosen by the caller shows its own finish.
    if (!p.has("wall_material")) p.wall_tint = p.wall_tint * Vec3{2, 1.97f, 1.96f};
    if (!p.has("roof_material")) p.roof_tint = p.roof_tint * Vec3{1.28f, 1.28f, 1.24f};
    if (!p.has("trim_material")) p.trim_tint = p.trim_tint * Vec3{1.65f, 2.7f, 3.9f};
    // A low eave brings the floor down with it so the door still fits.
    p.foundation_height = clampf(p.foundation_height, .45f, std::max(.45f, p.eave_height - 2.2f));
    // The packaged unit is placed below instead of the shared residential condensers.
    float cooling = std::exchange(p.roof_hvac, 0.f);
    p.native_door = .5f - (.085f * p.width + .48f) / p.width;
    StructureKit kit(asset, p, seed, env);
    // Tints leave the infrared alone, so the stock coatings state their own 850 nm reflectance.
    for (auto [name, id, nir] : {std::tuple{"wall_material", kit.mat.wall, .6f}, {"roof_material", kit.mat.roof, .57f}, {"trim_material", kit.mat.trim, .16f}})
        if (!p.has(name)) kit.materials.tune(id, [nir](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(m.reflectance.to_linear_srgb(), nir); });
    return Trailer{.kit = kit, .cooling = cooling}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("construction_site_trailer", "building.temporary",
                    "Mobile jobsite office on block piers with ribbed siding, barred windows, timber access and rooftop cooling", generate)
