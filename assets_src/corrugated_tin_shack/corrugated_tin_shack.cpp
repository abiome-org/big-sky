#include "sierra/structure_gen.hpp"

#include <algorithm>
#include <numeric>
#include <stdexcept>

// An informal dwelling grows by a few choices, all drawn from facade_seed: what each storey is built of, where the door
// falls and what fits beside it, how the walls break around those openings, which way the roof sheds, and what was mended.
namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using Profile = std::function<float(float)>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
// Tints and highlights stay below total reflection.
Vec4 matte(Vec4 c) { return {std::min(c.x, .92f), std::min(c.y, .92f), std::min(c.z, .92f), std::min(c.w, .92f)}; }
Profile level(float z) {
    return [z](float) { return z; };
}

struct Sheet {
    const SheetFinish* finish = nullptr;
    float rust = 0;
    bool across = false; // corrugations run horizontally
    float lift = 0, curl = .025f;
    std::vector<float> nailing{.05f, .5f, .95f};
};

struct Storey {
    float floor, top;
    bool masonry;
};

struct Shack {
    StructureKit& kit;
    const int turn; // quarter turns from a roof that drains to the street
    const std::optional<Vec3> limewash; // colour of the render, when the caller chose one
    const StructureParams& p = kit.params;
    const Seed seed = kit.seed, key = kit.facade.key;
    const float w = p.width / 2, d = p.depth / 2, base = p.foundation_height;
    const RoofSpec roof = [this] {
        auto s = RoofSpec::from(p);
        if (turn % 2) std::swap(s.width, s.depth);
        s.overhang = .26f;
        s.rake = .2f;
        s.fascia = 0;
        s.soffit = false;
        s.gutter = Gutter::None;
        return s;
    }();
    const Mat4 turned = Mat4::rotation_z(turn * kHalfPi);
    const bool slab = roof.type == RoofType::Flat || roof.type == RoofType::Parapet;
    const Covering skin = covering_of(p.wall_material);
    const SheetMix salvage{p.panel_mix};
    const std::vector<Storey> storeys = plan_storeys();
    // The whole house was sheeted in one delivery, or piece by piece.
    const SheetFinish& delivery = [this]() -> const SheetFinish& {
        Rng r(key.child("delivery"));
        return salvage.pick(r);
    }();
    const float matched = p.style == "uniform" ? 1 : std::max(0.f, kit.facade.wealth - .5f) * 1.4f;

    const PartId service = kit.asset.register_part("Informal power drop", "utility.wire");
    const MaterialId wall_tin = skin == Covering::Corrugated ? kit.mat.wall : kit.materials.named("corrugated_metal");
    const MaterialId roof_tin = roof.covering == Covering::Corrugated ? kit.mat.roof : wall_tin;
    float door_x = 0; // in the asset frame

    std::vector<Storey> plan_storeys() const {
        int n = std::max(1, int(std::lround(p.stories)));
        float height = (p.eave_height - base) / n;
        bool light_top = skin != Covering::Corrugated && !slab && Rng(key.child("upper")).chance(.75f - .5f * kit.facade.wealth);
        std::vector<Storey> out;
        for (int i = 0; i < n; ++i) {
            // Sheet alone does not carry a floor.
            bool masonry = skin != Covering::Corrugated ? !(light_top && i && i == n - 1) : i < n - 1;
            out.push_back({base + height * i, base + height * (i + 1), masonry});
        }
        return out;
    }

    size_t nail = 0;
    void nails() {
        Prototype n;
        n.name = "Clout nail through crown cap";
        Frame f{n.meshes.emplace_back(), kit.parts.wall};
        f.rod({0, 0, -.004f}, {0, 0, .0035f}, .0125f, kit.mat.rust, 10, 0, .8f);
        f.rod({0, 0, .002f}, {0, 0, .0065f}, .0055f, kit.mat.metal, 6);
        nail = kit.repeat(std::move(n));
    }

    // A named finish replaces the salvage palette, and the tint shifts either one.
    Vec4 paint(const SheetFinish& s, bool on_roof) const {
        auto& name = on_roof ? p.roof_material : p.wall_material;
        if (covering_of(name) == Covering::Corrugated && name != "corrugated_metal") {
            auto& r = kit.materials.get(on_roof ? roof_tin : wall_tin).reflectance;
            return {r.to_linear_srgb(), r.nir_850nm()};
        }
        return {apply_tint(s.rgb, on_roof ? p.roof_tint : skin == Covering::Corrugated ? p.wall_tint : Vec3(1)), s.nir};
    }

    const SheetFinish& next_sheet(Rng& r) const {
        bool same = r.chance(matched);
        auto& other = salvage.pick(r);
        return same ? delivery : other;
    }
    float rust_of(const SheetFinish& s, Rng& r) const {
        return s.rust + r.range(-.1f, .16f) + .45f * (kit.wear - .55f);
    }

    // Corrugated sheet in a surface frame, trimmed to the profile `hi` along its upper edge.
    void sheet(Frame f, Seed key, float x0, float x1, float lo, const Profile& hi, const Sheet& o) {
        constexpr float pitch = .076f, depth = .0088f;
        float top = std::max(hi(x0), hi(x1)), run = o.across ? top - lo : x1 - x0, len = o.across ? x1 - x0 : top - lo;
        if (run < .06f || len < .06f) return;
        Rng r(key);
        Vec3 n = r.unit_sphere() * 41;
        float curl0 = r.range(-.4f, 1) * o.curl, curl1 = r.range(-.4f, 1) * o.curl;
        bool on_roof = f.part == kit.parts.roof;
        Vec4 coat = paint(*o.finish, on_roof);
        float bias = o.rust;
        std::vector<Vec4> color;
        std::vector<float> rust;
        auto point = [&](float u, float v, SurfaceAttrs* t) {
            float x = lerpf(x0, x1, u), y = lerpf(lo, std::max(lo, hi(x)), v);
            float c = o.across ? y - lo : x - x0, l = o.across ? x - x0 : y - lo;
            float wave = std::cos(kTwoPi * c / pitch), end = std::min(l, len - l), side = std::min(c, run - c);
            Vec3 q = n + Vec3{c, 0, l};
            float bend = curl0 * std::exp(-l / .16f) * (.5f + gradient_noise(q * 2.7f)) +
                         curl1 * std::exp(-(len - l) / .16f) * (.5f - gradient_noise(q * 3.1f));
            if (t) {
                // Red oxide concentrates at laps, cut ends, valleys and below each fixing.
                float halo = 0, crest = std::abs(std::remainder(c, 3 * pitch));
                for (float row : o.nailing) {
                    float below = (row - l / len) * len;
                    float drip = o.across ? std::exp(-std::abs(below) / .03f)
                                 : below < -.02f ? 0 : std::exp(-std::max(0.f, below) / .22f);
                    halo = std::max(halo, drip * std::exp(-crest * crest / 3.6e-4f));
                }
                float cloud = fbm(q * Vec3{2.6f, 2.6f, .8f}, 4), streak = fbm(q * Vec3{15, 15, 1.1f}, 3);
                float k = smoothstep(.12f, .62f, bias + .95f * cloud + .55f * streak - .1f * wave + .5f * std::exp(-end / .11f) +
                                                     .34f * std::exp(-side / .05f) + .75f * halo);
                Vec4 body = coat * std::max(.2f, 1 + .3f * streak + .24f * cloud);
                body = mix(body, {.2f, .155f, .105f, .22f}, .3f * kit.wear * smoothstep(-.2f, .5f, cloud + streak));
                Vec4 oxide = mix({.056f, .031f, .022f, .1f}, {.155f, .079f, .042f, .2f},
                                 smoothstep(-.3f, .5f, fbm(q * 7.f, 3) + .3f * streak));
                color.push_back(matte(mix(body, oxide, k)));
                rust.push_back(k);
                t->color_jitter = .25f * gradient_noise(q * 5);
                t->wear = .5f * k;
            }
            return Vec3{x, y, depth * (wave + 1) + .015f * fbm(q * 1.5f, 3) + .006f * gradient_noise(q * 9) + bend + o.lift};
        };
        int fine = std::max(6, int(run / pitch * 6)), coarse = std::max(4, int(len / .11f));
        MaterialId metal = on_roof ? roof_tin : wall_tin;
        auto g = make_grid(o.across ? coarse : fine, o.across ? fine : coarse, metal, f.part,
                           [&](float u, float v, SurfaceAttrs& t) { return point(u, v, &t); });
        g.vertex_albedo = std::move(color);
        for (size_t i = 0; i < g.indices.size(); i += 3)
            g.face_materials.push_back(rust[g.indices[i]] + rust[g.indices[i + 1]] + rust[g.indices[i + 2]] > 1.2f ? kit.mat.rust
                                                                                                                  : metal);
        kit.add_painted(f, std::move(g));
        for (float row : o.nailing)
            for (float c = 3 * pitch; c < run - .02f; c += 3 * pitch) {
                if (r.chance(.12f)) continue;
                float turn = r.range(-.12f, .12f), tilt = r.range(-.12f, .12f);
                kit.asset.instances[nail].add(f.xf * Mat4::translation(o.across ? point(row, c / run, nullptr) : point(c / run, row, nullptr)) *
                                              Mat4::rotation_x(tilt) * Mat4::rotation_y(turn));
            }
    }

    // Upright boards with uneven ends in a surface frame.
    void planks(Frame f, Seed key, float x0, float x1, float y0, float y1, float wide, MaterialId main, float jag = .05f) {
        Rng r(key);
        for (float x = x0; x < x1 - .03f;) {
            float next = std::min(x1, x + wide * r.range(.72f, 1.25f)), gap = r.range(.004f, .013f);
            float lo = y0 + r.range(-jag, jag), hi = y1 + r.range(-jag, jag);
            float out = r.range(0, .011f), tint = r.range(-.95f, .75f), lean = r.range(-.012f, .012f);
            auto b = f.offset((x + next) / 2, (lo + hi) / 2, out).local(Mat4::rotation_z(lean));
            b.box({}, {next - x - gap, hi - lo, .02f}, r.chance(.16f) ? kit.mat.timber : main, .003f, tint);
            for (float y : {(lo - hi) / 2 + .1f, (hi - lo) / 2 - .1f})
                kit.asset.instances[nail].add(b.xf * Mat4::translation({0, y, .01f}) * Mat4::scale(.5f));
            x = next;
        }
    }

    void tarpaulin(Frame f, Seed id, float x0, float x1, float y0, const Profile& hi, const SheetFinish& finish) {
        Rng r(id);
        Vec3 n = r.unit_sphere() * 31;
        MaterialId cloth = kit.materials.sheet(finish);
        f.as(kit.parts.tarpaulin).add(make_grid(std::max(6, int((x1 - x0) / .07f)), 22, cloth, kit.parts.tarpaulin, [&](float u, float v, SurfaceAttrs& a) {
            float x = lerpf(x0, x1, u), y = lerpf(y0, std::max(y0, hi(x)), v);
            Vec3 q = n + Vec3{x * 2.2f, y * .9f, 0};
            float held = 4 * u * (1 - u);
            a.color_jitter = .35f * gradient_noise(q * 2);
            return Vec3{x, y, .026f + held * (.02f + .022f * fbm(q * 1.7f, 3)) + .006f * std::sin(26 * x + 5 * y)};
        }));
        for (float x : {x0 + .02f, x1 - .02f}) f.as(kit.parts.frame).box({x, (y0 + hi(x)) / 2, .034f}, {.035f, hi(x) - y0, .018f}, kit.mat.timber, .003f);
    }

    // One piece of whatever was next on the pile.
    void piece(Frame f, Seed id, float x0, float x1, float y0, const Profile& hi, int layer) {
        float top = std::max(hi(x0), hi(x1));
        if (x1 - x0 < .05f || top - y0 < .05f) return;
        Rng r(id);
        auto& finish = next_sheet(r);
        bool wide = x1 - x0 > 1.3f * (top - y0);
        Sheet s{&finish, rust_of(finish, r), wide || r.chance(.1f), .004f + .013f * (layer % 2), .012f + .03f * (1 - kit.facade.condition)};
        if (top - y0 < .5f) s.nailing = {.08f, .92f};
        switch (finish.stock) {
        case SheetFinish::Corrugated: sheet(f, id.child("cut"), x0 - .025f, x1 + .025f, y0, hi, s); break;
        case SheetFinish::Boards: {
            // Boards stop under the lowest point of a sloping edge, and an offcut closes the rest.
            float flat = std::min(hi(x0), hi(x1));
            planks(f.as(kit.parts.frame).offset(0, 0, .014f), id.child("boards"), x0 - .01f, x1 + .01f, y0 + .02f, flat - .03f, r.range(.1f, .16f), kit.materials.sheet(finish), .02f);
            if (top - flat > .08f) sheet(f, id.child("closer"), x0 - .02f, x1 + .02f, flat - .1f, hi, {&delivery, s.rust, true, .03f, .01f, {.1f}});
            break;
        }
        case SheetFinish::Plywood: {
            MaterialId ply = kit.materials.sheet(finish);
            float tone = r.range(-.6f, .4f), out = .012f + .012f * (layer % 2);
            WallArea area = WallArea::rectangle({{x0 - .015f, y0}, {x1 + .015f, top}});
            Polygon2D shape{{x0 - .015f, y0}, {x1 + .015f, y0}, {x1 + .015f, hi(x1)}, {x0 - .015f, hi(x0)}};
            // Delaminating edges and rain marks need more than one tint per board.
            for (int j = 0; j < 6; ++j) {
                float a = lerpf(y0, top, j / 6.f), b = lerpf(y0, top, (j + 1) / 6.f), damp = j == 0 ? -.5f : 0;
                f.panel(area, clip_polygon(clip_polygon(shape, {0, 1}, b), {0, -1}, -a), [&](Vec2) { return out; }, ply,
                        clampf(tone + damp + .4f * gradient_noise(kit.phase + Vec3{x0 * 3, a * 2, 0}), -1, 1), kAllEdges);
            }
            for (float x : {x0 + .03f, x1 - .03f})
                for (float t : {.05f, .35f, .65f, .93f})
                    kit.asset.instances[nail].add(f.xf * Mat4::translation({x, lerpf(y0, hi(x), t), out}) * Mat4::scale(.7f));
            break;
        }
        case SheetFinish::Tarpaulin: tarpaulin(f, id, x0, x1, y0, hi, finish); break;
        }
    }

    Frame facade(Frame f, WallSide side) const {
        constexpr Vec3 out[]{Y, X, -Y, -X};
        Vec3 o = out[int(side)];
        return f.facing({o.x * w, o.y * d, 0}, o);
    }
    // Wall outline under the roof. The sides run clockwise, so a turned roof shows its next elevation.
    WallArea outline(WallSide side, const Storey& s) const {
        float half = side == WallSide::Front || side == WallSide::Rear ? w : d;
        if (slab || &s != &storeys.back()) return WallArea::rectangle({{-half, s.floor}, {half, s.top}});
        return roof_wall_area(roof, WallSide((int(side) + turn) % 4), s.floor);
    }
    static Profile top_of(const WallArea& area) {
        auto r = area.bounds();
        return [area, r](float x) {
            float top = r.lo.y;
            x = clampf(x, r.lo.x + .02f, r.hi.x - .02f);
            for (auto& q : area.cut(rect_polygon({{x - .005f, r.lo.y}, {x + .005f, r.hi.y}})))
                for (Vec2 v : q) top = std::max(top, v.y);
            return top;
        };
    }

    // Courses of block with their outer face just behind the sheets.
    void blocks(Frame f, Seed id, float x0, float x1, float lo, float hi) {
        f.box({(x0 + x1) / 2, (lo + hi) / 2 - .002f, -.075f}, {x1 - x0 - .002f, hi - lo - .004f, .13f}, kit.mat.concrete);
        add_masonry(f.offset(0, 0, -.01f), WallArea::rectangle({{x0, lo}, {x1, hi}}), id, kit.mat.concrete, kit.mat.mortar, {.4f, .2f}, .012f);
    }

    std::vector<Opening> holes(WallSide side, size_t level_, Frame f, const WallArea& area) {
        auto& s = storeys[level_];
        Rng r(key.child("openings", 8 * level_ + int(side)));
        float half = area.bounds().hi.x, tall = s.top - s.floor;
        std::vector<Opening> out;
        WindowSpec pane{.width = r.range(.55f, .95f), .height = std::min(r.range(.55f, .95f), tall - 1.35f), .sash = r.chance(.5f) ? Sash::Casement : Sash::Fixed,
                        .columns = 1, .rows = r.range_int(1, 2), .recess = .04f, .casing = .05f, .header = Header::None, .cover = r.chance(.5f) ? WindowCover::Curtain : WindowCover::None};
        pane.glazed = r.chance(.35f + .6f * kit.facade.wealth);
        if (s.masonry) pane.casing = 0;
        float sill = s.floor + r.range(.92f, 1.06f);
        bool front = side == WallSide::Front, door = front && (level_ == 0 || balcony());
        float x = 0;
        if (door) {
            DoorSpec leaf{.width = r.range(.8f, .92f), .height = std::min(r.range(1.8f, 1.98f), tall - .16f), .leaf = DoorLeaf::Plank, .recess = .015f,
                          .casing = s.masonry ? 0 : .055f, .header = Header::None, .ajar = r.chance(.3f) ? r.range(.05f, .5f) : 0.f, .hinge_left = r.chance(.5f),
                          .stoop_drop = level_ ? 0 : base};
            float slack = half - leaf.width / 2 - .16f, anywhere = r.range(-1, 1);
            x = p.door_position || !level_ ? kit.entrance(anywhere * slack, -slack, slack) : anywhere * slack;
            if (!level_) door_x = f.xf.transform_point({x, 0, 0}).x;
            out.push_back(door_opening(x, s.floor, leaf));
        }
        bool lit = front || r.chance(side == WallSide::Rear ? .35f : .45f);
        if (lit && pane.height > .3f) {
            float at = door ? (x > 0 ? (x - .5f - half) / 2 : (x + .5f + half) / 2) : r.range(-.5f, .5f) * half;
            out.push_back(window_opening(at, sill, pane));
        }
        out = arrange_openings(kit, f, area, std::move(out));
        auto top = top_of(area);
        std::erase_if(out, [&](auto& o) {
            return std::min(top(o.rect.lo.x), top(o.rect.hi.x)) < o.rect.hi.y + .05f || o.rect.lo.x < -half + .08f || o.rect.hi.x > half - .08f;
        });
        return out;
    }

    void build_openings(Frame f, std::span<const Opening> list, Seed id) {
        for (size_t i = 0; i < list.size(); ++i) {
            auto& o = list[i];
            auto g = f.offset(o.rect.center().x, o.rect.lo.y, 0);
            if (o.kind == Opening::Kind::Window) add_recessed_window(kit, g, id.child("window", i), o.window);
            if (o.kind == Opening::Kind::Door) add_door_assembly(kit, g, id.child("door", i), o.door);
            if (o.kind == Opening::Kind::Shop) add_shopfront(kit, g, id.child("shop", i), o.shop);
        }
    }

    // Sheets, boards and offcuts fitted around the openings, over a course of whatever keeps the damp out.
    void salvage_wall(Frame cover, Frame masonry, Frame sticks, Seed id, const WallArea& area, float floor, std::span<const Opening> list) {
        Rng r(id);
        auto top = top_of(area);
        float half = area.bounds().hi.x, hd = floor;
        enum { Bare, Block, Across, Planks } dado = Bare;
        float pick = r.uniform();
        if (pick > .28f) dado = pick < .66f ? Block : pick < .84f ? Across : Planks;
        if (dado != Bare) hd = floor + (dado == Block ? .2f * r.range_int(1, 5) : r.range(.45f, .95f));
        std::vector<Vec2> spans{{-half, half}};
        for (auto& o : list) {
            if (o.rect.lo.y > hd - .01f) continue;
            std::vector<Vec2> next;
            for (Vec2 s : spans) {
                if (o.rect.lo.x > s.x) next.push_back({s.x, std::min(s.y, o.rect.lo.x)});
                if (o.rect.hi.x < s.y) next.push_back({std::max(s.x, o.rect.hi.x), s.y});
            }
            spans = std::move(next);
        }
        for (size_t i = 0; i < spans.size() && dado != Bare; ++i) {
            Vec2 s = spans[i];
            Seed q = id.child("dado", i);
            if (s.y - s.x < .06f) continue;
            if (dado == Block) blocks(masonry, q, s.x, s.y, floor, hd);
            else if (dado == Planks) planks(sticks.offset(0, 0, .03f), q, s.x, s.y, floor + .03f, hd, .13f, kit.mat.board, .025f);
            else {
                const SheetFinish* f = &next_sheet(r);
                if (f->stock != SheetFinish::Corrugated) f = &sheet_finishes()[1];
                sheet(cover, q, s.x - .02f, s.y + .02f, floor + .015f, level(hd), {f, rust_of(*f, r) + .12f, true, .024f, .025f, {.04f, .5f, .96f}});
            }
        }
        // Openings cut the elevation into bays, and each bay takes as many sheets as it needs.
        std::vector<float> cuts{-half, half};
        for (auto& o : list) cuts.insert(cuts.end(), {o.rect.lo.x, o.rect.hi.x});
        std::sort(cuts.begin(), cuts.end());
        float low = std::max(floor + .015f, dado == Bare ? 0 : hd - .05f), stock = r.range(.6f, .92f);
        int count = 0;
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            float x0 = cuts[i], x1 = cuts[i + 1], mid = (x0 + x1) / 2;
            if (x1 - x0 < .03f) continue;
            const Opening* hole = nullptr;
            for (auto& o : list)
                if (mid > o.rect.lo.x && mid < o.rect.hi.x) hole = &o;
            if (hole) {
                if (hole->rect.lo.y > low + .06f) piece(cover, id.child("sill", i), x0, x1, low, level(hole->rect.lo.y + .015f), count);
                piece(cover, id.child("head", i), x0, x1, hole->rect.hi.y - .015f, top, count);
                continue;
            }
            int n = std::max(1, int(std::lround((x1 - x0) / stock)));
            std::vector<float> at{x0};
            for (int k = 1; k < n; ++k) at.push_back(lerpf(x0, x1, (k + r.range(-.16f, .16f)) / n));
            at.push_back(x1);
            for (int k = 0; k < n; ++k, ++count) {
                float high = std::min(top(at[k]), top(at[k + 1])), split = lerpf(low, high, r.range(.35f, .68f));
                bool two = r.chance(.42f - .3f * matched) && high - low > 1.1f;
                Seed q = id.child("sheet", count);
                if (two) piece(cover.offset(0, 0, .02f), q.child("upper"), at[k], at[k + 1], split - .08f, top, count);
                piece(cover, q, at[k], at[k + 1], low, two ? level(split) : top, count);
            }
        }
        // Later repairs cross the joints.
        int mends = int(std::lround((1.1f - kit.facade.condition) * r.range(0, 1.6f) * half));
        for (int i = 0; i < std::min(mends, 4); ++i) {
            float pw = r.range(.35f, .95f), ph = r.range(.3f, .75f), x = r.range(-half + .05f, half - pw - .05f), y = r.range(floor + .1f, floor + 1.35f);
            Rect2D spot{{x, y}, {x + pw, y + ph}};
            bool covers = std::any_of(list.begin(), list.end(), [&](auto& o) {
                return spot.lo.x < o.rect.hi.x + .08f && spot.hi.x > o.rect.lo.x - .08f && spot.lo.y < o.rect.hi.y + .08f && spot.hi.y > o.rect.lo.y - .08f;
            });
            if (covers || x < -half || std::min(top(x), top(x + pw)) < y + ph) continue;
            const SheetFinish* f = &salvage.pick(r);
            if (f->stock != SheetFinish::Corrugated) f = &delivery;
            if (f->stock != SheetFinish::Corrugated) f = &sheet_finishes()[1];
            sheet(cover, id.child("mend", i), x, x + pw, y, level(y + ph), {f, rust_of(*f, r) + .15f, r.chance(.6f), .044f, .02f, {.07f, .93f}});
        }
    }

    // Render that stops where the money did. Its rim dips behind the units it covers, which leaves a ragged edge.
    struct Render {
        MaterialId mat = 0;
        Vec4 coat, dado;
        float reach = 0; // share of the wall covered, from the ground up
        float dado_top = 0;
    };
    Render render() {
        constexpr Vec4 paints[]{{.31f, .3f, .27f, .36f}, {.3f, .285f, .25f, .34f}, {.16f, .38f, .4f, .46f}, {.48f, .33f, .14f, .5f}, {.48f, .27f, .22f, .5f},
                                {.52f, .5f, .45f, .56f}, {.5f, .44f, .29f, .54f}, {.27f, .39f, .27f, .45f}, {.24f, .32f, .44f, .44f}, {.44f, .19f, .11f, .46f}};
        Rng r(key.child("render"));
        Render c;
        c.mat = kit.materials.finish(B::LimeMortar, "shack/render", {.31f, .3f, .27f}, .36f, .92f);
        bool painted = r.chance(.3f + .6f * kit.facade.wealth);
        c.coat = paints[painted ? r.range_int(2, 9) : r.range_int(0, 1)] * r.range(.85f, 1.08f);
        if (limewash) c.coat = Vec4{apply_tint({.52f, .5f, .45f}, *limewash), .56f} * r.range(.92f, 1.06f);
        float pick = r.uniform() + .55f * (kit.facade.wealth - .45f);
        c.reach = pick < .3f ? 0 : pick < .62f ? r.range(.3f, .75f) : 1.25f;
        if (painted && r.chance(.55f)) {
            c.dado_top = r.range(.7f, 1.15f);
            c.dado = r.chance(.5f) ? c.coat * r.range(.3f, .5f) : paints[r.range_int(2, 9)] * .45f;
        }
        return c;
    }
    void plaster(Frame f, const Render& c, const WallArea& area, float floor, std::span<const Opening> list) {
        if (c.reach <= 0) return;
        auto top = top_of(area);
        auto r = area.bounds();
        // Grid lines follow the edges of the openings.
        auto lines = [&](float a, float b, bool across) {
            std::vector<float> at{a, b};
            for (auto& o : list) at.insert(at.end(), {across ? o.rect.lo.x : o.rect.lo.y, across ? o.rect.hi.x : o.rect.hi.y});
            std::sort(at.begin(), at.end());
            std::vector<float> out{a};
            for (size_t i = 0; i + 1 < at.size(); ++i) {
                float len = at[i + 1] - at[i];
                if (len < 1e-3f) continue;
                int n = std::max(1, int(std::ceil(len / .075f)));
                for (int k = 1; k <= n; ++k) out.push_back(lerpf(at[i], at[i + 1], float(k) / n));
            }
            return out;
        };
        auto xs = lines(r.lo.x, r.hi.x, true), ys = lines(r.lo.y, r.hi.y, false);
        int nx = int(xs.size()) - 1, ny = int(ys.size()) - 1;
        std::vector<Vec4> color;
        std::vector<float> cover;
        Vec3 n = kit.phase + f.xf.transform_point({}) * 3;
        auto g = make_grid(nx, ny, c.mat, f.part, [&](float u, float v, SurfaceAttrs& a) {
            float x = xs[size_t(std::lround(u * nx))], y = std::min(ys[size_t(std::lround(v * ny))], top(xs[size_t(std::lround(u * nx))]));
            Vec3 q = n + Vec3{x, y, 0};
            float up = (y - floor) / std::max(.5f, r.hi.y - floor), lost = fbm(q * 1.5f, 4), damp = std::exp(-(y - floor) / .28f);
            float k = c.reach - up + .55f * lost - (.6f - kit.facade.condition) * (.5f * damp + .6f * std::max(0.f, fbm(q * 2.4f + X * 9, 3)));
            cover.push_back(k);
            bool low = y - floor < c.dado_top;
            Vec4 body = low ? c.dado : c.coat;
            float streak = fbm(q * Vec3{9, 1.1f, 1}, 3), grime = saturate(.45f * damp + kit.wear * (.35f + .5f * streak) * smoothstep(.2f, 1, up) + .25f * kit.wear * (1 + lost));
            body = mix(body, {.12f, .1f, .075f, .19f}, .62f * grime);
            color.push_back(matte(body * (1 + .1f * gradient_noise(q * 6))));
            a.color_jitter = .2f * gradient_noise(q * 3);
            return Vec3{x, y, lerpf(-.012f, .0165f, smoothstep(0, .06f, k)) + .0018f * gradient_noise(q * 5)};
        });
        g.vertex_albedo = std::move(color);
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < g.indices.size(); i += 3) {
            uint32_t a = g.indices[i], b = g.indices[i + 1], e = g.indices[i + 2];
            Vec3 pa = g.positions[a], pb = g.positions[b], pe = g.positions[e], c3 = (pa + pb + pe) / 3;
            bool open = std::any_of(list.begin(), list.end(), [&](auto& o) { return o.rect.contains({c3.x, c3.y}); });
            if (open || std::max({cover[a], cover[b], cover[e]}) <= 0 || length_sq(cross(pb - pa, pe - pa)) < 1e-12f) continue;
            kept.insert(kept.end(), {a, b, e});
        }
        if (kept.empty()) return;
        g.indices = std::move(kept);
        kit.add_painted(f, std::move(g));
    }

    bool balcony() const {
        return storeys.size() > 1 && !(p.stair_kind && *p.stair_kind != StairKind::None) &&
               !(p.awning_kind && *p.awning_kind == AwningKind::CorrugatedVeranda) && Rng(key.child("balcony")).chance(.55f);
    }

    void walls() {
        add_foundation_skirt(kit, {{-w, -d}, {w, d}}, base, .9f, -.012f);
        auto cover = kit.group("Wall sheets", kit.parts.wall), masonry = kit.group("Block walls", kit.parts.wall);
        auto sticks = kit.group("Posts and planks", kit.parts.frame), cast = kit.group("Ring beams", kit.parts.foundation);
        auto fittings = kit.group("Openings", kit.parts.trim);
        const Render coat = render();
        WallSpec block{kit.mat.wall, skin, .1f, 0};
        if (skin == Covering::Corrugated) block = {kit.materials.named("concrete_block"), Covering::Block, .1f, 0};
        for (size_t i = 0; i < storeys.size(); ++i) {
            auto& s = storeys[i];
            Seed id = key.child("storey", i);
            for (auto side : kWallSides) {
                auto area = outline(side, s);
                if (area.pieces.empty()) continue;
                auto f = facade(s.masonry ? masonry : cover, side);
                Seed q = id.child("wall", int(side));
                auto list = holes(side, i, f, area);
                if (s.masonry) {
                    std::vector<Opening> voids = list;
                    for (auto& o : voids) o.kind = Opening::Kind::Void;
                    auto cut = area;
                    for (auto& o : voids) cut.holes.push_back(o.rect);
                    if (kit.shared(f)) cut = area;
                    add_cladding(kit, f, cut, q, block.covering, block.material);
                    f.as(kit.parts.interior).panel(cut, rect_polygon(area.bounds()), [](Vec2) { return -.12f; }, kit.mat.plaster);
                    if (!kit.shared(f) && block.covering != Covering::Smooth) plaster(f, coat, area, s.floor, list);
                    build_openings(facade(fittings, side).offset(0, 0, .008f), list, q);
                } else {
                    salvage_wall(f, facade(masonry, side), facade(sticks, side), q, area, s.floor, list);
                    build_openings(facade(fittings, side).offset(0, 0, .028f), list, q);
                }
            }
            if (s.masonry) {
                // Cast frame around the infill.
                float z = s.top - .1f, tone = -.2f;
                if (Rng(key.child("frame")).chance(.7f)) {
                    for (float y : {-d, d}) cast.box({0, y, z}, {2 * w + .04f, .06f, .2f}, kit.mat.concrete, .004f, tone);
                    for (float x : {-w, w}) cast.box({x, 0, z}, {.06f, 2 * d + .04f, .2f}, kit.mat.concrete, .004f, tone);
                    for (float x : {-1.f, 1.f})
                        for (float y : {-1.f, 1.f})
                            cast.box({x * (w - .085f), y * (d - .085f), (s.floor + s.top) / 2 - .1f}, {.22f, .22f, s.top - s.floor + .2f}, kit.mat.concrete, .004f, tone + .1f * x);
                }
            } else {
                auto surface = roof_surface(roof);
                for (float x : {-1.f, 1.f})
                    for (float y : {-1.f, 1.f}) {
                        // Poles at the corners bind the loose edges.
                        Vec3 q = turned.transform_vector({x * w, y * d, 0});
                        if (turn % 2) q = -q;
                        float high = slab ? s.top : surface.z(q.x, q.y) - .03f, foot = i ? s.floor - .1f : -.5f;
                        sticks.weathered_timber(id.child("corner", int(x + 2 * y + 3)), {x * (w + .02f), y * (d + .04f), foot}, {x * (w + .03f), y * (d + .035f), high},
                                                {.031f, .031f}, kit.mat.timber, true, .015f);
                    }
            }
            if (i + 1 < storeys.size()) cast.box({0, 0, s.top - .04f}, {2 * w + .09f, 2 * d + .09f, .12f}, kit.mat.concrete, .006f, -.1f);
        }
        if (balcony()) gallery();
    }

    void gallery() {
        auto g = kit.group("Balcony", kit.parts.stairs);
        Rng r(key.child("gallery"));
        float z = storeys[1].floor, deep = r.range(.7f, 1.05f), y = d + deep / 2, rail = d + deep - .04f;
        g.box({0, y, z - .06f}, {2 * w, deep + .06f, .11f}, kit.mat.concrete, .008f, -.1f);
        MaterialId bar = kit.facade.shutter ? kit.facade.shutter : kit.mat.metal;
        int pattern = r.range_int(0, 2);
        for (float h : {.12f, .92f}) {
            g.rod({-w + .04f, rail, z + h}, {w - .04f, rail, z + h}, .017f, bar, 8);
            for (float s : {-1.f, 1.f}) g.rod({s * (w - .04f), d, z + h}, {s * (w - .04f), rail, z + h}, .017f, bar, 8);
        }
        if (pattern == 2) {
            // Sheet nailed over the bars for shade and privacy.
            auto& f = next_sheet(r);
            sheet(g.facing({0, rail + .02f, z}, Y), key.child("balustrade"), -w + .03f, w - .03f, .06f, level(.9f), {&f, rust_of(f, r), false, 0, .01f, {.1f, .9f}});
            return;
        }
        float step = pattern ? .32f : .115f;
        int n = std::max(2, int(2 * w / step));
        for (int i = 0; i <= n; ++i) {
            float x = lerpf(-w + .04f, w - .04f, float(i) / n), next = lerpf(-w + .04f, w - .04f, float(std::min(n, i + 1)) / n);
            g.rod({x, rail, z - .02f}, {x, rail, z + .92f}, i % 8 ? .007f : .017f, bar, 6);
            if (pattern && i < n) {
                g.rod({x, rail, z + .12f}, {next, rail, z + .92f}, .007f, bar, 6);
                g.rod({x, rail, z + .92f}, {next, rail, z + .12f}, .007f, bar, 6);
            }
        }
    }

    // Two lapped courses of mismatched sheets on purlins, in the frame of one slope.
    void slope(Frame deck, Frame sticks, Seed id, float half, float run, float ridge_over) {
        float over = roof.overhang, span = 2 * (half + roof.rake), len = run + over + ridge_over;
        int n = std::max(3, int(std::round(span / .76f)));
        float pitch = span / n;
        for (int course = 0; course < 2; ++course)
            for (int i = 0; i < n; ++i) {
                if (kit.env.wind_damage > .6f && course && i == n - 1) continue;
                Seed at = id.child("sheet", course * 64 + i);
                Rng r(at);
                const SheetFinish* finish = &next_sheet(r);
                // Only metal sheds rain for long.
                if (finish->stock != SheetFinish::Corrugated) finish = &sheet_finishes()[r.chance(.6f) ? 0 : 1];
                float jog = r.range(-.09f, .09f), yaw = r.range(-.014f, .014f);
                Sheet s{finish, rust_of(*finish, r) + .08f};
                s.lift = .058f + .013f * course + .006f * (i % 2);
                s.curl = .035f + .11f * kit.env.wind_damage;
                s.nailing = {.05f, .52f, .95f};
                float y0 = -over + jog + course * len * .47f, y1 = course ? len - over + jog * .8f * float(ridge_over > .1f) : len * .55f - over;
                auto f = deck.offset(-span / 2 + (i + .5f) * pitch, (y0 + y1) / 2, 0).local(Mat4::rotation_z(yaw));
                sheet(f, at.child("cut"), -pitch / 2 - .045f, pitch / 2 + .045f, (y0 - y1) / 2, level((y1 - y0) / 2), s);
            }
        for (int i = 0; i < 5; ++i) {
            float y = lerpf(-.06f, run + (ridge_over > .1f ? .06f : -.05f), i / 4.f), drift = Rng(id.child("drift", i)).range(-.05f, .05f);
            sticks.weathered_timber(id.child("purlin", i), {drift - half - .15f, y, .024f}, {drift + half + .15f, y, .024f}, {.033f, .029f}, kit.mat.timber, true, .018f);
        }
        for (int i = 0; i < 4; ++i) {
            float x = lerpf(-half + .05f, half - .05f, i / 3.f);
            sticks.weathered_timber(id.child("rafter", i), {x, -.17f, -.035f}, {x, run + (ridge_over > .1f ? .15f : 0), -.035f}, {.026f, .039f}, kit.mat.timber);
        }
    }

    void slab_roof() {
        auto g = kit.group("Roof slab", kit.parts.roof);
        float z = storeys.back().top, over = roof.type == RoofType::Flat ? Rng(key.child("slab")).range(.05f, .3f) : .02f;
        MaterialId cast = roof.covering == Covering::Corrugated ? kit.mat.concrete : kit.mat.roof;
        g.box({0, 0, z + .05f}, {2 * (w + over), 2 * (d + over), .14f}, cast, .012f, -.1f);
        float top = z + .12f;
        if (roof.type == RoofType::Parapet) {
            auto wall = kit.group("Parapet", kit.parts.wall);
            float rim = std::max(top + .2f, p.ridge_height);
            MaterialId unit = skin == Covering::Corrugated || skin == Covering::Smooth ? kit.mat.concrete : kit.mat.wall;
            Vec2 module = skin == Covering::Brick ? Vec2{.2032f, .0677f} : Vec2{.4f, .2f};
            for (auto side : kWallSides) {
                float half = side == WallSide::Front || side == WallSide::Rear ? w : d;
                auto f = facade(wall, side);
                f.box({0, (top + rim) / 2, -.07f}, {2 * half, rim - top, .13f}, kit.mat.concrete);
                add_masonry(f, WallArea::rectangle({{-half, top}, {half, rim}}), key.child("parapet", int(side)), unit, kit.mat.mortar, module);
            }
        }
        RoofSurface surface{[top](float, float) { return top; }, [](float, float) { return Z; }, {{-w + .2f, -d + .2f}, {w - .2f, d - .2f}}};
        if (!p.roof_access) scatter_roof_clutter(kit, kit.group("Roof clutter", kit.parts.ballast), surface, seed.child("clutter"));
    }

    void roofing() {
        if (slab) return slab_roof();
        auto cover = kit.group("Roof sheets", kit.parts.roof).local(turned), clutter = kit.group("Roof clutter", kit.parts.ballast).local(turned);
        bool one = roof.type == RoofType::Shed;
        if (roof.covering != Covering::Corrugated || !(one || roof.type == RoofType::Gable)) {
            scatter_roof_clutter(kit, clutter, add_roof_envelope(kit, cover, roof, seed.child("roof")), seed.child("clutter"));
            return;
        }
        auto sticks = kit.group("Purlins and rafters", kit.parts.frame).local(turned);
        float half = roof.width / 2, deep = roof.depth / 2;
        float rise = (roof.ridge_z - roof.eave_z) / (one ? roof.depth : deep), stretch = std::sqrt(1 + rise * rise);
        for (float s : {1.f, -1.f}) {
            if (one && s < 0) break;
            slope(cover.slope({0, s * deep, roof.eave_z}, Y * s, rise), sticks.slope({0, s * deep, roof.eave_z}, Y * s, rise), key.child("slope", int(s + 1)), half,
                  (one ? 2 * deep : deep) * stretch, one ? .24f : .04f);
        }
        if (!one) {
            auto cap = kit.group("Rolled ridge flashing", kit.parts.roof).local(turned);
            for (int i = 0; i < 2; ++i) {
                float z = roof.ridge_z + .055f + .008f * i;
                cap.rod({(i - 1) * (half + .2f), 0, z}, {i * (half + .2f) + .04f, 0, z}, .055f, kit.mat.flashing, 18);
            }
        }
        // Loose things rest on the crests of the upper laps.
        auto crest = roof;
        crest.eave_z += .062f * stretch;
        crest.ridge_z += .062f * stretch;
        scatter_roof_clutter(kit, clutter, roof_surface(crest), seed.child("clutter"));
    }

    void power_drop() {
        Rng r(key.child("service"));
        float sx = r.chance(.5f) ? 1.f : -1.f, sy = r.chance(.75f) ? -1.f : 1.f, rise = r.range(.7f, 1.3f);
        if (!r.chance(.25f + .65f * smoothstep(.05f, .5f, kit.facade.wealth))) return;
        auto pole = kit.group("Service mast", service);
        float top = slab ? storeys.back().top : p.ridge_height;
        Vec3 tip{sx * (w - .1f), sy * (d + .09f), top + rise};
        pole.weathered_timber(key.child("mast"), {sx * (w - .13f), sy * (d + .07f), std::max(1.f, top - 1.5f)}, tip, {.034f, .034f}, kit.mat.timber, true, .03f);
        pole.rod(tip - Z * .14f - X * .07f, tip - Z * .14f + X * .07f, .012f, kit.mat.rust, 8);
        CurveSet wire;
        wire.name = "Twisted service drop";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = kit.mat.dark;
        wire.part = service;
        for (int k = 0; k < 2; ++k) {
            std::vector<Vec3> path;
            Vec3 a = tip - Z * .13f, b{sx * (w - .2f), sy * (d - .02f), top - .05f};
            for (int i = 0; i <= 28; ++i) {
                float t = i / 28.f, wind = i * 1.7f + k * kPi;
                path.push_back(lerp(a, b, t) + Vec3{std::cos(wind), std::sin(wind) - 12 * t * (1 - t), 0} * .006f - Z * (.12f * std::sin(kPi * t)));
            }
            wire.add_strand(path, std::vector<float>(path.size(), .0042f));
        }
        kit.asset.curves.push_back(std::move(wire));
    }

    void ground() {
        float site = p.site_context;
        add_flatten_cutout(kit.asset, {{-w, -d}, {w, d}}, site > .01f ? -.045f : 0, lerpf(.2f, 1.2f, site), lerpf(.8f, 2.2f, site));
        auto& h = kit.asset.terrain_hint;
        h.patch_radius = std::max(24.f, 5 * std::max(w, d));
        h.accent_radius = 0;
        h.slope_deg = 1.4f;
        h.relief_amplitude = .3f;
        h.grass_density = .8f;
        h.scatter_grass = site > .01f;
        h.preferred_camera_dist = 4 * w;
        h.preferred_target_z = 1.15f;
        if (!add_feathered_apron(kit, {{-w, -d}, {w, d}}, {.margin = 1.45f, .cell = .045f, .grass = .35f})) return;
        size_t rocks = kit.asset.instances.size();
        for (int i = 0; i < 5; ++i) {
            Prototype rock;
            rock.name = "Field stone";
            add_field_stone({rock.meshes.emplace_back(), kit.parts.ground}, seed.child("rock", i), 1);
            kit.repeat(std::move(rock));
        }
        auto stone = [&](Rng& r, Vec3 at, float size) {
            float k = r.range(.5f, 1.05f), yaw = r.range(0, kTwoPi);
            InstanceState s;
            s.tint_scale = Vec3{1.05f, .97f, .86f} * k;
            s.nir_scale = k;
            kit.asset.instances[rocks + r.range_int(0, 4)].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        };
        for (int i = 0; i < int(900 * site); ++i) {
            Rng r(seed.child("grit", i));
            float x = r.range(-w - 1.1f, w + 1.1f), y = r.range(-d - .8f, d + 1.4f), size = .006f + .05f * std::pow(r.uniform(), 4.f);
            // Feet keep the doorstep clear.
            float path = std::exp(-1.1f * length(Vec2{(x - door_x) * .8f, std::max(0.f, y - d) * .55f}));
            if ((std::abs(x) < w + .03f && std::abs(y) < d + .03f) || r.chance(1.1f * path)) continue;
            stone(r, {x, y, .008f - size * .2f}, size);
        }
        // Loose toe stones keep runoff from undermining the sheets.
        for (int i = 0; i < int(26 * site); ++i) {
            Rng r(seed.child("toe", i));
            float t = r.uniform(), size = r.range(.05f, .12f), gap = r.range(.07f, .16f), s = r.chance(.6f) ? -1.f : 1.f;
            bool rear = r.chance(.45f);
            stone(r, rear ? Vec3{lerpf(-w, w, t), -d - gap, -size * .1f} : Vec3{s * (w + gap), lerpf(-d, .6f * d, t), -size * .1f}, size);
        }
    }

    bool build() {
        for (auto id : {wall_tin, roof_tin})
            kit.materials.tune(id, [&](PhysicalMaterial& m) {
                if (m.mat_class != MaterialClass::Conductor) return;
                m.metallic = std::min(m.metallic, .42f);
                m.weathering_tint = {.115f, .06f, .034f};
            });
        nails();
        walls();
        roofing();
        power_drop();
        ground();
        Dressing dress{.eave = slab ? storeys.back().top : roof.eave_z};
        dress.front_eave = slab ? storeys.back().top : top_of(outline(WallSide::Front, storeys.back()))(0) - (turn % 2 ? .1f : 0);
        if (balcony()) dress.keep_clear.push_back({{-w, d}, {w, d + .3f}});
        if (slab) {
            float inset = roof.type == RoofType::Parapet ? .2f : .05f;
            dress.terrace = Rect2D{{-w + inset, -d + inset}, {w - inset, d - inset}};
            dress.terrace_z = storeys.back().top + .12f;
            dress.parapet_z = roof.type == RoofType::Parapet ? p.ridge_height : dress.terrace_z;
        }
        dress_facade(kit, dress);
        return kit.finish(22 * (p.width + p.depth) * p.eave_height + 14 * p.width * p.depth, {.ao_samples = 28, .ao_radius = 1.1f});
    }
};

// Whatever the caller left open is drawn here, so that a bare facade_seed already gives a complete house.
int settle(StructureParams& p, const AssetParams& in, Seed key) {
    Rng r(key.child("grammar"));
    auto open = [&](const char* name) { return !p.has(name); };
    float wealth = p.wealth.value_or(.4f), roll[12];
    for (float& x : roll) x = r.uniform();
    if (p.panel_mix.empty()) {
        using Mix = std::vector<std::pair<std::string, float>>;
        const Mix piles[]{{{"zinc", 6}, {"rust", 2}, {"cream", 1}},
                          {{"rust", 5}, {"zinc", 2}, {"oxide", 2}, {"boards", 1}},
                          {{"blue", 3}, {"zinc", 2}, {"green", 1}, {"white", 1}},
                          {{"plywood", 4}, {"boards", 2}, {"zinc", 2}, {"tarp", 1}},
                          {{"green", 3}, {"cream", 2}, {"teal", 2}, {"rust", 1}},
                          {{"zinc", 2}, {"rust", 2}, {"oxide", 1}, {"blue", 1}, {"green", 1}, {"cream", 1}, {"yellow", .5f}, {"plywood", 1}},
                          {{"oxide", 4}, {"rust", 2}, {"white", 1}, {"plywood", 1}},
                          {{"tarp", 1}, {"tarp_white", 1}, {"boards", 3}, {"rust", 3}, {"plywood", 2}}};
        // Tarpaulin and offcuts go to those who can pay for nothing better.
        int choices = wealth > .55f ? 6 : 8;
        p.panel_mix = piles[std::min(choices - 1, int(roll[0] * choices))];
    }
    if (!p.window_count) p.window_count = roll[1] < .2f ? 0 : roll[1] < .8f ? 1 : 2;
    if (!p.door_kind) {
        float x = roll[2] + .35f * (wealth - .4f);
        p.door_kind = x < .14f ? DoorKind::Curtain : x < .38f ? DoorKind::Sheet : x < .74f ? DoorKind::Plank : DoorKind::Steel;
    }
    if (!p.shutter_kind) {
        float x = roll[3] + .3f * (wealth - .4f);
        p.shutter_kind = x < .32f ? ShutterKind::Propped : x < .58f ? ShutterKind::SideHung : x < .7f ? ShutterKind::None : ShutterKind::Grille;
    }
    // A world tile seats detached furniture on its own terrain.
    if (p.site_context <= 0) p.yard_goods.reset();
    else if (!p.yard_goods && p.site_context >= .5f) p.yard_goods = .55f;

    bool masonry = covering_of(p.wall_material) != Covering::Corrugated;
    int stories = std::max(1, int(std::lround(p.stories)));
    float rise = p.ridge_height - p.eave_height;
    if (open("eave_height")) p.eave_height = p.foundation_height + (stories > 1 ? 2.5f : masonry ? 2.42f : lerpf(1.98f, 2.35f, roll[4])) * stories;
    if (open("roof_type")) {
        bool deck = p.roof_access || (masonry && roll[5] < .3f + .3f * wealth);
        p.roof_type = deck ? (roll[6] < .5f ? RoofType::Parapet : RoofType::Flat) : roll[5] < .8f ? RoofType::Shed : RoofType::Gable;
    }
    bool level_roof = p.roof_type == RoofType::Flat || p.roof_type == RoofType::Parapet;
    if (level_roof && open("roof_material")) p.roof_material = "concrete";

    auto fall = in.get_string("shed_fall");
    constexpr std::array<std::string_view, 4> falls{"front", "right", "rear", "left"};
    auto named = std::find(falls.begin(), falls.end(), fall);
    if (!fall.empty() && named == falls.end()) throw std::invalid_argument("Unknown shed_fall " + fall);
    int turn = int(named - falls.begin());
    if (fall.empty()) {
        turn = roll[7] < .38f ? 0 : roll[7] < .68f ? 2 : roll[7] < .84f ? 1 : 3;
        // Rain must not run onto the neighbour.
        if (turn % 2 && (p.party_left || p.party_right)) turn = p.roof_type == RoofType::Gable ? 0 : roll[8] < .5f ? 0 : 2;
    }
    if (p.roof_type == RoofType::Gable) turn %= 2;
    if (!(p.roof_type == RoofType::Shed || p.roof_type == RoofType::Gable)) turn = 0;
    if (open("ridge_height")) {
        float run = turn % 2 ? p.width : p.depth;
        if (p.roof_type == RoofType::Gable) run *= .5f;
        if (!open("roof_pitch_deg")) rise = run * std::tan(deg_to_rad(p.roof_pitch_deg));
        else if (p.roof_type == RoofType::Gable) rise = run * lerpf(.25f, .5f, roll[9]);
        else if (p.roof_type == RoofType::Parapet) rise = lerpf(.45f, .95f, roll[9]);
        else rise = run * lerpf(.08f, .16f, roll[9]);
    }
    p.ridge_height = p.eave_height + (p.roof_type == RoofType::Flat ? 0 : std::max(.02f, rise));
    return turn;
}

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "corrugated_tin_shack";
    asset.category = "building.residential";
    auto p = StructureParams::from_asset_params(
        params,
        {.width = 4.5f, .depth = 3.8f, .eave_height = 2.12f, .ridge_height = 2.54f, .roof_type = RoofType::Shed, .foundation_height = .12f,
         .wall_material = "corrugated_metal", .roof_material = "corrugated_metal", .trim_material = "raw_timber",
         .style = "salvaged", .roof_debris = .45f, .roof_weights = .6f, .roof_tarp_patch = .35f},
        {.width = {2.4f, 12}, .depth = {2.2f, 12}, .stories = {1, 3}, .eave_height = {1.95f, 9.6f}});
    int turn = settle(p, params, p.facade_seed ? Seed::from_u64(*p.facade_seed) : seed.child("facade"));
    // On block and brick the wall tint is paint over the render, and the units keep their own colour.
    std::optional<Vec3> limewash;
    if (covering_of(p.wall_material) != Covering::Corrugated && (p.has("wall_r") || p.has("wall_g") || p.has("wall_b")))
        limewash = std::exchange(p.wall_tint, Vec3(1));
    StructureKit kit(asset, p, seed, env);
    return Shack{kit, turn, limewash}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("corrugated_tin_shack", "building.residential",
                    "Informal dwelling of salvaged sheet, block, brick and timber, one to three storeys, freestanding or between party walls", generate)
