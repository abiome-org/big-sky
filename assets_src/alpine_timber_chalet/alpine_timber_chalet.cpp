#include "sierra/structure_gen.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

MaterialId finish(MaterialKit& kit, B base, const char* name, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
    auto id = kit.finish(base, name, rgb, nir, rough);
    kit.tune(id, [&](PhysicalMaterial& m) { m.micro_detail = detail, m.bump_strength = bump, m.bump_scale = scale; });
    return id;
}

void repaint(MaterialKit& kit, MaterialId id, Vec3 rgb, float nir) {
    kit.tune(id, [&](PhysicalMaterial& m) { m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir); });
}

MaterialId leaf(MaterialKit& kit, const char* name, Vec3 rgb, float nir, Vec3 through) {
    auto id = kit.cloth(name, rgb, nir, through, .8f * nir);
    kit.tune(id, [&](PhysicalMaterial& m) {
        m.micro_detail = D::None, m.bump_strength = 0, m.roughness = .6f, m.coat_weight = .08f, m.weathering_tint = rgb * .7f;
    });
    return id;
}

// Authored with the ridge along local X, which the site frame turns to world Y: the street sees WallSide::Right.
// `params.width` is therefore the depth of the house along the ridge, and `params.depth` its frontage.
struct Chalet {
    StructureKit& kit;
    bool logs, split, chimney;
    const StructureParams& p = kit.params;
    MaterialKit& m = kit.materials;

    MaterialId rock(const char* name, Vec3 rgb) { return finish(m, B::CastConcrete, name, rgb, .05f + rgb.x, .85f, D::BrickMasonry, .2f, 24); }
    MaterialId gneiss = rock("grey_gneiss", {.18f, .176f, .163f}), schist = rock("dark_schist", {.135f, .135f, .13f});
    MaterialId granite = rock("pale_granite", {.265f, .252f, .225f}), rusty = rock("rusty_gneiss", {.24f, .175f, .115f});
    MaterialId mortar = finish(m, B::LimeMortar, "grey_lime_mortar", {.27f, .25f, .21f}, .32f, .93f, D::LimeMortar, .3f, 60);
    // Larch darkens to near black under the sun and stays honey-coloured where the eaves shelter it.
    MaterialId larch = kit.mat.timber, honey = kit.mat.board;
    MaterialId iron = finish(m, B::DarkPaintedWood, "black_iron", {.022f, .021f, .02f}, .035f, .5f, D::RustedMetal, .06f, 60);
    MaterialId bark = finish(m, B::PonderosaBarkOuter, "spruce_bark", {.085f, .06f, .043f}, .19f, .92f, D::BarkFissure, .4f, 22);
    MaterialId sawn = finish(m, B::PonderosaSapwood, "split_spruce", {.40f, .265f, .14f}, .5f, .82f, D::LimeMortar, .16f, 40);
    MaterialId white = p.has("trim_material") ? kit.mat.trim : m.finish(B::DarkPaintedWood, "white_window_paint", {.56f, .54f, .48f}, .6f, .58f, p.trim_tint);
    PartId ashlar = kit.asset.register_part("Dressed stone", "building.trim");
    PartId carving = kit.asset.register_part("Carved balcony", "building.balcony");
    PartId leaves = kit.asset.register_part("Batten shutters", "building.shutter");
    PartId fuel = kit.asset.register_part("Stacked firewood", "building.firewood");
    PartId court = kit.asset.register_part("Flagged threshold", "ground.paving");
    PartId plants = kit.asset.register_part("Window-box geraniums", "vegetation.flower");

    const Mat4 turn = Mat4::rotation_z(kHalfPi);
    Frame open(const char* name, PartId part) { return kit.group(name, part).local(turn); }
    Frame walls = open("Walls", kit.parts.wall), dress = kit.group("Dressings", ashlar), joinery = kit.group("Joinery", kit.parts.trim);
    Frame carpentry = kit.group("Purlins and brackets", kit.parts.frame), balcony = open("Balconies", carving);

    float floor = p.foundation_height, storey = (p.eave_height - floor) / p.stories, deck = p.porch_depth;
    int levels = std::max(1, int(std::lround(p.stories)));
    float stone_top = levels > 1 ? floor + storey - .18f : floor + .5f;
    bool gable = p.roof_type == RoofType::Gable, attic = gable && p.ridge_height > p.eave_height + 1.75f;
    RoofSpec roof = RoofSpec::from(p);
    size_t geranium = 0, fret = 0;

    // A squared block whose corners have been knocked slightly out of true.
    void dressed(Frame f, Seed key, Vec3 c, Vec3 size, MaterialId mat, float bevel = .012f, float rough = .008f) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 31;
        Mesh b = geom_ops::make_beveled_box(size * .5f, bevel, mat, f.part);
        for (auto& q : b.positions) {
            Vec3 s = (c + q) * 5.3f + shift;
            q += Vec3{gradient_noise(s), gradient_noise(s + X * 7), gradient_noise(s + Y * 9)} * rough;
        }
        geom_ops::compute_normals(b);
        geom_ops::compute_tangents(b);
        f.offset(c.x, c.y, c.z).add(b, r.range(-.75f, .75f));
    }

    // Coursed rubble. Beds meet the sills and heads of openings, and stones fill the runs between them.
    void rubble(Frame f, const WallArea& area, Seed key, float course, float length, float proud = .026f) {
        Rect2D r = area.bounds();
        std::vector<float> keys{r.lo.y, r.hi.y}, beds{r.lo.y};
        for (auto& h : area.holes)
            for (float y : {h.lo.y, h.hi.y})
                if (y > r.lo.y && y < r.hi.y) keys.push_back(y);
        std::sort(keys.begin(), keys.end());
        Rng rng(key);
        for (float k : keys) {
            float gap = k - beds.back(), sum = 0;
            if (gap < .02f) continue;
            std::vector<float> size(std::max(1, int(std::lround(gap / course))));
            for (float& s : size) sum += s = rng.range(.65f, 1.35f);
            for (float s : size) beds.push_back(beds.back() + s * gap / sum);
        }
        for (size_t j = 0; j + 1 < beds.size(); ++j)
            for (auto& run : area.cut(rect_polygon({{r.lo.x, beds[j]}, {r.hi.x, beds[j + 1]}}))) {
                Rect2D span = WallArea{{run}, {}}.bounds();
                float len = span.size().x, scale = clampf((beds[j + 1] - beds[j]) / course, .75f, 1.3f), sum = 0, x = span.lo.x;
                if (len < .04f) continue;
                std::vector<float> size;
                do size.push_back(length * scale * rng.range(.5f, 1.55f)), sum += size.back();
                while (sum < len - .12f);
                for (float w : size) {
                    w *= len / sum;
                    stone(f, area, key.child("stone", j).child(uint64_t((x + 50) * 1000)), {{x, beds[j]}, {x + w, beds[j + 1]}}, proud);
                    x += w;
                }
            }
    }

    // One pillowed face, trimmed to the rake of a gable.
    void stone(Frame f, const WallArea& area, Seed key, Rect2D cell, float proud) {
        auto limit = [&](float x) {
            float top = 1e3f;
            for (size_t i = 0; i < area.pieces[0].size(); ++i) {
                Vec2 a = area.pieces[0][i], b = area.pieces[0][(i + 1) % area.pieces[0].size()];
                if (a.x - b.x > .01f) top = std::min(top, lerpf(a.y, b.y, (x - a.x) / (b.x - a.x)));
            }
            return top;
        };
        Rng r(key);
        Vec2 c = cell.center(), size = cell.size() - Vec2(.013f);
        if (limit(c.x) < cell.lo.y + .05f) return;
        const MaterialId mats[]{gneiss, gneiss, schist, granite, rusty, gneiss};
        MaterialId mat = mats[r.range_int(0, 5)];
        float skew = r.range(-.012f, .012f), face = proud * r.range(.55f, 1.35f), tip = r.range(-.012f, .012f), tint = r.range(-.85f, .85f);
        Vec3 shift = r.unit_sphere() * 23;
        constexpr std::array<float, 6> grid{-1, -.87f, -.4f, .4f, .87f, 1};
        f.add(make_grid(5, 5, mat, f.part, [&](float u, float v, SurfaceAttrs& a) {
            float s = grid[size_t(u * 5 + .5f)], t = grid[size_t(v * 5 + .5f)];
            bool corner = std::abs(s * t) == 1, rim = std::max(std::abs(s), std::abs(t)) == 1;
            Vec3 q{c.x + s * size.x * (corner ? .485f : .5f), c.y + t * size.y * (corner ? .47f : .5f) + skew * s, 0};
            Vec3 n = q * 7 + shift;
            q.x += .011f * gradient_noise(n);
            q.y = std::min(q.y + .01f * gradient_noise(n + Y * 5), limit(q.x) - .008f);
            q.z = rim ? -.03f : face + tip * t + .019f * gradient_noise(q * 6 + shift) + .009f * gradient_noise(q * 21 + shift);
            a.wear = kit.wear * saturate(.18f + .5f * gradient_noise(q * 1.1f + shift));
            return q;
        }), tint);
    }

    // Dressed jambs, lintel and sill standing slightly proud of the rubble.
    void surround(Frame f, Seed key, float w, float h, float jamb, bool sill) {
        constexpr float depth = .24f, z = .034f - depth / 2;
        int n = std::max(2, int(std::lround(h / .34f)));
        for (int i = 0; i < 2 * n; ++i) {
            float e = i % 2 ? 1.f : -1.f, wide = jamb * ((i / 2 + i % 2) % 2 ? 1.f : .74f);
            dressed(f, key.child("jamb", i), {e * (w + wide) / 2, (i / 2 + .5f) * h / n, z}, {wide, h / n - .009f, depth}, granite);
        }
        dressed(f, key.child("lintel"), {0, h + .125f, z + .004f}, {w + 1.7f * jamb, .25f, depth}, granite);
        if (sill) dressed(f, key.child("sill"), {0, -.06f, z + .035f}, {w + 1.5f * jamb, .12f, depth + .08f}, granite);
    }

    // Squared logs. Courses alternate at the corners, where each runs past its neighbour.
    void log_wall(Frame f, const WallArea& area, WallSide side, Seed key) {
        constexpr float course = .205f, thick = .17f;
        Rect2D r = area.bounds();
        float half = r.size().x / 2;
        // Boarding behind the stepped ends closes a gable up to the roof deck.
        f.panel(area, rect_polygon(r), [](Vec2) { return -.12f; }, larch);
        int j = 0;
        for (float y = r.lo.y + (int(side) % 2 ? 0 : course / 2); y + .5f * course < r.hi.y; y += course, ++j) {
            Rng q(key.child("course", j));
            float past = .2f + q.range(-.02f, .035f), shift = q.range(-.006f, .006f);
            int i = 0;
            for (auto& run : area.cut(rect_polygon({{r.lo.x, y}, {r.hi.x, y + course}}))) {
                float a = 1e3f, b = -1e3f;
                for (Vec2 c : run)
                    if (c.y > std::min(y + course, r.hi.y) - .002f) a = std::min(a, c.x), b = std::max(b, c.x);
                if (b - a < .1f) continue;
                if (a < -half + .02f) a -= past;
                if (b > half - .02f) b += past;
                f.weathered_timber(key.child("log", j * 8 + i++), {a, y + course / 2, shift - thick / 2}, {b, y + course / 2, shift - thick / 2}, {thick / 2, course / 2 - .004f},
                                   y > p.eave_height ? honey : kit.mat.wall, false, .005f);
            }
        }
    }

    std::vector<float> bays(float ratio, float length, Vec2 size) const {
        int n = std::clamp(int(std::lround(ratio * length * storey / (size.x * size.y))), ratio > 0 ? 1 : 0, std::max(0, int(length / (2 * size.x + .35f))));
        std::vector<float> x;
        for (int i = 0; i < n; ++i) x.push_back(((i + .5f) / n - .5f) * .95f * length);
        return x;
    }

    void elevation(WallSide side) {
        bool street = side == WallSide::Right, back = side == WallSide::Left;
        Seed key = kit.seed.child("wall", int(side));
        Frame f = wall_frame(walls, roof, side);
        auto whole = roof_wall_area(roof, side, -.12f), upper = roof_wall_area(roof, side, stone_top);
        float half = whole.bounds().size().x / 2;
        auto lower = WallArea::rectangle({{-half, -.12f}, {half, stone_top}}), bed = lower;
        int id = 0;
        auto cut = [&](float x, float y, float w, float h) {
            if (kit.shared(f)) return;
            Rect2D r = Rect2D::at(x, y, w, h);
            float inside = 0;
            for (auto& q : whole.cut(rect_polygon({r.lo - Vec2(.12f), r.hi + Vec2(.12f)}))) inside += polygon_area(q);
            if (inside < .99f * (w + .24f) * (h + .24f)) return;
            Seed child = key.child("opening", id++);
            bool stone = r.hi.y < stone_top, door = w > 1.1f, tall = h > 1.6f;
            auto o = f.offset(x, y, 0);
            for (auto* a : {&bed, &upper}) a->holes.push_back(r);
            lower.holes.push_back(stone ? Rect2D{r.lo - Vec2{.19f, door ? 0 : .12f}, r.hi + Vec2{.19f, .25f}} : r);
            if (stone) surround(dress.local(o.xf), child, w, h, .24f, !door);
            else {
                auto a = joinery.local(o.xf);
                for (float s : {-1.f, 1.f}) a.beam({s * (w / 2 + .055f), -.06f, .02f}, {s * (w / 2 + .055f), h + .06f, .02f}, .12f, .06f, honey, Z);
                a.beam({-w / 2 - .19f, h + .11f, .035f}, {w / 2 + .19f, h + .11f, .035f}, .13f, .09f, honey);
                a.beam({-w / 2 - .16f, -.05f, .05f}, {w / 2 + .16f, -.05f, .05f}, .06f, .13f, honey);
            }
            auto leaf = joinery.local(o.xf).offset(0, 0, stone || door ? -.18f : -.06f);
            if (door) {
                add_door_assembly(kit, leaf, child, {.width = w, .height = h, .leaf = DoorLeaf::Plank, .casing = 0, .header = Header::None, .material = honey});
                dressed(dress.local(o.xf), child.child("threshold"), {0, -.04f, .05f}, {w + .4f, .14f, .6f}, granite, .02f, .015f);
                return;
            }
            add_recessed_window(kit, leaf, child, {.width = w, .height = h, .sash = Sash::Casement, .columns = 1, .rows = tall ? 4 : 3, .recess = .03f, .casing = 0, .header = Header::None, .frame = white});
            if (tall) return;
            for (float s : {-1.f, 1.f}) {
                float swing = Rng(child.child("swing", s > 0)).range(.02f, .07f);
                shutter(joinery.local(o.xf).as(leaves).offset(s * (w / 2 + .02f), 0, stone ? .09f : .075f).local(Mat4::rotation_y(-s * swing)), child.child("shutter", s > 0), s, w / 2, h);
            }
            if (street || (!stone && side == WallSide::Front)) flower_box(o.offset(0, .02f, .22f), child, w + .1f);
        };
        for (int level = 0; level < levels; ++level) {
            float y = floor + level * storey, h = std::min(level ? 1.2f : 1.1f, storey - 1.35f);
            auto x = bays(p.window_ratio * (!street ? .5f : level ? 1 : .6f), 2 * half, {level ? 1 : .95f, h});
            bool entry = street && !level;
            if (entry && x.empty()) x = {0};
            for (size_t i = 0; i < x.size(); ++i) {
                if (entry && i == x.size() / 2) cut(x[i], y, 1.15f, std::min(2.09f, storey - .5f));
                else if (street && level && deck > .5f && std::abs(x[i]) < .4f * half) cut(x[i], y + .06f, 1, std::min(1.95f, storey - .6f)); // opens on the balcony
                else cut(x[i], y + (level ? .82f : .89f), level ? 1 : .95f, h);
            }
        }
        if (attic && p.window_ratio > 0) {
            if (street) cut(0, p.eave_height - .17f, 1, 1.63f);
            if (back) cut(0, p.eave_height + .2f, 1, 1);
        }
        f.panel(bed, rect_polygon(bed.bounds()), [](Vec2) { return -.004f; }, mortar);
        int n = std::max(1, int(std::lround((stone_top + .12f) / .347f)));
        float step = (stone_top + .12f) / n;
        for (int k = 0; k < n; ++k)
            for (float e : {-1.f, 1.f}) {
                float w = (k + int(side)) % 2 ? .58f : .32f, y = -.12f + k * step;
                dressed(dress.local(f.xf), key.child("quoin", 2 * k + (e > 0)), {e * (half + .036f - w / 2), y + step / 2, -.084f}, {w, step - .01f, .24f}, k % 3 ? gneiss : granite, .02f, .02f);
                lower.holes.push_back({{e > 0 ? half - w : -half - .2f, y}, {e > 0 ? half + .2f : -half + w, y + step}});
            }
        rubble(f, lower, key, .22f, .42f, .036f);
        if (logs) log_wall(f, upper, side, key);
        else add_cladding(kit, f, upper, key, covering_of(p.wall_material), kit.mat.wall);
        float reach = half + .26f, y = stone_top + (int(side) % 2 ? -.02f : .06f);
        for (auto& run : upper.cut(rect_polygon({{-half, stone_top + .01f}, {half, stone_top + .02f}}))) {
            Rect2D r = WallArea{{run}, {}}.bounds();
            f.weathered_timber(key.child("sill", int(r.lo.x * 10 + 99)), {r.lo.x < -half + .02f ? -reach : r.lo.x, y, -.1f}, {r.hi.x > half - .02f ? reach : r.hi.x, y, -.1f}, {.135f, .1f}, larch, false, .006f);
        }
    }

    // Three boards on two ledges, with a heart sawn through the middle one.
    void shutter(Frame f, Seed key, float s, float w, float h) {
        for (int i = 0; i < 3; ++i) {
            float tone = Rng(key.child("board", i)).range(-.5f, .5f);
            f.box({s * (i + .5f) * w / 3, h / 2, 0}, {w / 3 - .003f, h, .03f}, kit.mat.door, .003f, tone);
        }
        for (float y : {.16f, h - .16f}) {
            f.box({s * w / 2, y, .024f}, {w - .04f, .085f, .022f}, kit.mat.door, .004f);
            f.box({s * .1f, y, .038f}, {.2f, .03f, .006f}, iron, .002f);
        }
        Vec3 c{s * w / 2, .62f * h, .0175f}, last;
        for (int i = 0; i <= 28; ++i) {
            float t = -kTwoPi * i / 28, x = std::pow(std::sin(t), 3.f), y = .8125f * std::cos(t) - .3125f * std::cos(2 * t) - .125f * std::cos(3 * t) - .0625f * std::cos(4 * t);
            Vec3 q = c + Vec3{.055f * x, .055f * y, 0};
            if (i) f.poly({c, last, q}, kit.mat.dark);
            last = q;
        }
    }

    void flower_box(Frame f, Seed key, float w) {
        f.beam({-w / 2, .08f, .1f}, {w / 2, .08f, .1f}, .02f, .17f, honey, Y);
        f.box({0, .06f, 0}, {w, .12f, .19f}, larch, .004f);
        f.box({0, .13f, 0}, {w - .03f, .02f, .17f}, mat_id(B::DampSoil));
        for (float s : {-1.f, 1.f}) f.box({s * w / 2, .08f, .01f}, {.02f, .17f, .2f}, honey, .003f);
        if (kit.env.burn_severity > .5f || kit.env.season < .15f || kit.env.season > .9f) return;
        for (int i = 0; i < int(w * 34); ++i) {
            Rng r(key.child("geranium", i));
            float x = r.range(-.5f, .5f) * w, y = r.range(.1f, .2f), z = r.range(-.06f, .14f), lean = r.range(.1f, 1.7f), side = r.range(-.8f, .8f), tone = r.range(.9f, 1.15f);
            Vec3 way{side, 1.1f - .75f * lean, z < 0 ? .1f : lean};
            sprout(geranium, r, f.xf.transform_point({x, y, z}), f.xf.transform_vector(way), tone, 1);
        }
    }

    // Baluster board with a waisted profile, so that neighbours leave lens-shaped gaps.
    size_t fret_board() {
        Prototype proto;
        proto.name = "Fretted baluster";
        Frame f{proto.meshes.emplace_back(), carving};
        constexpr int n = 28;
        auto edge = [](int i) {
            auto bell = [t = float(i) / n](float c, float w) { return std::exp(-(t - c) * (t - c) / (w * w)); };
            return .086f - .04f * bell(.5f, .085f) - .03f * bell(.23f, .06f) - .03f * bell(.77f, .06f);
        };
        for (int i = 0; i < n; ++i) {
            float a = edge(i), b = edge(i + 1), y = .78f * i / n, t = .78f * (i + 1) / n, z = .013f;
            f.poly({{-a, y, z}, {a, y, z}, {b, t, z}, {-b, t, z}}, honey);
            f.poly({{a, y, -z}, {-a, y, -z}, {-b, t, -z}, {b, t, -z}}, honey);
            f.poly({{a, y, z}, {a, y, -z}, {b, t, -z}, {b, t, z}}, honey);
            f.poly({{-a, y, -z}, {-a, y, z}, {-b, t, z}, {-b, t, -z}}, honey);
        }
        return kit.repeat(std::move(proto));
    }

    // Boarded deck on stepped consoles, each log shorter than the one it carries.
    void gallery(Frame f, Seed key, float w, float depth) {
        for (int i = 0; i * .16f < depth; ++i) f.beam({-w / 2, -.03f, .08f + i * .16f}, {w / 2, -.03f, .08f + i * .16f}, .155f, .05f, larch, Y, .003f, i % 3 * .15f);
        int joists = std::max(3, int(w / 1.35f) + 1);
        for (int i = 0; i < joists; ++i) {
            float x = -w / 2 + .14f + i * (w - .28f) / (joists - 1);
            f.beam({x, -.15f, -.3f}, {x, -.15f, depth + .04f}, .15f, .19f, larch, Y, .006f);
            for (int k = 0; k < 3; ++k) {
                float reach = depth * (.72f - .22f * k), y = -.34f - .17f * k;
                f.beam({x, y, -.1f}, {x, y, reach}, .15f - .008f * k, .165f, larch, Y, .006f);
                f.rod({x - .073f, y - .02f, reach}, {x + .073f, y - .02f, reach}, .062f, larch, 12);
            }
            if (i % 2 == 0 || joists < 5) f.beam({x, 0, depth - .06f}, {x, 1.08f, depth - .06f}, .11f, .11f, larch, Z, .006f);
        }
        auto run = [&](Frame d, float len, uint64_t id) {
            d.beam({-len / 2, 1.04f, 0}, {len / 2, 1.04f, 0}, .13f, .06f, larch, Y, .006f);
            for (float y : {.92f, .13f}) d.beam({-len / 2, y, 0}, {len / 2, y, 0}, .06f, .09f, larch, Y, .004f);
            int n = int(len / .178f);
            for (int i = 0; i < n; ++i) {
                Rng r(key.child("fret", id * 200 + i));
                float tone = r.range(.62f, 1.2f), warm = r.range(.92f, 1.06f);
                InstanceState st;
                st.tint_scale = Vec3{tone, tone * warm, tone * warm};
                kit.asset.instances[fret].add(d.xf * at((i + .5f) * len / n - len / 2, .14f, .038f) * Mat4::scale({len / n / .178f, 1, 1}), st);
            }
        };
        run(f.offset(0, 0, depth - .06f), w, 0);
        for (float s : {-1.f, 1.f}) run(f.offset(s * (w / 2 - .06f), 0, depth / 2).local(Mat4::rotation_y(s * kHalfPi)), depth - .1f, 1 + (s > 0));
        int boxes = std::max(1, int(w / 2.1f));
        for (int i = 0; i < boxes; ++i) flower_box(f.offset(((i + .5f) / boxes - .5f) * w, .8f, depth + .09f), key.child("rail box", i), .74f * w / boxes);
    }

    void roofing() {
        // The verge reaches further over the street gable than over the back.
        float shift = gable ? .3f : 0;
        RoofSpec s = roof;
        s.overhang = std::min(1.15f, .24f * p.depth), s.rake = 1.25f;
        s.soffit = false, s.gutter = Gutter::HalfRound;
        s.fascia = gable ? .05f : .16f;
        if (split) s.covering = Covering::Shake;
        auto f = open("Roof", kit.parts.roof).offset(shift, 0, 0);
        auto surface = add_roof_envelope(kit, f, s, kit.seed.child("roof"));
        Vec2 at_stack{-.18f * p.width - shift, -.21f * p.depth};
        if (gable) timbers(f, s, surface);
        if (chimney) {
            stack(open("Chimney", kit.parts.chimney).offset(at_stack.x + shift, at_stack.y, 0), surface.z(at_stack.x, at_stack.y), p.ridge_height + .75f);
            surface.bounds.lo.x = std::min(at_stack.x + .8f, surface.bounds.hi.x - 1);
        }
        scatter_roof_clutter(kit, f, surface, kit.seed.child("clutter"));
    }

    void timbers(Frame f, const RoofSpec& s, const RoofSurface& surface) {
        float half = s.width / 2 + s.rake, reach = s.depth / 2 + s.overhang, pitch = (s.ridge_z - s.eave_z) / (s.depth / 2), run = reach * std::sqrt(1 + pitch * pitch);
        auto a = carpentry.local(f.xf);
        for (int e : {-1, 1}) {
            Frame d = a.slope({0, e * reach, surface.z(0, e * reach)}, Y * float(e), pitch);
            int rafters = int(2 * half / .8f);
            for (int i = 0; i <= rafters; ++i) {
                float u = -half + .09f + i * (2 * half - .18f) / rafters;
                d.beam({u, .05f, -.13f}, {u, i % rafters ? s.overhang * 1.5f : run - .02f, -.13f}, .11f, .16f, larch, Z, .006f);
            }
            // Verge boards with a scalloped lower edge.
            for (float v : {-1.f, 1.f}) {
                constexpr int n = 128;
                auto lip = [&](int i) { return Vec2{-.03f + (run + .03f) * i / n, -.21f - .035f * std::abs(std::sin(kPi * i * (run + .03f) / (n * .24f)))}; };
                float x0 = v * (half + .025f) - .02f, x1 = x0 + .04f, top = .06f;
                for (int i = 0; i < n; ++i) {
                    Vec2 q = lip(i), t = lip(i + 1);
                    d.poly({{x1, q.x, q.y}, {x1, t.x, t.y}, {x1, t.x, top}, {x1, q.x, top}}, larch);
                    d.poly({{x0, t.x, t.y}, {x0, q.x, q.y}, {x0, q.x, top}, {x0, t.x, top}}, larch);
                    d.poly({{x0, q.x, q.y}, {x0, t.x, t.y}, {x1, t.x, t.y}, {x1, q.x, q.y}}, larch);
                    d.poly({{x0, q.x, top}, {x1, q.x, top}, {x1, t.x, top}, {x0, t.x, top}}, larch);
                }
            }
            // Poles and stones hold split shingles against the föhn. Equipment on the roof needs a clear slope.
            if (split && p.roof_solar + p.roof_hvac + p.roof_water_tank + p.roof_tarp_patch == 0) weights(f.slope({0, e * reach, surface.z(0, e * reach)}, Y * float(e), pitch), half, run, e);
        }
        // Purlins run through the gables on stepped brackets and braces.
        for (int k = -2; k <= 2; ++k) {
            float y = .245f * k * s.depth, h = surface.z(0, y) - .33f;
            a.weathered_timber(kit.seed.child("purlin", k + 2), {-half + .1f, y, h}, {half - .1f, y, h}, {.12f, .1f}, larch, false, .006f);
            for (float e : {-1.f, 1.f}) {
                float wall = e * s.width / 2 - .3f, out = s.rake + .3f * e;
                for (int i = 0; i < 2; ++i) {
                    float tip = wall + e * out * (.62f - .26f * i), z = h - .21f - .18f * i;
                    a.beam({wall - e * .2f, y, z}, {tip, y, z}, .18f, .175f, larch, Z, .006f);
                    a.rod({tip, y - .088f, z - .02f}, {tip, y + .088f, z - .02f}, .07f, larch, 12);
                }
                if (k % 2 == 0) a.beam({wall + e * .02f, y, h - 1.12f}, {wall + e * out * .76f, y, h - .14f}, .13f, .15f, larch, Z, .006f);
            }
        }
    }

    void weights(Frame d, float half, float run, int side) {
        for (int k = 0; .75f + 1.75f * k < run - .9f; ++k) {
            Seed key = kit.seed.child("pole", (side + 1) * 16 + k);
            Rng r(key);
            float v = .75f + k * 1.75f, lo = -half + r.range(.05f, .3f), hi = half - r.range(.05f, .3f), skew = r.range(-.05f, .05f);
            d.weathered_timber(key, {lo, v, .1f}, {hi, v + skew, .1f}, Vec2(.05f), kit.mat.roof, true, .02f);
            int id = 0;
            for (float u = -half + r.range(.4f, .9f); u < half - .3f; u += r.range(.75f, 1.5f)) {
                float size = r.range(.14f, .22f), dv = r.range(-.02f, .03f), spin = r.uniform() * kTwoPi;
                RockOptions o{.subdivisions = 2, .material = r.chance(.3f) ? granite : gneiss, .part = kit.parts.ballast};
                d.offset(u, v + .16f + size * .6f + dv, .06f + .45f * size).local(Mat4::rotation_z(spin)).add(geom_ops::make_displaced_rock(key.child("stone", id++), Vec3{size, .85f * size, .6f * size}, o), .25f);
            }
        }
    }

    // Rubble stack with a slab cap on four stub piers.
    void stack(Frame f, float seat, float top) {
        RoofSpec shaft{.type = RoofType::Flat, .width = .84f, .depth = .84f, .eave_z = top, .ridge_z = top};
        for (auto side : kWallSides) {
            auto face = WallArea::rectangle({{-.435f, seat - .7f}, {.435f, top}});
            Frame w = wall_frame(f, shaft, side);
            w.panel(face, rect_polygon(face.bounds()), [](Vec2) { return -.004f; }, mortar);
            rubble(w, face, kit.seed.child("stack", int(side)), .17f, .3f);
        }
        auto t = f.offset(0, 0, top);
        t.offset(0, 0, seat - top + .02f).box({}, {.96f, .96f, .5f}, kit.mat.flashing, .004f);
        dressed(t, kit.seed.child("cap base"), {0, 0, .05f}, {1.06f, 1.06f, .1f}, schist, .02f, .02f);
        t.box({0, 0, .13f}, {.6f, .6f, .1f}, kit.mat.dark);
        for (float x : {-.34f, .34f})
            for (float y : {-.34f, .34f}) t.box({x, y, .22f}, {.15f, .15f, .26f}, gneiss, .015f);
        dressed(t, kit.seed.child("cap"), {0, 0, .39f}, {1.12f, 1.12f, .08f}, schist, .02f, .03f);
        dressed(t, kit.seed.child("cap stone"), {.1f, -.06f, .49f}, {.34f, .28f, .14f}, granite, .04f, .05f);
    }

    // Split billets with bark on the round side, stacked on bearers against the wall.
    void firewood() {
        constexpr int kinds = 6;
        std::array<size_t, kinds> billets;
        for (int k = 0; k < kinds; ++k) {
            Rng r(kit.seed.child("billet", k));
            constexpr int sides = 12;
            float open = k < 2 ? kTwoPi : (k < 4 ? kPi : kHalfPi * 1.15f), phase = r.uniform() * kTwoPi;
            std::vector<Vec2> ring;
            for (int i = 0; i < sides + (k >= 2); ++i) {
                float a = open * (float(i) / sides - .5f), rad = 1 + .06f * std::sin(3 * a + phase) + .05f * std::cos(5 * a + phase);
                ring.push_back({rad * std::cos(a), rad * std::sin(a)});
            }
            if (k >= 4) ring.push_back({.05f, .03f});
            Vec2 mid;
            for (Vec2 q : ring) mid += q * (1.f / ring.size());
            Prototype proto;
            proto.name = "Split billet";
            Frame f{proto.meshes.emplace_back(), fuel};
            for (int i = 0, n = ring.size(); i < n; ++i) {
                Vec2 a = ring[i] - mid, b = ring[(i + 1) % n] - mid;
                float tone = r.range(-.5f, .3f);
                f.poly({{a.x, a.y, -.5f}, {b.x, b.y, -.5f}, {b.x, b.y, .5f}, {a.x, a.y, .5f}}, i < sides ? bark : sawn, tone);
                f.poly({{0, 0, .5f}, {a.x, a.y, .5f}, {b.x, b.y, .5f}}, sawn, i % 3 ? .3f : -.2f);
                f.poly({{0, 0, -.5f}, {b.x, b.y, -.5f}, {a.x, a.y, -.5f}}, sawn);
            }
            billets[k] = kit.repeat(std::move(proto));
        }
        auto pile = [&](Frame f, Seed key, float len, float height) {
            for (float z : {.1f, .33f}) f.beam({-len / 2, .05f, z}, {len / 2, .05f, z}, .1f, .16f, larch, Y);
            for (float s : {-1.f, 1.f}) f.beam({s * (len / 2 + .05f), -.1f, .22f}, {s * (len / 2 + .05f), height + .15f, .22f}, .09f, .09f, larch, Z);
            for (int j = 0; .14f + j * .115f < height; ++j) {
                Rng r(key.child("row", j));
                for (float x = -len / 2 + .03f + (j % 2) * .04f; x < len / 2 - .05f;) {
                    float rad = r.range(.05f, .085f), spin = r.uniform() * kTwoPi, dz = r.range(-.025f, .035f), l = r.range(.36f, .43f), tone = r.range(.55f, 1.25f), dy = r.range(-.012f, .012f), warm = r.range(.9f, 1.08f);
                    InstanceState st;
                    st.tint_scale = Vec3{tone, tone * warm, tone * warm * .96f};
                    kit.asset.instances[billets[r.range_int(0, kinds - 1)]].add(f.xf * at(x + rad, .2f + j * .115f + dy, .23f + dz) * Mat4::rotation_z(spin) * Mat4::scale({rad, rad, l}), st);
                    x += rad * 1.75f;
                }
            }
        };
        auto a = open("Woodpile bearers", fuel);
        pile(wall_frame(a, roof, WallSide::Front).offset(.115f * p.width, 0, .06f), kit.seed.child("side pile"), std::min(3.f, .34f * p.width), std::min(1.65f, stone_top));
        pile(wall_frame(a, roof, WallSide::Right).offset(-.5f * p.depth + 1.18f, 0, .06f), kit.seed.child("front pile"), std::min(1.85f, .2f * p.depth), .78f);
    }

    // Crazy paving: Voronoi cells of a Poisson set, shrunk by the joint.
    void flagstones(Frame f, Seed key, Rect2D r, float size, float z, std::span<const MaterialId> mats, float joint) {
        auto sites = geom_ops::poisson_disk(key, r.lo, r.hi, size);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng rng(key.child("flag", i));
            Vec2 c = sites[i];
            auto cell = rect_polygon(r);
            for (size_t k = 0; k < sites.size(); ++k) {
                Vec2 d = sites[k] - c;
                float len = length(d);
                if (k != i && len < 3.2f * size) cell = clip_polygon(cell, d / len, dot(d / len, c) + len / 2 - joint / 2);
            }
            float top = z + rng.range(-.006f, .008f), tint = rng.range(-.8f, .8f), tx = rng.range(-.012f, .012f), ty = rng.range(-.012f, .012f);
            MaterialId mat = mats[size_t(rng.range_int(0, int(mats.size()) - 1))];
            f.panel(WallArea{{cell}, {}}, cell, [&](Vec2 q) { return top + tx * (q.x - c.x) + ty * (q.y - c.y); }, mat, tint, kAllEdges, z - .09f);
        }
    }

    // A leafy shoot reaching about `reach` along +z. Blossom crowds the tip.
    size_t shoot(const char* name, MaterialId foliage, MaterialId bloom, float share, int count, float reach, Vec2 blade) {
        Prototype proto;
        proto.name = name;
        Mesh& s = proto.meshes.emplace_back();
        s.default_part = plants;
        s.double_sided = true;
        Rng r(kit.seed.child(name));
        for (int i = 0; i < count; ++i) {
            float t = std::pow(r.uniform(), .75f), a = i * 2.39996f + r.range(-.4f, .4f), lift = r.range(-.15f, .85f), size = blade.y * r.range(.6f, 1.15f);
            float roll = r.range(-.7f, .7f), out = r.range(.05f, .32f) * reach;
            bool petal = r.chance(share * smoothstep(.25f, .8f, t));
            SurfaceAttrs tone;
            tone.color_jitter = r.range(-.8f, .8f);
            Vec3 d = normalize(Vec3{std::cos(a), std::sin(a), lift}), root = Z * (t * reach) + d * out, side = normalize(cross(d, Z)), up = cross(side, d);
            side = normalize(side * std::cos(roll) + up * std::sin(roll));
            up = cross(side, d);
            float w = blade.x * size / blade.y * (petal ? .75f : .5f);
            if (petal) size *= .8f;
            Vec3 mid = root + d * (size * .45f);
            uint32_t b = s.positions.size();
            s.positions.insert(s.positions.end(), {root, mid + side * w + up * (.25f * w), mid, mid - side * w + up * (.25f * w), root + d * size - up * (.12f * size)});
            s.uvs.insert(s.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, .5f}, {0, .5f}, {.5f, 1}});
            s.attrs.insert(s.attrs.end(), 5, tone);
            s.indices.insert(s.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3, b + 1, b + 4, b + 2, b + 2, b + 4, b + 3});
            s.face_materials.insert(s.face_materials.end(), 4, petal ? bloom : foliage);
        }
        return kit.repeat(std::move(proto));
    }

    void sprout(size_t group, Rng& r, Vec3 at_point, Vec3 way, float tone, float size) {
        float scale = size * r.range(.6f, 1.15f), spin = r.uniform() * kTwoPi;
        Basis f = Basis::from_normal(normalize(way));
        InstanceState st;
        st.tint_scale = Vec3(tone * r.range(.65f, 1.2f));
        kit.asset.instances[group].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, at_point) * Mat4::rotation_z(spin) * Mat4::scale(scale), st);
    }

    void ground() {
        Rect2D house{{-p.depth / 2, -p.width / 2}, {p.depth / 2, p.width / 2}}; // world axes
        add_foundation_skirt(kit, house, -.08f, .9f, -.01f, gneiss);
        add_flatten_cutout(kit.asset, house, 0, .8f, lerpf(1.2f, 3.5f, p.site_context));
        add_feathered_apron(kit, house, {.margin = 1, .cell = .09f, .grass = .5f});
        if (p.site_context > .01f) {
            Rect2D step{{-2.2f, p.width / 2 + .04f}, {2.2f, p.width / 2 + .04f + std::max(.8f, 1.95f * p.site_context)}};
            const MaterialId flags[]{gneiss, gneiss, schist, granite};
            flagstones(kit.group("Threshold paving", court), kit.seed.child("threshold"), step, .58f, .035f, flags, .05f);
            add_flatten_cutout(kit.asset, step, 0, .5f, 3);
            firewood();
        }
        auto& t = kit.asset.terrain_hint;
        t.preferred_target_z = .64f * p.eave_height;
        t.preferred_camera_dist = 1.88f * std::max(p.width, p.depth);
        t.patch_radius = 30 + 2 * p.depth;
        t.accent_radius = 13 + p.depth;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.grass_density = 22;
        t.slope_deg = 1.5f;
        t.relief_amplitude = .5f;
    }

    bool build() {
        repaint(m, larch, {.048f, .0255f, .0145f}, .19f);
        repaint(m, honey, {.074f, .037f, .018f}, .27f);
        repaint(m, kit.mat.door, p.style == "red" ? Vec3{.22f, .025f, .02f} : Vec3{.032f, .105f, .055f}, p.style == "red" ? .23f : .136f);
        repaint(m, kit.mat.concrete, {.265f, .252f, .225f}, .3f);
        repaint(m, kit.mat.curtain, {.60f, .58f, .52f}, .65f);
        repaint(m, kit.mat.flashing, {.125f, .066f, .04f}, .2f);
        MaterialId green = leaf(m, "geranium_leaf", {.045f, .10f, .028f}, .47f, {.04f, .1f, .015f});
        MaterialId red = leaf(m, "geranium_petal", {.34f, .006f, .005f}, .5f, {.12f, .004f, .003f});
        geranium = shoot("Geranium shoot", green, red, .75f, 34, .21f, {.05f, .05f});
        fret = fret_board();
        for (auto side : kWallSides) elevation(side);
        Frame street = wall_frame(balcony, roof, WallSide::Right);
        for (int level = 1; deck > .5f && level < levels; ++level) gallery(street.offset(0, floor + level * storey + .02f, 0), kit.seed.child("balcony", level), p.depth + .3f, deck);
        if (attic && deck > .5f) gallery(street.offset(0, p.eave_height - .23f, 0), kit.seed.child("attic balcony"), .44f * p.depth, .76f * deck);
        roofing();
        ground();
        dress_facade(kit, {.sheltered = deck > .5f && levels > 1, .plain_front = false, .plain_sides = false});
        return kit.finish(1000 * p.width * p.depth * p.stories);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "alpine_timber_chalet";
    out.category = "building.residential";
    // The ridge runs away from the street, so the shared schema's width and depth trade places.
    AssetParams turned = in;
    auto trade = [](auto& values) {
        auto w = values.extract("width"), d = values.extract("depth");
        if (w) w.key() = "depth", values.insert(std::move(w));
        if (d) d.key() = "width", values.insert(std::move(d));
    };
    trade(turned.scalars);
    trade(turned.strings);
    auto p = StructureParams::from_asset_params(
        turned, {.width = 8.7f, .depth = 9.6f, .stories = 2, .eave_height = 5.6f, .roof_pitch_deg = 24.2f, .porch_depth = 1.25f, .foundation_height = .06f,
                 .wall_material = "sun_blackened_larch", .roof_material = "weathered_larch_shingle", .trim_material = "brown_copper", .window_ratio = .18f, .roof_chimney = 1},
        {.width = {4.5f, 30}, .depth = {5, 26}, .stories = {1, 5}, .eave_height = {2.6f, 18}});
    MaterialKit native(out);
    finish(native, B::WeatheredTimber, "sun_blackened_larch", {.048f, .0255f, .0145f}, .19f, .76f, D::LimeMortar, .13f, 34);
    finish(native, B::WeatheredTimber, "weathered_larch_shingle", {.125f, .11f, .092f}, .24f, .89f, D::BrickMasonry, .2f, 30);
    finish(native, B::GalvanizedSteel, "brown_copper", {.125f, .066f, .04f}, .2f, .5f, D::CorrugatedMetal, .05f, 40);
    // The house builds its own stone stack, so the shared clutter must not add a brick one.
    bool chimney = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    StructureKit kit(out, p, seed, env);
    kit.house = {{-p.depth / 2, -p.width / 2}, {p.depth / 2, p.width / 2}};
    return Chalet{.kit = kit, .logs = p.wall_material == "sun_blackened_larch", .split = p.roof_material == "weathered_larch_shingle", .chimney = chimney}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("alpine_timber_chalet", "building.residential",
                    "Alpine chalet of notched larch logs over rubble masonry, with fretted balconies and a stone-weighted shingle roof", generate)
