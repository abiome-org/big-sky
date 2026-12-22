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

// Smoked kawara: instanced pantiles on a hanging curve, with ridge courses and ogre-face end tiles.
class Kawara {
public:
    Kawara(StructureKit& k, MaterialId bed) : kit(k), clay(bed), field(add("Kawara", false)), edge(add("Eave kawara", true)) {
        Prototype p;
        p.name = "Ridge roll";
        auto arc = [](float u, float r, float v) { return Vec3{r * std::cos(kPi * (1 - u)), v, r * std::sin(kPi * (1 - u))}; };
        Frame f{p.meshes.emplace_back(), kit.parts.roof};
        f.add(make_grid(12, 1, tile, f.part, [&](float u, float v) { return arc(1 - u, .078f, .3f * (1 - v)); }));
        f.add(make_grid(12, 1, tile, f.part, [&](float u, float v) { return arc(u, lerpf(.078f, .06f, v), 0); }));
        roll = kit.repeat(std::move(p));
    }

    static bool covers(RoofType t) { return t == RoofType::Gable || t == RoofType::Shed; }

    // Tile a gable, or a shed draining to the front. `sag` is the depth of the curve between eave and ridge.
    void lay(Frame site, const RoofSpec& s, float sag, Seed key) {
        auto plane = roof_surface(s);
        bool gable = s.type == RoofType::Gable;
        float half = s.width / 2 + s.rake, reach = s.depth / 2 + s.overhang, over = s.width / 2 + s.rake - .04f;
        for (float e : {1.f, -1.f}) {
            if (e < 0 && !gable) continue;
            Vec3 n = plane.n(0, e * reach);
            float run = (gable ? reach : 2 * reach) / n.z;
            Slope p{site.slope({0, e * reach, plane.z(0, e * reach)}, Y * e, std::sqrt(1 - n.z * n.z) / n.z), half, run, sag};
            field_of(p, key.child("slope", e > 0));
            p.f.box({0, .005f, .5f * sag + .02f}, {2 * half - .04f, .035f, sag + .06f}, kit.mat.timber, .004f);
            if (gable)
                for (float side : {-1.f, 1.f}) verge(p, side, key.child("verge", (e > 0) * 2 + (side > 0)));
        }
        if (!gable) return;
        Vec3 top = Z * (plane.z(0, 0) + .05f);
        ridge(site, key.child("ridge"), top - X * over, top + X * over, 5, .34f);
        for (float side : {-1.f, 1.f}) ogre(site.local(Mat4::translation(top + X * (side * half)) * Mat4::rotation_z(-side * kHalfPi)), .86f);
    }

    // Flat noshi courses under a run of round caps.
    void ridge(Frame site, Seed key, Vec3 a, Vec3 b, int courses, float width) {
        Vec3 axis = normalize(b - a), side = normalize(cross(Z, axis)) * -1, up = cross(side, axis);
        float len = length(b - a);
        auto f = site.local(Mat4::from_basis(side, axis, up, a));
        f.box({0, len / 2, .03f}, {width * .8f, len, .1f}, clay, .01f);
        int n = std::max(1, int(len / .31f));
        for (int k = 0; k < courses; ++k) {
            float w = width * (1 - .09f * k), z = .06f + k * .036f;
            f.box({0, len / 2, z}, {w * .82f, len, .036f}, clay);
            for (int i = 0; i < n; ++i) {
                Rng r(key.child("noshi", k * 200 + i));
                float dz = r.range(-.002f, .002f), dx = r.range(-.004f, .004f), tone = r.range(-.9f, .8f);
                f.box({dx, (i + .5f) * len / n, z + dz}, {w, len / n - .004f, .022f}, tile, .005f, tone);
            }
        }
        n = std::max(1, int(len / .27f));
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("roll", i));
            float lift = r.range(-.002f, .003f);
            Mat4 xf = f.xf * at(0, i * len / n, .062f + courses * .036f + lift) * Mat4::rotation_x(-.03f);
            kit.asset.instances[roll].add(xf, smoked(r, xf.transform_point({})));
        }
    }

private:
    struct Slope {
        Frame f;
        float half, run, sag;
        // The eave and the ridge ride up on their beds and the middle settles towards the deck.
        float rise(float v) const { return sag * (1.06f - std::sin(kPi * clampf(v / run, 0, 1))); }
        Mat4 seat(float u, float v, float n) const {
            return f.xf * at(u, v, n + rise(v)) * Mat4::rotation_x(std::atan(-sag * kPi / run * std::cos(kPi * clampf(v / run, 0, 1))));
        }
    };

    static constexpr float kWidth = .27f, kExposure = .235f;
    StructureKit& kit;
    MaterialId clay, tile = kit.mat.roof;
    size_t field, edge, roll = 0;

    // A shallow trough rising into a roll that covers the flank of the next tile.
    static float section(float t) { return t < .34f ? .046f * std::sin(kPi * t / .34f) : -.014f * std::sin(kPi * (t - .34f) / .66f); }

    size_t add(const char* name, bool pendant) {
        constexpr float thick = .017f;
        Prototype p;
        p.name = name;
        Frame f{p.meshes.emplace_back(), kit.parts.roof};
        auto strip = [&](Vec2 a, Vec2 b) { // (length, height) of both rims
            f.add(make_grid(16, 1, tile, f.part, [&](float t, float v) { return Vec3{(t - .5f) * (kWidth + .012f), lerpf(a.x, b.x, v), section(t) + lerpf(a.y, b.y, v)}; }));
        };
        strip({.006f, thick}, {.3f, thick});
        strip({0, pendant ? -.045f : 0}, {0, thick - .005f});
        strip({0, thick - .005f}, {.006f, thick});
        if (pendant) {
            // Round end disc under the roll, with a raised rim.
            auto d = f.local(at(-.33f * (kWidth + .012f), 0, .018f) * Mat4::rotation_x(kHalfPi));
            d.add(geom_ops::make_cylinder(.044f, .044f, .022f, 20, 1, tile, f.part));
            d.add(geom_ops::make_hollow_cylinder(.035f, .046f, .029f, 20, 1, tile, f.part));
            d.add(geom_ops::make_cylinder(.013f, .009f, .03f, 10, 1, tile, f.part));
        }
        return kit.repeat(std::move(p));
    }

    // Kiln smoke leaves each tile a slightly different silver, and lichen collects in patches.
    InstanceState smoked(Rng& r, Vec3 p) const {
        float tone = r.range(.72f, 1.3f), cool = r.range(-.05f, .05f), patch = fbm(p * .6f, 3);
        if (r.chance(.05f)) tone *= 1.35f;
        InstanceState st;
        st.tint_scale = Vec3{1 - cool, 1, 1 + cool} * (tone * (1 + .35f * patch));
        st.nir_scale = tone * (1 + .35f * patch);
        st.weathering = kit.wear * saturate(.3f + .8f * patch);
        st.snow = saturate(2.5f * kit.env.snow_load);
        return st;
    }

    void field_of(const Slope& p, Seed key) {
        int cols = std::max(1, int(2 * p.half / kWidth)), rows = int(std::ceil((p.run - .02f) / kExposure));
        float pitch = 2 * p.half / cols;
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < cols; ++i) {
                Rng r(key.child("tile", j).child(i));
                float u = -p.half + (i + .5f) * pitch + r.range(-.003f, .003f), v = j * kExposure - .03f + r.range(-.004f, .004f);
                float yaw = r.range(-.008f, .008f), tilt = r.range(-.012f, .012f), lift = r.range(-.002f, .004f);
                if (j && r.chance(.015f * kit.env.wind_damage)) continue;
                Vec3 q = p.f.xf.transform_point({u, v, 0});
                Mat4 xf = p.seat(u, v, .035f + lift + .016f * gradient_noise(q * .7f)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) * Mat4::rotation_x(-.06f) *
                          Mat4::scale({pitch / kWidth, std::min(1.f, (p.run - v) / .3f), 1});
                kit.asset.instances[j ? field : edge].add(xf, smoked(r, q));
            }
    }

    // Verge rolls, and a descending ridge that stops short of the eave on its own end tile.
    void verge(const Slope& p, float side, Seed key) {
        float u = side * (p.half - .03f), step = p.run / int(p.run / .255f);
        for (int i = 0; i * step < p.run - .01f; ++i) {
            Rng r(key.child("roll", i));
            kit.asset.instances[roll].add(p.seat(u, i * step - .02f, .055f) * Mat4::rotation_x(-.05f), smoked(r, {u, float(i), 0}));
            Frame{p.f.mesh, p.f.part, p.seat(u + side * .062f, (i + .5f) * step, -.02f) * Mat4::rotation_x(-.05f)}.box({}, {.018f, step + .03f, .15f}, tile, .004f, r.range(-.8f, .8f));
        }
        if (p.half < 2 || p.run < 2) return;
        float du = side * (p.half - .46f), mid = .5f * p.run;
        auto on = [&](float v) { return Vec3{du, v, .05f + p.rise(v)}; };
        ridge(p.f, key.child("lower"), on(.62f), on(mid), 2, .2f);
        ridge(p.f, key.child("upper"), on(mid), on(p.run - .1f), 2, .2f);
        Vec3 seat = p.f.xf.transform_point(on(.6f)), out = p.f.xf.transform_vector(-Y);
        ogre(Frame{p.f.mesh, p.f.part, Mat4::translation(seat) * Mat4::rotation_z(out.y > 0 ? 0 : kPi)}, .42f);
    }

    // Onigawara facing +Y: a shouldered plate with rolled fins, a boss and a projecting roll above.
    void ogre(Frame f, float size) const {
        auto d = f.local(Mat4::scale(size));
        constexpr std::array<Vec2, 9> outline{{{0, .52f}, {.10f, .50f}, {.17f, .42f}, {.19f, .32f}, {.27f, .25f}, {.33f, .16f}, {.31f, .06f}, {.36f, -.04f}, {.30f, -.12f}}};
        const Vec3 t = Y * .045f;
        for (float s : {-1.f, 1.f})
            for (size_t i = 0; i + 1 < outline.size(); ++i) {
                Vec3 a{s * outline[i].x, 0, outline[i].y}, b{s * outline[i + 1].x, 0, outline[i + 1].y}, c{0, 0, b.z}, e{0, 0, a.z};
                if (s < 0) std::swap(a, b), std::swap(c, e);
                d.poly({e + t, a + t, b + t, c + t}, tile);
                d.poly({c - t, b - t, a - t, e - t}, tile);
                d.poly({a + t, a - t, b - t, b + t}, tile);
            }
        d.rod({0, .03f, .20f}, {0, .085f, .20f}, .105f, tile, 24, 0, .86f);
        d.rod({0, .07f, .20f}, {0, .105f, .20f}, .05f, tile, 18, 0, .7f);
        for (float s : {-1.f, 1.f}) {
            d.rod({s * .255f, -.05f, 0}, {s * .255f, .075f, 0}, .085f, tile, 20);
            d.rod({s * .255f, .07f, 0}, {s * .255f, .095f, 0}, .045f, tile, 16, 0, .67f);
            d.rod({s * .15f, .02f, .36f}, {s * .15f, .075f, .36f}, .045f, tile, 14, 0, .67f);
        }
        d.rod({0, -.2f, .47f}, {0, .13f, .51f}, .075f, tile, 18);
        d.rod({0, .125f, .509f}, {0, .145f, .512f}, .083f, tile, 20);
    }
};

struct Machiya {
    StructureKit& kit;
    bool charred, tiled;
    const StructureParams& p = kit.params;
    MaterialKit& m = kit.materials;

    // Joinery is iron-oxide stained cedar unless the caller names another trim.
    MaterialId wood = p.has("trim_material") ? kit.mat.trim : finish(m, B::WeatheredTimber, "bengara_cedar", apply_tint({.062f, .032f, .021f}, p.trim_tint), .19f, .62f, D::LimeMortar, .1f, 36);
    MaterialId clay = finish(m, B::LimeMortar, "ridge_clay", {.26f, .235f, .195f}, .32f, .92f, D::LimeMortar, .2f, 60);
    MaterialId shikkui = finish(m, B::LimeMortar, "shikkui_plaster", {.56f, .525f, .455f}, .6f, .88f, D::StuccoTrowel, .05f, 14);
    MaterialId paper = finish(m, B::LimeMortar, "washi_paper", {.62f, .58f, .49f}, .68f, .9f, D::None, 0, 1);
    MaterialId hemp = finish(m, B::LimeMortar, "dyed_hemp", p.style == "persimmon" ? Vec3{.28f, .075f, .022f} : Vec3{.018f, .032f, .085f}, .36f, .93f, D::LimeMortar, .08f, 90);
    MaterialId crest = finish(m, B::LimeMortar, "undyed_hemp", {.56f, .53f, .45f}, .62f, .93f, D::None, 0, 1);
    MaterialId bamboo = finish(m, B::WeatheredTimber, "cured_bamboo", {.29f, .205f, .098f}, .46f, .46f, D::LimeMortar, .06f, 30);
    MaterialId granite = finish(m, B::CastConcrete, "hewn_granite", {.27f, .262f, .24f}, .30f, .8f, D::BrickMasonry, .13f, 38);
    PartId plasterwork = kit.asset.register_part("Shikkui plaster", "building.wall");
    PartId screens = kit.asset.register_part("Koshi lattice", "building.screen");
    PartId railing = kit.asset.register_part("Upper rail", "building.railing");
    PartId fender = kit.asset.register_part("Bamboo fender", "building.screen");
    PartId court = kit.asset.register_part("Granite paving", "ground.paving");
    PartId plants = kit.asset.register_part("Maple, bamboo and pots", "vegetation.shrub");
    Kawara kawara{kit, clay};
    Frame walls = kit.group("Walls", kit.parts.wall), posts = kit.group("Post and beam frame", kit.parts.frame), lattice = kit.group("Lattice", screens);
    Frame sashes = kit.group("Sliding sashes", kit.parts.trim), stones = kit.group("Granite sill", kit.parts.foundation);

    // Plan: the street range under a pent roof, the upper storey set back behind it, and a low rear wing.
    int levels = std::max(1, int(std::lround(p.stories)));
    float floor = p.foundation_height, storey = (p.eave_height - floor) / p.stories, half = p.width / 2;
    float pentD = levels > 1 && p.porch_depth > .3f ? std::min(p.porch_depth, .4f * p.depth) : 0, wingD = p.wing_ratio * p.depth > 1 ? std::min(p.wing_ratio, .5f) * p.depth : 0;
    float street = p.depth / 2, upper = street - pentD, back = -street + wingD, head = floor + storey - .33f, entry = .043f * p.width;
    float glazing = std::min(1.f, p.window_ratio / .42f); // share of the full lattice front
    RoofSpec roof = RoofSpec::from(p);
    Vec3 middle{0, (upper + back) / 2, 0};

    // A lean-to against the main range, authored in a frame that drains toward +Y.
    struct Lean {
        Mat4 xf;
        RoofSpec walls, cover;
        Mat4 cover_xf;
    };
    Lean lean(float inner, float depth, float dir, float top, float fall, float over) const {
        RoofSpec w = roof, c;
        w.type = RoofType::Shed, w.depth = depth, w.ridge_z = top, w.eave_z = top - fall * depth;
        c = w;
        c.depth = depth + over, c.eave_z = top - fall * c.depth, c.overhang = 0, c.rake = .16f, c.fascia = 0, c.soffit = false, c.gutter = Gutter::HalfRound, c.downspouts = false;
        Mat4 xf = at(0, inner + dir * depth / 2, 0) * Mat4::rotation_z(dir > 0 ? 0 : kPi);
        return {xf, w, c, xf * at(0, over / 2, 0)};
    }
    Lean pent = lean(upper, pentD, 1, floor + storey + .68f, .40f, .82f);
    Lean wing = lean(back, wingD, -1, std::min(floor + storey + .7f, p.eave_height - .12f), .34f, .55f);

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

    // --- Roofs
    RoofSurface cover(const char* name, Mat4 xf, RoofSpec s, float sag) {
        auto f = kit.group(name, kit.parts.roof).local(xf);
        Seed key = kit.seed.child(name);
        bool laid = tiled && Kawara::covers(s.type);
        if (tiled) s.covering = laid ? Covering::Smooth : Covering::BarrelTile;
        if (laid) s.material = clay;
        auto surface = add_roof_envelope(kit, f, s, key);
        if (laid) {
            kawara.lay(f, s, sag, key);
            surface.z = [z = surface.z](float x, float y) { return z(x, y) + .12f; };
        }
        return surface;
    }

    void roofs() {
        RoofSpec s = roof;
        s.overhang = .78f, s.rake = .34f, s.soffit = false, s.gutter = Gutter::HalfRound;
        s.fascia = Kawara::covers(s.type) ? 0 : .14f, s.downspouts = !Kawara::covers(s.type);
        Mat4 xf = Mat4::translation(middle);
        auto surface = cover("Main roof", xf, s, .085f);
        scatter_roof_clutter(kit, kit.group("Roof fittings", kit.parts.roof).local(xf), surface, kit.seed.child("clutter"));
        for (const Lean* l : {&pent, &wing}) {
            if (l->walls.depth < .1f) continue;
            bool front = l == &pent;
            cover(front ? "Pent roof" : "Wing roof", l->cover_xf, l->cover, .02f);
            // Exposed rafters, and a flashing ridge where the roof meets the wall.
            auto f = posts.local(l->cover_xf);
            float fall = (l->cover.ridge_z - l->cover.eave_z) / l->cover.depth, y = l->cover.depth / 2, reach = half + .1f;
            int n = int(2 * reach / .3f);
            for (int i = 0; i <= n; ++i) {
                float x = -reach + .05f + i * (2 * reach - .1f) / n;
                f.beam({x, y - .05f, l->cover.eave_z - .08f}, {x, -y, l->cover.ridge_z - .08f - .05f * fall}, .055f, .08f, kit.mat.board);
            }
            if (tiled) kawara.ridge(kit.group("Flashing ridge", kit.parts.roof).local(l->cover_xf), kit.seed.child("flashing", front), {-reach, -y + .1f, l->cover.ridge_z + .03f}, {reach, -y + .1f, l->cover.ridge_z + .03f}, 2, .2f);
        }
        // Pipes run down the corner posts, the upper ones onto the lower roofs.
        auto drain = [&](float wall, float dir, float over, float eave, float low) {
            auto f = posts.as(kit.parts.drainage);
            for (float x : {.12f - half, half - .12f}) {
                float y = wall + dir * (over + .06f), foot = wall + dir * .1f, z = eave - .07f;
                const Vec3 pipe[]{{x, y, z}, {x, y, z - .1f}, {x, foot, z - .45f}, {x, foot, low}};
                for (int i = 0; i < 3; ++i) f.rod(pipe[i], pipe[i + 1], .028f, kit.mat.trim, 10);
            }
        };
        if (pentD > 0) drain(street, 1, .82f, pent.cover.eave_z, .25f);
        if (!Kawara::covers(roof.type)) return;
        float eave = surface.z(0, s.depth / 2 + s.overhang) - (tiled ? .12f : 0);
        drain(upper, 1, s.overhang, eave, pentD > 0 ? pent.walls.ridge_z - .2f : .25f);
        if (roof.type == RoofType::Gable) drain(back, -1, s.overhang, eave, wingD > 0 ? wing.walls.ridge_z - .2f : .25f);
    }

    // --- Walls
    static WallArea band(const WallArea& a, float lo, float hi) {
        Rect2D r = a.bounds();
        return {a.cut(rect_polygon({{r.lo.x, std::max(lo, r.lo.y)}, {r.hi.x, std::min(hi, r.hi.y)}})), {}};
    }

    // Charred boards below `split` and plaster above it. Another wall material covers the whole elevation.
    void clad(Frame f, const WallArea& area, Seed key, float split) {
        if (area.pieces.empty()) return;
        if (!charred) return add_cladding(kit, f, area, key, covering_of(p.wall_material), kit.mat.wall);
        Rect2D r = area.bounds();
        if (split < r.hi.y) f.as(plasterwork).panel(band(area, split, r.hi.y), rect_polygon(r), [](Vec2) { return .004f; }, shikkui);
        if (split <= r.lo.y) return;
        auto low = band(area, r.lo.y, split);
        int n = std::max(1, int(std::lround(r.size().x / .185f)));
        float w = r.size().x / n;
        for (int i = 0; i < n; ++i) {
            Rng q(key.child("board", i));
            float x = r.lo.x + i * w, z = q.range(-.003f, .003f), tone = q.range(-.7f, .9f), other = q.range(-.5f, .7f);
            f.panel(low, rect_polygon({{x, r.lo.y}, {x + w, r.hi.y}}), [z](Vec2) { return z; }, kit.mat.wall, tone);
            if (i) f.panel(low, rect_polygon({{x - .016f, r.lo.y}, {x + .016f, r.hi.y}}), [](Vec2) { return .019f; }, kit.mat.wall, other, kSideEdges | kButtEdge);
        }
    }

    // Fine vertical bars tenoned into a frame, tied by flat rails behind. Origin at the bottom center.
    void koshi(Frame f, Seed key, float w, float h, float pitch, int rails) {
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 - .025f), h / 2, 0}, {.05f, h, .055f}, wood, .004f);
        for (float y : {.025f, h - .025f}) f.box({0, y, 0}, {w, .05f, .055f}, wood, .004f);
        for (int i = 1; i <= rails; ++i) f.box({0, h * i / (rails + 1), -.012f}, {w - .08f, .034f, .016f}, wood, .002f, -.2f);
        int n = int((w - .1f) / pitch);
        for (int i = 0; i < n; ++i) f.box({((i + .5f) / n - .5f) * (w - .1f), h / 2, .008f}, {.023f, h - .09f, .03f}, wood, .003f, Rng(key.child("bar", i)).range(-.55f, .55f));
    }

    void shoji(Frame f, float w, float h) {
        const int nx = 3, ny = std::max(2, int(h / .27f));
        f.box({0, h / 2, -.012f}, {w - .02f, h - .02f, .004f}, paper);
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 - .017f), h / 2, 0}, {.034f, h, .03f}, kit.mat.board, .002f);
        for (float y : {.02f, h - .02f}) f.box({0, y, 0}, {w, .04f, .03f}, kit.mat.board, .002f);
        for (int i = 1; i < nx; ++i) f.box({(float(i) / nx - .5f) * w, h / 2, 0}, {.011f, h - .05f, .016f}, kit.mat.board);
        for (int i = 1; i < ny; ++i) f.box({0, h * i / ny, 0}, {w - .05f, .011f, .016f}, kit.mat.board);
    }

    // Sliding glass with paper screens behind. One screen of each run stands open.
    void glass(Frame wall, Seed key, float w, float h, int rows) {
        auto f = sashes.local(wall.xf);
        int n = std::max(1, int(std::lround(w / 1.25f))), open = Rng(key).range_int(0, 2 * n - 1);
        for (int i = 0; i < n; ++i)
            add_recessed_window(kit, f.offset(((i + .5f) / n - .5f) * w, 0, -.02f), key.child("sash", i),
                                {.width = w / n, .height = h, .sash = Sash::Sliding, .columns = 1, .rows = rows, .recess = .05f, .casing = .03f, .header = Header::None, .cover = WindowCover::None, .frame = wood});
        for (int i = 0; i < 2 * n; ++i)
            if (i != open) shoji(f.as(kit.parts.interior).offset(((i + .5f) / (2 * n) - .5f) * w, .02f, i % 2 ? -.15f : -.18f), .5f * w / n + .02f, h - .04f);
    }

    Frame elevation(float y) const { return walls.facing({0, y, 0}, Y); }

    void street_front() {
        auto f = elevation(street), t = posts.local(f.xf);
        auto area = pentD > 0 ? roof_wall_area(pent.walls, WallSide::Front, floor) : roof_wall_area(roof, WallSide::Front, floor);
        float top = area.bounds().hi.y, edge = half - .15f;
        std::vector<float> columns{-half + .08f, half - .08f, entry - .85f, entry + .85f};
        area.holes.push_back(Rect2D::at(entry, floor, 1.56f, head - floor));
        int id = 0;
        for (Vec2 side : {Vec2{-edge, entry - .92f}, Vec2{entry + .92f, edge}}) {
            int n = std::max(1, int(std::ceil((side.y - side.x) / 3.2f)));
            float module = (side.y - side.x) / n, w = (module - .02f) * glazing, h = head - .02f - floor - .62f;
            for (int i = 0; i < n; ++i, ++id) {
                float x = side.x + (i + .5f) * module;
                if (i) columns.push_back(side.x + i * module);
                if (w < .6f) continue;
                area.holes.push_back(Rect2D::at(x, floor + .62f, w, h));
                // The lattice projects over a panelled skirt, so passers-by cannot see in.
                auto a = f.offset(x, floor + .62f, 0), g = lattice.local(a.xf), b = posts.local(a.xf);
                Seed key = kit.seed.child("bay", id);
                glass(a, key, w, h, 3);
                koshi(g.offset(0, 0, .2f), key, w, h, .049f, 3);
                for (float s : {-1.f, 1.f}) {
                    koshi(g.offset(s * (w / 2 - .01f), 0, .1f).local(Mat4::rotation_y(s * kHalfPi)), key.child("return", s > 0), .2f, h, .05f, 3);
                    b.box({s * (w / 2 - .08f), -.08f, .08f}, {.08f, .1f, .26f}, wood, .006f);
                }
                b.box({0, -.02f, .1f}, {w, .05f, .25f}, wood, .006f);
                b.box({0, h + .01f, .1f}, {w + .04f, .05f, .3f}, wood, .006f);
                if (id == 0) inuyarai(kit.group("Bamboo fender", fender).local(f.xf).offset(x, 0, 0), std::min(w, module) - .1f);
            }
        }
        clad(f, area, kit.seed.child("street wall"), head);
        for (float x : columns) t.beam({x, floor, -.02f}, {x, top - .1f, -.02f}, .14f, .14f, wood, Z, .006f);
        t.beam({-half, head + .06f, 0}, {half, head + .06f, 0}, .11f, .16f, wood, Y, .006f);
        float plate = std::min(head + .4f, top - .12f);
        t.beam({-half, plate, .02f}, {half, plate, .02f}, .14f, .16f, wood, Y, .006f);
        if (pentD > 0) {
            t.beam({-half - .1f, head + .4f, .56f}, {half + .1f, head + .4f, .56f}, .1f, .12f, wood, Y, .006f);
            for (float x : columns) t.beam({x, head + .3f, -.1f}, {x, head + .3f, .62f}, .09f, .12f, wood, Y, .006f);
        }
        entrance(f.offset(entry, floor, 0), 1.56f, head - floor);
    }

    // A pair of latticed sliding doors behind a split hemp curtain.
    void entrance(Frame wall, float w, float h) {
        auto f = kit.group("Entrance and noren", kit.parts.door).local(wall.xf);
        const MaterialId cloth_dye = kit.facade.drape && !kit.params.has("style") ? kit.facade.drape : hemp;
        kit.record(StructureKit::Fixture::Kind::Door, wall, {w, h});
        f.as(kit.parts.interior).box({0, h / 2, -.9f}, {w + .4f, h + .2f, .04f}, kit.mat.dark);
        for (float s : {-1.f, 1.f}) f.as(kit.parts.interior).box({s * w / 2, h / 2, -.48f}, {.04f, h + .1f, .84f}, kit.mat.dark);
        for (float y : {0.f, h}) f.as(kit.parts.interior).box({0, y, -.48f}, {w, .04f, .84f}, kit.mat.dark);
        for (int leaf : {0, 1}) {
            auto d = f.offset((leaf - .5f) * (w / 2 - .02f), 0, leaf ? -.12f : -.18f);
            float lw = w / 2 + .04f;
            koshi(d, kit.seed.child("door leaf", leaf), lw, h - .02f, .071f, 4);
            d.box({0, .2f, 0}, {lw - .08f, .36f, .02f}, wood, .004f);
            d.as(kit.parts.glass).offset(0, .16f + h / 2, -.02f).pane(lw - .08f, h - .44f, kit.mat.glass);
        }
        dressed(stones.local(wall.xf), kit.seed.child("doorstone"), {0, -.13f, .33f}, {1.5f, .24f, .52f}, granite, .03f, .012f);
        f.rod({-w / 2 - .02f, h - .09f, .1f}, {w / 2 + .02f, h - .09f, .1f}, .015f, bamboo, 10);
        for (int k = 0; k < 4; ++k) {
            Rng r(kit.seed.child("noren", k));
            float pw = w / 4, x0 = -w / 2 + k * pw, phase = r.uniform() * 6, sway = r.range(-.02f, .05f) + .1f * kit.env.wind_damage;
            auto cloth = [&](float u, float v, float lift) {
                return Vec3{x0 + .008f + u * (pw - .016f), h - .74f + v * .66f, .112f + lift + (1 - v) * (sway + .022f * std::sin(phase + 7 * u)) + .006f * std::sin(phase + 21 * u)};
            };
            f.add(make_grid(14, 10, cloth_dye, f.part, [&](float u, float v) { return cloth(u, v, 0); }));
            // A plain ring printed across each pair of panels.
            f.add(make_grid(20, 1, crest, f.part, [&](float u, float v) {
                float a = kPi * u + (k % 2 ? -kHalfPi : kHalfPi), rad = lerpf(.135f, .1f, v);
                return cloth(clampf((k % 2 ? 0 : 1) + rad * std::cos(a) / pw, 0, 1), .47f + rad * std::sin(a) / .66f, .003f);
            }));
        }
        auto lamp = f.offset(-w / 2 - .12f, 1.55f, .32f);
        lamp.box({0, .17f, 0}, {.2f, .025f, .2f}, wood, .005f);
        lamp.box({0, -.17f, 0}, {.17f, .02f, .17f}, wood, .005f);
        lamp.box({}, {.145f, .32f, .145f}, paper);
        for (float x : {-.075f, .075f})
            for (float z : {-.075f, .075f}) lamp.box({x, 0, z}, {.016f, .34f, .016f}, wood, .002f);
        lamp.box({0, .16f, -.2f}, {.03f, .03f, .3f}, wood, .004f);
    }

    // Splayed bamboo slats that keep dogs and splashing rain off the foot of the wall.
    void inuyarai(Frame f, float w) {
        constexpr float bend = 1.35f;
        auto curve = [](float v) { return Vec2{.24f + .3f * std::cos(v * bend), .8f * std::sin(v * bend) / std::sin(bend) - .04f}; }; // (out, up)
        int n = int(w / .052f);
        for (int i = 0; i < n; ++i) {
            Rng r(kit.seed.child("slat", i));
            float x = ((i + .5f) / n - .5f) * w, tone = r.range(-.8f, .7f), dy = r.range(-.012f, .012f);
            f.add(make_grid(3, 10, bamboo, f.part, [&](float u, float v) {
                float a = kPi * (1 - u);
                Vec2 q = curve(v);
                return Vec3{x + .024f * std::cos(a), q.y + dy, q.x + .018f * std::sin(a)};
            }), tone);
        }
        for (float v : {.22f, .55f, .88f}) f.box({0, curve(v).y - .01f, curve(v).x - .015f}, {w + .03f, .03f, .022f}, bamboo, .005f, -.6f);
        f.rod({-w / 2 - .02f, .78f, .31f}, {w / 2 + .02f, .78f, .31f}, .022f, bamboo, 10);
    }

    // Lattice bays either side of a glazed one with a low rail and a half-rolled reed blind.
    void upper_front() {
        auto f = elevation(upper), t = posts.local(f.xf);
        auto area = roof_wall_area(roof, WallSide::Front, pentD > 0 ? pent.walls.ridge_z - .1f : head + .45f);
        float base = area.bounds().lo.y, top = p.eave_height - .16f, h = std::min(1.14f, storey - 1.25f);
        int n = std::max(1, int(std::lround(p.width / 2.35f)));
        float module = (p.width - .16f) / n;
        for (int i = 0; i <= n; ++i) t.beam({(float(i) / n - .5f) * (p.width - .16f), base, -.02f}, {(float(i) / n - .5f) * (p.width - .16f), top, -.02f}, .13f, .13f, wood, Z, .006f);
        t.beam({-half, top - .03f, 0}, {half, top - .03f, 0}, .1f, .11f, wood, Y, .006f);
        for (int level = 1; level < levels; ++level) {
            float y = floor + level * storey + .95f;
            for (float at_y : {y - .05f, y + h + .05f}) t.beam({-half, at_y, 0}, {half, at_y, 0}, .1f, .11f, wood, Y, .006f);
            for (int i = 0; i < n; ++i) {
                float w = (module - .16f) * glazing;
                Rect2D r = Rect2D::at(((i + .5f) / n - .5f) * (p.width - .16f), y, w, h);
                if (w < .6f || h < .5f) continue;
                Seed key = kit.seed.child("upper bay", level * 40 + i);
                area.holes.push_back(r);
                auto a = f.offset(r.center().x, y, 0);
                glass(a, key, w, h, 3);
                if (n < 3 || i != n / 2) koshi(lattice.local(a.xf).offset(0, 0, .05f), key, w, h, .066f, 2);
                else balustrade(kit.group("Upper rail", railing).local(a.xf), key, w, h);
            }
        }
        clad(f, area, kit.seed.child("upper wall"), base);
    }

    void balustrade(Frame f, Seed key, float w, float h) {
        for (float y : {-.02f, .2f, .42f}) f.beam({-w / 2 - .1f, y, .24f}, {w / 2 + .1f, y, .24f}, .05f, y > .4f ? .06f : .035f, wood, Y);
        for (int i = 0; i <= 6; ++i) f.beam({(i / 6.f - .5f) * (w + .1f), -.04f, .24f}, {(i / 6.f - .5f) * (w + .1f), .42f, .24f}, .035f, .035f, wood, Z);
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 + .06f), -.03f, .12f}, {.05f, .05f, .26f}, wood, .004f);
        for (int i = 0; i < 26; ++i) {
            Rng q(key.child("reed", i));
            float z = .13f + q.range(-.004f, .004f), tone = q.range(-.9f, .8f), y = h - .02f - i * .0135f;
            f.rod({-w / 2 + .05f, y, z}, {w / 2 - .05f, y, z}, .0058f, bamboo, 5, tone);
        }
        f.rod({-w / 2 + .04f, h - .41f, .14f}, {w / 2 - .04f, h - .41f, .14f}, .045f, bamboo, 12);
        for (float x : {-.33f, 0.f, .33f}) f.box({x * w, h - .21f, .145f}, {.018f, .48f, .012f}, hemp);
    }

    // Party walls: boards to the girt, then plaster between studs up to the verge.
    void side(WallSide which) {
        float s = which == WallSide::Right ? 1 : -1, girt = p.eave_height - .91f, deep = (upper - back) / 2;
        Seed key = kit.seed.child("side", int(which));
        bool gable = p.roof_type == RoofType::Gable;
        auto f = wall_frame(walls.local(Mat4::translation(middle)), roof, which), t = posts.local(f.xf);
        auto area = roof_wall_area(roof, which, floor);
        clad(f, area, key, gable ? girt : 1e3f);
        for (int level = 1; level < levels; ++level) {
            float y = floor + level * storey;
            if (charred) t.beam({-deep - .02f, y - .11f, .02f}, {deep + .02f, y - .11f, .02f}, .06f, .1f, wood, Y);
            if (glazing < .3f || kit.shared(f)) continue;
            // A small slatted opening lights the stair.
            auto a = lattice.local(f.xf).offset(-s * .11f * p.depth, y + .37f, .02f);
            a.as(kit.parts.interior).box({0, .45f, .012f}, {1, .84f, .02f}, paper);
            koshi(a.offset(0, 0, .05f), key.child("stair", level), 1, .9f, .062f, 2);
        }
        if (gable) {
            auto rake = [&](float x) { return lerpf(roof.ridge_z, p.eave_height, std::abs(x) / deep) - .2f; };
            if (charred) t.beam({-deep - .02f, girt + .06f, .015f}, {deep + .02f, girt + .06f, .015f}, .08f, .15f, wood, Y);
            for (int k = -2; k <= 2; ++k) {
                float x = .392f * k * deep;
                if (charred) t.beam({x, girt + .12f, .02f}, {x, rake(x) + .07f, .02f}, .13f, .05f, wood, Z);
                t.beam({x, rake(x), -.2f}, {x, rake(x), .28f}, .15f, .19f, wood, Y, .006f);
            }
        }
        // Flanks of the street range under the pent roof, and of the rear wing.
        if (pentD > 0) clad(wall_frame(walls.local(pent.xf), pent.walls, which), roof_wall_area(pent.walls, which, floor), key.child("pent"), 1e3f);
        auto other = which == WallSide::Right ? WallSide::Left : WallSide::Right;
        if (wingD > 0) clad(wall_frame(walls.local(wing.xf), wing.walls, other), roof_wall_area(wing.walls, other, floor), key.child("wing"), 1e3f);
    }

    void rear() {
        auto f = walls.facing({0, back, 0}, -Y);
        auto area = roof_wall_area(roof, WallSide::Rear, wingD > 0 ? wing.walls.ridge_z - .4f : floor);
        int n = std::max(1, int(std::lround(p.width / 3.5f)));
        for (int level = 1; level < levels; ++level)
            for (int i = 0; i < n && glazing > .2f; ++i) {
                WindowSpec w{.width = 1.6f * std::sqrt(glazing), .height = std::min(1.1f, storey - 1.2f), .sash = Sash::Sliding, .columns = 1, .rows = 3, .recess = .04f, .casing = .09f, .cover = WindowCover::None, .frame = wood};
                float x = ((i + .5f) / n - .5f) * .9f * p.width, y = floor + level * storey + .89f;
                area.holes.push_back(window_opening(x, y, w).rect);
                auto a = sashes.local(f.xf).offset(x, y, 0);
                add_recessed_window(kit, a, kit.seed.child("rear window", level * 40 + i), w);
                a.as(kit.parts.interior).box({0, w.height / 2, -.15f}, {w.width, w.height, .01f}, paper);
            }
        // The garden side opens through glazed sliders onto a narrow veranda.
        auto g = walls.facing({0, -street, 0}, -Y);
        auto low = wingD > 0 ? roof_wall_area(wing.walls, WallSide::Front, floor) : WallArea{};
        float w = std::min(3.06f, p.width - 1.6f) * glazing, h = std::min(1.98f, storey - .75f);
        if (w > .8f) {
            (wingD > 0 ? low : area).holes.push_back(Rect2D::at(0, floor + .28f, w, h));
            auto a = g.offset(0, floor + .28f, 0), t = posts.local(a.xf);
            glass(a, kit.seed.child("garden doors"), w, h, 4);
            for (float y : {-.07f, h + .07f}) t.beam({-w / 2 - .1f, y, 0}, {w / 2 + .1f, y, 0}, .13f, .15f, wood, Y, .006f);
            for (float s : {-1.f, 1.f}) t.beam({s * (w / 2 + .05f), -.2f, 0}, {s * (w / 2 + .05f), h + .3f, 0}, .12f, .12f, wood, Z, .006f);
            for (int i = 0; i < 6; ++i) t.beam({-w / 2 - .12f, -.05f, .16f + i * .1f}, {w / 2 + .12f, -.05f, .16f + i * .1f}, .096f, .035f, kit.mat.board, Y);
            for (float x : {-.49f, 0.f, .49f}) t.beam({x * w, -floor - .4f, .62f}, {x * w, -.07f, .62f}, .09f, .09f, kit.mat.board, Z);
        }
        clad(f, area, kit.seed.child("rear wall"), 1e3f);
        clad(g, low, kit.seed.child("wing wall"), 1e3f);
    }

    // --- Site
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

    // Shoots over a lobed mound. Ones deeper inside close the gaps and stay darker.
    void mound(size_t group, Seed key, Vec3 c, Vec3 radii, int count, float size) {
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("shoot", i));
            Vec3 d = r.unit_sphere(), jitter = r.unit_sphere() * .45f;
            d = normalize(Vec3{d.x, d.y, std::abs(d.z) * 1.1f - .12f});
            float shell = (1 + .3f * gradient_noise(d * 2.1f + c)) * (1 - .5f * std::pow(r.uniform(), 2.f));
            sprout(group, r, c + d * radii * shell, d + jitter + Z * .25f, .5f + .5f * saturate(2 * shell - 1), size);
        }
    }

    void planting() {
        if (p.site_context <= .01f) return;
        float season = kit.env.season;
        bool autumn = season > .68f && season < .9f, bare = season < .15f || season >= .9f;
        MaterialId maple = autumn ? leaf(m, "maple_autumn", {.34f, .05f, .018f}, .5f, {.3f, .045f, .01f}) : leaf(m, "maple_leaf", {.052f, .115f, .025f}, .5f, {.06f, .15f, .015f});
        MaterialId cane = leaf(m, "bamboo_leaf", {.06f, .115f, .034f}, .5f, {.05f, .12f, .02f});
        MaterialId azalea = leaf(m, "clipped_azalea", {.03f, .062f, .02f}, .45f, {.02f, .05f, .01f});
        size_t leaves = shoot("Maple shoot", maple, maple, 0, bare ? 2 : 34, .3f, {.036f, .05f});
        size_t reeds = shoot("Bamboo shoot", cane, cane, 0, 30, .34f, {.016f, .12f});
        size_t clipped = shoot("Azalea shoot", azalea, azalea, 0, 70, .13f, {.012f, .024f});
        bool alive = kit.env.burn_severity < .6f;
        int id = 0;
        if (alive)
            for (Vec3 q : {Vec3{-half - .45f, street + .25f, .34f}, {-half + .95f, street + .6f, .3f}, {half + .45f, street + .4f, .3f}, {-half + .9f, -street - .9f, .42f}, {half - .6f, -street - .8f, .38f}})
                mound(clipped, kit.seed.child("azalea", id++), {q.x, q.y, 0}, Vec3{1.15f, 1, .85f} * q.z, 330, 1.1f);
        // A slender maple at the street corner.
        auto a = kit.group("Stems and pots", plants);
        MaterialId bark = mat_id(B::PonderosaBarkFissure);
        Vec3 root{-half - .48f, street + .8f, -.1f};
        for (int i = 0; i < 9; ++i) {
            Rng r(kit.seed.child("maple limb", i));
            float ang = i * 2.4f, reach = r.range(.4f, .78f), top = r.range(1.7f, 2.65f), scale = r.range(.8f, 1.15f), split = r.range(.7f, 1.2f);
            Vec3 out{std::cos(ang), std::sin(ang), 0}, fork = root + out * .06f + Z * split;
            Vec3 bend = fork + out * (.5f * reach) + Z * (.7f * (top - fork.z)), tip = root + out * reach + Z * top;
            a.rod(root, fork, .03f, bark, 8, 0, .67f);
            a.rod(fork, bend, .018f, bark, 7, 0, .6f);
            a.rod(bend, tip, .011f, bark, 6, 0, .4f);
            if (!alive) continue;
            mound(leaves, kit.seed.child("maple cloud", i), tip - Z * .08f, {.36f * scale, .36f * scale, .2f}, bare ? 6 : 38, .9f);
            mound(leaves, kit.seed.child("maple cloud", 50 + i), bend, {.3f * scale, .3f * scale, .16f}, bare ? 4 : 24, .85f);
        }
        // Potted bamboo on the doorstep.
        for (Vec3 q : {Vec3{1.02f - entry, street + .47f, .9f}, {-1.1f - entry, street + .45f, .75f}, {-1.42f - entry, street + .67f, .55f}}) {
            Vec3 c{q.x, q.y, 0};
            float s = q.z;
            MaterialId glaze = id % 2 ? kit.mat.roof : granite;
            a.rod(c, c + Z * (.3f * s), .13f * s, glaze, 24, 0, 1.3f);
            a.rod(c + Z * (.27f * s), c + Z * (.305f * s), .185f * s, glaze, 24);
            a.rod(c + Z * (.3f * s), c + Z * (.312f * s), .155f * s, mat_id(B::DampSoil), 18);
            for (int i = 0; i < 9; ++i) {
                Rng r(kit.seed.child("cane", id * 20 + i));
                Vec2 d = r.disk();
                Vec3 foot = c + Vec3{d.x * .1f, d.y * .1f, .3f * s}, tip = foot + Vec3{d.x * .22f, d.y * .22f, r.range(.6f, 1.25f) * s};
                a.rod(foot, tip, .0065f, cane, 6, 0, .5f);
                for (int k = 0; alive && k < 4; ++k) {
                    Vec3 way = r.unit_sphere();
                    sprout(reeds, r, lerp(foot, tip, .4f + .2f * k), way + Z * .6f, 1, .8f * s);
                }
            }
            ++id;
        }
    }

    void ground() {
        Rect2D house{{-half, -street}, {half, street}};
        // Hewn granite sill set on the ground, broken into long pieces.
        for (auto which : kWallSides) {
            RoofSpec box{.width = p.width, .depth = p.depth};
            auto f = wall_frame(stones, box, which);
            float len = int(which) % 2 ? p.depth : p.width;
            int n = std::max(1, int(len / 1.15f));
            for (int i = 0; i < n; ++i) dressed(f, kit.seed.child("sill", int(which) * 40 + i), {((i + .5f) / n - .5f) * len, floor / 2 - .15f, -.08f}, {len / n - .008f, floor + .34f, .24f}, granite, .018f, .009f);
        }
        add_foundation_skirt(kit, house, -.08f, .9f, .01f, granite);
        add_flatten_cutout(kit.asset, house, 0, .8f, lerpf(1.2f, 3.2f, p.site_context));
        add_feathered_apron(kit, house, {.cover = ApronCover::Gravel, .margin = .9f, .cell = .07f, .grass = .4f});
        if (p.site_context > .01f) {
            // Long granite setts in broken courses along the street edge.
            auto a = kit.group("Granite setts", court);
            int rows = std::max(1, int(std::lround(4 * p.site_context)));
            for (int j = 0; j < rows; ++j) {
                Rng r(kit.seed.child("sett row", j));
                float x = -half - .8f - r.range(0, .3f);
                for (int i = 0; x < half + .75f; ++i) {
                    float w = r.range(.55f, 1.15f), z = r.range(-.005f, .006f);
                    dressed(a, kit.seed.child("sett", j * 80 + i), {x + w / 2, street + 1.17f + j * .365f, z - .06f}, {w - .012f, .353f, .2f}, granite, .012f, .006f);
                    x += w;
                }
            }
            dressed(a, kit.seed.child("approach"), {-entry, street + .77f, -.05f}, {1.3f, .42f, .2f}, granite, .02f, .012f);
            add_flatten_cutout(kit.asset, {{-half - 1, street}, {half + 1, street + 1 + .37f * rows}}, 0, .3f, 3);
        }
        auto& t = kit.asset.terrain_hint;
        t.preferred_target_z = .57f * p.eave_height;
        t.preferred_camera_dist = 1.44f * std::max(p.width, p.depth);
        t.patch_radius = 24 + 2 * p.depth;
        t.accent_radius = 10 + p.depth;
        t.ground_material = t.accent_material = mat_id(B::MossLichen);
        t.grass_density = 26;
        t.slope_deg = 1;
        t.relief_amplitude = .35f;
    }

    bool build() {
        repaint(m, kit.mat.timber, m.get(wood).reflectance.to_linear_srgb(), .19f);
        repaint(m, kit.mat.board, {.125f, .078f, .046f}, .32f);
        repaint(m, kit.mat.concrete, {.27f, .262f, .24f}, .3f);
        repaint(m, kit.mat.flashing, {.105f, .075f, .05f}, .2f);
        repaint(m, kit.mat.plaster, {.27f, .2f, .12f}, .45f);
        roofs();
        street_front();
        if (levels > 1) upper_front();
        side(WallSide::Left);
        side(WallSide::Right);
        rear();
        planting();
        ground();
        dress_facade(kit, {.sheltered = pentD > 0, .front_eave = head + .3f, .front = street, .plain_front = false});
        return kit.finish(420 * p.width * p.depth * p.stories);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "japanese_machiya_house";
    out.category = "building.residential";
    auto p = StructureParams::from_asset_params(
        in, {.width = 7, .depth = 10.45f, .stories = 2, .eave_height = 5.46f, .roof_pitch_deg = 24.7f, .wing_ratio = .167f, .porch_depth = .8f, .foundation_height = .2f,
             .wall_material = "charred_sugi", .roof_material = "smoked_kawara", .trim_material = "oxidized_copper", .window_ratio = .42f},
        {.width = {5, 30}, .depth = {5, 40}, .stories = {1, 5}, .eave_height = {2.7f, 18}});
    MaterialKit native(out);
    finish(native, B::DarkPaintedWood, "charred_sugi", {.018f, .0155f, .0145f}, .035f, .72f, D::WoodGrain, .3f, 30);
    finish(native, B::CastConcrete, "smoked_kawara", {.088f, .093f, .10f}, .115f, .47f, D::BrickMasonry, .09f, 26);
    finish(native, B::GalvanizedSteel, "oxidized_copper", {.105f, .075f, .05f}, .2f, .5f, D::CorrugatedMetal, .05f, 40);
    p.native_door = .543f;
    StructureKit kit(out, p, seed, env);
    Machiya house{.kit = kit, .charred = p.wall_material == "charred_sugi", .tiled = p.roof_material == "smoked_kawara"};
    // The main range is shallower than the plot, so a pitch keeps its angle and a given ridge its height.
    house.roof.depth = house.upper - house.back;
    if (!p.has("ridge_height") && house.roof.type != RoofType::Parapet) house.roof.ridge_z = p.eave_height + (p.ridge_height - p.eave_height) * house.roof.depth / p.depth;
    return house.build();
}
} // namespace

SIERRA_DEFINE_ASSET("japanese_machiya_house", "building.residential",
                    "Kyoto machiya with charred cedar walls, koshi lattice bays, smoked kawara roofs and a hemp noren", generate)
