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
constexpr std::array<Vec3, 4> kOut{Y, X, -Y, -X}; // indexed by WallSide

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

// A room block of hand-moulded adobe: battered, round at every arris, with a rolled parapet.
struct Mass {
    Vec2 at, half;
    float z0, deck, top;
    float corner = .3f, parapet = .4f, crest = .13f, batter = .024f, ease = .075f, step = .16f;
    std::array<std::vector<Opening>, 4> holes{}; // by WallSide, in surface coordinates
    std::vector<Vec3> spouts{};                  // {side, x, height} of the roof drains
    float length(int side) const { return side % 2 ? half.y : half.x; }
    Frame face(Frame f, int side) const {
        return f.facing({at.x + kOut[side].x * half.x, at.y + kOut[side].y * half.y, 0}, kOut[side]);
    }
};

struct Pueblo {
    StructureKit& kit;
    bool earthen, chimney;
    const StructureParams& p = kit.params;
    MaterialKit& m = kit.materials;

    MaterialId pine = kit.mat.timber, clay = earthen ? kit.mat.wall : finish(m, B::LimeMortar, "yard_adobe", {.36f, .212f, .118f}, .5f, .94f, D::StuccoTrowel, .07f, 13);
    MaterialId earth = p.roof_material == "roof_earth" ? kit.mat.roof : finish(m, B::SierraSoil, "porch_earth", {.20f, .152f, .108f}, .33f, .95f, D::SoilGravel, .3f, 34);
    MaterialId slab = finish(m, B::CastConcrete, "red_flagstone", {.27f, .155f, .105f}, .32f, .83f, D::BrickMasonry, .16f, 20);
    MaterialId pod = finish(m, B::DarkPaintedWood, "dried_chile", {.19f, .014f, .009f}, .42f, .32f, D::None, 0, 1);
    PartId ladders = kit.asset.register_part("Pole ladders", "building.ladder");
    PartId oven = kit.asset.register_part("Horno", "structure.oven");
    PartId chile = kit.asset.register_part("Chile ristras", "building.decoration");
    PartId court = kit.asset.register_part("Flagstone", "ground.paving");
    PartId plants = kit.asset.register_part("Yucca and sage", "vegetation.shrub");
    Frame walls = kit.group("Adobe walls", kit.parts.wall), logs = kit.group("Vigas and lintels", kit.parts.frame), joinery = kit.group("Joinery", kit.parts.trim);

    // Plan: a long hall behind a corner room and log portal, stepping back to a terraced upper room.
    bool level = p.roof_type == RoofType::Parapet || p.roof_type == RoofType::Flat;
    float floor = p.foundation_height, storey = (p.eave_height - floor) / p.stories;
    int levels = std::max(1, int(std::lround(p.stories)));
    bool terraced = level && levels > 1 && p.width > 7;
    float curb = level ? std::max(p.ridge_height - p.eave_height, .14f) : .35f, front = p.depth / 2 - p.porch_depth;
    float bayW = p.porch_depth > 0 && p.wing_ratio * p.width > 2 ? p.wing_ratio * p.width : 0, side_yard = p.width > 9 ? 1.9f : .2f;
    float portalW = p.porch_depth > 1 ? p.width - bayW - side_yard : 0, portalX = -p.width / 2 + side_yard + portalW / 2;

    Mass block(Vec2 at, Vec2 half, float z0, float deck) const { return {.at = at, .half = half, .z0 = z0, .deck = deck, .top = deck + curb}; }
    float hall_deck = terraced ? floor + (levels - 1) * storey + .25f : p.eave_height;
    Mass hall = block({0, -p.porch_depth / 2}, {p.width / 2, (p.depth - p.porch_depth) / 2}, -.6f, hall_deck);
    Mass upper = block({.11f * p.width, hall.at.y - .26f * hall.half.y}, {.24f * p.width, .71f * hall.half.y}, hall_deck - .3f, p.eave_height);
    Mass loft = block({-.35f * p.width, hall.at.y - .5f * hall.half.y}, {.145f * p.width, .47f * hall.half.y}, hall_deck - .3f, hall_deck + 1);
    Mass bay = block({(p.width - bayW) / 2 + .1f, front + p.porch_depth / 2 - .65f}, {bayW / 2, p.porch_depth / 2 + .65f}, -.6f, std::min(hall_deck, floor + storey) - .35f);

    void log(Frame f, Seed key, Vec3 a, Vec3 b, float radius) { f.weathered_timber(key, a, b, Vec2(radius), pine, true, .006f * length(b - a)); }

    static std::vector<float> lines(std::vector<float> keys, float step) {
        std::sort(keys.begin(), keys.end());
        std::vector<float> out{keys.front()};
        for (float k : keys) {
            float from = out.back(), gap = k - from;
            if (gap < .003f) continue;
            int n = std::max(1, int(std::ceil(gap / step)));
            for (int i = 1; i <= n; ++i) out.push_back(from + gap * i / n);
        }
        return out;
    }

    // One continuous mud coat around all four sides, over the parapet and into the reveals of the openings.
    void mould(Frame f, const Mass& b) {
        struct Column {
            int side;
            float x;
            Vec2 p, n;
        };
        const Vec3 phase = kit.phase;
        std::vector<Column> columns;
        std::vector<float> keys{b.z0, b.top};
        auto around = [&](std::vector<float>& list, float lo, float hi) {
            list.insert(list.end(), {lo, hi});
            for (float e : {.12f, .45f, 1.f}) list.insert(list.end(), {lo - e * b.ease, hi + e * b.ease});
        };
        for (auto& side : b.holes)
            for (auto& o : side) around(keys, o.rect.lo.y, o.rect.hi.y);
        auto rows = lines(keys, b.step);
        for (int side : {0, 3, 2, 1}) { // counterclockwise in plan
            float end = b.length(side) - b.corner, away = b.length(side + 1);
            keys = {-end, end};
            for (auto& o : b.holes[side]) around(keys, o.rect.lo.x, o.rect.hi.x);
            Vec2 n{kOut[side].x, kOut[side].y}, along{-n.y, n.x};
            for (float x : lines(keys, b.step)) columns.push_back({side, x, n * away + along * x, n});
            for (int i = 1, arc = b.corner > .1f ? 6 : 2; i < arc; ++i) {
                Vec2 d = n * std::cos(kHalfPi * i / arc) + along * std::sin(kHalfPi * i / arc);
                columns.push_back({-1, 0, n * (away - b.corner) + along * end + d * b.corner, d});
            }
        }
        auto surface = [&](const Column& c, float z, float inset) {
            float depth = inset + b.batter * std::max(0.f, z - std::max(0.f, b.z0));
            for (size_t i = 0; b.ease > 0 && c.side >= 0 && i < b.holes[c.side].size(); ++i) {
                auto& r = b.holes[c.side][i].rect;
                float dx = std::max({r.lo.x - c.x, c.x - r.hi.x, 0.f}), dy = std::max({r.lo.y - z, z - r.hi.y, 0.f}), d = 1 - std::hypot(dx, dy) / b.ease;
                if (d > 0) depth += b.ease * (1 - std::sqrt(1 - d * d));
            }
            Vec2 q = c.p - c.n * depth, lim = b.half - Vec2(depth);
            if (c.side < 0 && depth > b.corner) q = {std::copysign(lim.x, q.x), std::copysign(lim.y, q.y)};
            Vec3 at{b.at.x + clampf(q.x, -lim.x, lim.x), b.at.y + clampf(q.y, -lim.y, lim.y), z}, s = at + phase;
            if (b.parapet > 0) at.z += .06f * smoothstep(b.top - 1, b.top, z) * gradient_noise(s * .7f);
            return at + Vec3{c.n.x, c.n.y, 0} * (.024f * (1.5f * gradient_noise(s * .8f) + .7f * gradient_noise(s * 2.7f) + .3f * gradient_noise(s * 8)));
        };
        Mesh mesh;
        mesh.default_material = clay;
        mesh.default_part = f.part;
        const auto& spectrum = m.get(clay).reflectance;
        Vec3 base = spectrum.to_linear_srgb();
        // Rain splash at the foot, runs below sills and spouts, and dirt washed off the parapet.
        auto vertex = [&](Vec3 q, int side, float x) {
            float run = 0, wet = 0, streak = smoothstep(-.35f, .4f, gradient_noise(q * Vec3{7, 7, .6f} + phase));
            for (size_t i = 0; side >= 0 && i < b.holes[side].size(); ++i) {
                auto& r = b.holes[side][i].rect;
                float edge = std::min(std::abs(x - r.lo.x), std::abs(x - r.hi.x));
                if (q.z < r.lo.y) run = std::max(run, .75f * (1 - smoothstep(.03f, .22f, edge)) * std::exp(-1.3f * (r.lo.y - q.z)));
            }
            for (Vec3 d : b.spouts)
                if (int(d.x) == side && q.z < d.z) {
                    float w = (x - d.y) / (.12f + .05f * (d.z - q.z));
                    wet = std::max(wet, std::exp(-w * w - .3f * (d.z - q.z)));
                }
            float splash = std::exp(-3.2f * std::max(0.f, q.z)) * (.75f + .5f * streak), dirt = std::exp(-1.7f * std::max(0.f, b.top - q.z)) * streak;
            Vec3 c = base * (1 + .3f * fbm(q * .75f + phase, 4) + .2f * fbm(q * 2.6f + phase, 3));
            c = lerp(c, base * Vec3{.3f, .27f, .25f}, saturate(kit.wear * (1.6f * run * (.4f + .8f * streak) + 2 * wet * (.6f + .5f * streak) + .95f * dirt)));
            c = lerp(c, Vec3{.135f, .098f, .064f}, saturate(1.05f * kit.wear * splash));
            SurfaceAttrs a;
            a.moisture = .25f * splash * kit.env.moisture;
            mesh.positions.push_back(q);
            mesh.uvs.push_back({x, q.z});
            mesh.attrs.push_back(a);
            mesh.vertex_albedo.push_back({c, spectrum.nir_850nm() * luminance(c) / luminance(base)});
        };
        std::vector<Vec2> levels; // (height, inset)
        for (float z : rows) levels.push_back({z, 0});
        for (int i = 1; i <= 7; ++i) levels.push_back({b.top + b.crest * std::sin(kPi * i / 7), .5f * b.parapet * (1 - std::cos(kPi * i / 7))});
        levels.push_back({b.top - .5f, b.parapet});
        uint32_t n = columns.size();
        for (Vec2 row : levels)
            for (auto& c : columns) vertex(surface(c, row.x, row.y), c.side, c.x);
        for (uint32_t j = 0; j + 1 < levels.size(); ++j)
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t k = (i + 1) % n, a = j * n + i, d = j * n + k;
                int side = columns[i].side == columns[k].side && j + 1 < rows.size() ? columns[i].side : -1;
                Vec2 mid{(columns[i].x + columns[k].x) / 2, (levels[j].x + levels[j + 1].x) / 2};
                if (side >= 0 && std::any_of(b.holes[side].begin(), b.holes[side].end(), [&](auto& o) { return o.rect.contains(mid); })) continue;
                mesh.indices.insert(mesh.indices.end(), {a, d, d + n, a, d + n, a + n});
            }
        for (int side = 0; side < 4; ++side)
            for (auto& o : b.holes[side]) {
                Vec2 nrm{kOut[side].x, kOut[side].y}, along{-nrm.y, nrm.x};
                auto ring = rect_polygon(o.rect);
                for (int i = 0; i < 4; ++i) {
                    uint32_t v = mesh.positions.size();
                    for (float back : {0.f, .34f})
                        for (Vec2 q : {ring[i], ring[(i + 1) % 4]}) vertex(surface({side, q.x, nrm * b.length(side + 1) + along * q.x, nrm}, q.y, 0) - kOut[side] * back, side, q.x);
                    mesh.indices.insert(mesh.indices.end(), {v, v + 1, v + 3, v, v + 3, v + 2});
                }
            }
        f.add(mesh);
    }

    // A whole block with its deck, drains, lintels and joinery. Other finishes and pitched roofs use the shared assemblies.
    void raise(Mass b, const char* name, bool main) {
        Seed key = kit.seed.child(name);
        for (int side = 0; side < 4; ++side) {
            auto f = b.face(walls, side);
            float half = b.length(side) - b.corner - .06f;
            b.holes[side] = arrange_openings(kit, f, WallArea::rectangle({{-half, b.z0}, {half, b.deck - .32f}}), std::move(b.holes[side]));
            if (kit.shared(f)) std::erase_if(b.spouts, [&](Vec3 s) { return int(s.x) == side; });
        }
        for (auto& side : b.holes)
            for (auto& o : side) {
                o.window.casing = o.door.casing = 0;
                o.window.header = o.door.header = Header::None;
            }
        auto deck = kit.group(name, kit.parts.roof).offset(b.at.x, b.at.y, 0);
        RoofSurface surface;
        if (earthen && level) {
            for (int side = 0; side < 4; ++side) std::erase_if(b.holes[side], [&](const Opening& o) {
                return std::max(std::abs(o.rect.lo.x), std::abs(o.rect.hi.x)) > b.length(side) - b.corner - .05f || o.rect.hi.y > b.deck - .3f;
            });
            mould(walls, b);
            // Rolled roofing under a skim of windblown earth, dished towards the drains.
            Vec2 half = b.half - Vec2(.75f * b.parapet);
            surface = {[=, deck = b.deck](float, float) { return deck; }, [](float, float) { return Z; }, {half * -1 + Vec2(.15f), half - Vec2(.15f)}};
            deck.add(make_grid(24, 18, kit.mat.roof, deck.part, [&](float u, float v) {
                Vec3 q{(2 * u - 1) * half.x, (2 * v - 1) * half.y, b.deck - .03f};
                float rim = std::min({u, 1 - u, v, 1 - v});
                q.z += .04f * fbm(q * .9f + kit.phase, 3) + .06f * (1 - smoothstep(0, .12f, rim));
                return q;
            }));
            for (size_t i = 0; i < b.spouts.size(); ++i) canale(b.face(logs, int(b.spouts[i].x)).offset(b.spouts[i].y, b.spouts[i].z, 0), key.child("canale", i));
            for (int side = 0; side < 4; ++side)
                for (size_t i = 0; i < b.holes[side].size(); ++i) {
                    auto& o = b.holes[side][i];
                    float w = o.rect.size().x, h = o.rect.size().y, lean = b.batter * (o.rect.lo.y - std::max(0.f, b.z0));
                    Seed id = key.child("opening", side * 16 + i);
                    Rng r(id);
                    float lap = r.range(.2f, .29f), tilt = r.range(-.012f, .012f);
                    auto head = b.face(logs, side).offset(o.rect.center().x, o.rect.lo.y, -lean), leaf = joinery.local(head.xf).offset(0, 0, -.2f);
                    head.weathered_timber(id.child("lintel"), {-w / 2 - lap, h + .07f - tilt, -.06f}, {w / 2 + lap, h + .07f + tilt, -.06f}, {.1f, .095f}, pine);
                    if (o.kind == Opening::Kind::Shop) add_shopfront(kit, head.offset(0, 0, -.04f), id, o.shop);
                    if (o.kind == Opening::Kind::Door) {
                        add_door_assembly(kit, leaf, id, o.door);
                        if (kit.street(leaf) && kit.params.door_kind && *kit.params.door_kind != DoorKind::Plank) continue;
                        for (float y : {.34f, h - .44f}) { // hand-forged strap hinges
                            leaf.box({0, y, -.01f}, {.8f * w, .055f, .012f}, kit.mat.dark, .003f);
                            for (int k = -2; k <= 2; ++k) leaf.rod({.16f * w * k, y, -.01f}, {.16f * w * k, y, .004f}, .011f, kit.mat.dark, 7);
                        }
                    }
                    if (o.kind == Opening::Kind::Window) {
                        o.window.recess = .03f;
                        add_recessed_window(kit, leaf, id, o.window);
                        head.beam({-w / 2 - .05f, .02f, -.13f}, {w / 2 + .05f, .02f, -.13f}, .3f, .06f, pine, Y, .006f);
                    }
                }
        } else {
            RoofSpec s = RoofSpec::from(p);
            if (!main || level) s.type = p.roof_type == RoofType::Flat ? RoofType::Flat : RoofType::Parapet, s.eave_z = b.deck, s.ridge_z = b.top;
            if (!main && !level) s.covering = Covering::Smooth, s.material = earth; // only the hall takes the pitched covering
            if (s.covering == Covering::Smooth) s.covering = Covering::Membrane;
            s.width = 2 * b.half.x, s.depth = 2 * b.half.y;
            for (int side = 0; side < 4; ++side)
                add_wall(kit, wall_frame(walls.offset(b.at.x, b.at.y, 0), s, WallSide(side)), key.child("wall", side), roof_wall_area(s, WallSide(side), b.z0), {}, b.holes[side]);
            surface = add_roof_envelope(kit, deck, s, key);
        }
        if (!main) return;
        float x = -.7f * b.half.x, y = -.85f * b.half.y;
        if (chimney) {
            surface.bounds.lo.y = std::min(y + .7f, surface.bounds.hi.y - 1);
            flue({b.at.x + x, b.at.y + y}, surface.z(x, y));
        }
        scatter_roof_clutter(kit, deck, surface, kit.seed.child("clutter"));
    }

    // Hollowed half-log with a tin lining, pitched to throw water clear of the wall.
    void canale(Frame f, Seed key) {
        auto d = f.local(Mat4::rotation_x(.09f));
        d.beam({0, -.05f, -.45f}, {0, -.05f, .62f}, .24f, .05f, pine, Y, .008f, Rng(key).range(-.5f, .4f));
        for (float s : {-1.f, 1.f}) d.beam({s * .1f, .035f, -.45f}, {s * .1f, .035f, .64f}, .05f, .13f, pine, Y, .008f, -.2f);
        d.as(kit.parts.drainage).box({0, -.02f, .1f}, {.15f, .006f, 1.07f}, kit.mat.flashing);
        d.as(kit.parts.drainage).box({0, -.06f, .636f}, {.15f, .085f, .005f}, kit.mat.flashing);
    }

    // Logs run out through the wall. Lengths and heights vary as cut in the forest.
    void vigas(const Mass& b, int side, float reach, Vec2 skip = {9e3f, 9e3f}) {
        float half = b.length(side) - .4f;
        int n = int(std::lround(2 * half / .78f));
        Seed key = kit.seed.child("vigas", side).child(uint64_t(b.deck * 100 + b.half.x));
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("viga", i));
            float x = ((i + .5f) / n - .5f) * 2 * half + r.range(-.035f, .035f), out = reach * r.range(.84f, 1.14f), y = b.deck - .43f + r.range(-.02f, .02f);
            float droop = r.range(-.02f, .012f), radius = r.range(.085f, .112f);
            if (x < skip.x || x > skip.y) log(b.face(logs, side), key.child("log", i), {x, y, -.5f}, {x, y + droop, out}, radius);
        }
    }

    std::vector<float> bays(float length, float scale = 1) const {
        int n = std::clamp(int(std::lround(scale * p.window_ratio * length * storey / 1.09f)), p.window_ratio > 0 ? 1 : 0, std::max(0, int((length - .6f) / 1.7f)));
        std::vector<float> x;
        for (int i = 0; i < n; ++i) x.push_back(((i + .5f) / n - .5f) * length);
        return x;
    }

    void openings() {
        WindowSpec sash{.width = .98f, .height = std::min(1.12f, storey - 1.5f), .sash = Sash::Casement, .columns = 1, .rows = 3};
        DoorSpec plank{.width = 1, .height = std::min(2.1f, storey - .45f), .leaf = DoorLeaf::Plank};
        auto glaze = [&](Mass& b, int side, float base, float sill) {
            for (float x : bays(2 * b.length(side))) b.holes[side].push_back(window_opening(x, base + sill, sash));
        };
        float in_portal = -portalX;
        for (int l = 0; l < (terraced ? levels - 1 : levels); ++l) {
            float base = floor + l * storey;
            for (int side : {1, 2, 3}) glaze(hall, side, base, .92f);
            if (l) glaze(hall, 0, base, .92f);
        }
        // The garden door replaces the middle window at the back.
        auto& rear = hall.holes[2];
        if (rear.size() > 1) rear[1] = door_opening(rear[1].rect.center().x, floor, plank);
        auto& face = hall.holes[0];
        face.push_back(door_opening(portalW > 0 ? in_portal - .2f : 0, floor, plank));
        for (float x : {in_portal - 1.95f, in_portal + 1.5f, p.width / 2 - .5f * side_yard - .55f})
            if (p.window_ratio > 0 && std::abs(x) < p.width / 2 - .8f && x > -p.width / 2 + bayW + .6f) face.push_back(window_opening(x, floor + .92f, sash));
        std::erase_if(face, [&](auto& o) { // keep piers between neighbours when the front is short
            return std::any_of(face.begin(), face.end(), [&](auto& q) { return &q < &o && std::abs(q.rect.center().x - o.rect.center().x) < 1.3f && std::abs(q.rect.lo.y - o.rect.lo.y) < 1.5f; });
        });
        if (bayW > 0) {
            for (int side : {0, 1, 3}) {
                float x = side == 0 ? 0 : side == 1 ? .25f * bay.half.y : -.55f * bay.half.y;
                if (p.window_ratio > 0) bay.holes[side].push_back(window_opening(x, floor + .85f, sash));
            }
            bay.spouts = {{0, -bay.half.x + .55f, bay.deck}, {1, -.5f * bay.half.y, bay.deck}};
        }
        float x = hall.half.x - .7f, y = hall.half.y - .7f;
        hall.spouts = {{0, x + .1f, hall.deck}, {2, x, hall.deck}, {2, -x, hall.deck}, {3, y, hall.deck}, {1, -y, hall.deck}};
        if (!terraced) return;
        float base = hall_deck + .1f;
        for (int side : {1, 2, 3}) glaze(upper, side, base, .85f);
        upper.holes[0] = {door_opening(.58f * upper.half.x, base, plank)};
        if (p.window_ratio > 0) upper.holes[0].push_back(window_opening(-.27f * upper.half.x, base + .85f, sash));
        upper.spouts = {{0, .16f * upper.half.x, upper.deck}, {2, -.07f * upper.half.x, upper.deck}, {3, .8f * upper.half.y, upper.deck}};
        loft.spouts = {{2, -.17f * loft.half.x, loft.deck}};
        if (p.window_ratio > 0) loft.holes[3].push_back(window_opening(0, hall_deck + .3f, {.width = .85f, .height = .6f, .sash = Sash::Casement, .columns = 1, .rows = 2}));
    }

    void flue(Vec2 at, float seat) {
        Mass b{.at = at, .half = {.34f, .34f}, .z0 = seat - .5f, .deck = seat, .top = seat + 1.2f, .corner = .16f, .parapet = .13f, .crest = .05f, .batter = 0, .ease = 0, .step = .1f};
        auto f = kit.group("Kiva chimney", kit.parts.chimney);
        mould(f, b);
        auto pots = kit.group("Chimney pots", kit.parts.chimney);
        pots.box({at.x, at.y, b.top - .2f}, {.48f, .48f, .04f}, kit.mat.dark);
        for (float s : {-1.f, 1.f}) {
            pots.offset(at.x + s * .11f, at.y, b.top - .1f).add(geom_ops::make_hollow_cylinder(.065f, .085f, .27f, 16, 1, slab, pots.part));
            pots.rod({at.x + s * .11f, at.y, b.top}, {at.x + s * .11f, at.y, b.top + .1f}, .066f, kit.mat.dark, 12);
        }
    }

    // Peeled posts with saddle corbels carry a round beam and the ends of the porch vigas.
    void portal() {
        if (portalW < 2) return;
        auto a = logs.offset(portalX, front, 0);
        float half = portalW / 2 - .22f, depth = p.porch_depth - .15f, head = std::min(floor + 2.42f, hall_deck - .85f);
        int posts = std::max(2, int(std::lround(half * 2 / 1.9f)) + 1);
        for (int i = 0; i < posts; ++i) {
            float x = -half + .1f + i * (2 * half - .2f) / (posts - 1);
            log(a, kit.seed.child("post", i), {x, depth, -.3f}, {x, depth, head - .27f}, .115f);
            constexpr std::array<Vec2, 10> cut{{{-.52f, .24f}, {-.52f, .15f}, {-.40f, .13f}, {-.31f, .05f}, {-.16f, .01f}, {.16f, .01f}, {.31f, .05f}, {.40f, .13f}, {.52f, .15f}, {.52f, .24f}}};
            auto saddle = a.offset(x, depth, head - .27f);
            for (int k = 0; k < 9; ++k) {
                Vec2 s = cut[k], t = cut[k + 1];
                for (float y : {-.1f, .1f}) {
                    Vec3 u{s.x, y, s.y}, v{t.x, y, t.y}, w{t.x, y, .24f}, z{s.x, y, .24f};
                    if (t.x > s.x && y > 0) saddle.poly({v, u, z, w}, pine);
                    if (t.x > s.x && y < 0) saddle.poly({u, v, w, z}, pine);
                }
                saddle.poly({{s.x, .1f, s.y}, {t.x, .1f, t.y}, {t.x, -.1f, t.y}, {s.x, -.1f, s.y}}, pine);
            }
        }
        log(a, kit.seed.child("porch beam"), {-half - .32f, depth, head + .08f}, {half + .1f, depth, head + .08f}, .12f);
        int n = std::max(3, int(half / .33f));
        for (int i = 0; i < n; ++i) {
            Rng r(kit.seed.child("porch viga", i));
            float x = -half + .1f + i * (2 * half - .3f) / (n - 1), radius = r.range(.075f, .095f), out = depth + r.range(.36f, .52f);
            log(a, kit.seed.child("porch log", i), {x, -.35f, head + .31f}, {x, out, head + .285f}, radius);
        }
        // Peeled latillas laid close across the vigas, then a mud roof with a soft edge.
        for (int i = 0; .058f * i < p.porch_depth + .1f; ++i) {
            Rng r(kit.seed.child("latilla", i));
            float y = -.05f + i * .058f, radius = r.range(.022f, .03f), x = r.range(-.05f, .05f), tone = r.range(-.6f, .5f);
            a.rod({-half - .15f + x, y, head + .42f}, {half + .05f, y, head + .42f}, radius, pine, 6, tone);
        }
        Mass edge{.at = {portalX, front + p.porch_depth / 2 - .05f}, .half = {half + .22f, p.porch_depth / 2 + .07f}, .z0 = head + .44f, .deck = head + .69f, .top = head + .74f,
                  .corner = .2f, .parapet = .3f, .crest = .06f, .batter = 0, .ease = 0};
        mould(kit.group("Portal roof edge", kit.parts.wall), edge);
        auto top = kit.group("Portal roof", kit.parts.roof).offset(edge.at.x, edge.at.y, 0);
        top.add(make_grid(16, 8, earth, top.part, [&](float u, float v) {
            Vec3 q{(2 * u - 1) * (edge.half.x - .2f), (2 * v - 1) * (edge.half.y - .1f), edge.deck};
            q.z += .035f * fbm(q * 1.1f + kit.phase, 3);
            return q;
        }));
        top.box({0, 0, head + .47f}, {2 * edge.half.x - .3f, 2 * edge.half.y - .2f, .04f}, earth);
        auto ground = kit.group("Portal floor", court);
        Rect2D r{{portalX - half - .15f, front - .05f}, {portalX + half + .05f, p.depth / 2 + .1f}};
        flagstones(ground, kit.seed.child("portal floor"), r, .46f, floor, {&slab, 1}, .02f);
        ground.box({r.center().x, r.center().y, floor - .22f}, {r.size().x, r.size().y, .4f}, earth);
        auto strings = kit.group("Ristras", chile);
        for (int i = 0; i < 6; ++i) {
            Rng q(kit.seed.child("ristra", i));
            float x = -.68f * half + i * .34f * half + q.range(-.2f, .2f), drop = q.range(.55f, .85f);
            if (i < 5) ristra(strings, kit.seed.child("pods", i), {portalX + x, front + depth + .13f, head - .02f}, drop);
            else ristra(strings, kit.seed.child("pods", i), {portalX + .83f, front + .14f, 2.12f}, .8f);
        }
    }

    void ristra(Frame f, Seed key, Vec3 top, float len) {
        f.rod(top, top + Z * .16f, .004f, pine, 5);
        int n = int(len * 170);
        for (int i = 0; i < n; ++i) {
            Rng r(key.child("pod", i));
            float t = float(i) / n, a = i * 2.39996f, lean = r.range(.8f, 1.25f), size = r.range(.065f, .1f), tone = r.range(-.9f, .5f);
            float girth = .045f * std::sqrt(std::min(1.f, 6 * t + .1f)) * (1 - .45f * t * t);
            Vec3 d{std::cos(a), std::sin(a), 0}, q = top - Z * (t * len) + d * girth * .5f;
            f.rod(q, q + normalize(d * lean - Z * 1.1f) * size, .013f, pod, 5, tone, .15f);
        }
    }

    void ladder(Vec3 foot, Vec3 head, float w, uint64_t id) {
        auto f = kit.group("Pole ladder", ladders);
        Vec3 axis = normalize(head - foot), side = normalize(cross(Z, axis));
        float len = length(head - foot);
        for (float s : {-1.f, 1.f}) log(f, kit.seed.child("rail", id * 2 + (s > 0)), foot + side * (s * w * .52f), head + side * (s * w * .44f) + axis * (s * .12f), .043f);
        for (int i = 1, n = int(len / .34f); i < n; ++i) {
            Rng r(kit.seed.child("rung", id * 40 + i));
            Vec3 q = lerp(foot, head, float(i) / n);
            float reach = w * .5f + r.range(.07f, .13f), tilt = r.range(-.02f, .02f), tone = r.range(-.2f, .5f);
            f.rod(q - side * reach - Z * tilt, q + side * reach + Z * tilt, .023f, pine, 10, tone, .9f);
        }
    }

    // Beehive oven. The mouth is pushed into the dome and stays black.
    void horno(Vec3 c) {
        auto f = kit.group("Beehive oven", oven).local(Mat4::translation(c) * Mat4::rotation_z(-.25f));
        f.add(make_grid(64, 34, clay, oven, [&](float u, float v) {
            float a = kTwoPi * u, t = v * kHalfPi;
            Vec3 d{std::cos(a) * std::cos(t), std::sin(a) * std::cos(t), std::sin(t)};
            return Vec3{d.x * .72f, d.y * .72f, .28f + 1.02f * d.z} + d * (.03f * gradient_noise(d * 2 + kit.phase) + .008f * gradient_noise(d * 9 + kit.phase));
        }));
        auto mouth = [](float u, float r, float y) { return Vec3{.27f * std::cos(kPi * u) * r, y, .33f + .46f * std::sin(kPi * u) * r}; };
        f.add(make_grid(24, 2, clay, oven, [&](float u, float v) { return mouth(u, 1 + .16f * v, .77f - .16f * v); }));
        f.add(make_grid(16, 1, kit.mat.dark, oven, [&](float u, float v) { return mouth(u, v, .765f); }));
        f.box({0, 0, .28f}, {1.3f, 1.3f, .1f}, clay, .02f);
        f.rod({.3f, -.38f, 1.02f}, {.34f, -.43f, 1.09f}, .045f, kit.mat.dark, 10);
        mould(kit.group("Oven plinth", oven).local(f.xf), {.at = {}, .half = {.98f, .98f}, .z0 = -.4f, .deck = .3f, .top = .3f, .corner = .35f, .parapet = .5f, .crest = .04f, .batter = 0, .ease = 0});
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
        if (p.site_context <= .01f || kit.env.burn_severity > .6f) return;
        MaterialId sage = leaf(m, "sagebrush_leaf", {.17f, .19f, .145f}, .42f, {.04f, .05f, .03f});
        MaterialId chamisa = leaf(m, "chamisa_leaf", {.12f, .15f, .075f}, .43f, {.04f, .05f, .02f});
        MaterialId gold = leaf(m, "chamisa_flower", {.46f, .31f, .03f}, .56f, {.2f, .13f, .01f});
        bool bloom = kit.env.season > .6f && kit.env.season < .9f;
        size_t silver = shoot("Sagebrush shoot", sage, sage, 0, 70, .24f, {.009f, .032f});
        size_t brush = shoot("Chamisa shoot", chamisa, gold, bloom ? .9f : .12f, 80, .32f, {.006f, .045f});
        float x = p.width / 2 + .75f, y = p.depth / 2;
        int id = 0;
        for (Vec3 q : {Vec3{-x, .3f * y, .5f}, {-x - .1f, -.3f * y, .42f}, {-.28f * p.width, -y - .6f, .5f}, {.17f * p.width, -y - .7f, .46f}, {x, -.25f * y, .48f}, {.11f * p.width, y + .5f, .4f}}) {
            mound(id % 2 ? brush : silver, kit.seed.child("shrub", id), {q.x, q.y, 0}, Vec3{1, .9f, .95f} * q.z, 190, 1);
            ++id;
        }
        // Soapweed yucca: stiff blades in a dense rosette over a skirt of dead leaves.
        Prototype proto;
        proto.name = "Soapweed yucca";
        Mesh& s = proto.meshes.emplace_back();
        s.default_part = plants;
        s.double_sided = true;
        for (int i = 0; i < 170; ++i) {
            Rng r(kit.seed.child("blade", i));
            float t = i / 170.f, a = i * 2.39996f, el = lerpf(-.15f, 1.45f, std::pow(t, .8f)) + r.range(-.1f, .1f), len = r.range(.42f, .62f);
            Vec3 d{std::cos(a) * std::cos(el), std::sin(a) * std::cos(el), std::sin(el)}, side = normalize(cross(d, Z)) * .011f;
            Vec3 root = Z * (.05f + .14f * t) + d * .03f, mid = root + d * (.5f * len), n = normalize(cross(side, d)) * .006f;
            SurfaceAttrs tone;
            tone.color_jitter = r.range(-.6f, .7f);
            uint32_t k = s.positions.size();
            s.positions.insert(s.positions.end(), {root - side, root + side, mid + side * 1.15f + n, mid - side * 1.15f + n, root + d * len - Z * (.05f * len)});
            s.uvs.insert(s.uvs.end(), {{0, 0}, {1, 0}, {1, .5f}, {0, .5f}, {.5f, 1}});
            s.attrs.insert(s.attrs.end(), 5, tone);
            s.indices.insert(s.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3, k + 3, k + 2, k + 4});
            s.face_materials.insert(s.face_materials.end(), 3, t < .18f ? mat_id(B::DryGrass) : chamisa);
        }
        auto& yucca = kit.asset.instances[kit.repeat(std::move(proto))];
        for (Vec3 q : {Vec3{-x + 1, front + .65f, 1.15f}, {-x + .2f, front + 1.4f, .8f}, {x - .1f, front + .8f, 1.05f}, {.25f * p.width, y + .6f, .9f}, {-x, -.8f * y, 1}})
            yucca.add(at(q.x, q.y, 0) * Mat4::rotation_z(q.x * 5) * Mat4::scale(q.z));
    }

    void ground() {
        Rect2D house{{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}};
        add_foundation_skirt(kit, {{-p.width / 2, -p.depth / 2}, {p.width / 2, front}}, -.08f, .9f, -.06f, clay);
        add_flatten_cutout(kit.asset, house, 0, .7f, lerpf(1.2f, 3.5f, p.site_context));
        add_feathered_apron(kit, house, {.margin = 2, .cell = .09f, .grass = .16f});
        if (p.site_context > .01f && portalW > 2) {
            // Flagged approach, a scatter of pebbles off the canales and the yard oven.
            Rect2D path{{portalX - .85f, p.depth / 2 + .1f}, {portalX + .85f, p.depth / 2 + .1f + 1.6f * p.site_context}};
            flagstones(kit.group("Flagstone path", court), kit.seed.child("path"), path, .55f, .035f, {&slab, 1}, .07f);
            if (side_yard > 1) horno({-p.width / 2 + .95f, front + 1.25f, 0});
        }
        if (p.site_context > .01f) {
            RockOptions o{.subdivisions = 1, .material = mat_id(B::GravelRoad), .part = kit.parts.ground};
            Prototype chip;
            chip.name = "Loose stone";
            chip.meshes.push_back(geom_ops::make_displaced_rock(kit.seed.child("chip"), Vec3(1), o));
            auto& stones = kit.asset.instances[kit.repeat(std::move(chip))];
            for (int i = 0; i < int(700 * (p.width + p.depth) * p.site_context); ++i) {
                Rng r(kit.seed.child("pebble", i));
                Vec2 q = house.size() * Vec2{r.uniform() - .5f, r.uniform() - .5f}, out;
                float spill = std::abs(r.normal(.3f, .5f)), size = r.range(.007f, .026f) + .05f * std::pow(r.uniform(), 12.f), yaw = r.uniform() * kTwoPi, tone = r.range(.45f, 1.1f);
                int side = r.range_int(0, 3);
                out = side % 2 ? Vec2{kOut[side].x * (p.width / 2 + spill), q.y} : Vec2{q.x, kOut[side].y * (p.depth / 2 + .1f + spill)};
                InstanceState st;
                st.tint_scale = Vec3{1.1f, .85f, .7f} * tone;
                stones.add(at(out.x, out.y, size * .1f + .012f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * .5f}), st);
            }
        }
        auto& t = kit.asset.terrain_hint;
        t.preferred_target_z = .42f * p.eave_height;
        t.preferred_camera_dist = 1.5f * p.width;
        t.patch_radius = 26 + 2 * p.width;
        t.accent_radius = 10 + p.width;
        t.accent_material = t.ground_material;
        t.grass_density = 5;
        t.slope_deg = 1.2f;
        t.relief_amplitude = .45f;
    }

    bool build() {
        repaint(m, pine, {.135f, .082f, .047f}, .30f);
        repaint(m, kit.mat.door, m.get(kit.mat.trim).reflectance.to_linear_srgb(), .30f);
        repaint(m, kit.mat.curtain, {.44f, .37f, .28f}, .58f);
        repaint(m, kit.mat.flashing, {.21f, .19f, .165f}, .24f);
        openings();
        raise(hall, "Hall", !terraced);
        if (bayW > 0) raise(bay, "Corner room", false);
        if (terraced) {
            raise(upper, "Upper room", true);
            raise(loft, "Store loft", false);
            vigas(upper, 0, .55f), vigas(upper, 2, .45f), vigas(loft, 3, .42f);
            float x = upper.at.x + .53f * upper.half.x, y = upper.at.y + upper.half.y;
            if (chimney) flue({hall.half.x - .75f, hall.at.y - hall.half.y + 1.2f}, hall_deck);
            ladder({x, y + 1.05f, hall_deck}, {x + .05f, y - .1f, upper.top + .65f}, .42f, 1);
        }
        if (level) {
            vigas(hall, 0, .5f, {-p.width / 2, portalW > 0 ? -portalX + portalW / 2 : -p.width / 2 + bayW});
            vigas(hall, 2, .5f);
        }
        if (bayW > 0) {
            vigas(bay, 0, .5f);
            if (p.site_context > .01f) ladder({bay.at.x + .6f * bay.half.x, p.depth / 2 + .9f, -.04f}, {bay.at.x + .58f * bay.half.x, p.depth / 2 - .23f, bay.top + 1}, .46f, 0);
        }
        portal();
        planting();
        ground();
        Dressing dressing{.sheltered = portalW > 2, .eave = std::min(hall_deck, p.eave_height), .front = portalW > 2 || bayW > 0 ? p.depth / 2 : front, .plain_front = false, .plain_sides = false};
        if (portalW > 2 || bayW > 0) dressing.keep_clear.push_back({{-p.width / 2, front}, {p.width / 2, p.depth / 2 + .1f}});
        if (level) {
            // The street side of a terraced hall lies open in front of the upper room.
            Vec2 lo = hall.at - hall.half + Vec2(.45f), hi = hall.at + hall.half - Vec2(.45f);
            if (terraced) lo.y = upper.at.y + upper.half.y + .15f;
            dressing.terrace = Rect2D{lo, hi};
            dressing.terrace_z = hall_deck;
            dressing.parapet_z = hall.top;
        }
        dress_facade(kit, dressing);
        return kit.finish(1100 * p.width * p.depth * p.stories);
    }
};

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "adobe_pueblo_house";
    out.category = "building.residential";
    auto p = StructureParams::from_asset_params(
        in, {.width = 12, .depth = 8.95f, .stories = 2, .eave_height = 5.92f, .ridge_height = 6.27f, .roof_type = RoofType::Parapet, .wing_ratio = .355f,
             .porch_depth = 2.35f, .foundation_height = .1f, .wall_material = "earthen_stucco", .roof_material = "roof_earth",
             .trim_material = "faded_turquoise", .window_ratio = .095f, .roof_chimney = 1},
        {.width = {5, 40}, .depth = {4.5f, 30}, .stories = {1, 5}, .eave_height = {2.7f, 18}});
    Vec3 mud{.36f, .212f, .118f};
    if (p.style == "red") mud = {.32f, .16f, .092f};
    if (p.style == "buff") mud = {.43f, .315f, .205f};
    MaterialKit native(out);
    finish(native, B::LimeMortar, "earthen_stucco", mud, .16f + .95f * mud.x, .94f, D::StuccoTrowel, .07f, 13);
    finish(native, B::SierraSoil, "roof_earth", {.20f, .152f, .108f}, .33f, .95f, D::SoilGravel, .3f, 34);
    finish(native, B::DarkPaintedWood, "faded_turquoise", {.045f, .235f, .235f}, .30f, .66f, D::LimeMortar, .1f, 42);
    // The house builds its own kiva flue, so the shared clutter must not add a brick one.
    bool chimney = Rng(seed.child("chimney?")).chance(p.roof_chimney);
    p.roof_chimney = 0;
    float corner_room = p.porch_depth > 0 && p.wing_ratio * p.width > 2 ? p.wing_ratio * p.width : 0, side_yard = p.width > 9 ? 1.9f : .2f;
    if (p.porch_depth > 1 && p.width - corner_room - side_yard > 0) p.native_door = .5f - ((side_yard - corner_room) / 2 + .2f) / p.width;
    StructureKit kit(out, p, seed, env);
    return Pueblo{.kit = kit, .earthen = covering_of(p.wall_material) == Covering::Smooth, .chimney = chimney}.build();
}
} // namespace

SIERRA_DEFINE_ASSET("adobe_pueblo_house", "building.residential",
                    "Terraced Pueblo Revival adobe with vigas, canales, a log portal, pole ladders and a beehive oven", generate)
