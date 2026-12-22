#include "sierra/structure_gen.hpp"

#include <numeric>
#include <utility>

namespace {
using namespace sierra;
using namespace sierra::structgen;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr float kGlazing = .07f, kRise = .235f, kLogTail = .3f, kGrainRow = .147f, kPorchPitch = .25f;

struct Finishes {
    MaterialId endgrain, sawn, deck, chink, mortar, sash, iron, split, needles;
    std::array<MaterialId, 3> stone;
    explicit Finishes(StructureKit& kit) {
        auto& m = kit.materials;
        endgrain = m.finish(B::WeatheredTimber, "log_end_grain", {.15f, .094f, .05f}, .3f, .86f);
        sawn = kit.mat.trim;
        deck = m.finish(B::WeatheredTimber, "trodden_deck", {.138f, .109f, .081f}, .26f, .82f);
        split = m.finish(B::WeatheredTimber, "split_firewood", {.36f, .235f, .125f}, .48f, .8f);
        // The grain detail runs upright in world space, so stock that lies flat goes without it.
        for (auto id : {endgrain, deck, split}) m.tune(id, [](PhysicalMaterial& p) { p.micro_detail = D::StuccoTrowel, p.bump_strength = .06f, p.bump_scale = 200; });
        chink = m.finish(B::LimeMortar, "lime_chinking", {.31f, .285f, .24f}, .35f, .93f);
        mortar = m.finish(B::LimeMortar, "chimney_mortar", {.215f, .195f, .165f}, .27f, .93f);
        sash = m.finish(B::DarkPaintedWood, "sash_green", {.03f, .062f, .045f}, .11f, .52f);
        iron = m.finish(B::StandingSeamSteel, "forged_iron", {.03f, .029f, .028f}, .05f, .58f);
        m.tune(iron, [](PhysicalMaterial& p) { p.weathering_tint = {.1f, .085f, .06f}; });
        stone = {m.finish(B::SierraGranite, "grey_fieldstone", {.118f, .11f, .099f}, .138f, .84f), m.finish(B::SierraGranite, "brown_fieldstone", {.105f, .072f, .048f}, .096f, .84f),
                 m.finish(B::SierraGranite, "slate_fieldstone", {.062f, .064f, .068f}, .08f, .84f)};
        needles = mat_id(B::PonderosaNeedleDry);
    }
};

// Peeled trunks with sweep, taper, knots, a drying check and ringed ends.
class LogYard {
public:
    LogYard(StructureKit& kit, const Finishes& fin) : kit_(kit), fin_(fin) {}

    void lay(const Frame& f, Vec3 a, Vec3 b, float radius, float knots = 1.4f, float shade = 1, MaterialId skin = 0) {
        Rng r(kit_.seed.child("log", serial_++));
        a = f.xf.transform_point(a), b = f.xf.transform_point(b);
        // The clapboard detail draws grain along the horizontal of its local frame, with a seam at every course. So a
        // trunk is stored small enough for its whole section to fall inside one course.
        const float len = length(b - a), scale = .062f / (radius * 1.09f);
        const float turn = r.range(0, kTwoPi), taper = r.range(-.05f, .05f), phase = r.range(0, 40), check = radius * r.range(.1f, .26f);
        const int around = radius > .07f ? 20 : 10;
        std::vector<float> angles;
        for (int i = 0; i < around; ++i) angles.push_back(.16f + (kTwoPi - .32f) * i / (around - 1));
        for (float d : {-.05f, 0.f, .05f, .16f}) angles.push_back(kTwoPi + d);
        struct Knot { float x, t, size; };
        std::vector<Knot> scars(int(len * knots + r.uniform()));
        for (auto& k : scars) {
            k.x = r.range(0, len);
            k.t = r.range(0, kTwoPi);
            k.size = r.range(.16f, .34f) * radius;
        }
        const int last = int(angles.size()) - 1;
        auto surface = [&](float x, int j, float fill, float& tone) {
            float open = smoothstep(.02f, .22f, std::min(x, len - x) / len + .1f * gradient_noise({x * 1.3f, phase, 2}));
            float t = angles[j] + turn + .22f * gradient_noise({x * 1.1f, phase, 8}), c = std::cos(t), s = std::sin(t);
            float rad = radius * (1 + taper * (2 * x / len - 1) + .055f * gradient_noise({c * 1.1f + phase, s * 1.1f, x * .9f}) + .035f * gradient_noise({c * 3 + phase, s * 3, x * 2.6f}));
            tone = .7f * gradient_noise({c * 7 + phase, s * 7, x * .8f}) + .4f * gradient_noise({c * 2, s * 2 + phase, x * 1.7f});
            for (auto& k : scars) {
                float d = std::hypot(x - k.x, std::remainder(t - k.t, kTwoPi) * radius) / k.size;
                if (d > 2.4f) continue;
                rad += k.size * .22f * std::exp(-d * d * 1.4f);
                tone -= 1.1f * std::exp(-d * d * 2.2f);
            }
            if (j == around + 1) rad -= check * open, tone -= .9f * open;
            return Vec3{x, fill * rad * c, fill * rad * s};
        };
        auto store = [&](Vec3 p) { return p * scale + Vec3{0, 0, kGrainRow / 2}; };
        Prototype trunk{"Log", {}, {}, {}};
        auto stock = Frame{trunk.meshes.emplace_back(), f.part}.lifted(1);
        stock.add(make_grid(last, std::max(3, int(len / .17f)), skin ? skin : kit_.mat.wall, f.part, [&](float u, float v, SurfaceAttrs& s) {
            float tone = 0;
            Vec3 p = surface(v * len, int(std::lround(u * last)), 1, tone);
            s.color_jitter = clampf(tone, -1, 1);
            return store(p);
        }));
        for (int end : {0, 1})
            stock.add(make_grid(last, 5, fin_.endgrain, f.part, [&](float u, float v, SurfaceAttrs& s) {
                int j = int(std::lround(u * last)), ring = int(std::lround(5 * v));
                float tone = 0, fill = end ? 1 - v : v;
                Vec3 p = surface(end * len, j, fill, tone);
                s.color_jitter = clampf((ring % 2 ? .3f : -.42f) - .75f * float(j == around + 1) + .5f * gradient_noise({p.y * 25, p.z * 25, phase}), -1, 1);
                p.x += (end ? 1 : -1) * .004f * (1 - fill);
                return store(p);
            }));
        Vec3 axis = (b - a) / len, up = std::abs(axis.z) > .9f ? Vec3{1, 0, 0} : normalize(Vec3{0, 0, 1} - axis * axis.z);
        float tone = shade * r.range(.84f, 1.14f), warm = r.range(-.05f, .05f), weather = kit_.env.age * r.range(.2f, .5f);
        kit_.asset.instances[kit_.repeat(std::move(trunk))].add(
            Mat4::from_basis(axis, cross(up, axis), up, a) * Mat4::scale(Vec3(1 / scale)) * Mat4::translation({0, 0, -kGrainRow / 2}),
            {.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone, .weathering = weather, .moisture = .25f * kit_.env.moisture});
    }

private:
    StructureKit& kit_;
    const Finishes& fin_;
    int serial_ = 0;
};

// Rounded cobbles of three hues, stored at unit size.
class Quarry {
public:
    Quarry(StructureKit& kit, const Finishes& fin) : kit_(kit) {
        for (int i = 0; i < kKinds; ++i) {
            Vec3 o = Rng(kit.seed.child("cobble", i)).unit_sphere() * 20;
            Mesh m = geom_ops::make_displaced_rock(kit.seed.child("ball"), Vec3(1), {.subdivisions = 3, .fracture_planes = 0, .fracture_strength = 0, .ridge_strength = 0,
                                                                                    .micro_roughness = 0, .flatten_bottom = 0, .material = fin.stone[i % 3]});
            for (Vec3& p : m.positions) {
                Vec3 q = normalize(p);
                float e = safe_pow(safe_pow(std::abs(q.x), 3.6f) + safe_pow(std::abs(q.y), 3.6f) + safe_pow(std::abs(q.z), 3.6f), 1 / 3.6f);
                p = q / e * (1 + .22f * gradient_noise(q * .95f + o) + .09f * gradient_noise(q * 2.7f + o) + .03f * gradient_noise(q * 8 + o));
            }
            m.normals.clear();
            m.tangents.clear();
            geom_ops::compute_normals(m);
            kinds_[i] = kit.repeat({"Fieldstone", {std::move(m)}, {}, {}});
        }
    }
    // Surface frame: half extents along X, up Y and out Z.
    void cobble(const Frame& f, Vec3 center, Vec3 half, Rng& r) {
        int hue = r.uniform() < .55f ? 0 : r.range_int(1, 2), shape = r.range_int(0, kKinds / 3 - 1);
        float roll = r.range(-.16f, .16f), turn = r.chance(.5f) ? 0 : kPi, tone = r.range(.7f, 1.22f);
        kit_.asset.instances[kinds_[3 * shape + hue]].add(f.xf * Mat4::translation(center) * Mat4::rotation_z(roll + turn) * Mat4::scale(half),
                                                          {.part_override = f.part, .tint_scale = Vec3(tone), .weathering = .3f * kit_.env.age});
    }
    void course(const Frame& f, float x0, float x1, float y0, float y1, Rng& r, float deep = .1f) {
        for (float x = x0; x < x1 - .01f;) {
            float w = std::min(r.range(.9f, 2.1f) * (y1 - y0), x1 - x);
            if (x1 - x - w < .09f) w = x1 - x;
            float dz = r.range(-.018f, .016f), dy = r.range(-.014f, .014f), grow = r.range(.93f, 1.06f);
            cobble(f, {x + w / 2, (y0 + y1) / 2 + dy, dz}, {w * .5f * grow, (y1 - y0) * .51f * grow, deep}, r);
            x += w;
        }
    }

private:
    static constexpr int kKinds = 18;
    StructureKit& kit_;
    std::array<size_t, kKinds> kinds_{};
};

struct Gap {
    float x, width;
    int from, to; // courses removed for the opening
    bool door = false;
};

// Stacked courses with crossed tails at the corners, tooled chinking, and an assembly in every gap.
void log_wall(const StructureKit& kit, const Finishes& fin, LogYard& yard, Frame wall, Seed key, float half, float z0, int courses, std::vector<Gap> gaps, std::function<float(float)> reach) {
    std::ranges::sort(gaps, {}, &Gap::x);
    auto runs = [&](int from, int to, float end, auto emit) { // solid stretches of the courses from .. to
        float start = -end;
        for (auto& g : gaps)
            if (from <= g.to && to >= g.from) {
                emit(start, g.x - g.width / 2);
                start = g.x + g.width / 2;
            }
        emit(start, end);
    };
    for (int i = 0; i < courses; ++i) {
        Rng r(key.child("course", i));
        const float radius = r.range(.121f, .131f), shift = r.range(-.05f, .05f), y = z0 + i * kRise, limit = reach(y + radius);
        runs(i, i, half + kLogTail, [&](float a, float b) {
            a = std::max(a + (a < -half ? shift : 0), -limit);
            b = std::min(b + (b > half ? shift : 0), limit);
            if (b - a > .05f) yard.lay(wall, {a, y, 0}, {b, y, 0}, radius);
        });
        if (i + 1 == courses) continue;
        // The daub is tooled slightly hollow and laps irregularly onto both logs.
        runs(i, i + 1, half, [&](float a, float b) {
            if (b - a < .03f) return;
            wall.as(kit.parts.wall).add(make_grid(int((b - a) / .07f), 4, fin.chink, kit.parts.wall, [&](float u, float v, SurfaceAttrs& s) {
                float x = lerpf(a, b, u), t = 2 * v - 1;
                Vec3 q = kit.phase + Vec3{x * 9, t * 2 + i * 11, z0 * 50};
                s.color_jitter = .5f * gradient_noise(q * .4f);
                return Vec3{x, y + kRise / 2 + .05f * t * (1 + .3f * gradient_noise({x * 6, t > 0 ? 3.f : 8.f, i * 5 + z0 * 90})), .083f + .014f * t * t + .006f * gradient_noise(q)};
            }));
        });
    }
    for (size_t i = 0; i < gaps.size(); ++i) {
        const auto& g = gaps[i];
        const float w = g.width, h = (g.to - g.from + 1) * kRise;
        auto f = wall.offset(g.x, z0 + (g.from - .5f) * kRise, .112f);
        if (g.door) {
            add_door_assembly(kit, f, key.child("door"), {.width = w, .height = h, .leaf = DoorLeaf::Plank, .recess = .085f, .casing = .12f, .material = fin.sawn});
            continue;
        }
        // Painted sash inside a rough-sawn surround.
        add_recessed_window(kit, f, key.child("window", i), {.width = w, .height = h, .columns = w > 1.1f ? 3 : 2, .rows = h > .8f ? 2 : 1, .recess = .11f, .casing = 0, .header = Header::None, .frame = fin.sash});
        auto t = f.as(kit.parts.trim);
        for (float e : {-1.f, 1.f}) t.box({e * (w / 2 + .055f), h / 2, .02f}, {.115f, h, .05f}, fin.sawn, .004f, .3f * e);
        t.box({0, h + .06f, .024f}, {w + .27f, .125f, .06f}, fin.sawn, .004f);
        t.box({0, -.025f, .01f}, {w + .3f, .065f, .26f}, fin.sawn, .005f);
    }
}

// Quartered billets with bark on the arc and pale riven faces, plus two unsplit rounds. X is the grain.
std::array<size_t, 8> cordwood(StructureKit& kit, const Finishes& fin, PartId part) {
    std::array<size_t, 8> kinds{};
    for (int v = 0; v < 8; ++v) {
        Rng r(kit.seed.child("billet", v));
        const bool whole = v >= 6;
        const float sweep = whole ? kTwoPi : r.range(1.2f, 2.5f), half = r.range(.2f, .225f);
        std::vector<Vec2> ring;
        if (!whole) ring.push_back({0, 0});
        for (int i = 0; i < (whole ? 10 : 9); ++i) {
            float a = sweep * i / (whole ? 10 : 8), rad = .062f * (1 + .12f * gradient_noise({std::cos(a) * 1.5f, std::sin(a) * 1.5f, v * 3.f}));
            ring.push_back({rad * std::cos(a), rad * std::sin(a)});
        }
        Vec2 mid = std::accumulate(ring.begin(), ring.end(), Vec2{}) / float(ring.size());
        Prototype p{"Split billet", {}, {}, {}};
        auto f = Frame{p.meshes.emplace_back(), part}.lifted(1);
        std::vector<Vec3> near, far;
        for (Vec2& q : ring) {
            q = q - mid;
            far.push_back({half, q.x, q.y});
            near.insert(near.begin(), {-half, q.x, q.y});
        }
        for (size_t k = 0, n = ring.size(); k < n; ++k) {
            Vec2 a = ring[k], b = ring[(k + 1) % n];
            bool rind = whole || (k > 0 && k + 1 < n);
            f.poly({{-half, a.x, a.y}, {-half, b.x, b.y}, {half, b.x, b.y}, {half, a.x, a.y}}, rind ? mat_id(B::PonderosaBarkOuter) : fin.split, .5f * gradient_noise({k * 1.7f, float(v), 3}));
        }
        f.poly(far, fin.endgrain);
        f.poly(near, fin.endgrain);
        kinds[v] = kit.repeat(std::move(p));
    }
    return kinds;
}

bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "log_cabin";
    asset.category = "building.residential";
    MaterialKit own(asset);
    own.tune(own.finish(B::WeatheredTimber, "hewn_pine_log", {.13f, .074f, .038f}, .27f, .7f), [](PhysicalMaterial& m) {
        m.micro_detail = D::ClapboardSiding;
        m.bump_strength = .5f;
        m.bump_scale = 1;
        m.weathering_tint = {.105f, .09f, .068f};
    });
    own.finish(B::WeatheredTimber, "rough_sawn_board", {.112f, .077f, .049f}, .25f, .84f);
    // Greyed cedar is porous, so its surface reflects far less than planed timber.
    own.tune(own.finish(B::WeatheredTimber, "split_cedar_shake", {.082f, .065f, .049f}, .21f, .92f), [](PhysicalMaterial& m) {
        m.micro_detail = D::CedarShake;
        m.bump_strength = .3f;
        m.bump_scale = 30;
        m.weathering_tint = {.105f, .09f, .068f};
        m.ior = 1.24f;
    });
    auto p = StructureParams::from_asset_params(in, {
        .width = 8.4f, .depth = 6.4f, .eave_height = 3.02f, .roof_pitch_deg = 39.35f, .porch_depth = 2.3f, .foundation_height = .55f,
        .wall_material = "hewn_pine_log", .roof_material = "split_cedar_shake", .trim_material = "rough_sawn_board", .window_ratio = kGlazing, .roof_chimney = 1},
        {.width = {5.6f, 14}, .depth = {4, 10}, .eave_height = {2.6f, 5}});
    const bool hearth = Rng(seed.child("hearth")).chance(std::exchange(p.roof_chimney, 0.f)); // the fieldstone stack
    p.native_door = .381f;
    StructureKit kit(asset, p, seed, env);
    Finishes fin(kit);
    LogYard yard(kit, fin);
    Quarry quarry(kit, fin);
    const float hx = p.width / 2, hy = p.depth / 2, plate = p.eave_height, floor = std::min(p.foundation_height, plate - 2.23f), sx = hx / 4.2f, sy = hy / 3.2f;
    const Rect2D footprint{{-hx, -hy}, {hx, hy}};
    auto site = kit.group("Porch timber", asset.register_part("Porch", "building.porch"));

    auto roof = RoofSpec::from(p);
    if (!p.has("roof_material")) roof.covering = Covering::Shake;
    roof.overhang = .46f;
    roof.rake = .78f;
    roof.fascia = 0;
    roof.soffit = false;
    roof.gutter = Gutter::None;
    auto covering = kit.group("Roof", kit.parts.roof);
    auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
    const float pitch = (roof.ridge_z - plate) / hy;
    auto framing = kit.group("Purlins and barge boards", kit.parts.frame);
    if (roof.type == RoofType::Gable) {
        const float end = hx + roof.rake - .06f, eave = hy + roof.overhang, low = plate - roof.overhang * pitch;
        yard.lay(framing, {-end, 0, roof.ridge_z - .19f}, {end, 0, roof.ridge_z - .19f}, .115f);
        for (float s : {-1.f, 1.f}) {
            for (float t : {.34f, .69f}) yard.lay(framing, {-end, s * t * hy, plate + (1 - t) * hy * pitch - .15f}, {end, s * t * hy, plate + (1 - t) * hy * pitch - .15f}, .095f);
            for (float e : {-1.f, 1.f}) framing.beam({e * (end + .04f), s * eave, low - .1f}, {e * (end + .04f), 0, roof.ridge_z - .1f}, .045f, .17f, fin.sawn);
        }
    }

    // The porch roof is a shallow shed that emerges from the main slope.
    const float door_x = .238f * hx, porch_y = hy + p.porch_depth, post_y = porch_y - .38f;
    const Rect2D veranda{{door_x - 1.95f, hy}, {hx + .3f, porch_y}};
    const bool porch = p.porch_depth > 1;
    auto porch_z = [&](float y) { return plate + .05f - kPorchPitch * (y - hy - .1f); };
    if (porch) {
        RoofSpec shed{.type = RoofType::Shed, .width = veranda.size().x - .04f, .depth = p.porch_depth + .25f, .overhang = 0, .rake = .02f, .fascia = .13f, .soffit = false, .gutter = Gutter::None, .downspouts = false, .covering = roof.covering};
        shed.eave_z = porch_z(porch_y);
        shed.ridge_z = porch_z(porch_y - shed.depth);
        add_roof_envelope(kit, covering.offset(veranda.center().x, porch_y - shed.depth / 2, 0), shed, seed.child("porch roof"));
    }
    if (!p.has("roof_material")) {
        // Moss takes hold of single shakes, mostly near the eaves and on the north slope. Every shake has its own tint.
        auto mossy = kit.materials.tinted(kit.mat.roof, "mossy_shake", {.62f, .84f, .43f});
        auto& m = covering.mesh;
        for (size_t i = 0; i < m.face_materials.size(); ++i) {
            if (m.face_materials[i] != kit.mat.roof) continue;
            Vec3 q = m.positions[m.indices[3 * i]];
            float whim = std::abs(m.attrs[m.indices[3 * i]].color_jitter) * 977, eave = (q.z - plate) / std::max(.5f, roof.ridge_z - plate);
            float shade = whim - std::floor(whim) - .42f * std::exp(-3 * std::max(0.f, eave)) - (q.y < 0 ? .1f : 0) + .5f * gradient_noise(q * .9f + kit.phase);
            if (shade < .1f * env.age + .15f * env.moisture - .1f) m.face_materials[i] = mossy;
        }
    }

    // Log walls. Elevation X runs to the right seen from outside, which is -X of the site on the street side.
    const float first = floor - .08f, light = std::min(1.3f, std::sqrt(p.window_ratio / kGlazing));
    const int courses = int((plate - .19f - first) / kRise + 1e-3f) + 1;
    const std::array<std::vector<Gap>, 4> openings{{
        {{-door_x, .98f, 1, 8, true}, {2.62f * sx, 1.25f, 4, 7}, {-3 * sx, 1.02f, 4, 7}},
        {{-.1f * sy, 1.25f, 3, 6}},
        {{2.5f * sx, 1.02f, 4, 7}, {-1.9f * sx, 1.25f, 4, 7}},
        {{1.95f * sy, .72f, 4, 6}, {-1.95f * sy, .72f, 4, 6}}}};
    for (auto side : kWallSides) {
        const int i = int(side);
        const bool end = i % 2;
        const float half = end ? hy : hx, base = first + (end ? kRise / 2 : 0);
        std::vector<Gap> gaps;
        for (auto g : openings[i]) {
            if (!g.door) g.width *= light;
            bool fits = (g.door || light > .35f) && g.to < courses - 1 && std::abs(g.x) + g.width / 2 < half - .3f;
            for (auto& other : gaps) fits &= std::abs(g.x - other.x) > (g.width + other.width) / 2 + .3f;
            if (side == WallSide::Left && hearth) fits &= std::abs(g.x) - g.width / 2 > 1.05f;
            if (fits) gaps.push_back(g);
        }
        auto wall = wall_frame(kit.group("Chinked logs", kit.parts.wall), roof, side);
        if (kit.shared(wall)) gaps.clear();
        // The uppermost end logs stop short under the rake.
        log_wall(kit, fin, yard, wall, seed.child("wall", i), half, base, courses, gaps, [&](float top) { return end ? hy + (plate - .1f - top) / std::max(.2f, pitch) : INFINITY; });

        // Sawn boards close whatever stands above the plate.
        auto area = roof_wall_area(roof, side, plate - .16f);
        if (area.pieces.empty() || area.bounds().size().y < .3f) continue;
        std::vector<Opening> attic;
        if (side == WallSide::Right && light > .35f)
            attic.push_back(window_opening(0, plate + .98f, {.width = .72f, .height = .62f, .sash = Sash::Casement, .columns = 1, .rows = 1, .recess = .06f, .casing = .09f, .cover = WindowCover::None, .frame = fin.sash}));
        add_wall(kit, wall.offset(0, 0, .05f), seed.child("gable", i), area, {.material = fin.sawn, .covering = Covering::BoardBatten, .thickness = 0}, attic);
    }

    // Fieldstone skirt over a mortared core.
    const float skirt = floor - .2f;
    add_foundation_skirt(kit, footprint, skirt, .9f, -.04f, fin.mortar);
    Rng rubble(seed.child("skirt"));
    for (auto side : kWallSides) {
        auto f = wall_frame(kit.group("Fieldstone skirt", kit.parts.foundation), roof, side).offset(0, 0, -.015f);
        const float along = (int(side) % 2 ? hy : hx) + .06f;
        for (float y = -.34f; y < skirt - .02f;) {
            float h = std::min(rubble.range(.15f, .25f), skirt - y);
            if (skirt - y - h < .08f) h = skirt - y;
            quarry.course(f, -along, along, y, y + h, rubble);
            y += h;
        }
    }

    std::vector<Vec3> fixed; // plan position and clearance of roof gear
    if (hearth) {
        Rng r(seed.child("chimney"));
        auto stack = kit.group("Fieldstone chimney", kit.parts.chimney);
        const float inner = -hx + .02f, top = roof.ridge_z + .95f;
        for (float z = -.35f; z < top - .01f;) {
            float h = r.range(.15f, .26f);
            if (top - z - h < .1f) h = top - z;
            float t = smoothstep(plate - .67f, plate + .08f, z + h / 2), half = lerpf(.86f, .47f, t), depth = lerpf(.92f, .74f, t);
            stack.box({inner - depth / 2, 0, z + h / 2}, {depth - .05f, 2 * half - .05f, h + .01f}, fin.mortar);
            quarry.course(stack.facing({inner - depth + .035f, 0, 0}, {-1, 0, 0}), -half, half, z, z + h, r);
            for (float s : {-1.f, 1.f}) quarry.course(stack.facing({inner - depth / 2, s * (half - .035f), 0}, {0, s, 0}), -depth / 2 + .06f, depth / 2 - .06f, z, z + h, r);
            if (z > plate) quarry.course(stack.facing({inner - .04f, 0, 0}, {1, 0, 0}), -half, half, z, z + h, r);
            z += h;
        }
        auto cap = stack.offset(inner - .37f, 0, top);
        cap.box({0, 0, .045f}, {1, 1.18f, .1f}, fin.stone[0], .014f);
        cap.add(geom_ops::make_hollow_cylinder(.13f, .165f, .34f, 24, 2, kit.mat.clay, stack.part));
        cap.rod({0, 0, .05f}, {0, 0, .15f}, .13f, kit.mat.dark, 16);
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 3; ++i) { // stepped lead flashing against the rake
                float y = s * (.56f + .1f * i);
                cap.offset(.3f, y, surface.z(-hx, y) - top + .015f).local(Mat4::rotation_x(-s * std::atan(pitch))).box({}, {.3f, .16f, .012f}, fin.iron, .003f);
            }
        fixed.push_back({-hx, 0, 1.2f});
    }
    auto open_roof = surface;
    open_roof.n = [&](float x, float y) {
        for (Vec3 f : fixed)
            if (length(Vec2{x - f.x, y - f.y}) < f.z) return Vec3{0, 0, -.01f}; // too steep for anything
        return surface.n(x, y);
    };
    scatter_roof_clutter(kit, covering, open_roof, seed.child("clutter"));

    // Porch of peeled poles on stone piers, with slab steps down to grade.
    const float deck_y = porch ? porch_y - .06f : hy + .16f;
    if (porch) {
        const float x0 = veranda.lo.x, x1 = veranda.hi.x, back = hy + .1f, sill = floor - .15f;
        for (float x = x0 + .1f; x < x1 - .12f; x += .145f)
            site.box({x + .0725f, (back + deck_y) / 2, floor - .025f}, {.14f, deck_y - back, .05f}, fin.deck, .003f, 1.3f * gradient_noise(kit.phase + Vec3{x * 9, 0, 0}));
        yard.lay(site, {x0 - .05f, porch_y - .2f, sill}, {x1 + .12f, porch_y - .2f, sill}, .1f);
        for (float x : {x0 + .12f, x1 - .05f}) yard.lay(site, {x, back, sill}, {x, porch_y - .05f, sill}, .095f);
        const std::array posts{x0 + .14f, door_x + .85f, x1 - .14f};
        const float beam = porch_z(post_y) - .19f;
        auto piers = kit.group("Pier stones", kit.parts.foundation);
        Rng r(seed.child("piers"));
        for (float x : posts) {
            for (float z = floor - .39f; z > -.35f; z -= .22f) {
                float w = r.range(.2f, .25f), d = r.range(.2f, .24f);
                quarry.cobble(piers.facing({x, post_y + .1f, z}, {0, 1, 0}), {}, {w, .14f, d}, r);
            }
            yard.lay(site, {x, post_y, floor}, {x, post_y, beam - .09f}, .095f);
            for (float e : {-1.f, 1.f})
                if (!(x == posts.front() && e < 0) && !(x == posts.back() && e > 0)) yard.lay(site, {x, post_y, beam - .66f}, {x + e * .52f, post_y, beam - .09f}, .045f, 0);
        }
        yard.lay(site, {x0 - .16f, post_y, beam}, {x1 + .16f, post_y, beam}, .1f);
        for (float x = x0 + .1f; x < x1; x += .58f) yard.lay(site, {x, back, porch_z(back) - .085f}, {x, porch_y - .06f, porch_z(porch_y - .06f) - .085f}, .048f, 0);
        int spindle = 0;
        auto rail = [&](Vec3 a, Vec3 b) {
            const Vec3 low{0, 0, .16f}, high{0, 0, .88f};
            yard.lay(site, a + low, b + low, .036f, .6f, 1.08f);
            yard.lay(site, a + high, b + high, .046f, .6f, 1.08f);
            for (int i = 1, n = int(length(b - a) / .155f); i < n; ++i) {
                Rng q(seed.child("spindle", spindle++));
                float lean = q.range(-.012f, .012f), radius = q.range(.017f, .025f);
                Vec3 c = lerp(a, b, float(i) / n);
                yard.lay(site, c + low + Vec3{lean, 0, 0}, c + high - Vec3{lean, 0, 0}, radius, .8f, 1.05f);
            }
        };
        rail({posts[1], post_y, floor}, {posts[2], post_y, floor});
        for (float x : {posts[0], posts[2]}) rail({x, post_y, floor}, {x, hy + .2f, floor});
        // Slab bench under the porch window.
        auto bench = site.offset(x1 - 1.45f, hy + .52f, floor);
        bench.box({0, 0, .44f}, {1.35f, .36f, .07f}, fin.split, .012f, -.8f);
        for (float e : {-1.f, 1.f})
            for (float d : {-.11f, .11f}) yard.lay(bench, {e * .52f, d, .42f}, {e * .6f, d * 1.4f, 0}, .032f, 0);
        // Hurricane lantern on a bracket beside the door.
        auto lamp = site.offset(door_x - .85f, hy + .24f, floor + 1.55f);
        lamp.rod({0, -.12f, .17f}, {0, .03f, .17f}, .008f, fin.iron, 8);
        lamp.rod({0, 0, .1f}, {0, 0, .15f}, .05f, fin.iron, 16, 0, .36f);
        lamp.rod({0, 0, -.12f}, {0, 0, -.06f}, .06f, fin.iron, 16);
        lamp.rod({0, 0, -.06f}, {0, 0, .1f}, .044f, kit.mat.glass, 16);
        for (float e : {-1.f, 1.f}) lamp.rod({e * .058f, 0, -.09f}, {e * .058f, 0, .13f}, .0045f, fin.iron, 6);
    }
    auto steps = kit.group("Slab steps", kit.parts.stairs);
    const float step_x = porch ? door_x - .58f : door_x;
    Rng tread(seed.child("steps"));
    for (int i = 0, n = std::max(1, int(std::lround(floor / .19f)) - 1); i < n; ++i) {
        float z = floor * (n - i) / (n + 1), y = deck_y + .14f + .3f * i;
        steps.box({step_x + .02f * i, y, z}, {1.75f, .34f, .085f}, fin.deck, .008f, -.2f);
        for (float x : {-.67f, .66f}) quarry.cobble(steps.facing({step_x + x, y, z - .2f}, {0, 1, 0}), {}, {.2f, .19f, .15f}, tread);
    }

    const Rect2D pad{{-hx - (hearth ? .5f : 0), -hy}, {hx, std::max(hy, porch ? porch_y : 0)}};
    const float margin = 1.7f;
    add_flatten_cutout(asset, p.site_context > 0 ? pad : footprint, 0, p.site_context > 0 ? margin + .1f : .4f, 2);
    if (p.site_context > 0) {
        const PartId fuel = asset.register_part("Split firewood", "building.firewood"), duff = asset.register_part("Needle duff", "ground.litter"), weeds = asset.register_part("Bunchgrass", "vegetation.grass");
        const auto billets = cordwood(kit, fin, fuel);
        auto drop = [&](Vec3 at, float yaw, Rng& r) {
            int kind = r.range_int(0, 7);
            float roll = r.range(0, kTwoPi), size = r.range(.92f, 1.3f), tone = r.range(.55f, 1.15f), grey = r.range(0, .12f);
            asset.instances[billets[kind]].add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale({1, size, size}),
                                               {.tint_scale = Vec3{1, 1 + .5f * grey, 1 + grey} * tone, .weathering = .3f * env.age});
        };
        // Cordwood stacked between stakes beside the porch, and the chopping block with the day's splits.
        auto wood = kit.group("Woodpile", fuel);
        const float pile0 = -hx + .18f, pile1 = (porch ? veranda.lo.x : door_x - .8f) - .37f, pile_y = hy + .63f;
        if (pile1 - pile0 > .6f && env.burn_severity < .7f) {
            for (int j = 0; j < 9; ++j) {
                Rng r(seed.child("cord", j));
                float inset = .03f * std::max(0, j - 5) * (j - 4);
                for (float x = pile0 + inset + .05f * (j % 2); x < pile1 - inset; x += r.range(.1f, .118f)) {
                    float dy = r.range(-.035f, .035f), dz = r.range(-.01f, .01f), yaw = kHalfPi + r.range(-.05f, .05f);
                    drop({x, pile_y + dy, .15f + .093f * j + dz}, yaw, r);
                }
            }
            for (float e : {-.13f, .13f}) wood.box({(pile0 + pile1) / 2, pile_y + e, .045f}, {pile1 - pile0 + .2f, .09f, .11f}, fin.sawn, .004f, -.6f);
            for (float x : {pile0 - .11f, pile1 + .12f}) yard.lay(wood, {x, pile_y, -.25f}, {x, pile_y, 1.12f}, .04f);
        }
        const Vec3 block{-.655f * hx, hy + 2.15f, 0};
        yard.lay(wood, block - Vec3{0, 0, .06f}, block + Vec3{0, 0, .42f}, .21f, 0, 1, mat_id(B::PonderosaBarkOuter));
        auto axe = wood.offset(block.x + .03f, block.y + .02f, .4f).local(Mat4::rotation_z(.7f) * Mat4::rotation_y(-.62f));
        const Vec3 helve[]{{0, 0, .06f}, {.012f, 0, .3f}, {-.01f, 0, .55f}, {.02f, 0, .78f}};
        axe.pipe(helve, .014f, fin.split);
        axe.box({.01f, 0, .06f}, {.19f, .028f, .1f}, fin.iron, .009f);
        Rng chips(seed.child("chips"));
        for (int i = 0; i < 9; ++i) {
            Vec2 d = chips.disk() * .75f;
            float yaw = chips.range(0, kTwoPi);
            if (length(d) > .3f) drop({block.x + d.x, block.y + d.y, .07f}, yaw, chips);
        }

        add_feathered_apron(kit, pad, {.margin = margin, .cell = .08f, .grass = .6f});
        for (auto& c : kit.group("Feathered apron", kit.parts.ground).mesh.vertex_albedo) c = {c.x * .56f, c.y * .52f, c.z * .47f, c.w * .95f}; // needle duff over soil
        auto rocks = kit.group("Flagstones and boulders", asset.register_part("Flagstones and boulders", "ground.rock"));
        Rng flag(seed.child("flags"));
        for (int i = 0; i < 3; ++i) {
            float dx = flag.range(-.15f, .15f), w = flag.range(.34f, .46f), d = flag.range(.19f, .24f);
            quarry.cobble(rocks.facing({step_x + dx, deck_y + .84f + .43f * i, .01f}, {0, 1, 0}), {}, {w, .06f, d}, flag);
        }
        for (Vec2 q : {Vec2{hx + .7f, .94f * hy}, {hx + .85f, -.8f * hy}, {-hx - .7f, .8f * hy}, {veranda.lo.x - .2f, porch_y + .25f}, {-hx - .55f, -hy - .55f}}) {
            float w = flag.range(.17f, .34f), h = flag.range(.12f, .2f);
            quarry.cobble(rocks.facing({q.x, q.y, .3f * h}, {0, 1, 0}), {}, {w, h, .8f * w}, flag);
        }

        // Pebbles, fallen needles and bunchgrass.
        std::array<size_t, 10> litter{};
        for (int i = 0; i < 3; ++i)
            litter[i] = kit.repeat({"Pebble", {geom_ops::make_displaced_rock(seed.child("pebble", i), Vec3(1), {.subdivisions = 2, .flatten_bottom = .1f, .material = fin.stone[i], .part = duff})}, {}, {}});
        const float straw = saturate(.5f + .3f * std::abs(env.season - .4f) - .3f * env.moisture);
        for (int i = 3; i < 10; ++i) {
            const bool needles = i < 5;
            Prototype bunch{needles ? "Fallen needles" : "Bunchgrass", {}, {}, {}};
            bunch.curves.resize(2);
            for (int k : {0, 1}) {
                bunch.curves[k].material = needles ? fin.needles : mat_id(k ? B::DryGrass : B::LiveGrass);
                bunch.curves[k].part = needles ? duff : weeds;
            }
            const float tall = .16f + .05f * (i - 5);
            for (int j = 0; j < (needles ? 80 : 60); ++j) {
                Rng r(seed.child("strand", i).child(j));
                Vec2 d = r.disk();
                float yaw = r.range(0, kTwoPi), l = r.range(.45f, 1.1f), bow = r.range(.15f, .75f), tone = r.range(-.9f, .7f), w = r.range(.0011f, .0026f);
                bool dry = r.chance(straw);
                if (needles) {
                    Vec3 a{d.x * .24f, d.y * .24f, .012f}, run{std::cos(yaw) * .15f * l, std::sin(yaw) * .15f * l, 0};
                    bunch.curves[0].add_strand({a, a + run * .5f + Vec3{0, 0, .008f}, a + run}, {.0011f, .0011f, .0005f}, tone);
                } else {
                    float h = tall * l;
                    Vec3 root{d.x * .42f * tall, d.y * .42f * tall, -.012f}, lean = Vec3{d.x + .4f * std::cos(yaw), d.y + .4f * std::sin(yaw), 0} * (h * bow), up{0, 0, h};
                    bunch.curves[dry].add_strand({root, root + up * .55f + lean * .2f, root + up * .86f + lean * .6f, root + up * (1.02f - .35f * bow) + lean}, {w, w * .9f, w * .55f, .0002f}, tone);
                }
            }
            litter[i] = kit.repeat(std::move(bunch));
        }
        const float reach = margin * p.site_context;
        for (int i = 0; i < 4200; ++i) {
            Rng r(seed.child("litter", i));
            float x = r.range(pad.lo.x - reach, pad.hi.x + reach), y = r.range(pad.lo.y - reach, pad.hi.y + reach), u = r.uniform(), yaw = r.range(0, kTwoPi), tone = r.range(.5f, 1.05f), keep = r.uniform();
            const int sort = i % 3; // pebble, needles, grass
            int kind = sort == 0 ? r.range_int(0, 2) : sort == 1 ? r.range_int(3, 4) : r.range_int(5, 9);
            const Vec2 q{x, y};
            const bool path = std::abs(x - step_x) < .8f && y > porch_y, chopping = length(q - Vec2{block.x, block.y}) < .75f;
            const bool pile = x > pile0 - .15f && x < pile1 + .15f && std::abs(y - pile_y) < .3f, stack = hearth && x > -hx - 1 && x < -hx && std::abs(y) < .95f;
            const bool covered = footprint.contains(q, .18f) || (porch && veranda.contains(q, .1f)) || pile || stack;
            if (covered || (sort == 2 && (path || chopping || env.burn_severity > .8f || keep > .42f + .9f * gradient_noise(kit.phase + Vec3{x, y, 0} * .9f)))) continue;
            float s = sort == 0 ? lerpf(.008f, .05f, u * u * u) : lerpf(.6f, 1.45f, u);
            asset.instances[litter[kind]].add(Mat4::translation({x, y, sort == 0 ? .015f + .2f * s : .02f}) * Mat4::rotation_z(yaw) * Mat4::scale(sort == 0 ? Vec3{s, .85f * s, .65f * s} : Vec3(s)), {.tint_scale = Vec3(tone)});
        }
    }

    asset.terrain_hint = {.patch_radius = 42, .slope_deg = 1.2f, .relief_amplitude = .35f, .ground_material = mat_id(B::MossLichen), .accent_material = mat_id(B::MossLichen),
                          .accent_radius = 16, .grass_density = 7 * (1 - .85f * env.burn_severity), .preferred_camera_dist = 15, .preferred_target_z = 2.6f};
    dress_facade(kit, {.sheltered = porch, .front = hy, .keep_clear = porch ? std::vector{veranda} : std::vector<Rect2D>{}, .plain_front = false, .plain_sides = false});
    // Frame::add already measured heights, and instanced parts keep theirs.
    return kit.finish(856 * p.width * p.depth, {.compute_height = false, .ao_samples = 24, .ao_radius = 1.1f});
}
} // namespace

SIERRA_DEFINE_ASSET("log_cabin", "building.residential",
                    "Saddle-notched round-log cabin with chinked joints, fieldstone chimney, split-shake roof and timber porch", generate)
