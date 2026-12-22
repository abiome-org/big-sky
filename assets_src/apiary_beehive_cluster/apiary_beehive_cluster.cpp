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
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

// Ten-frame Langstroth woodenware, metres.
constexpr float hiveW = .413f, hiveL = .505f, deepH = .244f, superH = .168f, wall = .019f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

M finish(MaterialLibrary& lib, B base, const char* name, Vec3 rgb, float nir, float rough, D detail) {
    auto m = lib.get(mat_id(base));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    // Loose or fibrous surfaces trap light and lack a coherent air-solid interface.
    if (detail == D::SoilGravel) m.ior = 1.17f;
    if (base == B::WeatheredTimber) m.ior = 1.3f;
    m.weathering_tint = rgb * .45f + Vec3{.04f, .034f, .024f};
    if (m.mat_class == MaterialClass::ThinFoliage) {
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .6f, nir * .6f);
        m.coat_weight = .06f;
        m.coat_roughness = .45f;
    }
    return lib.register_material(m);
}

// Regular grid with its own normals, so adjoining patches keep a hard arris.
template <class F> void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

void trim(Mesh& m) {
    if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
    geom_ops::ensure_attrs(m);
    // Nothing here is UV mapped, and shading derives its tangent from the normal.
    m.uvs.clear();
    m.tangents.clear();
    m.uvs.shrink_to_fit();
    m.tangents.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_materials.shrink_to_fit();
    m.face_parts.shrink_to_fit();
}

// Sawn stock with baked lengthwise figure. The shader's wood grain follows world Z only.
struct Timber {
    Mesh& mesh;
    M mat;
    PartId part;
    float grey;

    // Local X follows the grain, Y the width and Z the thickness.
    void plank(const Mat4& xf, Vec3 size, Seed key, float soil = 0, float bevel = .002f) const {
        Mesh m;
        Rng r(key);
        Vec3 off = r.unit_sphere() * 40, h = size * .5f, in{h.x, h.y - bevel, h.z - bevel};
        float tone = r.normal(0, .14f), drift = r.normal(0, .14f), ring = r.range(26, 60);
        float cup = r.normal(0, .0014f), warp = r.normal(0, .0018f), chipped = r.range(.0f, .02f);
        int nl = std::clamp(int(size.x / .022f), 3, 70), nw = std::clamp(int(size.y / .011f), 2, 12), nt = std::clamp(int(size.z / .012f), 1, 7);
        std::vector<std::pair<Vec3, bool>> raw;
        auto grid = [&](int nu, int nv, auto point, bool flip, bool end = false) {
            patch(m, nu, nv, [&](float u, float v) {
                Vec3 p = point(u, v);
                raw.push_back({p, end});
                float t = p.x / h.x, y = p.y / h.y;
                p.z += cup * y * y + warp * t * t;
                p.x -= std::copysign(chipped * smoothstep(.1f, .5f, gradient_noise(off + p * 31)) * smoothstep(.97f, 1, std::abs(t)), t);
                return p;
            }, flip);
        };
        for (float s : {-1.f, 1.f}) {
            grid(nl, nw, [&](float u, float v) { return Vec3{lerpf(-h.x, h.x, u), lerpf(-in.y, in.y, v), s * h.z}; }, s < 0);
            grid(nl, nt, [&](float u, float v) { return Vec3{lerpf(-h.x, h.x, u), s * h.y, lerpf(-in.z, in.z, v)}; }, s > 0);
            for (float t : {-1.f, 1.f})
                grid(nl, 1, [&](float u, float v) {
                    return Vec3{lerpf(-h.x, h.x, u), s * lerpf(h.y, in.y, v), t * lerpf(in.z, h.z, v)}; }, s * t > 0);
            grid(nw + 2, nt + 1, [&](float u, float v) { return Vec3{s * h.x, lerpf(-h.y, h.y, u), lerpf(-h.z, h.z, v)}; }, s < 0, true);
        }
        geom_ops::compute_normals(m);
        for (auto [p, end] : raw) {
            Vec3 q = p + off, w = xf.transform_point(p);
            float fine = fbm({q.x * 2.6f, q.y * 90, q.z * 90}, 3), cloud = fbm({q.x * 2.2f, q.y * 10, q.z * 10}, 3);
            float figure = std::sin(ring * kTwoPi * (q.y + .02f * gradient_noise(q * Vec3{2, 6, 6}) + .6f * q.z));
            float silver = saturate(grey + drift + .5f * cloud + .18f * fine);
            float gain = 1 + tone + .5f * fine + .09f * figure + .24f * cloud - (end ? .28f : 0);
            Vec2 n{h.x - std::abs(p.x) - .03f, std::abs(p.y) - h.y * .45f};
            float nail = smoothstep(.006f, .0035f, length(n)), bleed = .5f * smoothstep(.026f, .004f, length(n * Vec2{.45f, 1.3f}));
            Vec3 c = lerp({.215f, .135f, .075f}, {.205f, .19f, .165f}, silver) * std::max(.2f, gain);
            c = lerp(c, {.052f, .032f, .023f}, std::max(nail, bleed));
            float dirt = saturate(soil * (.7f + .8f * cloud + .4f * fine) + .55f * smoothstep(.12f, 0, w.z));
            m.vertex_albedo.emplace_back(lerp(c, {.085f, .062f, .04f}, dirt), lerpf(.32f * lerpf(1, gain, .6f), .17f, dirt));
        }
        m.default_material = mat;
        m.default_part = part;
        geom_ops::append_mesh(mesh, m, xf);
    }
};

struct Apiary {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    PartId boxPart, floorPart, lidPart, weightPart, palletPart, beePart, grassPart, flowerPart, soilPart, toolPart;
    M paint, raw, tin, brick, dirt, chitin, wing, cured, green, leaf, white, gold, violet, eye, leather;
    int hives;

    Apiary(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState e) : out(asset), seed(root), env(e) {
        hives = int(std::round(clampf(params.get_float("hives", 8), 2, 16)));
        boxPart = out.register_part("Brood boxes and honey supers", "apiary.hive_body");
        floorPart = out.register_part("Bottom boards", "apiary.floor");
        lidPart = out.register_part("Telescoping covers", "apiary.cover");
        weightPart = out.register_part("Lid weights", "apiary.weight");
        palletPart = out.register_part("Hive pallets", "apiary.pallet");
        beePart = out.register_part("Honey bees", "animal.insect");
        grassPart = out.register_part("Meadow grass", "vegetation.grass");
        flowerPart = out.register_part("Wildflowers", "vegetation.forb");
        soilPart = out.register_part("Worn earth", "ground.soil");
        toolPart = out.register_part("Bee smoker", "apiary.tool");
        auto& lib = out.custom_materials;
        paint = finish(lib, B::DefaultNeutral, "hive_exterior_latex", {.6f, .59f, .55f}, .62f, .52f, D::None);
        raw = finish(lib, B::WeatheredTimber, "hive_weathered_pine", {.21f, .18f, .14f}, .32f, .88f, D::None);
        tin = finish(lib, B::GalvanizedSteel, "hive_cover_zinc", {.36f, .365f, .36f}, .3f, .47f, D::CorrugatedMetal);
        auto z = lib.get(tin);
        z.metallic = .55f; // zinc carbonate patina scatters most of the reflection
        z.anisotropy = 0;
        z.weathering_tint = {.2f, .16f, .115f};
        lib.set_material(z);
        brick = finish(lib, B::WeatheredRedBrick, "hive_weight_brick", {.18f, .066f, .041f}, .25f, .88f, D::BrickMasonry);
        dirt = finish(lib, B::SierraSoil, "apiary_worn_soil", {.1f, .071f, .043f}, .16f, .94f, D::SoilGravel);
        chitin = finish(lib, B::DefaultNeutral, "honeybee_cuticle", {.12f, .06f, .018f}, .3f, .5f, D::None);
        wing = finish(lib, B::DryGrass, "honeybee_wing", {.3f, .28f, .23f}, .34f, .3f, D::None);
        cured = finish(lib, B::DryGrass, "apiary_grass_cured", {.25f, .19f, .092f}, .4f, .66f, D::FoliageNeedle);
        green = finish(lib, B::LiveGrass, "apiary_grass_green", {.058f, .098f, .027f}, .49f, .5f, D::FoliageNeedle);
        leaf = finish(lib, B::LiveGrass, "wildflower_leaf", {.052f, .09f, .03f}, .48f, .5f, D::FoliageNeedle);
        white = finish(lib, B::DryGrass, "daisy_ray", {.6f, .59f, .54f}, .62f, .6f, D::None);
        gold = finish(lib, B::DryGrass, "coreopsis_ray", {.56f, .325f, .018f}, .6f, .6f, D::None);
        violet = finish(lib, B::DryGrass, "vetch_floret", {.19f, .085f, .33f}, .55f, .6f, D::None);
        eye = finish(lib, B::DefaultNeutral, "flower_disc", {.3f, .15f, .012f}, .45f, .85f, D::None);
        leather = finish(lib, B::DefaultNeutral, "smoker_bellows", {.085f, .038f, .02f}, .24f, .7f, D::None);
    }

    InstanceState state(float snow = 1) const {
        InstanceState s;
        s.weathering = .25f * env.weathering;
        s.moisture = smoothstep(.35f, 1, env.moisture);
        s.scorch = env.burn_severity;
        s.snow = snow * env.snow_load;
        return s;
    }

    uint32_t prototype(const char* name, Mesh m) {
        Prototype p;
        p.name = name;
        trim(m);
        p.meshes.push_back(std::move(m));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        out.instances.push_back(std::move(g));
        return out.instances.size() - 1;
    }

    // A box-jointed hive body: scooped hand-holds, opened joints and paint that
    // lets go first at end grain, arrises and the handle ledge.
    Mesh body(float high, Seed key) const {
        Mesh m;
        m.default_material = paint;
        m.default_part = boxPart;
        Vec3 off = Rng(key).unit_sphere() * 40;
        int teeth = int(std::round(high / .0244f));
        float pitch = high / teeth;
        for (int side = 0; side < 4; ++side) {
            bool gable = side % 2 == 0; // short walls carry the frame rests and face the flight path
            float wide = gable ? hiveW : hiveL, deep = gable ? hiveL : hiveW;
            Mat4 turn = Mat4::rotation_z(kHalfPi * side);
            std::vector<Vec4> colours;
            Vec3 shift = off + X * (side * 7.f);
            patch(m, int(wide / .0062f), int(high / .0046f), [&](float u, float v) {
                float x = (u - .5f) * wide, z = v * high, in = 0;
                float hx = smoothstep(.056f, .048f, std::abs(x)), hz = (z - high * .6f) / .036f;
                float scoop = hx * (hz > 0 && hz < 1 ? hz * smoothstep(1.02f, .93f, hz) : 0.f);
                in += .0125f * scoop;
                float rim = wide * .5f - std::abs(x);
                int tooth = int(z / pitch);
                bool grain = (tooth + side) % 2; // this wall's own finger, seen end-on from the neighbour
                float level = std::abs(z - pitch * std::round(z / pitch));
                float line = rim < wall ? smoothstep(.0032f, .0006f, level) : 0;
                line = std::max(line, grain ? 0.f : smoothstep(.0045f, .001f, std::abs(rim - wall)));
                float edge = std::min(rim, std::min(z, high - z));
                in += .0012f * line + .0022f * smoothstep(.0045f, 0, edge) + (rim < wall && !grain ? .0004f : 0);
                Vec3 q{x, high, z};
                float swell = gradient_noise(shift + q * 5), fibre = gradient_noise(shift + Vec3{x * 9, 0, z * 190});
                float flake = fbm(shift + Vec3{x * 24, 0, z * 46}, 3), blotch = gradient_noise(shift + q * 8);
                float peel = .1f + .3f * env.weathering + .5f * flake + .22f * blotch + .55f * smoothstep(.024f, 0, edge) +
                             .24f * smoothstep(.06f, 0, z) + .35f * (scoop > .75f) + (rim < wall && !grain ? .1f : 0);
                peel = smoothstep(.62f, .74f, peel);
                in += .0005f * peel - .0006f * swell;
                Vec3 coat = Vec3{.61f, .6f, .56f} * (1 + .05f * fibre + .06f * blotch);
                // Dust and propolis streak downward from the hand-hold and joints.
                float streak = smoothstep(.1f, .5f, gradient_noise(shift + Vec3{x * 55, 1, z * 3}) + .2f) * (.2f + .4f * (hx * smoothstep(high * .6f, 0, z)));
                coat = lerp(coat, {.26f, .215f, .15f}, saturate(streak * (.3f + env.weathering) + .32f * smoothstep(.05f, 0, z + .02f * blotch)));
                Vec3 wood = lerp({.2f, .135f, .08f}, {.19f, .178f, .158f}, env.weathering) * (1 + .5f * fibre);
                Vec3 c = lerp(coat, wood, peel) * (1 - .55f * line);
                colours.emplace_back(c, lerpf(.62f, .33f, peel) * (1 - .5f * line));
                return turn.transform_point({x, -(deep * .5f - in), z});
            });
            m.vertex_albedo.insert(m.vertex_albedo.end(), colours.begin(), colours.end());
            for (float z : {0.f, high})
                patch(m, 2, 1, [&](float u, float v) {
                    m.vertex_albedo.emplace_back(Vec3{.17f, .125f, .08f}, .3f);
                    return turn.transform_point({(u - .5f) * wide, -(deep * .5f - .002f - v * wall), z});
                }, z == 0);
        }
        return m;
    }

    // Galvanized sheet folded over a wooden rim, dented by years of rocks.
    Mesh cover(Seed key) const {
        Mesh m;
        m.default_material = tin;
        m.default_part = lidPart;
        Vec3 off = Rng(key).unit_sphere() * 40;
        constexpr float w = .2255f, l = .278f, h = .058f, r = .0045f;
        auto tone = [&](Vec3 p, float edge) {
            float n = fbm(off + p * 9, 3), fine = gradient_noise(off + p * 75);
            float rust = smoothstep(.5f, .74f, .02f + .3f * env.weathering + .62f * n + .18f * fine + .26f * edge);
            Vec3 c = Vec3{.375f, .38f, .372f} * (1 + .2f * n + .13f * fine);
            c = lerp(c, {.25f, .225f, .185f}, saturate(.35f + 1.1f * gradient_noise(off * 2 + p * 5)) * .6f); // dried rain silt
            c = lerp(c, {.13f, .056f, .026f}, .85f * rust);
            m.vertex_albedo.emplace_back(c, lerpf(.3f, .18f, rust));
        };
        patch(m, 46, 56, [&](float u, float v) {
            Vec3 p{lerpf(-w + r, w - r, u), lerpf(-l + r, l - r, v), h};
            float rim = std::min(w - std::abs(p.x), l - std::abs(p.y));
            float dent = std::max(0.f, gradient_noise(off + p * 7.5f)) + .35f * gradient_noise(off + p * 19);
            p.z += -.0065f * dent * smoothstep(.004f, .05f, rim) + .0025f * smoothstep(.2f, 0, rim);
            tone(p, smoothstep(.02f, 0, rim));
            return p;
        });
        for (int s = 0; s < 4; ++s) {
            Mat4 turn = Mat4::rotation_z(kHalfPi * s);
            float a = s % 2 ? l : w, b = s % 2 ? w : l;
            patch(m, 40, 9, [&](float u, float v) {
                float x = lerpf(-a, a, u), t = v * 9, z, y;
                if (t > 6) { // rolled top arris
                    float q = (t - 6) / 3 * kHalfPi;
                    z = h - r + r * std::sin(q) + .0025f;
                    y = b - r + r * std::cos(q);
                } else {
                    z = lerpf(-.004f, h - r, t / 6);
                    y = b + .0025f * gradient_noise(off + Vec3{x * 9, z * 14, s * 5.f});
                }
                float in = t > 6 ? std::min(r, (t - 6) / 3 * r) : 0;
                Vec3 p = turn.transform_point({clampf(x, -a + in, a - in), -y, z});
                tone(p, smoothstep(.5f, 0, v) * .6f + .3f * smoothstep(.02f, 0, a - std::abs(x)));
                return p;
            });
        }
        // Underside closes the shell over the inner cover.
        patch(m, 2, 2, [&](float u, float v) {
            Vec3 p{lerpf(-w, w, u), lerpf(-l, l, v), h - .016f};
            m.vertex_albedo.emplace_back(Vec3{.12f, .085f, .05f}, .26f);
            return p;
        }, true);
        return m;
    }

    Mesh bottomBoard(Seed key) const {
        Mesh m;
        m.default_material = raw;
        m.default_part = floorPart;
        Timber t{m, raw, floorPart, .45f + .4f * env.weathering};
        auto along = Mat4::from_basis(Y, -X, Z, {});
        // The floor runs 55 mm past the front wall as a landing board.
        for (int i = 0; i < 3; ++i)
            t.plank(Mat4::translation({(i - 1) * .1385f, .028f, .0095f}) * along, {hiveL + .055f, .1365f, .019f}, key.child("floor", i), .3f);
        for (float s : {-1.f, 1.f}) {
            t.plank(Mat4::translation({s * (hiveW / 2 - .0095f), .0f, .0285f}) * along, {hiveL, .019f, .019f}, key.child("rail", s > 0));
            // Reducer blocks leave a central entrance the guard bees can hold.
            t.plank(Mat4::translation({s * .121f, hiveL / 2 - .012f, .0275f}), {.133f, .018f, .0165f}, key.child("reducer", s > 0));
        }
        t.plank(Mat4::translation({0, -hiveL / 2 + .0095f, .0285f}), {hiveW - .04f, .019f, .019f}, key.child("back"));
        return m;
    }

    Mesh pallet(Seed key) const {
        Mesh m;
        m.default_material = raw;
        m.default_part = palletPart;
        Timber t{m, raw, palletPart, .55f + .4f * env.weathering};
        Rng r(key);
        auto cross_ = Mat4::from_basis(Y, -X, Z, {});
        for (int i = 0; i < 3; ++i) {
            t.plank(Mat4::translation({(i - 1) * .58f, 0, .061f}) * cross_, {1.02f, .038f, .088f}, key.child("stringer", i), .25f);
            float y = (i - 1) * .45f;
            t.plank(Mat4::translation({0, y, .008f}), {1.2f, .095f, .017f}, key.child("skid", i), .6f);
        }
        for (int i = 0; i < 7; ++i) {
            float w = r.range(.088f, .104f), a = r.normal(0, .009f), j = r.normal(0, .004f), x = r.normal(0, .004f);
            t.plank(Mat4::translation({x, -.46f + i * .1533f + j, .1135f}) * Mat4::rotation_z(a), {1.2f, w, .0165f}, key.child("deck", i), .16f);
        }
        return m;
    }

    std::vector<Vec3> entrances;

    void yard() {
        std::array<uint32_t, 3> deep, shallow, lid, base, skid;
        for (int i = 0; i < 3; ++i) {
            deep[i] = prototype("Deep brood box", body(deepH, seed.child("deep", i)));
            shallow[i] = prototype("Medium honey super", body(superH, seed.child("super", i)));
            lid[i] = prototype("Telescoping cover", cover(seed.child("lid", i)));
            base[i] = prototype("Bottom board", bottomBoard(seed.child("base", i)));
            skid[i] = prototype("Weathered pallet", pallet(seed.child("pallet", i)));
        }
        Mesh slab = geom_ops::make_beveled_box({.0965f, .046f, .029f}, .003f, brick, weightPart);
        auto block = prototype("Lid brick", std::move(slab));
        std::array<uint32_t, 3> rock;
        for (int i = 0; i < 3; ++i) {
            RockOptions o;
            o.subdivisions = 4;
            o.material = mat_id(i == 1 ? B::SierraGraniteMossy : B::SierraGranite);
            o.part = weightPart;
            rock[i] = prototype("Lid stone", geom_ops::make_displaced_rock(seed.child("stone", i), {.105f, .08f, .058f}, o));
        }
        // Beekeepers buy whatever mis-tinted exterior paint is on offer.
        constexpr Vec3 tints[] = {{1, 1, 1},          {.60f, .80f, .93f}, {.98f, .98f, .95f}, {1.02f, .86f, .5f},
                                  {.66f, .86f, .67f}, {1, 1, 1},          {1.0f, .70f, .60f}, {.95f, .97f, 1}, {.75f, .72f, .9f}};
        int pallets = (hives + 1) / 2;
        float step = 1.49f;
        for (int i = 0; i < hives; ++i) {
            int k = i / 2;
            Rng r(seed.child("hive", i)), q(seed.child("stand", k));
            float px = (k - (pallets - 1) * .5f) * step + q.normal(0, .035f), py = -.22f + q.normal(0, .07f), yaw = q.normal(0, .035f);
            float pitch = q.normal(.008f, .006f), roll = q.normal(0, .009f);
            Mat4 stand = Mat4::translation({px, py, -.012f}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(-pitch) * Mat4::rotation_y(roll);
            auto wood = state();
            if (i % 2 == 0) {
                wood.tint_scale = Vec3(q.range(.8f, 1.1f));
                out.instances[skid[k % 3]].add(stand * Mat4::rotation_z(k % 2 ? kPi : 0), wood);
            }
            float turn = r.normal(0, .022f), dx = r.normal(0, .012f), dy = r.normal(.07f, .018f);
            Mat4 at = stand * Mat4::translation({(i % 2 ? .292f : -.292f) + dx, dy, .1225f}) * Mat4::rotation_z(turn);
            wood.tint_scale = Vec3(r.range(.8f, 1.12f));
            out.instances[base[r.range_int(0, 2)]].add(at, wood);
            entrances.push_back(at.transform_point({0, hiveL / 2, .026f}));
            float z = .038f;
            // Stack heights follow colony strength: nucs to three-super producers.
            constexpr int broods[] = {2, 1, 2, 2, 1, 2, 2, 1}, supers[] = {1, 1, 3, 0, 2, 2, 1, 1};
            int nb = broods[i % 8], n = nb + supers[i % 8], main = i % 9;
            for (int b = 0; b < n; ++b) {
                bool brood = b < nb;
                float a = r.normal(0, .006f), ox = r.normal(0, .0022f), oy = r.normal(0, .0025f);
                int kind = r.range_int(0, 2), hue = r.chance(.3f) ? r.range_int(0, 8) : main;
                bool flip = r.chance(.5f);
                auto s = state(.6f);
                float fade = r.range(.86f, 1.04f);
                s.tint_scale = tints[hue] * fade;
                s.nir_scale = fade;
                out.instances[(brood ? deep : shallow)[kind]].add(at * Mat4::translation({ox, oy, z}) * Mat4::rotation_z(a + (flip ? kPi : 0)), s);
                z += (brood ? deepH : superH) + .0008f;
            }
            float tilt = r.normal(0, .006f), swing = r.normal(0, .013f);
            Mat4 top = at * Mat4::translation({0, 0, z - .032f}) * Mat4::rotation_z(swing) * Mat4::rotation_y(tilt);
            auto metal = state();
            metal.tint_scale = Vec3(r.range(.82f, 1.08f));
            out.instances[lid[r.range_int(0, 2)]].add(top, metal);
            float wx = r.range(-.05f, .05f), wy = r.range(-.06f, .06f), spin = r.uniform() * kTwoPi;
            auto s = state();
            s.tint_scale = Vec3(r.range(.75f, 1.1f));
            if (i % 5 == 1 || i % 5 == 4) {
                Mat4 b = top * Mat4::translation({wx, wy, .0865f}) * Mat4::rotation_z(spin * .12f);
                out.instances[block].add(b, s);
                if (i % 2) out.instances[block].add(b * Mat4::translation({.02f, .104f, 0}) * Mat4::rotation_z(.17f), s);
            } else {
                float grow = r.range(.85f, 1.25f);
                out.instances[rock[r.range_int(0, 2)]].add(top * Mat4::translation({wx, wy, .058f + .040f * grow}) * Mat4::rotation_z(spin) * Mat4::scale(grow), s);
            }
        }
        smoker({-1.5f * .5f * step + .43f, .325f, .11f});
    }

    void smoker(Vec3 p) {
        // Left standing at the end of a pallet between two inspections.
        Mesh m;
        m.default_part = toolPart;
        m.default_material = tin;
        auto tube = [&](Vec3 a, Vec3 b, float r0, float r1, M mat) {
            auto f = Basis::from_normal(b - a);
            geom_ops::append_mesh(m, geom_ops::make_cylinder(r0, r1, length(b - a), 32, 1, mat, toolPart), Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
        };
        p = p + Vec3{0, .0f, .012f};
        tube(p, p + Z * .165f, .05f, .05f, tin);
        for (float z : {.006f, .08f, .158f}) tube(p + Z * z, p + Z * (z + .006f), .0525f, .0525f, tin);
        tube(p + Z * .165f, p + Vec3{.03f, .02f, .225f}, .052f, .03f, tin);
        tube(p + Vec3{.03f, .02f, .222f}, p + Vec3{.062f, .042f, .25f}, .029f, .015f, tin);
        for (int i = 0; i < 5; ++i)
            geom_ops::append_mesh(m, geom_ops::make_beveled_box({.05f - .003f * (i % 2), .006f, .066f - .003f * (i % 2)}, .003f, i % 4 ? leather : raw, toolPart),
                                  Mat4::translation(p + Vec3{0, -.075f - .011f * i, .085f}) * Mat4::rotation_x(.05f * i - .1f));
        auto id = prototype("Bee smoker", std::move(m));
        out.instances[id].add({}, state());
    }

    void bees() {
        if (env.season < .15f || env.season > .9f || env.burn_severity > .3f || env.snow_load > .3f) return;
        Mesh m;
        m.default_part = beePart;
        m.default_material = chitin;
        std::vector<Vec4> tone;
        auto blob = [&](Vec3 c, Vec3 r, bool banded) {
            patch(m, 14, 9, [&](float u, float v) {
                float a = u * kTwoPi, b = v * kPi;
                Vec3 q{std::sin(b) * std::cos(a), -std::cos(b), std::sin(b) * std::sin(a)};
                float band = banded ? smoothstep(-.2f, .3f, std::sin(q.y * 9)) : .45f;
                tone.emplace_back(lerp(Vec3{.018f, .011f, .007f}, Vec3{.27f, .135f, .032f}, band), .28f);
                return c + q * r;
            });
        };
        blob({0, -.0044f, .0032f}, {.0021f, .0043f, .002f}, true);
        blob({0, .0012f, .0038f}, {.0021f, .0023f, .002f}, false);
        blob({0, .0043f, .0032f}, {.0017f, .0011f, .0015f}, false);
        geom_ops::compute_normals(m);
        m.vertex_albedo = std::move(tone);
        Prototype p;
        p.name = "Honey bee";
        trim(m);
        p.meshes.push_back(std::move(m));
        CurveSet wings, legs;
        wings.material = wing;
        legs.material = chitin;
        wings.part = legs.part = beePart;
        for (float s : {-1.f, 1.f}) {
            wings.add_strand({{s * .001f, .001f, .0056f}, {s * .0042f, -.003f, .0062f}, {s * .0062f, -.0072f, .0058f}}, {.0005f, .0017f, .0007f});
            for (int i = 0; i < 3; ++i) {
                float y = .0022f - .002f * i;
                legs.add_strand({{s * .001f, y, .003f}, {s * .0033f, y + .0006f * (1 - i), .0034f}, {s * .0044f, y + .0014f * (1 - i), 0}}, {.0003f, .00025f, .0002f});
            }
        }
        p.curves.push_back(std::move(wings));
        p.curves.push_back(std::move(legs));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        for (size_t h = 0; h < entrances.size(); ++h) {
            Rng r(seed.child("bees", h));
            Vec3 e = entrances[h];
            int walking = r.range_int(9, 18), flying = r.range_int(6, 12);
            for (int i = 0; i < walking + flying; ++i) {
                float yaw = r.uniform() * kTwoPi, tilt = 0, size = r.range(.95f, 1.12f);
                Vec3 q;
                if (i < walking && i % 3) { // on the landing board
                    float x = r.normal(0, .055f), y = r.range(.004f, .05f);
                    q = e + Vec3{clampf(x, -.18f, .18f), y, -.0066f};
                } else if (i < walking) { // hanging about on the front wall
                    float x = r.normal(0, .07f), z = .013f + std::abs(r.normal(0, .06f));
                    InstanceState s;
                    g.add(Mat4::translation(e + Vec3{clampf(x, -.17f, .17f), .0045f, z}) * Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
                    continue;
                } else { // foragers on the climbing flight line
                    float d = r.uniform(), x = r.normal(0, .07f + .22f * d), z = r.normal(.05f, .04f + .12f * d);
                    q = e + Vec3{x, .1f + .95f * d, std::max(.02f, z + .42f * d * d)};
                    yaw = r.normal(r.chance(.5f) ? kPi : 0, .5f);
                    tilt = .3f;
                }
                InstanceState s;
                s.tint_scale = Vec3(r.range(.75f, 1.25f));
                g.add(Mat4::translation(q) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt) * Mat4::scale(size), s);
            }
        }
        out.instances.push_back(std::move(g));
    }

    uint32_t bunch(Seed key, int blades, float radius, float tall, float splay, float live, int culms) {
        Prototype p;
        p.name = "Grass crown";
        p.curves.resize(2);
        for (int j = 0; j < 2; ++j) {
            p.curves[j].material = j ? green : cured;
            p.curves[j].part = grassPart;
        }
        for (int i = 0; i < blades + culms; ++i) {
            Rng r(key.child("blade", i));
            bool culm = i >= blades;
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * radius, away = Vec3{d.x, d.y, 0} * .8f + radial(r.uniform() * kTwoPi) * .5f;
            float h = tall * r.range(.42f, 1.f) * (culm ? 1.5f : 1.f), arc = splay * r.range(.35f, 1.2f) * (culm ? .5f : 1.f);
            float w = culm ? .0007f : r.range(.0009f, .0021f), tint = r.range(-.9f, .75f);
            auto& set = p.curves[!culm && r.chance(live)];
            Vec3 a = root + away * (h * arc * .18f) + Z * (h * .5f), b = root + away * (h * arc * .55f) + Z * (h * (.86f - .12f * arc));
            Vec3 c = root + away * (h * arc) + Z * (h * (1 - .42f * arc));
            set.add_strand({root - Z * .02f, a, b, c}, {w, w, w * .75f, .0001f}, tint);
            for (int k = 0; culm && k < 12; ++k) {
                Vec3 q = lerp(b, c, .1f + .075f * k), o = radial(k * 2.4f) * .009f + normalize(c - b) * .018f;
                set.add_strand({q, q + o * .6f, q + o}, {.0004f, .0016f, .0003f}, tint);
            }
        }
        return out.add_prototype(std::move(p));
    }

    // kind 0 ox-eye daisy, 1 coreopsis, 2 purple vetch
    uint32_t flower(Seed key, int kind) {
        Prototype p;
        p.name = kind == 0 ? "Ox-eye daisy" : kind == 1 ? "Coreopsis" : "Purple vetch";
        p.curves.resize(2);
        p.curves[0].material = leaf;
        p.curves[1].material = kind == 0 ? white : kind == 1 ? gold : violet;
        for (auto& c : p.curves) c.part = flowerPart;
        Mesh discs;
        discs.default_material = eye;
        discs.default_part = flowerPart;
        Rng r(key);
        for (int s = 0; s < (kind == 2 ? 6 : 5); ++s) {
            float h = r.range(.2f, .4f), a = r.uniform() * kTwoPi, lean = r.range(.08f, .3f), open = r.range(.015f, .021f);
            auto stem = [&](float t) { return radial(a) * (.02f + lean * h * t * t) + Z * (h * t - .015f); };
            p.curves[0].add_strand({stem(0), stem(.35f), stem(.7f), stem(1)}, {.0016f, .0014f, .0012f, .0009f});
            for (int i = 0; i < 12; ++i) {
                float t = .04f + .062f * i, l = .06f * (1.15f - t), b = i * 2.4f + a;
                Vec3 q = stem(t), v = radial(b) * l + Z * (l * .55f);
                p.curves[0].add_strand({q, q + v * .55f + Z * .005f, q + v}, {.0011f, .0038f, .0004f}, r.range(-.6f, .6f));
            }
            Vec3 top = stem(1), axis = normalize(top - stem(.9f) + Vec3{r.normal(0, .02f), .01f, .012f});
            auto f = Basis::from_normal(axis);
            if (kind == 2) {
                for (int i = 0; i < 46; ++i) {
                    float t = i / 46.f;
                    Vec3 q = stem(.72f + .3f * t), v = (radial(i * 2.4f) - Z * .35f) * (.011f * (1.1f - .6f * t));
                    p.curves[1].add_strand({q, q + v * .6f, q + v}, {.0009f, .0024f, .0009f}, r.range(-.8f, .6f));
                }
                continue;
            }
            int rays = kind ? 8 : 19;
            for (int i = 0; i < rays; ++i) {
                float b = kTwoPi * i / rays + r.range(-.05f, .05f), droop = r.range(-.12f, .1f), w = kind ? .0052f : .0024f;
                Vec3 d = f.to_world(radial(b));
                p.curves[1].add_strand({top + d * .004f, top + d * (open * .6f) + axis * .0015f, top + d * open + axis * (open * droop)},
                                       {w * .55f, w, w * .72f}, r.range(-.4f, .4f));
            }
            Mesh disc;
            disc.default_material = eye;
            disc.default_part = flowerPart;
            patch(disc, 14, 4, [&](float u, float v) {
                float q = v * kHalfPi;
                return top + f.to_world(radial(u * kTwoPi) * (.0062f * std::sin(q)) + Z * (.0036f * std::cos(q)));
            });
            geom_ops::append_mesh(discs, disc);
        }
        if (!discs.empty()) {
            trim(discs);
            p.meshes.push_back(std::move(discs));
        }
        return out.add_prototype(std::move(p));
    }

    void ground() {
        Mesh m;
        m.default_material = dirt;
        m.default_part = soilPart;
        Vec3 off = Rng(seed.child("soil")).unit_sphere() * 30;
        float half = (hives + 1) / 2 * .745f + .25f;
        // The keeper works from behind and bees keep the flight side bare.
        patch(m, int(half * 34), 56, [&](float u, float v) {
            Vec3 q{lerpf(-half, half, u), lerpf(-1.25f, .95f, v), 0};
            float rim = std::max(std::abs(q.x) / half, std::abs(q.y + .15f) / 1.02f) + .3f * fbm(off + q * 1.4f, 3);
            float grit = fbm(off + q * 8, 4);
            return q + Z * (lerpf(-.05f, .008f, smoothstep(1.0f, .74f, rim)) + .012f * grit);
        });
        auto id = prototype("Worn earth", std::move(m));
        out.instances[id].add({}, state());
    }

    void meadow() {
        float dormant = std::max(smoothstep(.16f, .05f, env.season), smoothstep(.72f, .9f, env.season));
        float live = saturate(.68f + .3f * smoothstep(.55f, .3f, env.season) + .3f * (env.moisture - .25f)) * (1 - .9f * dormant);
        float bloom = 1 - dormant, burn = smoothstep(.45f, .8f, env.burn_severity);
        std::array<InstanceGroup, 13> sets;
        for (int i = 0; i < 3; ++i) sets[i].prototype_index = bunch(seed.child("bunch", i), 120 + 20 * i, .05f + .01f * i, .2f + .045f * i, .7f, live, 6);
        for (int i = 3; i < 7; ++i) sets[i].prototype_index = bunch(seed.child("turf", i), 230, .16f, .055f + .02f * (i - 3), .9f, live, 0);
        for (int i = 7; i < 13; ++i) sets[i].prototype_index = flower(seed.child("flower", i), (i - 7) % 3);
        Vec3 off = Rng(seed.child("cover")).unit_sphere() * 25;
        float span = (hives + 1) / 2 * .745f, hx = span + .38f;
        auto sow = [&](int kind, Vec3 p, Rng& r, float size) {
            float yaw = r.uniform() * kTwoPi, grow = size * r.range(.74f, 1.22f), tone = r.range(.78f, 1.14f);
            auto s = state(.7f);
            s.weathering = 0;
            s.tint_scale = Vec3{tone, tone * r.range(.96f, 1.04f), tone * r.range(.88f, 1.05f)};
            sets[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(grow * (1 - .6f * burn)), s);
        };
        auto margin = [&](Vec3 q) { return std::pow(std::pow(std::abs(q.x) / hx, 4.f) + std::pow(std::abs(q.y) / 1.78f, 4.f), .25f) + .2f * gradient_noise(off + q * 1.1f); };
        // Under and between the pallets, and the short sward around them.
        for (int i = 0; i < int(hx * 1100); ++i) {
            Rng r(seed.child("sod", i));
            float x = r.range(-hx, hx) * 1.08f, y = r.range(-1.85f, 1.9f), pick = r.uniform();
            Vec3 q{x, y, -.004f};
            bool stand = std::abs(x) < span + .02f && y > -.68f && y < .2f;
            float worn = smoothstep(.75f, .3f, std::abs(y - .42f)) * smoothstep(span + .3f, span - .1f, std::abs(x)) * .55f;
            float cover = smoothstep(1.06f, .5f, margin(q)) * (1 - worn) * (1 + .7f * gradient_noise(off + q * 2.1f));
            if (stand || pick > cover) continue;
            sow(r.range_int(3, 6), q, r, 1);
        }
        for (int i = 0; i < int(hx * 175); ++i) {
            Rng r(seed.child("tall", i));
            float x = r.range(-hx, hx), y = r.range(-1.7f, 1.75f), pick = r.uniform();
            Vec3 q{x, y, -.003f};
            // Taller growth is strimmed off the flight path and kept off the hive fronts.
            bool stand = std::abs(x) < span - .02f && y > -.85f && y < .95f;
            float drift = gradient_noise(off * 2 + q * 1.3f);
            if (stand || pick > smoothstep(1.06f, .66f, margin(q)) * (.68f + drift)) continue;
            bool bloomHere = r.chance(.72f * bloom);
            int hue = (drift > .16f ? 0 : drift < -.12f ? 2 : 1) + (r.chance(.5f) ? 3 : 0);
            if (r.chance(.25f)) hue = r.range_int(0, 5);
            sow(bloomHere ? 7 + hue : r.range_int(0, 2), q, r, y > .9f ? .72f : 1);
        }
        for (int i = 0; i < int(span * 26); ++i) {
            // Uncut tufts survive hard against the pallet edges.
            Rng r(seed.child("edge", i));
            float x = r.range(-span, span), pick = r.uniform();
            bool front = r.chance(.45f);
            float y = front ? r.range(.32f, .4f) : r.range(-.9f, -.78f);
            if (pick < .4f) sow(r.range_int(0, 2), {x, y, -.003f}, r, front ? .52f : .95f);
            else sow(r.range_int(4, 6), {x, y, -.003f}, r, 1);
        }
        for (auto& g : sets)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        yard();
        bees();
        ground();
        meadow();
        std::erase_if(out.instances, [](const InstanceGroup& g) { return !g.count(); });
        CutoutVolume grade;
        grade.half_extents = {(hives + 1) / 2 * .745f + .3f, 1.5f, 1};
        grade.blend_width = 3;
        out.cutouts.push_back(grade);
        auto& h = out.terrain_hint;
        h.patch_radius = 20;
        h.slope_deg = .8f;
        h.relief_amplitude = .22f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 7;
        h.grass_density = 5;
        h.preferred_camera_dist = 10;
        h.preferred_target_z = .55f;
        geom_ops::populate_surface_attrs(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 74.0 * hives + 19.0 * ((hives + 1) / 2);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "apiary_beehive_cluster";
    out.category = "structure.agricultural";
    Apiary(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("apiary_beehive_cluster", "structure.agricultural",
                    "Beekeeper's yard of painted Langstroth hives on weathered pallets in a wildflower meadow",
                    generate_asset)
