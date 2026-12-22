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
using geom_ops::append_mesh;
constexpr auto granite = mat_id(B::SierraGranite), asphalt = mat_id(B::AsphaltWeathered);
constexpr auto zinc = mat_id(B::GalvanizedSteel), dark = mat_id(B::DarkInterior);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float walkZ = .15f, deep = 1.25f, curbW = .15f;
// Trough plan. The bench and footway face +Y.
constexpr float back = -1.02f, front = .20f, gauge = .14f, lowH = .47f, highH = .83f, seatZ = .455f;

float sq(float x) { return x * x; }

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

template <class Point> Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

// Assembly frame: X along the curb, Y toward the footway, Z up.
struct Frame {
    Mesh& m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(const Mat4& t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void ring(Vec3 p, float r, float gauge, float h, MaterialId id, int n = 40) const {
        append_mesh(m, geom_ops::make_hollow_cylinder(r - gauge, r, h, n, 1, id, part),
                    xf * Mat4::translation(p));
    }
    void tube(const std::vector<Vec3>& points, float r, MaterialId id, int n = 14) const {
        std::vector<Vec2> section;
        for (int i = 0; i < n; i++) section.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> path;
        for (Vec3 p : points) path.push_back({p, Vec2(1)});
        SweepOptions o;
        o.cap_ends = true;
        o.material = id;
        o.part = part;
        append_mesh(m, geom_ops::sweep_profile(section, path, o), xf);
    }
    // Six-sided patch between two surfaces, for curved plate and folded sheet.
    template <class Top, class Bottom>
    void shell(int nx, int ny, MaterialId id, Top top, Bottom bottom, float tint = 0) const {
        auto put = [&](int a, int b, auto f) {
            append_mesh(m, grid(a, b, id, part, [&](float u, float v, SurfaceAttrs&) { return f(u, v); }), xf, tint);
        };
        put(nx, ny, [&](float u, float v) { return top(u, v); });
        put(nx, ny, [&](float u, float v) { return bottom(1 - u, v); });
        for (int s : {0, 1}) {
            put(nx, 1, [&](float u, float v) { float q = s ? 1 - u : u; return lerp(bottom(q, s), top(q, s), v); });
            put(ny, 1, [&](float u, float v) { float q = s ? u : 1 - u; return lerp(bottom(s, q), top(s, q), v); });
        }
    }
    void pane(float w, float h, MaterialId id) const {
        Mesh p;
        p.default_material = id;
        p.default_part = part;
        p.positions = {{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}};
        p.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(m, p, xf);
    }
};

struct Bay {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float half = .5f * clampf(params.get_float("length", 6), 4.4f, 12.f);
    float end = half - .36f, split = half - 2.25f; // Trough end and the change in wall height.
    float wear = saturate(.35f * env.age + .65f * env.weathering);
    // Growing season peaks at midsummer. Perennials stand dry through winter.
    float green = smoothstep(.10f, .28f, env.season) * (1 - smoothstep(.66f, .84f, env.season)) * (1 - env.burn_severity);
    float bloom = std::exp(-sq((env.season - .5f) / .16f));
    float vigour = clampf(params.get_float("planting_density", 1), 0, 2) * lerpf(.72f, 1.06f, env.age) * (1 - .8f * env.burn_severity);
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 29;

    PartId wall = out.register_part("Precast planter walls", "structure.planter");
    PartId slat = out.register_part("Cedar seat and back", "furniture.bench");
    PartId bracket = out.register_part("Steel brackets", "furniture.bracket");
    PartId soil = out.register_part("Mulch bed", "ground.mulch");
    PartId grass = out.register_part("Ornamental grasses", "vegetation.grass");
    PartId shrub = out.register_part("Clipped shrubs", "vegetation.shrub");
    PartId flower = out.register_part("Salvia and groundcover", "vegetation.flower");
    PartId paver = out.register_part("Herringbone pavers", "ground.paving");
    PartId curb = out.register_part("Granite curb", "ground.curb");
    PartId litter = out.register_part("Leaves and grit", "ground.litter");

    MaterialId finish(MaterialId from, const char* name, Vec3 rgb, float nir, float rough, D detail, float bump, float scale) {
        auto m = out.custom_materials.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.anisotropy = 0;
        m.weathering_tint = lerp(rgb * .45f, {.085f, .076f, .058f}, .4f);
        return out.custom_materials.register_material(m);
    }
    MaterialId precast = finish(mat_id(B::LimeMortar), "honed_precast",
                                {params.get_float("concrete_r", .292f), params.get_float("concrete_g", .282f), params.get_float("concrete_b", .255f)},
                                .315f, .72f, D::LimeMortar, .10f, 58);
    MaterialId cedar = finish(mat_id(B::WeatheredTimber), "oiled_cedar",
                              lerp({.33f, .165f, .072f}, {.215f, .175f, .135f}, saturate(wear * 1.1f - .15f)), .48f, .62f, D::WoodGrain, .13f, 46);
    MaterialId steel = metal("charcoal_powdercoat", {.030f, .031f, .034f}, .46f, 0);
    MaterialId stainless = metal("stainless_fixing", {.50f, .49f, .46f}, .30f, .95f);
    MaterialId clay = finish(mat_id(B::WeatheredRedBrick), "clay_paver", {.205f, .105f, .072f}, .27f, .84f, D::BrickMasonry, .15f, 60);
    MaterialId umber = finish(mat_id(B::WeatheredRedBrick), "umber_paver", {.118f, .078f, .062f}, .17f, .82f, D::BrickMasonry, .15f, 60);
    MaterialId sand = finish(mat_id(B::LimeMortar), "joint_sand", {.14f, .118f, .09f}, .19f, .94f, D::LimeMortar, .3f, 120);
    MaterialId bark = finish(mat_id(B::PonderosaBarkOuter), "shredded_bark", {.105f, .056f, .031f}, .24f, .92f, D::WoodGrain, .3f, 70);
    MaterialId sealant = finish(dark, "joint_sealant", {.05f, .048f, .044f}, .07f, .8f, D::None, 0, 1);

    MaterialId metal(const char* name, Vec3 rgb, float rough, float metallic) {
        auto m = out.custom_materials.get(zinc);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, 1.1f * luminance(rgb));
        m.roughness = rough;
        m.metallic = metallic;
        m.anisotropy = 0;
        m.weathering_tint = {.075f, .046f, .03f};
        return out.custom_materials.register_material(m);
    }
    MaterialId leaf(const char* name, Vec3 rgb, float nir, Vec3 through, float nirThrough, bool live) {
        auto m = out.custom_materials.get(mat_id(live ? B::LiveGrass : B::DryGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nirThrough);
        return out.custom_materials.register_material(m);
    }
    MaterialId reed = leaf("feather_reed_blade", {.062f, .108f, .032f}, .50f, {.05f, .092f, .018f}, .34f, true);
    MaterialId straw = leaf("cured_reed", {.31f, .222f, .108f}, .47f, {.17f, .118f, .05f}, .33f, false);
    MaterialId plume = leaf("reed_plume", {.385f, .275f, .155f}, .52f, {.24f, .165f, .085f}, .34f, false);
    MaterialId blue = leaf("blue_fescue_blade", {.092f, .135f, .112f}, .46f, {.05f, .075f, .05f}, .29f, true);
    MaterialId box = leaf("boxwood_leaf", {.034f, .074f, .017f}, .50f, {.026f, .062f, .009f}, .31f, true);
    MaterialId spirea = leaf("spirea_leaf", {.105f, .152f, .024f}, .54f, {.088f, .125f, .013f}, .36f, true);
    MaterialId russet = leaf("autumn_leaf", {.215f, .082f, .025f}, .44f, {.14f, .042f, .010f}, .31f, false);
    MaterialId petal = leaf("salvia_floret", {.105f, .045f, .27f}, .50f, {.06f, .024f, .17f}, .34f, false);
    MaterialId ivy = leaf("trailing_vinca_leaf", {.044f, .094f, .024f}, .49f, {.03f, .072f, .011f}, .31f, true);

    Frame group(const char* name, PartId part, Mat4 xf = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto& g = out.instances.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return out.instances.size() - 1;
    }

    // Rain washes start at the arris; splash and soluble salts rise from the paving.
    void face(Frame f, Vec3 origin, Vec3 u, Vec3 v, Vec2 size, float tint, bool top) {
        int nx = std::max(4, int(size.x / .035f)), ny = std::max(3, int(size.y / .035f));
        append_mesh(f.m, grid(nx, ny, precast, wall, [&](float a, float b, SurfaceAttrs& s) {
            Vec3 p = origin + u * (a * size.x) + v * (b * size.y);
            float below = (1 - b) * size.y;
            float run = fbm(phase + p * Vec3{10, 10, .7f}, 4), cloud = fbm(phase + p * 1.8f, 4);
            float wash = top ? 0 : wear * std::exp(-3.1f * below) * saturate(.28f + 1.7f * run);
            float splash = top ? 0 : wear * std::exp(-11 * (p.z - walkZ)) * (.75f + .7f * cloud);
            s.color_jitter = clampf(tint + .75f * cloud - 1.05f * wash - .7f * splash, -1, 1);
            s.drip_factor = saturate(1.2f * wash);
            s.moisture = saturate((.5f * wash + .6f * splash) * env.moisture * 1.6f);
            s.wear = saturate(.9f * wash + .7f * splash + (top ? .35f * wear : 0));
            return p;
        }), f.xf);
    }

    // Precast wall unit along local X with a recessed plinth and eased arrises.
    void unit(Frame f, float w, float h, float tint) {
        f.box({0, 0, walkZ + h / 2 + .02f}, {w, gauge, h - .04f}, precast, .009f, tint);
        f.box({0, 0, walkZ - .11f}, {w - .02f, gauge - .05f, .36f}, precast, 0, -.4f);
        face(f, {-w / 2 + .010f, -gauge / 2 - .0006f, walkZ + .05f}, X, Z, {w - .02f, h - .06f}, tint, false);
        face(f, {w / 2 - .010f, gauge / 2 + .0006f, walkZ + .05f}, -X, Z, {w - .02f, h - .06f}, tint, false);
        face(f, {-w / 2 + .010f, -gauge / 2 + .010f, walkZ + h + .0006f}, X, Y, {w - .02f, gauge - .02f}, tint, true);
    }

    void trough() {
        auto f = group("Precast planter", wall);
        auto run = [&](Vec3 a, Vec3 b, float h, Seed key, bool ties) {
            float len = length(b - a);
            int n = std::max(1, int(std::lround(len / 1.32f)));
            Vec3 u = (b - a) / len;
            auto r = f.local(Mat4::from_basis(u, cross(Z, u), Z, a));
            for (int i = 0; i < n; i++) {
                Rng g(key.child(i));
                float tint = g.range(-.30f, .28f), lift = g.range(-.0015f, .0015f), w = len / n;
                auto p = r.offset(w * (i + .5f), 0, lift);
                unit(p, w - .009f, h, tint);
                if (i) p.box({-w / 2, 0, walkZ + h / 2}, {.02f, gauge - .012f, h - .012f}, sealant);
                if (!ties) continue;
                // Formwork tie sockets and vent pits on the exposed cast face.
                for (float s : {-1.f, 1.f}) {
                    auto t = p.local(at(s * w * .29f, -gauge / 2 - .0012f, walkZ + h * .62f) * Mat4::rotation_x(kHalfPi));
                    t.ring({0, 0, -.001f}, .016f, .004f, .0022f, precast, 20);
                    t.rod({}, {0, 0, .0006f}, .0125f, sealant, 20);
                }
                for (int k = 0; k < 16; k++) {
                    float x = g.range(-.46f, .46f) * w, z = walkZ + g.range(.08f, h - .05f), s = g.range(.0014f, .0040f);
                    p.rod({x, -gauge / 2 - .0008f, z}, {x, -gauge / 2 - .0014f, z}, s, sealant, 7);
                }
            }
        };
        float in = gauge / 2;
        // Units turn counterclockwise with the cast face outward.
        run({-end + gauge, back + in, 0}, {split, back + in, 0}, lowH, seed.child("back low"), true);
        run({split, back + in, 0}, {end - gauge, back + in, 0}, highH, seed.child("back high"), true);
        run({end - in, back, 0}, {end - in, front, 0}, highH, seed.child("end high"), true);
        run({end - gauge, front - in, 0}, {split, front - in, 0}, highH, seed.child("front high"), true);
        run({split, front - in, 0}, {-end + gauge, front - in, 0}, lowH, seed.child("front low"), true);
        run({-end + in, front, 0}, {-end + in, back, 0}, lowH, seed.child("end low"), true);
        run({split + in, back + gauge, 0}, {split + in, front - gauge, 0}, highH - .012f, seed.child("divider"), false);
        // Drainage outlets with stained lips.
        for (float x : {-end * .55f, split + .85f}) {
            auto a = f.local(at(x, back - .001f, walkZ + .085f) * Mat4::rotation_x(kHalfPi));
            a.as(bracket).ring({0, 0, -.004f}, .021f, .004f, .016f, stainless, 22);
            a.rod({}, {0, 0, .0012f}, .017f, sealant, 20);
        }
        bed(-end + gauge, split, lowH, 0);
        bed(split + gauge, end - gauge, highH, 1);
    }

    float mulch(float x, float y, float h) const {
        float edge = std::min({x + end - gauge, end - gauge - x, y - back - gauge, front - gauge - y});
        return walkZ + h - .062f + .045f * smoothstep(0, .3f, edge) + .028f * fbm(phase + Vec3{x, y, h} * 3.1f, 3);
    }
    std::array<size_t, 4> chips{};
    void bed(float x0, float x1, float h, int id) {
        auto f = group("Mulch", soil);
        float y0 = back + gauge - .004f, y1 = front - gauge + .004f;
        append_mesh(f.m, grid(int((x1 - x0) * 22), 24, bark, soil, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 p{lerpf(x0, x1, u), lerpf(y0, y1, v), 0};
            p.z = mulch(p.x, p.y, h) + .009f * gradient_noise(p * 34 + phase);
            a.color_jitter = clampf(1.1f * fbm(phase + p * 6, 3), -1, 1);
            a.moisture = .5f * env.moisture;
            return p;
        }), f.xf);
        int n = int((x1 - x0) * (y1 - y0) * 900);
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("chip", i + id * 100000));
            float x = r.range(x0 + .015f, x1 - .015f), y = r.range(y0 + .02f, y1 - .02f), yaw = r.uniform() * kTwoPi;
            float pitch = r.range(-.35f, .35f), k = r.range(.4f, 1.25f), tone = r.range(.45f, 1.55f);
            InstanceState st;
            st.tint_scale = {tone, tone * r.range(.88f, 1.15f), tone * r.range(.8f, 1.3f)};
            out.instances[chips[r.range_int(0, 3)]].add(at(x, y, mulch(x, y, h) + .008f) * Mat4::rotation_z(yaw) * Mat4::rotation_y(pitch) * Mat4::scale(k), st);
        }
    }

    void bench() {
        auto f = group("Cedar bench", slat);
        float x0 = -end + .16f, x1 = split - .10f, len = x1 - x0;
        int spans = std::max(2, int(std::lround(len / .82f)));
        Prototype p;
        p.name = "Countersunk screw";
        Mesh head;
        Frame h{head, bracket};
        h.rod({0, 0, -.004f}, {0, 0, .0008f}, .0055f, stainless, 12);
        h.rod({0, 0, .0006f}, {0, 0, .0010f}, .0024f, sealant, 6);
        p.meshes.push_back(std::move(head));
        size_t screw = repeat(std::move(p));
        auto board = [&](Frame a, float y, float z, float w, float t, Seed key) {
            // Two lengths butt over a central bracket, staggered by row.
            Rng r(key);
            float cut = x0 + len * (r.chance(.5f) ? float(spans / 2) / spans : float((spans + 1) / 2) / spans);
            for (int s : {0, 1}) {
                float a0 = s ? cut + .0015f : x0, a1 = s ? x1 : cut - .0015f;
                float tint = r.range(-.6f, .5f), bow = r.range(-.0018f, .0018f);
                a.box({(a0 + a1) / 2, y + bow, z}, {a1 - a0, w, t}, cedar, .0045f, tint);
                Vec3 shift{r.range(-9, 9), 0, 0};
                // Continuous figure along each board, silvered where it is rubbed and wet.
                append_mesh(a.m, grid(int((a1 - a0) * 30), 5, cedar, slat, [&](float u, float v, SurfaceAttrs& q) {
                    Vec3 g{lerpf(a0 + .005f, a1 - .005f, u), y + bow + (v - .5f) * (w - .010f), z + t / 2 + .0005f};
                    float grain = fbm(shift + phase + g * Vec3{2.1f, 95, 1}, 3), patch = fbm(shift + g * 2.7f, 3);
                    q.color_jitter = clampf(tint + 1.0f * grain + .4f * patch, -1, 1);
                    q.wear = wear * saturate(.18f + .5f * patch);
                    return g;
                }), a.xf);
            }
            for (int i = 0; i <= spans; i++) {
                float x = std::clamp(x0 + len * i / spans, x0 + .035f, x1 - .035f);
                for (float s : {-1.f, 1.f}) out.instances[screw].add(a.xf * at(x + s * .011f, y + s * w * .2f, z + t / 2 + .0006f));
            }
        };
        constexpr int rows = 7;
        for (int i = 0; i < rows; i++) board(f, front - .10f + .0775f * i, walkZ + seatZ + .037f, .066f, .038f, seed.child("seat", i));
        // Raked back on the outer half of the run.
        auto rake = f.local(at(0, front - .125f, walkZ + seatZ + .10f) * Mat4::rotation_x(1.36f));
        for (int i = 0; i < 3; i++) board(rake, .075f + .092f * i, .012f, .078f, .026f, seed.child("back", i));
        auto b = f.as(bracket);
        for (int i = 0; i <= spans; i++) {
            float x = std::clamp(x0 + len * i / spans, x0 + .035f, x1 - .035f);
            auto a = b.offset(x, 0, walkZ);
            // Folded plate: seat arm, tapered web and a bolted wall flange.
            a.box({0, front + .165f, seatZ + .010f}, {.052f, .56f, .012f}, steel, .002f);
            a.shell(1, 1, steel, [&](float u, float v) { return Vec3{(u - .5f) * .010f, lerpf(front + .008f, front + .42f, v), seatZ + .006f}; },
                    [&](float u, float v) { return Vec3{(u - .5f) * .010f, lerpf(front + .008f, front + .42f, v), seatZ - lerpf(.27f, .035f, v)}; });
            a.box({0, front + .006f, seatZ - .13f}, {.085f, .012f, .30f}, steel, .002f);
            for (float z : {seatZ - .05f, seatZ - .21f})
                for (float s : {-1.f, 1.f}) {
                    a.rod({s * .029f, front + .011f, z}, {s * .029f, front + .021f, z}, .0085f, stainless, 6);
                    a.rod({s * .029f, front + .010f, z}, {s * .029f, front + .013f, z}, .013f, stainless, 14);
                }
            rake.as(bracket).box({x, .15f, -.007f}, {.045f, .37f, .010f}, steel, .002f);
            a.box({0, front - .125f, seatZ + .055f}, {.045f, .012f, .11f}, steel, .002f);
        }
        b.box({(x0 + x1) / 2, front + .425f, walkZ + seatZ + .004f}, {len - .02f, .010f, .026f}, steel, .002f);
    }

    void paving() {
        auto f = group("Herringbone paving and curb", paver);
        float ex = half - curbW, ey = deep - curbW;
        f.box({0, 0, -.10f}, {2 * ex + .02f, 2 * ey + .02f, 2 * (walkZ + .10f) - .012f}, sand);
        constexpr float s = .1f, thick = .06f;
        auto lay = [&](float x0, float y0, float x1, float y1, Seed key, bool border) {
            x0 = std::max(x0, -ex + (border ? 0 : s));
            x1 = std::min(x1, ex - (border ? 0 : s));
            y0 = std::max(y0, -ey + (border ? 0 : s));
            y1 = std::min(y1, ey - (border ? 0 : s));
            if (x1 - x0 < .012f || y1 - y0 < .012f) return;
            float cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
            if (std::abs(cx) < end - .12f && cy > back + .12f && cy < front - .12f) return;
            Rng r(key);
            float tint = r.range(-.75f, .7f), settle = r.range(-.0024f, .0016f) - .003f * std::exp(-sq((cy - .82f) / .2f));
            float a = r.range(-.007f, .007f), b = r.range(-.007f, .007f);
            auto id = border || r.chance(.16f) ? umber : clay;
            f.local(at(cx, cy, walkZ - thick / 2 + settle) * Mat4::rotation_x(a) * Mat4::rotation_y(b))
                .box({}, {x1 - x0 - .0035f, y1 - y0 - .0035f, thick}, id, .0035f, tint);
        };
        int nx = int(ex / s) + 4, ny = int(ey / s) + 4, serial = 0;
        for (int j = -ny; j < ny; j++)
            for (int i = -nx; i < nx; i++) {
                int k = ((i - j) % 4 + 4) % 4;
                Seed key = seed.child("paver", serial++);
                if (k == 0) lay(i * s, j * s, (i + 2) * s, (j + 1) * s, key, false);
                if (k == 3) lay(i * s, j * s, (i + 1) * s, (j + 2) * s, key, false);
            }
        for (int side : {-1, 1}) {
            int n = int(std::lround(2 * ex / .2f));
            for (int i = 0; i < n; i++) {
                float a = side * (ey - s / 2);
                lay(-ex + 2 * ex * i / n, a - s / 2, -ex + 2 * ex * (i + 1) / n, a + s / 2, seed.child("border", i + side * 1000 + 5000), true);
            }
            n = int(std::lround((2 * ey - .2f) / .2f));
            for (int i = 0; i < n; i++) {
                float a = side * (ex - s / 2), l = 2 * ey - .2f;
                lay(a - s / 2, -ey + .1f + l * i / n, a + s / 2, -ey + .1f + l * (i + 1) / n, seed.child("flank", i + side * 1000 + 5000), true);
            }
        }
        auto c = f.as(curb);
        auto run = [&](Vec3 a, Vec3 b, Vec3 outward, Seed key) {
            float len = length(b - a);
            int n = std::max(1, int(std::lround(len / 1.02f)));
            Vec3 u = (b - a) / len;
            for (int i = 0; i < n; i++) {
                Rng r(key.child(i));
                float tint = r.range(-.5f, .5f), lift = r.range(-.003f, .003f);
                c.box(a + u * (len * (i + .5f) / n) + outward * (curbW / 2) + Z * (walkZ - .2f + lift),
                      abs_v(u) * (len / n - .007f) + abs_v(outward) * curbW + Z * .402f, granite, .011f, tint);
            }
        };
        run({-half, ey, 0}, {half, ey, 0}, Y, seed.child("curb", 0));
        run({-half, -ey, 0}, {half, -ey, 0}, -Y, seed.child("curb", 1));
        run({-ex, -ey, 0}, {-ex, ey, 0}, -X, seed.child("curb", 2));
        run({ex, -ey, 0}, {ex, ey, 0}, X, seed.child("curb", 3));
    }

    // Arching tussock: blades emerge from a tight crown and break under their own weight.
    Prototype tussock(const char* name, Seed key, int blades, float height, float spread, float width, MaterialId live, int culms) const {
        Prototype p;
        p.name = name;
        std::array<CurveSet, 3> set;
        std::array<MaterialId, 3> ids{live, straw, plume};
        for (int i = 0; i < 3; i++) {
            set[i].name = i == 2 ? "Seed heads" : i ? "Cured blades" : "Live blades";
            set[i].material = ids[i];
            set[i].part = grass;
        }
        for (int i = 0; i < blades; i++) {
            Rng r(key.child("blade", i));
            float a = r.uniform() * kTwoPi, lean = std::sqrt(r.uniform()), h = height * r.range(.55f, 1.08f) * (1 - .25f * lean);
            float base = .055f * spread * r.uniform(), twist = r.range(-.35f, .35f), w = width * r.range(.65f, 1.2f);
            float reach = spread * h * lean * r.range(.5f, .95f) * (1 + .35f * env.snow_load), sagging = r.range(.05f, .5f) * lean + .45f * env.snow_load;
            Vec3 d{std::cos(a), std::sin(a), 0}, s{-d.y, d.x, 0};
            std::vector<Vec3> path;
            std::vector<float> radius;
            for (int j = 0; j <= 6; j++) {
                float t = j / 6.f;
                path.push_back(d * (base + reach * t * t) + s * (twist * reach * t * t) + Vec3{.05f, -.03f, 0} * (h * t * t) + Z * (h * (t - sagging * t * t * t) - .02f));
                radius.push_back(w * (1 - .93f * std::pow(t, 2.2f)));
            }
            bool cured = r.chance(.09f + .91f * (1 - green));
            float tint = r.range(-.8f, .8f);
            set[cured ? 1 : 0].add_strand(path, radius, tint);
        }
        for (int i = 0; i < culms; i++) {
            Rng r(key.child("culm", i));
            float a = r.uniform() * kTwoPi, lean = r.range(.02f, .20f), h = height * r.range(1.22f, 1.55f);
            Vec3 d{std::cos(a), std::sin(a), 0};
            auto axis = [&](float t) { return d * (.03f + lean * h * t * t) + Vec3{.06f, -.03f, 0} * (h * t * t * t) + Z * (h * t); };
            std::vector<Vec3> path;
            std::vector<float> radius;
            for (int j = 0; j <= 5; j++) {
                path.push_back(axis(j / 5.f));
                radius.push_back(.0013f - .0006f * j / 5);
            }
            set[1].add_strand(path, radius, r.range(-.3f, .5f));
            for (int k = 0; k < 54; k++) {
                float t = r.range(.73f, .995f), b = r.uniform() * kTwoPi, fan = .030f * std::sin(kPi * std::pow((t - .72f) / .28f, .7f));
                Vec3 q = axis(t), e{std::cos(b) * fan * .55f, std::sin(b) * fan * .55f, .032f};
                set[2].add_strand({q, q + e * .6f, q + e}, {.0011f, .0014f, .0003f}, r.range(-.6f, .6f));
            }
        }
        for (auto& c : set)
            if (!c.empty()) p.curves.push_back(std::move(c));
        return p;
    }

    // Folded lanceolate leaf appended straight into the shrub prototype.
    static void blade(Mesh& m, Vec3 p, Vec3 axis, Vec3 up, float len, float wide, float tint) {
        Vec3 side = normalize(cross(axis, up)), n = cross(side, axis);
        uint32_t k = m.positions.size();
        const std::array<Vec3, 6> q{p, p + axis * (.38f * len) + side * wide + n * (.28f * wide), p + axis * (.45f * len) - n * (.05f * len),
                                    p + axis * (.38f * len) - side * wide + n * (.28f * wide), p + axis * len - n * (.16f * len), p + axis * (.45f * len) - n * (.05f * len)};
        const std::array<Vec2, 6> uv{Vec2{.5f, 0}, {1, .4f}, {.5f, .45f}, {0, .4f}, {.5f, 1}, {.5f, .45f}};
        for (int i = 0; i < 6; i++) {
            m.positions.push_back(q[i]);
            m.uvs.push_back(uv[i]);
            SurfaceAttrs a;
            a.color_jitter = tint;
            m.attrs.push_back(a);
        }
        m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k + 1, k + 4, k + 2, k, k + 5, k + 3, k + 5, k + 4, k + 3});
    }

    // Shoots fill an uneven shell so the crown shows gaps and inner shade.
    Prototype dome(const char* name, Seed key, Vec3 radii, int shoots, float len, MaterialId id) const {
        Prototype p;
        p.name = name;
        Mesh m;
        m.name = "Leaves";
        m.default_material = id;
        m.default_part = shrub;
        m.double_sided = true;
        CurveSet wood;
        wood.name = "Branches";
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = mat_id(B::PonderosaBarkFissure);
        wood.part = shrub;
        Vec3 shift = Rng(key.child("lobes")).unit_sphere() * 9;
        for (int i = 0; i < shoots; i++) {
            Rng r(key.child("shoot", i));
            Vec3 d = r.unit_sphere();
            d.z = d.z * .62f + .42f;
            d = normalize(d);
            float lump = 1 + .30f * gradient_noise(shift + d * 2.3f) + .14f * gradient_noise(shift + d * 6);
            float shell = std::pow(r.uniform(), .28f);
            Vec3 tip = d * radii * (lump * lerpf(.45f, 1.f, shell)) + Z * (.24f * radii.z);
            if (i % 9 == 0) wood.add_strand({{0, 0, -.03f}, tip * Vec3{.28f, .28f, .5f}, tip * .96f}, {.006f, .0035f, .0012f});
            int n = r.range_int(6, 10);
            Vec3 spray = normalize(d + r.unit_sphere() * .45f + Z * .35f);
            for (int j = 0; j < n; j++) {
                float a = 2.4f * j + r.uniform();
                Basis b = Basis::from_normal(spray);
                Vec3 out_dir = b.tangent * std::cos(a) + b.bitangent * std::sin(a);
                Vec3 axis = normalize(out_dir + spray * r.range(.25f, 1.1f));
                float l = len * r.range(.65f, 1.2f), tint = clampf(r.range(-.55f, .55f) + .5f * (shell - .8f), -1, 1);
                blade(m, tip - spray * (len * (.95f - .19f * j)), axis, spray, l, l * r.range(.25f, .33f), tint);
            }
        }
        geom_ops::compute_tangents(m);
        p.meshes.push_back(std::move(m));
        p.curves.push_back(std::move(wood));
        return p;
    }

    Prototype salvia(Seed key) const {
        Prototype p = dome("Salvia clump", key, {.17f, .17f, .16f}, 85, .042f, green > .25f ? spirea : russet);
        CurveSet stem, floret;
        stem.name = "Flower stems";
        floret.name = "Florets";
        stem.material = green > .25f ? reed : straw;
        floret.material = bloom > .25f ? petal : straw;
        stem.part = floret.part = flower;
        for (int i = 0; i < 34; i++) {
            Rng r(key.child("spike", i));
            Vec2 d = r.disk();
            float h = r.range(.32f, .50f);
            Vec3 a{d.x * .10f, d.y * .10f, .08f}, b{d.x * .26f, d.y * .26f, h};
            stem.add_strand({a, lerp(a, b, .55f) + Z * .02f, b}, {.0014f, .0011f, .0006f}, r.range(-.4f, .4f));
            for (int k = 0; k < 44; k++) {
                float t = r.range(.52f, 1.f), q = r.uniform() * kTwoPi, w = .012f * (1.25f - t);
                Vec3 c = lerp(a, b, t) + Z * (.02f * (1 - t)), e{std::cos(q) * w, std::sin(q) * w, .006f};
                floret.add_strand({c, c + e}, {.0021f, .0010f}, r.range(-.8f, .8f));
            }
        }
        p.curves.push_back(std::move(stem));
        p.curves.push_back(std::move(floret));
        return p;
    }

    // Vinca runners spill over the coping and hang down the cast face.
    void trailing(Seed key, Vec3 root, Vec3 outward, float topZ, float drop, Mesh& m, CurveSet& stems) const {
        Rng r(key);
        Vec3 side{-outward.y, outward.x, 0};
        float sway = r.range(-.16f, .16f), over = gauge + .05f + r.range(0, .05f), hang = drop * r.range(.45f, 1.05f);
        std::vector<Vec3> path{root, root + outward * .06f + Z * .05f};
        Vec3 crest = root + outward * over;
        crest.z = topZ + .018f;
        path.push_back(lerp(path.back(), crest, .55f) + Z * .02f);
        path.push_back(crest + side * (sway * .3f));
        for (int j = 1; j <= 5; j++) {
            float t = j / 5.f;
            path.push_back(crest + outward * (.03f + .012f * std::sin(9 * t + sway * 30)) + side * (sway * (.3f + .7f * t)) - Z * (hang * t));
        }
        stems.add_strand(path, std::vector<float>(path.size(), .0013f), 0);
        for (size_t j = 1; j < path.size(); j++) {
            Vec3 d = path[j] - path[j - 1];
            int n = std::max(2, int(length(d) / .017f));
            for (int i = 0; i < n; i++) {
                float a = r.range(-1.1f, 1.1f), t = (i + r.uniform()) / n, l = r.range(.020f, .036f), tint = r.range(-.7f, .6f);
                Vec3 axis = normalize(side * std::copysign(std::cos(a), i % 2 ? 1.f : -1.f) + outward * .55f + Z * std::sin(a));
                blade(m, path[j - 1] + d * t, axis, normalize(outward + Z * .8f), l, l * .30f, tint);
            }
        }
    }

    void planting() {
        std::array<size_t, 3> tall;
        std::array<size_t, 2> fescue, evergreen, gold, sage;
        for (int i = 0; i < 3; i++) tall[i] = repeat(tussock("Feather reed grass", seed.child("reed", i), 430, .82f, .62f, .0030f, reed, 26));
        for (int i = 0; i < 2; i++) {
            fescue[i] = repeat(tussock("Blue fescue", seed.child("fescue", i), 520, .27f, .95f, .0013f, blue, 0));
            evergreen[i] = repeat(dome("Boxwood", seed.child("box", i), {.30f, .30f, .27f}, 640, .024f, box));
            gold[i] = repeat(dome("Spirea", seed.child("spirea", i), {.29f, .29f, .25f}, 330, .036f, env.season > .7f && env.season < .9f ? russet : spirea));
            sage[i] = repeat(salvia(seed.child("salvia", i)));
        }
        auto plant = [&](size_t id, float x, float y, float h, float k, Seed key) {
            Rng r(key);
            float yaw = r.uniform() * kTwoPi, size = k * r.range(.86f, 1.14f) * std::sqrt(vigour), tone = r.range(.86f, 1.14f);
            float dx = r.range(-.05f, .05f), dy = r.range(-.04f, .04f), tilt = r.range(-.05f, .05f) + .25f * env.wind_damage;
            InstanceState st;
            st.tint_scale = {tone, tone, tone * r.range(.9f, 1.1f)};
            if (vigour > .05f)
                out.instances[id].add(at(x + dx, y + dy, mulch(x, y, h) - .012f) * Mat4::rotation_y(tilt) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        };
        // Reeds form the rear drift, evergreen mounds anchor the middle, low plants edge the seat.
        float x0 = -end + gauge + .30f, x1 = split - .28f, mid = (back + front) / 2;
        int n = std::max(3, int((x1 - x0) / .37f));
        for (int i = 0; i <= n; i++) {
            float x = lerpf(x0, x1, float(i) / n);
            Seed key = seed.child("drift", i);
            if (i % 3 != 2) plant(tall[i % 3], x, back + .34f, lowH, 1.f, key.child(0));
            else plant(evergreen[i / 3 % 2], x, back + .42f, lowH, 1.08f, key.child(0));
            if (i % 3 == 0) plant(gold[i / 3 % 2], x + .2f, mid + .06f, lowH, .82f, key.child(1));
            else plant(sage[i % 2], x + .18f, mid + .04f, lowH, 1.f, key.child(1));
            plant(fescue[i % 2], x - .08f, front - gauge - .16f, lowH, .95f, key.child(2));
            if (i < n) plant(fescue[(i + 1) % 2], x + .11f, mid - .02f, lowH, .8f, key.child(3));
        }
        float a = split + gauge, b = end - gauge;
        plant(evergreen[0], a + .32f, mid + .10f, highH, 1.12f, seed.child("raised", 0));
        plant(tall[1], (a + b) / 2, back + .42f, highH, .95f, seed.child("raised", 1));
        plant(evergreen[1], b - .34f, mid - .06f, highH, 1.02f, seed.child("raised", 2));
        plant(gold[1], (a + b) / 2 + .08f, front - .42f, highH, .8f, seed.child("raised", 3));
        plant(tall[2], b - .28f, back + .32f, highH, .8f, seed.child("raised", 4));
        plant(sage[0], a + .20f, back + .30f, highH, 1.05f, seed.child("raised", 5));
        plant(fescue[1], a + .74f, front - .30f, highH, .9f, seed.child("raised", 6));
        plant(fescue[0], b - .22f, front - .30f, highH, .95f, seed.child("raised", 7));

        auto& m = out.meshes.emplace_back();
        m.name = "Trailing vinca";
        m.default_material = ivy;
        m.default_part = flower;
        m.double_sided = true;
        CurveSet stems;
        stems.name = "Vinca runners";
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = reed;
        stems.part = flower;
        for (int i = 0; i < int(46 * std::min(1.4f, vigour)); i++) {
            Rng r(seed.child("runner", i));
            float x = i % 3 ? r.range(a + .05f, b - .05f) : r.range(a + .1f, a + .55f);
            trailing(seed.child("vinca", i), {x, front - gauge - .03f, walkZ + highH - .04f}, Y, walkZ + highH, .36f, m, stems);
        }
        for (int i = 0; i < int(20 * std::min(1.4f, vigour)); i++) {
            Rng r(seed.child("end runner", i));
            float y = r.range(back + .25f, front - .3f);
            trailing(seed.child("end vinca", i), {b - .03f, y, walkZ + highH - .04f}, X, walkZ + highH, .42f, m, stems);
        }
        if (m.empty()) out.meshes.pop_back();
        else {
            m.normals.clear();
            geom_ops::compute_tangents(m);
        }
        if (!stems.empty()) out.curves.push_back(std::move(stems));
    }

    void loose() {
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("bark chip", i));
            Vec3 h{r.range(.013f, .026f), r.range(.004f, .010f), r.range(.0020f, .0042f)};
            Prototype p;
            p.name = "Bark chip";
            auto m = geom_ops::make_beveled_box(h, .0012f, bark, soil);
            for (auto& v : m.positions) {
                v.z += 9 * v.x * v.x * (i % 2 ? 1 : -1);
                v.y *= 1 - 11 * std::abs(v.x) * (i > 1 ? 1 : .4f);
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            p.meshes.push_back(std::move(m));
            chips[i] = repeat(std::move(p));
        }
    }

    void debris() {
        std::array<size_t, 3> leaves;
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .5f);
            Prototype p;
            p.name = "Fallen leaf";
            auto m = grid(6, 8, russet, litter, [&](float u, float v, SurfaceAttrs&) {
                float s = 2 * u - 1, w = .022f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .7f))), .85f);
                return Vec3{s * w, .062f * (v - .5f), .003f + .013f * curl * (s * s + sq(2 * v - 1))};
            });
            m.double_sided = true;
            p.meshes.push_back(std::move(m));
            leaves[i] = repeat(std::move(p));
        }
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        for (int i = 0; i < int(48 + 420 * autumn); i++) {
            Rng r(seed.child("leaf", i));
            bool sheltered = r.chance(.6f);
            float x = r.range(-half + .2f, half - .2f), y = sheltered ? front + .02f + std::abs(r.normal(0, .10f)) : r.range(front + .05f, deep - .2f);
            float yaw = r.uniform() * kTwoPi, k = r.range(.6f, 1.2f), tone = r.range(.45f, 1.35f), hue = r.range(.8f, 1.7f);
            InstanceState st;
            st.tint_scale = {tone, tone * hue, tone};
            out.instances[leaves[i % 3]].add(at(x, y, walkZ + .002f) * Mat4::rotation_z(yaw) * Mat4::scale(k), st);
        }
        // Bark kicked over the wall collects along the plinth.
        for (int i = 0; i < 260; i++) {
            Rng r(seed.child("stray", i));
            float x = r.range(-end, end), y = r.chance(.5f) ? front + .015f + std::abs(r.normal(0, .09f)) : back - .015f - .4f * std::abs(r.normal(0, .09f));
            float yaw = r.uniform() * kTwoPi, k = r.range(.25f, .8f);
            if (y < -deep + curbW) continue;
            out.instances[chips[i % 4]].add(at(x, y, walkZ + .003f) * Mat4::rotation_z(yaw) * Mat4::scale(k));
        }
    }

    void build() {
        out.meshes.reserve(96); // Frames hold references into this list.
        loose();
        paving();
        trough();
        bench();
        planting();
        debris();
        CutoutVolume pad;
        pad.half_extents = {half + 1.6f, deep + 3.6f, 1};
        pad.blend_width = 1.8f;
        pad.surface_material = asphalt;
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 34;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = asphalt;
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 5;
        hint.preferred_target_z = .75f;
        out.estimated_mass_kg = 2380. * gauge * (4 * end * .62 + 3 * (front - back) * .62) + 1150. * 2 * end * (front - back - 2 * gauge) * .45 + 2300. * 4 * half * deep * .15;
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            // The footway drains to the street, so damp starts at the curb foot.
            if (m.name == "Herringbone paving and curb")
                for (size_t i = 0; i < m.attrs.size(); i++) m.attrs[i].height_above_ground = .12f + .8f * smoothstep(.02f, walkZ, m.positions[i].z);
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_planter_bench_bay";
    out.category = "structure.urban";
    Bay{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_planter_bench_bay", "structure.urban",
                    "Split-level precast planter with cedar slat bench, ornamental grasses, shrubs and herringbone paver apron",
                    generate)
