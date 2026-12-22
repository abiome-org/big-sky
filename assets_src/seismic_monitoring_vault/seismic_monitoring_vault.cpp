#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Points = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }
Vec3 polar(float a, float r, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

// A mesh, a semantic part and a local frame to build in.
struct Pen {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Pen as(PartId id) const { return {mesh, id, xf}; }
    Pen to(const Mat4& t) const { return {mesh, part, xf * t}; }
    Pen off(float x, float y, float z) const { return to(at(x, y, z)); }
    // Elevation frame: +X along the wall, +Y outward at heading a, +Z up.
    Pen facing(float a, Vec3 origin) const {
        Vec3 n = polar(a, 1);
        return to(Mat4::from_basis(cross(n, Z), n, Z, origin));
    }
    void add(const Mesh& m, const Mat4& t = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, m, xf * t, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), Mat4::translation(c), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10, float r1 = -1) const {
        auto f = Basis::from_normal(b - a);
        add(geom_ops::make_cylinder(r, r1 < 0 ? r : r1, length(b - a), n, 1, id, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Tube through a list of points with ball joints at the corners.
    void bend(const Points& path, float r, MaterialId id, int n = 10) const {
        for (size_t i = 0; i + 1 < path.size(); i++) {
            rod(path[i], path[i + 1], r, id, n);
            if (i) to(Mat4::translation(path[i])).lathe({{0, -r}, {r * .7f, -r * .7f}, {r, 0}, {r * .7f, r * .7f}, {0, r}}, id, n);
        }
    }
    void drum(float r0, float r1, float z0, float z1, MaterialId id, int n = 32, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, z1 - z0, n, 1, id, part), at(0, 0, z0), tint);
    }
    void ring(float r, float gauge, float z0, float z1, MaterialId id, int n = 48) const {
        add(geom_ops::make_hollow_cylinder(r - gauge, r, z1 - z0, n, 1, id, part), at(0, 0, z0));
    }
    static Mat4 along(Vec3 a, Vec3 b, Vec3 up = Z) {
        Vec3 u = normalize(b - a);
        if (std::abs(dot(u, up)) > .97f) up = std::abs(u.x) < .7f ? X : Y;
        Vec3 v = normalize(cross(up, u));
        return Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f);
    }
    // Rectangular bar from a to b, w across and h along the up vector.
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId id, Vec3 up = Z, float bevel = 0) const {
        add(geom_ops::make_beveled_box({length(b - a) * .5f, w * .5f, h * .5f}, bevel, id, part),
            along(a, b, up));
    }
    // Solid of revolution. The section runs from the bottom, out and up to
    // the top. A repeated point starts a new smoothing group.
    void lathe(const Outline& section, MaterialId id, int n = 32, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (size_t j = 0; j < section.size(); j++) {
            bool crease = j && length(section[j] - section[j - 1]) < 1e-6f;
            for (int i = 0; i < n; i++) {
                m.positions.push_back(polar(kTwoPi * i / n, section[j].x, section[j].y));
                if (!j || crease) continue;
                uint32_t c = j * n + i, d = j * n + (i + 1) % n, a = c - n, b = d - n;
                if (section[j - 1].x > 0) m.indices.insert(m.indices.end(), {a, b, d});
                if (section[j].x > 0) m.indices.insert(m.indices.end(), {a, d, c});
            }
        }
        add(m, {}, tint);
    }
    // Face a, b, c, d counterclockwise seen from its front.
    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, MaterialId id, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        m.positions = {a, b, c, d};
        float w = length(b - a), h = length(d - a);
        m.uvs = {{0, 0}, {w, 0}, {w, h}, {0, h}};
        m.indices = {0, 1, 2, 0, 2, 3};
        add(m, {}, tint);
    }
    // Parametric sheet, front side toward dP/du x dP/dv.
    template <class F> void sheet(int nu, int nv, MaterialId id, F point) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        for (int j = 0; j <= nv; j++)
            for (int i = 0; i <= nu; i++) {
                float u = float(i) / nu, v = float(j) / nv;
                SurfaceAttrs a;
                m.positions.push_back(point(u, v, a));
                m.attrs.push_back(a);
                m.uvs.push_back({u, v});
                if (i == nu || j == nv) continue;
                uint32_t k = j * (nu + 1) + i, b = k + nu + 1;
                m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
            }
        geom_ops::compute_tangents(m);
        add(m);
    }
};

struct Kit {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(.65f * env.weathering + .35f * env.age);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 37;
    std::deque<Mesh> shop{};
    std::deque<CurveSet> loom{};
    std::vector<InstanceGroup> groups{};

    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump = .05f,
                      float metal = 0) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_strength = bump;
        if (metal > .5f) m.weathering_tint = {.15f, .082f, .042f};
        else {
            m.anisotropy = 0;
            m.coat_roughness = .5f; // Damp pores never form a glossy film
            m.weathering_tint = lerp(rgb * .5f, Vec3{.12f, .1f, .075f}, .6f);
        }
        return asset.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough = .46f) {
        auto m = asset.custom_materials.get(finish(name, B::StandingSeamSteel, rgb, nir, rough, D::LimeMortar, .003f));
        m.bump_scale = 400; // Fine orange peel, without the streaks of bare rolled metal
        return asset.custom_materials.set_material(m);
    }
    // Pigment under a clear glossy layer: cell glass, enamel, lens coatings.
    MaterialId glazed(const char* name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(finish(name, B::DefaultNeutral, rgb, nir, rough, D::None, 0));
        m.coat_weight = .85f;
        m.coat_roughness = .06f;
        m.moisture_darkening = .05f;
        return asset.custom_materials.set_material(m);
    }

    Pen group(const char* name, PartId part, const Mat4& xf = {}) {
        auto& m = shop.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part, xf};
    }
    CurveSet& wires(const char* name, PartId part, MaterialId id, bool round = true) {
        auto& c = loom.emplace_back();
        c.name = name;
        c.part = part;
        c.material = id;
        c.type = round ? CurveSet::CurveType::RoundBSpline : CurveSet::CurveType::FlatLinear;
        return c;
    }
    // Repeated end knots carry the spline exactly onto its terminals.
    static void cable(CurveSet& c, float r, Points p) {
        Vec3 a = p.front(), b = p.back();
        p.insert(p.begin(), a);
        p.push_back(b);
        c.add_strand(p, std::vector<float>(p.size(), r));
    }
    size_t repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        groups.push_back(std::move(g));
        return groups.size() - 1;
    }

    size_t bolt = 0;
    void makeBolt(PartId part, MaterialId id) {
        Prototype p;
        p.name = "Hex bolt and washer";
        Pen a{p.meshes.emplace_back(), part};
        a.drum(.024f, .024f, -.004f, .004f, id, 12);
        a.drum(.017f, .017f, .004f, .02f, id, 6);
        a.drum(.01f, .01f, .02f, .032f, id, 8);
        bolt = repeat(std::move(p));
    }
    void bolted(Vec3 p, Vec3 n, float size = 1) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        Rng r(seed.child("bolt", groups[bolt].count()));
        if (r.chance(.6f * wear * wear)) st.material_override = mat_id(B::RustedSteel);
        groups[bolt].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(size), st);
    }

    // Glass-front photovoltaic module, face toward +Z, centred on the frame.
    void module(Pen p, float w, float h, int cols, int rows, MaterialId cell, MaterialId back, MaterialId frame,
                MaterialId bus) {
        constexpr float rim = .022f, deep = .035f;
        p.box({0, 0, -.008f}, {w - rim, h - rim, .008f}, back);
        for (float s : sides) {
            p.box({s * (w - rim) * .5f, 0, -deep * .5f}, {rim, h, deep}, frame, .0015f);
            p.box({0, s * (h - rim) * .5f, -deep * .5f}, {w - 2 * rim, rim, deep}, frame, .0015f);
        }
        float px = (w - 2 * rim - .016f) / cols, py = (h - 2 * rim - .016f) / rows;
        float chamfer = .09f * std::min(px, py);
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < cols; i++) {
                Vec3 c{(i + .5f - .5f * cols) * px, (j + .5f - .5f * rows) * py, -.0032f};
                float x = px * .5f - .0016f, y = py * .5f - .0016f, k = chamfer;
                Rng r(seed.child("cell", j * 64 + i));
                float tint = r.range(-.5f, .5f);
                p.quad(c + Vec3{-x, -y + k, 0}, c + Vec3{x, -y + k, 0}, c + Vec3{x, y - k, 0},
                       c + Vec3{-x, y - k, 0}, cell, tint);
                p.quad(c + Vec3{-x + k, -y, 0}, c + Vec3{x - k, -y, 0}, c + Vec3{x, -y + k, 0},
                       c + Vec3{-x, -y + k, 0}, cell, tint);
                p.quad(c + Vec3{-x, y - k, 0}, c + Vec3{x, y - k, 0}, c + Vec3{x - k, y, 0},
                       c + Vec3{-x + k, y, 0}, cell, tint);
            }
        for (int i = 0; i < cols; i++)
            for (float t : {-.27f, 0.f, .27f}) {
                float x = (i + .5f + t - .5f * cols) * px, y = h * .5f - rim - .01f;
                p.quad({x - .0011f, -y, -.0026f}, {x + .0011f, -y, -.0026f}, {x + .0011f, y, -.0026f},
                       {x - .0011f, y, -.0026f}, bus);
            }
        p.box({0, h * .36f, -.026f}, {.12f, .09f, .026f}, mat_id(B::DarkInterior), .004f);
    }
    // Frame with +Z tilted from vertical by `tilt` toward heading `a`, +X level.
    static Mat4 aimed(Vec3 c, float a, float tilt) {
        Vec3 n = polar(a, std::sin(tilt), std::cos(tilt)), x = normalize(cross(Z, n));
        return Mat4::from_basis(x, cross(n, x), n, c);
    }

    // Wall-frame enclosure, door toward +Y, origin at the centre of its base.
    void cabinet(Pen p, Vec3 s, MaterialId shell, MaterialId metal, MaterialId dark, MaterialId sign) {
        p.box({0, 0, s.z * .5f}, s, shell, .012f);
        p.box({0, s.y * .5f + .004f, s.z * .5f}, {s.x - .03f, .012f, s.z - .03f}, dark);
        p.box({0, s.y * .5f + .021f, s.z * .5f}, {s.x + .006f, .026f, s.z + .004f}, shell, .006f);
        p.box({0, .02f, s.z + .014f}, {s.x + .07f, s.y + .13f, .012f}, shell, .003f); // Sun and drip shield
        p.box({0, s.y * .5f + .083f, s.z}, {s.x + .07f, .004f, .034f}, shell);
        for (float x : sides) p.box({x * s.x * .4f, 0, s.z + .004f}, {.03f, s.y * .8f, .012f}, metal);
        float f = s.y * .5f + .034f;
        for (float z : {.16f, .84f}) {
            p.rod({-s.x * .5f - .008f, f - .014f, z * s.z - .04f}, {-s.x * .5f - .008f, f - .014f, z * s.z + .04f},
                  .009f, metal, 10);
            p.box({s.x * .5f - .035f, f + .006f, z * s.z}, {.026f, .014f, .05f}, metal, .004f);
        }
        p.box({s.x * .5f - .045f, f + .004f, s.z * .5f}, {.05f, .008f, .13f}, metal, .003f);
        p.rod({s.x * .5f - .045f, f + .005f, s.z * .5f - .02f}, {s.x * .5f - .045f, f + .034f, s.z * .5f - .02f},
              .012f, dark, 12);
        p.box({s.x * .5f - .045f, f + .035f, s.z * .5f - .045f}, {.018f, .012f, .07f}, dark, .003f);
        p.box({-s.x * .12f, f + .001f, s.z * .72f}, {.15f, .003f, .105f}, sign);
        p.box({-s.x * .12f, f + .002f, s.z * .72f + .036f}, {.13f, .003f, .02f}, dark);
        for (int i = 0; i < 3; i++)
            p.box({-s.x * .12f, f + .002f, s.z * .72f + .01f - i * .016f}, {.12f - .02f * i, .003f, .005f}, dark);
        for (float x : sides)
            for (int i = 0; i < 6; i++)
                p.to(at(x * (s.x * .5f + .003f), 0, s.z * .2f + i * .022f) * Mat4::rotation_y(-x * .5f))
                    .box({}, {.012f, s.y * .5f, .003f}, shell);
        for (int i = 0; i < 4; i++)
            p.off((i - 1.5f) * s.x * .2f, 0, 0).drum(.019f, .024f, -.045f, .004f, dark, 10);
    }

    // Broken stone and rough grass where surfacing meets the native ground.
    std::array<size_t, 4> stones{};
    void makeStones(PartId rock, MaterialId a, MaterialId b) {
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = rock;
            o.material = i % 2 ? a : b;
            o.fracture_strength = .5f;
            auto rounded = geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o);
            // Split the shared vertices so crusher faces stay flat.
            auto& m = p.meshes.emplace_back();
            m.default_material = o.material;
            m.default_part = rock;
            for (uint32_t v : rounded.indices) {
                m.indices.push_back(m.positions.size());
                m.positions.push_back(rounded.positions[v]);
            }
            stones[i] = repeat(std::move(p));
        }
    }
    void stone(Rng& r, Vec3 p, float lo, float hi) {
        float s = lo + (hi - lo) * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
        float flat = r.range(.45f, .8f), tone = r.range(.6f, 1.12f);
        int kind = r.range_int(0, 3);
        InstanceState st;
        st.tint_scale = Vec3(tone);
        st.nir_scale = tone;
        groups[stones[kind]].add(Mat4::translation(p + Z * (s * .2f)) * Mat4::rotation_z(yaw) *
                                     Mat4::scale({s, s * .8f, s * flat}),
                                 st);
    }

    std::array<size_t, 4> tufts{};
    void makeTufts(PartId grass, float dryness = .22f) {
        float straw =
            saturate(dryness + .5f * std::abs(env.season - .4f) - .2f * env.moisture + .6f * env.burn_severity);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Unmown grass tuft";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto& c : p.curves) c.part = grass;
            for (int j = 0; j < 80; j++) {
                Rng r(seed.child("tuft", i).child(j));
                Vec2 d = r.disk();
                float h = r.range(.05f, .19f), w = r.range(.0013f, .003f), tint = r.range(-.8f, .8f);
                bool dead = r.chance(straw);
                Vec3 root{d.x * .12f, d.y * .12f, -.02f}, bow{d.x * .4f * h, d.y * .4f * h, 0};
                p.curves[dead].add_strand({root, root + bow * .3f + Z * (h * .6f), root + bow * 1.5f + Z * h},
                                          {w, w * .75f, .0002f}, tint);
            }
            std::erase_if(p.curves, [](auto& c) { return c.empty(); });
            tufts[i] = repeat(std::move(p));
        }
    }
    void tuft(Rng& r, Vec3 p, float scale = 1) {
        float s = scale * r.range(.55f, 1.35f) * (1 - .7f * env.burn_severity), yaw = r.uniform() * kTwoPi;
        int kind = r.range_int(0, 3);
        groups[tufts[kind]].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(s));
    }

    // Joint-bounded blocks. Many planar cuts and little ridge noise keep the
    // faces flat and the arrises sharp.
    std::array<size_t, 5> rocks{};
    void makeRocks(PartId part, MaterialId id, int detail = 4) {
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Angular boulder";
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = 15 + 2 * i;
            o.fracture_strength = .52f;
            o.ridge_strength = .035f;
            o.micro_roughness = .018f;
            o.flatten_bottom = .1f;
            o.material = id;
            o.part = part;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("boulder", i), Vec3(1), o));
            rocks[i] = repeat(std::move(p));
        }
    }
    void rock(Rng& r, Vec3 p, Vec3 size, float tip = .35f) {
        Vec3 axis = r.unit_sphere();
        float yaw = r.uniform() * kTwoPi, roll = r.range(-tip, tip), tone = r.range(.72f, 1.1f);
        float warm = r.range(-.05f, .05f);
        int kind = r.range_int(0, 4);
        InstanceState st;
        st.tint_scale = Vec3{1 + warm, 1, 1 - warm} * tone;
        st.nir_scale = tone;
        groups[rocks[kind]].add(
            Mat4::translation(p) * Mat4::rotation_axis(axis, roll) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
    }

    // Compacted stone bed with a feathered, wandering edge.
    void pad(Pen p, float hx, float hy, float z, MaterialId id, float fray = .1f) {
        p.sheet(int(hx * 18), int(hy * 18), id, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q{(2 * u - 1) * hx, (2 * v - 1) * hy, 0};
            float edge = std::min(hx - std::abs(q.x), hy - std::abs(q.y));
            float ragged = smoothstep(.5f, 0, edge);
            Vec3 w = phase + q * 2.6f;
            q += Vec3{fbm(w, 3), fbm(w + Vec3(9), 3), 0} * (fray * 3 * ragged);
            float shoulder = smoothstep(.28f, 0, edge);
            q.z = z - (z + .06f) * shoulder * shoulder + .014f * fbm(phase + q * 1.9f, 3) * (1 - shoulder);
            a.color_jitter = clampf(1.1f * fbm(phase + q * .8f, 4) + .25f * gradient_noise(phase + q * 9), -1, 1);
            return q;
        });
    }

    void flatten(Vec3 c, Vec2 half, float blend, MaterialId surface = 0) {
        CutoutVolume v;
        v.center = c;
        v.half_extents = {half.x, half.y, 2};
        v.target_z = c.z;
        v.blend_width = blend;
        v.surface_material = surface;
        asset.cutouts.push_back(v);
    }
    // Settled snow on a level rectangle, thinning toward its edges.
    void drift(Pen p, Vec3 c, Vec2 size, MaterialId snow) {
        float deep = .3f * env.snow_load * std::min(.6f, std::min(size.x, size.y));
        if (deep < .004f) return;
        p.sheet(16, 16, snow, [&](float u, float v, SurfaceAttrs&) {
            float s = 2 * u - 1, t = 2 * v - 1;
            float dome = std::sqrt(std::max(0.f, (1 - std::pow(std::abs(s), 5.f)) * (1 - std::pow(std::abs(t), 5.f))));
            Vec3 q = c + Vec3{s * size.x * .5f, t * size.y * .5f, 0};
            q.z += deep * dome * (1 + .3f * gradient_noise(phase + q * 4));
            return q;
        });
    }
    MaterialId snowpack() {
        return finish("settled_snow", B::DefaultNeutral, {.82f, .86f, .92f}, .75f, .86f, D::SnowSparkle, .12f);
    }

    void ship() {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& c : loom)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
        // Splash from the ground and run-off below ledges soil the lowest and
        // the most sheltered faces first.
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.attrs.size(); i++) {
                auto& a = m.attrs[i];
                float z = m.positions[i].z, wall = 1 - std::abs(m.normals[i].z);
                a.wear = saturate(a.wear + wear * (.42f * smoothstep(.55f, 0, z) + .2f * (1 - a.ao)));
                a.drip_factor = saturate(.34f * wall * wear);
                a.moisture = saturate(a.moisture + .35f * env.moisture * smoothstep(.4f, 0, z));
            }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct SeismicStation : Kit {
    float half = clampf(params.get_float("site_size", 4), 3.6f, 7) * .5f;
    float rise = clampf(params.get_float("monument_height", 1.55f), 1.1f, 2.4f); // Antenna mount above grade
    float sunward = deg_to_rad(params.get_float("solar_heading", 112));
    Vec3 vaultAt{-.72f, .62f, 0}, gnssAt{.95f, .55f, 0}, powerAt{-.15f, -1.32f, 0};

    PartId ground = asset.register_part("Mountain gravel", "ground.gravel");
    PartId collar = asset.register_part("Concrete vault collar", "building.foundation");
    PartId hatch = asset.register_part("Diamond-plate vault hatch", "structure.hatch");
    PartId monument = asset.register_part("Deep-drilled braced monument", "structure.monument");
    PartId antenna = asset.register_part("Choke-ring GNSS antenna", "instrument.gnss_antenna");
    PartId solar = asset.register_part("Photovoltaic supply", "solar.panel");
    PartId logger = asset.register_part("Telemetry enclosure", "infrastructure.electrical");
    PartId whip = asset.register_part("Whip antenna", "infrastructure.antenna");
    PartId wiring = asset.register_part("Conduit and cabling", "infrastructure.conduit");
    PartId marker = asset.register_part("Witness posts and survey mark", "infrastructure.marker");
    PartId boulder = asset.register_part("Frost-heaved stones", "geology.boulder");
    PartId weeds = asset.register_part("Alpine bunchgrass", "vegetation.grass");

    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .52f + .1f * wear,
                             D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId tread = finish("diamond_plate", B::GalvanizedSteel, {.35f, .365f, .37f}, .31f, .4f + .1f * wear,
                              D::CorrugatedMetal, .025f, .76f);
    MaterialId stainless = finish("stainless_316", B::GalvanizedSteel, {.45f, .44f, .42f}, .5f, .27f, D::None, 0, .88f);
    MaterialId concrete = finish("vault_concrete", B::CastConcrete, {.31f, .297f, .263f}, .34f, .85f, D::LimeMortar, .12f);
    MaterialId white = paint("instrument_white", {.67f, .675f, .655f}, .71f, .38f);
    MaterialId ring = finish("ring_enamel", B::DefaultNeutral, {.61f, .615f, .6f}, .66f, .4f, D::LimeMortar, .004f);
    MaterialId shell = finish("acrylic_radome", B::DefaultNeutral, {.7f, .7f, .67f}, .74f, .3f, D::LimeMortar, .003f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .7f, D::None);
    MaterialId cell = glazed("solar_panel", {.0062f, .0075f, .0125f}, .03f, .2f);
    MaterialId bus = finish("cell_busbar", B::GalvanizedSteel, {.2f, .2f, .2f}, .2f, .45f, D::None, 0, .6f);
    MaterialId alloy = finish("extruded_aluminum", B::GalvanizedSteel, {.46f, .475f, .48f}, .46f, .45f,
                              D::CorrugatedMetal, .03f, .78f);
    MaterialId sign = paint("warning_yellow", {.66f, .41f, .025f}, .6f);
    MaterialId orange = paint("witness_orange", {.62f, .13f, .018f}, .58f);
    MaterialId brass = finish("survey_brass", B::GalvanizedSteel, {.37f, .22f, .075f}, .42f, .45f, D::None, 0, .8f);
    MaterialId grout = finish("borehole_grout", B::CastConcrete, {.245f, .235f, .21f}, .28f, .9f, D::LimeMortar, .2f);
    MaterialId fiberglass = finish("whip_fiberglass", B::DefaultNeutral, {.55f, .55f, .52f}, .6f, .45f, D::LimeMortar, .004f);
    MaterialId rockFace = finish("frost_split_rock", B::SierraGranite, {.215f, .205f, .188f}, .245f, .84f,
                                 D::GraniteMineral, .35f);
    MaterialId snow = snowpack();

    // --- Vault ------------------------------------------------------------------
    static constexpr float door = 1.16f, wall = .2f, lip = .075f;
    void vault() {
        Mat4 frame = Mat4::translation(vaultAt) * Mat4::rotation_z(.09f);
        auto p = group("Cast vault collar", collar, frame);
        float outer = door + 2 * wall;
        // Four chamfered curbs around the shaft, cast well below frost depth.
        for (float s : sides) {
            p.box({0, s * (door + wall) * .5f, lip * .5f - .45f}, {outer, wall, lip + .9f}, concrete, .02f);
            p.box({s * (door + wall) * .5f, 0, lip * .5f - .45f}, {wall, door + .01f, lip + .9f}, concrete, .02f);
        }
        auto h = group("Galvanized hatch leaves", hatch, frame);
        // Angle curb, drainage gutter and gasket sit below the walking surface.
        for (float s : sides) {
            h.box({0, s * (door * .5f - .008f), lip - .03f}, {door, .016f, .075f}, zinc, .002f);
            h.box({s * (door * .5f - .008f), 0, lip - .03f}, {.016f, door, .075f}, zinc, .002f);
            h.box({0, s * (door * .5f + .02f), lip + .004f}, {door + .08f, .042f, .008f}, zinc, .002f);
            h.box({s * (door * .5f + .02f), 0, lip + .004f}, {.042f, door, .008f}, zinc, .002f);
            for (int i = 0; i < 5; i++) {
                float t = (i - 2) * .27f;
                bolted(h.xf.transform_point({t, s * (door * .5f + .022f), lip + .009f}), Z, .42f);
                bolted(h.xf.transform_point({s * (door * .5f + .022f), t, lip + .009f}), Z, .42f);
            }
        }
        h.box({0, 0, lip - .055f}, {door - .03f, door - .03f, .01f}, black);
        float w = door * .5f - .022f, l = door - .036f, top = lip + .006f;
        for (float s : sides) {
            auto leaf = h.off(s * (w * .5f + .004f), 0, 0);
            leaf.box({0, 0, top - .004f}, {w, l, .008f}, tread, .0015f);
            // Raised lozenges alternate direction, as rolled.
            constexpr float pitch = .0312f;
            Mesh studs;
            studs.default_material = tread;
            studs.default_part = hatch;
            int nx = int((w - .03f) / pitch), ny = int((l - .03f) / pitch);
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    float x = (i - .5f * (nx - 1)) * pitch, y = (j - .5f * (ny - 1)) * pitch;
                    bool grip = std::abs(x + s * .19f) < .085f && std::abs(y) < .06f;
                    bool lock = x * s < -.16f && std::abs(y - .33f) < .07f;
                    if (grip || lock) continue;
                    Vec3 d = polar((i + j) % 2 ? .785f : 2.356f, 1), n = cross(Z, d), c{x, y, top};
                    uint32_t k = studs.positions.size();
                    for (Vec3 v : {c - d * .0125f, c - n * .0047f, c + d * .0125f, c + n * .0047f, c - d * .006f + Z * .0021f, c + d * .006f + Z * .0021f})
                        studs.positions.push_back(v);
                    for (uint32_t v : {0, 1, 4, 1, 5, 4, 1, 2, 5, 2, 3, 5, 3, 4, 5, 3, 0, 4}) studs.indices.push_back(k + v);
                }
            leaf.add(studs);
            // Recessed drop handle.
            leaf.box({-s * .19f, 0, top + .0006f}, {.16f, .11f, .003f}, zinc, .001f);
            leaf.box({-s * .19f, 0, top + .0024f}, {.13f, .08f, .002f}, black);
            leaf.rod({-s * .19f - .055f, .018f, top + .007f}, {-s * .19f + .055f, .018f, top + .007f}, .0065f, bright, 12);
            for (float t : sides) leaf.rod({-s * .19f + t * .055f, .034f, top + .004f}, {-s * .19f + t * .055f, .018f, top + .007f}, .006f, bright, 8);
            for (float t : {-.42f, 0.f, .42f}) {
                float x = s * (w * .5f + .004f);
                leaf.rod({x, t - .06f, top + .004f}, {x, t + .06f, top + .004f}, .0095f, bright, 12);
                leaf.box({x - s * .035f, t, top + .0025f}, {.06f, .1f, .005f}, zinc, .001f);
                for (float u : sides) bolted(h.xf.transform_point({s * (w * .5f + .004f) + x - s * .038f, t + u * .03f, top + .005f}), Z, .34f);
            }
        }
        h.box({0, 0, top + .003f}, {.045f, l, .005f}, zinc, .001f); // Astragal over the meeting edge
        h.box({.0f, .33f, top + .01f}, {.17f, .05f, .008f}, bright, .002f);
        h.box({.02f, .33f, top + .024f}, {.055f, .045f, .024f}, brass, .006f);
        h.bend({{.045f, .345f, top + .024f}, {.075f, .345f, top + .024f}, {.075f, .315f, top + .024f}, {.045f, .315f, top + .024f}}, .0045f, stainless, 10);
        h.box({-.3f, -.36f, top + .003f}, {.15f, .1f, .003f}, sign);
        for (int i = 0; i < 4; i++) h.box({-.3f, -.33f - i * .019f, top + .005f}, {.12f - .015f * i, .007f, .001f}, black);
        drift(h, {0, 0, top}, {door, door}, snow);

        // Mushroom vent and cable riser penetrate the collar beside the hatch.
        auto v = p.off(-(door + wall) * .5f, -.42f, lip);
        v.drum(.028f, .028f, -.05f, .2f, zinc, 18);
        v.lathe({{.028f, .17f}, {.062f, .165f}, {.062f, .165f}, {.064f, .175f}, {.05f, .205f}, {.02f, .218f}, {0, .219f}}, zinc, 28);
    }

    // --- Braced monument -----------------------------------------------------------
    void braced() {
        auto p = group("Welded stainless tripod", monument, Mat4::translation(gnssAt));
        Vec3 apex{0, 0, rise - .13f};
        // Four raked rods and a plumb centre rod are grouted ten metres into rock.
        // Collars of loose sand isolate them from the moving surface layer.
        for (int i = 0; i < 4; i++) {
            float a = .5f + i * kHalfPi;
            Vec3 d = normalize(polar(a, .58f, -1)), foot = apex + d * ((rise + .22f) / -d.z);
            Vec3 start = apex + polar(a, .022f, .0f);
            p.rod(foot, start, .0168f, stainless, 20);
            Vec3 g = apex + d * ((rise - .13f) / -d.z);
            auto s = p.to(Mat4::from_basis(normalize(cross(Y, -d)), cross(-d, normalize(cross(Y, -d))), -d, g));
            s.ring(.058f, .006f, -.3f, .11f, zinc, 32);
            s.drum(.052f, .05f, -.2f, .082f, black, 28);
            s.lathe({{.017f, .082f}, {.03f, .1f}, {.0185f, .108f}, {.0175f, .16f}}, black, 20);
            p.off(g.x, g.y, 0).lathe({{0, -.25f}, {.17f, -.25f}, {.17f, .008f}, {.17f, .008f}, {.12f, .03f}, {.05f, .034f}, {0, .034f}}, grout, 30);
            // Horizontal ties lock the legs into a rigid pyramid.
            float b = a + kHalfPi;
            Vec3 e = normalize(polar(b, .58f, -1));
            float drop = .52f * rise;
            p.rod(apex + d * (drop / -d.z), apex + e * (drop / -e.z), .0085f, stainless, 14);
            p.rod(apex + d * (drop / -d.z), Z * (apex.z - drop), .0085f, stainless, 14);
            // Discoloured weld beads where the legs meet the plumb rod.
            p.to(Mat4::translation(apex + d * .045f)).lathe({{0, -.02f}, {.02f, -.012f}, {.024f, 0}, {.02f, .012f}, {0, .02f}}, zinc, 16);
        }
        p.rod({0, 0, -.25f}, {0, 0, rise - .02f}, .0168f, stainless, 20);
        p.lathe({{0, -.25f}, {.14f, -.25f}, {.14f, .01f}, {.14f, .01f}, {.09f, .032f}, {0, .036f}}, grout, 28);
        p.ring(.05f, .006f, -.2f, .13f, zinc, 30);
        // Tilt-adjustable adapter with three jacking screws and a lock collar.
        p.drum(.026f, .026f, rise - .075f, rise - .03f, stainless, 6);
        p.drum(.055f, .055f, rise - .03f, rise - .016f, stainless, 32);
        p.drum(.055f, .055f, rise + .002f, rise + .016f, stainless, 32);
        for (int i = 0; i < 3; i++) {
            Vec3 q = polar(i * kTwoPi / 3, .042f, rise);
            p.rod(q - Z * .03f, q + Z * .024f, .0045f, brass, 10);
        }

        auto a = group("Choke-ring ground plane", antenna, Mat4::translation(gnssAt + Z * (rise + .016f)));
        // Quarter-wave grooves between thin concentric walls on a common base.
        constexpr float base = .19f, deep = .062f;
        a.lathe({{0, 0}, {.05f, 0}, {.06f, .012f}, {base, .014f}, {base, .014f}, {base, .02f}, {base, .02f}, {0, .02f}}, ring, 72);
        for (int k = 0; k < 5; k++) {
            float r = .076f + k * .0285f;
            a.lathe({{r - .0022f, .02f}, {r + .0022f, .02f}, {r + .0022f, .02f}, {r + .0022f, .02f + deep}, {r + .0022f, .02f + deep},
                     {r - .0022f, .02f + deep}, {r - .0022f, .02f + deep}, {r - .0022f, .02f}}, ring, 88);
        }
        a.lathe({{.07f, .02f}, {.07f, .066f}, {.07f, .066f}, {.066f, .072f}, {.058f, .094f}, {.04f, .112f}, {.018f, .12f}, {0, .121f}}, shell, 56);
        a.rod({0, 0, .12f}, {0, 0, .124f}, .008f, black, 16);
        for (int i = 0; i < 3; i++) {
            Vec3 d = polar(i * kTwoPi / 3 + 1.1f, 1);
            bolted(a.xf.transform_point(d * .19f + Z * .017f), a.xf.transform_vector(d), .22f);
        }
        a.box(polar(kHalfPi, .1912f, .046f), {.018f, .004f, .03f}, orange); // North mark
        auto& c = wires("Antenna coax", wiring, black);
        Vec3 o = gnssAt;
        Vec3 leg0 = normalize(polar(.5f + kPi, .58f, -1));
        auto along = [&](float drop) { return o + apex + leg0 * (drop / -leg0.z) + Vec3{0, -.024f, 0}; };
        cable(c, .006f, {o + Vec3{-.09f, 0, rise + .012f}, o + Vec3{-.12f, -.01f, rise - .05f}, along(.12f), along(.4f), along(.8f), along(rise - .3f),
                         o + Vec3{-.92f, -.5f, .02f}, o + Vec3{-.98f, -.6f, -.12f}});
        auto t = group("Coax ties", wiring);
        for (float d = .25f; d < rise - .35f; d += .22f) {
            Vec3 q = along(d) + Vec3{0, .012f, 0};
            t.to(Mat4::from_basis(normalize(cross(Y, -leg0)), cross(-leg0, normalize(cross(Y, -leg0))), -leg0, q)).drum(.028f, .028f, -.003f, .003f, black, 12);
        }
    }

    // --- Power and telemetry ----------------------------------------------------------
    void power() {
        auto p = group("Solar post", solar, Mat4::translation(powerAt));
        float top = 2.42f;
        p.off(0, 0, 0).lathe({{0, -.6f}, {.2f, -.6f}, {.2f, .02f}, {.2f, .02f}, {.17f, .05f}, {.05f, .062f}, {0, .062f}}, concrete, 36);
        p.rod({0, 0, -.3f}, {0, 0, top}, .0445f, zinc, 24);
        p.lathe({{0, top}, {.048f, top}, {.048f, top}, {.046f, top + .018f}, {0, top + .026f}}, zinc, 24);
        Vec3 n = polar(sunward, 1), c = n * .24f + Z * (top - .34f);
        auto m = p.to(aimed(c, sunward, .87f + .2f * env.wind_damage));
        for (float s : sides) {
            m.box({s * .27f, 0, -.055f}, {.036f, .7f, .036f}, alloy, .003f);
            m.box({0, s * .2f, -.09f}, {.62f, .036f, .036f}, zinc, .003f);
        }
        module(m, 1.28f, .82f, 9, 5, cell, black, alloy, bus);
        p.bar(Z * (top - .16f), m.xf.transform_point({0, .2f, -.1f}) - powerAt, .05f, .036f, zinc);
        p.bar(Z * (top - .78f), m.xf.transform_point({0, -.2f, -.1f}) - powerAt, .05f, .036f, zinc);
        for (float z : {top - .16f, top - .78f}) {
            p.drum(.052f, .052f, z - .028f, z + .028f, zinc, 24);
            for (float s : sides) bolted(powerAt + cross(Z, n) * (s * .052f) + Z * z, cross(Z, n) * s, .5f);
        }
        auto b = group("NEMA telemetry box", logger, Mat4::translation(powerAt));
        auto f = b.facing(sunward, {0, 0, 0});
        for (float z : {.68f, 1.12f}) f.box({0, .062f, z}, {.5f, .036f, .042f}, zinc, .003f);
        cabinet(f.off(0, .21f, .56f), {.56f, .27f, .7f}, white, zinc, black, sign);
        f.box({.22f, -.06f, 1.02f}, {.16f, .09f, .2f}, white, .008f); // Radio on the shaded side
        // Fibreglass whip on its own standoff, with a sprung base.
        Vec3 side = cross(Z, n), w = side * .3f + Z * (top - .1f);
        auto a = group("Vertical whip", whip, Mat4::translation(powerAt));
        a.rod(Z * (top - .1f), w, .013f, zinc, 12);
        a.rod(w - Z * .06f, w + Z * .05f, .017f, stainless, 16);
        for (int i = 0; i < 7; i++) a.off(w.x, w.y, w.z + .05f + i * .011f).lathe({{.008f, 0}, {.0145f, .004f}, {.008f, .008f}}, bright, 16);
        a.rod(w + Z * .125f, w + Z * .16f, .011f, stainless, 14);
        a.rod(w + Z * .16f, w + Z * 1.22f, .0065f, fiberglass, 12, .0032f);
        a.off(w.x, w.y, w.z + 1.22f).lathe({{0, -.003f}, {.007f, 0}, {.007f, .008f}, {0, .012f}}, black, 12);
        auto& k = wires("Whip and panel leads", wiring, black);
        auto g = [&](Vec3 q) { return q + powerAt; };
        cable(k, .0048f, {g(w - Z * .06f), g(w - Z * .16f - side * .04f), g(side * .1f + Z * (top - .42f)), g(side * .052f + Z * (top - .7f)),
                          g(side * .051f + Z * 1.3f), f.xf.transform_point({.16f, .02f, 1.18f}), f.xf.transform_point({.2f, -.03f, 1.12f})});
        cable(k, .0048f, {m.xf.transform_point({.05f, .28f, -.04f}), g(n * -.06f + Z * (top - .3f)), g(n * -.051f + Z * 1.5f), g(n * -.051f + Z * .5f), f.xf.transform_point({-.06f, .06f, .44f}), f.xf.transform_point({-.06f, .2f, .53f})});
        // Buried conduits surface as rigid risers with weatherproof elbows.
        auto q = group("Conduit risers", wiring, Mat4::translation(powerAt));
        auto r = q.facing(sunward, {0, 0, 0});
        for (float x : {.06f, .17f}) {
            r.bend({{x, .21f, .54f}, {x, .21f, .2f}, {x, .24f, .06f}, {x, .4f, -.16f}}, .0165f, zinc, 14);
            r.off(x, .21f, .42f).drum(.023f, .023f, 0, .04f, bright, 14);
        }
        drift(f, {0, .22f, 1.275f}, {.56f, .36f}, snow);
    }

    // --- Marks and ground ------------------------------------------------------------
    void marks() {
        auto p = group("Witness posts", marker);
        Vec2 posts[] = {{1.78f, 1.62f}, {-1.8f, -1.5f}, {1.76f, -1.55f}, {-1.84f, 1.72f}};
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("post", i));
            float yaw = r.range(-.4f, .4f), lean = r.range(-.05f, .05f);
            auto s = p.to(at(posts[i].x, posts[i].y, 0) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean));
            s.box({0, 0, .28f}, {.092f, .009f, 1.16f}, i ? white : orange, .003f);
            s.box({0, 0, .74f}, {.094f, .0125f, .15f}, i ? orange : white, .002f);
            for (int k = 0; k < 4; k++) s.box({0, .0055f, .58f - .026f * k}, {.066f - .01f * (k % 2), .001f, .009f}, black);
        }
        // Bronze reference disk stamped into a drilled boulder of concrete.
        auto d = p.off(.18f, 1.55f, 0);
        d.lathe({{0, -.4f}, {.15f, -.4f}, {.15f, .025f}, {.15f, .025f}, {.14f, .036f}, {0, .04f}}, concrete, 32);
        d.lathe({{.0f, .039f}, {.046f, .039f}, {.046f, .042f}, {.04f, .046f}, {0, .048f}}, brass, 32);
        for (float a : {0.f, kHalfPi}) d.to(Mat4::rotation_z(a)).box({0, 0, .0483f}, {.03f, .0015f, .001f}, black);
    }

    void site() {
        makeRocks(boulder, rockFace, 4);
        makeStones(ground, mat_id(B::GravelRoad), rockFace);
        makeTufts(weeds, .5f);
        auto p = group("Raked gravel", ground);
        pad(p, half + .3f, half + .3f, .012f, mat_id(B::GravelRoad), .3f);
        auto built = [&](float x, float y, float margin) {
            Vec3 q = Vec3{x, y, 0} - vaultAt;
            bool overVault = std::max(std::abs(q.x), std::abs(q.y)) < door * .5f + wall + .03f + margin;
            bool legs = length(Vec2{x - gnssAt.x, y - gnssAt.y}) < margin * 8;
            return overVault || legs || length(Vec2{x - powerAt.x, y - powerAt.y}) < .18f + margin;
        };
        Rng r(seed.child("gravel"));
        for (int i = 0; i < 60000; i++) {
            // Coarser lag collects away from the trodden middle of the station.
            float x = r.range(-4.6f, 4.6f), y = r.range(-4.6f, 4.6f);
            float d = std::max(std::abs(x), std::abs(y)), patch = gradient_noise(phase + Vec3{x, y, 0} * .9f);
            float keep = d < half + .2f ? .85f : lerpf(.75f, .2f, saturate((d - half) / 2.4f)) + .7f * patch;
            if (built(x, y, .0f) || !r.chance(saturate(keep))) continue;
            stone(r, {x, y, d < half + .1f ? .012f : 0}, .007f, d < half ? .024f : .05f);
        }
        for (int i = 0; i < 90; i++) {
            float a = r.uniform() * kTwoPi, d = r.range(half + .1f, 5.2f), t = r.uniform();
            float x = d * std::cos(a) * 1.1f, y = d * std::sin(a) * 1.1f, s = .06f + .34f * t * t * t * t;
            float sy = s * r.range(.6f, .95f), sz = s * r.range(.4f, .75f);
            if (std::max(std::abs(x), std::abs(y)) < half + .05f) continue;
            rock(r, {x, y, sz * .22f}, {s, sy, sz}, .35f);
        }
        // Stones cleared from the pad were banked along two sides.
        for (int i = 0; i < 70; i++) {
            float t = r.range(-1, 1), out = std::abs(r.normal(0, .16f)), s = r.range(.05f, .16f);
            bool west = i % 2;
            float x = west ? -half - .22f - out : t * half, y = west ? t * half : -half - .22f - out;
            rock(r, {x, y, s * .3f}, {s, s * .8f, s * .65f}, .6f);
        }
        for (int i = 0; i < 1100; i++) {
            float x = r.range(-5.2f, 5.2f), y = r.range(-5.2f, 5.2f), d = std::max(std::abs(x), std::abs(y));
            float patch = gradient_noise(phase + Vec3{x, y, 0} * .75f + Vec3(4));
            if (patch < (d < half ? .33f : .05f) || built(x, y, .04f)) continue;
            tuft(r, {x, y, 0}, d < half ? .5f : .9f);
        }
        flatten({}, {5.4f, 5.4f}, 4);
        auto& h = asset.terrain_hint;
        h.patch_radius = 24;
        h.slope_deg = 1.5f;
        h.relief_amplitude = .4f;
        h.ground_material = h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 9;
        h.grass_density = .35f;
        h.preferred_camera_dist = 4;
        h.preferred_target_z = .95f;
    }

    void build() {
        makeBolt(hatch, bright);
        vault();
        braced();
        power();
        marks();
        site();
        ship();
        asset.bounds = {{-half - .1f, -half - .1f, -.15f}, {half + .1f, half + .1f, 3.6f}};
        asset.estimated_mass_kg = 2380 * 4 * (door + wall) * wall * .975 + 310 + 1700 * 4 * half * half * .05;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "seismic_monitoring_vault";
    out.category = "structure.monitoring";
    SeismicStation s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "seismic_monitoring_vault", "structure.monitoring",
    "Remote seismic vault with diamond-plate hatch, braced choke-ring GNSS monument, solar post and telemetry",
    generate_asset)
