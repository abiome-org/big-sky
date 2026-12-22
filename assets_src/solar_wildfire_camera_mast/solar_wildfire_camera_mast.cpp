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
    Pen to(const Mat4& t) const { return {mesh, part, xf * t}; }
    Pen off(float x, float y, float z) const { return to(at(x, y, z)); }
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
    // Prism over a counterclockwise star-shaped section, z from 0 to h.
    void extrude(const Outline& o, float h, MaterialId id, float tint = 0) const {
        Mesh m;
        m.default_material = id;
        m.default_part = part;
        Vec2 mid;
        for (Vec2 p : o) mid = mid + p / float(o.size());
        auto tri = [&](Vec3 a, Vec3 b, Vec3 c) {
            for (Vec3 p : {a, b, c}) {
                m.indices.push_back(m.positions.size());
                m.positions.push_back(p);
            }
        };
        for (size_t i = 0; i < o.size(); i++) {
            Vec2 a = o[i], b = o[(i + 1) % o.size()];
            Vec3 p{a.x, a.y, 0}, q{b.x, b.y, 0}, top = Z * h;
            tri({mid.x, mid.y, h}, p + top, q + top);
            tri({mid.x, mid.y, 0}, q, p);
            tri(p, q, q + top);
            tri(p, q + top, p + top);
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
    MaterialId tinted(const char* name, Vec3 through, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nir);
        return asset.custom_materials.register_material(m);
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

    // Triangular lattice mast: tube legs, alternating diagonals, face struts.
    static Vec3 leg(int i, float face, float z) { return polar(kHalfPi + i * kTwoPi / 3, face * .57735f, z); }
    void truss(Pen p, float z0, float z1, float face0, float face1, float pitch, float r, float web, MaterialId id) {
        auto width = [&](float z) { return lerpf(face0, face1, (z - z0) / (z1 - z0)); };
        int n = int(std::round((z1 - z0) / pitch));
        for (int i = 0; i < 3; i++) p.rod(leg(i, face0, z0), leg(i, face1, z1), r, id, 12);
        for (int k = 0; k <= n; k++) {
            float a = lerpf(z0, z1, float(k) / n), b = lerpf(z0, z1, float(k + 1) / n);
            for (int i = 0; i < 3; i++) {
                int s = (k + i) % 2 ? i : (i + 1) % 3, t = (k + i) % 2 ? (i + 1) % 3 : i;
                p.rod(leg(s, width(a), a), leg(t, width(a), a), web, id, 6);
                if (k < n) p.rod(leg(s, width(a), a), leg(t, width(b), b), web, id, 6);
            }
        }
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

struct CameraMast : Kit {
    float H = clampf(params.get_float("height", 11), 8, 18);
    float foot = .92f, head = .36f; // Lattice face width at the rock and below the mount
    float sunward = deg_to_rad(params.get_float("solar_heading", 112));
    float hop = deg_to_rad(params.get_float("backhaul_heading", 62));
    float seatZ = .34f; // Leveled top of the leg plates

    PartId bedrock = asset.register_part("Jointed granite slab", "geology.bedrock");
    PartId talus = asset.register_part("Frost-split boulders", "geology.boulder");
    PartId grit = asset.register_part("Grus and gravel", "geology.gravel");
    PartId base = asset.register_part("Rock-bolted base", "structure.foundation");
    PartId tower = asset.register_part("Galvanized lattice pole", "structure.steel");
    PartId mount = asset.register_part("Camera crossarm", "structure.hardware");
    PartId camera = asset.register_part("Pan-tilt-zoom camera housing", "instrument.camera");
    PartId dome = asset.register_part("Camera dome glass", "instrument.camera_dome");
    PartId dish = asset.register_part("Microwave backhaul dish", "infrastructure.antenna");
    PartId solar = asset.register_part("Photovoltaic modules", "solar.panel");
    PartId battery = asset.register_part("Battery and radio enclosure", "infrastructure.electrical");
    PartId anemo = asset.register_part("Wind sensor", "instrument.anemometer");
    PartId bond = asset.register_part("Lightning protection", "structure.lightning_rod");
    PartId wiring = asset.register_part("Conduit and cabling", "infrastructure.conduit");
    PartId weeds = asset.register_part("Crevice bunchgrass", "vegetation.grass");
    PartId scrub = asset.register_part("Prostrate alpine shrub", "vegetation.shrub");

    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .52f + .1f * wear,
                             D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId white = paint("housing_white", {.66f, .665f, .65f}, .7f, .36f);
    MaterialId radomeSkin = paint("radome_white", {.63f, .63f, .6f}, .68f, .5f);
    MaterialId grey = paint("enclosure_grey", {.42f, .435f, .43f}, .46f, .48f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .7f, D::None);
    MaterialId optic = glazed("coated_objective", {.012f, .009f, .02f}, .015f, .06f);
    MaterialId bubble = tinted("optical_dome", {.86f, .87f, .87f}, .84f);
    MaterialId cell = glazed("solar_panel", {.0065f, .0095f, .0205f}, .035f, .2f);
    MaterialId backsheet = paint("module_backsheet", {.6f, .61f, .62f}, .64f);
    MaterialId bus = finish("cell_busbar", B::GalvanizedSteel, {.32f, .32f, .32f}, .3f, .45f, D::None, 0, .6f);
    MaterialId alloy = finish("extruded_aluminum", B::GalvanizedSteel, {.46f, .475f, .48f}, .46f, .45f,
                              D::CorrugatedMetal, .03f, .78f);
    MaterialId copper = finish("ground_copper", B::GalvanizedSteel, {.2f, .1f, .055f}, .3f, .6f, D::None, 0, .7f);
    MaterialId granite = finish("alpine_granodiorite", B::SierraGranite, {.27f, .258f, .238f}, .3f, .84f,
                                D::GraniteMineral, .56f);
    MaterialId grout = finish("levelling_grout", B::CastConcrete, {.27f, .262f, .24f}, .3f, .87f, D::LimeMortar, .12f);
    MaterialId sign = paint("warning_yellow", {.66f, .41f, .025f}, .6f);
    MaterialId snow = snowpack();

    // --- Rock -----------------------------------------------------------------
    // Exfoliating slab. Each unloading sheet ends on straight breaks from two
    // steep joint sets, so its outline is an irregular polygon, not a contour.
    struct Break {
        Vec2 n;
        float d;
    };
    static constexpr int sheets = 5;
    std::array<std::array<Break, 7>, sheets> breaks = [this] {
        std::array<std::array<Break, 7>, sheets> out{};
        for (int k = 0; k < sheets; k++) {
            Rng r(seed.child("sheet", k));
            float cx = (.3f + r.range(-.14f, .14f)) * k, cy = (-.24f + r.range(-.14f, .14f)) * k;
            for (int i = 0; i < 7; i++) {
                float a = .42f + i * kTwoPi / 7 + r.range(-.3f, .3f), reach = 1.72f + .55f * k + r.range(-.25f, .5f);
                Vec2 n{std::cos(a), std::sin(a)};
                out[k][i] = {n, reach * (1 + .16f * std::abs(n.x)) + n.x * cx + n.y * cy};
            }
        }
        return out;
    }();
    float slab(float x, float y) const {
        Vec3 q{x, y, 0};
        float warp = .15f * fbm(phase + q * .9f, 4) + .035f * gradient_noise(phase + q * 6);
        float z = .36f, r = std::hypot(x / 1.2f, y);
        for (int k = 0; k < sheets; k++) {
            float out = -9;
            for (auto b : breaks[k]) out = std::max(out, b.n.x * x + b.n.y * y - b.d);
            out += warp;
            float ragged = .5f + gradient_noise(phase + q * .8f + Vec3(5.f * k));
            z -= (.035f + .1f * ragged) * smoothstep(0, .03f + .05f * (1 - ragged), out);
        }
        // Tight master joints open only here and there.
        constexpr float lines[][2] = {{.42f, .95f}, {1.97f, -1.25f}, {2.12f, 1.7f}};
        for (const auto& [a, d] : lines) {
            float gap = std::abs(x * std::cos(a) + y * std::sin(a) - d + .5f * fbm(phase + q * .45f + Vec3(a * 7), 4));
            float open = smoothstep(-.12f, .3f, gradient_noise(phase + q * .7f + Vec3(d * 3)));
            z -= .05f * open * (1 - smoothstep(.004f, .012f + .026f * open, gap));
        }
        z += .11f * smoothstep(.6f, 1.6f, r) * fbm(phase + q * .55f, 4) + .034f * fbm(phase + q * 2.9f, 5) + .007f * gradient_noise(phase + q * 17);
        return z - .5f * smoothstep(2.9f, 5, r + 3 * warp);
    }
    float floorAt(float x, float y) const { return std::max(0.f, slab(x, y)); }

    void rockwork() {
        auto p = group("Exfoliated granite slab", bedrock);
        p.mesh.albedo_blend = 1;
        p.sheet(330, 300, granite, [&](float u, float v, SurfaceAttrs& a) {
            float x = (2 * u - 1) * 5.4f, y = (2 * v - 1) * 4.7f, e = .03f;
            float z = slab(x, y);
            float bowl = .25f * (slab(x + e, y) + slab(x - e, y) + slab(x, y + e) + slab(x, y - e)) - z;
            // Grus and lichen gather in joints; crests stay pale and scoured.
            a.color_jitter = clampf(.75f * fbm(phase + Vec3{x, y, 0} * 1.3f, 4) - 14 * bowl, -1, 1);
            a.wear = saturate(9 * bowl + .15f * wear);
            return Vec3{x, y, z};
        });
        // Crustose lichen colonises old faces, iron stains weep along the
        // joints, and freshly broken lips stay pale.
        for (size_t i = 0; i < p.mesh.positions.size(); i++) {
            Vec3 q = p.mesh.positions[i], w = phase + Vec3{q.x, q.y, 0};
            float steep = 1 - p.mesh.normals[i].z, broad = fbm(w * .7f, 4);
            float crust = smoothstep(.04f, .15f, fbm(w * 3.4f, 5) + .5f * broad) * (1 - smoothstep(.05f, .3f, steep));
            float spots = smoothstep(.36f, .5f, gradient_noise(w * 11) + .5f * broad);
            float iron = smoothstep(.12f, .4f, fbm(w * 1.3f + Vec3(8), 4) + .7f * steep);
            Vec4 c{.262f, .248f, .225f, .29f};
            c = c * (1 + .6f * broad + .4f * gradient_noise(w * 5) + .3f * gradient_noise(w * 19));
            auto blend = [&](Vec4 to, float t) { c = c * (1 - t) + to * t; };
            blend({.225f, .16f, .098f, .27f}, .55f * iron);
            blend({.066f, .068f, .061f, .17f}, .8f * crust);
            blend({.2f, .215f, .13f, .34f}, .5f * spots * (1 - crust));
            p.mesh.vertex_albedo.push_back(c);
        }
        makeRocks(talus, granite, 4);
        Rng r(seed.child("talus"));
        for (int i = 0; i < 46; i++) {
            float a = r.uniform() * kTwoPi, d = r.range(2.7f, 6.4f), t = r.uniform();
            float x = 1.15f * d * std::cos(a), y = d * std::sin(a), s = .13f + .62f * t * t * t;
            if (std::abs(x) < 1.7f && std::abs(y) < 1.5f) continue;
            float sy = s * r.range(.6f, .95f), sz = s * r.range(.42f, .75f);
            rock(r, {x, y, floorAt(x, y) + sz * .32f}, {s, sy, sz}, .4f);
            // Split fragments lie beside the block they came from.
            for (int k = 0; k < 4; k++) {
                float b = r.uniform() * kTwoPi, f = s * r.range(.12f, .32f), out = s * r.range(1, 1.5f);
                float fx = x + out * std::cos(b), fy = y + out * std::sin(b);
                rock(r, {fx, fy, floorAt(fx, fy) + f * .3f}, {f, f * .8f, f * .6f}, .6f);
            }
        }
        // Plates levered off by frost rest along the foot of each broken lip.
        for (int i = 0, laid = 0; i < 4000 && laid < 85; i++) {
            float x = r.range(-3.9f, 3.9f), y = r.range(-3.4f, 3.4f), a = r.uniform() * kTwoPi, t = r.uniform();
            float z = slab(x, y), above = slab(x + .16f * std::cos(a), y + .16f * std::sin(a));
            bool footing = std::abs(x + 1.72f) < .95f && std::abs(y - .55f) < .75f;
            if (above - z < .06f || z < 0 || footing) continue;
            float s = .05f + .2f * t * t, sy = s * r.range(.55f, .9f);
            rock(r, {x, y, z + s * .12f}, {s, sy, s * .42f}, .3f);
            laid++;
        }
        makeStones(grit, granite, mat_id(B::GravelRoad));
        makeTufts(weeds, .52f);
        for (int i = 0; i < 26000; i++) {
            float x = r.range(-7.4f, 7.4f), y = r.range(-6.6f, 6.6f);
            float z = floorAt(x, y), low = slab(x + .1f, y) + slab(x - .1f, y) + slab(x, y + .1f) + slab(x, y - .1f);
            bool hollow = low * .25f > z + .012f;
            float pocket = gradient_noise(phase + Vec3{x, y, 0} * .6f) + .4f * gradient_noise(phase + Vec3{x, y, 0} * 2.3f);
            if ((z > .02f && !hollow) || pocket < r.range(-.15f, .45f)) continue;
            stone(r, {x, y, z}, .006f, .06f);
        }
        for (int i = 0; i < 1500; i++) {
            float x = r.range(-7.4f, 7.4f), y = r.range(-6.6f, 6.6f), z = floorAt(x, y);
            if (z > .015f || gradient_noise(phase + Vec3{x, y, 0} * .55f) < .02f) continue;
            tuft(r, {x, y, z - .01f}, .95f);
        }
        shrubs(r);
        CutoutVolume v;
        v.half_extents = {7.5f, 6.8f, 2};
        v.target_z = 0;
        v.blend_width = 5;
        v.surface_material = mat_id(B::SierraSoil);
        asset.cutouts.push_back(v);
        auto& h = asset.terrain_hint;
        h.patch_radius = 26;
        h.slope_deg = 1.5f;
        h.relief_amplitude = .55f;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 8;
        h.grass_density = .5f;
        h.preferred_camera_dist = 12;
        h.preferred_target_z = 7.4f;
    }

    // Wind-pruned mats of dwarf willow, a hand's breadth deep.
    void shrubs(Rng& r) {
        Prototype sprig;
        sprig.name = "Dwarf willow sprig";
        auto& leaf = sprig.meshes.emplace_back();
        leaf.default_material = mat_id(B::LiveGrass);
        leaf.default_part = scrub;
        leaf.double_sided = true;
        auto& stem = sprig.curves.emplace_back();
        stem.material = mat_id(B::PonderosaBarkFissure);
        stem.part = scrub;
        for (int i = 0; i < 34; i++) {
            Rng q(seed.child("sprig", i));
            Vec2 d = q.disk();
            float h = q.range(.05f, .16f) * (1.1f - .6f * length(d));
            Vec3 top{d.x * .17f, d.y * .17f, h};
            stem.add_strand({{d.x * .05f, d.y * .05f, -.02f}, top * .6f, top}, {.0022f, .0016f, .0006f});
            for (int k = 0; k < 7; k++) {
                float a = q.uniform() * kTwoPi, up = q.range(.15f, .8f), size = q.range(.012f, .024f);
                Vec3 o = top * q.range(.55f, 1), t = normalize(polar(a, 1, up)), s = normalize(cross(Z, t)) * (size * .32f);
                uint32_t n = leaf.positions.size();
                for (Vec3 c : {o, o + t * (size * .5f) + s, o + t * size, o + t * (size * .5f) - s}) leaf.positions.push_back(c);
                leaf.indices.insert(leaf.indices.end(), {n, n + 1, n + 2, n, n + 2, n + 3});
            }
        }
        size_t id = repeat(std::move(sprig));
        if (env.burn_severity > .5f) return;
        for (int i = 0; i < 17; i++) {
            float a = r.uniform() * kTwoPi, d = r.range(3.5f, 6.4f), size = r.range(.25f, .7f);
            float cx = d * std::cos(a) * 1.12f, cy = d * std::sin(a);
            for (int k = 0; k < int(150 * size); k++) {
                Vec2 q = r.disk();
                float x = cx + q.x * size, y = cy + q.y * size * .7f;
                if (gradient_noise(phase + Vec3{x, y, 0} * 2.6f) < -.13f) continue;
                float yaw = r.uniform() * kTwoPi, s = r.range(.7f, 1.35f);
                InstanceState st;
                st.tint_scale = Vec3{.62f, .6f, .72f} * r.range(.8f, 1.2f);
                groups[id].add(at(x, y, floorAt(x, y)) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
            }
        }
    }

    // --- Lattice --------------------------------------------------------------
    float face(float z) const { return lerpf(foot, head, saturate((z - seatZ) / (H - .55f - seatZ))); }
    // Cable line just inside the rear lattice face.
    Vec3 tray(float x, float z) const { return {x, .035f - face(z) * .2887f, z}; }
    void lattice() {
        auto p = group("Tapered triangular lattice", tower);
        auto b = group("Leg plates and rock bolts", base);
        float top = H - .55f;
        truss(p, seatZ + .02f, top, foot, head, .62f, .03f, .0125f, zinc);
        for (int i = 0; i < 3; i++) {
            Vec3 q = leg(i, foot, 0);
            auto s = b.off(q.x, q.y, 0).to(Mat4::rotation_z(kHalfPi + i * kTwoPi / 3));
            s.box({0, 0, seatZ - .2f}, {.44f, .4f, .4f}, grout, .05f);
            s.box({0, 0, seatZ + .01f}, {.34f, .3f, .022f}, zinc, .003f);
            for (float x : sides)
                for (float y : sides) {
                    Vec3 c{x * .13f, y * .11f, seatZ + .021f};
                    bolted(s.xf.transform_point(c), Z, 1.05f);
                    s.rod(c, c + Z * .075f, .0095f, bright, 10);
                }
            for (int k = 0; k < 4; k++) {
                Vec3 n = polar(k * kHalfPi + .78f, 1);
                s.to(Mat4::from_basis(n, Z, cross(n, Z), {0, 0, seatZ + .02f}))
                    .extrude({{.025f, 0}, {.11f, 0}, {.025f, .14f}}, .008f, zinc);
            }
        }
        // Flanged field splices at each shipped section.
        for (float z = seatZ + 3.1f; z < top - 1; z += 3.1f)
            for (int i = 0; i < 3; i++) {
                Vec3 q = leg(i, face(z), z);
                for (float s : sides) p.rod(q + Z * (s * .002f), q + Z * (s * .016f), .062f, zinc, 20);
                for (int k = 0; k < 4; k++) bolted(q + polar(k * kHalfPi + .5f, .046f, .016f), Z, .45f);
            }
        // Step bolts climb one leg beside a tensioned fall-arrest cable.
        Vec3 dir = polar(kHalfPi + kTwoPi / 3, 1), side = cross(Z, dir);
        for (int k = 0; seatZ + 2.5f + k * .36f < top; k++) {
            float z = seatZ + 2.5f + k * .36f;
            Vec3 q = leg(1, face(z), z);
            Vec3 d = normalize(dir * .4f + side * (k % 2 ? 1.f : -1.f));
            p.rod(q + d * .025f, q + d * .18f, .0085f, bright, 8);
            p.rod(q + d * .18f, q + d * .186f, .014f, bright, 8);
        }
        auto& life = wires("Fall-arrest cable", tower, bright);
        cable(life, .005f, {leg(1, face(1), 1) + dir * .11f, leg(1, face(H * .5f), H * .5f) + dir * .11f, leg(1, face(top), top) + dir * .11f});
        auto cap = p.to(at(0, 0, top + .02f) * Mat4::rotation_z(kHalfPi));
        cap.drum(.29f, .29f, 0, .014f, zinc, 3);
    }

    // --- Camera mount ----------------------------------------------------------
    void ptz(Pen m, float heading, float dip, bool infrared) {
        // Pendant housing: wall cap, sun shroud, trim ring and a clear dome.
        auto c = group("Pendant PTZ housing", camera, m.xf);
        c.drum(.04f, .04f, .29f, .4f, white, 24);
        c.lathe({{0, .02f}, {.15f, .02f}, {.15f, .02f}, {.162f, .03f}, {.165f, .15f}, {.155f, .22f}, {.11f, .28f},
                 {.05f, .305f}, {0, .306f}}, white, 56);
        c.lathe({{.158f, -.012f}, {.172f, -.012f}, {.172f, -.012f}, {.176f, .0f}, {.176f, .022f}, {.17f, .034f}, {.16f, .034f}}, grey, 56);
        c.lathe({{0, .012f}, {.15f, .012f}, {.15f, .012f}, {.15f, .02f}, {0, .02f}}, black, 40);
        for (int i = 0; i < 4; i++) {
            Vec3 d = polar(i * kHalfPi + .4f, 1);
            bolted(c.xf.transform_point(d * .172f + Z * .01f), c.xf.transform_vector(d), .28f);
        }
        auto g = group("Dome bubble", dome, m.xf);
        Outline shell;
        for (int i = 0; i <= 16; i++) {
            float a = kHalfPi * i / 16;
            shell.push_back({.152f * std::sin(a), -.03f - .152f * std::cos(a)});
        }
        shell.push_back({.152f, .012f});
        g.lathe(shell, bubble, 56);
        // Yoke and camera block turned to the current patrol bearing.
        auto h = c.to(at(0, 0, -.045f) * Mat4::rotation_z(heading));
        for (float s : sides) h.box({0, s * .092f, .02f}, {.07f, .016f, .1f}, black, .006f);
        auto b = h.to(Mat4::rotation_y(dip));
        b.box({-.01f, 0, 0}, {.15f, .15f, .125f}, black, .03f);
        b.rod({.05f, .02f, .012f}, {.093f, .02f, .012f}, .044f, black, 28);
        b.rod({.093f, .02f, .012f}, {.095f, .02f, .012f}, .036f, optic, 28);
        b.rod({.05f, -.045f, -.028f}, {.084f, -.045f, -.028f}, infrared ? .024f : .014f, infrared ? grey : black, 20);
        b.rod({.084f, -.045f, -.028f}, {.086f, -.045f, -.028f}, infrared ? .019f : .01f, optic, 20);
    }

    void crown() {
        float z = H - .16f;
        auto p = group("Camera mount", mount);
        p.rod({0, 0, H - 1.1f}, {0, 0, H + .22f}, .045f, zinc, 20);
        p.box({0, 0, H - 1.0f}, {.3f, .05f, .05f}, zinc, .004f);
        auto a = p.to(at(0, 0, z) * Mat4::rotation_z(-.14f));
        a.box({0, 0, .16f}, {2.1f, .08f, .08f}, zinc, .008f);
        a.box({0, 0, .16f}, {.16f, .14f, .13f}, zinc, .006f);
        for (float s : sides) {
            a.bar({s * .05f, 0, -.32f}, {s * .7f, 0, .12f}, .035f, .035f, zinc, Y);
            a.box({s * 1.05f, 0, .16f}, {.006f, .084f, .084f}, black, .002f);
            for (float t : sides) bolted(a.xf.transform_point({t * .055f, s * .072f, .16f}), a.xf.transform_vector(Y) * s, .5f);
            a.box({s * .92f, 0, .112f}, {.13f, .13f, .014f}, zinc, .003f);
            ptz(a.off(s * .92f, 0, -.3f), s > 0 ? 2.2f : 1.05f, .1f, s < 0);
        }
        // Rod and wind sensor clear the camera sightlines overhead.
        auto r = group("Air terminal", bond, p.xf);
        r.rod({0, 0, H + .22f}, {0, 0, H + 1.0f}, .0085f, copper, 10);
        r.rod({0, 0, H + 1.0f}, {0, 0, H + 1.16f}, .0085f, copper, 10, .001f);
        auto w = group("Sonic wind sensor", anemo, a.off(.5f, 0, .2f).xf);
        w.drum(.017f, .017f, 0, .34f, zinc, 14);
        w.lathe({{0, .33f}, {.034f, .33f}, {.034f, .33f}, {.04f, .35f}, {.04f, .42f}, {.05f, .43f}, {.05f, .45f}, {.02f, .458f}, {0, .458f}}, white, 28);
        for (int i = 0; i < 3; i++) {
            Vec3 q = polar(i * kTwoPi / 3, .044f);
            w.rod(q + Z * .45f, q + Z * .53f, .0045f, white, 8);
        }
        w.lathe({{0, .53f}, {.054f, .53f}, {.054f, .53f}, {.054f, .54f}, {.03f, .557f}, {0, .56f}}, white, 28);
        auto& leads = wires("Camera leads", wiring, black);
        for (float s : sides) {
            auto t = [&](Vec3 q) { return a.xf.transform_point(q); };
            cable(leads, .0075f, {t({s * .86f, .02f, .08f}), t({s * .8f, .05f, .1f}), t({s * .5f, .052f, .13f}), t({s * .15f, .06f, .08f}),
                                  t({s * .04f, .055f, -.12f}), t({s * .03f, .05f, -.5f}), tray(s * .03f, H - 1.5f)});
            for (float x : {.3f, .5f, .7f}) a.box({s * x, 0, .16f}, {.012f, .088f, .088f}, black, .002f);
        }
    }

    // --- Backhaul ---------------------------------------------------------------
    void backhaul() {
        float z = H - 2.35f;
        Vec3 n = polar(hop, 1);
        auto p = group("Shrouded parabolic antenna", dish);
        float off = face(z) * .5f + .5f;
        Vec3 c = n * off + Z * z;
        auto f = Basis::from_normal(n);
        auto d = p.to(Mat4::from_basis(cross(Z, n), Z, n, c));
        // Spun reflector back, rolled rim, cylindrical shroud, taut radome.
        d.lathe({{0, -.2f}, {.12f, -.2f}, {.12f, -.2f}, {.22f, -.17f}, {.36f, -.09f}, {.44f, .0f}, {.44f, .0f},
                 {.456f, .0f}, {.456f, .014f}, {.448f, .02f}, {.448f, .2f}, {.448f, .2f}, {.458f, .204f}, {.458f, .222f}, {.44f, .226f}}, white, 72);
        d.lathe({{.44f, .226f}, {.3f, .24f}, {.12f, .247f}, {0, .248f}}, radomeSkin, 72);
        for (int i = 0; i < 12; i++) d.to(Mat4::translation(polar(i * kPi / 6, .455f, .2f))).box({}, {.02f, .02f, .06f}, zinc, .003f);
        d.drum(.075f, .075f, -.3f, -.19f, grey, 24);
        d.box({0, -.02f, -.36f}, {.22f, .27f, .12f}, grey, .015f); // Outdoor radio unit
        for (int i = 0; i < 7; i++) d.box({-.09f + .03f * i, -.02f, -.43f}, {.006f, .25f, .03f}, grey);
        auto h = group("Dish pipe mount", mount);
        Vec3 pipe = n * (face(z) * .5f + .06f);
        h.rod(pipe + Z * (z - .55f), pipe + Z * (z + .55f), .044f, zinc, 18);
        for (float s : sides) {
            h.bar(pipe + Z * (z + s * .43f), n * -.02f + Z * (z + s * .43f), .06f, .05f, zinc);
            h.bar(pipe + Z * (z + s * .16f) + n * .02f, c - n * .19f + Z * (s * .1f), .07f, .012f, zinc, f.tangent);
            h.box(pipe + Z * (z + s * .16f), {.13f, .13f, .05f}, zinc, .006f);
        }
        h.rod(c - n * .16f + cross(Z, n) * .34f, n * -.1f + cross(Z, n) * .16f + Z * (z + .1f), .012f, zinc, 10);
        auto& w = wires("Waveguide and coax", wiring, black);
        cable(w, .009f, {c - n * .36f - Z * .15f, c - n * .34f - Z * .42f, pipe * .7f + Z * (z - .72f), tray(.03f, z - 1.2f), tray(.03f, z - 2)});
    }

    // --- Power --------------------------------------------------------------------
    void power() {
        // Two portrait modules share a torque tube strapped across the lattice.
        float z = H * .5f + .05f, tilt = .92f;
        Vec3 n = polar(sunward, 1);
        Vec3 c = n * (face(z) * .5f + .56f) + Z * z;
        auto p = group("Twin solar modules", solar);
        auto m = p.to(aimed(c, sunward, tilt + .12f * env.wind_damage));
        for (int i : {0, 1}) {
            auto q = m.off((i ? .54f : -.54f), 0, 0);
            module(q, 1.04f, 1.66f, 6, 10, cell, backsheet, alloy, bus);
        }
        for (float s : sides) {
            m.box({0, s * .46f, -.056f}, {2.16f, .042f, .042f}, alloy, .003f);
            m.box({s * .34f, 0, -.1f}, {.05f, 1.3f, .046f}, zinc, .003f);
            Vec3 a = m.xf.transform_point({s * .34f, .42f, -.12f}), b = m.xf.transform_point({s * .34f, -.42f, -.12f});
            float in = face(z) * .28f;
            Vec3 side = m.xf.transform_vector(X) * (s * in);
            p.bar(b, side + Z * (b.z + .04f), .045f, .045f, zinc);
            p.bar(a, side + Z * (a.z - .05f), .045f, .045f, zinc);
            p.bar(b, side + Z * (a.z - .25f), .035f, .035f, zinc);
            p.box(side + Z * (b.z + .04f), {.12f, .12f, .06f}, zinc, .005f);
            p.box(side + Z * (a.z - .05f), {.12f, .12f, .06f}, zinc, .005f);
        }
        for (float t : {-.2f, .2f}) p.rod(m.xf.transform_vector(X) * (-face(z) * .5f) + Z * (z + t), m.xf.transform_vector(X) * (face(z) * .5f) + Z * (z + t), .024f, zinc, 12);

        // Battery and radio cabinets on a strut frame pinned to the slab.
        float x = -1.72f, y = .55f, ground = slab(x, y);
        auto e = group("Rock-bolted battery frame", battery, at(x, y, .52f) * Mat4::rotation_z(.2f));
        for (float s : sides) {
            for (float t : sides) {
                Vec3 q{s * .52f, t * .26f, 0};
                Vec3 w = e.xf.transform_point(q);
                float drop = slab(w.x, w.y) - .52f;
                e.box({q.x, q.y, .5f * (drop + (t < 0 ? 1.5f : 0))}, {.042f, .042f, (t < 0 ? 1.5f : 0) - drop}, zinc, .003f);
                e.box({q.x, q.y, drop + .012f}, {.17f, .15f, .014f}, zinc, .002f);
                e.box({q.x, q.y, drop - .05f}, {.24f, .22f, .12f}, grout, .03f);
                for (float k : sides) bolted(e.xf.transform_point({q.x + k * .058f, q.y, drop + .019f}), Z, .9f);
            }
            e.box({s * .52f, 0, -.02f}, {.042f, .56f, .042f}, zinc, .003f);
            e.bar({s * .52f, .24f, -.02f}, {s * .52f, -.24f, .62f}, .034f, .034f, zinc);
        }
        for (float t : {-.26f, 0.f, .26f}) e.box({0, t, 0}, {1.12f, .042f, .042f}, zinc, .003f);
        for (float h : {.72f, 1.42f}) e.box({0, -.26f, h}, {1.12f, .042f, .042f}, zinc, .003f);
        cabinet(e.off(-.02f, .04f, .022f), {1.02f, .5f, .62f}, grey, zinc, black, sign);
        cabinet(e.off(.2f, -.1f, .78f), {.56f, .27f, .62f}, white, zinc, black, sign);
        e.box({-.36f, -.2f, 1.12f}, {.2f, .1f, .28f}, grey, .01f);
        drift(e, {0, .06f, .67f}, {1.05f, .6f}, snow);

        auto k = group("Liquidtight conduit", wiring);
        auto g = [&](Vec3 q) { return e.xf.transform_point(q); };
        Vec3 l = leg(2, foot, 0);
        Points route{g({.42f, .0f, .03f}), g({.6f, .0f, -.12f}), g({.8f, -.1f, ground - .44f}), {-.85f, .1f, .39f}, {-.3f, -.1f, .4f}, tray(0, .85f), tray(0, 1.3f), tray(0, 1.8f)};
        auto& w = wires("Armored feeder", wiring, black);
        cable(w, .019f, route);
        cable(w, .012f, {tray(0, 1.7f), tray(0, 3), tray(0, z - .4f), tray(0, H - 4), tray(.01f, H - 2), tray(.01f, H - 1.2f)});
        cable(w, .012f, {tray(-.03f, 1.7f), tray(-.03f, 3), tray(-.03f, z - .4f), c - n * .25f - Z * .05f, m.xf.transform_point({.1f, .5f, -.05f})});
        for (float h = 1.2f; h < H - 1.5f; h += .62f) k.box(tray(-.01f, h), {.075f, .034f, .012f}, black, .002f);
        auto& gnd = wires("Ground conductor", bond, copper);
        Points strap;
        for (float h = H - .4f; h > .8f; h -= .8f) strap.push_back(leg(2, face(h), h) * 1.06f + Z * (h * -.06f));
        strap.push_back(l * 1.35f + Z * .42f);
        for (float t = 1.9f; t < 6; t += .5f) strap.push_back(l * t + Z * (slab(l.x * t, l.y * t) + .012f));
        cable(gnd, .0075f, strap);
    }

    void build() {
        makeBolt(base, bright);
        rockwork();
        lattice();
        crown();
        backhaul();
        power();
        ship();
        // The summit drains freely: no rising damp, so no moss on the rock.
        auto drained = [](Mesh& m) {
            for (auto& a : m.attrs) {
                a.height_above_ground = 3;
                a.moisture = 0;
            }
        };
        for (auto& m : asset.meshes)
            if (m.default_part == bedrock) drained(m);
        for (auto& p : asset.prototypes)
            if (p.name == "Angular boulder") drained(p.meshes[0]);
        asset.bounds = {{-3.1f, -2.6f, -.2f}, {3.1f, 2.6f, H + 1.2f}}; // Frame the installation, not the talus
        asset.estimated_mass_kg = 640 + 58 * H + 2650 * 9.2;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "solar_wildfire_camera_mast";
    out.category = "structure.monitoring";
    CameraMast s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "solar_wildfire_camera_mast", "structure.monitoring",
    "Ridgetop wildfire detection mast with twin PTZ domes, microwave backhaul and solar power on a granite slab",
    generate_asset)
