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
    // Rolled angle with its heel on the line a-b, legs opening toward `in`.
    void angle(Vec3 a, Vec3 b, float leg, float t, MaterialId id, Vec3 in) const {
        Vec3 u = normalize(b - a);
        in = normalize(in - u * dot(in, u));
        Vec3 side = cross(u, in), c = (a + b) * .5f;
        float l = length(b - a) * .5f;
        for (Vec3 p : {normalize(in + side), normalize(in - side)})
            add(geom_ops::make_box({l, leg * .5f, t * .5f}, id, part),
                Mat4::from_basis(u, p, cross(u, p), c + p * (leg * .5f)));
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

    // Ragged margin along a closed outline. Offsets grow outward.
    void verge(const Outline& o, float stonesPerM, float tuftsPerM, float spread = .28f) {
        for (size_t i = 0; i < o.size(); i++) {
            Vec2 a = o[i], b = o[(i + 1) % o.size()], d = b - a;
            float l = length(d);
            Vec2 n{d.y / l, -d.x / l};
            Rng r(seed.child("verge", i));
            for (int k = 0; k < int(l * stonesPerM); k++) {
                float t = r.uniform(), e = r.normal(0, spread);
                Vec2 q = a + d * t + n * e;
                stone(r, {q.x, q.y, 0}, .008f, .04f);
            }
            for (int k = 0; k < int(l * tuftsPerM); k++) {
                float t = r.uniform(), e = std::abs(r.normal(0, spread * 2.4f)) + .03f;
                Vec2 q = a + d * t + n * e;
                if (gradient_noise(phase + Vec3{q.x, q.y, 0} * 1.1f) > -.12f) tuft(r, {q.x, q.y, 0});
            }
        }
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

struct WeatherStation : Kit {
    float H = clampf(params.get_float("height", 10), 6, 15);
    float hx = clampf(params.get_float("pad_length", 9.6f), 8.4f, 16) * .5f;
    float hy = clampf(params.get_float("pad_width", 5.2f), 4.6f, 10) * .5f;
    float sunward = deg_to_rad(params.get_float("solar_heading", 112));
    float wind = deg_to_rad(params.get_float("wind_heading", 205));
    float grade = .07f; // Top of the stone bed

    PartId ground = asset.register_part("Crushed stone sensor pad", "ground.gravel");
    PartId base = asset.register_part("Sensor footings", "building.foundation");
    PartId tower = asset.register_part("Tilt-down lattice mast", "structure.steel");
    PartId hoist = asset.register_part("Gin post and winch", "structure.hardware");
    PartId anemo = asset.register_part("Wind sensors", "instrument.anemometer");
    PartId thermo = asset.register_part("Aspirated temperature and humidity shield", "instrument.thermometer");
    PartId gauge = asset.register_part("Heated tipping-bucket gauge", "instrument.rain_gauge");
    PartId alter = asset.register_part("Alter wind shield", "instrument.wind_shield");
    PartId lidar = asset.register_part("Laser ceilometer", "instrument.ceilometer");
    PartId visi = asset.register_part("Forward-scatter visibility sensor", "instrument.visibility");
    PartId logger = asset.register_part("Data collection cabinet", "infrastructure.electrical");
    PartId solar = asset.register_part("Photovoltaic supply", "solar.panel");
    PartId lamp = asset.register_part("Obstruction light", "infrastructure.light");
    PartId wiring = asset.register_part("Sensor cabling and conduit", "infrastructure.conduit");
    PartId weeds = asset.register_part("Pad margin grass", "vegetation.grass");

    MaterialId alloy = finish("mast_aluminum", B::GalvanizedSteel, {.46f, .475f, .48f}, .46f, .43f + .12f * wear,
                              D::CorrugatedMetal, .03f, .78f);
    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .52f + .1f * wear,
                             D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId white = paint("instrument_white", {.66f, .665f, .64f}, .7f, .42f);
    MaterialId ivory = finish("uv_aged_plastic", B::DefaultNeutral, {.62f, .605f, .55f}, .66f, .5f,
                              D::LimeMortar, .008f);
    MaterialId concrete = finish("sensor_footing", B::CastConcrete, {.3f, .285f, .25f}, .33f, .85f, D::LimeMortar, .1f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .7f, D::None);
    MaterialId cell = glazed("solar_panel", {.0062f, .0075f, .0125f}, .03f, .2f);
    MaterialId bus = finish("cell_busbar", B::GalvanizedSteel, {.2f, .2f, .2f}, .2f, .45f, D::None, 0, .6f);
    MaterialId lens = glazed("ceilometer_window", {.012f, .02f, .024f}, .02f, .08f);
    MaterialId sign = paint("warning_yellow", {.66f, .41f, .025f}, .6f);
    MaterialId copper = finish("ground_copper", B::GalvanizedSteel, {.2f, .1f, .055f}, .3f, .6f, D::None, 0, .7f);
    MaterialId red = tinted("obstruction_red_lens", {.6f, .018f, .01f}, .7f);
    MaterialId snow = snowpack();

    void footing(float x, float y, float w, float d, float top = .06f) {
        auto p = group("Cast footing", base, at(x, y, grade));
        p.box({0, 0, top * .5f - .3f}, {w, d, top + .6f}, concrete, .018f);
    }
    // Flanged instrument post standing on a footing.
    Pen post(const char* name, PartId id, float x, float y, float h, float r = .045f) {
        footing(x, y, .5f, .5f);
        auto p = group(name, id, at(x, y, grade + .06f));
        p.drum(.11f, .11f, 0, .012f, zinc, 24);
        p.drum(r + .012f, r, .012f, .05f, zinc, 20);
        p.drum(r, r, 0, h, zinc, 20);
        p.drum(r + .004f, r + .004f, h, h + .008f, zinc, 20);
        for (int i = 0; i < 4; i++) bolted(p.xf.transform_point(polar(i * kHalfPi + .78f, .083f, .012f)), Z, .55f);
        return p;
    }

    // --- Ten metre wind mast -------------------------------------------------
    Vec3 mastAt{.35f, -1.15f, 0};
    static constexpr float face = .3f, hinge = .34f;

    void mast() {
        footing(mastAt.x, mastAt.y, 1.05f, 1.05f, .1f);
        auto p = group("Triangular aluminum mast", tower, at(mastAt.x, mastAt.y, grade + .1f));
        float foot = hinge + .07f;
        // Hinged base: two cheek plates, pin, and the plate that swings with the mast.
        for (float s : sides) {
            p.box({s * .215f, 0, .2f}, {.016f, .3f, .4f}, zinc, .003f);
            p.box({s * .25f, 0, .012f}, {.18f, .38f, .024f}, zinc, .003f);
            for (float t : sides) bolted(p.xf.transform_point({s * .285f, t * .14f, .026f}), Z);
        }
        p.rod({-.26f, 0, hinge}, {.26f, 0, hinge}, .019f, bright, 16);
        for (float s : sides) p.rod({s * .23f, 0, hinge}, {s * .255f, 0, hinge}, .032f, bright, 6);
        p.box({0, 0, foot - .012f}, {.4f, .4f, .024f}, zinc, .003f);
        for (float s : sides) p.box({s * .19f, 0, hinge + .01f}, {.016f, .16f, .09f}, zinc, .003f);
        truss(p, foot, H - .5f, face, face, .335f, .0175f, .0085f, alloy);
        // Splice sleeves with through-bolts at the factory section lengths.
        for (float z = 3.05f; z < H - 1; z += 3.05f)
            for (int i = 0; i < 3; i++) {
                Vec3 q = leg(i, face, z);
                p.rod(q - Z * .09f, q + Z * .09f, .0225f, zinc, 12);
                for (float s : sides) bolted(p.xf.transform_point(q + Z * (s * .05f) + polar(kHalfPi + i * kTwoPi / 3, .022f)),
                                             polar(kHalfPi + i * kTwoPi / 3, 1), .4f);
            }
        float cap = H - .5f;
        p.to(at(0, 0, cap) * Mat4::rotation_z(kHalfPi)).drum(.2f, .2f, -.006f, .008f, zinc, 3);
        p.drum(.03f, .03f, cap - .7f, H + .12f, alloy, 16);

        // Fixed gin post with sheave and hand winch lowers the mast about its pin.
        auto g = group("Gin post", hoist, p.xf);
        for (float s : sides) {
            g.box({s * .34f, -.12f, 1.35f}, {.08f, .1f, 2.7f}, zinc, .008f);
            g.box({s * .34f, -.12f, .008f}, {.18f, .24f, .016f}, zinc, .003f);
            bolted(g.xf.transform_point({s * .39f, -.03f, .018f}), Z, .8f);
            g.bar({s * .34f, -.12f, .5f}, {s * .34f, -.48f, .02f}, .05f, .05f, zinc);
        }
        g.box({0, -.12f, 2.72f}, {.78f, .1f, .08f}, zinc, .006f);
        g.rod({-.03f, -.12f, 2.82f}, {.03f, -.12f, 2.82f}, .06f, bright, 24);
        g.box({.4f, -.12f, 1.06f}, {.05f, .16f, .2f}, sign, .005f);
        g.rod({.4f, -.12f, 1.06f}, {.53f, -.12f, 1.06f}, .042f, bright, 20);
        for (float x : {.43f, .52f}) g.rod({x, -.12f, 1.06f}, {x + .006f, -.12f, 1.06f}, .075f, bright, 24);
        g.bar({.555f, -.12f, 1.06f}, {.555f, .1f, 1.21f}, .024f, .008f, bright, X);
        g.rod({.555f, .1f, 1.21f}, {.66f, .1f, 1.21f}, .014f, black, 12);
        auto& rope = wires("Winch rope", hoist, bright);
        auto w = [&](float x, float y, float z) { return g.xf.transform_point({x, y, z}); };
        cable(rope, .0035f, {w(.47f, -.16f, 1.07f), w(.3f, -.17f, 2.1f), w(.02f, -.18f, 2.82f)});
        cable(rope, .0035f, {w(0, -.09f, 2.875f), w(0, -.09f, 3.6f), w(0, -.087f, 4.4f)});

        crossarm(p.off(0, 0, H - .06f));
        auto l = group("Obstruction light", lamp, p.off(0, .12f, H - .62f).xf);
        l.rod({0, -.02f, .02f}, {0, .32f, .02f}, .013f, zinc, 10);
        for (float s : sides) {
            l.rod({0, .3f, .02f}, {s * .09f, .3f, .02f}, .012f, zinc, 8);
            auto q = l.off(s * .1f, .3f, 0);
            q.lathe({{0, 0}, {.045f, 0}, {.045f, 0}, {.045f, .06f}, {.045f, .06f}, {.04f, .066f}, {0, .066f}}, sign, 20);
            q.lathe({{.036f, .066f}, {.043f, .1f}, {.04f, .15f}, {.022f, .182f}, {0, .19f}}, red, 20);
            q.drum(.012f, .012f, .066f, .14f, ivory, 8);
        }
        // Lightning spike on its own standoff, bonded to ground down one leg.
        auto r = group("Lightning terminal", tower, p.xf);
        Vec3 q = leg(1, face, 0);
        r.rod(q + Z * (H - 1.5f), q + Z * (H + .85f), .009f, copper, 8);
        r.rod(q + Z * (H + .85f), q + Z * (H + 1), .009f, copper, 8, .001f);
        for (float z : {H - 1.4f, H - .6f}) r.box(q + Z * z, {.05f, .05f, .03f}, zinc, .003f);
        auto& bond = wires("Ground conductor", wiring, copper);
        Points down;
        for (float z = H - 1.4f; z > .5f; z -= .6f) down.push_back(p.xf.transform_point(q * 1.12f + Z * z));
        down.push_back(p.xf.transform_point(q * 2 + Z * .1f));
        down.push_back(p.xf.transform_point(q * 5 - Z * .3f));
        cable(bond, .0065f, down);
        auto& signal = wires("Wind sensor cable", wiring, black);
        Points run;
        Vec3 v = leg(2, face, 0);
        for (float z = H - .3f; z > .6f; z -= .45f)
            run.push_back(p.xf.transform_point(v * (.86f + .05f * std::sin(z * 9)) + Z * z));
        run.push_back(p.xf.transform_point({-.16f, .36f, .3f}));
        run.push_back(p.xf.transform_point({-.17f, .55f, .02f}));
        run.push_back(p.xf.transform_point({-.17f, .7f, -.3f}));
        cable(signal, .009f, run);
        for (float z = .8f; z < H - .6f; z += .9f) {
            auto tie = group("Cable tie", wiring, p.off(v.x * .93f, v.y * .93f, z).xf);
            tie.drum(.031f, .031f, -.004f, .004f, black, 10);
        }
    }

    void crossarm(Pen p) {
        auto s = Pen{p.mesh, p.part, p.xf * Mat4::rotation_z(.12f)};
        s.rod({-.98f, 0, 0}, {.98f, 0, 0}, .024f, alloy, 16);
        s.box({}, {.12f, .1f, .1f}, zinc, .006f);
        for (float t : sides) {
            bolted(s.xf.transform_point({t * .035f, .052f, 0}), s.xf.transform_vector(Y), .5f);
            s.rod({t * .98f, 0, 0}, {t * .995f, 0, 0}, .027f, black, 14);
            s.rod({t * .9f, 0, 0}, {t * .9f, 0, .16f}, .017f, alloy, 14);
            s.box({t * .9f, 0, .01f}, {.07f, .07f, .065f}, zinc, .005f);
        }
        // Three-cup rotor on a sealed transducer body.
        auto cup = group("Three-cup anemometer", anemo, s.off(.9f, 0, .16f).xf);
        cup.lathe({{0, 0}, {.034f, 0}, {.034f, 0}, {.036f, .02f}, {.036f, .13f}, {.026f, .15f}, {.012f, .155f}, {0, .155f}}, black, 24);
        cup.drum(.007f, .007f, .15f, .2f, bright, 10);
        cup.lathe({{0, .19f}, {.026f, .19f}, {.026f, .19f}, {.026f, .215f}, {.012f, .23f}, {0, .232f}}, black, 20);
        for (int i = 0; i < 3; i++) {
            float a = .7f + i * kTwoPi / 3;
            cup.rod(polar(a, .02f, .203f), polar(a, .155f, .203f), .0045f, bright, 8);
            Vec3 t = polar(a + kHalfPi, 1);
            auto c = cup.to(Mat4::from_basis(polar(a, 1), Z * -1.f, t, polar(a, .2f, .203f)));
            c.lathe({{0, -.052f}, {.018f, -.046f}, {.05f, .008f}, {.053f, .02f}, {.053f, .02f}, {.05f, .02f},
                     {.05f, .02f}, {.047f, .008f}, {.016f, -.042f}, {0, -.047f}}, black, 24);
        }
        // Counterweighted vane trimmed to the prevailing wind.
        auto vane = group("Wind vane", anemo, s.off(-.9f, 0, .16f).xf);
        vane.lathe({{0, 0}, {.034f, 0}, {.034f, 0}, {.036f, .02f}, {.036f, .13f}, {.026f, .15f}, {.012f, .155f}, {0, .155f}}, black, 24);
        vane.drum(.007f, .007f, .15f, .22f, bright, 10);
        auto dial = vane.off(0, 0, .205f).to(Mat4::rotation_z(wind));
        dial.drum(.022f, .022f, -.014f, .018f, black, 16);
        dial.rod({-.42f, 0, 0}, {.23f, 0, 0}, .006f, bright, 10);
        dial.rod({.2f, 0, 0}, {.29f, 0, 0}, .017f, bright, 14, .006f);
        auto fin = dial.to(Mat4::translation({-.25f, .0015f, 0}) * Mat4::rotation_x(kHalfPi));
        fin.extrude({{.02f, -.02f}, {.02f, .02f}, {-.1f, .13f}, {-.29f, .15f}, {-.26f, 0}, {-.29f, -.15f}, {-.1f, -.13f}},
                    .003f, black);
        // Sonic head: three transducer fingers curving over the sampled volume.
        auto sonic = group("Ultrasonic anemometer", anemo, p.off(0, 0, .16f).xf);
        sonic.lathe({{0, 0}, {.042f, 0}, {.042f, 0}, {.05f, .03f}, {.05f, .19f}, {.05f, .19f}, {.03f, .215f}, {0, .22f}}, white, 28);
        sonic.drum(.053f, .053f, .05f, .056f, black, 28);
        for (int i = 0; i < 3; i++) {
            float a = .4f + i * kTwoPi / 3;
            Points arm{polar(a, .035f, .18f), polar(a, .08f, .25f), polar(a, .1f, .33f), polar(a, .09f, .4f), polar(a, .062f, .43f)};
            sonic.bend(arm, .0075f, white, 10);
            sonic.rod(arm.back(), polar(a, .05f, .395f), .012f, black, 12);
        }
        sonic.drum(.004f, .001f, .2f, .56f, bright, 6);
    }

    // --- Ground-level instruments --------------------------------------------
    void radiationShield() {
        auto p = post("Shield post", thermo, 1.42f, 1.25f, 2.05f);
        p.rod({0, 0, 1.98f}, {.62f, 0, 1.98f}, .022f, white, 16);
        p.box({0, 0, 1.98f}, {.12f, .12f, .09f}, zinc, .006f);
        p.bar({.03f, 0, 1.62f}, {.4f, 0, 1.96f}, .03f, .008f, zinc);
        auto s = p.off(.66f, 0, 1.46f);
        // Dished plates carry their drip lips well below the next plate, so
        // the stack stays dark inside from every sun angle.
        for (int i = 0; i < 14; i++) {
            float z = i * .031f, r = .142f + .012f * std::sin(i * kPi / 13);
            s.off(0, 0, z).lathe({{.075f, .018f}, {r - .003f, -.005f}, {r, -.004f}, {r, -.004f}, {r - .002f, .001f},
                                  {r - .026f, .014f}, {.075f, .023f}}, white, 44);
        }
        s.drum(.052f, .052f, -.03f, .43f, black, 20);
        s.lathe({{0, -.05f}, {.06f, -.05f}, {.06f, -.05f}, {.068f, -.03f}, {.068f, .0f}, {.05f, .002f}}, white, 28);
        for (int i = 0; i < 3; i++) {
            Vec3 q = polar(i * kTwoPi / 3 + .3f, .1f);
            s.rod(q - Z * .012f, q + Z * .46f, .005f, bright, 8);
        }
        // Fan housing above the stack draws air past the elements.
        s.lathe({{0, .43f}, {.155f, .43f}, {.155f, .43f}, {.158f, .445f}, {.12f, .47f}, {.12f, .47f}, {.12f, .62f},
                 {.12f, .62f}, {.165f, .615f}, {.168f, .625f}, {.12f, .665f}, {.05f, .682f}, {0, .685f}}, white, 44);
        for (int i = 0; i < 20; i++) {
            Vec3 q = polar(i * kTwoPi / 20, .1195f, .545f);
            s.to(Mat4::translation(q) * Mat4::rotation_z(i * kTwoPi / 20)).box({}, {.004f, .016f, .1f}, black);
        }
        s.box({-.07f, 0, .52f}, {.16f, .07f, .05f}, zinc, .004f);
        auto& c = wires("Aspirator cable", wiring, black);
        cable(c, .0065f, {s.xf.transform_point({-.12f, .02f, .5f}), s.xf.transform_point({-.3f, .03f, .36f}),
                          s.xf.transform_point({-.55f, .055f, .45f}), p.xf.transform_point({.02f, .06f, 1.7f}),
                          p.xf.transform_point({0, .055f, .9f}), p.xf.transform_point({0, .06f, .2f}),
                          p.xf.transform_point({0, .14f, -.12f})});
        drift(s, {0, 0, .67f}, {.24f, .24f}, snow);
    }

    void rainGauge() {
        float x = hx - 1.35f, y = .35f;
        auto p = post("Gauge pedestal", gauge, x, y, .62f, .057f);
        p.lathe({{0, .6f}, {.1f, .6f}, {.1f, .6f}, {.152f, .66f}, {.152f, .66f}, {.156f, .665f}, {.156f, .7f},
                 {.156f, .7f}, {.152f, .705f}, {.152f, 1.24f}, {.152f, 1.24f}, {.158f, 1.25f}, {.158f, 1.285f},
                 {.153f, 1.29f}, {.149f, 1.285f}, {.146f, 1.2f}, {.04f, 1.08f}, {0, 1.08f}}, white, 56);
        p.off(0, 0, 1.17f).drum(.118f, .118f, 0, .003f, bright, 32);
        for (int i = 0; i < 9; i++) {
            float t = (i - 4) * .026f, l = std::sqrt(.0137f - t * t);
            p.bar({t, -l, 1.175f}, {t, l, 1.175f}, .003f, .004f, black);
            p.bar({-l, t, 1.175f}, {l, t, 1.175f}, .003f, .004f, black);
        }
        for (int i = 0; i < 3; i++) {
            Vec3 d = polar(i * kTwoPi / 3 + .6f, 1);
            bolted(p.xf.transform_point(d * .156f + Z * .682f), d, .4f);
        }
        p.facing(1.9f, {0, 0, 0}).box({0, .155f, .9f}, {.09f, .006f, .06f}, zinc);

        // Alter shield: free-swinging leaves on a ring level with the orifice.
        auto s = group("Alter shield frame", alter, p.xf);
        constexpr float R = .61f, top = 1.31f;
        for (int i = 0; i < 48; i++)
            s.rod(polar(i * kTwoPi / 48, R, top), polar((i + 1) * kTwoPi / 48, R, top), .0105f, zinc, 8);
        for (int i = 0; i < 4; i++) {
            float a = i * kHalfPi + .785f;
            s.rod(polar(a, R, top), polar(a, R + .1f, -.35f), .0165f, zinc, 12);
            s.rod(polar(a, .06f, .46f), polar(a, R + .064f, .46f), .008f, zinc, 8);
            s.off(polar(a, R + .08f).x, polar(a, R + .08f).y, -.05f).drum(.06f, .06f, 0, .012f, zinc, 16);
        }
        Prototype leaf;
        leaf.name = "Swinging shield leaf";
        Pen l{leaf.meshes.emplace_back(), alter};
        // Rolled edges stiffen each tapering sheet; the eye loops over the ring.
        l.to(Mat4::translation({-.0008f, 0, 0}) * Mat4::from_basis(Y, Z, X, {}))
            .extrude({{-.021f, -.42f}, {.021f, -.42f}, {.04f, -.02f}, {-.04f, -.02f}}, .0016f, zinc);
        for (float t : sides) l.rod({0, t * .021f, -.42f}, {0, t * .04f, -.02f}, .0032f, bright, 6);
        l.rod({0, -.024f, 0}, {0, .024f, 0}, .015f, bright, 10);
        l.box({.0f, 0, -.012f}, {.006f, .046f, .024f}, zinc);
        size_t blades = repeat(std::move(leaf));
        Vec3 push = polar(wind, 1);
        for (int i = 0; i < 32; i++) {
            Rng r(seed.child("leaf", i));
            float a = (i + .5f) * kTwoPi / 32;
            bool lost = r.chance(.35f * env.wind_damage);
            float hang = .22f - .16f * dot(push, polar(a, 1)) + r.range(-.05f, .05f), twist = r.range(-.09f, .09f);
            if (lost) continue;
            groups[blades].add(p.xf * Mat4::translation(polar(a, R, top)) * Mat4::rotation_z(a) *
                               Mat4::rotation_y(hang) * Mat4::rotation_z(twist));
        }
        // A light chain links the leaf tips and limits their travel.
        auto& chain = wires("Leaf tie chain", alter, bright);
        Points loop;
        for (int i = 0; i <= 64; i++) loop.push_back(p.xf.transform_point(polar(i * kTwoPi / 64, R - .075f, top - .37f - .012f * (i % 2))));
        cable(chain, .0022f, loop);
    }

    void ceilometer() {
        float x = 1.55f - hx, y = 1.15f;
        footing(x, y, .95f, .95f, .1f);
        auto p = group("Ceilometer housing", lidar, at(x, y, grade + .1f) * Mat4::rotation_z(.1f));
        p.box({0, 0, .03f}, {.52f, .46f, .06f}, zinc, .005f);
        for (float s : sides)
            for (float t : sides) bolted(p.xf.transform_point({s * .22f, t * .19f, .062f}), Z, .7f);
        p.box({0, 0, .5f}, {.4f, .34f, .9f}, white, .02f);
        // The sloping head sheds rain off the window and clears ground clutter.
        auto head = p.to(Mat4::from_basis(Y, Z, X, {-.23f, 0, .93f}));
        head.extrude({{-.2f, 0}, {.2f, 0}, {.2f, .3f}, {.1f, .46f}, {-.2f, .38f}}, .46f, white);
        auto roof = p.to(Mat4::translation({0, -.05f, 1.352f}) * Mat4::rotation_x(.2596f));
        roof.box({0, 0, .006f}, {.36f, .24f, .012f}, black, .003f);
        roof.box({0, 0, .012f}, {.31f, .19f, .006f}, lens, .001f);
        for (float s : sides) roof.box({s * .19f, 0, .03f}, {.012f, .28f, .06f}, white, .003f);
        roof.box({0, .15f, .03f}, {.39f, .012f, .06f}, white, .003f);
        p.box({0, .172f, .47f}, {.33f, .01f, .72f}, white, .004f);
        for (float z : {.16f, .78f}) p.box({.14f, .182f, z}, {.03f, .014f, .045f}, zinc, .003f);
        p.box({-.05f, .1785f, .63f}, {.14f, .003f, .1f}, sign);
        p.to(Mat4::translation({-.05f, .181f, .604f}) * Mat4::rotation_x(kHalfPi)).extrude({{-.035f, 0}, {.035f, 0}, {0, .06f}}, .002f, black);
        for (int i = 0; i < 7; i++) p.box({.202f, 0, .2f + .03f * i}, {.008f, .2f, .008f}, black);
        drift(p, {0, -.03f, 1.37f}, {.36f, .3f}, snow);
    }

    void visibility() {
        auto p = post("Visibility sensor", visi, 2.05f, -1.45f, 2.3f, .05f);
        p.box({0, 0, 1.75f}, {.26f, .2f, .36f}, white, .012f);
        p.box({0, .104f, 1.75f}, {.22f, .012f, .32f}, white, .004f);
        p.box({0, 0, 2.3f}, {.12f, .12f, .1f}, zinc, .006f);
        // Transmitter and receiver look down into a common sample volume.
        for (float s : sides) {
            p.bend({{0, 0, 2.3f}, {s * .38f, 0, 2.36f}, {s * .62f, s * .06f, 2.52f}}, .021f, white, 14);
            Vec3 q{s * .64f, s * .06f, 2.56f}, d = normalize(Vec3{-s * .82f, .06f * s, -.32f});
            p.rod(q - d * .12f, q + d * .1f, .056f, white, 24);
            p.rod(q + d * .1f, q + d * .2f, .062f, white, 24, .07f);
            p.rod(q + d * .2f, q + d * .203f, .058f, black, 24);
        }
        auto& c = wires("Visibility cable", wiring, black);
        cable(c, .0065f, {p.xf.transform_point({.05f, 0, 1.58f}), p.xf.transform_point({.07f, .02f, 1.35f}),
                          p.xf.transform_point({.055f, 0, .8f}), p.xf.transform_point({.06f, 0, .1f}),
                          p.xf.transform_point({.16f, .02f, -.14f})});
    }

    void cabinetStand() {
        float x = -1.2f, y = .1f;
        footing(x, y, 1.35f, .62f, .08f);
        auto p = group("Cabinet frame", logger, at(x, y, grade + .08f));
        for (float s : sides) {
            p.box({s * .42f, -.1f, .98f}, {.042f, .042f, 1.96f}, zinc, .003f);
            p.box({s * .42f, -.1f, .006f}, {.15f, .15f, .012f}, zinc, .002f);
            for (float t : sides) bolted(p.xf.transform_point({s * .42f + t * .052f, -.1f + .052f, .012f}), Z, .55f);
        }
        for (float z : {.62f, 1.72f}) p.box({0, -.06f, z}, {1.02f, .042f, .042f}, zinc, .003f);
        cabinet(p.off(0, .13f, .5f), {.92f, .34f, 1.32f}, white, zinc, black, sign);
        // Smaller communications box beside the main door.
        cabinet(p.off(-.72f, .06f, .98f), {.36f, .2f, .46f}, white, zinc, black, sign);
        p.box({-.62f, -.06f, 1.2f}, {.3f, .042f, .042f}, zinc, .003f);
        p.rod({-.42f, -.1f, 1.94f}, {-.42f, -.1f, 2.55f}, .012f, zinc, 10);
        auto a = group("GOES and VHF whip", logger, p.xf);
        a.rod({-.42f, -.1f, 2.55f}, {-.42f, -.1f, 3.3f}, .008f, ivory, 8, .003f);
        for (int i = 0; i < 5; i++) {
            float u = (i - 2) * .16f;
            p.rod({u, .1f, -.28f}, {u, .1f, .47f}, i % 2 ? .021f : .027f, zinc, 14);
            p.off(u, .1f, .36f).drum(.034f, .034f, 0, .03f, bright, 14);
        }
        drift(p, {0, .14f, 1.84f}, {.95f, .42f}, snow);
    }

    void panel() {
        float x = 1.45f - hx, y = -1.35f;
        auto p = post("Solar post", solar, x, y, 1.75f, .057f);
        float tilt = .72f + .25f * env.wind_damage;
        Vec3 c{0, 0, 1.93f};
        auto m = p.to(aimed(c, sunward, tilt));
        for (float s : sides) {
            m.box({s * .33f, 0, -.058f}, {.041f, .92f, .041f}, alloy, .003f);
            m.box({0, s * .24f, -.098f}, {.86f, .041f, .041f}, zinc, .003f);
        }
        module(m, 1.62f, 1.02f, 10, 6, cell, black, alloy, bus);
        p.rod({0, 0, 1.6f}, c + polar(sunward, -.05f, -.08f), .045f, zinc, 16);
        p.bar(polar(sunward, .05f, 1.35f), c + polar(sunward, .29f, -.38f), .04f, .008f, zinc);
        // Battery box behind the post, clear of the panel's shadow line.
        cabinet(p.facing(sunward, polar(sunward, .15f, .5f)), {.4f, .2f, .42f}, white, zinc, black, sign);
        auto& c1 = wires("Panel leads", wiring, black);
        auto g = [&](Vec3 q) { return p.xf.transform_point(q); };
        cable(c1, .006f, {g(c + polar(sunward, -.12f, .1f)), g(polar(sunward, -.17f, 1.7f)), g(polar(sunward, -.07f, 1.3f)),
                          g(polar(sunward, -.066f, .5f)), g(polar(sunward, .03f, .43f)), g(polar(sunward, .12f, .5f))});
        cable(c1, .009f, {g(polar(sunward, .2f, .5f)), g(polar(sunward, .19f, .3f)), g(polar(sunward, .11f, .1f)),
                          g(polar(sunward, .16f, -.14f))});
    }

    void site() {
        auto p = group("Crushed stone bed", ground);
        pad(p, hx, hy, grade, mat_id(B::GravelRoad), .035f);
        // Thin aluminum landscape edging, heaved a little out of line by frost.
        auto e = group("Pad edging", ground);
        for (int side = 0; side < 4; side++) {
            float l = side % 2 ? hy : hx, o = side % 2 ? hx : hy;
            Vec3 n = polar(side * kHalfPi + kHalfPi, o - .13f), t = cross(Z, n) / length(n);
            int bays = int(l * 2 / 1.2f);
            Vec3 last;
            for (int i = 0; i <= bays; i++) {
                Vec3 q = n + t * ((2.f * i / bays - 1) * (l - .13f));
                q += Z * (.052f + .016f * gradient_noise(phase + q)) + n * (.006f * gradient_noise(phase + q * 2.3f));
                if (i) e.bar(last, q, .005f, .13f, zinc);
                last = q;
            }
        }
        makeStones(ground, mat_id(B::GravelRoad), mat_id(B::SierraGranite));
        makeTufts(weeds);
        Rng r(seed.child("ballast"));
        for (int i = 0; i < int(hx * hy * 1900); i++) {
            float x = r.range(-1, 1) * (hx - .15f);
            float y = r.range(-1, 1) * (hy - .15f);
            stone(r, {x, y, grade - .004f}, .012f, .036f);
        }
        verge({{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}}, 26, 15, .16f);
        for (int i = 0; i < 26; i++) {
            float x = r.range(-1, 1) * (hx - .3f);
            float y = r.range(-1, 1) * (hy - .3f);
            tuft(r, {x, y, grade}, .5f);
        }
        // Mown turf runs up to the bed; the strimmer leaves the odd longer clump.
        for (int i = 0; i < 2600; i++) {
            float x = r.range(-1, 1) * (hx + 2.5f);
            float y = r.range(-1, 1) * (hy + 2.5f);
            float gap = std::max(std::abs(x) - hx, std::abs(y) - hy);
            if (gap < .05f || gradient_noise(phase + Vec3{x, y, 0} * .7f) < -.2f) continue;
            tuft(r, {x, y, -.01f}, .42f);
        }
        // Low handholes where buried conduits meet.
        for (Vec2 q : {Vec2{-.2f, -.75f}, Vec2{2.2f, .1f}}) {
            p.box({q.x, q.y, grade + .012f}, {.42f, .32f, .05f}, concrete, .008f);
            p.box({q.x, q.y, grade + .038f}, {.35f, .25f, .008f}, zinc, .002f);
        }
        flatten({}, {hx + 2.6f, hy + 2.6f}, 5);
        auto& h = asset.terrain_hint;
        h.patch_radius = 26;
        h.slope_deg = .4f;
        h.relief_amplitude = .16f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 7;
        h.grass_density = .8f;
        h.preferred_camera_dist = 12;
        h.preferred_target_z = 3.2f;
    }

    void build() {
        makeBolt(base, bright);
        mast();
        radiationShield();
        rainGauge();
        ceilometer();
        visibility();
        cabinetStand();
        panel();
        site();
        ship();
        asset.bounds = {{-hx - .1f, -hy - .1f, -.5f}, {hx + .1f, hy + .1f, H + 1.2f}}; // Turf dressing excluded
        asset.estimated_mass_kg = 2350 * (1.05 * 1.05 * .7 + .95 * .95 * .7 + 1.35 * .62 * .68 + 5 * .25 * .66) +
                                  14 * H + 420 + 1700 * 4 * hx * hy * .1;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "automated_weather_station_asos";
    out.category = "structure.monitoring";
    WeatherStation s{{out, seed, env, params}};
    s.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "automated_weather_station_asos", "structure.monitoring",
    "Airport surface observing station with tilt-down wind mast, aspirated shield, shielded rain gauge and ceilometer",
    generate_asset)
