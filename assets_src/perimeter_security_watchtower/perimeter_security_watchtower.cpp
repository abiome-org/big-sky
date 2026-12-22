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
    // Wide-flange section, web along the up vector.
    void girder(Vec3 a, Vec3 b, float w, float h, MaterialId id, Vec3 up = Z) const {
        auto s = to(along(a, b, up));
        float l = length(b - a);
        s.box({}, {l, .012f, h - .03f}, id);
        for (float e : sides) s.box({0, 0, e * (h * .5f - .009f)}, {l, w, .018f}, id);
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
    // One metre of welded bar grating, bearing bars along Y, scaled to fit.
    size_t grating = 0;
    void makeGrating(MaterialId id, PartId part) {
        Prototype p;
        p.name = "Welded bar grating";
        Pen g{p.meshes.emplace_back(), part};
        for (int i = 0; i < 25; i++) g.box({-.48f + .04f * i, 0, -.016f}, {.005f, 1, .032f}, id);
        for (int i = 0; i < 10; i++) g.box({0, -.45f + .1f * i, -.003f}, {1, .006f, .006f}, id);
        for (float s : sides) g.box({0, s * .497f, -.016f}, {1, .006f, .034f}, id);
        grating = repeat(std::move(p));
    }
    void grate(const Mat4& xf, float w, float d) { groups[grating].add(xf * Mat4::scale({w, d, 1})); }
    // Tube guardrail with a mid rail and kick plate, posts at most 1.5 m apart.
    void railing(Pen p, const Points& path, MaterialId id, float h = 1.07f) {
        for (size_t i = 0; i < path.size(); i++) {
            p.rod(path[i], path[i] + Z * h, .021f, id, 8);
            if (i + 1 == path.size()) break;
            Vec3 a = path[i], b = path[i + 1];
            int bays = std::max(1, int(std::ceil(length(b - a) / 1.5f)));
            for (int k = 1; k < bays; k++) {
                Vec3 q = lerp(a, b, float(k) / bays);
                p.rod(q, q + Z * h, .021f, id, 8);
            }
            p.rod(a + Z * h, b + Z * h, .023f, id, 8);
            p.rod(a + Z * (h * .54f), b + Z * (h * .54f), .017f, id, 8);
            p.bar(a + Z * .06f, b + Z * .06f, .006f, .1f, id);
        }
    }
    // Open-riser stair from the foot to the head of a straight flight.
    void flight(Pen p, Vec3 foot, Vec3 head, float width, MaterialId steel, MaterialId rail, MaterialId nosing) {
        Vec3 run = head - foot;
        int n = std::max(2, int(std::round(run.z / .19f)));
        Vec3 flat = normalize(Vec3{run.x, run.y, 0}), side = cross(Z, flat);
        for (float s : sides) {
            Vec3 o = side * (s * width * .5f);
            p.bar(foot + o - Z * .06f, head + o - Z * .06f, .012f, .24f, steel);
            Vec3 a = foot + o + flat * .1f, b = head + o;
            int posts = std::max(2, int(length(run) / 1.4f) + 1);
            for (int i = 0; i <= posts; i++) {
                Vec3 q = lerp(a, b, float(i) / posts);
                p.rod(q, q + Z * .98f, .019f, rail, 8);
            }
            p.rod(a + Z * .98f, b + Z * .98f, .022f, rail, 8);
            p.rod(a + Z * .52f, b + Z * .52f, .016f, rail, 8);
        }
        for (int i = 1; i < n; i++) {
            Vec3 c = foot + run * (float(i) / n), o = side * (width * .5f - .01f);
            grate(Mat4::from_basis(side, -flat, Z, c), width - .02f, .27f);
            p.bar(c - o - flat * .13f, c + o - flat * .13f, .03f, .012f, nosing);
        }
    }
    // One metre of welded wire mesh in the XZ plane, scaled to each cage bay.
    size_t mesh = 0;
    void makeMesh(MaterialId id, PartId part) {
        Prototype p;
        p.name = "Welded wire mesh";
        auto& c = p.curves.emplace_back();
        c.type = CurveSet::CurveType::FlatLinear;
        c.material = id;
        c.part = part;
        for (int i = 0; i <= 16; i++) {
            float t = i / 16.f - .5f;
            c.add_strand({{t, 0, -.5f}, {t, 0, .5f}}, {.0018f, .0018f});
            c.add_strand({{-.5f, .003f, t}, {.5f, .003f, t}}, {.0018f, .0018f});
        }
        mesh = repeat(std::move(p));
    }
    // Fill the framed bay from lower corner a to upper corner b.
    void screen(Pen p, Vec3 a, Vec3 b, MaterialId id) {
        Vec3 flat = normalize(Vec3{b.x - a.x, b.y - a.y, 0});
        float w = length(Vec2{b.x - a.x, b.y - a.y}), h = b.z - a.z;
        int nx = std::max(1, int(std::round(w))), nz = std::max(1, int(std::round(h)));
        Mat4 f = Mat4::from_basis(flat, cross(Z, flat), Z, a);
        for (int j = 0; j < nz; j++)
            for (int i = 0; i < nx; i++)
                groups[mesh].add(p.xf * f * at((i + .5f) * w / nx, 0, (j + .5f) * h / nz) * Mat4::scale({w / nx, 1, h / nz}));
        for (float z : {a.z, b.z}) p.bar({a.x, a.y, z}, {b.x, b.y, z}, .04f, .04f, id);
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

struct Watchtower : Kit {
    float H = clampf(params.get_float("height", 11), 8, 18); // To the top of the roof equipment
    float deck = H - 4.05f;                                  // Catwalk surface
    int stories = std::max(2, int(std::round(deck / 2.35f)));
    float foot = 1.95f, head = 1.5f; // Half spacing of the legs at the piers and under the deck
    static constexpr float pier = .38f;
    static constexpr float room = 1.62f, walk = 2.68f; // Octagon apothems of the booth and catwalk
    static constexpr float sill = 1.08f, lintel = 2.2f, flare = .36f;
    static constexpr float half = .41421356f; // tan(pi / 8)

    PartId base = asset.register_part("Concrete piers and apron", "building.foundation");
    PartId legs = asset.register_part("Braced steel legs", "structure.steel");
    PartId stair = asset.register_part("Zig-zag stair and landings", "building.stair");
    PartId cage = asset.register_part("Stair security cage", "infrastructure.barrier");
    PartId gallery = asset.register_part("Grated catwalk", "structure.deck");
    PartId skirt = asset.register_part("Ballistic waist skirt", "structure.armor");
    PartId booth = asset.register_part("Armored guard booth", "building.wall");
    PartId glass = asset.register_part("Tinted blast glazing", "building.window");
    PartId entry = asset.register_part("Armored booth door", "building.door");
    PartId roof = asset.register_part("Booth roof", "building.roof");
    PartId inside = asset.register_part("Observation console", "building.interior");
    PartId lamp = asset.register_part("Roof searchlight", "infrastructure.light");
    PartId cctv = asset.register_part("Dome cameras", "instrument.camera");
    PartId hvac = asset.register_part("Air-conditioning unit", "building.hvac");
    PartId radio = asset.register_part("Antennas and loudhailer", "infrastructure.antenna");
    PartId barrier = asset.register_part("Jersey barriers", "infrastructure.barrier");
    PartId bollard = asset.register_part("Concrete-filled bollards", "infrastructure.bollard");
    PartId wiring = asset.register_part("Conduit and earthing", "infrastructure.conduit");
    PartId gravel = asset.register_part("Compacted stone hardstand", "ground.gravel");
    PartId weeds = asset.register_part("Rough verge", "vegetation.grass");

    MaterialId zinc = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .52f + .1f * wear,
                             D::CorrugatedMetal, .05f, .72f);
    MaterialId bright = mat_id(B::GalvanizedSteel);
    MaterialId steel = paint("structural_grey", {.155f, .166f, .162f}, .19f, .5f);
    MaterialId tan = paint("armor_sand", {.365f, .31f, .222f}, .43f, .56f);
    MaterialId trim = paint("frame_bronze", {.062f, .054f, .044f}, .09f, .46f);
    MaterialId white = paint("equipment_white", {.62f, .625f, .605f}, .67f, .4f);
    MaterialId yellow = paint("safety_yellow", {.64f, .39f, .022f}, .6f, .5f);
    MaterialId concrete = finish("cast_apron", B::CastConcrete, {.262f, .249f, .218f}, .29f, .87f, D::LimeMortar, .12f);
    MaterialId precast = finish("precast_barrier", B::CastConcrete, {.33f, .315f, .28f}, .36f, .84f, D::LimeMortar, .14f);
    MaterialId black = finish("epdm_black", B::DarkInterior, {.022f, .021f, .02f}, .03f, .7f, D::None);
    MaterialId membrane = finish("roof_membrane", B::DarkInterior, {.33f, .325f, .3f}, .36f, .74f, D::MembraneRoof, .05f);
    MaterialId lining = finish("booth_lining", B::DefaultNeutral, {.24f, .24f, .22f}, .3f, .7f, D::LimeMortar, .01f);
    MaterialId blast = tinted("tinted_blast_glass", {.13f, .165f, .15f}, .1f);
    MaterialId clear = mat_id(B::ArchitecturalGlass);
    MaterialId smoked = tinted("smoked_dome", {.17f, .18f, .19f}, .3f);
    MaterialId screenGlow = glazed("monitor_glass", {.012f, .02f, .03f}, .03f, .12f);
    MaterialId mirror = finish("lamp_reflector", B::GalvanizedSteel, {.7f, .7f, .68f}, .7f, .1f, D::None, 0, .96f);
    MaterialId red = tinted("beacon_red_lens", {.6f, .018f, .01f}, .7f);
    MaterialId copper = finish("earth_copper", B::GalvanizedSteel, {.2f, .1f, .055f}, .3f, .6f, D::None, 0, .7f);
    MaterialId snow = snowpack();

    static Outline octagon(float apothem) {
        Outline o;
        for (int i = 0; i < 8; i++) {
            Vec3 q = polar((i + .5f) * kPi / 4, apothem / std::cos(kPi / 8));
            o.push_back({q.x, q.y});
        }
        return o;
    }
    static constexpr int landward = 4; // Octagon side facing the stair, -X

    // --- Frame -------------------------------------------------------------------
    Vec3 corner(int i, float z) const {
        constexpr float sx[] = {1, -1, -1, 1}, sy[] = {1, 1, -1, -1};
        float h = lerpf(foot, head, (z - pier) / (deck - .4f - pier));
        return {sx[i & 3] * h, sy[i & 3] * h, z};
    }
    float level(int k) const { return lerpf(pier, deck - .4f, float(k) / stories); }

    void gusset(Pen p, Vec3 c, Vec3 u, Vec3 n, float w, float h) {
        Vec3 v = cross(n, u);
        p.to(Mat4::from_basis(u, v, n, c)).box({}, {w, h, .014f}, steel);
        for (float x : {-.34f, 0.f, .34f})
            for (float y : {-.28f, .28f}) bolted(c + u * (x * w) + v * (y * h) + n * .008f, n);
    }
    void frame() {
        auto f = group("Drilled piers", base);
        auto s = group("Braced steel tower", legs);
        for (int i = 0; i < 4; i++) {
            Vec3 a = corner(i, pier), b = corner(i, deck - .4f);
            f.off(a.x, a.y, 0).lathe({{0, -1.2f}, {.48f, -1.2f}, {.48f, pier - .055f}, {.48f, pier - .055f}, {.455f, pier - .03f},
                                      {.455f, pier - .03f}, {0, pier - .025f}}, concrete, 40);
            s.box(a - Z * .012f, {.62f, .62f, .034f}, steel, .003f);
            s.bar(a, b, .26f, .26f, steel, X, .012f);
            for (float x : sides)
                for (float y : sides) {
                    Vec3 q = a + Vec3{x * .24f, y * .24f, .005f};
                    bolted(q, Z, 1.5f);
                    s.rod(q, q + Z * .085f, .014f, bright, 10);
                }
            for (int k = 0; k < 4; k++) {
                Vec3 n = polar(k * kHalfPi, 1);
                s.to(Mat4::from_basis(n, Z, cross(n, Z), a + cross(Z, n) * .006f + Z * .005f))
                    .extrude({{.12f, 0}, {.29f, 0}, {.12f, .3f}}, .014f, steel);
            }
        }
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < stories; k++) {
                float z0 = level(k) + (k ? 0 : .2f), z1 = level(k + 1);
                Vec3 a = corner(i, z0), b = corner(i + 1, z0), c = corner(i + 1, z1), d = corner(i, z1);
                Vec3 u = normalize(b - a), n = normalize(cross(u, d - a));
                if (dot(n, a + b) < 0) n = n * -1.f;
                s.girder(d + u * .1f, c - u * .1f, .15f, .2f, steel);
                Vec3 o = n * .14f, mid = (a + b + c + d) * .25f + o;
                s.angle(a + o, c + o, .09f, .01f, steel, n + Z * .4f);
                s.angle(b + o - n * .02f, d + o - n * .02f, .09f, .01f, steel, n * -1.f + Z * .4f);
                gusset(s, mid + n * .002f, u, n, .3f, .3f);
                gusset(s, a + o * 1.02f + u * .13f + Z * .13f, u, n, .3f, .26f);
                gusset(s, b + o * 1.02f - u * .13f + Z * .13f, u, n, .3f, .26f);
                gusset(s, c + o * 1.02f - u * .13f - Z * .06f, u, n, .3f, .3f);
                gusset(s, d + o * 1.02f + u * .13f - Z * .06f, u, n, .3f, .3f);
            }
        // Deck framing: twin transfer beams, joists and raked knee braces.
        float z = deck - .2f;
        for (float t : sides) {
            s.girder({t * head, -walk, z - .06f}, {t * head, walk, z - .06f}, .2f, .3f, steel);
            s.girder({-walk, t * head, z - .06f}, {walk, t * head, z - .06f}, .2f, .3f, steel);
            for (float e : sides) {
                s.bar(corner(0, deck - 1.45f) * Vec3{t, e, 1}, {t * (walk - .12f), e * head, z - .2f}, .1f, .1f, steel);
                s.bar(corner(0, deck - 1.45f) * Vec3{t, e, 1}, {t * head, e * (walk - .12f), z - .2f}, .1f, .1f, steel);
            }
        }
        for (float t : {-.75f, 0.f, .75f}) s.girder({-walk + .1f, t, z}, {walk - .1f, t, z}, .1f, .16f, steel);
        auto rim = octagon(walk);
        for (int i = 0; i < 8; i++) {
            Vec2 a = rim[i], b = rim[(i + 1) % 8];
            s.bar({a.x, a.y, deck - .11f}, {b.x, b.y, deck - .11f}, .07f, .22f, steel);
        }
        // Apron slab with a turned-down edge and sawn control joints.
        f.box({-.72f, 0, -.1f}, {8.1f, 6.2f, .28f}, concrete, .025f);
        for (float x : {-3.4f, -.72f, 1.95f}) f.box({x, 0, .0405f}, {.007f, 6.16f, .001f}, black);
        f.box({-.72f, 0, .0405f}, {8.06f, .007f, .001f}, black);
    }

    // --- Stair -------------------------------------------------------------------------
    void stairs() {
        auto s = group("Zig-zag stair", stair);
        auto c = group("Cage framing", cage);
        constexpr float in = -walk - .1f, out = in - 1.9f, turn = 1.35f, end = 2.35f, wide = .84f;
        float lane[] = {out + .5f, in - .5f}, ground = .04f;
        Vec2 posts[] = {{in, end}, {out, end}, {out, -end}, {in, -end}, {out, 0}, {in, turn}, {in, -turn}};
        for (Vec2 q : posts) {
            float top = q.x == in && std::abs(q.y) != end ? deck - .1f : deck + 2.25f;
            c.box({q.x, q.y, .5f * (top + ground)}, {.09f, .09f, top - ground}, zinc, .006f);
            c.box({q.x, q.y, ground + .008f}, {.24f, .24f, .016f}, zinc, .002f);
            for (float x : sides) bolted({q.x + x * .085f, q.y + .08f, ground + .016f}, Z, .9f);
        }
        for (int k = 0; k < stories; k++) {
            float z0 = k ? deck * k / stories : ground, z1 = deck * (k + 1) / stories;
            // Flights alternate direction and lane; the last one lands at the catwalk.
            float dir = (stories - k) % 2 ? -1.f : 1.f, x = lane[k % 2];
            flight(s, {x, -dir * turn, z0}, {x, dir * turn, z1}, wide, steel, yellow, yellow);
            float y = dir * (turn + end) * .5f;
            bool last = k + 1 == stories;
            for (float t : {turn, (turn + end) * .5f, end - .04f}) s.bar({out, dir * t, z1 - .1f}, {in, dir * t, z1 - .1f}, .06f, .14f, steel);
            for (float t : {out, in}) s.bar({t, dir * turn, z1 - .1f}, {t, dir * end, z1 - .1f}, .06f, .16f, steel);
            grate(at(.5f * (in + out), y, z1), in - out, end - turn);
            railing(s, {{out + .05f, dir * end, z1}, {in - .05f, dir * end, z1}}, yellow);
            if (!last) {
                railing(s, {{in - .03f, dir * end, z1}, {in - .03f, dir * turn, z1}}, yellow);
                continue;
            }
            // Bridge from the top landing across to the gap in the skirt.
            float a = 1.0f, stop = dir * turn;
            for (float t : {-a, a}) s.bar({in, t, z1 - .1f}, {-walk, t, z1 - .1f}, .06f, .16f, steel);
            grate(at(.5f * (in - walk) + .02f, 0, z1), .16f, 2 * a);
            // A side gallery links the landing to the gate, over the inner lane.
            if (x < lane[1]) {
                grate(at(lane[1], .5f * (stop - dir * .55f), z1), .92f, std::abs(stop) + .55f);
                s.bar({in - .96f, -dir * .55f, z1 - .1f}, {in - .96f, stop, z1 - .1f}, .06f, .16f, steel);
                s.bar({in, -dir * .55f, z1 - .1f}, {in, stop, z1 - .1f}, .06f, .16f, steel);
                railing(s, {{in - .02f, -dir * .55f, z1}, {in - .94f, -dir * .55f, z1}}, yellow);
            }
        }
        // Mesh panels between posts, floor by floor, with a locked gate at grade.
        int rows = stories + 1;
        for (int k = 0; k < rows; k++) {
            float a = k ? deck * k / stories + .03f : ground + .05f, b = k + 1 < rows ? deck * (k + 1) / stories - .03f : deck + 2.2f;
            screen(c, {out, -end, a}, {out, 0, b}, zinc);
            screen(c, {out, 0, a}, {out, end, b}, zinc);
            screen(c, {out, -end, a}, {in, -end, b}, zinc);
            if (k) screen(c, {out, end, a}, {in, end, b}, zinc);
            if (k + 1 < rows)
                for (float t : sides) screen(c, {in, t * turn, a}, {in, t * end, b}, zinc);
        }
        screen(c, {in - .75f, end, ground + .05f}, {in, end, deck / stories - .03f}, zinc);
        c.rod({in - .78f, end, ground}, {in - .78f, end, deck / stories}, .03f, zinc, 12);
        screen(c, {out + .08f, end + .02f, ground + .06f}, {in - .84f, end + .02f, 2.08f}, yellow);
        screen(c, {out, end, 2.14f}, {in - .78f, end, deck / stories - .03f}, zinc);
        for (float x : {out + .08f, in - .84f}) c.bar({x, end + .02f, ground + .06f}, {x, end + .02f, 2.08f}, .045f, .045f, yellow);
        c.box({in - .95f, end + .05f, 1.05f}, {.13f, .06f, .2f}, black, .006f);
        c.box({in - .4f, end + .06f, 1.5f}, {.42f, .006f, .3f}, white, .001f);
        c.box({in - .4f, end + .064f, 1.59f}, {.38f, .003f, .08f}, red, .001f);
        for (int i = 0; i < 3; i++) c.box({in - .4f, end + .064f, 1.5f - .045f * i}, {.3f - .05f * i, .002f, .016f}, black);
    }

    // --- Catwalk ---------------------------------------------------------------------------
    void catwalk() {
        float corner2 = walk * half;
        for (int i = 0; i < 11; i++) {
            float w = 2 * walk / 11, y = -walk + (i + .5f) * w, far = std::abs(y) + w * .5f;
            float reach = far > corner2 ? walk - std::max(0.f, far - corner2) : walk;
            grate(at(0, y, deck), 2 * reach - .02f, w - .008f);
        }
        auto s = group("Ballistic skirt", skirt);
        for (int i = 0; i < 8; i++) {
            auto f = s.facing(i * kPi / 4, {0, 0, deck});
            float w = 2 * walk * half;
            auto panel = [&](float x0, float x1) {
                float c = .5f * (x0 + x1), l = x1 - x0;
                f.box({c, walk + .03f, .5f}, {l - .012f, .022f, 1.24f}, tan, .003f, .2f * gradient_noise(phase + Vec3(i * 3.f)));
                f.box({c, walk - .005f, 1.13f}, {l, .09f, .05f}, trim, .005f);
                f.box({c, walk - .01f, .06f}, {l, .05f, .1f}, steel, .004f);
                // Firing port behind a sliding shutter.
                f.box({c, walk + .046f, .78f}, {.34f, .014f, .16f}, trim, .003f);
                f.box({c + .02f, walk + .056f, .78f}, {.24f, .01f, .09f}, black, .002f);
                for (float t : sides) {
                    f.box({c + t * (l * .5f - .05f), walk - .02f, .55f}, {.06f, .07f, 1.12f}, steel, .004f);
                    for (float z : {.0f, .35f, 1.02f}) bolted(f.xf.transform_point({c + t * (l * .5f - .05f), walk + .042f, z}), f.xf.transform_vector(Y), .62f);
                }
            };
            if (i != landward) panel(-w * .5f, w * .5f);
            else {
                panel(-w * .5f, -.48f);
                panel(.48f, w * .5f);
            }
            // Handrail above the armor, on stand-offs.
            if (i != landward) f.rod({-w * .5f, walk - .02f, 1.32f}, {w * .5f, walk - .02f, 1.32f}, .021f, yellow, 10);
            for (float t : sides) f.rod({t * w * .32f, walk - .02f, 1.14f}, {t * w * .32f, walk - .02f, 1.32f}, .014f, yellow, 8);
        }
    }

    // --- Guard booth -------------------------------------------------------------------------
    void guardBooth() {
        float w = 2 * room * half, top = 2 * (room + flare) * half;
        auto b = group("Armored booth shell", booth, at(0, 0, deck));
        auto g = group("Slanted blast glazing", glass, b.xf);
        auto n = group("Booth interior", inside, b.xf);
        b.extrude(octagon(room - .01f), .07f, trim);
        n.off(0, 0, .07f).extrude(octagon(room - .06f), .01f, black);
        for (int i = 0; i < 8; i++) {
            auto f = b.facing(i * kPi / 4, {0, 0, 0});
            bool gate = i == landward;
            if (!gate) {
                f.box({0, room - .035f, sill * .5f + .03f}, {w + .02f, .07f, sill - .06f}, tan, .004f);
                // Bolt-on applique plate with exposed fixings.
                f.box({0, room + .014f, sill * .5f}, {w - .16f, .022f, sill - .26f}, tan, .004f, -.15f);
                for (float x : sides)
                    for (float z : {.22f, .54f, .86f}) bolted(f.xf.transform_point({x * (w * .5f - .14f), room + .026f, z}), f.xf.transform_vector(Y), .6f);
                n.facing(i * kPi / 4, {0, 0, 0}).box({0, room - .08f, sill * .5f}, {w - .08f, .015f, sill}, lining);
            }
            auto at2 = [&](float s, float z, float d = 0) {
                float t = (z - sill) / (lintel - sill);
                return Vec3{s * lerpf(w, top, t) * .5f, room + flare * t + d, z};
            };
            f.bar(at2(1, sill, -.02f), at2(-1, sill, -.02f), .13f, .07f, trim, Z, .006f);
            f.bar(at2(1, lintel, -.02f), at2(-1, lintel, -.02f), .13f, .09f, trim, Z, .006f);
            f.bar(at2(1, sill, -.03f), at2(1, lintel, -.03f), .1f, .11f, trim, Y, .008f);
            if (!gate) {
                g.facing(i * kPi / 4, {0, 0, 0}).quad(at2(1, sill), at2(-1, sill), at2(-1, lintel), at2(1, lintel), blast);
                f.bar(at2(.94f, sill + .05f, .012f), at2(.94f, lintel - .06f, .012f), .035f, .02f, black, Y);
                f.bar(at2(-.94f, sill + .05f, .012f), at2(-.94f, lintel - .06f, .012f), .035f, .02f, black, Y);
                // Wiper on every other light.
                if (i % 2 == 0) {
                    f.rod(at2(0, sill + .01f, .02f), at2(0, sill + .01f, .06f), .025f, black, 12);
                    f.bar(at2(0, sill + .01f, .055f), at2(.42f, sill + .6f, .04f), .014f, .008f, black, Y);
                    f.bar(at2(.3f, sill + .28f, .025f), at2(.5f, sill + .84f, .025f), .02f, .014f, black, Y);
                }
            } else {
                // Flat door wall closes the slanted bay.
                f.box({0, room - .035f, 1.12f}, {w + .02f, .07f, 2.12f}, tan, .004f);
                f.box({0, room + flare * .5f, lintel - .02f}, {top, flare + .08f, .05f}, trim, .004f);
                for (float s : sides) f.bar(at2(s, sill, -.05f), {s * w * .5f, room, lintel}, .03f, .06f, tan);
                auto d = group("Armored door", entry, f.xf);
                d.box({0, room + .008f, 1.05f}, {.96f, .03f, 1.98f}, trim, .004f);
                d.box({0, room + .032f, 1.05f}, {.86f, .04f, 1.88f}, tan, .008f, .12f);
                d.box({0, room + .055f, 1.52f}, {.36f, .014f, .36f}, trim, .004f);
                d.box({0, room + .063f, 1.52f}, {.27f, .006f, .27f}, screenGlow);
                for (float z : {.35f, 1.05f, 1.75f}) d.rod({-.44f, room + .06f, z - .08f}, {-.44f, room + .06f, z + .08f}, .02f, bright, 14);
                d.bend({{.33f, room + .05f, 1.24f}, {.33f, room + .11f, 1.24f}, {.33f, room + .11f, .94f}, {.33f, room + .05f, .94f}}, .012f, bright, 12);
                d.box({.34f, room + .056f, .82f}, {.07f, .014f, .12f}, bright, .003f);
            }
        }
        // Watch console, monitors and a stool, dim through the tinted glass.
        for (int i : {1, 2, 3}) {
            auto f = n.facing(i * kPi / 4, {0, 0, 0});
            f.box({0, room - .36f, .94f}, {1.12f, .46f, .05f}, lining, .006f);
            f.box({0, room - .3f, .5f}, {.9f, .3f, .84f}, trim, .01f);
            f.box({.2f, room - .24f, 1.17f}, {.46f, .035f, .29f}, black, .006f);
            f.box({.2f, room - .262f, 1.17f}, {.42f, .004f, .25f}, screenGlow);
            f.box({.2f, room - .24f, .99f}, {.05f, .05f, .1f}, black);
        }
        n.lathe({{0, .08f}, {.26f, .08f}, {.24f, .11f}, {.035f, .13f}, {.035f, .5f}, {.035f, .5f}, {.2f, .52f}, {.22f, .57f}, {0, .59f}}, black, 24);
        n.box({0, -.2f, .85f}, {.42f, .05f, .44f}, black, .02f);
        n.off(0, 0, lintel - .02f).extrude(octagon(room + flare - .05f), .02f, lining);

        // Low hipped roof with a deep fascia shading the glass.
        auto r = group("Hipped roof", roof, at(0, 0, deck + lintel));
        float eave = room + flare + .26f, hip = .62f, rise = .2f, deep = .24f;
        r.extrude(octagon(eave), deep, tan);
        r.off(0, 0, -.015f).extrude(octagon(eave - .05f), .02f, trim);
        r.off(0, 0, deep).extrude(octagon(eave + .025f), .03f, trim);
        auto o0 = octagon(eave), o1 = octagon(hip);
        for (int i = 0; i < 8; i++) {
            Vec2 a = o0[i], b = o0[(i + 1) % 8], c = o1[(i + 1) % 8], d = o1[i];
            float z0 = deep + .031f, z1 = z0 + rise;
            r.quad({a.x, a.y, z0}, {b.x, b.y, z0}, {c.x, c.y, z1}, {d.x, d.y, z1}, membrane, .25f * (i % 2) - .12f);
            r.rod({a.x, a.y, z0}, {d.x, d.y, z1}, .018f, trim, 8);
        }
        r.off(0, 0, deep + .02f).extrude(octagon(hip), rise + .02f, membrane);
        drift(r, {0, 0, deep + rise + .04f}, {hip * 2, hip * 2}, snow);
        // Floodlights under the eave sweep the approach.
        auto l = group("Eave floodlights", lamp, r.xf);
        for (int i : {0, 2, 6}) {
            auto f = l.facing(i * kPi / 4, {}).to(Mat4::translation({0, eave + .1f, .06f}) * Mat4::rotation_x(-.6f));
            f.box({0, -.09f, 0}, {.05f, .12f, .05f}, black, .004f);
            f.box({}, {.32f, .1f, .22f}, black, .012f);
            f.box({0, .052f, 0}, {.28f, .004f, .18f}, mirror);
            f.box({0, .058f, 0}, {.28f, .002f, .18f}, clear);
        }
    }

    // --- Roof equipment ---------------------------------------------------------------------
    void equipment() {
        float z = deck + lintel + .24f + .031f + .2f;
        // Remote searchlight on a pan pedestal, trained along the perimeter.
        auto s = group("Remote searchlight", lamp, at(.12f, .28f, z));
        s.drum(.2f, .2f, -.02f, .03f, zinc, 28);
        s.drum(.075f, .065f, .03f, .3f, white, 24);
        s.lathe({{0, .3f}, {.12f, .3f}, {.12f, .3f}, {.125f, .31f}, {.125f, .38f}, {.115f, .4f}, {0, .4f}}, white, 32);
        auto y = s.to(at(0, 0, .4f) * Mat4::rotation_z(1.15f));
        y.box({0, 0, .02f}, {.1f, .74f, .04f}, white, .006f);
        for (float t : sides) {
            y.box({0, t * .355f, .24f}, {.1f, .03f, .46f}, white, .006f);
            y.rod({0, t * .33f, .4f}, {0, t * .4f, .4f}, .045f, black, 20);
        }
        auto d = y.to(Mat4::translation({0, 0, .4f}) * Mat4::rotation_y(kHalfPi + .16f));
        d.lathe({{0, -.3f}, {.12f, -.3f}, {.2f, -.24f}, {.2f, -.24f}, {.29f, -.1f}, {.3f, .0f}, {.3f, .22f}, {.3f, .22f}, {.32f, .225f},
                 {.32f, .26f}, {.32f, .26f}, {.29f, .262f}, {.29f, .262f}, {.28f, .1f}, {.2f, -.1f}, {0, -.18f}}, white, 56);
        d.lathe({{.284f, .2f}, {.278f, .1f}, {.2f, -.09f}, {.0f, -.17f}}, mirror, 56);
        d.off(0, 0, .245f).drum(.29f, .29f, 0, .004f, clear, 56);
        d.drum(.035f, .02f, -.17f, .05f, white, 16);
        for (int i = 0; i < 5; i++) d.rod({-.3f, (i - 2) * .11f, .266f}, {.3f, (i - 2) * .11f, .266f}, .004f, zinc, 6);
        for (int i = 0; i < 6; i++) d.ring(.215f, .02f, -.25f + .022f * i, -.244f + .022f * i, zinc, 40);

        // Packaged air conditioner on dunnage, condenser fan up.
        auto a = group("Packaged air conditioner", hvac, at(.35f, -1.12f, z - .13f) * Mat4::rotation_z(.02f));
        for (float t : sides) a.box({t * .36f, 0, .02f}, {.08f, .84f, .16f}, zinc, .006f);
        a.box({0, 0, .42f}, {1.02f, .78f, .64f}, white, .015f);
        a.box({0, 0, .745f}, {1.05f, .81f, .02f}, white, .004f);
        for (int side = 0; side < 4; side++) {
            float e = side % 2 ? .51f : .39f, l = side % 2 ? .66f : .9f;
            auto f = a.facing(kHalfPi * (side + 1), {});
            f.box({0, e + .003f, .44f}, {l, .006f, .46f}, black);
            for (int i = 0; i < 17; i++) f.box({0, e + .01f, .23f + .0265f * i}, {l, .014f, .006f}, zinc);
        }
        a.off(.0f, 0, .752f).drum(.31f, .31f, 0, .012f, black, 44);
        for (int i = 0; i < 5; i++) a.to(at(0, 0, .768f) * Mat4::rotation_z(i * kTwoPi / 5)).box({.15f, 0, 0}, {.25f, .1f, .004f}, zinc);
        for (int i = 0; i < 6; i++) a.ring(.31f - .05f * i, .005f, .79f, .796f, zinc, 44);
        for (int i = 0; i < 4; i++) a.bar(polar(i * kPi / 4, .31f, .79f), polar(i * kPi / 4 + kPi, .31f, .79f), .006f, .006f, zinc);

        // Dome cameras on gooseneck arms cover both flanks.
        for (int i : {1, 3}) {
            float eave = room + flare + .26f;
            auto c = group("Dome camera", cctv, at(0, 0, deck + lintel + .12f) * Mat4::rotation_z(i * kPi / 4));
            c.box({eave + .012f, 0, .02f}, {.02f, .16f, .2f}, white, .004f);
            c.bend({{eave, 0, .04f}, {eave + .34f, 0, .1f}, {eave + .46f, 0, .04f}, {eave + .46f, 0, -.04f}}, .024f, white, 14);
            auto q = c.off(eave + .46f, 0, -.1f);
            q.lathe({{0, -.09f}, {.115f, -.09f}, {.115f, -.09f}, {.125f, -.08f}, {.12f, .0f}, {.09f, .045f}, {.03f, .065f}, {0, .066f}}, white, 40);
            Outline shell;
            for (int k = 0; k <= 12; k++) shell.push_back({.102f * std::sin(kHalfPi * k / 12), -.095f - .102f * std::cos(kHalfPi * k / 12)});
            q.lathe(shell, smoked, 40);
            q.box({.01f, 0, -.12f}, {.1f, .08f, .07f}, black, .015f);
        }
        // Whips, loudhailer and a red obstruction beacon.
        auto w = group("Roof antennas", radio, at(0, 0, z - .1f));
        for (Vec2 q : {Vec2{-1.05f, .55f}, Vec2{-1.05f, -.55f}}) {
            w.box({q.x, q.y, .03f}, {.12f, .12f, .1f}, zinc, .005f);
            w.rod({q.x, q.y, .05f}, {q.x, q.y, .42f}, .014f, zinc, 12);
            w.rod({q.x, q.y, .42f}, {q.x, q.y, 1.62f}, .0075f, white, 10, .003f);
        }
        auto h = w.to(Mat4::translation({-.62f, 1.05f, .3f}) * Mat4::rotation_z(2.1f) * Mat4::rotation_y(kHalfPi + .1f));
        w.rod({-.62f, 1.05f, -.02f}, {-.62f, 1.05f, .3f}, .017f, zinc, 12);
        h.lathe({{0, -.16f}, {.06f, -.16f}, {.06f, -.16f}, {.06f, -.04f}, {.06f, -.04f}, {.05f, .02f}, {.08f, .12f}, {.17f, .25f}, {.17f, .25f}, {.16f, .25f}, {.07f, .12f}, {0, .04f}}, white, 36);
        auto b = group("Obstruction beacon", lamp, at(-.4f, -.3f, z));
        b.rod({0, 0, -.02f}, {0, 0, .3f}, .017f, zinc, 12);
        b.off(0, 0, .3f).lathe({{0, 0}, {.05f, 0}, {.05f, 0}, {.05f, .05f}, {.05f, .05f}, {0, .056f}}, yellow, 24);
        b.off(0, 0, .35f).lathe({{.043f, 0}, {.048f, .04f}, {.042f, .1f}, {.02f, .13f}, {0, .135f}}, red, 24);

        // Power and signal risers follow one leg down to a ground cabinet.
        auto k = group("Riser conduits", wiring);
        for (int i = 0; i < 4; i++) {
            Vec3 o{.21f, -.09f + .055f * i, 0};
            Vec3 lo = corner(0, .12f) + o, hi = corner(0, deck - .35f) + o;
            k.rod(lo - Z * .4f, hi, i % 2 ? .017f : .023f, zinc, 12);
        }
        for (float t = .9f; t < deck - .6f; t += 1.1f) k.box(corner(0, t) + Vec3{.185f, -.005f, 0}, {.04f, .26f, .04f}, zinc, .003f);
        cabinet(k.facing(kHalfPi, {1.0f, 2.35f, .3f}), {.72f, .3f, 1.05f}, white, zinc, black, yellow);
        for (float x : sides) k.box({1.0f + x * .27f, 2.35f, .16f}, {.05f, .24f, .28f}, zinc, .003f);
        auto& e = wires("Earth conductor", wiring, copper);
        Points strap;
        for (float t = deck - .6f; t > .5f; t -= .9f) strap.push_back(corner(3, t) + Vec3{.15f, -.06f, 0});
        strap.push_back(corner(3, .4f) + Vec3{.2f, -.1f, 0});
        strap.push_back(corner(3, .2f) + Vec3{.55f, -.45f, -.05f});
        strap.push_back(corner(3, .2f) + Vec3{.7f, -.6f, -.5f});
        cable(e, .009f, strap);
    }

    // --- Ground --------------------------------------------------------------------------------
    // New Jersey profile: 75 mm toe, 55 degree lower slope, steep upper face.
    void jersey(Pen p, float l, bool hazard) {
        Outline o{{-.305f, 0}, {.305f, 0}, {.305f, .075f}, {.18f, .33f}, {.085f, .79f}, {.07f, .81f}, {-.07f, .81f}, {-.085f, .79f}, {-.18f, .33f}, {-.305f, .075f}};
        // Section plane YZ, extruded along X.
        auto s = p.to(Mat4::from_basis(Y, Z, X, {-l * .5f, 0, 0}));
        s.extrude(o, l, precast);
        for (float t : sides) {
            for (float x : {-.28f, .28f}) p.box({x * l, t * .3f, .035f}, {.36f, .02f, .07f}, black, .002f); // Fork pockets
            for (float z : {.2f, .58f}) p.bend({{t * l * .5f, -.05f, z}, {t * (l * .5f + .06f), -.03f, z}, {t * (l * .5f + .06f), .03f, z}, {t * l * .5f, .05f, z}}, .0095f, mat_id(B::RustedSteel), 10);
            p.rod({t * l * .22f, 0, .79f}, {t * l * .22f, 0, .815f}, .045f, black, 16);
        }
        if (!hazard) return;
        float slope = std::atan2(.095f, .46f);
        for (float t : sides)
            for (int i = 0; i < 3; i++)
                p.to(Mat4::translation({(i - 1) * l * .3f, t * .136f, .56f}) * Mat4::rotation_x(t * slope)).box({}, {.26f, .006f, .13f}, i % 2 ? white : yellow, .001f);
    }
    void site() {
        auto p = group("Precast Jersey barriers", barrier);
        struct Spot {
            float x, y, yaw;
        };
        const Spot row[] = {{-1.6f, 4.35f, .02f}, {3.15f, 4.3f, -.03f}, {4.55f, 2.35f, 1.55f}, {4.5f, -.85f, 1.59f}, {4.55f, -4.0f, 1.56f}};
        for (int i = 0; i < 5; i++) {
            Rng r(seed.child("barrier", i));
            float nudge = r.range(-.05f, .05f), turn = r.range(-.025f, .025f);
            jersey(p.to(at(row[i].x + nudge, row[i].y, -.035f) * Mat4::rotation_z(row[i].yaw + turn)), 3.0f, i < 3);
        }
        auto b = group("Bollards", bollard);
        for (Vec2 q : {Vec2{.35f, 4.35f}, Vec2{1.2f, 4.38f}, Vec2{-3.65f, 4.4f}, Vec2{-4.6f, 4.35f}, Vec2{-5.3f, 3.2f}}) {
            auto s = b.off(q.x, q.y, 0);
            s.lathe({{0, -.5f}, {.24f, -.5f}, {.24f, .015f}, {.24f, .015f}, {.2f, .035f}, {0, .04f}}, concrete, 32);
            s.drum(.11f, .11f, 0, 1.0f, yellow, 32);
            s.lathe({{.11f, 1}, {.1f, 1.035f}, {.06f, 1.06f}, {0, 1.068f}}, precast, 32);
            for (float z : {.62f, .82f}) s.ring(.1125f, .004f, z, z + .08f, black, 32);
        }
        auto g = group("Compacted stone", gravel);
        pad(g.off(-.4f, .2f, 0), 6.1f, 5.6f, .012f, mat_id(B::GravelRoad), .4f);
        makeStones(gravel, mat_id(B::GravelRoad), mat_id(B::SierraGranite));
        makeTufts(weeds, .45f);
        Rng r(seed.child("hardstand"));
        auto paved = [&](float x, float y) { return std::abs(x + .72f) < 4.07f && std::abs(y) < 3.12f; };
        for (int i = 0; i < 26000; i++) {
            float x = r.range(-7, 6.2f), y = r.range(-6, 6.4f);
            if (paved(x, y)) {
                // Loose stone trafficked onto the slab thins out within a pace.
                float in = std::min(4.07f - std::abs(x + .72f), 3.12f - std::abs(y));
                if (!r.chance(.2f * smoothstep(.55f, 0, in))) continue;
                stone(r, {x, y, .04f}, .006f, .018f);
            } else
                stone(r, {x, y, .01f}, .007f, .03f);
        }
        for (int i = 0; i < 2600; i++) {
            float x = r.range(-8.5f, 7.8f), y = r.range(-7.5f, 7.8f);
            float out = std::max(std::abs(x + .4f) - 5.9f, std::abs(y - .2f) - 5.4f);
            // Weeds root along the barrier toes and slab edges as well as outside.
            float toe = std::min(std::abs(y - 4.33f), std::abs(x - 4.53f));
            float edge = std::max(std::abs(x + .72f) - 4.05f, std::abs(y) - 3.1f);
            bool rooted = out > 0 || (toe > .3f && toe < .4f) || (edge > 0 && edge < .1f);
            if (!rooted || paved(x, y) || gradient_noise(phase + Vec3{x, y, 0} * .9f) < -.05f) continue;
            tuft(r, {x, y, 0}, out > 0 ? 1.05f : .75f);
        }
        flatten({-.4f, .2f, 0}, {8.4f, 7.8f}, 5);
        auto& h = asset.terrain_hint;
        h.patch_radius = 30;
        h.slope_deg = .6f;
        h.relief_amplitude = .2f;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 10;
        h.grass_density = .7f;
        h.preferred_camera_dist = 12;
        h.preferred_target_z = 7.2f;
    }

    void build() {
        makeBolt(legs, bright);
        makeGrating(zinc, gallery);
        makeMesh(zinc, cage);
        frame();
        stairs();
        catwalk();
        guardBooth();
        equipment();
        site();
        ship();
        asset.bounds = {{-5.4f, -5.2f, -.3f}, {4.9f, 4.7f, H + .1f}};
        asset.estimated_mass_kg = 2380 * (8.1 * 6.2 * .24 + 4 * .72 * 1.6 + 5 * 3 * .3) + 7850 * (4 * .0126 * deck + .55) + 6200;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "perimeter_security_watchtower";
    out.category = "structure.security";
    Watchtower t{{out, seed, env, params}};
    t.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "perimeter_security_watchtower", "structure.security",
    "Perimeter observation tower with caged zig-zag stair, armored octagonal booth, slanted blast glass and Jersey barriers",
    generate_asset)
