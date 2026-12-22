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
using geom_ops::append_mesh;
using Points = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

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
    Pen turn(float a) const { return to(Mat4::rotation_z(a)); }
    // Elevation frame: +X along the wall, +Y outward at heading a, +Z up.
    Pen facing(float a, Vec3 origin) const {
        Vec3 n = polar(a, 1);
        return to(Mat4::from_basis(cross(n, Z), n, Z, origin));
    }
    void add(const Mesh& m, const Mat4& t = {}, float tint = 0) const { append_mesh(mesh, m, xf * t, tint); }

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
    void ring(float r, float gauge, float z0, float z1, MaterialId id, int n = 64) const {
        add(geom_ops::make_hollow_cylinder(r - gauge, r, z1 - z0, n, 1, id, part), at(0, 0, z0));
    }
    void drumAt(Vec3 p, float r, float h, MaterialId id) const {
        // Domed bollard, set below grade.
        off(p.x, p.y, p.z).drum(r, r, -.3f, h, id, 18);
        off(p.x, p.y, p.z + h).drum(r, r * .55f, 0, r * .45f, id, 18);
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
    void girder(Vec3 a, Vec3 b, float w, float h, MaterialId id, Vec3 up = Z) const {
        auto s = to(along(a, b, up));
        float l = length(b - a);
        s.box({}, {l, .012f, h - .03f}, id);
        for (float e : {-1.f, 1.f})
            s.box({0, 0, e * (h * .5f - .009f)}, {l, w, .018f}, id);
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
    template <class F> void sheet(int nu, int nv, MaterialId id, F point, float tint = 0) const {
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
        add(m, {}, tint);
    }
    // Flat marking of constant width, mitred along a polyline.
    void ribbon(const Outline& p, float w, float z, MaterialId id, bool closed = false) const {
        int n = int(p.size()), last = closed ? n : n - 1;
        auto edge = [&](int i, float s) {
            Vec2 a = p[closed ? (i + n - 1) % n : std::max(0, i - 1)], b = p[i % n],
                 c = p[closed ? (i + 1) % n : std::min(n - 1, i + 1)];
            Vec3 u = normalize(Vec3{b.x - a.x, b.y - a.y, 0}), v = normalize(Vec3{c.x - b.x, c.y - b.y, 0});
            if (!closed && i == 0) u = v;
            if (!closed && i == n - 1) v = u;
            Vec3 t = normalize(u + v), side{-t.y, t.x, 0};
            return Vec3{b.x, b.y, z} + side * (s * w * .5f / std::max(.35f, dot(t, u)));
        };
        for (int i = 0; i < last; i++)
            quad(edge(i, -1), edge(i + 1, -1), edge(i + 1, 1), edge(i, 1), id);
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
        if (metal < .5f) {
            m.anisotropy = 0;
            m.weathering_tint = lerp(rgb * .5f, Vec3{.12f, .1f, .075f}, .6f);
        }
        return asset.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough = .46f) {
        return finish(name, B::StandingSeamSteel, rgb, nir, rough, D::CorrugatedMetal, .025f);
    }
    MaterialId tinted(const char* name, Vec3 through, float nir, float ior) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nir);
        m.ior = ior;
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
    size_t repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        groups.push_back(std::move(g));
        return groups.size() - 1;
    }

    // Tube guardrail with a mid rail and kick plate, posts at most 1.5 m apart.
    void railing(Pen p, const Points& path, MaterialId id, float h = 1.07f, bool toe = true) {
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
            if (toe) p.bar(a + Z * .06f, b + Z * .06f, .006f, .1f, id);
        }
    }

    // One metre of welded bar grating, bearing bars along Y.
    size_t grating = 0;
    void makeGrating(MaterialId id, PartId part) {
        Prototype p;
        p.name = "Welded bar grating";
        Pen g{p.meshes.emplace_back(), part};
        for (int i = 0; i < 25; i++)
            g.box({-.48f + .04f * i, 0, -.016f}, {.005f, 1, .032f}, id);
        for (int i = 0; i < 10; i++)
            g.box({0, -.45f + .1f * i, -.003f}, {1, .006f, .006f}, id);
        for (float s : {-1.f, 1.f})
            g.box({0, s * .497f, -.016f}, {1, .006f, .034f}, id);
        grating = repeat(std::move(p));
    }
    void grate(const Mat4& xf, float w, float d) { groups[grating].add(xf * Mat4::scale({w, d, 1})); }

    // Open-riser stair from the foot to the head of a straight flight.
    void flight(Pen p, Vec3 foot, Vec3 head, float width, MaterialId steel, MaterialId rail,
                bool guard = true) {
        Vec3 run = head - foot;
        int n = std::max(2, int(std::round(run.z / .19f)));
        Vec3 flat = normalize(Vec3{run.x, run.y, 0}), side = cross(Z, flat);
        for (float s : {-1.f, 1.f}) {
            Vec3 o = side * (s * width * .5f);
            p.bar(foot + o - Z * .06f, head + o - Z * .06f, .012f, .24f, steel);
            if (!guard) continue;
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
            Vec3 c = foot + run * (float(i) / n);
            grate(Mat4::from_basis(side, -flat, Z, c), width - .02f, .27f);
            p.bar(c - side * (width * .5f - .01f) - flat * .13f,
                  c + side * (width * .5f - .01f) - flat * .13f, .03f, .012f, rail);
        }
    }

    // Broken stone and rough grass where surfacing meets turf.
    std::array<size_t, 4> stones{}, tufts{};
    void makeGround(PartId rock, PartId grass) {
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = rock;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = repeat(std::move(p));
        }
        float straw =
            saturate(.22f + .5f * std::abs(env.season - .4f) - .2f * env.moisture + .6f * env.burn_severity);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Unmown grass tuft";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto& c : p.curves)
                c.part = grass;
            for (int j = 0; j < 70; j++) {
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
    void stone(Rng& r, Vec3 p, float lo, float hi) {
        float s = lo + (hi - lo) * std::pow(r.uniform(), 3.f), yaw = r.uniform() * kTwoPi;
        float flat = r.range(.45f, .8f), tone = r.range(.55f, 1.15f);
        int kind = r.range_int(0, 3);
        InstanceState st;
        st.tint_scale = Vec3(tone);
        st.nir_scale = tone;
        groups[stones[kind]].add(Mat4::translation(p + Z * (s * .2f)) * Mat4::rotation_z(yaw) *
                                     Mat4::scale({s, s * .8f, s * flat}),
                                 st);
    }
    void tuft(Rng& r, Vec3 p, float scale = 1) {
        float s = scale * r.range(.55f, 1.35f) * (1 - .7f * env.burn_severity), yaw = r.uniform() * kTwoPi;
        int kind = r.range_int(0, 3);
        groups[tufts[kind]].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(s));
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

    // Jointed paving. Stain returns darkening and wetness at a plan position.
    template <class F>
    void paving(Pen p, Vec2 lo, Vec2 hi, float pitch, float z, MaterialId id, MaterialId joint, F stain) {
        Vec2 size = hi - lo;
        int nx = std::max(1, int(std::round(size.x / pitch))),
            ny = std::max(1, int(std::round(size.y / pitch)));
        float w = size.x / nx, d = size.y / ny;
        p.box({(lo.x + hi.x) * .5f, (lo.y + hi.y) * .5f, z * .5f - .18f},
              {size.x - .02f, size.y - .02f, z + .35f}, joint);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("slab", j * 1000 + i));
                float tone = r.range(-.3f, .3f), lift = r.range(-.002f, .002f);
                Vec2 c{lo.x + (i + .5f) * w, lo.y + (j + .5f) * d};
                auto q = p.off(c.x, c.y, 0);
                int k = std::clamp(int(w * 2.4f), 3, 16);
                q.sheet(k, k, id, [&](float u, float v, SurfaceAttrs& a) {
                    Vec3 local{(u - .5f) * (w - .014f), (v - .5f) * (d - .014f), z + lift};
                    Vec2 s = stain(c.x + local.x, c.y + local.y);
                    a.color_jitter =
                        clampf(tone + .4f * fbm(phase + Vec3{c.x + local.x, c.y + local.y, 0} * .7f, 3) - s.x,
                               -1, 1);
                    a.moisture = s.y;
                    return local;
                });
                for (float e : {-1.f, 1.f}) {
                    q.box({e * (w - .02f) * .5f, 0, z - .1f}, {.006f, d - .014f, .196f}, id);
                    q.box({0, e * (d - .02f) * .5f, z - .1f}, {w - .014f, .006f, .196f}, id);
                }
            }
    }

    // Rough-edged surfacing around a centre, boundary given by radius(theta).
    template <class F> Outline bed(Pen p, float z, MaterialId id, F radius, int spokes = 160) {
        auto reach = [&](float t) {
            Vec3 q = polar(t, 1);
            return radius(t) + .22f * fbm(phase + q * 6, 3) + .1f * gradient_noise(phase + q * 31);
        };
        p.sheet(spokes, 40, id, [&](float u, float v, SurfaceAttrs& a) {
            float t = -u * kTwoPi, r = reach(-kTwoPi * std::fmod(u, 1.f));
            float s = 1 - (1 - v) * (1 - v);
            Vec3 q = polar(t, std::max(.01f, r * s));
            float shoulder = smoothstep(.55f, .02f, r * (1 - s));
            q.z = z - (z + .05f) * shoulder * shoulder + .012f * fbm(phase + q * 1.9f, 3) * (1 - shoulder);
            a.color_jitter = clampf(.9f * fbm(phase + q * .8f, 4), -1, 1);
            return q;
        });
        Outline o;
        for (int i = 0; i < 48; i++) {
            float t = kTwoPi * i / 48;
            Vec3 q = p.xf.transform_point(polar(t, reach(t) - .1f));
            o.push_back({q.x, q.y});
        }
        return o;
    }

    void flatten(Vec3 c, Vec2 half, float blend, MaterialId surface = 0, float heading = 0) {
        CutoutVolume v;
        v.center = c;
        v.axis_x = polar(heading, 1);
        v.axis_y = polar(heading + kHalfPi, 1);
        v.half_extents = {half.x, half.y, 2};
        v.target_z = c.z;
        v.blend_width = blend;
        v.surface_material = surface;
        asset.cutouts.push_back(v);
    }
    void turf(float patch, float distance, float target) {
        auto& h = asset.terrain_hint;
        h.patch_radius = patch;
        h.slope_deg = .5f;
        h.relief_amplitude = .22f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = patch * .3f;
        h.grass_density = .8f;
        h.preferred_camera_dist = distance;
        h.preferred_target_z = target;
    }
    void close(double mass) {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto& c : loom)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct Signed : Kit {
    // Stroke lettering on a 4 x 6 grid. Glyphs lie in local XY, facing +Z.
    static Points glyph(char c, std::vector<int>& starts) {
        const char* s = "";
        switch (c) {
        case 'A':
            s = "00 26 40|12 32";
            break;
        case 'B':
            s = "00 06 36 45 44 33 03|33 42 41 30 00";
            break;
        case 'E':
            s = "40 00 06 46|03 33";
            break;
        case 'G':
            s = "45 36 16 05 01 10 30 41 43 23";
            break;
        case 'H':
            s = "00 06|40 46|03 43";
            break;
        case 'I':
            s = "20 26";
            break;
        case 'K':
            s = "00 06|46 03 40";
            break;
        case 'N':
            s = "00 06 40 46";
            break;
        case 'O':
            s = "10 01 05 16 36 45 41 30 10";
            break;
        case 'P':
            s = "00 06 36 45 44 33 03";
            break;
        case 'R':
            s = "00 06 36 45 44 33 03|23 40";
            break;
        case '1':
            s = "15 26 20|10 30";
            break;
        case '2':
            s = "05 16 36 45 44 00 40";
            break;
        case '4':
            s = "30 36 02 42";
            break;
        case '7':
            s = "06 46 10";
            break;
        default:
            break;
        }
        Points p;
        starts.push_back(0);
        for (const char* k = s; *k;) {
            if (*k == '|') {
                starts.push_back(int(p.size()));
                k++;
                continue;
            }
            if (*k == ' ') {
                k++;
                continue;
            }
            p.push_back({float(k[0] - '0'), float(k[1] - '0'), 0});
            k += 2;
        }
        starts.push_back(int(p.size()));
        return p;
    }
    // Raised strokes when thick, otherwise painted ribbon at local z = 0.
    void lettering(Pen f, const std::string& text, float h, MaterialId id, float thick = 0) {
        float unit = h / 6, step = unit * 5.7f, w = unit * .95f,
              x = -.5f * (step * text.size() - unit * 1.7f);
        for (char c : text) {
            std::vector<int> starts;
            Points p = glyph(c, starts);
            for (size_t k = 0; k + 1 < starts.size(); k++) {
                Outline line;
                for (int i = starts[k]; i < starts[k + 1]; i++)
                    line.push_back({x + p[i].x * unit, p[i].y * unit - h * .5f});
                if (line.size() < 2) continue;
                if (thick <= 0) {
                    f.ribbon(line, w, 0, id);
                    continue;
                }
                for (size_t i = 0; i + 1 < line.size(); i++) {
                    Vec3 a{line[i].x, line[i].y, thick * .5f}, b{line[i + 1].x, line[i + 1].y, thick * .5f},
                        u = normalize(b - a);
                    f.bar(a - u * (w * .42f), b + u * (w * .42f), w, thick, id);
                }
            }
            x += step;
        }
    }
};

struct Bridge : Signed {
    // s runs along the walkway from the rotunda axis toward the aircraft.
    float length_ = clampf(params.get_float("length", 24), 20, 34);
    float swing = deg_to_rad(clampf(params.get_float("cab_angle", 34), -60, 60));
    bool glazed = params.get_float("glazed", 1) > .5f;
    float cabS = length_ - 3.9f, x0 = -.5f * length_ + 1.9f;
    float rotundaFloor = 4.3f, cabFloor = clampf(params.get_float("cab_floor", 3.55f), 2.6f, 5.2f);
    float grade = (cabFloor - rotundaFloor) / cabS;
    float columnS = cabS - 5.6f;
    static constexpr float skinZ = .1f; // Apron surface

    PartId base = asset.register_part("Rotunda foundation", "building.foundation");
    PartId column = asset.register_part("Rotunda support column", "structure.steel");
    PartId rotunda = asset.register_part("Terminal rotunda", "building.wall");
    PartId tunnels = asset.register_part("Telescoping tunnel sections", "building.wall");
    PartId roof = asset.register_part("Tunnel and cab roofs", "building.roof");
    PartId glass = asset.register_part("Tunnel glazing", "building.glass");
    PartId rooms = asset.register_part("Walkway interior", "building.interior");
    PartId drive = asset.register_part("Elevating columns and bogie", "machinery.drive");
    PartId tires = asset.register_part("Solid rubber tires", "machinery.wheel");
    PartId cab = asset.register_part("Rotating aircraft cab", "building.wall");
    PartId hood = asset.register_part("Accordion canopy", "building.canopy");
    PartId stair = asset.register_part("Service stair", "building.stair");
    PartId cables = asset.register_part("Ground power tray and cables", "infrastructure.electrical");
    PartId plant = asset.register_part("Preconditioned air and converter units", "building.hvac");
    PartId lamp = asset.register_part("Beacons and floodlights", "infrastructure.light");
    PartId sign = asset.register_part("Gate number", "building.signage");
    PartId apron = asset.register_part("Concrete stand", "ground.pavement");
    PartId mark = asset.register_part("Stand markings", "ground.marking");
    PartId safety = asset.register_part("Bollards and cones", "infrastructure.barrier");
    PartId gravel = asset.register_part("Joint grit", "ground.gravel");
    PartId grass = asset.register_part("Rough grass", "vegetation.grass");

    MaterialId white = paint("bridge_white", {.58f, .585f, .565f}, .62f, .44f);
    MaterialId trim = paint("bridge_grey_trim", {.2f, .215f, .225f}, .23f, .45f);
    MaterialId accent = paint("airport_blue", {.026f, .075f, .16f}, .15f, .42f);
    MaterialId cover = finish("roof_coating", B::StandingSeamSteel, {.5f, .505f, .48f}, .54f, .62f,
                              D::CorrugatedMetal, .03f);
    MaterialId zinc = mat_id(B::GalvanizedSteel);
    MaterialId dull = finish("galvanized_dull", B::GalvanizedSteel, {.3f, .315f, .32f}, .27f, .55f,
                             D::CorrugatedMetal, .05f, .7f);
    MaterialId chrome =
        finish("ram_chrome", B::GalvanizedSteel, {.52f, .53f, .53f}, .5f, .16f, D::None, 0, .95f);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId yellow = paint("safety_yellow", {.68f, .39f, .02f}, .62f);
    MaterialId duct =
        finish("air_duct_fabric", B::StandingSeamSteel, {.4f, .3f, .07f}, .46f, .72f, D::LimeMortar, .05f);
    MaterialId orange =
        finish("cone_orange", B::StandingSeamSteel, {.62f, .12f, .015f}, .6f, .5f, D::None, 0);
    MaterialId rubber = finish("tire_rubber", B::AsphaltWeathered, {.028f, .027f, .025f}, .035f, .86f,
                               D::AsphaltPaving, .05f);
    MaterialId canvas =
        finish("canopy_neoprene", B::DarkInterior, {.024f, .024f, .025f}, .035f, .66f, D::LimeMortar, .05f);
    MaterialId black = finish("seal_black", B::DarkInterior, {.02f, .019f, .018f}, .027f, .8f, D::None);
    MaterialId carpet = finish("walkway_carpet", B::DarkInterior, {.045f, .055f, .08f}, .1f, .95f, D::None);
    MaterialId ceiling =
        finish("ceiling_panel", B::StandingSeamSteel, {.6f, .6f, .57f}, .6f, .6f, D::None, 0);
    MaterialId poured =
        finish("poured_footing", B::CastConcrete, {.28f, .265f, .23f}, .31f, .86f, D::LimeMortar, .1f);
    MaterialId slab = finish("stand_concrete", B::WeatheredConcrete, {.27f, .257f, .225f}, .31f, .84f,
                             D::AsphaltPaving, .1f);
    MaterialId joint = finish("joint_sealant", B::DarkInterior, {.055f, .052f, .046f}, .075f, .9f, D::None);
    MaterialId pane = tinted("tunnel_glass", {.55f, .68f, .68f}, .45f, 1.58f);
    MaterialId red = tinted("beacon_amber_lens", {.75f, .28f, .02f}, .7f, 1.5f);
    MaterialId stripe = finish("road_paint", B::AsphaltWeathered, {.66f, .38f, .02f}, .58f, .7f, D::None, 0);
    MaterialId edge = finish("edge_paint", B::AsphaltWeathered, {.6f, .6f, .56f}, .62f, .7f, D::None, 0);

    // Frame riding the floor line at station s.
    Mat4 station(float s) const {
        Vec3 u = normalize(Vec3{1, 0, grade});
        return Mat4::from_basis(u, Y, cross(u, Y), {x0 + s, 0, rotundaFloor + grade * s});
    }

    // Vertical flutes 150 mm apart on a wall running from s0 to s1.
    void flutes(Pen f, float s0, float s1, float z0, float z1, MaterialId id, Seed key) {
        int sheets = std::max(1, int(std::round((s1 - s0) / 1.2f)));
        float w = (s1 - s0) / sheets;
        const float at[] = {0, .3f, .38f, .72f, .8f}, up[] = {0, 0, .026f, .026f, 0};
        for (int i = 0; i < sheets; i++) {
            Rng r(key.child("flute", i));
            float tint = r.range(-.12f, .1f);
            f.sheet(
                40, 5, id,
                [&](float u, float v, SurfaceAttrs& a) {
                    int k = int(std::round(u * 40));
                    float x = s1 - i * w - (k / 5 + at[k % 5]) * w / 8, z = lerpf(z0, z1, v);
                    float run = fbm(phase + Vec3{x * 5, z * .4f, f.xf.m[7]}, 3);
                    a.color_jitter = clampf(
                        -wear * (.5f * smoothstep(.05f, .5f, run) + .3f * std::exp(-(z - z0) * 6)), -1, 1);
                    a.wear = .4f * wear * smoothstep(.1f, .5f, run);
                    return Vec3{x, up[k % 5], z};
                },
                tint);
        }
    }

    // One rigid tunnel: portal frames, fluted dado, glazing band, crowned roof.
    void tunnel(int id, float s0, float s1, float w, float h) {
        auto t = group("Tunnel section", tunnels, station(0));
        float l = s1 - s0, c = (s0 + s1) * .5f, y = w * .5f, dado = glazed ? .98f : h - .34f,
              lintel = h - .34f;
        t.box({c, 0, -.09f}, {l, w - .06f, .16f}, trim, .006f);
        t.as(rooms).box({c, 0, .005f}, {l, w - .2f, .02f}, carpet);
        t.as(rooms).box({c, 0, h - .2f}, {l, w - .16f, .03f}, ceiling);
        for (float s = s0 + 1; s < s1 - .5f; s += 1.9f)
            t.as(lamp).box({s, 0, h - .225f}, {1.1f, .16f, .02f}, white, .004f);
        for (float e : {-1.f, 1.f}) {
            // Longitudinal floor and roof chords.
            t.girder({s0, e * (y - .12f), -.3f}, {s1, e * (y - .12f), -.3f}, .13f, .34f, trim);
            t.box({c, e * (y - .02f), h - .15f}, {l, .1f, .32f}, white, .012f);
            t.box({c, e * (y + .032f), h - .24f}, {l, .012f, .11f}, accent);
            t.box({c, e * (y - .02f), -.06f}, {l, .1f, .2f}, white, .01f);
            Mat4 wall =
                e > 0 ? Mat4::from_basis(X, Y, Z, {0, y, 0}) : Mat4::from_basis(-X, -Y, Z, {0, -y, 0});
            auto f = t.to(wall);
            float a = e > 0 ? s0 : -s1, b = e > 0 ? s1 : -s0;
            flutes(f, a, b, .04f, dado, white, seed.child("dado", id * 2 + (e > 0)));
            f.as(rooms).quad({a, -.07f, .02f}, {b, -.07f, .02f}, {b, -.07f, dado}, {a, -.07f, dado}, ceiling);
            f.as(rooms).rod({a, -.13f, .92f}, {b, -.13f, .92f}, .021f, zinc, 8);
            if (!glazed) continue;
            f.box({(a + b) * .5f, 0, dado + .015f}, {l, .1f, .07f}, trim, .008f);
            int bays = std::max(1, int(std::round(l / 1.45f)));
            float bw = l / bays;
            for (int i = 0; i <= bays; i++)
                f.box({a + i * bw, -.01f, (dado + lintel) * .5f}, {.055f, .09f, lintel - dado}, trim, .006f);
            for (int i = 0; i < bays; i++) {
                float p = a + i * bw + .03f, q = p + bw - .06f;
                f.as(glass).quad({q, -.02f, dado + .05f}, {p, -.02f, dado + .05f}, {p, -.02f, lintel},
                                 {q, -.02f, lintel}, pane);
            }
        }
        // Crowned roof sheets lapped at cross ribs.
        auto r = t.as(roof);
        int sheets = std::max(1, int(std::round(l / 1.25f)));
        for (int i = 0; i < sheets; i++) {
            Rng q(seed.child("roof", id * 32 + i));
            float a = s0 + i * l / sheets, b = a + l / sheets, tint = q.range(-.16f, .12f);
            r.sheet(
                4, 12, cover,
                [&](float u, float v, SurfaceAttrs& at) {
                    float yy = (v - .5f) * (w + .06f), s = lerpf(a, b, u);
                    float pond = smoothstep(0, .5f, fbm(phase + Vec3{s * .9f, yy * 1.4f, id * 7.f}, 3));
                    at.color_jitter =
                        clampf(-wear * (.75f * pond + .35f * std::pow(std::abs(2 * v - 1), 5.f)), -1, 1);
                    at.wear = .45f * wear * pond;
                    at.moisture = .4f * env.moisture * pond;
                    return Vec3{s, yy, h + .01f + .05f * (1 - std::pow(2 * v - 1, 2.f))};
                },
                tint);
            r.box({a, 0, h + .04f}, {.05f, w + .05f, .07f}, cover, .008f, tint);
        }
        // Conduit run and junction boxes along the far eave.
        r.rod({s0 + .15f, -w * .33f, h + .115f}, {s1 - .15f, -w * .33f, h + .115f}, .024f, dull, 8);
        for (float s = s0 + .9f; s < s1 - .3f; s += 2.1f)
            r.box({s, -w * .33f, h + .09f}, {.12f, .16f, .08f}, dull, .008f);
        r.as(lamp).box({s1 - .8f, w * .3f, h + .13f}, {.24f, .2f, .16f}, trim, .02f);
        // Portal frames and wiper seals at both ends.
        for (float s : {s0, s1}) {
            for (float e : {-1.f, 1.f})
                t.box({s, e * (y + .01f), h * .5f - .1f}, {.17f, .16f, h + .32f}, trim, .014f);
            t.box({s, 0, h + .04f}, {.17f, w + .18f, .16f}, trim, .014f);
            t.box({s, 0, -.24f}, {.17f, w + .18f, .16f}, trim, .014f);
        }
        if (id) {
            for (float e : {-1.f, 1.f})
                t.box({s0 - .1f, e * (y - .11f), h * .5f}, {.05f, .16f, h - .04f}, black, .01f);
            t.box({s0 - .1f, 0, h - .09f}, {.05f, w - .1f, .2f}, black, .01f);
            // Carrying rollers on the outer lip.
            for (float e : {-1.f, 1.f}) {
                t.box({s0 + .3f, e * (y + .12f), -.2f}, {.36f, .1f, .3f}, yellow, .01f);
                t.rod({s0 + .3f, e * (y + .05f), -.3f}, {s0 + .3f, e * (y + .2f), -.3f}, .09f, dull, 20);
            }
        }
    }

    // Cable ladder outboard of the near wall, joined between tunnels by hanging loops.
    void powerTray(const std::array<Vec4, 3>& run) {
        auto t = group("Cable tray", cables, station(0));
        auto& c = wires("400 Hz supply cables", cables, black);
        Mat4 f = station(0);
        for (int i = 0; i < 3; i++) {
            float s0 = run[i].x + .3f, s1 = run[i].y - .25f, y = run[i].z * .5f + .3f, z = -.2f;
            for (float e : {-.15f, .15f})
                t.box({(s0 + s1) * .5f, y + e, z}, {s1 - s0, .02f, .1f}, dull, .003f);
            for (float s = s0 + .1f; s < s1; s += .3f)
                t.box({s, y, z - .03f}, {.03f, .3f, .02f}, dull);
            for (float s = s0 + .35f; s < s1; s += 1.45f) {
                t.bar({s, y + .16f, z - .06f}, {s, y - .32f, z - .06f}, .05f, .05f, dull, X);
                t.bar({s, y + .12f, z - .08f}, {s, y - .32f, z - .34f}, .035f, .035f, dull, X);
            }
            for (int k = 0; k < 5; k++) {
                Points p;
                std::vector<float> r;
                Rng q(seed.child("cable", i * 8 + k));
                float lane = y + (k - 2) * .056f, rad = k == 2 ? .017f : .023f;
                for (float s = s0; s <= s1 + .01f; s += (s1 - s0) / 14) {
                    float wander = q.range(-.008f, .008f);
                    p.push_back(f.transform_point({s, lane + wander, z + rad - .015f}));
                    r.push_back(rad);
                }
                c.add_strand(p, r);
                if (i == 2) continue;
                // Festoon loop taking up the telescoping travel.
                float a = s1, b = run[i + 1].x + .3f, y1 = run[i + 1].z * .5f + .3f + (k - 2) * .056f,
                      sag = .62f + .07f * k;
                Points l{{a, lane, z},
                         {a + .16f, lane + .02f, z - .12f},
                         {a + .24f, lerpf(lane, y1, .3f), z - sag},
                         {(a + b) * .5f, lerpf(lane, y1, .5f), z - sag - .16f},
                         {b - .24f, lerpf(lane, y1, .7f), z - sag},
                         {b - .14f, y1, z - .12f},
                         {b, y1, z}};
                for (auto& v : l)
                    v = f.transform_point(v);
                c.add_strand(l, std::vector<float>(l.size(), rad));
            }
        }
    }

    void terminalEnd() {
        auto p = group("Rotunda column", column, at(x0, 0, 0));
        p.as(base).drum(1.05f, 1.05f, -1.6f, skinZ + .16f, poured, 48);
        p.drum(.8f, .8f, skinZ + .16f, skinZ + .21f, dull, 48);
        for (int i = 0; i < 16; i++) {
            auto b = p.turn(i * kPi / 8).off(.7f, 0, skinZ + .21f);
            b.drum(.038f, .038f, 0, .035f, zinc, 6);
            b.drum(.02f, .02f, .035f, .08f, zinc, 10);
        }
        for (int i = 0; i < 8; i++)
            p.turn(i * kPi / 4 + .2f).box({.58f, 0, skinZ + .44f}, {.26f, .025f, .46f}, white);
        float zf = rotundaFloor;
        p.drum(.47f, .47f, skinZ + .2f, zf - .55f, white, 48);
        p.ring(.485f, .02f, skinZ + .75f, skinZ + 1.05f, yellow, 48);
        p.ring(.485f, .02f, skinZ + 1.3f, skinZ + 1.6f, yellow, 48);
        p.drum(.5f, 1.5f, zf - .98f, zf - .42f, white, 48);
        for (int i = 0; i < 12; i++) {
            float a = i * kPi / 6;
            p.girder(polar(a, .4f, zf - .3f), polar(a, 2.2f, zf - .3f), .1f, .24f, trim);
        }
        auto r = group("Rotunda", rotunda, at(x0, 0, zf));
        const float R = 2.25f, h = 2.95f;
        r.drum(R + .04f, R + .04f, -.18f, 0, trim, 72);
        r.as(rooms).drum(R - .1f, R - .1f, 0, .02f, carpet, 48);
        r.as(rooms).drum(R - .1f, R - .1f, h - .14f, h - .1f, ceiling, 48);
        // Eighteen facets: openings to the tunnel and terminal, glazing between.
        const int n = 24;
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n, half = R * std::tan(kPi / n);
            float toward = std::abs(std::remainder(a, kTwoPi)),
                  away = std::abs(std::remainder(a - kPi, kTwoPi));
            if (toward < .42f || away < .42f) continue;
            auto f = r.facing(a, polar(a, R));
            f.box({0, -.03f, .5f}, {2 * half - .012f, .07f, 1}, white, .008f);
            f.box({0, -.03f, h - .2f}, {2 * half, .07f, .4f}, white, .008f);
            f.box({0, .008f, h - .22f}, {2 * half + .01f, .012f, .12f}, accent);
            f.box({0, -.02f, 1.02f}, {2 * half, .1f, .06f}, trim, .008f);
            f.as(glass).quad({half - .02f, -.03f, 1.05f}, {-half + .02f, -.03f, 1.05f},
                             {-half + .02f, -.03f, h - .4f}, {half - .02f, -.03f, h - .4f}, pane);
            f.box({half, -.02f, (1 + h - .4f) * .5f}, {.05f, .09f, h - 1.4f}, trim, .006f);
        }
        // Vertical slat curtains close the swing gap either side of the tunnel.
        for (float e : {-1.f, 1.f})
            for (int k = 0; k < 7; k++) {
                float a = e * (.43f + k * .032f);
                r.facing(a, polar(a, R + .05f))
                    .box({0, 0, h * .5f - .05f}, {.062f, .03f, h - .1f}, dull, .01f);
            }
        auto c = r.as(roof);
        c.drum(R + .3f, R + .3f, h - .05f, h + .12f, trim, 72);
        c.sheet(72, 8, cover, [&](float u, float v, SurfaceAttrs& a) {
            float rad = (R + .28f) * (1 - v), th = u * kTwoPi;
            a.color_jitter = -.6f * wear * smoothstep(0, .5f, fbm(phase + polar(th, rad * 1.1f, 3), 3));
            return polar(th, std::max(.01f, rad), h + .12f + .22f * v);
        });
        for (int i = 0; i < 12; i++)
            c.bar(polar(i * kPi / 6, .3f, h + .33f), polar(i * kPi / 6, R + .26f, h + .135f), .04f, .035f,
                  cover);
        c.drum(.3f, .24f, h + .3f, h + .42f, dull, 28);
        // Fixed link into the terminal wall.
        auto l = group("Terminal link", tunnels, at(x0 - R, 0, zf));
        l.box({-.75f, 0, -.1f}, {1.7f, 2.5f, .18f}, trim, .008f);
        l.as(roof).box({-.75f, 0, h - .02f}, {1.7f, 2.65f, .16f}, cover, .015f);
        for (float e : {-1.f, 1.f}) {
            l.box({-.75f, e * 1.24f, .5f}, {1.6f, .08f, 1}, white, .008f);
            l.box({-.75f, e * 1.24f, h - .3f}, {1.6f, .08f, .5f}, white, .008f);
            Vec3 a{-1.5f, e * 1.24f, 1.02f}, b{0, e * 1.24f, 1.02f};
            Vec3 up = Z * (h - 1.6f);
            if (e > 0)
                l.as(glass).quad(b, a, a + up, b + up, pane);
            else
                l.as(glass).quad(a, b, b + up, a + up, pane);
            l.box({-.75f, e * 1.24f, 1.75f}, {.05f, .09f, 1.5f}, trim);
        }
        l.box({-1.62f, 0, h * .5f}, {.16f, 2.9f, h + .42f}, trim, .02f);
        l.box({-1.75f, 0, h * .5f}, {.14f, 2.7f, h + .2f}, black, .03f);
        l.as(rooms).box({-1.78f, 0, h * .5f}, {.05f, 2.4f, h}, black);
        for (int i = 0; i < 5; i++) {
            float a = kPi + (i - 2) * .58f;
            Vec3 q = polar(a, 1.95f, skinZ);
            p.as(safety).drumAt(q, .1f, 1.05f, yellow);
        }
    }

    void bogie(float w) {
        float zTunnel = rotundaFloor + grade * columnS, y = w * .5f + .42f;
        auto d = group("Elevating drive", drive, at(x0 + columnS, 0, 0));
        const float beam = 1.42f;
        for (float e : {-1.f, 1.f}) {
            // Outer sleeve carried on the tunnel, inner ram down to the cross beam.
            d.box({0, e * y, (zTunnel - .95f + zTunnel + 3.25f) * .5f}, {.44f, .44f, 4.2f}, white, .025f);
            d.box({0, e * y, zTunnel + 3.27f}, {.5f, .5f, .06f}, trim, .012f);
            for (float z : {zTunnel - .9f, zTunnel - .2f, zTunnel + 1.4f, zTunnel + 2.85f})
                d.box({0, e * y, z}, {.52f, .52f, .13f}, trim, .012f);
            d.box({0, e * y, (beam + zTunnel) * .5f}, {.31f, .31f, zTunnel - beam}, dull, .012f);
            d.rod({.34f, e * y, beam}, {.34f, e * y, zTunnel - .35f}, .052f, chrome, 18);
            d.rod({.34f, e * y, zTunnel - .45f}, {.34f, e * y, zTunnel + 2.2f}, .088f, trim, 22);
            for (float z : {zTunnel - .4f, zTunnel + 2.1f})
                d.box({.27f, e * y, z}, {.24f, .24f, .09f}, trim, .01f);
            d.box({0, e * (y - .3f), zTunnel - .2f}, {.4f, .3f, .3f}, trim, .012f);
            d.box({0, e * (y - .3f), zTunnel + 2.75f}, {.4f, .3f, .2f}, trim, .012f);
        }
        d.box({0, 0, zTunnel - .56f}, {.36f, 2 * y, .3f}, trim, .02f);
        d.box({0, 0, beam - .02f}, {.5f, 2 * y + .56f, .36f}, white, .03f);
        for (int i = 0; i < 9; i++)
            d.to(at(.254f, (i - 4) * .36f, beam - .02f) * Mat4::rotation_x(.7f))
                .box({}, {.004f, .13f, .4f}, i % 2 ? black : yellow);
        // Slewing carriage below the cross beam, steered off the tunnel axis.
        auto c = d.turn(.38f);
        c.drum(.4f, .4f, beam - .46f, beam - .18f, trim, 36);
        c.box({0, 0, .78f}, {1.0f, .62f, .4f}, trim, .035f);
        c.rod({0, -1.28f, .67f}, {0, 1.28f, .67f}, .13f, trim, 20);
        for (float e : {-1.f, 1.f}) {
            wheel(c.off(0, e * .86f, skinZ + .565f), e);
            c.box({.02f, e * .42f, .74f}, {.5f, .16f, .52f}, yellow, .02f);
            c.rod({.32f, e * .3f, .93f}, {.86f, e * .3f, .93f}, .15f, accent, 24);
            c.rod({.86f, e * .3f, .93f}, {.95f, e * .3f, .93f}, .11f, trim, 20);
            c.bar({-.75f, e * 1.42f, .42f}, {.75f, e * 1.42f, .42f}, .05f, .1f, yellow);
            c.bar({-.75f, e * 1.42f, .42f}, {-.42f, e * .3f, .82f}, .05f, .07f, yellow);
            c.bar({.75f, e * 1.42f, .42f}, {.42f, e * .3f, .82f}, .05f, .07f, yellow);
            c.rod({-.5f, e * .2f, .7f}, {-.98f, e * .2f, .5f}, .025f, black, 8);
        }
        for (float x : {-.98f, .98f})
            c.bar({x, -1.42f, .4f}, {x, 1.42f, .4f}, .05f, .12f, yellow);
        beacon(d.as(lamp), {0, y, zTunnel + 3.3f});
        auto& h = wires("Hydraulic hoses", drive, black);
        for (float e : {-1.f, 1.f})
            for (int k = 0; k < 3; k++) {
                float o = .05f * k;
                Points q{{.3f, e * (y - .1f), zTunnel - .3f},  {.42f, e * (y - .2f - o), zTunnel - .9f},
                         {.5f, e * (y - .5f - o), beam + .3f}, {.35f, e * .7f, beam + .25f},
                         {.18f, e * .35f, beam - .2f},         {.2f, e * .3f, 1.0f}};
                for (auto& v : q)
                    v = v + Vec3{x0 + columnS, 0, 0};
                h.add_strand(q, std::vector<float>(q.size(), .016f));
            }
    }

    void wheel(Pen w, float e) {
        // Lathe section of a press-on solid tire, flattened at the contact patch.
        const float R = .565f, half = .2f;
        const Vec2 cut[] = {{.31f, -.165f}, {.4f, -.195f}, {.5f, -.2f},  {.545f, -.17f},
                            {.565f, -.1f},  {.567f, 0},    {.565f, .1f}, {.545f, .17f},
                            {.5f, .2f},     {.4f, .195f},  {.31f, .165f}};
        w.as(tires).sheet(80, 10, rubber, [&](float u, float v, SurfaceAttrs& a) {
            int k = int(std::round(v * 10));
            float t = u * kTwoPi, r = cut[k].x;
            Vec3 q{r * std::cos(t), cut[k].y, r * std::sin(t)};
            float squash = smoothstep(-R + .05f, -R, q.z);
            q.z = std::max(q.z, -R + .012f);
            q.y *= 1 + .08f * squash;
            a.color_jitter = .5f * fbm(phase + q * 6, 2) + (std::abs(q.y) > .19f ? .35f : 0);
            return q;
        });
        for (int i = 0; i < 48; i++) {
            float t = kTwoPi * i / 48;
            if (std::sin(t) < -.93f) continue;
            for (float s : {-1.f, 1.f})
                w.as(tires).bar(Vec3{std::cos(t) * .566f, s * .16f, std::sin(t) * .566f},
                                Vec3{std::cos(t + .05f) * .568f, s * .05f, std::sin(t + .05f) * .568f}, .012f,
                                .006f, black, {std::cos(t), 0, std::sin(t)});
        }
        w.rod({0, -half * .8f, 0}, {0, half * .8f, 0}, .315f, white, 40);
        float y = e * half * .82f;
        w.rod({0, y - e * .01f, 0}, {0, y + e * .015f, 0}, .24f, trim, 36);
        w.rod({0, y, 0}, {0, y + e * .09f, 0}, .105f, trim, 24);
        for (int i = 0; i < 10; i++) {
            float t = i * kPi / 5;
            Vec3 q{.175f * std::cos(t), y + e * .012f, .175f * std::sin(t)};
            w.rod(q, q + Y * (e * .03f), .018f, zinc, 6);
        }
    }

    void beacon(Pen p, Vec3 q) {
        auto l = p.off(q.x, q.y, q.z);
        l.drum(.1f, .1f, 0, .06f, trim, 20);
        l.drum(.05f, .05f, .06f, .18f, orange, 14);
        l.sheet(20, 8, red, [](float u, float v, SurfaceAttrs&) {
            Vec3 e = polar(u * kTwoPi, .088f * std::cos(v * 1.5f));
            e.z = .06f + .19f * std::sin(v * kHalfPi);
            return e;
        });
    }

    void aircraftCab() {
        const float R = 2.02f, h = 2.95f;
        Vec3 o{x0 + cabS, 0, cabFloor};
        auto b = group("Cab rotunda", cab, Mat4::translation(o));
        b.drum(R + .08f, R + .08f, -.26f, -.02f, trim, 72);
        b.drum(R * .72f, R * .9f, -.52f, -.26f, trim, 48);
        b.as(rooms).drum(R, R, -.02f, .01f, carpet, 48);
        b.as(rooms).drum(R - .05f, R - .05f, h - .16f, h - .1f, ceiling, 48);
        // Interlocking curtain slats everywhere the tunnel and front bay do not open.
        const int n = 96;
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n;
            float back = std::abs(std::remainder(a - kPi, kTwoPi)),
                  front = std::abs(std::remainder(a - swing, kTwoPi));
            if (back < .62f || front < .74f) continue;
            Rng r(seed.child("slat", i));
            b.facing(a, polar(a, R))
                .box({0, 0, h * .5f - .06f}, {kTwoPi * R / n - .012f, .035f, h - .06f}, dull, .012f,
                     r.range(-.25f, .2f));
        }
        auto t = b.as(roof);
        t.drum(R + .16f, R + .16f, h - .1f, h + .1f, trim, 72);
        t.sheet(72, 6, cover, [&](float u, float v, SurfaceAttrs& a) {
            float rad = (R + .15f) * (1 - v), th = u * kTwoPi;
            a.color_jitter = -.6f * wear * smoothstep(0, .5f, fbm(phase + polar(th, rad * 1.2f, 8), 3));
            return polar(th, std::max(.01f, rad), h + .1f + .1f * v);
        });
        // Fixed vestibule and operator bay turning with the cab.
        auto c = b.turn(swing);
        const float fx = 2.62f, hw = 1.62f;
        c.box({1.75f, 0, -.13f}, {1.9f, 2 * hw, .24f}, trim, .015f);
        c.as(rooms).box({1.75f, 0, .0f}, {1.9f, 2 * hw - .12f, .02f}, carpet);
        c.as(roof).box({1.72f, 0, h + .02f}, {1.96f, 2 * hw + .12f, .16f}, cover, .025f);
        c.box({fx + .03f, 0, h - .12f}, {.1f, 2 * hw + .1f, .34f}, white, .015f);
        for (float e : {-1.f, 1.f}) {
            c.box({1.95f, e * hw, .5f}, {1.4f, .08f, 1.02f}, white, .012f);
            c.box({1.95f, e * hw, h - .26f}, {1.4f, .08f, .44f}, white, .012f);
            c.box({1.95f, e * (hw + .045f), h - .3f}, {1.4f, .012f, .12f}, accent);
            for (float x : {1.27f, 1.95f, 2.62f})
                c.box({x, e * hw, h * .5f}, {.07f, .1f, h - .1f}, trim, .008f);
            Vec3 p{1.3f, e * hw, 1.03f}, q{2.6f, e * hw, 1.03f}, up = Z * (h - 1.52f);
            if (e > 0)
                c.as(glass).quad(q, p, p + up, q + up, pane);
            else
                c.as(glass).quad(p, q, q + up, p + up, pane);
        }
        // Operator window, console and desk on the left of the doorway.
        c.box({fx, 1.24f, .5f}, {.08f, .74f, 1.02f}, white, .01f);
        c.as(glass).quad({fx, .88f, 1.03f}, {fx, 1.6f, 1.03f}, {fx, 1.6f, h - .3f}, {fx, .88f, h - .3f},
                         pane);
        c.box({fx, .86f, h * .5f}, {.09f, .07f, h - .1f}, trim, .008f);
        c.as(rooms).box({2.3f, 1.2f, .95f}, {.42f, .66f, .14f}, trim, .02f);
        c.as(rooms).box({2.4f, 1.2f, 1.2f}, {.05f, .46f, .3f}, black, .01f);
        // Self-levelling apron floor with a pleated bumper.
        c.box({3.02f, -.32f, -.09f}, {.84f, 2.3f, .12f}, trim, .015f);
        c.as(rooms).box({3.02f, -.32f, -.02f}, {.82f, 2.26f, .015f}, dull);
        for (int i = 0; i < 12; i++)
            c.as(hood).rod({3.5f, -1.42f + i * .2f, -.1f}, {3.5f, -1.24f + i * .2f, -.1f}, .085f, canvas, 18);
        for (float e : {-1.42f, .82f})
            c.rod({2.6f, e, -.16f}, {3.4f, e, -.16f}, .04f, chrome, 12);
        canopy(c.off(fx + .06f, -.32f, 0), h);
        // Lights, air conditioner and gate number.
        for (float y : {-1.35f, 1.35f}) {
            c.as(lamp).box({fx + .16f, y, h + .2f}, {.2f, .3f, .2f}, trim, .025f);
            c.as(lamp).box({fx + .265f, y, h + .2f}, {.012f, .25f, .15f}, ceiling);
        }
        beacon(b.as(lamp), {-.2f, .9f, h + .17f});
        auto ac = b.as(plant).off(-.45f, -.5f, h + .2f);
        ac.box({0, 0, .28f}, {1.1f, .85f, .46f}, white, .025f);
        ac.off(0, 0, .51f).ring(.31f, .04f, 0, .05f, trim, 32);
        ac.off(0, 0, .51f).drum(.27f, .27f, 0, .012f, black, 32);
        for (int i = 0; i < 6; i++)
            ac.off(0, 0, .55f).turn(i * kPi / 6).box({}, {.6f, .01f, .01f}, zinc);
        for (int i = 0; i < 8; i++)
            ac.box({0, .43f, .12f + .045f * i}, {.95f, .012f, .014f}, trim);
    }

    // Pleated bellows on a folding frame, drooping slightly at the nose.
    void canopy(Pen c, float h) {
        const float w = 1.3f, z1 = h - .12f, depth = 1.15f;
        const int pleats = 9;
        // Inverted U with coved corners.
        std::vector<Vec2> u;
        for (int i = 0; i <= 5; i++)
            u.push_back({-w, lerpf(-.05f, z1 - .42f, i / 5.f)});
        for (int i = 1; i <= 7; i++) {
            float a = kPi - i * kHalfPi / 8;
            u.push_back({-w + .42f + .42f * std::cos(a), z1 - .42f + .42f * std::sin(a)});
        }
        for (int i = 0; i <= 6; i++)
            u.push_back({lerpf(-w + .42f, w - .42f, i / 6.f), z1});
        for (int i = 1; i <= 7; i++) {
            float a = kHalfPi - i * kHalfPi / 8;
            u.push_back({w - .42f + .42f * std::cos(a), z1 - .42f + .42f * std::sin(a)});
        }
        for (int i = 0; i <= 5; i++)
            u.push_back({w, lerpf(z1 - .42f, -.05f, i / 5.f)});
        int n = int(u.size()) - 1;
        auto at = [&](int i, float t, float out) {
            Vec2 a = u[std::max(0, i - 1)], b = u[std::min(n, i + 1)];
            Vec3 tangent = normalize(Vec3{0, b.x - a.x, b.y - a.y}), normal{0, -tangent.z, tangent.y};
            float up = saturate((u[i].y + .05f) / z1),
                  wind = .06f * std::sin(t * 9 + i * .4f) * env.wind_damage;
            // The upper folds reach further forward than the sill.
            return Vec3{t * depth * lerpf(.62f, 1.12f, up), u[i].x, u[i].y - .1f * t * t * up} +
                   normal * (out + wind);
        };
        for (int k = 0; k < pleats; k++) {
            float t0 = float(k) / pleats, t1 = (k + .5f) / pleats, t2 = float(k + 1) / pleats;
            Rng r(seed.child("pleat", k));
            float tint = r.range(-.3f, .5f), bulge = r.range(.085f, .125f);
            for (int side = 0; side < 2; side++)
                c.as(hood).sheet(
                    n, 2, canvas,
                    [&](float a, float b, SurfaceAttrs& s) {
                        int i = int(std::round(a * n));
                        float t = side ? lerpf(t1, t2, b) : lerpf(t0, t1, b), fold = side ? 1 - b : b;
                        s.color_jitter = .5f * fold;
                        return at(i, t, bulge * std::pow(fold, .8f));
                    },
                    tint);
        }
        // Contact cushion at the fuselage edge.
        for (int i = 0; i < n; i++)
            c.as(hood).rod(at(i, 1, .03f), at(i + 1, 1, .03f), .085f, canvas, 14);
        for (float e : {-1.f, 1.f}) {
            c.rod({0, e * (w - .1f), 1.6f}, {depth * .9f, e * (w - .1f), z1 - .34f}, .02f, zinc, 8);
            c.rod({0, e * (w - .1f), .5f}, {depth * .8f, e * (w - .1f), 1.4f}, .02f, zinc, 8);
        }
    }

    void serviceStair(float w) {
        // Landing at the last tunnel door, flight parallel to the walkway.
        float s = cabS - 2.85f, z = rotundaFloor + grade * s, y = w * .5f + .98f;
        auto t = group("Service stair", stair, at(x0 + s, 0, 0));
        makeGrating(dull, stair);
        grate(at(x0 + s, y - .16f, z), 1.15f, 1.42f);
        for (float e : {-1.f, 1.f})
            t.box({e * .58f, y - .16f, z - .06f}, {.02f, 1.44f, .16f}, dull);
        for (float e : {-1.f, 1.f})
            t.box({0, y + e * .55f, z - .06f}, {1.16f, .02f, .16f}, dull);
        for (float e : {-.45f, .45f})
            t.bar({e, w * .5f - .1f, z - .75f}, {e, y + .5f, z - .12f}, .06f, .08f, dull);
        float run = z * 1.02f;
        Vec3 head{x0 + s + .58f, y, z}, foot{x0 + s + .58f + run, y, skinZ + .16f};
        auto g = group("Stair flight", stair);
        flight(g, foot, head, .86f, dull, yellow);
        railing(t, {{.56f, y + .53f, z}, {-.56f, y + .53f, z}, {-.56f, w * .5f + .1f, z}}, yellow);
        for (float e : {-1.f, 1.f}) {
            g.rod({foot.x - .05f, y + e * .37f - .03f, skinZ + .1f},
                  {foot.x - .05f, y + e * .37f + .03f, skinZ + .1f}, .1f, rubber, 24);
            g.bar({foot.x - .05f, y + e * .43f, skinZ + .1f}, {foot.x - .22f, y + e * .43f, skinZ + .3f},
                  .02f, .08f, dull);
        }
        // Door with vision lite, frame laid over the dado and glazing.
        auto d = t.to(Mat4::from_basis(X, Y, Z, {0, w * .5f, z}));
        d.box({0, .04f, 1.08f}, {1.04f, .08f, 2.2f}, trim, .01f);
        d.box({0, .07f, 1.07f}, {.88f, .06f, 2.06f}, accent, .01f);
        d.as(glass).box({0, .103f, 1.6f}, {.36f, .006f, .6f}, black);
        d.rod({.34f, .13f, 1.03f}, {.22f, .13f, 1.03f}, .012f, zinc, 8);
        d.as(lamp).box({0, .12f, 2.28f}, {.26f, .16f, .1f}, trim, .02f);
    }

    void groundUnits(float wc) {
        // Converter and air handler slung beneath the outer tunnels.
        auto t = group("Slung plant", plant, station(0));
        float s = columnS + 2.7f;
        t.box({s, 0, -.98f}, {2.0f, 1.25f, .88f}, white, .035f);
        for (int i = 0; i < 9; i++)
            t.box({s + .5f, .632f, -1.28f + i * .07f}, {.8f, .014f, .03f}, trim);
        t.box({s - .55f, .632f, -.95f}, {.6f, .016f, .62f}, trim, .006f);
        t.box({s - .55f, .645f, -.82f}, {.24f, .01f, .16f}, yellow);
        for (float x : {-.85f, .85f})
            for (float e : {-.5f, .5f})
                t.rod({s + x, e, -.56f}, {s + x, e, -.4f}, .025f, zinc, 8);
        float p = columnS - 3.3f;
        t.box({p, 0, -1.04f}, {3.0f, 1.5f, .98f}, white, .035f);
        for (int k = 0; k < 3; k++) {
            t.box({p - .95f + k * .95f, .758f, -1.04f}, {.86f, .016f, .84f}, white, .008f, -.15f);
            for (int i = 0; i < 10; i++)
                t.box({p - .95f + k * .95f, .77f, -1.36f + i * .07f}, {k == 1 ? .1f : .7f, .012f, .026f},
                      trim);
        }
        for (float x : {-1.35f, 1.35f})
            for (float e : {-.62f, .62f})
                t.rod({p + x, e, -.56f}, {p + x, e, -.38f}, .03f, zinc, 8);
        // Ribbed air duct stowed in two hanging bights under the unit.
        auto& h = wires("Air duct", plant, duct);
        Mat4 f = station(0);
        for (float e : {-1.f, 1.f}) {
            Points q;
            std::vector<float> r;
            for (int i = 0; i <= 60; i++) {
                float u = 2 * i / 60.f - 1;
                q.push_back(f.transform_point(
                    {p + e * .74f + .66f * u, .3f * e + .05f * u,
                     -1.55f - .72f * std::sqrt(std::max(0.f, 1 - std::pow(std::abs(u), 2.6f)))}));
                r.push_back(i % 2 ? .125f : .108f);
            }
            h.add_strand(q, r);
        }
        t.box({p, 0, -1.6f}, {.12f, 1.1f, .06f}, yellow, .01f);
        // Aircraft power lead coiled on a hook with its plug hanging clear.
        auto& c = wires("Aircraft power lead", cables, black);
        Vec3 k = f.transform_point({s + .7f, wc * .5f + .2f, -.55f});
        Points l;
        for (int i = 0; i <= 80; i++) {
            float a = i * kTwoPi / 16;
            l.push_back(
                k + Vec3{.26f * std::cos(a), .02f * i / 16.f, -.62f + .55f * std::sin(a) - .012f * i / 16.f});
        }
        l.push_back(k + Vec3{.3f, .14f, -1.5f});
        l.push_back(k + Vec3{.32f, .14f, -1.8f});
        c.add_strand(l, std::vector<float>(l.size(), .024f));
        auto g = group("Lead bracket", cables);
        g.bar(k + Vec3{0, -.45f, .04f}, k + Vec3{0, .16f, .04f}, .07f, .07f, yellow);
        g.box(k + Vec3{.32f, .14f, -1.93f}, {.12f, .1f, .28f}, yellow, .02f);
    }

    void cone(Vec3 p, float turn) {
        auto c = group("Traffic cone", safety, Mat4::translation(p) * Mat4::rotation_z(turn));
        c.box({0, 0, .02f}, {.38f, .38f, .04f}, black, .015f);
        c.drum(.135f, .095f, .04f, .26f, orange, 28);
        c.drum(.095f, .07f, .26f, .4f, white, 28);
        c.drum(.07f, .028f, .4f, .7f, orange, 28);
    }

    void stand() {
        makeGround(gravel, grass);
        auto a = group("Concrete stand", apron);
        const float X0 = -.5f * length_ - 2.4f, X1 = .5f * length_ + 3.2f, Y0 = -8.4f, Y1 = 8.6f;
        float cx = x0 + columnS;
        auto dirt = [&](float x, float y) {
            float worn = fbm(phase + Vec3{x, y, 0} * .37f, 4);
            // Scrubbed tire arcs swept about the rotunda, and hydraulic drips.
            float r = std::hypot(x - x0, y), ang = std::abs(std::atan2(y, x - x0)), arc = 0;
            for (float o : {-.95f, -.75f, .72f, .93f})
                arc +=
                    std::exp(-std::pow((r - columnS - o - .05f * fbm(phase + Vec3{x, y, 4}, 2)) / .13f, 2.f));
            arc *= smoothstep(.36f, .1f, ang) * (.55f + .45f * smoothstep(-.3f, .3f, worn));
            float oil = std::exp(-(std::pow(x - cx - .3f, 2.f) + std::pow(y * .8f, 2.f)) * 1.1f) *
                        smoothstep(-.35f, .25f, fbm(phase + Vec3{x, y, 9} * 1.6f, 3));
            return Vec2{wear * (.55f * smoothstep(.05f, .5f, worn) + .95f * arc + 1.2f * oil),
                        env.moisture * .45f * smoothstep(.2f, .5f, worn)};
        };
        paving(a, {X0, Y0}, {X1, Y1}, 3.75f, skinZ, slab, joint, dirt);
        // Hatched exclusion box following the sweep of the drive bogie.
        auto m = a.as(mark);
        const float z = skinZ + .0045f, rIn = columnS - 2.35f, rOut = columnS + 2.35f, sweep = .44f;
        auto pos = [&](float r, float t) {
            Vec3 q = polar(t, r);
            return Vec2{q.x + x0, q.y};
        };
        Outline o;
        for (int i = 0; i <= 14; i++)
            o.push_back(pos(rOut, lerpf(-sweep, sweep, i / 14.f)));
        for (int i = 14; i >= 0; i--)
            o.push_back(pos(rIn, lerpf(-sweep, sweep, i / 14.f)));
        m.ribbon(o, .2f, z, stripe, true);
        // Diagonal bars wrap the box, broken where the tires track.
        for (int i = -5; i < 27; i++) {
            Outline bar;
            for (int k = 0; k <= 24; k++) {
                float r = lerpf(rIn + .14f, rOut - .14f, k / 24.f),
                      t = -sweep + (i * .72f + (r - rIn)) / columnS;
                if (std::abs(t) > sweep - .016f) {
                    if (bar.size() > 1) break;
                    bar.clear();
                    continue;
                }
                bar.push_back(pos(r, t));
            }
            if (bar.size() > 2) m.ribbon(bar, .16f, z, stripe);
        }
        lettering(m.to(at(cx + 5.9f, Y1 - 2.2f, z) * Mat4::rotation_z(kPi)), "NO PARKING", .64f, stripe);
        m.ribbon({{X0 + .5f, Y1 - .8f}, {X1 - 1.6f, Y1 - .8f}}, .13f, z, edge);
        m.ribbon({{X0 + .5f, Y0 + .8f}, {X1 - 1.6f, Y0 + .8f}}, .13f, z, edge);
        Outline safe;
        for (int i = 0; i <= 16; i++)
            safe.push_back(pos(length_ + .55f, lerpf(-.31f, .32f, i / 16.f)));
        m.ribbon(safe, .13f, z, edge);
        const Vec2 cones[] = {{cx - 3.4f, 5.9f}, {cx + 3.3f, 5.2f}, {cx + 4.6f, -4.6f}};
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("cone", i));
            cone({cones[i].x, cones[i].y, skinZ}, r.range(0, 1.5f));
        }
        // Asphalt shoulder feathering into turf.
        Vec2 c{(X0 + X1) * .5f, (Y0 + Y1) * .5f}, half{(X1 - X0) * .5f + 1.7f, (Y1 - Y0) * .5f + 1.7f};
        auto rim = bed(
            group("Shoulder", apron, at(c.x, c.y, 0)), .062f, mat_id(B::AsphaltWeathered),
            [&](float t) {
                float x = std::abs(std::cos(t)) / half.x, y = std::abs(std::sin(t)) / half.y;
                return std::pow(std::pow(x, 16.f) + std::pow(y, 16.f), -1 / 16.f);
            },
            360);
        verge(rim, 16, 14, .22f);
        for (int i = 0; i < 700; i++) {
            Rng r(seed.child("grit", i));
            float x = r.range(X0, X1), y = r.range(Y0, Y1);
            stone(r, {x, y, skinZ}, .003f, .009f);
        }
        flatten({(X0 + X1) * .5f, (Y0 + Y1) * .5f, -.02f}, {half.x + .7f, half.y + .7f}, 5);
        turf(56, 34, 3.6f);
    }

    void build() {
        const float wa = 2.05f, wb = 2.4f, wc = 2.75f;
        float reach = cabS - 1.7f;
        std::array<Vec4, 3> run{Vec4{2.0f, reach * .43f, wa, 2.42f},
                                {reach * .36f, reach * .7f, wb, 2.72f},
                                {reach * .62f, reach + .1f, wc, 3.02f}};
        terminalEnd();
        for (int i = 0; i < 3; i++)
            tunnel(i, run[i].x, run[i].y, run[i].z, run[i].w);
        powerTray(run);
        bogie(wc);
        aircraftCab();
        serviceStair(wc);
        groundUnits(wc);
        // Gate number boxes on the outer tunnel, both elevations.
        auto s = group("Gate sign", sign, station(0));
        std::string gate = params.get_string("gate", "B12");
        for (float e : {-1.f, 1.f}) {
            float at_ = columnS - 1.35f, y = wc * .5f;
            auto f = s.to(e > 0 ? Mat4::from_basis(-X, Z, Y, {at_, y + .045f, 1.72f})
                                : Mat4::from_basis(X, Z, -Y, {at_, -y - .045f, 1.72f}));
            f.box({0, 0, .02f}, {1.75f, 1.05f, .1f}, accent, .02f);
            lettering(f.off(0, 0, .07f), gate, .68f, ceiling, .012f);
        }
        stand();
        close(31000 + 2380 * (3.4 * 1.8 + .28 * 15 * (length_ + 5.6)));
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "passenger_jetway_boarding_bridge";
    out.category = "structure.aviation";
    Bridge b{{{out, seed, env, params}}};
    b.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("passenger_jetway_boarding_bridge", "structure.aviation",
                    "Apron-drive passenger boarding bridge with glazed rotunda, three telescoping tunnels, "
                    "drive bogie and canopied cab",
                    generate_asset)
