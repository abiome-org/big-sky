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

struct Hangar : Signed {
    float W = clampf(params.get_float("width", 36), 24, 60),
          L = clampf(params.get_float("length", 28), 18, 60);
    float crown = clampf(params.get_float("height", 11), 8.5f, 18), eave = crown - 3.05f * W / 36;
    float open = saturate(params.get_float("door_open", .74f));
    bool leanTo = params.get_float("lean_to", 1) > .5f;
    float hx = W * .5f, hy = L * .5f, rise = crown - eave, radius = (hx * hx + rise * rise) / (2 * rise);
    float head = eave - .75f, floorZ = .12f;
    int frames = std::max(5, int(std::round(L / 4)) + 1);
    static constexpr float wing = 6.4f, apronD = 12.4f;

    PartId base = asset.register_part("Grade beams and footings", "building.foundation");
    PartId floor = asset.register_part("Epoxy hangar floor", "building.floor");
    PartId frame = asset.register_part("Columns and bowstring trusses", "structure.steel");
    PartId wall = asset.register_part("Ribbed wall sheeting", "building.wall");
    PartId roof = asset.register_part("Standing-seam arched roof", "building.roof");
    PartId light = asset.register_part("Translucent roof panels", "building.skylight");
    PartId liner = asset.register_part("Vinyl-faced insulation", "building.interior");
    PartId trim = asset.register_part("Flashings and gutters", "building.drainage");
    PartId doors = asset.register_part("Rolling hangar door leaves", "building.door");
    PartId track = asset.register_part("Floor rails and head guides", "building.door_track");
    PartId glass = asset.register_part("Vision panels and windows", "building.glass");
    PartId office = asset.register_part("Office and shop lean-to", "building.wall");
    PartId plant = asset.register_part("Ventilators and condensers", "building.hvac");
    PartId shopfit = asset.register_part("Maintenance equipment", "building.interior");
    PartId lamp = asset.register_part("High-bay and wall lights", "infrastructure.light");
    PartId sign = asset.register_part("Hangar number", "building.signage");
    PartId apron = asset.register_part("Concrete ramp apron", "ground.pavement");
    PartId mark = asset.register_part("Apron markings", "ground.marking");
    PartId gravel = asset.register_part("Gravel margin", "ground.gravel");
    PartId grass = asset.register_part("Rough grass", "vegetation.grass");

    Vec3 tone = clamp(Vec3{params.get_float("wall_r", .5f), params.get_float("wall_g", .505f),
                           params.get_float("wall_b", .485f)},
                      0, .8f);
    MaterialId skin = paint("siding_light_grey", tone, tone.x * 1.08f, .48f);
    MaterialId band = paint("siding_ramp_blue", {.035f, .085f, .17f}, .17f, .46f);
    MaterialId galv = finish("galvalume_seam_roof", B::GalvanizedSteel, {.41f, .425f, .43f}, .36f,
                             .45f + .12f * wear, D::CorrugatedMetal, .04f, .55f);
    MaterialId zinc = mat_id(B::GalvanizedSteel);
    MaterialId rust = mat_id(B::RustedSteel);
    MaterialId primer = paint("frame_primer_grey", {.33f, .335f, .32f}, .37f, .55f);
    MaterialId door = paint("door_white", {.56f, .56f, .53f}, .6f, .47f);
    MaterialId vinyl =
        finish("insulation_facing", B::StandingSeamSteel, {.62f, .62f, .59f}, .64f, .6f, D::LimeMortar, .02f);
    MaterialId grey = paint("equipment_grey", {.24f, .25f, .255f}, .27f);
    MaterialId white = paint("equipment_white", {.61f, .61f, .58f}, .65f);
    MaterialId yellow = paint("safety_yellow", {.68f, .39f, .02f}, .62f);
    MaterialId red = paint("tool_red", {.36f, .022f, .016f}, .42f, .35f);
    MaterialId poured =
        finish("poured_footing", B::CastConcrete, {.28f, .265f, .23f}, .31f, .86f, D::LimeMortar, .1f);
    MaterialId slab =
        finish("ramp_concrete", B::WeatheredConcrete, {.29f, .275f, .24f}, .33f, .84f, D::AsphaltPaving, .1f);
    MaterialId joint = finish("joint_sealant", B::DarkInterior, {.055f, .052f, .046f}, .075f, .9f, D::None);
    MaterialId black = finish("shadow_black", B::DarkInterior, {.02f, .019f, .018f}, .027f, .85f, D::None);
    MaterialId epoxy = coated();
    MaterialId window = tinted("vision_glass", {.5f, .6f, .6f}, .45f, 1.6f);
    MaterialId opal = translucent();
    MaterialId stripe = finish("road_paint", B::AsphaltWeathered, {.62f, .36f, .02f}, .56f, .7f, D::None, 0);
    MaterialId edge =
        finish("edge_paint", B::AsphaltWeathered, {.035f, .034f, .032f}, .05f, .75f, D::None, 0);
    MaterialId stoneBed = mat_id(B::GravelRoad);

    MaterialId coated() {
        auto id = finish("epoxy_floor", B::CastConcrete, {.4f, .405f, .39f}, .43f, .3f, D::LimeMortar, .012f);
        auto m = asset.custom_materials.get(id);
        m.coat_weight = .55f;
        m.coat_roughness = .09f;
        return asset.custom_materials.set_material(m);
    }
    MaterialId translucent() {
        // Glass-fibre laminate scatters on both sides, unlike clear glazing.
        auto id = finish("fiberglass_daylight", B::StandingSeamSteel, {.4f, .42f, .36f}, .42f, .4f,
                         D::LimeMortar, .02f);
        auto m = asset.custom_materials.get(id);
        m.mat_class = MaterialClass::ThinFoliage;
        m.transmittance = Spectrum12::from_rgb_and_nir({.36f, .4f, .33f}, .36f);
        m.density_kg_m3 = 1450;
        return asset.custom_materials.set_material(m);
    }

    float arch(float x) const { return crown - radius + std::sqrt(std::max(0.f, radius * radius - x * x)); }

    // Trapezoidal ribs at 300 mm, one sheet per 900 mm of cover width.
    template <class F> void cladding(Pen f, float x0, float x1, float z0, F top, MaterialId id, Seed key) {
        int sheets = std::max(1, int(std::round((x1 - x0) / .9f)));
        float w = (x1 - x0) / sheets, p = w / 3;
        const float at[] = {0, .3f, .345f, .52f, .565f, .99f}, up[] = {0, 0, .032f, .032f, 0, 0};
        for (int i = 0; i < sheets; i++) {
            Rng r(key.child("sheet", i));
            float tint = r.range(-.16f, .14f), lap = r.range(0, .003f);
            f.sheet(
                18, 9, id,
                [&](float u, float v, SurfaceAttrs& s) {
                    int k = int(std::round(u * 18));
                    float x = x1 - i * w - (k / 6 + (k == 18 ? 0.f : at[k % 6])) * p;
                    float hi = top(x), z = lerpf(z0, hi, v);
                    float run = fbm(phase + Vec3{x * 6, z * .3f, f.xf.m[7]}, 3);
                    float splash = std::exp(-(z - z0) * 1.7f);
                    s.color_jitter = clampf(-wear * (.5f * smoothstep(.08f, .5f, run) + .5f * splash), -1, 1);
                    s.wear = .45f * wear * (smoothstep(.12f, .5f, run) + splash);
                    return Vec3{x, (k == 18 ? 0.f : up[k % 6]) + lap, z};
                },
                tint);
        }
    }

    void shell() {
        auto w = group("Wall sheeting", wall);
        auto t = group("Flashings", trim);
        for (int s = 0; s < 4; s++) {
            if (s == 1) continue;
            float a = s * kHalfPi, half = s % 2 ? hx : hy, out = s % 2 ? hy : hx;
            auto f = w.facing(a, polar(a, out));
            auto top = [&](float x) { return s % 2 ? arch(x) - .05f : eave; };
            float knee = 1.1f;
            f.as(base).box({0, -.14f, -.2f}, {2 * half + .1f, .34f, 1.f}, poured, .012f);
            cladding(f, -half, half, .3f, [&](float) { return knee; }, band, seed.child("knee", s));
            cladding(f, -half, half, knee + .03f, top, skin, seed.child("wall", s));
            t.facing(a, polar(a, out)).box({0, .03f, knee + .015f}, {2 * half, .07f, .06f}, door, .004f);
            // Inner lining on girts.
            f.as(liner).quad({-half, -.16f, .3f}, {half, -.16f, .3f}, {half, -.16f, eave - .05f},
                             {-half, -.16f, eave - .05f}, vinyl);
            for (float z = 1.7f; z < eave; z += 1.55f)
                f.as(frame).box({0, -.24f, z}, {2 * half, .1f, .2f}, primer);
        }
        // Corner flashings.
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                t.box({x * (hx + .02f), y * (hy + .01f), .3f + (eave - .3f) * .5f}, {.2f, .2f, eave - .3f},
                      band, .012f);
        // Rear gable: exhaust louvers, service door and wall packs.
        auto b = w.facing(-kHalfPi, {0, -hy, 0});
        // The arched infill behind the rear wall lining.
        for (int i = 0; i < 24; i++) {
            float x0 = lerpf(-hx, hx, i / 24.f), x1 = lerpf(-hx, hx, (i + 1) / 24.f);
            for (float y : {.16f, L - .35f})
                b.as(liner).quad({x0, -y, y < 1 ? eave - .05f : head}, {x1, -y, y < 1 ? eave - .05f : head},
                                 {x1, -y, arch(x1) - .15f}, {x0, -y, arch(x0) - .15f}, vinyl);
        }
        for (float x : {-hx * .55f, hx * .55f})
            louver(b.as(plant).off(x, .05f, eave - 1.2f), 2.2f, 1.5f);
        personnel(b.off(-hx * .28f, .03f, 0));
        personnel(b.off(hx * .8f, .03f, 0));
        // Clerestory ribbon along the open side wall.
        auto side = w.facing(kPi, {-hx, 0, 0});
        for (int i = 0; i < frames - 1; i++) {
            float y = lerpf(-hy, hy, (i + .5f) / (frames - 1)), ww = L / (frames - 1) - .9f;
            side.as(trim).box({y, .03f, 4.7f}, {ww + .14f, .11f, 1.24f}, band, .006f);
            side.as(glass).box({y, .075f, 4.7f}, {ww, .02f, 1.1f}, black);
            side.as(glass).quad({y + ww * .5f, .094f, 4.15f}, {y - ww * .5f, .094f, 4.15f},
                                {y - ww * .5f, .094f, 5.25f}, {y + ww * .5f, .094f, 5.25f}, window);
            for (float e : {-.5f, -.167f, .167f, .5f})
                side.as(trim).box({y + e * (ww - .04f), .1f, 4.7f}, {.05f, .05f, 1.1f}, door, .003f);
            for (float z : {4.17f, 5.23f})
                side.as(trim).box({y, .1f, z}, {ww, .05f, .05f}, door, .003f);
        }
        personnel(side.off(hy * .72f, .03f, 0));
    }
    void personnel(Pen f) {
        f.as(doors).box({0, .02f, 1.2f}, {1.18f, .14f, 2.26f}, band, .006f);
        f.as(doors).box({0, .07f, 1.18f}, {.98f, .08f, 2.1f}, door, .006f);
        f.as(glass).box({.0f, .112f, 1.72f}, {.5f, .008f, .5f}, black);
        f.as(doors).rod({.38f, .15f, 1.15f}, {.25f, .15f, 1.15f}, .012f, zinc, 8);
        f.as(base).box({0, .72f, -.05f}, {1.7f, 1.4f, .32f}, poured, .015f);
        f.as(lamp).box({0, .14f, 2.62f}, {.3f, .22f, .16f}, grey, .025f);
    }
    void louver(Pen f, float w, float h) {
        f.box({0, .01f, 0}, {w, .04f, h}, black);
        for (float s : {-1.f, 1.f}) {
            f.box({s * w * .5f, .05f, 0}, {.07f, .13f, h + .07f}, door, .005f);
            f.box({0, .05f, s * h * .5f}, {w, .13f, .07f}, door, .005f);
        }
        for (int i = 0; i < int(h / .1f); i++)
            f.to(at(0, .06f, -h * .5f + .06f + i * .1f) * Mat4::rotation_x(-.7f))
                .box({}, {w - .06f, .11f, .006f}, grey);
    }

    void roofing() {
        auto r = group("Arched roof", roof);
        auto s = group("Roof lining", liner);
        auto t = group("Roof trim", trim);
        const float over = .35f, half = std::asin((hx + over) / radius);
        int strips = int(std::round((L + 2 * over) / .46f));
        float w = (L + 2 * over) / strips;
        const float px[] = {0, .012f, .03f, .5f, .925f, .943f, .955f, .985f, 1},
                    pz[] = {.045f, .045f, 0, 0, 0, 0, .045f, .045f, .045f};
        const float cuts[] = {0, .24f, .4f, .6f, .76f, 1};
        auto point = [&](float a, float y, float lift) {
            float R = radius + lift;
            return Vec3{R * std::sin(a), y, crown - radius + R * std::cos(a)};
        };
        for (int i = 0; i < strips; i++) {
            float y0 = -hy - over + i * w;
            Rng q(seed.child("pan", i));
            float tint = q.range(-.2f, .2f), camber = q.range(-.004f, .004f);
            bool day = i % 9 == 4;
            for (int k = 0; k < 5; k++) {
                bool clear = day && (k == 1 || k == 3);
                float a0 = lerpf(-half, half, cuts[k]), a1 = lerpf(-half, half, cuts[k + 1]);
                int n = std::max(3, int((a1 - a0) * radius / 1.2f));
                (clear ? r.as(light) : r)
                    .sheet(
                        8, n, clear ? opal : galv,
                        [&](float u, float v, SurfaceAttrs& at) {
                            int j = int(std::round(u * 8));
                            // Strip runs along the arc, so the pan crosses in -Y.
                            float a = lerpf(a0, a1, v), y = y0 + (1 - px[j]) * w;
                            float d = std::abs(a) / half,
                                  run = fbm(phase + Vec3{y * 4.5f, a * radius * .16f, 0}, 3);
                            at.color_jitter = clampf(
                                .4f * fbm(phase + Vec3{y * .5f, a * 9, 3}, 3) -
                                    wear * (.55f * smoothstep(.02f, .45f, run) + .3f * std::pow(d, 4.f)),
                                -1, 1);
                            at.wear = wear * (.45f * smoothstep(.05f, .5f, run) + .25f * std::pow(d, 6.f));
                            return point(a, y, pz[j] + (j == 3 ? camber : 0));
                        },
                        tint);
                if (!clear)
                    s.sheet(1, n, vinyl, [&](float u, float v, SurfaceAttrs&) {
                        return point(lerpf(a0, a1, v), y0 + u * w, -.14f);
                    });
            }
        }
        // Eave gutters and leaders.
        for (float e : {-1.f, 1.f}) {
            float x = e * (hx + .3f), z = eave - .2f;
            t.box({x, 0, z - .1f}, {.2f, L + .7f, .02f}, door);
            t.box({x + e * .1f, 0, z}, {.015f, L + .7f, .2f}, door, .003f);
            t.box({x - e * .1f, 0, z}, {.015f, L + .7f, .22f}, door, .003f);
            t.box({e * (hx + .16f), 0, eave + .02f}, {.42f, L + .7f, .03f}, door);
            for (int i = 0; i < 5; i++) {
                float y = lerpf(-hy + .4f, hy - .4f, i / 4.f);
                bool covered = leanTo && e > 0 && y < hy - 1.2f;
                float foot = covered ? 4.5f : .32f;
                t.box({e * (hx + .11f), y, (z + foot) * .5f}, {.12f, .1f, z - foot}, door, .01f);
                if (covered) continue;
                t.bar({e * (hx + .11f), y, .36f}, {e * (hx + .4f), y, .22f}, .12f, .1f, door);
                g_splash({e * (hx + .62f), y, .02f}, t);
            }
        }
        // Rake flashing follows both gable arcs.
        for (float y : {-hy - over, hy + over})
            for (int i = 0; i < 40; i++) {
                float a0 = lerpf(-half, half, i / 40.f), a1 = lerpf(-half, half, (i + 1) / 40.f);
                t.bar(point(a0, y, -.06f), point(a1, y, -.06f), .05f, .3f, band,
                      point(a0, 0, 1) - point(a0, 0, 0));
                t.bar(point(a0, y + (y > 0 ? -.1f : .1f), .055f), point(a1, y + (y > 0 ? -.1f : .1f), .055f),
                      .24f, .02f, band, point(a0, 0, 1) - point(a0, 0, 0));
            }
        // Gravity ventilators along the crown, one curb per other bay.
        auto v = group("Roof ventilators", plant);
        for (int i = 0; i < frames - 1; i++) {
            Rng q(seed.child("vent", i));
            if (q.chance(.6f * env.wind_damage)) continue;
            auto c = v.off(0, lerpf(-hy, hy, (i + .5f) / (frames - 1)), crown);
            c.box({0, 0, .1f}, {1.1f, 1.1f, .3f}, galv, .01f);
            c.drum(.42f, .42f, .24f, .62f, zinc, 32);
            c.drum(.72f, .72f, .58f, .7f, galv, 36);
            c.drum(.72f, .2f, .7f, .92f, galv, 36);
        }
        for (float x : {-hx * .5f, hx * .5f})
            for (float y : {-hy * .45f, hy * .35f}) {
                auto c = v.off(x, y, arch(x));
                c.box({0, 0, .12f}, {.7f, .7f, .4f}, galv, .01f);
                c.drum(.16f, .16f, .3f, 1.0f, zinc, 20);
                c.drum(.3f, .05f, 1.02f, 1.2f, zinc, 20);
            }
    }
    void g_splash(Vec3 p, Pen t) { t.as(base).box(p, {.75f, .4f, .1f}, poured, .015f); }

    void structure() {
        Prototype p;
        p.name = "Bowstring truss with columns";
        Pen t{p.meshes.emplace_back(), frame};
        const float bottom = eave - .42f, lip = hx - .55f;
        auto top = [&](float x) { return Vec3{x, 0, arch(x) - .3f}; };
        const int panels = 16;
        for (int i = 0; i < panels; i++) {
            float x0 = lerpf(-lip, lip, float(i) / panels), x1 = lerpf(-lip, lip, float(i + 1) / panels),
                  m = (x0 + x1) * .5f;
            t.girder(top(x0), top(x1), .2f, .22f, primer);
            for (float y : {-.055f, .055f}) {
                t.bar({x0, y, bottom}, {x1, y, bottom}, .012f, .12f, primer);
                t.bar({x0, y * 2.2f, bottom + .055f}, {x1, y * 2.2f, bottom + .055f}, .1f, .012f, primer);
            }
            if (i) t.bar({x0, 0, bottom}, top(x0), .08f, .08f, primer, X);
            t.bar({i < panels / 2 ? x1 : x0, 0, bottom}, top(i < panels / 2 ? x0 : x1), .07f, .07f, primer,
                  X);
            t.box({m > 0 ? x0 : x1, 0, bottom + .03f}, {.42f, .014f, .34f}, primer);
        }
        for (float e : {-1.f, 1.f}) {
            float x = e * (hx - .5f);
            t.girder({x, 0, floorZ}, {x, 0, arch(x) - .2f}, .24f, .42f, primer, X);
            t.box({x, 0, floorZ + .02f}, {.55f, .4f, .04f}, primer);
            t.bar({x - e * .15f, 0, bottom - 1.3f}, {x - e * 1.7f, 0, bottom}, .12f, .12f, primer, X);
        }
        size_t truss = repeat(std::move(p));
        for (int i = 0; i < frames; i++)
            groups[truss].add(at(0, lerpf(-hy + .5f, hy - .6f, float(i) / (frames - 1)), 0));
        auto s = group("Purlins and bracing", frame);
        for (int i = 0; i <= 14; i++) {
            float x = lerpf(-hx + .9f, hx - .9f, i / 14.f);
            s.bar({x, -hy + .2f, arch(x) - .22f}, {x, hy - .4f, arch(x) - .22f}, .07f, .16f, primer);
        }
        for (float x : {-hx * .5f, 0.f, hx * .5f})
            s.bar({x, -hy + .5f, bottom + .06f}, {x, hy - .6f, bottom + .06f}, .08f, .08f, primer);
        // High-bay fittings hung from the bottom chords.
        Prototype h;
        h.name = "High-bay fitting";
        Pen b{h.meshes.emplace_back(), lamp};
        b.rod({0, 0, .1f}, {0, 0, .75f}, .008f, zinc, 6);
        b.box({0, 0, .06f}, {1.2f, .36f, .09f}, grey, .015f);
        b.box({0, 0, .008f}, {1.12f, .3f, .02f}, vinyl, .003f);
        size_t bayLight = repeat(std::move(h));
        for (int i = 0; i < frames - 1; i++)
            for (int k = -2; k <= 2; k++)
                groups[bayLight].add(
                    at(k * hx * .36f, lerpf(-hy, hy, (i + .5f) / (frames - 1)), bottom - .65f));
    }

    void frontage() {
        auto w = group("Front gable", wall).facing(kHalfPi, {0, hy, 0});
        const float jamb = hx - 1.7f;
        cladding(w, -hx, hx, head + .25f, [&](float x) { return arch(x) - .05f; }, skin, seed.child("gable"));
        for (float e : {-1.f, 1.f}) {
            float a = e > 0 ? jamb : -hx, b = e > 0 ? hx : -jamb;
            cladding(w, a, b, .3f, [&](float) { return head + .3f; }, skin, seed.child("jamb", e > 0));
            w.as(base).box({(a + b) * .5f, -.14f, -.2f}, {b - a, .34f, 1}, poured, .012f);
            w.as(frame).box({e * jamb, -.1f, head * .5f}, {.3f, .44f, head}, band, .012f);
            w.as(lamp).box({e * (hx - .8f), .22f, head - .5f}, {.5f, .4f, .16f}, grey, .03f);
            w.as(lamp).box({e * (hx - .8f), .22f, head - .59f}, {.42f, .32f, .02f}, white);
        }
        // Boxed header carries three top guides clear of the wall line.
        auto h = w.as(track);
        h.box({0, .62f, head + .24f}, {W - 1.4f, 1.24f, .06f}, band, .01f);
        h.box({0, 1.24f, head + .02f}, {W - 1.4f, .05f, .5f}, band, .01f);
        for (float e : {-1.f, 1.f})
            h.box({e * (hx - .72f), .62f, head + .02f}, {.05f, 1.24f, .5f}, band, .008f);
        for (int k = 0; k < 4; k++)
            h.box({0, .13f + k * .34f, head + .06f}, {W - 1.5f, .02f, .3f}, primer);
        for (int i = 0; i <= 12; i++) {
            float x = lerpf(-hx + 1, hx - 1, i / 12.f);
            h.bar({x, .03f, head + 1.0f}, {x, 1.15f, head + .29f}, .06f, .06f, primer, X);
        }
        const int leaves = 3;
        float lw = jamb / leaves + .16f;
        for (int e : {-1, 1})
            for (int k = 0; k < leaves; k++) {
                float shut = (k + .5f) * jamb / leaves, stack = jamb - lw * .5f;
                Rng r(seed.child("leaf", (e + 1) * 8 + k));
                float x = e * (lerpf(shut, stack, open) + r.range(-.05f, .05f)), y = .3f + .34f * k;
                leaf(w.as(doors).off(x, y, floorZ), lw, head - floorZ - .06f,
                     seed.child("skin", (e + 1) * 8 + k), k == 1 && e > 0);
            }
        // Channel letters over the door.
        std::string label = params.get_string("label", "HANGAR 4");
        lettering(w.as(sign).to(Mat4::from_basis(-X, Z, Y, {0, .035f, head + .5f + (crown - head) * .47f})),
                  label, .98f, band, .09f);
    }

    void leaf(Pen f, float w, float h, Seed key, bool wicket) {
        // Welded tube frame, one ribbed skin and a glazed band at eye level of a tall crew stand.
        f.box({0, -.03f, h * .5f}, {w - .1f, .02f, h - .1f}, vinyl);
        const float z0 = 3.0f, z1 = 4.05f;
        cladding(
            f.off(0, .06f, 0), -w * .5f + .06f, w * .5f - .06f, .34f, [&](float) { return z0; }, door,
            key.child("low"));
        cladding(
            f.off(0, .06f, 0), -w * .5f + .06f, w * .5f - .06f, z1, [&](float) { return h - .08f; }, door,
            key.child("high"));
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w * .5f - .06f), 0, h * .5f}, {.12f, .24f, h}, band, .008f);
            f.box({s * (w * .5f + .012f), 0, h * .5f}, {.03f, .12f, h - .1f}, black);
        }
        for (float z : {.2f, z0, z1, h - .06f})
            f.box({0, 0, z}, {w, .24f, z < 1 ? .32f : .12f}, band, .008f);
        int lites = 4;
        float lw = (w - .24f) / lites;
        for (int i = 0; i < lites; i++) {
            float x = (i + .5f - lites * .5f) * lw;
            f.as(glass).quad({x + lw * .5f - .04f, .05f, z0 + .07f}, {x - lw * .5f + .04f, .05f, z0 + .07f},
                             {x - lw * .5f + .04f, .05f, z1 - .07f}, {x + lw * .5f - .04f, .05f, z1 - .07f},
                             window);
            f.box({x + lw * .5f, .03f, (z0 + z1) * .5f}, {.07f, .1f, z1 - z0}, band, .004f);
            f.box({x, -.045f, (z0 + z1) * .5f}, {lw - .1f, .006f, z1 - z0 - .1f}, grey);
        }
        for (float s : {-1.f, 1.f}) {
            // Wheel truck riding the floor rail.
            f.as(track).box({s * w * .33f, .125f, .15f}, {.62f, .03f, .22f}, yellow, .006f);
            f.as(track).rod({s * w * .33f - .14f, -.05f, .04f}, {s * w * .33f - .14f, .05f, .04f}, .1f, zinc,
                            20);
            f.as(track).rod({s * w * .33f + .14f, -.05f, .04f}, {s * w * .33f + .14f, .05f, .04f}, .1f, zinc,
                            20);
        }
        f.rod({w * .5f - .3f, .16f, 1.0f}, {w * .5f - .3f, .16f, 1.7f}, .018f, zinc, 10);
        if (!wicket) return;
        f.box({-.6f, .105f, 1.42f}, {1.12f, .05f, 2.2f}, band, .006f);
        f.box({-.6f, .125f, 1.41f}, {.96f, .05f, 2.06f}, door, .006f);
        f.rod({-.24f, .19f, 1.35f}, {-.36f, .19f, 1.35f}, .012f, zinc, 8);
    }

    void interior() {
        auto f = group("Hangar floor", floor);
        f.as(base).box({0, .35f, -.17f}, {W - .6f, L + .7f, .5f}, poured);
        f.sheet(90, 70, epoxy, [&](float u, float v, SurfaceAttrs& a) {
            Vec3 q{(u - .5f) * (W - .62f), lerpf(-hy + .3f, hy + .08f, v), floorZ + .001f};
            float s = fbm(phase + q * .5f, 3),
                  scuff = smoothstep(.1f, .5f, fbm(phase + q * Vec3{.5f, 2.4f, 1}, 3));
            a.color_jitter = clampf(.25f * s - .4f * wear * scuff, -1, 1);
            a.wear = .25f * wear * scuff;
            return q;
        });
        auto m = f.as(mark);
        float z = floorZ + .004f;
        m.ribbon({{0, hy}, {0, -hy * .35f}}, .15f, z, yellow);
        m.ribbon({{-1.2f, -hy * .35f}, {1.2f, -hy * .35f}}, .15f, z, yellow);
        m.ribbon({{-hx + 2.3f, hy - .8f},
                  {-hx + 2.3f, -hy + 2.6f},
                  {hx - 2.3f, -hy + 2.6f},
                  {hx - 2.3f, hy - .8f}},
                 .1f, z, yellow);
        // Tool chests, benches and drums along the back wall.
        auto b = group("Maintenance equipment", shopfit, at(0, -hy + 1.1f, floorZ));
        for (int i = 0; i < 9; i++) {
            Rng r(seed.child("bench", i));
            float x = lerpf(-hx + 2.6f, hx - 2.6f, i / 8.f), nudge = r.range(-.15f, .15f);
            auto c = b.off(x + nudge, 0, 0);
            if (i % 3 == 0) {
                c.box({0, 0, .55f}, {1.3f, .6f, .9f}, red, .02f);
                c.box({0, -.02f, 1.25f}, {1.24f, .5f, .5f}, red, .02f);
                for (int k = 0; k < 6; k++)
                    c.box({0, .305f, .2f + k * .14f}, {1.2f, .015f, .012f}, zinc);
            } else if (i % 3 == 1) {
                c.box({0, 0, .92f}, {2.4f, .75f, .06f}, grey, .008f);
                for (float s : {-1.f, 1.f})
                    c.box({s * 1.1f, 0, .45f}, {.08f, .7f, .9f}, primer);
                c.box({0, -.3f, 1.6f}, {2.4f, .04f, 1.2f}, grey);
                c.box({.5f, .05f, 1.05f}, {.4f, .3f, .2f}, band, .02f);
            } else
                for (float s : {-.35f, .35f})
                    c.off(s, 0, 0).drum(.29f, .29f, 0, .88f, s > 0 ? band : yellow, 24);
        }
        // Rolling dock stand and a tow tractor parked to one side.
        auto d = group("Dock stand", shopfit, at(-hx * .56f, 1.5f, floorZ) * Mat4::rotation_z(.35f));
        flight(d, {1.9f, 0, .1f}, {0, 0, 2.6f}, .8f, yellow, yellow);
        d.box({-.7f, 0, 2.58f}, {1.4f, .9f, .05f}, zinc);
        railing(d, {{0, .43f, 2.6f}, {-1.38f, .43f, 2.6f}, {-1.38f, -.43f, 2.6f}, {0, -.43f, 2.6f}}, yellow);
        for (float x : {-1.3f, -.1f})
            for (float y : {-.42f, .42f})
                d.rod({x, y, .12f}, {x, y, 2.58f}, .03f, yellow, 10);
        for (float y : {-.42f, .42f}) {
            d.bar({-1.3f, y, .16f}, {1.9f, y, .16f}, .06f, .08f, yellow);
            d.rod({-1.3f, y, .3f}, {-.1f, y, 2.4f}, .018f, yellow, 8);
            for (float x : {-1.2f, 1.8f})
                d.rod({x, y - .03f, .09f}, {x, y + .03f, .09f}, .09f, black, 16);
        }
        tug(group("Tow tractor", shopfit, at(hx * .5f, 3.4f, floorZ) * Mat4::rotation_z(1.9f)));
    }

    void tug(Pen t) {
        t.box({0, 0, .55f}, {2.7f, 1.35f, .5f}, yellow, .05f);
        t.box({.75f, 0, .86f}, {1.1f, 1.25f, .22f}, yellow, .06f);
        t.box({-.95f, 0, .84f}, {.7f, 1.25f, .16f}, yellow, .04f);
        t.box({-.25f, 0, .92f}, {.45f, 1, .1f}, black, .03f);
        t.box({-.5f, 0, 1.18f}, {.1f, 1, .5f}, black, .03f);
        t.rod({.28f, .3f, .95f}, {.08f, .3f, 1.25f}, .02f, black, 8);
        for (float s : {-1.f, 1.f}) {
            t.box({0, s * .68f, .4f}, {1.1f, .05f, .12f}, black);
            for (float x : {-.85f, .85f}) {
                t.rod({x, s * .48f, .32f}, {x, s * .74f, .32f}, .32f, black, 28);
                t.rod({x, s * .73f, .32f}, {x, s * .755f, .32f}, .17f, white, 20);
            }
            t.box({1.36f, s * .45f, .68f}, {.03f, .2f, .12f}, white, .01f);
        }
        t.box({1.4f, 0, .4f}, {.12f, 1.3f, .16f}, black, .02f);
        t.rod({-1.42f, 0, .3f}, {-1.42f, 0, .55f}, .03f, zinc, 10);
    }

    // Shed-roofed offices and shops against the long wall.
    void annex() {
        if (!leanTo) return;
        const float x0 = hx + .06f, x1 = hx + wing, y0 = -hy + 1, y1 = hy - 1.6f, hi = 4.35f, lo = 3.35f;
        float cy = (y0 + y1) * .5f, len = y1 - y0;
        auto a = group("Office lean-to", office);
        a.as(base).box({(x0 + x1) * .5f, cy, -.2f}, {x1 - x0 + .1f, len + .1f, .96f}, poured, .012f);
        a.box({(x0 + x1) * .5f, cy, 1.75f}, {x1 - x0 - .5f, len - .5f, 2.9f}, black);
        auto slope = [&](float x) { return lerpf(hi, lo, (x - x0) / (x1 - x0)); };
        auto f = a.facing(0, {x1, cy, 0});
        const int bays = 7;
        float bw = len / bays;
        auto opening = [&](Pen p, float x, float w, bool isDoor) {
            float z0 = isDoor ? .3f : 1.15f, z1 = 2.42f;
            p.as(trim).box({x, .035f, (z0 + z1) * .5f}, {w + .16f, .14f, z1 - z0 + .16f}, band, .006f);
            p.as(glass).box({x, .09f, (z0 + z1) * .5f}, {w, .04f, z1 - z0}, black);
            p.as(glass).quad({x + w * .5f, .118f, z0}, {x - w * .5f, .118f, z0}, {x - w * .5f, .118f, z1},
                             {x + w * .5f, .118f, z1}, window);
            for (float s : {-.5f, 0.f, .5f})
                p.as(trim).box({x + s * (w - .04f), .13f, (z0 + z1) * .5f}, {.05f, .05f, z1 - z0}, door,
                               .003f);
            for (float z : {z0 + .025f, z1 - .025f})
                p.as(trim).box({x, .13f, z}, {w, .05f, .05f}, door, .003f);
            if (!isDoor) {
                p.as(trim).box({x, .1f, z0 - .1f}, {w + .24f, .2f, .05f}, door, .006f);
                return;
            }
            p.as(doors).rod({x - .08f, .2f, 1.05f}, {x - .08f, .2f, 1.5f}, .014f, zinc, 8);
            p.as(base).box({x, .95f, -.05f}, {w + .9f, 1.8f, .32f}, poured, .015f);
            p.as(trim).box({x, .75f, 2.78f}, {w + 1, 1.4f, .1f}, band, .012f);
            for (float s : {-1.f, 1.f})
                p.as(trim).rod({x + s * w * .5f, 1.3f, 2.83f}, {x + s * w * .5f, .1f, 3.2f}, .014f, zinc, 8);
        };
        cladding(f, -len * .5f, len * .5f, .3f, [&](float) { return lo; }, skin, seed.child("office"));
        for (int i = 0; i < bays; i++)
            opening(f, (i + .5f - bays * .5f) * bw, i == 4 ? 1.9f : 2.1f, i == 4);
        for (float e : {-1.f, 1.f}) {
            float an = e * kHalfPi;
            auto g = a.facing(an, {(x0 + x1) * .5f, e > 0 ? y1 : y0, 0});
            float half = (x1 - x0) * .5f, mid = (x0 + x1) * .5f;
            cladding(
                g, -half, half, .3f, [&](float x) { return slope(mid + (e > 0 ? x : -x)) - .02f; }, skin,
                seed.child("end", e > 0));
            if (e > 0)
                opening(g, -.4f, 2.4f, false);
            else
                personnel(g.off(.6f, .03f, 0));
        }
        // Roof pans fall away from the hangar wall.
        int pans = int((len + .5f) / .46f);
        float w = (len + .5f) / pans;
        for (int i = 0; i < pans; i++) {
            Rng q(seed.child("wingpan", i));
            float y = y0 - .25f + i * w, tint = q.range(-.2f, .2f);
            auto r = a.as(roof);
            r.sheet(
                6, 6, galv,
                [&](float u, float v, SurfaceAttrs& s) {
                    float x = lerpf(x0, x1 + .35f, v), bow = .003f * std::sin(u * kPi);
                    float run = fbm(phase + Vec3{(y + u * w) * 4.5f, x * .4f, 5}, 3);
                    s.color_jitter =
                        clampf(-wear * (.5f * smoothstep(0, .5f, run) + .4f * std::exp(-v * 9)), -1, 1);
                    s.wear = .4f * wear * smoothstep(.05f, .5f, run);
                    return Vec3{x, y + (1 - u) * w, slope(x) + .07f + bow};
                },
                tint);
            r.bar({x0, y, slope(x0) + .095f}, {x1 + .35f, y, slope(x1 + .35f) + .095f}, .024f, .05f, galv);
        }
        auto t = a.as(trim);
        t.box({x0 + .08f, cy, hi + .17f}, {.22f, len + .5f, .2f}, band, .01f);
        t.box({x1 + .37f, cy, slope(x1 + .35f) - .03f}, {.16f, len + .56f, .18f}, door, .01f);
        for (float e : {-1.f, 1.f}) {
            float y = e > 0 ? y1 + .26f : y0 - .26f;
            t.bar({x0, y, slope(x0) - .01f}, {x1 + .36f, y, slope(x1 + .36f) - .01f}, .05f, .24f, band);
            t.box({x1 + .09f, cy + e * (len * .5f - .2f), 1.65f}, {.1f, .12f, 3.1f}, door, .008f);
        }
        a.as(liner).box({(x0 + x1) * .5f, cy, 3.3f}, {x1 - x0 - .2f, len - .1f, .1f}, vinyl);
        auto c = a.as(plant);
        for (float y : {-3.f, 1.8f}) {
            float x = x0 + 2.6f, z = slope(x) + .1f;
            c.box({x, cy + y, z + .12f}, {1.7f, 1.4f, .3f}, black);
            c.box({x, cy + y, z + .72f}, {1.6f, 1.3f, .95f}, white, .02f);
            c.off(x, cy + y, z + 1.2f).ring(.46f, .05f, 0, .07f, grey, 36);
            c.off(x, cy + y, z + 1.2f).drum(.42f, .42f, 0, .02f, black, 36);
            for (int i = 0; i < 8; i++)
                c.off(x, cy + y, z + 1.26f).turn(i * kPi / 8).box({}, {.9f, .012f, .01f}, zinc);
            for (int i = 0; i < 12; i++)
                c.box({x + .81f, cy + y, z + .36f + i * .06f}, {.014f, 1.1f, .014f}, grey);
        }
        for (float y : {-6.2f, 5.6f})
            c.off(x0 + 3.8f, cy + y, slope(x0 + 3.8f)).drum(.07f, .07f, 0, .55f, zinc, 14);
    }

    void ramp() {
        auto a = group("Ramp apron", apron);
        const float y0 = hy + .36f, y1 = hy + apronD, x = hx + 1.6f;
        auto spill = [&](float px, float py) {
            float worn = fbm(phase + Vec3{px, py, 0} * .33f, 4), wheel = 0;
            for (float c : {-2.6f, 0.f, 2.6f})
                wheel +=
                    std::exp(-std::pow((px - c - .25f * fbm(phase + Vec3{py * .2f, c, 0}, 2)) / .32f, 2.f));
            float oil = smoothstep(.22f, .6f, fbm(phase + Vec3{px * .9f, py * .9f, 8}, 3)) *
                        std::exp(-std::abs(px) * .16f);
            float drip = std::exp(-(py - y0) * 1.1f);
            return Vec2{wear * (.55f * smoothstep(.1f, .55f, worn) + .4f * wheel + .9f * oil + .3f * drip),
                        env.moisture * .5f * smoothstep(.2f, .5f, worn)};
        };
        paving(a, {-x, y0 + 1.15f}, {x, y1}, 3.8f, .1f, slab, joint, spill);
        paving(a, {-x, y0}, {x, y0 + .98f}, 3.1f, .1f, slab, joint, spill);
        // Trench drain between the door rails and the ramp.
        auto t = a.as(track);
        t.box({0, y0 + 1.065f, .04f}, {2 * x - .1f, .17f, .1f}, black);
        for (int i = 0; i < int(2 * x / .062f); i++)
            t.box({-x + .06f + i * .062f, y0 + 1.065f, .094f}, {.024f, .17f, .02f}, mat_id(B::RustedSteel));
        for (float s : {-1.f, 1.f})
            t.box({0, y0 + 1.065f + s * .09f, .092f}, {2 * x - .1f, .025f, .026f}, zinc);
        for (int k = 0; k < 3; k++) {
            float y = hy + .3f + .34f * k;
            t.box({0, y, .108f}, {2 * hx - 1.6f, .1f, .012f}, black);
            t.box({0, y, .121f}, {2 * hx - 1.6f, .03f, .026f}, zinc);
        }
        // Taxi lead-in, black bordered for contrast on pale concrete.
        auto m = a.as(mark);
        float z = .1045f;
        m.ribbon({{0, y1 - .1f}, {0, y0 + 1.25f}}, .46f, z, edge);
        m.ribbon({{0, y1 - .1f}, {0, y0 + 1.25f}}, .16f, z + .002f, stripe);
        for (float s : {-1.f, 1.f}) {
            m.ribbon({{s * 8.1f, y0 + 2}, {s * 8.1f, y1 - .4f}}, .12f, z, stripe);
            m.ribbon({{s * 8.1f, y0 + 2}, {s * (hx - .4f), y0 + 2}}, .12f, z, stripe);
        }
        // Flush tie-down rings.
        for (float u : {-12.5f, -9.6f, 9.6f, 12.5f})
            for (float v : {5.2f, 9.4f}) {
                auto r = a.off(u, y0 + v, .1f);
                r.drum(.11f, .11f, 0, .004f, black, 20);
                r.ring(.12f, .02f, 0, .008f, zinc, 20);
                r.rod({-.07f, 0, .012f}, {.07f, 0, .012f}, .011f, rust, 8);
            }
        for (float s : {-1.f, 1.f})
            for (float e : {.6f, 1.5f})
                a.as(track).drumAt({s * (hx - e), hy + 1.75f, .1f}, .085f, 1.05f, yellow);
    }

    void site() {
        makeGround(gravel, grass);
        float x0 = -hx - 2.2f, x1 = hx + (leanTo ? wing + 2.6f : 2.2f), y0 = -hy - 2.1f,
              y1 = hy + apronD + .15f;
        Vec2 h{(x1 - x0) * .5f, (y1 - y0) * .5f}, c{(x1 + x0) * .5f, (y1 + y0) * .5f};
        auto g = group("Gravel margin", gravel, at(c.x, c.y, 0));
        auto rim = bed(
            g, .04f, stoneBed,
            [&](float t) {
                float x = std::abs(std::cos(t)) / h.x, y = std::abs(std::sin(t)) / h.y;
                return std::pow(std::pow(x, 14.f) + std::pow(y, 14.f), -1 / 14.f);
            },
            360);
        verge(rim, 16, 13);
        for (int i = 0; i < 4200; i++) {
            Rng r(seed.child("loose", i));
            float x = r.range(x0, x1), y = r.range(y0, y1);
            bool building = std::abs(x) < hx && std::abs(y) < hy + .3f,
                 ramp = std::abs(x) < hx + 1.7f && y > hy;
            bool shed = leanTo && x > 0 && x < hx + wing && y > -hy + 1 && y < hy - 1.5f;
            if (building || ramp || shed) continue;
            stone(r, {x, y, .035f}, .008f, .04f);
            if (i % 17 == 0) tuft(r, {x, y, .03f}, .6f);
        }
        auto p = group("Office walk", base);
        if (leanTo) p.box({hx + wing + 1.25f, .4f, -.06f}, {1.5f, L - 4, .28f}, poured, .015f);
        flatten({c.x, c.y, -.03f}, {h.x + 1, h.y + 1}, 7);
        turf(84, 70, crown * .5f);
    }

    void build() {
        makeGrating(zinc, shopfit);
        structure();
        shell();
        roofing();
        frontage();
        interior();
        annex();
        ramp();
        site();
        close(W * L * (52 + 2380 * .3) + 2 * (W + L) * crown * 14 + 2380 * .28 * (W + 3.2) * apronD);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "aircraft_steel_hangar";
    out.category = "building.aviation";
    Hangar h{{{out, seed, env, params}}};
    h.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aircraft_steel_hangar", "building.aviation",
                    "Clear-span bowstring hangar with arched standing-seam roof, multi-leaf rolling doors, "
                    "office lean-to and ramp",
                    generate_asset)
