#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

// Wall frames run along the elevation in x, out of the building in y and up in z.
struct Rig {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Rig local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Rig as(PartId id) const { return {mesh, id, frame}; }

    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part),
                    frame * Mat4::translation(p), tint);
    }
    void drum(float r0, float r1, float lo, float hi, MaterialId mat, int sides = 24, bool capped = true) const {
        append_mesh(mesh, geom_ops::make_cylinder(r0, r1, hi - lo, sides, 1, mat, part, capped),
                    frame * at(0, 0, lo));
    }
    Rig along(Vec3 a, Vec3 b) const {
        Basis f = Basis::from_normal(b - a);
        return local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 10) const {
        along(a, b).drum(r, r, 0, length(b - a), mat, sides);
    }
    // Width is horizontal, depth is measured in the vertical plane of the member.
    void beam(Vec3 a, Vec3 b, float width, float depth, MaterialId mat, float bevel = .003f,
              float tint = 0) const {
        Vec3 u = normalize(b - a);
        Vec3 side = std::abs(u.z) > .999f ? Y : normalize(cross(Z, u));
        local(Mat4::from_basis(u, side, cross(u, side), (a + b) * .5f))
            .box({}, {length(b - a), width, depth}, mat, bevel, tint);
    }
    // A single interface. ThinGlass already models both air boundaries.
    void pane(Vec3 p, float w, float h, float lean, MaterialId mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.positions = {{-w / 2, 0, -h / 2}, {-w / 2, 0, h / 2}, {w / 2, 0, h / 2}, {w / 2, 0, -h / 2}};
        m.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(mesh, m, frame * Mat4::translation(p) * Mat4::rotation_x(lean));
    }
};

struct Hole {
    float left, right, lo, hi;
};
using Height = std::function<float(float)>;

// Divide an elevation into the solid rectangles left between its openings.
template <class Emit>
void around(float u0, float u1, float base, const Height& top, const std::vector<Hole>& holes, Emit emit) {
    std::vector<float> cuts{u0, u1};
    for (auto& h : holes)
        for (float u : {h.left, h.right})
            if (u > u0 && u < u1) cuts.push_back(u);
    std::sort(cuts.begin(), cuts.end());
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        float a = cuts[i], b = cuts[i + 1], mid = (a + b) / 2, z = base;
        if (b - a < .002f) continue;
        std::vector<Hole> column;
        for (auto& h : holes)
            if (mid > h.left && mid < h.right) column.push_back(h);
        std::sort(column.begin(), column.end(), [](auto& p, auto& q) { return p.lo < q.lo; });
        for (auto& h : column) {
            if (h.lo > z + .002f) emit(a, b, z, Height([v = h.lo](float) { return v; }));
            z = std::max(z, h.hi);
        }
        if (top(mid) > z + .002f) emit(a, b, z, top);
    }
}

// Roll-formed agricultural panel: a tall drain rib and a low stiffener per pitch.
struct Rib {
    float pitch = .2286f, high = .019f, foot = .031f, crown = .010f, low = .004f, sheet = .9144f;
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& par;
    float wear;
    std::vector<InstanceGroup> stock;

    Site(AssetGeometry& o, Seed s, const EnvState& e, const AssetParams& p, const char* name)
        : out(blank(o)), seed(s), env(e), par(p), wear(saturate(.45f * e.age + .55f * e.weathering)) {
        out.asset_name = name;
        out.category = "building.agricultural";
        // Rigs refer to their mesh, so the list must not move while building.
        out.meshes.reserve(160);
        stock.reserve(160);
    }

    // Clears before the member materials register themselves.
    static AssetGeometry& blank(AssetGeometry& o) {
        o = {};
        return o;
    }
    float param(const char* key, float fallback, float lo, float hi) const {
        return clampf(par.get_float(key, fallback), lo, hi);
    }
    MaterialId finish(B from, const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      Vec3 stain = {.12f, .098f, .07f}) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.weathering_tint = stain;
        if (metal < .5f) m.anisotropy = 0;
        return out.custom_materials.register_material(m);
    }
    MaterialId film(const char* name, Vec3 rgb, float nir, Vec3 through, float through_nir, float rough) {
        auto m = out.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, through_nir);
        m.roughness = rough;
        return out.custom_materials.register_material(m);
    }
    PartId part(const char* name, const char* semantic) { return out.register_part(name, semantic); }
    Rig group(const char* name, PartId id, Mat4 xf = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, id, xf};
    }
    InstanceGroup& repeat(Prototype p) {
        auto& g = stock.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return g;
    }

    // Roof frame with x along the ridge, y up the fall line and z off the sheet.
    static Mat4 slope(Vec3 eave, Vec3 ridge, Vec3 along) {
        Vec3 up = normalize(ridge - eave), n = cross(along, up);
        if (n.z < 0) return Mat4::from_basis(-along, up, -n, eave);
        return Mat4::from_basis(along, up, n, eave);
    }

    // Sheets run up local y and corrugate toward z. Rib phase follows absolute x,
    // which keeps the flutes continuous above and below openings.
    void ribbed(Rig a, Seed key, float u0, float u1, const Height& lo, const Height& hi, MaterialId mat,
                Rib r = {}, float step = 1.1f, bool roof = true, float splash = 0) {
        Mesh m;
        m.default_material = mat;
        m.default_part = a.part;
        float offset = Rng(key.child("wash")).range(-40, 40);
        std::vector<Vec2> knots;
        for (int i = int(std::floor(u0 / r.pitch)) - 1; i <= int(std::ceil(u1 / r.pitch)); ++i) {
            float c = (i + .25f) * r.pitch, half = c + r.pitch / 2;
            for (Vec2 k : {Vec2{c - r.foot, 0}, Vec2{c - r.crown, r.high}, Vec2{c + r.crown, r.high},
                           Vec2{c + r.foot, 0}, Vec2{half - .014f, 0}, Vec2{half, r.low}, Vec2{half + .014f, 0}})
                knots.push_back(k);
        }
        int current = 1 << 30;
        float tint = 0, aging = 0;
        bool lost = false;
        for (size_t k = 0; k + 1 < knots.size(); ++k) {
            Vec2 p = knots[k], q = knots[k + 1];
            if (q.x <= u0 || p.x >= u1) continue;
            if (p.x < u0) p = p + (q - p) * ((u0 - p.x) / (q.x - p.x));
            if (q.x > u1) q = p + (q - p) * ((u1 - p.x) / (q.x - p.x));
            if (q.x - p.x < 1e-5f) continue;
            int id = int(std::floor((p.x + q.x) * .5f / r.sheet));
            if (id != current) {
                Rng g(key.child("sheet", uint64_t(id + 4096)));
                current = id;
                tint = g.range(-.34f, .30f);
                aging = wear * g.range(.45f, 1.25f);
                lost = roof && g.uniform() < .42f * smoothstep(.25f, 1, env.wind_damage);
            }
            if (lost) continue;
            float l0 = lo(p.x), l1 = lo(q.x), h0 = hi(p.x), h1 = hi(q.x);
            float run = std::max(h0 - l0, h1 - l1);
            if (run < .004f) continue;
            int rows = std::max(1, int(std::ceil(run / step)));
            Vec3 n = normalize(Vec3{p.y - q.y, 0, q.x - p.x});
            for (int j = 0; j <= rows; ++j) {
                float t = float(j) / rows;
                for (int side = 0; side < 2; ++side) {
                    Vec2 e = side ? q : p;
                    float y = side ? lerpf(l1, h1, t) : lerpf(l0, h0, t);
                    float wash = gradient_noise({e.x * 5.3f, y * .55f, offset}) +
                                 .5f * gradient_noise({e.x * 19, y * .9f, offset});
                    float blotch = gradient_noise({e.x * .33f, y * .4f, offset + 9});
                    float foot = roof ? .55f * std::exp(-2.4f * (y - (side ? l1 : l0)))
                                      : splash * std::exp(-2.6f * (y - (side ? l1 : l0)));
                    SurfaceAttrs s;
                    s.wear = saturate(aging * (.30f + .85f * wash + .45f * blotch + foot));
                    s.drip_factor = saturate(aging * (.35f + wash + foot));
                    s.color_jitter = clampf(tint + .42f * wash + .32f * blotch - .4f * foot * aging, -1, 1);
                    s.curvature = e.y > .5f * r.high ? .4f : -.25f;
                    m.positions.push_back({e.x, y, e.y});
                    m.normals.push_back(n);
                    m.tangents.push_back(Y);
                    m.attrs.push_back(s);
                }
                uint32_t b = m.positions.size() - 2;
                if (j) m.indices.insert(m.indices.end(), {b - 2, b - 1, b + 1, b - 2, b + 1, b});
            }
        }
        append_mesh(a.mesh, m, a.frame);
    }
    // The same stock on a wall. Local x flips so that the ribs face outdoors.
    static Mat4 upright() { return Mat4::from_basis(-X, Z, Y, {}); }
    void siding(Rig wall, Seed key, float u0, float u1, float base, const Height& top,
                const std::vector<Hole>& holes, MaterialId mat, Rib r = {}, float splash = .7f) {
        around(u0, u1, base, top, holes, [&](float a, float b, float lo, const Height& hi) {
            ribbed(wall.local(upright()), key, -b, -a, [lo](float) { return lo; },
                   [&](float u) { return hi(-u); }, mat, r, .62f, false, lo < base + .01f ? splash : .1f);
        });
    }

    InstanceGroup* screwGroup = nullptr;
    void screws(Rig a, float u0, float u1, float run, MaterialId head, MaterialId washer, float gap = .61f,
                Rib r = {}) {
        if (!screwGroup) {
            Prototype p;
            p.name = "Hex screw and washer";
            Rig s{p.meshes.emplace_back(), a.part};
            s.drum(.0085f, .0085f, -.002f, .002f, washer, 10);
            s.drum(.0056f, .005f, .002f, .008f, head, 6);
            screwGroup = &repeat(std::move(p));
        }
        int n = std::max(1, int(run / gap));
        for (int i = int(std::ceil(u0 / r.pitch)); i * r.pitch < u1; ++i)
            for (int j = 0; j <= n; ++j) {
                float u = (i + .25f) * r.pitch + r.foot + .012f;
                if (u > u0 + .02f && u < u1 - .02f)
                    screwGroup->add(a.frame * at(u, lerpf(.08f, run - .08f, float(j) / n), 0));
            }
    }

    // Wind strips the edges and leaves a drift with a broken outline.
    void snowcap(Rig a, float u0, float u1, float run, float lift = .02f) {
        if (env.snow_load < .03f) return;
        Mesh m;
        m.default_part = a.part;
        m.default_material = snow;
        int nx = std::max(4, int((u1 - u0) / .3f)), ny = std::max(4, int(run / .3f));
        auto w = a.frame.transform_point({});
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = lerpf(u0, u1, float(i) / nx), v = run * j / ny;
                Vec3 q = Vec3{u, v, 0} + w;
                float drift = fbm(q * .6f, 3) + .25f * gradient_noise(q * 3);
                float rim = smoothstep(0, .35f, std::min({u - u0, u1 - u, v, run - v}));
                float depth = env.snow_load * (.19f + .16f * drift) * rim -
                              .05f * (1 - smoothstep(.1f, .7f, env.snow_load + .8f * drift));
                m.positions.push_back({u, v, lift + depth});
                if (i == nx || j == ny) continue;
                uint32_t k = j * (nx + 1) + i;
                m.indices.insert(m.indices.end(), {k, k + 1, k + nx + 2, k, k + nx + 2, k + nx + 1});
            }
        append_mesh(a.mesh, m, a.frame);
    }

    // Ground cover weights at one point of the yard. Whatever remains is sward.
    struct Soil {
        float gravel = 0, mud = 0, z = 0, damp = 0;
    };
    // Depth inside a rectangle with generous corner radii.
    static float inside(Vec2 p, Vec2 lo, Vec2 hi) {
        constexpr float r = 3;
        Vec2 q{std::abs(p.x - (lo.x + hi.x) / 2) - (hi.x - lo.x) / 2 + r,
               std::abs(p.y - (lo.y + hi.y) / 2) - (hi.y - lo.y) / 2 + r};
        return r - length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)}) - std::min(0.f, std::max(q.x, q.y));
    }

    void yard(Vec2 lo, Vec2 hi, const std::function<Soil(Vec2)>& soil,
              const std::function<bool(Vec2, float)>& covered, float stones = 7, float tufts = 9,
              float step = .2f) {
        PartId dirt = part("Yard aggregate and wheel tracks", "ground.gravel");
        PartId herb = part("Volunteer grass and weeds", "vegetation.grass");
        auto moss = out.custom_materials.get(mat_id(B::MossLichen));
        Vec3 meadow = moss.reflectance.to_linear_srgb();
        float meadowNir = moss.reflectance.nir_850nm();
        float cured = std::max(smoothstep(.62f, .92f, env.season), 1 - smoothstep(.02f, .2f, env.season));
        Vec3 straw{.152f, .118f, .058f};
        auto edge = [&](Vec2 p) {
            Vec3 q{p.x, p.y, 0};
            return inside(p, lo, hi) + .55f * gradient_noise(q * .9f) + 1.1f * gradient_noise(q * .31f) - .35f;
        };

        Mesh m;
        m.name = "Graded yard";
        m.default_part = dirt;
        m.default_material = aggregate;
        int nx = std::ceil((hi.x - lo.x) / step), ny = std::ceil((hi.y - lo.y) / step);
        std::vector<float> bare;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec2 p{lo.x + (hi.x - lo.x) * i / nx, lo.y + (hi.y - lo.y) * j / ny};
                Vec3 q{p.x, p.y, 0};
                Soil s = soil(p);
                float coarse = fbm(q * .55f, 3), fine = gradient_noise(q * 3.1f);
                float rim = smoothstep(.3f, 2.6f, edge(p) + .5f * gradient_noise(q * 2.3f));
                float g = saturate(s.gravel) * rim, d = saturate(s.mud) * rim;
                Vec3 turf = lerp(meadow, straw, .75f * cured + .22f * saturate(coarse + .1f));
                float turfNir = lerpf(meadowNir, .30f, .75f * cured + .22f * saturate(coarse + .1f));
                turf = lerp(meadow, turf, rim);
                turfNir = lerpf(meadowNir, turfNir, rim);
                float tone = 1 + .30f * coarse + .20f * fine;
                Vec3 c = lerp(turf, Vec3{.168f, .155f, .128f} * tone, g);
                float n = lerpf(turfNir, .215f * tone, g);
                c = lerp(c, Vec3{.092f, .067f, .044f} * tone, d);
                n = lerpf(n, .15f * tone, d);
                float cover = smoothstep(.05f, .6f, env.snow_load + .5f * coarse) * smoothstep(0, .06f, env.snow_load);
                c = lerp(c, {.82f, .85f, .88f}, cover);
                n = lerpf(n, .74f, cover);
                float z = .016f + s.z + .010f * coarse + .006f * fine;
                m.positions.push_back({p.x, p.y, lerpf(-.13f, z, smoothstep(-.6f, 2.6f, edge(p)))});
                m.uvs.push_back(p);
                m.vertex_albedo.emplace_back(clamp(c, .01f, .95f), saturate(n));
                SurfaceAttrs a;
                a.height_above_ground = 0;
                a.moisture = saturate(s.damp * (.4f + env.moisture) + .35f * smoothstep(.5f, 1, env.moisture));
                m.attrs.push_back(a);
                bare.push_back(g + d);
                if (i == nx || j == ny) continue;
                uint32_t k = j * (nx + 1) + i;
                m.indices.insert(m.indices.end(), {k, k + 1, k + nx + 2, k, k + nx + 2, k + nx + 1});
            }
        for (size_t f = 0; f < m.triangle_count(); ++f) {
            float v = (bare[m.indices[3 * f]] + bare[m.indices[3 * f + 1]] + bare[m.indices[3 * f + 2]]) / 3;
            m.face_materials.push_back(v > .5f ? aggregate : mat_id(B::MossLichen));
            m.face_parts.push_back(v > .5f ? dirt : herb);
        }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));

        constexpr int kinds = 6;
        std::array<InstanceGroup*, kinds> rock{}, sod{};
        for (int i = 0; i < kinds; ++i) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = 1;
            o.material = mat_id(i % 3 ? B::GravelRoad : B::SierraGranite);
            o.part = dirt;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            rock[i] = &repeat(std::move(p));
            sod[i] = &repeat(tuft(seed.child("tuft", i), herb, i < 3 ? .16f + .7f * cured : .8f, i % 3));
        }
        float area = (hi.x - lo.x) * (hi.y - lo.y);
        InstanceState cold;
        for (int i = 0; i < int(area * stones); ++i) {
            Rng r(seed.child("stone", i));
            float px = r.range(lo.x, hi.x), py = r.range(lo.y, hi.y), keep = r.uniform(), yaw = r.range(0, kTwoPi);
            float size = .007f + .026f * std::pow(r.uniform(), 3.f), flat = r.range(.4f, .8f);
            float shade = r.range(.38f, .92f);
            Soil s = soil({px, py});
            if (keep > .08f + s.gravel * 1.1f - .5f * s.mud || edge({px, py}) < .6f || covered({px, py}, size)) continue;
            InstanceState st = cold;
            st.tint_scale = Vec3{shade, .98f * shade, .95f * shade};
            st.snow = env.snow_load;
            rock[r.range_int(0, kinds - 1)]->add(
                at(px, py, .016f + s.z + size * .1f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * flat}), st);
        }
        for (int i = 0; i < int(area * tufts); ++i) {
            Rng r(seed.child("sod", i));
            float px = r.range(lo.x, hi.x), py = r.range(lo.y, hi.y), keep = r.uniform(), yaw = r.range(0, kTwoPi);
            float size = r.range(.34f, .82f), shade = r.range(.62f, 1.0f);
            Soil s = soil({px, py});
            float patch = fbm(Vec3{px, py, 0} * .8f, 3);
            float want = (1 - saturate(1.15f * s.gravel + s.mud)) * (.30f + 1.0f * patch) + .008f;
            if (keep > want * smoothstep(.2f, 2.6f, edge({px, py})) || covered({px, py}, .05f)) continue;
            int kind = r.chance(.86f - .4f * patch) ? 0 : 3, form = r.range_int(0, 2);
            sprout(*sod[kind + form], {px, py, .01f + s.z}, yaw,
                   size * (.8f + .7f * saturate(.4f + patch)), shade);
        }
        for (int i = 0; i < kinds; ++i) weeds[i] = sod[i];
    }
    std::array<InstanceGroup*, 6> weeds{};
    void sprout(InstanceGroup& g, Vec3 p, float yaw, float size, float shade) {
        InstanceState st;
        st.tint_scale = Vec3{shade * .95f, shade, shade * .85f};
        st.snow = .6f * env.snow_load;
        st.scorch = env.burn_severity;
        float tall = size * (1 - .6f * env.snow_load) * (1 - .8f * saturate(env.burn_severity));
        g.add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, tall}), st);
    }
    // Mowers and hooves miss the last hand's breadth along a wall.
    void fringe(const char* tag, Vec3 a, Vec3 b, float density, float width = .22f, float scale = 1) {
        float len = length(b - a);
        Vec3 side = normalize(cross(b - a, Z));
        for (int i = 0; i < int(len * density); ++i) {
            Rng r(seed.child(tag, i));
            float t = r.uniform(), off = r.uniform(), yaw = r.range(0, kTwoPi), size = r.range(.7f, 1.7f), shade = r.range(.7f, 1.15f);
            Vec3 p = lerp(a, b, t) + side * (.03f + width * off * off);
            float patch = gradient_noise(p * .9f) + .4f * gradient_noise(p * 4);
            if (r.uniform() > .5f + 1.2f * patch) continue;
            sprout(*weeds[r.range_int(0, 5)], p, yaw, size * scale, shade);
        }
    }

    Prototype tuft(Seed key, PartId id, float dry, int habit) {
        Prototype p;
        p.name = "Mixed pasture tuft";
        p.curves.resize(2);
        for (int i = 0; i < 2; ++i) {
            p.curves[i].material = mat_id(i ? B::DryGrass : B::LiveGrass);
            p.curves[i].part = id;
        }
        for (int i = 0; i < 46; ++i) {
            Rng r(key.child("blade", i));
            Vec2 d = r.disk();
            float h = r.range(.07f, .20f) * (1 + .4f * habit), w = r.range(.0016f, .0034f), tint = r.range(-.8f, .7f);
            float droop = r.range(.2f, .9f);
            Vec3 root{d.x * .11f, d.y * .11f, -.015f}, lean = Vec3{d.x, d.y, 0} * (h * droop) + X * (.12f * h);
            p.curves[r.chance(dry)].add_strand(
                {root, root + Z * (.6f * h) + lean * .3f, root + Z * (h * (1 - .2f * droop)) + lean},
                {w, w * .8f, .0002f}, tint);
        }
        if (habit)
            for (int i = 0; i < 5 * habit; ++i) {
                Rng r(key.child("culm", i));
                Vec2 d = r.disk() * .09f;
                float h = r.range(.24f, .46f), tint = r.range(-.5f, .4f);
                Vec3 top{d.x * 2.2f + .03f, d.y * 2.2f, h};
                p.curves[1].add_strand({{d.x, d.y, -.01f}, top, top * 1.1f, top * 1.24f},
                                       {.0012f, .001f, .0036f, .0003f}, tint);
            }
        return p;
    }

    void grade(Vec2 lo, Vec2 hi, float blend = 5) {
        CutoutVolume pad;
        pad.kind = CutoutVolume::Kind::FlattenPad;
        pad.center = {(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, 0};
        pad.half_extents = {(hi.x - lo.x) / 2, (hi.y - lo.y) / 2, 1};
        // Leaves room for ruts in the yard mesh laid over it.
        pad.target_z = -.06f;
        pad.blend_width = blend;
        out.cutouts.push_back(pad);
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.patch_radius = std::max(48.f, 1.6f * std::max({hi.x, hi.y, -lo.x, -lo.y}));
        h.relief_amplitude = .32f;
        h.slope_deg = .8f;
        h.accent_radius = 3;
        // The yard mesh owns its grass, thinning toward open pasture.
        h.scatter_grass = false;
    }

    void complete(float targetZ, float cameraDist, double mass, const std::function<float(Vec3)>& sky) {
        for (auto& g : stock)
            if (g.count()) out.instances.push_back(std::move(g));
        InstanceState st;
        st.snow = env.snow_load;
        st.scorch = env.burn_severity;
        st.moisture = saturate(1.25f * (env.moisture - .35f));
        for (auto& m : out.meshes) {
            geom_ops::ensure_attrs(m);
            if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
            for (size_t i = 0; i < m.positions.size(); ++i) {
                auto& a = m.attrs[i];
                a.height_above_ground = std::max(0.f, m.positions[i].z);
                a.sky_exposure = saturate(sky(m.positions[i]));
                float splash = std::exp(-2.2f * a.height_above_ground);
                a.wear = saturate(a.wear + wear * (.05f + .16f * splash));
            }
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
        }
        // One placement carries rain, snow and char to every fixed assembly.
        if (st.snow > 0 || st.scorch > 0 || st.moisture > 0) {
            Prototype whole;
            whole.name = "Exposed structure";
            whole.meshes = std::move(out.meshes);
            out.meshes.clear();
            InstanceGroup g;
            g.prototype_index = out.add_prototype(std::move(whole));
            g.add({}, st);
            out.instances.push_back(std::move(g));
        }
        out.terrain_hint.preferred_target_z = targetZ;
        out.terrain_hint.preferred_camera_dist = cameraDist;
        out.estimated_mass_kg = mass;
        out.bounds = geom_ops::compute_asset_bounds(out);
    }

    MaterialId snowpack() {
        auto m = out.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = "wind_packed_snow";
        m.reflectance = Spectrum12::from_rgb_and_nir({.86f, .89f, .93f}, .78f);
        m.micro_detail = D::SnowSparkle;
        m.bump_strength = .13f;
        m.bump_scale = 220;
        m.roughness = .85f;
        m.subsurface = .7f;
        m.density_kg_m3 = 250;
        return out.custom_materials.register_material(m);
    }
    // Traffic scours the pores and keeps moss off, unlike a sheltered wall.
    MaterialId trafficked(const char* name, Vec3 rgb, float nir) {
        auto m = out.custom_materials.get(mat_id(B::WeatheredConcrete));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = D::AsphaltPaving;
        m.bump_strength = .15f;
        m.roughness = .82f;
        m.weathering_tint = {.075f, .064f, .05f};
        return out.custom_materials.register_material(m);
    }
    MaterialId snow = snowpack();
    MaterialId slabwork = trafficked("broomed_concrete", {.198f, .186f, .162f}, .235f);
    MaterialId aggregate = finish(B::GravelRoad, "crusher_run", {.168f, .155f, .128f}, .215f, .9f);
};

// Three gutter-connected spans with ridges along y. The headhouse closes one bay of the +y gables.
struct Glasshouse : Site {
    using Site::Site;
    static constexpr int spans = 3;
    float hw = .5f * param("width", 14, 11, 18);
    float hl = .5f * param("length", 24, 15, 42);
    float gutter = param("gutter_height", 3.45f, 2.9f, 4.4f);
    float span = 2 * hw / spans, rise = .235f * span;
    static constexpr float kerb = .62f;
    int bars = std::max(8, int(std::lround(2 * hl / 1.0f)) / 2 * 2); // Even, so vents pair up.
    float light = 2 * hl / bars;
    float opening = param("vent_open", .62f, 0, 1);

    PartId stem = part("Concrete stem wall and walks", "building.foundation");
    PartId steel = part("Galvanized posts and lattice girders", "building.framing");
    PartId bar = part("Glazing bars and gutters", "building.window_frame");
    PartId pane = part("Greenhouse glass", "building.glass");
    PartId vent = part("Ridge vents and gear", "building.ventilation");
    PartId screen = part("Shade screen", "building.shade_cloth");
    PartId bench = part("Rolling benches", "agriculture.bench");
    PartId crop = part("Bedding crops", "vegetation.crop");
    PartId vine = part("Trellised vines", "vegetation.crop");
    PartId house = part("Headhouse steel", "building.wall");
    PartId roof = part("Headhouse roof", "building.roof");
    PartId door = part("Headhouse doors", "building.door");
    PartId water = part("Rainwater cistern", "storage.tank");

    MaterialId zinc = finish(B::GalvanizedSteel, "hot_dip_section", {.39f, .405f, .41f}, .3f, .43f, .8f, {.2f, .15f, .1f});
    MaterialId dull = finish(B::GalvanizedSteel, "zinc_carbonate", {.27f, .285f, .285f}, .24f, .54f, .68f, {.17f, .12f, .08f});
    MaterialId alloy = finish(B::GalvanizedSteel, "anodized_glazing_bar", {.44f, .45f, .45f}, .4f, .45f, .6f, {.16f, .165f, .125f});
    MaterialId white = finish(B::GalvanizedSteel, "white_wall_enamel", {.56f, .565f, .54f}, .58f, .43f, 0, {.2f, .17f, .12f});
    MaterialId slate = finish(B::GalvanizedSteel, "slate_roof_enamel", {.105f, .118f, .125f}, .17f, .45f, 0, {.14f, .13f, .11f});
    MaterialId clear = film("horticultural_float", {.045f, .049f, .047f}, .05f, {.80f, .845f, .82f}, .76f, .024f);
    MaterialId dusty = film("limewashed_float", {.105f, .11f, .102f}, .11f, {.63f, .67f, .63f}, .6f, .08f);
    MaterialId soil = finish(B::DampSoil, "peat_mix", {.036f, .024f, .015f}, .08f, .9f);
    MaterialId clay = finish(B::WeatheredRedBrick, "nursery_pot", {.19f, .078f, .042f}, .3f, .85f);
    MaterialId poly = finish(B::DefaultNeutral, "black_polyethylene", {.03f, .031f, .032f}, .05f, .5f);
    MaterialId weave = finish(B::DefaultNeutral, "ground_cover_weave", {.036f, .038f, .036f}, .06f, .88f, 0, {.09f, .085f, .06f});
    MaterialId black = mat_id(B::DarkInterior), cement = mat_id(B::WeatheredConcrete), glassy = mat_id(B::ArchitecturalGlass);

    MaterialId leafy(const char* name, Vec3 rgb, float nir, Vec3 through, float nirThrough) {
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nirThrough);
        return out.custom_materials.register_material(m);
    }
    MaterialId green = leafy("bedding_leaf", {.052f, .118f, .030f}, .50f, {.05f, .12f, .022f}, .36f);
    MaterialId deep = leafy("tomato_leaf", {.036f, .079f, .027f}, .47f, {.035f, .085f, .017f}, .34f);
    std::array<MaterialId, 5> bloom{leafy("petal_scarlet", {.43f, .025f, .022f}, .52f, {.24f, .013f, .012f}, .35f),
                                    leafy("petal_magenta", {.38f, .045f, .19f}, .52f, {.22f, .025f, .11f}, .35f),
                                    leafy("petal_gold", {.58f, .35f, .025f}, .55f, {.28f, .17f, .012f}, .35f),
                                    leafy("petal_white", {.62f, .61f, .55f}, .6f, {.26f, .26f, .23f}, .3f),
                                    leafy("petal_violet", {.13f, .06f, .3f}, .5f, {.08f, .035f, .19f}, .35f)};
    MaterialId curtain() {
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = "knitted_shade_screen";
        m.micro_detail = D::None;
        m.bump_strength = 0;
        m.coat_weight = 0;
        m.roughness = .8f;
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .335f, .325f}, .36f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.33f, .335f, .32f}, .36f);
        return out.custom_materials.register_material(m);
    }
    MaterialId cloth = curtain();

    float valley(int i) const { return -hw + i * span; }
    float ridge() const { return gutter + rise; }

    // Glass sits a few arc minutes out of plane, so each light mirrors a different patch of sky.
    void sheet(Rig a, Seed key, std::array<Vec3, 4> p, int corners = 4) {
        Rng r(key);
        float tilt = .0032f, shade = r.uniform();
        Mesh m;
        m.default_material = shade < .10f + .12f * wear ? dusty : clear;
        m.default_part = pane;
        Vec3 n = normalize(cross(p[1] - p[0], p[2] - p[0]));
        for (int i = 0; i < corners; ++i) m.positions.push_back(p[i] + n * r.range(-tilt, tilt));
        m.indices = {0, 1, 2};
        if (corners == 4) m.indices.insert(m.indices.end(), {0, 2, 3});
        append_mesh(a.mesh, m, a.frame);
    }

    void frame() {
        auto w = group("Stem wall", stem);
        for (float s : {-1.f, 1.f}) {
            w.box({s * (hw + .01f), 0, (kerb - .7f) / 2}, {.17f, 2 * hl + .19f, kerb + .7f}, cement, .012f);
            w.box({0, s * (hl + .01f), (kerb - .7f) / 2}, {2 * hw + .19f, .17f, kerb + .7f}, cement, .012f);
        }
        auto g = group("Structural frame", steel);
        int bays = std::max(4, int(std::lround(2 * hl / 3)));
        for (int j = 0; j <= bays; ++j) {
            float y = lerpf(-hl + .06f, hl - .06f, float(j) / bays);
            for (int i = 0; i <= spans; ++i) {
                float x = valley(i) + (i == 0 ? .05f : (i == spans ? -.05f : 0));
                g.box({x, y, (gutter + .02f) / 2}, {.075f, .075f, gutter - .02f}, zinc, .006f);
                if (i > 0 && i < spans) g.as(stem).box({x, y, .06f}, {.3f, .3f, .26f}, cement, .02f);
            }
            // Lattice girders tie the gutter line together above head height.
            float hi = gutter - .2f, lo = hi - .42f;
            for (float z : {lo, hi}) g.box({0, y, z}, {2 * hw - .1f, .045f, .045f}, zinc, .004f);
            for (int i = 0; i < spans; ++i) {
                constexpr int n = 8;
                for (int k = 0; k < n; ++k) {
                    float a = valley(i) + span * k / n, b = a + span / n;
                    g.rod({a, y, k % 2 ? hi : lo}, {b, y, k % 2 ? lo : hi}, .011f, zinc, 6);
                }
            }
        }
        // Hot water loops run at bench height inside the glass.
        for (float s : {-1.f, 1.f})
            for (int k = 0; k < 3; ++k) g.rod({s * (hw - .2f), -hl + .4f, .28f + .13f * k}, {s * (hw - .2f), hl - .4f, .28f + .13f * k}, .024f, white, 10);
    }

    void glazing() {
        auto a = group("Roof lights", bar);
        auto v = group("Ridge ventilators", vent);
        for (int i = 0; i < spans; ++i) {
            float mid = valley(i) + span / 2;
            for (int s : {-1, 1}) {
                Vec3 lo{mid + s * (span / 2 - .07f), 0, gutter + .04f}, hi{mid, 0, ridge()};
                float run = length(hi - lo);
                for (int j = 0; j <= bars; ++j) {
                    float y = -hl + light * j;
                    a.beam(lo + Y * y, hi + Y * y, .034f, .048f, alloy, .003f);
                }
                for (int j = 0; j < bars; ++j) {
                    float y0 = -hl + light * j + .012f, y1 = y0 + light - .024f;
                    // Vents alternate from slope to slope, two lights wide.
                    bool vented = (j / 2) % 2 == (s > 0) && j < bars;
                    float cut = vented ? .52f : 1.f;
                    Vec3 top = lerp(lo, hi, cut);
                    Vec3 lap = lerp(lo, hi, .52f);
                    Seed k = seed.child("roof", i * 1000 + j * 2 + (s > 0));
                    std::array<Vec3, 4> q{lo + Y * y0, lo + Y * y1, lap + Y * y1, lap + Y * y0};
                    if (s < 0) std::swap(q[1], q[3]);
                    sheet(a, k, q);
                    a.beam(lap + Y * y0, lap + Y * y1, .02f, .028f, alloy, .002f);
                    if (!vented) {
                        std::array<Vec3, 4> u{lap + Y * y0, lap + Y * y1, top + Y * y1, top + Y * y0};
                        if (s < 0) std::swap(u[1], u[3]);
                        sheet(a, k.child("upper"), u);
                        continue;
                    }
                    if (j % 2) continue;
                    // Flap hinged on the ridge, pushed open by a rack and pinion.
                    float ajar = opening * (.92f + .12f * hash_float(uint32_t(i * 31 + j)));
                    Vec3 down = normalize(lo - hi);
                    float ang = std::atan2(rise, span / 2) - ajar;
                    Vec3 dir{s * std::cos(ang), 0, -std::sin(ang)};
                    float drop = run * .49f;
                    float ya = y0 - .005f, yb = y0 + 2 * light - .02f;
                    Vec3 h = hi + Z * .035f, tip = h + dir * drop;
                    for (float y : {ya, (ya + yb) / 2, yb}) v.beam(h + Y * y, tip + Y * y, .03f, .036f, alloy, .003f);
                    v.beam(tip + Y * ya, tip + Y * yb, .036f, .045f, alloy, .004f);
                    v.beam(h + Y * ya, h + Y * yb, .036f, .04f, alloy, .004f);
                    for (int m = 0; m < 2; ++m) {
                        float a0 = lerpf(ya, yb, m * .5f) + .014f, a1 = lerpf(ya, yb, m * .5f + .5f) - .014f;
                        std::array<Vec3, 4> f{h + Y * a0, tip + Y * a0, tip + Y * a1, h + Y * a1};
                        if (s < 0) std::swap(f[1], f[3]);
                        sheet(v, k.child("flap", m), f);
                    }
                    Vec3 seat = hi + down * (run * .33f) - Z * .11f;
                    for (float y : {ya + .35f, yb - .35f}) v.beam(seat + Y * y, tip - dir * .06f + Y * y, .016f, .026f, zinc, .002f);
                }
                float gear = ridge() - rise * .33f - .12f;
                v.rod({mid + s * span * .165f, -hl + .1f, gear}, {mid + s * span * .165f, hl - .1f, gear}, .016f, zinc, 8);
            }
            a.box({mid, 0, ridge() + .035f}, {.075f, 2 * hl + .08f, .075f}, alloy, .012f);
        }
        // Box gutters collect both neighbours and bridge the posts.
        for (int i = 0; i <= spans; ++i) {
            float x = valley(i);
            a.box({x, 0, gutter - .06f}, {.17f, 2 * hl + .24f, .014f}, dull);
            for (float s : {-1.f, 1.f}) a.box({x + s * .084f, 0, gutter - .01f}, {.012f, 2 * hl + .24f, .115f}, dull, .003f);
            // Wind-blown silt and algae settle along the gutter sole.
            a.box({x, 0, gutter - .048f}, {.13f, 2 * hl + .1f, .008f}, soil);
            a.as(water).rod({x, -hl - .09f, gutter - .08f}, {x, -hl - .13f, .25f}, .045f, white, 14);
        }

        for (int s : {-1, 1}) {
            auto w = group("Side glazing", bar, at(s * hw, 0, 0) * Mat4::rotation_z(-s * kHalfPi));
            wallglass(w, seed.child("side", s + 1), hl, bars, [this](float) { return gutter - .08f; }, {});
            auto e = group("Gable glazing", bar, at(0, s * hl, 0) * Mat4::rotation_z(s > 0 ? 0 : kPi));
            std::vector<Hole> hide;
            if (s > 0) hide.push_back({headLeft, headRight, 0, headEave + .1f});
            wallglass(e, seed.child("gable", s + 1), hw, spans * 6, [this](float u) {
                float t = std::fmod(u + hw + 1e-4f, span) / span;
                return gutter + rise * (1 - std::abs(2 * t - 1)) - .015f;
            }, hide);
            for (int i = 0; i < spans; ++i)
                for (int k : {-1, 1}) {
                    float mid = valley(i) + span / 2;
                    e.beam({mid + k * span / 2, .01f, gutter}, {mid, .01f, ridge()}, .07f, .07f, alloy, .005f);
                }
            e.box({0, 0, gutter - .03f}, {2 * hw, .06f, .07f}, alloy, .005f);
        }
    }

    void wallglass(Rig a, Seed key, float half, int n, const Height& top, const std::vector<Hole>& hide) {
        float w = 2 * half / n;
        std::array<float, 4> rails{kerb + .03f, 1.62f, 2.55f, 9};
        for (float z : {kerb + .025f, rails[1], rails[2]}) a.box({0, .005f, z}, {2 * half, .05f, .04f}, alloy, .004f);
        a.box({0, .03f, kerb + .012f}, {2 * half + .1f, .15f, .02f}, dull, .003f);
        for (int i = 0; i <= n; ++i) {
            float u = -half + w * i;
            float z = top(clampf(u, -half + .001f, half - .001f));
            a.box({u, .004f, (kerb + z) / 2}, {.04f, .058f, z - kerb}, alloy, .004f);
            if (i == n) break;
            float l = u + .018f, r = u + w - .018f;
            for (int j = 0; j < 3; ++j) {
                float lo = rails[j] + .018f, h0 = std::min(rails[j + 1] - .018f, top(l)), h1 = std::min(rails[j + 1] - .018f, top(r));
                if (std::any_of(hide.begin(), hide.end(), [&](const Hole& h) { return (l + r) / 2 > h.left && (l + r) / 2 < h.right && lo < h.hi - .4f; })) continue;
                if (std::max(h0, h1) < lo + .02f) continue;
                sheet(a, key.child("light", i * 4 + j), {Vec3{l, 0, lo}, Vec3{l, 0, h0}, Vec3{r, 0, h1}, Vec3{r, 0, lo}});
            }
        }
        a.box({0, .0f, top(0) > gutter ? gutter - .05f : top(0)}, {2 * half, .06f, .05f}, alloy, .004f);
    }

    // Leaves are folded along the midrib and arch outward from a short stem.
    static void leaf(Mesh& m, Vec3 root, Vec3 dir, float len, float wid, float lift, MaterialId mat) {
        Vec3 side = normalize(cross(Z, dir));
        uint32_t b = m.positions.size();
        for (int i = 0; i <= 3; ++i) {
            float t = i / 3.f, w = wid * std::sin(kPi * (.12f + .84f * t));
            Vec3 c = root + dir * (len * t) + Z * (len * (lift * t - .75f * t * t));
            for (float s : {-1.f, 0.f, 1.f}) {
                m.positions.push_back(c + side * (s * w) + Z * (std::abs(s) * w * .35f));
                m.uvs.push_back({.5f + .5f * s, t});
                SurfaceAttrs a;
                a.color_jitter = .5f * t - .3f;
                m.attrs.push_back(a);
            }
            if (!i) continue;
            for (uint32_t k = 0; k < 2; ++k) {
                uint32_t p = b + 3 * (i - 1) + k;
                m.indices.insert(m.indices.end(), {p, p + 3, p + 4, p, p + 4, p + 1});
                m.face_materials.insert(m.face_materials.end(), 2, mat);
            }
        }
    }

    void planting() {
        std::array<InstanceGroup*, 7> bed{};
        for (int v = 0; v < 7; ++v) {
            Prototype p;
            p.name = v < 5 ? "Flowering annual" : "Leaf crop";
            Mesh m;
            m.default_part = crop;
            m.default_material = green;
            m.double_sided = true;
            for (int i = 0; i < 26; ++i) {
                Rng r(seed.child("leaf", v * 100 + i));
                float a = i * 2.39996f + r.range(-.3f, .3f), len = r.range(.07f, .135f), lift = r.range(.5f, 1.35f) * (1 - .4f * i / 26), z = r.range(.02f, .11f), w = r.range(.018f, .032f) * (v < 5 ? 1 : 1.6f);
                leaf(m, Vec3{.012f * std::cos(a), .012f * std::sin(a), z}, {std::cos(a), std::sin(a), 0}, len, w, lift, green);
            }
            for (int i = 0; v < 5 && i < 9; ++i) {
                Rng r(seed.child("bloom", v * 100 + i));
                Vec2 d = r.disk() * .10f;
                float z = r.range(.14f, .2f), turn = r.range(0, 1);
                for (int k = 0; k < 5; ++k) {
                    float a = kTwoPi * (k + turn) / 5;
                    leaf(m, {d.x, d.y, z}, {std::cos(a), std::sin(a), 0}, .036f, .017f, .55f, bloom[v]);
                }
            }
            geom_ops::compute_tangents(m);
            p.meshes.push_back(std::move(m));
            Rig pot{p.meshes.emplace_back(), bench};
            pot.drum(.043f, .06f, -.09f, .015f, v % 2 ? clay : poly, 12, false);
            pot.drum(.056f, .056f, -.01f, .008f, soil, 12);
            bed[v] = &repeat(std::move(p));
        }
        Prototype vines;
        vines.name = "Trellised tomato";
        Mesh m;
        m.default_part = vine;
        m.default_material = deep;
        m.double_sided = true;
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("truss", i));
            float a = i * 2.39996f + r.range(-.4f, .4f), z = .15f + 1.9f * i / 46, len = r.range(.22f, .40f) * (1 - .35f * i / 46);
            Vec3 d{std::cos(a), std::sin(a), 0}, root{0, 0, z};
            for (int k = 0; k < 7; ++k) {
                float t = .28f + .12f * k, b = a + (k == 6 ? 0.f : (k % 2 ? .95f : -.95f));
                Vec3 q = root + d * (len * t) + Z * (len * (.6f * t - .9f * t * t));
                leaf(m, q, {std::cos(b), std::sin(b), 0}, len * .42f, len * .13f, .25f, deep);
            }
        }
        geom_ops::compute_tangents(m);
        vines.meshes.push_back(std::move(m));
        Rig f{vines.meshes.emplace_back(), vine};
        f.rod({0, 0, 0}, {.01f, 0, 2.1f}, .008f, deep, 6);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("fruit", i));
            Vec2 d = r.disk() * .12f;
            float z = r.range(.35f, 1.4f);
            auto ball = f.local(at(d.x, d.y, z));
            ball.drum(.012f, .034f, -.035f, -.012f, i % 4 ? bloom[0] : green, 10, false);
            ball.drum(.034f, .034f, -.012f, .012f, i % 4 ? bloom[0] : green, 10, false);
            ball.drum(.034f, .01f, .012f, .034f, i % 4 ? bloom[0] : green, 10);
        }
        auto& hedge = repeat(std::move(vines));

        auto b = group("Benches", bench);
        auto fl = b.as(stem);
        fl.box({0, 0, -.03f}, {2 * hw - .2f, 2 * hl - .2f, .16f}, weave);
        float y0 = -hl + .9f, y1 = hl - 1.7f;
        for (int i = 0; i < spans; ++i) {
            float mid = valley(i) + span / 2;
            fl.box({mid, 0, .0f}, {.8f, 2 * hl - .3f, .13f}, slabwork, .008f);
            if (i == spans - 1) {
                // The south bay carries slab-grown vines on strings.
                for (float dx : {-1.62f, -.78f, .78f, 1.62f}) {
                    b.box({mid + dx, (y0 + y1) / 2, .17f}, {.22f, y1 - y0, .12f}, white, .02f);
                    b.rod({mid + dx, y0, 2.45f}, {mid + dx, y1, 2.45f}, .004f, zinc, 5);
                    int n = int((y1 - y0) / .42f);
                    for (int k = 0; k < n; ++k) {
                        Rng r(seed.child("vine", k * 10 + int(5 + 2 * dx)));
                        float yaw = r.range(0, kTwoPi), s = r.range(.84f, 1.08f), jog = r.range(-.05f, .05f), shade = r.range(.75f, 1.2f);
                        InstanceState st;
                        st.tint_scale = Vec3{shade, shade, shade};
                        hedge.add(at(mid + dx + jog, y0 + (k + .5f) * .42f, .22f) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
                    }
                }
                continue;
            }
            for (int k : {-1, 1}) {
                float x = mid + k * 1.29f, wide = 1.58f, z = .8f;
                b.box({x, (y0 + y1) / 2, z - .02f}, {wide, y1 - y0, .012f}, dull);
                for (float e : {-1.f, 1.f}) {
                    b.box({x + e * wide / 2, (y0 + y1) / 2, z + .02f}, {.022f, y1 - y0, .1f}, alloy, .004f);
                    b.box({x, e > 0 ? y1 : y0, z + .02f}, {wide, .022f, .1f}, alloy, .004f);
                }
                for (float y = y0 + .6f; y < y1; y += 2.05f)
                    for (float e : {-1.f, 1.f}) {
                        b.box({x + e * .55f, y, z / 2}, {.04f, .04f, z - .06f}, zinc, .004f);
                        if (e > 0) b.box({x, y, z - .06f}, {1.3f, .04f, .04f}, zinc, .003f);
                    }
                // Trays are sold and refilled in blocks, which reads as banding from above.
                constexpr float gap = .205f;
                int cols = int((wide - .1f) / gap), rows = int((y1 - y0 - .1f) / gap);
                for (int j = 0; j < rows; ++j) {
                    int lot = int((j * gap + 40 * i + 17 * (k + 1)) / 2.35f);
                    Rng pick(seed.child("lot", lot + 1000 * i + 500 * (k + 1)));
                    int kind = pick.range_int(0, 6);
                    float vigor = pick.range(.78f, 1.22f), sold = pick.uniform();
                    if (sold < .09f) continue;
                    for (int c = 0; c < cols; ++c) {
                        Rng r(seed.child("plug", c + 40 * j + 9000 * i + 4500 * (k + 1)));
                        float yaw = r.range(0, kTwoPi), s = vigor * r.range(.85f, 1.15f), dx = r.range(-.012f, .012f), dy = r.range(-.012f, .012f), shade = r.range(.8f, 1.2f);
                        if (r.uniform() < .025f) continue;
                        InstanceState st;
                        st.tint_scale = Vec3(shade);
                        bed[kind]->add(at(x + (c - (cols - 1) / 2.f) * gap + dx, y0 + .13f + j * gap + dy, z + .09f) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
                    }
                }
            }
        }
    }

    // Screens are drawn over part of two spans and stacked against the girders elsewhere.
    void shading() {
        auto a = group("Shade screens", screen);
        int bays = std::max(4, int(std::lround(2 * hl / 3)));
        float len = 2 * hl / bays, z = gutter - .14f;
        for (int i = 0; i < spans; ++i)
            for (int j = 0; j < bays; ++j) {
                float reach = (i == 0 && j > bays * 2 / 3) || (i == 1 && j < bays / 3) ? 1.f : (i == 1 && j == bays / 3 ? .55f : .07f);
                float y0 = -hl + len * j + .06f, y1 = y0 + (len - .1f) * reach;
                Mesh m;
                m.default_material = cloth;
                m.default_part = screen;
                m.double_sided = true;
                int rows = reach < .1f ? 14 : 34;
                constexpr int cols = 10;
                for (int r = 0; r <= rows; ++r)
                    for (int c = 0; c <= cols; ++c) {
                        float u = float(c) / cols, v = float(r) / rows;
                        float fold = reach < .1f ? .09f * (r % 2) : .018f * std::sin(v * 40);
                        m.positions.push_back({valley(i) + .12f + (span - .24f) * u, lerpf(y0, y1, v), z - fold - .07f * std::sin(kPi * u)});
                        if (r == rows || c == cols) continue;
                        uint32_t b = r * (cols + 1) + c;
                        m.indices.insert(m.indices.end(), {b, b + 1, b + cols + 2, b, b + cols + 2, b + cols + 1});
                    }
                append_mesh(a.mesh, m);
                a.as(steel).rod({valley(i) + .1f, y1, z - .02f}, {valley(i + 1) - .1f, y1, z - .02f}, .012f, zinc, 6);
            }
        for (int i = 0; i < spans; ++i)
            for (float y : {-hl * .5f, hl * .3f}) {
                // Circulation fans keep the canopy dry.
                auto f = a.as(vent).local(at(valley(i) + span * .5f, y, gutter - .95f) * Mat4::rotation_x(kHalfPi));
                f.drum(.26f, .26f, -.09f, .09f, white, 28, false);
                f.drum(.07f, .07f, -.08f, .06f, dull, 14);
                for (int k = 0; k < 4; ++k) f.local(Mat4::rotation_z(k * kHalfPi) * at(.14f, 0, 0) * Mat4::rotation_x(.5f)).box({}, {.2f, .11f, .006f}, zinc);
                f.rod({0, .26f, 0}, {0, .5f, 0}, .01f, zinc, 6);
            }
    }

    float headLeft = -hw + .02f, headRight = -hw + .02f + 5.1f, headEave = 2.95f, headDeep = 4.4f;
    void headhouse() {
        float mid = (headLeft + headRight) / 2, half = (headRight - headLeft) / 2, y1 = hl + headDeep, pitch = .3f;
        auto top = [=, this](float u) { return headEave + (half - std::abs(u)) * pitch; };
        auto b = group("Headhouse slab", stem);
        b.box({mid, hl + headDeep / 2, -.2f}, {2 * half + .1f, headDeep + .02f, .72f}, slabwork, .015f);
        auto front = group("Headhouse gable", house, at(mid, y1, 0));
        std::vector<Hole> holes{{-1.25f, .75f, .16f, 2.4f}, {1.25f, 2.15f, 1.15f, 2.15f}};
        siding(front, seed.child("head"), -half, half, .16f, top, holes, white);
        for (int s : {-1, 1}) {
            auto w = group("Headhouse side", house, at(mid + s * half, hl + headDeep / 2, 0) * Mat4::rotation_z(-s * kHalfPi));
            std::vector<Hole> h{{-.65f, .65f, 1.15f, 2.15f}};
            siding(w, seed.child("head_side", s + 1), -headDeep / 2, headDeep / 2, .16f, [this](float) { return headEave; }, h, white);
            casement(w, 0, 1.15f, 1.3f, 1.f, 2);
            for (float e : {-1.f, 1.f}) w.as(bar).box({e * (headDeep / 2 - .05f), .014f, headEave / 2 + .08f}, {.12f, .05f, headEave - .16f}, slate, .005f);
            w.as(bar).box({0, .02f, .19f}, {headDeep, .04f, .06f}, slate, .004f);
            Vec3 lo{mid + s * (half + .32f), hl + headDeep / 2 + .1f, headEave - .32f * pitch + .05f}, hi{mid, hl + headDeep / 2 + .1f, headEave + half * pitch + .05f};
            float run = length(hi - lo), l = headDeep / 2 + .1f;
            auto r = group("Headhouse roof", roof, slope(lo, hi, Y));
            ribbed(r, seed.child("head_roof", s + 1), -l, l + .0f, [](float) { return 0.f; }, [run](float) { return run; }, slate, {}, .7f);
            screws(r, -l, l, run, zinc, poly);
            r.box({0, run / 2, -.05f}, {2 * l - .04f, run - .04f, .06f}, white);
            r.box({0, 0, -.05f}, {2 * l, .03f, .15f}, slate, .004f);
            for (float e : {-1.f, 1.f}) r.box({e * l, run / 2, -.03f}, {.03f, run, .15f}, slate, .004f);
            snowcap(r, -l, l, run);
        }
        b.as(roof).box({mid, hl + headDeep / 2 + .1f, headEave + half * pitch + .075f}, {.3f, headDeep + .2f, .02f}, slate, .006f);
        // Rolling leaf parked half open on an overhead track.
        auto d = front.as(door);
        d.box({-.25f, -.12f, 1.28f}, {2.f, .02f, 2.24f}, black);
        ribbed(d.local(at(.35f, .07f, 0)).local(upright()), seed.child("slider"), -1.05f, 1.05f, [](float) { return .2f; }, [](float) { return 2.46f; }, slate, {}, .7f, false, .8f);
        for (float s : {-1.f, 1.f}) d.box({.35f + s * 1.03f, .08f, 1.33f}, {.07f, .045f, 2.28f}, white, .004f);
        for (float z : {.22f, 1.32f, 2.45f}) d.box({.35f, .08f, z}, {2.1f, .045f, .08f}, white, .004f);
        d.box({.15f, .1f, 2.56f}, {4.0f, .1f, .11f}, dull, .008f);
        for (float s : {-1.f, 1.f}) front.as(bar).box({s * (half - .05f), .014f, headEave / 2 + .1f}, {.12f, .05f, headEave - .2f}, slate, .005f);
        front.as(bar).box({0, .02f, .19f}, {2 * half, .04f, .06f}, slate, .004f);
        casement(front, 1.7f, 1.15f, .9f, 1.f, 1);
        b.box({mid - .2f, y1 + 1.2f, -.06f}, {3.6f, 2.4f, .24f}, slabwork, .015f);
        auto f = b.as(vent).local(at(mid + 1.3f, hl + 1.5f, headEave + (half - 1.3f) * pitch));
        f.drum(.09f, .09f, 0, 1.05f, zinc, 20);
        f.drum(.16f, .03f, 1.12f, 1.24f, zinc, 20);
        for (int k = 0; k < 3; ++k) f.rod({.08f * std::cos(2.1f * k), .08f * std::sin(2.1f * k), 1}, {.1f * std::cos(2.1f * k), .1f * std::sin(2.1f * k), 1.14f}, .006f, zinc, 5);
        f.drum(.2f, .1f, .02f, .14f, dull, 20);
    }

    void casement(Rig a, float u, float z, float w, float h, int n) {
        auto f = a.as(bar).local(at(u, -.02f, z + h / 2));
        for (float s : {-1.f, 1.f}) {
            f.box({s * w / 2, .02f, 0}, {.06f, .08f, h + .06f}, slate, .004f);
            f.box({0, .02f, s * h / 2}, {w, .08f, .06f}, slate, .004f);
        }
        for (int i = 1; i < n; ++i) f.box({w * (float(i) / n - .5f), .01f, 0}, {.04f, .05f, h}, slate, .003f);
        for (int i = 0; i < n; ++i) f.as(pane).pane({w * ((i + .5f) / n - .5f), 0, 0}, w / n - .03f, h - .05f, .004f * (i + 1), glassy);
        f.box({0, -.35f, 0}, {w, .02f, h}, black);
    }

    void outside() {
        // Exhaust fans and a galvanized cistern stand against the back gables.
        auto a = group("Rear services", vent, at(0, -hl, 0) * Mat4::rotation_z(kPi));
        for (int i = 0; i < spans; ++i) {
            auto f = a.local(at(valley(i) + span / 2, .1f, 1.24f));
            for (int q = 0; q < 4; ++q) f.local(Mat4::rotation_y(q * kHalfPi)).box({0, 0, .53f}, {1.12f, .34f, .05f}, zinc, .006f);
            f.box({0, -.1f, 0}, {1.02f, .02f, 1.02f}, black);
            for (int k = 0; k < 9; ++k) f.local(at(0, .13f, (k - 4) * .113f) * Mat4::rotation_x(-.95f)).box({}, {1.02f, .12f, .006f}, alloy, 0, .1f * (k % 3 - 1));
        }
        auto t = group("Cistern", water, at(hw - 1.5f, -hl - 1.75f, .06f));
        constexpr float r = 1.05f, h = 2.05f;
        t.as(stem).drum(r + .25f, r + .25f, -.4f, .02f, cement, 48);
        Mesh shell;
        shell.default_part = water;
        shell.default_material = dull;
        constexpr int slices = 64, rows = 110;
        for (int i = 0; i <= slices; ++i)
            for (int k = 0; k <= rows; ++k) {
                float an = kTwoPi * i / slices, z = h * k / rows, rr = r + .009f * std::sin(kTwoPi * z / .0762f);
                SurfaceAttrs s;
                float wash = gradient_noise({4 * std::cos(an), 4 * std::sin(an), z * .7f}) + .4f * gradient_noise({17 * std::cos(an), 17 * std::sin(an), z});
                s.color_jitter = clampf(.6f * wash, -1, 1);
                s.wear = saturate(wear * (.3f + wash));
                shell.positions.push_back({rr * std::cos(an), rr * std::sin(an), z});
                shell.attrs.push_back(s);
                if (i == slices || k == rows) continue;
                uint32_t b = i * (rows + 1) + k, c = b + rows + 1;
                shell.indices.insert(shell.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
            }
        append_mesh(t.mesh, shell, t.frame);
        t.drum(r + .04f, .22f, h - .01f, h + .42f, zinc, 48);
        t.drum(.24f, .24f, h + .38f, h + .48f, dull, 24);
        t.rod({-.6f, r - .3f, h + .2f}, {-1.f, 1.55f, gutter - .5f}, .045f, white, 14);
        t.rod({r - .02f, 0, .2f}, {r + .2f, 0, .2f}, .035f, zinc, 12);
    }

    void setting() {
        Vec2 lo{-hw - 3.4f, -hl - 4.6f}, hi{hw + 3.4f, hl + headDeep + 5.2f};
        grade(lo, hi);
        float mid = (headLeft + headRight) / 2, y1 = hl + headDeep;
        auto soil = [&](Vec2 p) {
            Vec3 q{p.x, p.y, 0};
            float n = fbm(q * .7f, 3);
            float gap = std::max(std::abs(p.x) - hw, std::abs(p.y) - hl);
            float yardEdge = std::min({hw + 1.5f - std::abs(p.x), hi.y - .3f - p.y, p.y - hl + 1});
            float service = std::min({hw + 1.3f - std::abs(p.x), -hl + .5f - p.y, p.y - lo.y - .6f});
            float track = 0;
            if (p.y > y1 - 1)
                for (float k : {-.85f, .85f}) track = std::max(track, std::exp(-std::pow((p.x - mid - k - .035f * (p.y - y1) * (p.y - y1)) / .22f, 2.f)));
            Soil s;
            s.gravel = smoothstep(-.3f, .55f, std::max({1.15f - gap, yardEdge, service}) + .75f * n) * (.92f + .2f * n);
            float drip = std::exp(-std::pow((gap - .14f) / .1f, 2.f));
            s.mud = saturate(.32f * track * (.8f + n) + .3f * drip);
            s.z = -.02f * track + .008f * n;
            s.damp = .3f * drip;
            return s;
        };
        yard(lo, hi, soil, [&](Vec2 p, float r) {
            if (std::abs(p.x) < hw + .1f + r && std::abs(p.y) < hl + .1f + r) return true;
            if (std::abs(p.x - mid) < 2.6f + r && p.y > hl && p.y < y1 + .1f + r) return true;
            if (std::abs(p.x - mid + .2f) < 1.8f + r && p.y > y1 && p.y < y1 + 2.4f + r) return true;
            return std::hypot(p.x - hw + 1.5f, p.y + hl + 1.75f) < 1.32f + r;
        }, 9, 9);
        fringe("east", {hw + .1f, -hl, 0}, {hw + .1f, hl, 0}, 5, .2f, .8f);
        fringe("west", {-hw - .1f, hl, 0}, {-hw - .1f, -hl, 0}, 5, .2f, .8f);
        fringe("rear", {-hw, -hl - .1f, 0}, {hw, -hl - .1f, 0}, 4, .2f, .8f);
    }

    void build() {
        frame();
        glazing();
        shading();
        planting();
        headhouse();
        outside();
        setting();
        complete(gutter * .62f, 44, 64000, [&](Vec3 p) {
            if (std::abs(p.x) < hw - .02f && std::abs(p.y) < hl - .02f) return p.z < gutter ? .55f : .9f;
            return .95f;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    Glasshouse(asset, seed, env, params, "commercial_glass_greenhouse").build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("commercial_glass_greenhouse", "building.agricultural",
                    "Three-span Venlo glasshouse with propped ridge vents, planted benches and a steel headhouse",
                    generate)
