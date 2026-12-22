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

// Tunnel-ventilated broiler house. The fan gable faces +y; cool cells sit at the far end.
struct PoultryHouse : Site {
    using Site::Site;
    float hw = .5f * param("width", 12, 10.5f, 16);
    float hl = .5f * param("length", 42, 26, 80);
    float eave = param("eave_height", 2.75f, 2.4f, 3.4f);
    static constexpr float pitch = .31f, over = .42f, curb = .34f;
    float ridge = eave + hw * pitch;

    PartId base = part("Stem wall and pads", "building.foundation");
    PartId wall = part("Ribbed sidewall steel", "building.wall");
    PartId trim = part("Formed trim and doors", "building.trim");
    PartId roof = part("Ribbed roof steel", "building.roof");
    PartId ridgeVent = part("Continuous ridge vent", "building.ventilation");
    PartId fans = part("Tunnel exhaust fans", "building.exhaust_fan");
    PartId inlets = part("Sidewall air inlets", "building.ventilation");
    PartId cells = part("Evaporative cool cells", "building.cooling");
    PartId bin = part("Bulk feed bins", "silo.wall");
    PartId auger = part("Fill auger", "silo.conveyor");
    PartId service = part("Electrical service", "building.utility");

    MaterialId white = finish(B::GalvanizedSteel, "arctic_white_enamel", {.56f, .565f, .54f}, .58f, .42f, 0,
                              {.21f, .165f, .115f});
    MaterialId alume = finish(B::GalvanizedSteel, "aged_galvalume", {.37f, .385f, .39f}, .3f, .44f, .72f,
                              {.2f, .16f, .12f});
    MaterialId zinc = finish(B::GalvanizedSteel, "spangled_zinc", {.40f, .415f, .42f}, .3f, .4f, .84f,
                             {.2f, .125f, .075f});
    MaterialId dull = finish(B::GalvanizedSteel, "zinc_carbonate", {.27f, .285f, .285f}, .24f, .53f, .7f,
                             {.17f, .1f, .06f});
    MaterialId blue = finish(B::GalvanizedSteel, "trim_blue_enamel", {.045f, .085f, .155f}, .2f, .42f, 0,
                             {.13f, .12f, .1f});
    MaterialId poly = finish(B::DefaultNeutral, "uv_black_polyethylene", {.035f, .036f, .037f}, .052f, .48f, 0,
                             {.15f, .125f, .095f});
    MaterialId pad = finish(B::WeatheredTimber, "cellulose_pad", {.105f, .066f, .036f}, .24f, .93f, 0,
                            {.17f, .155f, .125f});
    MaterialId pvc = finish(B::GalvanizedSteel, "sunburnt_pvc", {.58f, .56f, .5f}, .6f, .4f, 0);
    MaterialId rust = mat_id(B::RustedSteel), black = mat_id(B::DarkInterior), cement = mat_id(B::WeatheredConcrete);
    MaterialId tire = finish(B::AsphaltWeathered, "vulcanized_rubber", {.03f, .029f, .028f}, .045f, .85f);

    Mat4 side(int s) const { return at(s * hw, 0, 0) * Mat4::rotation_z(-s * kHalfPi); }
    Mat4 end(int s) const { return at(0, s * hl, 0) * Mat4::rotation_z(s > 0 ? 0 : kPi); }
    float top(float x) const { return ridge - std::abs(x) * pitch; }
    // Distance along a sidewall in its own frame for a world y.
    static float run(int s, float y) { return -s * y; }

    static constexpr float fan = 1.38f;
    std::array<float, 6> fanline{-4.62f, -3.05f, -1.48f, 1.48f, 3.05f, 4.62f};

    // A shutter fan: galvanized orifice box, belt rotor and flared discharge cone.
    void tunnelfans() {
        Prototype body;
        body.name = "Tunnel fan housing and cone";
        Rig f{body.meshes.emplace_back(), fans};
        constexpr float h = fan / 2;
        for (int q = 0; q < 4; ++q) {
            auto e = f.local(Mat4::rotation_y(q * kHalfPi));
            e.box({0, .02f, h - .025f}, {fan, .34f, .05f}, zinc, .006f);
            e.box({0, .186f, h - .06f}, {fan, .012f, .12f}, zinc, .003f);
            // Square to round infill
            Mesh corner;
            corner.default_material = dull;
            corner.default_part = fans;
            corner.positions.push_back({h, .17f, h});
            for (int k = 0; k <= 10; ++k) {
                float a = kHalfPi * k / 10;
                corner.positions.push_back({.625f * std::sin(a), .17f, .625f * std::cos(a)});
                if (k) corner.indices.insert(corner.indices.end(), {0, uint32_t(k), uint32_t(k + 1)});
            }
            append_mesh(e.mesh, corner, e.frame);
        }
        // Molded cone, two thicknesses with a rolled lip and stiffening hoops.
        auto axis = f.local(at(0, .17f, 0) * Mat4::rotation_x(-kHalfPi));
        axis.drum(.63f, .72f, 0, .56f, poly, 56, false);
        Mesh lining = geom_ops::make_cylinder(.622f, .712f, .56f, 56, 1, poly, fans, false);
        for (size_t i = 0; i < lining.indices.size(); i += 3) std::swap(lining.indices[i], lining.indices[i + 1]);
        lining.normals.clear();
        geom_ops::compute_tangents(lining);
        append_mesh(f.mesh, lining, axis.frame);
        append_mesh(f.mesh, geom_ops::make_hollow_cylinder(.7f, .738f, .03f, 56, 1, poly, fans), axis.frame * at(0, 0, .545f));
        for (float z : {.16f, .34f}) append_mesh(f.mesh, geom_ops::make_hollow_cylinder(.63f + .16f * z, .652f + .16f * z, .02f, 56, 1, poly, fans), axis.frame * at(0, 0, z));
        // Wire guard rings on radial stays.
        for (int k = 1; k <= 9; ++k) {
            float r = .07f * k, z = .46f;
            for (int i = 0; i < 28; ++i) {
                float a = kTwoPi * i / 28, b = kTwoPi * (i + 1) / 28;
                axis.rod({r * std::cos(a), r * std::sin(a), z}, {r * std::cos(b), r * std::sin(b), z}, .0021f, zinc, 4);
            }
        }
        for (int i = 0; i < 8; ++i) {
            float a = kTwoPi * i / 8;
            axis.rod({.05f * std::cos(a), .05f * std::sin(a), .463f}, {.7f * std::cos(a), .7f * std::sin(a), .463f}, .0032f, zinc, 5);
        }
        // Butterfly damper stays and motor frame behind the rotor.
        f.box({0, -.02f, 0}, {.07f, .05f, fan - .1f}, dull, .004f);
        f.box({.21f, -.02f, -.38f}, {.17f, .2f, .2f}, blue, .02f);
        auto& housing = repeat(std::move(body));

        Prototype wheel;
        wheel.name = "Six-blade propeller";
        Rig w{wheel.meshes.emplace_back(), fans};
        for (int i = 0; i < 6; ++i) {
            Mesh blade;
            blade.default_material = zinc;
            blade.default_part = fans;
            for (int j = 0; j <= 8; ++j)
                for (int k = 0; k <= 5; ++k) {
                    float r = lerpf(.1f, .59f, j / 8.f), chord = lerpf(.13f, .25f, std::sin(kHalfPi * j / 8.f));
                    float twist = lerpf(.92f, .42f, j / 8.f), u = (k / 5.f - .5f) * chord, camber = .045f * (1 - 4 * (k / 5.f - .5f) * (k / 5.f - .5f));
                    blade.positions.push_back({r, u * std::cos(twist), u * std::sin(twist) + camber});
                    if (j == 8 || k == 5) continue;
                    uint32_t b = j * 6 + k;
                    blade.indices.insert(blade.indices.end(), {b, b + 6, b + 7, b, b + 7, b + 1});
                }
            append_mesh(w.mesh, blade, Mat4::rotation_z(kTwoPi * i / 6));
        }
        w.drum(.13f, .13f, -.05f, .02f, dull, 24);
        w.drum(.035f, .035f, -.09f, .06f, dull, 14);
        auto& rotor = repeat(std::move(wheel));

        Prototype louvre;
        louvre.name = "Shutter blades";
        Rig l{louvre.meshes.emplace_back(), fans};
        for (int j = 0; j < 11; ++j)
            l.local(at(0, 0, (j - 5) * .115f) * Mat4::rotation_x(-.38f)).box({0, 0, -.05f}, {fan - .12f, .006f, .12f}, dull, 0, .12f * (j % 3 - 1));
        for (float s : {-1.f, 1.f}) l.box({s * .3f, .02f, 0}, {.02f, .02f, fan - .1f}, zinc);
        auto& shutter = repeat(std::move(louvre));

        auto g = end(1);
        InstanceState st;
        st.snow = env.snow_load;
        st.moisture = .2f * env.moisture;
        for (size_t i = 0; i < fanline.size(); ++i) {
            Rng r(seed.child("fan", i));
            float spin = r.range(0, kTwoPi), shade = r.range(.86f, 1.06f), grime = r.range(.25f, .75f) * wear;
            st.tint_scale = Vec3(shade);
            st.weathering = grime;
            Mat4 hub = g * at(fanline[i], 0, curb + .24f + fan / 2);
            housing.add(hub, st);
            rotor.add(hub * at(0, .27f, 0) * Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(spin), st);
            shutter.add(hub * at(0, -.09f, 0), st);
        }
    }

    void shell() {
        auto b = group("Stem wall", base);
        for (int s : {-1, 1}) {
            b.local(side(s)).box({0, -.07f, (curb - .75f) / 2}, {2 * hl + .02f, .18f, curb + .75f}, cement, .012f);
            b.local(end(s)).box({0, -.07f, (curb - .75f) / 2}, {2 * hw + .02f, .18f, curb + .75f}, cement, .012f);
        }
        b.box({0, 0, .02f}, {2 * hw - .3f, 2 * hl - .3f, .1f}, black);

        for (int s : {-1, 1}) {
            // Cool cells run a third of the house at the inlet end.
            float c0 = -hl + 1.2f, c1 = -hl + 1.2f + .28f * 2 * hl;
            float a0 = std::min(run(s, c0), run(s, c1)), a1 = std::max(run(s, c0), run(s, c1));
            float door = run(s, hl - 4.2f);
            auto a = group("Sidewall", wall, side(s));
            std::vector<Hole> holes{{a0, a1, curb + .32f, curb + 1.9f}, {door - .5f, door + .5f, curb, curb + 2.08f}};
            siding(a, seed.child("side", s + 1), -hl, hl, curb, [this](float) { return eave + .02f; }, holes, white, {}, .9f);
            coolcell(a.as(cells), a0, a1);
            personnel(a, door, seed.child("side_door", s + 1));
            a.as(trim).box({0, .018f, curb + .02f}, {2 * hl, .045f, .06f}, blue, .004f);
            a.as(trim).box({0, .016f, eave - .08f}, {2 * hl, .034f, .14f}, blue, .004f);
            for (float e : {-1.f, 1.f}) a.as(trim).box({e * (hl - .06f), .014f, (curb + eave) / 2}, {.14f, .05f, eave - curb}, blue, .005f);
            for (float y = -hl + 2.2f; y < hl - 1; y += 2.44f) {
                float u = run(s, y);
                if (std::abs(u - door) < 1.1f) continue;
                hood(a.as(inlets).local(at(u, .02f, eave - .36f)));
            }
        }
        for (int s : {-1, 1}) {
            auto a = group("End wall", wall, end(s));
            std::vector<Hole> holes;
            if (s > 0) {
                for (float u : fanline) holes.push_back({u - fan / 2 + .03f, u + fan / 2 - .03f, curb + .27f, curb + .21f + fan});
                holes.push_back({-.5f, .5f, curb, curb + 2.08f});
            } else {
                holes.push_back({-1.8f, 1.8f, .1f, 2.95f});
            }
            siding(a, seed.child("gable", s + 1), -hw, hw, curb, [this](float u) { return top(u) + .0f; }, holes, white, {}, .9f);
            for (float e : {-1.f, 1.f}) a.as(trim).box({e * (hw - .06f), .014f, (curb + eave) / 2}, {.14f, .05f, eave - curb}, blue, .005f);
            a.as(trim).box({0, .018f, curb + .02f}, {2 * hw, .045f, .06f}, blue, .004f);
            if (s > 0) {
                personnel(a, 0, seed.child("fan_door"));
                a.as(trim).box({0, .026f, curb + .27f + fan + .11f}, {2 * hw - .3f, .05f, .1f}, blue, .004f);
                // Conduit drops to each motor from a header raceway.
                auto e = a.as(service);
                float z = curb + .27f + fan + .28f;
                e.rod({-4.62f, .045f, z}, {4.62f, .045f, z}, .014f, zinc, 8);
                for (float u : fanline) {
                    e.box({u, .05f, z}, {.11f, .07f, .11f}, dull, .008f);
                    e.rod({u, .05f, z}, {u, .05f, curb + .24f + fan}, .011f, zinc, 8);
                }
                auto lamp = e.local(at(0, .02f, curb + 2.75f));
                lamp.box({0, .03f, 0}, {.12f, .05f, .16f}, dull, .01f);
                lamp.rod({0, .05f, .02f}, {0, .32f, .1f}, .017f, dull);
                lamp.local(at(0, .34f, .0f)).drum(.13f, .05f, 0, .12f, dull, 20);
            } else {
                cleanout(a);
            }
        }
    }

    void personnel(Rig a, float u, Seed key) {
        auto d = a.as(trim).local(at(u, 0, curb));
        d.box({0, -.045f, 1.03f}, {.95f, .045f, 2.02f}, white, .004f, -.2f);
        for (float s : {-1.f, 1.f}) d.box({s * .505f, .015f, 1.05f}, {.085f, .11f, 2.14f}, blue, .005f);
        d.box({0, .015f, 2.1f}, {1.1f, .11f, .085f}, blue, .005f);
        d.box({0, -.018f, 1.05f}, {.72f, .012f, .06f}, white, .003f);
        d.box({0, -.02f, .13f}, {.82f, .009f, .2f}, dull, .002f);
        d.rod({.36f, -.02f, .98f}, {.36f, .05f, .98f}, .022f, dull, 12);
        d.box({.36f, .05f, .98f}, {.12f, .018f, .02f}, dull, .004f);
        for (float z : {.25f, 1.05f, 1.8f}) d.box({-.45f, -.012f, z}, {.03f, .02f, .1f}, dull);
        d.local(at(0, .2f, 2.2f) * Mat4::rotation_x(-.3f)).box({}, {1.25f, .44f, .02f}, blue, .004f);
        d.as(base).box({0, .55f, -curb + .02f}, {1.5f, 1.05f, .3f}, slabwork, .015f);
    }

    void hood(Rig a) {
        a.local(at(0, .085f, .07f) * Mat4::rotation_x(-.62f)).box({}, {1.16f, .21f, .012f}, white, .002f);
        for (float s : {-1.f, 1.f}) a.box({s * .575f, .06f, .02f}, {.012f, .13f, .16f}, white, .002f);
        a.box({0, .004f, 0}, {1.1f, .012f, .15f}, black);
    }

    void coolcell(Rig a, float u0, float u1) {
        float mid = (u0 + u1) / 2, len = u1 - u0, z0 = curb + .32f, z1 = curb + 1.9f;
        // Pad flutes are individual sheets standing on edge in 0.3 m modules.
        int n = int(len / .3f);
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("pad", i + int(u0 * 10)));
            float w = len / n, u = u0 + (i + .5f) * w, tone = r.range(-.45f, .35f), out = r.range(-.006f, .006f);
            a.box({u, .02f + out, (z0 + z1) / 2}, {w - .008f, .15f, z1 - z0}, pad, .004f, tone);
            for (int k = 0; k < 7; ++k) a.box({u + (k - 3) * w / 7, .096f + out, (z0 + z1) / 2}, {.008f, .012f, z1 - z0 - .02f}, pad, 0, tone - .35f);
        }
        a.box({mid, .04f, z1 + .045f}, {len + .12f, .22f, .11f}, dull, .008f);
        a.box({mid, .05f, z0 - .07f}, {len + .12f, .26f, .15f}, dull, .008f);
        a.rod({u0, .13f, z1 + .12f}, {u1, .13f, z1 + .12f}, .04f, pvc, 14);
        a.rod({u0 + .3f, .17f, z0 - .17f}, {u1, .17f, z0 - .17f}, .04f, pvc, 14);
        for (float u = u0 + .4f; u < u1; u += 2.4f) {
            a.box({u, .13f, z1 + .12f}, {.03f, .1f, .1f}, zinc, .004f);
            a.beam({u, .03f, z0 - .14f}, {u, .24f, z0 - .1f}, .05f, .03f, zinc);
        }
        a.rod({u0 + .3f, .17f, z0 - .17f}, {u0 + .3f, .17f, z1 + .12f}, .032f, pvc, 14);
        a.as(base).box({u0 + .3f, .45f, .06f}, {.7f, .7f, .16f}, cement, .015f);
        a.local(at(u0 + .3f, .45f, .14f)).drum(.24f, .26f, 0, .5f, poly, 28);
    }

    void cleanout(Rig a) {
        auto d = a.as(trim).local(at(0, 0, .1f));
        for (float s : {-1.f, 1.f}) {
            auto leaf = d.local(at(s * .9f, .05f, 0));
            ribbed(leaf.as(trim).local(upright()), seed.child("leaf", s + 1), -.88f, .88f, [](float) { return .04f; },
                   [](float) { return 2.8f; }, white, {}, .7f, false, .9f);
            for (float k : {-1.f, 1.f}) leaf.box({k * .85f, .012f, 1.42f}, {.07f, .035f, 2.78f}, blue, .004f);
            for (float z : {.06f, 1.42f, 2.78f}) leaf.box({0, .012f, z}, {1.7f, .035f, .08f}, blue, .004f);
            leaf.beam({-s * .8f, .02f, .12f}, {s * .8f, .02f, 1.36f}, .02f, .05f, blue);
        }
        d.box({0, .1f, 2.95f}, {4.0f, .11f, .12f}, dull, .008f);
        d.box({0, -.1f, 1.4f}, {3.6f, .02f, 2.8f}, black);
        for (float s : {-1.f, 1.f}) d.box({s * 1.86f, .02f, 1.42f}, {.14f, .07f, 2.9f}, blue, .005f);
    }

    void roofing() {
        float len = hl + .22f, r = std::hypot(hw + over, (hw + over) * pitch);
        for (int s : {-1, 1}) {
            Vec3 lo{s * (hw + over), 0, top(hw + over) + .07f}, hi{0, 0, ridge + .07f};
            auto a = group("Roof plane", roof, slope(lo, hi, Y));
            ribbed(a, seed.child("roof", s + 1), -len, len, [](float) { return 0.f; }, [r](float) { return r - .13f; }, alume, {}, .8f);
            screws(a, -len, len, r - .15f, zinc, tire, .76f);
            a.as(trim).box({0, r / 2, -.045f}, {2 * len - .02f, r - .05f, .05f}, dull);
            a.as(trim).box({0, .0f, -.05f}, {2 * len, .03f, .15f}, blue, .004f);
            for (float e : {-1.f, 1.f}) {
                a.as(trim).box({e * len, r / 2, -.03f}, {.03f, r, .15f}, blue, .004f);
                a.as(trim).box({e * (len - .05f), r / 2, .024f}, {.12f, r, .012f}, blue, .003f);
            }
            snowcap(a, -len, len, r - .1f);
            // Soffit closes the eave overhang.
            auto w = group("Soffit", trim, side(s));
            w.box({0, over / 2, eave - .125f}, {2 * hl, over, .012f}, white);
        }
        // The vent stands on a baffled curb with bird mesh under a folded cap.
        auto v = group("Ridge vent", ridgeVent);
        float z = ridge + .07f;
        v.box({0, 0, z + .06f}, {.24f, 2 * len - .5f, .14f}, black);
        for (float s : {-1.f, 1.f}) {
            v.box({s * .235f, 0, z + .04f}, {.012f, 2 * len - .4f, .11f}, zinc, .002f);
            v.local(at(s * .15f, 0, z + .2f) * Mat4::rotation_y(s * std::atan(pitch * 1.1f))).box({}, {.36f, 2 * len - .34f, .012f}, zinc, .002f, .05f * s);
            v.box({s * .325f, 0, z + .125f}, {.012f, 2 * len - .34f, .055f}, zinc, .002f);
        }
        for (float y = -len + .4f; y < len - .3f; y += .61f)
            for (float s : {-1.f, 1.f}) v.box({s * .24f, y, z + .12f}, {.025f, .03f, .14f}, dull);
        // Cap joints every ten feet catch light from above.
        for (float y = -len + 3.05f; y < len; y += 3.05f)
            for (float s : {-1.f, 1.f})
                v.local(at(s * .15f, y, z + .209f) * Mat4::rotation_y(s * std::atan(pitch * 1.1f))).box({}, {.37f, .07f, .008f}, dull, .002f);
        v.box({0, len - .22f, z + .1f}, {.62f, .02f, .2f}, zinc, .003f);
        v.box({0, -len + .22f, z + .1f}, {.62f, .02f, .2f}, zinc, .003f);
    }

    // Corrugated hopper bin on braced legs with a hinged fill lid.
    void feedbin(Rig a, Seed key, float radius) {
        constexpr float legs = 2.35f, ringH = .81f;
        constexpr int rings = 4, slices = 72;
        float shoulder = legs + rings * ringH;
        for (int j = 0; j < rings; ++j) {
            Rng r(key.child("ring", j));
            float shade = r.range(-.3f, .3f), off = r.range(-20, 20), age = wear * r.range(.3f, 1.1f);
            Mesh m;
            m.default_material = r.chance(.35f) ? dull : zinc;
            m.default_part = bin;
            constexpr int rows = 48;
            for (int i = 0; i <= slices; ++i)
                for (int k = 0; k <= rows; ++k) {
                    float a0 = kTwoPi * i / slices, z = ringH * k / rows;
                    float rr = radius + .0075f * std::sin(kTwoPi * z / .1012f);
                    Vec3 d{std::cos(a0), std::sin(a0), 0};
                    float wash = gradient_noise({d.x * 7 + off, d.y * 7, z * .8f}) + .4f * gradient_noise({d.x * 23, d.y * 23, z + off});
                    SurfaceAttrs t;
                    t.color_jitter = clampf(shade + .5f * wash, -1, 1);
                    t.wear = saturate(age * (.3f + wash + .7f * smoothstep(ringH - .08f, ringH, z)));
                    t.drip_factor = t.wear;
                    m.positions.push_back(d * rr + Z * (legs + ringH * j + z));
                    m.attrs.push_back(t);
                    if (i == slices || k == rows) continue;
                    uint32_t b = i * (rows + 1) + k, c = b + rows + 1;
                    m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
                }
            append_mesh(a.mesh, m, a.frame);
            a.local(at(0, 0, legs + ringH * j)).drum(radius + .014f, radius + .014f, -.03f, .03f, dull, slices, false);
        }
        a.drum(.17f, radius + .006f, .82f, legs, zinc, slices, false);
        a.drum(radius + .016f, radius + .016f, legs - .05f, legs + .05f, dull, slices, false);
        // Lapped hopper gores
        for (int i = 0; i < 12; ++i) {
            float t = kTwoPi * i / 12;
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.rod(d * (radius + .008f) + Z * legs, d * .175f + Z * .83f, .008f, dull, 5);
        }
        a.drum(.2f, .2f, .74f, .84f, dull, 20);
        a.box({0, 0, .64f}, {.34f, .34f, .24f}, poly, .02f);
        // Conical deck with raised ribs and a lid operated from the ground.
        float peak = shoulder + radius * .66f;
        a.drum(radius + .07f, .32f, shoulder - .02f, peak, zinc, slices, false);
        for (int i = 0; i < 18; ++i) {
            float t = kTwoPi * i / 18;
            Vec3 d{std::cos(t), std::sin(t), 0};
            a.rod(d * (radius + .07f) + Z * (shoulder - .01f), d * .32f + Z * (peak + .01f), .013f, dull, 6);
        }
        a.drum(.34f, .34f, peak - .03f, peak + .12f, dull, 28);
        a.local(at(0, 0, peak + .12f)).drum(.39f, .1f, 0, .1f, zinc, 28);
        a.box({.36f, 0, peak + .13f}, {.14f, .1f, .03f}, dull);
        for (int i = 0; i < 6; ++i) {
            auto l = a.local(Mat4::rotation_z(kTwoPi * i / 6 + .26f));
            l.box({radius + .035f, 0, (shoulder - .5f) / 2 + .03f}, {.07f, .09f, shoulder - .45f}, dull, .006f, .1f * (i % 3 - 1));
            l.box({radius + .035f, 0, .075f}, {.2f, .2f, .018f}, dull, .003f);
            for (float k : {-.06f, .06f}) l.rod({radius + .035f + k, k, .08f}, {radius + .035f + k, k, .13f}, .009f, rust, 6);
            float t = kTwoPi / 6, rr = radius + .035f;
            Vec3 p{rr, 0, .45f}, q{rr * std::cos(t), rr * std::sin(t), 1.95f};
            l.rod(p, q, .012f, dull, 6);
            l.rod({p.x, p.y, q.z}, {q.x, q.y, p.z}, .012f, dull, 6);
            l.rod({p.x, p.y, 2.05f}, {q.x, q.y, 2.05f}, .016f, dull, 6);
        }
        // Ladder up the shell and over the deck.
        auto l = a.as(auger).local(Mat4::rotation_z(-2.2f));
        for (float s : {-1.f, 1.f}) {
            l.box({radius + .19f, s * .2f, (1.3f + shoulder + .1f) / 2}, {.03f, .02f, shoulder - 1.2f}, zinc);
            l.beam({radius + .19f, s * .2f, shoulder + .1f}, {.42f, s * .2f, peak + .16f}, .02f, .03f, zinc);
            for (float z = legs; z <= shoulder; z += ringH) l.box({radius + .1f, s * .2f, z}, {.2f, .03f, .02f}, dull);
        }
        for (float z = 1.4f; z < shoulder; z += .3f) l.rod({radius + .19f, -.2f, z}, {radius + .19f, .2f, z}, .011f, zinc, 6);
        for (int i = 1; i < 5; ++i) {
            Vec3 p = lerp({radius + .19f, 0, shoulder + .1f}, {.42f, 0, peak + .16f}, i / 5.f);
            l.rod(p - Y * .2f, p + Y * .2f, .011f, zinc, 6);
        }
    }

    float binX = -hw - 3.05f, binR = param("bin_radius", 1.24f, .9f, 1.5f);
    std::array<float, 2> binY{hl - 3.1f, hl - 6.75f};
    void storage() {
        auto a = group("Feed bins", bin);
        auto p = group("Bin pads", base);
        p.box({binX, (binY[0] + binY[1]) / 2, -.1f}, {3.7f, 7.4f, .36f}, slabwork, .02f);
        for (int i = 0; i < 2; ++i) feedbin(a.local(at(binX, binY[i], .06f)), seed.child("bin", i), binR);
        // Flex auger tubes sweep from both boots into the sidewall.
        auto g = a.as(auger);
        for (int i = 0; i < 2; ++i) {
            Vec3 boot{binX, binY[i], .7f}, mid{binX + 1.1f, binY[i] - .1f, 1.15f}, in{-hw + .1f, binY[i] - .25f, 2.12f};
            g.rod(boot, mid, .062f, poly, 18);
            g.rod(mid, in, .062f, pvc, 18);
            g.rod(lerp(mid, in, .02f), lerp(mid, in, .05f), .08f, dull, 18);
            g.rod(in - X * .02f - Z * .02f, in + X * .02f, .13f, zinc, 20);
            g.rod(boot - X * .42f, boot - X * .1f, .09f, blue, 18);
            Vec3 hang = lerp(mid, in, .5f);
            g.rod(hang, {hang.x, hang.y, .1f}, .02f, dull, 8);
            g.box({hang.x, hang.y, .09f}, {.16f, .16f, .02f}, dull);
        }
        // A catwalk rail ties both fill lids together.
        float lid = .06f + 2.35f + 4 * .81f + binR * .66f + .3f;
        g.beam({binX, binY[0], lid}, {binX, binY[1], lid}, .06f, .05f, dull);
        for (float s : {-1.f, 1.f}) g.rod({binX + s * .3f, binY[0] - .4f, lid + .02f}, {binX + s * .3f, binY[1] + .4f, lid + .02f}, .02f, zinc, 8);

        auto e = group("Service entrance", service, side(1));
        float u = run(1, hl - 6.f);
        e.box({u, .09f, 1.55f}, {.5f, .17f, .85f}, dull, .012f);
        e.box({u + .5f, .08f, 1.6f}, {.3f, .15f, .4f}, dull, .012f);
        e.local(at(u + .5f, .15f, 1.66f) * Mat4::rotation_x(-kHalfPi)).drum(.08f, .07f, 0, .08f, mat_id(B::ArchitecturalGlass), 20);
        e.rod({u, .07f, 1.98f}, {u, .07f, eave - .15f}, .026f, zinc, 10);
        for (float k : {-.15f, .15f}) e.rod({u + k, .07f, 1.12f}, {u + k, .07f, -.1f}, .022f, zinc, 10);
        e.as(base).box({u + 2.3f, .95f, .05f}, {1.9f, 1.05f, .2f}, slabwork, .015f);
        auto gen = e.local(at(u + 2.3f, .95f, .14f));
        gen.box({0, 0, .56f}, {1.65f, .78f, 1.05f}, white, .03f);
        for (int j = 0; j < 8; ++j) gen.local(at(-.42f, .395f, .3f + .08f * j) * Mat4::rotation_x(-.6f)).box({}, {.55f, .05f, .008f}, dull);
        gen.box({.4f, .394f, .55f}, {.6f, .012f, .8f}, white, .004f, -.3f);
        gen.rod({.6f, .1f, 1.05f}, {.6f, .1f, 1.36f}, .04f, rust, 14);
    }

    void setting() {
        Vec2 lo{-hw - 6.6f, -hl - 4.6f}, hi{hw + 3.4f, hl + 5.4f};
        grade(lo, hi);
        auto a = group("Clean-out slab", base, end(-1));
        a.box({0, 1.5f, -.08f}, {4.6f, 2.95f, .3f}, slabwork, .02f);
        auto f = group("Fan apron", base, end(1));
        f.box({0, .82f, -.09f}, {2 * hw - .4f, 1.5f, .24f}, slabwork, .02f);
        for (float u = -hw + 2.4f; u < hw - 1; u += 2.4f) f.box({u, .82f, .0302f}, {.012f, 1.49f, .002f}, black);
        auto lane = [&](Vec2 p) {
            // Trucks run the bin side, then wrap both ends of the house.
            float x = p.x + hw + 4.7f - .25f * std::sin(p.y * .11f);
            float along = 1.55f - std::abs(x);
            float front = std::min(p.y - hl - .3f, hl + 4.6f - p.y);
            front = std::min(front, hw + 1.6f - p.x);
            float back = std::min(-hl + .2f - p.y, hw + .6f - p.x);
            float pads = std::min({p.x - binX + 2.3f, -hw + .3f - p.x, p.y - binY[1] + 2.3f});
            return std::max({along, front, back, pads});
        };
        auto soil = [&](Vec2 p) {
            Vec3 q{p.x, p.y, 0};
            float n = fbm(q * .6f, 3);
            float x = p.x + hw + 4.7f - .25f * std::sin(p.y * .11f);
            float track = std::exp(-std::pow((std::abs(x) - .85f) / .26f, 2.f));
            float bend = p.y - hl - 2.9f;
            track = std::max(track * smoothstep(hl + 3, hl, p.y), std::exp(-std::pow((std::abs(bend) - .85f) / .26f, 2.f)) * smoothstep(-hw - 4.8f, -hw - 3.2f, p.x) * smoothstep(hw + 1, hw - 3, p.x));
            float gap = std::max(std::abs(p.x) - hw, std::abs(p.y) - hl);
            float drip = std::exp(-std::pow((gap - over) / .16f, 2.f));
            Soil s;
            s.gravel = smoothstep(-.3f, .6f, std::max(lane(p), .55f - gap) + .7f * n) * (.9f + .25f * n);
            s.gravel *= 1 - .34f * smoothstep(.5f, .15f, std::abs(x)) * smoothstep(hl + 1, hl - 2, p.y);
            // Exhaust lays feather dust and litter fines beyond the cones.
            float plume = smoothstep(hw + .5f, hw - 2, std::abs(p.x)) * smoothstep(hl, hl + 1, p.y) * std::exp(-.35f * std::max(0.f, p.y - hl - 1));
            s.mud = saturate(.38f * track * (.8f + n) + .34f * drip + .42f * plume * (.7f + n));
            s.z = -.03f * track - .02f * drip + .008f * n;
            s.damp = .5f * drip;
            return s;
        };
        yard(lo, hi, soil, [&](Vec2 p, float r) {
            if (std::abs(p.x) < hw + r && std::abs(p.y) < hl + r) return true;
            if (std::abs(p.x) < hw - .2f + r && p.y > hl && p.y < hl + 1.57f + r) return true;
            if (std::abs(p.x) < 2.3f + r && p.y < -hl && p.y > -hl - 3 - r) return true;
            return std::abs(p.x - binX) < 1.85f + r && std::abs(p.y - (binY[0] + binY[1]) / 2) < 3.7f + r;
        }, 8, 7, .24f);
        fringe("east", {hw + .02f, -hl, 0}, {hw + .02f, hl - 5, 0}, 9);
        fringe("west", {-hw - .02f, hl - 9, 0}, {-hw - .02f, -hl, 0}, 9);
        fringe("pad", {binX - 1.85f, binY[1] - 3.7f + 3.6f, 0}, {binX + 1.85f, binY[1] - 3.7f + 1.8f, 0}, 5, .2f, .8f);
    }

    void build() {
        shell();
        tunnelfans();
        roofing();
        storage();
        setting();
        complete(eave * .75f, 62, 58000, [&](Vec3 p) {
            if (std::abs(p.x) < hw - .06f && std::abs(p.y) < hl - .06f && p.z < top(p.x) + .02f) return .04f;
            if (std::abs(p.x) < hw + over && std::abs(p.y) < hl + .2f && p.z < eave + .02f)
                return .9f - .5f * smoothstep(eave - 1, eave, p.z);
            return .96f;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    PoultryHouse(asset, seed, env, params, "commercial_poultry_house").build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("commercial_poultry_house", "building.agricultural",
                    "Tunnel-ventilated poultry house with six cone fans, cool cells, ridge vent and twin feed bins",
                    generate)
