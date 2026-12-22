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

// Ridge along x. Cows enter from the holding pen at -x and milk leaves by the +y tank room.
struct Dairy : Site {
    using Site::Site;
    float hl = .5f * param("length", 24, 18, 40);
    float hd = .5f * param("depth", 14, 11, 18);
    float eave = param("eave_height", 3.55f, 3.f, 4.4f);
    float drawn = param("curtain", .42f, .05f, 1);
    static constexpr float pitch = .27f, over = .62f, dado = 1.2f, monitor = 1.25f, lift = .82f;
    float ridge = eave + .16f + hd * pitch;
    float mx0 = hl - 7.6f, mx1 = hl - 1.1f, md = 4.4f; // Milk room footprint on the +y wall.
    float penOut = -hl - 7.6f, penHalf = hd - 1.4f;

    PartId base = part("Footings and slabs", "building.foundation");
    PartId block = part("Painted concrete block", "building.wall");
    PartId joint = part("Block joints", "building.mortar");
    PartId metal = part("Ribbed gable steel", "building.wall");
    PartId frame = part("Rigid frames and trim", "building.framing");
    PartId curtain = part("Ventilation curtains", "building.curtain");
    PartId roof = part("Ribbed roof steel", "building.roof");
    PartId crown = part("Ridge monitor", "building.skylight");
    PartId doors = part("Doors and sash", "building.door");
    PartId parlor = part("Stalls and parlor pit", "building.interior");
    PartId milk = part("Stainless milk storage", "storage.tank");
    PartId plant = part("Refrigeration units", "building.hvac");
    PartId pen = part("Tubular corral gates", "infrastructure.fence");
    PartId yardslab = part("Holding pen slab", "ground.concrete");
    PartId trough = part("Stock tank", "agriculture.trough");

    MaterialId paint = finish(B::WeatheredConcrete, "whitewashed_block", {.52f, .515f, .475f}, .56f, .78f, 0, {.19f, .165f, .115f});
    MaterialId plaster = finish(B::LimeMortar, "painted_joint", {.40f, .395f, .36f}, .45f, .88f, 0, {.15f, .13f, .09f});
    MaterialId white = finish(B::GalvanizedSteel, "polar_white_enamel", {.55f, .555f, .53f}, .57f, .43f, 0, {.2f, .15f, .1f});
    MaterialId roofing = finish(B::GalvanizedSteel, "chalked_grey_enamel", {.33f, .345f, .345f}, .38f, .48f, 0, {.18f, .105f, .06f});
    MaterialId zinc = finish(B::GalvanizedSteel, "hot_dip_tube", {.38f, .395f, .40f}, .3f, .42f, .82f, {.19f, .13f, .08f});
    MaterialId dull = finish(B::GalvanizedSteel, "zinc_carbonate", {.27f, .285f, .285f}, .24f, .54f, .7f, {.17f, .11f, .07f});
    MaterialId inox = finish(B::GalvanizedSteel, "brushed_304_stainless", {.50f, .49f, .47f}, .55f, .27f, .95f, {.3f, .28f, .25f});
    MaterialId red = finish(B::GalvanizedSteel, "gate_red_enamel", {.23f, .036f, .024f}, .36f, .5f, 0, {.13f, .075f, .045f});
    MaterialId trim = finish(B::GalvanizedSteel, "barn_blue_enamel", {.04f, .075f, .125f}, .17f, .45f, 0, {.13f, .12f, .1f});
    MaterialId rubber = finish(B::AsphaltWeathered, "belting", {.03f, .029f, .027f}, .045f, .88f);
    MaterialId pine = finish(B::WeatheredTimber, "stained_pine", {.19f, .135f, .08f}, .35f, .83f);
    MaterialId hay = finish(B::PineDuffLitter, "bedding_straw", {.27f, .2f, .09f}, .43f, .95f);
    MaterialId black = mat_id(B::DarkInterior), cement = mat_id(B::WeatheredConcrete), rust = mat_id(B::RustedSteel);
    MaterialId glass = mat_id(B::ArchitecturalGlass);
    // Cloudy sheet goods scatter daylight through both faces.
    MaterialId diffuser(const char* name, Vec3 rgb, float nir, Vec3 through, float nirThrough) {
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = name;
        m.micro_detail = D::None;
        m.bump_strength = 0;
        m.coat_weight = .04f;
        m.roughness = .6f;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, nirThrough);
        m.weathering_tint = {.2f, .18f, .13f};
        return out.custom_materials.register_material(m);
    }
    MaterialId opal = diffuser("ribbed_fiberglass", {.255f, .30f, .27f}, .33f, {.30f, .35f, .29f}, .36f);
    MaterialId vinyl = diffuser("woven_vinyl_curtain", {.26f, .325f, .365f}, .42f, {.10f, .135f, .15f}, .2f);

    Mat4 side(int s) const { return at(0, s * hd, 0) * Mat4::rotation_z(s > 0 ? 0 : kPi); }
    Mat4 end(int s) const { return at(s * hl, 0, 0) * Mat4::rotation_z(-s * kHalfPi); }
    float top(float y) const { return ridge - std::abs(y) * pitch; }

    InstanceGroup* units = nullptr;
    // Running bond of 400 x 200 stretchers, cut where courses meet jambs.
    void blockwork(Rig a, Seed key, float u0, float u1, float z0, const Height& cap, std::vector<Hole> holes) {
        if (!units) {
            Prototype p;
            p.name = "Painted concrete block";
            Rig b{p.meshes.emplace_back(), block};
            b.box({}, {1, 1, 1}, paint, .018f);
            units = &repeat(std::move(p));
        }
        constexpr float w = .4f, h = .2f, seam = .0095f;
        int courses = int(std::ceil((std::max(cap(0), std::max(cap(u0), cap(u1))) - z0) / h));
        for (int j = 0; j < courses; ++j) {
            float lo = z0 + j * h, mid = lo + h / 2;
            for (int i = int(std::floor(u0 / w)) - 1; i * w < u1; ++i) {
                float l = std::max(u0, i * w + (j % 2 ? w / 2 : 0)), r = std::min(u1, (i + 1) * w + (j % 2 ? w / 2 : 0));
                if (r - l < .02f || cap((l + r) / 2) < lo + h * .8f) continue;
                std::vector<Vec2> run{{l, r}};
                for (auto& o : holes) {
                    if (mid < o.lo || mid > o.hi) continue;
                    std::vector<Vec2> next;
                    for (auto v : run) {
                        if (o.right <= v.x || o.left >= v.y) {
                            next.push_back(v);
                            continue;
                        }
                        if (o.left > v.x) next.push_back({v.x, o.left});
                        if (o.right < v.y) next.push_back({o.right, v.y});
                    }
                    run = next;
                }
                for (auto v : run) {
                    if (v.y - v.x < .03f) continue;
                    Rng r2(key.child("unit", uint64_t(j * 1000 + i + 500)).child(int(v.x * 100 + 9000)));
                    float shade = r2.range(.90f, 1.06f), out = r2.range(-.0016f, .0016f), age = r2.range(.2f, .9f);
                    float foot = std::exp(-1.5f * std::max(0.f, lo));
                    InstanceState st;
                    float grime = 1 - .30f * wear * foot * age;
                    st.tint_scale = Vec3{shade * grime, shade * grime * (1 - .02f * foot), shade * grime * (1 - .08f * foot)};
                    st.nir_scale = shade * grime;
                    st.weathering = wear * (.10f + .42f * foot * age);
                    st.snow = env.snow_load;
                    st.scorch = env.burn_severity;
                    units->add(a.frame * at((v.x + v.y) / 2, -.095f + out, mid) * Mat4::scale({v.y - v.x - seam, .19f, h - seam}), st);
                }
            }
        }
        // The bed is struck slightly behind the faces.
        around(u0 + .005f, u1 - .005f, z0, cap, holes, [&](float l, float r, float lo, const Height& hi) {
            float t = std::min({hi(l), hi((l + r) / 2), hi(r)});
            a.as(joint).box({(l + r) / 2, -.0975f, (lo + t) / 2}, {r - l, .185f, t - lo}, plaster);
        });
    }

    void footing() {
        auto f = group("Footings", base);
        f.box({0, 0, -.32f}, {2 * hl + .06f, 2 * hd + .06f, .76f}, cement, .015f);
        f.box({(mx0 + mx1) / 2, hd + md / 2, -.31f}, {mx1 - mx0 + .06f, md + .06f, .78f}, cement, .015f);
    }

    void sidewalls() {
        for (int s : {-1, 1}) {
            auto a = group("Curtain wall", block, side(s));
            // A full-height pier at the pen end takes the personnel door.
            constexpr float pier = 2.4f;
            float r0 = s > 0 ? -hl + pier : -hl, r1 = s > 0 ? mx0 : hl - pier;
            float service = s > 0 ? -hl + 1.25f : hl - 1.25f, tall = eave - .15f;
            Hole gap{service - .55f, service + .55f, .06f, 2.3f};
            Seed key = seed.child("dado", s + 1);
            blockwork(a, key, s > 0 ? r0 : -hl, s > 0 ? hl : r1, .06f, [](float) { return dado + .06f; }, {});
            blockwork(a, key.child("pier"), s > 0 ? -hl : r1, s > 0 ? r0 : hl, .06f, [tall](float) { return tall; }, {gap});
            if (s > 0) a.box({(mx0 + hl) / 2, -.08f, (dado + eave) / 2}, {hl - mx0, .16f, eave - dado}, paint);
            auto t = a.as(frame);
            t.box({(r0 + r1) / 2, -.09f, dado + .085f}, {r1 - r0, .24f, .05f}, dull, .006f);
            t.box({0, -.07f, eave - .05f}, {2 * hl, .16f, .3f}, white, .006f);
            int n = int(std::lround((r1 - r0) / 3));
            for (int i = 0; i <= n; ++i) {
                float u = lerpf(r0 + .08f, r1 - .08f, float(i) / n);
                t.box({u, -.1f, (dado + eave) / 2}, {.11f, .13f, eave - dado - .1f}, zinc, .006f);
                // Eave brackets
                t.beam({u, 0, eave - .5f}, {u, over - .08f, eave - .03f}, .05f, .05f, zinc);
            }
            entrance(a.as(doors), service, 1.1f, .06f, 2.24f, seed.child("side_door", s + 1));
            hangings(a.as(curtain), seed.child("curtain", s + 1), r0 + .02f, r1 - .02f, n);
        }
    }

    // Curtains rise on ropes from the sill. Wind bellies each bay between the straps.
    void hangings(Rig a, Seed key, float u0, float u1, int bays) {
        float lo = dado + .02f, hi = lerpf(dado + .25f, eave - .22f, drawn);
        Mesh m;
        m.default_material = vinyl;
        m.default_part = curtain;
        m.double_sided = true;
        int nx = int((u1 - u0) / .16f);
        constexpr int nz = 14;
        float off = Rng(key).range(-20, 20);
        for (int j = 0; j <= nz; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = lerpf(u0, u1, float(i) / nx), v = float(j) / nz;
                float belly = std::sin(kPi * v) * (.045f + .035f * gradient_noise({u * .5f, v, off}));
                float strap = std::abs(std::sin(kPi * (u - u0) / (u1 - u0) * bays * 2));
                float crease = .012f * gradient_noise({u * 5, v * 2.4f, off}) + .02f * gradient_noise({u * .9f, v * 5, off}) * std::sin(kPi * v);
                float sag = .035f * gradient_noise({u * .35f, 7, off});
                SurfaceAttrs t;
                t.wear = saturate(wear * (.25f + .6f * (1 - v) + .4f * gradient_noise({u * 3, v * 2, off})));
                t.color_jitter = clampf(.4f * gradient_noise({u * 1.1f, v, off}) - .25f * (1 - v), -1, 1);
                m.positions.push_back({u, .035f + belly * (.35f + .65f * strap) + crease, lerpf(lo, hi + sag, v)});
                m.attrs.push_back(t);
                if (i == nx || j == nz) continue;
                uint32_t b = j * (nx + 1) + i;
                m.indices.insert(m.indices.end(), {b, b + nx + 2, b + 1, b, b + nx + 1, b + nx + 2});
            }
        append_mesh(a.mesh, m, a.frame);
        a.rod({u0, .055f, hi + .02f}, {u1, .055f, hi + .02f}, .028f, zinc, 12);
        for (int i = 0; i <= bays * 2; ++i) {
            float u = lerpf(u0 + .1f, u1 - .1f, i / (2.f * bays));
            a.rod({u, .085f, hi}, {u, .06f, eave - .1f}, .0045f, white, 5);
            a.rod({u, .125f, dado + .1f}, {u, .125f, eave - .12f}, .0035f, rubber, 5);
        }
        a.rod({u0, .07f, eave - .14f}, {u1, .07f, eave - .14f}, .006f, dull, 6);
        a.box({u1 - .3f, .12f, 1.f}, {.16f, .16f, .24f}, dull, .012f);
        a.rod({u1 - .3f, .2f, 1.f}, {u1 - .3f, .34f, 1.f}, .012f, dull, 8);
        a.rod({u1 - .3f, .33f, 1.f}, {u1 - .3f, .33f, .72f}, .012f, dull, 8);
    }

    void entrance(Rig a, float u, float w, float z, float h, Seed key) {
        auto d = a.local(at(u, 0, z));
        for (float s : {-1.f, 1.f}) d.box({s * (w / 2 - .035f), -.03f, h / 2}, {.075f, .15f, h}, trim, .005f);
        d.box({0, -.03f, h - .035f}, {w, .15f, .075f}, trim, .005f);
        d.box({0, -.07f, h / 2 - .02f}, {w - .14f, .045f, h - .08f}, trim, .004f, .25f);
        d.box({0, -.043f, h * .72f}, {.42f, .012f, .52f}, white, .004f);
        d.pane({0, -.034f, h * .72f}, .36f, .46f, .004f, glass);
        d.box({0, -.0375f, h * .72f}, {.36f, .004f, .46f}, black);
        d.rod({w * .33f, -.05f, h * .45f}, {w * .33f, .03f, h * .45f}, .022f, dull, 12);
        d.box({w * .33f - .05f, .028f, h * .45f}, {.13f, .018f, .022f}, dull, .004f);
        d.as(base).box({0, .55f, -z + .0f}, {w + .5f, 1.1f, .14f}, slabwork, .012f);
        d.local(at(0, .32f, h + .2f) * Mat4::rotation_x(-.28f)).box({}, {w + .35f, .72f, .022f}, trim, .004f);
        for (float s : {-1.f, 1.f}) d.beam({s * (w / 2 + .1f), 0, h - .12f}, {s * (w / 2 + .1f), .6f, h + .1f}, .025f, .03f, dull);
    }

    void gables() {
        for (int s : {-1, 1}) {
            auto a = group("Gable wall", block, end(s));
            std::vector<Hole> holes;
            float header = eave - .1f;
            if (s < 0) {
                // Paired cow lanes with a steel lintel.
                holes = {{-3.5f, -.4f, .06f, 2.86f}, {.4f, 3.5f, .06f, 2.86f}};
            } else {
                holes = {{-1.7f, 1.7f, .06f, 3.06f}, {-5.2f, -3.6f, 1.46f, 2.46f}, {3.6f, 5.2f, 1.46f, 2.46f}};
            }
            blockwork(a, seed.child("gable", s + 1), -hd, hd, .06f, [=](float) { return header; }, holes);
            siding(a.as(metal), seed.child("tin", s + 1), -hd, hd, header, [this](float u) { return top(u) - .04f; }, {}, white, {}, .3f);
            a.as(frame).box({0, .024f, header + .02f}, {2 * hd, .045f, .1f}, trim, .005f);
            for (float e : {-1.f, 1.f}) a.as(frame).box({e * (hd - .05f), .01f, (header + eave) / 2 + .1f}, {.12f, .05f, .32f}, trim, .004f);
            auto d = a.as(doors);
            for (auto& h : holes) {
                float mid = (h.left + h.right) / 2, w = h.right - h.left;
                for (float e : {-1.f, 1.f}) d.box({mid + e * (w / 2 - .03f), -.07f, (h.lo + h.hi) / 2}, {.06f, .22f, h.hi - h.lo}, trim, .005f);
                d.box({mid, -.07f, h.hi - .04f}, {w, .22f, .09f}, trim, .005f);
                if (h.lo > 1) {
                    d.box({mid, .01f, h.lo - .03f}, {w + .16f, .28f, .07f}, cement, .01f);
                    for (int k = -1; k <= 1; ++k) d.box({mid + k * w / 3.05f, -.09f, (h.lo + h.hi) / 2}, {.045f, .05f, h.hi - h.lo}, white, .004f);
                    for (int k = -1; k <= 1; ++k) d.pane({mid + k * w / 3, -.095f, (h.lo + h.hi) / 2}, w / 3 - .05f, h.hi - h.lo - .05f, .006f * k, glass);
                    continue;
                }
                // Roller doors, stowed over the cow lanes and shut on the feed side.
                float drop = s < 0 ? h.hi - .5f : h.lo + .02f;
                for (float z = h.hi - .06f; z > drop; z -= .11f) d.box({mid, -.12f, z}, {w - .1f, .035f, .104f}, white, .012f, .06f * std::sin(z * 41));
                d.box({mid, -.1f, std::max(drop, h.lo + .02f)}, {w - .1f, .05f, .07f}, dull, .005f);
                if (s < 0)
                    for (int k = 0; k < 12; ++k) // Strip curtain keeps flies outside.
                        d.local(at(mid + w * ((k + .5f) / 12 - .5f), -.15f, 1.5f) * Mat4::rotation_x(.02f * std::sin(k * 2.7f)) * Mat4::rotation_z(.1f * std::sin(k * 1.9f)))
                            .box({0, 0, .1f}, {w / 12 + .01f, .004f, 1.85f}, k % 5 == 2 ? rubber : vinyl);
            }
            auto lamp = a.as(frame).local(at(0, .02f, header + .62f));
            lamp.rod({0, 0, 0}, {0, .38f, .13f}, .017f, dull);
            lamp.local(at(0, .42f, .04f)).drum(.15f, .05f, 0, .12f, dull, 22);
            if (s > 0) {
                auto v = a.as(frame).local(at(0, .03f, header + 1.35f));
                v.box({0, -.02f, 0}, {1.3f, .03f, .62f}, black);
                for (int k = 0; k < 6; ++k) v.local(at(0, .02f, (k - 2.5f) * .1f) * Mat4::rotation_x(-.7f)).box({}, {1.26f, .1f, .01f}, dull);
                for (float e : {-1.f, 1.f}) {
                    v.box({e * .66f, .02f, 0}, {.06f, .08f, .72f}, trim, .004f);
                    v.box({0, .02f, e * .33f}, {1.36f, .08f, .06f}, trim, .004f);
                }
            }
        }
    }

    void roofs() {
        float half = hl + .4f, inner = monitor * .5f + .24f;
        float r = std::hypot(hd + over - inner, (hd + over - inner) * pitch);
        // Rigid frames show through the curtain openings.
        auto f = group("Portal frames", frame);
        int n = int(std::lround(2 * hl / 4));
        for (int i = 0; i <= n; ++i) {
            float x = lerpf(-hl + .25f, hl - .25f, float(i) / n);
            for (float s : {-1.f, 1.f}) {
                f.box({x, s * (hd - .33f), eave / 2}, {.14f, .24f, eave}, dull, .006f);
                f.beam({x, s * (hd - .25f), top(hd - .25f) - .3f}, {x, 0, ridge - .3f}, .13f, .28f, dull);
            }
        }
        for (int s : {-1, 1}) {
            Vec3 lo{0, s * (hd + over), top(hd + over)}, hi{0, s * inner, top(inner)};
            auto a = group("Roof plane", roof, slope(lo, hi, X));
            Seed key = seed.child("roof", s + 1);
            // One translucent sheet in each bay lights the stalls.
            constexpr float sheetWidth = .9144f;
            float u = -half;
            int bay = 0;
            for (float c = -hl + 2.2f; c < hl; c += 3.9f, ++bay) {
                float l = std::floor(c / sheetWidth) * sheetWidth, q = l + sheetWidth;
                if (q > half) break;
                ribbed(a, key, u, l, [](float) { return 0.f; }, [r](float) { return r; }, roofing, {}, .7f);
                ribbed(a, key, l, q, [](float) { return 0.f; }, [r](float) { return .34f * r; }, roofing, {}, .7f);
                ribbed(a.as(crown), key, l, q, [r](float) { return .34f * r - .1f; }, [r](float) { return .8f * r; }, opal, {}, 1.f);
                ribbed(a, key, l, q, [r](float) { return .8f * r - .08f; }, [r](float) { return r; }, roofing, {}, .7f);
                u = q;
            }
            ribbed(a, key, u, half, [](float) { return 0.f; }, [r](float) { return r; }, roofing, {}, .7f);
            screws(a, -half, half, r, zinc, rubber, .72f);
            snowcap(a, -half, half, r);
            for (float v = .3f; v < r; v += 1.15f) a.as(frame).box({0, v, -.11f}, {2 * hl, .06f, .18f}, dull);
            a.as(frame).box({0, 0, -.06f}, {2 * half, .03f, .17f}, trim, .004f);
            for (float e : {-1.f, 1.f}) {
                a.as(frame).box({e * half, r / 2, -.05f}, {.03f, r, .18f}, trim, .004f);
                a.as(frame).box({e * (half - .055f), r / 2, .024f}, {.12f, r, .012f}, trim, .003f);
            }
        }
        lantern(half - .5f, inner);
    }

    // The raised monitor is open along both flanks under a fiberglass cap.
    void lantern(float half, float inner) {
        auto a = group("Ridge monitor", crown);
        float z = top(inner), w = monitor / 2 + .2f, head = z + lift, cap = head + .24f;
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * w, z + .06f}, {2 * half, .035f, .34f}, white, .004f);
            a.as(roof).local(at(0, s * (w + .1f), z + .0f) * Mat4::rotation_x(-s * std::atan(pitch))).box({}, {2 * half, .24f, .014f}, trim, .003f);
            a.box({0, s * w, head}, {2 * half, .07f, .09f}, zinc, .004f);
            int n = int(2 * half / 1.5f);
            for (int i = 0; i <= n; ++i) {
                float x = lerpf(-half + .04f, half - .04f, float(i) / n);
                a.box({x, s * w, (z + head) / 2}, {.06f, .06f, lift}, zinc, .004f);
                a.beam({x, s * (w + .28f), head - .0f}, {x, 0, cap + .02f}, .045f, .055f, zinc);
            }
            // Bird rods across the open flank
            for (int k = 0; k < 4; ++k) a.rod({-half, s * w, z + .32f + .1f * k}, {half, s * w, z + .32f + .1f * k}, .005f, dull, 5);
            Vec3 lo{0, s * (w + .34f), head + .02f}, hi{0, 0, cap + .06f};
            float r = length(hi - lo);
            auto c = a.local(slope(lo, hi, X));
            constexpr float sheetWidth = .9144f;
            Seed key = seed.child("cap", int(s) + 1);
            for (int i = int(std::floor(-half / sheetWidth)); i * sheetWidth < half; ++i) {
                float l = std::max(-half - .08f, i * sheetWidth), q = std::min(half + .08f, (i + 1) * sheetWidth);
                if (q - l < .02f) continue;
                ribbed(c, key, l, q, [](float) { return 0.f; }, [r](float) { return r; }, i % 5 == 0 ? roofing : opal, {}, .5f);
            }
            snowcap(c, -half, half, r);
            c.box({0, 0, -.01f}, {2 * half + .16f, .02f, .05f}, zinc, .003f);
        }
        a.box({0, 0, cap + .085f}, {2 * half + .16f, .3f, .014f}, roofing, .003f);
        for (float s : {-1.f, 1.f}) a.box({s * half, 0, (z + head) / 2 + .08f}, {.03f, 2 * w, lift + .2f}, white, .004f);
    }

    void milkroom() {
        float mid = (mx0 + mx1) / 2, half = (mx1 - mx0) / 2, low = 2.82f, high = 3.3f;
        auto fall = [=, this](float y) { return lerpf(high, low, (y - hd) / md); };
        auto a = group("Milk room front", block, at(mid, hd + md, 0));
        std::vector<Hole> holes{{-half + .7f, -half + 1.8f, .06f, 2.3f}, {-.6f, .8f, 1.26f, 2.26f}};
        blockwork(a, seed.child("milk"), -half, half, .06f, [=](float) { return low - .04f; }, holes);
        entrance(a.as(doors), -half + 1.25f, 1.1f, .06f, 2.24f, seed.child("milk_door"));
        auto w = a.as(doors).local(at(.1f, -.07f, 1.76f));
        for (float s : {-1.f, 1.f}) {
            w.box({s * .7f, .01f, 0}, {.06f, .12f, 1.0f}, white, .004f);
            w.box({0, .01f, s * .48f}, {1.4f, .12f, .06f}, white, .004f);
            w.pane({s * .34f, 0, 0}, .64f, .92f, .006f * s, glass);
        }
        w.box({0, 0, 0}, {.05f, .06f, .95f}, white, .003f);
        w.box({0, .09f, -.53f}, {1.56f, .26f, .07f}, cement, .01f);
        for (int s : {-1, 1}) {
            auto b = group("Milk room return", block, at(mid + s * half, hd + md / 2, 0) * Mat4::rotation_z(-s * kHalfPi));
            std::vector<Hole> port;
            if (s > 0) port.push_back({-1.3f, 1.3f, .46f, 2.86f});
            // Wall x runs toward the barn on one return and away from it on the other.
            blockwork(b, seed.child("milk_side", s + 1), -md / 2 + (s > 0 ? .19f : 0), md / 2 - (s < 0 ? .19f : 0), .06f, [=, this](float u) { return fall(hd + md / 2 - s * u) - .03f; }, port);
            if (s > 0) bulktank(b);
        }
        Vec3 lo{mid, hd + md + .42f, fall(hd + md + .42f) + .05f}, hi{mid, hd + .02f, fall(hd + .02f) + .05f};
        float r = length(hi - lo), wide = half + .34f;
        auto f = group("Milk room roof", roof, slope(lo, hi, X));
        ribbed(f, seed.child("milk_roof"), -wide, wide, [](float) { return 0.f; }, [r](float) { return r; }, roofing, {}, .7f);
        screws(f, -wide, wide, r, zinc, rubber);
        snowcap(f, -wide, wide, r);
        f.box({0, r / 2, -.07f}, {2 * wide - .04f, r - .04f, .1f}, white);
        f.as(frame).box({0, 0, -.06f}, {2 * wide, .03f, .17f}, trim, .004f);
        for (float e : {-1.f, 1.f}) f.as(frame).box({e * wide, r / 2, -.05f}, {.03f, r, .18f}, trim, .004f);
        a.as(plant).local(at(-1.4f, -md * .55f, fall(hd + md * .45f))).drum(.19f, .19f, 0, .42f, dull, 24);
        a.as(plant).local(at(-1.4f, -md * .55f, fall(hd + md * .45f) + .42f)).drum(.3f, .06f, 0, .16f, zinc, 24);

        // Condensing units beside the return wall
        for (int i = 0; i < 2; ++i) {
            auto c = group("Condenser", plant, at(mx0 - .85f, hd + 1.1f + 1.35f * i, 0));
            c.as(base).box({0, 0, .0f}, {.95f, 1.15f, .22f}, slabwork, .012f);
            c.box({0, 0, .58f}, {.72f, .92f, .92f}, white, .02f);
            for (int k = 0; k < 14; ++k)
                for (float s : {-1.f, 1.f}) c.box({s * .362f, 0, .2f + .055f * k}, {.012f, .82f, .016f}, dull);
            c.local(at(0, 0, 1.04f)).drum(.31f, .31f, 0, .05f, dull, 30, false);
            c.local(at(0, 0, 1.045f)).drum(.3f, .3f, 0, .004f, black, 30);
            for (int k = 0; k < 4; ++k) c.local(at(0, 0, 1.065f) * Mat4::rotation_z(k * kHalfPi + i) * at(.15f, 0, 0) * Mat4::rotation_x(.4f)).box({}, {.26f, .13f, .005f}, zinc);
            for (int k = 1; k < 5; ++k)
                append_mesh(c.mesh, geom_ops::make_hollow_cylinder(.07f * k - .003f, .07f * k + .003f, .005f, 28, 1, dull, plant), c.frame * at(0, 0, 1.095f));
            c.rod({.3f, .1f, .5f}, {.85f, .1f, .5f}, .022f, rubber, 10);
        }
    }

    // Dished heads are swept from an ellipse so highlights roll off the knuckle.
    void vessel(Rig a, float r, float len, MaterialId mat, float dish = .24f, int sides = 72) {
        Mesh m;
        m.default_material = mat;
        m.default_part = a.part;
        std::vector<Vec2> prof;
        for (int i = 0; i <= 10; ++i) prof.push_back({r * std::sin(kHalfPi * i / 10), -dish * r * std::cos(kHalfPi * i / 10)});
        for (int i = 1; i < 12; ++i) prof.push_back({r, len * i / 12});
        for (int i = 10; i >= 0; --i) prof.push_back({r * std::sin(kHalfPi * i / 10), len + dish * r * std::cos(kHalfPi * i / 10)});
        int rows = int(prof.size());
        for (int k = 0; k <= sides; ++k)
            for (int i = 0; i < rows; ++i) {
                float t = kTwoPi * k / sides;
                Vec3 p{prof[i].x * std::cos(t), prof[i].x * std::sin(t), prof[i].y};
                Vec2 d = prof[std::min(i + 1, rows - 1)] - prof[std::max(i - 1, 0)];
                Vec3 n = normalize(Vec3{d.y * std::cos(t), d.y * std::sin(t), -d.x});
                SurfaceAttrs s;
                float wash = gradient_noise({3 * std::cos(t), 3 * std::sin(t), p.z * .5f}) + .4f * gradient_noise({14 * std::cos(t), 14 * std::sin(t), p.z * .7f});
                s.color_jitter = clampf(.28f * wash, -1, 1);
                s.wear = saturate(wear * .25f * (.4f + wash));
                m.positions.push_back(p);
                m.normals.push_back(n);
                m.tangents.push_back({-std::sin(t), std::cos(t), 0});
                m.attrs.push_back(s);
                if (k == sides || i == rows - 1) continue;
                uint32_t b = k * rows + i, c = b + rows;
                m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
            }
        append_mesh(a.mesh, m, a.frame);
    }

    // The horizontal cooler passes through the wall, leaving its working end indoors.
    void bulktank(Rig wall) {
        auto a = wall.as(milk);
        for (float s : {-1.f, 1.f}) a.as(frame).box({s * 1.3f, .01f, 1.66f}, {.09f, .1f, 2.4f}, trim, .005f);
        a.as(frame).box({0, .01f, 2.88f}, {2.7f, .1f, .1f}, trim, .005f);
        a.box({0, -.06f, 1.66f}, {2.6f, .03f, 2.4f}, white);
        auto t = a.local(at(0, -.4f, 1.62f) * Mat4::rotation_x(-kHalfPi));
        vessel(t, 1.06f, 2.35f, inox);
        for (float z : {.62f, 1.25f, 1.9f}) t.drum(1.066f, 1.066f, z, z + .03f, inox, 72, false);
        a.as(base).box({0, 1.1f, -.02f}, {2.5f, 2.5f, .26f}, slabwork, .015f);
        for (float y : {.45f, 1.7f})
            for (float s : {-1.f, 1.f}) {
                a.beam({s * .72f, y, .1f}, {s * .62f, y, .85f}, .09f, .09f, inox);
                a.local(at(s * .72f, y, .1f)).drum(.08f, .08f, 0, .03f, inox, 16);
            }
        a.local(at(0, 1.0f, 2.62f)).drum(.24f, .24f, 0, .16f, inox, 32);
        a.local(at(0, 1.0f, 2.78f)).drum(.26f, .2f, 0, .05f, inox, 32);
        a.box({.5f, 1.4f, 2.72f}, {.26f, .26f, .3f}, trim, .02f);
    }

    void silo() {
        float x = mx1 + 4.35f, y = hd + 1.55f;
        auto a = group("Milk silo", milk, at(x, y, .1f));
        a.as(base).drum(1.62f, 1.6f, -.6f, .02f, cement, 56);
        a.drum(1.24f, 1.24f, 0, .5f, inox, 72, false);
        vessel(a.local(at(0, 0, .5f)), 1.24f, 5.3f, inox, .3f, 88);
        for (float z : {.5f, 1.83f, 3.15f, 4.48f, 5.78f}) a.drum(1.246f, 1.246f, z, z + .025f, inox, 88, false);
        for (int i = 0; i < 10; ++i) {
            float t = kTwoPi * i / 10;
            a.box({1.3f * std::cos(t), 1.3f * std::sin(t), .05f}, {.12f, .12f, .04f}, inox, .006f);
        }
        // Alcove manway, outlet valve and agitator motor.
        auto f = a.local(Mat4::rotation_z(.5f) * at(0, 1.2f, 0));
        f.local(at(0, 0, 1.25f) * Mat4::rotation_x(-kHalfPi)).drum(.3f, .3f, 0, .13f, inox, 36);
        f.local(at(0, .13f, 1.25f) * Mat4::rotation_x(-kHalfPi)).drum(.34f, .3f, 0, .04f, inox, 36);
        for (int k = 0; k < 4; ++k) f.rod({.3f * std::cos(.8f + 1.57f * k), .16f, 1.25f + .3f * std::sin(.8f + 1.57f * k)}, {.38f * std::cos(.8f + 1.57f * k), .16f, 1.25f + .38f * std::sin(.8f + 1.57f * k)}, .02f, dull, 8);
        f.rod({.6f, -.12f, .72f}, {.6f, .34f, .72f}, .045f, inox, 16);
        f.box({.6f, .22f, .72f}, {.12f, .08f, .12f}, dull, .01f);
        f.rod({-.55f, -.1f, 1.f}, {-.55f, .3f, 1.f}, .11f, trim, 20);
        f.box({-.62f, .08f, 1.9f}, {.34f, .12f, .44f}, inox, .015f);
        a.rod({0, 0, 6.15f}, {0, 0, 6.38f}, .16f, inox, 24);
        a.rod({.5f, .2f, 6.05f}, {.5f, .2f, 6.4f}, .05f, inox, 14);
        // Ladder with safety hoops faces the drive.
        auto l = a.local(Mat4::rotation_z(-.6f));
        for (float s : {-1.f, 1.f}) {
            l.box({s * .22f, 1.42f, 3.6f}, {.04f, .02f, 6.0f}, inox);
            for (float z = .9f; z < 6; z += 1.25f) l.box({s * .22f, 1.33f, z}, {.03f, .2f, .04f}, inox);
        }
        for (float z = .75f; z < 6.5f; z += .29f) l.rod({-.22f, 1.42f, z}, {.22f, 1.42f, z}, .012f, inox, 6);
        for (float z = 2.5f; z < 6.7f; z += .8f)
            for (int k = 0; k < 12; ++k) {
                float t0 = kPi * k / 12, t1 = kPi * (k + 1) / 12;
                l.beam({.33f * std::cos(t0), 1.45f + .62f * std::sin(t0), z}, {.33f * std::cos(t1), 1.45f + .62f * std::sin(t1), z}, .008f, .035f, inox);
            }
        for (float t : {.6f, 1.57f, 2.5f}) l.box({.33f * std::cos(t), 1.45f + .62f * std::sin(t), 4.6f}, {.03f, .01f, 4.2f}, inox);
        // Insulated transfer line back to the milk room.
        a.rod({-1.1f, 0, .95f}, {mx1 - x + 1.f, 0, .95f}, .05f, inox, 14);
        a.rod({-2.0f, 0, .95f}, {-2.0f, 0, .0f}, .025f, dull, 8);
    }

    void stalls() {
        auto a = group("Parlor", parlor);
        a.as(base).box({0, 0, .05f}, {2 * hl - .5f, 2 * hd - .5f, .06f}, slabwork);
        Prototype p;
        p.name = "Freestall divider";
        Rig d{p.meshes.emplace_back(), parlor};
        d.rod({0, 0, 0}, {0, 0, 1.25f}, .038f, zinc, 10);
        d.rod({0, 0, 1.15f}, {0, 1.95f, 1.15f}, .027f, zinc, 10);
        d.rod({0, 0, .45f}, {0, 1.75f, .45f}, .027f, zinc, 10);
        for (int i = 0; i < 6; ++i) {
            float t0 = -kHalfPi + kPi * i / 6, t1 = -kHalfPi + kPi * (i + 1) / 6;
            d.rod({0, 1.85f + .3f * std::cos(t0), .8f + .35f * std::sin(t0)}, {0, 1.85f + .3f * std::cos(t1), .8f + .35f * std::sin(t1)}, .027f, zinc, 10);
        }
        auto& loop = repeat(std::move(p));
        for (int s : {-1, 1}) {
            for (float x = -hl + 1.2f; x < hl - 1; x += 1.18f) loop.add(at(x, s * (hd - .9f), .08f) * Mat4::rotation_z(s > 0 ? kPi : 0));
            a.box({0, s * (hd - 1.7f), .13f}, {2 * hl - 1.6f, 2.2f, .14f}, hay, .03f);
            a.rod({-hl + 1, s * (hd - .9f), 1.12f}, {hl - 1, s * (hd - .9f), 1.12f}, .03f, zinc, 10);
            for (float z : {.75f, 1.0f, 1.25f}) a.rod({-hl + 1, s * 1.1f, z}, {hl - 5, s * 1.1f, z}, .03f, zinc, 10);
            for (float x = -hl + 1; x < hl - 4.9f; x += 2.2f) a.rod({x, s * 1.1f, .05f}, {x, s * 1.1f, 1.3f}, .04f, zinc, 10);
        }
        for (float x = -hl + 2; x < hl - 1; x += 4)
            for (float s : {-1.f, 1.f}) {
                a.box({x, s * 3.1f, eave - .05f}, {1.25f, .13f, .09f}, white, .02f);
                for (float k : {-.5f, .5f}) a.rod({x + k, s * 3.1f, eave}, {x + k, s * 3.1f, top(3.1f) - .3f}, .004f, dull, 4);
            }
    }

    // Five-rail welded gate with rounded corners, hinged at local x = 0.
    void gate(Rig a, float w, MaterialId coat) {
        constexpr float lo = .28f, hi = 1.42f, r = .024f, c = .13f;
        for (int i = 0; i < 6; ++i) {
            float z = lerpf(lo, hi, i / 5.f), in = i % 5 ? 0.f : c;
            a.rod({.06f + in, 0, z}, {w - .06f - in, 0, z}, r, coat, 10);
        }
        for (float x : {.06f, w - .06f}) {
            float s = x < w / 2 ? 1.f : -1.f;
            a.rod({x, 0, lo + c}, {x, 0, hi - c}, r, coat, 10);
            a.rod({x, 0, lo + c}, {x + s * c, 0, lo}, r, coat, 10);
            a.rod({x, 0, hi - c}, {x + s * c, 0, hi}, r, coat, 10);
        }
        for (float x : {w * .35f, w * .67f}) a.box({x, .024f, (lo + hi) / 2}, {.05f, .01f, hi - lo}, coat, .002f);
        a.rod({w - .1f, .03f, 1.0f}, {w + .1f, .03f, 1.0f}, .012f, dull, 6);
        for (float z : {.42f, 1.24f}) a.rod({-.03f, 0, z}, {.07f, 0, z}, .016f, dull, 8);
    }

    void corral() {
        auto a = group("Holding pen", pen);
        auto post = [&](float x, float y) {
            a.as(base).local(at(x, y, 0)).drum(.13f, .12f, -.5f, .075f, cement, 18);
            a.local(at(x, y, 0)).drum(.057f, .057f, -.4f, 1.62f, zinc, 18);
            a.local(at(x, y, 1.62f)).drum(.062f, .03f, 0, .035f, dull, 18);
        };
        float x0 = penOut + .2f, x1 = -hl - .35f;
        int nx = 3, ny = 4;
        for (int s : {-1, 1})
            for (int i = 0; i <= nx; ++i) {
                float x = lerpf(x0, x1, float(i) / nx);
                post(x, s * penHalf);
                if (i < nx) {
                    float w = (x1 - x0) / nx;
                    gate(a.local(at(x + .05f, s * penHalf, 0)), w - .1f, (i + s) % 3 ? zinc : red);
                }
            }
        for (int j = 0; j <= ny; ++j) {
            float y = lerpf(-penHalf, penHalf, float(j) / ny), w = 2 * penHalf / ny;
            if (j && j < ny) post(x0, y);
            // The third panel swings into the pen for the next group.
            float swing = j == 2 ? -.95f : 0.f;
            if (j < ny) gate(a.local(at(x0, y + .05f, 0) * Mat4::rotation_z(kHalfPi + swing)), w - .1f, j == 2 ? red : zinc);
        }
        // Crowd gate splits the pen toward the two parlor lanes.
        post(x1 - .2f, 0);
        post(lerpf(x0, x1, .52f), 0);
        gate(a.local(at(lerpf(x0, x1, .52f) + .05f, 0, 0)), (x1 - x0) * .42f, red);
        gate(a.local(at(x1 - .2f, -penHalf * .52f, 0) * Mat4::rotation_z(2.5f)), 2.4f, zinc);

        // Oval galvanized stock tank under a float valve
        auto t = a.as(trough).local(at(x0 + 1.25f, penHalf - .75f, .05f) * Mat4::scale({1.55f, 1, 1}));
        t.drum(.52f, .54f, 0, .6f, dull, 44, false);
        append_mesh(t.mesh, geom_ops::make_hollow_cylinder(.5f, .55f, .03f, 44, 1, zinc, trough), t.frame * at(0, 0, .59f));
        for (float z : {.18f, .38f}) t.drum(.54f, .54f, z, z + .02f, zinc, 44, false);
        t.drum(.5f, .5f, .02f, .51f, mat_id(B::ShallowWater), 44);
    }

    // Grooved concrete. Scraper passes leave manure films thickest away from the doors.
    void slab() {
        Vec2 lo{penOut - .1f, -penHalf - .25f}, hi{-hl - .02f, penHalf + .25f};
        auto a = group("Pen footing", yardslab);
        a.box({(lo.x + hi.x) / 2, (lo.y + hi.y) / 2, -.16f}, {hi.x - lo.x, hi.y - lo.y, .36f}, cement, .02f);
        for (int s : {-1, 1}) a.box({(lo.x + hi.x) / 2, s * (penHalf + .16f), .08f}, {hi.x - lo.x, .16f, .2f}, slabwork, .02f);
        Mesh m;
        m.name = "Scraped pen surface";
        m.default_part = yardslab;
        m.default_material = slabwork;
        constexpr float step = .075f;
        int nx = int((hi.x - lo.x) / step), ny = int((hi.y - lo.y - .3f) / step);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = lerpf(lo.x + .01f, hi.x, float(i) / nx), y = lerpf(lo.y + .15f, hi.y - .15f, float(j) / ny);
                Vec3 q{x, y, 0};
                float broad = fbm(q * Vec3{.45f, .9f, 1}, 4), fleck = fbm(q * 3.2f, 3), pat = gradient_noise(q * 2.1f + Vec3(5));
                float scrape = .5f + .5f * gradient_noise({x * .5f, y * 7, 3});
                float edge = std::min({x - lo.x, y - lo.y, hi.y - y});
                float film = saturate(.36f + 1.1f * broad + .45f * std::exp(-1.3f * edge) + .3f * fleck - .22f * scrape);
                float pie = smoothstep(.46f, .56f, pat + .25f * fleck);
                film = saturate(film * (.45f + .7f * wear) + .8f * pie);
                bool groove = j % 2 == 0;
                float joint = std::min(std::abs(std::remainder(x - lo.x, 2.5f)), std::abs(std::remainder(y, 3.f)));
                float tone = (1 + .25f * fleck) * (groove ? .82f : 1.f) * (joint < .04f ? .6f : 1.f);
                Vec3 c = lerp(Vec3{.205f, .192f, .165f} * tone, Vec3{.056f, .043f, .025f} * tone, .88f * film);
                m.positions.push_back({x, y, .024f + .012f * pie - (groove ? .004f : 0)});
                m.vertex_albedo.emplace_back(clamp(c, .01f, 1), lerpf(.24f * tone, .15f * tone, film));
                SurfaceAttrs t;
                t.moisture = saturate(film * (.06f + .5f * env.moisture) * smoothstep(.1f, .6f, broad + .3f));
                m.attrs.push_back(t);
                if (i == nx || j == ny) continue;
                uint32_t b = j * (nx + 1) + i;
                m.indices.insert(m.indices.end(), {b, b + 1, b + nx + 2, b, b + nx + 2, b + nx + 1});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    void setting() {
        Vec2 lo{penOut - 3.2f, -hd - 3.4f}, hi{hl + 5.4f, hd + md + 5.6f};
        grade(lo, hi);
        float front = hd + md, mid = (mx0 + mx1) / 2;
        auto p = group("Tanker pad", base);
        for (int i = 0; i < 3; ++i) p.box({mid - 1.2f + 3.05f * (i - 1), front + 1.9f, -.09f}, {3.03f, 3.3f, .28f}, slabwork, .015f, .16f * (i - 1));
        auto soil = [&](Vec2 q) {
            Vec3 w{q.x, q.y, 0};
            float n = fbm(w * .65f, 3);
            // The tanker loops past the milk room and back along the +x end.
            float sweep = std::min({hi.x - .4f - q.x, q.x + hl * .35f, hi.y - .4f - q.y, q.y - hd - .2f});
            float east = std::min({q.x - hl + .3f, hi.x - .4f - q.x, q.y + hd - 1.f});
            float wall = .8f - std::max(std::abs(q.x) - hl, std::abs(q.y) - hd);
            float penEdge = 1.3f - std::max(std::abs(q.x - (penOut - hl) / 2) - (-hl - penOut) / 2, std::abs(q.y) - penHalf);
            float arc = q.y - front - 1.9f;
            float track = std::exp(-std::pow((std::abs(arc) - .95f) / .26f, 2.f)) * smoothstep(-hl * .4f, -hl * .1f, q.x) * smoothstep(mid - 5.6f, mid - 6.2f, q.x);
            float eastlane = std::exp(-std::pow((std::abs(q.x - hl - 3.f) - .9f) / .26f, 2.f)) * smoothstep(-hd, -hd + 2, q.y) * smoothstep(hd - 1, hd - 2.4f, q.y);
            track = std::max(track, eastlane);
            Soil s;
            s.gravel = smoothstep(-.35f, .6f, std::max({sweep, east, wall}) + .8f * n) * (.92f + .22f * n);
            float churn = smoothstep(-.3f, 1.f, penEdge + 1.1f * n);
            float drip = std::exp(-std::pow((std::max(std::abs(q.x) - hl, std::abs(q.y) - hd) - over) / .15f, 2.f));
            s.mud = saturate(.36f * track * (.8f + n) + .85f * churn + .3f * drip);
            s.gravel *= 1 - .8f * churn;
            s.z = -.028f * track - .02f * churn + .009f * n;
            s.damp = .4f * churn + .3f * drip;
            return s;
        };
        yard(lo, hi, soil, [&](Vec2 q, float r) {
            if (std::abs(q.x) < hl + r && std::abs(q.y) < hd + r) return true;
            if (q.x > mx0 - r && q.x < mx1 + 2.4f && q.y > hd && q.y < front + r) return true;
            if (std::abs(q.x - mid + 1.2f) < 4.6f + r && q.y > front && q.y < front + 3.6f + r) return true;
            if (std::hypot(q.x - mx1 - 4.35f, q.y - hd - 1.55f) < 1.65f + r) return true;
            return q.x > penOut - .15f - r && q.x < -hl && std::abs(q.y) < penHalf + .3f + r;
        }, 8, 9, .22f);
        fringe("rear", {-hl, -hd - .03f, 0}, {hl - 4, -hd - .03f, 0}, 10);
        fringe("front", {mx0 - 2, hd + .03f, 0}, {-hl + 3, hd + .03f, 0}, 7, .2f, .8f);
        fringe("pen", {penOut - .15f, penHalf, 0}, {penOut - .15f, -penHalf, 0}, 9);
        fringe("pen_rear", {penOut, -penHalf - .27f, 0}, {-hl, -penHalf - .27f, 0}, 9);
        fringe("pen_front", {-hl, penHalf + .27f, 0}, {penOut, penHalf + .27f, 0}, 9);
    }

    void build() {
        footing();
        sidewalls();
        gables();
        roofs();
        milkroom();
        silo();
        stalls();
        slab();
        corral();
        setting();
        complete(eave * .8f, 50, 182000, [&](Vec3 p) {
            if (std::abs(p.x) < hl - .2f && std::abs(p.y) < hd - .2f && p.z < top(p.y) + .02f) return .12f;
            if (std::abs(p.x) < hl + .3f && std::abs(p.y) < hd + over && p.z < eave + .05f)
                return .92f - .5f * smoothstep(eave - 1.4f, eave, p.z);
            return .96f;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    Dairy(asset, seed, env, params, "dairy_milking_parlor").build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("dairy_milking_parlor", "building.agricultural",
                    "White block dairy barn with curtain sidewalls, ridge monitor, stainless milk silo and holding pen",
                    generate)
