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

// Net-wrapped round bale lying on its side, axis along local x, resting on z = 0.
Prototype round_bale(Seed key, PartId id, MaterialId hay, float radius, float width) {
    Prototype p;
    p.name = "Round bale";
    Mesh m;
    m.default_material = hay;
    m.default_part = id;
    constexpr int sides = 56, rows = 10;
    auto rim = [&](float a, float x) {
        float r = radius * (1 + .018f * gradient_noise({3 * std::cos(a), 3 * std::sin(a), x * 2}) +
                            .012f * gradient_noise({x * 16, 9 * std::cos(a), 9 * std::sin(a)}));
        Vec3 q{x, r * std::cos(a), r * std::sin(a)};
        q.z = std::max(q.z, -radius * .93f);
        return q + Z * (radius * .92f);
    };
    auto vertex = [&](Vec3 q, float shade) {
        SurfaceAttrs t;
        t.color_jitter = clampf(shade, -1, 1);
        t.wear = .25f;
        m.positions.push_back(q);
        m.attrs.push_back(t);
    };
    for (int i = 0; i <= rows; ++i)
        for (int k = 0; k <= sides; ++k) {
            float a = kTwoPi * k / sides, x = width * (float(i) / rows - .5f);
            vertex(rim(a, x), .9f * gradient_noise({x * 21, 2 * std::cos(a), 2 * std::sin(a)}) - .2f);
            if (i == rows || k == sides) continue;
            uint32_t b = i * (sides + 1) + k, c = b + sides + 1;
            m.indices.insert(m.indices.end(), {b, c, c + 1, b, c + 1, b + 1});
        }
    // Baler belts leave a tight spiral on each face.
    for (int end : {-1, 1}) {
        uint32_t base = m.positions.size();
        constexpr int rings = 26;
        for (int j = 0; j <= rings; ++j)
            for (int k = 0; k <= sides; ++k) {
                float a = kTwoPi * k / sides, f = float(j) / rings;
                Vec3 e = rim(a, end * width / 2), c{end * (width / 2 + .03f * (1 - f * f)), 0, radius * .92f};
                Vec3 q = lerp(c, e, f);
                float coil = std::sin(kTwoPi * (f * 13 + float(k) / sides));
                q.x += end * (.008f * coil * (1 - f) + .012f * gradient_noise(q * 23));
                vertex(q, .55f * coil * smoothstep(0, .2f, f) + .5f * gradient_noise(q * 17));
                if (j == rings || k == sides) continue;
                uint32_t b = base + j * (sides + 1) + k, d = b + sides + 1;
                if (end > 0)
                    m.indices.insert(m.indices.end(), {b, d, d + 1, b, d + 1, b + 1});
                else
                    m.indices.insert(m.indices.end(), {b, d + 1, d, b, b + 1, d + 1});
            }
    }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    p.meshes.push_back(std::move(m));
    CurveSet stalks;
    stalks.material = mat_id(B::DryGrass);
    stalks.part = id;
    for (int i = 0; i < 1500; ++i) {
        Rng r(key.child("stalk", i));
        bool face = r.chance(.4f);
        float a = r.range(0, kTwoPi), x = r.range(-.5f, .5f) * width, f = std::sqrt(r.uniform());
        Vec3 root = rim(a, face ? (x > 0 ? .5f : -.5f) * width : x);
        Vec3 n{0, std::cos(a), std::sin(a)}, u = Vec3{0, -n.z, n.y};
        if (face) {
            n = {x > 0 ? 1.f : -1.f, 0, 0};
            root = Vec3{root.x, root.y * f, radius * .92f + (root.z - radius * .92f) * f} + n * .02f;
        }
        float len = r.range(.04f, .13f), out = r.range(.02f, .4f), skew = r.range(-.5f, .5f), tint = r.range(-.9f, .5f);
        if (root.z < .05f) continue;
        Vec3 tip = root + (u + X * (face ? 0 : skew) + n * out) * len;
        stalks.add_strand({root - n * .004f, lerp(root, tip, .5f) + n * .006f, tip}, {.0017f, .0015f, .0006f}, tint);
    }
    p.curves.push_back(std::move(stalks));
    return p;
}

// Ridge along y. The hay door gable faces +y and catches the farmyard.
struct Barn : Site {
    using Site::Site;
    float hw = .5f * param("width", 10, 8, 13);
    float hl = .5f * param("length", 16, 11, 24);
    float top = param("height", 10.5f, 9, 12.5f);
    static constexpr float sill = .62f, floorZ = .14f;
    float plate = top * .465f;
    Vec2 eave{hw + .42f, plate - .42f}, knee{hw * .625f, top * .795f}, peak{0, top - .12f};

    PartId stone = part("Fieldstone plinth", "building.foundation");
    PartId board = part("Board and batten siding", "building.wall");
    PartId trim = part("Painted trim", "building.framing");
    PartId doors = part("Rolling crossbuck doors", "building.door");
    PartId sash = part("Divided barn sash", "building.window_frame");
    PartId lights = part("Window lights", "building.glass");
    PartId loft = part("Loft and mow", "building.interior");
    PartId roof = part("Galvanized gambrel sheets", "building.roof");
    PartId cupolas = part("Ridge cupolas", "building.ventilation");
    PartId hoist = part("Hay trolley", "building.equipment");
    PartId feed = part("Round bales", "agriculture.hay");

    MaterialId red = finish(B::WeatheredTimber, "iron_oxide_barn_paint", {.218f, .036f, .024f}, .37f, .72f, 0,
                            {.175f, .128f, .098f});
    MaterialId white = finish(B::WeatheredTimber, "chalked_white_lead", {.60f, .58f, .535f}, .62f, .6f, 0,
                              {.235f, .215f, .18f});
    MaterialId old = finish(B::WeatheredTimber, "sawn_oak", {.135f, .098f, .064f}, .27f, .86f);
    MaterialId tin = finish(B::GalvanizedSteel, "weathered_galvanized_sheet", {.315f, .325f, .325f}, .27f, .52f, .72f,
                            {.155f, .062f, .027f});
    MaterialId bright = finish(B::GalvanizedSteel, "spangled_galvanized", {.41f, .425f, .43f}, .3f, .4f, .85f,
                               {.2f, .17f, .14f});
    MaterialId iron = finish(B::RustedSteel, "wrought_hardware", {.045f, .035f, .029f}, .09f, .7f, .2f);
    MaterialId rope = finish(B::WeatheredTimber, "manila", {.24f, .175f, .095f}, .4f, .95f);
    MaterialId hay = finish(B::PineDuffLitter, "cured_hay", {.265f, .19f, .083f}, .43f, .95f);
    MaterialId cement = mat_id(B::WeatheredConcrete), black = mat_id(B::DarkInterior);
    MaterialId glass = mat_id(B::ArchitecturalGlass);

    float roofline(float x) const {
        x = std::abs(x);
        if (x < knee.x) return lerpf(peak.y, knee.y, x / knee.x);
        return lerpf(knee.y, eave.y, (x - knee.x) / (eave.x - knee.x));
    }

    // Each board weathers on its own: bare grain opens at the foot and under nail lines.
    void plank(Rig a, Seed key, float u0, float u1, float lo, float h0, float h1, float face, float base) {
        Rng r(key);
        float tint = r.range(-.5f, .5f), aging = wear * r.range(.35f, 1.35f), off = r.range(-30, 30);
        float proud = face + r.range(-.003f, .003f);
        Mesh m;
        m.default_material = red;
        m.default_part = a.part;
        int rows = std::max(1, int(std::ceil((std::max(h0, h1) - lo) / .45f)));
        for (int s = 0; s < 3; ++s) {
            Vec3 n = s == 0 ? Y : (s == 1 ? -X : X);
            uint32_t base0 = m.positions.size();
            for (int j = 0; j <= rows; ++j)
                for (int e = 0; e < 2; ++e) {
                    float u = s == 0 ? (e ? u1 : u0) : (s == 1 ? u0 : u1);
                    float z = lerpf(lo, u == u0 ? h0 : h1, float(j) / rows);
                    float y = s == 0 ? proud : (e ? proud : proud - .03f);
                    float peel = gradient_noise({off, z * 1.3f, u * 3}) + .5f * gradient_noise({off, z * 5, u * 3});
                    float foot = std::exp(-1.7f * (z - base));
                    SurfaceAttrs t;
                    t.wear = saturate(aging * (.24f + .7f * peel + .85f * foot));
                    t.drip_factor = saturate(aging * (.4f + peel));
                    t.color_jitter = clampf(tint + .3f * peel - .35f * foot, -1, 1);
                    m.positions.push_back({u, y, z});
                    m.normals.push_back(n);
                    m.tangents.push_back(Z);
                    m.attrs.push_back(t);
                }
            for (int j = 0; j < rows; ++j) {
                uint32_t b = base0 + 2 * j;
                if (s == 1)
                    m.indices.insert(m.indices.end(), {b, b + 2, b + 3, b, b + 3, b + 1});
                else
                    m.indices.insert(m.indices.end(), {b, b + 1, b + 3, b, b + 3, b + 2});
                if (s == 0)
                    for (int k = 0; k < 6; k += 3) std::swap(m.indices[m.indices.size() - 6 + k + 1], m.indices[m.indices.size() - 6 + k + 2]);
            }
        }
        append_mesh(a.mesh, m, a.frame);
    }

    void battens(Rig wall, Seed key, float half, float base, const Height& hi, const std::vector<Hole>& holes) {
        constexpr float width = .262f;
        auto a = wall.as(board);
        around(-half, half, base, hi, holes, [&](float u0, float u1, float lo, const Height& cap) {
            for (int i = int(std::floor(u0 / width)); i * width < u1; ++i) {
                float l = std::max(u0, i * width), r = std::min(u1, (i + 1) * width);
                if (r - l < .004f) continue;
                Seed k = key.child("board", i + 512);
                plank(a, k, l, r, lo, cap(l), cap(r), 0, base);
                float seam = i * width;
                if (seam > u0 + .02f && seam < u1 - .02f)
                    plank(a, k.child("batten"), seam - .024f, seam + .024f, lo, cap(seam), cap(seam), .019f, base);
            }
            // Rough sheathing closes the shell behind shrunken boards.
            Mesh back;
            back.default_material = old;
            back.default_part = loft;
            back.positions = {{u0, -.05f, lo}, {u1, -.05f, lo}, {u1, -.05f, cap(u1)}, {u0, -.05f, cap(u0)}};
            back.indices = {0, 1, 2, 0, 2, 3};
            if (u0 < 0 && u1 > 0) {
                back.positions.push_back({0, -.05f, cap(0)});
                back.indices = {0, 1, 2, 0, 2, 4, 0, 4, 3};
            }
            append_mesh(a.mesh, back, a.frame);
        });
        for (float z = base + 1.15f; z < hi(0); z += 1.3f) {
            float reach = half;
            while (reach > .2f && hi(reach) < z + .15f) reach -= .05f;
            around(-reach, reach, z - .07f, [z](float) { return z + .07f; }, holes,
                   [&](float u0, float u1, float lo, const Height& cap) {
                       wall.as(loft).box({(u0 + u1) / 2, -.12f, (lo + cap(u0)) / 2}, {u1 - u0, .13f, cap(u0) - lo}, old);
                   });
        }
    }

    void window(Rig a, float u, float z, float w, float h, int nx, int nz) {
        auto f = a.as(trim).local(at(u, 0, z));
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w / 2 + .055f), .024f, h / 2}, {.125f, .052f, h + .02f}, white, .005f);
            f.box({s * (w / 2 - .012f), -.07f, h / 2}, {.028f, .15f, h}, white, .003f);
        }
        f.box({0, .029f, h + .075f}, {w + .27f, .062f, .145f}, white, .005f);
        f.local(at(0, .052f, h + .158f) * Mat4::rotation_x(-.2f)).box({}, {w + .33f, .125f, .024f}, white, .003f);
        f.local(at(0, .02f, -.024f) * Mat4::rotation_x(-.13f)).box({}, {w + .29f, .24f, .055f}, white, .006f);
        auto s = f.as(sash).local(at(0, -.082f, 0));
        for (float k : {-1.f, 1.f}) {
            s.box({k * (w / 2 - .038f), 0, h / 2}, {.056f, .04f, h - .02f}, white, .003f);
            s.box({0, 0, h / 2 + k * (h / 2 - .035f)}, {w - .06f, .04f, .058f}, white, .003f);
        }
        for (int i = 1; i < nx; ++i) s.box({w * (float(i) / nx - .5f), .002f, h / 2}, {.024f, .034f, h - .08f}, white, .003f);
        for (int j = 1; j < nz; ++j) s.box({0, .002f, h * j / nz}, {w - .08f, .034f, .024f}, white, .003f);
        for (int i = 0; i < nx; ++i)
            for (int j = 0; j < nz; ++j) {
                Vec3 p = a.frame.transform_point({u + i, 0, z + j});
                float lean = .012f * gradient_noise(p * 3.7f);
                s.as(lights).pane({w * ((i + .5f) / nx - .5f), -.004f, h * (j + .5f) / nz}, w / nx, h / nz, lean, glass);
            }
    }

    // Tongued boards behind a mortised frame, braced corner to corner.
    void crossbuck(Rig a, Seed key, float w, float h, int panels) {
        for (int i = 0, n = int(std::round(w / .19f)); i < n; ++i) {
            float l = w * (float(i) / n - .5f), r = w * (float(i + 1) / n - .5f);
            plank(a, key.child("leaf", i), l + .0015f, r - .0015f, 0, h, h, 0, 0);
        }
        a.box({0, -.045f, h / 2}, {w, .03f, h}, old);
        // Ledges and a single brace clench the boards from behind.
        for (int j = 0; j <= panels; ++j) a.box({0, -.072f, lerpf(.16f, h - .16f, float(j) / panels)}, {w - .06f, .026f, .14f}, old, .004f, .25f);
        for (int j = 0; j < panels; ++j)
            a.beam({-w * .44f, -.071f, lerpf(.23f, h - .16f, float(j) / panels)}, {w * .44f, -.071f, lerpf(.16f, h - .23f, float(j + 1) / panels)}, .024f, .12f, old, .003f, -.2f);
        constexpr float rail = .165f;
        for (float s : {-1.f, 1.f}) a.box({s * (w / 2 - rail / 2), .017f, h / 2}, {rail, .034f, h}, white, .004f);
        float cell = (h - rail) / panels;
        for (int j = 0; j <= panels; ++j) a.box({0, .0165f, rail / 2 + cell * j}, {w - 2 * rail, .032f, rail}, white, .004f);
        for (int j = 0; j < panels; ++j) {
            float z0 = rail + cell * j, z1 = cell * (j + 1), x = w / 2 - rail;
            Vec3 p{-x, .015f, z0}, q{x, .015f, z1};
            float len = std::hypot(q.x - p.x, q.z - p.z), ang = std::atan2(q.z - p.z, q.x - p.x);
            for (float s : {-1.f, 1.f})
                a.local(at(0, .015f + .002f * s, (z0 + z1) / 2) * Mat4::rotation_y(-s * ang))
                    .box({}, {len - .10f, .028f, .135f}, white, .003f);
        }
    }

    // Box track with trolley hangers. The hood sheds rain off the wheels.
    void track(Rig a, float half, float z, std::vector<float> hangers) {
        a.box({0, .115f, z}, {2 * half, .062f, .072f}, tin, .008f);
        a.box({0, .05f, z + .01f}, {2 * half, .06f, .16f}, white, .004f);
        a.local(at(0, .12f, z + .115f) * Mat4::rotation_x(-.32f)).box({}, {2 * half + .1f, .27f, .018f}, tin, .003f);
        for (float u = -half + .12f; u < half; u += .74f) a.box({u, .14f, z + .02f}, {.045f, .03f, .15f}, iron, .003f);
        for (float u : hangers) {
            a.box({u, .134f, z - .16f}, {.06f, .011f, .36f}, iron, .002f);
            a.rod({u, .125f, z - .01f}, {u, .155f, z - .01f}, .038f, iron, 14);
            for (float dz : {-.24f, -.31f}) a.rod({u, .13f, z + dz}, {u, .15f, z + dz}, .012f, iron, 6);
        }
        for (float s : {-1.f, 1.f}) a.box({s * half, .115f, z}, {.03f, .1f, .12f}, iron, .003f);
    }

    void plinth() {
        std::array<InstanceGroup*, 9> cobble{};
        for (int i = 0; i < 9; ++i) {
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 14;
            o.fracture_strength = .34f;
            o.flatten_bottom = .1f;
            o.part = stone;
            o.material = mat_id(i % 4 == 3 ? B::SierraGraniteMossy : B::SierraGranite);
            Prototype p;
            p.name = "Dressed fieldstone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("cobble", i), {.56f, .5f, .56f}, o));
            cobble[i] = &repeat(std::move(p));
        }
        auto slab = group("Barn floor", stone);
        slab.box({0, 0, (floorZ - .7f) / 2}, {2 * hw - .1f, 2 * hl - .1f, floorZ + .7f}, cement, .02f);
        auto course = [&](Rig wall, Seed key, float half, std::vector<Hole> gaps) {
            around(-half, half, -.65f, [&](float) { return sill; }, gaps,
                   [&](float a, float b, float lo, const Height& hi) {
                       wall.box({(a + b) / 2, -.235f, (lo + hi(a)) / 2}, {b - a, .36f, hi(a) - lo}, mat_id(B::LimeMortar));
                       wall.as(trim).box({(a + b) / 2, .012f, hi(a) - .012f}, {b - a, .11f, .04f}, old, .005f);
                       int rows = 4;
                       for (int j = 0; j < rows; ++j) {
                           Rng r(key.child("course", j).child(int(100 * (a + 40))));
                           float h = (sill + .2f) / rows, z = -.2f + h * (j + .5f), u = a;
                           if (z > hi(a)) break;
                           while (u < b - .05f) {
                               float w = std::min(r.range(.2f, .52f), b - u);
                               if (b - u - w < .12f) w = b - u;
                               float turn = r.range(-.12f, .12f), deep = r.range(.2f, .29f), shade = r.range(.42f, .98f);
                               float warm = r.range(.86f, 1.02f), flip = r.chance(.5f) ? kPi : 0.f, sag = r.range(-.012f, .012f);
                               InstanceState st;
                               st.tint_scale = {shade, shade * (.96f + .02f * warm), shade * warm * .92f};
                               st.nir_scale = shade;
                               st.weathering = .3f * wear;
                               st.moisture = j ? 0 : .3f * env.moisture;
                               st.snow = env.snow_load;
                               st.scorch = env.burn_severity;
                               cobble[r.range_int(0, 8)]->add(
                                   wall.frame * at(u + w / 2, -.045f, z + sag) * Mat4::rotation_y(turn + flip) *
                                       Mat4::scale({w * .96f, deep, h * 1.02f}), st);
                               u += w;
                           }
                       }
                   });
        };
        auto walls = group("Lime-bedded wall", stone);
        for (int s : {-1, 1}) {
            course(walls.local(side(s)), seed.child("long", s + 1), hl, sideGaps(s));
            course(walls.local(end(s)), seed.child("short", s + 1), hw, {doorGap(s)});
        }
    }

    Mat4 side(int s) const { return at(s * hw, 0, 0) * Mat4::rotation_z(-s * kHalfPi); }
    Mat4 end(int s) const { return at(0, s * hl, 0) * Mat4::rotation_z(s > 0 ? 0 : kPi); }
    Hole doorGap(int s) const { return s > 0 ? Hole{-1.75f, 1.75f, floorZ, 3.72f} : Hole{-1.35f, 1.35f, floorZ, 3.1f}; }
    std::vector<Hole> sideGaps(int s) const {
        if (s > 0) return {{-hl * .62f - .55f, -hl * .62f + .55f, floorZ, 2.3f}};
        return {{-hl * .22f - .6f, -hl * .22f + .6f, floorZ, 2.36f}, {hl * .22f - .6f, hl * .22f + .6f, floorZ, 2.36f}};
    }

    void walls() {
        for (int s : {-1, 1}) {
            auto a = group("Eave elevation", board, side(s));
            auto holes = sideGaps(s);
            std::vector<float> bays;
            for (float f : {-.80f, -.50f, .02f, .50f, .80f}) {
                float u = f * hl;
                bool clear = std::all_of(holes.begin(), holes.end(), [&](const Hole& h) {
                    return u + .72f < h.left || u - .72f > h.right;
                });
                if (clear) bays.push_back(u);
            }
            auto cut = holes;
            for (float u : bays) cut.push_back({u - .48f, u + .48f, 1.5f, 2.78f});
            battens(a, seed.child("eave", s + 1), hl, sill, [this](float) { return plate; }, cut);
            for (float u : bays) window(a, u, 1.5f, .96f, 1.28f, 3, 3);
            for (size_t i = 0; i < holes.size(); ++i) stall(a, seed.child("stall", 2 * i + (s > 0)), holes[i], s > 0);
            a.as(trim).box({0, .03f, plate - .09f}, {2 * hl + .05f, .046f, .2f}, white, .004f);
            for (float e : {-1.f, 1.f})
                a.as(trim).box({e * (hl - .07f), .03f, (sill + plate) / 2}, {.2f, .055f, plate - sill}, white, .005f);
        }
        for (int s : {-1, 1}) gable(s);
    }

    void stall(Rig a, Seed key, Hole h, bool person) {
        float w = h.right - h.left, u = (h.left + h.right) / 2, tall = h.hi - h.lo;
        auto f = a.as(trim).local(at(u, 0, h.lo));
        for (float s : {-1.f, 1.f}) f.box({s * (w / 2 + .05f), .02f, tall / 2}, {.14f, .16f, tall}, white, .005f);
        f.box({0, .025f, tall + .07f}, {w + .27f, .17f, .16f}, white, .005f);
        f.box({0, .02f, -.07f}, {w + .2f, .42f, .15f}, cement, .012f);
        auto leaf = a.as(doors).local(at(u, -.05f, h.lo + .015f));
        if (person) {
            crossbuck(leaf, key, w - .02f, tall - .03f, 2);
        } else {
            crossbuck(leaf, key.child("lower"), w - .02f, 1.2f, 1);
            // The upper half of a Dutch door stands hooked open on fair days.
            auto wing = leaf.local(at(-w / 2 + .02f, .06f, 1.225f) * Mat4::rotation_z(1.98f) * at(w / 2 - .02f, 0, 0));
            crossbuck(wing, key.child("upper"), w - .03f, tall - 1.26f, 1);
        }
        for (float z : {.25f, person ? tall - .3f : .95f}) leaf.box({-w * .33f, .04f, z}, {w * .3f, .012f, .05f}, iron, .003f);
        leaf.box({w * .42f, .055f, 1.05f}, {.03f, .05f, .17f}, iron, .008f);
    }

    void gable(int s) {
        auto a = group("Gambrel elevation", board, end(s));
        Hole door = doorGap(s);
        float loftZ = plate + .42f, lw = s > 0 ? 2.1f : 1.3f, lh = s > 0 ? 2.2f : 1.5f;
        Hole mow{-lw / 2, lw / 2, loftZ, loftZ + lh};
        std::vector<Hole> holes{door, mow};
        std::vector<Vec3> sashes;
        for (float k : {-1.f, 1.f}) {
            sashes.push_back({k * hw * .72f, 1.5f, 0});
            if (s > 0) sashes.push_back({k * hw * .52f, loftZ + .2f, 1});
        }
        for (auto& w : sashes) {
            float hx = w.z > 0 ? .36f : .48f, tall = w.z > 0 ? .98f : 1.28f;
            holes.push_back({w.x - hx, w.x + hx, w.y, w.y + tall});
        }
        auto cap = [this](float u) { return roofline(u) - .16f; };
        battens(a, seed.child("gable", s + 1), hw, sill, cap, holes);
        for (auto& w : sashes) window(a, w.x, w.y, w.z > 0 ? .72f : .96f, w.z > 0 ? .98f : 1.28f, w.z > 0 ? 2 : 3, w.z > 0 ? 2 : 3);

        // Rolling leaves run outside the frame; one is left cracked for air.
        float w = door.right - door.left, tall = door.hi - door.lo;
        auto f = a.as(trim).local(at(0, 0, door.lo));
        for (float k : {-1.f, 1.f}) f.box({k * (w / 2 + .07f), .025f, tall / 2}, {.18f, .07f, tall}, white, .005f);
        f.box({0, .025f, tall + .08f}, {w + .32f, .07f, .2f}, white, .005f);
        auto d = a.as(doors).local(at(0, .085f, door.lo + .03f));
        float leaf = w / 2 + .06f, slide = s > 0 ? .62f : .08f;
        crossbuck(d.local(at(-leaf / 2, 0, 0)), seed.child("leaf", 2 * s + 4), leaf, tall + .06f, 2);
        crossbuck(d.local(at(leaf / 2 + slide, 0, 0)), seed.child("leaf", 2 * s + 5), leaf, tall + .06f, 2);
        for (float k : {-1.f, 1.f}) {
            float u = k < 0 ? -.16f : slide + .16f;
            d.box({u, .065f, 1.12f}, {.035f, .05f, .26f}, iron, .01f);
        }
        track(d, leaf + (s > 0 ? 1.55f : 1.2f), tall + .32f,
              {-leaf + .3f, -.3f, slide + .3f, slide + leaf - .3f});

        auto m = a.as(doors).local(at(0, .055f, mow.lo));
        for (float k : {-1.f, 1.f}) a.as(trim).box({k * (lw / 2 + .06f), .022f, mow.lo + lh / 2}, {.16f, .06f, lh}, white, .005f);
        a.as(trim).box({0, .025f, mow.lo - .07f}, {lw + .34f, .085f, .15f}, white, .005f);
        if (s > 0) {
            float open = .34f;
            crossbuck(m.local(at(-lw / 4 - .02f - open, 0, 0)), seed.child("mow"), lw / 2 + .04f, lh + .05f, 1);
            crossbuck(m.local(at(lw / 4 + .02f, 0, 0)), seed.child("mow", 1), lw / 2 + .04f, lh + .05f, 1);
            track(m, lw / 2 + .75f, lh + .2f, {-lw / 2 - open + .2f, -open - .2f, .2f, lw / 2 - .2f});
        } else {
            crossbuck(m.local(at(0, 0, 0)), seed.child("mow", 2), lw + .1f, lh + .05f, 1);
            a.as(trim).box({0, .03f, mow.hi + .1f}, {lw + .34f, .1f, .16f}, white, .005f);
        }
        for (float k : {-1.f, 1.f})
            a.as(trim).box({k * (hw - .07f), .031f, (sill + plate) / 2}, {.2f, .055f, plate - sill}, white, .005f);
        a.as(trim).box({0, .026f, plate + .08f}, {2 * hw - .3f, .046f, .17f}, white, .004f);

        // Gooseneck barn light over the doors.
        if (s > 0) {
            auto lamp = a.as(hoist).local(at(0, 0, door.hi + .98f));
            lamp.rod({0, 0, 0}, {0, .12f, .1f}, .013f, iron);
            lamp.rod({0, .12f, .1f}, {0, .42f, .12f}, .013f, iron);
            lamp.rod({0, .42f, .12f}, {0, .5f, .02f}, .013f, iron);
            lamp.local(at(0, .5f, -.1f)).drum(.17f, .045f, 0, .12f, bright, 24, false);
            lamp.local(at(0, .5f, -.07f)).drum(.035f, .03f, 0, .1f, white, 12);
        }
    }

    // Four slopes. The upper pair run out past the gable into a pointed hay hood.
    void roofing() {
        constexpr float rake = .38f, prow = 1.75f;
        auto rim = group("Rake and eave boards", trim);
        for (int s : {-1, 1})
            for (int upper = 0; upper < 2; ++upper) {
                Vec2 a = upper ? knee : eave, b = upper ? peak : knee;
                Vec3 lo{s * a.x, 0, a.y}, hi{s * b.x, 0, b.y};
                float run = length(hi - lo);
                auto f = group(upper ? "Upper roof slope" : "Lower roof slope", roof, slope(lo, hi, Y));
                float dir = f.frame.transform_vector(X).y;
                float half = hl + rake;
                auto foot = [=](float u) {
                    float over = u * dir - half;
                    return upper && over > 0 ? run * std::min(1.f, over / prow) : (upper ? -.05f : 0.f);
                };
                float u0 = dir > 0 ? -half : -half - (upper ? prow : 0), u1 = dir > 0 ? half + (upper ? prow : 0) : half;
                ribbed(f, seed.child("pan", 2 * s + upper + 4), u0, u1, foot, [run](float) { return run; }, tin,
                       {.2032f, .017f, .026f, .011f, .004f, .66f}, .55f);
                f.as(loft).box({0, run / 2, -.033f}, {2 * half - .02f, run, .028f}, old);
                screws(f, -half, half, run, bright, iron, .5f, {.2032f, .017f, .026f, .011f, .004f, .66f});
                snowcap(f, -half, half, run);
                if (upper) {
                    // Hood soffit boards follow the prow.
                    Mesh m;
                    m.default_material = old;
                    m.default_part = trim;
                    float e = dir * half, t = dir * (half + prow);
                    m.positions = {{e, 0, -.05f}, {t, run, -.05f}, {e, run, -.05f}};
                    m.indices = {0, 1, 2};
                    append_mesh(f.mesh, m, f.frame);
                    rim.beam({lo.x, half, lo.z - .06f}, {0, half + prow, hi.z - .06f}, .045f, .17f, white);
                }
                for (int e : {-1, 1}) {
                    if (upper && e > 0) continue;
                    Vec3 shift{0, e * (half - .02f), -.09f};
                    rim.beam(lo + shift, hi + shift, .045f, .2f, white, .004f);
                }
                if (upper) continue;
                rim.box({s * (eave.x - .02f), 0, eave.y - .1f}, {.045f, 2 * half, .19f}, white, .004f);
                for (float v = -half + .3f; v < half; v += .61f)
                    rim.as(loft).beam(lo + Vec3{-s * .02f, v, -.12f}, lerp(lo, hi, .25f) + Vec3{0, v, -.12f}, .05f, .14f, old);
                // Flashing laps the steep pitch at the knuckle.
                rim.as(roof).beam({s * (knee.x + .02f), -half, knee.y + .028f}, {s * (knee.x + .02f), half, knee.y + .028f},
                                  .16f, .02f, bright);
            }
        float ridge = 2 * (hl + rake) + prow;
        for (float k : {-1.f, 1.f})
            rim.as(roof).local(at(k * .095f, prow / 2, peak.y + .012f) * Mat4::rotation_y(k * std::atan2(peak.y - knee.y, knee.x)))
                .box({}, {.22f, ridge, .018f}, bright, .003f);
        rim.as(roof).rod({0, -hl - rake, peak.y + .045f}, {0, hl + rake + prow, peak.y + .045f}, .03f, bright, 12);

        // The hay beam carries the fork trolley clear of the sill.
        auto h = group("Hay hoist", hoist);
        float z = peak.y - .42f, tip = hl + rake + prow - .18f;
        h.beam({0, -hl + 1, z}, {0, tip, z}, .15f, .22f, old, .008f);
        h.box({0, tip - .05f, z - .15f}, {.05f, .3f, .035f}, iron, .004f);
        float c = tip - .32f;
        for (float dy : {-.09f, .09f})
            for (float dx : {-.1f, .1f}) h.rod({dx * .6f, c + dy, z - .15f}, {dx, c + dy, z - .15f}, .04f, iron, 14);
        h.box({0, c, z - .24f}, {.17f, .24f, .09f}, iron, .008f);
        h.rod({-.05f, c, z - .39f}, {.05f, c, z - .39f}, .1f, iron, 20);
        CurveSet line;
        line.name = "Hoist rope";
        line.type = CurveSet::CurveType::RoundBSpline;
        line.material = rope;
        line.part = hoist;
        line.add_strand({{0, c + .1f, z - .39f}, {.01f, c + .1f, z - 1.2f}, {.03f, c + .07f, z - 2.1f}, {.02f, c + .08f, z - 2.7f}},
                        std::vector<float>(4, .012f));
        line.add_strand({{0, c - .1f, z - .39f}, {0, hl + .5f, z - 1.6f}, {.12f, hl + .16f, z - 3.f}, {.2f, hl + .13f, z - 4.4f}},
                        std::vector<float>(4, .011f));
        out.curves.push_back(std::move(line));
        h.rod({.02f, c + .08f, z - 2.7f}, {.02f, c + .08f, z - 2.86f}, .016f, iron);
        h.beam({.02f, c + .08f, z - 2.86f}, {.02f, c + .2f, z - 2.98f}, .025f, .025f, iron);
        h.beam({.02f, c + .2f, z - 2.98f}, {.02f, c + .24f, z - 2.84f}, .02f, .02f, iron);
        for (float k : {-1.f, 1.f}) h.beam({k * .55f, hl + .02f, z - .55f}, {0, tip - .75f, z - .06f}, .07f, .09f, old);
    }

    void cupola(Rig a, bool vane) {
        constexpr float w = 1.12f, lo = .42f, hi = 1.42f;
        float fall = (peak.y - knee.y) / knee.x;
        // The curb is scribed to both slopes.
        for (float k : {-1.f, 1.f}) a.box({0, k * (w / 2 + .03f), .1f}, {w + .16f, .05f, 2 * lo - .1f}, tin, .004f);
        for (float k : {-1.f, 1.f}) a.box({k * (w / 2 + .03f), 0, .1f - .3f * fall}, {.05f, w + .1f, 2 * lo}, tin, .004f);
        a.box({0, 0, lo + .03f}, {w + .24f, w + .24f, .06f}, bright, .01f);
        for (float i : {-1.f, 1.f})
            for (float j : {-1.f, 1.f}) a.box({i * (w / 2 - .04f), j * (w / 2 - .04f), (lo + hi) / 2}, {.1f, .1f, hi - lo}, bright, .008f);
        a.box({0, 0, (lo + hi) / 2}, {w - .3f, w - .3f, hi - lo}, black);
        for (int q = 0; q < 4; ++q) {
            auto f = a.local(Mat4::rotation_z(q * kHalfPi) * at(0, w / 2 - .05f, 0));
            for (int j = 0; j < 9; ++j)
                f.local(at(0, 0, lo + .11f + j * .1f) * Mat4::rotation_x(-.72f)).box({}, {w - .16f, .125f, .009f}, tin, 0, .1f * (j % 3 - 1));
        }
        a.box({0, 0, hi + .03f}, {w + .3f, w + .3f, .06f}, bright, .012f);
        // Flared pagoda cap raised in four folded facets.
        Mesh cap;
        cap.default_material = tin;
        cap.default_part = a.part;
        std::array<Vec2, 5> prof{Vec2{w / 2 + .2f, hi + .06f}, {.5f, hi + .2f}, {.29f, hi + .43f}, {.12f, hi + .74f}, {.045f, hi + .92f}};
        for (int q = 0; q < 4; ++q) {
            auto turn = Mat4::rotation_z(q * kHalfPi);
            for (int i = 0; i + 1 < int(prof.size()); ++i) {
                Vec2 p = prof[i], n = prof[i + 1];
                uint32_t b = cap.positions.size();
                for (Vec3 v : {Vec3{p.x, p.x, p.y}, Vec3{-p.x, p.x, p.y}, Vec3{-n.x, n.x, n.y}, Vec3{n.x, n.x, n.y}})
                    cap.positions.push_back(turn.transform_point(v));
                cap.indices.insert(cap.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
        }
        append_mesh(a.mesh, cap, a.frame);
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i + 1 < int(prof.size()); ++i) {
                auto r = a.local(Mat4::rotation_z(q * kHalfPi));
                r.rod({prof[i].x, prof[i].x, prof[i].y}, {prof[i + 1].x, prof[i + 1].x, prof[i + 1].y}, .014f, bright, 8);
            }
        a.local(at(0, 0, hi + .97f)).drum(.07f, .07f, -.05f, .05f, bright, 16);
        a.rod({0, 0, hi + .9f}, {0, 0, hi + (vane ? 1.75f : 1.32f)}, .011f, iron, 8);
        if (!vane) return;
        auto v = a.local(at(0, 0, hi + 1.55f) * Mat4::rotation_z(.7f));
        v.rod({-.38f, 0, 0}, {.42f, 0, 0}, .009f, iron, 8);
        Mesh m;
        m.default_material = iron;
        m.default_part = a.part;
        m.positions = {{.42f, 0, .07f}, {.42f, 0, -.07f}, {.6f, 0, 0}, {-.4f, 0, .1f}, {-.4f, 0, -.1f}, {-.2f, 0, 0}, {-.52f, 0, .1f}, {-.52f, 0, -.1f}};
        m.indices = {0, 1, 2, 3, 6, 5, 6, 7, 5, 7, 4, 5};
        append_mesh(v.mesh, m, v.frame);
        for (int k = 0; k < 2; ++k) a.local(at(0, 0, hi + 1.22f) * Mat4::rotation_z(k * kHalfPi)).rod({-.24f, 0, 0}, {.24f, 0, 0}, .006f, iron, 6);
    }

    void interior() {
        auto a = group("Mow floor and stalls", loft);
        a.box({0, 0, plate - .1f}, {2 * hw - .4f, 2 * hl - .3f, .06f}, old);
        for (float y = -hl + 1.6f; y < hl; y += 2.6f) {
            a.box({0, y, plate - .28f}, {2 * hw - .4f, .16f, .28f}, old);
            for (float s : {-1.f, 1.f}) a.box({s * 1.95f, y, (floorZ + plate) / 2 - .1f}, {.18f, .18f, plate - floorZ - .2f}, old);
        }
        for (float s : {-1.f, 1.f})
            for (int j = 0; j < 5; ++j) a.box({s * 1.98f, -.6f, floorZ + .2f + .24f * j}, {.04f, 2 * hl - 4.f, .2f}, old, 0, .1f * j - .2f);
    }

    void setting() {
        Vec2 lo{-hw - 4.6f, -hl - 3.6f}, hi{hw + 3.4f, hl + 7.4f};
        grade(lo, hi);
        auto a = group("Entry ramps", stone);
        for (int s : {-1, 1}) {
            auto d = doorGap(s);
            Mesh m = geom_ops::make_beveled_box({(d.right - d.left) / 2 + .35f, .75f, .25f}, .02f, slabwork, stone);
            for (auto& p : m.positions)
                if (p.z > 0) p.z -= .115f * (p.y / .75f + 1) * .5f;
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            append_mesh(a.mesh, m, end(s) * at(0, .72f, floorZ - .25f));
        }
        auto drive = [&](Vec2 p) {
            // Yard in front, thinning into two tracks down the west side.
            float front = std::min(hw + 1.6f - std::abs(p.x), hi.y - 1.f - p.y);
            front = std::min(front, p.y - hl + 1);
            float lane = 1.75f - std::abs(p.x + hw + 2.2f + .25f * std::sin(p.y * .3f));
            float drip = .75f - std::abs(std::max(std::abs(p.x) - hw, std::abs(p.y) - hl) - .2f);
            float back = std::min(2.f - std::abs(p.x), -hl + .5f - p.y);
            return std::max({front, lane, .8f * drip, back});
        };
        auto soil = [&](Vec2 p) {
            Vec3 q{p.x, p.y, 0};
            float n = fbm(q * .75f, 3), f = drive(p);
            Soil s;
            s.gravel = smoothstep(-.35f, .75f, f + .9f * n) * (.86f + .3f * n);
            float t = p.x + hw + 2.2f + .25f * std::sin(p.y * .3f);
            float track = std::max(std::exp(-std::pow((std::abs(t) - .78f) / .2f, 2.f)) * smoothstep(hl + 4, hl, p.y),
                                   .8f * std::exp(-std::pow((std::abs(p.x + .12f * (p.y - hl)) - .8f) / .24f, 2.f)) * smoothstep(hl, hl + 1.2f, p.y));
            s.mud = .52f * track * saturate(.8f + n);
            s.z = -.022f * track + .008f * n;
            float crown = smoothstep(.75f, .1f, std::abs(t)) * smoothstep(hl + 2, hl - 1, p.y);
            s.gravel *= 1 - .7f * crown;
            s.damp = .5f * track;
            return s;
        };
        yard(lo, hi, soil, [&](Vec2 p, float r) {
            return std::abs(p.x) < hw + r && std::abs(p.y) < hl + r;
        });
        for (int s : {-1, 1}) {
            fringe(s > 0 ? "east" : "west", {s * hw + .02f * s, -s * hl, 0}, {s * hw + .02f * s, s * hl, 0}, 13);
            fringe(s > 0 ? "door_r" : "door_l", {s > 0 ? hw : -2.1f, hl + .02f, 0}, {s > 0 ? 2.1f : -hw, hl + .02f, 0}, 13);
        }
        fringe("back", {-hw, -hl - .02f, 0}, {hw, -hl - .02f, 0}, 10);

        std::array<InstanceGroup*, 2> bales{};
        for (int i = 0; i < 2; ++i) bales[i] = &repeat(round_bale(seed.child("bale", i), feed, hay, .74f, 1.2f));
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("row", i));
            float yaw = r.range(-.09f, .09f), dx = r.range(-.08f, .08f), turn = r.range(0, 1);
            InstanceState st;
            st.tint_scale = Vec3(.85f + .25f * turn);
            st.snow = env.snow_load;
            st.scorch = env.burn_severity;
            bales[i % 2]->add(at(hw + 1.35f + dx, -hl + 3.f + 1.58f * i, 0) * Mat4::rotation_z(yaw), st);
        }
    }

    void build() {
        plinth();
        walls();
        roofing();
        auto c = group("Cupolas", cupolas);
        for (int s : {-1, 1}) cupola(c.local(at(0, s * hl * .42f, peak.y - .1f)), s > 0);
        interior();
        setting();
        complete(top * .44f, 34, 61000, [&](Vec3 p) {
            if (std::abs(p.x) < hw - .06f && std::abs(p.y) < hl - .04f && p.z < roofline(p.x) - .02f) return .04f;
            float under = smoothstep(eave.y - 1.1f, eave.y, p.z) * smoothstep(eave.y + .05f, eave.y, p.z);
            return .95f - .55f * under;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    Barn(asset, seed, env, params, "gambrel_red_barn").build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("gambrel_red_barn", "building.agricultural",
                    "Two-story board-and-batten gambrel barn with crossbuck doors, hay hood and ridge cupolas",
                    generate)
