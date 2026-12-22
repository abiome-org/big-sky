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

// Four open bays face +y. The remaining elevations are clad from the skirt board up.
struct PoleBarn : Site {
    using Site::Site;
    float hw = .5f * param("width", 20, 15, 30);
    float hd = .5f * param("depth", 11, 8, 14);
    float eave = param("eave_height", 4.5f, 3.6f, 5.6f);
    static constexpr float pitch = 1 / 3.f, inner = 1 / 6.f, over = .46f;
    int bays = std::max(3, int(std::lround(2 * hw / 5)));
    float bay = 2 * hw / bays;
    float skin = eave + .52f; // Underside of roof steel at the post line.
    float ridge = skin + hd * pitch;

    PartId pier = part("Drilled concrete piers", "building.foundation");
    PartId post = part("Treated columns and girts", "building.framing");
    PartId truss = part("Scissor trusses and purlins", "building.roof_truss");
    PartId wall = part("Ribbed wall steel", "building.wall");
    PartId trim = part("Formed trim", "building.trim");
    PartId roof = part("Ribbed roof steel", "building.roof");
    PartId drain = part("Gutter and leaders", "building.drainage");
    PartId wagon = part("Hay wagon", "vehicle.trailer");
    PartId disc = part("Tandem disc harrow", "vehicle.implement");
    PartId feed = part("Baled hay", "agriculture.hay");
    PartId tank = part("Farm fuel tank", "storage.tank");

    MaterialId tan = finish(B::GalvanizedSteel, "light_stone_enamel", {.385f, .335f, .25f}, .52f, .43f, 0,
                            {.17f, .13f, .085f});
    MaterialId green = finish(B::GalvanizedSteel, "forest_green_enamel", {.022f, .062f, .040f}, .2f, .5f, 0,
                              {.055f, .080f, .060f});
    MaterialId bare = finish(B::GalvanizedSteel, "galvalume_reverse", {.33f, .345f, .35f}, .3f, .46f, .7f);
    MaterialId treated = finish(B::WeatheredTimber, "copper_treated_pine", {.205f, .172f, .095f}, .38f, .82f, 0,
                                {.135f, .118f, .092f});
    MaterialId pine = finish(B::WeatheredTimber, "framing_spruce", {.34f, .235f, .125f}, .5f, .78f, 0,
                             {.19f, .145f, .095f});
    MaterialId plate = finish(B::GalvanizedSteel, "truss_plate", {.36f, .37f, .37f}, .27f, .43f, .8f);
    MaterialId rust = finish(B::RustedSteel, "tillage_rust", {.155f, .064f, .03f}, .18f, .78f, .15f);
    MaterialId scoured = finish(B::GalvanizedSteel, "soil_polished_steel", {.25f, .235f, .22f}, .22f, .38f, .75f,
                                {.17f, .07f, .03f});
    MaterialId red = finish(B::DarkPaintedWood, "implement_red", {.21f, .034f, .02f}, .35f, .5f, 0, {.13f, .07f, .045f});
    MaterialId rubber = finish(B::AsphaltWeathered, "ply_rubber", {.028f, .027f, .025f}, .042f, .88f, 0, {.1f, .078f, .055f});
    MaterialId hay = finish(B::PineDuffLitter, "cured_hay", {.265f, .19f, .083f}, .43f, .95f);
    MaterialId cream = finish(B::GalvanizedSteel, "tank_enamel", {.54f, .52f, .45f}, .55f, .48f, 0, {.17f, .09f, .05f});
    MaterialId cement = mat_id(B::WeatheredConcrete), zinc = mat_id(B::GalvanizedSteel);

    float line(int i) const { return i * bay - hw; }
    float top(float y) const { return ridge - std::abs(y) * pitch; }

    // Trusses bear on every column line. Web members meet at pressed plates.
    void frames() {
        auto f = group("Columns", post);
        auto t = group("Trusses", truss);
        for (int i = 0; i <= bays; ++i) {
            float x = line(i);
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("pole", 2 * i + (s > 0)));
                float tint = r.range(-.4f, .4f), lean = r.range(-.004f, .004f);
                auto p = f.local(at(x, s * (hd - .11f), 0) * Mat4::rotation_y(lean));
                p.as(pier).drum(.27f, .255f, -.85f, .19f, cement, 28);
                p.as(pier).drum(.255f, .22f, .19f, .215f, cement, 28);
                p.box({0, 0, .235f}, {.27f, .26f, .045f}, plate, .004f);
                for (float k : {-1.f, 1.f}) {
                    p.box({k * .114f, 0, .42f}, {.008f, .15f, .4f}, plate, .002f);
                    for (float z : {.33f, .53f}) p.rod({k * .11f, 0, z}, {k * .134f, 0, z}, .014f, zinc, 6);
                }
                float head = eave + .28f;
                p.box({0, 0, (head + .25f) / 2}, {.215f, .215f, head - .25f}, treated, .007f, tint);
                // Seasoning checks open along the sunny arris.
                for (int c = 0; c < 4; ++c) {
                    float z = r.range(.8f, head - 1.f), l = r.range(.4f, 1.3f), u = r.range(-.06f, .06f);
                    p.box({u, s * .1078f, z}, {.004f, .0015f, l}, mat_id(B::DarkInterior));
                }
            }
            web(t.local(at(x, 0, 0)), i);
            if (i == 0 || i == bays) continue;
            for (float s : {-1.f, 1.f})
                for (float k : {-1.f, 1.f})
                    f.beam({x + k * .1f, s * (hd - .11f), eave - .75f}, {x + k * .85f, s * (hd - .11f), eave + .02f}, .09f, .14f, treated);
        }
        // Doubled headers carry the open elevation.
        for (float s : {-1.f, 1.f})
            for (float k : {-1.f, 1.f})
                f.box({0, s * (hd - .11f) + k * .128f, eave + .15f}, {2 * hw + .2f, .044f, .29f}, treated, .004f, k * .2f);
        // Purlins on edge, with lap joints staggered over the trusses.
        float run = std::hypot(hd + over, (hd + over) * pitch);
        for (int s : {-1, 1}) {
            Vec3 lo{0, s * (hd + over), top(hd + over)}, hi{0, 0, ridge};
            auto q = t.local(slope(lo, hi, X));
            int n = int(run / .61f);
            for (int j = 0; j <= n; ++j)
                for (int i = 0; i < bays; ++i) {
                    float v = lerpf(.05f, run - .09f, float(j) / n), tone = .5f * hash_float(uint32_t(97 * j + 13 * i + s));
                    q.box({(line(i) + line(i + 1)) / 2, v + ((i + j) % 2 ? .021f : -.021f), -.074f},
                          {bay + (i == 0 || i == bays - 1 ? .4f : .3f), .04f, .14f}, pine, .003f, tone - .25f);
                }
        }
        t.as(post).box({0, .021f, ridge - .22f}, {2 * hw, .04f, .19f}, pine, .003f);
    }

    void web(Rig a, int index) {
        float base = eave + .10f, slack = .16f / std::cos(std::atan(pitch));
        auto up = [&](float y) { return top(y) - slack - .07f; };
        auto low = [&](float y) { return base + (hd - std::abs(y)) * inner; };
        Rng r(seed.child("lumber", index));
        auto stick = [&](Vec3 p, Vec3 q, float depth) {
            float tint = r.range(-.35f, .35f);
            for (float k : {-1.f, 1.f}) a.beam(p + X * (k * .021f), q + X * (k * .021f), .038f, depth, pine, .003f, tint + .1f * k);
        };
        auto joint = [&](float y, float z, float w) {
            for (float k : {-1.f, 1.f}) a.box({k * .043f, y, z}, {.0025f, w, .16f}, plate);
        };
        for (float s : {-1.f, 1.f}) {
            stick({0, s * (hd + over - .06f), up(hd + over - .06f)}, {0, 0, up(0)}, .185f);
            stick({0, s * (hd - .02f), low(hd - .02f)}, {0, 0, low(0)}, .14f);
            std::array<float, 4> nodes{.78f, .54f, .32f, .13f};
            for (size_t k = 0; k < nodes.size(); ++k) {
                float y = s * nodes[k] * hd;
                stick({0, y, k % 2 ? low(y) : low(y)}, {0, y, up(y)}, .088f);
                joint(y, up(y), .22f);
                joint(y, low(y), .24f);
                float next = k + 1 < nodes.size() ? s * nodes[k + 1] * hd : 0.f;
                stick({0, y, up(y)}, {0, next, low(next)}, .088f);
            }
            joint(s * (hd - .3f), (up(hd - .3f) + low(hd - .3f)) / 2, .55f);
        }
        stick({0, 0, low(0)}, {0, 0, up(0)}, .14f);
        joint(0, up(0) - .03f, .42f);
        joint(0, low(0), .42f);
        a.rod({0, 0, low(0) + .02f}, {0, 0, up(0)}, .011f, zinc, 8);
    }

    void cladding() {
        struct Side {
            Mat4 frame;
            float half;
            bool gable;
        };
        std::array<Side, 3> sides{Side{at(0, -hd, 0) * Mat4::rotation_z(kPi), hw, false},
                                  Side{at(hw, 0, 0) * Mat4::rotation_z(-kHalfPi), hd, true},
                                  Side{at(-hw, 0, 0) * Mat4::rotation_z(kHalfPi), hd, true}};
        constexpr float skirt = .28f, split = 1.16f;
        for (size_t i = 0; i < sides.size(); ++i) {
            auto& d = sides[i];
            auto a = group("Wall cladding", wall, d.frame);
            Height cap = d.gable ? Height([this](float u) { return top(u) - .03f; }) : Height([this](float) { return top(hd) - .02f; });
            siding(a, seed.child("wainscot", i), -d.half, d.half, skirt - .06f, [](float) { return split; }, {}, green, {}, 1.1f);
            siding(a, seed.child("field", i), -d.half, d.half, split + .02f, cap, {}, tan, {}, .15f);
            a.as(trim).box({0, .024f, split + .01f}, {2 * d.half, .032f, .05f}, green, .004f);
            a.as(trim).box({0, .022f, skirt - .07f}, {2 * d.half, .03f, .055f}, green, .004f);
            // Skirt boards touch grade; the girts keep the steel off the soil.
            a.as(post).box({0, -.032f, .12f}, {2 * d.half, .04f, .5f}, treated, .004f, -.3f);
            for (float z = .92f; z < cap(0) - .1f; z += .82f) {
                float reach = d.half;
                while (d.gable && reach > .3f && cap(reach) < z + .14f) reach -= .1f;
                a.as(post).box({0, -.04f, z}, {2 * reach, .04f, .14f}, pine, .003f, .2f * std::sin(9 * z));
            }
            for (float s : {-1.f, 1.f})
                a.as(trim).box({s * (d.half - .055f), .012f, (skirt + cap(d.half)) / 2 - .02f}, {.13f, .058f, cap(d.half) - skirt + .05f}, green, .006f);
            if (d.gable) {
                // Intermediate column stiffens the end wall.
                for (float y : {-hd / 3, hd / 3}) a.as(post).box({y, -.15f, (cap(y) - .3f) / 2}, {.14f, .19f, cap(y) - .3f}, treated, .005f);
            }
        }
        // Front trim wraps the header and jambs.
        auto f = group("Open bay trim", trim, at(0, hd, 0));
        f.box({0, .055f, eave + .16f}, {2 * hw + .12f, .03f, .38f}, green, .005f);
        f.as(wall).box({0, .036f, (eave + .35f + top(hd)) / 2}, {2 * hw, .022f, top(hd) - eave - .33f}, tan, .003f);
        for (float s : {-1.f, 1.f}) f.box({s * (hw - .03f), .0f, (eave + .2f) / 2 + .1f}, {.25f, .11f, eave - .1f}, green, .006f);
    }

    void roofing() {
        float run = std::hypot(hd + over, (hd + over) * pitch), half = hw + .38f;
        Rib stock{.2286f, .019f, .031f, .011f, .004f, .9144f};
        for (int s : {-1, 1}) {
            Vec3 lo{0, s * (hd + over), top(hd + over)}, hi{0, 0, ridge};
            auto a = group("Roof plane", roof, slope(lo, hi, X));
            ribbed(a, seed.child("roof", s + 1), -half, half, [](float) { return 0.f; }, [run](float) { return run; }, green, stock, .7f);
            // Unpainted backer coat shows from inside the bays.
            Mesh back;
            back.default_material = bare;
            back.default_part = roof;
            back.positions = {{-half, 0, -.003f}, {half, 0, -.003f}, {half, run, -.003f}, {-half, run, -.003f}};
            back.indices = {0, 2, 1, 0, 3, 2};
            append_mesh(a.mesh, back, a.frame);
            screws(a, -half, half, run, zinc, green, .61f, stock);
            snowcap(a, -half, half, run);
            for (float e : {-1.f, 1.f}) {
                a.as(trim).box({e * (half + .004f), run / 2, -.05f}, {.03f, run, .17f}, green, .004f);
                a.as(trim).box({e * (half - .055f), run / 2, .023f}, {.13f, run, .014f}, green, .003f);
            }
            a.as(trim).box({0, .0f, -.075f}, {2 * half, .03f, .15f}, green, .004f);
            a.as(roof).box({0, run - .12f, .024f}, {2 * half, .27f, .009f}, green, .002f);
        }
        auto c = group("Ridge and gutter", roof);
        c.rod({-half, 0, ridge + .024f}, {half, 0, ridge + .024f}, .026f, green, 12);
        // Eave gutter sheds the back slope into two leaders.
        auto g = c.as(drain).local(at(0, -(hd + over + .075f), top(hd + over) - .03f));
        for (float k : {-1.f, 1.f}) {
            g.box({0, k * .06f, -.055f}, {2 * half, .005f, .11f}, green);
            g.box({k * half, 0, -.055f}, {.006f, .12f, .11f}, green);
        }
        g.box({0, 0, -.108f}, {2 * half, .12f, .005f}, green);
        for (float k : {-1.f, 1.f}) {
            float x = k * (hw - .16f), z = top(hd + over) - .14f;
            auto d = c.as(drain);
            d.beam({x, -(hd + over + .07f), z}, {x, -hd - .06f, z - .36f}, .075f, .075f, green);
            d.box({x, -hd - .06f, (z - .34f + .22f) / 2}, {.08f, .075f, z - .54f}, green, .008f);
            d.beam({x, -hd - .06f, .24f}, {x, -hd - .42f, .1f}, .08f, .07f, green);
            d.as(pier).box({x, -hd - .72f, .02f}, {.32f, .72f, .09f}, cement, .012f);
        }
    }

    void tire(Rig a, float r, float w, int lugs) {
        // Axle along x. Rounded shoulders with raised tread bars.
        for (float s : {-1.f, 1.f}) {
            a.local(at(s * w * .32f, 0, 0) * Mat4::rotation_y(s * kHalfPi)).drum(r * .985f, r * .88f, 0, w * .18f, rubber, 36);
            a.local(at(s * w * .4f, 0, 0) * Mat4::rotation_y(s * kHalfPi)).drum(r * .56f, r * .5f, .05f * w, .12f * w, cream, 28);
            a.local(at(s * w * .4f, 0, 0) * Mat4::rotation_y(s * kHalfPi)).drum(.07f, .055f, .1f * w, .28f * w, rust, 14);
        }
        a.local(at(-w * .32f, 0, 0) * Mat4::rotation_y(kHalfPi)).drum(r * .985f, r * .985f, 0, w * .64f, rubber, 36);
        for (int i = 0; i < lugs; ++i)
            a.local(Mat4::rotation_x(kTwoPi * i / lugs) * at((i % 2 ? .2f : -.2f) * w, 0, r * .985f) * Mat4::rotation_z(i % 2 ? .5f : -.5f))
                .box({}, {w * .5f, .03f, .024f}, rubber, .004f);
    }

    void haywagon(Mat4 pose) {
        auto a = group("Flat rack wagon", wagon, pose);
        constexpr float len = 4.6f, wid = 2.3f, deck = .98f;
        for (int i = 0; i < 26; ++i)
            a.box({0, len * ((i + .5f) / 26 - .5f), deck}, {wid, len / 26 - .006f, .04f}, treated, .003f, .5f * hash_float(i) - .25f);
        for (float s : {-1.f, 1.f}) {
            a.box({s * .5f, 0, deck - .11f}, {.09f, len, .18f}, treated, .005f);
            a.box({s * wid / 2, 0, deck - .02f}, {.04f, len + .04f, .12f}, red, .005f);
            a.box({0, s * 1.55f, deck - .3f}, {1.7f, .11f, .11f}, red, .005f);
            a.box({s * .34f, 0, deck - .3f}, {.08f, 3.1f, .08f}, red, .005f);
            for (float e : {-1.f, 1.f}) tire(a.local(at(e * .86f, s * 1.55f, .385f)), .385f, .2f, 28);
        }
        for (int j = 0; j < 5; ++j) a.box({0, -len / 2 + .05f, deck + .28f + .24f * j}, {wid - .1f, .035f, .13f}, treated, .004f);
        for (float s : {-.9f, 0.f, .9f}) a.box({s, -len / 2 + .1f, deck + .65f}, {.08f, .08f, 1.4f}, treated, .004f);
        a.beam({0, 1.6f, .52f}, {0, len / 2 + 1.25f, .3f}, .09f, .09f, red);
        a.rod({0, len / 2 + 1.22f, .25f}, {0, len / 2 + 1.22f, .37f}, .055f, rust, 14);

        // Small square bales, stacked crosswise with tied corners.
        Prototype p;
        p.name = "Square bale";
        Rig b{p.meshes.emplace_back(), feed};
        Mesh m;
        m.default_material = hay;
        m.default_part = feed;
        for (int f = 0; f < 6; ++f) {
            Vec3 n = f / 2 == 0 ? X : (f / 2 == 1 ? Y : Z);
            if (f % 2) n = -n;
            Vec3 u = f / 2 == 2 ? X : Z, v = cross(n, u);
            uint32_t base = m.positions.size();
            for (int i = 0; i <= 12; ++i)
                for (int j = 0; j <= 12; ++j) {
                    Vec3 q = (n + u * (i / 6.f - 1) + v * (j / 6.f - 1)) * Vec3{.23f, .47f, .18f};
                    float cinch = std::exp(-std::pow((std::abs(q.y) - .2f) / .03f, 2.f));
                    float bump = .016f * gradient_noise(q * 17) - .014f * cinch;
                    SurfaceAttrs t;
                    t.color_jitter = clampf(1.1f * gradient_noise(q * Vec3{14, 55, 14}) - .6f * cinch, -1, 1);
                    m.positions.push_back(q * .985f + normalize(q * Vec3{1, .4f, 1}) * bump);
                    m.attrs.push_back(t);
                    if (i == 12 || j == 12) continue;
                    uint32_t k = base + 13 * i + j;
                    m.indices.insert(m.indices.end(), {k, k + 13, k + 14, k, k + 14, k + 1});
                }
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        append_mesh(b.mesh, m);
        CurveSet chaff;
        chaff.material = mat_id(B::DryGrass);
        chaff.part = feed;
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("chaff", i));
            Vec3 d = r.unit_sphere(), t = r.unit_sphere();
            Vec3 h{.23f, .47f, .18f};
            float k = 1 / std::max({std::abs(d.x) / h.x, std::abs(d.y) / h.y, std::abs(d.z) / h.z});
            float l = r.range(.03f, .09f), tint = r.range(-.8f, .6f);
            Vec3 q = d * k;
            chaff.add_strand({q * .98f, q * 1.03f + t * (l * .5f), q * 1.03f + t * l}, {.0013f, .0012f, .0004f}, tint);
        }
        p.curves.push_back(std::move(chaff));
        auto& g = repeat(std::move(p));
        for (int layer = 0; layer < 4; ++layer)
            for (int i = 0; i < 9; ++i)
                for (int j = 0; j < 2 + 2 * (layer % 2); ++j) {
                    Rng r(seed.child("load", layer * 100 + i * 10 + j));
                    float y0 = -len / 2 + .45f + .475f * i, dx = r.range(-.02f, .02f), dy = r.range(-.015f, .015f), yaw = r.range(-.03f, .03f), tone = r.range(.75f, 1.1f);
                    if (y0 > len / 2 - .2f - .5f * layer) continue;
                    if (layer % 2 && i % 2) continue;
                    InstanceState st;
                    st.tint_scale = Vec3(tone);
                    st.scorch = env.burn_severity;
                    float z = deck + .2f + .365f * layer;
                    if (layer % 2)
                        g.add(a.frame * at((j - 1.5f) * .475f + dx, y0 + .24f + dy, z) * Mat4::rotation_z(yaw), st);
                    else
                        g.add(a.frame * at((j - .5f) * .96f + dx, y0 + dy, z) * Mat4::rotation_z(kHalfPi + yaw), st);
                }
    }

    void harrow(Mat4 pose) {
        auto a = group("Disc harrow", disc, pose);
        for (float s : {-1.f, 1.f}) {
            a.box({s * .62f, 0, .86f}, {.1f, 3.f, .1f}, red, .008f);
            tire(a.local(at(s * .42f, -.1f, .36f)), .36f, .22f, 26);
            a.beam({s * .62f, -.5f, .8f}, {s * .3f, -.1f, .4f}, .08f, .08f, red);
            a.beam({s * .62f, 1.5f, .86f}, {0, 2.7f, .55f}, .09f, .09f, red);
        }
        for (float y : {-1.45f, -.5f, .5f, 1.45f}) a.box({0, y, .86f}, {1.35f, .1f, .1f}, red, .008f);
        for (int row : {-1, 1})
            for (int s : {-1, 1}) {
                float yaw = row * s * .29f;
                auto gang = a.local(at(s * .86f, row * 1.02f, 0) * Mat4::rotation_z(yaw));
                gang.box({0, 0, .7f}, {1.62f, .1f, .1f}, red, .008f);
                gang.rod({-.8f, 0, .29f}, {.8f, 0, .29f}, .026f, rust, 10);
                for (float u : {-.55f, .55f}) gang.beam({u, .02f, .68f}, {u, .02f, .33f}, .07f, .07f, red);
                for (int i = 0; i < 8; ++i) {
                    auto d = gang.local(at((i - 3.5f) * .215f, 0, .29f) * Mat4::rotation_y(s * kHalfPi));
                    d.drum(.27f, .12f, 0, .045f, scoured, 30, false);
                    d.drum(.262f, .112f, .004f, .049f, rust, 30, false);
                    d.drum(.125f, .11f, .042f, .049f, rust, 16);
                }
            }
        a.beam({0, 2.6f, .56f}, {0, 3.1f, .42f}, .09f, .06f, rust);
        a.rod({.2f, 1.8f, .72f}, {.2f, .5f, 1.02f}, .045f, red, 14);
        a.rod({.2f, .9f, .93f}, {.2f, -.2f, 1.15f}, .022f, scoured, 12);
    }

    void fueltank(Mat4 pose) {
        auto a = group("Gravity fuel tank", tank, pose);
        auto shell = a.local(at(-.8f, 0, 1.95f) * Mat4::rotation_y(kHalfPi));
        shell.drum(.46f, .46f, 0, 1.6f, cream, 40, false);
        for (float s : {-1.f, 1.f}) {
            auto e = a.local(at(s * .8f, 0, 1.95f) * Mat4::rotation_y(s * kHalfPi));
            e.drum(.46f, .4f, 0, .06f, cream, 40, false);
            e.drum(.4f, .2f, .06f, .11f, cream, 40);
            e.drum(.475f, .475f, -.03f, .01f, cream, 40);
            for (float k : {-1.f, 1.f}) {
                a.beam({s * .68f, k * .58f, -.05f}, {s * .58f, k * .3f, 1.62f}, .06f, .06f, rust);
                a.box({s * .68f, k * .58f, .0f}, {.24f, .24f, .06f}, cement, .01f);
            }
            a.beam({s * .66f, -.52f, .4f}, {s * .66f, .52f, .4f}, .045f, .045f, rust);
            a.beam({s * .66f, -.5f, .45f}, {s * .59f, .34f, 1.5f}, .035f, .035f, rust);
        }
        for (float k : {-1.f, 1.f}) a.box({0, k * .3f, 1.53f}, {1.4f, .06f, .06f}, rust, .003f);
        a.rod({.3f, 0, 2.38f}, {.3f, 0, 2.55f}, .035f, zinc, 14);
        a.rod({-.95f, 0, 1.6f}, {-.95f, 0, 1.45f}, .03f, zinc, 12);
        a.box({-.95f, 0, 1.4f}, {.1f, .1f, .16f}, red, .01f);
        CurveSet hose;
        hose.name = "Delivery hose";
        hose.type = CurveSet::CurveType::RoundBSpline;
        hose.material = rubber;
        hose.part = tank;
        std::vector<Vec3> pts;
        for (Vec3 p : {Vec3{-.95f, 0, 1.34f}, {-1, .06f, .9f}, {-.98f, .2f, .48f}, {-.9f, .34f, .5f}, {-.86f, .36f, .95f}, {-.85f, .32f, 1.35f}})
            pts.push_back(a.frame.transform_point(p));
        hose.add_strand(pts, std::vector<float>(6, .016f));
        out.curves.push_back(std::move(hose));
    }

    void contents() {
        std::array<InstanceGroup*, 2> rolls{};
        for (int i = 0; i < 2; ++i) rolls[i] = &repeat(round_bale(seed.child("roll", i), feed, hay, .76f, 1.22f));
        int count = 0;
        for (int tier = 0; tier < 2; ++tier)
            for (int row = 0; row < 3; ++row)
                for (int k = 0; k < 3 - tier; ++k) {
                    Rng r(seed.child("stack", count));
                    float yaw = kHalfPi + r.range(-.05f, .05f), dy = r.range(-.09f, .09f), tone = r.range(.72f, 1.08f);
                    if (tier && row == 2) continue;
                    InstanceState st;
                    st.tint_scale = Vec3(tone);
                    st.scorch = env.burn_severity;
                    rolls[count++ % 2]->add(at(line(0) + 1.0f + 1.52f * k + .76f * tier, -hd + 1.15f + 1.28f * row + dy, .03f + 1.27f * tier) * Mat4::rotation_z(yaw), st);
                }
        haywagon(at(line(1) + bay * .55f, -.3f, .02f) * Mat4::rotation_z(.05f));
        if (bays > 3) harrow(at(line(3) + bay * .52f, -1.1f, .02f) * Mat4::rotation_z(-.09f));
        fueltank(at(hw + 1.35f, -hd * .45f, 0) * Mat4::rotation_z(kHalfPi));
    }

    void setting() {
        Vec2 lo{-hw - 3.2f, -hd - 3.f}, hi{hw + 3.6f, hd + 7.8f};
        grade(lo, hi);
        // Loads swing toward a common gate, so the wheel tracks converge.
        auto track = [&](Vec2 p) {
            float t = 0;
            for (int i = 0; i < bays; ++i) {
                float mid = line(i) + bay / 2, out = std::max(0.f, p.y - hd);
                float bend = mid + (.42f - mid / hw * .3f) * out * out * .06f;
                for (float k : {-.86f, .86f}) {
                    float d = (p.x - bend - k) / .21f;
                    t = std::max(t, std::exp(-d * d) * smoothstep(-hd + 1.5f, 0, p.y) * (i == 0 ? .45f : 1.f));
                }
            }
            return t;
        };
        auto soil = [&](Vec2 p) {
            Vec3 q{p.x, p.y, 0};
            float n = fbm(q * .7f, 3);
            float pad = std::min(hw + .55f - std::abs(p.x), std::min(p.y + hd + .45f, hi.y - .6f - p.y));
            float yardEdge = std::min(hw + 1.1f - std::abs(p.x), std::min(p.y + hd + .5f, hi.y - .6f - p.y));
            float side = std::min({p.x - hw + .4f, hw + 2.6f - p.x, p.y + hd * .85f, .5f - p.y});
            Soil s;
            float t = track(p);
            s.gravel = smoothstep(-.4f, .7f, std::max({p.y > hd ? yardEdge : pad, side}) + .95f * n) * (.88f + .3f * n);
            s.mud = saturate(.62f * t * (.8f + n) + (p.y < hd - .3f && std::abs(p.x) < hw ? .30f + .4f * n : 0));
            s.z = .035f * smoothstep(-.3f, .6f, pad) - .055f * t + .012f * n;
            // Displaced fines stand proud beside each rut.
            s.damp = .6f * t * smoothstep(hd, hd + 1.2f, p.y);
            return s;
        };
        yard(lo, hi, soil, [&](Vec2 p, float r) {
            for (int i = 0; i <= bays; ++i)
                if (std::abs(p.x - line(i)) < .28f + r && std::abs(std::abs(p.y) - hd + .11f) < .28f + r) return true;
            return std::abs(p.y + hd) < .1f + r && std::abs(p.x) < hw;
        }, 9, 9);
        fringe("rear", {-hw, -hd - .02f, 0}, {hw, -hd - .02f, 0}, 13);
        fringe("west", {-hw - .02f, hd, 0}, {-hw - .02f, -hd, 0}, 13);
        fringe("east", {hw + .02f, -hd, 0}, {hw + .02f, hd, 0}, 12);
        for (int i = 0; i <= bays; ++i)
            fringe(i % 2 ? "pierA" : "pierB", {line(i) + .25f, hd + .2f, 0}, {line(i) - .25f, hd + .2f, 0}, 9, .1f, .7f);
    }

    void build() {
        frames();
        cladding();
        roofing();
        contents();
        setting();
        complete(eave * .5f, 38, 27000, [&](Vec3 p) {
            if (std::abs(p.x) < hw + .3f && std::abs(p.y) < hd + .4f && p.z < top(p.y) - .012f) {
                float depth = hd - p.y;
                if (std::abs(p.x) < hw - .01f && std::abs(p.y) < hd - .01f) return .10f + .5f * std::exp(-.5f * depth);
                return .7f;
            }
            return .96f;
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    PoleBarn(asset, seed, env, params, "pole_barn_equipment_shed").build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pole_barn_equipment_shed", "building.agricultural",
                    "Open-front pole barn with scissor trusses, ribbed steel skin and stored haying equipment",
                    generate)
