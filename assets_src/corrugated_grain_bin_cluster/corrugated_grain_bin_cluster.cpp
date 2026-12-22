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
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
// Local +Y points outward at azimuth a, with the origin on a wall of radius r.
Mat4 onWall(float a, float r) { return Mat4::rotation_z(a - kHalfPi) * at(Y * r); }

// A drafting frame. Everything drawn through it lands in one mesh and part.
struct Pen {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};

    Pen in(const Mat4& m) const { return {mesh, part, frame * m}; }
    Pen as(PartId p) const { return {mesh, p, frame}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const { append_mesh(mesh, m, frame * xf, tint); }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(c), tint);
    }
    void drum(Vec3 base, float r0, float r1, float h, MaterialId mat, int n = 24) const {
        add(geom_ops::make_cylinder(r0, r1, h, n, 1, mat, part), at(base));
    }
    void cone(Vec3 a, Vec3 b, float r0, float r1, MaterialId mat, int n = 16) const {
        auto f = Basis::from_normal(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a)).drum({}, r0, r1, length(b - a), mat, n);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int n = 8) const { cone(a, b, r, r, mat, n); }
    // Rectangular section, w across and h in the vertical plane of the run.
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        Vec3 u = normalize(b - a), v = cross(Z, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h}, mat, bevel);
    }
    void pipe(const std::vector<Vec3>& pts, float r, MaterialId mat, int n = 14, int steps = 5) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; i++) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> path;
        for (Vec3 p : pts) path.push_back({p});
        SweepOptions o;
        Vec3 t = normalize(pts[1] - pts[0]);
        o.up = std::abs(t.z) > .9f ? X : Z;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, path, o));
    }
    // Surface of revolution through (radius, z) pairs, listed so the outside is on the right.
    void lathe(const std::vector<Vec2>& prof, MaterialId mat, int n = 48) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (size_t j = 0; j + 1 < prof.size(); j++) {
            uint32_t base = m.positions.size();
            for (int k = 0; k < 2; k++)
                for (int i = 0; i <= n; i++) {
                    m.positions.push_back(radial(i == n ? 0 : kTwoPi * i / n) * prof[j + k].x + Z * prof[j + k].y);
                    Vec2 d = prof[j + 1] - prof[j];
                    m.normals.push_back(normalize(radial(i == n ? 0 : kTwoPi * i / n) * d.y - Z * d.x));
                    m.uvs.push_back({float(i) / n, prof[j + k].y});
                }
            for (uint32_t i = 0; i < uint32_t(n); i++) {
                uint32_t a = base + i, b = a + 1, d = a + n + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        }
        add(m);
    }
    void torus(Vec3 c, float major, float minor, MaterialId mat, int n = 96, int k = 6) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (int i = 0; i <= n; i++)
            for (int j = 0; j <= k; j++) {
                float a = i == n ? 0 : kTwoPi * i / n, b = j == k ? 0 : kTwoPi * j / k;
                Vec3 d = radial(a) * std::cos(b) + Z * std::sin(b);
                m.positions.push_back(c + radial(a) * major + d * minor);
                m.normals.push_back(d);
                m.uvs.push_back({float(i) / n, float(j) / k});
                if (i == n || j == k) continue;
                uint32_t p = i * (k + 1) + j, q = p + k + 1;
                m.indices.insert(m.indices.end(), {p, q, q + 1, p, q + 1, p + 1});
            }
        add(m);
    }
};

struct Yard {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering * .7f + env.age * .3f);

    MaterialId finish(const char* name, B from, Vec3 rgb, float nir, float rough, float metal,
                      MicroDetailType detail, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        if (metal < .5f) m.anisotropy = 0;
        return out.custom_materials.register_material(m);
    }
    MaterialId paint(const char* name, Vec3 rgb, float nir, float rough) {
        auto id = finish(name, B::DarkPaintedWood, rgb, nir, rough, 0, MicroDetailType::StuccoTrowel, .01f, 44);
        auto m = out.custom_materials.get(id);
        m.weathering_tint = {.105f, .082f, .058f};
        m.density_kg_m3 = 7850;
        m.combustibility = 0;
        return out.custom_materials.set_material(m);
    }

    Pen group(const char* name, PartId part, const Mat4& frame = {}) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        return {m, part, frame};
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        return g;
    }
    void commit(InstanceGroup g) {
        if (g.count()) out.instances.push_back(std::move(g));
    }

    // Parametric skin whose reflectance is painted per vertex in linear RGB plus 850 nm.
    // Indices below zero depth are dropped where keep() rejects the whole cell.
    using Shape = std::function<Vec3(float, float)>;
    using Paint = std::function<Vec4(Vec3, float, float, SurfaceAttrs&)>;
    Mesh& skin(const char* name, PartId part, MaterialId mat, int nx, int ny, const Shape& shape,
               const Paint& color, bool closed = false, float cull = -1e9f) {
        auto& m = out.meshes.emplace_back();
        m.name = name;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float u = float(i) / nx, v = float(j) / ny;
                Vec3 p = shape(closed && i == nx ? 0 : u, v);
                SurfaceAttrs t;
                m.positions.push_back(p);
                m.uvs.push_back({p.x + p.y * .001f, p.z + p.y});
                m.vertex_albedo.push_back(color(p, u, v, t));
                m.attrs.push_back(t);
            }
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (std::max({m.positions[a].z, m.positions[b].z, m.positions[c].z, m.positions[d].z}) < cull)
                    continue;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        if (closed)
            for (int j = 0; j <= ny; j++) {
                auto &a = m.normals[j * (nx + 1)], &b = m.normals[j * (nx + 1) + nx];
                a = b = normalize(a + b);
            }
        geom_ops::compute_tangents(m);
        return m;
    }

    // Wall face at y = 0, ladder standing off along +Y, optional safety cage above 2.3 m.
    void ladder(Pen a, float lo, float hi, float off, MaterialId steel, bool cage = true) {
        for (float s : {-1.f, 1.f}) a.box({s * .215f, off, (lo + hi + 1) * .5f}, {.012f, .058f, hi - lo + 1}, steel);
        for (float z = lo + .2f; z < hi; z += .305f) a.rod({-.215f, off, z}, {.215f, off, z}, .0115f, steel, 6);
        for (float z = lo + .5f; z < hi; z += 1.62f)
            for (float s : {-1.f, 1.f}) a.box({s * .215f, off * .5f - .02f, z}, {.03f, off + .05f, .042f}, steel);
        if (!cage) return;
        constexpr int n = 12;
        auto rim = [&](int i) {
            float t = kPi * (-.12f + 1.24f * i / n);
            return Vec3{.365f * std::cos(t), off + .33f + .37f * std::sin(t), 0};
        };
        for (float z = lo + 2.3f; z < hi + 1.05f; z += .84f) {
            for (int i = 0; i < n; i++) a.bar(rim(i) + Z * z, rim(i + 1) + Z * z, .007f, .05f, steel);
            for (float s : {-1.f, 1.f}) a.bar({s * .215f, off, z}, rim(s > 0 ? 0 : n) + Z * z, .007f, .05f, steel);
        }
        for (int i = 1; i < n; i += 2) {
            Vec3 p = rim(i);
            a.rod(p + Z * (lo + 2.28f), p + Z * (hi + 1.06f), .011f, steel, 5);
        }
    }

    Prototype tuft(Seed key, PartId part, float tall) {
        Prototype p;
        p.name = "Grass tuft";
        p.curves.resize(2);
        float live = saturate(smoothstep(.02f, .3f, env.season) * (1.12f - smoothstep(.55f, .95f, env.season)));
        live = live * (.42f + .5f * env.moisture + .2f) * (1 - env.burn_severity);
        for (int i = 0; i < 2; i++) {
            p.curves[i].part = part;
            p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
        }
        for (int i = 0; i < 64; i++) {
            Rng r(key.child("blade", i));
            Vec2 q = r.disk();
            Vec3 d{q.x, q.y, 0};
            float h = tall * r.range(.38f, 1.f), w = r.range(.0016f, .0038f);
            Vec3 root = d * .075f - Z * .03f;
            Vec3 tip = root + d * (h * .55f) + X * (.12f * h) + Z * (h * (1 - .42f * length_sq(d)));
            float tone = r.range(-.8f, .7f);
            p.curves[r.chance(live)].add_strand(
                {root, lerp(root, tip, .4f) + Z * (h * .13f), lerp(root, tip, .75f) + Z * (h * .1f), tip},
                {w, w * .9f, w * .5f, .0002f}, tone);
        }
        return p;
    }

    // Traffic surface laid over a graded pad. depth(x, y) is metres inside the
    // spread, and the rim dips below grade so sod and stone interlock.
    struct Surface {
        Vec2 lo, hi;
        std::function<float(float, float)> depth;
        std::function<float(float, float)> bare;   // > 0 where nothing may be scattered
        std::function<float(float, float)> rut;    // 0 .. 1 wheel compaction
        std::function<float(float, float)> weeds;  // 0 .. 1 extra growth
        Vec3 stone{.178f, .158f, .131f};
        Vec3 fines{.112f, .089f, .062f};
        float cell = .14f;
        int pebbles = 9000, tufts = 3200;
    };
    void surface(const Surface& s, PartId gravel, PartId grass) {
        Vec2 size = s.hi - s.lo;
        auto edge = [&](Vec3 p) { return s.depth(p.x, p.y) + .95f * fbm(p * .62f + Vec3(3.7f), 4) + 1.1f * gradient_noise(p * .21f + Vec3(1.9f)); };
        auto level = [&](Vec3 p) {
            float d = edge(p), rut = s.rut(p.x, p.y);
            return lerpf(-.075f, .022f, smoothstep(-.42f, .3f, d)) - .009f * rut + .008f * fbm(p * 2.3f, 3);
        };
        skin("Graded yard surface", gravel, mat_id(B::GravelRoad), int(size.x / s.cell), int(size.y / s.cell),
             [&](float u, float v) {
                 Vec3 p{s.lo.x + size.x * u, s.lo.y + size.y * v, 0};
                 p.z = level(p);
                 return p;
             },
             [&](Vec3 p, float, float, SurfaceAttrs& t) {
                 p.z = 0;
                 float patch = fbm(p * .43f + Vec3(8), 4), grit = gradient_noise(p * 5.1f);
                 float rut = s.rut(p.x, p.y);
                 float dirt = saturate(.42f + 1.1f * patch - .5f * rut + .55f * smoothstep(.9f, -.2f, edge(p)));
                 Vec3 c = lerp(s.stone, s.fines, dirt) * (1 + .22f * grit + .17f * rut);
                 t.moisture = env.moisture * (.16f + .4f * smoothstep(.05f, .5f, -patch));
                 t.color_jitter = .5f * grit;
                 return Vec4(c, luminance(c) * lerpf(1.18f, 1.5f, dirt));
             },
             false, -.05f);
        std::array<InstanceGroup, 5> stones, tufts;
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.part = gravel;
            o.subdivisions = 1;
            o.material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad);
            Prototype p;
            p.name = "Crushed limestone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            stones[i] = repeated(std::move(p));
            tufts[i] = repeated(tuft(seed.child("tuft", i), grass, i < 4 ? .19f + .04f * i : .48f));
        }
        auto spot = [&](Rng& r) {
            float x = r.range(s.lo.x, s.hi.x);
            float y = r.range(s.lo.y, s.hi.y);
            return Vec3{x, y, 0};
        };
        for (int i = 0; i < s.pebbles; i++) {
            Rng r(seed.child("scatter", i));
            Vec3 p = spot(r);
            float d = edge(p);
            if (d < -.35f || s.bare(p.x, p.y) > 0 || !r.chance(.9f - .75f * s.rut(p.x, p.y))) continue;
            float g = .007f + .034f * std::pow(r.uniform(), 3.f);
            float yaw = r.range(0, kTwoPi), flat = r.range(.45f, .8f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.5f, 1.12f));
            st.nir_scale = st.tint_scale.x;
            p.z = std::max(0.f, level(p)) + g * .15f;
            stones[r.range_int(0, 4)].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({g, g * .8f, g * flat}), st);
        }
        for (int i = 0; i < s.tufts * 3; i++) {
            Rng r(seed.child("sod", i));
            Vec3 p = spot(r);
            if (s.bare(p.x, p.y) > 0) continue;
            // Growth is rank along the stone's margin and thins into the mown field.
            float d = edge(p), rim = std::min({p.x - s.lo.x, s.hi.x - p.x, p.y - s.lo.y, s.hi.y - p.y});
            float growth = smoothstep(.25f, -.35f, d) * lerpf(.16f, 1, smoothstep(-1.9f, -.45f, d));
            growth = std::max(growth, s.weeds(p.x, p.y)) * smoothstep(-.1f, 1.5f, rim + .6f * gradient_noise(p * .8f));
            float patch = .55f + 1.1f * gradient_noise(p * 1.3f);
            if (!r.chance(growth * patch * .5f)) continue;
            float g = r.range(.55f, 1.25f), yaw = r.range(0, kTwoPi);
            int kind = r.chance(.07f) ? 4 : r.range_int(0, 3);
            InstanceState st;
            st.tint_scale = Vec3(r.range(1.f, 1.5f));
            tufts[kind].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({g, g, g * (1 - .6f * env.snow_load)}), st);
        }
        for (auto& g : stones) commit(std::move(g));
        for (auto& g : tufts) commit(std::move(g));

        CutoutVolume pad;
        pad.center = {(s.lo.x + s.hi.x) * .5f, (s.lo.y + s.hi.y) * .5f, 0};
        pad.half_extents = {size.x * .5f, size.y * .5f, 1};
        pad.blend_width = 4.5f;
        out.cutouts.push_back(pad);
        auto& h = out.terrain_hint;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.patch_radius = std::max(size.x, size.y) * .5f + 24;
        h.accent_radius = 22;
        h.relief_amplitude = .42f;
        h.slope_deg = .5f;
        h.grass_density = 1.6f;
    }

    void seal() {
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = 2;
        geom_ops::populate_surface_attrs(out, bake);
        // Prototype space knows nothing about grade. Placements carry their own staining.
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                for (auto& t : m.attrs) t.height_above_ground = 2;
        for (auto& m : out.meshes) {
            for (auto& t : m.attrs) {
                float splash = smoothstep(.7f, 0, t.height_above_ground);
                t.wear = saturate(t.wear + wear * (.08f + .22f * splash));
            }
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

constexpr float course = 1.118f, plinth = .34f, pitch30 = .57735f;
constexpr int flutes = 11;

struct Bins : Yard {
    struct Bin {
        Vec3 c;
        float r;
        int rings, sheets;
        float ladder, door, fan;
        float eave() const { return plinth + rings * course; }
        float peak() const { return eave() + r * pitch30; }
    };
    float scale = clampf(params.get_float("scale", 1), .7f, 1.4f);
    int extra = std::lround(clampf(params.get_float("extra_rings", 0), -2, 4));
    bool walkway = params.get_float("catwalk", 1) > .5f;
    float R = 4.57f * scale, r3 = 3.25f * scale;
    std::array<Bin, 3> bins{{{{-2 * R - .76f, 0, 0}, R, 7 + extra, 10, .62f * kPi, .4f * kPi, 1.17f * kPi},
                             {{0, 0, 0}, R, 7 + extra, 10, .3f * kPi, .53f * kPi, .8f * kPi},
                             {{R + 2.7f + r3, 0, 0}, r3, 8 + extra, 7, .36f * kPi, .56f * kPi, 1.86f * kPi}}};
    float legX = R + 1.36f;
    float deck = std::max(bins[0].peak(), bins[2].peak()) + .72f;
    float head = deck + 4.7f;

    PartId pads = out.register_part("Ring footings and equipment pads", "building.foundation");
    PartId shell = out.register_part("Corrugated bin sheets", "silo.wall");
    PartId posts = out.register_part("Stiffeners and wind rings", "building.framing");
    PartId roof = out.register_part("Ribbed conical roof", "silo.roof");
    PartId vent = out.register_part("Peak caps, hatches and roof vents", "building.ventilation");
    PartId access = out.register_part("Caged ladders and roof stairs", "building.ladder");
    PartId bridge = out.register_part("Overhead truss catwalk", "silo.conveyor");
    PartId leg = out.register_part("Bucket elevator leg", "silo.elevator");
    PartId fans = out.register_part("Aeration fans and heaters", "building.ventilation");
    PartId augers = out.register_part("Unload augers", "silo.conveyor");
    PartId doors = out.register_part("Walk-in bin doors", "building.door");
    PartId gravel = out.register_part("Crushed stone yard", "ground.gravel");
    PartId grass = out.register_part("Fence-row grasses", "vegetation.grass");

    using D = MicroDetailType;
    MaterialId bright = finish("bin_sheet_zinc", B::GalvanizedSteel, {.41f, .428f, .438f}, .29f, .4f + .1f * wear, .82f,
                               D::CorrugatedMetal, .05f, 46);
    MaterialId dull = finish("bin_sheet_oxidised", B::GalvanizedSteel, {.345f, .358f, .36f}, .26f, .47f + .1f * wear, .72f,
                             D::CorrugatedMetal, .06f, 40);
    MaterialId steel = finish("hot_dip_section", B::GalvanizedSteel, {.27f, .287f, .293f}, .225f, .5f, .7f,
                              D::CorrugatedMetal, .05f, 60);
    MaterialId grate = finish("serrated_grating", B::GalvanizedSteel, {.215f, .225f, .23f}, .19f, .58f, .65f,
                              D::CorrugatedMetal, .06f, 60);
    MaterialId red = paint("chalked_implement_red", lerp(Vec3{.3f, .03f, .02f}, {.255f, .066f, .048f}, wear), .3f, .5f);
    MaterialId motor = paint("motor_enamel", {.082f, .103f, .118f}, .11f, .5f);
    MaterialId rubber = paint("belting", {.023f, .022f, .021f}, .035f, .86f);
    MaterialId concrete = finish("broomed_pad_concrete", B::WeatheredConcrete, {.225f, .21f, .18f}, .25f, .86f, 0,
                                 D::LimeMortar, .1f, 62);
    MaterialId rust = finish("bin_oxide", B::RustedSteel, {.088f, .05f, .033f}, .135f, .86f, 0, D::LimeMortar, .16f, 70), dark = mat_id(B::DarkInterior);

    InstanceGroup bolts = [&] {
        Prototype p;
        p.name = "Bin bolt with neoprene washer";
        Pen a{p.meshes.emplace_back(), shell};
        a.drum(-Z * .004f, .0165f, .0165f, .008f, steel, 8);
        a.drum(Z * .004f, .0105f, .0095f, .009f, steel, 6);
        return repeated(std::move(p));
    }();
    void bolt(const Mat4& frame, Vec3 p, Vec3 n, float oxide) {
        auto f = Basis::from_normal(n);
        InstanceState st;
        if (oxide > .8f) st.material_override = rust;
        bolts.add(frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), st);
    }

    // One rolled sheet, bolted into a 1.118 m course. Normals follow the
    // corrugation analytically so laps meet without a shading crease.
    Prototype sheet(float r, int count, MaterialId mat) {
        Prototype p;
        p.name = "Rolled corrugated bin sheet";
        Mesh& m = p.meshes.emplace_back();
        m.default_part = shell;
        m.default_material = mat;
        int nx = count > 8 ? 8 : 10;
        constexpr int ny = flutes * 6;
        float arc = kTwoPi / count + .05f / r;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float u = float(i) / nx, v = float(j) / ny, t = kTwoPi * flutes * v;
                Vec3 d = radial((u - .5f) * arc);
                float slope = -.0066f * kTwoPi * flutes / course * std::sin(t);
                m.positions.push_back(d * (r + .0066f * std::cos(t) + .0022f * u) + Z * (v * course));
                m.normals.push_back(normalize(d - Z * slope));
                m.tangents.push_back(cross(Z, d));
                m.uvs.push_back({u * arc * r, v * course});
                SurfaceAttrs a;
                a.color_jitter = .3f * gradient_noise(Vec3{u * 7, v * .8f, r});
                a.drip_factor = wear * (.12f + .4f * smoothstep(.93f, 1, v) + .3f * smoothstep(.97f, 1, u));
                m.attrs.push_back(a);
                if (i == nx || j == ny) continue;
                uint32_t b = j * (nx + 1) + i, c = b + nx + 1;
                m.indices.insert(m.indices.end(), {b, b + 1, c + 1, b, c + 1, c});
            }
        return p;
    }

    // Wedge of roof steel with one raised rib along its leading edge.
    Prototype gore(float r, int count, MaterialId mat) {
        Prototype p;
        p.name = "Ribbed roof gore";
        Mesh& m = p.meshes.emplace_back();
        m.default_part = roof;
        m.default_material = mat;
        float lip = r + .13f, core = .4f, span = kTwoPi / count;
        auto point = [&](int k, float t) {
            float rad = lerpf(lip, core, t), half = std::min(.038f, rad * span * .28f);
            float x = k == 0 ? -half : k == 1 ? -half * .5f : k == 2 ? half * .5f : k == 3 ? half : 0;
            float h = k == 1 || k == 2 ? .047f : 0;
            Vec3 d = radial(k == 5 ? span : k == 4 ? span * .5f : 0), side = k > 3 ? Vec3{} : Y;
            Vec3 q = d * rad + side * x;
            if (k == 5) q += cross(Z, d) * -half;
            return q + Z * ((r - rad) * pitch30 + h * smoothstep(0, .012f, t) + (k == 4 ? .008f : 0));
        };
        constexpr int rows = 10;
        for (int k = 0; k < 5; k++)
            for (int j = 0; j < rows; j++) {
                uint32_t b = m.positions.size();
                float a = float(j) / rows, c = float(j + 1) / rows;
                for (auto [kk, t] : {std::pair{k, a}, {k + 1, a}, {k + 1, c}, {k, c}}) {
                    m.positions.push_back(point(kk, t));
                    m.uvs.push_back({kk * .1f, t * r});
                    SurfaceAttrs s;
                    s.drip_factor = wear * (.12f + .35f * smoothstep(.3f, 0, t));
                    s.color_jitter = .25f * gradient_noise(Vec3{kk * 1.7f, t * 5, r});
                    m.attrs.push_back(s);
                }
                m.indices.insert(m.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
        geom_ops::compute_tangents(m);
        return p;
    }

    // Frame on the roof slope: +Y runs down the pitch, +Z leaves the panel.
    Mat4 slope(const Bin& b, float a, float rad) {
        Vec3 d = radial(a), down = normalize(d - Z * pitch30), up = normalize(d * pitch30 + Z);
        return Mat4::from_basis(cross(down, up), down, up, d * rad + Z * (b.eave() + (b.r - rad) * pitch30));
    }

    void envelope(int id) {
        const Bin& b = bins[id];
        Seed key = seed.child("bin", id);
        auto base = group("Bin ring footing", pads, at(b.c));
        base.lathe({{b.r + .42f, -.75f}, {b.r + .42f, plinth - .05f}, {b.r + .38f, plinth - .015f}, {b.r - .3f, plinth}},
                   concrete, 96);
        std::array<InstanceGroup, 2> stock{repeated(sheet(b.r, b.sheets, bright)), repeated(sheet(b.r, b.sheets, dull))};
        std::array<InstanceGroup, 2> lids{repeated(gore(b.r, b.sheets * 3, bright)), repeated(gore(b.r, b.sheets * 3, dull))};
        auto skin = group("Bin shell trim", shell, at(b.c));
        float step = kTwoPi / b.sheets;
        for (int j = 0; j < b.rings; j++) {
            float z = plinth + j * course;
            for (int i = 0; i < b.sheets; i++) {
                Rng r(key.child("sheet", j * 32 + i));
                float a = (i + .5f * (j % 2)) * step;
                float tone = r.range(.8f, 1.12f), oxide = wear * r.uniform();
                InstanceState st;
                st.tint_scale = Vec3{tone, tone * (1 - .02f * oxide), tone * (1 - .06f * oxide)} * (1 - .16f * oxide);
                st.nir_scale = tone;
                st.weathering = .25f * oxide + (j == 0 ? .24f * wear : 0);
                st.moisture = j == 0 ? .3f * env.moisture : 0;
                stock[r.chance(.2f + .55f * oxide)].add(at(b.c + Z * z) * Mat4::rotation_z(a), st);
                float seam = a + step * .5f;
                for (int k = 0; k < 11; k++)
                    for (float s : {-.035f, .035f}) {
                        Vec3 d = radial(seam + s / b.r);
                        bolt(at(b.c), d * (b.r + .009f) + Z * (z + (k + .5f) * course / 11), d, r.uniform() * wear);
                    }
            }
            int n = b.sheets * 10;
            for (int i = 0; i < n; i++) {
                Vec3 d = radial(kTwoPi * (i + .5f) / n);
                bolt(at(b.c), d * (b.r + .009f) + Z * (z + .012f), d, hash_float(id * 7919 + j * 97 + i) * wear);
            }
        }
        auto frame = group("Bin stiffeners", posts, at(b.c));
        for (int i = 0; i < b.sheets * 2; i++) {
            auto p = frame.in(onWall((i + .5f) * step * .5f, b.r));
            float mid = (plinth + b.eave()) * .5f, tall = b.eave() - plinth - .05f;
            p.box({0, .042f, mid}, {.062f, .05f, tall}, steel, .006f);
            for (float s : {-1.f, 1.f}) p.box({s * .052f, .012f, mid}, {.045f, .005f, tall}, steel);
            p.box({0, .075f, plinth + .006f}, {.2f, .17f, .014f}, steel);
            for (float s : {-1.f, 1.f}) p.drum({s * .06f, .115f, plinth + .01f}, .012f, .012f, .06f, rust, 6);
            for (int j = 1; j < b.rings; j++) p.box({0, .044f, plinth + j * course}, {.074f, .064f, .16f}, dull, .004f);
        }
        for (float f : {.42f, .8f}) frame.torus(Z * lerpf(plinth, b.eave(), f), b.r + .086f, .021f, steel, 120, 6);
        skin.lathe({{b.r + .012f, b.eave() - .07f}, {b.r + .02f, b.eave() + .01f}, {b.r - .06f, b.eave() + .012f}}, steel, 96);
        auto top = group("Roof fittings", vent, at(b.c));
        for (int i = 0; i < b.sheets * 3; i++) {
            Rng r(key.child("gore", i));
            float tone = r.range(.84f, 1.1f);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.nir_scale = tone;
            st.weathering = .2f * wear * r.uniform();
            lids[r.chance(.25f + .4f * wear)].add(at(b.c + Z * b.eave()) * Mat4::rotation_z(kTwoPi * i / (3 * b.sheets)), st);
        }
        top.lathe({{.53f, b.peak() - .3f}, {.47f, b.peak() - .1f}, {.47f, b.peak() + .1f}, {.55f, b.peak() + .1f},
                   {.55f, b.peak() + .14f}, {.17f, b.peak() + .32f}, {.0f, b.peak() + .33f}}, bright, 40);
        for (auto& g : stock) commit(std::move(g));
        for (auto& g : lids) commit(std::move(g));

        int hoods = b.r > 4 ? 6 : 4;
        for (int i = 0; i < hoods; i++) {
            float a = b.ladder + (i + .5f) * kTwoPi / hoods;
            auto h = top.in(slope(b, a, b.r * .62f));
            // Gooseneck exhaust: flashed curb, throat, rolled hood and a screened mouth facing downhill.
            h.box({0, 0, .012f}, {.62f, .62f, .02f}, dull);
            h.box({0, -.03f, .15f}, {.42f, .4f, .28f}, bright, .01f);
            Mesh hood;
            hood.default_material = dull;
            hood.default_part = vent;
            for (int k = 0; k <= 8; k++) {
                float t = kPi * k / 8;
                for (float s : {-1.f, 1.f}) hood.positions.push_back({s * .235f, .04f - .28f * std::cos(t), .28f + .22f * std::sin(t)});
                if (!k) continue;
                uint32_t v = 2 * k;
                hood.indices.insert(hood.indices.end(), {v - 2, v - 1, v + 1, v - 2, v + 1, v});
            }
            h.add(hood);
            for (float s : {-1.f, 1.f}) {
                Mesh cheek;
                cheek.default_material = dull;
                cheek.default_part = vent;
                cheek.positions.push_back({s * .234f, .04f, .28f});
                for (int k = 0; k <= 8; k++) {
                    float t = kPi * k / 8;
                    cheek.positions.push_back({s * .234f, .04f - .28f * std::cos(t), .28f + .22f * std::sin(t)});
                    if (k && s > 0) cheek.indices.insert(cheek.indices.end(), {0, uint32_t(k + 1), uint32_t(k)});
                    if (k && s < 0) cheek.indices.insert(cheek.indices.end(), {0, uint32_t(k), uint32_t(k + 1)});
                }
                h.add(cheek);
            }
            h.box({0, .24f, .275f}, {.44f, .14f, .012f}, dark);
        }
        // Eave manway beside the ladder, lid tipped on its hinge ears.
        auto hatch = top.in(slope(b, b.ladder + .72f / b.r, b.r - .72f));
        hatch.lathe({{.34f, -.02f}, {.32f, .02f}, {.31f, .2f}, {.36f, .2f}, {.36f, .235f}, {.1f, .29f}, {0, .292f}}, bright, 32);
        hatch.box({0, -.37f, .2f}, {.2f, .08f, .05f}, steel, .008f);
        hatch.rod({-.12f, .3f, .27f}, {.12f, .3f, .27f}, .012f, red, 8);
        for (float s : {-1.f, 1.f}) hatch.rod({s * .12f, .3f, .22f}, {s * .12f, .3f, .27f}, .012f, red, 8);

        auto climb = group("Bin ladders", access, at(b.c));
        ladder(climb.in(onWall(b.ladder, b.r)), .75f, b.eave() + .1f, .27f, steel);
        float run = (b.r - .55f) / std::cos(std::atan(pitch30));
        auto steps = group("Roof stair", access, at(b.c) * slope(b, b.ladder, b.r - .02f));
        for (float s : {-1.f, 1.f}) {
            steps.box({s * .28f, -run * .5f, .085f}, {.04f, run, .055f}, steel);
            steps.rod({s * .28f, 0, .95f}, {s * .28f, -run, .95f}, .017f, steel);
            for (float y = 0; y <= run; y += run / 3) steps.rod({s * .28f, -y, .08f}, {s * .28f, -y, .95f}, .016f, steel);
        }
        for (float y = .16f; y < run; y += .33f)
            steps.in(at({0, -y, .125f}) * Mat4::rotation_x(.52f)).box({}, {.54f, .17f, .02f}, grate);

        auto d = group("Walk-in door", doors, at(b.c) * onWall(b.door, b.r));
        d.box({0, .015f, plinth + 1.12f}, {1.08f, .09f, 2.02f}, steel, .02f);
        d.box({0, .065f, plinth + 1.12f}, {.9f, .035f, 1.84f}, bright, .012f);
        for (int k = 0; k < 6; k++) d.box({0, .087f, plinth + .36f + k * .3f}, {.8f, .018f, .05f}, dull, .006f);
        for (float z : {.45f, 1.12f, 1.8f}) {
            d.box({-.44f, .09f, plinth + z}, {.17f, .03f, .06f}, steel, .006f);
            d.rod({.37f, .1f, plinth + z - .09f}, {.37f, .1f, plinth + z + .09f}, .014f, red);
        }
        d.box({0, .42f, plinth * .5f - .1f}, {1.3f, .86f, plinth + .06f}, concrete, .02f);
        // Capacity decal with a placard border.
        d.box({.98f, .024f, plinth + 1.5f}, {.34f, .012f, .26f}, red);
        d.box({.98f, .031f, plinth + 1.53f}, {.28f, .006f, .11f}, mat_id(B::CastConcrete));
    }

    void fan(int id) {
        const Bin& b = bins[id];
        auto f = group("Aeration fan", fans, at(b.c) * onWall(b.fan, b.r));
        f.as(pads).box({0, 1.42f, .02f}, {1.75f, 2.5f, .3f}, concrete, .025f);
        float z = .74f, y0 = .74f;
        // Sheet metal transition from the round housing to the plenum opening.
        constexpr int n = 32;
        Mesh duct;
        duct.default_material = dull;
        duct.default_part = fans;
        for (int j = 0; j < 2; j++)
            for (int i = 0; i <= n; i++) {
                Vec3 c = radial(kTwoPi * i / n);
                float q = std::max(std::abs(c.x), std::abs(c.y));
                duct.positions.push_back(j ? Vec3{c.x * .43f, y0, z + c.y * .43f}
                                           : Vec3{c.x / q * .62f, -.03f, z - .12f + c.y / q * .24f});
                if (j && i < n) {
                    uint32_t k = i;
                    duct.indices.insert(duct.indices.end(), {k, k + 1, k + n + 2, k, k + n + 2, k + n + 1});
                }
            }
        duct.double_sided = true;
        f.add(duct);
        auto h = f.in(at({0, y0, z}) * Mat4::rotation_x(-kHalfPi));
        // Heater can, then the axial housing with its rolled inlet bell.
        h.lathe({{.45f, 0}, {.45f, .03f}, {.43f, .03f}, {.43f, .52f}, {.46f, .52f}, {.46f, .56f}, {.44f, .56f}, {.44f, 1.06f},
                 {.47f, 1.1f}, {.54f, 1.14f}, {.545f, 1.16f}, {.52f, 1.165f}, {.44f, 1.1f}, {.42f, .75f}}, id == 1 ? red : bright, 48);
        h.drum(Z * .72f, .425f, .425f, .01f, dark, 32);
        h.lathe({{0, .74f}, {.13f, .76f}, {.14f, .8f}, {.14f, 1.04f}, {.1f, 1.08f}, {0, 1.085f}}, motor, 24);
        for (int i = 0; i < 7; i++) {
            auto blade = h.in(Mat4::rotation_z(kTwoPi * i / 7) * at({.27f, 0, .78f}) * Mat4::rotation_x(.62f));
            blade.box({}, {.28f, .15f, .008f}, dull);
        }
        for (int i = 0; i < 6; i++) h.torus(Z * 1.17f, .09f + i * .083f, .0045f, steel, 40, 4);
        for (int i = 0; i < 4; i++) {
            Vec3 e = radial(kPi * (i + .5f) / 4) * .53f;
            h.rod(e * -1.f + Z * 1.175f, e + Z * 1.175f, .006f, steel, 5);
        }
        for (float y : {y0 + .22f, y0 + .92f})
            for (float s : {-1.f, 1.f}) {
                f.bar({s * .3f, y, z - .3f}, {s * .43f, y, .16f}, .05f, .05f, steel);
                f.box({s * .43f, y, .175f}, {.15f, .12f, .012f}, steel);
            }
        f.box({.52f, y0 + .3f, z + .22f}, {.2f, .34f, .42f}, id == 1 ? motor : red, .015f);
        f.pipe({{.52f, y0 + .3f, z}, {.55f, y0 + .32f, .3f}, {.62f, y0 + .1f, .16f}, {.62f, .1f, .16f}, {.62f, .06f, .6f},
                {.62f, .06f, 2.1f}}, .02f, steel, 8, 4);
        f.box({.62f, .1f, 1.7f}, {.34f, .16f, .5f}, motor, .012f);
        f.box({.62f, .19f, 1.76f}, {.09f, .03f, .15f}, red, .006f);
    }

    // Sump tube out of the plenum, gearhead on its own pad, then the inclined truck auger.
    void unload(int id, float azimuth, float heading, float reach) {
        const Bin& b = bins[id];
        auto a = group("Bin unload auger", augers, at(b.c) * onWall(azimuth, b.r));
        constexpr float tube = .127f, y1 = 1.15f, z = .6f;
        a.as(pads).box({0, 1.05f, .0f}, {1.1f, 1.7f, .26f}, concrete, .02f);
        a.rod({0, -.1f, z}, {0, y1, z}, tube, bright, 28);
        a.rod({0, .0f, z}, {0, .03f, z}, tube + .07f, steel, 28);
        for (float y : {.34f, .8f}) a.rod({0, y, z}, {0, y + .04f, z}, tube + .022f, steel, 28);
        a.box({0, y1 + .06f, z + .02f}, {.42f, .4f, .46f}, red, .035f);
        a.box({0, y1 + .06f, .28f}, {.3f, .3f, .34f}, steel, .01f);
        a.box({-.36f, y1 + .05f, z + .1f}, {.16f, .62f, .4f}, red, .04f);
        a.in(at({-.5f, y1 - .2f, z + .1f})).rod({}, {-.34f, 0, 0}, .115f, motor, 24);
        auto t = a.in(at({0, y1 + .1f, z + .1f}) * Mat4::rotation_z(heading));
        float lift = .47f;
        Vec3 u{0, std::cos(lift), std::sin(lift)}, end = u * reach;
        t.rod({}, end, tube, bright, 28);
        for (float s = .5f; s < reach; s += 1.52f) t.rod(u * s, u * (s + .05f), tube + .022f, steel, 28);
        // Under-truss keeps the long flighting straight.
        Vec3 drop = normalize(cross(X, u)) * -1.f;
        for (float s : {-.1f, .1f}) t.rod(u * .5f + X * s, u * (reach * .5f) + drop * .34f + X * s, .012f, steel, 6);
        for (float s : {-.1f, .1f}) t.rod(u * (reach * .5f) + drop * .34f + X * s, u * (reach - .4f) + X * s, .012f, steel, 6);
        t.bar(u * (reach * .5f), u * (reach * .5f) + drop * .34f, .05f, .05f, steel);
        Vec3 hang = u * (reach * .72f);
        float grade = -(z + .1f);
        for (float s : {-1.f, 1.f}) {
            t.bar(hang + X * (s * .1f), Vec3{s * .62f, hang.y + .1f, grade + .02f}, .05f, .05f, red);
            t.box({s * .62f, hang.y + .1f, grade + .02f}, {.24f, .24f, .03f}, steel);
        }
        t.bar({-.44f, hang.y + .06f, grade + .75f}, {.44f, hang.y + .06f, grade + .75f}, .04f, .04f, red);
        t.in(at(end)).box({0, .02f, -.02f}, {.34f, .36f, .36f}, red, .03f);
        t.cone(end + Vec3{0, .06f, -.16f}, end + Vec3{0, .06f, -.62f}, .15f, .115f, rubber, 20);
    }

    void overhead() {
        float x0 = bins[0].c.x - .9f, x1 = bins[2].c.x + .9f, span = x1 - x0;
        auto a = group("Catwalk truss", bridge, at({0, 0, deck}));
        constexpr float half = .47f, rail = 1.07f;
        int n = 2 * int(std::lround(span / 2.1f));
        for (float s : {-1.f, 1.f}) {
            a.box({(x0 + x1) * .5f, s * half, 0}, {span, .06f, .12f}, steel, .004f);
            a.box({(x0 + x1) * .5f, s * half, rail}, {span, .055f, .055f}, steel, .004f);
            a.rod({x0, s * (half - .02f), .55f}, {x1, s * (half - .02f), .55f}, .016f, steel);
            a.box({(x0 + x1) * .5f, s * (half - .025f), .1f}, {span, .005f, .1f}, dull);
            for (int i = 0; i <= n; i++) {
                float x = x0 + span * i / n, z = i % 2 ? rail : 0;
                a.box({x, s * half, rail * .5f}, {.045f, .045f, rail}, steel);
                if (i < n) a.bar({x, s * half, z}, {x0 + span * (i + 1) / n, s * half, rail - z}, .04f, .04f, steel);
                a.box({x, s * (half + .025f), z}, {.17f, .008f, .15f}, dull);
            }
        }
        Prototype slat;
        slat.name = "Grating plank";
        Pen g{slat.meshes.emplace_back(), bridge};
        for (int i = -7; i <= 7; i++) g.box({0, i * .0625f, 0}, {.92f, .006f, .03f}, grate);
        for (int i = -3; i <= 3; i++) g.box({i * .143f, 0, .008f}, {.008f, .89f, .01f}, grate);
        auto planks = repeated(std::move(slat));
        int m = int(std::lround(span / .93f));
        for (int i = 0; i < m; i++) planks.add(at({x0 + span * (i + .5f) / m, 0, deck + .07f}));
        commit(std::move(planks));

        // Enclosed drag conveyor carried on the far truss, with a slide gate and spout over each peak.
        auto drag = a.in(at({0, -half - .3f, .42f}));
        drag.box({(x0 + x1) * .5f, 0, 0}, {span - .3f, .36f, .46f}, dull, .012f);
        for (float x = x0 + .7f; x < x1; x += 2.44f) {
            drag.box({x, 0, 0}, {.05f, .42f, .52f}, steel);
            a.bar({x, -half, -.02f}, {x, -half - .5f, .16f}, .06f, .06f, steel);
        }
        drag.box({x1 - .1f, 0, .02f}, {.46f, .44f, .56f}, red, .03f);
        drag.in(at({x1 + .16f, 0, .2f})).rod({}, X * .46f, .14f, motor, 24);
        for (auto& b : bins) {
            float gap = deck - b.peak() - .3f;
            a.in(at({b.c.x, -.35f, 0})).box({0, -.36f, .1f}, {.4f, .34f, .2f}, red, .015f);
            a.cone({b.c.x, -half - .22f, .02f}, {b.c.x, -.04f, -gap}, .13f, .13f, bright, 24);
            for (float s : {-1.f, 1.f})
                for (float k : {-1.f, 1.f}) {
                    float foot = .95f, drop = deck - b.peak() + foot * pitch30 * 1.35f;
                    a.bar({b.c.x + k * .5f, s * half, -.04f}, {b.c.x + k * foot, s * foot, -drop}, .07f, .07f, steel);
                    a.box({b.c.x + k * foot, s * foot, -drop + .03f}, {.24f, .24f, .03f}, steel);
                }
        }
        for (float x : {x0, x1}) a.box({x, 0, rail}, {.055f, 2 * half, .055f}, steel);
    }

    void elevator() {
        auto a = group("Elevator tower", leg, at({legX, 0, 0}));
        a.as(pads).box({0, 0, -.12f}, {2, 2.1f, .7f}, concrete, .03f);
        constexpr float w = .58f;
        float top = head - 1.1f;
        for (float s : {-1.f, 1.f})
            for (float k : {-1.f, 1.f}) {
                a.box({s * w, k * w, (top + .2f) * .5f}, {.085f, .085f, top - .2f}, steel, .004f);
                a.box({s * w, k * w, .24f}, {.24f, .24f, .025f}, steel);
            }
        int n = int(std::lround(top / 1.3f));
        for (int i = 0; i < n; i++) {
            float z0 = .3f + (top - .3f) * i / n, z1 = .3f + (top - .3f) * (i + 1) / n;
            for (float s : {-1.f, 1.f}) {
                a.bar({-w, s * w, z1}, {w, s * w, z1}, .05f, .05f, steel);
                a.bar({s * w, -w, z1}, {s * w, w, z1}, .05f, .05f, steel);
                a.bar({-w, s * w, i % 2 ? z0 : z1}, {w, s * w, i % 2 ? z1 : z0}, .038f, .038f, steel);
                a.bar({s * w, -w, i % 2 ? z1 : z0}, {s * w, w, i % 2 ? z0 : z1}, .038f, .038f, steel);
            }
        }
        // Up and down trunking, boot with cleanout doors, hooded head and drive platform.
        for (float s : {-1.f, 1.f}) {
            a.box({s * .27f, 0, (head + .6f) * .5f}, {.25f, .33f, head - .6f}, dull, .008f);
            for (float z = 1.5f; z < head - .5f; z += 2.44f) a.box({s * .27f, 0, z}, {.32f, .4f, .05f}, steel);
        }
        a.box({0, 0, .68f}, {.98f, .44f, .86f}, red, .03f);
        a.box({.72f, 0, .82f}, {.5f, .36f, .5f}, red, .06f);
        a.box({0, 0, head}, {.98f, .48f, .46f}, dull, .02f);
        a.in(at({0, 0, head + .22f}) * Mat4::rotation_x(kHalfPi)).drum(-Z * .24f, .49f, .49f, .48f, bright, 36);
        a.box({0, .54f, head + .1f}, {.62f, .3f, .3f}, red, .03f);
        a.in(at({.06f, .72f, head + .1f})).rod({}, Y * .42f, .15f, motor, 24);
        a.box({0, .62f, top + .06f}, {1.7f, 1.5f, .06f}, grate);
        for (float z : {.55f, 1.08f}) {
            a.rod({-.85f, 1.36f, top + z}, {.85f, 1.36f, top + z}, .02f, steel);
            for (float s : {-1.f, 1.f}) a.rod({s * .85f, -.1f, top + z}, {s * .85f, 1.36f, top + z}, .02f, steel);
        }
        for (float s : {-.85f, 0.f, .85f}) a.rod({s, 1.36f, top}, {s, 1.36f, top + 1.08f}, .02f, steel);
        // Two-way spouting: over the big bins through the drag, and direct to the small one.
        a.pipe({{-.4f, -.05f, head - .1f}, {-.75f, -.3f, head - .5f}, {-1.1f, -.72f, deck + .9f}}, .13f, bright, 20);
        a.pipe({{.4f, -.05f, head - .1f}, {.9f, 0, head - .5f}, {bins[2].c.x - legX - .3f, .25f, bins[2].peak() + .5f}}, .13f, bright, 20);
        ladder(a.as(access).in(at(Y * w)), .5f, top - .1f, .22f, steel);
    }

    void grounds() {
        Surface s;
        float x0 = bins[0].c.x - bins[0].r, x1 = bins[2].c.x + bins[2].r;
        s.lo = {x0 - 3.4f, -R - 3.4f};
        s.hi = {x1 + 3.4f, R + 8.f};
        auto rings = [this](float x, float y) {
            float d = 1e9f;
            for (auto& b : bins) d = std::min(d, std::hypot(x - b.c.x, y - b.c.y) - b.r);
            return d;
        };
        s.depth = [=, this](float x, float y) {
            float lane = std::min(y + 1, R + 6.6f - y), ends = std::min(x - x0 + 1.6f, x1 + 1.6f - x);
            return std::max(1.25f - rings(x, y), std::min({lane, ends, 6.f}));
        };
        s.bare = [=](float x, float y) { return .46f - rings(x, y); };
        s.rut = [=, this](float x, float y) {
            float wander = .22f * std::sin(x * .31f);
            float t = std::abs(std::abs(y - R - 3.8f - wander) - .92f);
            return smoothstep(.34f, .08f, t);
        };
        s.weeds = [=](float x, float y) { return .5f * smoothstep(.75f, .47f, rings(x, y)); };
        s.pebbles = 14000;
        s.tufts = 5200;
        surface(s, gravel, grass);
        // Spilled corn below each auger discharge and at the boot pit.
        MaterialId corn = finish("spilled_shell_corn", B::GravelRoad, {.46f, .245f, .052f}, .52f, .62f, 0,
                                 D::SoilGravel, .3f, 90);
        Prototype kernel;
        kernel.name = "Corn kernel";
        Pen k{kernel.meshes.emplace_back(), gravel};
        k.box({}, {.009f, .0075f, .0045f}, corn, .0017f);
        auto spill = repeated(std::move(kernel));
        std::array<Vec3, 3> at0{{{legX + .9f, .5f, 0}, bins[0].c + Vec3{-.6f, R + 5.6f, 0}, bins[2].c + Vec3{.8f, r3 + 4.7f, 0}}};
        for (int i = 0; i < 5200; i++) {
            Rng r(seed.child("corn", i));
            Vec3 c = at0[i % 3];
            float d = std::abs(r.normal(0, .36f)), t = r.range(0, kTwoPi), tilt = r.range(-.5f, .5f), yaw = r.range(0, kTwoPi);
            Vec3 p = c + radial(t) * d;
            p.z = .03f + .05f * std::exp(-d * d * 9) * r.uniform();
            spill.add(at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt));
        }
        commit(std::move(spill));
        out.terrain_hint.preferred_target_z = deck * .5f;
        out.terrain_hint.preferred_camera_dist = 44;
    }

    void build() {
        for (int i = 0; i < 3; i++) {
            envelope(i);
            fan(i);
        }
        unload(0, .54f * kPi, -.18f, 5.f);
        unload(2, .42f * kPi, .45f, 3.9f);
        if (walkway) {
            overhead();
            elevator();
        }
        grounds();
        commit(std::move(bolts));
        seal();
        out.estimated_mass_kg = 64000 * scale * scale;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "corrugated_grain_bin_cluster";
    out.category = "structure.agricultural";
    Bins{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("corrugated_grain_bin_cluster", "structure.agricultural",
                    "Three corrugated galvanized grain bins with catwalk, bucket leg, aeration fans and unload augers",
                    generate)
