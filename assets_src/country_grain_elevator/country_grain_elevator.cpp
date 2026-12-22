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

struct Elevator : Yard {
    float R = 3.f, H = clampf(params.get_float("silo_height", 20), 14, 32);
    float r2 = 2.6f, h2 = H * .8f, annexX = 11.3f, legX = 7.42f;
    float slab = H + .26f, attic = slab + 5.85f, head = attic + 1.3f;
    float shedX = -9.55f, shedHalf = 2.55f, eave = 4.9f, ridge = 6.05f, shedY = 6.6f;
    std::array<Vec3, 4> quad{{{-R, -R, 0}, {R, -R, 0}, {-R, R, 0}, {R, R, 0}}};

    PartId footing = out.register_part("Mat foundation and driveway slab", "building.foundation");
    PartId silo = out.register_part("Slip-formed silo walls", "silo.wall");
    PartId deckP = out.register_part("Silo roof deck", "silo.roof");
    PartId house = out.register_part("Concrete headhouse", "building.wall");
    PartId sash = out.register_part("Steel sash windows", "building.window");
    PartId pane = out.register_part("Window glazing", "building.glass");
    PartId leg = out.register_part("Bucket elevator leg tower", "silo.elevator");
    PartId spouts = out.register_part("Load-out and distribution spouts", "silo.conveyor");
    PartId access = out.register_part("Caged ladders and guardrail", "building.ladder");
    PartId shed = out.register_part("Drive-through scale shed", "building.wall");
    PartId shedRoof = out.register_part("Shed and gallery roofing", "building.roof");
    PartId frame = out.register_part("Shed framing", "building.framing");
    PartId scales = out.register_part("Truck scale deck", "ground.pavement");
    PartId sign = out.register_part("Painted lettering", "building.signage");
    PartId doors = out.register_part("Service doors", "building.door");
    PartId gravel = out.register_part("Truck court aggregate", "ground.gravel");
    PartId grass = out.register_part("Fence-row grasses", "vegetation.grass");

    using D = MicroDetailType;
    MaterialId pour = finish("slipformed_concrete", B::WeatheredConcrete, {.26f, .243f, .208f}, .28f, .87f, 0, D::LimeMortar,
                             .12f, 34);
    MaterialId deckMat = finish("roof_deck_mastic", B::WeatheredConcrete, {.15f, .143f, .127f}, .17f, .9f, 0, D::MembraneRoof, .1f, 14);
    MaterialId steel = finish("weathered_galvanizing", B::GalvanizedSteel, {.27f, .285f, .29f}, .225f, .52f, .7f, D::CorrugatedMetal,
                              .05f, 60);
    MaterialId tin = finish("corrugated_shed_tin", B::GalvanizedSteel, {.33f, .343f, .342f}, .25f, .5f, .66f, D::CorrugatedMetal, .06f, 30);
    MaterialId spoutTin = finish("spout_tube", B::GalvanizedSteel, {.39f, .405f, .41f}, .28f, .43f, .8f, D::CorrugatedMetal, .05f, 50);
    MaterialId white = paint("chalked_white_enamel", {.5f, .49f, .44f}, .5f, .62f);
    MaterialId green = paint("faded_coop_green", {.055f, .118f, .082f}, .2f, .58f);
    MaterialId letter = paint("sign_black", lerp(Vec3{.036f, .042f, .04f}, {.085f, .088f, .078f}, wear), .09f, .8f);
    MaterialId yellow = paint("safety_yellow", {.55f, .32f, .022f}, .48f, .55f);
    MaterialId rubber = paint("spout_sock", {.026f, .025f, .024f}, .036f, .85f);
    MaterialId rust = finish("scale_oxide", B::RustedSteel, {.088f, .05f, .033f}, .135f, .86f, 0, D::LimeMortar, .16f, 70), dark = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);

    // Slip-forming leaves daily lifts and vertical drag marks. Water leaving the
    // roof carries dust down in fingers, and patched honeycomb stays pale.
    Vec4 cement(Vec3 p, float run, float top, float base, SurfaceAttrs& t) {
        float lift = std::floor((p.z + .21f * gradient_noise({run * .3f, 3, 1})) / 1.22f);
        float tone = 1 + .13f * (value_noise({lift, base, 7}) - .5f) + .15f * fbm(p * .24f, 3);
        float joint = std::abs(p.z / 1.22f - std::round(p.z / 1.22f)) * 1.22f;
        tone *= 1 - .2f * smoothstep(.1f, 0, joint) * (.55f + 1.2f * value_noise({run * .7f, lift, 4}));
        tone *= 1 + .3f * gradient_noise({run * 4.3f, p.z * .11f, base}) + .2f * fbm({run * .8f, p.z * .5f, base + 6}, 3);
        float finger = fbm(Vec3{run * 1.9f, p.z * .055f, base * 3}, 3);
        float reach = std::exp(-(top - p.z) / (2.4f + 5 * saturate(finger + .2f)));
        float soot = saturate(wear * (reach * (1.5f + 4.2f * finger) + 1.5f * smoothstep(0, .3f, finger)));
        float lime = saturate(wear * 1.1f * smoothstep(.14f, .3f, fbm(Vec3{run * 3.1f, p.z * .1f, base + 9}, 3)));
        float splash = smoothstep(1.5f, 0, p.z + .55f * gradient_noise({run * 1.6f, 0, base}));
        Vec3 c = Vec3{.285f, .264f, .22f} * tone;
        c = lerp(c, {.088f, .082f, .071f}, .74f * soot);
        c = lerp(c, {.45f, .437f, .395f}, .6f * lime);
        Vec2 cell{std::floor(run / 1.7f), std::floor(p.z / 1.1f)};
        float pick = value_noise({cell.x * 3.1f, cell.y * 5.7f, base + 2.5f});
        float in = std::min({run / 1.7f - cell.x, cell.x + 1 - run / 1.7f, p.z / 1.1f - cell.y, cell.y + 1 - p.z / 1.1f});
        if (pick > .78f) c = lerp(c, {.355f, .336f, .29f}, .5f * smoothstep(.14f, .22f, in + .09f * gradient_noise(p * 2)));
        c = lerp(c, {.118f, .098f, .067f}, .55f * splash);
        t.drip_factor = .5f * soot;
        t.moisture = env.moisture * (.12f + .5f * splash);
        return {c, luminance(c) * 1.12f + .012f};
    }

    void tower(Vec3 c, float r, float h, int id) {
        skin("Slip-formed cylinder", silo, pour, r > 2.8f ? 132 : 112, int(h / .16f),
             [=](float u, float v) {
                 // Jacks drift slightly, so walls are never a perfect extrusion.
                 float a = kTwoPi * u, z = -.8f + v * (h + .8f);
                 float out = .012f * gradient_noise({std::cos(a) * 2, std::sin(a) * 2, z * .8f + id * 11});
                 return c + radial(a) * (r + out) + Z * z;
             },
             [&, id, r, h](Vec3 p, float u, float, SurfaceAttrs& t) { return cement(p, u * kTwoPi * r, h, float(id), t); }, true);
        auto a = group("Silo collar", deckP, at(c));
        a.lathe({{r - .1f, h - .06f}, {r + .14f, h - .02f}, {r + .16f, h + .02f}, {r + .16f, h + .24f}, {r + .12f, h + .26f}, {0, h + .262f}},
                pour, 84);
    }

    // Painted concrete elevation with true window reveals cut on the 15 cm paint grid.
    struct Opening {
        float x, z, w, h;
    };
    void facade(const Mat4& xf, float w, float lo, float hi, const std::vector<Opening>& holes, int id) {
        constexpr float cell = .15f;
        int nx = int(std::lround(w / cell)), ny = int(std::lround((hi - lo) / cell));
        auto& m = skin("Headhouse elevation", house, pour, nx, ny,
             [&](float u, float v) { return xf.transform_point({(.5f - u) * w, 0, lo + v * (hi - lo)}); },
             [&](Vec3 p, float u, float, SurfaceAttrs& t) {
                 auto c = cement(p, u * w + id * 13, hi, 20.f + id, t);
                 for (auto& o : holes) {
                     float dx = std::abs((.5f - u) * w - o.x) - o.w * .5f, below = o.z - p.z;
                     float s = wear * .5f * smoothstep(.1f, -.1f, dx) * smoothstep(-.1f, .1f, below) * std::exp(-below * .9f);
                     c = c * (1 - s * (.8f + .6f * gradient_noise(p * Vec3{6, 6, .5f})));
                 }
                 return c;
             });
        std::vector<uint32_t> kept;
        for (size_t f = 0; f < m.indices.size(); f += 3) {
            uint32_t q = uint32_t(f / 6);
            float x = (.5f - (q % nx + .5f) / nx) * w, z = lo + (q / nx + .5f) * (hi - lo) / ny;
            bool open = std::any_of(holes.begin(), holes.end(), [&](const Opening& o) {
                return std::abs(x - o.x) < o.w * .5f && z > o.z && z < o.z + o.h;
            });
            if (!open) kept.insert(kept.end(), {m.indices[f], m.indices[f + 1], m.indices[f + 2]});
        }
        m.indices = std::move(kept);
        auto a = group("Window bays", sash, xf);
        for (size_t i = 0; i < holes.size(); i++) {
            auto [x, z, ww, hh] = holes[i];
            auto b = a.in(at({x, 0, z + hh * .5f}));
            for (float s : {-1.f, 1.f}) b.as(house).box({s * (ww * .5f + .05f), -.15f, 0}, {.1f, .3f, hh + .2f}, pour);
            b.as(house).box({0, -.15f, hh * .5f + .05f}, {ww + .2f, .3f, .1f}, pour);
            b.as(house).box({0, -.1f, -hh * .5f - .03f}, {ww + .3f, .36f, .11f}, pour, .015f);
            b.box({0, -.62f, 0}, {ww + .1f, .02f, hh + .1f}, dark);
            for (float s : {-1.f, 1.f}) {
                b.box({s * (ww * .5f - .025f), -.17f, 0}, {.05f, .06f, hh}, green);
                b.box({0, -.17f, s * (hh * .5f - .025f)}, {ww, .06f, .05f}, green);
            }
            int cols = 3, rows = 4;
            for (int k = 1; k < cols; k++) b.box({ww * (float(k) / cols - .5f), -.17f, 0}, {.026f, .05f, hh}, green);
            for (int k = 1; k < rows; k++) b.box({0, -.17f, hh * (float(k) / rows - .5f)}, {ww, .05f, .026f}, green);
            for (int j = 0; j < rows; j++)
                for (int k = 0; k < cols; k++) {
                    Rng r(seed.child("pane", id * 1000 + int(i) * 20 + j * 4 + k));
                    if (r.chance(.07f * wear + .6f * env.wind_damage)) continue;
                    float tilt = r.range(-.012f, .012f);
                    b.as(pane).in(at({ww * ((k + .5f) / cols - .5f), -.172f, hh * ((j + .5f) / rows - .5f)}) * Mat4::rotation_z(tilt))
                        .box({}, {ww / cols - .024f, .004f, hh / rows - .024f}, r.chance(.04f) ? white : glass);
                }
        }
    }

    void headhouse() {
        float w = 7.2f, d = 6.f;
        std::vector<Opening> front, side;
        for (float z : {slab + .9f, slab + 3.3f}) {
            for (float x : {-2.25f, 0.f, 2.25f}) front.push_back({x, z, 1.2f, 1.5f});
            for (float x : {-1.5f, 1.5f}) side.push_back({x, z, 1.2f, 1.5f});
        }
        facade(at(Y * (d * .5f)), w, slab, attic, front, 0);
        facade(at(Y * (-d * .5f)) * Mat4::rotation_z(kPi), w, slab, attic, front, 1);
        facade(at(X * (-w * .5f)) * Mat4::rotation_z(kHalfPi), d, slab, attic, side, 2);
        facade(at(X * (w * .5f)) * Mat4::rotation_z(-kHalfPi), d, slab, attic, side, 3);
        auto a = group("Headhouse parapet and roof", deckP, at(Z * attic));
        a.box({0, 0, -.12f}, {w - .1f, d - .1f, .2f}, deckMat);
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * d * .5f, .2f}, {w + .34f, .34f, .46f}, pour, .03f);
            a.box({s * w * .5f, 0, .2f}, {.34f, d + .34f, .46f}, pour, .03f);
            a.box({0, s * d * .5f, .45f}, {w + .42f, .42f, .035f}, steel, .006f);
            a.box({s * w * .5f, 0, .45f}, {.42f, d + .42f, .035f}, steel, .006f);
        }
        a.lathe({{.34f, -.02f}, {.34f, .5f}, {.52f, .52f}, {.5f, .66f}, {.2f, .84f}, {0, .86f}}, spoutTin, 28);
        a.in(at({-2.3f, 1.4f, 0})).lathe({{.3f, -.02f}, {.3f, .62f}, {.46f, .64f}, {.44f, .76f}, {.16f, .92f}, {0, .93f}}, spoutTin, 28);
        a.box({-2.2f, -1.5f, .16f}, {.95f, .95f, .32f}, steel, .03f);
        a.box({-2.2f, -1.5f, .34f}, {1.03f, 1.03f, .05f}, white, .02f);
        a.rod({2.9f, 2.4f, 0}, {2.9f, 2.4f, 2.1f}, .024f, steel);
        a.rod({2.9f, 2.4f, 1.9f}, {2.9f, 2.4f, 2.14f}, .07f, yellow, 12);
        a.rod({-3.2f, -2.6f, 0}, {-3.2f, -2.6f, 1.5f}, .012f, steel);

        auto top = group("Main silo deck", deckP);
        top.box({0, 0, H + .13f}, {4 * R + .32f, 2 * R, .262f}, pour);
        top.box({0, 0, H + .13f}, {2 * R, 4 * R + .32f, .262f}, pour);
        top.box({0, 0, H + .268f}, {4 * R - .9f, 2 * R + 2.6f, .012f}, deckMat);
        top.box({0, 0, H + .27f}, {2 * R + 2.6f, 4 * R - .9f, .012f}, deckMat);
        for (auto c : quad) {
            Vec3 p = c * 1.42f;
            top.in(at({p.x, p.y, slab})).lathe({{.32f, 0}, {.32f, .16f}, {.36f, .17f}, {.36f, .21f}, {0, .23f}}, steel, 24);
        }
        // Two-rail guard follows the scalloped deck edge.
        auto g = group("Deck guardrail", access, at(Z * slab));
        std::vector<Vec3> walk;
        for (int q = 0; q < 4; q++) {
            static constexpr std::array<Vec2, 4> order{{{1, 1}, {-1, 1}, {-1, -1}, {1, -1}}};
            Vec3 c{order[q].x * R, order[q].y * R, 0};
            for (int i = 0; i <= 8; i++) walk.push_back(c + radial(q * kHalfPi + kHalfPi * i / 8) * (R + .02f));
        }
        for (size_t i = 0; i < walk.size(); i++) {
            Vec3 p = walk[i], q = walk[(i + 1) % walk.size()];
            for (float z : {.55f, 1.07f}) g.rod(p + Z * z, q + Z * z, .02f, steel, 6);
            g.bar(p + Z * .06f, q + Z * .06f, .006f, .1f, steel);
            int n = length(q - p) > 2 ? 4 : 1;
            for (int k = 0; k < n; k++) {
                Vec3 s = lerp(p, q, float(k) / n);
                g.rod(s, s + Z * 1.07f, .02f, steel, 6);
            }
        }
    }

    // Brush lettering on the shell, laid down as short strokes that follow the curve.
    void lettering(Vec3 c, const char* text, float z, float tall) {
        auto a = group("Shell lettering", sign, at(c));
        using Stroke = std::vector<Vec2>;
        auto glyph = [](char k) -> std::vector<Stroke> {
            switch (k) {
            case 'C': return {{{1, .82f}, {.75f, 1}, {.25f, 1}, {0, .8f}, {0, .2f}, {.25f, 0}, {.75f, 0}, {1, .18f}}};
            case 'O': return {{{.25f, 0}, {0, .2f}, {0, .8f}, {.25f, 1}, {.75f, 1}, {1, .8f}, {1, .2f}, {.75f, 0}, {.25f, 0}}};
            case 'P': return {{{0, 0}, {0, 1}, {.75f, 1}, {1, .86f}, {1, .6f}, {.75f, .46f}, {0, .46f}}};
            case 'G': return {{{1, .82f}, {.75f, 1}, {.25f, 1}, {0, .8f}, {0, .2f}, {.25f, 0}, {.75f, 0}, {1, .18f}, {1, .46f}, {.6f, .46f}}};
            case 'R': return {{{0, 0}, {0, 1}, {.75f, 1}, {1, .86f}, {1, .62f}, {.75f, .48f}, {0, .48f}}, {{.5f, .48f}, {1, 0}}};
            case 'A': return {{{0, 0}, {.5f, 1}, {1, 0}}, {{.2f, .34f}, {.8f, .34f}}};
            case 'I': return {{{.5f, 0}, {.5f, 1}}};
            case 'N': return {{{0, 0}, {0, 1}, {1, 0}, {1, 1}}};
            default: return {{{.15f, .5f}, {.85f, .5f}}};
            }
        };
        int n = int(std::char_traits<char>::length(text));
        float w = tall * .56f, pitch = tall * .82f, r = R + .014f, bold = tall * .15f;
        for (int i = 0; i < n; i++)
            for (auto& s : glyph(text[i]))
                for (size_t k = 0; k + 1 < s.size(); k++) {
                    Vec2 p{(i - (n - 1) * .5f) * pitch + (s[k].x - .5f) * w, z + s[k].y * tall};
                    Vec2 q{(i - (n - 1) * .5f) * pitch + (s[k + 1].x - .5f) * w, z + s[k + 1].y * tall};
                    float run = length(q - p);
                    int cuts = std::max(1, int(std::ceil(std::abs(q.x - p.x) / .16f)));
                    for (int j = 0; j < cuts; j++) {
                        Vec2 m = p + (q - p) * ((j + .5f) / cuts);
                        // Local X runs right to left when seen from outside.
                        a.in(onWall(kHalfPi + m.x / r, r) * at(Z * m.y) * Mat4::rotation_y(std::atan2(q.y - p.y, q.x - p.x)))
                            .box({}, {run / cuts + (cuts == 1 ? bold : bold * .45f), .012f, bold}, letter);
                    }
                }
    }

    // Lapped corrugated stock in a frame with X along the wall and Z up the sheet.
    void cladding(Pen a, Seed key, float span, float lo, float hi, MaterialId mat, bool pitched = false) {
        int n = std::max(1, int(std::lround(span / .9f)));
        float w = span / n;
        for (int i = 0; i < n; i++) {
            Rng r(key.child("sheet", i));
            float tone = r.range(-.7f, .5f);
            bool bad = r.chance(.16f * wear);
            float phase = r.range(0, 40);
            Mesh m = geom_ops::make_corrugated_sheet(w + .03f, hi - lo, .0095f, w / 9, 0, 54, 9, mat, a.part);
            m.double_sided = true;
            for (size_t k = 0; k < m.positions.size(); k++) {
                Vec3 p = m.positions[k];
                float up = p.y + (hi - lo) * .5f, wash = fbm({p.x * 7 + phase, up * .35f, phase}, 3);
                float foot = pitched ? 0 : smoothstep(.95f, .1f, up + .7f * wash);
                m.attrs[k].wear = saturate(wear * (.22f + (bad ? .7f : .28f) * saturate(.3f + 2 * wash) + .75f * foot));
                m.attrs[k].drip_factor = saturate(wear * (.3f + wash + foot));
                m.attrs[k].color_jitter = .4f * wash;
            }
            a.add(m, at({(i + .5f) * w - span * .5f, 0, (lo + hi) * .5f}) * Mat4::rotation_x(kHalfPi), tone);
        }
    }

    void scaleShed() {
        auto a = group("Drive-through shed", shed, at(X * shedX));
        float span = 2 * shedY, w = shedHalf;
        for (float s : {-1.f, 1.f}) {
            cladding(a.in(at(X * (s * w)) * Mat4::rotation_z(s > 0 ? kHalfPi : -kHalfPi)), seed.child("side", s > 0), span, .32f, eave, tin);
            a.as(footing).box({s * w, 0, -.14f}, {.3f, span + .1f, .95f}, pour, .015f);
            for (int i = 0; i <= 5; i++) {
                float y = -shedY + .1f + i * (span - .2f) / 5;
                a.as(frame).box({s * (w - .11f), y, eave * .5f + .1f}, {.16f, .15f, eave - .2f}, steel, .004f);
                a.as(frame).bar({s * (w - .1f), y, eave}, {0, y, ridge - .08f}, .1f, .18f, steel);
                a.as(frame).bar({s * (w - .15f), y, eave - .75f}, {s * (w - .95f), y, eave + .28f}, .07f, .07f, steel);
            }
            // Gable over the portal, hemmed with a faded trim board.
            float run = std::hypot(w + .3f, (ridge - eave) * (w + .3f) / w), tilt = std::atan2(ridge - eave, w);
            auto pane2 = a.as(shedRoof).in(at(Z * (ridge + .05f)) * Mat4::rotation_z(s > 0 ? -kHalfPi : kHalfPi) *
                                           Mat4::rotation_x(kHalfPi - tilt));
            cladding(pane2, seed.child("roof", s > 0), span + .7f, -run, 0, tin, true);
            a.as(shedRoof).bar({s * (w + .3f), -shedY - .35f, eave - .1f}, {s * (w + .3f), shedY + .35f, eave - .1f}, .03f, .16f, green);
        }
        a.as(shedRoof).in(at(Z * (ridge + .075f))).box({}, {.36f, span + .74f, .03f}, green, .01f);
        for (float s : {-1.f, 1.f}) {
            float y = s * (shedY + .02f);
            Mesh tri;
            tri.default_material = tin;
            tri.default_part = shed;
            constexpr int n = 180;
            for (int i = 0; i <= n; i++) {
                float x = -w + 2 * w * i / n, ripple = .009f * std::sin(kTwoPi * x / .1f);
                float top = lerpf(ridge, eave, std::abs(x) / w);
                tri.positions.push_back({x, ripple, 4.35f});
                tri.positions.push_back({x, ripple, top});
                if (!i) continue;
                uint32_t k = 2 * i;
                tri.indices.insert(tri.indices.end(), {k - 2, k - 1, k, k, k - 1, k + 1});
            }
            tri.double_sided = true;
            a.add(tri, at(Y * y));
            for (float t : {-1.f, 1.f}) {
                a.as(frame).bar({t * (w + .3f), y + s * .33f, eave - .1f}, {0, y + s * .33f, ridge + .04f}, .035f, .19f, green);
                a.as(frame).box({t * (w - .06f), y, 2.3f}, {.2f, .1f, 4.2f}, green, .01f);
                auto post = a.in(at({t * (w + .28f), y + s * .55f, 0}));
                post.as(footing).lathe({{.11f, -.6f}, {.11f, 1.05f}, {.075f, 1.12f}, {0, 1.14f}}, yellow, 20);
            }
            a.as(frame).box({0, y, 4.33f}, {2 * w, .13f, .2f}, green, .01f);
        }
        // Dump pit grating inside, then the scale platform out in the court.
        a.as(footing).box({0, 0, -.16f}, {2 * w + .1f, span + 1.2f, .42f}, pour, .02f);
        for (int i = 0; i < 26; i++) a.as(scales).box({0, -1.6f + i * .13f, .062f}, {2.7f, .035f, .05f}, rust);
        a.as(scales).box({0, 0, .054f}, {2.9f, 3.5f, .012f}, dark);
        float y0 = shedY + .75f, deckLen = 9.f;
        auto sc = a.as(scales).in(at({0, y0 + deckLen * .5f, 0}));
        sc.box({0, 0, -.18f}, {3.7f, deckLen + .5f, .4f}, pour, .02f);
        for (int i = 0; i < 4; i++) sc.box({0, (i - 1.5f) * deckLen / 4, .13f}, {3.1f, deckLen / 4 - .02f, .24f}, pour, .012f, .3f * (i % 2) - .2f);
        for (float s : {-1.f, 1.f}) {
            sc.box({s * 1.58f, 0, .14f}, {.07f, deckLen, .3f}, rust, .006f);
            sc.rod({s * 1.72f, -deckLen * .5f, .42f}, {s * 1.72f, deckLen * .5f, .42f}, .05f, yellow, 14);
            for (int i = 0; i <= 5; i++) sc.rod({s * 1.72f, (i / 5.f - .5f) * deckLen * .98f, -.3f}, {s * 1.72f, (i / 5.f - .5f) * deckLen * .98f, .42f}, .045f, yellow, 12);
        }
        sc.in(at({0, deckLen * .5f + .9f, .0f}) * Mat4::rotation_x(-.13f)).box({}, {3.2f, 1.9f, .22f}, pour, .02f);

        // Weigher's booth: painted block, one wide window toward the platform.
        auto b = group("Scale house", shed, at({shedX + 3.75f, y0 + 4.2f, 0}));
        b.as(footing).box({0, 0, -.12f}, {2.7f, 3.5f, .5f}, pour, .02f);
        b.box({0, 0, 1.4f}, {2.4f, 3.2f, 2.4f}, white, .012f);
        for (int i = 1; i < 12; i++) b.box({0, 0, .2f + i * .2f}, {2.404f, 3.204f, .008f}, pour);
        for (float s : {-1.f, 1.f}) {
            b.box({s * 1.2f, .1f, 1.65f}, {.03f, 1.7f, .98f}, green, .006f);
            b.as(pane).box({s * 1.216f, .1f, 1.65f}, {.008f, 1.56f, .84f}, glass);
            b.box({s * 1.212f, .1f, 1.65f}, {.006f, 1.56f, .84f}, dark);
            b.box({s * 1.224f, .1f, 1.65f}, {.02f, .04f, .9f}, green);
        }
        b.as(doors).box({-.45f, 1.61f, 1.24f}, {.92f, .05f, 2.06f}, green, .01f);
        b.as(doors).box({-.45f, 1.64f, 1.72f}, {.5f, .02f, .6f}, dark);
        b.as(pane).box({-.45f, 1.652f, 1.72f}, {.5f, .006f, .6f}, glass);
        b.rod({-.12f, 1.68f, 1.2f}, {-.12f, 1.68f, 1.3f}, .02f, steel);
        b.box({-.45f, 2.05f, .1f}, {1.3f, .9f, .16f}, pour, .015f);
        cladding(b.as(shedRoof).in(at({0, 1.95f, 2.97f}) * Mat4::rotation_x(kHalfPi + .032f)), seed.child("booth"), 2.9f, 0, 3.9f, tin, true);
        b.as(shedRoof).box({0, 0, 2.73f}, {2.55f, 3.4f, .3f}, green, .01f);
        b.box({.72f, -1.75f, 1.9f}, {.7f, .4f, .5f}, steel, .02f);
    }

    void annex() {
        for (float s : {-1.f, 1.f}) tower({annexX, s * r2, 0}, r2, h2, s > 0 ? 5 : 6);
        auto a = group("Annex gallery", shedRoof, at({annexX, 0, h2 + .26f}));
        a.as(deckP).box({0, 0, -.13f}, {2 * r2 + .3f, 2 * r2, .26f}, pour);
        float w = 1.15f, l = 4.1f, h = 2.2f;
        for (float s : {-1.f, 1.f}) {
            cladding(a.in(at(X * (s * w)) * Mat4::rotation_z(s > 0 ? kHalfPi : -kHalfPi)), seed.child("gallery", s > 0), 2 * l, .05f, h, tin);
            cladding(a.in(at(Y * (s * l)) * Mat4::rotation_z(s > 0 ? kPi : 0)), seed.child("gable", s > 0), 2 * w, .05f, h, tin);
            for (float y : {-2.4f, 0.f, 2.4f}) {
                a.as(sash).box({s * (w + .02f), y, 1.35f}, {.05f, .86f, .7f}, green, .006f);
                a.as(pane).box({s * (w + .042f), y, 1.35f}, {.012f, .74f, .58f}, dark);
                a.as(pane).box({s * (w + .05f), y, 1.35f}, {.004f, .74f, .58f}, glass);
            }
            cladding(a.in(at(Z * (h + .42f)) * Mat4::rotation_z(s > 0 ? -kHalfPi : kHalfPi) * Mat4::rotation_x(kHalfPi - .33f)),
                     seed.child("galleryRoof", s > 0), 2 * l + .4f, -1.4f, 0, tin, true);
        }
        a.box({0, 0, h + .44f}, {.3f, 2 * l + .44f, .03f}, steel, .008f);
        for (float s : {-1.f, 1.f}) {
            Mesh gable;
            gable.default_material = tin;
            gable.default_part = shed;
            gable.double_sided = true;
            gable.positions = {{-w, s * l, h - .02f}, {w, s * l, h - .02f}, {0, s * l, h + .38f}};
            gable.indices = {0, 1, 2};
            a.add(gable);
        }
        for (float s : {-1.f, 1.f}) a.in(at({-1.75f, s * 2.6f, 0})).lathe({{.3f, 0}, {.3f, .3f}, {.42f, .32f}, {.4f, .42f}, {0, .56f}}, spoutTin, 24);
        // Enclosed belt bridge back to the main house.
        a.bar({-w, 0, 1.3f}, {R + .5f - annexX, 0, 1.3f}, 1.3f, 1.7f, tin);
        a.bar({-w, 0, 2.2f}, {R + .5f - annexX, 0, 2.2f}, 1.5f, .07f, steel);
    }

    void legTower() {
        auto a = group("Steel leg tower", leg, at({legX - .1f, -2.6f, 0}));
        // Stand the lattice in the gap behind the belt bridge.
        a.as(footing).box({0, 0, -.2f}, {2, 2, .8f}, pour, .03f);
        constexpr float w = .6f;
        float top = head - 1;
        for (float s : {-1.f, 1.f})
            for (float k : {-1.f, 1.f}) a.box({s * w, k * w, top * .5f}, {.1f, .1f, top}, steel, .005f);
        int n = int(std::lround(top / 1.4f));
        for (int i = 0; i < n; i++) {
            float z0 = .3f + (top - .3f) * i / n, z1 = .3f + (top - .3f) * (i + 1) / n;
            for (float s : {-1.f, 1.f}) {
                a.bar({-w, s * w, z1}, {w, s * w, z1}, .06f, .06f, steel);
                a.bar({s * w, -w, z1}, {s * w, w, z1}, .06f, .06f, steel);
                a.bar({-w, s * w, i % 2 ? z0 : z1}, {w, s * w, i % 2 ? z1 : z0}, .045f, .045f, steel);
                a.bar({s * w, -w, i % 2 ? z1 : z0}, {s * w, w, i % 2 ? z0 : z1}, .045f, .045f, steel);
            }
        }
        for (float s : {-1.f, 1.f}) {
            a.box({s * .28f, 0, head * .5f}, {.27f, .36f, head - 1}, spoutTin, .008f);
            for (float z = 1.6f; z < head - .5f; z += 2.44f) a.box({s * .28f, 0, z}, {.34f, .43f, .05f}, steel);
        }
        a.box({0, 0, .75f}, {1.05f, .5f, .95f}, green, .03f);
        a.box({0, 0, head}, {1.04f, .54f, .5f}, spoutTin, .02f);
        a.in(at(Z * (head + .24f)) * Mat4::rotation_x(kHalfPi)).drum(-Z * .27f, .52f, .52f, .54f, spoutTin, 36);
        a.box({0, .6f, head + .1f}, {.62f, .34f, .32f}, green, .03f);
        a.in(at({0, .8f, head + .1f})).rod({}, Y * .42f, .16f, green, 24);
        a.box({0, .55f, top + .04f}, {1.9f, 1.9f, .06f}, steel);
        for (float z : {.55f, 1.08f}) {
            a.rod({-.95f, 1.5f, top + z}, {.95f, 1.5f, top + z}, .02f, steel);
            for (float s : {-1.f, 1.f}) a.rod({s * .95f, -.4f, top + z}, {s * .95f, 1.5f, top + z}, .02f, steel);
        }
        for (float s : {-.95f, .95f})
            for (float y : {-.4f, .55f, 1.5f}) a.rod({s, y, top}, {s, y, top + 1.08f}, .02f, steel);
        for (float z : {H * .5f, H - .6f}) a.bar({-w, 0, z}, {-2.1f, .1f, z}, .1f, .1f, steel);
        ladder(a.as(access).in(Mat4::rotation_z(-kHalfPi) * at(Y * w)), .5f, top - .1f, .24f, steel);
        auto s = group("Distribution spouts", spouts);
        Vec3 h{legX - .1f, -2.6f, head - .15f};
        s.pipe({h + Vec3{-.4f, 0, 0}, h + Vec3{-1.3f, .2f, -.55f}, {R + .4f, -.2f, attic - 1.5f}}, .15f, spoutTin, 20);
        s.pipe({h + Vec3{.4f, 0, 0}, h + Vec3{1.4f, .15f, -1}, {annexX - .7f, -1.7f, h2 + 3.6f}, {annexX, -1.5f, h2 + 2.7f}}, .15f, spoutTin, 20);
    }

    void loadout() {
        auto a = group("Load-out spouts", spouts);
        auto chute = [&](Vec3 from, Vec3 to) {
            Vec3 u = normalize(to - from);
            a.box(from - Vec3{0, .12f, -.05f}, {.7f, .5f, .8f}, green, .03f);
            a.rod(from, to, .16f, spoutTin, 28);
            float len = length(to - from);
            for (float s = .8f; s < len; s += 1.5f) a.rod(from + u * s, from + u * (s + .06f), .185f, steel, 28);
            a.cone(from + u * (len * .72f), to + u * .2f, .205f, .205f, tin, 28);
            a.cone(to + u * .1f, to + Vec3{0, .1f, -1.15f}, .2f, .15f, rubber, 20);
            // Tie rods up to the wall and a hoist cable for the telescoping end.
            Vec3 wall{from.x, from.y - .05f, from.z + 2.9f}, mid = from + u * (len * .62f);
            for (float s : {-1.f, 1.f}) a.rod(wall + X * (s * .5f), mid + X * (s * .17f), .013f, steel, 6);
            a.box(wall, {1.3f, .1f, .12f}, steel, .006f);
            a.rod(wall + Vec3{0, .1f, -.1f}, to + Z * .15f, .007f, steel, 5);
        };
        chute({R, 2 * R + .12f, 9.6f}, {R + .2f, 2 * R + 3.4f, 5.3f});
        chute({-R + .6f, 2 * R + .08f, 8.4f}, {-R + .7f, 2 * R + 2.5f, 5.4f});
        chute({annexX, 2 * r2 + .12f, 8.f}, {annexX, 2 * r2 + 3.2f, 4.9f});
        a.pipe({{-3.4f, 0, slab + 2.2f}, {-5.2f, 0, slab + 1.35f}, {-6.75f, 0, H - .7f}, {-8.f, 0, H * .55f}, {shedX + .1f, 0, ridge + .1f}},
               .17f, spoutTin, 22, 8);
        a.in(at({shedX, 0, ridge + .15f})).box({}, {.8f, .8f, .5f}, green, .03f);
        for (int i = 0; i < 2; i++) {
            auto d = group("Silo service door", doors, at(quad[2 + i]) * onWall(i ? 1.25f : 1.95f, R));
            d.box({0, 0, 1.1f}, {1.15f, .16f, 2.2f}, steel, .02f);
            d.box({0, .075f, 1.06f}, {.92f, .05f, 1.98f}, i ? green : white, .012f);
            d.rod({.34f, .12f, 1}, {.34f, .12f, 1.16f}, .016f, steel);
            d.as(footing).box({0, .55f, -.05f}, {1.5f, 1.1f, .26f}, pour, .02f);
        }
        auto c = group("Main ladder", access, at(quad[2]) * onWall(2.62f, R));
        ladder(c, .8f, H + .3f, .25f, steel);
        c.box({.8f, .55f, H * .5f}, {1.1f, 1.f, .05f}, steel);
        for (float z : {.55f, 1.07f}) c.rod({.28f, 1.03f, H * .5f + z}, {1.34f, 1.03f, H * .5f + z}, .02f, steel);
        // Conduit and a switch cabinet by the spout controls.
        auto e = group("Electrical service", leg, at(quad[3]) * onWall(.62f, R));
        e.rod({0, .05f, .2f}, {0, .05f, H}, .035f, steel);
        e.box({0, .16f, 1.55f}, {.7f, .26f, 1.1f}, steel, .02f);
        e.box({.62f, .1f, 1.7f}, {.36f, .16f, .5f}, green, .012f);
    }

    void grounds() {
        auto base = group("Mat slab", footing);
        base.box({0, 0, -.35f}, {4 * R + 1.1f, 4 * R + 1.1f, .9f}, pour, .03f);
        base.box({annexX, 0, -.35f}, {2 * r2 + .9f, 4 * r2 + .9f, .84f}, pour, .03f);
        Surface s;
        s.lo = {shedX - 6.2f, -4 * R + 2.2f};
        s.hi = {annexX + r2 + 3.6f, 19.f};
        s.depth = [=, this](float x, float y) {
            float court = std::min({x - shedX + 4.2f, annexX + r2 + 1.8f - x, y + 8.f, 13.6f - y});
            float drive = std::min(3.1f - std::abs(x - shedX), 18.2f - y);
            return std::min(5.f, std::max(court, drive));
        };
        auto over = [](float x, float y, float cx, float cy, float hx, float hy) {
            return std::min(hx - std::abs(x - cx), hy - std::abs(y - cy));
        };
        s.bare = [=, this](float x, float y) {
            return std::max({over(x, y, 0, 0, 2 * R + .56f, 2 * R + .56f), over(x, y, annexX, 0, r2 + .46f, 2 * r2 + .46f),
                             over(x, y, shedX, 0, shedHalf + .16f, shedY + .6f), over(x, y, shedX, shedY + 5.4f, 1.86f, 5.7f),
                             over(x, y, shedX + 3.75f, shedY + 4.95f, 1.36f, 1.76f)});
        };
        s.rut = [=, this](float x, float y) {
            float a = std::abs(std::abs(y - 2 * R - 3.f - .25f * std::sin(x * .4f)) - .95f);
            float b = std::abs(std::abs(x - shedX) - .95f);
            float r = x > shedX + 5.6f ? smoothstep(.36f, .08f, a) : 0;
            return std::max(r, y > 17 || y < -shedY ? smoothstep(.36f, .08f, b) : 0.f);
        };
        s.weeds = [bare = s.bare](float x, float y) { return .55f * smoothstep(-.32f, -.04f, bare(x, y)); };
        s.cell = .16f;
        s.pebbles = 17000;
        s.tufts = 6200;
        surface(s, gravel, grass);
        out.terrain_hint.preferred_target_z = head * .46f;
        out.terrain_hint.preferred_camera_dist = 62;
    }

    void build() {
        for (int i = 0; i < 4; i++) tower(quad[i], R, H, i);
        auto infill = group("Interstice wall", silo);
        infill.box({0, 0, H * .5f}, {2 * R, 2 * R, H - .1f}, pour);
        for (float s : {-1.f, 1.f}) {
            infill.box({0, s * R, H * .5f}, {.5f, 1.4f, H - .05f}, pour);
            infill.box({s * R, 0, H * .5f}, {1.4f, .5f, H - .05f}, pour);
        }
        headhouse();
        lettering(quad[2], "GRAIN", H - 3.1f, 1.15f);
        lettering(quad[3], "CO-OP", H - 3.1f, 1.15f);
        annex();
        legTower();
        scaleShed();
        loadout();
        grounds();
        seal();
        out.estimated_mass_kg = 1.95e6 * H / 20;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "country_grain_elevator";
    out.category = "structure.agricultural";
    Elevator{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("country_grain_elevator", "structure.agricultural",
                    "Slip-formed concrete country elevator with headhouse, annex silos, steel leg, spouts and scale shed",
                    generate)
