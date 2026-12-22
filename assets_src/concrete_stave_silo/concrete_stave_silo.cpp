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

struct Stave : Yard {
    float R = clampf(params.get_float("diameter", 5.5f) * .5f, 1.8f, 4.5f);
    float total = clampf(params.get_float("height", 18), 9, 30);
    float sill = .36f, rim = total - R * .98f;
    static constexpr float tall = .762f, wide = .254f;
    int around = 2 * int(std::lround(kTwoPi * R / wide / 2));
    float chute = kHalfPi + .16f, blower = kPi * .87f;

    PartId base = out.register_part("Ring footing and apron", "building.foundation");
    PartId shell = out.register_part("Interlocking concrete staves", "silo.wall");
    PartId hoops = out.register_part("Tension hoops and lugs", "silo.hoop");
    PartId dome = out.register_part("Ribbed galvanized dome", "silo.roof");
    PartId shaft = out.register_part("Unloading chute", "silo.chute");
    PartId access = out.register_part("Chute ladder and platform", "building.ladder");
    PartId fill = out.register_part("Fill pipe and forage blower", "silo.conveyor");
    PartId gravel = out.register_part("Barnyard gravel", "ground.gravel");
    PartId grass = out.register_part("Barnyard weeds", "vegetation.grass");

    using D = MicroDetailType;
    MaterialId stave = finish("precast_stave", B::WeatheredConcrete, {.27f, .255f, .22f}, .29f, .88f, 0, D::LimeMortar, .15f, 44);
    MaterialId joint = finish("stave_joint", B::WeatheredConcrete, {.085f, .078f, .064f}, .11f, .95f, 0, D::LimeMortar, .1f, 60);
    MaterialId pour = finish("apron_concrete", B::WeatheredConcrete, {.21f, .196f, .166f}, .24f, .88f, 0, D::LimeMortar, .13f, 50);
    MaterialId zinc = finish("dome_zinc", B::GalvanizedSteel, {.42f, .438f, .447f}, .3f, .39f + .1f * wear, .84f, D::CorrugatedMetal, .05f, 44);
    MaterialId dull = finish("chute_zinc", B::GalvanizedSteel, {.3f, .312f, .312f}, .24f, .52f, .7f, D::CorrugatedMetal, .07f, 36);
    MaterialId steel = finish("hoop_steel", B::GalvanizedSteel, {.2f, .2f, .195f}, .18f, .58f, .6f, D::CorrugatedMetal, .06f, 70);
    MaterialId oxide = finish("hoop_oxide", B::RustedSteel, {.092f, .05f, .032f}, .135f, .86f, 0, D::LimeMortar, .16f, 70);
    MaterialId red = paint("blower_red", lerp(Vec3{.31f, .03f, .02f}, {.25f, .072f, .05f}, wear), .3f, .52f);
    MaterialId rubber = paint("tire_rubber", {.026f, .025f, .023f}, .036f, .88f);
    MaterialId dark = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);

    // Hoops crowd together toward the base, where silage pressure peaks.
    std::vector<float> levels = [this] {
        std::vector<float> z;
        for (float p = sill + .16f; p < rim - .12f;) {
            z.push_back(p);
            p += lerpf(.254f, .56f, saturate((p - sill) / (rim - sill) * 1.15f));
        }
        return z;
    }();

    Vec4 weather(Vec3 p, float a, float tone, SurfaceAttrs& t) {
        float run = a * R;
        // Rust sheets down from each hoop; acid leachate bleeds beside the chute.
        float above = 9;
        for (float z : levels)
            if (z >= p.z - .02f) {
                above = z - p.z;
                break;
            }
        float finger = fbm({run * 2.6f, p.z * .07f, 4}, 3), fine = gradient_noise({run * 11, p.z * .35f, 9});
        float rusting = wear * std::exp(-std::max(0.f, above) * 6.5f) * saturate(.55f + 2.4f * finger + .9f * fine);
        float side = std::abs(a - chute);
        side = std::min(side, kTwoPi - side) * R;
        float acid = wear * smoothstep(1.55f, .45f, side + .5f * finger) * (.5f + .5f * smoothstep(rim, sill, p.z));
        float north = .5f - .5f * std::sin(a + .5f);
        float algae = saturate((.3f + env.moisture) * north * smoothstep(-.12f, .24f, finger) * 1.7f);
        float eaves = saturate(wear * std::exp(-(rim - p.z) * .55f) * (.8f + 3.2f * finger));
        float splash = smoothstep(1.3f, 0, p.z + .5f * gradient_noise({run * 1.4f, 0, 2}));
        Vec3 c = Vec3{.318f, .299f, .256f} * tone * (1 + .1f * fine + .16f * fbm(p * .5f, 3));
        c = lerp(c, {.165f, .078f, .036f}, .58f * rusting);
        c = lerp(c, {.105f, .083f, .054f}, .62f * saturate(acid));
        c = lerp(c, {.087f, .096f, .056f}, .56f * algae);
        c = lerp(c, {.075f, .07f, .06f}, .72f * eaves);
        // Long drip tracks: soot where water lingers, lime bloom where it dries.
        float track = fbm({run * 3.4f, p.z * .045f, 21}, 3);
        c = lerp(c, {.082f, .077f, .062f}, .6f * wear * smoothstep(.06f, .3f, track));
        c = lerp(c, {.44f, .428f, .39f}, .5f * wear * smoothstep(-.1f, -.32f, track));
        c = lerp(c, {.108f, .088f, .058f}, .6f * splash);
        t.drip_factor = .4f * std::max(eaves, rusting);
        t.moisture = env.moisture * (.1f + .5f * splash + .25f * algae);
        return {c, lerpf(luminance(c) * 1.13f + .01f, .27f, .5f * algae)};
    }

    void walls() {
        auto core = group("Joint shadow and lining", shell);
        core.lathe({{R - .03f, -.4f}, {R - .03f, rim}}, joint, 96);
        core.as(base).lathe({{R + .34f, -.85f}, {R + .34f, sill - .1f}, {R + .27f, sill - .03f}, {R - .1f, sill}}, pour, 96);
        auto& m = out.meshes.emplace_back();
        m.name = "Interlocking staves";
        m.default_part = shell;
        m.default_material = stave;
        float step = kTwoPi / around, gap = .0035f / R;
        constexpr int nx = 3, ny = 6;
        for (int i = 0; i < around; i++) {
            float shift = i % 2 ? tall * .5f : 0;
            for (int j = -1; sill + shift + j * tall < rim; j++) {
                float z0 = std::max(sill, sill + shift + j * tall), z1 = std::min(rim, sill + shift + (j + 1) * tall);
                if (z1 - z0 < .03f) continue;
                Rng r(seed.child("stave", i * 64 + j + 1));
                float tone = r.range(.8f, 1.13f), proud = r.range(-.0035f, .0035f), roll = r.range(-.004f, .004f);
                if (r.chance(.05f)) tone *= r.chance(.5f) ? 1.22f : .74f;
                uint32_t b = m.positions.size();
                // Outer skirt sinks into the joint to give every block a crisp arris.
                for (int y = -1; y <= ny + 1; y++)
                    for (int x = -1; x <= nx + 1; x++) {
                        bool lip = x < 0 || x > nx || y < 0 || y > ny;
                        float u = saturate(float(x) / nx), v = saturate(float(y) / ny);
                        float a = (i + u) * step + (u < .01f ? gap : u > .99f ? -gap : 0) - (lip && x < 0 ? gap : 0) + (lip && x > nx ? gap : 0);
                        float z = lerpf(z0 + .0035f, z1 - .0035f, v) + (y < 0 ? -.003f : y > ny ? .003f : 0);
                        float d = R + proud + roll * (2 * u - 1) + (lip ? -.026f : 0) + .0016f * gradient_noise({a * R * 15, z * 15, 3});
                        Vec3 p = radial(a) * d + Z * z;
                        SurfaceAttrs t;
                        auto c = weather(p, a, tone * (lip ? .62f : 1), t);
                        t.curvature = lip ? -.3f : (x == 0 || x == nx || y == 0 || y == ny) ? .12f : 0;
                        m.positions.push_back(p);
                        m.normals.push_back(radial(a));
                        m.uvs.push_back({a * R, z});
                        m.vertex_albedo.push_back(c);
                        m.attrs.push_back(t);
                        if (x > nx || y > ny) continue;
                        uint32_t k = b + (y + 1) * (nx + 3) + x + 1, q = k + nx + 3;
                        m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
                    }
            }
        }
        geom_ops::compute_tangents(m);

        std::array<InstanceGroup, 2> rings;
        for (int i = 0; i < 2; i++) {
            Prototype p;
            p.name = i ? "Oxidised hoop" : "Galvanized hoop";
            Pen a{p.meshes.emplace_back(), hoops};
            a.torus({}, R + .0095f, .0085f, i ? oxide : steel, 144, 5);
            for (int k = 0; k < 3; k++) {
                // Cast lug: two threaded rod ends pass each other and are drawn up with hex nuts.
                auto l = a.in(onWall(k * kTwoPi / 3, R));
                l.box({0, .028f, 0}, {.15f, .046f, .058f}, i ? oxide : steel, .009f);
                for (float s : {-1.f, 1.f}) {
                    l.rod({s * .06f, .034f, s * .014f}, {s * .16f, .03f, s * .014f}, .0085f, steel, 6);
                    l.rod({s * .076f, .034f, s * .014f}, {s * .098f, .034f, s * .014f}, .0165f, i ? oxide : steel, 6);
                }
            }
            rings[i] = repeated(std::move(p));
        }
        for (size_t i = 0; i < levels.size(); i++) {
            Rng r(seed.child("hoop", i));
            float sag = r.range(-.006f, .006f), tone = r.range(.7f, 1.15f);
            float a = blower + .75f + (i % 2 ? .13f : 0);
            InstanceState st;
            st.tint_scale = Vec3(tone);
            st.weathering = .4f * wear * r.uniform();
            rings[r.chance(.2f + .6f * wear)].add(at(Z * (levels[i] + sag)) * Mat4::rotation_z(a), st);
        }
        for (auto& g : rings) commit(std::move(g));
    }

    void cap() {
        // Pressed gores: each meridian joint stands proud and each gore has cross-breaks.
        constexpr int gores = 20, across = 8, rows = 26;
        float rd = R + .07f, rise = R * .98f;
        auto profile = [&](float t) { return Vec2{rd * std::cos(t), rise * std::sin(t)}; };
        auto& m = out.meshes.emplace_back();
        m.name = "Hemispherical dome gores";
        m.default_part = dome;
        m.default_material = zinc;
        float top = 1.4f;
        for (int g = 0; g < gores; g++) {
            Rng r(seed.child("gore", g));
            float tone = r.range(-.5f, .5f), grime = r.range(.4f, 1.f);
            uint32_t b = m.positions.size();
            for (int j = 0; j <= rows; j++)
                for (int i = 0; i <= across; i++) {
                    float t = top * j / rows, u = float(i) / across, a = (g + u) * kTwoPi / gores;
                    auto [cr, cz] = profile(t);
                    float swell = .012f * std::sin(kPi * u) * std::cos(t) + .0045f * std::cos(t * R / .115f * kTwoPi) * smoothstep(0, .16f, std::min(u, 1 - u));
                    Vec3 n = normalize(radial(a) * (cr / (rd * rd)) + Z * (cz / (rise * rise)));
                    m.positions.push_back(radial(a) * cr + Z * (rim + cz) + n * swell);
                    m.uvs.push_back({u, t * R});
                    SurfaceAttrs s;
                    float wash = fbm({a * 9, t * 1.3f, 6}, 3);
                    s.color_jitter = clampf(tone + .4f * wash, -1, 1);
                    s.wear = saturate(wear * (.22f + .5f * grime * smoothstep(.5f, 0, t) + .5f * wash));
                    s.drip_factor = saturate(wear * grime * (.25f + wash));
                    m.attrs.push_back(s);
                    if (i == across || j == rows) continue;
                    uint32_t k = b + j * (across + 1) + i, q = k + across + 1;
                    m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
                }
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        auto a = group("Dome ribs and fittings", dome, at(Z * rim));
        for (int g = 0; g < gores; g++) {
            auto rib = a.in(Mat4::rotation_z(kTwoPi * g / gores));
            constexpr int n = 14;
            for (int j = 0; j < n; j++) {
                Vec2 p = profile(top * j / n), q = profile(top * (j + 1) / n);
                Vec3 u{p.x, 0, p.y}, v{q.x, 0, q.y}, o = normalize(u) * .012f;
                rib.bar(u + o, v + o, .03f, .05f, dull);
                if (j % 2) rib.in(at(u + normalize(u) * .04f)).drum({}, .012f, .01f, .012f, steel, 6);
            }
        }
        a.lathe({{R - .02f, -.09f}, {R + .05f, -.1f}, {R + .085f, -.08f}, {R + .085f, .03f}, {R + .05f, .06f}}, dull, 120);
        float crown = rise * std::sin(top);
        a.lathe({{.52f, crown - .05f}, {.5f, crown + .03f}, {.3f, crown + .09f}, {.3f, crown + .3f}, {.44f, crown + .31f},
                 {.42f, crown + .37f}, {.14f, crown + .53f}, {0, crown + .54f}}, zinc, 36);
        for (int i = 0; i < 6; i++) a.in(Mat4::rotation_z(kTwoPi * i / 6)).box({.303f, 0, crown + .2f}, {.012f, .2f, .14f}, dark);
        a.rod({0, 0, crown + .5f}, {0, 0, crown + 1.25f}, .011f, steel, 6);
        // Filler dormer over the chute, lid ajar for the distributor.
        auto d = a.in(Mat4::rotation_z(chute - kHalfPi) * at({0, R * .71f, rise * .62f}));
        d.box({0, .18f, .1f}, {.92f, .9f, .95f}, dull, .012f);
        d.box({0, .64f, .12f}, {.72f, .02f, .68f}, dark);
        d.in(at({0, .2f, .61f}) * Mat4::rotation_x(-.16f)).box({}, {1.1f, 1.16f, .035f}, zinc, .008f);
        for (float s : {-1.f, 1.f}) d.box({s * .41f, .65f, .1f}, {.05f, .035f, .78f}, steel);
    }

    void climb() {
        // Half-round galvanized shaft bolted over the door column.
        float lo = 2.35f, hi = rim + .35f, w = .52f, deep = .82f;
        auto a = group("Unloading chute", shaft, onWall(chute, R));
        int sections = int(std::ceil((hi - lo) / 1.52f));
        float len = (hi - lo) / sections;
        for (int s = 0; s < sections; s++) {
            Rng r(seed.child("chute", s));
            float tone = r.range(-.6f, .45f), z0 = lo + s * len, lap = s % 2 ? .006f : 0;
            Mesh m;
            m.default_part = shaft;
            m.default_material = dull;
            m.double_sided = true;
            constexpr int n = 26, ny = 40;
            for (int j = 0; j <= ny; j++)
                for (int i = 0; i <= n; i++) {
                    // Straight cheeks, then the round nose.
                    float t = kPi * i / n, v = float(j) / ny;
                    float ripple = .0055f * std::cos(kTwoPi * v * len / .127f) + lap;
                    Vec3 d{std::cos(t), std::sin(t), 0};
                    m.positions.push_back({d.x * (w + ripple), -.05f + (deep - w) + d.y * (w + ripple), z0 + v * (len + .02f)});
                    if (i == 0 || i == n) m.positions.back().y = -.05f;
                    m.uvs.push_back({t, v});
                    SurfaceAttrs q;
                    float wash = fbm({t * 3, (z0 + v * len) * .5f, 2}, 3);
                    q.wear = saturate(wear * (.3f + .8f * wash + .4f * smoothstep(.14f, 0, v)));
                    q.drip_factor = saturate(wear * (.3f + wash));
                    q.color_jitter = .5f * wash;
                    m.attrs.push_back(q);
                    if (i == n || j == ny) continue;
                    uint32_t k = j * (n + 1) + i, b = k + n + 1;
                    m.indices.insert(m.indices.end(), {k, b + 1, k + 1, k, b, b + 1});
                }
            a.add(m, {}, tone);
            for (int i = 0; i <= n - 1; i++) {
                float t0 = kPi * i / n, t1 = kPi * (i + 1) / n;
                Vec3 p{std::cos(t0) * (w + .016f), deep - w - .05f + std::sin(t0) * (w + .016f), z0};
                Vec3 q{std::cos(t1) * (w + .016f), deep - w - .05f + std::sin(t1) * (w + .016f), z0};
                a.bar(p, q, .008f, .045f, steel);
            }
            for (float k : {-1.f, 1.f}) a.box({k * (w + .05f), .02f, z0 + len * .5f}, {.11f, .012f, .06f}, steel);
        }
        a.box({0, .26f, hi + .1f}, {2 * w + .14f, 2 * .5f, .04f}, dull, .008f);
        for (int i = 1; i < 4; i++) {
            auto win = a.in(at({0, deep - .035f, lerpf(lo, hi, i * .25f)}));
            win.box({}, {.34f, .07f, .44f}, steel, .008f);
            win.box({0, .034f, 0}, {.26f, .012f, .36f}, dark);
            win.box({0, .042f, 0}, {.26f, .004f, .36f}, glass);
        }
        // Rust-stained lowest doors and the ladder show where the shaft stops short of grade.
        auto l = a.as(access);
        for (float z = sill + .32f; z < lo + .8f; z += .62f) {
            l.box({0, .012f, z}, {.62f, .05f, .55f}, oxide, .012f);
            l.box({0, .05f, z}, {.5f, .03f, .07f}, steel, .006f);
        }
        ladder(l, .35f, hi - 1.2f, .19f, steel, false);
        for (float s : {-1.f, 1.f}) l.bar({s * .47f, .02f, lo - .75f}, {s * .47f, .55f, lo + .02f}, .05f, .05f, steel);
        l.box({0, .28f, lo + .01f}, {2 * w + .06f, .62f, .025f}, steel);
    }

    void filling() {
        auto a = group("Fill pipe", fill, onWall(blower, R));
        constexpr float r = .118f;
        float top = total - .1f;
        a.pipe({{0, .93f, 1.5f}, {0, .56f, 2.8f}, {0, .24f, 4.6f}, {0, .23f, 9.f}, {0, .23f, rim - .4f}, {0, .23f, rim + 1.2f},
                {0, -.15f, top - .12f}, {0, -1.05f, top + .12f}, {0, -1.75f, top - .42f}}, r, zinc, 24, 10);
        for (float z = 4.7f; z < rim; z += 2.95f) {
            a.rod({0, .23f, z}, {0, .23f, z + .07f}, r + .022f, steel, 24);
            for (float s : {-1.f, 1.f}) a.bar({s * .1f, .22f, z + .03f}, {s * .3f, .0f, z + .03f}, .05f, .008f, steel);
        }
        a.bar({0, .23f, rim + .7f}, {0, -.35f, rim + .9f}, .04f, .04f, steel);
        // Tractor-driven forage blower: spiral fan case, feed table and wheels.
        auto b = a.in(at({0, .95f, 0}));
        b.as(base).box({0, .35f, -.07f}, {2.5f, 2.3f, .2f}, pour, .02f);
        auto c = b.in(at({-.05f, 0, .86f}) * Mat4::rotation_y(-kHalfPi));
        c.lathe({{0, -.15f}, {.6f, -.15f}, {.64f, -.13f}, {.64f, .13f}, {.6f, .15f}, {0, .15f}}, red, 44);
        c.lathe({{.65f, -.012f}, {.67f, 0}, {.65f, .012f}}, steel, 44);
        c.lathe({{.22f, .15f}, {.22f, .19f}, {.09f, .2f}, {.08f, .34f}, {0, .35f}}, steel, 24);
        b.cone({0, .0f, 1.3f}, {0, -.03f, 1.62f}, .2f, r + .015f, red, 24);
        b.box({.02f, .92f, .74f}, {.72f, 1.1f, .06f}, red, .012f);
        for (float s : {-1.f, 1.f}) b.in(at({.02f + s * .42f, .92f, .92f}) * Mat4::rotation_y(s * .5f)).box({}, {.035f, 1.1f, .4f}, red, .01f);
        for (int i = 0; i < 9; i++) b.box({.02f, .46f + i * .11f, .78f}, {.62f, .025f, .02f}, steel);
        b.bar({-.42f, -.05f, .26f}, {-.42f, 1.42f, .26f}, .07f, .07f, red);
        b.bar({.42f, -.05f, .26f}, {.42f, 1.42f, .26f}, .07f, .07f, red);
        for (float s : {-1.f, 1.f})
            for (float y : {.0f, 1.35f}) b.bar({s * .42f, y, .26f}, {s * .34f, y, .74f}, .05f, .05f, red);
        for (float s : {-1.f, 1.f}) {
            auto w = b.in(at({s * .6f, .62f, .27f}) * Mat4::rotation_y(kHalfPi));
            w.lathe({{.15f, -.08f}, {.25f, -.085f}, {.285f, -.05f}, {.29f, 0}, {.285f, .05f}, {.25f, .085f}, {.15f, .08f}}, rubber, 30);
            w.lathe({{0, -.03f}, {.15f, -.06f}, {.155f, 0}, {.15f, .06f}, {0, .03f}}, dull, 24);
        }
        b.rod({-.38f, 0, .86f}, {-1.35f, .02f, .72f}, .045f, steel, 14);
        b.box({-1.38f, .02f, .36f}, {.06f, .06f, .72f}, steel);
    }

    void grounds() {
        auto a = group("Feed apron", base, onWall(chute, R));
        for (int i = 0; i < 2; i++) a.box({(i - .5f) * 1.96f, 1.5f, -.03f}, {1.94f, 2.7f, .2f}, pour, .016f, i ? -.25f : .1f);
        // Forked-down silage left on the apron under the chute.
        auto& m = skin("Spilled silage", gravel, mat_id(B::PineDuffLitter), 40, 40,
             [&](float u, float v) {
                 float ang = kTwoPi * u, r = v * 1.05f * (1 + .3f * gradient_noise({std::cos(ang) * 1.5f, std::sin(ang) * 1.5f, 3}));
                 Vec3 q = onWall(chute, R).transform_point({r * std::cos(ang), .95f + r * std::sin(ang) * .82f, 0});
                 float h = .24f * std::pow(1 - v, 1.5f) + .05f * (1 - v) * (1 + fbm(q * 7, 3));
                 return q + Z * (.055f + h);
             },
             [](Vec3 p, float, float, SurfaceAttrs& t) {
                 float n = fbm(p * 13, 3);
                 t.moisture = .2f;
                 Vec3 c = Vec3{.098f, .072f, .033f} * (1 + .8f * n);
                 return Vec4(c, .22f + .1f * n);
             }, true);
        for (size_t i = 0; i + 2 < m.indices.size(); i += 3)
            if (cross(m.positions[m.indices[i + 1]] - m.positions[m.indices[i]], m.positions[m.indices[i + 2]] - m.positions[m.indices[i]]).z < 0)
                std::swap(m.indices[i + 1], m.indices[i + 2]);
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        CurveSet chaff;
        chaff.name = "Loose chop";
        chaff.material = [&] {
            auto m = out.custom_materials.get(mat_id(B::DryGrass));
            m.name = "fermented_chop";
            m.reflectance = Spectrum12::from_rgb_and_nir({.152f, .104f, .04f}, .34f);
            m.transmittance = Spectrum12::from_rgb_and_nir({.05f, .034f, .014f}, .14f);
            return out.custom_materials.register_material(m);
        }();
        chaff.part = gravel;
        Mat4 face = onWall(chute, R);
        for (int i = 0; i < 5200; i++) {
            Rng r(seed.child("chop", i));
            float x = r.normal(0, .62f), y = .95f + r.normal(0, .55f), yaw = r.range(0, kTwoPi), len = r.range(.012f, .045f);
            float lift = r.range(.0f, .012f), tone = r.range(-1.f, .4f);
            if (y < .05f || y > 2.8f) continue;
            float q = saturate(1 - std::hypot(x, (y - .95f) / .82f) / 1.05f);
            Vec3 p = face.transform_point({x, y, .074f + .26f * std::pow(q, 1.5f) + .05f * q + lift});
            Vec3 d = radial(yaw) * len + Z * (lift * .6f);
            chaff.add_strand({p, p + d}, {.0022f, .0014f}, tone);
        }
        out.curves.push_back(std::move(chaff));

        Surface s;
        s.lo = Vec2(-R - 4.2f);
        s.hi = {R + 4.2f, R + 6.f};
        Mat4 inv = onWall(chute, R).inverse_affine(), side = onWall(blower, R).inverse_affine();
        s.depth = [this](float x, float y) {
            float r = std::hypot(x, y), front = std::min({R + 5.f - y, y, 2.5f - std::abs(x + .5f)});
            return std::max(1.f - (r - R), std::min(front, 3.f));
        };
        s.bare = [=, this](float x, float y) {
            Vec3 p = inv.transform_point({x, y, 0}), q = side.transform_point({x, y, 0});
            float slab = std::min(1.97f - std::abs(p.x), 1.38f - std::abs(p.y - 1.5f));
            float pad = std::min(1.27f - std::abs(q.x), 1.17f - std::abs(q.y - 1.3f));
            return std::max({R + .36f - std::hypot(x, y), slab, pad});
        };
        s.rut = [this](float x, float y) {
            float t = std::abs(std::abs(x + .4f - .15f * std::sin(y)) - .8f);
            return y > R + 1.8f ? smoothstep(.3f, .06f, t) : 0;
        };
        s.weeds = [bare = s.bare](float x, float y) { return .95f * smoothstep(-.55f, -.05f, bare(x, y)); };
        s.cell = .1f;
        s.pebbles = 9000;
        s.tufts = 4200;
        surface(s, gravel, grass);
        out.terrain_hint.preferred_target_z = total * .42f;
        out.terrain_hint.preferred_camera_dist = 32;
    }

    void build() {
        walls();
        cap();
        climb();
        filling();
        grounds();
        seal();
        out.estimated_mass_kg = kTwoPi * R * rim * .064 * 2350 + 42000;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "concrete_stave_silo";
    out.category = "structure.agricultural";
    Stave{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_stave_silo", "structure.agricultural",
                    "Hooped precast concrete stave tower silo with galvanized dome, enclosed chute ladder and fill pipe",
                    generate)
