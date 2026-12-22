#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Local +Z runs along the axis.
Mat4 along(Vec3 p, Vec3 axis) {
    Basis f = Basis::from_normal(axis);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

Mat4 at(Vec3 p, float yaw = 0) { return Mat4::translation(p) * Mat4::rotation_z(yaw); }

struct Shop : Mesh {
    Shop(const char* label, PartId part) {
        name = label;
        default_part = part;
    }

    void add(const Mesh& m, const Mat4& xf = {}) { geom_ops::append_mesh(*this, m, xf); }

    void box(Vec3 p, Vec3 half, Mat mat, float bevel = .004f, const Mat4& turn = {}) {
        add(geom_ops::make_beveled_box(half, bevel, mat, default_part), Mat4::translation(p) * turn);
    }

    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 10, float end = -1) {
        add(geom_ops::make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, default_part), along(a, b - a));
    }

    // Flat bar whose thin direction follows `face`.
    void bar(Vec3 a, Vec3 b, Vec3 face, float width, float thick, Mat mat, float bevel = .0015f) {
        Vec3 d = normalize(b - a), w = normalize(cross(face, d));
        box((a + b) * .5f, {width * .5f, thick * .5f, length(b - a) * .5f}, mat, bevel,
            Mat4::from_basis(w, cross(d, w), d, {}));
    }

    // Extruded outline. Every edge must be visible from `core`.
    void prism(const Mat4& xf, const std::vector<Vec2>& outline, Vec2 core, float depth, Mat mat) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        auto lift = [](Vec2 p, float z) { return Vec3{p.x, p.y, z}; };
        for (size_t i = 0; i < outline.size(); ++i) {
            Vec2 a = outline[i], b = outline[(i + 1) % outline.size()];
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(),
                               {lift(a, 0), lift(b, 0), lift(b, depth), lift(a, depth), lift(core, 0), lift(b, 0),
                                lift(a, 0), lift(core, depth), lift(a, depth), lift(b, depth)});
            for (uint32_t j : {0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9}) m.indices.push_back(k + j);
        }
        geom_ops::compute_tangents(m);
        add(m, xf);
    }

    // Rolled steel angle. One leg lies flat in the panel facing `face`, the other points inwards.
    void angle(Vec3 a, Vec3 b, Vec3 face, float w, Mat mat) {
        Vec3 d = normalize(b - a), v = -normalize(face - d * dot(face, d)), u = cross(v, d);
        float t = std::max(.006f, .1f * w);
        prism(Mat4::from_basis(u, v, d, a - u * (.5f * w)), {{0, 0}, {w, 0}, {w, t}, {t, t}, {t, w}, {0, w}},
              {.5f * t, .5f * t}, length(b - a), mat);
    }

    // Meridian drawn upwards, so its right-hand side faces out. Corners sharper
    // than 45 degrees keep separate normals and the rest are blended.
    void lathe(const Mat4& xf, const std::vector<Vec2>& p, Mat mat, int n = 24) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        auto facing = [&](size_t j) {
            Vec2 d = p[j + 1] - p[j];
            return normalize(Vec3{d.y, -d.x, 0});
        };
        auto ring = [&](Vec2 q, Vec3 dir) {
            uint32_t base = m.positions.size();
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n);
                m.positions.push_back(e * q.x + Z * q.y);
                m.normals.push_back(e * dir.x + Z * dir.y);
            }
            return base;
        };
        uint32_t upper = 0;
        for (size_t j = 0; j + 1 < p.size(); ++j) {
            Vec3 f = facing(j);
            uint32_t lower = j && dot(facing(j - 1), f) > .7f ? upper : ring(p[j], f);
            bool blend = j + 2 < p.size() && dot(f, facing(j + 1)) > .7f;
            upper = ring(p[j + 1], blend ? normalize(f + facing(j + 1)) : f);
            for (int i = 0; i < n; ++i) {
                uint32_t a = lower + i, d = upper + i;
                if (p[j].x > 0) m.indices.insert(m.indices.end(), {a, a + 1, d + 1});
                if (p[j + 1].x > 0) m.indices.insert(m.indices.end(), {a, d + 1, d});
            }
        }
        geom_ops::compute_tangents(m);
        add(m, xf);
    }

    // Round tube through the given corners, each eased with a bend.
    void pipe(const std::vector<Vec3>& q, float r, Mat mat, float bend = .1f, int n = 8) {
        std::vector<Vec3> path{q.front()};
        for (size_t i = 1; i + 1 < q.size(); ++i) {
            Vec3 in = q[i - 1] - q[i], next = q[i + 1] - q[i];
            Vec3 a = q[i] + normalize(in) * std::min(bend, .48f * length(in));
            Vec3 b = q[i] + normalize(next) * std::min(bend, .48f * length(next));
            for (int k = 0; k <= 5; ++k) {
                float t = k / 5.f;
                path.push_back(lerp(lerp(a, q[i], t), lerp(q[i], b, t), t));
            }
        }
        path.push_back(q.back());
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        Vec3 side = Basis::from_normal(path[1] - path[0]).tangent;
        for (size_t j = 0; j < path.size(); ++j) {
            Vec3 d = normalize(path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : 0]);
            side = normalize(side - d * dot(side, d));
            Vec3 up = cross(d, side);
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n), away = side * e.x + up * e.y;
                m.positions.push_back(path[j] + away * r);
                m.normals.push_back(away);
                if (i == n || j + 1 == path.size()) continue;
                uint32_t a = j * (n + 1) + i, b = a + n + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        }
        geom_ops::compute_tangents(m);
        add(m);
    }
};

CurveSet wire(const char* name, Mat mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = mat;
    c.part = part;
    return c;
}

struct Rect {
    float x0, y0, x1, y1;
    // Signed distance to the outline, positive outside.
    float edge(Vec3 p) const { return std::max({x0 - p.x, p.x - x1, y0 - p.y, p.y - y1}); }
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset;
    InstanceState exposure;

    Site(AssetGeometry& asset, Seed root, const EnvState& state)
        : out(asset), seed(root), env(state), offset(Rng(root.child("noise")).unit_sphere() * 41) {
        exposure.weathering = .3f * env.weathering;
        exposure.moisture = saturate(1.6f * (env.moisture - .4f));
        exposure.snow = saturate(1.8f * env.snow_load);
    }

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float bump = .05f, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.bump_strength = bump;
        m.coat_weight = coat;
        m.coat_roughness = .6f * rough;
        m.weathering_tint = rgb * .45f + Vec3{.03f, .024f, .016f};
        return out.custom_materials.register_material(m);
    }

    // Coated sheet metal or fibreglass with faint mottling and run-off.
    Mat paint(const char* name, Vec3 rgb, float nir, float rough, float coat = .12f) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.roughness_variation = .07f;
        m.metallic = 0;
        m.anisotropy = 0;
        m.coat_weight = coat;
        m.coat_roughness = .55f * rough;
        m.bump_scale = 1.7f;
        m.bump_strength = .012f;
        m.moisture_darkening = .1f;
        m.weathering_tint = rgb * .42f + Vec3{.034f, .026f, .017f};
        m.thermal_emissivity = .92f;
        return out.custom_materials.register_material(m);
    }

    Mat zinc(const char* name, float tone, float rough, float metal) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.94f, .98f, 1.02f} * tone, tone * .92f);
        m.roughness = rough;
        m.metallic = metal;
        m.anisotropy = .1f;
        m.bump_scale = 21;
        m.bump_strength = .04f;
        m.weathering_tint = Vec3{.52f, .5f, .45f} * tone;
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t index = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = index;
        return out.instances.size() - 1;
    }

    uint32_t prototype(Shop m) {
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    // One-off structure. Placing it as an instance lets rain, snow and soot
    // reach it through the shared exposure state.
    void raise(const char* name, std::vector<Mesh> meshes, std::vector<CurveSet> curves, float scorch = 0) {
        Prototype p;
        p.name = name;
        p.meshes = std::move(meshes);
        p.curves = std::move(curves);
        std::erase_if(p.meshes, [](const Mesh& m) { return m.empty(); });
        std::erase_if(p.curves, [](const CurveSet& c) { return c.empty(); });
        InstanceState st = exposure;
        st.scorch = scorch * env.burn_severity;
        out.instances[prototype(std::move(p))].add({}, st);
    }

    void place(uint32_t group, const Mat4& xf, float tint = 1) {
        InstanceState st = exposure;
        st.tint_scale = Vec3(tint);
        out.instances[group].add(xf, st);
    }

    // Bake occlusion, then let rain mark the vertical faces.
    void complete() {
        AttrBakeOptions bake;
        bake.ao_samples = 24;
        bake.ao_radius = .9f;
        geom_ops::populate_surface_attrs(out, bake);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) {
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    Vec3 q = m.positions[i] + offset;
                    auto& a = m.attrs[i];
                    float upright = 1 - smoothstep(.25f, .8f, std::abs(m.normals[i].z));
                    float patch = value_noise(q * Vec3{5, 5, .7f});
                    a.drip_factor = env.weathering * upright * smoothstep(.35f, .8f, patch);
                    a.wear = env.weathering * (.1f + .3f * env.age * value_noise(q * 2.3f));
                }
                auto fit = [](auto&... v) { (v.shrink_to_fit(), ...); };
                fit(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts,
                    m.vertex_albedo);
            }
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }

    uint32_t hexbolt(Mat plated, PartId part) {
        Shop m("Hex bolt and washer", part);
        m.rod({}, Z * .003f, .0185f, plated, 12);
        m.rod(Z * .003f, Z * .013f, .0145f, plated, 6);
        m.rod(Z * .013f, Z * .024f, .008f, plated, 6);
        return prototype(std::move(m));
    }

    void fix(uint32_t bolt, Vec3 p, Vec3 n, float size = 1) {
        float a = value_noise(p * 37 + offset);
        InstanceState st = exposure;
        st.tint_scale = lerp(Vec3(1), {.55f, .34f, .2f}, env.weathering * smoothstep(.55f, .95f, a));
        out.instances[bolt].add(along(p, n) * Mat4::rotation_z(a * kTwoPi) * Mat4::scale(size), st);
    }

    // Cast concrete with cement mottling, pores and a damp tide mark.
    Mesh cast(Shop m, Vec3 tone = {.262f, .249f, .222f}) const {
        for (Vec3 p : m.positions) {
            float mottle = fbm(p * 1.7f + offset, 4), pore = gradient_noise(p * 19 + offset);
            float damp = smoothstep(.16f, -.02f, p.z + .09f * mottle);
            Vec3 rgb = tone * (1 + .42f * mottle + .12f * pore - .34f * damp);
            m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.16f);
        }
        return m;
    }

    // Loose crushed stone, fused into a tile that is placed with free rotation.
    uint32_t stones(int id, int count, float tile, float lo, float hi, Vec3 tone, Mat mat, PartId part) {
        std::vector<Mesh> rocks;
        RockOptions o;
        o.material = mat;
        o.part = part;
        o.subdivisions = 1;
        o.fracture_planes = 7;
        o.fracture_strength = .42f;
        Seed root = seed.child("stones", id);
        for (int i = 0; i < 7; ++i) rocks.push_back(geom_ops::make_displaced_rock(root.child("rock", i), Vec3(1), o));
        Shop bed("Crushed stone", part);
        for (int i = 0; i < count; ++i) {
            Rng r(root.child("stone", i));
            float x = r.range(-.5f, .5f) * tile, y = r.range(-.5f, .5f) * tile;
            float grade = r.uniform(), size = lerpf(lo, hi, grade * grade);
            float w = r.range(.62f, .95f), h = r.range(.45f, .8f);
            float spin = r.uniform() * kTwoPi, tip = r.range(-.5f, .5f), lift = r.range(-.25f, .45f);
            float shade = r.range(.6f, 1.3f), warm = r.range(-.07f, .07f);
            Mesh rock = rocks[r.range_int(0, 6)];
            Vec3 rgb = tone * shade * Vec3{1 + warm, 1, 1 - warm};
            rock.vertex_albedo.assign(rock.positions.size(), Vec4(rgb, luminance(rgb) * 1.14f));
            bed.add(rock, at({x, y, size * lift}, spin) * Mat4::rotation_x(tip) * Mat4::scale(Vec3{1, w, h} * size));
        }
        return prototype(std::move(bed));
    }

    template <class Skip>
    void spread(const std::vector<uint32_t>& tiles, Rect r, float step, float z, float shade, Skip skip) {
        int nx = int((r.x1 - r.x0) / step), ny = int((r.y1 - r.y0) / step);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Rng g(seed.child("tile", uint64_t(j) * 1000 + uint64_t(i)));
                float dx = g.range(-.2f, .2f), dy = g.range(-.2f, .2f), spin = g.uniform() * kTwoPi;
                int kind = g.range_int(0, int(tiles.size()) - 1);
                Vec3 p{r.x0 + (i + dx) * step, r.y0 + (j + dy) * step, z};
                if (!skip(p)) place(tiles[kind], at(p, spin), shade * (1 + .7f * fbm(p * .33f + offset, 4)));
            }
    }

    // Compacted base course with a frayed edge. `edge` is positive outside the yard.
    template <class Edge>
    Mesh yard(Rect r, float step, Vec3 tone, Mat mat, PartId part, Edge edge) const {
        Mesh m;
        m.name = "Compacted base course";
        m.default_material = mat;
        m.default_part = part;
        int nx = int((r.x1 - r.x0) / step), ny = int((r.y1 - r.y0) / step);
        std::vector<float> d;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{r.x0 + i * step, r.y0 + j * step, 0};
                float mottle = fbm(p * .8f + offset, 4), grit = gradient_noise(p * 6 + offset);
                float rough = edge(p) + .35f * fbm(p * 1.9f + offset, 3);
                d.push_back(rough);
                p.z = .03f + .012f * mottle - .14f * smoothstep(-.3f, .35f, rough);
                m.positions.push_back(p);
                Vec3 rgb = lerp(tone * (1 + .55f * mottle + .25f * grit), {.12f, .095f, .062f},
                                .6f * smoothstep(-.8f, .1f, rough + .5f * mottle));
                m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.2f);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = j * (nx + 1) + i, b = a + nx + 1;
                if (std::min({d[a], d[a + 1], d[b], d[b + 1]}) > .35f) continue;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_tangents(m);
        return m;
    }

    void grade(Rect r, float z, float blend, Mat surface = 0) {
        CutoutVolume c;
        c.center = {(r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2, 0};
        c.half_extents = {(r.x1 - r.x0) / 2, (r.y1 - r.y0) / 2, 1};
        c.target_z = z;
        c.blend_width = blend;
        c.surface_material = surface;
        out.cutouts.push_back(c);
    }

    Mat straw = 0;

    // Mixed sward tile of basal leaves with a few cured seed stalks.
    uint32_t sward(int id, int blades, float tile, float height, PartId part) {
        float growing = smoothstep(.08f, .3f, env.season) * (1 - .75f * smoothstep(.62f, .95f, env.season));
        float green = saturate((.3f + .55f * growing + .25f * env.moisture) * (1 - .9f * env.burn_severity));
        Prototype p;
        p.name = "Rough grass";
        CurveSet live, dry;
        if (!straw) {
            auto m = out.custom_materials.get(mat_id(B::DryGrass));
            m.name = "Cured pasture blade";
            m.reflectance = Spectrum12::from_rgb_and_nir({.2f, .15f, .066f}, .34f);
            m.transmittance = Spectrum12::from_rgb_and_nir({.11f, .08f, .034f}, .25f);
            straw = out.custom_materials.register_material(m);
        }
        live.material = mat_id(B::LiveGrass);
        dry.material = straw;
        live.part = dry.part = part;
        Seed root = seed.child("sward", id);
        for (int i = 0; i < blades; ++i) {
            Rng r(root.child("blade", i));
            Vec2 q = r.disk();
            Vec3 a{q.x * tile * .6f, q.y * tile * .6f, -.012f};
            float h = height * (1 - .5f * dot(q, q)) * r.range(.45f, 1.25f), turn = r.uniform() * kTwoPi;
            float bend = r.range(.15f, .8f) * h, w = r.range(.0012f, .0028f), tint = r.range(-.9f, .9f);
            Vec3 lean = radial(turn) * bend + X * (.22f * h * (1 + env.wind_damage));
            auto& set = r.chance(green) ? live : dry;
            set.add_strand(
                {a, a + lean * .22f + Z * (h * .58f), a + lean * .62f + Z * (h * .88f), a + lean + Z * (h * .93f)},
                {w, w * .85f, w * .5f, .0002f}, tint);
        }
        if (!live.empty()) p.curves.push_back(std::move(live));
        if (!dry.empty()) p.curves.push_back(std::move(dry));
        return prototype(std::move(p));
    }

    // Clumped cover beyond `edge`, which is positive outside the graded area.
    template <class Edge>
    void meadow(const std::vector<uint32_t>& tufts, float step, float radius, Edge edge) {
        int n = int(radius / step);
        for (int j = -n; j <= n; ++j)
            for (int i = -n; i <= n; ++i) {
                Rng r(seed.child("tuft", uint64_t(j + n) * 4096 + uint64_t(i + n)));
                float dx = r.range(-.45f, .45f), dy = r.range(-.45f, .45f);
                Vec3 p{(i + dx) * step, (j + dy) * step, 0};
                float size = r.range(.95f, 1.45f), spin = r.uniform() * kTwoPi, tone = r.range(.88f, 1.05f);
                int kind = r.range_int(0, int(tufts.size()) - 1);
                float patch = fbm(p * .3f + offset, 3), far = smoothstep(.15f * radius, radius, length(p));
                float cover = smoothstep(-.35f, .3f, edge(p)) * (1 - far) * (1 + .5f * patch);
                if (!r.chance(saturate(cover))) continue;
                InstanceState st = exposure;
                st.tint_scale = Vec3{1.5f + .4f * patch, 1.27f, 1.02f} * tone;
                p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
                float rise = (1 + .6f * patch) * (1 - .6f * far) * (1 - .5f * env.snow_load);
                out.instances[tufts[kind]].add(at(p, spin) * Mat4::scale(Vec3{size, size, size * rise}), st);
            }
    }

    // Enamelled plate on the XZ plane of `xf`, facing local +Y.
    void placard(Shop& m, const Mat4& xf, float w, float h, Mat ground, Mat band, Mat ink, int lines) {
        auto plate = [&](float x, float z, float hx, float hz, float y, Mat mat) {
            m.box(xf.transform_point({x, y, z}), {hx, .0015f, hz}, mat, .0004f,
                  Mat4::from_basis(xf.transform_vector(X), xf.transform_vector(Y), xf.transform_vector(Z), {}));
        };
        plate(0, 0, w / 2, h / 2, 0, ground);
        plate(0, .37f * h, .47f * w, .1f * h, .003f, band);
        for (int i = 0; i < lines; ++i) {
            float z = h * (.17f - .52f * i / std::max(1, lines - 1));
            plate(-.03f * w * (i % 3), z, w * (.4f - .045f * (i * 7 % 4)), .021f * h, .003f, ink);
        }
    }

    // Shrouded parabolic antenna facing local +X from a vertical pipe at the origin.
    uint32_t dish(const char* name, float R, Mat shell, Mat cover, Mat steel, Mat dark, PartId part) {
        Shop m(name, part);
        float reach = .2f + .62f * R;
        Mat4 face = Mat4::from_basis(Y, Z, X, X * reach);
        m.lathe(face,
                {{0, -.6f * R},
                 {.13f * R, -.6f * R},
                 {.14f * R, -.5f * R},
                 {.5f * R, -.42f * R},
                 {.8f * R, -.27f * R},
                 {.985f * R, -.1f * R},
                 {R, -.1f * R},
                 {R, .4f * R},
                 {1.025f * R, .4f * R},
                 {1.025f * R, .45f * R},
                 {.985f * R, .455f * R}},
                shell, 48);
        m.lathe(face, {{.99f * R, .45f * R}, {.8f * R, .475f * R}, {.4f * R, .5f * R}, {0, .505f * R}}, cover, 48);
        // Rolled stiffening hoop, hub ring and tie struts to the pipe.
        m.lathe(face, {{R, .1f * R}, {1.02f * R, .12f * R}, {1.02f * R, .15f * R}, {R, .17f * R}}, shell, 48);
        for (float z : {-.36f * R, .36f * R}) {
            m.box({.02f, 0, z}, {.09f, .1f, .05f}, steel, .01f);
            m.bar({.05f, 0, z}, {reach - .42f * R, 0, z * .9f}, Y, .09f, .012f, steel);
            for (float s : sides)
                m.rod({.05f, s * .07f, z}, {reach - .36f * R, s * .5f * R, z * 1.2f}, .017f, steel, 8);
        }
        m.rod({0, .05f, -.45f * R}, {reach - .1f * R, .97f * R, -.2f * R}, .02f, steel, 8);
        m.box({reach - .68f * R, 0, 0}, {.09f * R, .09f * R, .12f * R}, dark, .01f);
        return prototype(std::move(m));
    }

    // Grated canopy over a cable trapeze from `a` to `b` at the height of the cable tray.
    void ice_bridge(Shop& m, CurveSet& coax, Vec3 a, Vec3 b, float w, int runs, int posts, Mat steel) {
        Vec3 d = normalize(b - a), s = cross(Z, d);
        float len = length(b - a), roof = .42f;
        for (float k : sides) {
            m.angle(a + s * (k * w / 2) + Z * roof, b + s * (k * w / 2) + Z * roof, Z, .06f, steel);
            m.angle(a + s * (k * w * .4f), b + s * (k * w * .4f), -Z, .04f, steel);
        }
        for (int i = 0; i <= int(w / .055f); ++i) {
            Vec3 o = s * (.055f * i - w / 2) + Z * (roof + .02f);
            m.bar(a + o, b + o, s, .03f, .005f, steel, 0);
        }
        for (int i = 0; i <= int(len / .16f); ++i) {
            Vec3 p = a + d * std::min(len, .16f * i) + Z * (roof + .033f);
            m.rod(p - s * (w / 2), p + s * (w / 2), .005f, steel, 4);
        }
        for (int i = 0; i <= int(len / .9f); ++i) {
            Vec3 p = a + d * std::min(len, .12f + .9f * i);
            m.bar(p - s * (w * .42f) - Z * .02f, p + s * (w * .42f) - Z * .02f, Z, .042f, .02f, steel);
            for (float k : sides)
                m.rod(p + s * (k * w * .4f) - Z * .03f, p + s * (k * w * .4f) + Z * roof, .007f, steel, 6);
        }
        for (int i = 0; i < posts; ++i) {
            float t = posts > 1 ? lerpf(.12f, .88f, float(i) / (posts - 1)) : .5f;
            Vec3 p = lerp(a, b, t);
            for (float k : sides) {
                Vec3 q = p + s * (k * (w / 2 + .05f));
                m.rod({q.x, q.y, -.3f}, q + Z * roof, .045f, steel, 12);
                m.lathe(Mat4::translation(q + Z * roof), {{.048f, 0}, {.045f, .02f}, {0, .03f}}, steel, 12);
                m.rod(q - Z * .5f + Z * .05f, p + s * (k * w * .18f) - Z * .03f, .012f, steel, 6);
            }
            m.rod(p - s * (w / 2 + .05f) - Z * .05f, p + s * (w / 2 + .05f) - Z * .05f, .03f, steel, 8);
        }
        for (int i = 0; i < runs; ++i) {
            Rng r(seed.child("coax", i));
            Vec3 o = s * (w * (.72f * (i % (runs / 2 + 1)) / (runs / 2) - .36f)) + Z * (i > runs / 2 ? .075f : .025f);
            std::vector<Vec3> path;
            for (int j = 0; j <= 8; ++j) {
                Vec3 wander = s * r.range(-.006f, .006f) - Z * r.range(0, .01f);
                path.push_back(lerp(a - d * .25f, b + d * .25f, j / 8.f) + o + wander);
            }
            coax.add_strand(path, std::vector<float>(path.size(), i % 3 ? .02f : .014f), r.range(-.4f, .4f));
        }
    }

    // Wall-mounted air conditioner on the XZ plane, projecting along local +Y.
    void hvac(Shop& m, const Mat4& xf, Mat shell, Mat dark, Mat steel) {
        Shop u("unit", m.default_part);
        constexpr float w = .98f, d = .46f, h = 2.02f;
        u.box({0, d / 2, h / 2}, {w / 2, d / 2, h / 2}, shell, .012f);
        u.box({0, d / 2 + .02f, h + .02f}, {w / 2 + .03f, d / 2 + .04f, .018f}, shell, .006f,
              Mat4::rotation_x(-.05f));
        u.box({0, d + .002f, 1.52f}, {.4f, .004f, .36f}, dark, 0);
        for (int i = 0; i < 17; ++i)
            u.box({0, d + .014f, 1.18f + .042f * i}, {.41f, .013f, .004f}, shell, .001f, Mat4::rotation_x(.6f));
        u.box({0, d + .006f, .62f}, {.44f, .006f, .44f}, shell, .004f);
        for (float s : sides) {
            u.box({s * (w / 2 + .002f), d / 2, .7f}, {.004f, .16f, .38f}, dark, 0);
            for (int i = 0; i < 12; ++i)
                u.box({s * (w / 2 + .013f), d / 2, .36f + .062f * i}, {.013f, .165f, .005f}, shell, .001f,
                      Mat4::rotation_y(s * .6f));
        }
        for (float s : sides) u.box({s * .4f, .2f, -.03f}, {.025f, .2f, .03f}, steel);
        u.box({.33f, d + .02f, .92f}, {.05f, .015f, .07f}, dark);
        m.add(u, xf);
    }
};
struct Relay : Site {
    PartId legs = out.register_part("Leg angles", "tower.leg");
    PartId bracing = out.register_part("Angle bracing", "tower.lattice");
    PartId joint = out.register_part("Gussets and bolts", "tower.joint");
    PartId access = out.register_part("Caged ladder and antenna deck", "tower.access");
    PartId horns = out.register_part("Horn reflector antennas", "telecom.antenna");
    PartId dishes = out.register_part("Shrouded parabolic antennas", "telecom.dish");
    PartId feed = out.register_part("Waveguide", "telecom.cable");
    PartId bridge = out.register_part("Waveguide bridge", "telecom.cable_tray");
    PartId hut = out.register_part("Radio equipment shelter", "building.shelter");
    PartId shield = out.register_part("Ice shield roof", "building.roof");
    PartId solar = out.register_part("Photovoltaic modules", "energy.solar_panel");
    PartId rack = out.register_part("Array racking", "energy.solar_rack");
    PartId tank = out.register_part("Propane tank", "utility.tank");
    PartId signs = out.register_part("Notices", "structure.sign");
    PartId pier = out.register_part("Concrete footings", "structure.foundation");
    PartId rock = out.register_part("Crushed granite", "terrain.gravel");
    PartId boulder = out.register_part("Granite boulders", "terrain.rock");
    PartId grass = out.register_part("Alpine sedge", "vegetation.grass");

    float h, foot, top;
    Mat galv, dull, shell, cover, siding, trim, door, roofing, dark, jacket, copper, cement, stone, granite, cell,
        white, tan, yellow, red, ink, lamp, rust;
    uint32_t bolt;
    std::vector<float> level;

    static constexpr Vec3 centre{2.5f, -.7f, 0};
    static constexpr Vec3 house{-3.f, -.7f, 0};
    static constexpr float lx = 2.1f, ly = 1.45f, seat = .42f;

    Relay(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 18), 10, 36);
        foot = .5f * clampf(params.get_float("base_width", 3.5f), 2.4f, 6);
        top = .5f * clampf(params.get_float("top_width", 2), 1.2f, 3);
        // Wind-driven ice and grit dull the zinc and chalk the paint quickly up here.
        float fade = saturate(.25f + env.age * env.weathering);
        galv = zinc("lattice_galvanizing", .36f - .1f * fade, .52f, .45f);
        dull = zinc("forged_fittings", .2f, .54f, .5f);
        shell = paint("antenna_shell_white", Vec3{.62f, .62f, .6f} * (1 - .14f * fade), .61f, .45f);
        cover = finish("aperture_weather_cover", B::DefaultNeutral, {.53f, .54f, .53f}, .54f, .65f);
        siding = paint("shelter_paint", lerp(Vec3{.17f, .215f, .15f}, {.235f, .255f, .195f}, fade), .3f, .55f, .06f);
        trim = paint("shelter_trim", {.1f, .125f, .09f}, .19f, .5f);
        door = paint("door_enamel", {.3f, .12f, .045f}, .4f, .45f);
        roofing = paint("roof_coating", {.36f, .37f, .36f}, .4f, .55f, .04f);
        dark = finish("black_polymer", B::DefaultNeutral, {.02f, .02f, .021f}, .035f, .55f);
        jacket = finish("waveguide_jacket", B::DefaultNeutral, {.019f, .019f, .02f}, .04f, .48f);
        copper = zinc("tinned_copper", .3f, .45f, .6f);
        cement = finish("cast_footing", B::LimeMortar, {.262f, .249f, .222f}, .29f, .86f, .18f);
        stone = finish("crushed_granite", B::GravelRoad, {.27f, .25f, .225f}, .31f, .88f, .3f);
        granite = finish("alpine_granite", B::SierraGranite, {.27f, .255f, .235f}, .29f, .8f, .3f);
        rust = mat_id(B::RustedSteel);
        auto pv = out.custom_materials.get(mat_id(B::DefaultNeutral));
        pv.name = "solar_panel";
        pv.reflectance = Spectrum12::from_rgb_and_nir({.012f, .016f, .034f}, .06f);
        pv.roughness = .12f;
        pv.ior = 1.5f;
        pv.weathering_tint = {.03f, .03f, .034f};
        pv.moisture_darkening = .1f;
        cell = out.custom_materials.register_material(pv);
        white = paint("tank_white", {.63f, .63f, .6f}, .65f, .38f, .2f);
        tan = paint("cabinet_enamel", {.4f, .39f, .33f}, .45f, .45f);
        yellow = paint("sign_yellow", {.6f, .4f, .02f}, .6f, .4f);
        red = paint("beacon_lens", {.4f, .014f, .011f}, .48f, .2f, .4f);
        ink = finish("sign_ink", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        lamp = paint("lamp_lens", {.5f, .5f, .46f}, .5f, .15f, .4f);
        bolt = hexbolt(galv, joint);
        int panels = std::max(4, int(std::lround(h / 2.9f)));
        for (int i = 0; i <= panels; ++i) {
            float t = float(i) / panels;
            level.push_back(lerpf(seat, h, t * (1.16f - .16f * t)));
        }
    }

    float girth(float z) const { return lerpf(foot, top, saturate((z - seat) / (h - seat))); }
    Vec3 leg(int k, float z) const {
        float r = girth(z);
        return centre + Vec3{k == 0 || k == 3 ? r : -r, k < 2 ? r : -r, z};
    }
    static Vec3 outward(int k) { return k == 0 ? Y : k == 1 ? -X : k == 2 ? -Y : X; }

    void lattice(std::vector<Mesh>& parts) {
        Shop l("Leg angles", legs), b("Angle bracing", bracing), j("Gussets", joint);
        for (size_t i = 0; i + 1 < level.size(); ++i) {
            float z0 = level[i], z1 = level[i + 1], w = lerpf(.2f, .13f, z0 / h), web = lerpf(.1f, .075f, z0 / h);
            for (int k = 0; k < 4; ++k) {
                int q = (k + 1) % 4;
                Vec3 a0 = leg(k, z0), a1 = leg(k, z1), b0 = leg(q, z0), b1 = leg(q, z1), n = outward(k);
                Vec3 u = normalize(b0 - a0), rise = normalize(a1 - a0), v = -outward((k + 3) % 4);
                // Heel outside, one flange on each of the two faces that meet here.
                v = u;
                Vec3 g = -n;
                float t = .1f * w;
                Mat4 xf = Mat4::from_basis(v, g, rise, a0);
                if (dot(cross(v, g), rise) < 0) xf = Mat4::from_basis(g, v, rise, a0);
                l.prism(xf, {{0, 0}, {w, 0}, {w, t}, {t, t}, {t, w}, {0, w}}, {t / 2, t / 2}, length(a1 - a0), galv);
                Vec3 in = n * -.004f;
                auto clip = [&](Vec3 p, Vec3 dir) {
                    Mat4 plate = Mat4::from_basis(dir, normalize(cross(n, dir)), n, p + n * .002f);
                    float s = i ? .3f : .36f;
                    j.prism(plate,
                            {{0, -.55f * s},
                             {.7f * s, -.4f * s},
                             {s, -.1f * s},
                             {s, .1f * s},
                             {.7f * s, .4f * s},
                             {0, .55f * s}},
                            {.4f * s, 0}, .01f, galv);
                    for (float y : {-.36f, -.12f, .12f, .36f})
                        fix(bolt, plate.transform_point({.07f, y * s, .01f}), n);
                    for (float y : {-.13f, .13f}) fix(bolt, plate.transform_point({.68f * s, y * s, .01f}), n);
                };
                clip(a0, u);
                clip(b0, -u);
                b.angle(a1 + u * .05f + in, b1 - u * .05f + in, n, web, galv);
                if (i < 2) {
                    Vec3 apex = (a1 + b1) * .5f;
                    for (auto [p, e, c] : {std::array<Vec3, 3>{a0, a1, u}, {b0, b1, -u}}) {
                        Vec3 s = p + c * .1f + in;
                        b.angle(s, apex + in, n, web * 1.1f, galv);
                        b.angle(lerp(s, apex, .5f), lerp(p, e, .5f), n, web * .7f, galv);
                        b.angle(lerp(s, apex, .5f), lerp(p, e, .98f), n, web * .7f, galv);
                    }
                    j.box(apex - Z * .05f + n * .006f, {.2f, .005f, .16f}, galv, .003f,
                          Mat4::from_basis(u, normalize(cross(Z, u)), Z, {}));
                    for (float s : {-.14f, -.05f, .05f, .14f}) fix(bolt, apex + u * s - Z * .07f + n * .012f, n);
                } else {
                    b.angle(a0 + u * .08f + in, b1 - u * .08f + in, n, web, galv);
                    b.angle(b0 - u * .08f - n * .02f, a1 + u * .08f - n * .02f, -n, web, galv);
                    float w0 = length(b0 - a0), w1 = length(b1 - a1);
                    fix(bolt, lerp(a0, b1, w0 / (w0 + w1)) + n * .006f, n);
                }
            }
            if (i % 2) {
                b.angle(leg(0, z0), leg(2, z0), Z, web * .8f, galv);
                b.angle(leg(1, z0), leg(3, z0), -Z, web * .8f, galv);
            }
        }
        for (int k = 0; k < 4; ++k) {
            Vec3 p = leg(k, seat), e = normalize((p - centre) * Vec3{1, 1, 0});
            j.box(p - Z * .015f - e * .04f, {.24f, .24f, .017f}, galv, .003f);
            for (float x : sides)
                for (float y : sides) {
                    Vec3 q = p - e * .04f + Vec3{x * .17f, y * .17f, 0};
                    j.rod(q - Z * .12f, q + Z * .09f, .018f, dull, 8);
                    j.rod(q, q + Z * .035f, .033f, galv, 6);
                }
            j.pipe({p + e * .2f + Z * .02f, p + e * .4f - Z * .06f, p + e * .52f - Z * .4f, p + e * .7f - Z * .7f},
                   .009f, copper, .08f, 6);
        }
        parts.insert(parts.end(), {std::move(l), std::move(b), std::move(j)});
    }

    // Cornucopia horn: a square taper rises from the throat into a section whose
    // curved back is the parabola that turns the beam out through the front.
    uint32_t cornucopia() {
        constexpr float W = 1.f, knee = 2.35f, H = 4.05f;
        Shop m("Horn reflector", horns);
        struct Ring {
            float z, front, back, w;
        };
        std::vector<Ring> ring;
        for (int i = 0; i <= 8; ++i) {
            float t = i / 8.f, w = lerpf(.07f, W, t);
            ring.push_back({knee * t, w, -w, w});
        }
        for (int i = 1; i <= 12; ++i) {
            float t = i / 12.f;
            ring.push_back({lerpf(knee, H, t), W, -W + 1.96f * W * t * t, W});
        }
        auto corner = [&](const Ring& r, int k) {
            return Vec3{k < 2 ? r.front : r.back, k == 1 || k == 2 ? r.w : -r.w, r.z};
        };
        for (int k = 0; k < 4; ++k) {
            Mesh wall;
            wall.default_material = shell;
            wall.default_part = horns;
            for (size_t i = 0; i < ring.size(); ++i) {
                wall.positions.push_back(corner(ring[i], k));
                wall.positions.push_back(corner(ring[i], (k + 1) % 4));
                if (i + 1 == ring.size()) continue;
                uint32_t a = 2 * i;
                wall.indices.insert(wall.indices.end(), {a, a + 1, a + 3, a, a + 3, a + 2});
            }
            geom_ops::compute_tangents(wall);
            m.add(wall);
        }
        m.box({.97f * W, 0, H}, {.045f, W, .014f}, shell, .004f);
        // Tensioned cover in its clamp frame across the aperture.
        m.box({W + .012f, 0, (knee + H) / 2}, {.016f, W - .06f, (H - knee) / 2 - .06f}, cover, .01f);
        for (float s : sides) {
            m.box({W + .02f, s * (W - .03f), (knee + H) / 2}, {.028f, .045f, (H - knee) / 2 + .02f}, shell, .006f);
            m.box({W + .02f, 0, (knee + H) / 2 + s * ((H - knee) / 2 - .03f)}, {.028f, W, .045f}, shell, .006f);
        }
        // Stiffeners pressed around the taper and up the curved back.
        for (size_t i = 2; i < ring.size(); i += 2) {
            const Ring& r = ring[i];
            for (float s : sides)
                m.box({(r.front + r.back) / 2, s * (r.w + .018f), r.z}, {(r.front - r.back) / 2 + .02f, .02f, .022f},
                      shell, .004f);
            m.box({r.back - .015f, 0, r.z}, {.025f, r.w + .03f, .022f}, shell, .004f);
            if (r.z < knee) m.box({r.front + .015f, 0, r.z}, {.025f, r.w + .03f, .022f}, shell, .004f);
        }
        m.rod(-Z * .5f, Z * .02f, .055f, copper, 16);
        m.lathe({}, {{.12f, -.06f}, {.12f, .03f}, {.08f, .05f}}, dull, 20);
        // Pipe cradle from the deck to the shoulder of the horn.
        for (float s : sides) {
            m.rod({-1.02f, s * .8f, -.25f}, {-1.02f, s * .8f, knee + .3f}, .045f, galv, 12);
            m.rod({.75f, s * .8f, -.25f}, {W - .1f, s * (W + .02f), knee}, .04f, galv, 12);
            m.rod({-1.02f, s * .8f, .1f}, {.75f, s * .8f, -.2f}, .025f, galv, 8);
            m.rod({-1.02f, s * .8f, knee - .2f}, {.8f, s * .8f, -.2f}, .025f, galv, 8);
        }
        for (float z : {.05f, 1.15f, knee + .1f}) m.rod({-1.02f, -.8f, z}, {-1.02f, .8f, z}, .028f, galv, 8);
        return prototype(std::move(m));
    }

    void antennas(std::vector<Mesh>& parts, CurveSet& guide) {
        Shop a("Antenna deck and ladder", access), d("Dish mounts", dishes);
        // Cantilevered grating deck with toe plates and a two-rail guard.
        constexpr float px = 2.55f, py = 1.65f;
        Vec3 o = centre + Z * (h + .06f);
        for (float s : sides) {
            a.bar(o + Vec3{-px, s * top, 0}, o + Vec3{px, s * top, 0}, Z, .1f, .16f, galv);
            a.bar(o + Vec3{s * px, -py, .02f}, o + Vec3{s * px, py, .02f}, X, .14f, .012f, galv);
            a.bar(o + Vec3{-px, s * py, .02f}, o + Vec3{px, s * py, .02f}, Y, .14f, .012f, galv);
            for (float t : sides)
                a.angle(centre + Vec3{s * girth(h - 1.5f), t * top, h - 1.5f},
                        o + Vec3{s * (px - .1f), t * top, -.05f}, Y * t, .08f, galv);
        }
        for (float x = -px; x <= px; x += .85f)
            a.bar(o + Vec3{x, -py, .04f}, o + Vec3{x, py, .04f}, Z, .06f, .07f, galv);
        for (float y = -py; y <= py; y += .05f)
            a.bar(o + Vec3{-px, y, .1f}, o + Vec3{px, y, .1f}, Z, .005f, .03f, galv, 0);
        for (float x = -px; x <= px; x += .12f)
            a.rod(o + Vec3{x, -py, .116f}, o + Vec3{x, py, .116f}, .004f, galv, 4);
        for (float s : sides) {
            for (float z : {.6f, 1.12f}) {
                a.rod(o + Vec3{-px, s * py, z}, o + Vec3{px, s * py, z}, .021f, galv, 8);
                a.rod(o + Vec3{s * px, -py, z}, o + Vec3{s * px, py, z}, .021f, galv, 8);
            }
            for (int i = 0; i <= 4; ++i)
                a.rod(o + Vec3{lerpf(-px, px, i / 4.f), s * py, 0}, o + Vec3{lerpf(-px, px, i / 4.f), s * py, 1.12f},
                      .022f, galv, 8);
            a.rod(o + Vec3{s * px, 0, 0}, o + Vec3{s * px, 0, 1.12f}, .022f, galv, 8);
        }
        uint32_t horn = cornucopia();
        struct Mount {
            float x, y, phi;
        } mount[] = {{-1.32f, .1f, 1.72f}, {1.32f, -.1f, -1.12f}};
        for (auto [x, y, phi] : mount) {
            Vec3 p = o + Vec3{x, y, .36f};
            place(horn, at(p, phi + .3f * env.wind_damage));
            Vec3 rail = centre + Vec3{-girth(h - 2) + .2f, .13f * (x > 0 ? 1 : -1), h - 2};
            guide.add_strand({p - Z * .45f, p - Z * .8f, lerp(p, rail, .6f) - Z * .5f, rail, rail - Z},
                             std::vector<float>(5, .045f));
        }
        uint32_t drum = dish("Shrouded dish 2.4 m", 1.22f, shell, cover, galv, dark, dishes);
        struct Link {
            float t;
            int k;
            float phi;
        } links[] = {{.69f, 0, 1.05f}, {.45f, 1, 2.35f}};
        for (auto [t, k, phi] : links) {
            float z = t * h;
            Vec3 e = normalize((leg(k, z) - centre) * Vec3{1, 1, 0}), c = leg(k, z) + e * .26f;
            d.rod(c - Z * 1.15f, c + Z * 1.15f, .07f, galv, 16);
            for (float y : {-.8f, .8f}) {
                Vec3 p = leg(k, z + y);
                d.bar(p - e * .06f, Vec3{c.x, c.y, z + y} + e * .05f, Z, .13f, .12f, galv);
                d.box(p - e * .02f, {.09f, .15f, .07f}, dull, .008f, Mat4::rotation_z(std::atan2(e.y, e.x)));
            }
            place(drum, at(c, phi));
            Vec3 f = radial(phi), rail = centre + Vec3{-girth(z) + .2f, k ? .3f : -.3f, z - 1.6f};
            // Sway strut from the rim back to the tower.
            Vec3 rim = c + f * 1.f + cross(Z, f) * (k ? 1.1f : -1.1f);
            d.rod(rim, leg(k ? 2 : 3, z - .1f) + (leg(k, z) - leg(k ? 2 : 3, z)) * .25f, .024f, galv, 8);
            guide.add_strand(
                {c + f * .15f, c + f * .05f - Z * .7f, lerp(c, rail, .6f) - Z * 1.2f, rail, rail - Z * .9f},
                std::vector<float>(5, .03f));
        }
        // Waveguide drops to the bridge on the hut side of the tower.
        float stop[] = {.375f * h, h - 2.6f, h - 2.6f, .56f * h, .97f * h, .97f * h};
        for (int i = 0; i < 6; ++i) {
            std::vector<Vec3> run;
            float y = (i - 2.5f) * .12f;
            for (int k = 0; k <= 16; ++k) {
                float z = lerpf(2.95f, stop[i], k / 16.f);
                run.push_back(centre + Vec3{-girth(z) + .2f, y, z});
            }
            guide.add_strand(run, std::vector<float>(run.size(), i < 4 ? .036f : .014f), .1f * (i % 3));
        }
        for (float z = 3; z < h - .3f; z += .95f) {
            a.bar(centre + Vec3{-girth(z) + .14f, -girth(z), z}, centre + Vec3{-girth(z) + .14f, girth(z), z}, X,
                  .05f, .02f, galv);
        }
        // Ladder with safety hoops on the +Y face.
        auto rung = [&](float z, float u) { return centre + Vec3{u - .35f, girth(z) - .16f, z}; };
        for (float s : sides) a.rod(rung(.5f, s * .2f), rung(h + 1.1f, s * .2f), .021f, galv, 8);
        for (float z = .75f; z < h; z += .3f) a.rod(rung(z, -.2f), rung(z, .2f), .011f, galv, 6);
        for (float z = 2.6f; z < h - .4f; z += .92f) {
            std::vector<Vec3> hoop;
            for (int i = 0; i <= 8; ++i)
                hoop.push_back(rung(z, 0) + Vec3{.33f * std::cos(kPi * i / 8), -.68f * std::sin(kPi * i / 8), 0});
            a.pipe(hoop, .013f, galv, .05f, 6);
        }
        for (float s : {.25f, .5f, .75f}) {
            Vec3 off{.33f * std::cos(kPi * s), -.68f * std::sin(kPi * s), 0};
            a.rod(rung(2.6f, 0) + off, rung(h - .5f, 0) + off, .01f, galv, 6);
        }
        // Lightning mast and light on the deck corner.
        Vec3 q = o + Vec3{px - .05f, py - .05f, 0};
        a.rod(q, q + Z * 5.6f, .028f, galv, 10, .008f);
        Mat4 xf = Mat4::translation(o + Vec3{-px + .05f, -py + .05f, 1.15f});
        a.lathe(xf, {{.075f, 0}, {.08f, .03f}, {.07f, .05f}}, dark, 18);
        a.lathe(xf, {{.064f, .05f}, {.068f, .15f}, {.048f, .22f}, {0, .24f}}, red, 18);
        parts.push_back(std::move(a));
        parts.push_back(std::move(d));
    }

    void shelter(std::vector<Mesh>& parts) {
        constexpr float sill = .34f, wall = 2.55f, head = sill + wall;
        Shop plinth("Shelter plinth", pier), m("Equipment shelter", hut), r("Ice shield", shield);
        plinth.box(house - Z * .18f, {lx + .14f, ly + .14f, .52f}, cement, .03f);
        auto P = [](float x, float y, float z) { return house + Vec3{x, y, z}; };
        m.box(P(0, 0, sill + wall / 2), {lx, ly, wall / 2}, siding, .012f);
        // Pressed ribs, corner posts, base channel and eave channel of the steel skin.
        for (float s : sides) {
            for (float x = -lx + .24f; x < lx - .1f; x += .24f) {
                if (s > 0 && std::abs(x + .85f) < .56f) continue;
                m.box(P(x, s * (ly + .014f), sill + wall / 2), {.028f, .016f, wall / 2 - .1f}, siding, .008f);
            }
            for (float y = -ly + .24f; y < ly - .1f; y += .24f)
                m.box(P(s * (lx + .014f), y, sill + wall / 2), {.016f, .028f, wall / 2 - .1f}, siding, .008f);
            for (float t : sides)
                m.box(P(s * (lx - .03f), t * (ly - .03f), sill + wall / 2), {.055f, .055f, wall / 2}, trim, .008f);
            for (float z : {sill + .06f, head - .07f}) {
                m.box(P(0, s * (ly + .006f), z), {lx, .03f, .065f}, trim, .006f);
                m.box(P(s * (lx + .006f), 0, z), {.03f, ly, .065f}, trim, .006f);
            }
        }
        m.box(P(0, 0, head + .05f), {lx + .12f, ly + .12f, .05f}, roofing, .012f);
        // The sacrificial roof stands clear and breaks up ice shed from the tower.
        float deck = head + .62f;
        for (float x : {-lx + .15f, 0.f, lx - .15f})
            for (float y : sides) {
                r.box(P(x, y * (ly - .05f), head + .34f), {.05f, .05f, .26f}, galv, .005f);
                r.box(P(x, y * (ly - .05f), head + .11f), {.11f, .11f, .01f}, galv, .003f);
            }
        for (float x : {-lx + .15f, 0.f, lx - .15f})
            r.bar(P(x, -ly - .35f, deck - .05f), P(x, ly + .35f, deck - .05f), Z, .09f, .11f, galv);
        for (float s : sides) {
            r.angle(P(-lx - .4f, s * (ly + .4f), deck), P(lx + .4f, s * (ly + .4f), deck), Y * s, .12f, galv);
            r.angle(P(s * (lx + .4f), -ly - .4f, deck), P(s * (lx + .4f), ly + .4f, deck), X * s, .12f, galv);
        }
        Rng planks(seed.child("planks"));
        for (float y = -ly - .3f; y < ly + .35f; y += .165f) {
            float sag = planks.range(-.008f, .008f), tone = planks.range(-.3f, .3f);
            geom_ops::append_mesh(r, geom_ops::make_beveled_box({lx + .4f, .068f, .022f}, .004f, galv, shield),
                                  Mat4::translation(P(0, y, deck + .03f + sag)), tone);
        }
        // Outward door with hold-back, hood, lamp and a grated landing above the drifts.
        float dx = -.85f;
        m.box(P(dx, ly + .012f, sill + 1.06f), {.46f, .02f, 1.03f}, door, .005f);
        for (float s : sides) m.box(P(dx + s * .5f, ly + .03f, sill + 1.08f), {.045f, .04f, 1.1f}, trim, .006f);
        m.box(P(dx, ly + .03f, sill + 2.16f), {.545f, .04f, .045f}, trim, .006f);
        m.box(P(dx, ly + .28f, sill + 2.3f), {.68f, .29f, .014f}, galv, .004f, Mat4::rotation_x(-.2f));
        for (float s : sides)
            m.bar(P(dx + s * .6f, ly + .02f, sill + 1.95f), P(dx + s * .6f, ly + .5f, sill + 2.25f), X, .04f, .01f,
                  galv);
        for (float z : {.3f, 1.f, 1.7f})
            m.rod(P(dx - .455f, ly + .045f, sill + z), P(dx - .455f, ly + .045f, sill + z + .13f), .014f, dull, 8);
        m.pipe({P(dx + .36f, ly + .03f, sill + 1.f), P(dx + .36f, ly + .1f, sill + 1.f),
                P(dx + .22f, ly + .1f, sill + 1.f)},
               .013f, dull, .02f);
        m.box(P(dx + .85f, ly + .09f, sill + 2.05f), {.09f, .07f, .08f}, dark, .012f);
        m.box(P(dx + .85f, ly + .12f, sill + 1.965f), {.075f, .05f, .012f}, lamp, .004f);
        for (float y = 0; y < 1.05f; y += .05f)
            m.bar(P(dx - .7f, ly + .17f + y, .29f), P(dx + .7f, ly + .17f + y, .29f), Z, .006f, .035f, galv, 0);
        for (float x = -.7f; x <= .71f; x += .14f)
            m.rod(P(dx + x, ly + .15f, .31f), P(dx + x, ly + 1.2f, .31f), .005f, galv, 4);
        for (float s : sides) {
            m.angle(P(dx + s * .7f, ly + .15f, .27f), P(dx + s * .7f, ly + 1.2f, .27f), X * s, .07f, galv);
            m.rod(P(dx + s * .66f, ly + 1.15f, -.25f), P(dx + s * .66f, ly + 1.15f, .27f), .028f, galv, 10);
        }
        m.box(P(dx, ly + 1.36f, .13f), {.6f, .13f, .018f}, galv, .003f);
        for (float s : sides) m.box(P(dx + s * .58f, ly + 1.36f, 0), {.02f, .11f, .14f}, galv, .003f);
        // Louvre, battery vent hood, generator exhaust and service boxes.
        m.box(P(1.15f, ly + .03f, sill + 1.8f), {.36f, .035f, .3f}, trim, .006f);
        for (int i = 0; i < 9; ++i)
            m.box(P(1.15f, ly + .075f, sill + 1.55f + .062f * i), {.32f, .025f, .004f}, galv, .001f,
                  Mat4::rotation_x(.6f));
        m.box(P(.32f, ly + .11f, sill + 1.25f), {.2f, .1f, .34f}, tan, .012f);
        m.box(P(.32f, ly + .215f, sill + 1.25f), {.17f, .006f, .3f}, tan, .004f);
        for (float x : {.22f, .32f, .42f}) m.rod(P(x, ly + .1f, -.15f), P(x, ly + .1f, sill + .93f), .021f, galv, 8);
        m.pipe({P(-lx - .02f, .95f, sill + .8f), P(-lx - .22f, .95f, sill + .8f), P(-lx - .22f, .95f, deck + .5f)},
               .055f, rust, .12f, 14);
        m.lathe(Mat4::translation(P(-lx - .22f, .95f, deck + .5f)), {{.1f, .06f}, {.11f, .08f}, {0, .16f}}, rust, 16);
        hvac(m, at(P(-lx - .02f, -.45f, sill + .16f), kHalfPi), tan, dark, galv);
        // Waveguide bulkhead facing the tower.
        m.box(P(lx + .03f, 0, sill + 2.16f), {.022f, .46f, .24f}, galv, .006f);
        for (int i = 0; i < 6; ++i)
            m.rod(P(lx + .04f, (i - 2.5f) * .13f, sill + 2.18f), P(lx + .12f, (i - 2.5f) * .13f, sill + 2.18f), .058f,
                  dark, 16, .046f);
        m.box(P(lx + .06f, 0, sill + 1.82f), {.006f, .34f, .045f}, copper, .002f);
        m.pipe({P(lx + .065f, .28f, sill + 1.82f), P(lx + .065f, .28f, .2f), P(lx + .4f, .35f, -.2f)}, .009f, copper,
               .1f, 6);
        // Whip and a small link antenna on the gable end.
        m.rod(P(lx - .1f, ly + .06f, 1.9f), P(lx - .1f, ly + .06f, deck + 1.3f), .024f, galv, 10);
        m.rod(P(lx - .1f, ly + .06f, deck + 1.3f), P(lx - .1f, ly + .06f, deck + 3.2f), .011f, white, 8, .005f);
        parts.push_back(cast(std::move(plinth)));
        parts.push_back(std::move(m));
        parts.push_back(std::move(r));
    }

    // Steep ground-mounted array, so that snow slides clear of the lower edge.
    void array(std::vector<Mesh>& parts, Shop& footing, Vec3 c) {
        constexpr float w = 1.02f, l = 1.72f, tilt = .78f;
        constexpr int n = 5;
        Shop glass("Photovoltaic modules", solar), s("Array racking", rack);
        Vec3 up{0, -std::cos(tilt), std::sin(tilt)}, face = cross(X, up) * -1.f;
        if (face.z < 0) face = -face;
        Mat4 turn = Mat4::from_basis(X, cross(face, X), face, {});
        Vec3 o = c + Z * 1.28f;
        for (int i = 0; i < n; ++i) {
            Vec3 p = o + X * ((i - (n - 1) / 2.f) * (w + .025f));
            glass.box(p, {w / 2 - .012f, l / 2 - .012f, .012f}, cell, .002f, turn);
            for (float k : sides) {
                glass.box(p + X * (k * (w / 2 - .008f)), {.011f, l / 2, .02f}, galv, .003f, turn);
                glass.box(p + up * (k * (l / 2 - .008f)), {w / 2, .011f, .02f}, galv, .003f, turn);
            }
            // White backsheet shows between the cells.
            for (int k = 1; k < 6; ++k)
                glass.box(p + X * (w * (k / 6.f - .5f)) + face * .0125f, {.0016f, l / 2 - .03f, .0006f}, dull, 0,
                          turn);
            for (int k = 1; k < 10; ++k)
                glass.box(p + up * (l * (k / 10.f - .5f)) + face * .0125f, {w / 2 - .03f, .0016f, .0006f}, dull, 0,
                          turn);
            glass.box(p + up * (.36f * l) - face * .03f, {.07f, .05f, .018f}, dark, .004f, turn);
        }
        float half = n * (w + .025f) / 2;
        for (float k : {-.3f, .3f})
            s.bar(o - X * half + up * (k * l) - face * .05f, o + X * half + up * (k * l) - face * .05f, face, .045f,
                  .06f, galv);
        for (float x : {-.72f, 0.f, .72f}) {
            Vec3 p = o + X * (x * half) - face * .1f, hi = p + up * (.42f * l), lo = p - up * (.42f * l);
            s.bar(lo, hi, face, .06f, .05f, galv);
            s.rod({hi.x, hi.y + .12f, -.2f}, hi - up * .15f, .038f, galv, 12);
            s.rod({lo.x, lo.y - .1f, -.2f}, lo + up * .12f, .038f, galv, 12);
            s.rod({hi.x, hi.y + .12f, .15f}, lo + up * .2f, .02f, galv, 8);
            footing.rod({hi.x, hi.y + .12f, -.7f}, {hi.x, hi.y + .12f, .06f}, .17f, cement, 20);
            footing.rod({lo.x, lo.y - .1f, -.7f}, {lo.x, lo.y - .1f, .06f}, .17f, cement, 20);
        }
        s.box(o + X * (.72f * half) - face * .1f + Vec3{.1f, -.25f, -.35f}, {.13f, .08f, .18f}, tan, .01f);
        s.pipe({o + X * (.72f * half) + Vec3{.1f, -.33f, -.8f}, o + X * (.72f * half) + Vec3{.1f, -.33f, -1.35f}},
               .02f, galv);
        parts.push_back(std::move(glass));
        parts.push_back(std::move(s));
    }

    void propane(std::vector<Mesh>& parts, Shop& footing, Vec3 c, float yaw) {
        Shop t("Propane tank", tank);
        constexpr float R = .48f, half = 1.18f, axis = .95f;
        Mat4 xf = Mat4::translation(Z * axis) * Mat4::rotation_y(kHalfPi);
        std::vector<Vec2> shape;
        for (int i = 0; i <= 8; ++i)
            shape.push_back({R * std::sin(kHalfPi * i / 8), -half - .36f * std::cos(kHalfPi * i / 8)});
        for (int i = 8; i >= 0; --i)
            shape.push_back({R * std::sin(kHalfPi * i / 8), half + .36f * std::cos(kHalfPi * i / 8)});
        t.lathe(xf, shape, white, 40);
        for (float z : {-half, 0.f, half}) t.lathe(xf, {{R, z - .012f}, {R + .004f, z}, {R, z + .012f}}, white, 40);
        for (float s : sides) {
            t.box({s * .8f, 0, .42f}, {.06f, .32f, .2f}, white, .008f);
            t.box({s * .8f, 0, .235f}, {.09f, .36f, .012f}, white, .003f);
            t.pipe({{s * .95f, -.03f, axis + R - .02f},
                    {s * .95f, -.03f, axis + R + .07f},
                    {s * .95f, .06f, axis + R + .07f},
                    {s * .95f, .06f, axis + R - .02f}},
                   .012f, white, .03f, 8);
        }
        t.lathe(Mat4::translation({0, 0, axis + R - .03f}),
                {{.17f, 0}, {.17f, .14f}, {.15f, .2f}, {.08f, .235f}, {0, .24f}}, white, 28);
        t.rod({.32f, 0, axis + R - .02f}, {.32f, 0, axis + R + .12f}, .028f, copper, 10);
        t.lathe(Mat4::translation({.5f, 0, axis + R + .06f}),
                {{.02f, -.1f}, {.03f, -.03f}, {.075f, -.02f}, {.075f, .03f}, {0, .04f}}, tan, 18);
        t.pipe({{.17f, 0, axis + R + .06f},
                {.62f, 0, axis + R + .06f},
                {.62f, .55f, axis + R + .02f},
                {.62f, .58f, -.15f}},
               .011f, copper, .1f);
        Shop placed("Propane tank", tank);
        placed.add(t, at(c, yaw));
        parts.push_back(std::move(placed));
        for (float s : sides)
            footing.box(c + radial(yaw) * (s * .8f) + Z * .02f, {.16f, .5f, .2f}, cement, .02f,
                        Mat4::rotation_z(yaw));
    }

    void boulders(const Rect& pad) {
        uint32_t kinds[7];
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("form", i));
            float sy = r.range(.62f, .95f), sz = r.range(.48f, .78f);
            RockOptions o;
            o.subdivisions = i < 4 ? 4 : 3;
            o.fracture_planes = 13;
            o.fracture_strength = .38f;
            o.ridge_strength = .16f;
            o.micro_roughness = .05f;
            o.material = granite;
            o.part = boulder;
            Prototype p;
            p.name = "Frost-shattered granite";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("boulder", i), {1, sy, sz}, o));
            kinds[i] = prototype(std::move(p));
        }
        auto put = [&](Rng& r, Vec3 p, float size, int kind) {
            float spin = r.uniform() * kTwoPi, tip = r.range(-.22f, .22f), tone = r.range(.72f, 1.1f),
                  sink = r.range(.12f, .3f);
            p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed) - sink * size * .4f;
            place(kinds[kind], at(p, spin) * Mat4::rotation_x(tip) * Mat4::scale(size), tone);
        };
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("talus", i));
            Vec2 q = r.disk();
            Vec3 p{q.x * 34, q.y * 34, 0};
            float grade = r.uniform(), size = .07f + 1.5f * std::pow(grade, 7.f), drift = fbm(p * .13f + offset, 3);
            int kind = r.range_int(0, 6);
            if (pad.edge(p) < .25f + size || (std::abs(p.x - .2f) < 2.1f + size && p.y > 0) ||
                !r.chance(saturate(.45f + 1.6f * drift)))
                continue;
            put(r, p, size, kind);
        }
        // Blasted spoil pushed to the rim of the bench.
        for (int i = 0; i < 190; ++i) {
            Rng r(seed.child("rim", i));
            float t = r.uniform() * 4, along_side = r.range(-1, 1), spread_out = r.range(.05f, 1.1f),
                  grade = r.uniform();
            int side = int(t), kind = r.range_int(0, 6);
            float size = .13f + .55f * grade * grade * grade;
            Vec3 mid{(pad.x0 + pad.x1) / 2, (pad.y0 + pad.y1) / 2, 0};
            float ex = (pad.x1 - pad.x0) / 2, ey = (pad.y1 - pad.y0) / 2;
            Vec3 p =
                mid + (side < 2 ? Vec3{(side ? 1 : -1) * (ex + spread_out + .4f * size), along_side * ey, 0}
                                : Vec3{along_side * ex, (side == 2 ? 1 : -1) * (ey + spread_out + .4f * size), 0});
            if (std::abs(p.x - .2f) < 2.2f && p.y > 0) continue;
            put(r, p, size, kind);
        }
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.ground_material = mat_id(B::SierraGranite);
        hint.accent_material = mat_id(B::GravelRoad);
        hint.slope_deg = 1.5f;
        hint.relief_amplitude = .4f;
        hint.patch_radius = 58;
        hint.accent_radius = 17;
        hint.scatter_grass = false;
        hint.preferred_target_z = .62f * h;
        hint.preferred_camera_dist = h;
        Rect pad{-6.3f, -5.4f, 6, 5.4f}, drive{-1.5f, 5, 1.9f, 15};
        grade(pad, -.03f, 3, mat_id(B::GravelRoad));
        grade(drive, -.03f, 3, mat_id(B::GravelRoad));
        auto edge = [&](Vec3 p) { return std::min(pad.edge(p), drive.edge(p) + .9f * smoothstep(9, 14.5f, p.y)); };

        std::vector<Mesh> tower, low;
        std::vector<CurveSet> lines, ground_lines;
        auto guide = wire("Elliptical waveguide", jacket, feed), mains = wire("Bridge waveguide", jacket, feed);
        lattice(tower);
        antennas(tower, guide);
        lines.push_back(std::move(guide));
        raise("Lattice tower", std::move(tower), std::move(lines), .15f);

        Shop footing("Tower footings", pier), tray("Waveguide bridge", bridge), notices("Notices", signs);
        for (int k = 0; k < 4; ++k) {
            Vec3 p = leg(k, 0);
            footing.box(p - Z * .3f, {.42f, .42f, .69f}, cement, .035f);
        }
        shelter(low);
        array(low, footing, {-3.f, 3.35f, 0});
        propane(low, footing, {-2.9f, -4.2f, 0}, .04f);
        ice_bridge(tray, mains, {house.x + lx + .12f, centre.y, 2.45f},
                   {centre.x - girth(2.6f) + .2f, centre.y, 2.55f}, .86f, 6, 1, galv);
        placard(notices, at({house.x + .33f, house.y + ly + .235f, 1.72f}), .26f, .36f, white, yellow, ink, 6);
        placard(notices, at(leg(0, 1.75f) + Vec3{-.42f, .03f, 0}), .4f, .54f, white, red, ink, 5);
        placard(notices, at({-2.9f, -4.2f + .495f, .98f}), .34f, .24f, yellow, ink, ink, 3);
        low.push_back(yard({-8.6f, -7.6f, 8.2f, 15.5f}, .17f, {.21f, .19f, .165f}, stone, rock, edge));
        low.push_back(cast(std::move(footing)));
        low.push_back(std::move(tray));
        low.push_back(std::move(notices));
        ground_lines.push_back(std::move(mains));
        raise("Relay station", std::move(low), std::move(ground_lines), .8f);

        std::vector<uint32_t> beds, tufts;
        for (int i = 0; i < 3; ++i) beds.push_back(stones(i, 190, 1, .013f, .055f, {.28f, .26f, .235f}, stone, rock));
        for (int i = 0; i < 3; ++i) tufts.push_back(sward(i, 260, .5f, .1f, grass));
        spread(beds, {-7, -6, 7, 14}, .8f, .035f, 1, [&](Vec3 p) {
            bool footed = false;
            for (int k = 0; k < 4; ++k) footed |= length(leg(k, p.z) - p) < .85f;
            return edge(p) > .1f || footed ||
                   Rect{house.x - lx, house.y - ly, house.x + lx, house.y + ly}.edge(p) < .45f;
        });
        // Sedge survives only in hollows between the blocks.
        meadow(tufts, .7f, 30, [&](Vec3 p) { return fbm(p * .42f + offset, 3) > .16f ? edge(p) : -1.f; });
        boulders(pad);
        complete();
        out.estimated_mass_kg = 9800 + 5200 + 900 + 26000;
        out.bounds = {{-4.6f, -4.4f, 0}, {5.2f, 3.8f, h + 5}};
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "microwave_relay_hut_tower";
    out.category = "structure.telecom";
    Relay(out, seed, params, env).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "microwave_relay_hut_tower", "structure.telecom",
    "Mountaintop microwave relay with a stout lattice tower, horn and drum antennas, steel shelter and solar array",
    generate_asset)
