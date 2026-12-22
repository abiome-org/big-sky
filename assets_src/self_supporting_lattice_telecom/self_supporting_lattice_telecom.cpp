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

    // Folded plate tube with flat sides, open at both ends.
    void facet(float z0, float z1, float r0, float r1, int n, Mat mat, float row = .5f) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        int rows = std::max(1, int((z1 - z0) / row));
        for (int f = 0; f < n; ++f) {
            Vec3 a = radial(kTwoPi * f / n), b = radial(kTwoPi * ((f + 1) % n) / n);
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; ++j) {
                float t = float(j) / rows, r = lerpf(r0, r1, t);
                m.positions.push_back(a * r + Z * lerpf(z0, z1, t));
                m.positions.push_back(b * r + Z * lerpf(z0, z1, t));
                if (j == rows) continue;
                uint32_t q = k + 2 * j;
                m.indices.insert(m.indices.end(), {q, q + 1, q + 3, q, q + 3, q + 2});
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

// Counterclockwise rounded rectangle centred on `c`.
std::vector<Vec2> rounded(Vec2 c, float hx, float hy, float r, int steps = 4) {
    std::vector<Vec2> p;
    for (int k = 0; k < 4; ++k) {
        Vec2 corner{c.x + (k == 0 || k == 3 ? 1 : -1) * (hx - r), c.y + (k < 2 ? 1 : -1) * (hy - r)};
        for (int i = 0; i <= steps; ++i) {
            Vec3 e = radial(kHalfPi * (k + float(i) / steps));
            p.push_back({corner.x + e.x * r, corner.y + e.y * r});
        }
    }
    return p;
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

    // Woven panel one bay wide in local X and Z. Neighbouring wires turn in opposite phase.
    uint32_t chainlink(Mat mat, PartId part, float w, float h, float cell = .06f) {
        Prototype p;
        p.name = "Chain-link fabric";
        CurveSet c;
        c.material = mat;
        c.part = part;
        int wires = int(w / cell), turns = int(h / cell) * 2;
        float pitch = w / wires;
        for (int i = 0; i < wires; ++i) {
            std::vector<Vec3> path;
            for (int j = 0; j <= turns; ++j) {
                float side = (i + j) % 2 ? 1.f : -1.f;
                path.push_back({(i + .5f) * pitch + .5f * pitch * side, .003f * side, h * j / turns});
            }
            c.add_strand(path, std::vector<float>(path.size(), .0018f));
        }
        p.curves.push_back(std::move(c));
        return prototype(std::move(p));
    }

    struct Fence {
        Mat pipe, cement;
        uint32_t fabric;
        float bay, height;
        bool barbed;
    };

    // One straight run with its end post at `a`. The next run supplies the post at `b`.
    void run(Shop& m, Shop& footing, CurveSet& barbs, const Fence& f, Vec3 a, Vec3 b, Vec3 away) {
        Vec3 d = normalize(b - a);
        float len = length(b - a);
        int bays = std::max(1, int(std::round(len / f.bay)));
        for (int i = 0; i < bays; ++i) {
            Rng r(seed.child("post", uint64_t(std::abs(a.x * 131 + a.y * 977) * 10)).child(i));
            Vec3 p = a + d * (len * i / bays);
            float lean = r.range(-.012f, .012f) * (1 + 5 * env.wind_damage), out_lean = r.range(-.012f, .012f);
            Vec3 tip = p + Z * (f.height + .04f) + away * out_lean + d * lean;
            m.rod(p - Z * .2f, tip, i ? .026f : .038f, f.pipe, 10);
            m.lathe(Mat4::translation(tip), {{i ? .031f : .043f, -.03f}, {i ? .03f : .042f, .01f}, {0, .035f}},
                    f.pipe, 10);
            footing.rod(p - Z * .6f, p + Z * .045f, .13f, f.cement, 14);
            if (f.barbed) m.rod(tip, tip + (away + Z) * .23f, .011f, f.pipe, 6);
            place(f.fabric, Mat4::from_basis(d * (len / bays / f.bay), cross(Z, d), Z, p + away * .03f + Z * .06f));
        }
        m.rod(a + Z * f.height, b + Z * f.height, .021f, f.pipe, 8);
        m.rod(a + Z * .08f, b + Z * .08f, .004f, f.pipe, 5);
        for (int k = 1; f.barbed && k <= 3; ++k) {
            Vec3 lift = (away + Z) * (.075f * k) + Z * (f.height + .04f);
            std::vector<Vec3> path;
            for (int i = 0; i <= 4 * bays; ++i)
                path.push_back(a + lift + d * (len * i / (4 * bays)) - Z * (i % 4 ? .012f : 0));
            barbs.add_strand(path, std::vector<float>(path.size(), .0032f));
            for (int i = 0; i < int(len / .13f); ++i) {
                Vec3 q = a + lift + d * (.13f * i);
                barbs.add_strand({q - Z * .02f, q + Z * .02f}, {.0018f, .0018f});
            }
        }
    }

    // Double swing gate between two posts, each leaf ajar by its own angle.
    void gate(Shop& m, const Fence& f, Vec3 a, Vec3 b, Vec3 away, float ajar) {
        Vec3 d = normalize(b - a);
        float leaf = .5f * length(b - a) - .05f, h = f.height - .1f;
        for (float s : sides) {
            Vec3 hinge = s < 0 ? a : b;
            float swing = ajar * (s < 0 ? 1.f : .25f);
            Vec3 u = normalize(d * (-s * std::cos(swing)) - away * std::sin(swing));
            Vec3 o = hinge + u * .06f + Z * .1f;
            m.rod(hinge - Z * .2f, hinge + Z * (f.height + .3f), .05f, f.pipe, 12);
            m.pipe({o, o + u * leaf, o + u * leaf + Z * h, o + Z * h, o + Z * .001f}, .022f, f.pipe, .05f);
            m.rod(o + Z * (.5f * h), o + u * leaf + Z * (.5f * h), .018f, f.pipe, 8);
            for (float z : {.25f, 1.7f}) m.rod(o + Z * z - u * .1f, o + Z * z + u * .02f, .024f, f.pipe, 8);
            place(f.fabric, Mat4::from_basis(u * (leaf / f.bay), cross(Z, u), Z * (h / f.height), o));
            if (s > 0) m.rod(o + u * leaf - Z * .09f, o + u * leaf + Z * .9f, .009f, f.pipe, 6);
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

    struct Radio {
        Mat radome, grey, zinc, dark;
        PartId panel, unit;
        uint32_t tall = 0, broad = 0, active = 0, rru = 0;
    } radio;

    // Sector panels face local +X from a vertical mounting pipe at the origin.
    uint32_t panel(const char* name, float w, float d, float h, int ports, bool fins) {
        Shop m(name, radio.panel);
        float x = .16f + .5f * d;
        m.prism(Mat4::translation(Z * (-.5f * h)), rounded({x, 0}, .5f * d, .5f * w, std::min(.4f * d, .06f)), {x, 0},
                h, radio.radome);
        for (float s : sides) {
            m.prism(Mat4::translation(Z * (s * .5f * h - .012f)),
                    rounded({x, 0}, .5f * d + .004f, .5f * w + .004f, .05f), {x, 0}, .024f, radio.grey);
            float z = s * (.5f * h - .2f);
            m.box({.085f, 0, z}, {.075f, .045f, .03f}, radio.zinc);
            m.box({-.02f, 0, z}, {.05f, .07f, .035f}, radio.zinc, .01f);
            for (float t : sides) m.rod({-.09f, t * .052f, z}, {.09f, t * .052f, z}, .007f, radio.zinc, 6);
        }
        for (int i = 0; i < ports; ++i) {
            Vec3 p{x + (i % 2 ? .03f : -.03f), w * (.7f * (i + .5f) / ports - .35f), -.5f * h - .012f};
            m.rod(p - Z * .05f, p, .014f, radio.dark, 8);
        }
        if (fins)
            for (int i = 0; i < 13; ++i)
                m.box({.135f, w * (.86f * i / 12 - .43f), 0}, {.035f, .004f, .42f * h}, radio.grey, .001f);
        return prototype(std::move(m));
    }

    uint32_t remote_unit() {
        Shop m("Remote radio unit", radio.unit);
        m.box({-.17f, 0, 0}, {.05f, .155f, .23f}, radio.grey, .012f);
        for (int i = 0; i < 12; ++i) m.box({-.25f, .024f * i - .132f, 0}, {.034f, .0035f, .215f}, radio.grey, .001f);
        m.box({-.07f, 0, 0}, {.055f, .06f, .12f}, radio.zinc);
        m.pipe({{-.2f, -.07f, .22f}, {-.2f, -.07f, .28f}, {-.2f, .07f, .28f}, {-.2f, .07f, .22f}}, .008f, radio.dark,
               .03f, 6);
        for (int i = 0; i < 5; ++i)
            m.rod({-.17f, .05f * i - .1f, -.28f}, {-.17f, .05f * i - .1f, -.22f}, .012f, radio.dark, 8);
        return prototype(std::move(m));
    }

    void equip() {
        radio.tall = panel("Multiband sector panel", .39f, .17f, 2.05f, 8, false);
        radio.broad = panel("Low band panel", .5f, .2f, 1.75f, 10, false);
        radio.active = panel("Massive MIMO active antenna", .44f, .13f, .95f, 3, true);
        radio.rru = remote_unit();
    }

    // Horizontal pipe frame with mounting pipes, antennas and remote radios. `mid`
    // is the centre of the frame and `phi` the azimuth it serves.
    void sector(Shop& steel, CurveSet& jumpers, Vec3 mid, float phi, float half, int count, int tier, Vec3 riser) {
        Vec3 e = radial(phi), t = cross(Z, e);
        for (float z : {-.6f, .5f}) steel.rod(mid - t * half + Z * z, mid + t * half + Z * z, .037f, radio.zinc, 10);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("mount", uint64_t(tier))
                      .child("sector", uint64_t(std::lround(phi * 100) + 1000))
                      .child(i));
            float slot = 2 * (half - .22f) * (count > 1 ? float(i) / (count - 1) - .5f : 0);
            float yaw = phi + r.range(-.05f, .05f) + r.range(-.4f, .4f) * env.wind_damage, tilt = r.range(.02f, .09f);
            float shade = r.range(.86f, 1.04f);
            Vec3 p = mid + t * slot + e * .085f;
            steel.rod(p - Z * 1.05f, p + Z * 1.12f, .03f, radio.zinc, 10);
            for (float z : {-.6f, .5f})
                steel.box(p - e * .04f + Z * z, {.055f, .06f, .05f}, radio.zinc, .006f, Mat4::rotation_z(phi));
            int kind = (i + tier) % 4;
            uint32_t type = kind == 2 ? radio.active : kind == 1 ? radio.broad : radio.tall;
            float h = kind == 2 ? .475f : kind == 1 ? .875f : 1.025f, lift = kind == 2 ? .45f : .06f;
            place(type, at(p + Z * lift, yaw) * Mat4::rotation_y(tilt), shade);
            int radios = kind == 2 ? 1 : 2;
            for (int k = 0; k < radios; ++k) {
                float z = kind == 2 ? -.5f : .42f - .72f * k;
                Vec3 box = p + Z * z;
                place(radio.rru, at(box, phi), r.range(.85f, 1.05f));
                for (int c = 0; c < 4; ++c) {
                    float w = .05f * c - .1f, sag = r.range(.14f, .34f), sway = r.range(-.06f, .06f);
                    Vec3 port = p + e * .25f + t * (w * 1.6f) + Z * (lift - h - .06f);
                    Vec3 low = Z * (std::min(port.z, box.z - .28f) - sag - mid.z);
                    Vec3 base = mid + t * slot;
                    Vec3 in = base + e * .02f + t * (w + sway), back = base - e * .1f + t * w;
                    jumpers.add_strand({port, port - Z * .1f, in + e * .12f + low, back + low,
                                        box - e * .17f + t * w - Z * .42f, box - e * .17f + t * w - Z * .27f},
                                       std::vector<float>(6, .0075f), r.range(-.5f, .5f));
                }
            }
            // Fibre and power tail from the radios back to the riser.
            Vec3 tail = mid + t * slot - e * .05f - Z * .62f;
            Vec3 mouth = riser + t * (.04f * (i - .5f * count));
            jumpers.add_strand(
                {tail + Z * .3f, tail, lerp(tail, mouth, .35f) - Z * r.range(.03f, .1f),
                 lerp(tail, mouth, .7f) - Z * r.range(.02f, .08f), mouth, mouth - (tail - mouth) * .1f},
                std::vector<float>(6, .013f), r.range(-.5f, .5f));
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

    struct Shelter {
        float l, w, h;
        Mat wall, trim, door, steel, shell, dark, lamp, copper;
    };

    // Precast equipment building. The door faces local +Y, the air conditioners
    // hang on the -X end and the cable entry opens on the +X end.
    void shelter(std::vector<Mesh>& parts, const Mat4& xf, const Shelter& s, PartId part) {
        constexpr float sill = .16f;
        float hx = s.l / 2, hy = s.w / 2, top = sill + s.h;
        Shop slab("Foundation slab", part), m("Equipment shelter", part), roof("Roof slab", part);
        slab.box({0, 0, -.12f}, {hx + .22f, hy + .22f, .28f}, s.trim, .02f);
        slab.box({-.25f * s.l, hy + .75f, -.1f}, {.7f, .55f, .2f}, s.trim, .015f);
        m.box({0, 0, sill + s.h / 2}, {hx, hy, s.h / 2}, s.wall, .02f);
        // Smooth cast margins frame the exposed aggregate fields.
        for (float a : sides) {
            for (float b : sides)
                m.box({a * (hx - .07f), b * (hy - .07f), sill + s.h / 2}, {.085f, .085f, s.h / 2 - .01f}, s.trim,
                      .015f);
            m.box({0, a * (hy - .05f), sill + .1f}, {hx - .02f, .064f, .1f}, s.trim, .01f);
            m.box({a * (hx - .05f), 0, sill + .1f}, {.064f, hy - .02f, .1f}, s.trim, .01f);
            m.box({0, a * (hy - .05f), top - .09f}, {hx - .02f, .064f, .09f}, s.trim, .01f);
            m.box({a * (hx - .05f), 0, top - .09f}, {.064f, hy - .02f, .09f}, s.trim, .01f);
            m.bar({hx * .28f, a * (hy + .002f), sill + .2f}, {hx * .28f, a * (hy + .002f), top - .18f}, Y, .02f,
                  .012f, s.dark, 0);
        }
        // Roof slab, crowned towards the ridge with a drip edge and lifting sockets.
        for (float a : sides)
            roof.box({0, a * (hy / 2 + .05f), top + .09f}, {hx + .1f, hy / 2 + .055f, .075f}, s.trim, .015f,
                     Mat4::rotation_x(-a * .035f));
        for (float a : sides)
            for (float b : sides) {
                m.rod({a * hx * .7f, b * hy * .6f, top + .15f}, {a * hx * .7f, b * hy * .6f, top + .182f}, .05f,
                      s.steel, 14);
                m.pipe({{a * hx * .7f - .04f, b * hy * .6f, top + .17f},
                        {a * hx * .7f - .04f, b * hy * .6f, top + .25f},
                        {a * hx * .7f + .04f, b * hy * .6f, top + .25f},
                        {a * hx * .7f + .04f, b * hy * .6f, top + .17f}},
                       .01f, s.steel, .035f, 6);
            }
        // Steel door in a pressed frame under a rain hood.
        float dx = -.25f * s.l, dh = 2.1f;
        m.box({dx, hy + .004f, sill + dh / 2 + .02f}, {.48f, .02f, dh / 2}, s.door, .004f);
        for (float a : sides)
            m.box({dx + a * .52f, hy + .02f, sill + dh / 2 + .02f}, {.045f, .035f, dh / 2 + .05f}, s.steel, .005f);
        m.box({dx, hy + .02f, sill + dh + .07f}, {.565f, .035f, .045f}, s.steel, .005f);
        m.box({dx, hy + .2f, sill + dh + .2f}, {.62f, .2f, .012f}, s.steel, .004f, Mat4::rotation_x(-.22f));
        m.box({dx, hy + .03f, sill + .02f}, {.56f, .07f, .015f}, s.steel, .004f);
        for (float z : {.3f, 1.1f, 1.9f})
            m.rod({dx - .475f, hy + .035f, sill + z}, {dx - .475f, hy + .035f, sill + z + .12f}, .012f, s.steel, 8);
        m.pipe({{dx + .38f, hy + .02f, sill + 1.02f},
                {dx + .38f, hy + .08f, sill + 1.02f},
                {dx + .26f, hy + .08f, sill + 1.02f}},
               .011f, s.steel, .02f);
        m.box({dx + .38f, hy + .03f, sill + 1.17f}, {.03f, .012f, .05f}, s.steel, .004f);
        m.box({dx + .82f, hy + .07f, sill + 2.12f}, {.1f, .07f, .07f}, s.dark, .012f);
        m.box({dx + .82f, hy + .1f, sill + 2.045f}, {.085f, .05f, .012f}, s.lamp, .004f);
        // Service entrance: meter, disconnect and conduits down into the slab.
        float ex = .24f * s.l;
        m.box({ex, hy + .08f, sill + 1.5f}, {.17f, .08f, .3f}, s.steel, .01f);
        m.lathe(Mat4::translation({ex, hy + .16f, sill + 1.6f}) * Mat4::rotation_x(-kHalfPi),
                {{.09f, 0}, {.09f, .05f}, {.07f, .09f}, {0, .1f}}, s.lamp, 18);
        m.box({ex + .45f, hy + .07f, sill + 1.35f}, {.15f, .07f, .4f}, s.shell, .01f);
        for (float a : {ex, ex + .4f, ex + .5f})
            m.pipe({{a, hy + .06f, -.1f}, {a, hy + .06f, sill + 1.1f}}, .024f, s.steel);
        // Bulkhead plate with boots, and the copper bar that bonds the shields.
        m.box({hx + .01f, 0, sill + 2.32f}, {.02f, .42f, .3f}, s.steel, .006f);
        for (int i = 0; i < 12; ++i) {
            Vec3 p{hx + .02f, .2f * (i % 4) - .3f, sill + 2.15f + .17f * (i / 4)};
            m.rod(p, p + X * .06f, .065f, s.dark, 16, .05f);
        }
        m.box({hx + .04f, 0, sill + 1.88f}, {.006f, .3f, .05f}, s.copper, .002f);
        for (float a : sides)
            m.pipe({{hx + .045f, a * .22f, sill + 1.88f}, {hx + .045f, a * .22f, .3f}, {hx + .3f, a * .3f, -.15f}},
                   .008f, s.copper, .1f, 6);
        for (float a : sides)
            hvac(m, xf_end(hx, a * std::min(.56f, hy - .6f), sill + .35f), s.shell, s.dark, s.steel);
        parts.push_back(cast(turned(slab, xf)));
        parts.push_back(turned(m, xf));
        parts.push_back(cast(turned(roof, xf), {.3f, .286f, .255f}));
    }

    static Mat4 xf_end(float hx, float y, float z) { return at({-hx, y, z}, kHalfPi); }

    static Shop turned(const Shop& m, const Mat4& xf) {
        Shop r(m.name.c_str(), m.default_part);
        r.add(m, xf);
        return r;
    }

    // Sound-attenuated diesel set over a sub-base tank, long axis on local X.
    void generator(Shop& m, const Mat4& xf, Mat shell, Mat dark, Mat steel) {
        Shop g("set", m.default_part);
        constexpr float l = 1.22f, w = .5f;
        g.box({0, 0, .28f}, {l + .05f, w + .03f, .2f}, dark, .01f);
        g.box({0, 0, 1.1f}, {l, w, .62f}, shell, .03f);
        g.box({0, 0, 1.735f}, {l + .025f, w + .025f, .02f}, shell, .01f);
        for (float s : sides) {
            for (int i = 0; i < 3; ++i) {
                float x = (i - 1) * .78f;
                g.box({x, s * (w + .004f), 1.1f}, {.365f, .012f, .54f}, shell, .006f);
                g.box({x + .3f, s * (w + .024f), 1.1f}, {.018f, .012f, .06f}, dark, .003f);
                for (float z : {.72f, 1.48f})
                    g.rod({x - .36f, s * (w + .02f), z}, {x - .36f, s * (w + .02f), z + .08f}, .011f, dark, 8);
            }
            g.box({s * (l + .002f), 0, 1.1f}, {.006f, .42f, .48f}, dark, 0);
            for (int i = 0; i < 15; ++i)
                g.box({s * (l + .02f), 0, .66f + .063f * i}, {.018f, .43f, .005f}, shell, .001f,
                      Mat4::rotation_y(s * .65f));
        }
        g.pipe({{.7f, .1f, 1.7f}, {.7f, .1f, 2.02f}, {.92f, .1f, 2.06f}}, .045f, steel, .1f, 14);
        g.lathe(Mat4::translation({-.7f, -.2f, 1.75f}), {{.07f, 0}, {.07f, .05f}, {.05f, .08f}, {0, .085f}}, dark,
                16);
        g.rod({-1.05f, .3f, .48f}, {-1.05f, .3f, 2.1f}, .02f, steel, 8);
        m.add(g, xf);
    }
};
struct Lattice : Site {
    PartId legs = out.register_part("Tubular legs", "tower.leg");
    PartId bracing = out.register_part("Angle bracing", "tower.lattice");
    PartId joint = out.register_part("Flanges, gussets and bolts", "tower.joint");
    PartId access = out.register_part("Climbing ladder and rest deck", "tower.access");
    PartId frames = out.register_part("Sector frames", "tower.platform");
    PartId antenna = out.register_part("Sector antennas", "telecom.antenna");
    PartId unit = out.register_part("Remote radio units", "telecom.radio");
    PartId dishes = out.register_part("Shrouded microwave dishes", "telecom.dish");
    PartId feed = out.register_part("Waveguide and coax", "telecom.cable");
    PartId ladder = out.register_part("Waveguide ladder and ice bridge", "telecom.cable_tray");
    PartId beacon = out.register_part("Obstruction light and air terminals", "tower.light");
    PartId hut = out.register_part("Equipment shelter", "building.shelter");
    PartId genset = out.register_part("Standby generator", "utility.generator");
    PartId tank = out.register_part("Propane tank", "utility.tank");
    PartId fence = out.register_part("Chain-link fence", "structure.fence");
    PartId signs = out.register_part("Notices", "structure.sign");
    PartId pier = out.register_part("Concrete piers", "structure.foundation");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Verge grass", "vegetation.grass");

    float h, foot, top, knee;
    Mat galv, tube, dull, pipe, radome, cover, grey, dark, jacket, copper, cement, stone, aggregate, cream, door,
        beige, olive, white, yellow, red, ink, lamp;
    uint32_t bolt;
    std::vector<float> level;

    static constexpr Vec3 centre{1.5f, -.6f, 0};
    static constexpr float hx = 6.2f, hy = 5.6f, seat = .5f;
    static constexpr float gate_x = -1.2f, gate_w = 3.7f;

    Lattice(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 36), 20, 60);
        foot = clampf(params.get_float("base_width", .122f * h), 2.2f, 7) / std::sqrt(3.f);
        top = clampf(params.get_float("top_width", 1.25f), .8f, 2.5f) / std::sqrt(3.f);
        knee = .84f * h;
        float fade = env.age * env.weathering;
        tube = zinc("leg_galvanizing", .37f - .1f * fade, .48f, .45f);
        galv = zinc("bracing_galvanizing", .34f - .07f * fade, .5f, .48f);
        dull = zinc("forged_fittings", .2f, .52f, .5f);
        pipe = zinc("fence_pipe", .34f - .08f * fade, .5f, .45f);
        radome = paint("antenna_radome", Vec3{.62f, .63f, .62f} * (1 - .12f * fade), .62f, .42f);
        cover = finish("dish_radome_fabric", B::DefaultNeutral, {.56f, .57f, .56f}, .57f, .62f);
        grey = paint("radio_housing", {.4f, .42f, .43f}, .43f, .5f);
        dark = finish("black_polymer", B::DefaultNeutral, {.02f, .02f, .021f}, .035f, .55f);
        jacket = finish("coax_jacket", B::DefaultNeutral, {.019f, .019f, .02f}, .04f, .48f);
        copper = zinc("tinned_copper", .3f, .45f, .6f);
        cement = finish("cast_footing", B::LimeMortar, {.262f, .249f, .222f}, .29f, .86f, .18f);
        stone = finish("washed_crushed_stone", B::GravelRoad, {.27f, .25f, .22f}, .32f, .88f, .3f);
        aggregate = finish("grey_aggregate_panel", B::GravelRoad, {.235f, .22f, .19f}, .28f, .94f, .55f);
        auto pebbled = out.custom_materials.get(aggregate);
        pebbled.bump_scale = 85;
        out.custom_materials.set_material(pebbled);
        cream = finish("smooth_cast_trim", B::LimeMortar, {.3f, .285f, .25f}, .33f, .84f, .12f);
        door = paint("shelter_door_enamel", {.052f, .083f, .068f}, .16f, .42f);
        beige = paint("condenser_enamel", {.45f, .43f, .37f}, .5f, .45f);
        olive = paint("generator_enamel", {.075f, .11f, .085f}, .17f, .42f);
        white = paint("sign_white", {.64f, .64f, .6f}, .66f, .4f);
        yellow = paint("sign_yellow", {.6f, .4f, .02f}, .6f, .4f);
        red = paint("beacon_lens", {.4f, .014f, .011f}, .48f, .2f, .4f);
        ink = finish("sign_ink", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        lamp = paint("lamp_lens", {.5f, .5f, .46f}, .5f, .15f, .4f);
        bolt = hexbolt(galv, joint);
        radio = {radome, grey, galv, dark, antenna, unit};
        equip();
        // Panels shorten with the face width so the braces keep a workable angle.
        std::vector<float> step;
        float total = 0;
        for (float z = seat; z < h - .3f;) {
            float s = std::max(1.35f, .98f * girth(z) * std::sqrt(3.f));
            step.push_back(s);
            total += s;
            z += s;
        }
        level.push_back(seat);
        for (float s : step) level.push_back(level.back() + s * (h - seat) / total);
    }

    float girth(float z) const { return lerpf(foot, top, saturate((z - seat) / (knee - seat))); }
    float bore(float z) const { return lerpf(.115f, .045f, saturate(z / h)) * std::sqrt(h / 36); }
    static Vec3 outward(int k) { return radial(kPi / 3 + k * kTwoPi / 3); }
    // Leg 0 points along +X, so the face between legs 1 and 2 looks at the shelter.
    Vec3 leg(int k, float z) const { return centre + radial(k * kTwoPi / 3) * girth(z) + Z * z; }

    void structure(std::vector<Mesh>& parts) {
        Shop l("Tubular legs", legs), b("Angle bracing", bracing), j("Connections", joint);
        for (size_t i = 0; i + 1 < level.size(); ++i) {
            float z0 = level[i], z1 = level[i + 1], r = bore(z0);
            float width = lerpf(.1f, .055f, z0 / h);
            bool split = i < 3;
            for (int k = 0; k < 3; ++k) {
                Vec3 a0 = leg(k, z0), a1 = leg(k, z1), b0 = leg((k + 1) % 3, z0), b1 = leg((k + 1) % 3, z1);
                Vec3 n = outward(k), across = normalize(b0 - a0), axis = normalize(a1 - a0);
                l.rod(a0, a1, r, tube, 18);
                // Flanged splice at every other panel point.
                if (i && i % 2 == 0) {
                    j.rod(a0 - axis * .025f, a0 + axis * .025f, r + .062f, galv, 24);
                    for (int q = 0; q < 6; ++q) {
                        Basis f = Basis::from_normal(axis);
                        Vec3 p = a0 + f.to_world(radial(q * kPi / 3 + .4f)) * (r + .036f);
                        j.rod(p - axis * .06f, p + axis * .06f, .011f, dull, 6);
                        fix(bolt, p + axis * .025f, axis, 1.1f);
                    }
                }
                // Gusset tabs are welded to the leg and take each brace on one bolt pair.
                auto tab = [&](Vec3 p, Vec3 dir, float size) {
                    Vec3 c = p + dir * (r + size * .55f);
                    j.box(c, {size * .62f, .007f, size * .7f}, galv, .003f,
                          Mat4::from_basis(dir, normalize(cross(axis, dir)), normalize(cross(dir, cross(axis, dir))),
                                           {}));
                    for (float s : {.1f, .75f}) fix(bolt, p + dir * (r + size * s + .03f) + n * .012f, n, .9f);
                };
                float inset = r * .9f;
                Vec3 e0 = a0 + across * inset, e1 = a1 + across * inset, g0 = b0 - across * inset,
                     g1 = b1 - across * inset;
                tab(a0, across, split ? .17f : .11f);
                tab(b0, -across, split ? .17f : .11f);
                b.angle(e1, g1, n, width * .9f, galv);
                if (split) {
                    // K panel: diagonals meet at the middle of the upper strut with redundants.
                    Vec3 apex = (e1 + g1) * .5f;
                    b.angle(e0, apex, n, width * 1.15f, galv);
                    b.angle(g0, apex, n, width * 1.15f, galv);
                    for (float t : {.36f, .7f}) {
                        b.angle(lerp(e0, apex, t), lerp(e0, e1, t), n, width * .55f, galv);
                        b.angle(lerp(g0, apex, t), lerp(g0, g1, t), n, width * .55f, galv);
                    }
                    b.angle(lerp(e0, apex, .36f), lerp(e0, e1, .7f), n, width * .55f, galv);
                    b.angle(lerp(g0, apex, .36f), lerp(g0, g1, .7f), n, width * .55f, galv);
                    j.box(apex - Z * .03f + n * .012f, {.2f, .007f, .15f}, galv, .003f,
                          Mat4::from_basis(across, normalize(cross(cross(across, n), across)), cross(across, n), {}));
                    for (float s : {-.13f, -.05f, .05f, .13f})
                        fix(bolt, apex + across * s - Z * (.03f + .3f * std::abs(s)) + n * .022f, n);
                } else {
                    b.angle(e0, g1, n, width, galv);
                    b.angle(g0 - n * .012f, e1 - n * .012f, -n, width, galv);
                    float w0 = length(g0 - e0), w1 = length(g1 - e1);
                    fix(bolt, lerp(e0, g1, w0 / (w0 + w1)) + n * .008f, n);
                }
            }
            // Plan bracing keeps every second level from racking.
            if (i && i % 2 == 0)
                for (int k = 0; k < 3; ++k) {
                    Vec3 a = (leg(k, z0) + leg((k + 1) % 3, z0)) * .5f,
                         c = (leg((k + 1) % 3, z0) + leg((k + 2) % 3, z0)) * .5f;
                    b.angle(a, c, Z, width * .6f, galv);
                }
        }
        for (int k = 0; k < 3; ++k) {
            Vec3 p = leg(k, seat), e = radial(k * kTwoPi / 3);
            j.rod(p - Z * .05f, p - Z * .01f, .28f, galv, 28);
            for (int q = 0; q < 8; ++q) {
                Vec3 d = radial(q * kPi / 4 + .2f);
                j.rod(p + d * .22f - Z * .2f, p + d * .22f + Z * .08f, .019f, dull, 8);
                for (float z : {-.09f, -.01f})
                    j.rod(p + d * .22f + Z * z, p + d * .22f + Z * (z + .035f), .034f, galv, 6);
                if (q % 2) continue;
                Vec3 g = radial(q * kPi / 4 + .6f);
                j.prism(Mat4::from_basis(g, Z, cross(g, Z), p + g * .1f - Z * .01f - cross(g, Z) * .006f),
                        {{0, 0}, {.16f, 0}, {.03f, .24f}, {0, .24f}}, {.04f, .05f}, .012f, galv);
            }
            j.pipe(
                {p + e * .27f - Z * .03f, p + e * .42f - Z * .08f, p + e * .49f - Z * .3f, p + e * .62f - Z * .75f},
                .009f, copper, .08f, 6);
        }
        parts.insert(parts.end(), {std::move(l), std::move(b), std::move(j)});
    }

    void climbing(std::vector<Mesh>& parts, std::vector<CurveSet>& wires, CurveSet& coax) {
        // The waveguide ladder follows the shelter-side face, inside the bracing.
        Shop m("Waveguide ladder", ladder), a("Climbing ladder", access);
        constexpr int runs = 14;
        auto face = [&](float z, float u, float depth) { return centre + Vec3{-(girth(z) * .5f - depth), u, z}; };
        for (float s : sides)
            for (size_t i = 0; i + 1 < level.size(); ++i) {
                float z0 = std::max(2.4f, level[i]), z1 = level[i + 1];
                if (z1 > 2.4f) m.angle(face(z0, s * .36f, .1f), face(z1, s * .36f, .1f), X, .045f, galv);
            }
        for (float z = 2.5f; z < h - .4f; z += .92f) {
            m.bar(face(z, -.4f, .13f), face(z, .4f, .13f), X, .04f, .01f, galv);
            for (int i = 0; i < runs / 2; ++i) m.box(face(z, .1f * i - .3f, .17f), {.03f, .034f, .016f}, dull, .003f);
        }
        float stop[] = {.42f, .47f, .53f, .59f, .8f, .8f, .8f, .8f, .93f, .93f, .93f, .93f, .97f, .97f};
        for (int i = 0; i < runs; ++i) {
            std::vector<Vec3> run;
            float u = .1f * (i % 7) - .3f, depth = .17f + (i / 7) * .05f;
            for (int k = 0; k <= 24; ++k) run.push_back(face(lerpf(2.75f, stop[i] * h, k / 24.f), u, depth));
            coax.add_strand(run, std::vector<float>(run.size(), i % 3 ? .022f : .015f), .1f * (i % 5) - .2f);
        }
        // Climbing ladder with a safety rail beside leg 0, and a grated rest deck.
        auto rung = [&](float z, float u) { return centre + Vec3{girth(z) - .34f, u, z}; };
        for (float s : sides)
            for (size_t i = 0; i + 1 < level.size(); ++i)
                a.rod(rung(std::max(level[i], .6f), s * .2f), rung(level[i + 1], s * .2f), .019f, galv, 8);
        for (float z = .85f; z < h - .1f; z += .3f) a.rod(rung(z, -.2f), rung(z, .2f), .0105f, galv, 6);
        for (float z = 1.5f; z < h; z += 2.4f)
            for (float s : sides) a.rod(rung(z, s * .2f), leg(0, z), .014f, galv, 6);
        auto line = wire("Fall arrest wire", dull, access);
        line.add_strand(
            {rung(2, 0) + X * .1f, rung(.35f * h, 0) + X * .1f, rung(knee, 0) + X * .1f, rung(h, 0) + X * .1f},
            std::vector<float>(4, .006f));
        wires.push_back(std::move(line));
        size_t deck = level.size() * 11 / 20;
        for (float z : {level[deck], level.back()}) {
            float r = girth(z);
            for (float x = -.5f * r + .04f; x < r - .1f; x += .045f) {
                float w = (r - x) / std::sqrt(3.f) - .03f;
                a.bar(centre + Vec3{x, -w, z + .05f}, centre + Vec3{x, w, z + .05f}, Z, .005f, .03f, galv, 0);
            }
            for (float y = -.8f * r; y <= .8f * r; y += .11f) {
                float x1 = r - std::abs(y) * std::sqrt(3.f);
                if (x1 > -.4f * r)
                    a.rod(centre + Vec3{-.5f * r, y, z + .067f}, centre + Vec3{x1, y, z + .067f}, .004f, galv, 4);
            }
        }
        parts.push_back(std::move(m));
        parts.push_back(std::move(a));
    }

    void arrays(std::vector<Mesh>& parts, CurveSet& jumpers, CurveSet& coax) {
        Shop m("Sector frames", frames), d("Dish mounts", dishes), top_gear("Lights and terminals", beacon);
        for (int tier = 0; tier < 2; ++tier) {
            float z = (tier ? .805f : .945f) * h;
            for (int k = 0; k < 3; ++k) {
                float phi = k * kTwoPi / 3;
                Vec3 e = radial(phi), t = cross(Z, e), p = leg(k, z);
                float out_by = .72f, half = 1.5f;
                for (float dz : {-.6f, .5f}) {
                    Vec3 o = Z * dz;
                    m.box(leg(k, z + dz), {bore(z) + .035f, bore(z) + .05f, .06f}, dull, .008f,
                          Mat4::rotation_z(phi));
                    m.bar(p + o, p + e * out_by + o, Z, .07f, .07f, galv);
                    for (float s : sides)
                        m.rod(p + o + e * .05f, p + e * out_by + t * (s * .8f * half) + o, .024f, galv, 8);
                }
                m.rod(p + e * .05f - Z * .55f, p + e * out_by + Z * .45f, .02f, galv, 8);
                // Tie-back pipe to the neighbouring leg stops the frame from swinging.
                m.rod(p + e * out_by + t * half + Z * .5f, leg((k + 1) % 3, z + .5f), .022f, galv, 8);
                sector(m, jumpers, p + e * out_by, phi, half, tier ? 3 : 4, tier,
                       centre + Vec3{-.4f * girth(z), 0, z - .5f});
            }
        }
        uint32_t big = dish("Shrouded dish 2.4 m", 1.15f, radome, cover, galv, dark, dishes);
        uint32_t mid = dish("Shrouded dish 1.8 m", .88f, radome, cover, galv, dark, dishes);
        uint32_t small = dish("Shrouded dish 0.9 m", .47f, radome, cover, galv, dark, dishes);
        struct Link {
            float t;
            int leg;
            float turn;
            uint32_t kind;
            float R;
        } links[] = {{.4f, 1, -.35f, big, 1.15f},   {.475f, 0, .75f, mid, .88f}, {.57f, 2, .35f, mid, .88f},
                     {.655f, 1, -.7f, small, .47f}, {.7f, 0, -.2f, small, .47f}, {.36f, 0, .2f, small, .47f}};
        for (auto [t, k, turn, kind, R] : links) {
            float z = t * h, phi = k * kTwoPi / 3 + turn;
            Vec3 e = radial(phi), p = leg(k, z), c = p + radial(k * kTwoPi / 3) * (bore(z) + .24f);
            d.rod(c - Z * (R * .85f + .1f), c + Z * (R * .85f + .1f), .057f, galv, 14);
            for (float s : sides) {
                float y = z + s * .6f * R;
                Vec3 q = leg(k, y);
                d.box(q, {bore(z) + .03f, bore(z) + .045f, .05f}, dull, .008f, Mat4::rotation_z(k * kTwoPi / 3));
                d.bar(q, Vec3{c.x, c.y, y}, Z, .1f, .09f, galv);
            }
            place(kind, at(c, phi));
            Vec3 back = c + e * .12f, rail = centre + Vec3{-(girth(z) * .5f - .2f), .1f * k, z - 1.2f};
            coax.add_strand(
                {back, back - Z * .5f * R - e * .1f, lerp(back, rail, .5f) - Z * .45f, rail, rail - Z * .8f},
                std::vector<float>(5, .02f));
        }
        // Omni whips, air terminals and a double obstruction light above the top deck.
        for (int k = 0; k < 3; ++k) {
            Vec3 p = leg(k, h), e = radial(k * kTwoPi / 3);
            top_gear.rod(p, p + Z * 1.1f, bore(h), galv, 12);
            top_gear.rod(p + Z * 1.05f, leg((k + 1) % 3, h) + Z * 1.05f, .02f, galv, 8);
            top_gear.rod(p + Z * .55f, leg((k + 1) % 3, h) + Z * .55f, .016f, galv, 8);
            if (k == 2) continue;
            top_gear.rod(p + e * .1f + Z * .3f, p + e * .1f + Z * (k ? 3.4f : 4.1f), .026f, white, 12, .017f);
            top_gear.rod(p + e * .1f + Z * .2f, p + e * .1f + Z * .7f, .036f, dull, 12);
            for (float z : {.35f, .6f})
                top_gear.box(p + e * .05f + Z * z, {.09f, .04f, .025f}, galv, .004f,
                             Mat4::rotation_z(k * kTwoPi / 3));
        }
        Vec3 q = leg(2, h);
        top_gear.rod(q + Z * 1.1f, q + Z * 2.7f, .014f, copper, 8, .003f);
        Vec3 l = centre + Z * h;
        top_gear.rod(l + Z * .05f, l + Z * 1.15f, .035f, galv, 12);
        top_gear.box(l + Z * 1.15f, {.26f, .05f, .03f}, galv, .008f);
        for (float s : sides) {
            Mat4 xf = Mat4::translation(l + X * (s * .2f) + Z * 1.18f);
            top_gear.lathe(xf, {{.075f, 0}, {.08f, .03f}, {.07f, .05f}}, dark, 18);
            top_gear.lathe(xf, {{.064f, .05f}, {.068f, .15f}, {.048f, .22f}, {0, .24f}}, red, 18);
        }
        for (auto* s : {&m, &d, &top_gear}) parts.push_back(std::move(*s));
    }

    void propane(std::vector<Mesh>& parts, Vec3 p) {
        Shop m("Vertical propane cylinders", tank);
        for (int i = 0; i < 3; ++i) {
            Vec3 o = p + X * (.86f * i);
            m.lathe(Mat4::translation(o),
                    {{0, .08f}, {.36f, .08f}, {.38f, .14f}, {.38f, 1.08f}, {.34f, 1.22f}, {.2f, 1.31f}, {0, 1.34f}},
                    white, 32);
            m.lathe(Mat4::translation(o), {{.33f, 0}, {.34f, .12f}}, dull, 28);
            m.facet(o.z + 1.28f, o.z + 1.46f, .15f, .15f, 20, white);
            for (size_t k = m.positions.size() - 80; k < m.positions.size(); ++k) m.positions[k] += Vec3{o.x, o.y, 0};
            m.rod(o + Z * 1.32f, o + Z * 1.42f, .03f, copper, 10);
        }
        m.pipe({p + Z * 1.42f, p + Vec3{0, .3f, 1.5f}, p + Vec3{1.72f, .3f, 1.5f}, p + Vec3{1.72f, 0, 1.42f}}, .011f,
               copper, .1f);
        parts.push_back(std::move(m));
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.slope_deg = .5f;
        hint.relief_amplitude = .18f;
        hint.patch_radius = 52;
        hint.accent_radius = 11;
        hint.grass_density = 1.1f;
        hint.preferred_target_z = .7f * h;
        hint.preferred_camera_dist = h;
        Rect pad{-hx - .6f, -hy - .6f, hx + .6f, hy + .6f}, drive{gate_x - 1.7f, hy, gate_x + 1.7f, hy + 11};
        grade(pad, -.03f, 2);
        grade(drive, -.03f, 2);
        auto edge = [&](Vec3 p) {
            float crown = .5f - std::abs(p.x - gate_x) - .05f * (9 - (p.y - hy));
            float lane =
                std::max(drive.edge(p), p.y > hy + 1.5f ? crown : -1) + .9f * smoothstep(hy + 5, hy + 10.5f, p.y);
            return std::min(pad.edge(p), lane);
        };

        std::vector<Mesh> tower, low;
        std::vector<CurveSet> lines, ground_lines;
        auto jumpers = wire("Coax jumpers", jacket, feed), mains = wire("Waveguide runs", jacket, feed);
        structure(tower);
        climbing(tower, lines, mains);
        arrays(tower, jumpers, mains);
        lines.push_back(std::move(jumpers));
        lines.push_back(std::move(mains));
        raise("Lattice tower", std::move(tower), std::move(lines), .15f);

        Shop piers("Tower piers", pier), bridge("Ice bridge", ladder), set("Generator", genset),
            fencing("Fence framework", fence), notices("Notices", signs);
        for (int k = 0; k < 3; ++k) {
            Vec3 p = leg(k, 0);
            piers.lathe(Mat4::translation(p), {{0, -1.3f}, {.52f, -1.3f}, {.52f, .37f}, {.49f, .41f}, {0, .415f}},
                        cement, 44);
            piers.box(p - Z * .62f, {1.2f, 1.2f, .3f}, cement, .02f);
        }
        const Vec3 hut_at{-3.95f, -.6f, 0};
        Shelter spec{3.7f, 2.7f, 2.8f, aggregate, cream, door, galv, beige, dark, lamp, copper};
        shelter(low, at(hut_at), spec, hut);
        auto coax = wire("Main line coax", jacket, feed);
        ice_bridge(bridge, coax, {hut_at.x + 1.97f, centre.y, 2.6f},
                   {centre.x - .5f * girth(2.7f) + .15f, centre.y, 2.68f}, .8f, 14, 2, galv);
        piers.box({4.f, 3.9f, -.1f}, {1.55f, .8f, .22f}, cement, .02f);
        generator(set, at({4.f, 3.9f, .1f}), olive, dark, dull);
        piers.box({-4.6f, -4.5f, -.1f}, {1.35f, .6f, .2f}, cement, .02f);
        propane(low, {-5.46f, -4.5f, .1f});
        auto barbs = wire("Barbed wire", pipe, fence);
        barbs.type = CurveSet::CurveType::FlatLinear;
        Fence f{pipe, cement, chainlink(pipe, fence, 2.5f, 2.3f), 2.5f, 2.4f, true};
        Vec3 c[] = {{-hx, hy, 0}, {-hx, -hy, 0}, {hx, -hy, 0}, {hx, hy, 0}}, away[] = {-X, -Y, X};
        for (int i = 0; i < 3; ++i) run(fencing, piers, barbs, f, c[i], c[i + 1], away[i]);
        Vec3 g0{gate_x - gate_w / 2, hy, 0}, g1{gate_x + gate_w / 2, hy, 0};
        run(fencing, piers, barbs, f, c[3], g1, Y);
        run(fencing, piers, barbs, f, g0, c[0], Y);
        gate(fencing, f, g0, g1, Y, .1f);
        placard(notices, at({gate_x - 1.f, hy + .1f, 1.5f}), .36f, .5f, white, yellow, ink, 6);
        placard(notices, at({gate_x + .9f, hy + .1f, 1.55f}), .5f, .36f, white, red, ink, 4);
        placard(notices, at({hx + .06f, 1, 1.5f}, -kHalfPi), .36f, .5f, white, yellow, ink, 6);
        low.push_back(
            yard({-hx - 2.6f, -hy - 2.6f, hx + 2.6f, hy + 11}, .17f, {.215f, .195f, .16f}, stone, rock, edge));
        low.push_back(cast(std::move(piers)));
        for (auto* m : {&bridge, &set, &fencing, &notices}) low.push_back(std::move(*m));
        ground_lines.push_back(std::move(coax));
        ground_lines.push_back(std::move(barbs));
        raise("Fenced compound", std::move(low), std::move(ground_lines), .8f);

        std::vector<uint32_t> beds, tufts;
        for (int i = 0; i < 3; ++i) beds.push_back(stones(i, 210, 1, .012f, .038f, {.29f, .265f, .23f}, stone, rock));
        for (int i = 0; i < 4; ++i) tufts.push_back(sward(i, 420, .8f, .13f, grass));
        spread(beds, {-7.2f, -6.6f, 7.2f, hy + 10}, .8f, .035f, 1, [&](Vec3 p) {
            bool pier_top = false;
            for (int k = 0; k < 3; ++k) pier_top |= length(leg(k, p.z) - p) < .95f;
            return edge(p) > -.3f || pier_top ||
                   Rect{hut_at.x - 2.1f, hut_at.y - 1.6f, hut_at.x + 2.1f, hut_at.y + 1.6f}.edge(p) < .35f ||
                   Rect{2.45f, 3.1f, 5.55f, 4.7f}.edge(p) < .35f ||
                   Rect{-5.95f, -5.1f, -3.25f, -3.9f}.edge(p) < .35f || (p.y > hy + 2 && value_noise(p * 5) < .5f);
        });
        meadow(tufts, .64f, 42, edge);
        complete();
        out.estimated_mass_kg = 14200 + 41000 + 33000 + 2100 + 1500;
        out.bounds = {{-2.9f, -4.4f, 0}, {5.1f, 3.6f, h + 3.2f}};
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "self_supporting_lattice_telecom";
    out.category = "structure.telecom";
    Lattice(out, seed, params, env).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "self_supporting_lattice_telecom", "structure.telecom",
    "Three-legged self-supporting lattice telecom tower with microwave dishes, sector arrays and shelter compound",
    generate_asset)
