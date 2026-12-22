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
};
struct Monopine : Site {
    PartId trunk = out.register_part("Bark-clad pole", "tower.shaft");
    PartId socket = out.register_part("Branch receivers", "tower.joint");
    PartId limb = out.register_part("Fibreglass branches", "tower.artificial_branch");
    PartId needle = out.register_part("Artificial needles", "tower.artificial_foliage");
    PartId frames = out.register_part("Sector frames", "tower.platform");
    PartId antenna = out.register_part("Camouflaged sector antennas", "telecom.antenna");
    PartId unit = out.register_part("Remote radio units", "telecom.radio");
    PartId feed = out.register_part("Coax and hybrid cable", "telecom.cable");
    PartId cabinets = out.register_part("Equipment cabinets", "telecom.cabinet");
    PartId service = out.register_part("Utility rack and ice bridge", "utility.electrical");
    PartId fence = out.register_part("Vinyl-coated chain-link fence", "structure.fence");
    PartId signs = out.register_part("Notices", "structure.sign");
    PartId pier = out.register_part("Concrete foundations", "structure.foundation");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Rough lawn", "vegetation.grass");

    float h, crown, azimuth, density;
    Mat bark, bough, plastic, faded, camo, camo_metal, galv, dull, dark, jacket, copper, cement, stone, tan, vinyl,
        white, yellow, red, ink, lamp;
    uint32_t bolt, receiver;
    uint32_t spray[6];

    static constexpr Vec3 foot{.6f, -.7f, 0};
    static constexpr float half = 4.1f, gate_x = .8f, gate_w = 3.2f;

    Monopine(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 26), 15, 40);
        crown = h * clampf(params.get_float("crown_base", .29f), .15f, .6f);
        density = clampf(params.get_float("branch_density", 1), .4f, 1.6f);
        azimuth = deg_to_rad(params.get_float("azimuth_deg", 65));
        float fade = env.age * env.weathering;
        // Moulded epoxy bark carries one even brown with none of the lichen of living wood.
        auto skin = out.custom_materials.get(mat_id(B::PonderosaBarkFissure));
        skin.name = "moulded_epoxy_bark";
        skin.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.082f, .05f, .032f} * (1 + .4f * fade), .13f);
        skin.roughness = .72f;
        skin.bump_scale = 60;
        skin.bump_strength = .4f;
        skin.combustibility = .2f;
        skin.density_kg_m3 = 1500;
        bark = out.custom_materials.register_material(skin);
        bough = finish("pigmented_fibreglass", B::DarkPaintedWood, {.07f, .046f, .03f}, .13f, .55f, .1f);
        // Pigmented polyethylene lacks the chlorophyll red edge, so the canopy
        // stays dark in the near infrared beside living conifers.
        auto pe = [&](const char* name, Vec3 rgb, float nir) {
            auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleLive));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .35f, nir * .4f);
            m.roughness = .62f;
            m.coat_weight = .08f;
            m.density_kg_m3 = 950;
            return out.custom_materials.register_material(m);
        };
        plastic = pe("polyethylene_needles", lerp(Vec3{.03f, .078f, .022f}, {.046f, .092f, .036f}, fade), .17f);
        faded = pe("sun_faded_needles", {.06f, .1f, .046f}, .21f);
        camo = paint("camouflage_radome", {.036f, .066f, .03f}, .11f, .55f, .06f);
        camo_metal = paint("camouflage_hardware", {.034f, .052f, .028f}, .1f, .55f, .06f);
        galv = zinc("rack_galvanizing", .35f, .46f, .5f);
        dull = zinc("forged_fittings", .2f, .52f, .5f);
        dark = finish("black_polymer", B::DefaultNeutral, {.02f, .02f, .021f}, .035f, .55f);
        jacket = finish("coax_jacket", B::DefaultNeutral, {.019f, .019f, .02f}, .04f, .48f);
        copper = zinc("tinned_copper", .3f, .45f, .6f);
        cement = finish("cast_footing", B::LimeMortar, {.262f, .249f, .222f}, .29f, .86f, .18f);
        stone = finish("washed_crushed_stone", B::GravelRoad, {.24f, .22f, .195f}, .3f, .88f, .3f);
        tan = paint("cabinet_enamel", {.44f, .42f, .36f}, .49f, .44f);
        vinyl = finish("black_vinyl_coating", B::DefaultNeutral, {.022f, .025f, .023f}, .04f, .4f, 0, .2f);
        white = paint("sign_white", {.64f, .64f, .6f}, .66f, .4f);
        yellow = paint("sign_yellow", {.6f, .4f, .02f}, .6f, .4f);
        red = paint("sign_red", {.42f, .022f, .017f}, .48f, .4f);
        ink = finish("sign_ink", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        lamp = paint("lamp_lens", {.5f, .5f, .46f}, .5f, .15f, .4f);
        bolt = hexbolt(galv, service);
        radio = {camo, camo_metal, camo_metal, dark, antenna, unit};
        equip();
        Shop r("Branch receiver", socket);
        r.rod(X * -.06f, X * .2f, .042f, bough, 10);
        r.rod(X * .15f, X * .17f, .052f, bough, 8);
        r.rod({.11f, 0, .03f}, {.11f, 0, .06f}, .012f, dull, 6);
        receiver = prototype(std::move(r));
        for (int i = 0; i < 6; ++i) spray[i] = frond(i);
    }

    float radius(float z) const { return lerpf(.46f, .17f, saturate(z / h)) * std::sqrt(h / 26); }

    // Factory branch along +X: a tapered rod, side shoots in one plane and bottle-brush needles.
    // Unit length; variants 0-2 are full, 3-4 sparser, 5 is the upright crown tip.
    uint32_t frond(int id) {
        Prototype p;
        p.name = "Artificial bough";
        auto wood = wire("Fibreglass rods", bough, limb);
        CurveSet green, pale;
        green.material = plastic;
        pale.material = faded;
        green.part = pale.part = needle;
        Seed root = seed.child("frond", id);
        Rng g(root);
        float bow = g.range(.1f, .19f), sway = g.range(-.05f, .05f);
        auto spine = [&](float t) { return Vec3{t, sway * t * t, bow * t * t - .045f * t}; };
        std::vector<Vec3> stem;
        std::vector<float> gauge;
        for (int i = 0; i <= 7; ++i) {
            stem.push_back(spine(i / 7.f));
            gauge.push_back(lerpf(.0115f, .003f, i / 7.f));
        }
        wood.add_strand(stem, gauge);
        // Needles stand off a wire core at a constant angle, longest at mid shoot.
        auto brush = [&](Seed key, Vec3 a, Vec3 b, int count) {
            Basis f = Basis::from_normal(b - a);
            for (int i = 0; i < count; ++i) {
                Rng r(key.child(i));
                float t = (i + r.uniform()) / count, spin = r.uniform() * kTwoPi, open = r.range(.62f, 1.2f);
                float len = r.range(.052f, .083f) * (1 - .35f * t * t), droop = r.range(.02f, .22f),
                      tint = r.range(-.8f, .7f);
                Vec3 o = lerp(a, b, t), d = f.normal * std::cos(open) + f.to_world(radial(spin)) * std::sin(open);
                Vec3 tip = o + d * len - Z * (droop * len);
                auto& set = r.chance(.2f + .25f * env.age) ? pale : green;
                set.add_strand({o, lerp(o, tip, .55f) + Z * (.04f * len), tip}, {.0009f, .00085f, .0002f}, tint);
            }
        };
        bool crown_tip = id == 5;
        int pairs = crown_tip ? 9 : id < 3 ? 13 : 11;
        for (int i = 0; i < pairs; ++i)
            for (float s : sides) {
                Seed key = root.child(s > 0 ? "left" : "right", i);
                Rng r(key);
                float t = lerpf(.17f, .95f, (i + .5f * (s > 0)) / pairs);
                float reach = (crown_tip ? .2f : .33f) * (1 - .72f * t) * r.range(.9f, 1.1f) + .07f;
                float lift = r.range(-.12f, .3f), rake = r.range(.75f, 1.05f);
                Vec3 o = spine(t), roll = crown_tip ? radial(i * 2.4f + (s > 0 ? 0 : kPi)) : Vec3{s, 0, 0};
                Vec3 side = crown_tip ? Vec3{0, roll.x, roll.y} : Vec3{0, s, 0};
                Vec3 d = normalize(X * std::cos(rake) + side * std::sin(rake) + Z * lift);
                Vec3 mid = o + d * (.55f * reach) - Z * (.03f * reach), end = o + d * reach + Z * (.07f * reach);
                wood.add_strand({o, mid, end}, {.0036f, .0028f, .0016f});
                brush(key.child("inner"), lerp(o, mid, .25f), mid, int(reach * 560));
                brush(key.child("outer"), mid, end + d * .02f, int(reach * 640));
                // Tertiary tips fill the outline of the frond.
                for (float k : sides) {
                    float fork = .6f * k;
                    Vec3 e = normalize(d * std::cos(fork) + cross(Z, d) * std::sin(fork) + Z * r.range(-.1f, .35f));
                    Vec3 q = lerp(o, mid, .8f);
                    brush(key.child(k > 0 ? "a" : "b"), q, q + e * (.52f * reach), int(reach * 330));
                }
            }
        brush(root.child("leader"), spine(.6f), spine(1.03f), 230);
        p.curves.push_back(std::move(wood));
        p.curves.push_back(std::move(green));
        p.curves.push_back(std::move(pale));
        for (auto& c : p.curves) {
            auto fit = [](auto&... v) { (v.shrink_to_fit(), ...); };
            fit(c.vertices, c.indices, c.vertex_tints, c.vertex_v);
        }
        return prototype(std::move(p));
    }

    // Bark relief moulded in repeated vertical plates over the round pole.
    Mesh cladding() const {
        Mesh m;
        m.name = "Moulded bark cladding";
        m.default_material = bark;
        m.default_part = trunk;
        constexpr int n = 72;
        std::vector<float> rows;
        for (float z = .16f; z < h - .15f; z += z < crown + .6f ? .045f : .16f) rows.push_back(z);
        for (float z : rows) {
            // The same two metre mould is wrapped again and again up the pole.
            float lift = std::fmod(z, 2.f), joint = std::min(lift, 2 - lift);
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n);
                Vec3 q = Vec3{e.x * 2.6f, e.y * 2.6f, lift * 1.25f} + offset;
                Vec2 cell = worley_noise(q + Vec3(.2f * gradient_noise(q * 2.2f)));
                float plate = smoothstep(.02f, .26f, cell.y - cell.x), grain = fbm(q * 3.1f, 3);
                float relief = .021f * (plate - .6f) + .009f * grain - .012f * smoothstep(.03f, 0, joint);
                m.positions.push_back(e * (radius(z) + relief) + Z * z);
                m.uvs.push_back({float(i) / n, z});
                SurfaceAttrs a;
                a.color_jitter = clampf(1.3f * plate - .95f + 1.3f * grain, -1, 1);
                m.attrs.push_back(a);
            }
        }
        for (size_t j = 0; j + 1 < rows.size(); ++j)
            for (int i = 0; i < n; ++i) {
                uint32_t a = j * (n + 1) + i, b = a + n + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_normals(m);
        for (size_t j = 0; j < rows.size(); ++j) {
            size_t a = j * (n + 1), b = a + n;
            m.normals[a] = m.normals[b] = normalize(m.normals[a] + m.normals[b]);
        }
        geom_ops::compute_tangents(m);
        return m;
    }

    // Branches leave in evenly pitched whorls, cut to a handful of stock lengths.
    // The steps in the outline and the bare pole below give the disguise away.
    void foliage() {
        constexpr float pitch = .5f;
        int whorls = int((h - .7f - crown) / pitch);
        for (int i = 0; i < whorls; ++i) {
            float u = float(i) / (whorls - 1), z = crown + pitch * i;
            float taper = std::pow(1 - u, .7f), stock = lerpf(1.2f, 2.85f, std::ceil(taper * 5) / 5) * (h / 26);
            if (i < 2) stock *= .86f;
            int count = std::max(4, int(std::lround((u < .5f ? 7 : 6) * density)));
            for (int k = 0; k < count; ++k) {
                Seed key = seed.child("whorl", i).child("branch", k);
                Rng r(key);
                float phi = kTwoPi * (k + .5f * (i % 2)) / count + i * .13f + r.range(-.07f, .07f);
                float len = stock * r.range(.94f, 1.05f), rise = lerpf(.02f, .48f, u) + r.range(-.05f, .05f);
                float level = z + r.range(-.05f, .05f), roll = r.range(-.25f, .25f), tone = r.range(.82f, 1.12f);
                bool stray = r.chance(.45f), lost = r.chance(.012f + .02f * env.age + .5f * env.wind_damage);
                int kind = r.range_int(0, 4);
                rise -= .22f * env.snow_load;
                Vec3 o = foot + radial(phi) * (radius(level) + .02f) + Z * level;
                Mat4 xf = at(o, phi) * Mat4::rotation_y(-rise);
                place(receiver, xf);
                if (lost) continue;
                // Installers trim most of what would hang in front of a sector panel.
                for (int tier = 0; tier < 2; ++tier)
                    for (int s = 0; s < 3; ++s) {
                        float turn = std::remainder(phi - bearing(tier, s), kTwoPi);
                        if (std::abs(level + .5f - array_z(tier)) < 1.25f && std::abs(turn) < .72f && !stray)
                            len = std::min(len, .98f * reach);
                    }
                InstanceState st = exposure;
                st.instance_id = uint32_t(key.value);
                st.tint_scale = Vec3{tone * r.range(.94f, 1.06f), tone, tone};
                st.scorch = env.burn_severity * smoothstep(1, .2f, u);
                out.instances[spray[kind]].add(
                    xf * Mat4::translation(X * .12f) * Mat4::rotation_x(roll) * Mat4::scale(len), st);
            }
        }
        // Upright tuft that hides the pole cap.
        for (int k = 0; k < 7; ++k) {
            Rng r(seed.child("tip", k));
            float rise = k ? r.range(.85f, 1.15f) : 1.5f, len = k ? r.range(.95f, 1.15f) : 1.5f;
            place(spray[k ? k % 5 : 5],
                  at(foot + Z * (h - .55f), k * kTwoPi / 6) * Mat4::rotation_y(-rise) * Mat4::scale(len), .95f);
        }
    }

    static constexpr float reach = 1.38f;  // Pole axis to antenna frame
    float array_z(int tier) const { return h - 3.4f - 3.6f * tier; }
    float bearing(int tier, int k) const { return azimuth + k * kTwoPi / 3 + .5f * tier; }

    void arrays(std::vector<Mesh>& parts, CurveSet& jumpers) {
        Shop m("Sector frames", frames);
        for (int tier = 0; tier < 2; ++tier) {
            float z = array_z(tier), r = radius(z);
            for (float dz : {-.6f, .5f})
                m.lathe(
                    Mat4::translation(foot),
                    {{r, z + dz - .07f}, {r + .06f, z + dz - .07f}, {r + .06f, z + dz + .07f}, {r, z + dz + .07f}},
                    camo_metal, 28);
            for (int k = 0; k < 3; ++k) {
                float phi = bearing(tier, k);
                Vec3 e = radial(phi), t = cross(Z, e), mid = foot + e * reach + Z * z;
                for (float dz : {-.6f, .5f}) {
                    m.bar(foot + e * r + Z * (z + dz), mid + Z * dz, Z, .08f, .07f, camo_metal);
                    for (float s : sides)
                        m.rod(foot + e * (r + .05f) + Z * (z + dz), mid + t * (s * .7f) + Z * dz, .02f, camo_metal,
                              8);
                }
                sector(m, jumpers, mid, phi, 1.05f, 3, tier, foot + e * r + Z * (z - .95f));
            }
        }
        parts.push_back(std::move(m));
    }

    // Outdoor cabinet facing +Y with vented doors, a heat exchanger and a rain cap.
    void cabinet(Shop& m, Vec3 p, float w, float d, float tall, int doors) {
        m.box(p + Z * .06f, {w / 2 - .03f, d / 2 - .03f, .06f}, dark, .005f);
        m.box(p + Z * (.12f + tall / 2), {w / 2, d / 2, tall / 2}, tan, .014f);
        m.box(p + Vec3{0, .02f, .15f + tall}, {w / 2 + .04f, d / 2 + .06f, .03f}, tan, .01f);
        for (int i = 0; i < doors; ++i) {
            float dw = w / doors, x = p.x - w / 2 + dw * (i + .5f), y = p.y + d / 2;
            m.box({x, y + .012f, p.z + .12f + tall / 2}, {dw / 2 - .02f, .014f, tall / 2 - .04f}, tan, .006f);
            m.box({x, y + .05f, p.z + .12f + .62f * tall}, {.3f * dw, .035f, .26f * tall}, tan, .012f);
            for (int k = 0; k < 9; ++k)
                m.box({x, y + .088f, p.z + .12f + tall * (.44f + .045f * k)}, {.26f * dw, .004f, .006f}, dark, .001f);
            for (int k = 0; k < 7; ++k)
                m.box({x, y + .028f, p.z + .24f + .035f * k}, {.3f * dw, .004f, .007f}, dark, .001f);
            m.box({x + .4f * dw, y + .035f, p.z + .12f + .36f * tall}, {.014f, .012f, .075f}, dull, .004f);
            for (float z : {.18f, .85f})
                m.rod({x - dw / 2 + .025f, y + .025f, p.z + .12f + z * tall},
                      {x - dw / 2 + .025f, y + .025f, p.z + .22f + z * tall}, .011f, dull, 8);
        }
        for (float s : sides)
            m.rod(p + Vec3{s * .4f * w, 0, .18f + tall}, p + Vec3{s * .4f * w, 0, .235f + tall}, .018f, dull, 8);
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.slope_deg = .6f;
        hint.relief_amplitude = .15f;
        hint.patch_radius = 44;
        hint.accent_radius = 10;
        hint.grass_density = 1.3f;
        hint.preferred_target_z = .6f * h;
        hint.preferred_camera_dist = h;
        Rect pad{-half - .5f, -half - .5f, half + .5f, half + .5f},
            drive{gate_x - 1.6f, half, gate_x + 1.6f, half + 9};
        grade(pad, -.03f, 2);
        grade(drive, -.03f, 2);
        auto edge = [&](Vec3 p) {
            float crown_strip = .48f - std::abs(p.x - gate_x) - .06f * (9 - (p.y - half));
            float lane = std::max(drive.edge(p), p.y > half + 1.5f ? crown_strip : -1) +
                         .9f * smoothstep(half + 4, half + 8.5f, p.y);
            return std::min(pad.edge(p), lane);
        };

        std::vector<Mesh> tower, low;
        std::vector<CurveSet> lines, ground_lines;
        Mesh skin = cladding();
        for (auto& p : skin.positions) p += foot;
        tower.push_back(std::move(skin));
        Shop j("Base flange and ports", socket);
        float rb = radius(0) + .2f;
        j.lathe(Mat4::translation(foot), {{0, .22f}, {rb, .22f}, {rb, .27f}, {radius(0) - .05f, .27f}}, dull, 40);
        for (int i = 0; i < 16; ++i) {
            Vec3 p = foot + radial(kTwoPi * (i + .5f) / 16) * (rb - .07f);
            j.rod(p + Z * .1f, p + Z * .37f, .019f, dull, 8);
            for (float z : {.18f, .27f, .3f}) j.rod(p + Z * z, p + Z * (z + .03f), .034f, galv, 6);
        }
        for (auto [z, phi] : {std::pair{1.2f, 1.2f}, {2.55f, kPi}, {crown - .5f, 1.9f}}) {
            Vec3 e = radial(phi);
            Mat4 xf = Mat4::from_basis(cross(Z, e), Z, e, foot + e * (radius(z) - .03f) + Z * z);
            j.prism(xf, rounded({}, .15f, .26f, .13f, 6), {}, .075f, bough);
            j.prism(xf, rounded({}, .1f, .2f, .09f, 6), {}, .08f, dark);
        }
        // Step sockets climb the bare pole under the crown.
        for (int i = 0; 3 + .4f * i < crown - .3f; ++i) {
            float z = 3 + .4f * i, phi = .7f + (i % 2 ? .3f : -.3f);
            Vec3 e = radial(phi);
            j.rod(foot + e * (radius(z) - .02f) + Z * z, foot + e * (radius(z) + .19f) + Z * z, .0125f, bough, 8);
        }
        auto jumpers = wire("Coax jumpers", jacket, feed);
        arrays(tower, jumpers);
        tower.push_back(std::move(j));
        lines.push_back(std::move(jumpers));
        raise("Bark-clad pole and arrays", std::move(tower), std::move(lines), .3f);
        foliage();

        Shop slab("Foundations", pier), racks("Equipment cabinets", cabinets), utility("Utility rack", service),
            fencing("Fence framework", fence), notices("Notices", signs);
        slab.box(foot - Z * .5f, {1.05f, 1.05f, .69f}, cement, .035f);
        slab.box({-2.35f, -.9f, -.12f}, {1.05f, 2.f, .24f}, cement, .02f);
        // Cabinets line up on the slab with their doors towards the gate side.
        Shop bank("bank", cabinets);
        cabinet(bank, {-.85f, 0, 0}, .78f, .8f, 1.75f, 1);
        cabinet(bank, {.02f, 0, 0}, .78f, .8f, 1.75f, 1);
        cabinet(bank, {.98f, -.03f, 0}, .95f, .72f, 1.2f, 2);
        racks.add(bank, at({-2.45f, -.95f, .12f}, -kHalfPi));
        // Bonds from the base flange and the cabinet row drop to the buried ring.
        for (float a : {.5f, 2.6f, 4.4f}) {
            Vec3 e = radial(a);
            utility.pipe({foot + e * (rb - .02f) + Z * .25f, foot + e * 1.02f + Z * .23f, foot + e * 1.12f + Z * .1f,
                          foot + e * 1.2f - Z * .15f},
                         .009f, copper, .06f, 6);
        }
        Vec3 u{-2.4f, 2.5f, 0};
        for (float x : {-.7f, .7f}) utility.box(u + X * x + Z * .75f, {.03f, .03f, 1.15f}, galv, .003f);
        for (float z : {.75f, 1.25f, 1.7f}) utility.box(u + Y * .04f + Z * z, {.78f, .02f, .021f}, galv, .002f);
        utility.box(u + Vec3{-.42f, .16f, 1.3f}, {.2f, .1f, .4f}, tan, .01f);
        utility.box(u + Vec3{.02f, .15f, 1.35f}, {.15f, .09f, .27f}, galv, .01f);
        utility.box(u + Vec3{.46f, .16f, 1.2f}, {.2f, .1f, .34f}, tan, .01f);
        utility.lathe(Mat4::translation(u + Vec3{.02f, .24f, 1.42f}) * Mat4::rotation_x(-kHalfPi),
                      {{.088f, 0}, {.088f, .05f}, {.07f, .09f}, {0, .1f}}, lamp, 18);
        for (float x : {-.45f, .02f, .4f, .52f})
            utility.rod(u + Vec3{x, .14f, -.2f}, u + Vec3{x, .14f, 1.f}, .022f, galv, 8);
        auto coax = wire("Main line coax", jacket, feed);
        ice_bridge(utility, coax, {-2.35f, foot.y, 2.4f}, {foot.x - .55f, foot.y, 2.45f}, .56f, 9, 2, galv);
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("drop", i));
            float y = foot.y + .05f * i - .2f, bow = r.range(.05f, .16f);
            coax.add_strand({{-2.2f, y, 2.44f},
                             {-2.42f, y, 2.43f},
                             {-2.5f - bow * .3f, y + .02f, 2.2f},
                             {-2.48f, y - .03f * i, 1.98f},
                             {-2.48f, y - .03f * i, 1.8f}},
                            std::vector<float>(5, .015f));
        }
        Fence f{vinyl, cement, chainlink(vinyl, fence, 2.4f, 1.9f), 2.4f, 2, false};
        auto barbs = wire("Fence wire", vinyl, fence);
        Vec3 c[] = {{-half, half, 0}, {-half, -half, 0}, {half, -half, 0}, {half, half, 0}}, away[] = {-X, -Y, X};
        for (int i = 0; i < 3; ++i) run(fencing, slab, barbs, f, c[i], c[i + 1], away[i]);
        Vec3 g0{gate_x - gate_w / 2, half, 0}, g1{gate_x + gate_w / 2, half, 0};
        run(fencing, slab, barbs, f, c[3], g1, Y);
        run(fencing, slab, barbs, f, g0, c[0], Y);
        gate(fencing, f, g0, g1, Y, .08f);
        placard(notices, at({gate_x - .9f, half + .1f, 1.4f}), .36f, .5f, white, yellow, ink, 6);
        placard(notices, at({gate_x + .85f, half + .1f, 1.45f}), .46f, .33f, white, red, ink, 4);
        low.push_back(yard({-half - 2.4f, -half - 2.4f, half + 2.4f, half + 9.5f}, .16f, {.2f, .182f, .15f}, stone,
                           rock, edge));
        low.push_back(cast(std::move(slab)));
        for (auto* m : {&racks, &utility, &fencing, &notices}) low.push_back(std::move(*m));
        ground_lines.push_back(std::move(coax));
        raise("Equipment compound", std::move(low), std::move(ground_lines), .8f);
        for (float x : {-.14f, .14f}) fix(bolt, {gate_x - .9f + x, half + .103f, 1.62f}, Y, .4f);

        std::vector<uint32_t> beds, tufts;
        for (int i = 0; i < 3; ++i) beds.push_back(stones(i, 210, 1, .012f, .034f, {.26f, .24f, .21f}, stone, rock));
        for (int i = 0; i < 4; ++i) tufts.push_back(sward(i, 420, .8f, .1f, grass));
        spread(beds, {-half - .8f, -half - .8f, half + .8f, half + 8}, .8f, .035f, 1, [&](Vec3 p) {
            return edge(p) > -.3f || Rect{-3.4f, -2.9f, -1.3f, 1.1f}.edge(p) < .35f ||
                   Rect{foot.x - 1.05f, foot.y - 1.05f, foot.x + 1.05f, foot.y + 1.05f}.edge(p) < .35f ||
                   (p.y > half + 2 && value_noise(p * 5) < .5f);
        });
        meadow(tufts, .62f, 38, edge);
        complete();
        out.estimated_mass_kg = 7600 + 2900 + 1500 + 26000;
        out.bounds = {{foot.x - 3.6f, foot.y - 3.6f, 0}, {foot.x + 3.6f, foot.y + 3.6f, h + .9f}};
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stealth_monopine_cell_tower";
    out.category = "structure.telecom";
    Monopine(out, seed, params, env).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "stealth_monopine_cell_tower", "structure.telecom",
    "Cell tower disguised as a pine with moulded bark, artificial boughs and camouflaged sector antennas",
    generate_asset)
