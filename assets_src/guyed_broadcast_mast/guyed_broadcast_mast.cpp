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
struct Mast : Site {
    PartId lattice = out.register_part("Lattice mast", "tower.lattice");
    PartId joint = out.register_part("Flanges and guy lugs", "tower.joint");
    PartId access = out.register_part("Internal ladder", "tower.access");
    PartId guys = out.register_part("Guy wires", "tower.guy");
    PartId anchor = out.register_part("Anchor hardware", "tower.anchor");
    PartId insulator = out.register_part("Base and strain insulators", "tower.insulator");
    PartId antenna = out.register_part("FM antenna bays", "telecom.antenna");
    PartId dishes = out.register_part("Studio link dishes", "telecom.dish");
    PartId feed = out.register_part("Transmission line", "telecom.cable");
    PartId beacon = out.register_part("Obstruction lights", "tower.light");
    PartId hut = out.register_part("Transmitter building", "building.shelter");
    PartId roof = out.register_part("Building roof", "building.roof");
    PartId genset = out.register_part("Standby generator", "utility.generator");
    PartId fence = out.register_part("Chain-link fence", "structure.fence");
    PartId signs = out.register_part("Notices", "structure.sign");
    PartId pier = out.register_part("Concrete piers and deadmen", "structure.foundation");
    PartId rock = out.register_part("Crushed stone", "terrain.gravel");
    PartId grass = out.register_part("Pasture grass", "vegetation.grass");

    float h, face, reach;
    int bays;
    Mat orange, white, galv, dull, pipe, porcelain, brown, copper_line, copper, jacket, radome, cover, dark, red,
        cement, stone;
    Mat block, trim, sheet, door, beige, olive, yellow, plate, ink, lamp;
    uint32_t bolt, egg;

    static constexpr float seat = 1.62f, shoulder = 4;
    static constexpr float heading = kPi / 6;  // First guy direction

    Mast(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        h = clampf(params.get_float("height", 48), 30, 90);
        face = clampf(params.get_float("face_width", 1.06f), .45f, 1.6f);
        reach = params.get_float("anchor_radius", .5f * h);
        bays = std::clamp(int(params.get_float("fm_bays", 6)), 2, 10);
        // Aviation orange chalks towards salmon as the binder weathers.
        float chalk = env.age * env.weathering;
        orange = paint("aviation_red", lerp(Vec3{.47f, .03f, .012f}, {.44f, .1f, .055f}, .7f * chalk), .5f,
                       .45f + .2f * chalk);
        white = paint("aviation_white", Vec3{.66f, .66f, .63f} * (1 - .16f * chalk), .66f, .45f + .2f * chalk);
        galv = zinc("guy_hardware_zinc", .36f, .46f, .5f);
        dull = zinc("extra_high_strength_strand", .27f, .5f, .5f);
        pipe = zinc("fence_pipe", .34f, .5f, .45f);
        porcelain = finish("base_porcelain", B::DefaultNeutral, {.36f, .35f, .32f}, .42f, .18f, 0, .5f);
        brown = finish("strain_porcelain", B::DefaultNeutral, {.075f, .03f, .017f}, .12f, .16f, 0, .6f);
        copper_line = zinc("rigid_line_brass", .3f, .42f, .6f);
        copper = finish("bonding_copper", B::GalvanizedSteel, {.23f, .115f, .06f}, .4f, .5f);
        jacket = finish("coax_jacket", B::DefaultNeutral, {.019f, .019f, .02f}, .04f, .48f);
        radome = paint("dish_shroud", {.6f, .61f, .6f}, .6f, .42f);
        cover = finish("dish_radome_fabric", B::DefaultNeutral, {.54f, .55f, .55f}, .56f, .62f);
        dark = finish("black_polymer", B::DefaultNeutral, {.02f, .02f, .021f}, .035f, .55f);
        red = paint("beacon_lens", {.4f, .012f, .01f}, .5f, .14f, .5f);
        cement = finish("cast_footing", B::LimeMortar, {.262f, .249f, .222f}, .29f, .86f, .18f);
        stone = finish("crushed_stone", B::GravelRoad, {.25f, .235f, .21f}, .3f, .88f, .3f);
        block = finish("painted_block", B::LimeMortar, {.43f, .4f, .33f}, .46f, .8f, .22f);
        trim = paint("eave_trim", {.13f, .085f, .06f}, .22f, .45f);
        sheet = paint("standing_seam_transmitter_roof", {.17f, .19f, .185f}, .24f, .46f);
        door = paint("door_enamel", {.13f, .085f, .06f}, .22f, .42f);
        beige = paint("condenser_enamel", {.47f, .43f, .35f}, .52f, .45f);
        olive = paint("generator_enamel", {.38f, .37f, .31f}, .43f, .42f);
        yellow = paint("guy_guard_yellow", {.6f, .39f, .018f}, .6f, .4f);
        plate = paint("sign_white", {.64f, .64f, .6f}, .66f, .4f);
        ink = finish("sign_ink", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        lamp = paint("lamp_lens", {.5f, .5f, .46f}, .5f, .15f, .4f);
        bolt = hexbolt(galv, joint);
        Shop e("Porcelain strain insulator", insulator);
        e.lathe({},
                {{0, -.1f},
                 {.035f, -.095f},
                 {.058f, -.06f},
                 {.06f, -.02f},
                 {.047f, 0},
                 {.06f, .02f},
                 {.058f, .06f},
                 {.035f, .095f},
                 {0, .1f}},
                brown, 14);
        egg = prototype(std::move(e));
    }

    // Seven equal bands, red at both ends.
    Mat band(float z) const { return std::clamp(int(7 * z / h), 0, 6) % 2 ? white : orange; }

    Vec3 leg(int k, float z) const {
        float r = face / std::sqrt(3.f);
        if (z < shoulder) r *= lerpf(.16f, 1, (z - seat) / (shoulder - seat));
        return radial(heading + k * kTwoPi / 3) * r + Z * z;
    }

    // Outward normal and tangent of the face between legs k and k + 1.
    static Vec3 outward(int k) { return radial(heading + (k + .5f) * kTwoPi / 3); }

    void mast(std::vector<Mesh>& parts) {
        Shop m("Welded lattice sections", lattice), j("Section flanges", joint), a("Ladder", access);
        std::vector<float> level{seat, seat + .85f, seat + 1.65f, shoulder};
        int panels = 7 * std::max(3, int(std::round((h - shoulder) / 7 / (1.05f * face))));
        for (int i = 1; i <= panels; ++i) level.push_back(lerpf(shoulder, h, float(i) / panels));
        for (size_t i = 0; i + 1 < level.size(); ++i) {
            float z0 = level[i], z1 = level[i + 1];
            Mat mat = band(.5f * (z0 + z1));
            for (int k = 0; k < 3; ++k) {
                Vec3 a0 = leg(k, z0), a1 = leg(k, z1), b0 = leg((k + 1) % 3, z0), b1 = leg((k + 1) % 3, z1);
                m.rod(a0, a1, z0 < .5f * h ? .044f : .038f, mat, 12);
                m.rod(a1, b1, .0155f, mat, 7);
                Vec3 n = outward(k) * .013f;
                m.rod(a0 + n, b1 + n, .0155f, mat, 7);
                m.rod(b0 - n, a1 - n, .0155f, mat, 7);
            }
        }
        // Bolted flanges join the 6 m sections.
        for (int i = 1; shoulder + 6 * i < h - 1; ++i)
            for (int k = 0; k < 3; ++k) {
                Vec3 p = leg(k, shoulder + 6 * i);
                j.rod(p - Z * .016f, p + Z * .016f, .082f, band(p.z), 18);
                for (int b = 0; b < 4; ++b) fix(bolt, p + radial(b * kHalfPi + .5f) * .06f + Z * .016f, Z, .8f);
            }
        // Bearing plate where the tapered section gathers on the pivot.
        j.lathe({}, {{0, seat - .05f}, {.2f, seat - .05f}, {.2f, seat + .01f}, {.13f, seat + .03f}, {0, seat + .04f}},
                galv, 28);
        for (int k = 0; k < 3; ++k) {
            Vec3 e = radial(heading + k * kTwoPi / 3);
            j.bar(e * .1f + Z * (seat + .02f), leg(k, seat + .4f) + Z * 0, cross(Z, e), .1f, .012f, orange);
        }
        Vec3 n = outward(1), t = cross(Z, n), c = n * (.14f * face);
        for (float s : sides)
            a.rod(c + t * (s * .17f) + Z * 3.2f, c + t * (s * .17f) + Z * (h - .2f), .014f, dull, 8);
        for (float z = 3.4f; z < h - .3f; z += .3f) a.rod(c - t * .17f + Z * z, c + t * .17f + Z * z, .009f, dull, 6);
        parts.insert(parts.end(), {std::move(m), std::move(j), std::move(a)});
    }

    void base(std::vector<Mesh>& parts) {
        // Battered square pier with chamfered arrises, cap grout and the porcelain pivot.
        Shop p("Pivot pier", pier), ceramic("Base insulator", insulator);
        Mesh shell;
        shell.default_material = cement;
        shell.default_part = pier;
        struct Course {
            float z, r;
        } course[] = {{-1.2f, 1.f}, {.05f, .98f}, {.95f, .5f}, {1.03f, .45f}};
        auto ring = [](float r, int i) {
            Vec3 e = i / 2 == 0 ? X : i / 2 == 1 ? Y : i / 2 == 2 ? -X : -Y;
            return e * r + cross(Z, e) * ((i % 2 ? 1 : -1) * (r - .05f));
        };
        for (int c = 0; c < 3; ++c)
            for (int i = 0; i < 8; ++i) {
                constexpr int n = 14;
                uint32_t k = shell.positions.size();
                for (int v = 0; v <= n; ++v)
                    for (int u = 0; u <= n; ++u) {
                        float t = float(v) / n, r = lerpf(course[c].r, course[c + 1].r, t);
                        shell.positions.push_back(lerp(ring(r, i), ring(r, (i + 1) % 8), float(u) / n) +
                                                  Z * lerpf(course[c].z, course[c + 1].z, t));
                        if (u == n || v == n) continue;
                        uint32_t a = k + v * (n + 1) + u, b = a + n + 1;
                        shell.indices.insert(shell.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
                    }
            }
        geom_ops::compute_tangents(shell);
        p.add(shell);
        p.box(Z * 1.03f, {.44f, .44f, .004f}, cement, 0);
        p.box(Z * -.1f, {1.5f, 1.5f, .13f}, cement, .02f);
        parts.push_back(cast(std::move(p)));
        ceramic.box(Z * 1.055f, {.26f, .26f, .022f}, galv, .004f);
        ceramic.lathe({},
                      {{.17f, 1.07f},
                       {.17f, 1.11f},
                       {.11f, 1.13f},
                       {.11f, 1.16f},
                       {.19f, 1.185f},
                       {.2f, 1.195f},
                       {.12f, 1.215f},
                       {.11f, 1.235f},
                       {.18f, 1.26f},
                       {.19f, 1.27f},
                       {.115f, 1.29f},
                       {.105f, 1.31f},
                       {.17f, 1.335f},
                       {.18f, 1.345f},
                       {.11f, 1.365f},
                       {.105f, 1.4f}},
                      porcelain, 36);
        ceramic.lathe({}, {{.105f, 1.4f}, {.15f, 1.41f}, {.15f, 1.46f}, {.07f, 1.5f}, {.06f, 1.57f}}, galv, 28);
        // Lightning ball gap across the insulator.
        ceramic.pipe({{.2f, .1f, 1.06f}, {.3f, .1f, 1.06f}, {.3f, .1f, 1.3f}}, .012f, copper, .05f);
        ceramic.pipe({{.12f, .1f, 1.56f}, {.3f, .1f, 1.56f}, {.3f, .1f, 1.4f}}, .012f, copper, .05f);
        for (float z : {1.31f, 1.39f})
            ceramic.lathe(Mat4::translation({.3f, .1f, z}),
                          {{0, -.035f}, {.025f, -.025f}, {.035f, 0}, {.025f, .025f}, {0, .035f}}, copper, 14);
        for (float x : sides)
            for (float y : sides) fix(bolt, {x * .21f, y * .21f, 1.077f}, Z, 1.2f);
        parts.push_back(std::move(ceramic));
    }

    void guying(std::vector<Mesh>& parts, std::vector<CurveSet>& wires) {
        Shop concrete("Anchor deadmen", pier), steel("Turnbuckles and anchor rods", anchor), lugs("Guy lugs", joint);
        auto strand = wire("Guy strand", dull, guys);
        Shop fencing("Anchor pens", fence);
        auto barbs = wire("Anchor pen wire", pipe, fence);
        Fence pen{pipe, cement, chainlink(pipe, fence, 2.5f, 1.5f), 2.5f, 1.6f, false};
        float tier[] = {.335f * h, .645f * h, .945f * h};
        for (int k = 0; k < 3; ++k) {
            Vec3 e = radial(heading + k * kTwoPi / 3), t = cross(Z, e), foot = e * reach;
            Mat4 turn = Mat4::from_basis(e, t, Z, {});
            foot.z = geom_ops::sample_terrain_height(foot.x, foot.y, out.terrain_hint, out.cutouts, seed);
            concrete.box(foot + e * .45f - Z * .5f, {.75f, .95f, .78f}, cement, .035f, turn);
            // The rod leaves the block along the mean pull of the three guys.
            Vec3 pull = normalize(e * -reach + Z * (.62f * h)), eye = foot + pull * .95f;
            steel.rod(foot - pull * .4f, eye, .032f, galv, 12);
            Vec3 lift = normalize(cross(t, pull));
            Mat4 fan = Mat4::from_basis(pull, lift, cross(pull, lift), eye - cross(pull, lift) * .012f);
            steel.prism(
                fan,
                {{-.08f, -.06f}, {.12f, -.24f}, {.24f, -.24f}, {.3f, 0}, {.24f, .24f}, {.12f, .24f}, {-.08f, .06f}},
                {.1f, 0}, .024f, galv);
            for (int g = 0; g < 3; ++g) {
                Vec3 top = leg(k, tier[g]) + e * .06f;
                Vec3 pin = eye + pull * .22f + lift * ((g - 1) * .19f), d = normalize(top - pin);
                // Jaw, open turnbuckle body, jaw and a preformed grip.
                for (float s : sides) {
                    steel.rod(pin + d * .22f + t * (s * .028f), pin + d * .62f + t * (s * .028f), .011f, galv, 8);
                    steel.rod(pin - d * .02f + t * (s * .02f), pin + d * .14f + t * (s * .02f), .01f, galv, 8);
                }
                for (float s : {.2f, .62f}) steel.rod(pin + d * s, pin + d * (s + .05f), .034f, galv, 10);
                steel.rod(pin + d * .1f, pin + d * .8f, .014f, galv, 8);
                steel.rod(pin + d * .8f, pin + d * 1.8f, .02f, galv, 8);
                steel.rod(pin + d * (1.1f + .2f * g), pin + d * (3.4f + .2f * g), .036f, yellow, 12);
                std::vector<Vec3> run;
                float span = length(top - pin), sag = .006f * span * (1 + .6f * env.age);
                auto point = [&](float u) { return lerp(pin, top, u) - Z * (4 * sag * u * (1 - u)); };
                // Short end spans carry the spline right up to its terminations.
                run.push_back(point(0));
                run.push_back(point(.002f));
                for (int i = 1; i < 14; ++i) run.push_back(point(i / 14.f));
                run.push_back(point(.998f));
                run.push_back(point(1));
                strand.add_strand(run, std::vector<float>(run.size(), .014f), .2f * (g - 1));
                for (int i = 1; i <= 3; ++i) {
                    Vec3 p = point(i * .24f), dir = point(i * .24f + .01f) - p;
                    out.instances[egg].add(along(p, dir), exposure);
                    for (float s : sides)
                        steel.rod(p + normalize(dir) * (s * .09f), p + normalize(dir) * (s * .55f), .017f, galv, 6);
                }
                lugs.box(leg(k, tier[g]) + e * .05f, {.07f, .012f, .09f}, band(tier[g]), .004f, turn);
                lugs.rod(top - t * .04f, top + t * .04f, .014f, galv, 8);
                if (!k)
                    for (int f = 0; f < 3; ++f)
                        for (float dz : {-.12f, .12f})
                            lugs.rod(leg(f, tier[g] + dz), leg((f + 1) % 3, tier[g] + dz), .024f, band(tier[g]), 8);
            }
            // Safety wire threaded back through all three turnbuckles.
            Vec3 c0 = foot + e * 1.5f, u = t * 1.4f, v = e * 1.9f;
            Vec3 c[] = {c0 - u, c0 - u - v * 1.35f, c0 + u - v * 1.35f, c0 + u};
            Vec3 away[] = {-t, -e, t, e};
            for (int i = 0; i < 4; ++i) {
                for (auto& q : c) q.z = foot.z;
                run(fencing, concrete, barbs, pen, c[i], c[(i + 1) % 4], away[i]);
            }
        }
        parts.push_back(cast(std::move(concrete)));
        for (auto* m : {&steel, &lugs, &fencing}) parts.push_back(std::move(*m));
        wires.push_back(std::move(strand));
        wires.push_back(std::move(barbs));
    }

    // Side-mounted circularly polarised bays: a split ring whose ends turn up and
    // down, held off the leg on a feed stem and joined by rigid coaxial line.
    void broadcast(std::vector<Mesh>& parts, std::vector<CurveSet>& wires) {
        Shop bay("Ring stub radiator", antenna);
        for (float s : sides) {
            std::vector<Vec3> arc;
            for (int i = 0; i <= 7; ++i) {
                float a = .25f + i * .36f;
                arc.push_back(Vec3{.62f + .27f * std::cos(a), s * .27f * std::sin(a), s * .03f * i});
            }
            arc.push_back(arc.back() + Z * (s * .3f));
            bay.pipe(arc, .03f, copper_line, .1f, 12);
            bay.lathe(Mat4::translation(arc.back()), {{.031f, -.01f}, {.03f, .012f}, {0, .025f}}, copper_line, 12);
            bay.pipe({{.89f, s * .06f, 0}, {.95f, s * .2f, -s * .12f}, {.95f, s * .24f, -s * .4f}}, .026f,
                     copper_line, .08f, 12);
        }
        bay.rod({0, 0, 0}, {.9f, 0, 0}, .038f, copper_line, 14);
        bay.rod({.3f, 0, 0}, {.36f, 0, 0}, .06f, galv, 16);
        bay.box({0, 0, 0}, {.05f, .07f, .09f}, galv, .008f);
        uint32_t ring = prototype(std::move(bay));

        Shop line("Rigid line and supports", feed), gear("Mounts", joint), glow("Obstruction lights", beacon);
        Vec3 e = radial(heading + .9f), root = leg(0, h) * Vec3{1, 1, 0};
        float pitch = 1.52f, first = h - .9f - pitch * (bays - 1);
        Vec3 stem = root + e * .3f;
        for (int i = 0; i < bays; ++i) {
            float z = first + pitch * i;
            place(ring, at(stem + Z * z, heading + .9f));
            gear.bar(root + Z * (z - .3f), stem + Z * (z - .3f), Z, .06f, .05f, galv);
        }
        line.rod(stem + Z * (first - .7f), stem + Z * (h - .6f), .041f, copper_line, 16);
        for (int i = 0; i < bays; ++i)
            line.rod(stem + Z * (first + pitch * (i + .5f)), stem + Z * (first + pitch * (i + .5f) + .04f), .07f,
                     copper_line, 18);
        // The main feeder climbs just inside one face with hangers every metre.
        Vec3 n = outward(0), t = cross(Z, n), track = n * (face * .2f);
        line.pipe({track + Z * 2.6f, track + Z * (first - 1.6f), stem + Z * (first - 1.1f), stem + Z * (first - .6f)},
                  .041f, copper_line, .25f, 14);
        auto coax = wire("Heliax runs", jacket, feed);
        for (int i = 0; i < 4; ++i) {
            std::vector<Vec3> run;
            Vec3 o = track + t * (.09f + .045f * i);
            float top = i < 2 ? .28f * h : i < 3 ? .5f * h : h - .5f;
            for (int k = 0; k <= 20; ++k) run.push_back(o + Z * lerpf(2.6f, top, k / 20.f));
            coax.add_strand(run, std::vector<float>(run.size(), i < 2 ? .014f : .009f));
        }
        for (float z = 3; z < h - 1; z += 1.05f)
            gear.bar(track - t * .08f + Z * z + n * .05f, track + t * .26f + Z * z + n * .05f, n, .03f, .006f, galv);

        // Studio-transmitter links and a grid reflector low on the mast.
        uint32_t link = dish("Studio link dish", .6f, radome, cover, galv, dark, dishes);
        for (auto [f, k, turn] : {std::array<float, 3>{.21f, 1, .5f}, {.27f, 0, -.35f}}) {
            Vec3 p = leg(int(k), f * h), dir = radial(heading + k * kTwoPi / 3 + turn);
            Vec3 c = p + dir * .17f;
            gear.rod(c - Z * .8f, c + Z * .8f, .045f, galv, 12);
            for (float s : sides) gear.bar(p + Z * (s * .55f), c + Z * (s * .55f), Z, .08f, .07f, galv);
            place(link, at(c, heading + k * kTwoPi / 3 + turn));
            coax.add_strand(
                {c + dir * .1f, c + dir * .06f - Z * .8f, track + Z * (c.z - 1.3f), track + Z * (c.z - 1.9f)},
                std::vector<float>(4, .014f));
        }
        // VHF whips on stand-offs.
        for (int k : {1, 2}) {
            Vec3 d = radial(heading + k * kTwoPi / 3 - .5f), p = leg(k, (.52f + .09f * k) * h);
            gear.rod(p, p + d * 1.1f, .022f, galv, 8);
            gear.rod(p + d * 1.1f - Z * .3f, p + d * 1.1f + Z * 3.1f, .024f, plate, 10, .014f);
        }
        // Code beacon at the top, steady side lights at mid height.
        glow.box(Z * (h + .02f), {.36f, .36f, .012f}, orange, .004f);
        glow.rod(Z * h, Z * (h + .25f), .06f, orange, 14);
        glow.lathe(Mat4::translation(Z * (h + .25f)), {{.2f, 0}, {.21f, .04f}, {.18f, .06f}}, dark, 26);
        glow.lathe(Mat4::translation(Z * (h + .31f)), {{.17f, 0}, {.19f, .1f}, {.19f, .34f}, {.17f, .4f}}, red, 26);
        glow.lathe(Mat4::translation(Z * (h + .71f)), {{.2f, 0}, {.2f, .03f}, {.1f, .1f}, {0, .12f}}, dark, 26);
        glow.rod({.3f, 0, h}, {.3f, 0, h + 1.9f}, .012f, galv, 8, .003f);
        for (int k = 0; k < 3; ++k) {
            Vec3 d = radial(heading + k * kTwoPi / 3), p = leg(k, .5f * h) + d * .24f;
            glow.rod(leg(k, .5f * h), p, .02f, galv, 8);
            glow.lathe(Mat4::translation(p), {{.05f, -.03f}, {.06f, 0}, {.055f, .02f}}, dark, 16);
            glow.lathe(Mat4::translation(p + Z * .02f), {{.05f, 0}, {.05f, .09f}, {.03f, .13f}, {0, .14f}}, red, 16);
        }
        for (auto* m : {&line, &gear, &glow}) parts.push_back(std::move(*m));
        wires.push_back(std::move(coax));
    }

    // Painted block transmitter house under a low standing seam gable.
    void building(std::vector<Mesh>& parts, Vec3 c) {
        constexpr float hx = 2.8f, hy = 2.1f, eave = 2.8f, pitch = .3f;
        Shop slab("Slab", pier), m("Transmitter building", hut), top("Standing seam roof", roof);
        slab.box(c - Z * .2f, {hx + .3f, hy + .3f, .34f}, cement, .02f);
        slab.box(c + Vec3{-.9f, hy + .9f, -.12f}, {.8f, .65f, .22f}, cement, .02f);
        m.box(c + Z * (.12f + eave / 2), {hx - .012f, hy - .012f, eave / 2}, cement, .004f);
        // Running-bond blocks in stretcher courses on every elevation.
        Shop unit("Concrete block", hut);
        unit.box({}, {.194f, .02f, .094f}, block, .007f);
        uint32_t brick = prototype(std::move(unit));
        auto wall = [&](Vec3 o, Vec3 d, float len, float height, auto open) {
            Vec3 n = cross(d, Z);
            for (int j = 0; j * .2f < height - .05f; ++j)
                for (float u = j % 2 ? .1f : .2f; u < len + .15f; u += .4f) {
                    float a = std::max(0.f, u - .2f), b = std::min(len, u + .2f), mid = (a + b) / 2;
                    if (b - a < .05f || open(mid, .22f + .2f * j)) continue;
                    float tone = value_noise(offset + o * 3 + Vec3{u * 7, float(j), 3});
                    place(brick, Mat4::from_basis(d * ((b - a) / .4f), -n, Z, o + d * mid + Z * (.22f + .2f * j)),
                          .9f + .2f * tone);
                }
        };
        auto shut = [](float, float) { return false; };
        wall(c + Vec3{hx, hy, 0}, -X, 2 * hx, eave,
             [&](float u, float z) { return std::abs(u - hx - .9f) < .62f && z < 2.4f; });
        wall(c + Vec3{-hx, hy, 0}, -Y, 2 * hy, eave, shut);
        wall(c + Vec3{-hx, -hy, 0}, X, 2 * hx, eave, shut);
        wall(c + Vec3{hx, -hy, 0}, Y, 2 * hy, eave, shut);
        float rise = (hy + .35f) * pitch, ridge = .12f + eave + rise;
        for (float s : sides) {
            m.prism(Mat4::from_basis(Y, Z, X, c + X * (s * (hx - .02f) - .03f) + Z * (.12f + eave)),
                    {{-hy, 0}, {hy, 0}, {0, hy * pitch}}, {0, .1f}, .06f, trim);
            Vec3 along_slope = normalize(Vec3{0, s, -pitch});
            float run = (hy + .35f) / along_slope.y * s;
            Vec3 mid = c + Z * (ridge + .03f) + along_slope * (run / 2);
            top.box(mid, {hx + .35f, run / 2, .018f}, sheet, .003f,
                    Mat4::from_basis(X * s, along_slope, cross(X * s, along_slope), {}));
            for (float x = -hx - .33f; x < hx + .35f; x += .412f)
                top.box(mid + X * x + Z * .035f, {.007f, run / 2, .02f}, sheet, .002f,
                        Mat4::from_basis(X * s, along_slope, cross(X * s, along_slope), {}));
            m.box(c + Vec3{0, s * (hy + .36f), .12f + eave - .03f}, {hx + .36f, .055f, .06f}, trim, .012f);
            m.pipe({c + Vec3{hx + .1f, s * (hy + .36f), eave + .08f}, c + Vec3{hx + .06f, s * (hy + .1f), eave - .2f},
                    c + Vec3{hx + .06f, s * (hy + .1f), .2f}},
                   .035f, trim, .1f);
            for (float t : sides)
                m.bar(c + Vec3{t * (hx + .35f), 0, ridge - .02f},
                      c + Vec3{t * (hx + .35f), s * (hy + .35f), ridge - rise - .02f}, X, .16f, .025f, trim);
        }
        top.box(c + Z * (ridge + .055f), {hx + .36f, .12f, .012f}, sheet, .004f);
        float dx = -.9f;
        m.box(c + Vec3{dx, hy - .03f, 1.27f}, {.5f, .03f, 1.13f}, door, .004f);
        for (float s : sides) m.box(c + Vec3{dx + s * .55f, hy, 1.27f}, {.05f, .05f, 1.17f}, trim, .006f);
        for (float s : sides) m.box(c + Vec3{dx + s * .74f, hy - .01f, 1.27f}, {.15f, .028f, 1.15f}, block, .006f);
        m.box(c + Vec3{dx, hy, 2.42f}, {.9f, .04f, .07f}, block, .006f);
        m.pipe(
            {c + Vec3{dx + .4f, hy, 1.1f}, c + Vec3{dx + .4f, hy + .06f, 1.1f}, c + Vec3{dx + .28f, hy + .06f, 1.1f}},
            .012f, galv, .02f);
        m.box(c + Vec3{dx, hy + .1f, 2.62f}, {.12f, .08f, .06f}, dark, .01f);
        m.box(c + Vec3{dx, hy + .12f, 2.55f}, {.1f, .06f, .012f}, lamp, .004f);
        // Exhaust louvre for the transmitter, service gear and cooling units.
        m.box(c + Vec3{1.35f, hy + .02f, 2.1f}, {.48f, .04f, .36f}, trim, .006f);
        for (int i = 0; i < 11; ++i)
            m.box(c + Vec3{1.35f, hy + .075f, 1.79f + .062f * i}, {.44f, .025f, .004f}, beige, .001f,
                  Mat4::rotation_x(.6f));
        m.box(c + Vec3{.35f, hy + .1f, 1.5f}, {.2f, .1f, .4f}, galv, .01f);
        m.rod(c + Vec3{.35f, hy + .09f, 0}, c + Vec3{.35f, hy + .09f, 1.1f}, .03f, galv, 10);
        for (float y : {-1.15f, .1f}) hvac(m, at(c + Vec3{-hx - .02f, y, .5f}, kHalfPi), beige, dark, galv);
        m.rod(c + Vec3{1.6f, -.7f, eave + .3f}, c + Vec3{1.6f, -.7f, ridge + .55f}, .07f, galv, 16);
        m.lathe(Mat4::translation(c + Vec3{1.6f, -.7f, ridge + .5f}),
                {{.15f, 0}, {.16f, .05f}, {.06f, .17f}, {0, .18f}}, galv, 18);
        parts.push_back(cast(std::move(slab)));
        parts.push_back(std::move(m));
        parts.push_back(std::move(top));
    }

    // Three metre receive-only dish of stamped petals for the network feed.
    void earth_station(std::vector<Mesh>& parts, Vec3 p) {
        Shop m("Network receive dish", dishes), f("Dish pier", pier);
        f.lathe(Mat4::translation(p), {{0, -.9f}, {.42f, -.9f}, {.42f, .1f}, {0, .12f}}, cement, 28);
        m.rod(p, p + Z * 1.65f, .1f, galv, 18);
        constexpr float R = 1.45f;
        Vec3 look = normalize(Vec3{-.35f, .62f, .78f});
        Mat4 xf = along(p + Z * 1.8f + look * .2f, look);
        std::vector<Vec2> back, front;
        for (int i = 0; i <= 12; ++i) back.push_back({R * i / 12.f, .42f * i * i / 144.f - .03f});
        for (int i = 12; i >= 0; --i) front.push_back({R * i / 12.f, .42f * i * i / 144.f});
        back.push_back({R + .025f, .4f});
        back.push_back({R + .025f, .43f});
        back.insert(back.end(), front.begin(), front.end());
        m.lathe(xf, back, cover, 48);
        for (int i = 0; i < 12; ++i) {
            Vec3 e = radial(i * kTwoPi / 12);
            m.bar(xf.transform_point(e * .12f - Z * .035f), xf.transform_point(e * R + Z * .37f),
                  xf.transform_vector(cross(Z, e)), .05f, .012f, galv);
        }
        for (int i = 0; i < 4; ++i)
            m.rod(xf.transform_point(radial(i * kHalfPi + .4f) * (.93f * R) + Z * .37f),
                  xf.transform_point(Z * 1.18f + radial(i * kHalfPi + .4f) * .07f), .014f, galv, 8);
        m.rod(xf.transform_point(Z * 1.08f), xf.transform_point(Z * 1.32f), .085f, radome, 18);
        m.box(p + Z * 1.68f, {.16f, .13f, .16f}, galv, .02f);
        parts.push_back(std::move(m));
        parts.push_back(cast(std::move(f)));
    }

    void build() {
        auto& hint = out.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.slope_deg = .4f;
        hint.relief_amplitude = .15f;
        hint.patch_radius = 62;
        hint.accent_radius = 12;
        hint.grass_density = 1;
        hint.preferred_target_z = .68f * h;
        hint.preferred_camera_dist = h;
        const Vec3 house{-6.4f, -1.2f, 0};
        Rect pad{-10.4f, -4.4f, 3.6f, 4.6f}, drive{-9, 4, -5.6f, 18};
        grade(pad, -.03f, 2.5f);
        grade(drive, -.03f, 2.5f);
        auto edge = [&](Vec3 p) {
            float crown = .5f - std::abs(p.x + 7.3f);
            float lane = std::max(drive.edge(p), p.y > 6 ? crown : -1) + .9f * smoothstep(11, 17, p.y);
            return std::min(pad.edge(p), lane);
        };

        std::vector<Mesh> tower, low, spread_out;
        std::vector<CurveSet> lines, ground_lines, wires;
        mast(tower);
        broadcast(tower, lines);
        raise("Broadcast mast", std::move(tower), std::move(lines), .1f);
        guying(spread_out, wires);
        raise("Guys and anchors", std::move(spread_out), std::move(wires), .2f);

        base(low);
        building(low, house);
        earth_station(low, {-2.2f, -3.1f, 0});
        Shop set("Generator", genset), fencing("Mast enclosure", fence), footing("Fence footings", pier),
            notices("Notices", signs), tray("Line bridge", feed);
        footing.box({-8.7f, 3.f, -.1f}, {1.5f, .75f, .22f}, cement, .02f);
        generator(set, at({-8.7f, 3.f, .1f}), olive, dark, dull);
        // The rigid line crosses to the building on a pair of goal posts.
        Vec3 n = outward(0) * (face * .2f), port = house + Vec3{2.82f, .6f, 2.45f};
        tray.pipe({n + Z * 2.7f, n + Z * 2.45f, {port.x + .5f, port.y, 2.45f}, port}, .041f, copper_line, .2f, 14);
        for (int i = 0; i < 4; ++i)
            tray.pipe({n + X * .1f + Z * 2.7f, n + Vec3{.1f, .07f * i + .1f, 2.36f},
                       port + Vec3{.4f, .07f * i + .1f, -.09f}, port + Vec3{0, .07f * i + .1f, -.09f}},
                      .014f, jacket, .15f);
        for (float t : {.36f, .8f}) {
            Vec3 q = lerp(n + Z * 2.3f, port - Z * .15f, t);
            for (float s : sides) tray.rod({q.x, q.y + s * .4f, -.3f}, {q.x, q.y + s * .4f, 2.75f}, .045f, galv, 12);
            tray.box({q.x, q.y, 2.3f}, {.03f, .46f, .03f}, galv, .004f);
            tray.box({q.x, q.y, 2.78f}, {.03f, .5f, .03f}, galv, .004f);
        }
        for (float s : sides)
            tray.bar(n + Vec3{0, s * .28f, 2.83f}, port + Vec3{.05f, s * .28f, .38f}, Z, .24f, .006f, galv);
        placard(notices, at({-7.3f + 1.1f, house.y + 2.17f, 1.75f}), .3f, .42f, plate, yellow, ink, 6);
        auto barbs = wire("Barbed wire", pipe, fence);
        barbs.type = CurveSet::CurveType::FlatLinear;
        Fence f{pipe, cement, chainlink(pipe, fence, 2.4f, 2.1f), 2.4f, 2.2f, true};
        constexpr float q = 2.4f;
        Vec3 c[] = {{-q, q, 0}, {-q, -q, 0}, {q, -q, 0}, {q, q, 0}}, away[] = {-X, -Y, X};
        for (int i = 0; i < 3; ++i) run(fencing, footing, barbs, f, c[i], c[i + 1], away[i]);
        run(fencing, footing, barbs, f, c[3], {.9f, q, 0}, Y);
        run(fencing, footing, barbs, f, {-.9f, q, 0}, c[0], Y);
        gate(fencing, f, {-.9f, q, 0}, {.9f, q, 0}, Y, .05f);
        placard(notices, at({-1.6f, q + .06f, 1.5f}), .4f, .5f, plate, yellow, ink, 6);
        placard(notices, at({1.6f, q + .06f, 1.5f}), .5f, .36f, plate, orange, ink, 4);
        low.push_back(yard({-12.4f, -6.4f, 5.6f, 19}, .17f, {.2f, .182f, .15f}, stone, rock, edge));
        low.push_back(cast(std::move(footing)));
        for (auto* m : {&set, &fencing, &notices, &tray}) low.push_back(std::move(*m));
        ground_lines.push_back(std::move(barbs));
        raise("Transmitter site", std::move(low), std::move(ground_lines), .8f);

        std::vector<uint32_t> beds, tufts;
        for (int i = 0; i < 3; ++i)
            beds.push_back(stones(i, 200, 1, .012f, .036f, {.27f, .255f, .225f}, stone, rock));
        for (int i = 0; i < 4; ++i) tufts.push_back(sward(i, 420, .8f, .14f, grass));
        spread(beds, {-11, -5, 4, 17}, .82f, .035f, 1, [&](Vec3 p) {
            return edge(p) > -.3f ||
                   Rect{house.x - 3.1f, house.y - 2.4f, house.x + 3.1f, house.y + 2.4f}.edge(p) < .4f ||
                   Rect{-1.5f, -1.5f, 1.5f, 1.5f}.edge(p) < .3f || Rect{-10.2f, 2.25f, -7.2f, 3.75f}.edge(p) < .35f ||
                   (p.y > 7 && value_noise(p * 5) < .5f);
        });
        meadow(tufts, .66f, 50, edge);
        complete();
        out.estimated_mass_kg = 6400 + 1900 + 52000 + 61000;
        // Frame the mast and its compound. The guy anchors lie well outside.
        out.bounds = {{-5.4f, -3.4f, 0}, {1.8f, 3.4f, h + 1.9f}};
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "guyed_broadcast_mast";
    out.category = "structure.telecom";
    Mast(out, seed, params, env).build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "guyed_broadcast_mast", "structure.telecom",
    "Red and white guyed lattice mast with FM ring antennas, insulated pivot base and transmitter building",
    generate_asset)
