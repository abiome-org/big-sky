#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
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
    auto f = Basis::from_normal(axis);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

struct Shop : Mesh {
    Shop(const char* label, PartId part) {
        name = label;
        default_part = part;
    }

    void box(Vec3 p, Vec3 half, Mat mat, float bevel = .004f, const Mat4& turn = {}) {
        geom_ops::append_mesh(*this, geom_ops::make_beveled_box(half, bevel, mat, default_part),
                              Mat4::translation(p) * turn);
    }

    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 16, float end = -1) {
        geom_ops::append_mesh(
            *this, geom_ops::make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, default_part),
            along(a, b - a));
    }

    // Flat bar whose thin direction follows `face`.
    void bar(Vec3 a, Vec3 b, Vec3 face, float width, float thick, Mat mat, float bevel = .0015f) {
        Vec3 d = normalize(b - a), w = normalize(cross(face, d));
        box((a + b) * .5f, {width * .5f, thick * .5f, length(b - a) * .5f}, mat, bevel,
            Mat4::from_basis(w, cross(d, w), d, {}));
    }
    // Box with enough interior vertices to carry baked occlusion and run-off.
    void plate(Vec3 p, Vec3 half, Mat mat, float step = .16f) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        const Vec3 axes[] = {X, Y, Z};
        for (int i = 0; i < 3; ++i)
            for (float s : sides) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                Vec3 u = axes[j] * half[j], v = axes[k] * (half[k] * s);
                int nu = std::max(1, int(std::ceil(2 * half[j] / step)));
                int nv = std::max(1, int(std::ceil(2 * half[k] / step)));
                uint32_t base = m.positions.size();
                for (int b = 0; b <= nv; ++b)
                    for (int a = 0; a <= nu; ++a) {
                        m.positions.push_back(p + axes[i] * (s * half[i]) + u * (2.f * a / nu - 1) +
                                              v * (2.f * b / nv - 1));
                        m.normals.push_back(axes[i] * s);
                        if (a == nu || b == nv)
                            continue;
                        uint32_t q = base + b * (nu + 1) + a, r = q + nu + 1;
                        m.indices.insert(m.indices.end(), {q, q + 1, r + 1, q, r + 1, r});
                    }
            }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m);
    }
    // Meridian drawn upwards, so its right-hand side faces out. Corners sharper
    // than 45 degrees keep separate normals and the rest are blended.
    void lathe(const Mat4& at, const std::vector<Vec2>& p, Mat mat, int n = 32) {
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
                if (p[j].x > 0)
                    m.indices.insert(m.indices.end(), {a, a + 1, d + 1});
                if (p[j + 1].x > 0)
                    m.indices.insert(m.indices.end(), {a, d + 1, d});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m, at);
    }
    // Round tube through the given corners, each eased with a bend. It can taper.
    void pipe(const std::vector<Vec3>& q, float r, Mat mat, float bend = .1f, int n = 14, float end = -1) {
        std::vector<Vec3> path{q.front()};
        for (size_t i = 1; i + 1 < q.size(); ++i) {
            Vec3 in = q[i - 1] - q[i], next = q[i + 1] - q[i];
            Vec3 a = q[i] + normalize(in) * std::min(bend, .48f * length(in));
            Vec3 b = q[i] + normalize(next) * std::min(bend, .48f * length(next));
            for (int k = 0; k <= 6; ++k) {
                float t = k / 6.f;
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
            float width = end < 0 ? r : lerpf(r, end, float(j) / (path.size() - 1));
            for (int i = 0; i <= n; ++i) {
                Vec3 e = radial(kTwoPi * (i % n) / n);
                Vec3 out = side * e.x + up * e.y;
                m.positions.push_back(path[j] + out * width);
                m.normals.push_back(out);
                if (i == n || j + 1 == path.size())
                    continue;
                uint32_t a = j * (n + 1) + i, b = a + n + 1;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m);
        for (bool last : {false, true}) {
            Vec3 p = last ? path.back() : path.front(), d = p - (last ? path[path.size() - 2] : path[1]);
            rod(p - normalize(d) * .001f, p, last && end > 0 ? end : r, mat, n);
        }
    }
    // Extruded outline. Every edge must be visible from `core`.
    void prism(const Mat4& at, const std::vector<Vec2>& outline, Vec2 core, float depth, Mat mat) {
        Mesh m;
        m.default_material = mat;
        m.default_part = default_part;
        auto lift = [](Vec2 p, float z) { return Vec3{p.x, p.y, z}; };
        for (size_t i = 0; i < outline.size(); ++i) {
            Vec2 a = outline[i], b = outline[(i + 1) % outline.size()];
            uint32_t k = m.positions.size();
            m.positions.insert(m.positions.end(),
                               {lift(a, 0), lift(b, 0), lift(b, depth), lift(a, depth), lift(core, 0),
                                lift(b, 0), lift(a, 0), lift(core, depth), lift(a, depth), lift(b, depth)});
            for (uint32_t j : {0, 1, 2, 0, 2, 3, 4, 5, 6, 7, 8, 9})
                m.indices.push_back(k + j);
        }
        geom_ops::compute_tangents(m);
        geom_ops::append_mesh(*this, m, at);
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

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset;

    Site(AssetGeometry& asset, Seed root, const EnvState& state)
        : out(asset), seed(root), env(state), offset(Rng(root.child("noise")).unit_sphere() * 41) {}

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .6f * rough;
        return out.custom_materials.register_material(m);
    }

    // Sheet steel relief at hand scale gives enamel its faint mottling and run-off.
    Mat paint(const char* name, Vec3 rgb, float nir, float rough, float coat = .1f) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.roughness_variation = .07f;
        m.metallic = 0;
        m.coat_weight = coat;
        m.coat_roughness = .55f * rough;
        m.bump_scale = 1.7f;
        m.bump_strength = .012f;
        m.moisture_darkening = .1f;
        m.weathering_tint = rgb * .38f + Vec3{.034f, .026f, .017f};
        m.thermal_emissivity = .92f;
        return out.custom_materials.register_material(m);
    }

    Mat zinc(const char* name, float tone, float rough, float metal) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.93f, .98f, 1.03f} * tone, tone * .92f);
        m.roughness = rough;
        m.metallic = metal;
        m.bump_scale = 21;
        m.bump_strength = .04f;
        m.weathering_tint = Vec3{.52f, .5f, .45f} * tone;
        return out.custom_materials.register_material(m);
    }

    uint32_t prototype(Prototype p) {
        uint32_t id = out.instances.size();
        uint32_t index = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = index;
        return id;
    }

    uint32_t prototype(Shop m) {
        Prototype p;
        p.name = m.name;
        p.meshes.push_back(std::move(m));
        return prototype(std::move(p));
    }

    // Bake occlusion, then let rain mark the vertical faces.
    void weather() {
        AttrBakeOptions bake;
        bake.ao_samples = 40;
        bake.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(out, bake);
        auto age = [&](Mesh& m, bool local) {
            for (size_t i = 0; i < m.positions.size(); ++i) {
                Vec3 p = m.positions[i] + offset;
                auto& a = m.attrs[i];
                if (local)
                    a.height_above_ground = 3;
                float upright = 1 - smoothstep(.25f, .8f, std::abs(m.normals[i].z));
                float patch = value_noise(p * Vec3{5, 5, .7f});
                a.drip_factor =
                    std::max(a.drip_factor, env.weathering * upright * smoothstep(.35f, .8f, patch));
                a.wear = std::max(a.wear, env.weathering * (.12f + .3f * env.age * value_noise(p * 2.3f)));
                a.wear = std::max(a.wear, env.burn_severity * smoothstep(3.5f, .2f, a.height_above_ground));
                a.moisture =
                    std::max(a.moisture, .3f * env.moisture * smoothstep(.5f, .02f, a.height_above_ground));
            }
        };
        for (auto& m : out.meshes)
            age(m, false);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                age(m, true);
    }

    // Release the growth slack left by incremental assembly.
    void compact() {
        auto fit = [](Mesh& m) {
            auto each = [](auto&... v) { (v.shrink_to_fit(), ...); };
            each(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts,
                 m.vertex_albedo);
        };
        for (auto& m : out.meshes)
            fit(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes)
                fit(m);
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
    }

    // Cast concrete with cement tone, tide marks and an optional stain field.
    template <class Stain> void cast(Shop m, Vec3 grime, Stain stain) {
        for (Vec3 p : m.positions) {
            float mottle = fbm(p * 1.7f + offset, 4), pore = gradient_noise(p * 19 + offset);
            float damp = smoothstep(.16f, -.02f, p.z + .09f * mottle);
            Vec3 rgb = Vec3{.262f, .249f, .222f} * (1 + .42f * mottle + .12f * pore - .38f * damp);
            float soil = saturate(stain(p)) * saturate(.75f + mottle);
            rgb = lerp(rgb, grime, soil);
            m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.16f);
        }
        out.meshes.push_back(std::move(m));
    }

    uint32_t hexbolt(Mat plated, PartId part) {
        Shop m("Hex bolt and washer", part);
        m.rod({}, Z * .003f, .0185f, plated, 14);
        m.rod(Z * .003f, Z * .013f, .0145f, plated, 6);
        m.rod(Z * .013f, Z * .022f, .008f, plated, 8);
        return prototype(std::move(m));
    }

    void fix(uint32_t bolt, Vec3 p, Vec3 n, float size = 1) {
        InstanceState st;
        float a = value_noise(p * 37 + offset);
        st.tint_scale = lerp(Vec3(1), {.55f, .34f, .2f}, env.weathering * smoothstep(.55f, .95f, a));
        out.instances[bolt].add(along(p, n) * Mat4::rotation_z(a * kTwoPi) * Mat4::scale(size), st);
    }

    // Mixed sward tile: mostly basal leaves with a few cured seed stalks.
    uint32_t sward(int id, int blades, float tile, float height, float green, PartId part) {
        Prototype p;
        p.name = "Rough grass";
        CurveSet live, dry;
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = part;
        Seed root = seed.child("sward", id);
        for (int i = 0; i < blades; ++i) {
            Rng r(root.child("blade", i));
            Vec2 q = r.disk();
            float cx = .66f * q.x, cy = .66f * q.y, thin = 1 - .5f * dot(q, q);
            // Pull blades towards tillers so the tile has clumps and gaps.
            Vec3 cell{std::floor(cx * 9), std::floor(cy * 9), float(id)};
            float pull = .55f * value_noise(cell * 3.7f);
            float ox = value_noise(cell * 5.1f + X * 9), oy = value_noise(cell * 5.1f + Y * 9);
            Vec3 a{lerpf(cx, (cell.x + ox) / 9, pull) * tile, lerpf(cy, (cell.y + oy) / 9, pull) * tile,
                   -.012f};
            float h = height * thin * r.range(.45f, 1.25f), turn = r.uniform() * kTwoPi,
                  bend = r.range(.15f, .8f) * h;
            float w = r.range(.0011f, .0026f), tint = r.range(-.9f, .9f);
            Vec3 lean = radial(turn) * bend + X * (.22f * h * (1 + env.wind_damage));
            auto& set = r.chance(green) ? live : dry;
            set.add_strand({a, a + lean * .22f + Z * (h * .58f), a + lean * .62f + Z * (h * .88f),
                            a + lean + Z * (h * .93f)},
                           {w, w * .85f, w * .5f, .0002f}, tint);
        }
        for (auto* c : {&live, &dry})
            if (!c->empty())
                p.curves.push_back(std::move(*c));
        return prototype(std::move(p));
    }

    float greenness() const {
        float growing = smoothstep(.08f, .3f, env.season) * (1 - .75f * smoothstep(.62f, .95f, env.season));
        return saturate((.3f + .55f * growing + .25f * env.moisture) * (1 - .9f * env.burn_severity));
    }

    // Clumped cover beyond `edge`, which is positive outside the graded area.
    template <class Edge> void meadow(const std::vector<uint32_t>& tufts, int count, float radius, Edge edge) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("tuft", i));
            Vec2 q = r.disk();
            Vec3 p{q.x * radius, q.y * radius, 0};
            float d = edge(p), size = r.range(1, 1.75f), spin = r.uniform() * kTwoPi,
                  tone = r.range(.93f, 1.05f);
            int kind = r.range_int(0, int(tufts.size()) - 1);
            float patch = fbm(p * .3f + offset, 3);
            float cover = smoothstep(-.45f, .25f, d) *
                          lerpf(1, .72f + .28f * smoothstep(-.6f, .05f, patch), smoothstep(.5f, 3, d));
            float far = smoothstep(.35f * radius, radius, length(p));
            if (!r.chance(cover * (1 - far * far)))
                continue;
            InstanceState st;
            // Low, dull tufts at the limit dissolve into the terrain colour.
            st.tint_scale = lerp(Vec3{1 + .45f * patch, .93f, .8f}, Vec3{.72f, .78f, .72f}, far) *
                            (tone * (1 + .35f * patch));
            float rise = lerpf(.5f, 1.25f, saturate(d * .5f)) * (1 + .4f * patch) * (1 - .75f * far) *
                         (1 - .5f * env.snow_load);
            p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
            out.instances[tufts[kind]].add(
                Mat4::translation(p) * Mat4::rotation_z(spin) * Mat4::scale(Vec3{size, size, rise}), st);
        }
    }

    // Compacted base with a frayed edge. `edge` is positive outside the yard.
    template <class Edge>
    void base(const char* label, Vec2 reach, float step, Vec3 tone, Mat mat, PartId part, Edge edge) {
        Mesh m;
        m.name = label;
        m.default_material = mat;
        m.default_part = part;
        int nx = int(2 * reach.x / step), ny = int(2 * reach.y / step);
        std::vector<float> d;
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{reach.x * (2.f * i / nx - 1), reach.y * (2.f * j / ny - 1), 0};
                d.push_back(edge(p));
                float mottle = fbm(p * .9f + offset, 4), grit = gradient_noise(p * 7 + offset);
                p.z = .008f * mottle - .07f * smoothstep(-.35f, .1f, d.back());
                m.positions.push_back(p);
                Vec3 rgb = lerp(tone * (1 + .5f * mottle + .22f * grit), {.12f, .09f, .06f},
                                .55f * smoothstep(-1.1f, 0, d.back() + .8f * mottle));
                m.vertex_albedo.emplace_back(rgb, luminance(rgb) * 1.2f);
                SurfaceAttrs a;
                a.height_above_ground = .3f;
                a.moisture = env.moisture * (.2f + .4f * smoothstep(.0f, -.3f, mottle));
                m.attrs.push_back(a);
            }
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                uint32_t a = j * (nx + 1) + i, b = a + nx + 1;
                if (std::min({d[a], d[a + 1], d[b], d[b + 1]}) > .1f)
                    continue;
                m.indices.insert(m.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_tangents(m);
        out.meshes.push_back(std::move(m));
    }

    static float rounded(Vec3 p, Vec2 reach, float r) {
        Vec2 q{std::abs(p.x) - reach.x + r, std::abs(p.y) - reach.y + r};
        return length(Vec2{std::max(q.x, 0.f), std::max(q.y, 0.f)}) + std::min(0.f, std::max(q.x, q.y)) - r;
    }

    // Overlapping stone tiles, freely turned so no lattice survives from above.
    template <class Skip>
    void spread(const std::vector<uint32_t>& tiles, Vec2 reach, float step, float z, Skip skip) {
        int nx = int(reach.x / step) + 1, ny = int(reach.y / step) + 1;
        for (int j = -ny; j <= ny; ++j)
            for (int i = -nx; i <= nx; ++i) {
                Rng r(seed.child("tile", uint64_t(j + 500) * 1000 + uint64_t(i + 500)));
                float dx = r.range(-.18f, .18f), dy = r.range(-.18f, .18f), spin = r.uniform() * kTwoPi;
                int kind = r.range_int(0, int(tiles.size()) - 1);
                Vec3 p{(i + dx) * step, (j + dy) * step, z};
                if (skip(p))
                    continue;
                InstanceState st;
                // Fines, foot traffic and drying leave broad tonal patches.
                st.tint_scale = Vec3(1 + .75f * fbm(p * .33f + offset, 4));
                out.instances[tiles[kind]].add(Mat4::translation(p) * Mat4::rotation_z(spin), st);
            }
    }
};

// Doors face +Y. The oil tank and its cooling fins stand behind at -Y.
struct PadMount : Site {
    PartId shell = out.register_part("Cabinet and doors", "transformer.enclosure");
    PartId tank = out.register_part("Tank and cooling fins", "transformer.tank");
    PartId latch = out.register_part("Handle, padlock and hinges", "transformer.hardware");
    PartId decal = out.register_part("Warning decals", "transformer.sign");
    PartId slab = out.register_part("Precast pad", "foundation.concrete");
    PartId bollard = out.register_part("Crash bollards", "utility.bollard");
    PartId mulch = out.register_part("Bark mulch", "terrain.mulch");
    PartId lawn = out.register_part("Lawn", "vegetation.grass");
    PartId shrub = out.register_part("Boxwood", "vegetation.shrub");
    Mat green, dark, zincs, brass, white, orange, black, yellow, cement, bark, leaf, steel, soil, rust;
    uint32_t bolt;
    float w = .9f, front = .76f, seam = .12f, rear = -.42f, top = 1.48f;

    static constexpr float deck = .16f, bedX = 2.15f, bedY = 1.95f;

    PadMount(AssetGeometry& asset, Seed root, const AssetParams& params, const EnvState& state)
        : Site(asset, root, state) {
        float fade = env.age * env.weathering;
        w = .5f * clampf(params.get_float("width", 1.8f), 1.2f, 2.4f);
        Vec3 coat{.046f, .067f, .032f};
        if (params.get_string("color", "olive") == "gray")
            coat = {.2f, .215f, .21f};
        coat = lerp(coat, Vec3{1.2f, 1.1f, 1.05f} * (1.25f * luminance(coat)), .35f * fade);
        green = paint("padmount_olive_enamel", coat, .24f, .4f + .2f * fade, .22f);
        dark = paint("padmount_shadowed_joint", coat * .32f, .08f, .75f, 0);
        zincs = zinc("padmount_zinc_hardware", .33f, .45f, .65f);
        steel = zinc("padmount_stainless_handle", .46f, .3f, .85f);
        brass = finish("padmount_brass_padlock", B::GalvanizedSteel, {.36f, .22f, .07f}, .45f, .36f, .8f);
        white = finish("padmount_label_white", B::DefaultNeutral, {.6f, .6f, .56f}, .65f, .42f);
        orange = finish("padmount_label_orange", B::DefaultNeutral, {.56f, .135f, .012f}, .6f, .42f);
        black = finish("padmount_label_black", B::DefaultNeutral, {.014f, .014f, .014f}, .03f, .45f);
        yellow = paint("padmount_safety_yellow", lerp({.57f, .33f, .012f}, {.5f, .33f, .07f}, fade), .58f, .46f,
                       .15f);
        cement = finish("padmount_precast_concrete", B::LimeMortar, {.262f, .249f, .222f}, .29f, .84f);
        bark = finish("padmount_bark_chip", B::WeatheredTimber, {.075f, .04f, .022f}, .17f, .9f);
        soil = finish("padmount_bed_soil", B::DampSoil, {.045f, .03f, .019f}, .08f, .93f);
        rust = mat_id(B::RustedSteel);
        auto m = out.custom_materials.get(mat_id(B::LiveGrass));
        m.name = "padmount_boxwood_leaf";
        m.reflectance = Spectrum12::from_rgb_and_nir({.034f, .069f, .018f}, .5f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.022f, .06f, .008f}, .33f);
        m.coat_weight = .3f;
        leaf = out.custom_materials.register_material(m);
        bolt = hexbolt(zincs, latch);
    }

    void cabinet() {
        Shop m("Terminal compartment", shell);
        float mid = (deck + top) * .5f, half = (top - deck) * .5f;
        // Sill, side sheets and the sloped hood that sheds rain past the doors.
        m.plate({0, (front + seam) * .5f - .02f, deck + .035f}, {w, (front - seam) * .5f - .02f, .035f}, green,
                .1f);
        for (float s : sides)
            m.plate({s * (w - .012f), (front + seam) * .5f - .015f, mid},
                    {.012f, (front - seam) * .5f - .015f, half - .01f}, green, .09f);
        m.box({0, front - .1f, mid}, {w - .03f, .02f, half - .05f}, dark, .002f);
        std::vector<Vec2> hood{{seam - .01f, 0},
                               {front + .035f, -.065f},
                               {front + .035f, -.028f},
                               {front + .025f, -.018f},
                               {seam - .01f, .05f}};
        m.prism(Mat4::from_basis(Y, Z, X, {-w - .022f, 0, top}), hood, {.42f, -.008f}, 2 * w + .044f, green);
        for (float s : sides)
            m.box({s * (w + .012f), front - .02f, top - .1f}, {.01f, .055f, .05f}, green, .005f);

        // Left door overlaps the right at the astragal, both with folded edges.
        float low = deck + .078f, high = top - .078f, cz = (low + high) * .5f, hz = (high - low) * .5f;
        for (float s : sides) {
            float x = s * w * .5f;
            m.plate({x, front - .012f, cz}, {w * .5f - .007f, .012f, hz}, green, .07f);
            m.box({x, front + .002f, cz}, {w * .5f - .05f, .005f, hz - .045f}, green, .0045f);
            for (float z : {low + .13f, cz, high - .13f}) {
                m.default_part = latch;
                m.rod({s * (w + .006f), front - .004f, z - .055f}, {s * (w + .006f), front - .004f, z + .055f},
                      .0105f, green, 14);
                m.rod({s * (w + .006f), front - .004f, z - .001f}, {s * (w + .006f), front - .004f, z + .001f},
                      .0125f, dark, 14);
                m.default_part = shell;
            }
        }
        m.box({-.012f, front + .004f, cz}, {.024f, .008f, hz}, green, .003f);
        // Recessed latch pocket: a dark well inside a pressed bezel.
        m.default_part = latch;
        Vec3 pocket{.115f, front + .008f, cz + .06f};
        m.box(pocket, {.062f, .0035f, .118f}, dark, .002f);
        for (float s : sides) {
            m.box(pocket + X * (s * .066f), {.007f, .009f, .13f}, green, .004f);
            m.box(pocket + Z * (s * .124f), {.073f, .009f, .007f}, green, .004f);
        }
        m.rod(pocket + Vec3{.012f, 0, .045f}, pocket + Vec3{.012f, .02f, .045f}, .019f, steel, 20);
        m.pipe({pocket + Vec3{.012f, .018f, .045f}, pocket + Vec3{.012f, .024f, -.02f},
                pocket + Vec3{.012f, .021f, -.082f}},
               .0085f, steel, .02f, 12);
        // Pentahead bolt under its hood, then the utility padlock.
        m.rod(pocket + Vec3{-.03f, 0, .03f}, pocket + Vec3{-.03f, .014f, .03f}, .017f, steel, 5);
        m.pipe({pocket + Vec3{-.012f, .014f, -.048f}, pocket + Vec3{-.012f, .016f, -.02f},
                pocket + Vec3{.032f, .016f, -.02f}, pocket + Vec3{.032f, .014f, -.048f}},
               .0045f, steel, .02f, 10);
        m.box(pocket + Vec3{.01f, .016f, -.072f}, {.029f, .0125f, .025f}, brass, .005f);
        m.rod(pocket + Vec3{.01f, .028f, -.078f}, pocket + Vec3{.01f, .0295f, -.078f}, .006f, black, 12);

        m.default_part = shell;
        for (float s : sides)
            for (float z : {.5f, 1.2f})
                fix(bolt, {s * w, seam + .06f, z}, X * s, .75f);
        // Oil tank with a welded lid, lifting bosses and a filled seam to the front.
        m.default_part = tank;
        m.plate({0, (seam + rear) * .5f, mid - .012f}, {w - .035f, (seam - rear) * .5f, half - .012f}, green,
                .085f);
        m.plate({0, (seam + rear) * .5f, top + .012f}, {w + .005f, (seam - rear) * .5f + .03f, .014f}, green,
                .1f);
        for (float s : sides) {
            m.box({s * (w - .012f), seam - .02f, mid}, {.02f, .022f, half}, green, .006f);
            for (float y : {rear + .09f, seam - .11f}) {
                m.rod({s * (w - .04f), y, top - .16f}, {s * (w + .012f), y, top - .16f}, .034f, green, 22);
                m.rod({s * (w + .012f), y, top - .16f}, {s * (w + .018f), y, top - .16f}, .018f, dark, 16);
            }
        }
        for (int i = 0; i < 9; ++i)
            fix(bolt, {(w - .06f) * (i / 4.f - 1), seam - .03f, top + .026f}, Z, .62f);
        for (int i = 0; i < 9; ++i)
            fix(bolt, {(w - .06f) * (i / 4.f - 1), rear + .02f, top + .026f}, Z, .62f);
        m.rod({-w * .55f, -.14f, top + .02f}, {-w * .55f, -.14f, top + .05f}, .05f, green, 28);
        m.rod({-w * .55f, -.14f, top + .05f}, {-w * .55f, -.14f, top + .062f}, .034f, green, 6);
        // Hollow pressed fins welded between top and bottom oil galleries.
        int n = int((2 * w - .2f) / .062f);
        for (int i = 0; i < n; ++i) {
            float x = (w - .1f) * (2.f * i / (n - 1) - 1);
            m.box({x, rear - .14f, mid - .03f}, {.0085f, .15f, .53f}, green, .008f);
            m.box({x, rear - .14f, mid - .03f}, {.0025f, .162f, .545f}, green, .001f);
        }
        for (float z : {mid - .4f, mid + .34f})
            m.box({0, rear - .285f, z}, {w - .085f, .005f, .016f}, green, .002f);
        // Drain and sampler under a guard on the tank side.
        m.rod({-w + .03f, -.26f, deck + .12f}, {-w - .06f, -.26f, deck + .12f}, .02f, zincs, 16);
        m.rod({-w - .06f, -.26f, deck + .12f}, {-w - .08f, -.26f, deck + .12f}, .026f, brass, 6);
        for (float s : sides) {
            // Slotted hold-down cleats.
            Vec3 p{s * (w + .025f), -.05f, deck};
            m.box(p + Z * .004f, {.045f, .05f, .004f}, zincs, .001f);
            m.box(p + Vec3{-s * .02f, 0, .04f}, {.004f, .05f, .04f}, zincs, .001f);
            fix(bolt, p + Vec3{s * .02f, 0, .008f}, Z);
        }
        out.meshes.push_back(std::move(m));
    }

    void text(Shop& m, Vec3 o, Vec3 right, Vec3 n, float width, float height, int lines, Mat ink, int id) {
        // Lettering is resolved as word-length strokes at this scale.
        for (int k = 0; k < lines; ++k) {
            Rng r(seed.child("copy", id * 20 + k));
            float x = -width, z = -height * (2.f * (k + .5f) / lines - 1), limit = width * r.range(.55f, 1);
            while (x < limit) {
                float word = std::min(width * r.range(.12f, .38f), limit - x);
                if (word > .002f)
                    m.box(o + right * (x + word * .5f) + Z * z + n * .0006f, {.5f, .5f, .5f}, ink, 0,
                          Mat4::from_basis(right, n, Z, {}) *
                              Mat4::scale(Vec3{word, .0006f, height * .95f / lines}));
                x += word + width * .06f;
            }
        }
    }

    void signage() {
        Shop m("Decals", decal);
        auto notice = [&](Vec3 o, Vec3 right, Vec3 n, float a, float b, Mat heading, int id) {
            auto turn = Mat4::from_basis(right, n, Z, {});
            m.box(o, {a, .0008f, b}, white, .0003f, turn);
            m.box(o + Z * (b * .66f) + n * .0006f, {a * .95f, .0006f, b * .28f}, heading, .0002f, turn);
            // Alert triangle with its exclamation stroke.
            auto face = Mat4::from_basis(right, Z, -n, o + Z * (b * .64f) - right * (a * .66f) + n * .0022f);
            float s = b * .23f;
            m.prism(face, {{-s, -.8f * s}, {s, -.8f * s}, {0, .95f * s}}, {0, 0}, .0006f, white);
            m.box(o + Z * (b * .66f) - right * (a * .66f) + n * .0026f, {s * .13f, .0004f, s * .34f}, heading,
                  0, turn);
            text(m, o + Z * (b * .65f) + right * (a * .28f) + n * .001f, right, n, a * .56f, b * .16f, 1, white,
                 id);
            text(m, o - Z * (b * .1f) + right * (a * .3f) + n * .0006f, right, n, a * .6f, b * .33f, 4, black,
                 id + 1);
            text(m, o - Z * (b * .72f) + n * .0006f, right, n, a * .85f, b * .16f, 2, black, id + 2);
            // Shock pictogram.
            Vec3 c = o - right * (a * .62f) - Z * (b * .1f) + n * .0012f;
            m.box(c, {a * .25f, .0005f, b * .3f}, black, .0002f, turn);
            auto fig = Mat4::from_basis(right, Z, -n, c + n * .0014f);
            float k = b * .26f;
            m.prism(fig,
                    {{-.1f * k, -.9f * k},
                     {.42f * k, .12f * k},
                     {.1f * k, .12f * k},
                     {.35f * k, .9f * k},
                     {-.38f * k, -.08f * k},
                     {-.04f * k, -.08f * k}},
                    {.02f * k, .02f * k}, .0005f, white);
        };
        notice({-w * .52f, front + .0085f, 1.1f}, -X, Y, .15f, .115f, orange, 0);
        notice({-w - .0008f, .38f, 1.08f}, Y, -X, .09f, .07f, orange, 9);
        notice({w + .0008f, .38f, 1.08f}, -Y, X, .09f, .07f, orange, 13);
        // Stencilled asset number and phase tag.
        Rng r(seed.child("number"));
        constexpr int digits[] = {63, 6, 91, 79, 102, 109, 125, 7, 127, 111};
        for (int i = 0; i < 6; ++i) {
            int mask = digits[r.range_int(0, 9)];
            Vec3 o{w * .56f + .13f - .052f * i, front + .0085f, 1.14f};
            constexpr Vec2 node[] = {{-1, 2}, {1, 2}, {1, 0}, {1, -2}, {-1, -2}, {-1, 0}};
            constexpr int stroke[][2] = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0}, {5, 2}};
            for (int k = 0; k < 7; ++k) {
                if (!(mask & (1 << k)))
                    continue;
                auto at = [&](Vec2 p) { return o + Vec3{-p.x * .0145f, 0, p.y * .0155f}; };
                m.bar(at(node[stroke[k][0]]), at(node[stroke[k][1]]), Y, .0065f, .0008f, yellow, 0);
            }
        }
        m.box({w * .56f, front + .0086f, .62f}, {.055f, .0006f, .038f}, steel, .0002f);
        text(m, {w * .56f, front + .0095f, .62f}, -X, Y, .045f, .028f, 4, black, 40);
        out.meshes.push_back(std::move(m));
    }

    void footing() {
        Shop m("Beveled precast pad", slab);
        float px = w + .17f, y0 = rear - .42f, y1 = front + .19f, cy = (y0 + y1) * .5f, py = (y1 - y0) * .5f;
        constexpr float bevel = .035f;
        m.plate({0, cy, deck - bevel - .19f}, {px, py, .19f}, cement, .07f);
        // The chamfer is four mitred skirts under a flat top.
        Mesh cap;
        cap.default_part = slab;
        cap.default_material = cement;
        auto quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d, int nu, int nv) {
            uint32_t k = cap.positions.size();
            Vec3 n = normalize(cross(b - a, d - a));
            for (int j = 0; j <= nv; ++j)
                for (int i = 0; i <= nu; ++i) {
                    float u = float(i) / nu, v = float(j) / nv;
                    cap.positions.push_back(lerp(lerp(a, b, u), lerp(d, c, u), v));
                    cap.normals.push_back(n);
                    if (i == nu || j == nv)
                        continue;
                    uint32_t q = k + j * (nu + 1) + i, s = q + nu + 1;
                    cap.indices.insert(cap.indices.end(), {q, q + 1, s + 1, q, s + 1, s});
                }
        };
        auto corner = [&](int i, float in, float z) {
            float sx = i == 0 || i == 3 ? -1 : 1, sy = i < 2 ? -1 : 1;
            return Vec3{sx * (px - in), cy + sy * (py - in), z};
        };
        for (int i = 0; i < 4; ++i) {
            int j = (i + 1) % 4;
            quad(corner(i, 0, deck - bevel), corner(j, 0, deck - bevel), corner(j, bevel, deck),
                 corner(i, bevel, deck), 32, 1);
        }
        quad(corner(0, bevel, deck), corner(1, bevel, deck), corner(2, bevel, deck), corner(3, bevel, deck), 36,
             32);
        geom_ops::compute_tangents(cap);
        geom_ops::append_mesh(m, cap);
        cast(std::move(m), {.07f, .052f, .034f}, [&](Vec3 p) {
            float splash = smoothstep(.12f, .0f, p.z + .05f * fbm(p * 5 + offset, 3));
            float drip = smoothstep(
                .09f, .01f, std::abs(std::max(std::abs(p.x) - w, std::max(p.y - front, rear - p.y)) - .05f));
            return .55f * splash + env.weathering * .5f * drip * smoothstep(.3f, .7f, value_noise(p * 8));
        });
    }

    void bollards() {
        Shop pipe("Concrete-filled bollard", bollard);
        constexpr float r = .084f, h = 1.12f;
        std::vector<Vec2> skin{{r, -.45f}};
        for (int i = 0; i <= 16; ++i)
            skin.push_back({r, h * i / 16});
        skin.push_back({r - .009f, h + .003f});
        pipe.lathe({}, skin, yellow, 40);
        std::vector<Vec2> dome;
        for (int i = 0; i <= 7; ++i)
            dome.push_back({(r - .008f) * std::cos(i * kPi / 14), h + .034f * std::sin(i * kPi / 14)});
        pipe.lathe({}, dome, cement, 40);
        for (float z : {.84f, .96f})
            pipe.lathe({}, {{r, z}, {r + .0012f, z + .001f}, {r + .0012f, z + .049f}, {r, z + .05f}}, white,
                       40);
        // Shallow paint losses at bumper height, down to oxidised pipe.
        for (int i = 0; i < 26; ++i) {
            Rng g(seed.child("chip", i));
            float a = g.uniform() * kTwoPi, z = i < 16 ? g.range(.42f, .66f) : g.range(.01f, .12f);
            float half = g.range(.004f, .015f) * (.4f + env.weathering), tall = half * g.range(.3f, 1.1f);
            Vec3 d = radial(a);
            pipe.prism(Mat4::from_basis(cross(Z, d), Z, d, d * (r - .0006f) + Z * z),
                       {{-half, 0},
                        {-.4f * half, -tall},
                        {.6f * half, -.7f * tall},
                        {half, .1f * tall},
                        {.3f * half, tall},
                        {-.6f * half, .8f * tall}},
                       {0, 0}, .0012f, rust);
        }
        uint32_t id = prototype(std::move(pipe));
        Shop collar("Bollard footings", slab);
        int k = 0;
        for (float x : sides)
            for (Vec2 row : {Vec2{front + .66f, 1}, Vec2{rear - .62f, 0}}) {
                Rng g(seed.child("bollard", k++));
                float tipX = g.range(-.016f, .016f), tipY = g.range(-.016f, .016f), spin = g.uniform() * kTwoPi,
                      sink = g.range(-.02f, .015f);
                Vec3 p{x * (w + .42f), row.x, 0};
                InstanceState st;
                st.tint_scale = Vec3(g.range(.88f, 1.05f));
                out.instances[id].add(Mat4::translation(p + Z * sink) * Mat4::rotation_x(tipX) *
                                          Mat4::rotation_y(tipY) * Mat4::rotation_z(spin),
                                      st);
                collar.lathe(Mat4::translation(p),
                             {{.19f, -.4f}, {.19f, .02f}, {.18f, .032f}, {.12f, .042f}, {.08f, .046f}}, cement,
                             40);
            }
        cast(std::move(collar), {.07f, .052f, .034f},
             [&](Vec3 p) { return .5f * value_noise(p * 14 + offset); });
    }

    static float bed(Vec3 p, Vec3 o) {
        // A gardener's oval rather than a surveyed rectangle.
        Vec3 q = (p - Y * .06f) / Vec3{bedX, bedY, 1};
        float r = std::pow(std::pow(std::abs(q.x), 3.2f) + std::pow(std::abs(q.y), 3.2f), 1 / 3.2f);
        return (r - 1) * bedY + .09f * gradient_noise(p * 1.1f + o);
    }

    void landscape() {
        auto edge = [&](Vec3 p) { return bed(p, offset); };
        Mesh ground;
        ground.name = "Raised planting bed";
        ground.default_material = soil;
        ground.default_part = mulch;
        constexpr int n = 96;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{2.7f * (2.f * i / n - 1), 2.5f * (2.f * j / n - 1) + .06f, 0};
                float d = edge(p);
                p.z = lerpf(-.09f, .035f + .022f * fbm(p * 3 + offset, 3), smoothstep(.04f, -.16f, d));
                ground.positions.push_back(p);
                if (i == n || j == n || d > .22f)
                    continue;
                uint32_t a = j * (n + 1) + i, b = a + n + 1;
                ground.indices.insert(ground.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
            }
        geom_ops::compute_tangents(ground);
        geom_ops::ensure_attrs(ground);
        out.meshes.push_back(std::move(ground));

        std::vector<uint32_t> chips, blades;
        for (int v = 0; v < 3; ++v) {
            Shop pile("Shredded bark", mulch);
            for (int i = 0; i < 620; ++i) {
                Rng r(seed.child("bark", v * 1000 + i));
                float x = r.range(-.25f, .25f), y = r.range(-.25f, .25f), z = r.range(-.002f, .019f);
                float len = r.range(.007f, .034f), wide = r.range(.0025f, .0085f),
                      thick = r.range(.0012f, .0034f);
                float yaw = r.uniform() * kTwoPi, tip = r.range(-.5f, .5f), roll = r.range(-.6f, .6f),
                      tone = r.range(.45f, 1.65f), gray = r.uniform();
                Vec3 rgb =
                    lerp({.082f, .041f, .021f}, {.12f, .092f, .068f}, gray * gray * (.35f + .6f * env.age)) *
                    tone;
                Mesh chip = geom_ops::make_box({len, wide, thick}, bark, mulch);
                for (auto& p : chip.positions)
                    p.y *= 1 - .55f * smoothstep(-.2f * len, len, p.x);
                geom_ops::compute_normals(chip);
                chip.vertex_albedo.assign(chip.positions.size(), Vec4(rgb, luminance(rgb) * 2.2f + .06f));
                geom_ops::append_mesh(pile, chip,
                                      Mat4::translation({x, y, z}) * Mat4::rotation_z(yaw) *
                                          Mat4::rotation_y(tip) * Mat4::rotation_x(roll));
            }
            chips.push_back(prototype(std::move(pile)));
        }
        float px = w + .17f, y0 = rear - .42f, y1 = front + .19f;
        auto onPad = [&](Vec3 p) { return std::abs(p.x) < px - .22f && p.y > y0 + .22f && p.y < y1 - .22f; };
        spread(chips, {2.5f, 2.4f}, .3f, .04f, [&](Vec3 p) { return edge(p) > -.09f || onPad(p); });

        // Mown turf outside a spade-cut border.
        for (int v = 0; v < 4; ++v)
            blades.push_back(sward(v, 2300, .5f, .062f, saturate(greenness() + .18f), lawn));
        for (int j = -34; j <= 34; ++j)
            for (int i = -34; i <= 34; ++i) {
                Rng r(seed.child("turf", uint64_t(j + 50) * 200 + uint64_t(i + 50)));
                float dx = r.range(-.05f, .05f), dy = r.range(-.05f, .05f), spin = r.uniform() * kTwoPi;
                float size = r.range(.95f, 1.15f), tone = r.range(.84f, 1.08f);
                int kind = r.range_int(0, 3);
                Vec3 p{i * .33f + dx, j * .33f + dy, 0};
                float d = edge(p), far = length(p), patch = fbm(p * .5f + offset, 3);
                if (d < .24f || r.chance(smoothstep(8.6f, 11.4f, far)))
                    continue;
                InstanceState st;
                st.tint_scale = Vec3{1.02f + .7f * std::max(0.f, patch), 1, .92f} * tone;
                float mow = 1 + .5f * patch + .5f * smoothstep(.5f, .2f, d);
                p.z = geom_ops::sample_terrain_height(p.x, p.y, out.terrain_hint, out.cutouts, seed);
                out.instances[blades[kind]].add(
                    Mat4::translation(p) * Mat4::rotation_z(spin) *
                        Mat4::scale(Vec3{size, size, mow * (1 - .5f * env.snow_load)}),
                    st);
            }
        for (int i = 0; i < 230; ++i) {
            // Untrimmed fringe leaning in over the cut edge.
            Rng r(seed.child("fringe", i));
            float a = (i + r.uniform()) * kTwoPi / 230, size = r.range(.22f, .5f), lap = r.range(.02f, .13f),
                  spin = r.uniform() * kTwoPi;
            Vec3 p = radial(a) * 1.4f;
            for (int k = 0; k < 40 && edge(p) < lap; ++k)
                p += radial(a) * .05f;
            out.instances[blades[i % 4]].add(Mat4::translation(p - Z * .01f) * Mat4::rotation_z(spin) *
                                             Mat4::scale(Vec3{size, size, .75f + size}));
        }
        shrubs();
    }

    void shrubs() {
        // Clipped boxwood: leaves cluster on a shell around visible twigs.
        Prototype p;
        p.name = "Boxwood";
        Mesh foliage;
        foliage.default_material = leaf;
        foliage.default_part = shrub;
        foliage.double_sided = true;
        CurveSet twigs = wire("Boxwood twigs", mat_id(B::WeatheredTimber), shrub);
        for (int i = 0; i < 420; ++i) {
            Rng r(seed.child("twig", i));
            Vec3 d = r.unit_sphere();
            d.z = std::abs(d.z) * .95f - .18f;
            d = normalize(d);
            float reach = r.range(.72f, 1.06f) * (1 + .13f * gradient_noise(d * 3 + offset));
            Vec3 tip = d * Vec3{.31f, .31f, .33f} * reach + Z * .16f;
            Vec3 root{d.x * .03f, d.y * .03f, .02f};
            Vec3 bend = lerp(root, tip, .55f) + Z * .03f;
            twigs.add_strand({root, root, bend, tip}, {.0032f, .003f, .002f, .0008f}, r.range(-.5f, .5f));
            for (int k = 0; k < 34; ++k) {
                float t = r.range(.62f, 1.05f), roll = r.uniform() * kTwoPi, size = r.range(.0075f, .0135f),
                      jitter = r.range(-.8f, .8f);
                Vec3 c = lerp(bend, tip, t) + r.unit_sphere() * .026f;
                Vec3 u = normalize(d + r.unit_sphere() * .9f), f = normalize(cross(u, radial(roll) + Z * .3f)),
                     n = cross(u, f);
                uint32_t b = foliage.positions.size();
                for (Vec3 q :
                     {c, c + u * (.9f * size) + f * (.52f * size) + n * (.14f * size), c + u * (2 * size),
                      c + u * (.9f * size) - f * (.52f * size) + n * (.14f * size)}) {
                    foliage.positions.push_back(q);
                    foliage.normals.push_back(n);
                    SurfaceAttrs a;
                    a.color_jitter = jitter;
                    a.ao = smoothstep(.1f, .34f, length((q - Z * .16f)));
                    foliage.attrs.push_back(a);
                }
                foliage.uvs.insert(foliage.uvs.end(), {{.5f, 0}, {1, .5f}, {.5f, 1}, {0, .5f}});
                foliage.indices.insert(foliage.indices.end(), {b, b + 1, b + 2, b, b + 2, b + 3});
            }
        }
        geom_ops::compute_tangents(foliage);
        p.meshes.push_back(std::move(foliage));
        p.curves.push_back(std::move(twigs));
        uint32_t id = prototype(std::move(p));
        int k = 0;
        for (Vec3 q : {Vec3{-1.62f, -1.02f, .02f}, Vec3{-1.72f, -.32f, .02f}, Vec3{1.64f, -.95f, .02f},
                       Vec3{1.74f, -.26f, .02f}, Vec3{.42f, -1.5f, .02f}, Vec3{-.38f, -1.52f, .02f}}) {
            Rng r(seed.child("shrub", k++));
            float size = r.range(.78f, 1.08f), spin = r.uniform() * kTwoPi, tall = r.range(.85f, 1.05f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.8f, 1.1f));
            out.instances[id].add(
                Mat4::translation(q) * Mat4::rotation_z(spin) * Mat4::scale(Vec3{size, size, size * tall}), st);
        }
    }

    void build() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = .72f;
        h.preferred_camera_dist = 6;
        h.patch_radius = 30;
        h.slope_deg = .8f;
        h.relief_amplitude = .06f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 6;
        h.scatter_grass = false;
        CutoutVolume cut;
        cut.half_extents = {bedX + .1f, bedY + .1f, 1};
        cut.target_z = -.03f;
        cut.blend_width = 1.2f;
        cut.surface_material = mat_id(B::DampSoil);
        out.cutouts.push_back(cut);
        cabinet();
        signage();
        footing();
        bollards();
        weather();
        out.bounds = geom_ops::compute_asset_bounds(out);
        landscape();
        compact();
        out.estimated_mass_kg = 5400;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "pad_mounted_transformer_box";
    out.category = "structure.utility";
    PadMount(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "pad_mounted_transformer_box", "structure.utility",
    "Olive-green pad-mounted distribution transformer with crash bollards in a mulched lawn bed", generate)
