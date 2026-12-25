#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Mat4 yaw(float a) { return Mat4::rotation_z(a); }
Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

// Regular grid with its own normal chart, so neighbouring patches keep a hard arris.
template <class F> void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

// Drops the attributes the shader can derive and returns the slack capacity.
void trim(Mesh& m) {
    m.tangents.clear();
    m.uvs.clear();
    m.tangents.shrink_to_fit();
    m.uvs.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_parts.shrink_to_fit();
    m.face_materials.shrink_to_fit();
}

// Appends hard-surface parts to one mesh, with a finish and semantic ID per face.
struct Frame {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Frame local(const Mat4& m) const { return {mesh, part, xf * m}; }
    Frame as(PartId p) const { return {mesh, p, xf}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, xf, tint); }
    void box(Vec3 c, Vec3 size, M mat, float bevel = .002f, float tint = 0) const {
        local(at(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, M mat, int n = 12, float tip = -1) const {
        auto f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, tip < 0 ? r : tip, length(b - a), n, 1, mat, part));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, M mat, Vec3 up = Z, float bevel = .002f) const {
        Vec3 u = normalize(b - a), v = normalize(cross(up, u));
        local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h}, mat, bevel);
    }
    void tube(const std::vector<Vec3>& path, float r, M mat, int n = 12, int steps = 5) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; ++i) ring.push_back({r * std::cos(kTwoPi * i / n), r * std::sin(kTwoPi * i / n)});
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
    // Surface of revolution from a (radius, height) section, one chart per segment.
    void lathe(const std::vector<Vec2>& section, int n, M mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (size_t i = 0; i + 1 < section.size(); ++i)
            patch(m, n, 1, [&](float u, float v) {
                Vec2 p = section[i] * (1 - v) + section[i + 1] * v;
                return radial(u == 1 ? 0 : u * kTwoPi) * p.x + Z * p.y;
            });
        geom_ops::compute_normals(m);
        add(m);
    }
};

struct Wood {
    Vec3 heart, silver; // sheltered heartwood and photo-degraded surface, linear RGB
    float nir_heart, nir_silver;
    float grey; // mean progress from heart to silver
    M mat;
};

std::vector<Vec2> squared(float w, float h, float bevel) {
    float y = w / 2, z = h / 2, a = y - bevel, b = z - bevel;
    return {{y, -b}, {y, b}, {a, z}, {-a, z}, {-y, b}, {-y, -b}, {-a, -z}, {a, -z}};
}

// The shader's wood grain follows world Z. Members lie at every angle, so the
// figure is evaluated in each log's own frame and stored as vertex reflectance.
struct Timber {
    Mesh& mesh;

    // Convex section, counterclockwise in local YZ. The grain runs along X.
    template <class Paint>
    void stock(const Mat4& xf, float len, const std::vector<Vec2>& section, PartId part, const Wood& w, Seed key,
               float strip, float bow, Paint paint) const {
        Mesh m;
        m.default_material = w.mat;
        m.default_part = part;
        Rng r(key);
        Vec3 off = r.unit_sphere() * 40;
        float tone = r.normal(0, .13f), drift = r.normal(0, .12f), pitch = r.range(150, 330);
        float sweep = bow * r.range(-1, 1), wind = bow * r.range(-1, 1);
        float py = r.range(-.09f, .09f), pz = r.range(-.16f, -.02f);
        std::array<Vec3, 3> knots;
        for (auto& k : knots) {
            float a = r.range(-.48f, .48f), b = r.uniform();
            Vec2 s = section[size_t(b * section.size()) % section.size()];
            k = {a * len, s.x * .6f, s.y};
        }
        int nl = std::clamp(int(len / .16f), 2, 26);
        std::vector<Vec3> raw;
        auto emit = [&](Vec3 p) {
            raw.push_back(p);
            float t = 2 * p.x / len;
            return p + Vec3{0, sweep * (t * t - .33f), wind * (t * t - .33f)};
        };
        size_t n = section.size();
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = section[i], b = section[(i + 1) % n];
            int nw = std::clamp(int(length(b - a) / strip + .5f), 1, 40);
            patch(m, nw, nl, [&](float u, float v) {
                Vec2 q = a * (1 - u) + b * u;
                return emit({(v - .5f) * len, q.x, q.y});
            });
        }
        Vec2 mid;
        for (Vec2 p : section) mid += p * (1.f / n);
        int rings = strip > .02f ? 1 : 3;
        for (float s : {-1.f, 1.f})
            for (size_t i = 0; i < n; ++i) {
                Vec2 a = section[i], b = section[(i + 1) % n];
                patch(m, rings, std::clamp(int(length(b - a) / strip + .5f), 1, 12), [&](float u, float v) {
                    Vec2 q = mid * (1 - u) + (a * (1 - v) + b * v) * u;
                    return emit({s * len / 2, q.x, q.y});
                }, s < 0);
            }
        geom_ops::compute_normals(m);
        m.vertex_albedo.reserve(raw.size());
        for (Vec3 p : raw) {
            Vec3 q = p + off;
            float wander = .013f * gradient_noise({q.x * 1.3f, q.y * 5, q.z * 5});
            float ring = std::sin(pitch * (std::hypot(p.y - py, p.z - pz) + wander));
            float fibre = fbm({q.x * 1.9f, (q.y + wander) * 83, (q.z + wander) * 83}, 3);
            float cloud = fbm({q.x * 1.3f, q.y * 7, q.z * 7}, 3);
            float check = smoothstep(.33f, .52f, gradient_noise({q.x * .9f, q.y * 61, q.z * 61}));
            float tip = smoothstep(.13f, 0, len / 2 - std::abs(p.x));
            bool end = std::abs(p.x) > .4999f * len;
            float grey = saturate(w.grey + drift + .6f * cloud + .25f * fibre);
            float gain = 1 + tone + .55f * fibre + .11f * ring + .25f * cloud - .4f * check - .15f * tip;
            for (Vec3 k : knots) {
                float d = std::hypot((p.x - k.x) * .5f, p.y - k.y, p.z - k.z);
                gain *= 1 - .5f * smoothstep(.016f, .006f, d) - .16f * smoothstep(.036f, .014f, d);
            }
            if (end) gain *= .72f;
            gain = std::max(.2f, gain);
            Vec4 c{lerp(w.heart, w.silver, grey) * gain, lerpf(w.nir_heart, w.nir_silver, grey) * lerpf(1, gain, .6f)};
            paint(p, c);
            m.vertex_albedo.push_back(c);
        }
        geom_ops::append_mesh(mesh, m, xf);
    }
    void stock(const Mat4& xf, float len, const std::vector<Vec2>& section, PartId part, const Wood& w, Seed key,
               float strip = .012f, float bow = .002f) const {
        stock(xf, len, section, part, w, key, strip, bow, [](Vec3, Vec4&) {});
    }
    // Squared member from a to b. `up` orients the height h.
    void beam(Vec3 a, Vec3 b, float w, float h, PartId part, const Wood& wood, Seed key, Vec3 up = Z,
              float bevel = .004f, float strip = .012f) const {
        Vec3 u = normalize(b - a), v = normalize(cross(up, u));
        stock(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f), length(b - a), squared(w, h, bevel), part, wood,
              key, strip);
    }
};

M finish(MaterialLibrary& lib, const char* name, B from, Vec3 rgb, float nir, float rough, D detail, float bump = .1f,
         float scale = 90) {
    auto m = lib.get(mat_id(from));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.roughness_variation = .07f;
    m.micro_detail = detail;
    m.bump_strength = bump;
    m.bump_scale = scale;
    // Porous stock takes a moisture film without turning glossy.
    m.coat_roughness = 1;
    m.ior = 1.3f;
    m.weathering_tint = rgb * .42f + Vec3{.03f, .027f, .019f};
    return lib.register_material(m);
}
M metal(MaterialLibrary& lib, const char* name, Vec3 rgb, float rough, float metallic, float coat = 0) {
    auto m = lib.get(mat_id(B::StandingSeamSteel));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, luminance(rgb) * .95f);
    m.roughness = rough;
    m.roughness_variation = .08f;
    m.metallic = metallic;
    m.anisotropy = 0;
    m.coat_weight = coat;
    m.coat_roughness = .3f;
    m.bump_strength = .02f;
    m.weathering_tint = rgb * .5f + Vec3{.04f, .028f, .018f};
    if (metallic < .3f) m.mat_class = MaterialClass::OpaqueDielectric;
    return lib.register_material(m);
}

float dormancy(const EnvState& env) {
    return std::max(smoothstep(.2f, .05f, env.season), smoothstep(.8f, .97f, env.season));
}

// Matte blades: the built-in cuticle glints too evenly across a whole bank.
M blade(MaterialLibrary& lib, bool dry) {
    const char* name = dry ? "cured_blade" : "meadow_blade";
    if (M id = lib.find_by_name(name)) return id;
    auto m = lib.get(mat_id(dry ? B::DryGrass : B::LiveGrass));
    m.name = name;
    m.coat_weight *= .4f;
    m.coat_roughness = 1;
    m.roughness = .62f;
    if (dry) m.reflectance = Spectrum12::from_rgb_and_nir({.235f, .168f, .07f}, .4f);
    return lib.register_material(m);
}

// Ribbon grasses. Blades arch away from the crown and taper to a point.
uint32_t tuft(AssetGeometry& out, Seed key, PartId part, int blades, float radius, Vec2 height, float splay, float dry,
              float width = .0019f) {
    Prototype p;
    p.name = "Grass tuft";
    p.curves.resize(2);
    for (int j = 0; j < 2; ++j) {
        p.curves[j].part = part;
        p.curves[j].material = blade(out.custom_materials, j);
    }
    for (int i = 0; i < blades; ++i) {
        Rng r(key.child("blade", i));
        Vec2 d = r.disk();
        Vec3 root = Vec3{d.x, d.y, 0} * radius - Z * .012f;
        float h = r.range(height.x, height.y), bend = r.range(.2f, 1.f) * splay;
        float w = width * r.range(.65f, 1.35f), tint = r.range(-.85f, .8f);
        Vec3 bow = (radial(i * 2.39996f) + X * .2f) * (h * bend), tip = root + Z * (h * (1 - .33f * bend)) + bow;
        p.curves[r.chance(dry)].add_strand(
            {root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f, tip},
            {w, w * .95f, w * .6f, .00015f}, tint);
    }
    return out.add_prototype(std::move(p));
}

// Turf thins and coarsens with distance, so the sward runs out to the horizon
// haze at a modest instance count. keep(x, y) returns cover, 0 on hard ground.
template <class Keep, class Level>
void sward(AssetGeometry& out, Seed key, PartId part, const EnvState& env, Vec2 half, float reach, float density,
           Vec2 height, Keep keep, Level level) {
    float dry = saturate(.06f + .6f * dormancy(env) + .12f * (1 - env.moisture) * smoothstep(.3f, .55f, env.season));
    std::array<InstanceGroup, 4> beds;
    for (int i = 0; i < 4; ++i)
        beds[i].prototype_index = tuft(out, key.child("turf", i), part, 210, .25f, height, .9f, saturate(dry * (.6f + .3f * i)));
    Vec3 phase = Rng(key.child("phase")).unit_sphere() * 23;
    float area = 4 * (half.x + reach) * (half.y + reach);
    for (int i = 0; i < int(area * density); ++i) {
        Rng r(key.child("sod", i));
        float x = r.range(-1, 1) * (half.x + reach), y = r.range(-1, 1) * (half.y + reach);
        float pick = r.uniform(), spin = r.uniform() * kTwoPi, size = r.range(.8f, 1.25f), hue = r.range(-.13f, .13f);
        int kind = r.range_int(0, 3);
        float away = std::hypot(std::max(0.f, std::abs(x) - half.x), std::max(0.f, std::abs(y) - half.y)) / reach;
        if (away >= 1) continue;
        float coarse = 1 + 1.5f * away, patchy = .7f * gradient_noise(phase + Vec3{x, y, 0} * .8f) + .6f * gradient_noise(phase + Vec3{x, y, 0} * .19f);
        float cover = keep(x, y) * smoothstep(1, .55f, away + .22f * patchy) * (1 - .8f * env.burn_severity);
        if (pick * coarse * coarse > cover * (1 + .4f * patchy)) continue;
        hue += .22f * patchy;
        InstanceState st;
        st.tint_scale = Vec3{1.04f + hue, 1.06f + .3f * hue, .93f} * (1 + .22f * patchy);
        beds[kind].add(at({x, y, level(x, y)}) * yaw(spin) *
                           Mat4::scale({coarse, coarse, size * (.6f + .4f * saturate(cover)) * (.6f + .4f * coarse) * (1 - .55f * env.snow_load)}), st);
    }
    for (auto& b : beds)
        if (b.count()) out.instances.push_back(std::move(b));
}

// The ground plane is flat and level inside the patch so parts can meet it exactly.
void level_site(AssetGeometry& out, float radius, B ground, B accent, float accent_radius) {
    auto& h = out.terrain_hint;
    h.relief_amplitude = 0;
    h.slope_deg = 0;
    h.ground_material = mat_id(ground);
    h.accent_material = mat_id(accent);
    h.accent_radius = accent_radius;
    h.patch_radius = radius;
    h.scatter_grass = false;
}

// Instanced stones in a few shapes. Sizes and tones vary per placement.
struct Stones {
    std::vector<InstanceGroup> kinds;
    Stones(AssetGeometry& out, Seed key, int count, M mat, PartId part, int detail, int planes, Vec3 radii) {
        for (int i = 0; i < count; ++i) {
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = planes;
            o.flatten_bottom = 0;
            o.material = mat;
            o.part = part;
            Prototype p;
            p.name = "Stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(key.child("shape", i), radii, o));
            kinds.emplace_back().prototype_index = out.add_prototype(std::move(p));
        }
    }
    void put(Rng& r, Vec3 p, float size, Vec3 tint, float tilt = 3, float wet = 0) {
        float a = r.uniform() * kTwoPi, b = r.range(-tilt, tilt);
        InstanceState st;
        st.tint_scale = tint;
        st.moisture = wet;
        kinds[r.range_int(0, int(kinds.size()) - 1)].add(at(p) * yaw(a) * Mat4::rotation_x(b) * Mat4::scale(size), st);
    }
    void commit(AssetGeometry& out) {
        for (auto& g : kinds)
            if (g.count()) out.instances.push_back(std::move(g));
    }
};

// Bare or loose ground laid over the terrain. The edge feathers by diving below
// grade where `mask` falls under one half, which leaves a ragged natural margin.
template <class Mask, class Colour, class Level>
void earth(Mesh& dst, Vec2 lo, Vec2 hi, float step, PartId part, M mat, float relief, Vec3 phase, Mask mask, Colour colour,
           Level level) {
    int nx = int((hi.x - lo.x) / step), ny = int((hi.y - lo.y) / step);
    Mesh grid, m;
    std::vector<float> depth;
    patch(grid, nx, ny, [&](float u, float v) {
        float x = lerpf(lo.x, hi.x, u), y = lerpf(lo.y, hi.y, v), k = mask(x, y);
        Vec3 q = phase + Vec3{x, y, 0};
        depth.push_back(k);
        return Vec3{x, y, level(x, y) + lerpf(-.035f, .014f, smoothstep(.2f, .8f, k)) +
                              relief * saturate(2 * k) * (gradient_noise(q * 3.1f) + .45f * gradient_noise(q * 11))};
    });
    geom_ops::compute_normals(grid);
    m.default_material = mat;
    m.default_part = part;
    std::vector<uint32_t> remap(grid.positions.size(), ~0u);
    for (size_t t = 0; t < grid.indices.size(); t += 3) {
        auto* v = &grid.indices[t];
        if (std::max({depth[v[0]], depth[v[1]], depth[v[2]]}) < .22f) continue;
        for (int k = 0; k < 3; ++k) {
            uint32_t& id = remap[v[k]];
            if (id == ~0u) {
                id = m.positions.size();
                Vec3 p = grid.positions[v[k]];
                m.positions.push_back(p);
                m.normals.push_back(grid.normals[v[k]]);
                m.vertex_albedo.push_back(colour(p.x, p.y, depth[v[k]]));
            }
            m.indices.push_back(id);
        }
    }
    geom_ops::append_mesh(dst, m);
}

// Ridge along X, open on all four sides. The path arrives from +Y.
struct Pavilion {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float hx = .5f * clampf(params.get_float("length", 8), 6, 14);
    float hy = .5f * clampf(params.get_float("width", 5.5f), 4, 8);
    float pitch = std::tan(deg_to_rad(clampf(params.get_float("roof_pitch_deg", 25), 14, 40)));
    float clear = clampf(params.get_float("eave_height", 2.42f), 2.2f, 3.2f);
    float slab = .1f, px = hx - .5f, py = hy - .55f;  // slab level and post lines
    float rx = hx + .28f, ry = hy + .38f;             // roof half extents
    float bearing = clear + .3f, apex = bearing + py * pitch;
    float cosine = 1 / std::sqrt(1 + pitch * pitch), run = ry / cosine;
    int bents = std::max(3, int(std::lround(px / 1.75f)) + 1);
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId paving = out.register_part("Jointed concrete slab", "ground.paving");
    PartId posts = out.register_part("Timber posts and knee braces", "building.framing");
    PartId beams = out.register_part("Headers, ties and rafters", "building.beam");
    PartId decking = out.register_part("Tongue-and-groove roof deck", "building.ceiling");
    PartId roof = out.register_part("Standing-seam roof", "building.roof");
    PartId steel = out.register_part("Post bases, gussets and bolts", "building.hardware");
    PartId table = out.register_part("Picnic tables", "furniture.table");
    PartId grill = out.register_part("Pedestal charcoal grill", "furniture.grill");
    PartId bin = out.register_part("Slatted trash receptacle", "furniture.receptacle");
    PartId gravel = out.register_part("Drip line and path", "ground.gravel");
    PartId grass = out.register_part("Park turf", "vegetation.grass");
    PartId litter = out.register_part("Leaf litter", "ground.litter");
    MaterialLibrary& lib = out.custom_materials;
    M sawn = finish(lib, "sawn_timber", B::WeatheredTimber, {.22f, .15f, .09f}, .42f, .78f, D::LimeMortar, .1f);
    M broom = finish(lib, "broomed_concrete", B::LimeMortar, {.25f, .238f, .208f}, .28f, .97f, D::LimeMortar, .16f, 110);
    M formed = finish(lib, "formed_concrete", B::LimeMortar, {.2f, .186f, .157f}, .24f, .92f, D::LimeMortar, .2f, 70);
    M stone = finish(lib, "crushed_stone", B::LimeMortar, {.2f, .182f, .155f}, .25f, .9f, D::SoilGravel, .3f, 46);
    M enamel = metal(lib, "forest_green_roof_enamel", {.019f, .046f, .029f}, .5f, .04f, .06f);
    M zinc = metal(lib, "hot_dip_galvanizing", {.31f, .318f, .32f}, .48f, .8f);
    M black = metal(lib, "black_structural_steel", {.028f, .027f, .026f}, .55f, .15f);
    M iron = metal(lib, "heat_scaled_iron", {.045f, .034f, .027f}, .74f, .2f);
    M ash = finish(lib, "spent_charcoal", B::LimeMortar, {.13f, .125f, .118f}, .12f, .96f, D::SoilGravel, .3f, 80);
    M leaf = finish(lib, "fallen_leaf", B::LimeMortar, {.19f, .09f, .03f}, .38f, .75f, D::LimeMortar, .08f, 160);
    Wood fir{{.27f, .148f, .066f}, {.215f, .18f, .138f}, .5f, .38f, .12f + .42f * wear, sawn};
    Wood sheltered{{.33f, .19f, .088f}, {.24f, .18f, .12f}, .54f, .42f, .08f + .2f * wear, sawn};
    Wood treated{{.21f, .148f, .078f}, {.205f, .182f, .147f}, .45f, .36f, .22f + .5f * wear, sawn};
    Mesh figured{}, hard{};
    Timber timber{figured};
    Frame f{hard, steel};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    float bent(int i) const { return lerpf(-px, px, float(i) / (bents - 1)); }
    // Local X follows the ridge, Y runs downslope and Z leaves the rafter soffit plane.
    Mat4 slope(float side) const {
        Vec3 u{0, side * cosine, -pitch * cosine}, n{0, side * pitch * cosine, cosine};
        return Mat4::from_basis(X * side, u, n, {0, 0, apex});
    }
    void bolt(Vec3 p, Vec3 n, float r, M mat) const {
        auto b = Basis::from_normal(n);
        auto g = f.local(Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
        g.lathe({{r * 1.9f, 0}, {r * 1.9f, r * .28f}, {0, r * .28f}}, 14, mat);
        g.lathe({{r * 1.1f, r * .25f}, {r * 1.1f, r * 1.05f}, {r * .9f, r * 1.2f}, {0, r * 1.2f}}, 6, mat);
    }

    void floor() {
        int nx = std::max(2, int(std::lround(hx / 1.0f))), ny = std::max(2, int(std::lround(hy / .92f)));
        float dx = 2 * hx / nx, dy = 2 * hy / ny;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng r(seed.child("pour", j * nx + i));
                float tone = r.range(.93f, 1.07f), settle = r.range(-.002f, .002f);
                Vec2 c{(i + .5f) * dx - hx, (j + .5f) * dy - hy};
                Mesh m;
                m.default_material = broom;
                m.default_part = paving;
                patch(m, 52, 48, [&](float u, float v) {
                    // Two extra rows at each side form the tooled joint radius.
                    auto rail = [](float t, int n, float half) {
                        int k = int(std::lround(t * n)), e = std::min(k, n - k);
                        float s = k * 2 < n ? -1.f : 1.f;
                        return e == 0 ? s * half : e == 1 ? s * (half - .006f) : e == 2 ? s * (half - .015f)
                                                 : lerpf(-half + .015f, half - .015f, (k - 2.f) / (n - 4));
                    };
                    float x = rail(u, 52, dx / 2), y = rail(v, 48, dy / 2);
                    float edge = std::min(dx / 2 - std::abs(x), dy / 2 - std::abs(y));
                    Vec3 p{c.x + x, c.y + y, slab + settle - .013f * std::pow(1 - saturate(edge / .015f), 2.f)};
                    p.z += .0012f * gradient_noise(p * 5 + phase);
                    float drag = gradient_noise({p.x * 1.6f, p.y * 95, 3}) * smoothstep(.02f, .06f, edge);
                    float cloud = fbm(p * 1.4f + phase, 4), spot = smoothstep(.34f, .52f, gradient_noise(p * 6.3f + phase));
                    float rain = smoothstep(.55f, .05f, std::min(hx - std::abs(p.x), hy - std::abs(p.y)));
                    float foot = smoothstep(1.5f, .4f, std::abs(p.y - 1.1f)) * .05f;
                    float gain = tone * (1 + .1f * drag + .3f * cloud + foot - .22f * spot * wear - .14f * rain * wear * (1 + cloud));
                    gain *= 1 - .45f * smoothstep(.012f, 0, edge);
                    Vec3 rgb = lerp(Vec3{.262f, .249f, .217f}, {.19f, .165f, .125f}, saturate(.3f * wear + .9f * cloud * wear));
                    m.vertex_albedo.push_back({rgb * gain, .28f * gain});
                    return p;
                });
                geom_ops::compute_normals(m);
                geom_ops::append_mesh(figured, m);
            }
        // Formed edge, embedded below frost-heaved turf.
        Frame{hard, paving}.box({0, 0, slab - .29f}, {2 * hx - .004f, 2 * hy - .004f, .55f}, formed, .006f);
    }

    void frame() {
        const float w = .19f, base = slab + .055f;
        for (int i = 0; i < bents; ++i)
            for (float s : {-1.f, 1.f}) {
                float x = bent(i), y = s * py;
                Seed key = seed.child("post", 2 * i + (s > 0));
                timber.beam({x, y, base}, {x, y, clear}, w, w, posts, fir, key, X, .012f);
                f.box({x, y, slab + .007f}, {.25f, .25f, .014f}, zinc, .003f);
                f.box({x, y, slab + .046f}, {.17f, .17f, .018f}, zinc, .002f);
                for (float t : {-1.f, 1.f}) {
                    f.box({x, y + t * (w / 2 + .005f), slab + .16f}, {.13f, .009f, .3f}, zinc, .002f);
                    for (float u : {-1.f, 1.f}) bolt({x + u * .095f, y + t * .098f, slab + .014f}, Z, .0085f, zinc);
                    for (float z : {.16f, .26f}) bolt({x + (z > .2f ? .03f : -.03f), y + t * (w / 2 + .009f), slab + z}, Y * t, .009f, zinc);
                    // Gusset plates tie the post head to the header.
                    f.box({x, y + t * (w / 2 + .004f), clear - .02f}, {.15f, .007f, .36f}, black, .002f);
                    for (float z : {-.15f, -.07f, .05f, .12f})
                        for (float u : {-1.f, 1.f}) bolt({x + u * .045f, y + t * (w / 2 + .007f), clear + z}, Y * t, .0075f, black);
                }
                // Knee braces along the eave and across the bent.
                for (float t : {-1.f, 1.f}) {
                    if (std::abs(x + t * .8f) > px + .3f) continue;
                    timber.beam({x + t * .07f, y, clear - .74f}, {x + t * .74f, y, clear + .03f}, .088f, .14f, posts, fir, key.child("knee", t > 0), Y, .005f);
                }
                timber.beam({x, y - s * .07f, clear - .74f}, {x, y - s * .74f, clear + .05f}, .088f, .14f, posts, fir, key.child("cross"), X, .005f);
            }
        for (float s : {-1.f, 1.f})
            timber.beam({-rx + .12f, s * py, clear + .15f}, {rx - .12f, s * py, clear + .15f}, .175f, .3f, beams, fir, seed.child("header", s > 0));
        timber.beam({-rx + .12f, 0, apex - .16f}, {rx - .12f, 0, apex - .16f}, .135f, .3f, beams, sheltered, seed.child("ridge"));
        for (int i = 0; i < bents; ++i) {
            float x = bent(i);
            Seed key = seed.child("truss", i);
            timber.beam({x, -py + .08f, clear + .14f}, {x, py - .08f, clear + .14f}, .13f, .24f, beams, fir, key);
            timber.beam({x, 0, clear + .24f}, {x, 0, apex - .29f}, .13f, .15f, beams, fir, key.child("king"), X);
            for (float s : {-1.f, 1.f}) {
                timber.beam({x, s * .04f, clear + .3f}, {x, s * py * .5f, bearing + py * .5f * pitch - .01f}, .09f, .12f, beams, fir, key.child("strut", s > 0), X);
                for (float t : {-1.f, 1.f}) {
                    f.box({x + t * .069f, 0, clear + .22f}, {.007f, .26f, .2f}, black, .002f);
                    bolt({x + t * .073f, s * .08f, clear + .17f}, X * t, .0085f, black);
                    bolt({x + t * .073f, s * .08f, clear + .27f}, X * t, .0085f, black);
                }
            }
        }
        int rafters = std::max(8, int(std::lround(2 * rx / .61f)));
        for (float s : {-1.f, 1.f}) {
            Mat4 xf = slope(s);
            for (int i = 0; i <= rafters; ++i) {
                float x = lerpf(-rx + .07f, rx - .07f, float(i) / rafters);
                timber.beam(xf.transform_point({x, -.03f, .07f}), xf.transform_point({x, run - .05f, .07f}), .06f, .14f, beams, sheltered,
                            seed.child("rafter", 2 * i + (s > 0)));
            }
        }
    }

    void cover() {
        const float board = .137f, deck = .1575f;
        int rows = int(std::ceil((run + .07f) / board));
        for (float s : {-1.f, 1.f}) {
            Mat4 xf = slope(s);
            for (int j = 0; j < rows; ++j) {
                Rng r(seed.child("deck", 2 * j + (s > 0)));
                float cut = r.range(-.7f, .7f) * rx, v = -.07f + (j + .5f) * board;
                for (int k = 0; k < 2; ++k) {
                    float a = k ? cut + .001f : -rx, b = k ? rx : cut;
                    timber.stock(xf * at({(a + b) / 2, v, deck}), b - a, squared(board - .001f, .035f, .005f), decking, sheltered,
                                 seed.child("board", 4 * j + 2 * (s > 0) + k), .034f, 0);
                }
            }
            auto g = Frame{hard, roof, xf};
            // Panels carry slight oil-canning between the folded seams.
            const float skin = .181f, top = -.08f, low = run + .035f;
            int pans = std::max(10, int(std::lround(2 * rx / .41f)));
            float w = 2 * (rx + .02f) / pans;
            for (int i = 0; i < pans; ++i) {
                Rng r(seed.child("pan", 2 * i + (s > 0)));
                float amp = r.range(.0007f, .0022f), shift = r.uniform() * 40, tint = r.range(-.12f, .12f), x0 = -rx - .02f + i * w;
                Mesh m;
                m.default_material = enamel;
                m.default_part = roof;
                patch(m, 12, 44, [&](float u, float v) {
                    float y = lerpf(top, low, v), belly = 4 * u * (1 - u);
                    // Chalked enamel, with dust runs that lengthen toward the eave.
                    Vec3 q{x0 + u * w, y, s * 7};
                    float run_off = gradient_noise({q.x * 19, y * .55f, shift}) + .6f * gradient_noise({q.x * 47, y * .9f, shift});
                    float dust = saturate(wear * (.16f + .34f * v) * (1 + 1.5f * run_off) + .25f * wear * fbm(q * 1.1f + phase, 4) + .25f * wear * smoothstep(.12f, 0, u * (1 - u) * 4) );
                    Vec3 rgb = lerp(Vec3{.019f, .046f, .029f} * (1 + tint), {.082f, .094f, .068f}, dust);
                    m.vertex_albedo.push_back({rgb, luminance(rgb) * 1.25f});
                    return Vec3{q.x, y, skin + belly * amp * (1.4f * std::sin(y * 7 + shift) + 2 * gradient_noise({u, y * 2.2f, shift}))};
                });
                geom_ops::compute_normals(m);
                geom_ops::append_mesh(figured, m, xf);
            }
            for (int i = 0; i <= pans; ++i) {
                float x = -rx - .02f + i * w;
                g.box({x, (top + low) / 2, skin + .019f}, {.007f, low - top, .038f}, enamel, .001f);
                g.box({x, (top + low) / 2, skin + .037f}, {.0145f, low - top, .007f}, enamel, .002f);
            }
            g.box({0, low - .005f, skin - .027f}, {2 * rx + .04f, .012f, .055f}, enamel, .002f);
            for (float e : {-1.f, 1.f}) {
                g.box({e * (rx + .022f), (top + low) / 2, skin - .025f}, {.012f, low - top, .13f}, enamel, .002f);
                timber.beam(xf.transform_point({e * (rx - .019f), -.05f, .062f}), xf.transform_point({e * (rx - .019f), run - .01f, .062f}), .038f, .2f, beams, fir,
                            seed.child("barge", 2 * (s > 0) + (e > 0)));
            }
            // Ridge cap with closed hems.
            g.box({0, .035f, skin + .045f}, {2 * rx + .06f, .27f, .004f}, enamel, .001f);
            g.box({0, .168f, skin + .03f}, {2 * rx + .06f, .005f, .034f}, enamel, .001f);
        }
        float crown = apex + (.226f) / cosine;
        f.as(roof).rod({-rx - .03f, 0, crown - .012f}, {rx + .03f, 0, crown - .012f}, .016f, enamel, 14);
    }

    // Park-standard frame: bent galvanized pipe with through-bolted plank top and seats.
    void picnic(Vec2 p, float turn, Seed key) {
        const float len = 2.35f, th = .04f;
        Mat4 xf = at({p.x, p.y, slab}) * yaw(turn);
        auto plank = [&](float y, float z, int id) {
            Rng r(key.child("shift", id));
            float slip = r.range(-.006f, .006f), tilt = r.range(-.006f, .006f);
            timber.stock(xf * at({slip, y, z}) * Mat4::rotation_x(tilt), len, squared(.139f, th, .006f), table, treated, key.child("plank", id), .0095f, .003f);
        };
        for (int i = 0; i < 5; ++i) plank((i - 2) * .148f, .755f, i);
        for (int i = 0; i < 4; ++i) plank((i < 2 ? -1 : 1) * (.63f + .148f * (i % 2)), .455f, 5 + i);
        Frame g{hard, table, xf};
        for (float s : {-1.f, 1.f}) {
            float x = s * .78f, r = .0205f;
            g.box({x, 0, .727f}, {.05f, .7f, .012f}, zinc, .002f);
            g.box({x, 0, .427f}, {.05f, 1.66f, .012f}, zinc, .002f);
            for (float t : {-1.f, 1.f}) {
                g.tube({{x, t * .27f, .72f}, {x, t * .31f, .55f}, {x, t * .4f, .38f}, {x, t * .6f, .08f}, {x, t * .665f, .02f}, {x, t * .78f, .018f}}, r, zinc, 14, 5);
                g.rod({x, t * .34f, .418f}, {x, t * .83f, .418f}, .017f, zinc, 12);
                g.box({x, t * .785f, .006f}, {.09f, .1f, .012f}, zinc, .002f);
                g.rod({x, t * .1f, .42f}, {s * .16f, t * .1f, .72f}, .0145f, zinc, 12);
                Frame h{hard, table, xf};
                for (int i = 0; i < 2; ++i)
                    for (float u : {-1.f, 1.f})
                        h.local(at({x + u * .0f, t * (.63f + .148f * i) + u * .042f, .475f})).lathe({{.011f, 0}, {.0095f, .0025f}, {.004f, .0045f}, {0, .005f}}, 14, zinc);
            }
            for (int i = 0; i < 5; ++i)
                for (float u : {-1.f, 1.f}) g.local(at({x, (i - 2) * .148f + u * .042f, .775f})).lathe({{.011f, 0}, {.0095f, .0025f}, {.004f, .0045f}, {0, .005f}}, 14, zinc);
        }
        g.rod({-.78f, 0, .418f}, {.78f, 0, .418f}, .0145f, zinc, 12);
    }

    void barbecue(Vec2 p) {
        Frame g{hard, grill, at({p.x, p.y, 0}) * yaw(.35f)};
        g.as(paving).box({0, 0, -.13f}, {1.05f, 1.05f, .33f}, formed, .012f);
        g.lathe({{.075f, .03f}, {.075f, .05f}, {.047f, .056f}, {.0445f, .1f}, {.0445f, .76f}}, 24, iron);
        // Rotating firebox: four plates, a sloped front lip and an ash-covered floor.
        const float w = .53f, d = .41f, z = .76f, h = .25f, t = .006f;
        g.box({0, 0, z}, {w, d, t}, iron);
        g.box({0, -d / 2, z + h / 2}, {w, t, h}, iron);
        for (float s : {-1.f, 1.f}) g.box({s * w / 2, 0, z + h / 2}, {t, d, h}, iron);
        g.box({0, d / 2, z + .045f}, {w, t, .09f}, iron);
        g.bar({-w / 2, d / 2 + .035f, z + .095f}, {w / 2, d / 2 + .035f, z + .095f}, .09f, .006f, iron);
        Mesh bed;
        bed.default_material = ash;
        bed.default_part = grill;
        patch(bed, 30, 24, [&](float u, float v) {
            float x = (u - .5f) * (w - .015f), y = (v - .5f) * (d - .015f);
            return Vec3{x, y, z + .02f + .025f * fbm(Vec3{x, y, 0} * 21 + phase, 3) + .022f * std::exp(-(x * x + y * y) * 26)};
        });
        geom_ops::compute_normals(bed);
        g.add(bed);
        RockOptions o;
        o.subdivisions = 1;
        o.material = mat_id(B::DarkInterior);
        o.part = grill;
        for (int i = 0; i < 26; ++i) {
            Rng r(seed.child("briquette", i));
            Vec2 q = r.disk();
            float spin = r.uniform() * 6, size = r.range(.014f, .026f);
            g.local(at({q.x * .18f, q.y * .14f, z + .045f}) * yaw(spin)).add(geom_ops::make_displaced_rock(seed.child("briquette", i), {size, size, size * .6f}, o));
        }
        // Cooking grate on side lugs, tipped up at the handles.
        auto rack = g.local(at({0, 0, z + .185f}));
        for (int i = 0; i <= 17; ++i) rack.rod({lerpf(-.245f, .245f, i / 17.f), -.18f, 0}, {lerpf(-.245f, .245f, i / 17.f), .2f, 0}, .0048f, iron, 8);
        for (float y : {-.18f, .02f, .2f}) rack.rod({-.29f, y, -.006f}, {.29f, y, -.006f}, .0065f, iron, 10);
        for (float s : {-1.f, 1.f}) {
            rack.rod({s * .29f, .02f, -.006f}, {s * .4f, .02f, .015f}, .0065f, iron, 10);
            for (int i = 0; i < 9; ++i) rack.rod({s * (.335f + .009f * i), .02f, .0025f + .0017f * i}, {s * (.341f + .009f * i), .02f, .0036f + .0017f * i}, .0135f, zinc, 14);
            for (float q : {.09f, .14f}) g.box({s * (w / 2 - .012f), -.1f, z + q}, {.02f, .03f, .008f}, iron);
        }
    }

    void receptacle(Vec2 p) {
        Frame g{hard, bin, at({p.x, p.y, slab})};
        g.lathe({{.215f, .03f}, {.235f, .05f}, {.243f, .8f}}, 36, black);
        for (float z : {.07f, .42f, .78f}) g.lathe({{.262f, z}, {.262f, z + .036f}, {.25f, z + .036f}}, 44, black);
        for (int i = 0; i < 24; ++i) {
            float a = kTwoPi * i / 24;
            Vec3 d = radial(a);
            timber.beam(Vec3{p.x, p.y, slab + .035f} + d * .277f, Vec3{p.x, p.y, slab + .855f} + d * .277f, .058f, .024f, bin, treated, seed.child("slat", i), d, .004f, .011f);
            for (float z : {.09f, .44f, .8f}) bolt(Vec3{p.x, p.y, slab + z} + d * .289f, d, .004f, zinc);
        }
        for (int i = 0; i < 3; ++i) g.box(radial(i * 2.094f) * .21f + Z * .016f, {.05f, .05f, .032f}, black);
        // Spun hood with a raised skirt that leaves the drop slot open.
        g.lathe({{.31f, .865f}, {.312f, .895f}, {.29f, .91f}, {.17f, .912f}, {.165f, .88f}}, 48, black);
        for (int i = 0; i < 4; ++i) g.rod(radial(i * kHalfPi + .5f) * .235f + Z * .9f, radial(i * kHalfPi + .5f) * .235f + Z * 1.05f, .008f, black, 10);
        g.lathe({{.262f, 1.035f}, {.275f, 1.04f}, {.268f, 1.07f}, {.235f, 1.115f}, {.17f, 1.155f}, {.085f, 1.178f}, {0, 1.184f}}, 48, black);
    }

    void ground() {
        CutoutVolume pad;
        pad.half_extents = {hx + .8f, hy + .8f, 1};
        pad.blend_width = 2.5f;
        out.cutouts.push_back(pad);
        level_site(out, 30, B::MossLichen, B::MossLichen, 3);
        auto flat = [](float, float) { return 0.f; };
        auto path = [&](float x, float y) {
            float bend = .9f + .55f * std::sin(.33f * (y - hy)) + .011f * (y - hy) * (y - hy);
            return smoothstep(1.0f, .68f, std::abs(x - bend * smoothstep(hy - 1, hy + 3, y)) + .16f * fbm(phase + Vec3{x, y, 0} * 1.1f, 3)) * smoothstep(hy - .6f, hy, y) *
                   smoothstep(hy + 17, hy + 9, y + 4 * gradient_noise(phase + Vec3{x, y, 0} * .9f));
        };
        auto drip = [&](float x, float y) {
            float edge = std::max(std::abs(x) - hx, std::abs(y) - hy);
            float line = smoothstep(.27f, .08f, std::abs(std::abs(y) - ry - .02f) + .13f * gradient_noise(phase + Vec3{x, y, 0} * 3)) * smoothstep(rx + .5f, rx, std::abs(x));
            float scuff = smoothstep(.55f, 0, edge + .33f * gradient_noise(phase + Vec3{x, y, 1} * 1.9f)) * .8f;
            float hearth = smoothstep(1.25f, .5f, std::hypot(x + hx + .85f, y - 1.75f) + .3f * gradient_noise(phase + Vec3{x, y, 2} * 1.7f));
            return std::max({line, scuff, hearth});
        };
        earth(figured, {-hx - 2.4f, -hy - 1.5f}, {hx + 1.5f, hy + 17}, .06f, gravel, stone, .012f, phase,
              [&](float x, float y) { return std::max(path(x, y), drip(x, y)); },
              [&](float x, float y, float k) {
                  float mix = fbm(phase + Vec3{x, y, 0} * 1.9f, 4), stoneward = saturate(path(x, y) + .3f + mix);
                  Vec3 rgb = lerp(Vec3{.105f, .077f, .05f}, {.172f, .15f, .12f}, stoneward) * (1 + .4f * mix) * lerpf(.75f, 1, k);
                  return Vec4{rgb, luminance(rgb) * 1.35f};
              }, flat);
        Stones chips(out, seed.child("chips"), 5, mat_id(B::GravelRoad), gravel, 1, 8, {1, .8f, .62f});
        for (int i = 0; i < 30000; ++i) {
            Rng r(seed.child("chip", i));
            float x = r.range(-hx - 2, hx + 1), y = r.range(-hy - 1, hy + 13), gate = r.uniform();
            if (std::abs(x) < hx + .02f && std::abs(y) < hy + .02f) continue;
            float k = std::max(path(x, y), drip(x, y));
            if (gate > k * .85f || k < .45f) continue;
            float size = .007f + .017f * std::pow(r.uniform(), 2.f), tone = r.range(.55f, 1.35f), warm = r.range(-.06f, .1f);
            chips.put(r, {x, y, .013f + .1f * size}, size, Vec3{1 + warm, 1, 1 - warm} * tone);
        }
        chips.commit(out);
        // Curled leaves blown against the posts and across the slab.
        Prototype p;
        p.name = "Dry leaf";
        Mesh m;
        m.default_material = leaf;
        m.default_part = litter;
        m.double_sided = true;
        patch(m, 4, 7, [](float u, float v) {
            float w = .021f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .8f))), .7f) + .001f, s = 2 * u - 1;
            return Vec3{s * w, (v - .5f) * .075f, .004f + .011f * s * s + .016f * (v - .5f) * (v - .5f) * 4 * (s > 0 ? 1.f : .4f)};
        });
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        InstanceGroup leaves;
        leaves.prototype_index = out.add_prototype(std::move(p));
        float fall = .35f + 1.6f * smoothstep(.62f, .8f, env.season) * smoothstep(1, .85f, env.season);
        for (int i = 0; i < int(420 * fall); ++i) {
            Rng r(seed.child("leaf", i));
            float x = r.range(-hx - 2.5f, hx + 2.5f), y = r.range(-hy - 2.5f, hy + 2.5f), spin = r.uniform() * kTwoPi, tilt = r.range(-.3f, .3f);
            float size = r.range(.6f, 1.15f), red = r.range(.6f, 1.5f), tone = r.range(.45f, 1.2f);
            bool inside = std::abs(x) < hx && std::abs(y) < hy;
            if (inside && r.chance(.72f)) continue;
            InstanceState st;
            st.tint_scale = Vec3{red, 1, .9f} * tone;
            leaves.add(at({x, y, inside ? slab + .002f : .02f}) * yaw(spin) * Mat4::rotation_x(tilt) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(leaves));
        sward(out, seed.child("lawn"), grass, env, {hx + 2, hy + 2}, 14, 27, {.035f, .09f},
              [&](float x, float y) {
                  if (std::abs(x) < hx + .16f && std::abs(y) < hy + .16f) return 0.f;
                  if (std::max(std::abs(x + hx + .85f), std::abs(y - 1.75f)) < .8f) return 0.f;
                  return 1 - smoothstep(.2f, .62f, std::max(path(x, y), drip(x, y)));
              }, flat);
        InstanceGroup rank;
        rank.prototype_index = tuft(out, seed.child("rank"), grass, 60, .05f, {.08f, .22f}, .9f, saturate(.18f + .6f * dormancy(env)));
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("verge", i));
            float s = r.range(-1, 1), side = r.chance(.5f) ? 1.f : -1.f, gap = r.range(.03f, .16f), spin = r.uniform() * kTwoPi, size = r.range(.35f, .9f), tone = r.range(.7f, 1.1f);
            bool end = r.chance(.4f);
            Vec2 q = end ? Vec2{side * (hx + gap), s * hy} : Vec2{s * hx, side * (hy + gap)};
            if (path(q.x, q.y) > .3f || (q.x < -hx && std::abs(q.y - 1.75f) < .8f)) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            rank.add(at({q.x, q.y, 0}) * yaw(spin) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(rank));
    }

    void build() {
        floor();
        frame();
        cover();
        float bay = .47f * px;
        picnic({-bay, -.15f}, .035f, seed.child("table", 0));
        picnic({bay, .1f}, -.05f, seed.child("table", 1));
        barbecue({-hx - .85f, 1.75f});
        receptacle({px - .62f, hy - .5f});
        out.bounds = {{-hx - 1.3f, -ry - .05f, -.55f}, {rx + .05f, ry + .3f, apex + .26f}};
        ground();
        figured.name = "Timber and slab";
        hard.name = "Roofing, hardware and furniture";
        out.meshes.push_back(std::move(figured));
        out.meshes.push_back(std::move(hard));
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.06f + .2f * a.drip_factor);
                a.drip_factor *= .5f;
                a.moisture = .4f * env.moisture * smoothstep(slab - .02f, 0, a.height_above_ground);
            }
        }
        double wood = bents * 2 * .19 * .19 * clear + 3 * 2 * rx * .05 + 30 * run * .06 * .14 + 4 * rx * run * .035 + .55;
        out.estimated_mass_kg = 8 * hx * hy * .29 * 2350 / 2 + wood * 520 + 4 * rx * run * 6.5 + 380;
        auto& h = out.terrain_hint;
        h.preferred_target_z = 1.75f;
        h.preferred_camera_dist = 14;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "picnic_table_shelter_pavilion";
    out.category = "structure.recreation";
    out.meshes.reserve(4);
    Pavilion{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("picnic_table_shelter_pavilion", "structure.recreation",
                    "Open timber-post park shelter with standing-seam gable roof, bolted picnic tables, pedestal grill and slatted receptacle",
                    generate_asset)
