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

// Peeled round timber with taper, lumps, seasoning checks and ringed ends.
void round_log(Mesh& mesh, const Mat4& xf, float len, float r0, float r1, PartId part, const Wood& w, Seed key,
               int sides = 26, bool bark = false) {
    Mesh m;
    m.default_material = w.mat;
    m.default_part = part;
    Rng r(key);
    Vec3 off = r.unit_sphere() * 40;
    float tone = r.normal(0, .09f), drift = r.normal(0, .1f), split = r.uniform() * kTwoPi;
    int nl = std::clamp(int(len / .055f), 3, 60);
    std::vector<Vec4> raw; // log coordinates and an end-grain flag
    auto rim = [&](float a, float x) {
        float t = x / len + .5f, base = lerpf(r0, r1, t);
        Vec3 d = radial(a);
        float lump = .075f * fbm({x * 1.7f + off.x, d.x * 1.1f + off.y, d.y * 1.1f + off.z}, 3);
        float ridge = bark ? .06f * ridged_fbm({x * 5 + off.x, d.x * 5, d.y * 5 + off.z}, 3) : 0;
        float cut = std::remainder(a - split - .25f * gradient_noise({x * 1.4f, off.y, 0}), kTwoPi);
        float check = .1f * smoothstep(.09f, 0, std::abs(cut)) * smoothstep(-.15f, .2f, gradient_noise({x * .8f, off.z, 3}));
        float arris = std::min({1.f, .93f + (len / 2 - std::abs(x)) * 6});
        return base * (1 + lump + ridge - check) * arris;
    };
    patch(m, sides, nl, [&](float u, float v) {
        float a = u == 1 ? 0 : u * kTwoPi, x = (v - .5f) * len, q = rim(a, x);
        raw.push_back({x, q * std::cos(a), q * std::sin(a), 0});
        return raw.back().xyz();
    });
    geom_ops::compute_normals(m);
    for (int j = 0; j <= nl; ++j) {
        auto &p = m.normals[j * (sides + 1)], &q = m.normals[j * (sides + 1) + sides];
        p = q = normalize(p + q);
    }
    std::vector<Vec3> sidewall = m.normals;
    for (float s : {-1.f, 1.f})
        patch(m, 7, sides, [&](float u, float v) {
            float a = v == 1 ? 0 : v * kTwoPi, x = s * len / 2, q = u * rim(a, x);
            raw.push_back({x, q * std::cos(a), q * std::sin(a), 1});
            return raw.back().xyz();
        }, s < 0);
    geom_ops::compute_normals(m);
    std::copy(sidewall.begin(), sidewall.end(), m.normals.begin());
    for (Vec4 c : raw) {
        Vec3 p = c.xyz(), q = p + off;
        float rad = std::hypot(p.y, p.z), ang = std::atan2(p.z, p.y);
        float fibre = fbm({q.x * 2.2f, q.y * 70, q.z * 70}, 3), cloud = fbm({q.x * 1.6f, q.y * 6, q.z * 6}, 3);
        float check = smoothstep(.3f, .5f, gradient_noise({q.x * .8f, q.y * 52, q.z * 52}));
        float grey = saturate(w.grey + drift + .6f * cloud), gain = 1 + tone + .45f * fibre + .3f * cloud - .42f * check;
        Vec3 rgb = lerp(w.heart, w.silver, grey);
        if (c.w > 0) {
            float ring = std::sin(rad * 620 + 3 * gradient_noise(q * 14));
            float ray = smoothstep(.35f, .6f, gradient_noise({std::cos(ang) * 5, std::sin(ang) * 5, off.x}));
            gain = .95f + tone + .16f * ring - .45f * ray * saturate(rad / r0) + .3f * cloud;
            if (bark) rgb = w.heart * 2.6f;
        }
        gain = std::max(.18f, gain);
        m.vertex_albedo.push_back({rgb * gain, lerpf(w.nir_heart, w.nir_silver, grey) * lerpf(1, gain, .6f)});
    }
    geom_ops::append_mesh(mesh, m, xf);
}
Mat4 along(Vec3 a, Vec3 b) {
    Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .95f ? X : Z, u));
    return Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f);
}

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

// The tent door, fire ring and access path all open toward +Y.
struct Campsite {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float hx = .5f * clampf(params.get_float("length", 9), 8, 13), hy = .5f * clampf(params.get_float("width", 8), 7, 12);
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId fly = out.register_part("Tent rainfly and vestibule", "camp.tent");
    PartId body = out.register_part("Inner tent and groundsheet", "camp.tent_inner");
    PartId poles = out.register_part("Poles, sleeves and stakes", "camp.tent_pole");
    PartId guys = out.register_part("Guy lines", "camp.guyline");
    PartId ring = out.register_part("Stone fire ring", "camp.fire_ring");
    PartId fire = out.register_part("Charred logs and ash", "camp.firewood_burnt");
    PartId table = out.register_part("Rustic picnic table", "furniture.table");
    PartId wood = out.register_part("Split firewood", "camp.firewood");
    PartId gear = out.register_part("Lantern and cookware", "camp.gear");
    PartId ground = out.register_part("Trodden clearing", "ground.soil");
    PartId litter = out.register_part("Needles, twigs and cones", "ground.litter");
    PartId rocks = out.register_part("Loose stone", "geology.stone");
    PartId grass = out.register_part("Woodland grass", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M orange = nylon("burnt_orange_ripstop", {.4f, .098f, .02f}, .5f), sage = nylon("sage_ripstop", {.125f, .15f, .087f}, .42f);
    M inner = nylon("noseeum_mesh", {.1f, .1f, .095f}, .3f, 1.9f), floor = nylon("bathtub_floor", {.05f, .058f, .054f}, .16f, .1f);
    M quilt = nylon("sleeping_bag_shell", {.03f, .08f, .15f}, .3f, .2f);
    M sawn = finish(lib, "weathered_pine", B::WeatheredTimber, {.22f, .16f, .1f}, .42f, .82f, D::LimeMortar, .1f);
    M stone = finish(lib, "field_stone", B::LimeMortar, {.18f, .165f, .143f}, .23f, .86f, D::LimeMortar, .2f, 55);
    M cinder = finish(lib, "wood_ash", B::LimeMortar, {.3f, .292f, .275f}, .3f, .97f, D::SoilGravel, .25f, 90);
    M soil = finish(lib, "forest_soil", B::SierraSoil, {.1f, .068f, .041f}, .17f, .95f, D::SoilGravel, .32f, 48);
    M alloy = metal(lib, "anodized_alloy", {.34f, .3f, .22f}, .4f, .75f), iron = metal(lib, "stove_black", {.03f, .029f, .028f}, .55f, .15f);
    M shaft = finish(lib, "fiberglass_pole", B::LimeMortar, {.05f, .052f, .055f}, .07f, .4f, D::None);
    M enamel = metal(lib, "speckled_enamel", {.028f, .05f, .1f}, .22f, 0, .5f);
    M cord = finish(lib, "reflective_cord", B::LimeMortar, {.55f, .56f, .36f}, .55f, .6f, D::None);
    M needle = matte_needle();
    Wood plank{{.23f, .135f, .068f}, {.2f, .172f, .134f}, .47f, .36f, .3f + .5f * wear, sawn};
    Wood split{{.42f, .262f, .13f}, {.27f, .222f, .162f}, .55f, .42f, .2f + .35f * wear, sawn};
    Wood bark{{.1f, .062f, .036f}, {.135f, .114f, .088f}, .25f, .28f, .45f, sawn};
    Mesh figured{}, hard{}, cloth{};
    Timber timber{figured};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;
    Vec2 pit{-.35f, 1.35f};
    Mat4 pitch = at({1.75f, -1.35f, .012f}) * yaw(.24f);
    static constexpr float ta = 1.22f, tb = 1.06f, tall = 1.2f, porch = .88f;

    M nylon(const char* name, Vec3 rgb, float nir, float glow = .55f) {
        auto m = lib.get(mat_id(B::LiveGrass));
        m.name = name;
        m.micro_detail = D::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * glow, std::min(.45f, nir * glow));
        m.roughness = .52f;
        m.coat_weight = .06f;
        m.coat_roughness = .4f;
        m.weathering_tint = rgb * .5f + Vec3{.04f, .032f, .02f};
        return lib.register_material(m);
    }

    M matte_needle() {
        auto m = lib.get(mat_id(B::PonderosaNeedleDry));
        m.name = "fallen_needle";
        m.coat_weight = 0;
        m.coat_roughness = 1;
        m.roughness = .85f;
        m.ior = 1.3f;
        return lib.register_material(m);
    }

    // Tent surface: side k of four, u across the panel, t from the pole hub to the
    // hem. Corners ride on the pole arcs and panels hollow slightly between them.
    Vec3 shell(int k, float u, float t, float grow = 1, bool extend = true) const {
        const std::array<Vec2, 4> c{Vec2{ta, -tb}, {ta, tb}, {-ta, tb}, {-ta, -tb}};
        Vec2 p = c[k] * (.5f - .5f * u) + c[(k + 1) % 4] * (.5f + .5f * u);
        float e = t * kHalfPi * .985f, r = std::pow(std::sin(e), .86f), z = tall * std::pow(std::max(0.f, std::cos(e)), .82f);
        float mid = 1 - u * u;
        p *= grow * r * (1 - .075f * mid * std::sin(2 * e));
        Vec3 q{p.x, p.y, z * grow + .055f * mid * smoothstep(.8f, 1, t)};
        if (k == 1 && extend) {
            // Front panel runs straight from the brow to a single staked peak.
            float apex = std::pow(std::max(0.f, 1 - std::pow(std::abs(u), 1.25f)), 1.15f), s = saturate((t - .36f) / .64f);
            float e0 = .36f * kHalfPi * .985f, y0 = tb * std::pow(std::sin(e0), .86f), z0 = tall * std::pow(std::cos(e0), .82f);
            Vec3 taut{p.x * (1 - .15f * s), lerpf(y0, tb + porch, s), lerpf(z0, .07f, s) - .035f * std::sin(kPi * s)};
            q = lerp(q, taut, apex * smoothstep(0, .3f, s));
        }
        return q;
    }

    void fabric(M mat, PartId part, int k, Vec2 us, Vec2 ts, float grow, bool extend, float crease) {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.double_sided = true;
        int nu = std::max(4, int((us.y - us.x) * 34)), nt = std::max(3, int((ts.y - ts.x) * 58));
        patch(m, nu, nt, [&](float a, float b) {
            float u = lerpf(us.x, us.y, a), t = lerpf(ts.x, ts.y, b), e = .01f;
            Vec3 p = shell(k, u, t, grow, extend);
            Vec3 n = normalize(cross(shell(k, std::min(1.f, u + e), t, grow, extend) - shell(k, std::max(-1.f, u - e), t, grow, extend),
                                     shell(k, u, std::min(1.f, t + e), grow, extend) - shell(k, u, std::max(.02f, t - e), grow, extend)));
            if (dot(n, Vec3{p.x, p.y, .4f}) < 0) n = -n;
            // Pull lines fan out from the lower corners; seams stay taut.
            float corner = std::atan2(1 - std::abs(u), 1.05f - t), free = saturate((1 - std::abs(u)) * 7) * smoothstep(.04f, .2f, t);
            float pull = std::sin(corner * 23 + 5 * gradient_noise(Vec3{u * 2, t * 3, k * 5.f} + phase)) * smoothstep(.25f, .95f, t);
            float slack = gradient_noise(Vec3{u * 2.6f, t * 3.1f, k * 7.f} + phase) + .4f * gradient_noise(Vec3{u * 8, t * 5, k * 3.f} + phase);
            SurfaceAttrs tone;
            tone.color_jitter = .3f * slack - .35f * smoothstep(.86f, 1, t) * wear;
            m.attrs.push_back(tone);
            return p + n * (crease * free * (.0042f * pull + .011f * slack));
        });
        geom_ops::compute_normals(m);
        geom_ops::append_mesh(cloth, m, pitch);
    }

    void tent() {
        Frame f{hard, poles, pitch};
        for (int k : {0, 2, 3}) {
            fabric(orange, fly, k, {-1, 1}, {.012f, .8f}, 1, true, 1);
            fabric(sage, fly, k, {-1, 1}, {.8f, 1}, 1, true, 1);
        }
        // Left half of the vestibule is zipped shut, the right half is rolled back.
        fabric(orange, fly, 1, {-1, 1}, {.012f, .4f}, 1, true, 1);
        fabric(sage, fly, 1, {-1, .02f}, {.4f, 1}, 1, true, 1);
        fabric(sage, fly, 1, {.84f, 1}, {.4f, 1}, 1, true, .6f);
        std::vector<Vec3> roll, zip;
        for (int i = 0; i <= 12; ++i) {
            float t = lerpf(.42f, .97f, i / 12.f);
            roll.push_back(shell(1, .83f, t) + Vec3{0, .035f, .012f} + Vec3{.008f * std::sin(i * 2.1f), 0, 0});
            zip.push_back(shell(1, .02f, lerpf(.4f, 1, i / 12.f)) + Z * .003f);
        }
        Frame c{cloth, fly, pitch};
        c.tube(roll, .037f, sage, 14, 3);
        for (int i : {3, 7, 10}) f.tube({roll[i] + Vec3{-.04f, .012f, 0}, roll[i] + Vec3{0, .046f, .01f}, roll[i] + Vec3{.04f, .012f, 0}}, .005f, shaft, 6, 3);
        f.tube(zip, .0045f, shaft, 6, 2);
        for (int k = 0; k < 4; ++k) {
            fabric(inner, body, k, {-1, 1}, {.03f, .88f}, .93f, false, .5f);
            fabric(floor, body, k, {-1, 1}, {.87f, 1}, .945f, false, .4f);
        }
        f.as(body).box({0, 0, .004f}, {2 * ta * .95f, 2 * tb * .95f, .008f}, floor, .002f);
        // Pad and quilt are just visible through the open door.
        for (float s : {-1.f, 1.f}) {
            std::array<Vec3, 8> v;
            std::array<geom_ops::Quad, 6> q{{{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}}};
            for (int i = 0; i < 8; ++i) v[i] = {i & 1 ? .36f : -.36f, i & 2 ? .96f : -.96f, i & 4 ? .13f : -.02f};
            auto m = geom_ops::catmull_clark(v, q, 4, s > 0 ? quilt : sage, body);
            for (Vec3& p : m.positions) p.z += .018f * std::sin(p.y * 27) * (p.z > .03f);
            geom_ops::compute_normals(m);
            m.tangents.clear();
            c.local(at({s * .47f, -.02f, .04f})).add(m);
        }
        // Two crossing hoops in contrasting sleeves, with bare tips at the grommets.
        for (int k = 0; k < 2; ++k) {
            std::vector<Vec3> hoop, sleeve;
            for (int i = -16; i <= 16; ++i) {
                float t = std::abs(i) / 16.f;
                Vec3 p = shell(i < 0 ? k : k + 2, -1, std::max(t, .001f));
                Vec3 q = p + normalize(Vec3{p.x, p.y, p.z * 1.6f + .05f}) * .011f;
                hoop.push_back(q);
                if (t < .9f) sleeve.push_back(q);
            }
            hoop.front().z = hoop.back().z = .01f;
            f.tube(hoop, .0056f, shaft, 10, 3);
            c.tube(sleeve, .0125f, sage, 10, 3);
        }
        CurveSet lines;
        lines.name = "Guy lines";
        lines.type = CurveSet::CurveType::RoundBSpline;
        lines.material = cord;
        lines.part = guys;
        auto stake = [&](Vec3 g, Vec3 toward) {
            Vec3 lean = normalize(Vec3{toward.x, toward.y, 0}) * -.35f + Z;
            f.rod(g - lean * .1f, g + lean * .045f, .0042f, alloy, 8);
            f.rod(g + lean * .043f + X * .013f, g + lean * .043f - X * .013f, .0038f, alloy, 8);
        };
        auto guy = [&](Vec3 a, Vec3 b, Seed key) {
            Rng r(key);
            float dip = r.range(.004f, .012f);
            std::vector<Vec3> p;
            for (int i = 0; i <= 8; ++i) p.push_back(pitch.transform_point(lerp(a, b, i / 8.f) - Z * (dip * 4 * (i / 8.f) * (1 - i / 8.f))));
            lines.add_strand(p, std::vector<float>(p.size(), .0021f), 0);
            Vec3 grip = lerp(a, b, .72f), d = normalize(b - a);
            f.rod(grip - d * .017f, grip + d * .017f, .006f, orange, 8);
            // Tail doubles back from the tensioner.
            Vec3 tail = grip + Vec3{.03f, .02f, -.06f};
            lines.add_strand({pitch.transform_point(grip), pitch.transform_point(lerp(grip, tail, .5f) + d * .02f), pitch.transform_point(tail)}, {.0019f, .0019f, .0019f}, 0);
            stake(b, b - a);
        };
        for (int k = 0; k < 4; ++k) {
            Vec3 p = shell(k, -1, .6f), o = normalize(Vec3{p.x, p.y, 0});
            guy(p + o * .012f, Vec3{p.x, p.y, 0} + o * .98f + Z * .035f, seed.child("guy", k));
            Vec3 foot = shell(k, -1, 1);
            f.bar({foot.x, foot.y, .02f}, Vec3{foot.x, foot.y, .02f} + o * .09f, .02f, .003f, shaft);
            stake(Vec3{foot.x, foot.y, .025f} + o * .1f, o);
            if (k == 1) continue;
            Vec3 m = shell(k, 0, .62f), n = normalize(Vec3{m.x, m.y, 0});
            guy(m, Vec3{m.x, m.y, 0} + n * .95f + Z * .035f, seed.child("side guy", k));
        }
        Vec3 peak = shell(1, 0, 1);
        lines.add_strand({pitch.transform_point(peak), pitch.transform_point(peak + Vec3{0, .05f, -.015f}), pitch.transform_point(peak + Vec3{0, .1f, -.035f})}, {.003f, .003f, .003f}, 0);
        stake(peak + Vec3{0, .1f, -.035f}, Y);
        out.curves.push_back(std::move(lines));
    }

    // Quarter-split billet: two riven faces and a bark arc, pith at the origin.
    std::vector<Vec2> billet(Rng& r, float radius) const {
        float sweep = r.range(1.15f, 2.1f);
        std::vector<Vec2> s{{0, 0}};
        for (int i = 0; i <= 5; ++i) {
            float a = sweep * (i / 5.f - .5f), q = radius * r.range(.94f, 1.05f);
            s.push_back({q * std::cos(a), q * std::sin(a)});
        }
        Vec2 mid;
        for (Vec2 p : s) mid += p * (1.f / s.size());
        for (Vec2& p : s) p = p - mid;
        return s;
    }
    void firewood(const Mat4& xf, float len, float radius, PartId part, Seed key, float burnt) {
        Rng r(key);
        auto s = billet(r, radius);
        Vec2 pith = s[0];
        timber.stock(xf, len, s, part, split, key, .013f, .006f, [&](Vec3 p, Vec4& c) {
            bool rim = std::hypot(p.y - pith.x, p.z - pith.y) > .85f * radius && std::abs(p.x) < .4999f * len;
            float rough = fbm(p * 23 + phase, 3);
            Vec3 rgb = c.xyz();
            float nir = c.w;
            if (rim) {
                rgb = lerp(bark.heart, bark.silver, saturate(.5f + rough)) * (1 + .9f * rough);
                nir = .24f;
            }
            if (burnt > 0) {
                float reach = smoothstep(.62f, .36f, std::abs(p.x) / len + .3f * rough) * burnt;
                Vec2 cell = worley_noise(p * 46);
                float plate = smoothstep(0, .2f, cell.y - cell.x), dust = smoothstep(.2f, .55f, rough + .4f * gradient_noise(p * 60)) * reach;
                rgb = lerp(rgb, Vec3{.017f, .016f, .015f} * (.5f + plate), std::min(1.f, 1.6f * reach));
                rgb = lerp(rgb, {.4f, .385f, .36f}, .8f * dust);
                nir = lerpf(nir, .04f + .3f * dust, std::min(1.f, 1.6f * reach));
            }
            c = {rgb, nir};
        });
    }

    void fire_ring() {
        Vec3 c{pit.x, pit.y, 0};
        for (int row = 0; row < 2; ++row) {
            int n = row ? 14 : 15;
            for (int i = 0; i < n; ++i) {
                Rng r(seed.child("ring", 20 * row + i));
                float a = kTwoPi * (i + .5f * row) / n + r.range(-.05f, .05f), q = .56f + r.range(-.02f, .025f) - .02f * row;
                float w = kPi * q / n * r.range(1.02f, 1.2f), d = r.range(.105f, .14f), h = r.range(.082f, .105f), tilt = r.range(-.12f, .12f), roll = r.range(-.15f, .15f);
                if (row && i == 5) continue; // one capstone has been knocked loose
                RockOptions o;
                o.subdivisions = 3;
                o.fracture_planes = 13;
                o.fracture_strength = .42f;
                o.flatten_bottom = 0;
                o.material = stone;
                o.part = ring;
                auto m = geom_ops::make_displaced_rock(seed.child("ring", 20 * row + i), {1, 1, 1}, o);
                for (Vec3& p : m.positions) {
                    // Squared-off cobbles nest closer than ellipsoids.
                    float k = std::pow(std::pow(std::abs(p.x), 4.f) + std::pow(std::abs(p.y), 4.f) + std::pow(std::abs(p.z), 4.f), .25f) / std::max(.01f, length(p));
                    p = p * (1 / lerpf(1, k, .7f)) * Vec3{d, w, h};
                }
                geom_ops::compute_normals(m);
                m.tangents.clear();
                Vec3 p0 = c + radial(a) * q + Z * (.045f + .158f * row);
                Mat4 xf = at(p0) * yaw(a) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll);
                float tone = r.range(.62f, 1.25f), warm = r.range(-.07f, .14f);
                Vec3 dye = Vec3{.178f * (1 + warm), .162f, .14f * (1 - warm)} * tone;
                for (size_t j = 0; j < m.positions.size(); ++j) {
                    Vec3 p = xf.transform_point(m.positions[j]), nrm = xf.transform_vector(m.normals[j]);
                    float inward = -dot(nrm, radial(a)), grain = fbm(p * 11 + phase, 4), speck = gradient_noise(p * 90);
                    float soot = saturate(smoothstep(-.05f, .75f, inward + .45f * grain) * 1.1f), lichen = smoothstep(.3f, .5f, gradient_noise(p * 17 + phase)) * (1 - soot) * .4f * wear;
                    Vec3 rgb = lerp(dye * (1 + .8f * grain + .35f * speck), {.021f, .019f, .017f}, .93f * soot);
                    rgb = lerp(rgb, {.19f, .2f, .14f}, lichen);
                    m.vertex_albedo.push_back({rgb, luminance(rgb) * 1.35f + .06f * lichen});
                }
                geom_ops::append_mesh(figured, m, xf);
            }
        }
        // Ash bed: pale and fluffy in the middle, charcoal toward the stones.
        Mesh bed;
        bed.default_material = cinder;
        bed.default_part = fire;
        patch(bed, 72, 20, [&](float u, float v) {
            float a = u == 1 ? 0 : u * kTwoPi, q = .52f * v;
            Vec3 p = radial(a) * q + c;
            float lump = fbm(p * 9 + phase, 4), char_mix = smoothstep(.08f, .3f, fbm(p * 16 + phase, 4) + .5f * (v - .62f));
            Vec3 rgb = lerp(Vec3{.47f, .455f, .43f} * (1 + .5f * lump), {.03f, .028f, .026f}, char_mix);
            bed.vertex_albedo.push_back({rgb, luminance(rgb)});
            return Vec3{p.x, p.y, .075f - .05f * v * v + .045f * lump};
        });
        geom_ops::compute_normals(bed);
        geom_ops::append_mesh(figured, bed);
        const std::array<Vec4, 7> lay{Vec4{.1f, .02f, .115f, .3f}, {-.09f, .05f, .12f, 1.35f}, {.02f, -.1f, .13f, 2.5f}, {.03f, .05f, .205f, 1.9f}, {-.05f, -.03f, .215f, .75f}, {.17f, -.15f, .1f, 2.1f}, {-.2f, -.12f, .1f, .5f}};
        for (size_t i = 0; i < lay.size(); ++i) {
            Rng r(seed.child("burnt", i));
            float tip = r.range(-.16f, .16f), spin = r.uniform() * 6, len = i > 4 ? r.range(.2f, .28f) : r.range(.44f, .56f), radius = r.range(.05f, .072f);
            firewood(at(c + lay[i].xyz()) * yaw(lay[i].w) * Mat4::rotation_y(tip) * Mat4::rotation_x(spin), len, radius, fire, seed.child("burnt", i), 1);
        }
        Stones coals(out, seed.child("coal"), 3, mat_id(B::DarkInterior), fire, 1, 9, {1, .8f, .7f});
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("coal", i));
            Vec2 d = r.disk();
            float size = r.range(.005f, .021f), spill = r.chance(.12f) ? 1.75f : 1;
            Vec3 p = c + Vec3{d.x, d.y, 0} * (.45f * spill);
            coals.put(r, {p.x, p.y, spill > 1 ? .02f : .075f}, size, Vec3(r.range(1, 4)));
        }
        coals.commit(out);
    }

    void picnic() {
        Mat4 xf = at({-2.75f, -.75f, 0}) * yaw(-.32f);
        const float len = 1.9f;
        auto beam = [&](Vec3 a, Vec3 b, float w, float h, Seed key, Vec3 up) {
            timber.beam(xf.transform_point(a), xf.transform_point(b), w, h, table, plank, key, xf.transform_vector(up), .006f, .0105f);
        };
        for (int i = 0; i < 5; ++i) {
            Rng r(seed.child("top", i));
            float y = (i - 2) * .15f, slip = r.range(-.012f, .012f);
            beam({-len / 2 + slip, y, .745f}, {len / 2 + slip, y, .745f}, .141f, .042f, seed.child("top", i), Z);
        }
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 2; ++i) beam({-len / 2, s * (.59f + .15f * i), .45f}, {len / 2, s * (.59f + .15f * i), .45f}, .141f, .042f, seed.child("seat", 2 * i + (s > 0)), Z);
        Frame f{hard, table, xf};
        for (float s : {-1.f, 1.f}) {
            float x = s * .64f;
            Seed key = seed.child("trestle", s > 0);
            beam({x, -.37f, .69f}, {x, .37f, .69f}, .042f, .09f, key.child("cleat"), Z);
            beam({x - s * .042f, -.78f, .385f}, {x - s * .042f, .78f, .385f}, .042f, .12f, key.child("bearer"), Z);
            for (float t : {-1.f, 1.f}) {
                beam({x, t * .69f, -.03f}, {x, t * .23f, .715f}, .042f, .135f, key.child("leg", t > 0), X);
                for (float z : {.36f, .41f}) f.rod({x + s * .02f, t * (.44f - .1f * (z - .36f)), z}, {x + s * .032f, t * (.44f - .1f * (z - .36f)), z}, .011f, iron, 6);
            }
            beam({x - s * .03f, 0, .39f}, {s * .14f, 0, .72f}, .042f, .09f, key.child("stay"), Y);
            for (int i = 0; i < 5; ++i)
                for (float u : {-1.f, 1.f}) f.local(at({x, (i - 2) * .15f + u * .04f, .766f})).lathe({{.0075f, 0}, {.006f, .0015f}, {0, .002f}}, 8, iron);
        }
        // Storm lantern and enamel pot left on the table.
        auto l = f.as(gear).local(at({.42f, .08f, .767f}));
        l.lathe({{0, 0}, {.062f, 0}, {.065f, .012f}, {.06f, .045f}, {.036f, .055f}, {.036f, .066f}}, 30, enamel);
        l.lathe({{.034f, .066f}, {.047f, .1f}, {.047f, .125f}, {.033f, .162f}}, 30, mat_id(B::ArchitecturalGlass));
        l.lathe({{.034f, .16f}, {.041f, .166f}, {.041f, .176f}, {.03f, .183f}, {.03f, .205f}, {.017f, .216f}, {0, .218f}}, 30, enamel);
        for (float s : {-1.f, 1.f}) l.tube({{s * .056f, 0, .03f}, {s * .068f, 0, .09f}, {s * .062f, 0, .16f}, {s * .032f, 0, .196f}}, .0042f, enamel, 8, 5);
        l.tube({{-.06f, 0, .17f}, {-.05f, .012f, .25f}, {0, .016f, .285f}, {.05f, .012f, .25f}, {.06f, 0, .17f}}, .0016f, alloy, 6, 5);
        auto p = f.as(gear).local(at({-.28f, -.14f, .767f}) * yaw(.6f));
        p.lathe({{0, 0}, {.088f, 0}, {.098f, .012f}, {.1f, .12f}, {.104f, .123f}, {.097f, .128f}, {.07f, .14f}, {.014f, .146f}, {.012f, .158f}, {.02f, .166f}, {0, .172f}}, 40, enamel);
        p.tube({{-.1f, 0, .105f}, {-.115f, 0, .19f}, {0, 0, .25f}, {.115f, 0, .19f}, {.1f, 0, .105f}}, .0024f, alloy, 8, 6);
    }

    void woodpile() {
        Mat4 xf = at({-.95f, -3.05f, 0}) * yaw(.07f);
        auto world = [&](Vec3 p) { return xf.transform_point(p); };
        const float half = .88f;
        for (float y : {-.12f, .12f}) round_log(figured, along(world({-half - .12f, y, .035f}), world({half + .12f, y, .035f})), 2 * half + .24f, .042f, .036f, wood, bark, seed.child("bearer", y > 0), 14, true);
        for (float s : {-1.f, 1.f}) round_log(figured, along(world({s * (half + .06f), 0, -.25f}), world({s * (half + .1f), .01f, .86f})), 1.11f, .034f, .029f, wood, bark, seed.child("stake", s > 0), 14, true);
        for (int j = 0; j < 6; ++j)
            for (int i = 0; i < 12; ++i) {
                Rng r(seed.child("cord", 12 * j + i));
                float x = lerpf(-half + .05f, half - .05f, (i + .5f * (j % 2) + .25f) / 12) + r.range(-.012f, .012f), y = r.range(-.03f, .03f), spin = r.uniform() * kTwoPi, skew = r.range(-.05f, .05f);
                float len = r.range(.38f, .44f), radius = r.range(.082f, .112f);
                if (j == 5 && (i < 3 || i > 8 || r.chance(.2f))) continue;
                firewood(xf * at({x, y, .125f + .106f * j}) * yaw(kHalfPi + skew) * Mat4::rotation_x(spin), len, radius, wood, seed.child("cord", 12 * j + i), 0);
            }
        // Chopping block, hatchet and a few billets waiting to be stacked.
        Vec3 b = world({1.42f, .5f, 0});
        round_log(figured, along(b - Z * .05f, b + Z * .36f), .41f, .19f, .175f, wood, bark, seed.child("block"), 34, true);
        Frame f{hard, gear, at(b + Z * .36f) * yaw(1.9f)};
        timber.beam(b + Vec3{-.045f, .1f, .435f}, b + Vec3{.2f, -.22f, .585f}, .022f, .036f, gear, split, seed.child("helve"));
        auto h = f.local(at({.0f, 0, .055f}));
        h.bar({.02f, .035f, .02f}, {.06f, .035f, .045f}, .03f, .05f, iron, Z, .006f);
        h.bar({-.03f, .035f, -.055f}, {.03f, .035f, .03f}, .012f, .075f, alloy, X, .004f);
        const std::array<Vec4, 5> loose{Vec4{1.75f, .15f, .055f, .4f}, {1.95f, .62f, .055f, 2}, {1.2f, .98f, .055f, 1.1f}, {1.68f, .3f, .13f, 1.4f}, {.75f, .55f, .055f, 2.6f}};
        for (size_t i = 0; i < loose.size(); ++i) {
            Rng r(seed.child("loose", i));
            firewood(at(world(loose[i].xyz())) * yaw(loose[i].w) * Mat4::rotation_x(r.uniform() * 6), .4f, .095f, wood, seed.child("loose", i), 0);
        }
        // Sitting log beside the fire.
        round_log(figured, along({.75f, 2.45f, .13f}, {-1.05f, 2.75f, .12f}), 1.82f, .17f, .15f, wood, bark, seed.child("seat"), 40, true);
    }

    float clearing(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float r = std::pow(std::pow(std::abs(x / (hx + .15f)), 2.6f) + std::pow(std::abs(y / (hy + .1f)), 2.6f), 1 / 2.6f);
        float open = smoothstep(1.13f, .82f, r + .2f * fbm(q * .75f, 4) + .06f * gradient_noise(q * 3.3f));
        float bend = -1.4f - .5f * std::sin(.45f * (y - hy));
        float path = smoothstep(.8f, .42f, std::abs(x - bend) + .22f * fbm(q * 1.3f, 3)) * smoothstep(hy - 1.5f, hy - .5f, y) * smoothstep(hy + 9, hy + 5, y);
        return std::max(open, path);
    }
    // Compacted earth where feet pass between the table, fire and tent.
    float trodden(float x, float y) const {
        float a = std::hypot(x - pit.x, y - pit.y), b = std::hypot((x + 2.6f) * .8f, y + .7f), c = std::hypot(x - 1.5f, y - .4f), d = std::abs(x + 1.4f) + std::max(0.f, 2.6f - y);
        return saturate(std::max({smoothstep(1.75f, .7f, a), .8f * smoothstep(1.7f, .7f, b), .8f * smoothstep(1.2f, .3f, c), .8f * smoothstep(.8f, .2f, d)}) + .7f * fbm(phase + Vec3{x, y, 0} * 1.5f, 4));
    }

    void site() {
        CutoutVolume pad;
        pad.half_extents = {hx - .6f, hy - .6f, 1};
        pad.blend_width = 2.2f;
        out.cutouts.push_back(pad);
        level_site(out, 30, B::MossLichen, B::MossLichen, 3);
        auto flat = [](float, float) { return 0.f; };
        earth(figured, {-hx - 1.4f, -hy - 1.2f}, {hx + 1.4f, hy + 9}, .06f, ground, soil, .016f, phase, [&](float x, float y) { return clearing(x, y); },
              [&](float x, float y, float k) {
                  Vec3 q = phase + Vec3{x, y, 0};
                  float mix = fbm(q * 2.1f, 4), pack = trodden(x, y), soot = .75f * smoothstep(1.05f, .55f, std::hypot(x - pit.x, y - pit.y) + .35f * mix);
                  Vec3 rgb = lerp(Vec3{.092f, .055f, .029f}, {.152f, .112f, .073f}, pack) * (1 + .55f * mix) * lerpf(.8f, 1, k);
                  rgb = lerp(rgb, {.05f, .046f, .042f}, soot);
                  return Vec4{rgb, luminance(rgb) * 1.75f};
              }, flat);
        std::array<InstanceGroup, 3> mats;
        for (int k = 0; k < 3; ++k) {
            // Fallen needles in bundles of three, lying in every direction.
            Prototype p;
            p.name = "Needle litter";
            auto& c = p.curves.emplace_back();
            c.material = needle;
            c.part = litter;
            for (int i = 0; i < 80; ++i) {
                Rng r(seed.child("needle", 100 * k + i));
                Vec2 d = r.disk();
                float a = r.uniform() * kTwoPi, len = r.range(.06f, .14f), tint = r.range(-1, .4f), z = r.range(.001f, .009f);
                for (int j = 0; j < 3; ++j) {
                    Vec3 s{d.x * .24f, d.y * .24f, z}, u = radial(a + .11f * (j - 1)), v = radial(a + .11f * (j - 1) + kHalfPi);
                    c.add_strand({s, s + u * (len * .5f) + v * .003f + Z * .003f, s + u * len + v * (.009f * (j - 1))}, {.0007f, .0007f, .0003f}, tint);
                }
            }
            mats[k].prototype_index = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < 4200; ++i) {
            Rng r(seed.child("mat", i));
            float x = r.range(-hx - 2, hx + 2), y = r.range(-hy - 2, hy + 3), gate = r.uniform(), spin = r.uniform() * kTwoPi, tone = r.range(.3f, .68f), size = r.range(.8f, 1.3f);
            int k = r.range_int(0, 2);
            float drift = smoothstep(-.25f, .3f, gradient_noise(phase + Vec3{x, y, 2} * 1.1f));
            if (gate > (1.05f - .92f * trodden(x, y)) * drift || std::hypot(x - pit.x, y - pit.y) < .85f || clearing(x, y) < .15f) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone * .92f, tone * .85f};
            mats[k].add(at({x, y, .017f}) * yaw(spin) * Mat4::scale({size, size, 1}), st);
        }
        for (auto& g : mats)
            if (g.count()) out.instances.push_back(std::move(g));
        // Twigs and cones.
        for (int k = 0; k < 4; ++k) {
            Prototype p;
            p.name = k < 3 ? "Fallen twig" : "Pine cone";
            Mesh m;
            if (k < 3) {
                Rng r(seed.child("twig", k));
                Vec3 a{-.14f, 0, .006f}, b{0, r.range(-.02f, .02f), .012f}, c{.15f, r.range(-.03f, .03f), .007f};
                Frame f{m, litter};
                f.tube({a, b, c}, .0045f, mat_id(B::PonderosaBarkOuter), 6, 3);
                f.tube({b, b + Vec3{.05f, .035f, .004f}, b + Vec3{.09f, .06f, -.004f}}, .0027f, mat_id(B::PonderosaBarkOuter), 5, 3);
            } else {
                for (int i = 0; i < 64; ++i) {
                    float t = i / 63.f, a = i * 2.39996f, w = .031f * std::pow(std::max(0.f, std::sin(kPi * (.12f + .82f * t))), .8f);
                    Vec3 o = radial(a), c = Vec3{(t - .45f) * .085f, o.x * w, o.y * w + .024f};
                    geom_ops::append_mesh(m, geom_ops::make_beveled_box({.0065f, .0055f, .0024f}, .001f, mat_id(B::PineCone), litter), at(c) * Mat4::rotation_x(a) * Mat4::rotation_z(.7f));
                }
                geom_ops::append_mesh(m, geom_ops::make_cylinder(.016f, .006f, .07f, 9, 1, mat_id(B::PonderosaBarkFissure), litter), at({-.034f, 0, .024f}) * Mat4::rotation_y(kHalfPi));
            }
            p.meshes.push_back(std::move(m));
            InstanceGroup g;
            g.prototype_index = out.add_prototype(std::move(p));
            for (int i = 0; i < (k < 3 ? 70 : 46); ++i) {
                Rng r(seed.child("debris", 100 * k + i));
                float x = r.range(-hx - .5f, hx + .5f), y = r.range(-hy - .5f, hy + .5f), spin = r.uniform() * kTwoPi, size = r.range(.7f, 1.4f), tone = r.range(.7f, 1.4f);
                if (clearing(x, y) < .3f || trodden(x, y) > .62f || std::hypot(x - 1.75f, y + 1.35f) < 1.5f) continue;
                InstanceState st;
                st.tint_scale = Vec3(tone);
                g.add(at({x, y, .016f}) * yaw(spin) * Mat4::scale(size), st);
            }
            if (g.count()) out.instances.push_back(std::move(g));
        }
        Stones pebbles(out, seed.child("pebbles"), 5, stone, rocks, 1, 8, {1, .8f, .6f}), boulders(out, seed.child("boulders"), 4, stone, rocks, 3, 11, {1, .8f, .62f});
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("pebble", i));
            float x = r.range(-hx - 1, hx + 1), y = r.range(-hy - 1, hy + 7), u = r.uniform(), tone = r.range(.55f, 1.25f);
            if (clearing(x, y) < .5f) continue;
            pebbles.put(r, {x, y, .014f}, .005f + .02f * std::pow(u, 4.f), Vec3{tone * 1.04f, tone, tone * .92f});
        }
        const std::array<Vec4, 7> kerb{Vec4{hx - .2f, 1.9f, .05f, .26f}, {hx - .45f, 2.35f, .03f, .17f}, {hx + .15f, 1.4f, .02f, .14f}, {-hx + .2f, 2.9f, .05f, .23f}, {-hx + .5f, 3.25f, .02f, .15f}, {.28f, 2.02f, .06f, .115f}, {2.9f, 3.35f, .04f, .2f}};
        for (size_t i = 0; i < kerb.size(); ++i) {
            Rng r(seed.child("kerb", i));
            float tone = r.range(.75f, 1.15f);
            boulders.put(r, kerb[i].xyz(), kerb[i].w, Vec3{tone * 1.05f, tone, tone * .93f}, .2f);
        }
        pebbles.commit(out);
        boulders.commit(out);
        sward(out, seed.child("meadow"), grass, env, {hx + 1.5f, hy + 1.5f}, 14, 24, {.05f, .17f},
              [&](float x, float y) { return .95f * smoothstep(.62f, .12f, clearing(x, y)) + .035f * smoothstep(.55f, .1f, trodden(x, y)); }, flat);
        InstanceGroup rank;
        rank.prototype_index = tuft(out, seed.child("rank"), grass, 90, .06f, {.14f, .36f}, 1, saturate(.22f + .6f * dormancy(env)), .0023f);
        for (int i = 0; i < 900; ++i) {
            Rng r(seed.child("bunch", i));
            float x = r.range(-hx - 4, hx + 4), y = r.range(-hy - 4, hy + 4), gate = r.uniform(), spin = r.uniform() * kTwoPi, size = r.range(.5f, 1.2f), tone = r.range(.6f, 1);
            if (clearing(x, y) > .4f || gate > smoothstep(-.1f, .4f, gradient_noise(phase + Vec3{x, y, 5} * .9f))) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone, tone * .85f};
            rank.add(at({x, y, 0}) * yaw(spin) * Mat4::scale(size), st);
        }
        out.instances.push_back(std::move(rank));
    }

    void build() {
        tent();
        fire_ring();
        picnic();
        woodpile();
        out.bounds = {{-hx, -hy, -.05f}, {hx, hy, tall + .05f}};
        site();
        figured.name = "Timber, stone and earth";
        hard.name = "Fittings and camp gear";
        cloth.name = "Tent fabric";
        out.meshes.push_back(std::move(figured));
        out.meshes.push_back(std::move(hard));
        out.meshes.push_back(std::move(cloth));
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.05f + .15f * a.drip_factor);
                a.drip_factor *= .3f;
                a.moisture = 0;
            }
        }
        out.estimated_mass_kg = 640;
        auto& h = out.terrain_hint;
        h.preferred_target_z = .5f;
        h.preferred_camera_dist = 12;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "campsite_tent_firepit_pad";
    out.category = "structure.recreation";
    out.meshes.reserve(4);
    Campsite{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("campsite_tent_firepit_pad", "structure.recreation",
                    "Backcountry campsite clearing with guyed dome tent, stone fire ring, timber picnic table and split firewood stack",
                    generate_asset)
