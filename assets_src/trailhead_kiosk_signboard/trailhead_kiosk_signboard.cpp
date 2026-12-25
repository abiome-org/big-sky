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

// Single-stroke capitals on a 4 x 6 grid. Digit pairs are points, spaces lift the pen.
const char* strokes(char c) {
    switch (c) {
    case 'A': return "0004264440 0242";
    case 'B': return "0006364544330333 334241300000";
    case 'C': return "453616050110 3041 1030";
    case 'D': return "00062644422000";
    case 'E': return "46060040 0333";
    case 'F': return "460600 0333";
    case 'G': return "4536160501103041432323";
    case 'H': return "0006 4046 0343";
    case 'I': return "2026";
    case 'K': return "0006 4602 1340";
    case 'L': return "060040";
    case 'M': return "0006234640";
    case 'N': return "00064046";
    case 'O': case '0': return "10304145361605011000 1030";
    case 'P': return "00063645443303";
    case 'R': return "00063645443303 2340";
    case 'S': return "4536160504133342413010 1001";
    case 'T': return "0646 2026";
    case 'U': return "060110304146";
    case 'V': return "062046";
    case 'W': return "0610233046";
    case 'X': return "0046 0640";
    case 'Y': return "062346 2320";
    case '1': return "152620";
    case '2': return "05163645440040";
    case '3': return "0516364544334241301001 1333";
    case '4': return "30360242";
    case '5': return "46060333424130 1001 1030";
    case '6': return "3616050110304142331302";
    case '7': return "064610";
    case '8': return "133342413010010213040516364544 4433";
    case '.': return "2020";
    case '-': return "1333";
    default: return "";
    }
}
// Calls emit(a, b) for every pen segment, in units of the cap height.
template <class Emit> void lettering(const std::string& text, Emit emit) {
    constexpr float advance = .93f;
    float x = -.5f * (advance * text.size() - .27f);
    for (char c : text) {
        Vec2 last;
        bool down = false;
        for (const char* s = strokes(c); *s; ++s) {
            if (*s == ' ') {
                down = false;
                continue;
            }
            Vec2 p{x + (s[0] - '0') / 6.f, (s[1] - '0') / 6.f - .5f};
            ++s;
            if (down) emit(last, p);
            else if (c == '.') emit(p, p);
            last = p;
            down = true;
        }
        x += advance;
    }
}
float segment(Vec2 p, Vec2 a, Vec2 b) {
    Vec2 d = b - a;
    float l = dot(d, d);
    return length(p - a - d * (l > 0 ? saturate(dot(p - a, d) / l) : 0));
}

// Painted display panel in metres. Later layers cover earlier ones.
struct Poster {
    struct Label {
        std::string text;
        Vec2 at;
        float size, weight;
        Vec3 ink;
    };
    std::vector<Label> labels;
    std::vector<std::vector<Vec2>> trails;
    Vec3 phase;
    static constexpr float w = 2.42f, h = .93f;
    static constexpr Vec2 map_lo{-1.17f, -.425f}, map_hi{.4f, .425f};

    static bool in(Vec2 p, Vec2 lo, Vec2 hi) { return p.x > lo.x && p.x < hi.x && p.y > lo.y && p.y < hi.y; }
    static float cover(float d, float r) { return smoothstep(r + .0022f, r - .0022f, d); }
    float terrain(Vec2 p) const {
        Vec3 q{p.x * 2.3f, p.y * 2.3f, 0};
        float peak = .62f * std::exp(-7 * ((p.x + .74f) * (p.x + .74f) + (p.y - .16f) * (p.y - .16f))) + .5f * std::exp(-9 * ((p.x - .16f) * (p.x - .16f) + (p.y - .24f) * (p.y - .24f)));
        return .36f + peak + .34f * fbm(q + phase, 4) - .32f * std::exp(-26 * (p.y - river(p.x)) * (p.y - river(p.x)));
    }
    static float river(float x) { return -.17f + .1f * std::sin(4.2f * x + .6f) + .035f * std::sin(11 * x); }
    static float lake(Vec2 p) {
        float a = std::atan2(p.y - .075f, p.x + .33f);
        return std::hypot((p.x + .33f) * .72f, (p.y - .075f) * 1.25f) + .011f * std::sin(2 * a + .7f) + .008f * std::sin(3 * a + 2) + .0035f * std::sin(7 * a);
    }

    void plan() {
        auto curve = [&](std::vector<Vec2> k) {
            std::vector<Vec2> out;
            for (size_t i = 0; i + 1 < k.size(); ++i) {
                Vec2 a = k[i ? i - 1 : 0], b = k[i], c = k[i + 1], d = k[std::min(i + 2, k.size() - 1)];
                for (int j = 0; j < 7; ++j) {
                    float t = j / 7.f, t2 = t * t, t3 = t2 * t;
                    out.push_back((b * 2 + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * t2 + (b * 3 - a - c * 3 + d) * t3) * .5f);
                }
            }
            out.push_back(k.back());
            trails.push_back(std::move(out));
        };
        curve({{-.12f, -.3f}, {-.2f, -.17f}, {-.17f, -.03f}, {-.24f, .1f}, {-.31f, .185f}, {-.45f, .16f}, {-.51f, .05f}, {-.42f, -.05f}, {-.28f, -.12f}, {-.2f, -.17f}});
        curve({{-.42f, -.05f}, {-.56f, -.03f}, {-.62f, .06f}, {-.7f, .03f}, {-.76f, .1f}, {-.69f, .15f}, {-.74f, .19f}});
        curve({{-.17f, -.03f}, {-.05f, .02f}, {.02f, .11f}, {.1f, .1f}, {.13f, .19f}, {.2f, .2f}, {.17f, .25f}});
        const Vec3 navy{.03f, .04f, .035f}, cream{.62f, .58f, .43f}, blue{.03f, .12f, .24f}, brown{.09f, .05f, .025f};
        auto say = [&](std::string s, float x, float y, float size, float weight, Vec3 ink) { labels.push_back({std::move(s), {x, y}, size, weight, ink}); };
        say("PINE RIDGE TRAIL MAP", -.385f, .383f, .046f, .0042f, cream);
        say("MIRROR LAKE", -.335f, .225f, .02f, .0019f, blue);
        say("GRANITE PEAK", -.8f, .235f, .021f, .0021f, brown);
        say("2847 M", -.8f, .205f, .017f, .0018f, brown);
        say("LOOKOUT", .19f, .29f, .021f, .0021f, brown);
        say("BEAR CREEK", -.63f, -.325f, .019f, .0018f, blue);
        say("YOU ARE HERE", .085f, -.262f, .023f, .0024f, {.4f, .025f, .02f});
        say("LEGEND", -1.03f, -.262f, .02f, .002f, navy);
        say("LAKE LOOP 3.2", -.985f, -.3f, .0155f, .0016f, navy);
        say("SUMMIT 6.8", -1.0f, -.335f, .0155f, .0016f, navy);
        say("LOOKOUT 2.1", -.994f, -.37f, .0155f, .0016f, navy);
        say("N", .335f, .325f, .03f, .003f, navy);
        say("TRAIL SAFETY", .635f, .375f, .034f, .0036f, cream);
        const std::array<const char*, 5> rules{"STAY ON MARKED TRAILS", "PACK OUT ALL LITTER", "KEEP DOGS ON A LEASH", "CARRY WATER AND MAP", "FIRES IN RINGS ONLY"};
        for (int i = 0; i < 5; ++i) say(rules[i], .65f, .295f - .052f * i, .0168f, .0018f, navy);
        say("BEAR COUNTRY", 1.03f, .3f, .0255f, .0028f, {.03f, .03f, .03f});
        say("STORE FOOD", 1.03f, .055f, .019f, .002f, navy);
        say("TRAIL STATUS", .635f, -.045f, .022f, .0024f, cream);
        say("OPEN", .73f, -.105f, .018f, .0019f, {.02f, .16f, .05f});
        say("OPEN", .73f, -.155f, .018f, .0019f, {.02f, .16f, .05f});
        say("CLOSED", .735f, -.205f, .018f, .0019f, {.4f, .02f, .015f});
        say("LAKE", .54f, -.105f, .018f, .0019f, navy);
        say("LOOKOUT", .555f, -.155f, .018f, .0019f, navy);
        say("SUMMIT", .55f, -.205f, .018f, .0019f, navy);
        say("WILDFLOWERS", 1.03f, -.08f, .021f, .0022f, cream);
    }

    Vec4 ink(Vec2 p) const {
        // Cork and hemlock backing board between the sheets.
        float cork = gradient_noise(Vec3{p.x, p.y, 0} * 170) + .6f * gradient_noise(Vec3{p.x, p.y, 1} * 60);
        Vec3 c = Vec3{.2f, .118f, .058f} * (1 + .38f * cork);
        float nir = .42f;
        auto sheet = [&](Vec2 lo, Vec2 hi, Vec3 paper) {
            Vec2 s{.006f, -.007f};
            if (in(p, lo + s, hi + s)) c *= .52f;
            if (!in(p, lo, hi)) return false;
            c = paper * (1 + .05f * gradient_noise(Vec3{p.x, p.y, 2} * 9));
            nir = .6f;
            return true;
        };
        auto over = [&](Vec3 k, float a) { c = lerp(c, k, saturate(a)); };
        if (sheet(map_lo, map_hi, {.52f, .54f, .4f})) {
            float e = .004f, z = terrain(p), dx = (terrain({p.x + e, p.y}) - z) / e, dy = (terrain({p.x, p.y + e}) - z) / e, slope = std::hypot(dx, dy);
            float hyps = smoothstep(.2f, .95f, z), wood = smoothstep(-.12f, .12f, fbm(Vec3{p.x * 5, p.y * 5, 4} + phase, 3) - .8f * (hyps - .45f));
            c = lerp(Vec3{.5f, .5f, .33f}, {.55f, .44f, .29f}, hyps);
            c = lerp(c, Vec3{.27f, .4f, .19f}, .62f * wood);
            c *= clampf(1 + .16f * (.7f * dy - dx), .55f, 1.35f);
            const float step = .045f;
            float k = z / step, off = std::abs(k - std::round(k)) * step / std::max(slope, .04f);
            bool index = int(std::lround(k)) % 5 == 0;
            over({.3f, .17f, .075f}, (index ? .85f : .5f) * cover(off, index ? .0022f : .0011f));
            float bank = std::abs(p.y - river(p.x)) / std::sqrt(1 + 1.1f * std::pow(std::cos(4.2f * p.x + .6f), 2.f));
            over({.1f, .27f, .42f}, cover(bank, .0055f));
            float shore = lake(p);
            over({.13f, .31f, .46f}, cover(shore, .072f));
            over({.04f, .14f, .27f}, cover(std::abs(shore - .072f), .0014f));
            const std::array<Vec3, 3> dye{Vec3{.48f, .03f, .02f}, {.55f, .22f, .015f}, {.09f, .05f, .3f}};
            for (size_t i = 0; i < trails.size(); ++i) {
                float d = 1, run = 0, s = 0;
                for (size_t j = 0; j + 1 < trails[i].size(); ++j) {
                    float q = segment(p, trails[i][j], trails[i][j + 1]);
                    if (q < d) d = q, s = run + length(p - trails[i][j]);
                    run += length(trails[i][j + 1] - trails[i][j]);
                }
                over({.7f, .69f, .6f}, .8f * cover(d, .0068f));
                if (i != 1 || std::fmod(s, .03f) < .02f) over(dye[i], cover(d, .0042f));
            }
            // Entrance road, trailhead star and summit triangles.
            float road = segment(p, {-.12f, -.3f}, {.4f, -.385f});
            over({.12f, .11f, .1f}, cover(road, .009f));
            over({.62f, .6f, .52f}, cover(road, .0062f));
            Vec2 s = p - Vec2{-.12f, -.3f};
            float a = std::atan2(s.x, s.y), star = .012f + .0095f * std::cos(5 * a);
            over({.66f, .65f, .6f}, cover(length(s), .029f));
            over({.5f, .02f, .015f}, cover(std::max(length(s) - .0265f, 0.f), .0f) * cover(std::abs(length(s) - .0245f), .0025f) + smoothstep(star + .003f, star - .002f, length(s)));
            for (Vec2 m : {Vec2{-.74f, .19f}, Vec2{.17f, .25f}}) {
                Vec2 d = p - m;
                if (std::abs(d.x) * 1.7f + d.y < .017f && d.y > -.011f) c = {.05f, .03f, .02f};
            }
            if (in(p, {-1.158f, -.4f}, {-.875f, -.238f})) {
                c = {.58f, .56f, .44f};
                for (int i = 0; i < 3; ++i) over(dye[i], cover(segment(p, {-1.145f, -.3f - .035f * i}, {-1.105f, -.3f - .035f * i}), .0044f));
            }
            Vec2 n = p - Vec2{.335f, .265f};
            if (n.y < .035f && n.y > -.03f && std::abs(n.x) < .3f * (.035f - n.y)) c = n.x < 0 ? Vec3{.03f, .035f, .03f} : Vec3{.5f, .49f, .42f};
            if (std::abs(p.y + .4f) < .0045f && p.x > -.72f && p.x < -.42f) c = std::fmod(p.x + 2.22f, .1f) < .05f ? Vec3{.03f, .03f, .03f} : Vec3{.62f, .6f, .53f};
            if (p.y > .342f) c = {.024f, .062f, .038f}, nir = .16f;
            if (std::min({p.x - map_lo.x, map_hi.x - p.x, p.y - map_lo.y, map_hi.y - p.y}) < .006f) c = {.024f, .062f, .038f};
        }
        if (sheet({.44f, .045f}, {.86f, .425f}, {.61f, .59f, .5f}) && p.y > .338f) c = {.33f, .1f, .025f};
        if (sheet({.44f, -.245f}, {.86f, -.005f}, {.62f, .61f, .55f})) {
            if (p.y > -.075f) c = {.024f, .062f, .038f};
            if (std::abs(p.y + .13f) < .001f || std::abs(p.y + .18f) < .001f) c *= .5f;
        }
        if (sheet({.9f, .015f}, {1.165f, .345f}, {.62f, .46f, .05f})) {
            // Bear silhouette from overlapping ovals.
            auto oval = [&](float x, float y, float a, float b) { return std::hypot((p.x - x) / a, (p.y - y) / b) < 1; };
            if (oval(1.03f, .185f, .062f, .036f) || oval(.972f, .2f, .028f, .023f) || oval(.948f, .192f, .016f, .011f) || oval(.98f, .222f, .008f, .009f) || oval(.99f, .15f, .012f, .034f) ||
                oval(1.012f, .148f, .011f, .032f) || oval(1.066f, .15f, .014f, .035f) || oval(1.085f, .152f, .011f, .031f)) c = {.022f, .02f, .018f};
            if (std::min({p.x - .9f, 1.165f - p.x, p.y - .015f, .345f - p.y}) < .007f) c = {.025f, .024f, .022f};
        }
        if (sheet({.9f, -.335f}, {1.165f, -.045f}, {.19f, .3f, .13f})) {
            Vec3 q{p.x, p.y, 0};
            Vec2 bud = worley_noise(q * 46);
            float bed = smoothstep(.03f, -.06f, p.y + .13f + .03f * fbm(q * 8, 2));
            c = lerp(Vec3{.3f, .42f, .6f}, Vec3{.06f, .13f, .035f} * (1 + .8f * gradient_noise(q * 70)), bed);
            float hue = value_noise(Vec3{std::floor(p.x * 30), std::floor(p.y * 30), 7});
            if (bud.x < .3f && bed > .7f) c = hue < .4f ? Vec3{.55f, .33f, .02f} : hue < .7f ? Vec3{.33f, .06f, .36f} : Vec3{.55f, .08f, .05f};
            if (p.y > -.107f) c = {.05f, .1f, .16f};
        }
        // Ranger notices, one curling and sun-faded.
        if (sheet({.47f, -.415f}, {.64f, -.275f}, {.55f, .56f, .58f}) || sheet({.68f, -.4f}, {.83f, -.285f}, {.6f, .52f, .24f}) || sheet({.93f, -.425f}, {1.13f, -.36f}, {.6f, .58f, .52f})) {
            float l = p.y * 78, row = std::floor(l);
            if (l - row > .3f && l - row < .62f && value_noise({std::floor(p.x * 130), row, 0}) > .3f) c *= .32f;
        }
        for (Vec2 pin : {Vec2{-1.155f, .41f}, {.385f, .41f}, {.65f, .415f}, {.65f, -.013f}, {1.033f, .335f}, {1.033f, -.055f}, {.555f, -.283f}, {.755f, -.293f}, {1.03f, -.367f}})
            over({.5f, .03f, .02f}, cover(length(p - pin), .0055f));
        for (auto& t : labels) {
            Vec2 q = (p - t.at) / t.size;
            if (std::abs(q.y) > .8f || std::abs(q.x) > .5f * t.text.size() + .5f) continue;
            float d = 9;
            lettering(t.text, [&](Vec2 a, Vec2 b) { d = std::min(d, segment(q, a, b)); });
            over(t.ink, smoothstep(t.weight + .0013f, t.weight - .0009f, d * t.size));
        }
        return {c, nir};
    }
};

struct Kiosk {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float rx = .5f * clampf(params.get_float("width", 4.5f), 4.1f, 6), ry = .86f;
    float eave = 2.17f, pitch = std::tan(deg_to_rad(clampf(params.get_float("roof_pitch_deg", 31), 22, 42)));
    float cosine = 1 / std::sqrt(1 + pitch * pitch), run = ry / cosine, ridge = eave + ry * pitch;
    float px = 1.52f, face = .17f, mid = 1.36f; // post line, glazing plane and board centre
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId posts = out.register_part("Peeled cedar posts and braces", "building.framing");
    PartId roof = out.register_part("Cedar shake roof", "building.roof");
    PartId lath = out.register_part("Purlins and skip sheathing", "building.beam");
    PartId board = out.register_part("Bulletin board frame", "sign.frame");
    PartId map = out.register_part("Trail map and notices", "sign.panel");
    PartId glazing = out.register_part("Display glazing", "building.glass");
    PartId header = out.register_part("Routed header sign", "sign.text");
    PartId box = out.register_part("Brochure box", "sign.brochure_box");
    PartId stop = out.register_part("Timber wheel stop", "ground.wheel_stop");
    PartId hardware = out.register_part("Bolts, hinges and lock", "building.hardware");
    PartId gravel = out.register_part("Crushed gravel apron", "ground.gravel");
    PartId rocks = out.register_part("Boulders", "geology.boulder");
    PartId grass = out.register_part("Verge grasses", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M sawn = finish(lib, "weathered_cedar", B::WeatheredTimber, {.22f, .16f, .1f}, .42f, .8f, D::LimeMortar, .1f);
    M print = finish(lib, "printed_panel", B::LimeMortar, {.5f, .5f, .4f}, .55f, .55f, D::None);
    M paint = finish(lib, "routed_letter_paint", B::LimeMortar, {.6f, .5f, .22f}, .6f, .6f, D::None);
    M stone = finish(lib, "crushed_stone", B::LimeMortar, {.19f, .172f, .145f}, .25f, .92f, D::SoilGravel, .32f, 44);
    M boulder = finish(lib, "field_boulder", B::LimeMortar, {.185f, .172f, .15f}, .24f, .86f, D::LimeMortar, .22f, 50);
    M iron = metal(lib, "blackened_iron", {.03f, .028f, .026f}, .6f, .2f), zinc = metal(lib, "dulled_galvanizing", {.24f, .243f, .24f}, .52f, .7f);
    M steel = metal(lib, "rusted_rebar", {.13f, .055f, .025f}, .85f, .15f);
    Wood peeled{{.34f, .185f, .082f}, {.27f, .222f, .164f}, .54f, .41f, .1f + .5f * wear, sawn};
    Wood shake{{.2f, .108f, .054f}, {.178f, .162f, .138f}, .42f, .34f, .3f + .5f * wear, sawn};
    Wood trim_wood{{.21f, .108f, .046f}, {.2f, .152f, .104f}, .46f, .37f, .08f + .4f * wear, sawn};
    Wood stained{{.055f, .031f, .017f}, {.085f, .062f, .044f}, .26f, .26f, .1f + .3f * wear, sawn};
    Wood treated{{.14f, .096f, .056f}, {.175f, .153f, .122f}, .38f, .33f, .35f + .4f * wear, sawn};
    Mesh figured{}, hard{};
    Timber timber{figured};
    Frame f{hard, hardware};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    M glazed() {
        auto m = lib.get(print);
        m.name = "acrylic_faced_print";
        m.coat_weight = .3f;
        m.coat_roughness = .05f;
        return lib.register_material(m);
    }
    void pole(Vec3 a, Vec3 b, float r0, float r1, PartId part, Seed key, int sides = 22) { round_log(figured, along(a, b), length(b - a), r0, r1, part, peeled, key, sides); }
    void bolt(Vec3 p, Vec3 n, float r) const {
        auto b = Basis::from_normal(n);
        auto g = f.local(Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
        g.lathe({{r * 2.1f, 0}, {r * 2.1f, r * .3f}, {0, r * .3f}}, 14, iron);
        g.lathe({{r * 1.1f, r * .3f}, {r * 1.1f, r * 1.1f}, {0, r * 1.15f}}, 6, iron);
    }

    void frame() {
        for (float s : {-1.f, 1.f}) {
            int id = s > 0;
            Seed key = seed.child("post", id);
            Vec3 foot{s * px, 0, -.55f}, head{s * (px - .012f), .004f, ridge - .2f};
            pole(foot, head, .142f, .118f, posts, key, 40);
            // Outlookers carry the eave poles, braced back to the post both ways.
            float x = s * px, z = eave - .085f;
            pole({x, -ry + .02f, z}, {x, ry - .02f, z}, .062f, .056f, posts, key.child("outlooker"), 24);
            for (float t : {-1.f, 1.f}) {
                pole({x, t * .05f, z - .66f}, {x, t * (ry - .24f), z - .01f}, .046f, .042f, posts, key.child("arm", t > 0), 20);
                bolt({x + s * .06f, t * (ry - .3f), z}, X * s, .009f);
            }
            pole({x - s * .05f, 0, 1.98f - .06f}, {x - s * .52f, 0, ridge - .2f}, .046f, .042f, posts, key.child("knee"), 20);
            pole({x + s * .05f, 0, ridge - .62f}, {x + s * .52f, 0, ridge - .16f}, .046f, .042f, posts, key.child("outer knee"), 20);
            bolt({x, .13f, z}, Y, .011f);
            bolt({x, .128f, 1.98f}, Y, .011f);
        }
        for (float s : {-1.f, 1.f}) pole({-rx + .1f, s * (ry - .1f), eave - .005f}, {rx - .1f, s * (ry - .1f), eave + .005f}, .058f, .05f, lath, seed.child("eave pole", s > 0), 24);
        pole({-rx + .1f, 0, ridge - .115f}, {rx - .1f, 0, ridge - .105f}, .068f, .058f, lath, seed.child("ridge pole"), 24);
    }

    Mat4 slope(float side) const {
        return Mat4::from_basis(X * side, {0, side * cosine, -pitch * cosine}, {0, side * pitch * cosine, cosine}, {0, 0, ridge});
    }
    void shingles() {
        const float expose = .178f, len = .43f;
        int rows = int(std::ceil(run / expose));
        for (float s : {-1.f, 1.f}) {
            Mat4 xf = slope(s);
            int side = s > 0;
            for (int i = 0; i < 6; ++i) {
                float x = lerpf(-rx + .16f, rx - .16f, i / 5.f);
                pole(xf.transform_point({x, .02f, .0f}), xf.transform_point({x, run - .03f, .0f}), .04f, .036f, lath, seed.child("rafter", 2 * i + side), 16);
            }
            for (int i = 0; i < 6; ++i) timber.stock(xf * at({0, .07f + i * (run - .1f) / 5, .05f}), 2 * rx - .06f, squared(.09f, .02f, .002f), lath, trim_wood, seed.child("lath", 2 * i + side), .018f, .002f);
            for (int j = 0; j <= rows; ++j) {
                // Starter course doubles the eave, later courses step upslope.
                float butt = run + .035f - std::max(0, j - 1) * expose;
                Rng r(seed.child("course", 2 * j + side));
                float x = -rx + r.range(-.02f, .02f);
                for (int k = 0; x < rx - .03f; ++k) {
                    float w = std::min(r.range(.085f, .215f), rx + .015f - x), drop = r.range(-.013f, .013f), lift = r.range(0, .004f), skew = r.range(-.014f, .014f), th = r.range(.013f, .021f);
                    if (w < .035f) break;
                    float l = std::min(len, butt + .02f), layer = .068f + (j ? .011f : 0);
                    Mat4 place = xf * at({x + w / 2, butt + drop - l / 2, layer + lift}) * yaw(-kHalfPi + skew) * Mat4::rotation_y(.047f);
                    float grown = r.range(0, 1);
                    timber.stock(place, l, squared(w - .006f, th, .0025f), roof, shake, seed.child("shake", 1000 * (2 * j + side) + k), .031f, .0015f, [&](Vec3 p, Vec4& c) {
                        // Butts darken with runoff, moss creeps out of the shaded keyways.
                        float lap = l / 2 - p.x < expose ? 1.f : 0.f, tip = smoothstep(.06f, 0, l / 2 - p.x);
                        float moss = smoothstep(.62f, .95f, grown * .55f + .75f * fbm(p * 13 + phase + Vec3{x, butt, s}, 3) + (s < 0 ? .27f : .02f)) * wear;
                        float g = (1 - .28f * tip * wear) * lerpf(.6f, 1, lap);
                        c = {lerp(c.xyz() * g, {.052f, .068f, .022f}, .85f * moss), lerpf(c.w * g, .3f, .8f * moss)};
                    });
                    x += w;
                }
            }
            for (float e : {-1.f, 1.f})
                timber.beam(xf.transform_point({e * (rx - .03f), -.01f, .002f}), xf.transform_point({e * (rx - .03f), run + .01f, .002f}), .032f, .15f, roof, trim_wood, seed.child("barge", 2 * side + (e > 0)), xf.transform_vector(Z));
        }
        // Ridge laid in lapped pairs away from the wind.
        int caps = int(2 * rx / .2f);
        for (int i = 0; i <= caps; ++i)
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("cap", 2 * i + (s > 0)));
                float x = -rx + .14f + i * (2 * rx - .28f) / caps, w = r.range(.135f, .15f), skew = r.range(-.02f, .02f);
                timber.stock(slope(s) * at({s * x, .012f - .006f * (s > 0), .112f + .006f * (s > 0)}) * yaw(skew) * Mat4::rotation_y(s * .055f), .33f, squared(w, .016f, .0025f), roof, shake, seed.child("cap", 2 * i + (s > 0)), .024f);
            }
    }

    void display() {
        const float w = Poster::w, h = Poster::h;
        Poster poster;
        poster.phase = Vec3{3.7f, 1.9f, 5.2f};
        poster.plan();
        const float gap = -(Poster::map_hi.x + .02f); // the stile falls beside the map sheet
        auto print_bay = [&](Vec2 span, float texel, M finish) {
            Mesh sheet;
            sheet.default_material = finish;
            sheet.default_part = map;
            float bay = span.y - span.x;
            int nx = int(bay / texel), ny = int(h / texel);
            patch(sheet, nx, ny, [&](float u, float v) {
                Vec2 p{span.x + u * bay, (v - .5f) * h};
                Vec4 c;
                for (int k = 0; k < 4; ++k) c = c + poster.ink(p + Vec2{k & 1 ? .25f : -.25f, k & 2 ? .25f : -.25f} * texel) * .25f;
                // Sun-fading and a little condensation staining along the sill.
                float fade = .1f * wear, damp = wear * smoothstep(.12f, 0, v + .05f * gradient_noise(Vec3{p.x * 6, 0, 0} + phase));
                float grey = luminance(c.xyz());
                sheet.vertex_albedo.push_back({lerp(c.xyz(), Vec3(grey * .9f + .05f), fade) * (1 - .22f * damp), c.w});
                return Vec3{-p.x, face - .034f, mid + p.y};
            });
            geom_ops::compute_normals(sheet);
            geom_ops::append_mesh(figured, sheet);
        };
        // The map is bonded behind clear acrylic. Loose notices sit behind a glass sash.
        print_bay({-w / 2, -gap}, .0045f, glazed());
        print_bay({-gap, w / 2}, .005f, print);
        // Tongue-and-groove back, visible from behind the kiosk.
        for (int i = 0; i < 8; ++i) timber.beam({-w / 2 - .05f, face - .058f, mid - h / 2 + (i + .5f) * h / 8}, {w / 2 + .05f, face - .058f, mid - h / 2 + (i + .5f) * h / 8}, .024f, h / 8 - .0015f, board, trim_wood, seed.child("back", i), Z, .004f, .018f);
        const float t = .085f, d = .105f;
        for (float s : {-1.f, 1.f}) {
            timber.beam({s * (w + t) / 2, face - .015f, mid - h / 2 - t}, {s * (w + t) / 2, face - .015f, mid + h / 2 + t}, t, d, board, trim_wood, seed.child("stile", s > 0), Y, .006f);
            timber.beam({-w / 2, face - .015f, mid + s * (h + t) / 2}, {w / 2, face - .015f, mid + s * (h + t) / 2}, d, t, board, trim_wood, seed.child("rail", s > 0), Z, .006f);
        }
        // Two hinged sashes over the display, meeting at a locked stile.
        auto g = f.as(glazing);
        const std::array<Vec2, 2> bays{Vec2{-w / 2, gap - .017f}, {gap + .017f, w / 2}};
        for (auto bay : bays) {
            if (bay.x < 0 && bay.y < 0) {
                Mesh pane;
                pane.default_material = mat_id(B::ArchitecturalGlass);
                pane.default_part = glazing;
                patch(pane, 1, 1, [&](float u, float v) { return Vec3{lerpf(bay.y, bay.x, u), face + .012f, mid + (v - .5f) * h}; });
                geom_ops::compute_normals(pane);
                g.add(pane);
            }
            for (float z : {-1.f, 1.f}) f.box({(bay.x + bay.y) / 2, face + .012f, mid + z * (h / 2 - .01f)}, {bay.y - bay.x, .02f, .022f}, iron, .002f);
            for (float x : {bay.x + .01f, bay.y - .01f}) f.box({x, face + .012f, mid}, {.022f, .02f, h - .02f}, iron, .002f);
        }
        for (float s : {-1.f, 1.f})
            for (float z : {-.31f, .31f}) {
                f.box({s * (w / 2 + .014f), face + .041f, mid + z}, {.05f, .006f, .075f}, iron, .001f);
                f.rod({s * w / 2, face + .046f, mid + z - .038f}, {s * w / 2, face + .046f, mid + z + .038f}, .006f, iron, 10);
            }
        f.box({gap, face + .034f, mid - .03f}, {.05f, .024f, .045f}, zinc, .004f);
        f.tube({{gap - .013f, face + .034f, mid - .01f}, {gap - .013f, face + .034f, mid + .018f}, {gap, face + .034f, mid + .03f}, {gap + .013f, face + .034f, mid + .018f}, {gap + .013f, face + .034f, mid - .01f}}, .0035f, zinc, 8, 4);
        // Cross poles behind the case tie the two posts.
        for (float z : {mid + h / 2 + .06f, mid - h / 2 - .07f}) pole({-px, .015f, z}, {px, .015f, z}, .052f, .047f, posts, seed.child("tie", z > mid), 24);
        // Drip board sheds rain clear of the glass.
        timber.stock(at({0, face + .035f, mid + h / 2 + t + .012f}) * Mat4::rotation_x(-.17f), w + .3f, squared(.15f, .022f, .003f), board, trim_wood, seed.child("drip"));
    }

    void sign() {
        const float w = 2.72f, y = ry + .02f, z = eave - .2f, h = .255f;
        std::string title = "PINE RIDGE TRAILHEAD";
        timber.stock(at({0, y, z}), w, squared(.042f, h, .009f), header, stained, seed.child("header"), .0085f, .002f);
        auto g = f.as(header);
        // Letters are cut into the stained face and filled with yellow enamel.
        const float cap = .128f, front = y + .0212f;
        lettering(title, [&](Vec2 a, Vec2 b) {
            Vec3 p{-a.x * cap, front, z + .008f + a.y * cap}, q{-b.x * cap, front, z + .008f + b.y * cap};
            if (length(q - p) > 1e-4f) g.bar(p, q, .0225f, .0035f, paint, Y, .001f);
            for (Vec3 e : {p, q}) g.rod(e - Y * .0017f, e + Y * .0017f, .01125f, paint, 14);
        });
        for (float s : {-1.f, 1.f}) {
            g.box({0, front, z + s * (h / 2 - .02f)}, {w - .06f, .003f, .006f}, paint, .0005f);
            g.box({s * (w / 2 - .031f), front, z}, {.006f, .003f, h - .034f}, paint, .0005f);
            for (float x : {-.42f, .42f}) {
                f.box({x * w, y + s * .024f, z + .15f}, {.032f, .005f, .22f}, iron, .001f);
                bolt({x * w, y + s * .026f, z + .085f}, Y * s, .007f);
            }
        }
    }

    void brochures() {
        // Cedar box on the right-hand post, with a sloped lid and acrylic front.
        Vec3 c{-px, .235f, 1.12f};
        auto slab = [&](Vec3 o, Vec3 s, int id) {
            timber.stock(at(c + o) * Mat4::rotation_y(-kHalfPi), s.z, squared(s.y, s.x, .003f), box, trim_wood, seed.child("box", id), .01f);
        };
        const float w = .29f, d = .16f, h = .33f;
        slab({0, -d / 2, .025f}, {w, .018f, h + .05f}, 0);
        for (float s : {-1.f, 1.f}) slab({s * (w / 2 - .009f), 0, 0}, {.018f, d, h}, 1 + (s > 0));
        slab({0, d / 2 - .009f, -h / 2 + .06f}, {w - .036f, .018f, .12f}, 3);
        timber.stock(at(c + Vec3{0, 0, -h / 2 + .009f}), w - .036f, squared(d - .02f, .018f, .002f), box, trim_wood, seed.child("box", 4));
        timber.stock(at(c + Vec3{0, .012f, h / 2 + .024f}) * Mat4::rotation_x(-.27f), w + .06f, squared(d + .1f, .02f, .004f), box, shake, seed.child("box", 5), .011f);
        f.rod(c + Vec3{-w / 2, -d / 2 + .012f, h / 2 + .055f}, c + Vec3{w / 2, -d / 2 + .012f, h / 2 + .055f}, .005f, zinc, 10);
        Mesh pane;
        pane.default_material = mat_id(B::ArchitecturalGlass);
        pane.default_part = box;
        patch(pane, 1, 1, [&](float u, float v) { return c + Vec3{(.5f - u) * (w - .036f), d / 2 - .012f, -.05f + v * .13f}; });
        geom_ops::compute_normals(pane);
        f.add(pane);
        // Fanned leaflets with a coloured masthead.
        for (int i = 0; i < 16; ++i) {
            Rng r(seed.child("leaflet", i));
            float x = (i % 2 ? .062f : -.062f) + r.range(-.004f, .004f), y = -.045f + .0062f * i, z = r.range(-.006f, .012f), lean = r.range(-.03f, .02f);
            Mesh m;
            m.default_material = print;
            m.default_part = box;
            m.double_sided = true;
            patch(m, 8, 24, [&](float u, float v) {
                Vec3 k = v > .74f ? (i % 2 ? Vec3{.03f, .1f, .055f} : Vec3{.05f, .1f, .2f}) : v > .32f && v < .68f && u > .1f && u < .9f ? Vec3{.16f, .24f, .12f} * (1 + gradient_noise(Vec3{u * 6, v * 9, float(i)})) : Vec3{.58f, .57f, .52f};
                m.vertex_albedo.push_back({k, .55f});
                return Vec3{(.5f - u) * .104f, .004f * std::sin(u * 3), v * .215f};
            });
            geom_ops::compute_normals(m);
            geom_ops::append_mesh(figured, m, at(c + Vec3{x, y, -h / 2 + .02f + z}) * Mat4::rotation_x(lean));
        }
        for (float z : {-.09f, .11f}) f.box(c + Vec3{0, -d / 2 - .014f, z}, {.2f, .012f, .035f}, iron, .002f);
    }

    static constexpr float kerb_y = 1.5f;
    void wheel_stop() {
        timber.beam({-1.42f, kerb_y, .088f}, {1.4f, kerb_y + .02f, .092f}, .19f, .2f, stop, treated, seed.child("stop"), Z, .017f, .0095f);
        for (float x : {-1.05f, 1.02f}) {
            f.local(at({x, kerb_y + .01f, .189f})).lathe({{.021f, 0}, {.021f, .002f}, {.0115f, .003f}, {.0115f, .021f}, {.008f, .025f}, {0, .025f}}, 16, steel);
        }
    }

    float apron(float x, float y) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float n = .3f * fbm(q * .8f, 4) + .05f * gradient_noise(q * 4);
        float pad = smoothstep(1.12f, .86f, std::pow(std::pow(std::abs(x / 2.75f), 3.f) + std::pow(std::abs((y - .35f) / 1.85f), 3.f), 1 / 3.f) + n);
        // Parking bay beyond the stop, and a footpath leaving past the left post.
        float bay = smoothstep(1.6f, 2.2f, y + n) * smoothstep(4.9f, 4.1f, std::abs(x) + 1.6f * n) * smoothstep(8.4f, 5.8f, y + 2 * n);
        float bend = 2.6f + .16f * (.5f - y) * (.5f - y) * .55f;
        float path = smoothstep(.78f, .45f, std::abs(x - bend) * .8f + .6f * n) * smoothstep(.9f, .2f, y) * smoothstep(-9, -6.5f, y);
        return std::max({pad, bay, path});
    }

    void ground() {
        CutoutVolume pad;
        pad.center = {0, .4f, 0};
        pad.half_extents = {2.8f, 1.9f, 1};
        pad.blend_width = 2.4f;
        out.cutouts.push_back(pad);
        level_site(out, 26, B::MossLichen, B::MossLichen, 3);
        auto flat = [](float, float) { return 0.f; };
        earth(figured, {-6.4f, -9}, {7.4f, 10}, .06f, gravel, stone, .012f, phase, [&](float x, float y) { return apron(x, y); },
              [&](float x, float y, float k) {
                  Vec3 q = phase + Vec3{x, y, 0};
                  float mix = fbm(q * 1.8f, 4), scuff = smoothstep(.75f, .2f, std::abs(y - .85f)) * smoothstep(1.7f, .8f, std::abs(x));
                  float ruts = smoothstep(.24f, .05f, std::abs(std::abs(x) - .8f)) * smoothstep(1.75f, 2.2f, y);
                  Vec3 rgb = lerp(Vec3{.082f, .061f, .04f}, {.158f, .141f, .115f}, saturate(k * .75f + .9f * mix)) * (1 + .4f * mix - .15f * scuff - .2f * ruts);
                  return Vec4{rgb, luminance(rgb) * 1.4f};
              }, flat);
        Stones chips(out, seed.child("chips"), 6, stone, gravel, 1, 9, {1, .8f, .62f});
        for (int i = 0; i < 37000; ++i) {
            Rng r(seed.child("chip", i));
            float x = r.range(-4.5f, 4.5f), y = r.range(-3.4f, 7), gate = r.uniform(), u = r.uniform(), tone = r.range(.55f, 1.45f), warm = r.range(-.07f, .1f);
            float k = apron(x, y), tracked = std::max(smoothstep(.6f, .1f, std::abs(y - .85f)) * smoothstep(1.7f, .8f, std::abs(x)), 0.f);
            if (gate > k * (1 - .55f * tracked) || k < .3f) continue;
            chips.put(r, {x, y, .012f}, .006f + .017f * u * u, Vec3{1 + warm, 1, 1 - warm} * tone);
        }
        chips.commit(out);
        Stones big(out, seed.child("boulder"), 4, boulder, rocks, 4, 12, {1, .8f, .66f});
        const std::array<Vec4, 6> lay{Vec4{-2.35f, -.2f, .1f, .34f}, {-2.72f, .22f, .04f, .2f}, {2.02f, -.62f, .07f, .25f}, {-2.2f, 1.45f, .1f, .27f}, {2.15f, 1.5f, .1f, .29f}, {2.5f, 1.3f, .03f, .15f}};
        for (size_t i = 0; i < lay.size(); ++i) {
            Rng r(seed.child("lay", i));
            float tone = r.range(.8f, 1.15f);
            big.put(r, lay[i].xyz(), lay[i].w, Vec3{tone * 1.04f, tone, tone * .93f}, .18f);
        }
        big.commit(out);
        sward(out, seed.child("meadow"), grass, env, {5, 5}, 14, 27, {.05f, .15f}, [&](float x, float y) { return smoothstep(.5f, .08f, apron(x, y)); }, flat);
        std::array<InstanceGroup, 2> bunch;
        for (int i = 0; i < 2; ++i) bunch[i].prototype_index = tuft(out, seed.child("bunch", i), grass, 100, .06f, {.14f, .4f}, .95f, saturate(.2f + .3f * i + .6f * dormancy(env)), .0023f);
        for (int i = 0; i < 1500; ++i) {
            Rng r(seed.child("verge", i));
            float x = r.range(-5, 5.5f), y = r.range(-4.5f, 4), gate = r.uniform(), spin = r.uniform() * kTwoPi, size = r.range(.4f, 1.1f), tone = r.range(.65f, 1.05f);
            float k = apron(x, y), rim = smoothstep(.02f, .2f, k) * smoothstep(.75f, .35f, k), stone_side = 0;
            for (Vec4 b : lay) stone_side = std::max(stone_side, smoothstep(b.w + .2f, b.w, std::hypot(x - b.x, y - b.y)));
            for (float s : {-1.f, 1.f}) stone_side = std::max(stone_side, .7f * smoothstep(.33f, .14f, std::hypot(x - s * px, y)));
            if (gate > std::max({.5f * rim, stone_side, .09f * (1 - k)})) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone, tone * .85f};
            bunch[r.range_int(0, 1)].add(at({x, y, 0}) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), st);
        }
        for (auto& g : bunch)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        frame();
        shingles();
        display();
        sign();
        brochures();
        wheel_stop();
        out.bounds = {{-rx - .04f, -ry - .06f, -.1f}, {rx + .04f, kerb_y + .14f, ridge + .15f}};
        ground();
        figured.name = "Timber, print and gravel";
        hard.name = "Hardware, lettering and glazing";
        out.meshes.push_back(std::move(figured));
        out.meshes.push_back(std::move(hard));
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.06f + .18f * a.drip_factor);
                a.drip_factor *= .4f;
                a.moisture = 0;
            }
        }
        out.estimated_mass_kg = 690;
        auto& h = out.terrain_hint;
        h.preferred_target_z = 1.42f;
        h.preferred_camera_dist = 7;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "trailhead_kiosk_signboard";
    out.category = "structure.recreation";
    out.meshes.reserve(4);
    Kiosk{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("trailhead_kiosk_signboard", "structure.recreation",
                    "Peeled-cedar trailhead kiosk with shake roof, glazed trail map, routed header sign, brochure box and wheel stop",
                    generate_asset)
