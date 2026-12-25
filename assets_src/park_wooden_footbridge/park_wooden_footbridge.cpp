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

// The trail runs along X and the creek along Y. Deck members are framed flat,
// with z = 0 at the walking surface, then bent onto the camber together.
struct Footbridge {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float half = .5f * clampf(params.get_float("length", 9), 6.5f, 14);
    float wide = .5f * clampf(params.get_float("width", 2.2f), 1.4f, 3);
    float camber = clampf(params.get_float("camber", .46f), 0, .8f);
    float landing = .17f, bed = -clampf(params.get_float("creek_depth", .95f), .6f, 1.4f), stage = bed + .035f;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    PartId decking = out.register_part("Cedar deck planks", "bridge.deck");
    PartId stringer = out.register_part("Laminated stringers and needle beams", "bridge.girder");
    PartId railing = out.register_part("Post-and-rail balustrade", "bridge.railing");
    PartId fixing = out.register_part("Bolts and screws", "bridge.hardware");
    PartId abutment = out.register_part("Abutments and wing walls", "bridge.abutment");
    PartId step = out.register_part("Approach stones", "ground.paving");
    PartId trail = out.register_part("Trail surface", "ground.path");
    PartId creek = out.register_part("Creek gravel", "ground.gravel");
    PartId cobble = out.register_part("Creek cobbles", "geology.boulder");
    PartId water = out.register_part("Creek water", "water.stream");
    PartId grass = out.register_part("Meadow and bank sedge", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M cedar = finish(lib, "weathered_cedar", B::WeatheredTimber, {.22f, .16f, .1f}, .42f, .8f, D::LimeMortar, .1f);
    M gravel = finish(lib, "creek_gravel", B::LimeMortar, {.13f, .115f, .092f}, .18f, .84f, D::SoilGravel, .34f, 40);
    M rock = finish(lib, "creek_cobble", B::LimeMortar, {.168f, .156f, .138f}, .22f, .72f, D::LimeMortar, .14f, 60);
    M flag = finish(lib, "riven_flagstone", B::LimeMortar, {.2f, .182f, .153f}, .25f, .85f, D::LimeMortar, .22f, 46);
    M footing = finish(lib, "board_marked_concrete", B::LimeMortar, {.185f, .175f, .15f}, .23f, .88f, D::LimeMortar, .2f, 60);
    M zinc = metal(lib, "dulled_galvanizing", {.2f, .2f, .195f}, .55f, .65f);
    Wood plank{{.25f, .142f, .072f}, {.235f, .206f, .166f}, .5f, .38f, .3f + .55f * wear, cedar};
    Wood peeled{{.3f, .172f, .084f}, {.25f, .212f, .162f}, .52f, .4f, .16f + .52f * wear, cedar};
    Wood glulam{{.24f, .138f, .066f}, {.2f, .168f, .126f}, .48f, .36f, .12f + .4f * wear, cedar};
    Wood crib{{.15f, .1f, .06f}, {.165f, .142f, .11f}, .4f, .3f, .35f + .4f * wear, cedar};
    Mesh flat{}, figured{}, hard{};
    Timber bent{flat}, timber{figured};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    float crown(float x) const { float t = x / half; return landing + camber * (1 - t * t); }
    Vec3 warp(Vec3 p) const {
        float s = -2 * camber * p.x / (half * half), c = 1 / std::sqrt(1 + s * s);
        return {p.x - p.z * s * c, p.y, crown(p.x) + p.z * c};
    }
    float grade(float x, float y) const { return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed); }

    void bolt(Vec3 p, Vec3 n, float r) {
        auto b = Basis::from_normal(n);
        Frame g{hard, fixing, Mat4::from_basis(b.tangent, b.bitangent, b.normal, p)};
        g.lathe({{r * 2, 0}, {r * 2, r * .3f}, {0, r * .3f}}, 14, zinc);
        g.lathe({{r * 1.1f, r * .3f}, {r * 1.1f, r * 1.1f}, {0, r * 1.15f}}, 6, zinc);
    }

    void deck() {
        const float th = .045f, pitch = .149f, lam = .044f;
        int n = int(std::lround(2 * half / pitch));
        InstanceGroup screws;
        Prototype p;
        p.name = "Timber screw";
        Mesh head;
        Frame{head, fixing}.lathe({{.0085f, -.001f}, {.0078f, .0014f}, {.0035f, .0016f}, {.003f, -.0004f}, {0, -.0004f}}, 10, zinc);
        p.meshes.push_back(std::move(head));
        screws.prototype_index = out.add_prototype(std::move(p));
        std::array<float, 3> lines{-wide + .15f, 0, wide - .15f};
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("plank", i));
            float x = (i + .5f) * 2 * half / n - half, slip = r.range(-.012f, .012f), skew = r.range(-.0035f, .0035f), lift = r.range(-.002f, .002f);
            float cup = r.range(-.006f, .006f), len = 2 * wide + r.range(-.015f, .015f);
            Mat4 xf = at({x, slip, lift - th / 2}) * yaw(kHalfPi + skew) * Mat4::rotation_x(cup);
            bent.stock(xf, len, squared(.139f, th, .006f), decking, plank, seed.child("plank", i), .0095f, .003f, [&](Vec3 q, Vec4& c) {
                // Foot traffic burnishes the centre and leaves damp grime at the kerbs.
                float tread = smoothstep(.75f * wide, .1f * wide, std::abs(q.x)), rim = smoothstep(wide - .28f, wide - .05f, std::abs(q.x));
                float rust = 0;
                for (float l : lines) rust = std::max(rust, smoothstep(.05f, 0, std::hypot((q.x - l) * .7f, std::abs(q.y) - .038f)));
                float g = 1 + wear * (.13f * tread - .22f * rim - .3f * rust);
                c = {c.xyz() * g, c.w * g};
            });
            for (float l : lines)
                for (float s : {-1.f, 1.f}) {
                    float jog = r.range(-.006f, .006f);
                    Vec3 a = warp({x + s * .038f, l + jog, lift}), b = warp({x + s * .038f, l + jog, lift + 1});
                    auto f = Basis::from_normal(b - a);
                    screws.add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
                }
        }
        out.instances.push_back(std::move(screws));
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 6; ++j) {
                Rng r(seed.child("lamination", 6 * k + j));
                float proud = r.range(-.0018f, .0018f);
                bent.stock(at({0, lines[k] + proud, -th - (j + .5f) * lam}), 2 * half - .06f, squared(.13f, lam - .0008f, .003f), stringer, glulam, seed.child("lamination", 6 * k + j), .015f, 0);
            }
        for (float s : {-1.f, 1.f}) {
            bent.stock(at({0, s * (wide - .075f), .085f}), 2 * half - .1f, squared(.085f, .085f, .007f), railing, plank, seed.child("kerb", s > 0), .011f, .002f);
            for (int i = 0; i < 12; ++i) bent.stock(at({lerpf(-half + .25f, half - .25f, i / 11.f), s * (wide - .075f), .021f}), .2f, squared(.08f, .042f, .003f), railing, plank, seed.child("scupper", 2 * i + (s > 0)));
        }
    }

    void balustrade() {
        int bays = std::max(4, int(std::lround(2 * (half - .28f) / 1.42f)));
        float y0 = wide + .062f;
        auto pos = [&](int i) { return lerpf(-half + .28f, half - .28f, float(i) / bays); };
        for (int i = 0; i <= bays; ++i) {
            float x = pos(i), z = crown(x);
            // Needle beams cantilever past the stringers to carry the outriggers.
            timber.beam({x, -wide - .48f, z - .395f}, {x, wide + .48f, z - .395f}, .115f, .135f, stringer, glulam, seed.child("needle", i));
            for (float s : {-1.f, 1.f}) {
                Seed key = seed.child("post", 2 * i + (s > 0));
                Rng r(key);
                float lean = r.range(-.009f, .009f), top = z + 1.09f + r.range(-.006f, .006f);
                timber.beam({x, s * y0, z - .46f}, {x + lean, s * (y0 + .008f), top}, .115f, .115f, railing, peeled, key, X, .012f);
                // Weathered cap with a chamfered crown.
                Vec3 c{x + lean, s * (y0 + .008f), top};
                timber.beam(c - Z * .001f, c + Z * .026f, .098f, .098f, railing, peeled, key.child("crown"), X, .02f);
                timber.beam({x + .088f, s * (wide + .43f), z - .36f}, {x + .088f, s * (y0 + .02f), z + .52f}, .062f, .085f, railing, peeled, key.child("outrigger"), X);
                bolt({x + .121f, s * (y0 + .035f), z + .46f}, X, .008f);
                bolt({x + .121f, s * (wide + .4f), z - .31f}, X, .008f);
                for (float h : {-.13f, -.25f}) bolt({x, s * (y0 + .06f), z + h}, Y * s, .009f);
            }
        }
        for (float s : {-1.f, 1.f}) {
            float inner = s * (y0 - .068f);
            int id = s > 0;
            // Top rail is flattened where hands rest, lower rails are peeled poles.
            bent.stock(at({0, s * (y0 - .012f), 1.135f}), 2 * half - .12f, squared(.165f, .046f, .012f), railing, peeled, seed.child("handrail", id), .0095f, .004f);
            round_log(flat, at({0, inner, .93f}), 2 * half - .22f, .044f, .038f, railing, peeled, seed.child("upper", id), 22);
            round_log(flat, at({0, inner, .3f}), 2 * half - .22f, .038f, .045f, railing, peeled, seed.child("lower", id), 22);
            for (int i = 0; i < bays; ++i) {
                float a = pos(i) + .06f, b = pos(i + 1) - .06f;
                Seed key = seed.child("brace", 2 * i + id);
                float za = crown(a), zb = crown(b), y = s * (y0 - .008f);
                round_log(figured, along({a, y - s * .016f, za + .34f}, {b, y - s * .016f, zb + .9f}), std::hypot(b - a, .56f + zb - za), .031f, .026f, railing, peeled, key, 16);
                round_log(figured, along({a, y + s * .032f, za + .9f}, {b, y + s * .032f, zb + .34f}), std::hypot(b - a, .56f + za - zb), .027f, .031f, railing, peeled, key.child("cross"), 16);
                bolt({(a + b) / 2, y + s * .058f, (za + zb) / 2 + .62f}, Y * s, .0065f);
            }
        }
    }

    void abutments() {
        for (float s : {-1.f, 1.f}) {
            Frame f{hard, abutment};
            float seat = landing - .045f - 6 * .044f;
            int id = s > 0;
            timber.beam({s * (half - .2f), -wide - .22f, seat - .075f}, {s * (half - .2f), wide + .22f, seat - .075f}, .24f, .15f, abutment, crib, seed.child("sill", id));
            f.box({s * (half - .1f), 0, (seat - .15f + bed - .5f) / 2}, {.46f, 2 * wide + .66f, seat - .15f - bed + .5f}, footing, .018f);
            f.box({s * (half + .075f), 0, .5f * (landing - .035f) - .32f}, {.13f, 2 * wide + .5f, landing + .6f}, footing, .012f);
            // Log-crib wings turn back into the bank and retain the approach.
            for (float t : {-1.f, 1.f})
                for (int j = 0; j < 4; ++j) {
                    float z = .02f - .155f * j, reach = 1.05f - .1f * j;
                    Vec3 a{s * (half - .06f), t * (wide + .24f), z}, b{s * (half - .06f + .62f * reach), t * (wide + .24f + .78f * reach), z};
                    timber.beam(a, b, .15f, .15f, abutment, crib, seed.child("wing", 16 * id + 4 * (t > 0) + j), Z, .01f);
                    if (j == 0) for (float q : {.12f, .5f, .88f}) bolt(lerp(a, b, q) + Z * .075f, Z, .009f);
                }
        }
        // Split flagstones step down from the end plank to the trail.
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < 6; ++i) {
                Rng r(seed.child("flag", 6 * (s > 0) + i));
                int row = i / 2;
                float lx = r.range(.33f, .37f), ly = r.range(.46f, .54f), turn = r.range(-.1f, .1f), side = i % 2 ? 1.f : -1.f, drift = r.range(-.05f, .05f);
                RockOptions o;
                o.subdivisions = 4;
                o.fracture_planes = 15;
                o.fracture_strength = .34f;
                o.ridge_strength = .07f;
                o.micro_roughness = .02f;
                o.flatten_bottom = 0;
                o.material = flag;
                o.part = step;
                auto m = geom_ops::make_displaced_rock(seed.child("flag", 6 * (s > 0) + i), {1, 1, 1}, o);
                // A bedding plane truncates each block, leaving a gently riven tread.
                float top = landing - .055f - .052f * row;
                for (Vec3& p : m.positions) {
                    Vec2 d{p.x, p.y};
                    float square = std::max(std::abs(d.x), std::abs(d.y)) / std::max(.001f, length(d));
                    d *= lerpf(1, 1 / std::max(.72f, square), .75f) * std::min(1.f, 1.5f * std::sqrt(std::max(0.f, 1.06f - p.z * p.z)));
                    p = {d.x * lx * 1.06f, d.y * ly * 1.06f, std::min(p.z * .22f, .1f + .006f * gradient_noise(p * 3 + phase)) - .1f};
                }
                geom_ops::compute_normals(m);
                m.tangents.clear();
                Frame{hard, step, at({s * (half + .5f + .73f * row), side * (ly + .015f) + drift, top}) * yaw(turn)}.add(m, r.range(-.5f, .5f));
            }
    }

    void channel() {
        level_site(out, 30, B::MossLichen, B::MossLichen, 3);
        const std::array<Vec2, 10> course{Vec2{4.5f, -62}, {2.6f, -24}, {-1.3f, -14}, {-1.1f, -8.5f}, {.05f, -3.4f}, {-.05f, 3.2f}, {1.2f, 7.4f}, {.7f, 13}, {-2.8f, 22}, {-5, 62}};
        for (size_t i = 0; i + 1 < course.size(); ++i) {
            Vec2 a = course[i], b = course[i + 1], d = (b - a) / length(b - a);
            CutoutVolume c;
            c.kind = CutoutVolume::Kind::ChannelTrough;
            c.center = {(a.x + b.x) / 2, (a.y + b.y) / 2, 0};
            c.axis_x = {d.y, -d.x, 0};
            c.axis_y = {d.x, d.y, 0};
            c.half_extents = {i % 2 ? .5f : .66f, length(b - a) / 2, 1.5f};
            c.target_z = bed;
            c.blend_width = 2.55f;
            c.surface_material = mat_id(B::DampSoil);
            out.cutouts.push_back(c);
        }
    }

    float path(float x, float y) const {
        float off = std::abs(x) - half, bend = .5f * std::sin(.4f * off) * smoothstep(1.5f, 4, off) * (x > 0 ? 1.f : -.8f);
        return smoothstep(1.05f, .72f, std::abs(y - bend) + .2f * fbm(phase + Vec3{x, y, 0} * 1.2f, 3)) * smoothstep(-.2f, .3f, off) *
               smoothstep(14.5f, 9, off + 3 * gradient_noise(phase + Vec3{x, y, 0} * .8f));
    }

    void ground() {
        auto level = [&](float x, float y) { return grade(x, y); };
        // The gravel sheet must clear the coarser terrain beneath its relief.
        auto sheet = [&](float x, float y) { return grade(x, y) + .024f; };
        auto wash = [&](float x, float y) {
            float z = grade(x, y) + .1f * fbm(phase + Vec3{x, y, 0} * 1.3f, 3);
            return smoothstep(-.015f, -.13f, z);
        };
        earth(figured, {-5.5f, -17}, {5.5f, 17}, .075f, creek, gravel, .022f, phase, wash, [&](float x, float y, float) {
            float z = grade(x, y), mix = fbm(phase + Vec3{x, y, 0} * 1.7f, 4), low = smoothstep(bed + .55f, bed + .12f, z + .2f * mix);
            float damp = smoothstep(stage + .16f, stage, z + .06f * mix);
            Vec3 rgb = lerp(Vec3{.07f, .049f, .03f}, {.125f, .11f, .088f}, low) * (1 + .5f * mix) * (1 - .52f * damp);
            return Vec4{rgb, luminance(rgb) * lerpf(1.6f, 1.1f, damp)};
        }, sheet);
        for (float s : {-1.f, 1.f}) {
            float a = s * (half + .15f), b = s * (half + 14);
            earth(figured, {std::min(a, b), -2.2f}, {std::max(a, b), 2.2f}, .06f, trail, gravel, .01f, phase, [&](float x, float y) { return path(x, y); },
                  [&](float x, float y, float k) {
                      float mix = fbm(phase + Vec3{x, y, 0} * 2.1f, 4);
                      Vec3 rgb = lerp(Vec3{.1f, .072f, .046f}, {.165f, .137f, .102f}, saturate(k * .8f + mix)) * (1 + .4f * mix);
                      return Vec4{rgb, luminance(rgb) * 1.5f};
                  }, level);
        }
        Mesh pool;
        pool.default_material = mat_id(B::ShallowWater);
        pool.default_part = water;
        patch(pool, 24, 80, [&](float u, float v) { return Vec3{lerpf(-4.6f, 4.6f, u), lerpf(-17, 17, v), stage}; });
        // Keep only the sheet lying inside the channel.
        std::vector<uint32_t> kept;
        for (size_t t = 0; t < pool.indices.size(); t += 3) {
            Vec3 c = (pool.positions[pool.indices[t]] + pool.positions[pool.indices[t + 1]] + pool.positions[pool.indices[t + 2]]) / 3;
            if (grade(c.x, c.y) < stage + .3f) kept.insert(kept.end(), pool.indices.begin() + t, pool.indices.begin() + t + 3);
        }
        pool.indices = std::move(kept);
        geom_ops::compute_normals(pool);
        geom_ops::append_mesh(hard, pool);

        Stones boulders(out, seed.child("boulders"), 6, rock, cobble, 3, 9, {1, .78f, .58f});
        Stones pebbles(out, seed.child("pebbles"), 5, rock, creek, 1, 5, {1, .8f, .55f});
        auto hue = [](Rng& r) {
            float tone = r.range(.45f, 1.3f), kind = r.uniform(), warm = r.range(-.05f, .12f);
            return kind < .12f ? Vec3{1.35f, 1, .74f} * tone : kind < .3f ? Vec3{.72f, .76f, .8f} * tone : Vec3{1 + warm, 1, 1 - warm} * tone;
        };
        for (int i = 0; i < 70000; ++i) {
            Rng r(seed.child("stone", i));
            bool big = i < 6200;
            float x = r.range(-4.4f, 4.4f), y = r.range(-16.5f, 16.5f), gate = r.uniform(), u = r.uniform();
            float z = grade(x, y);
            if (z > -.16f || gate > smoothstep(-.3f, bed + .15f, z)) continue;
            float size = big ? .026f + .15f * std::pow(u, 4.2f) : .009f + .032f * u * u * u;
            Vec3 tint = hue(r);
            float wet = smoothstep(stage + .1f, stage, z) * .8f;
            (big ? boulders : pebbles).put(r, {x, y, z + (big ? .2f * size + .03f : .04f)}, size, tint * (1 - .3f * wet), big ? .5f : 3, wet);
        }
        // Riprap collars the abutment toes.
        for (int i = 0; i < 260; ++i) {
            Rng r(seed.child("riprap", i));
            float s = r.chance(.5f) ? 1.f : -1.f, x = s * r.range(half - 1.35f, half - .36f), y = r.range(-wide - .7f, wide + .7f), size = r.range(.08f, .21f);
            Vec3 tint = hue(r) * .92f;
            if (grade(x, y) > -.09f) continue;
            boulders.put(r, {x, y, grade(x, y) + .25f * size}, size, tint, .9f);
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("trail stone", i));
            float s = r.chance(.5f) ? 1.f : -1.f, x = s * (half + r.range(.2f, 12)), y = r.range(-1.3f, 1.3f), u = r.uniform();
            Vec3 tint = hue(r);
            if (path(x, y) < .4f) continue;
            pebbles.put(r, {x, y, .012f}, .006f + .016f * u * u * u, tint);
        }
        boulders.commit(out);
        pebbles.commit(out);
        auto keep = [&](float x, float y) {
            if (std::abs(x) > half - .35f && std::abs(x) < half + 2.1f && std::abs(y) < wide + .1f) return 0.f;
            float noise = .12f * gradient_noise(phase + Vec3{x, y, 0} * 1.6f);
            return smoothstep(-.52f, -.24f, grade(x, y) + noise) * (1 - smoothstep(.15f, .6f, path(x, y)));
        };
        sward(out, seed.child("meadow"), grass, env, {6.5f, 6}, 14, 25, {.05f, .16f}, keep, level);
        // Taller sedges root along the moist shoulder of each bank.
        std::array<InstanceGroup, 3> sedge;
        for (int i = 0; i < 3; ++i)
            sedge[i].prototype_index = tuft(out, seed.child("sedge", i), grass, 120, .07f, {.22f, .52f}, 1.05f, saturate(.12f + .1f * i + .6f * dormancy(env)), .0025f);
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("clump", i));
            float x = r.range(-6, 6), y = r.range(-16, 16), gate = r.uniform(), spin = r.uniform() * kTwoPi, size = r.range(.45f, 1.15f), tone = r.range(.65f, 1.1f);
            int kind = r.range_int(0, 2);
            float z = grade(x, y), clump = gradient_noise(phase + Vec3{x, y, 3} * 1.1f);
            float shelf = smoothstep(-.62f, -.38f, z) * smoothstep(.0f, -.12f, z);
            if (gate > .5f * shelf * smoothstep(-.12f, .3f, clump) || (std::abs(x) > half - .8f && std::abs(y) < wide + .3f) || std::abs(y) < wide - .2f) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone * .95f, tone, tone * .82f};
            sedge[kind].add(at({x, y, z - .01f}) * yaw(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}), st);
        }
        for (auto& g : sedge)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        channel();
        deck();
        balustrade();
        abutments();
        for (size_t i = 0; i < flat.positions.size(); ++i) {
            Vec3 p = flat.positions[i], n = flat.normals[i];
            float s = -2 * camber * p.x / (half * half), c = 1 / std::sqrt(1 + s * s);
            flat.positions[i] = warp(p);
            flat.normals[i] = {(n.x - n.z * s) * c, n.y, (n.x * s + n.z) * c};
        }
        geom_ops::append_mesh(figured, flat);
        flat = {};
        out.bounds = {{-half - 1.3f, -wide - 1.35f, bed - .1f}, {half + 1.3f, wide + 1.35f, landing + camber + 1.17f}};
        ground();
        figured.name = "Timber and ground";
        hard.name = "Masonry, hardware and water";
        out.meshes.push_back(std::move(figured));
        out.meshes.push_back(std::move(hard));
        for (auto& m : out.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.06f + .18f * a.drip_factor);
                a.drip_factor *= .45f;
                a.moisture = 0;
            }
        }
        double deck_volume = 4 * half * wide * .045, beams = 3 * 2 * half * .13 * .264, rails = 2 * 2 * half * .016 + 14 * .021 + 1.1;
        double concrete = 2 * .46 * (2 * wide + .66) * (.7 - bed);
        out.estimated_mass_kg = (deck_volume + beams + rails) * 430 + concrete * 2350 + 1400;
        auto& h = out.terrain_hint;
        h.preferred_target_z = .55f;
        h.preferred_camera_dist = 12;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "park_wooden_footbridge";
    out.category = "structure.recreation";
    out.meshes.reserve(4);
    Footbridge{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("park_wooden_footbridge", "structure.recreation",
                    "Cambered cedar trail footbridge on laminated stringers with peeled-pole railings over a shallow gravel creek",
                    generate_asset)
