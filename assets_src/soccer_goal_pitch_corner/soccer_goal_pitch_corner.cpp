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
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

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

// Training pitch end. The goal line runs along X, play is toward +Y, and the
// small-sided goal area is marked close to the posts so it fits the plot.
struct Goal {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float mouth = .5f * clampf(params.get_float("goal_width", 7.32f), 3.6f, 7.32f); // between posts
    float tall = clampf(params.get_float("goal_height", 2.44f), 1.8f, 2.44f);       // under the crossbar
    float depth = clampf(params.get_float("goal_depth", 2.f), 1.2f, 2.6f), shelf = .45f * depth;
    float line = -1.35f, front = 3.25f, box = mouth + .92f; // field marking positions
    float flag_x = mouth + 2.f, stripe = 1.5f;
    float wear = saturate(.45f * env.age + .55f * env.weathering);
    static constexpr float tube = .06f, back = .0255f, paint = .06f;
    PartId frame = out.register_part("Goal posts and crossbar", "sport.goal_frame");
    PartId stay = out.register_part("Net supports and ground frame", "sport.goal_support");
    PartId mesh = out.register_part("Goal net", "sport.net");
    PartId anchor = out.register_part("Anchors and net clips", "sport.hardware");
    PartId corner = out.register_part("Corner flag", "sport.flag");
    PartId ball = out.register_part("Match ball", "sport.ball");
    PartId marking = out.register_part("Line marking", "ground.marking");
    PartId pitch = out.register_part("Mown pitch", "ground.turf");
    PartId dirt = out.register_part("Worn goalmouth", "ground.soil");
    MaterialLibrary& lib = out.custom_materials;
    M white = metal(lib, "white_powder_coat", {.62f, .62f, .6f}, .34f, 0, .18f);
    M weld = metal(lib, "coated_weld", {.55f, .55f, .53f}, .5f, 0, .05f);
    M zinc = metal(lib, "galvanized_anchor", {.3f, .305f, .305f}, .5f, .8f);
    M cord = finish(lib, "braided_polyethylene", B::LimeMortar, {.6f, .6f, .58f}, .6f, .6f, D::None);
    M clip = finish(lib, "nylon_clip", B::LimeMortar, {.5f, .5f, .48f}, .5f, .5f, D::None);
    M rubber = finish(lib, "moulded_rubber", B::LimeMortar, {.024f, .023f, .022f}, .035f, .85f, D::None);
    M pole = finish(lib, "yellow_flexible_pole", B::LimeMortar, {.62f, .42f, .03f}, .62f, .42f, D::None);
    M turf = finish(lib, "turf_thatch", B::MossLichen, {.05f, .075f, .024f}, .4f, .95f, D::SoilGravel, .3f, 60);
    M leather = finish(lib, "ball_casing", B::LimeMortar, {.6f, .6f, .59f}, .6f, .4f, D::None);
    M cloth = fabric();
    M chalk = blade_paint();
    Mesh hard{}, figured{}, sheet{};
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 21;

    M fabric() {
        auto m = lib.get(mat_id(B::LiveGrass));
        m.name = "flag_polyester";
        m.micro_detail = D::None;
        m.reflectance = Spectrum12::from_rgb_and_nir({.5f, .06f, .03f}, .55f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.17f, .05f, .012f}, .3f);
        m.roughness = .6f;
        m.coat_weight = .05f;
        return lib.register_material(m);
    }
    M blade_paint() {
        auto m = lib.get(mat_id(B::LiveGrass));
        m.name = "line_marking_paint";
        m.reflectance = Spectrum12::from_rgb_and_nir({.66f, .67f, .63f}, .62f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.05f, .06f, .04f}, .16f);
        m.roughness = .8f;
        m.coat_weight = 0;
        return lib.register_material(m);
    }

    // Signed coverage of the painted lines, in metres from the nearest stroke centre.
    float stroke(float x, float y) const {
        auto seg = [](float x, float y, Vec2 a, Vec2 b) {
            Vec2 d = b - a, p{x - a.x, y - a.y};
            float t = saturate(dot(p, d) / dot(d, d));
            return length(p - d * t);
        };
        float d = seg(x, y, {-13, line}, {flag_x, line});
        d = std::min(d, seg(x, y, {flag_x, line}, {flag_x, 15}));
        d = std::min(d, seg(x, y, {-box, line}, {-box, front}));
        d = std::min(d, seg(x, y, {box, line}, {box, front}));
        d = std::min(d, seg(x, y, {-box, front}, {box, front}));
        if (x < flag_x + .06f && y > line - .06f) d = std::min(d, std::abs(std::hypot(x - flag_x, y - line) - 1));
        return d;
    }
    float bare(float x, float y) const {
        float n = fbm(phase + Vec3{x, y, 0} * 1.3f, 4);
        float keeper = std::exp(-(x * x / 3.1f + (y - line - .45f) * (y - line - .45f) / .5f));
        float spot = std::exp(-((x + .2f) * (x + .2f) / .9f + (y - 2.6f) * (y - 2.6f) / .5f)) * .55f;
        float feet = .5f * std::exp(-((std::abs(x) - mouth) * (std::abs(x) - mouth) + (y - line) * (y - line)) * 7);
        return smoothstep(.34f, .86f, std::max({keeper, spot, feet}) * (.7f + .6f * wear) + .75f * n);
    }

    // Lay and nap reverse between passes of the mower.
    float pass(float x) const { return std::tanh(9 * std::sin(kPi * (x + .75f) / stripe)); }

    void posts() {
        Frame f{hard, frame};
        float r = tube, top = tall + r, x0 = mouth + r;
        // One mitred section: the crossbar and uprights share the corner plane.
        auto run = [&](Vec3 a, Vec3 b, Vec3 cut_a, Vec3 cut_b) {
            Mesh m;
            m.default_material = white;
            m.default_part = frame;
            Vec3 d = normalize(b - a), u = std::abs(d.z) > .5f ? X : Z, v = cross(d, u);
            patch(m, 40, 24, [&](float s, float t) {
                Vec3 o = (u * std::cos(kTwoPi * s) + v * std::sin(kTwoPi * s)) * r, p = lerp(a, b, t) + o;
                // Slide the end rings along the axis until they meet the mitre.
                float ka = -dot(o, cut_a) / dot(d, cut_a), kb = -dot(o, cut_b) / dot(d, cut_b);
                return p + d * lerpf(ka, kb, t);
            });
            geom_ops::compute_normals(m);
            f.add(m);
        };
        Vec3 left = normalize(Vec3{1, 0, 1}), right = normalize(Vec3{1, 0, -1});
        run({-x0, line, -.03f}, {-x0, line, top}, Z, left);
        run({x0, line, -.03f}, {x0, line, top}, Z, right);
        run({-x0, line, top}, {x0, line, top}, left, right);
        for (float s : {-1.f, 1.f}) {
            // Weld bead around the elliptical mitre joint.
            std::vector<Vec3> bead;
            for (int i = 0; i <= 28; ++i) {
                float a = kTwoPi * i / 28;
                bead.push_back({s * x0 + s * r * std::cos(a), line + r * std::sin(a), top + r * std::cos(a)});
            }
            f.tube(bead, .0035f, weld, 6, 1);
        }
    }

    float side(float s) const { return s * (mouth + tube); }
    // Net profile from the crossbar, over the shelf stay, and down to the ground bar.
    Vec2 rear(float t) const {
        Vec2 a{line - .05f, tall + .035f}, b{line - shelf, tall + .02f}, c{line - depth, .05f};
        float l0 = length(b - a), l1 = length(c - b), s = t * (l0 + l1);
        if (s < l0) return a + (b - a) * (s / l0);
        return b + (c - b) * ((s - l0) / l1);
    }

    void supports() {
        Frame f{hard, stay};
        float top = tall + tube;
        for (float s : {-1.f, 1.f}) {
            float x = side(s);
            f.tube({{x, line - .03f, top - .03f}, {x, line - shelf * .55f, top - .025f}, {x, line - shelf * .92f, top - .04f}, {x, line - shelf - .07f, top - .15f},
                    {x, line - lerpf(shelf, depth, .5f), tall * .5f}, {x, line - depth + .05f, .17f}, {x, line - depth, .055f}}, back, white, 18, 6);
            f.tube({{x, line, .032f}, {x, line - depth * .5f, .03f}, {x, line - depth, .03f}}, .03f, white, 18, 3);
            for (float y : {line - .02f, line - depth}) f.rod({x - .036f, y, .031f}, {x + .036f, y, .031f}, .0355f, weld, 22);
            // Diagonal stiffener welded into the foot of the upright.
            f.rod({x, line - .02f, .36f}, {x, line - .36f, .04f}, .0155f, white, 14);
        }
        f.rod({side(-1), line - depth, .03f}, {side(1), line - depth, .03f}, .03f, white, 20);
        for (float x : {-mouth * .34f, mouth * .34f}) {
            f.tube({{x, line - .03f, top - .03f}, {x, line - shelf * .55f, top - .025f}, {x, line - shelf * .92f, top - .04f}, {x, line - shelf - .07f, top - .15f},
                    {x, line - lerpf(shelf, depth, .5f), tall * .5f}, {x, line - depth + .05f, .17f}, {x, line - depth, .055f}}, .0155f, white, 14, 5);
        }
        // Screw-in ground anchors hook over the rear bar.
        auto g = f.as(anchor);
        for (float x : {-mouth * .72f, 0.f, mouth * .72f}) {
            float y = line - depth;
            g.tube({{x, y - .055f, -.12f}, {x, y - .055f, .035f}, {x, y - .03f, .073f}, {x, y + .02f, .073f}, {x, y + .045f, .035f}, {x, y + .045f, -.12f}}, .0065f, zinc, 10, 4);
        }
        // Sandbags hold the side bars where no anchor fits.
        for (float s : {-1.f, 1.f}) {
            Rng r(seed.child("bag", s > 0));
            auto b = g.local(at({side(s) + s * .02f, line - depth * .72f, .075f}) * yaw(r.range(-.2f, .2f)));
            std::array<Vec3, 8> v;
            std::array<geom_ops::Quad, 6> q{{{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}}};
            for (int i = 0; i < 8; ++i) v[i] = {(i & 1 ? .24f : -.24f), (i & 2 ? .17f : -.17f), (i & 4 ? .075f : -.1f)};
            auto m = geom_ops::catmull_clark(v, q, 4, rubber, anchor);
            for (Vec3& p : m.positions) p.z += .013f * gradient_noise(p * 13 + phase) - .03f * std::exp(-p.x * p.x * 160) * (p.z > 0);
            geom_ops::compute_normals(m);
            m.tangents.clear();
            b.add(m);
            b.box({0, 0, .03f}, {.05f, .36f, .008f}, clip, .003f);
        }
    }

    // Diamond netting over a developable panel. Strands cross at knots, so both
    // families are sampled from the same sagging surface.
    template <class Surface, class Inside>
    void netting(CurveSet& net, float w, float h, Surface surface, Inside inside) {
        const float cell = .17f; // diagonal of a 120 mm square mesh
        for (float dir : {-1.f, 1.f})
            for (int k = -int(h / cell) - 1; k <= int((w + h) / cell) + 1; ++k) {
                std::vector<Vec3> pts;
                auto flush = [&] {
                    if (pts.size() > 2) net.add_strand(pts, std::vector<float>(pts.size(), .0023f), hash_float(k * 31 + int(net.vertices.size())) * .5f - .25f);
                    pts.clear();
                };
                float u0 = k * cell;
                for (float v = 0; v <= h + 1e-4f; v += cell * .5f) {
                    float u = dir > 0 ? u0 - v : u0 - h + v;
                    // Knots pull each strand into a shallow zigzag.
                    if (u < -.001f || u > w + .001f || !inside(u, v)) {
                        flush();
                        continue;
                    }
                    pts.push_back(surface(clampf(u, 0, w), std::min(v, h)));
                }
                flush();
            }
    }

    void net() {
        CurveSet s;
        s.name = "Diamond netting";
        s.type = CurveSet::CurveType::RoundBSpline;
        s.material = cord;
        s.part = mesh;
        float w = 2 * (mouth + tube), len = shelf + std::hypot(depth - shelf, tall);
        netting(s, w, len, [&](float u, float v) {
            Vec2 p = rear(v / len);
            float x = u - w / 2, t = v / len, bay = mouth * .34f;
            float slack = std::min({std::abs(x - bay), std::abs(x + bay), mouth + tube - std::abs(x)});
            float sag = smoothstep(0, .9f, slack) * std::sin(kPi * saturate(t));
            float ripple = .035f * gradient_noise(Vec3{x * 1.4f, v * 1.8f, 0} + phase);
            return Vec3{x, p.x + (.1f * sag + ripple * sag) * smoothstep(.22f, .45f, t), p.y - .09f * sag * smoothstep(.5f, .1f, t) - .01f};
        }, [](float, float) { return true; });
        for (float d : {-1.f, 1.f})
            netting(s, depth, tall, [&](float u, float v) {
                float bulge = std::sin(kPi * u / depth) * std::sin(kPi * v / tall);
                return Vec3{side(d) - d * .03f * bulge * (1 + gradient_noise(Vec3{u * 2, v * 2, d} + phase)), line - u, v + .045f};
            }, [&](float u, float v) {
                float edge = v > tall - .02f ? shelf : lerpf(depth, shelf, v / tall);
                return u <= edge;
            });
        // Border ropes along the frame.
        auto rope = [&](std::vector<Vec3> p) { s.add_strand(p, std::vector<float>(p.size(), .0042f), 0); };
        for (float d : {-1.f, 1.f}) rope({{side(d), line - .06f, .05f}, {side(d), line - .064f, tall * .5f}, {side(d), line - .06f, tall}});
        rope({{side(-1), line - depth, .062f}, {-mouth * .3f, line - depth + .01f, .062f}, {mouth * .3f, line - depth + .01f, .062f}, {side(1), line - depth, .062f}});
        rope({{side(-1), line - .064f, tall + .03f}, {0, line - .066f, tall + .022f}, {side(1), line - .064f, tall + .03f}});
        out.curves.push_back(std::move(s));
        Prototype p;
        p.name = "Net clip";
        Mesh m;
        Frame{m, anchor}.box({0, -.011f, 0}, {.014f, .022f, .01f}, clip, .003f);
        p.meshes.push_back(std::move(m));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        for (int i = 0; i < 30; ++i) g.add(at({lerpf(side(-1) + .1f, side(1) - .1f, i / 29.f), line - tube + .003f, tall + tube - .01f}));
        for (float d : {-1.f, 1.f})
            for (int i = 0; i < 10; ++i) g.add(at({side(d), line - tube + .003f, .15f + i * (tall - .25f) / 9}));
        out.instances.push_back(std::move(g));
    }

    void flag() {
        Frame f{hard, corner, at({flag_x, line, 0})};
        // Sprung base, flexible pole bowing slightly downwind, and a cap.
        f.lathe({{.052f, -.02f}, {.05f, .012f}, {.03f, .02f}, {.024f, .05f}, {.0235f, .13f}, {.015f, .14f}}, 28, rubber);
        std::vector<Vec3> p;
        float bow = .05f + .1f * env.wind_damage;
        for (int i = 0; i <= 8; ++i) {
            float t = i / 8.f;
            p.push_back({bow * t * t, -.3f * bow * t * t, .1f + 1.44f * t});
        }
        f.tube(p, .0128f, pole, 18, 3);
        f.local(at(p.back())).lathe({{.0155f, -.012f}, {.0155f, .006f}, {.009f, .016f}, {0, .019f}}, 18, rubber);
        // Quartered pennant, sampled finely so the diagonal seam stays crisp.
        Mesh m;
        m.default_material = cloth;
        m.default_part = corner;
        m.double_sided = true;
        std::vector<Vec4> dye;
        patch(m, 64, 48, [&](float u, float v) {
            float x = u * .46f, z = (v - 1) * .36f, wave = u * (.055f * std::sin(9 * u + 2.2f * v) + .022f * std::sin(19 * u - 5 * v));
            bool red = (u < .5f) == (v < .5f);
            float hem = std::min({u, 1 - u, v, 1 - v}) < .022f ? .8f : 1;
            Vec3 rgb = (red ? Vec3{.52f, .032f, .026f} : Vec3{.72f, .47f, .022f}) * hem;
            dye.push_back({rgb, .56f});
            Vec3 q{.012f + x * .95f, wave, z - .19f * u * u + .05f * u * std::sin(5 * u)};
            return q + p.back() + Vec3{-.004f, 0, -.02f};
        });
        geom_ops::compute_normals(m);
        m.vertex_albedo = std::move(dye);
        geom_ops::append_mesh(sheet, m, f.xf * at({0, 0, 0}));
    }

    void football(Vec3 c, float spin) {
        // 32-panel casing: pentagons sit on the icosahedron's twelve vertices.
        std::vector<Vec3> penta, hexa;
        const float g = 1.618034f;
        for (float a : {-1.f, 1.f})
            for (float b : {-g, g}) {
                penta.push_back(normalize(Vec3{0, a, b}));
                penta.push_back(normalize(Vec3{a, b, 0}));
                penta.push_back(normalize(Vec3{b, 0, a}));
            }
        for (size_t i = 0; i < 12; ++i)
            for (size_t j = i + 1; j < 12; ++j)
                for (size_t k = j + 1; k < 12; ++k)
                    if (dot(penta[i], penta[j]) > .4f && dot(penta[j], penta[k]) > .4f && dot(penta[i], penta[k]) > .4f) hexa.push_back(normalize(penta[i] + penta[j] + penta[k]));
        Mesh m;
        m.default_material = leather;
        m.default_part = ball;
        patch(m, 120, 64, [&](float u, float v) {
            float a = u == 1 ? 0 : u * kTwoPi, e = (v - .5f) * kPi;
            Vec3 d{std::cos(a) * std::cos(e), std::sin(a) * std::cos(e), std::sin(e)};
            float five = -1, six = -1, next = -1;
            for (Vec3 q : penta) five = std::max(five, dot(d, q));
            for (Vec3 q : hexa) {
                float k = dot(d, q);
                if (k > six) std::swap(k, six);
                next = std::max(next, k);
            }
            float ap = std::acos(std::min(1.f, five)) - .349f, ah = (std::acos(std::min(1.f, next)) - std::acos(std::min(1.f, six))) * .5f;
            float seam = std::min(std::abs(ap), ap > 0 ? ah : 1.f), groove = smoothstep(.028f, .004f, seam);
            float mud = saturate(.8f * fbm(d * 2.4f + phase, 3) + .15f) * wear;
            Vec3 rgb = lerp(ap < 0 ? Vec3{.022f, .022f, .024f} : Vec3{.6f, .6f, .58f}, {.11f, .085f, .05f}, mud) * (1 - .6f * groove);
            m.vertex_albedo.push_back({rgb, luminance(rgb) * 1.05f});
            return d * (.11f - .0018f * groove);
        });
        geom_ops::compute_normals(m);
        geom_ops::append_mesh(figured, m, at(c) * yaw(spin) * Mat4::rotation_x(.7f));
    }

    void ground() {
        CutoutVolume pad;
        pad.center = {0, .8f, 0};
        pad.half_extents = {7.5f, 6, 1};
        pad.blend_width = 5;
        out.cutouts.push_back(pad);
        level_site(out, 32, B::MossLichen, B::MossLichen, 3);
        const float x0 = -10.5f, x1 = 10.5f, y0 = -8, y1 = 11;
        // Thatch and soil seen between the blades, with paint soaked into it.
        Mesh base;
        base.default_material = turf;
        base.default_part = pitch;
        int nx = 262, ny = 236;
        patch(base, nx, ny, [&](float u, float v) {
            float x = lerpf(x0, x1, u), y = lerpf(y0, y1, v), rim = std::min({x - x0, x1 - x, y - y0, y1 - y});
            float n = fbm(phase + Vec3{x, y, 0} * 1.7f, 4), worn = bare(x, y);
            Vec3 green = Vec3{.046f, .07f, .021f} * (1 + .3f * pass(x) + .4f * n), soil = Vec3{.128f, .091f, .056f} * (1 + .5f * n);
            float coat = smoothstep(paint + .035f, paint - .02f, stroke(x, y)) * (1 - .72f * worn) * saturate(.95f + 1.1f * n * wear);
            Vec3 rgb = lerp(lerp(green, soil, worn), {.56f, .565f, .53f}, coat);
            float nir = lerpf(lerpf(.4f, .17f, worn), .55f, coat);
            base.vertex_albedo.push_back({rgb, nir});
            float z = .012f - .022f * worn * (.6f + n) + .007f * gradient_noise(phase + Vec3{x, y, 0} * 7);
            return Vec3{x, y, lerpf(-.04f, z, smoothstep(0, 1.8f, rim + .8f * n))};
        });
        geom_ops::compute_normals(base);
        for (size_t t = 0; t < base.indices.size(); t += 3) {
            Vec3 p = base.positions[base.indices[t]];
            base.face_parts.push_back(stroke(p.x, p.y) < paint ? marking : bare(p.x, p.y) > .6f ? dirt : pitch);
        }
        geom_ops::append_mesh(figured, base);

        float dry = saturate(.05f + .55f * dormancy(env));
        std::array<InstanceGroup, 4> sod;
        for (int i = 0; i < 4; ++i) sod[i].prototype_index = tuft(out, seed.child("sod", i), pitch, 150, .11f, {.022f, .042f}, .8f, saturate(dry * (.5f + .4f * i)), .0017f);
        const float cell = .118f;
        int cols = int((x1 - x0 - 1) / cell), rows = int((y1 - y0 - 1) / cell);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < cols; ++i) {
                Rng r(seed.child("turf", j * cols + i));
                float x = x0 + .5f + (i + r.uniform()) * cell, y = y0 + .5f + (j + .5f) * cell;
                y += r.range(-1, 1) * cell;
                float pick = r.uniform(), spin = r.uniform() * kTwoPi, size = r.range(.85f, 1.15f), hue = r.range(-.1f, .1f);
                int kind = r.range_int(0, 3);
                float worn = bare(x, y), d = stroke(x, y), n = gradient_noise(phase + Vec3{x, y, 0} * .7f) + .5f * gradient_noise(phase + Vec3{x, y, 0} * 2.7f);
                if (pick < 1.15f * worn || d < paint + .05f) continue;
                float narrow = d < paint + .13f ? .45f : 1, lay = pass(x);
                InstanceState st;
                st.tint_scale = Vec3{.96f + hue + .2f * n, 1.1f + .1f * n, .8f} * (1.06f + .3f * lay + .1f * n);
                // The roller leaves alternate passes leaning along and against Y.
                Mat4 nap;
                nap.m[6] = .55f * lay;
                sod[kind].add(at({x, y, .008f - .016f * worn}) * nap * yaw(spin) * Mat4::scale({narrow, narrow, size * (1 - .5f * worn) * (1 - .5f * env.snow_load)}), st);
            }
        for (auto& g : sod)
            if (g.count()) out.instances.push_back(std::move(g));

        // Painted blades stand along the strokes with crisp edges.
        Prototype stubble;
        stubble.name = "Painted turf";
        auto& c = stubble.curves.emplace_back();
        c.material = chalk;
        c.part = marking;
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("stubble", i));
            Vec2 d = r.disk();
            float h = r.range(.016f, .034f), w = r.range(.001f, .0021f), tint = r.range(-.7f, .3f), lean = r.range(.1f, .7f);
            Vec3 a = Vec3{d.x, d.y, 0} * .03f - Z * .004f, tip = radial(i * 2.4f) * (h * lean) + Z * h;
            c.add_strand({a, a + tip * .55f, a + tip}, {w, w * .8f, .0002f}, tint);
        }
        InstanceGroup lines;
        lines.prototype_index = out.add_prototype(std::move(stubble));
        for (int i = 0; i < 90000; ++i) {
            Rng r(seed.child("paint", i));
            float x = r.range(x0 + .8f, x1 - .8f), y = r.range(y0 + .8f, y1 - .8f), pick = r.uniform(), spin = r.uniform() * kTwoPi, tone = r.range(.8f, 1.03f);
            if (stroke(x, y) > paint - .015f || pick < .9f * bare(x, y) + .3f * wear * smoothstep(0, .4f, gradient_noise(phase + Vec3{x, y, 0} * 3))) continue;
            InstanceState st;
            st.tint_scale = Vec3{tone, tone, tone * .97f};
            lines.add(at({x, y, .008f}) * yaw(spin), st);
        }
        out.instances.push_back(std::move(lines));
        // Clippings, clods and boot-scuffed soil in the goalmouth.
        Stones clods(out, seed.child("clods"), 3, mat_id(B::SierraSoil), dirt, 1, 4, {1, .8f, .5f});
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("clod", i));
            float x = r.range(-5, 5), y = r.range(-3, 4.5f), pick = r.uniform(), size = .004f + .013f * std::pow(r.uniform(), 3.f), tone = r.range(.7f, 1.6f);
            if (pick > bare(x, y)) continue;
            clods.put(r, {x, y, .002f}, size, Vec3(tone));
        }
        clods.commit(out);
        // Rougher grass beyond the maintained rectangle.
        sward(out, seed.child("rough"), pitch, env, {11, 10}, 14, 26, {.03f, .09f},
              [&](float x, float y) { return x > x0 + .7f && x < x1 - .7f && y > y0 + .7f && y < y1 - .7f ? 0.f : 1.f; }, [](float, float) { return 0.f; });
    }

    void build() {
        posts();
        supports();
        net();
        flag();
        football({1.75f, -.35f, .118f}, .6f);
        out.bounds = {{-6, line - depth - .15f, -.05f}, {6, 3.5f, tall + .14f}};
        ground();
        hard.name = "Goal frame and fittings";
        figured.name = "Pitch and ball";
        sheet.name = "Corner flag";
        out.meshes.push_back(std::move(hard));
        out.meshes.push_back(std::move(figured));
        out.meshes.push_back(std::move(sheet));
        geom_ops::populate_surface_attrs(out);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) {
                a.wear = wear * (.04f + .12f * a.drip_factor + .22f * smoothstep(.3f, 0, a.height_above_ground));
                a.drip_factor *= .3f;
                a.moisture = 0;
            }
        }
        trim(out.meshes[0]);
        trim(out.meshes[1]);
        out.estimated_mass_kg = 2 * (mouth + tall) * 3.4 + 4 * mouth * 1.1 + 31;
        auto& h = out.terrain_hint;
        h.preferred_target_z = 1.0f;
        h.preferred_camera_dist = 13;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "soccer_goal_pitch_corner";
    out.category = "structure.recreation";
    out.meshes.reserve(4);
    Goal{out, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("soccer_goal_pitch_corner", "structure.recreation",
                    "Regulation tubular aluminium soccer goal with diamond net, painted markings, corner flag and striped turf",
                    generate_asset)
