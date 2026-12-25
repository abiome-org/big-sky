#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Kind = CutoutVolume::Kind;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(Vec3 p) { return Mat4::translation(p); }
Vec3 radial(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }
// Local +Z follows the direction and local +Y stays as near vertical as it can.
Mat4 facing(Vec3 p, Vec3 n) {
    n = normalize(n);
    Vec3 x = std::abs(n.z) > .999f ? X : normalize(cross(Z, n));
    return Mat4::from_basis(x, cross(n, x), n, p);
}
// Unit pulse along the lines s = k * pitch.
float crease(float s, float pitch, float width) {
    return 1 - smoothstep(.25f * width, width, std::abs(std::remainder(s, pitch)));
}
// Replace each corner by a circular elbow of the given centreline radius.
Path fillet(const Path& p, float bend, int steps = 6) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); ++i) {
        Vec3 a = p[i] - p[i - 1], b = p[i + 1] - p[i];
        float la = length(a), lb = length(b);
        Vec3 u = a / la, v = b / lb;
        float c = clampf(dot(u, v), -1, 1);
        if (c > .9996f) {
            q.push_back(p[i]);
            continue;
        }
        float half = .5f * std::acos(c);
        float cut = std::min(bend * std::tan(half), .49f * std::min(la, lb)), r = cut / std::tan(half);
        Vec3 w = normalize(v - u * c), start = p[i] - u * cut;
        for (int k = 0; k <= steps; ++k) {
            float t = 2 * half * k / steps;
            q.push_back(start + w * (r * (1 - std::cos(t))) + u * (r * std::sin(t)));
        }
    }
    q.push_back(p.back());
    return q;
}
// Round section along a polyline with a transported frame and square ends.
Mesh hose(const Path& p, float r, int n, MaterialId mat, PartId part) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 side;
    float run = 0;
    for (size_t j = 0; j < p.size(); ++j) {
        Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                           (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
        side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
        Vec3 over = cross(d, side);
        if (j) run += length(p[j] - p[j - 1]);
        for (int i = 0; i <= n; ++i) {
            float a = kTwoPi * i / n;
            Vec3 o = side * std::cos(a) + over * std::sin(a);
            uint32_t k = m.positions.size(), up = k + n + 1;
            m.positions.push_back(p[j] + o * r);
            m.normals.push_back(o);
            m.uvs.push_back({a * r, run});
            if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
        }
    }
    for (int end = 0; end < 2; ++end) {
        uint32_t ring = end ? uint32_t((p.size() - 1) * (n + 1)) : 0, k = m.positions.size();
        Vec3 d = end ? normalize(p.back() - p[p.size() - 2]) : normalize(p[0] - p[1]);
        for (int i = 0; i < n; ++i) {
            m.positions.push_back(m.positions[ring + i]);
            m.normals.push_back(d);
            m.uvs.push_back({});
            if (i > 1) m.indices.insert(m.indices.end(), {k, k + (end ? i - 1 : i), k + (end ? i : i - 1)});
        }
    }
    return m;
}
// Turned section in (radius, height). Upward runs face out, downward runs face the axis.
Mesh lathe(const std::vector<Vec2>& s, int n, MaterialId mat, PartId part, bool smooth = false, float from = 0,
           float to = kTwoPi) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto slope = [&](size_t j) {
        Vec2 d = s[j + 1] - s[j];
        float l = std::max(1e-9f, length(d));
        return Vec2{d.y / l, -d.x / l};
    };
    for (size_t j = 0; j + 1 < s.size(); ++j) {
        Vec2 low = slope(j), high = low;
        if (smooth && j) low = low + slope(j - 1);
        if (smooth && j + 2 < s.size()) high = high + slope(j + 1);
        for (int e = 0; e < 2; ++e)
            for (int i = 0; i <= n; ++i) {
                Vec2 q = s[j + e], w = e ? high : low;
                float a = lerpf(from, to, float(i) / n);
                uint32_t k = m.positions.size(), up = k + n + 1;
                m.positions.push_back(radial(a, q.x, q.y));
                m.normals.push_back(normalize(radial(a, w.x, w.y)));
                m.uvs.push_back({a, q.y});
                if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
            }
    }
    return m;
}
struct Skin {
    Vec3 p;
    Vec4 c; // Linear RGB and 850 nm reflectance.
    float wear = 0, damp = 0;
    bool keep = true;
};
// Sampled surface carrying its own reflectance. The normal follows du x dv.
// Quads whose corners are all dropped leave a hole.
template <class F> Mesh sheet(const char* name, MaterialId mat, PartId part, int nu, int nv, bool loop, F f) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    std::vector<char> keep;
    uint32_t w = nu + 1;
    for (int j = 0; j <= nv; ++j)
        for (int i = 0; i <= nu; ++i) {
            Skin s = f(loop && i == nu ? 0.f : float(i) / nu, float(j) / nv);
            m.positions.push_back(s.p);
            m.vertex_albedo.push_back(s.c);
            SurfaceAttrs a;
            a.wear = s.wear;
            a.moisture = s.damp;
            m.attrs.push_back(a);
            keep.push_back(s.keep);
        }
    for (int j = 0; j < nv; ++j)
        for (int i = 0; i < nu; ++i) {
            uint32_t a = j * w + i, b = a + 1, d = a + w, c = d + 1;
            if (keep[a] + keep[b] + keep[c] + keep[d] == 0) continue;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_normals(m);
    for (int j = 0; loop && j <= nv; ++j) {
        Vec3 &a = m.normals[j * w], &b = m.normals[j * w + nu];
        a = b = normalize(a + b);
    }
    return m;
}
// Shading derives the tangent from the normal, and nothing here is textured.
void trim(Mesh& m) {
    m.tangents = {};
    m.uvs = {};
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_parts.shrink_to_fit();
    m.face_materials.shrink_to_fit();
}

// Fabrication frame: one mesh, one finish, one semantic part, one local origin.
struct Rig {
    Mesh& mesh;
    MaterialId mat;
    PartId part;
    Mat4 frame{};
    Rig in(const Mat4& f) const { return {mesh, mat, part, frame * f}; }
    Rig to(float x, float y, float z) const { return in(at({x, y, z})); }
    Rig of(MaterialId m) const { return {mesh, m, part, frame}; }
    Rig as(PartId p) const { return {mesh, mat, p, frame}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0, float tint = 0) const {
        in(at(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(float r0, float r1, float lo, float hi, int n = 20) const {
        to(0, 0, lo).add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part));
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 8) const { in(facing(a, b - a)).drum(r, r, 0, length(b - a), n); }
    // Rectangular bar, w across and h along the up direction.
    void bar(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        Vec3 u = normalize(b - a), v = cross(up, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h});
    }
    void pipe(const Path& p, float r, float bend = 0, int n = 14) const {
        add(hose(bend > 0 ? fillet(p, bend) : p, r, n, mat, part));
    }
    void turn(const std::vector<Vec2>& s, int n, bool smooth = false, float a = 0, float b = kTwoPi) const {
        add(lathe(s, n, mat, part, smooth, a, b));
    }
    // Post-and-rail guard on a deck-level path. Posts are pitched evenly by arc length.
    void guard(const Path& p, float pitch = 1.5f, float kick = .1f, float high = 1.07f, float r = .021f) const {
        Path top, mid;
        float total = 0;
        for (size_t i = 0; i < p.size(); ++i) {
            top.push_back(p[i] + Z * high);
            mid.push_back(p[i] + Z * (high * .54f));
            if (i) total += length(p[i] - p[i - 1]);
        }
        pipe(top, r, 0, 10);
        pipe(mid, r * .86f, 0, 8);
        bool closed = length(p.front() - p.back()) < .01f;
        int n = std::max(1, int(std::ceil(total / pitch)));
        float walked = 0;
        size_t j = 1;
        for (int k = 0; k <= n - closed; ++k) {
            float s = total * k / n;
            while (j + 1 < p.size() && walked + length(p[j] - p[j - 1]) < s) walked += length(p[j] - p[j - 1]), ++j;
            Vec3 d = p[j] - p[j - 1], foot = p[j - 1] + d * saturate((s - walked) / length(d));
            rod(foot, foot + Z * high, r, 8);
            in(facing(foot, Z)).box({0, 0, .005f}, {.11f, .11f, .01f});
        }
        for (size_t i = 1; kick > 0 && i < p.size(); ++i)
            bar(p[i - 1] + Z * (kick * .5f + .012f), p[i] + Z * (kick * .5f + .012f), .006f, kick);
    }
};

// Everything the site has in common: finishes, stock items, turf and closing work.
struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    float wear = saturate(.6f * env.weathering + .4f * env.age * (.4f + .6f * env.weathering));
    Vec3 phase = Rng(seed.child("weather")).unit_sphere() * 37;
    std::deque<Mesh> shop; // Stable addresses while assemblies are in progress.
    std::map<std::string, uint32_t> stock;
    std::map<uint32_t, InstanceGroup> placed;

    Site(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : out(a), seed(s), env(e), params(p) {}

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough + .1f * wear;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.anisotropy = metal > .5f ? .25f : 0;
        m.coat_weight = coat * (1 - .7f * wear);
        m.coat_roughness = .22f;
        m.thermal_emissivity = metal > .5f ? .3f : .9f;
        m.weathering_tint = metal > .5f ? Vec3{.12f, .1f, .078f} : rgb * .35f + Vec3{.05f, .037f, .025f};
        return out.custom_materials.register_material(m);
    }
    MaterialId earthen(const char* name, B from, D detail, Vec3 rgb, float nir, float bump, float scale) {
        auto m = out.custom_materials.get(mat_id(from));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.weathering_tint = rgb * .45f + Vec3{.02f, .018f, .01f};
        return out.custom_materials.register_material(m);
    }
    // Stains and biofilm are painted from the hydraulics, so the cast finish itself stays mineral.
    MaterialId concrete =
        earthen("plant_concrete", B::CastConcrete, D::LimeMortar, {.262f, .246f, .212f}, .285f, .15f, 52);
    MaterialId zinc = finish("hot_dip_zinc", {.33f, .35f, .365f}, .27f, .42f, .82f);
    MaterialId steel = finish("mill_steel", {.105f, .103f, .1f}, .14f, .5f, .62f);
    MaterialId yellow = finish("safety_yellow", {.66f, .36f, .022f}, .56f, .46f, 0, .2f);
    MaterialId orange = finish("rescue_orange", {.6f, .11f, .015f}, .58f, .5f, 0, .1f);
    MaterialId black = finish("black_enamel", {.022f, .022f, .023f}, .035f, .52f);
    MaterialId panel = finish("cabinet_grey", {.42f, .43f, .42f}, .44f, .45f, 0, .2f);

    Rig group(const char* name, MaterialId mat, PartId part) {
        auto& m = shop.emplace_back();
        m.name = name;
        return {m, mat, part};
    }
    void place(uint32_t id, const Mat4& xf, const InstanceState& st = {}) {
        placed[id].prototype_index = id;
        placed[id].add(xf, st);
    }
    // Reflectance of a cast wall: s metres along it, drop metres below its top edge.
    // Panel joints and form ties trap grime. Runoff leaves streaks that thin out downward.
    Vec4 cast(Vec3 p, float s, float drop) const {
        Vec3 q = phase + p;
        float cloud = fbm(q * .7f, 4), fine = fbm(q * 5, 3),
              pour = value_noise({std::floor(s / 2.44f), 3.7f, phase.x}) - .5f;
        float seam = std::max(crease(s, 2.44f, .032f), crease(drop + .02f, 1.22f, .026f));
        float tie =
            smoothstep(.05f, .02f, std::hypot(std::remainder(s + .61f, 1.22f), std::remainder(drop - .4f, .61f)));
        float run =
            gradient_noise({s * 5.3f, drop * .32f, phase.y}) + .5f * gradient_noise({s * 17, drop * .7f, phase.z});
        float streak = wear * smoothstep(-.05f, .55f, run) * std::exp(-.75f * std::max(0.f, drop));
        float lime = wear * smoothstep(.36f, .7f, gradient_noise({s * 3.1f, drop * .5f, phase.z + 9}));
        float tone = 1 + .22f * cloud + .15f * fine + .14f * pour - .3f * seam - .34f * tie;
        Vec3 c = lerp(Vec3{.262f, .246f, .212f}, {.215f, .196f, .16f}, .7f * wear) * tone;
        c = lerp(c, {.082f, .077f, .06f}, saturate(.72f * streak));
        c = lerp(c, {.4f, .385f, .345f}, .35f * lime * (1 - streak));
        return {c, luminance(c) * 1.12f + .01f};
    }
    // Reflectance of a trafficked horizontal pour.
    Vec4 slab(Vec3 p) const {
        Vec3 q = phase + p;
        float cloud = fbm(q * .55f, 4), fine = fbm(q * 4.2f, 3),
              blot = smoothstep(.12f, .5f, fbm(q * 1.3f + Vec3(7), 3));
        Vec3 c = lerp(Vec3{.275f, .26f, .226f}, {.226f, .208f, .172f}, .75f * wear) * (1 + .24f * cloud + .16f * fine);
        c = lerp(c, {.105f, .097f, .078f}, wear * .55f * blot);
        return {c, luminance(c) * 1.12f + .01f};
    }
    // Metres inside an irregular, rounded property edge.
    float margin(float x, float y, Vec2 c, Vec2 half) const {
        Vec3 q = phase + Vec3{x, y, 0};
        float u = std::abs(x - c.x) / half.x, v = std::abs(y - c.y) / half.y;
        float d = std::pow(u * u * u * u + v * v * v * v, .25f);
        return (1 - d) * std::min(half.x, half.y) + 2.6f * fbm(q * .22f, 3) + .8f * gradient_noise(q * 1.3f) - .6f;
    }
    float dormancy() const { return std::max(smoothstep(.2f, .06f, env.season), smoothstep(.78f, .96f, env.season)); }
    // Mown fescue. keep(x, y) gives cover in 0..1, level(x, y) the finished grade.
    template <class Keep, class Level>
    void turf(PartId part, Vec2 c, Vec2 half, float density, Keep keep, Level level) {
        float dry = saturate(.07f + .62f * dormancy() + .12f * (1 - env.moisture));
        std::array<uint32_t, 4> beds;
        for (int i = 0; i < 4; ++i) {
            Prototype p;
            p.name = i == 3 ? "Unmown fringe" : "Turf";
            p.curves.resize(2);
            for (int j = 0; j < 2; ++j) {
                p.curves[j].part = part;
                p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
            }
            for (int k = 0; k < (i == 3 ? 90 : 210); ++k) {
                Rng r(seed.child("turf", i).child("blade", k));
                Vec2 d = r.disk();
                float h = i == 3 ? r.range(.09f, .3f) : r.range(.035f, .085f);
                float bend = r.range(.2f, .95f), w = r.range(.0013f, .0028f), tint = r.range(-.85f, .8f);
                bool dead = r.chance(dry + (i == 3 ? .2f : 0));
                Vec3 root = Vec3{d.x, d.y, 0} * (i == 3 ? .09f : .25f) - Z * .012f,
                     bow = (radial(k * 2.39996f) + X * .2f) * (h * bend);
                Vec3 tip = root + Z * (h * (1 - .33f * bend)) + bow;
                p.curves[dead].add_strand(
                    {root, root + Z * (h * .5f) + bow * .16f, root + Z * (h * .84f) + bow * .6f, tip},
                    {w, w * .95f, w * .6f, .00015f}, tint);
            }
            beds[i] = out.add_prototype(std::move(p));
        }
        for (int i = 0; i < int(4 * half.x * half.y * density); ++i) {
            Rng r(seed.child("sod", i));
            float x = c.x + r.range(-half.x, half.x), y = c.y + r.range(-half.y, half.y);
            float spin = r.uniform() * kTwoPi, pick = r.uniform(), size = r.range(.8f, 1.25f),
                  hue = r.range(-.14f, .14f);
            int kind = r.range_int(0, 2);
            float patchy =
                gradient_noise(phase + Vec3{x, y, 0} * .8f) + .5f * gradient_noise(phase + Vec3{x, y, 0} * .23f);
            float cover = keep(x, y) * smoothstep(.2f, 6.5f, margin(x, y, c, half));
            if (pick > cover * (1 + .4f * patchy) || r.chance(.95f * env.burn_severity)) continue;
            if (r.chance(.02f + .2f * smoothstep(.9f, .5f, keep(x, y)))) kind = 3;
            hue += .25f * patchy;
            InstanceState st;
            st.tint_scale = Vec3{1.02f + hue, 1.06f + .3f * hue, .92f} * (.98f + .22f * patchy);
            place(beds[kind],
                  at({x, y, level(x, y)}) * Mat4::rotation_z(spin) *
                      Mat4::scale(
                          {1.1f, 1.1f, size * (1 + .3f * patchy) * (.45f + .55f * cover) * (1 - .6f * env.snow_load)}),
                  st);
        }
    }
    // Angular aggregate, six stock shapes at unit radius.
    std::array<uint32_t, 6> stones(PartId part, int detail, B mat) {
        std::array<uint32_t, 6> ids;
        for (int i = 0; i < 6; ++i) {
            RockOptions o;
            o.part = part;
            o.subdivisions = detail;
            o.material = mat_id(mat);
            Prototype p;
            p.name = "Crushed stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            ids[i] = out.add_prototype(std::move(p));
        }
        return ids;
    }
    static Vec4 lerp4(Vec4 a, Vec4 b, float t) { return a + (b + a * -1.f) * t; }
    CutoutVolume& pad(Vec3 centre, Vec3 half, float level, float blend, B mat) {
        CutoutVolume c;
        c.center = centre;
        c.half_extents = half;
        c.target_z = level;
        c.blend_width = blend;
        c.surface_material = mat_id(mat);
        out.cutouts.push_back(c);
        return out.cutouts.back();
    }
    CutoutVolume& dig(Vec3 centre, Vec3 half, float level, float blend, B mat) {
        auto& c = pad(centre, half, level, blend, mat);
        c.kind = Kind::ChannelTrough;
        return c;
    }
    void terrain(float patch, float dist, float target) {
        auto& h = out.terrain_hint;
        h.relief_amplitude = .05f;
        h.slope_deg = 0;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 3;
        h.patch_radius = patch;
        h.scatter_grass = false;
        h.preferred_camera_dist = dist;
        h.preferred_target_z = target;
    }
    // Bake exposure over the assembled site, then release build-time slack.
    // The frame covers the works. Surrounding turf does not drive the camera.
    void close(AABB frame, double mass) {
        for (auto& m : shop)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        for (auto& [id, g] : placed)
            if (g.count()) out.instances.push_back(std::move(g));
        for (auto& m : out.meshes) trim(m);
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) trim(m);
        geom_ops::populate_surface_attrs(out);
        auto settle = [&](Mesh& m) {
            for (auto& a : m.attrs) a.wear = saturate(a.wear + wear * (.12f + .3f * (1 - a.ao)));
        };
        for (auto& m : out.meshes) {
            settle(m);
            // Snow lands by sky exposure, and moving process water melts it.
            if (env.snow_load > 0 && out.parts.at(m.default_part).semantic_class.starts_with("water."))
                for (auto& a : m.attrs) a.sky_exposure = 0;
        }
        for (auto& p : out.prototypes)
            for (auto& m : p.meshes) settle(m);
        out.bounds = frame;
        out.estimated_mass_kg = mass;
    }
};

// Detention basin outlet: twin box barrels under the embankment discharge down a
// stepped, baffled chute into a sill basin, then over riprap into the creek. Flow is +Y.
struct Outfall : Site {
    using Site::Site;
    float wide = clampf(params.get_float("width", 8), 6, 14), run = clampf(params.get_float("length", 12), 9, 20);
    float barrel = clampf(params.get_float("barrel_width", 1.8f), 1, 2.6f),
          rise = clampf(params.get_float("barrel_height", 1.5f), .9f, 2);
    float flow = clampf(params.get_float("flow", .25f + .6f * env.moisture), 0, 1);
    float wall = .34f, pier = .42f, head = -.42f * run, sill = head + .68f * run, toe = head + run;
    float throat = barrel + .5f * pier + .16f, mouth = .5f * wide - .5f * wall;
    float crest = rise + .52f, invert = .06f, low = -1.52f, stage = low + .24f + .12f * flow;
    static constexpr int steps = 6;
    float foot = head + .5f * run, tread = (foot - head) / steps, drop = (invert - low) / steps;
    PartId bore = out.register_part("Box barrels", "culvert.barrel");
    PartId front = out.register_part("Headwall and parapet", "culvert.headwall");
    PartId wing = out.register_part("Flared wingwalls", "culvert.wingwall");
    PartId chute = out.register_part("Stepped chute and sill", "culvert.apron");
    PartId baffle = out.register_part("Baffle blocks", "culvert.energy_dissipator");
    PartId water = out.register_part("Creek water", "water.stream");
    PartId spray = out.register_part("Aerated water", "water.foam");
    PartId rail = out.register_part("Pipe guardrail", "infrastructure.barrier");
    PartId gauge = out.register_part("Staff gauge and signs", "infrastructure.sign");
    PartId armor = out.register_part("Granite riprap", "terrain.rock");
    PartId bed = out.register_part("Channel and embankment", "terrain.sediment");
    PartId chips = out.register_part("Service road stone", "ground.gravel");
    PartId sedge = out.register_part("Bank sedge", "vegetation.wetland");
    PartId grass = out.register_part("Embankment grass", "vegetation.grass");
    PartId litter = out.register_part("Flood wrack", "vegetation.deadwood");

    // Clear half width between the wingwalls.
    float half(float y) const {
        return lerpf(throat, mouth,
                     smoothstep(0, 1, (y - head) / (sill - head)) * .35f + .65f * saturate((y - head) / (sill - head)));
    }
    float slab_(float y) const {
        if (y < head) return invert;
        return y >= foot ? low : invert - drop * (1 + std::floor((y - head) / tread));
    }
    float parapet(float y) const { return lerpf(crest + .3f, .24f, saturate((y - head) / (sill - head))); }
    float lane(int s) const { return s * .5f * (barrel + pier); }
    float level(float x, float y) const {
        return geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
    }
    float thalweg(float y) const {
        return y > toe ? .9f * std::sin((y - toe) * .21f) * smoothstep(toe, toe + 8, y) : 0;
    }

    void earthworks() {
        terrain(46, 21, .3f);
        out.terrain_hint.relief_amplitude = 0;
        CutoutVolume& bank = pad({0, head - 5.7f, 0}, {48, 5.1f, 1}, crest, 4.6f, B::MossLichen);
        bank.kind = Kind::EmbankmentBerm;
        // Slices follow the flare. Each stops inside the wall, where the cut face stays hidden.
        constexpr int slices = 26;
        for (int i = 0; i < slices; ++i) {
            float y0 = lerpf(head - .17f, sill, float(i) / slices), y1 = lerpf(head - .17f, sill, (i + 1.f) / slices);
            dig({0, .5f * (y0 + y1), 0}, {half(.5f * (y0 + y1)) + .15f, .5f * (y1 - y0) + .02f, 1}, slab_(y1) - .32f, 0,
                B::DampSoil);
        }
        // The natural creek takes over beyond the sill, bending slightly as it leaves.
        dig({0, .5f * (sill + toe) + .05f, 0}, {.62f * mouth, .5f * (toe - sill) + .1f, 1}, low - .3f, .62f * mouth,
            B::DampSoil);
        for (float y = toe; y < 46; y += .75f) {
            float pinch = 1.2f + .35f * gradient_noise({y * .4f, 2, phase.y});
            dig({thalweg(y + .4f), y + .4f, 0}, {pinch, .4f, 1}, low - .22f, 2.5f, B::DampSoil);
        }
        for (int s : {-1, 1}) {
            CutoutVolume hole;
            hole.kind = Kind::TunnelHole;
            hole.center = {lane(s), head - 2.2f, invert + .5f * rise};
            hole.axis_x = Y;
            hole.axis_y = X;
            hole.radius = 0;
            hole.half_extents = {2.6f, .5f * barrel - .01f, .5f * rise - .01f};
            out.cutouts.push_back(hole);
        }
    }

    // Lower wetted concrete: algae climbs to the tide line, with a pale crust above it.
    Skin wet(Skin s, float h, float along, float keen = 1) const {
        float rough =
            .17f * gradient_noise({along * 1.4f, 2, phase.x}) + .08f * gradient_noise({along * 6, h * 2, phase.y});
        float grown = keen * smoothstep(.56f, .1f, h + rough),
              tide = smoothstep(.1f, .02f, std::abs(h - .54f + rough)) * wear;
        float lush = smoothstep(-.35f, .4f, gradient_noise({along * 2.1f, h * 3.3f, phase.z}));
        Vec3 slime = lerp(Vec3{.052f, .047f, .028f}, {.048f, .079f, .022f}, lush);
        Vec3 c = lerp(lerp(s.c.xyz(), {.33f, .315f, .27f}, .22f * tide), slime, .9f * grown);
        s.c = {c, lerpf(luminance(c) * 1.12f, .11f + .15f * lush, grown)};
        s.damp = std::max(s.damp, .6f * grown);
        return s;
    }

    // Cast face from a to b between two height profiles, seen with b on the right.
    template <class F>
    void face(const char* name, PartId part, Vec3 a, Vec3 b, Vec2 lo, Vec2 hi, float step, F finish_) {
        float l = length(b - a);
        int nv = std::max(1, int(std::ceil(std::max(hi.x - lo.x, hi.y - lo.y) / step)));
        shop.push_back(
            sheet(name, concrete, part, std::max(1, int(std::ceil(l / step))), nv, false, [&](float u, float v) {
                Vec3 p = lerp(a, b, u);
                float top = lerpf(hi.x, hi.y, u);
                p.z = lerpf(lerpf(lo.x, lo.y, u), top, v);
                return finish_(Skin{p, cast(p, u * l + a.x * .37f + a.y, top - p.z)}, u * l);
            }));
    }
    // Top or ledge spanning the quad a b c d, wound counterclockwise from above.
    template <class F>
    void ledge(const char* name, PartId part, Vec3 a, Vec3 b, Vec3 c, Vec3 d, float step, F finish_) {
        int nu = std::max(1, int(std::ceil(length(b - a) / step))),
            nv = std::max(1, int(std::ceil(length(d - a) / step)));
        shop.push_back(sheet(name, concrete, part, nu, nv, false, [&](float u, float v) {
            Vec3 p = lerp(lerp(a, b, u), lerp(d, c, u), v);
            return finish_(Skin{p, slab(p)}, p.x);
        }));
    }

    void barrels() {
        float back = head - 4.6f, front_ = head - .001f, top = invert + rise;
        for (int s : {-1, 1}) {
            float l = lane(s) - .5f * barrel, r = lane(s) + .5f * barrel, c = .16f;
            auto stain = [&](Skin k, float along) {
                k = wet(k, k.p.z - invert - .02f, along);
                float deep = smoothstep(head - .3f, head - 3.2f, k.p.y);
                k.c = lerp4(k.c, {.07f, .066f, .05f, .08f}, .7f * deep);
                return k;
            };
            face("Barrel wall", bore, {l, back, 0}, {l, front_, 0}, Vec2(invert), Vec2(top - c), .07f, stain);
            face("Barrel wall", bore, {r, front_, 0}, {r, back, 0}, Vec2(invert), Vec2(top - c), .07f, stain);
            ledge("Barrel invert", bore, {l, back, invert}, {r, back, invert}, {r, front_, invert}, {l, front_, invert},
                  .08f, stain);
            // Soffit and its cast haunches face down into the barrel.
            ledge("Barrel soffit", bore, {r - c, back, top}, {l + c, back, top}, {l + c, front_, top},
                  {r - c, front_, top}, .1f, stain);
            ledge("Haunch", bore, {l + c, back, top}, {l, back, top - c}, {l, front_, top - c}, {l + c, front_, top},
                  .1f, stain);
            ledge("Haunch", bore, {r, back, top - c}, {r - c, back, top}, {r - c, front_, top}, {r, front_, top - c},
                  .1f, stain);
            group("Barrel depth", mat_id(B::DarkInterior), bore)
                .box({lane(s), back, invert + .5f * rise}, {barrel + .1f, .04f, rise + .1f});
        }
    }

    void headwall() {
        float ends = throat + wall + .28f, top = crest + .3f, c = .16f, over = invert + rise;
        // The face is cut round both openings, including the haunch corners.
        int nx = int(2 * ends / .055f), nz = int((top - invert + .3f) / .055f);
        auto inside = [&](float x, float z) {
            for (int s : {-1, 1}) {
                float dx = .5f * barrel - std::abs(x - lane(s)), dz = over - z;
                if (dx > 0 && dz > 0 && dx + dz > c && z > invert) return true;
            }
            return false;
        };
        auto snap = [&](float x) {
            for (int s : {-1, 1})
                for (float e : sides) {
                    float edge = lane(s) + e * .5f * barrel;
                    if (std::abs(x - edge) < .0276f) return edge;
                }
            return x;
        };
        Mesh m = sheet("Headwall face", concrete, front, nx, nz, false, [&](float u, float v) {
            float x = snap(lerpf(ends, -ends, u)), z = lerpf(invert - .3f, top, v);
            if (std::abs(z - over) < .0276f) z = over;
            Vec3 p{x, head, z};
            Skin s{p, cast(p, x, top - z)};
            float under = 0;
            for (int k : {-1, 1})
                under = std::max(under, smoothstep(.5f * barrel + .25f, .5f * barrel - .1f, std::abs(x - lane(k))));
            // Seepage bleeds through the lift joint above each opening.
            float weep = wear * under * smoothstep(over + .55f, over + .1f, z) *
                         smoothstep(0, .5f, gradient_noise({x * 6, z * .8f, phase.y}));
            s = wet(s, z - invert - .02f, x);
            s.c = lerp4(s.c, {.19f, .105f, .055f, .17f}, .5f * weep);
            return s;
        });
        std::vector<uint32_t> kept;
        for (size_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 p = (m.positions[m.indices[i]] + m.positions[m.indices[i + 1]] + m.positions[m.indices[i + 2]]) / 3;
            if (!inside(p.x, p.z)) kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
        }
        m.indices = std::move(kept);
        shop.push_back(std::move(m));
        auto dry = [](Skin s, float) { return s; };
        float y = head - wall;
        face("Headwall back", front, {-ends, y, 0}, {ends, y, 0}, Vec2(over + .15f), Vec2(top), .12f, dry);
        for (float s : sides)
            face("Headwall end", front, {s * ends, s > 0 ? y : head, 0}, {s * ends, s > 0 ? head : y, 0}, Vec2(-.6f),
                 Vec2(top), .1f, dry);
        auto a = group("Coping", concrete, front);
        a.box({0, head - .5f * wall, top + .05f}, {2 * ends + .12f, wall + .12f, .14f}, .02f, .15f);
        // Chamfered surround and the pier nose between barrels.
        for (int s : {-1, 1}) {
            for (float e : sides)
                a.box({lane(s) + e * (.5f * barrel + .05f), head + .02f, invert + .5f * (rise - c)},
                      {.1f, .05f, rise - c}, .015f, -.3f);
            a.box({lane(s), head + .02f, over + .06f}, {barrel - 2 * c, .05f, .12f}, .015f, -.2f);
        }
    }

    void wings() {
        for (float s : sides) {
            constexpr int spans = 3;
            for (int i = 0; i < spans; ++i) {
                float y0 = lerpf(head, sill + .3f, float(i) / spans), y1 = lerpf(head, sill + .3f, (i + 1.f) / spans);
                Vec3 a{s * half(y0), y0, 0}, b{s * half(y1), y1, 0};
                Vec3 o = normalize(cross(b - a, Z)) * (s * wall);
                float za = parapet(y0), zb = parapet(y1), base_ = low - .3f;
                auto stain = [&](Skin k, float along) {
                    float floor_ = std::max(slab_(k.p.y), stage - .12f);
                    float foam = smoothstep(.55f, .12f, k.p.z - floor_ + .16f * gradient_noise({along * 5, k.p.z, 3}));
                    k = wet(k, k.p.z - floor_ - .05f, along + 7 * s);
                    k.damp = std::max(k.damp, .4f * foam * flow);
                    return k;
                };
                auto dry = [](Skin k, float) { return k; };
                bool right = s > 0;
                face("Wing face", wing, right ? b : a, right ? a : b, Vec2(base_), right ? Vec2{zb, za} : Vec2{za, zb},
                     .06f, stain);
                face("Wing back", wing, right ? a + o : b + o, right ? b + o : a + o, Vec2(-1),
                     right ? Vec2{za, zb} : Vec2{zb, za}, .12f, dry);
                Vec3 p = a + Z * za, q = b + Z * zb;
                if (right)
                    ledge("Wing top", wing, p, p + o, q + o, q, .06f, dry);
                else
                    ledge("Wing top", wing, p + o, p, q, q + o, .06f, dry);
                if (i == spans - 1)
                    face("Wing end", wing, right ? b + o : b, right ? b : b + o, Vec2(base_), Vec2(zb), .07f, stain);
                // Sealed expansion joint.
                if (i)
                    group("Joint filler", mat_id(B::AsphaltWeathered), wing)
                        .bar(a + Z * (slab_(y0) - .1f) - o * .01f, a + Z * (za + .004f) - o * .01f, .02f, .02f, X);
            }
            auto w = group("Weep outlets", steel, wing);
            for (float t : {.24f, .45f, .66f}) {
                float y = lerpf(head, sill, t);
                Vec3 p{s * half(y), y, slab_(y) + .55f};
                w.in(facing(p, {-s, .25f, 0})).turn({{.05f, -.04f}, {.05f, .025f}, {.042f, .025f}, {.042f, -.04f}}, 18);
            }
        }
    }

    // How strongly the jets from the two barrels wash a point on the chute.
    float jet(float x, float y) const {
        float spread = .5f * barrel * (.72f + .3f * flow) + .14f * std::max(0.f, y - head), v = 0;
        for (int s : {-1, 1})
            v = std::max(v, smoothstep(spread + .18f, spread - .16f,
                                       std::abs(x - lane(s)) + .2f * gradient_noise(phase + Vec3{x * 2, y * 1.1f, 0})));
        return v;
    }
    struct Block {
        Vec3 p, size;
    };
    std::vector<Block> blocks() const {
        std::vector<Block> b;
        for (int row = 0; row < 3; ++row) {
            float y = row < 2 ? head + tread * (2.55f + 2 * row) : foot + .85f, w = half(y);
            int n = row % 2 ? 4 : 5;
            for (int i = 0; i < n; ++i) {
                float pitch = 2 * w / 5, x = (i - .5f * (n - 1)) * pitch;
                b.push_back({{x, y, slab_(y)}, {.44f * pitch + .12f, .36f, row < 2 ? .42f : .52f}});
            }
        }
        return b;
    }

    void cascade() {
        auto washed = [&](Skin s, float) {
            float j = jet(s.p.x, s.p.y), edge = smoothstep(.55f, .1f, half(s.p.y) - std::abs(s.p.x));
            s = wet(s, lerpf(.33f, .04f, saturate(j + .7f * edge)), s.p.x + s.p.y);
            // Scoured aggregate shows in the middle of each jet.
            s.c = lerp4(s.c, {.15f, .142f, .11f, .15f}, .35f * j * (1 - edge));
            s.damp = std::max(s.damp, .85f * j);
            return s;
        };
        for (int i = 0; i < steps; ++i) {
            float y0 = head + tread * i, y1 = y0 + tread, z = invert - drop * (i + 1);
            float w0 = half(y0) + .02f, w1 = half(y1) + .02f;
            face("Step riser", chute, {w0, y0, 0}, {-w0, y0, 0}, Vec2(z), Vec2(z + drop), .06f, washed);
            ledge("Step tread", chute, {-w0, y0, z}, {w0, y0, z}, {w1, y1, z}, {-w1, y1, z}, .07f, washed);
        }
        float w0 = half(foot) + .02f, w1 = half(sill) + .02f;
        ledge("Stilling slab", chute, {-w0, foot, low}, {w0, foot, low}, {w1, sill, low}, {-w1, sill, low}, .09f,
              washed);
        auto cap = [&](const char* name, PartId part, Vec3 c, Vec3 size, float slope) {
            // Block with a battered upstream face. Normals stay crisp per face.
            float x = .5f * size.x, y0 = c.y - .5f * size.y, y1 = c.y + .5f * size.y, z0 = c.z, z1 = c.z + size.z;
            Vec3 a{-x + c.x, y0, z1}, b{x + c.x, y0, z1}, d{x + c.x, y1, z1}, e{-x + c.x, y1, z1};
            auto stain = [&](Skin s, float along) {
                return wet(s, s.p.z - std::max(z0 + .1f, stage - .04f), along + c.x * 3);
            };
            ledge(name, part, a, b, d, e, .05f, stain);
            face(name, part, {d.x, y1, 0}, {e.x, y1, 0}, Vec2(z0 - .05f), Vec2(z1), .05f, stain);
            face(name, part, {a.x, y0 - .5f * slope, 0}, {b.x, y0 - .5f * slope, 0}, Vec2(z0 - .05f), Vec2(z0 + .02f),
                 .05f, stain);
            ledge(name, part, {a.x, y0 - .5f * slope, z0 + .02f}, {b.x, y0 - .5f * slope, z0 + .02f}, b, a, .05f,
                  stain);
            for (float s : sides) {
                float X_ = c.x + s * x;
                face(name, part, {X_, s > 0 ? y0 : y1, 0}, {X_, s > 0 ? y1 : y0, 0}, Vec2(z0 - .05f), Vec2(z1), .05f,
                     stain);
                Mesh gusset;
                gusset.default_material = concrete;
                gusset.default_part = part;
                gusset.positions = {{X_, y0 - .5f * slope, z0 - .05f}, {X_, y0, z0 - .05f}, {X_, y0, z1}};
                if (s < 0) std::swap(gusset.positions[0], gusset.positions[1]);
                gusset.indices = {0, 1, 2};
                gusset.vertex_albedo = {
                    {.06f, .062f, .035f, .14f}, {.06f, .062f, .035f, .14f}, {.17f, .16f, .125f, .18f}};
                geom_ops::compute_normals(gusset);
                shop.push_back(std::move(gusset));
            }
        };
        for (auto& b : blocks()) cap("Baffle block", baffle, b.p, b.size, .22f);
        cap("End sill", chute, {0, sill - .14f, low}, {2 * half(sill) + .02f, .3f, .36f}, .3f);
        auto a = group("Cutoff wall", concrete, chute);
        a.box({0, sill + .16f, low - .3f}, {2 * half(sill) + 2 * wall, .3f, .7f}, .02f, -.4f);
    }

    void creek() {
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "creek_run";
        m.reflectance = Spectrum12::from_rgb_and_nir({.013f, .016f, .009f}, .003f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.3f, .33f, .19f}, .02f);
        m.bump_strength = .1f;
        MaterialId clear = out.custom_materials.register_material(m);
        MaterialId white = finish("aerated_water", {.44f, .455f, .42f}, .25f, .4f, 0, .4f);
        auto obstacles = blocks();
        // Film on the chute rides the steps and curls off each nosing.
        auto profile = [&](float y) {
            if (y < head) return invert;
            if (y > foot) return low;
            float t = (y - head) / tread, k = std::floor(t), f = t - k;
            return invert - drop * (k + smoothstep(-.02f, .2f, f));
        };
        auto surface = [&](float x, float y, float& churn) {
            float j = jet(x, y), film_ = .03f + .055f * flow, t = (y - head) / tread, f = t - std::floor(t);
            float ripple = gradient_noise(phase + Vec3{x * 9, y * 3.4f, 0}),
                  fizz = value_noise(phase + Vec3{x, y, 0} * 27);
            churn = 0;
            if (y > head && y < foot)
                churn = j * (.62f * smoothstep(.0f, .1f, f) * smoothstep(.62f, .16f, f) + .25f * ripple);
            for (auto& b : obstacles) {
                float dx = std::max(0.f, std::abs(x - b.p.x) - .5f * b.size.x), dy = y - b.p.y;
                churn = std::max(churn, j * smoothstep(.24f, .04f, dx) * smoothstep(-.52f, -.2f, dy) *
                                            smoothstep(1.05f, .15f, dy) * .85f);
            }
            float z = profile(y) + film_ * j - .05f * (1 - j) + .012f * ripple * j + .05f * churn * fizz;
            float pool = stage + .009f * ripple + .012f * gradient_noise(phase + Vec3{x * 2.2f, y * 4, 1});
            float plunge = smoothstep(foot + 1.5f, foot - .3f, y) * smoothstep(-.3f, .5f, j);
            if (pool > z) {
                z = pool + .06f * plunge * fizz;
                churn = std::max(churn, .74f * plunge + .3f * ripple * plunge);
            }
            // Short riffle where the pool spills through the sill stones.
            float riffle = std::exp(-1.7f * (y - toe - .4f) * (y - toe - .4f));
            z -= .1f * smoothstep(sill + 1, toe + 1, y);
            churn = std::max(churn, riffle * (.18f + .8f * ripple));
            return z;
        };
        auto reach = [&](const char* name, float y0, float y1, float step, bool foam) {
            int nu = int(2 * (mouth + .4f) / step), nv = int((y1 - y0) / step);
            shop.push_back(
                sheet(name, foam ? white : clear, foam ? spray : water, nu, nv, false, [&](float u, float v) {
                    float y = lerpf(y0, y1, v), w = y < head   ? .5f * (2 * barrel + pier)
                                                    : y < sill ? half(y) - .004f
                                                               : lerpf(half(sill), 3.6f, smoothstep(sill, toe, y));
                    float x = (2 * u - 1) * w + thalweg(y), churn = 0;
                    Vec3 p{x, y, surface(x, y, churn)};
                    if (!foam) return Skin{p, {.013f, .016f, .009f, .003f}, 0, 0, y > foot || jet(x, y) > .03f};
                    float lace = fbm(phase + p * Vec3{4.6f, 2.8f, 1}, 4) + .16f * gradient_noise(phase + p * 13),
                          k = churn * (.6f + .5f * flow) + .55f * lace;
                    p.z += .006f + .02f * smoothstep(.4f, .8f, k);
                    Vec3 c = lerp(Vec3{.115f, .112f, .082f}, {.43f, .445f, .41f}, smoothstep(.4f, .95f, k));
                    return Skin{p, {c, .06f + .4f * c.x}, 0, 0, k > .43f && churn > .12f};
                }));
        };
        reach("Barrel flow", head - 4.5f, head, .1f, false);
        reach("Chute and pool", head, toe, .06f, false);
        reach("White water", head, toe + 1.2f, .034f, true);
        reach("Creek", toe, 44, .16f, false);
    }

    void channel() {
        // Graded banks: damp silt by the creek, thin topsoil and turf above.
        MaterialId soil = earthen("bank_soil", B::SierraSoil, D::SoilGravel, {.085f, .072f, .044f}, .22f, .34f, 34);
        float dry = saturate(.12f + .75f * dormancy() + .2f * (1 - env.moisture));
        auto open = [&](float x, float y) { return y > head - wall && y < sill + .3f && std::abs(x) < half(y) + .1f; };
        auto mud = [](float h) {
            return lerp(Vec3{.052f, .043f, .027f}, {.135f, .112f, .076f}, smoothstep(.0f, .7f, h));
        };
        Vec2 c{0, 3}, span{19, 19};
        shop.push_back(sheet("Graded banks", soil, bed, 210, 210, false, [&](float u, float v) {
            float x = c.x + (2 * u - 1) * span.x, y = c.y + (2 * v - 1) * span.y, z = level(x, y);
            Vec3 q = phase + Vec3{x, y, 0};
            float fine = fbm(q * 1.7f, 3), broad = fbm(q * .16f, 4), gap = margin(x, y, c, span),
                  h = y > foot ? z - stage : 9;
            Vec3 lawn =
                lerp(Vec3{.05f, .076f, .025f}, {.165f, .137f, .063f}, saturate(dry + .5f * broad + .3f * fine)) *
                (1 + .3f * broad);
            float bare = smoothstep(1.15f, .35f, h + .5f * fine), road = service(x, y);
            Vec3 rgb = lerp(lerp(lawn, mud(h + .3f * fine), bare), Vec3{.19f, .172f, .143f} * (1 + .3f * fine), road);
            float fade = std::max(smoothstep(0, 4.5f, gap + 1.2f * fine), smoothstep(.12f, -.05f, h));
            Vec4 k{lerp(Vec3{.092f, .091f, .043f} * (1 + .3f * fine), rgb, fade),
                   lerpf(lerpf(lerpf(.4f, .28f, dry), .14f, bare), .235f, road)};
            z += lerpf(-.05f, .02f + .035f * fine * bare, smoothstep(-.3f, 1.2f, gap + .5f * fine));
            return Skin{{x, y, z}, k, 0, .16f * smoothstep(.35f, 0, h), gap > -1.5f && !open(x, y)};
        }));
        // Silt carries on under the water past the banks, so snowy ground never shows through the creek.
        shop.push_back(sheet("Creek bed", soil, bed, 30, 90, false, [&](float u, float v) {
            float y = lerpf(c.y + span.y - 2.7f, 44.2f, v), x = thalweg(y) + (2 * u - 1) * 4, z = level(x, y);
            float h = z - stage, fine = fbm(phase + Vec3{x, y, 0} * 1.7f, 3);
            z += lerpf(-.05f, .03f, smoothstep(0, .04f, v));
            return Skin{{x, y, z}, {mud(h + .3f * fine), .14f}, 0, .16f, h < .04f};
        }));
    }
    float service(float x, float y) const {
        float d = std::abs(y - head + 3.4f - .25f * gradient_noise({x * .3f, 1, phase.x}));
        return smoothstep(1.6f, 1.25f, d) * (1 - .55f * smoothstep(.35f, .1f, d));
    }

    void riprap() {
        // Angular quarry stone, keyed under the sill and dumped up both banks.
        auto big = quarry(3, "Riprap", 9), small = quarry(2, "Spalls", 5);
        auto lay = [&](Rng& r, float x, float y, float size, bool large) {
            float h = size * r.range(.52f, .9f), across = size * r.range(.62f, 1.05f), spin = r.uniform() * kTwoPi,
                  tilt = r.range(-.45f, .45f), roll = r.range(-.35f, .35f);
            float shade = r.range(.55f, 1.2f), warm = r.range(.9f, 1.09f), sink = r.range(-.05f, .32f);
            int kind = r.range_int(0, int((large ? big : small).size()) - 1);
            float z = level(x, y), dampness = saturate((stage + .2f - z) * 2.4f);
            InstanceState st;
            st.tint_scale = Vec3{shade * warm, shade, shade / warm} * (1 - .4f * dampness);
            st.moisture = .4f * dampness;
            if (r.chance(wear * (.06f + .5f * dampness * (z > stage - .5f))))
                st.material_override = mat_id(B::SierraGraniteMossy);
            place((large ? big : small)[kind],
                  at({x, y, z + h * sink}) * Mat4::rotation_z(spin) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll) *
                      Mat4::scale({size, across, h}),
                  st);
        };
        auto apron = [&](float x, float y) {
            float w = mouth + .9f + .16f * (y - sill), ragged = .5f * gradient_noise(phase + Vec3{x, y, 0} * .7f);
            return smoothstep(.35f, -.35f, std::max(std::abs(x) - w, y - toe - 1.1f) + ragged) *
                   float(y > sill + .28f || std::abs(x) > half(y) + wall + .25f) * float(y > sill - 1.6f);
        };
        auto spots =
            geom_ops::poisson_disk(seed.child("armor"), {-mouth - 2.6f, sill - 1.6f}, {mouth + 2.6f, toe + 2.2f}, .37f);
        for (size_t i = 0; i < spots.size(); ++i) {
            Rng r(seed.child("block", i));
            float size = r.range(.2f, .43f);
            if (r.uniform() > apron(spots[i].x, spots[i].y) ||
                (spots[i].y < sill + .3f + size && std::abs(spots[i].x) < half(sill) + wall + size))
                continue;
            lay(r, spots[i].x, spots[i].y, size, true);
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("spall", i));
            float x = r.range(-mouth - 2.8f, mouth + 2.8f), y = r.range(sill - 1.4f, toe + 14), t = r.uniform(),
                  pick = r.uniform();
            float creek_ = smoothstep(1.7f, .7f, std::abs(x - thalweg(y))) * float(y > toe) * .5f;
            if (pick > std::max(apron(x, y), creek_) ||
                (y < sill + .32f && std::abs(x) < half(std::min(y, sill)) + wall))
                continue;
            lay(r, x, y, .02f + .13f * t * t * t, false);
        }
    }
    // Split vertices so faces meeting at more than the given cosine keep a hard edge.
    static void arris(Mesh& m, float cosine) {
        std::vector<Vec3> flat_, normals, positions;
        std::vector<std::vector<uint32_t>> fans(m.positions.size());
        for (uint32_t i = 0; i < m.indices.size(); i += 3) {
            Vec3 p = m.positions[m.indices[i]], q = m.positions[m.indices[i + 1]], s = m.positions[m.indices[i + 2]];
            flat_.push_back(cross(q - p, s - p));
            for (int k = 0; k < 3; ++k) fans[m.indices[i + k]].push_back(i / 3);
        }
        for (uint32_t i = 0; i < m.indices.size(); ++i) {
            Vec3 own = normalize(flat_[i / 3]), sum;
            for (uint32_t f : fans[m.indices[i]])
                if (dot(normalize(flat_[f]), own) > cosine) sum += flat_[f];
            positions.push_back(m.positions[m.indices[i]]);
            normals.push_back(normalize(sum));
            m.indices[i] = i;
        }
        m.positions = std::move(positions);
        m.normals = std::move(normals);
        m.tangents.clear();
        m.uvs.clear();
        m.attrs.clear();
    }
    std::vector<uint32_t> quarry(int detail, const char* name, int count) {
        std::vector<uint32_t> ids;
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child(name, i);
            Rng r(key);
            RockOptions o;
            o.part = armor;
            o.subdivisions = detail;
            o.fracture_planes = r.range_int(8, 14);
            o.fracture_strength = r.range(.36f, .52f);
            o.ridge_strength = r.range(.1f, .22f);
            o.micro_roughness = r.range(.012f, .035f);
            o.flatten_bottom = .1f;
            Prototype p;
            p.name = name;
            Mesh m = geom_ops::make_displaced_rock(key, Vec3(1), o);
            // Two joint sets and the bedding split quarried granite into wedges and slabs.
            Vec3 a = normalize(Vec3{1, r.range(-.35f, .35f), r.range(-.3f, .3f)}),
                 b = normalize(Vec3{r.range(-.4f, .4f), 1, .2f});
            Vec3 c = normalize(Vec3{.16f, r.range(-.3f, .3f), 1});
            float da = r.range(.6f, .8f), db = r.range(.52f, .74f), dc = r.range(.46f, .66f);
            for (Vec3& q : m.positions)
                q *= 1.3f /
                     std::max({1.f, std::abs(dot(q, a)) / da, std::abs(dot(q, b)) / db, std::abs(dot(q, c)) / dc});
            arris(m, .8f);
            p.meshes.push_back(std::move(m));
            ids.push_back(out.add_prototype(std::move(p)));
        }
        return ids;
    }

    void planting() {
        std::array<uint32_t, 5> clumps;
        float cured = saturate(.12f + .7f * dormancy());
        for (int i = 0; i < 5; ++i) {
            Prototype p;
            p.name = "Bank sedge";
            p.curves.resize(2);
            for (int j = 0; j < 2; ++j)
                p.curves[j].part = sedge, p.curves[j].material = mat_id(j ? B::DryGrass : B::LiveGrass);
            for (int k = 0; k < 150; ++k) {
                Rng r(seed.child("sedge", i).child("blade", k));
                Vec2 d = r.disk();
                float edge = length(d), h = r.range(.42f, .92f) * (1 - .25f * edge), w = r.range(.0022f, .0046f),
                      tint = r.range(-.9f, .7f), arch = r.range(.35f, 1.1f);
                bool dead = r.chance(cured + .22f * edge);
                Vec3 lean = Vec3{d.x, d.y, 0} * (h * arch) + X * (.07f * h), root = Vec3{d.x, d.y, 0} * .1f - Z * .03f;
                auto at_ = [&](float t) {
                    return root + Z * (h * (t - .42f * arch * edge * t * t * t)) + lean * (t * (.15f + .85f * t));
                };
                p.curves[dead].add_strand({at_(0), at_(.3f), at_(.58f), at_(.82f), at_(1)},
                                          {w, w, w * .85f, w * .5f, .0002f}, tint);
            }
            clumps[i] = out.add_prototype(std::move(p));
        }
        auto clear_ = [&](float x, float y, float gap) {
            return y > head - wall - gap && y < sill + .3f + gap && std::abs(x) < half(std::min(y, sill)) + wall + gap;
        };
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("fringe", i));
            float x = r.range(-7.5f, 7.5f), y = r.range(sill - 2, 21), spin = r.uniform() * kTwoPi,
                  size = r.range(.55f, 1.15f), shade = r.range(.7f, 1.1f), pick = r.uniform();
            int kind = r.range_int(0, 4);
            float z = level(x, y), h = z - stage, clumpy = .5f + 1.3f * gradient_noise(phase + Vec3{x, y, 0} * .9f);
            float want = smoothstep(-.12f, .06f, h) * smoothstep(1.05f, .45f, h) * clumpy * (y < toe + 1 ? .5f : 1.f);
            if (pick > want || clear_(x, y, .15f) || r.chance(.9f * env.burn_severity)) continue;
            InstanceState st;
            st.tint_scale = Vec3{shade * .92f, shade, shade * .8f};
            place(clumps[kind],
                  at({x, y, z}) * Mat4::rotation_z(spin) * Mat4::scale({size, size, size * (1 - .6f * env.snow_load)}),
                  st);
        }
        turf(
            grass, {0, 3}, {19, 19}, 12,
            [&](float x, float y) {
                float h = y > foot ? level(x, y) - stage : 9;
                bool rock = y > sill - 1.6f && y < toe + 1.2f && std::abs(x) < mouth + 1.1f + .16f * (y - sill);
                return clear_(x, y, .06f)
                           ? 0
                           : smoothstep(.45f, 1.1f, h) * (1 - .97f * service(x, y)) * (rock ? .12f : 1.f);
            },
            [&](float x, float y) { return level(x, y); });
        auto ids = stones(chips, 1, B::GravelRoad);
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("screening", i));
            float x = r.range(-17, 17), y = head - 3.4f + r.range(-1.9f, 1.9f), t = r.uniform(),
                  size = .009f + .03f * t * t * t, spin = r.uniform() * kTwoPi, tone = r.range(.5f, 1.3f);
            int kind = r.range_int(0, 5);
            if (!r.chance(service(x, y))) continue;
            InstanceState st;
            st.tint_scale = Vec3(tone);
            place(ids[kind],
                  at({x, y, level(x, y) + .024f}) * Mat4::rotation_z(spin) *
                      Mat4::scale({size, size * .8f, size * .6f}),
                  st);
        }
        // Sticks and reed litter stranded on the sill, the blocks and the riprap by the last storm.
        CurveSet wood;
        wood.name = "Flood wrack";
        wood.type = CurveSet::CurveType::RoundBSpline;
        wood.material = mat_id(B::PonderosaBarkOuter);
        wood.part = litter;
        for (int i = 0; i < 90; ++i) {
            Rng r(seed.child("wrack", i));
            bool edge = i < 38;
            float x = r.range(-mouth, mouth),
                  y = edge ? r.range(sill - .5f, sill - .25f) : r.range(sill + .5f, toe + 2),
                  a = r.range(-.9f, .9f) + (edge ? 0 : 1.1f);
            float l = r.range(.15f, .62f), w = r.range(.004f, .016f), lift = r.range(.0f, .09f),
                  tint = r.range(-.8f, .6f), z = edge ? low + .37f : level(x, y) + .22f;
            if (!edge && z < stage) continue;
            Vec3 p{x, y, z + lift}, u = radial(a) * l;
            wood.add_strand({p, p + u * .5f + Z * (.05f * l), p + u - Z * (.4f * lift)}, {w, w * .8f, w * .4f}, tint);
        }
        out.curves.push_back(std::move(wood));
    }

    void hardware() {
        float ends = throat + wall + .22f, top = crest + .42f, y = head - .5f * wall;
        auto a = group("Pipe guard", zinc, rail);
        a.guard({{-ends, y, top}, {ends, y, top}}, 1.5f, 0, 1.0f, .024f);
        for (float s : sides) {
            Path hi, mid;
            for (int i = 0; i <= 4; ++i) {
                float v = lerpf(head + .1f, head + .62f * (sill - head), i / 4.f), z = parapet(v);
                Vec3 p{s * (half(v) + .5f * wall), v, z};
                a.rod(p, p + Z * 1.02f, .024f);
                a.in(at(p + Z * .006f)).box({}, {.13f, .13f, .012f});
                hi.push_back(p + Z * 1.02f);
                mid.push_back(p + Z * .54f);
            }
            a.pipe(hi, .024f, 0, 10);
            a.pipe(mid, .02f, 0, 8);
        }
        // Enamelled staff gauge on the wingwall, graduated in decimetres.
        float v = sill - 1.1f, x = half(v);
        Vec3 n = normalize(Vec3{-1, .22f, 0});
        auto g = group("Staff gauge", panel, gauge).in(facing({x, v, low + .05f}, n));
        g.box({0, .7f, .012f}, {.11f, 1.4f, .012f}, .002f);
        for (int i = 0; i < 28; ++i)
            g.of(i % 10 ? black : orange)
                .box({i % 2 ? .028f : .015f, .03f + .05f * i, .02f}, {i % 2 ? .035f : .06f, .022f, .004f});
        auto b = group("Outfall marker", zinc, gauge).to(-throat - 1.5f, head - .9f, crest - .02f);
        b.box({0, 0, .75f}, {.05f, .05f, 1.7f});
        b.of(yellow).in(at({0, .032f, 1.38f}) * Mat4::rotation_y(.03f)).box({}, {.5f, .006f, .36f}, .002f);
        b.of(black).box({0, .037f, 1.44f}, {.38f, .004f, .05f});
        b.of(black).box({0, .037f, 1.33f}, {.3f, .004f, .03f});
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stormwater_detention_outfall";
    out.category = "structure.utility";
    Outfall o(out, seed, env, params);
    o.earthworks();
    o.barrels();
    o.headwall();
    o.wings();
    o.cascade();
    o.creek();
    o.channel();
    o.riprap();
    o.planting();
    o.hardware();
    float reach = .5f * o.wide + .6f;
    o.close({{-reach, o.head - 1, o.low}, {reach, o.toe + .6f, o.crest + 1}}, 2400 * (o.run * o.wide * .45 + 22));
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stormwater_detention_outfall", "structure.utility",
                    "Twin box culvert outfall with stepped baffle chute, flared wingwalls, riprap armor and creek",
                    generate)
