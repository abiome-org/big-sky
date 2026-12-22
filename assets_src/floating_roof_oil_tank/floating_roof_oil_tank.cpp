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
using geom_ops::append_mesh;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1.f, 1.f};

Vec3 radial(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Local +Z follows the direction. Local +Y stays as near vertical as it can,
// so local +X runs to the right for somebody looking at the face.
Mat4 facing(Vec3 p, Vec3 n) {
    n = normalize(n);
    Vec3 x = std::abs(n.z) > .999f ? X : normalize(cross(Z, n));
    return Mat4::from_basis(x, cross(n, x), n, p);
}
std::vector<float> spaced(float lo, float hi, int n) {
    std::vector<float> v;
    for (int i = 0; i <= n; i++) v.push_back(lerpf(lo, hi, float(i) / n));
    return v;
}

// Replace each corner by a circular elbow of the given centreline radius.
Path fillet(const Path &p, float bend, int steps = 7) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 a = p[i] - p[i - 1], b = p[i + 1] - p[i];
        float la = length(a), lb = length(b);
        Vec3 u = a / la, v = b / lb;
        float c = clampf(dot(u, v), -1, 1);
        if (c > .9996f) {
            q.push_back(p[i]);
            continue;
        }
        float half = .5f * std::acos(c);
        float cut = std::min(bend * std::tan(half), .49f * std::min(la, lb));
        float r = cut / std::tan(half);
        Vec3 w = normalize(v - u * c), start = p[i] - u * cut;
        for (int k = 0; k <= steps; k++) {
            float t = 2 * half * k / steps;
            q.push_back(start + w * (r * (1 - std::cos(t))) + u * (r * std::sin(t)));
        }
    }
    q.push_back(p.back());
    return q;
}

// Round section along a polyline, with a transported frame and square ends.
Mesh hose(const Path &p, float r, int n, MaterialId mat, PartId part, bool cap = true) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    Vec3 side;
    float run = 0;
    for (size_t j = 0; j < p.size(); j++) {
        Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                           (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
        side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
        Vec3 over = cross(d, side);
        if (j) run += length(p[j] - p[j - 1]);
        for (int i = 0; i <= n; i++) {
            float a = kTwoPi * i / n;
            Vec3 o = side * std::cos(a) + over * std::sin(a);
            uint32_t k = m.positions.size(), up = k + n + 1;
            m.positions.push_back(p[j] + o * r);
            m.normals.push_back(o);
            m.uvs.push_back({a * r, run});
            if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
        }
    }
    for (int end = 0; cap && end < 2; end++) {
        uint32_t ring = end ? uint32_t((p.size() - 1) * (n + 1)) : 0, k = m.positions.size();
        Vec3 d = end ? normalize(p.back() - p[p.size() - 2]) : normalize(p[0] - p[1]);
        for (int i = 0; i < n; i++) {
            m.positions.push_back(m.positions[ring + i]);
            m.normals.push_back(d);
            m.uvs.push_back({});
            if (i > 1) m.indices.insert(m.indices.end(), {k, k + (end ? i - 1 : i), k + (end ? i : i - 1)});
        }
    }
    return m;
}

// Turned section, profile points in (radius, height). Upward runs face out,
// downward runs face the axis. Crisp profiles keep a normal per facet.
Mesh lathe(const std::vector<Vec2> &s, int n, MaterialId mat, PartId part, bool smooth = false, float from = 0,
           float to = kTwoPi) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    auto slope = [&](size_t j) {
        Vec2 d = s[j + 1] - s[j];
        float l = std::max(1e-9f, length(d));
        return Vec2{d.y / l, -d.x / l};
    };
    float run = 0;
    for (size_t j = 0; j + 1 < s.size(); j++) {
        Vec2 low = slope(j), high = low;
        if (smooth && j) low += slope(j - 1);
        if (smooth && j + 2 < s.size()) high += slope(j + 1);
        float step = length(s[j + 1] - s[j]);
        for (int e = 0; e < 2; e++)
            for (int i = 0; i <= n; i++) {
                Vec2 q = s[j + e], w = e ? high : low;
                float a = lerpf(from, to, float(i) / n);
                uint32_t k = m.positions.size(), up = k + n + 1;
                m.positions.push_back(radial(a, q.x, q.y));
                m.normals.push_back(normalize(radial(a, w.x, w.y)));
                m.uvs.push_back({a * std::max(q.x, .01f), run + e * step});
                if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, up + 1, k, up + 1, up});
            }
        run += step;
    }
    return m;
}

struct Skin {
    Vec3 p;
    Vec4 c; // Linear RGB and 850 nm reflectance.
    float wear = 0, damp = 0;
};

// Finely sampled surface carrying its own measured coating reflectance.
// Closed charts share normals across the seam in the first coordinate.
template <class F> Mesh skin(const char *name, MaterialId mat, PartId part, const std::vector<float> &us,
                             const std::vector<float> &vs, bool closed, F surface) {
    Mesh m;
    m.name = name;
    m.default_material = mat;
    m.default_part = part;
    uint32_t n = us.size();
    for (size_t j = 0; j < vs.size(); j++)
        for (uint32_t i = 0; i < n; i++) {
            Skin s = surface(us[i], vs[j]);
            uint32_t k = m.positions.size();
            m.positions.push_back(s.p);
            m.uvs.push_back({us[i], vs[j]});
            m.vertex_albedo.push_back(s.c);
            SurfaceAttrs a;
            a.wear = s.wear;
            a.moisture = s.damp;
            m.attrs.push_back(a);
            if (i + 1 < n && j + 1 < vs.size())
                m.indices.insert(m.indices.end(), {k, k + 1, k + n + 1, k, k + n + 1, k + n});
        }
    geom_ops::compute_normals(m);
    for (size_t j = 0; closed && j < vs.size(); j++) {
        Vec3 &a = m.normals[j * n], &b = m.normals[(j + 1) * n - 1];
        a = b = normalize(a + b);
    }
    geom_ops::compute_tangents(m);
    return m;
}

struct Rig {
    Mesh &mesh;
    MaterialId mat;
    PartId part;
    Mat4 frame{};

    Rig in(const Mat4 &f) const { return {mesh, mat, part, frame * f}; }
    Rig of(MaterialId m) const { return {mesh, m, part, frame}; }
    Rig as(PartId p) const { return {mesh, mat, p, frame}; }
    void add(const Mesh &m, float tint = 0) const { append_mesh(mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0, float tint = 0) const {
        in(Mat4::translation(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(float r0, float r1, float lo, float hi, int n = 24, float tint = 0) const {
        in(at(0, 0, lo)).add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 8) const { in(facing(a, b - a)).drum(r, r, 0, length(b - a), n); }
    Mat4 span(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a), v = cross(up, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        return Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f);
    }
    void bar(Vec3 a, Vec3 b, float w, float h, float bevel = 0) const {
        in(span(a, b)).box({}, {length(b - a), w, h}, bevel);
    }
    // Rolled wide-flange section. The web lies in the plane of the up vector.
    void wide(Vec3 a, Vec3 b, float depth, float flange, float web, float t, Vec3 up = Z) const {
        auto s = in(span(a, b, up));
        float l = length(b - a);
        s.box({}, {l, web, depth - 2 * t});
        for (float e : ends) s.box({0, 0, e * (depth - t) * .5f}, {l, flange, t}, t * .18f);
    }
    void turn(const std::vector<Vec2> &s, int n, bool smooth = false, float a = 0, float b = kTwoPi) const {
        add(lathe(s, n, mat, part, smooth, a, b));
    }
    void hoop(float r, float z, float thick, int n = 48, int sides = 8, float a = 0, float b = kTwoPi) const {
        std::vector<Vec2> s;
        for (int i = 0; i <= sides; i++) {
            float t = kTwoPi * i / sides;
            s.push_back({r + thick * std::cos(t), z + thick * std::sin(t)});
        }
        turn(s, n, true, a, b);
    }
    void pipe(const Path &p, float r, float bend = 0, int n = 16) const {
        add(hose(bend > 0 ? fillet(p, bend) : p, r, n, mat, part));
    }
};

// Shared shop practice: coatings, stock fittings and the ground they stand on.
struct Yard {
    AssetGeometry &out;
    Seed seed;
    EnvState env;
    const AssetParams &params;
    float wear = saturate(.55f * env.weathering + .45f * env.age * env.weathering + .12f * env.age);
    std::deque<Mesh> shop; // Stable addresses while assemblies are in progress.
    std::map<std::string, uint32_t> stock;
    std::vector<InstanceGroup> placed;

    Yard(AssetGeometry &a, Seed s, const EnvState &e, const AssetParams &p) : out(a), seed(s), env(e), params(p) {}

    MaterialId finish(const char *name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough + .1f * wear;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.anisotropy = metal > .5f ? .3f : 0;
        m.coat_weight = coat * (1 - .7f * wear);
        m.coat_roughness = .22f;
        m.thermal_emissivity = metal > .5f ? .28f : .9f;
        m.weathering_tint = metal > .5f ? Vec3{.13f, .105f, .08f} : Vec3{.105f, .066f, .04f};
        return out.custom_materials.register_material(m);
    }
    // Moss colonises cast concrete only where the site stays wet.
    MaterialId cured() {
        auto m = out.custom_materials.get(mat_id(env.moisture > .6f ? B::WeatheredConcrete : B::CastConcrete));
        m.name = "plant_concrete";
        if (env.moisture <= .6f) m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_strength = .16f;
        m.weathering_tint = {.1f, .088f, .07f};
        return out.custom_materials.register_material(m);
    }
    MaterialId concrete = cured(), rust = mat_id(B::RustedSteel);
    MaterialId zinc = finish("hot_dip_zinc", {.33f, .35f, .365f}, .27f, .42f, .82f);
    MaterialId steel = finish("mill_steel", {.105f, .103f, .1f}, .14f, .5f, .62f);
    MaterialId yellow = finish("safety_yellow", {.68f, .37f, .022f}, .56f, .46f, 0, .2f);
    MaterialId black = finish("black_enamel", {.021f, .021f, .022f}, .034f, .5f);
    MaterialId red = finish("fire_red", {.36f, .028f, .02f}, .42f, .46f, 0, .2f);
    PartId stone = out.register_part("Crushed aggregate", "ground.gravel");
    PartId weed = out.register_part("Volunteer grasses", "vegetation.grass");

    Rig group(const char *name, MaterialId mat, PartId part) {
        auto &m = shop.emplace_back();
        m.name = name;
        return {m, mat, part};
    }
    void place(uint32_t id, const Mat4 &xf, const InstanceState &st = {}) {
        if (placed.size() <= id) placed.resize(id + 1);
        placed[id].prototype_index = id;
        placed[id].add(xf, st);
    }
    // Build a stock item the first time it is asked for.
    template <class F> uint32_t item(const std::string &key, F make) {
        auto it = stock.find(key);
        if (it != stock.end()) return it->second;
        Prototype p;
        p.name = key;
        p.meshes.emplace_back().name = key;
        make(p);
        for (auto &m : p.meshes) trim(m);
        uint32_t id = out.add_prototype(std::move(p));
        stock[key] = id;
        return id;
    }
    static void trim(Mesh &m) {
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.vertex_albedo.shrink_to_fit();
    }
    InstanceState touch(Vec3 p, PartId part, float spread = .18f) const {
        InstanceState st;
        float tone = value_noise(p * 13.7f + Vec3(3.1f));
        st.part_override = part;
        st.tint_scale = Vec3(1 - spread * wear * 2 * tone);
        st.nir_scale = st.tint_scale.x;
        st.weathering = wear * (.2f + .5f * tone);
        return st;
    }

    // Coating failure resolved finely on top of a painted surface. The callback
    // samples that surface at (across, up) in metres from the first break.
    template <class F> void blemish(MaterialId mat, PartId part, float size, Seed key, F under) {
        Rng r(key);
        Vec3 shift = r.unit_sphere() * 43;
        float run = size * r.range(1.1f, 4.2f), wide = size * r.range(.7f, 1.5f);
        shop.push_back(
            skin("Coating break", mat, part, spaced(-1.5f * wide, 1.5f * wide, 27), spaced(-run, size, 29), false,
                 [&](float x, float y) {
                     Skin s = under(x, y);
                     Vec3 q = Vec3{x, y, 0} / size + shift;
                     float rough = fbm(q * 1.7f, 4), spot = length(Vec2{x / wide, y / size});
                     float scab = smoothstep(.08f, -.06f, spot - .5f + .75f * rough);
                     float speck = smoothstep(.27f, .36f, fbm(q * 3.1f, 3)) * smoothstep(1, .55f, spot);
                     float tail =
                         y < 0 ? smoothstep(-.02f, .3f, gradient_noise({q.x * 4.2f, q.y * .16f, q.z}) + .25f * rough) *
                                     smoothstep(-run, 0, y) * smoothstep(1.1f, .35f, std::abs(x) / wide)
                               : 0;
                     float edge = smoothstep(1.5f, 1.2f, std::abs(x) / wide) * smoothstep(size, .8f * size, y);
                     Vec3 c = s.c.xyz();
                     c = lerp(c, {.27f, .13f, .06f}, saturate(tail * .62f * edge));
                     Vec3 iron = lerp(Vec3{.2f, .078f, .03f}, {.075f, .036f, .021f}, smoothstep(-.1f, .25f, rough));
                     c = lerp(c, iron, saturate(std::max(scab, speck) * edge));
                     s.c = Vec4(c, lerpf(s.c.w, .19f, saturate(std::max(scab, tail * .5f) * edge)));
                     return s;
                 }));
    }

    // Hex nut on a stud with a flat washer, sized by thread diameter.
    void bolt(const Rig &a, Vec3 p, Vec3 n, float d = .024f) {
        uint32_t id = item("Stud and hex nut", [&](Prototype &q) {
            Rig r{q.meshes[0], zinc, a.part};
            r.drum(1.05f, 1.05f, -.1f, .14f, 12);
            r.drum(.92f, .92f, .14f, .86f, 6);
            r.drum(.5f, .46f, .86f, 1.5f, 8);
        });
        Mat4 xf = a.frame * facing(p, n) * Mat4::scale(d);
        Vec3 w = a.frame.transform_point(p);
        InstanceState st = touch(w, a.part, .3f);
        if (value_noise(w * 29) < .62f * wear) st.material_override = rust;
        place(id, xf, st);
    }

    // Pair of weld-neck flanges clamping a gasket, normal to the run.
    void flange(const Rig &a, Vec3 p, Vec3 dir, float r) {
        int mm = std::lround(r * 1000);
        uint32_t id = item(
            "Flange " + std::to_string(mm) + (a.mat == zinc ? "" : "/" + std::to_string(a.mat)), [&](Prototype &q) {
                Rig f{q.meshes[0], a.mat, a.part};
                float o = r + .035f + .32f * r, t = .016f + .085f * r;
                for (float e : ends) {
                    auto s = f.in(e > 0 ? Mat4{} : Mat4::rotation_x(kPi));
                    s.turn({{r * .4f, .003f}, {o, .003f}, {o, t}, {r * 1.22f, t}, {r * 1.01f, t * 2.4f}}, 32);
                }
                f.of(steel).drum(r * 1.15f, r * 1.15f, -.004f, .004f, 24);
                int n = std::clamp(4 * int(std::lround(r * 11 + 1)), 8, 24);
                float bolt = clampf(.05f * r + .009f, .01f, .026f);
                for (int i = 0; i < n; i++) {
                    Vec3 c = radial((i + .5f) * kTwoPi / n, .5f * (o + r * 1.2f));
                    f.of(steel).rod(c - Z * (t + bolt * 1.9f), c + Z * (t + bolt * 1.9f), bolt * .5f, 6);
                    for (float e : ends) f.of(steel).rod(c + Z * (e * t), c + Z * (e * (t + bolt)), bolt * .95f, 6);
                }
            });
        Vec3 w = a.frame.transform_point(p);
        InstanceState st = touch(w, a.part, .25f);
        place(id, a.frame * facing(p, dir), st);
    }

    // Rising-stem gate valve. The local X axis is the bore and Z the stem.
    void valve(const Rig &a, const Mat4 &xf, float r, MaterialId body) {
        int mm = std::lround(r * 1000);
        uint32_t id = item("Gate valve " + std::to_string(mm) + "/" + std::to_string(body), [&](Prototype &q) {
            Rig v{q.meshes[0], body, a.part};
            auto bore = v.in(Mat4::rotation_y(kHalfPi));
            float l = .19f + 1.05f * r, o = 1.32f * r + .035f, t = .016f + .085f * r;
            bore.turn({{r, -l}, {r * 1.02f, -.5f * l}, {r * 1.25f, 0}, {r * 1.02f, .5f * l}, {r, l}}, 24, true);
            for (float e : ends) {
                auto f = bore.in(at(0, 0, e * (l - t * .5f)));
                f.drum(o, o, -t * .5f, t * .5f, 28);
                for (int i = 0; i < 8; i++) {
                    Vec3 c = radial((i + .5f) * kTwoPi / 8, .5f * (o + r * 1.12f));
                    f.of(steel).rod(c - Z * t, c + Z * t, .012f + .03f * r, 6);
                }
            }
            float h = 1.55f * r + .05f;
            v.box({0, 0, .6f * h}, {1.1f * r, 1.75f * r, 1.2f * h}, .2f * r);
            v.drum(r * 1.12f + .02f, r * 1.12f + .02f, 1.2f * h, 1.2f * h + t, 24);
            v.drum(r * 1.12f + .02f, r * 1.12f + .02f, 1.2f * h + t + .004f, 1.2f * h + 2 * t, 24);
            float top = 1.2f * h + 2 * t, yoke = top + 1.5f * r + .12f;
            v.drum(.62f * r, .26f * r, top, top + .5f * r, 20);
            for (float e : ends)
                v.bar({0, e * .5f * r, top}, {0, e * .16f * r, yoke}, .16f * r + .01f, .12f * r + .008f, .004f);
            v.drum(.27f * r, .27f * r, yoke - .02f, yoke + .05f, 16);
            v.of(zinc).rod({0, 0, top}, {0, 0, yoke + 1.7f * r + .1f}, .055f * r + .008f, 8);
            float w = .9f * r + .1f;
            v.of(steel).hoop(w, yoke + .06f, .011f + .02f * r, 28, 6);
            for (int i = 0; i < 5; i++)
                v.of(steel).rod(Z * (yoke + .05f), radial(i * kTwoPi / 5, w, yoke + .06f), .008f + .014f * r, 6);
        });
        InstanceState st = touch((a.frame * xf).transform_point({}), a.part);
        place(id, a.frame * xf, st);
    }

    // Tubular guardrail following a walking surface: top, knee and toe.
    void rail(const Rig &a, const Path &p, float h = 1.07f, bool toe = true, float pitch = 1.3f) {
        for (float z : {h, h * .53f}) {
            Path q;
            for (Vec3 v : p) q.push_back(v + Z * z);
            a.pipe(q, z == h ? .0225f : .0185f, 0, 8);
        }
        float run = 0, total = 0;
        for (size_t i = 1; i < p.size(); i++) total += length(p[i] - p[i - 1]);
        int n = std::max(1, int(std::ceil(total / pitch)));
        size_t i = 1;
        float done = 0;
        for (int k = 0; k <= n; k++) {
            float s = total * k / n;
            while (i + 1 < p.size() && done + length(p[i] - p[i - 1]) < s) done += length(p[i] - p[i - 1]), i++;
            run = clampf((s - done) / length(p[i] - p[i - 1]), 0, 1);
            Vec3 foot = lerp(p[i - 1], p[i], run);
            a.rod(foot - Z * .05f, foot + Z * h, .021f, 8);
        }
        for (size_t j = 1; toe && j < p.size(); j++) a.bar(p[j - 1] + Z * .055f, p[j] + Z * .055f, .006f, .1f);
    }

    // Serrated bar grating, one metre square and scaled to the bay.
    void grate(const Rig &a, const Mat4 &xf, float w, float l) {
        uint32_t id = item("Bar grating", [&](Prototype &q) {
            Rig g{q.meshes[0], a.mat, a.part};
            for (int i = 0; i <= 25; i++) g.box({i / 25.f - .5f, 0, -.016f}, {.006f, 1, .032f});
            for (int i = 0; i < 10; i++) g.box({0, i / 10.f - .45f, -.004f}, {1, .007f, .007f});
        });
        InstanceState st = touch((a.frame * xf).transform_point({}), a.part);
        place(id, a.frame * xf * Mat4::scale({w, l, 1}), st);
    }

    // Quarried stone breaks along flat faces, so every facet keeps its own normal.
    Mesh crushed(Seed key, Vec3 radii, int detail) const {
        RockOptions o;
        o.subdivisions = detail;
        o.fracture_planes = 7;
        o.fracture_strength = .42f;
        o.part = stone;
        Mesh a = geom_ops::make_displaced_rock(key, radii, o), m;
        m.default_material = Rng(key).chance(.55f) ? mat_id(B::GravelRoad) : mat_id(B::SierraGranite);
        m.default_part = stone;
        for (uint32_t i : a.indices) {
            m.indices.push_back(m.positions.size());
            m.positions.push_back(a.positions[i]);
        }
        return m;
    }
    InstanceState quarry(Rng &r) const {
        InstanceState st;
        st.tint_scale = Vec3(r.range(1.05f, 1.95f));
        st.nir_scale = st.tint_scale.x;
        return st;
    }

    // Loose stones for slopes and margins. The callback may refuse a position.
    template <class F> void strew(const char *tag, int n, float coarse, F where) {
        std::array<uint32_t, 4> rock;
        for (int i = 0; i < 4; i++)
            rock[i] = item("Crushed stone " + std::to_string(i),
                           [&](Prototype &q) { q.meshes[0] = crushed(seed.child("stone", i), Vec3(1), 1); });
        for (int i = 0; i < n; i++) {
            Rng r(seed.child(tag, i));
            Vec3 p;
            if (!where(r, p)) continue;
            float size = coarse * (.32f + std::pow(r.uniform(), 2.4f)), yaw = r.uniform() * kTwoPi;
            float flat = r.range(.55f, .95f), wide = r.range(.6f, 1.f);
            InstanceState st = quarry(r);
            place(rock[r.range_int(0, 3)],
                  Mat4::translation(p + Z * (size * .2f)) * Mat4::rotation_z(yaw) *
                      Mat4::scale({size, size * wide, size * flat}),
                  st);
        }
    }

    // Drifts of screenings about half a metre across. The callback proposes a
    // position and may tilt the drift onto a bank.
    template <class F> void carpet(const char *tag, int n, F where) {
        std::array<uint32_t, 5> drift;
        for (int i = 0; i < 5; i++)
            drift[i] = item("Stone drift " + std::to_string(i), [&](Prototype &q) {
                for (int k = 0; k < 46; k++) {
                    Rng r(seed.child("chip", i * 61 + k));
                    Vec2 d = r.disk();
                    float size = .008f + .021f * std::pow(r.uniform(), 2.f), yaw = r.uniform() * kTwoPi;
                    float tone = r.range(-.9f, .9f), wide = r.range(.6f, 1.f), flat = r.range(.5f, .9f);
                    append_mesh(q.meshes[0],
                                crushed(seed.child("grit", i * 61 + k), {size, size * wide, size * flat}, 0),
                                at(d.x * .3f, d.y * .3f, size * .25f) * Mat4::rotation_z(yaw), tone);
                }
            });
        for (int i = 0; i < n; i++) {
            Rng r(seed.child(tag, i));
            Vec3 p, up = Z;
            if (!where(r, p, up)) continue;
            float yaw = r.uniform() * kTwoPi, s = r.range(.75f, 1.35f);
            InstanceState st = quarry(r);
            place(drift[r.range_int(0, 4)], facing(p, up) * Mat4::rotation_z(yaw) * Mat4::scale(s), st);
        }
    }
    template <class F> void sprout(const char *tag, int n, F where) {
        float green = saturate(1.25f - 3.2f * std::abs(env.season - .36f)) * (.35f + .65f * env.moisture) + .1f;
        std::array<uint32_t, 4> tuft;
        for (int i = 0; i < 4; i++)
            tuft[i] = item("Grass clump " + std::to_string(i), [&](Prototype &q) {
                q.meshes.clear();
                q.curves.resize(2);
                for (int k = 0; k < 2; k++) {
                    q.curves[k].part = weed;
                    q.curves[k].material = mat_id(k ? B::LiveGrass : B::DryGrass);
                }
                for (int k = 0; k < 64; k++) {
                    Rng r(seed.child("blade", i * 97 + k));
                    Vec2 d = r.disk();
                    float h = r.range(.14f, .42f), w = r.range(.0016f, .0036f);
                    float lean = r.range(.35f, .9f), tint = r.range(-.8f, .7f);
                    Vec3 out{d.x, d.y, 0}, root = out * .07f - Z * .02f;
                    Vec3 tip = root + (out * lean + Z * (1 - .5f * length_sq(out))) * h;
                    Vec3 knee = lerp(root, tip, .5f) + Z * (.13f * h);
                    q.curves[r.chance(green)].add_strand({root, knee, tip}, {w, w * .8f, .0002f}, tint);
                }
            });
        for (int i = 0; i < n; i++) {
            Rng r(seed.child(tag, i));
            Vec3 p;
            if (r.uniform() < env.burn_severity * 1.1f || !where(r, p)) continue;
            float s = r.range(.45f, 1.25f), yaw = r.uniform() * kTwoPi;
            place(tuft[r.range_int(0, 3)],
                  Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({s, s, s * (1 - .6f * env.snow_load)}));
        }
    }

    // Graded, trafficked stone surfacing. The callback adds local stains,
    // returned as (tone, oil), and the margin feathers below natural grade.
    template <class F> void ground(Vec3 mid, Vec2 half, float cell, F stains) {
        Vec3 shift = Rng(seed.child("grade")).unit_sphere() * 23;
        auto surfacing = out.custom_materials.get(mat_id(B::GravelRoad));
        surfacing.name = "compacted_yard_stone";
        surfacing.bump_strength = .6f;
        surfacing.roughness = .97f;
        surfacing.ior = 1.28f; // Dust scatters what the bare mineral would glint.
        auto mat = out.custom_materials.register_material(surfacing);
        auto us = spaced(-half.x, half.x, std::max(2, int(2 * half.x / cell)));
        auto vs = spaced(-half.y, half.y, std::max(2, int(2 * half.y / cell)));
        shop.push_back(skin("Graded stone surfacing", mat, stone, us, vs, false, [&](float u, float v) {
            Vec3 p = mid + Vec3{u, v, 0}, q = p + shift;
            float broad = fbm(q * .3f, 3), fine = fbm(q * 1.7f, 4), grit = gradient_noise(q * 9);
            float edge = std::min(half.x - std::abs(u), half.y - std::abs(v)) + .55f * fine;
            Vec2 s = stains(p);
            float tone = (1 + .34f * broad + .42f * fine + .26f * grit) * s.x;
            float oil = saturate(s.y * (1 + .8f * fine)),
                  damp = std::max(0.f, env.moisture - .3f) * smoothstep(.05f, -.3f, broad);
            Vec3 c = lerp(Vec3{.215f, .193f, .16f}, {.14f, .11f, .078f}, smoothstep(-.2f, .3f, broad + .5f * fine));
            Vec4 a{lerp(c * tone, {.03f, .026f, .022f}, oil), lerpf(.235f * tone, .04f, oil)};
            p.z = .02f + .018f * broad + .012f * grit - .34f * smoothstep(.5f, -.05f, edge) +
                  env.snow_load * (.06f + .05f * broad);
            return Skin{p, a, 0, .5f * damp + .3f * oil};
        }));
    }

    // Level the footprint and leave the surrounding ground undisturbed.
    void site(Vec3 mid, Vec2 half, float height, float patch) {
        CutoutVolume pad;
        pad.center = mid;
        pad.half_extents = {half.x, half.y, 1};
        pad.target_z = -.03f;
        pad.blend_width = 4;
        out.cutouts.push_back(pad);
        auto &t = out.terrain_hint;
        t.patch_radius = patch;
        t.slope_deg = 1.2f;
        t.relief_amplitude = .5f;
        t.ground_material = t.accent_material = mat_id(B::SierraSoil);
        t.accent_radius = 18;
        t.grass_density = 1.6f * (1 - .95f * env.burn_severity);
        t.preferred_camera_dist = 2 * std::max(half.x, half.y);
        t.preferred_target_z = height * .5f;
    }

    // Stencilled lettering laid on a surface through (across, up) -> point.
    template <class F> void letter(const Rig &a, const std::string &text, float h, F onto) {
        static const std::map<char, std::vector<std::vector<Vec2>>> font = {
            {'0',
             {{{.15f, 0},
               {.8f, 0},
               {.95f, .2f},
               {.95f, 1.4f},
               {.8f, 1.6f},
               {.15f, 1.6f},
               {0, 1.4f},
               {0, .2f},
               {.15f, 0}}}},
            {'1', {{{.2f, 1.28f}, {.5f, 1.6f}, {.5f, 0}}}},
            {'2', {{{0, 1.3f}, {.2f, 1.6f}, {.75f, 1.6f}, {.95f, 1.35f}, {.95f, 1}, {0, 0}, {.95f, 0}}}},
            {'3', {{{0, 1.6f}, {.9f, 1.6f}, {.42f, .95f}, {.75f, .95f}, {.95f, .7f}, {.95f, .25f}, {.75f, 0}, {0, 0}}}},
            {'4', {{{.7f, 0}, {.7f, 1.6f}, {0, .45f}, {.98f, .45f}}}},
            {'5',
             {{{.9f, 1.6f}, {.05f, 1.6f}, {.05f, .92f}, {.7f, .92f}, {.95f, .7f}, {.95f, .22f}, {.7f, 0}, {0, 0}}}},
            {'6',
             {{{.85f, 1.6f},
               {.25f, 1.6f},
               {0, 1.3f},
               {0, .2f},
               {.2f, 0},
               {.75f, 0},
               {.95f, .2f},
               {.95f, .65f},
               {.75f, .88f},
               {0, .88f}}}},
            {'7', {{{0, 1.6f}, {.95f, 1.6f}, {.35f, 0}}}},
            {'8',
             {{{.2f, .88f},
               {0, 1.08f},
               {0, 1.4f},
               {.2f, 1.6f},
               {.75f, 1.6f},
               {.95f, 1.4f},
               {.95f, 1.08f},
               {.75f, .88f},
               {.2f, .88f},
               {0, .65f},
               {0, .2f},
               {.2f, 0},
               {.75f, 0},
               {.95f, .2f},
               {.95f, .65f},
               {.75f, .88f}}}},
            {'9',
             {{{.1f, 0},
               {.7f, 0},
               {.95f, .3f},
               {.95f, 1.4f},
               {.75f, 1.6f},
               {.2f, 1.6f},
               {0, 1.4f},
               {0, .95f},
               {.2f, .72f},
               {.95f, .72f}}}},
            {'T', {{{0, 1.6f}, {1, 1.6f}}, {{.5f, 1.6f}, {.5f, 0}}}},
            {'-', {{{.2f, .8f}, {.75f, .8f}}}}};
        float unit = h / 1.6f, pen = .135f * h, start = -.5f * (text.size() * 1.42f - .45f);
        Mesh m;
        m.default_material = a.mat;
        m.default_part = a.part;
        for (size_t i = 0; i < text.size(); i++) {
            auto it = font.find(text[i]);
            if (it == font.end()) continue;
            for (auto &stroke : it->second) {
                size_t last = stroke.size() - 1;
                auto heading = [&](size_t k) {
                    return (stroke[k + 1] - stroke[k]) / length(stroke[k + 1] - stroke[k]);
                };
                for (size_t k = 0; k < last; k++) {
                    // Mitre open corners so neighbouring strokes share an edge. Acute ones simply overlap.
                    auto edge = [&](size_t at, Vec2 d) {
                        Vec2 before = at ? heading(at - 1) : d, after = at < last ? heading(at) : d;
                        if (dot(before, after) < 0) return Vec2{-d.y, d.x} * (pen * .5f);
                        Vec2 n{-before.y - after.y, before.x + after.x};
                        return n * (pen * .5f / std::max(.45f, 1 + dot(before, after)));
                    };
                    Vec2 d = heading(k), o{start + 1.42f * i, 0};
                    Vec2 p = (stroke[k] + o) * unit, q = (stroke[k + 1] + o) * unit;
                    Vec2 u = edge(k, d), v = edge(k + 1, d);
                    int n = std::max(1, int(length(q - p) / .1f));
                    for (int j = 0; j <= n; j++) {
                        float t = float(j) / n;
                        Vec2 c = p + (q - p) * t, w = u + (v - u) * t;
                        uint32_t b = m.positions.size();
                        m.positions.push_back(onto(c.x - w.x, c.y - w.y));
                        m.positions.push_back(onto(c.x + w.x, c.y + w.y));
                        if (j < n) m.indices.insert(m.indices.end(), {b, b + 2, b + 3, b, b + 3, b + 1});
                    }
                }
            }
        }
        a.add(m);
    }

    // Bake occlusion, then add the soiling that depends on where things stand.
    void deliver(double mass) {
        for (auto &m : shop)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        for (auto &g : placed)
            if (g.count()) out.instances.push_back(std::move(g));
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        geom_ops::populate_surface_attrs(out, bake);
        for (auto &m : out.meshes) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                auto &a = m.attrs[i];
                float splash = smoothstep(.7f, 0, m.positions[i].z);
                a.wear = saturate(a.wear + wear * (.12f + .3f * splash + .35f * (1 - a.ao)));
                a.moisture = saturate(a.moisture + std::max(0.f, env.moisture - .3f) * .5f * splash);
            }
            trim(m);
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }
};

struct Tank : Yard {
    float r = clampf(params.get_float("diameter", 22), 12, 60) * .5f;
    float h = clampf(params.get_float("height", 13), 8, 20);
    float fill = clampf(params.get_float("fill", .66f), .12f, .95f);
    float berm = clampf(params.get_float("berm_height", 1.15f), .4f, 2.4f);
    float foot = .3f;
    float roof = foot + 1.2f + fill * (h - foot - 2.3f); // Top of the pontoon.
    float girder = h - 1.07f, bund = r + 4.4f;
    int courses = std::max(3, int(std::lround((h - foot) / 2.54f)));
    int plates = std::max(5, int(std::lround(kTwoPi *r / 9.1f)));
    float course = (h - foot) / courses;

    PartId ring = out.register_part("Concrete ringwall", "tank.foundation");
    PartId wall = out.register_part("Welded shell courses", "tank.shell");
    PartId deck = out.register_part("Floating roof pontoon and deck", "tank.roof");
    PartId seal = out.register_part("Rim seal and foam dam", "tank.seal");
    PartId stiff = out.register_part("Wind girders", "tank.stiffener");
    PartId stair = out.register_part("Spiral stair and gauger platform", "structure.stair");
    PartId climb = out.register_part("Rolling ladder and track", "structure.ladder");
    PartId line = out.register_part("Nozzles and transfer lines", "industrial.pipe");
    PartId foam = out.register_part("Foam chambers and risers", "industrial.fire_protection");
    PartId sign = out.register_part("Tank number and hazard diamond", "industrial.sign");
    PartId dike = out.register_part("Containment berm", "ground.berm");

    Vec3 tone = coating();
    MaterialId paint = finish("tank_enamel", tone, luminance(tone) * 1.02f, .43f, 0, .22f);
    MaterialId primer = finish("deck_epoxy", {.4f, .4f, .385f}, .42f, .58f);
    MaterialId rubber = finish("seal_fabric", {.026f, .025f, .024f}, .04f, .8f);
    MaterialId blue = finish("placard_blue", {.02f, .07f, .3f}, .25f, .4f);
    MaterialId white = finish("placard_white", {.68f, .68f, .66f}, .66f, .42f);

    using Yard::Yard;

    Vec3 coating() const {
        auto name = params.get_string("color", "white");
        Vec3 c = name == "buff"    ? Vec3{.47f, .39f, .26f}
                 : name == "green" ? Vec3{.17f, .25f, .17f}
                                   : Vec3{.61f, .6f, .56f};
        return clamp(
            {params.get_float("paint_r", c.x), params.get_float("paint_g", c.y), params.get_float("paint_b", c.z)}, 0,
            .85f);
    }
    Mat4 onshell(float a, float z, float gap = 0) const { return facing(radial(a, r + gap, z), radial(a)); }

    // Coating breakdown on the outside of the shell: chalked runs below the
    // girders, oxide at the weld seams and a dirty splash zone.
    Skin exterior(float a, float z) const {
        Vec3 shift{float(seed.value % 977), 5, 0};
        float s = a * r, t = (z - foot) / course;
        int row = std::clamp(int(t), 0, courses - 1);
        float panel = a / kTwoPi * plates + row * .37f;
        float cell = std::floor(panel), across = panel - cell, up = t - row;
        float shade = value_noise(Vec3{std::fmod(cell, float(plates)) * 3.1f, row * 7.3f, 2} + shift) - .5f;
        // Weld shrinkage draws the seams in and leaves the plates faintly bowed.
        float bow = .009f * std::sin(kPi * up) * std::sin(kPi * across) * (1 + shade) - .003f;
        float buckle = env.wind_damage * smoothstep(.5f, 1, std::sin((a - 3.6f) * 1.4f)) * (a > 3 && a < 5.5f) *
                       smoothstep(foot, h * .55f, z) * smoothstep(girder, girder - 2.2f, z);
        bow -= buckle * (.22f + .16f * std::sin(a * 19));
        float runs = gradient_noise(Vec3{s * 2.4f, z * .13f, 1} + shift) +
                     .7f * gradient_noise(Vec3{s * 6.5f, z * .3f, 4} + shift);
        float below = std::exp(-std::max(0.f, girder - z) * .42f);
        float seam = std::max(smoothstep(.05f, .004f, std::min(up, 1 - up)),
                              smoothstep(.022f, .002f, std::min(across, 1 - across)));
        float patch = fbm(Vec3{s * .9f, z * .8f, 9} + shift, 4);
        float grime = saturate(
            wear * (.16f + .8f * std::max(0.f, runs) * (.35f + below) + .3f * seam * smoothstep(.02f, .3f, patch)));
        float oxide = saturate(wear * .55f *
                               (smoothstep(.27f, .42f, patch + .1f * seam + .06f * runs) * .8f +
                                seam * smoothstep(.05f, .4f, patch + .3f * runs)));
        // Oxide bleeding from the underside of each girder bracket.
        float bracket = a * 60 / kTwoPi, k = std::round(bracket);
        float lot = value_noise(Vec3{k * 5.3f, 8, 8} + shift);
        float drop = (girder - .4f - z) / (.4f + 4.2f * lot * lot);
        if (drop > 0 && drop < 1)
            oxide = std::max(oxide,
                             wear * lot * (1 - drop) * smoothstep(.07f, .01f, std::abs(bracket - k) * kTwoPi * r / 60));
        float splash = smoothstep(foot + .75f + .35f * runs, foot, z) * (.25f + .5f * wear);
        Vec3 c = tone * (1 + .09f * shade + .03f * runs);
        c = lerp(c, c * Vec3{.64f, .58f, .49f}, grime);
        c = lerp(c, {.155f, .066f, .03f}, oxide);
        c = lerp(c, {.17f, .14f, .1f}, splash);
        float soot = env.burn_severity * smoothstep(h * .2f, h, z + 3 * patch);
        c = lerp(c, {.024f, .022f, .02f}, saturate(soot * 1.3f));
        return {radial(a, r + bow, z), Vec4(c, luminance(c) * 1.04f + .03f * oxide), .25f * grime, 0};
    }

    void shell() {
        auto base = group("Ringwall", concrete, ring);
        base.turn({{r + .42f, -.8f}, {r + .42f, foot - .07f}, {r + .37f, foot - .02f}, {r - .1f, foot - .015f}}, 160);
        base.of(rust).turn({{r + .075f, foot - .016f}, {r + .075f, foot}, {r, foot}}, 160);
        for (int i = 0; i < 24; i++) // Telltale drain slots through the ringwall.
            base.of(black)
                .in(facing(radial((i + .5f) * kTwoPi / 24, r + .421f, .1f), radial((i + .5f) * kTwoPi / 24)))
                .drum(.03f, .03f, -.02f, .003f, 10);

        shop.push_back(skin("Painted shell", paint, wall, spaced(0, kTwoPi, 780), spaced(foot, h, 56), true,
                            [&](float a, float z) { return exterior(a, z); }));
        Vec3 shift{2, float(seed.value % 811), 3};
        shop.push_back(skin("Wetted inner shell", paint, wall, spaced(kTwoPi, 0, 520), spaced(roof - .6f, h, 34), true,
                            [&](float a, float z) {
                                float s = a * r;
                                float run = gradient_noise(Vec3{s * 1.9f, z * .16f, 2} + shift) +
                                            .5f * gradient_noise(Vec3{s * 6, z * .4f, 7} + shift);
                                float ledge = gradient_noise(Vec3{s * .06f, z * 3.1f, 4} + shift);
                                float film = saturate(.44f + .7f * run + .5f * ledge - .18f * (z - roof));
                                Vec3 c = lerp(Vec3{.4f, .375f, .325f}, {.1f, .062f, .038f}, film);
                                c = lerp(c, {.19f, .083f, .04f}, saturate(1.3f * run + .4f * wear) * .7f);
                                c = lerp(c, {.03f, .024f, .02f}, smoothstep(.9f, 0, z - roof) * .75f);
                                return Skin{radial(a, r - .02f, z), Vec4(c, luminance(c) * 1.2f), .2f, 0};
                            }));

        for (int i = 0; i < int(105 * wear); i++) {
            Rng q(seed.child("break", i));
            float a = q.uniform() * kTwoPi, size = .08f + .42f * std::pow(q.uniform(), 2.2f);
            int seam = q.range_int(1, courses);
            float z = std::min(girder - .3f, foot + seam * course + q.range(-.12f, .05f));
            if (q.chance(.35f))
                a = (std::floor(a / kTwoPi * plates) - (seam - 1) * .37f) * kTwoPi / plates, z -= q.range(.2f, 2.f);
            blemish(paint, wall, size, seed.child("scab", i), [&](float x, float y) {
                float b = a + x / r;
                Skin s = exterior(b - kTwoPi * std::floor(b / kTwoPi), std::max(foot + .02f, z + y));
                s.p += radial(a) * .0022f;
                return s;
            });
        }
        auto weld = group("Weld reinforcement", paint, wall);
        for (int j = 1; j < courses; j++) weld.hoop(r - .001f, foot + j * course, .007f, 240, 5);
        for (int j = 0; j < courses; j++)
            for (int i = 0; i < plates; i++) {
                float a = (i - j * .37f) * kTwoPi / plates;
                weld.rod(radial(a, r - .001f, foot + j * course), radial(a, r - .001f, foot + (j + 1) * course), .007f,
                         5);
            }
        weld.turn({{r, h - .08f},
                   {r + .085f, h - .08f},
                   {r + .085f, h - .07f},
                   {r + .012f, h - .07f},
                   {r + .012f, h + .008f},
                   {r - .03f, h + .008f},
                   {r - .03f, h - .08f}},
                  200);
    }

    void girders() {
        auto g = group("Wind girders and brackets", paint, stiff);
        auto shelf = [&](float z, float w) {
            g.turn({{r, z - .012f}, {r + w, z - .012f}, {r + w, z}, {r, z}}, 200);
            g.turn({{r + w - .008f, z - .15f},
                    {r + w, z - .15f},
                    {r + w, z + .06f},
                    {r + w - .008f, z + .06f},
                    {r + w - .008f, z - .15f}},
                   200);
        };
        shelf(girder, .82f);
        shelf(foot + (h - foot) * .56f, .3f);
        for (int i = 0; i < 60; i++) {
            float a = i * kTwoPi / 60;
            auto b = g.in(onshell(a, girder));
            b.bar({0, -.62f, .01f}, {0, -.05f, .74f}, .055f, .055f);
            if (i % 5 == 0) b.box({0, .035f, .42f}, {.02f, .012f, .8f});
        }
    }

    // Treads are welded between two rolled stringers carried on shell gussets.
    void access() {
        float gap = .16f, width = .76f, mid = r + gap + width * .5f, rise = .2f;
        int n = std::lround((girder - .08f) / rise);
        rise = (girder - .02f) / n;
        float step = .245f / mid, start = deg_to_rad(params.get_float("stair_deg", 116)) - n * step;
        auto s = group("Helical stair", yellow, stair);
        uint32_t tread = item("Grating tread", [&](Prototype &q) {
            Rig t{q.meshes[0], zinc, stair};
            for (int i = 0; i < 8; i++) t.box({0, i * .034f - .119f, -.016f}, {width, .006f, .032f});
            for (int i = 0; i < 8; i++) t.box({i * .1f - .35f, 0, -.005f}, {.007f, .25f, .007f});
            t.box({0, -.124f, -.012f}, {width, .024f, .026f});
            for (float e : ends) t.box({e * width * .5f, 0, -.03f}, {.007f, .25f, .06f});
        });
        for (int i = 1; i < n; i++) {
            float a = start + i * step;
            Vec3 p = radial(a, mid, i * rise), run = cross(Z, radial(a));
            place(tread, Mat4::from_basis(-1 * radial(a), run * -1, Z, p) * Mat4::rotation_z(kPi), touch(p, stair));
        }
        for (float side : {r + gap, r + gap + width}) {
            Path line, hand;
            for (int i = 0; i <= n; i++) {
                line.push_back(radial(start + i * step, side, i * rise - .04f + (i == 0 ? .03f : 0)));
                hand.push_back(radial(start + i * step, side, i * rise));
            }
            for (int i = 0; i < n; i++) s.bar(line[i], line[i + 1], .011f, .24f);
            rail(s, hand, .98f, false, 1.25f);
        }
        for (int i = 6; i < n; i += 6) {
            auto b = s.of(paint).in(onshell(start + i * step, i * rise - .16f));
            b.bar({0, 0, 0}, {0, 0, gap + width}, .07f, .075f);
            b.bar({0, -.75f, .01f}, {0, -.04f, gap + width - .06f}, .06f, .06f);
            b.box({0, -.36f, .006f}, {.17f, .95f, .012f});
        }
        s.of(concrete)
            .in(facing(radial(start, mid, 0), Z) * Mat4::rotation_z(start))
            .box({0, 0, -.18f}, {1.1f, 1.f, .5f}, .02f);

        // Girder walkway behind a guardrail, leading to the gauger platform.
        float top = start + n * step, last = top + 1.15f;
        Path walk;
        for (int i = 0; i <= 26; i++) walk.push_back(radial(lerpf(top, last, i / 26.f), r + .8f, girder));
        walk.push_back(radial(last, r + .05f, girder));
        rail(s, walk);
        float ap = lerpf(top, last, .5f), floor = h + .16f;
        auto p = s.in(Mat4::from_basis(cross(radial(ap), Z) * -1, radial(ap), Z, radial(ap, r, floor)));
        for (float x : {-.98f, .98f}) {
            p.of(paint).wide({x, -1.15f, -.13f}, {x, .95f, -.13f}, .18f, .09f, .007f, .009f);
            for (float y : {.8f}) p.of(paint).wide({x, y, girder - floor}, {x, y, -.2f}, .12f, .12f, .007f, .009f, X);
        }
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++) grate(p.of(zinc), at(i - .5f, j * 1.05f - .62f, 0), .99f, 1.04f);
        rail(p, {{-1, .95f, 0}, {-1, -1.15f, 0}, {-.5f, -1.15f, 0}});
        rail(p, {{.45f, -1.15f, 0}, {1, -1.15f, 0}, {1, .95f, 0}});
        rail(p, {{-1, .95f, 0}, {.3f, .95f, 0}});
        for (int i = 0; i < 5; i++) {
            float z = lerpf(girder - floor, 0, (i + 1) / 6.f);
            p.box({.65f, 1.35f - .1f * i, z}, {.6f, .2f, .03f});
        }
        // Slotted guide pole, gauge tape conduit and hatch.
        p.of(zinc).rod({-.7f, -.75f, roof - floor - .4f}, {-.7f, -.75f, .75f}, .1f, 16);
        p.of(zinc).drum(.17f, .17f, .72f, .78f, 16);
        p.of(zinc).in(at(-.7f, -.75f, 0)).drum(.17f, .17f, .75f, .81f, 16);
        p.of(zinc).pipe({{-.2f, -.75f, .3f}, {-.2f, -.75f, .95f}, {-.2f, .3f, .95f}, {-.2f, .3f, -h + 1.7f}}, .03f,
                        .15f, 8);
        p.of(steel).box({-.2f, .36f, -h + 1.5f}, {.3f, .2f, .46f}, .03f);
        rolling(ap, floor);

        // Hazard diamond beside the foot of the stair and the painted number.
        auto text = params.get_string("tank_id", "T-" + std::to_string(201 + seed.child("id").value % 78));
        auto print = group("Stencil", black, sign);
        for (float a : {start + .16f, ap + 1.75f}) {
            float z = h * .66f;
            letter(print, text, 1.75f, [&](float x, float y) { return radial(a + x / r, r + .0135f, z + y); });
            auto card = print.in(onshell(a, z - 2.1f, .05f) * Mat4::rotation_z(kPi / 4));
            MaterialId quarter[] = {white, yellow, red, blue};
            for (int k = 0; k < 4; k++)
                card.of(quarter[k]).box({(k % 2 ? .27f : -.27f), (k / 2 ? .27f : -.27f), 0}, {.53f, .53f, .006f});
        }
    }

    void rolling(float a, float floor) {
        auto s = group("Rolling ladder", yellow, climb);
        float drop = floor - roof - .42f, length = std::min(1.32f * r, 2.05f * r - 3);
        length = std::max(length, drop * 1.25f);
        float reach = std::sqrt(length * length - drop * drop);
        auto f = s.in(Mat4::from_basis(cross(radial(a), Z), radial(a) * -1, Z, radial(a, r - 1.2f, 0)));
        Vec3 top{0, 0, floor - .06f}, toe{0, reach, roof + .36f};
        for (float e : ends) {
            Vec3 o = X * (e * .4f);
            f.bar(top + o, toe + o, .05f, .17f);
            f.pipe({top + o + Z * .95f, toe + o + Z * .95f}, .021f, 0, 8);
            f.pipe({top + o + Z * .5f, toe + o + Z * .5f}, .016f, 0, 8);
            for (int i = 0; i <= 10; i++) {
                Vec3 p = lerp(top, toe, i / 10.f) + o;
                f.rod(p, p + Z * .95f, .018f, 6);
            }
            f.of(steel).rod(toe + X * (e * .46f) - Z * .16f, toe + X * (e * .54f) - Z * .16f, .17f, 20);
        }
        f.of(steel).rod(toe - X * .5f - Z * .16f, toe + X * .5f - Z * .16f, .035f, 10);
        int n = int(length / .32f);
        for (int i = 1; i < n; i++) f.of(zinc).box(lerp(top, toe, float(i) / n), {.76f, .19f, .025f});
        // The lower wheels follow a runway over the full travel of the roof.
        float z = roof - .16f, lo = std::max(2.f, reach - 5.5f), hi = std::min(2 * r - 4.3f, reach + 2.6f);
        for (float e : ends) {
            f.of(paint).wide({e * .5f, lo, z + .27f}, {e * .5f, hi, z + .27f}, .13f, .1f, .007f, .01f);
            for (float y = lo + .2f; y < hi; y += 1.4f) f.of(paint).box({e * .5f, y, z + .02f}, {.09f, .09f, .4f});
        }
        for (float y = lo + .2f; y < hi; y += 1.4f) f.of(paint).box({0, y, z + .1f}, {1, .06f, .06f});
    }

    // Annular pontoon around a recessed single deck. Rainwater finds the low
    // plates, leaving mineral rings around every puddle.
    void floating() {
        float outer = r - .24f, inner = outer - clampf(.22f * r, 1.6f, 4), low = roof - .34f;
        Vec3 shift{float(seed.value % 613), 1, 9};
        auto us = spaced(0, inner, 74);
        for (float u : spaced(inner + .02f, outer, 24)) us.push_back(u);
        shop.push_back(skin("Roof plates", primer, deck, us, spaced(0, kTwoPi, 300), false, [&](float q, float a) {
            bool rimside = q > inner;
            Vec3 p = radial(a, q, rimside ? roof - .05f * (outer - q) / (outer - inner) : low);
            float sag = fbm(p * .33f + shift, 3), fine = fbm(p * 1.9f + shift, 4);
            if (!rimside) p.z += .045f * sag - .05f * (1 - q / inner);
            float lap = std::abs(p.x / 1.83f - std::round(p.x / 1.83f)) * 1.83f;
            float pond = rimside ? 0 : smoothstep(-.04f, -.2f, sag + .18f * fine);
            float ringed = rimside ? 0 : smoothstep(.09f, 0, std::abs(sag + .18f * fine + .06f)) * .8f;
            float oxide = wear * smoothstep(.1f, .34f, fine + .1f * pond + .06f * smoothstep(.1f, 0, lap));
            Vec3 c = (rimside ? Vec3{.45f, .445f, .42f} : Vec3{.37f, .365f, .345f}) * (1 + .16f * sag + .12f * fine);
            float plate = value_noise({std::floor(p.x / 1.83f + .5f) * 3, std::floor(p.y / 6.1f) * 5, 2});
            if (!rimside) c *= .9f + .2f * plate;
            c = lerp(c, {.2f, .165f, .12f}, saturate(wear * (.75f * pond + ringed)));
            c = lerp(c, {.17f, .075f, .036f}, saturate(oxide));
            c = lerp(c, {.05f, .043f, .037f}, wear * .7f * smoothstep(outer - .5f, outer, q + .3f * fine));
            c = lerp(c, {.022f, .02f, .019f}, saturate(env.burn_severity * (1 + fine)));
            p.z += env.snow_load * (.1f + .06f * sag);
            return Skin{p, Vec4(c, luminance(c) * 1.05f), .15f * pond, pond * env.moisture};
        }));
        auto d = group("Pontoon and deck fittings", primer, deck);
        d.turn({{inner + .01f, roof - .05f}, {inner + .01f, low - .3f}}, 160);
        d.turn({{outer, roof - .7f}, {outer, roof}}, 200);
        d.hoop(inner + .01f, roof - .045f, .014f, 160, 5);
        for (float x = -inner; x < inner; x += 1.83f) {
            float y = std::sqrt(std::max(0.f, inner * inner - x * x)) - .1f;
            if (y < .5f) continue;
            float jog = 6.1f * value_noise({x * 4, 3, 1});
            for (float e = -y; e < y; e += 1.5f)
                d.box({x, e + .75f, low + .018f}, {.045f, std::min(1.5f, y - e), .05f});
            for (float v = -y + jog; v < y; v += 6.1f)
                if (x + 1.83f < inner) d.box({x + .915f, v, low + .018f}, {1.83f, .04f, .045f});
        }
        uint32_t leg = item("Roof support leg", [&](Prototype &q) {
            Rig g{q.meshes[0], paint, deck};
            g.drum(.075f, .075f, -.3f, .42f, 14);
            g.of(steel).drum(.052f, .052f, .42f, 1.02f, 12);
            g.of(steel).drum(.06f, .06f, 1.02f, 1.035f, 12);
            g.of(steel).rod({-.13f, 0, .36f}, {.13f, 0, .36f}, .011f, 6);
            for (int i = 0; i < 4; i++) g.in(Mat4::rotation_z(i * kHalfPi)).box({.12f, 0, .05f}, {.1f, .01f, .16f});
            g.box({0, 0, .01f}, {.42f, .42f, .012f});
        });
        int bays = std::max(12, int(std::lround(kTwoPi * outer / 3.4f)));
        for (int i = 0; i < bays; i++) {
            float a = i * kTwoPi / bays, m = (inner + outer) * .5f;
            d.bar(radial(a, inner + .02f, roof - .035f), radial(a, outer, roof + .01f), .03f, .035f);
            auto hatch = d.in(Mat4::rotation_z(a + kPi / bays) * at(m + .25f, 0, roof - .03f));
            hatch.drum(.31f, .31f, 0, .2f, 24);
            hatch.of(paint).drum(.37f, .37f, .2f, .235f, 24, i % 3 * -.2f);
            hatch.of(steel).hoop(.085f, .27f, .011f, 12, 5);
            place(leg, Mat4::rotation_z(a + .3f * kTwoPi / bays) * at(m - .55f, 0, roof - .04f),
                  touch(radial(a), deck));
            if (i % 4 == 1) { // Pressure-vacuum rim vent.
                auto v = d.of(paint).in(Mat4::rotation_z(a + .1f) * at(outer - .32f, 0, roof));
                v.drum(.1f, .1f, 0, .42f, 14);
                v.drum(.22f, .16f, .42f, .6f, 18);
            }
        }
        for (auto [n, q] : {std::pair{8, .36f}, {14, .76f}})
            for (int i = 0; i < n; i++) {
                float a = (i + .5f) * kTwoPi / n;
                place(leg, Mat4::translation(radial(a, inner * q, low)), touch(radial(a, q), deck));
            }
        auto drain = d.in(at(0, 0, low - .05f));
        drain.of(steel).drum(.48f, .48f, 0, .09f, 32);
        for (int i = -4; i <= 4; i++) drain.of(zinc).box({i * .09f, 0, .1f}, {.018f, .84f * std::cos(i * .3f), .03f});
        for (float a : {1.1f, 3.9f}) { // Automatic bleeder vents.
            auto v = d.of(paint).in(Mat4::translation(radial(a, inner * .56f, low)));
            v.drum(.2f, .2f, 0, .38f, 20);
            v.drum(.36f, .36f, .4f, .43f, 24);
            for (int i = 0; i < 3; i++)
                v.of(steel).rod(radial(i * 2.1f, .15f, .38f), radial(i * 2.1f, .15f, .62f), .012f, 6);
        }
        if (env.moisture > .35f) {
            float depth = .055f * (env.moisture - .35f);
            d.of(mat_id(B::ShallowWater)).drum(inner * .52f, inner * .52f, low - .045f, low - .03f + depth, 64);
        }

        auto s = group("Secondary seal plates", zinc, seal);
        int n = int(kTwoPi * r / 1.25f);
        for (int i = 0; i < n; i++) {
            Rng rng(seed.child("seal", i));
            float a = i * kTwoPi / n, b = (i + 1.04f) * kTwoPi / n, tone = rng.range(-.6f, .4f);
            s.add(lathe({{r - .035f, roof + .37f}, {outer - .06f, roof + .03f}}, 4, zinc, seal, false, b, a), tone);
            s.of(steel).rod(radial(a, outer, roof + .06f), radial(a, r - .07f, roof + .35f), .012f, 5);
            s.of(steel).box(radial(a, outer - .1f, roof + .035f), {.05f, .05f, .04f});
        }
        s.of(rubber).turn(
            {{r - .022f, roof + .33f}, {r - .022f, roof + .41f}, {r - .06f, roof + .41f}, {r - .06f, roof + .33f}},
            200);
        s.of(primer).turn(
            {{r - 1.02f, roof - .02f}, {r - 1.02f, roof + .42f}, {r - 1.028f, roof + .42f}, {r - 1.028f, roof - .02f}},
            200);
        for (int i = 0; i < n; i += 2)
            s.of(primer).bar(radial(i * kTwoPi / n, r - 1.35f, roof), radial(i * kTwoPi / n, r - 1.03f, roof + .36f),
                             .04f, .02f);
    }

    void fittings() {
        auto p = group("Shell nozzles and piping", paint, line);
        MaterialId oily = finish("line_enamel", {.3f, .31f, .3f}, .32f, .48f);
        float z = foot + .72f, end = bund + 2.45f;
        for (int i = 0; i < 2; i++) {
            float x = -.9f - 1.9f * i, bore = i ? .2f : .28f;
            float y = std::sqrt(r * r - x * x), a = std::atan2(y, x);
            auto n = p.in(at(x, 0, z));
            // Reinforcing pad, spool, block valve and the drop through the berm.
            p.in(onshell(a, z, .002f)).turn({{bore * 2.1f, .012f}, {bore, .03f}}, 36);
            n.of(oily).pipe(
                {{0, y - .1f, 0}, {0, y + 1.9f, 0}, {0, y + 2.7f, .55f - z}, {0, end, .55f - z}, {0, end, -z - .7f}},
                bore, bore * 2.6f, 24);
            for (float d : {.38f, 1.88f}) flange(n.of(oily), {0, y + d, 0}, Y, bore);
            valve(n, at(0, y + 1.14f, 0) * Mat4::rotation_z(kHalfPi), bore, oily);
            flange(n.of(oily), {0, y + 4.2f + .5f * i, .55f - z}, Y, bore);
            for (float d : {1.15f, 3.35f})
                n.of(concrete).box({0, y + d, (d < 2 ? -bore : .55f - z - bore) * .5f - z * .5f - .15f},
                                   {bore * 3.4f, .42f, z + (d < 2 ? -bore : .55f - z - bore) + .3f}, .02f);
        }
        for (float a : {.62f, 2.75f, 4.35f}) { // Shell manways with davits.
            auto m = p.in(onshell(a, foot + .95f));
            m.turn({{.62f, .003f}, {.62f, .014f}, {.32f, .014f}}, 40);
            m.drum(.31f, .31f, 0, .27f, 32);
            m.drum(.43f, .43f, .27f, .3f, 36);
            m.drum(.43f, .43f, .305f, .335f, 36);
            for (int i = 0; i < 20; i++) bolt(m, radial(i * kTwoPi / 20, .385f, .335f), Z, .021f);
            m.pipe({{.5f, .1f, 0}, {.5f, .1f, .46f}, {.5f, .55f, .46f}, {0, .55f, .46f}}, .021f, .1f, 8);
            m.rod({0, .55f, .46f}, {0, .43f, .4f}, .014f, 6);
        }
        auto mixer = p.in(onshell(3.7f, foot + .8f));
        mixer.drum(.34f, .34f, 0, .3f, 28);
        mixer.of(steel).box({0, 0, .62f}, {.42f, .5f, .6f}, .05f);
        mixer.of(blue).drum(.2f, .2f, .9f, 1.55f, 20);
        mixer.of(concrete).box({0, -.85f, 1.1f}, {.8f, 1.2f, 1.1f}, .03f);

        auto f = group("Foam system", red, foam);
        int chambers = std::max(3, int(std::lround(kTwoPi * r / 24)));
        for (int i = 0; i < chambers; i++) {
            float a = 1.05f + .95f + (i + .35f) * kTwoPi / chambers;
            auto c = f.in(onshell(a, 0));
            c.pipe({{0, h - .45f, -.02f}, {0, h - .45f, .36f}, {0, 1.1f, .36f}, {0, .42f, .75f}, {0, .42f, 1.5f}},
                   .045f, .2f, 12);
            c.in(at(0, h - .95f, .36f) * Mat4::rotation_x(-kHalfPi)).drum(.13f, .13f, 0, .52f, 20);
            c.box({0, h + .08f, .04f}, {.6f, .42f, .03f}, .006f);
            for (float y = 2; y < girder - 1; y += 2.6f) c.of(paint).box({0, y, .18f}, {.05f, .05f, .36f});
        }
        f.hoop(r + 1.52f, .42f, .057f, 160, 10);
        for (int i = 0; i < 36; i++)
            f.of(concrete).box(radial(i * kTwoPi / 36, r + 1.52f, .06f), {.24f, .24f, .6f}, .015f);
        for (int i = 0; i < 6; i++) { // Bonding straps down to earth rods.
            float a = .3f + i * kTwoPi / 6;
            f.of(zinc).pipe({radial(a, r + .02f, foot + .3f), radial(a, r + .3f, foot + .05f), radial(a, r + .5f, .02f),
                             radial(a, r + .55f, -.3f)},
                            .009f, 0, 6);
        }
    }

    // The yard drains to the toe of a compacted aggregate berm.
    void earthwork() {
        float corner = 4.5f, side = bund - corner, base = .45f + berm * 1.45f;
        float arc = kHalfPi * corner, lap = 4 * (2 * side + arc);
        auto along = [&](float s, Vec3 &p, Vec3 &n) {
            int quarter = std::min(3, int(s / (2 * side + arc)));
            float t = s - quarter * (2 * side + arc);
            float a = t > 2 * side ? (t - 2 * side) / corner : 0;
            Vec3 q = {bund, std::min(t, 2 * side) - side, 0};
            if (a > 0) q = Vec3{side, side, 0} + radial(a, corner);
            auto turn = Mat4::rotation_z(quarter * kHalfPi);
            p = turn.transform_point(q);
            n = turn.transform_point(radial(a));
        };
        Vec3 shift = Rng(seed.child("berm")).unit_sphere() * 19;
        auto stoneface = out.custom_materials.get(mat_id(B::GravelRoad));
        stoneface.name = "berm_armour";
        stoneface.bump_strength = .7f;
        stoneface.roughness = .97f;
        stoneface.ior = 1.28f;
        auto mat = out.custom_materials.register_material(stoneface);
        std::vector<float> across;
        for (float v : spaced(-1.12f, 1.12f, 26)) across.push_back(-v);
        shop.push_back(skin("Containment berm", mat, dike, spaced(0, lap, 620), across, true, [&](float s, float v) {
            Vec3 p, n;
            along(s >= lap ? 0 : s, p, n);
            Vec3 q = p + n * (v * base) + shift;
            float broad = fbm(q * .4f, 3), fine = fbm(q * 2.3f, 3), grit = gradient_noise(q * 8);
            float rise = smoothstep(1, .24f, std::abs(v)) * berm;
            float z =
                rise * (1 + .06f * broad) + .05f * fine + .03f * grit - .5f * smoothstep(.96f, 1.12f, std::abs(v));
            float rills =
                smoothstep(.1f, .4f, gradient_noise({s * 1.3f, v * .7f, 3})) * smoothstep(.2f, .6f, std::abs(v));
            float path = smoothstep(.2f, .06f, std::abs(v));
            Vec3 c = lerp(Vec3{.195f, .174f, .143f}, {.13f, .107f, .077f}, saturate(.35f + broad + .5f * rills));
            c *= (1 + .26f * fine + .2f * grit) * (1 + .16f * path);
            z += env.snow_load * .08f;
            return Skin{p + n * (v * base) + Z * z, Vec4(c, luminance(c) * 1.22f), 0, 0};
        }));
        float inside = bund - base + .5f;
        ground({}, Vec2(inside), .16f, [&](Vec3 p) {
            float d = length(Vec2{p.x, p.y}) - r;
            float spill = smoothstep(1.7f, .1f, std::hypot(p.x + 1.9f, (p.y - r - 1.2f) * .8f));
            float wash = .8f + .2f * smoothstep(.2f, 1.6f, d);
            float track = smoothstep(.3f, .1f, std::abs(std::abs(d - 2.75f) - .7f));
            return Vec2{wash * (1 + .1f * track), wear * .8f * spill};
        });
        float reach = bund + base;
        carpet("yard", 5200, [&](Rng &q, Vec3 &p, Vec3 &) {
            float x = q.range(-inside, inside), y = q.range(-inside, inside);
            p = {x, y, .015f};
            return x * x + y * y > (r + .75f) * (r + .75f) && gradient_noise(p * .8f) > -.25f;
        });
        carpet("bank", 7600, [&](Rng &q, Vec3 &p, Vec3 &up) {
            float s = q.range(0, lap), v = q.range(-.94f, .94f);
            Vec3 n;
            along(s, p, n);
            auto level = [&](float k) { return smoothstep(1, .24f, std::abs(k)) * berm; };
            float fall = (level(v + .06f) - level(v - .06f)) / (.12f * base);
            p += n * (v * base) + Z * (level(v) + .012f);
            up = normalize(Z - n * fall);
            return gradient_noise(p * .7f) > -.5f;
        });
        strew("berm", 7000, .055f, [&](Rng &q, Vec3 &p) {
            float s = q.range(0, lap), v = q.range(-1.04f, 1.04f);
            Vec3 n;
            along(s, p, n);
            p += n * (v * base) + Z * (smoothstep(1, .24f, std::abs(v)) * berm - .01f);
            return true;
        });
        strew("margin", 2600, .05f, [&](Rng &q, Vec3 &p) {
            float s = q.range(0, lap), v = q.normal(1.08f, .1f);
            Vec3 n;
            along(s, p, n);
            p += n * (v * base);
            return true;
        });
        sprout("berm grass", 620, [&](Rng &q, Vec3 &p) {
            float s = q.range(0, lap), v = 1.02f - .55f * std::abs(q.normal(0, .5f));
            Vec3 n;
            along(s, p, n);
            if (q.chance(.25f)) v = -v;
            float z = smoothstep(1, .24f, std::abs(v)) * berm;
            p += n * (v * base) + Z * (z - .02f);
            return std::abs(v) < 1.1f && gradient_noise(p * .5f) > -.05f;
        });
        sprout("outer verge", 420, [&](Rng &q, Vec3 &p) {
            float s = q.range(0, lap), v = q.range(1.05f, 1.2f);
            Vec3 n;
            along(s, p, n);
            p += n * (v * base) - Z * .03f;
            return gradient_noise(p * .4f) > -.15f;
        });
        sprout("ringwall weeds", 90, [&](Rng &q, Vec3 &p) {
            float a = q.uniform() * kTwoPi;
            p = radial(a, r + .5f + .3f * q.uniform(), .01f);
            return gradient_noise(p * .6f) > .05f;
        });

        site({}, Vec2(reach), h, std::max(70.f, reach * 1.7f));
    }

    void build() {
        shell();
        girders();
        access();
        floating();
        fittings();
        earthwork();
        double plate = kTwoPi * r * h * .011 + 2 * kPi * r * r * .0055;
        deliver(plate * 7850 * 1.18 + kTwoPi * r * .5 * 1.1 * 2350);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "floating_roof_oil_tank";
    out.category = "structure.industrial";
    Tank(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "floating_roof_oil_tank", "structure.industrial",
    "Welded external floating-roof crude oil tank with spiral stair, rolling ladder and containment berm", generate)
