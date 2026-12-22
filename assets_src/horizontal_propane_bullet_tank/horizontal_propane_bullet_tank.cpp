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
            {'P', {{{0, 0}, {0, 1.6f}, {.75f, 1.6f}, {.95f, 1.4f}, {.95f, .95f}, {.75f, .75f}, {0, .75f}}}},
            {'R',
             {{{0, 0}, {0, 1.6f}, {.75f, 1.6f}, {.95f, 1.4f}, {.95f, .95f}, {.75f, .75f}, {0, .75f}},
              {{.5f, .75f}, {.95f, 0}}}},
            {'O',
             {{{.15f, 0},
               {.8f, 0},
               {.95f, .2f},
               {.95f, 1.4f},
               {.8f, 1.6f},
               {.15f, 1.6f},
               {0, 1.4f},
               {0, .2f},
               {.15f, 0}}}},
            {'A', {{{0, 0}, {.48f, 1.6f}, {.96f, 0}}, {{.16f, .5f}, {.8f, .5f}}}},
            {'N', {{{0, 0}, {0, 1.6f}, {.95f, 0}, {.95f, 1.6f}}}},
            {'E', {{{.9f, 0}, {0, 0}, {0, 1.6f}, {.9f, 1.6f}}, {{0, .82f}, {.7f, .82f}}}},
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

struct Bullets : Yard {
    float r = clampf(params.get_float("diameter", 3.2f), 1.6f, 4.6f) * .5f;
    float overall = clampf(params.get_float("length", 16), 7, 32);
    int count = std::clamp(int(std::lround(params.get_float("tanks", 2))), 1, 4);
    float half = .5f * overall - r; // Tangent line of the hemispherical heads.
    float clear = clampf(params.get_float("clearance", 1.15f), .6f, 2.2f);
    float mid = clear + r, pitch = 2 * r + 1.75f, deck = mid + r + .62f;
    float saddle = half * .7f;
    float reachx = .5f * overall + 2.35f, reachy = .5f * (count - 1) * pitch + r + 3.1f;
    float row(int i) const { return (i - .5f * (count - 1)) * pitch; }

    PartId shell = out.register_part("Welded tank shells", "vessel.shell");
    PartId pier = out.register_part("Reinforced concrete saddles", "vessel.foundation");
    PartId relief = out.register_part("Relief valve stacks", "industrial.valve");
    PartId walk = out.register_part("Crossover platform and stair", "structure.stair");
    PartId line = out.register_part("Liquid and vapour manifold", "industrial.pipe");
    PartId pump = out.register_part("Transfer pump skid", "industrial.pump");
    PartId guard = out.register_part("Crash bollards", "infrastructure.barrier");
    PartId sign = out.register_part("Product marking", "industrial.sign");

    Vec3 tone = clamp(
        {params.get_float("paint_r", .67f), params.get_float("paint_g", .665f), params.get_float("paint_b", .635f)}, 0,
        .85f);
    MaterialId paint = finish("reflective_white", tone, luminance(tone) * 1.02f, .34f, 0, .32f);
    MaterialId liquid = finish("liquid_blue", {.045f, .12f, .21f}, .2f, .44f, 0, .2f);
    MaterialId vapour = finish("vapour_yellow", {.63f, .39f, .045f}, .52f, .44f, 0, .2f);
    MaterialId grey = finish("structure_grey", {.24f, .25f, .255f}, .26f, .47f, 0, .12f);
    MaterialId rubber = finish("tar_felt", {.022f, .021f, .02f}, .03f, .85f);

    using Yard::Yard;

    // Unrolled shell. The chart follows the meridian from pole to pole.
    void vessel(int id) {
        float y0 = row(id), quarter = kHalfPi * r, reach = half + quarter;
        Vec3 shift = Rng(seed.child("tank", id)).unit_sphere() * 37;
        int courses = std::max(3, int(std::lround(2 * half / 2.45f)));
        float plate = 2 * half / courses;
        auto meridian = [&](float s, float &q, float &x) {
            float t = std::abs(s) - half;
            q = t > 0 ? r * std::cos(std::min(t / r, kHalfPi - .002f)) : r;
            x = t > 0 ? std::copysign(half + r * std::sin(std::min(t / r, kHalfPi)), s) : s;
        };
        auto around = [&](float a, float q, float x) { return Vec3{x, y0 + q * std::sin(a), mid + q * std::cos(a)}; };
        // Angle zero is the crown, so the chart seam runs unseen along the belly.
        auto coated = [&](float a, float s) {
            float q, x;
            meridian(s, q, x);
            float arc = a * r, course = (s + half) / plate, cell = std::floor(course), f = course - cell;
            bool head = std::abs(s) > half;
            float ring = head ? std::abs(std::abs(s) - half) : std::min(f, 1 - f) * plate;
            float side = std::fmod(std::abs(cell), 2.f) < 1 ? .62f : -.72f;
            float seam = std::min(ring, head ? 9.f : std::abs(a - side) * r);
            float runs = gradient_noise(Vec3{s * 3.1f, arc * .22f, 1} + shift) +
                         .6f * gradient_noise(Vec3{s * 8.5f, arc * .35f, 5} + shift);
            float patch = fbm(Vec3{s, arc, 3} * .9f + shift, 4), shade = value_noise({cell * 5, id * 3.f, 2});
            float flank = smoothstep(.5f, 1.3f, std::abs(a)) * smoothstep(2.6f, 1.6f, std::abs(a));
            float crown = smoothstep(.75f, .1f, std::abs(a)), belly = smoothstep(1.75f, 2.6f, std::abs(a));
            float grime = wear * (.1f + .75f * std::max(0.f, runs) * flank + .3f * crown * (.6f + patch) +
                                  .3f * belly * (.7f + patch));
            // Water held against the saddle pads undercuts the coating.
            float pad = smoothstep(.75f, .3f, std::abs(std::abs(s) - saddle)) * smoothstep(1.4f, 1.9f, std::abs(a));
            float oxide = wear * .5f *
                          (smoothstep(.33f, .48f, patch + .08f * runs + .1f * pad) +
                           smoothstep(.09f, .015f, seam) * smoothstep(.12f, .4f, patch + .3f * runs));
            Vec3 c = tone * (.965f + .07f * shade + .05f * patch) * (1 - .05f * smoothstep(.09f, .02f, seam));
            c = lerp(c, c * Vec3{.6f, .55f, .46f}, saturate(grime));
            c = lerp(c, {.165f, .07f, .032f}, saturate(oxide));
            c = lerp(c, {.022f, .02f, .019f}, saturate(env.burn_severity * (.7f + .3f * std::abs(a) + patch)));
            float bow = .0045f * std::sin(kPi * f) * !head - .003f * smoothstep(.12f, 0, seam);
            return Skin{around(a, q + bow, x), Vec4(c, luminance(c) * 1.03f), .2f * saturate(grime), 0};
        };
        shop.push_back(
            skin("Vessel coating", paint, shell, spaced(-kPi, kPi, 150), spaced(reach, -reach, 250), true, coated));
        for (int i = 0; i < int(40 * wear); i++) {
            Rng q(seed.child("break", id * 100 + i));
            float side = q.chance(.5f) ? 1.f : -1.f, a = side * q.range(.35f, 1.9f),
                  size = .045f + .22f * std::pow(q.uniform(), 2.2f);
            float s = q.range(-half * 1.1f, half * 1.1f);
            if (q.chance(.5f)) s = std::round((s + half) / plate) * plate - half + q.range(-.03f, .03f);
            blemish(paint, shell, size, seed.child("scab", id * 100 + i), [&](float x, float y) {
                Skin k = coated(a - side * y / r, s - side * x);
                k.p += (around(a, 1, 0) - Vec3{0, y0, mid}) * .002f;
                return k;
            });
        }
        auto w = group("Weld caps and nozzles", paint, shell);
        auto axis = w.in(at(0, y0, mid) * Mat4::rotation_y(kHalfPi));
        for (int i = 0; i <= courses; i++) axis.hoop(r - .001f, i * plate - half, .009f, 110, 5);
        for (int i = 0; i < courses; i++) {
            float a = i % 2 ? -.72f : .62f;
            w.rod(around(a, r, i * plate - half), around(a, r, (i + 1) * plate - half), .008f, 5);
        }
        for (float e : ends) // Crown plate and gores on each head.
            for (int i = 0; i < 6; i++) {
                float a = i * kTwoPi / 6 + .3f;
                Path p;
                for (float t : spaced(0, 1.12f, 12))
                    p.push_back(around(a, r * std::cos(t), e * (half + r * std::sin(t))));
                w.pipe(p, .008f, 0, 5);
                if (!i) axis.hoop(r * std::cos(1.12f), e * (half + r * std::sin(1.12f)), .008f, 60, 5);
            }
        for (float x : {-half * .82f, half * .82f}) // Lifting lugs.
            for (float e : ends)
                w.in(Mat4::translation(around(e * .3f, r + .06f, x))).box({}, {.28f, .035f, .2f}, .01f);

        // Manway in the west head, with a nameplate and sample taps.
        auto m = w.in(facing({-.5f * overall + .03f, y0, mid}, -X));
        m.drum(.27f, .27f, -.05f, .24f, 32);
        m.drum(.38f, .38f, .24f, .28f, 36);
        m.drum(.38f, .38f, .285f, .33f, 36);
        for (int i = 0; i < 16; i++) bolt(m, radial(i * kTwoPi / 16, .325f, .33f), Z, .02f);
        m.pipe({{.45f, .1f, .1f}, {.45f, .1f, .42f}, {.45f, .5f, .42f}, {0, .5f, .42f}, {0, .35f, .4f}}, .018f, .08f,
               8);
        auto g = w.in(facing({.5f * overall - .04f, y0, mid}, X)); // Float gauge dial.
        g.drum(.12f, .12f, 0, .12f, 24);
        g.of(black).drum(.16f, .16f, .12f, .17f, 28);
        g.of(paint).drum(.135f, .135f, .17f, .173f, 28);
        g.of(red).bar({0, 0, .176f}, {.05f, .09f, .176f}, .012f, .003f);

        saddles(y0);
        fittings(id, y0);

        // Product name along both flanks. Reading direction follows the viewer.
        auto print = group("Product stencil", red, sign);
        auto word = params.get_string("product", "PROPANE");
        for (float e : ends)
            letter(print, word, .52f * r, [&](float u, float v) {
                float a = e * (1.32f - v / r);
                return around(a, r + .0105f, -e * (u + half * .16f * e));
            });
        for (float e : ends) {
            auto card = print.in(
                facing(around(e * 1.18f, r + .035f, -half * .78f), around(e * 1.18f, 1, 0) - Vec3{0, y0, mid}) *
                Mat4::rotation_z(kPi / 4));
            card.of(red).box({}, {.42f, .42f, .005f});
            card.of(paint).box({0, 0, .003f}, {.35f, .35f, .004f});
            card.of(red).box({0, 0, .005f}, {.32f, .32f, .004f});
        }
    }

    // Cast saddles with a felt-lined cradle taking a third of the circumference.
    void saddles(float y0) {
        auto s = group("Saddle piers", concrete, pier);
        float w = r * .93f, thick = .5f, lined = r + .035f;
        for (float e : ends) {
            Mesh m;
            m.default_material = concrete;
            m.default_part = pier;
            constexpr int n = 30;
            auto profile = [&](float u) { // Lower and upper edge at a transverse station.
                float y = w * u, z = std::abs(u) > .925f ? mid - std::sqrt(lined * lined - w * w * .925f * .925f)
                                                         : mid - std::sqrt(lined * lined - y * y);
                return std::pair{y, z};
            };
            for (float side : ends)
                for (int i = 0; i <= n; i++) {
                    float u = 2.f * i / n - 1;
                    auto [y, z] = profile(u);
                    uint32_t k = m.positions.size();
                    for (int j = 0; j <= 10; j++) {
                        float v = j / 10.f, h = lerpf(-.7f, z, v);
                        m.positions.push_back({side * (thick * .5f + .06f * (1 - v)), y * (1 + .13f * (1 - v)), h});
                    }
                    if (i < n)
                        for (uint32_t j = 0; j < 10; j++) {
                            uint32_t a = k + j, b = a + 11;
                            if (side > 0)
                                m.indices.insert(m.indices.end(), {a, b, b + 1, a, b + 1, a + 1});
                            else
                                m.indices.insert(m.indices.end(), {a, b + 1, b, a, a + 1, b + 1});
                        }
                }
            for (int i = 0; i < n; i++) { // Top face under the lining.
                auto [y0_, za] = profile(2.f * i / n - 1);
                auto [y1_, zb] = profile(2.f * (i + 1) / n - 1);
                uint32_t k = m.positions.size();
                m.positions.insert(
                    m.positions.end(),
                    {{-thick * .5f, y0_, za}, {thick * .5f, y0_, za}, {thick * .5f, y1_, zb}, {-thick * .5f, y1_, zb}});
                m.indices.insert(m.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
            }
            auto f = s.in(at(e * saddle, y0, 0));
            f.add(m);
            for (float side : ends) {
                Vec3 a{-thick * .5f - .06f, side * w * 1.13f, -.7f}, t{-thick * .5f, side * w, profile(1).second};
                Vec3 u{-a.x, a.y, a.z}, v{-t.x, t.y, t.z};
                Mesh q;
                q.default_material = concrete;
                q.default_part = pier;
                q.positions = {a, u, v, t};
                q.indices =
                    side > 0 ? std::vector<uint32_t>{0, 2, 1, 0, 3, 2} : std::vector<uint32_t>{0, 1, 2, 0, 2, 3};
                f.add(q);
                bolt(f, {0, side * w * .965f, profile(1).second + .012f}, Z, .03f);
            }
            f.box({0, 0, -.16f}, {1.15f, 2 * w + .75f, .5f}, .025f); // Spread footing just proud of the stone.
            // Tar felt and the steel wear pad welded to the shell.
            float open = std::asin(w * .925f / lined);
            auto cradle = f.in(at(0, 0, mid) * Mat4::rotation_y(kHalfPi));
            cradle.of(rubber).turn({{lined + .004f, -.27f}, {lined + .004f, .27f}}, 28, false, -open, open);
            cradle.of(rubber).turn({{r, .27f}, {r + .035f, .27f}, {r + .035f, -.27f}, {r, -.27f}}, 28, false, -open,
                                   open);
            cradle.of(paint).as(shell).turn({{r, -.38f}, {r + .014f, -.38f}, {r + .014f, .38f}, {r, .38f}}, 40, false,
                                            -open - .16f, open + .16f);
        }
    }

    void fittings(int id, float y0) {
        auto v = group("Relief stacks and top nozzles", paint, relief);
        float top = mid + r;
        for (float x : {-half * .34f, half * .72f}) {
            // Multiport manifold: four relief valves share one tank nozzle.
            auto q = v.in(at(x, y0, top));
            q.drum(.13f, .13f, -.04f, .16f, 24);
            flange(q, {0, 0, .18f}, Z, .13f);
            q.of(grey).drum(.21f, .21f, .22f, .36f, 28);
            for (int i = 0; i < 2; i++) {
                auto s = q.in(at(0, i ? .13f : -.13f, .36f));
                s.of(steel).drum(.062f, .062f, 0, .05f, 6);
                s.of(finishBrass()).turn({{.05f, .05f}, {.075f, .09f}, {.075f, .26f}, {.05f, .32f}}, 18, true);
                Rng rng(seed.child("lean", id * 8 + i + (x > 0) * 2));
                float lean = rng.range(-.012f, .012f), bent = rng.range(-.35f, .35f);
                lean += env.wind_damage * bent;
                auto t = s.in(at(0, 0, .3f) * Mat4::rotation_x(lean));
                t.pipe({{0, 0, 0}, {0, 0, 2.15f}}, .057f, 0, 16);
                t.of(red).drum(.063f, .063f, 1.93f, 2.05f, 16);
                t.of(rubber).in(at(.03f, 0, 2.16f) * Mat4::rotation_y(.4f)).drum(.075f, .07f, 0, .02f, 16);
            }
        }
        auto n = v.as(line);
        for (float x : {half * .08f, -half * .62f}) {
            auto q = n.in(at(x, y0, top));
            q.drum(.055f, .055f, -.04f, .1f, 16);
            flange(q, {0, 0, .12f}, Z, .055f);
            valve(q, at(0, 0, .34f) * Mat4::rotation_y(-kHalfPi) * Mat4::rotation_x(x > 0 ? 0 : kPi), .055f,
                  x > 0 ? vapour : liquid);
        }
        // Temperature well and pressure gauge.
        auto g = n.in(at(-half * .1f, y0 + .25f, top - .02f));
        g.of(zinc).drum(.018f, .018f, 0, .34f, 10);
        g.in(facing({0, .02f, .42f}, Y)).of(steel).drum(.08f, .08f, -.03f, .02f, 24);
        g.in(facing({0, .02f, .42f}, Y)).of(paint).drum(.07f, .07f, .02f, .022f, 24);
    }
    MaterialId brass = 0;
    MaterialId finishBrass() {
        if (!brass) brass = finish("forged_brass", {.42f, .27f, .085f}, .62f, .34f, .85f);
        return brass;
    }

    void manifold() {
        auto p = group("Manifold piping", liquid, line);
        float x = half * .3f, west = -.5f * overall - 1.05f, front = .5f * (count - 1) * pitch;
        for (int i = 0; i < count; i++) {
            // Bottom outlets drop through an excess-flow valve to the header.
            float y = row(i), side = i * 2 < count ? 1.f : -1.f, h = count == 1 ? y + r + .7f : y + side * pitch * .5f;
            Path run{{x, y, clear + .04f}, {x, y, .52f}, {x, h, .52f}};
            p.pipe(run, .065f, .19f, 16);
            flange(p, {x, y, clear - .14f}, Z, .065f);
            valve(p, at(x, y + side * r * .62f, .52f) * Mat4::rotation_z(kHalfPi), .065f, red);
            float u = half * .08f;
            // Vapour lines loop off the crown and down between the vessels.
            Path v{{u, y, mid + r + .52f},
                   {u, y, mid + r + .74f},
                   {u, h - side * .16f, mid + r + .74f},
                   {u, h - side * .16f, .9f},
                   {u - .4f, h - side * .16f, .9f}};
            p.of(vapour).pipe(v, .048f, .16f, 14);
        }
        for (int i = 0; i < std::max(1, count - 1); i++) {
            float y = count == 1 ? r + .7f : row(i) + pitch * .5f;
            p.pipe({{x + .5f, y, .52f}, {west, y, .52f}, {west, front + r + .6f, .52f}}, .085f, .24f, 18);
            p.in(facing({x + .5f, y, .52f}, X)).drum(.15f, .15f, -.02f, .04f, 24);
            for (float s : {-.55f, -.02f, .62f}) flange(p, {half * s, y, .52f}, X, .085f);
            valve(p, at(-half * .3f, y, .52f), .085f, liquid);
            p.of(vapour).pipe(
                {{half * .08f, y - .16f, .9f}, {west - .3f, y - .16f, .9f}, {west - .3f, front + r + .6f, .9f}}, .05f,
                .2f, 14);
            valve(p, at(-half * .55f, y - .16f, .9f), .05f, vapour);
            for (float s = x + .1f; s > west + .3f; s -= 2.1f) { // Goalpost supports.
                auto g = p.of(grey);
                g.box({s, y + .2f, .3f}, {.07f, .07f, 1.05f});
                g.box({s, y - .36f, .3f}, {.07f, .07f, 1.05f});
                g.box({s, y - .08f, .39f}, {.06f, .64f, .08f});
                g.box({s, y - .08f, .81f}, {.06f, .64f, .07f});
                p.of(concrete).box({s, y - .08f, -.13f}, {.34f, .9f, .4f}, .02f);
                p.of(zinc).in(at(s, y, .52f) * Mat4::rotation_y(kHalfPi)).hoop(.092f, 0, .008f, 18, 5);
            }
        }
        skid(west, front + r + .6f);
    }

    void skid(float x, float y) {
        auto p = group("Pump skid", grey, pump);
        auto f = p.in(at(x + .6f, y + .55f, 0));
        f.of(concrete).box({.35f, 0, -.12f}, {2.5f, 1.1f, .62f}, .03f);
        for (float e : ends) f.wide({-.75f, e * .32f, .26f}, {1.45f, e * .32f, .26f}, .12f, .08f, .007f, .009f);
        f.of(liquid)
            .in(at(-.6f, 0, .56f) * Mat4::rotation_y(kHalfPi))
            .turn({{0, -.16f}, {.19f, -.16f}, {.24f, -.09f}, {.24f, .09f}, {.19f, .16f}, {.08f, .2f}, {.08f, .4f}}, 28);
        f.of(yellow).in(at(-.6f, 0, .56f) * Mat4::rotation_y(kHalfPi)).drum(.14f, .14f, .34f, .72f, 20);
        auto motor = f.in(at(.18f, 0, .56f) * Mat4::rotation_y(kHalfPi));
        motor.drum(.19f, .19f, 0, .74f, 28);
        for (int i = 0; i < 24; i++)
            motor.in(Mat4::rotation_z(i * kTwoPi / 24)).box({.2f, 0, .37f}, {.045f, .007f, .66f});
        motor.drum(.21f, .17f, .74f, .86f, 28);
        motor.box({-.24f, 0, .34f}, {.13f, .2f, .24f}, .01f);
        f.box({-.6f, 0, .36f}, {.2f, .3f, .16f});
        f.box({.55f, 0, .34f}, {.6f, .34f, .1f});
        auto l = p.of(liquid);
        l.pipe({{x, y - .02f, .52f}, {x, y + .55f, .52f}, {x + .05f, y + .55f, .52f}}, .085f, .2f, 16);
        l.pipe({{x + .05f, y + .55f, .8f},
                {x + .05f, y + .55f, 1.25f},
                {x + .05f, y + 1.5f, 1.25f},
                {x + .05f, y + 1.5f, -.4f}},
               .06f, .18f, 16);
        flange(l, {x + .05f, y + .55f, .84f}, Z, .06f);
        flange(l, {x + .05f, y + 1.5f, .52f}, Z, .06f);
        p.of(vapour).pipe({{x - .3f, y, .9f}, {x - .3f, y + 1.5f, .9f}, {x - .3f, y + 1.5f, -.4f}}, .05f, .18f, 14);
        p.of(black).in(facing({x + .05f, y + .97f, 1.42f}, Y)).drum(.075f, .075f, -.02f, .03f, 22);
        p.of(zinc).rod({x + .05f, y + .97f, 1.28f}, {x + .05f, y + .97f, 1.36f}, .012f, 6);
        // Emergency stop, extinguisher cabinet and earthing reel by the skid.
        auto post = p.in(at(x + 2.6f, y + 1.1f, 0));
        post.box({0, 0, .62f}, {.08f, .08f, 1.7f});
        post.of(red).box({0, .1f, 1.1f}, {.36f, .2f, .62f}, .02f);
        post.of(yellow).box({0, .07f, 1.62f}, {.16f, .1f, .16f}, .01f);
        post.of(red).in(facing({0, .12f, 1.62f}, Y)).drum(.035f, .045f, 0, .03f, 16);
    }

    // The gangway crosses both crowns and descends beside the front vessel.
    void crossover() {
        auto s = group("Crossover steelwork", yellow, walk);
        float x = half * .36f, w = .92f, front = row(count - 1) + r + .5f, back = row(0) - r * .35f;
        auto frame = s.of(grey);
        for (float e : ends)
            frame.wide({x + e * w * .5f, back, deck - .13f}, {x + e * w * .5f, front + .95f, deck - .13f}, .18f, .09f,
                       .007f, .01f);
        int bays = std::max(2, int(std::lround((front + .95f - back) / 1.02f)));
        float bay = (front + .95f - back) / bays;
        for (int i = 0; i < bays; i++) grate(s.of(zinc), at(x, back + (i + .5f) * bay, deck), w, bay * .99f);
        for (int i = 0; i <= bays; i++)
            frame.bar({x - w * .5f, back + i * bay, deck - .1f}, {x + w * .5f, back + i * bay, deck - .1f}, .05f, .07f);
        for (int i = 0; i < count; i++) // Short stools stand on doubler plates on the crown.
            for (float e : ends)
                for (float d : {-.55f, .55f}) {
                    float z = mid + std::sqrt(r * r - d * d);
                    frame.box({x + e * w * .5f, row(i) + d, (z + deck - .2f) * .5f},
                              {.09f, .09f, deck - .2f - z + .03f});
                    frame.of(paint).box({x + e * w * .5f, row(i) + d, z + .004f}, {.26f, .26f, .05f});
                }
        rail(s, {{x - w * .5f, front + .95f, deck},
                 {x - w * .5f, back, deck},
                 {x + w * .5f, back, deck},
                 {x + w * .5f, front, deck}});
        rail(s, {{x - w * .5f, front + .95f, deck}, {x + w * .5f, front + .95f, deck}});

        int n = std::lround(deck / .2f);
        float rise = deck / n, going = .24f, run = (n - 1) * going, y = front + .48f, x0 = x + w * .5f;
        for (int i = 1; i < n; i++) {
            float u = x0 + run - (i - 1) * going - going * .5f;
            grate(s.of(zinc), at(u, y, i * rise), going + .02f, .8f);
            s.box({u + going * .5f, y, i * rise - .012f}, {.03f, .8f, .03f});
        }
        for (float e : ends) {
            Vec3 a{x0, y + e * .42f, deck - .06f}, b{x0 + run + .1f, y + e * .42f, .06f};
            s.wide(a, b, .22f, .07f, .007f, .009f);
            float slope = (a.z - b.z) / (b.x - a.x);
            rail(s, {{x0 + .06f, a.y, deck - .06f * slope + .06f}, {x0 + run, a.y, b.z + .1f * slope}}, 1, false,
                 1.15f);
        }
        s.of(concrete).box({x0 + run + .1f, y, -.12f}, {.7f, 1.2f, .36f}, .02f);
        // Landing trestle.
        for (float ex : ends)
            for (float ey : {-.4f, .45f}) {
                Vec3 q{x + ex * w * .5f, y + ey, 0};
                frame.wide(q + Z * .06f, q + Z * (deck - .22f), .12f, .12f, .008f, .01f, X);
                frame.box(q + Z * .07f, {.24f, .24f, .02f});
                s.of(concrete).box(q - Z * .13f, {.4f, .4f, .42f}, .02f);
                for (float e : ends) bolt(frame, q + Vec3{e * .085f, .08f, .08f}, Z, .018f);
            }
        for (float ey : {-.4f, .45f}) {
            frame.bar({x - w * .5f, y + ey, .5f}, {x + w * .5f, y + ey, deck * .52f}, .012f, .06f);
            frame.bar({x + w * .5f, y + ey, .5f}, {x - w * .5f, y + ey, deck * .52f}, .012f, .06f);
        }
    }

    void bollards() {
        auto b = group("Bollards", yellow, guard);
        auto post = [&](float x, float y, int id) {
            Rng q(seed.child("bollard", id));
            float tilt = q.range(-.03f, .03f), knock = q.chance(.16f) ? .09f * wear : 0, yaw = q.uniform() * kTwoPi;
            auto f = b.in(at(x, y, 0) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt + knock));
            f.drum(.084f, .084f, -.6f, 1.08f, 20);
            f.of(concrete).turn({{.084f, 1.08f}, {.07f, 1.115f}, {.04f, 1.137f}, {0, 1.143f}}, 20, true);
            for (float z : {.56f, .84f}) f.of(black).drum(.0855f, .0855f, z, z + .13f, 20);
            f.of(concrete).drum(.24f, .23f, -.3f, .035f, 24);
        };
        int id = 0;
        float x = reachx - .5f, y = reachy - .45f;
        int nx = std::max(4, int(std::lround(2 * x / 2.1f))), ny = std::max(3, int(std::lround(2 * y / 1.75f)));
        for (int i = 0; i <= nx; i++) post(lerpf(-x, x, float(i) / nx), y, id++);
        for (int i = 0; i < ny; i++)
            for (float e : ends) post(e * x, lerpf(-y, y, float(i) / ny), id++);
    }

    void earthwork() {
        ground({}, {reachx, reachy}, .11f, [&](Vec3 p) {
            float front = p.y - (row(count - 1) + r);
            float lee = 1;
            for (int i = 0; i < count; i++)
                lee = std::min(lee, .84f + .16f * smoothstep(r * .6f, r * 1.1f, std::abs(p.y - row(i))));
            float track = smoothstep(.3f, .1f, std::abs(std::abs(front - 1.75f - .1f * std::sin(p.x * .4f)) - .78f));
            float west = -.5f * overall - .45f;
            float drip = smoothstep(.95f, .1f, std::hypot(p.x - west, (front - 1.1f) * .8f)) +
                         .5f * smoothstep(.5f, .05f, std::hypot(p.x - half * .3f, p.y - row(0)));
            return Vec2{lee * (1 + .13f * track), wear * .7f * drip};
        });
        carpet("yard", int(34 * reachx * reachy), [&](Rng &q, Vec3 &p, Vec3 &) {
            float x = q.range(-1.f, 1.f), y = q.range(-1.f, 1.f);
            p = {x * (reachx - .4f), y * (reachy - .4f), .014f};
            return gradient_noise(p * .9f) > -.25f;
        });
        auto edge = [&](Rng &q, Vec3 &p, float off) {
            float s = q.range(-1.f, 1.f), e = q.chance(.5f) ? 1.f : -1.f;
            bool longside = q.chance(reachx / (reachx + reachy));
            p = longside ? Vec3{s * reachx, e * (reachy + off), -.015f} : Vec3{e * (reachx + off), s * reachy, -.015f};
        };
        strew("spill", 3400, .036f, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.normal(-.12f, .2f));
            return true;
        });
        sprout("edge grass", 420, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.range(-.35f, .3f));
            return gradient_noise(p * .5f) > -.08f;
        });
        for (int i = 0; i < count; i++)
            sprout(("belly weeds " + std::to_string(i)).c_str(), 60, [&](Rng &q, Vec3 &p) {
                float x = q.range(-half, half), y = q.normal(row(i), .8f);
                p = {x, y, .01f};
                return gradient_noise(p * 1.1f) > .06f && std::abs(std::abs(x) - saddle) > .7f;
            });
        site({}, {reachx - .1f, reachy - .1f}, mid + r, std::max(70.f, reachx * 2));
    }

    void build() {
        for (int i = 0; i < count; i++) vessel(i);
        manifold();
        crossover();
        bollards();
        earthwork();
        double area = kTwoPi * r * 2 * half + 4 * kPi * r * r;
        double cradle = 1.86 * r * .5 * (clear + .35 * r + .7);
        deliver(count * (area * .019 * 7850 * 1.08 + 2 * cradle * 2400) + 3800);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "horizontal_propane_bullet_tank";
    out.category = "structure.industrial";
    Bullets(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "horizontal_propane_bullet_tank", "structure.industrial",
    "Paired LPG bullet tanks on concrete saddles with relief stacks, crossover stair and transfer manifold", generate)
