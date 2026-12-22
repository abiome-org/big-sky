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
            {'V', {{{0, 1.6f}, {.5f, 0}, {1, 1.6f}}}},
            {'S',
             {{{.95f, 1.6f},
               {.2f, 1.6f},
               {0, 1.4f},
               {0, 1.05f},
               {.2f, .85f},
               {.75f, .75f},
               {.95f, .55f},
               {.95f, .2f},
               {.75f, 0},
               {0, 0}}}},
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

struct Sphere : Yard {
    float r = clampf(params.get_float("diameter", 12), 7, 24) * .5f;
    float clear = clampf(params.get_float("clearance", 1.9f), 1.2f, 4);
    int legs =
        std::clamp(int(std::lround(params.get_float("legs", 8 + 2 * std::max(0.f, std::round((r - 6) * .7f))))), 6, 16);
    float mid = clear + r, top = clear + 2 * r; // Equator and crown elevations.
    float post = clampf(.047f * r + .03f, .24f, .5f), pier = .42f;
    float gap = .46f; // Stair clearance outside the plate.
    float yard = r + 3.1f;

    PartId base = out.register_part("Octagonal column piers", "vessel.foundation");
    PartId plate = out.register_part("Butt welded pressure shell", "vessel.shell");
    PartId column = out.register_part("Tubular support columns", "vessel.support");
    PartId tie = out.register_part("Tension rod bracing", "vessel.bracing");
    PartId stair = out.register_part("Meridian stair and crown platform", "structure.stair");
    PartId relief = out.register_part("Safety valves and vent stacks", "industrial.valve");
    PartId line = out.register_part("Liquid and vapour lines", "industrial.pipe");
    PartId deluge = out.register_part("Water spray rings", "industrial.fire_protection");
    PartId sign = out.register_part("Identification", "industrial.sign");
    PartId kerb = out.register_part("Spill kerb", "ground.curb");

    Vec3 tone =
        clamp({params.get_float("paint_r", .64f), params.get_float("paint_g", .635f), params.get_float("paint_b", .6f)},
              0, .85f);
    MaterialId paint = finish("reflective_enamel", tone, luminance(tone) * 1.03f, .36f, 0, .3f);
    MaterialId grey = finish("structural_grey", {.27f, .28f, .285f}, .29f, .48f, 0, .1f);
    MaterialId bronze = finish("spray_bronze", {.36f, .2f, .075f}, .5f, .36f, .8f);
    MaterialId fireproof = proofing();

    using Yard::Yard;

    MaterialId proofing() {
        auto m = out.custom_materials.get(concrete);
        m.name = "cementitious_fireproofing";
        m.reflectance = Spectrum12::from_rgb_and_nir({.33f, .315f, .28f}, .36f);
        m.bump_strength = .3f;
        return out.custom_materials.register_material(m);
    }
    Vec3 dir(float lon, float lat) const { return radial(lon, std::cos(lat), std::sin(lat)); }
    Vec3 surface(float lon, float lat, float off = 0) const { return dir(lon, lat) * (r + off) + Z * mid; }

    // Plate layout: an equatorial course of petals between two temperate
    // courses, closed by three-piece crown and sump plates.
    static constexpr std::array<float, 4> belts{-.95f, -.36f, .36f, .95f};
    int petals(int zone) const { return zone == 2 ? 2 * legs : zone == 1 || zone == 3 ? legs + 4 : 3; }

    void shell() {
        Vec3 shift = Rng(seed.child("shell")).unit_sphere() * 31;
        auto lats = spaced(-kHalfPi + .004f, kHalfPi - .004f, 170);
        auto coated = [&](float lon, float lat) {
            Vec3 n = dir(lon, lat), p = n * r;
            int zone = 0;
            while (zone < 4 && lat > belts[zone]) zone++;
            float count = petals(zone), u = lon / kTwoPi * count + .31f * zone;
            float cell = std::floor(u), f = u - cell;
            float ring = 9;
            for (float b : belts) ring = std::min(ring, std::abs(lat - b) * r);
            float joint = std::min(ring, std::min(f, 1 - f) * kTwoPi / count * r * std::cos(lat));
            float shade = value_noise(Vec3{std::fmod(cell, count) * 5, zone * 9.f, 3} + shift) - .5f;
            // Rain sheets off the crown, then follows the meridians to the drip line below the equator.
            float side = std::cos(lat);
            float runs = gradient_noise(Vec3{n.x * 13, n.y * 13, lat * .7f} / std::max(.2f, side) + shift) +
                         .6f * gradient_noise(Vec3{n.x * 34, n.y * 34, lat * 1.3f} / std::max(.2f, side) + shift);
            float patch = fbm(p * .8f + shift, 4);
            float belly = smoothstep(.1f, -.75f, lat), dust = smoothstep(.95f, 1.5f, lat);
            float drip = smoothstep(.9f, .1f, lat) * smoothstep(-.8f, -.1f, lat);
            float grime = wear * (.13f + .95f * std::max(0.f, runs) * drip + .4f * belly * (.6f + patch) +
                                  .28f * dust * (.5f + patch));
            float seam = smoothstep(.14f, .02f, joint);
            float oxide =
                wear * .5f *
                (smoothstep(.31f, .47f, patch + .09f * runs) + .8f * seam * smoothstep(.08f, .35f, patch + .3f * runs));
            Vec3 c = tone * (1 + .07f * shade + .05f * patch - .05f * seam);
            c = lerp(c, c * Vec3{.6f, .55f, .46f}, saturate(grime));
            c = lerp(c, {.16f, .068f, .031f}, saturate(oxide));
            c = lerp(c, {.022f, .02f, .019f}, saturate(env.burn_severity * (1.2f - .5f * lat + patch)));
            float bow = .008f * shade - .004f * smoothstep(.25f, 0, joint);
            return Skin{n * (r + bow) + Z * mid, Vec4(c, luminance(c) * 1.04f), .2f * saturate(grime), 0};
        };
        shop.push_back(skin("Pressure shell", paint, plate, spaced(0, kTwoPi, 440), lats, true, coated));
        for (int i = 0; i < int(100 * wear); i++) {
            Rng q(seed.child("break", i));
            float lon = q.uniform() * kTwoPi, lat = q.range(-.9f, 1.2f),
                  size = .06f + .34f * std::pow(q.uniform(), 2.2f);
            bool seam = q.chance(.55f);
            float off = q.range(-.02f, .02f);
            if (seam) lat = belts[q.range_int(0, 3)] + off;
            blemish(paint, plate, size, seed.child("scab", i), [&](float x, float y) {
                float b = lon + x / (r * std::cos(lat));
                Skin s = coated(b - kTwoPi * std::floor(b / kTwoPi), lat + y / r);
                s.p += dir(lon, lat) * .002f;
                return s;
            });
        }
        auto w = group("Weld caps", paint, plate);
        for (float b : belts)
            w.in(at(0, 0, mid)).hoop((r - .001f) * std::cos(b), (r - .001f) * std::sin(b), .009f, 180, 5);
        for (int zone = 0; zone < 5; zone++) {
            float lo = zone ? belts[zone - 1] : -kHalfPi, hi = zone < 4 ? belts[zone] : kHalfPi;
            for (int i = 0; i < petals(zone); i++) {
                float lon = (i - .31f * zone) * kTwoPi / petals(zone);
                Path p;
                for (float lat : spaced(lo, hi, 14)) p.push_back(surface(lon, lat, -.001f));
                w.pipe(p, .009f, 0, 5);
            }
        }
    }

    void supports() {
        auto g = group("Columns and piers", grey, column);
        float turn = kPi / legs, c = r - .06f;
        for (int i = 0; i < legs; i++) {
            float a = i * kTwoPi / legs + turn;
            auto f = g.in(Mat4::rotation_z(a) * at(c, 0, 0));
            f.as(base)
                .of(concrete)
                .in(Mat4::rotation_z(kPi / 8))
                .turn({{post * 2.35f, -.9f}, {post * 2.35f, pier - .05f}, {post * 2.22f, pier}, {0, pier}}, 8);
            f.of(fireproof).drum(post + .055f, post + .055f, pier + .06f, mid - .34f * r, 32);
            f.of(fireproof).drum(post + .055f, post + .01f, mid - .34f * r, mid - .34f * r + .07f, 32);
            f.of(paint).drum(post, post, mid - .34f * r, mid + .2f * post, 32);
            // Closed column head trimmed to the shell above the equator.
            f.of(paint).turn({{post, mid + .2f * post},
                              {post * .93f, mid + .55f * post},
                              {post * .7f, mid + .85f * post},
                              {post * .38f, mid + 1.02f * post},
                              {0, mid + 1.08f * post}},
                             28, true);
            f.box({0, 0, pier + .02f}, {post * 3.1f, post * 3.1f, .036f}, .004f);
            for (int k = 0; k < 4; k++) {
                auto q = f.in(Mat4::rotation_z(k * kHalfPi));
                q.box({post * 1.28f, 0, pier + .16f}, {post * .5f, .018f, .26f});
                bolt(q, {post * 1.36f, post * 1.36f, pier + .038f}, Z, .034f);
            }
            f.in(at(post * 1.02f, 0, 0))
                .of(zinc)
                .pipe({{.06f, .1f, 1}, {.06f, .1f, pier + .1f}, {post * 1.5f, .1f, pier}, {post * 1.5f, .1f, -.1f}},
                      .009f, 0, 6);

            // Crossed rods act only in tension. Turnbuckles take up the slack.
            auto r1 = g.as(tie);
            float b = a + kTwoPi / legs, lo = pier + .55f, hi = mid - .42f * r;
            Vec3 across = normalize(radial(b) - radial(a));
            for (float e : ends) {
                Vec3 from = radial(e < 0 ? a : b, c, lo), to = radial(e < 0 ? b : a, c, hi);
                from += across * (-e * (post + .1f));
                to += across * (e * (post + .1f));
                Vec3 out = radial(.5f * (a + b), e * .035f);
                Vec3 u = normalize(to - from);
                r1.rod(from + out, to + out, .021f, 8);
                Vec3 m = lerp(from, to, .5f - e * .14f) + out;
                r1.of(zinc).rod(m - u * .17f, m + u * .17f, .038f, 6);
                for (Vec3 q : {from, to}) {
                    float s = q.z < mid * .5f ? 1.f : -1.f;
                    r1.of(grey).bar(q + out + u * (.12f * s), q + out - u * (.2f * s), .018f, .13f);
                    bolt(r1, q + out + radial(.5f * (a + b), .012f), radial(.5f * (a + b)), .02f);
                }
            }
        }
    }

    // March the stair up a helix and then over the crown. The inner stringer
    // holds a constant clearance from the plate as the going stays level.
    void access() {
        float rise = .195f, going = .255f, width = .74f, shellR = r + gap, floor = top + .42f;
        float a = deg_to_rad(params.get_float("stair_deg", 28));
        Path in, outer;
        Vec3 p = radial(a, shellR, 0);
        in.push_back(p);
        outer.push_back(radial(a, shellR + width, 0));
        while (p.z < floor - .05f && in.size() < 400) {
            float up = p.z - mid, z = rise;
            float now = std::sqrt(std::max(0.f, shellR * shellR - std::max(0.f, up) * std::max(0.f, up)));
            if (now < 1.5f) break;
            float next = std::sqrt(std::max(0.f, shellR * shellR - std::pow(std::max(0.f, up + z), 2.f)));
            float inward = now - next;
            if (inward > going) { // The crown is flatter than the stair, so ease the risers.
                next = now - going;
                z = std::sqrt(shellR * shellR - next * next) - up;
                inward = going;
            }
            a += std::sqrt(std::max(0.f, going * going - inward * inward)) / std::max(1.f, now);
            Vec3 q = radial(a, next, p.z + z), run = normalize((q - p) * Vec3{1, 1, 0});
            in.push_back(q);
            outer.push_back(q + cross(run, Z) * width);
            p = q;
        }
        outer[0] = in[0] + (outer[1] - in[1]);
        auto s = group("Spiral access stair", yellow, stair);
        uint32_t tread = item("Grating tread", [&](Prototype &q) {
            Rig t{q.meshes[0], zinc, stair};
            for (int i = 0; i < 8; i++) t.box({0, i * .034f - .119f, -.016f}, {width, .006f, .032f});
            for (int i = 0; i < 8; i++) t.box({i * .1f - .35f, 0, -.005f}, {.007f, .25f, .007f});
            t.box({0, .124f, -.012f}, {width, .024f, .026f});
        });
        for (size_t i = 1; i < in.size(); i++) {
            Vec3 w = normalize(outer[i] - in[i]), m = (in[i] + outer[i]) * .5f;
            place(tread, Mat4::from_basis(w, cross(w, Z) * -1, Z, m), touch(m, stair));
            for (const Path *side : {&in, &outer}) s.bar((*side)[i - 1] - Z * .03f, (*side)[i] - Z * .03f, .011f, .22f);
        }
        rail(s, in, .98f, false, 1.2f);
        rail(s, outer, .98f, false, 1.2f);
        s.of(concrete)
            .in(Mat4::from_basis(normalize(outer[0] - in[0]), cross(Z, normalize(outer[0] - in[0])), Z,
                                 (in[0] + outer[0]) * .5f))
            .box({0, 0, -.2f}, {1.1f, .9f, .5f}, .02f);
        for (size_t i = 6; i + 3 < in.size(); i += 7) {
            Vec3 u = in[i] - Z * .14f, v = outer[i] - Z * .14f, away = u - Z * mid;
            Vec3 foot = Z * mid + normalize(away) * r;
            bool low = u.z < mid;
            if (low) { // Below the equator the outer stringer stands on its own posts.
                if (i % 2 == 0) {
                    s.of(grey).wide({v.x, v.y, .05f}, v, .13f, .13f, .008f, .01f, X);
                    s.of(concrete).box({v.x, v.y, -.15f}, {.5f, .5f, .5f}, .02f);
                }
                Vec3 inner = {u.x, u.y, 0};
                if (i % 2 == 0) s.of(grey).wide(inner + Z * .05f, u, .13f, .13f, .008f, .01f, X);
                if (i % 2 == 0) s.of(concrete).box(inner - Z * .15f, {.42f, .42f, .5f}, .02f);
                s.of(grey).bar(u, v, .08f, .1f);
            } else {
                s.of(paint).bar(foot, u, .07f, .08f);
                s.of(paint).bar(foot, v, .07f, .08f);
                s.of(paint).bar(u, v, .07f, .08f);
                s.of(paint).in(facing(foot, away)).drum(.13f, .13f, -.01f, .014f, 20);
            }
        }
        crown(std::atan2(in.back().y, in.back().x), in.back().z);
    }

    void crown(float entry, float floor) {
        auto s = group("Crown platform", yellow, stair);
        float w = 1.5f;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                grate(s.of(zinc), Mat4::rotation_z(entry) * at(i - 1, j - 1, floor), .99f, .99f);
        auto f = s.in(Mat4::rotation_z(entry) * at(0, 0, floor));
        for (float x : {-w, -.5f, .5f, w}) f.of(paint).bar({x, -w, -.1f}, {x, w, -.1f}, .06f, .13f);
        for (float x : ends) {
            f.of(paint).bar({-w, x * w, -.1f}, {w, x * w, -.1f}, .012f, .16f);
            for (float y : ends)
                f.of(paint).rod({x * 1.2f, y * 1.2f, -.75f - gap * .4f}, {x * 1.2f, y * 1.2f, -.1f}, .045f, 10);
        }
        rail(f, {{w, .42f, 0}, {w, w, 0}, {-w, w, 0}, {-w, -w, 0}, {w, -w, 0}, {w, -.42f, 0}});

        // Dome manway, twin pilot-operated relief valves and tall vent stacks.
        auto v = f.as(relief).of(paint);
        v.drum(.36f, .36f, -.9f, .1f, 32);
        v.drum(.5f, .5f, .1f, .15f, 36);
        v.drum(.5f, .5f, .155f, .205f, 36);
        for (int i = 0; i < 16; i++) bolt(v, radial(i * kTwoPi / 16, .43f, .205f), Z, .022f);
        for (float e : ends) {
            auto q = v.in(at(-.88f, e * .72f, 0));
            q.rod({0, 0, -1}, {0, 0, .1f}, .1f, 20);
            flange(q, {0, 0, .1f}, Z, .1f);
            q.in(at(0, 0, .22f))
                .of(red)
                .turn({{.1f, -.08f}, {.17f, .05f}, {.17f, .24f}, {.11f, .34f}, {.09f, .72f}, {.05f, .78f}, {0, .8f}},
                      24, true);
            q.of(red).pipe({{0, 0, .34f}, {-.3f, 0, .34f}, {-.3f, 0, .7f}}, .085f, .15f, 16);
            flange(q, {-.3f, 0, .74f}, Z, .11f);
            q.pipe({{-.3f, 0, .76f}, {-.3f, 0, 3.35f}}, .12f, 0, 20);
            q.of(steel).in(at(-.3f, 0, 3.36f) * Mat4::rotation_y(.35f)).drum(.16f, .16f, 0, .012f, 20);
            for (float z : {1.4f, 2.7f}) q.of(zinc).bar({-.3f, 0, z}, {-.3f, -e * .72f, z}, .05f, .05f);
        }
        v.in(at(.9f, -.8f, 0)).of(zinc).pipe({{0, 0, -1}, {0, 0, .7f}}, .035f, 0, 10);
        v.in(at(.9f, -.8f, .72f) * Mat4::rotation_x(kHalfPi)).of(steel).drum(.11f, .11f, -.05f, .05f, 24);
        s.of(zinc).in(f.frame).pipe({{-w, .1f, 0}, {-w, .1f, 2.2f}}, .02f, 0, 6);
        s.of(red).in(f.frame * at(-w, .1f, 0)).drum(.07f, .055f, 2.2f, 2.36f, 12);
    }

    void piping() {
        auto p = group("Bottom manifold and vapour line", paint, line);
        MaterialId liquid = finish("liquid_line", {.3f, .31f, .31f}, .33f, .46f, 0, .1f);
        auto l = p.of(liquid);
        float bore = .15f, z = .72f, end = yard + .5f;
        // Sump nozzle, remote-operated root valve and the liquid header.
        p.in(at(0, 0, clear)).drum(.52f, .52f, -.03f, .1f, 36);
        l.pipe({{0, 0, clear + .1f}, {0, 0, z}, {0, end, z}, {0, end, -.7f}}, bore, .36f, 20);
        flange(l, {0, 0, clear - .16f}, Z, bore);
        for (float y : {1.15f, 2.6f, r + .9f})
            valve(l, at(0, y, z) * Mat4::rotation_z(kHalfPi), bore, y < 2 ? red : liquid);
        for (float y : {1.95f, 4.1f, r - .15f, r + 2.2f}) {
            flange(l, {0, y, z}, Y, bore);
            p.of(concrete).box({0, y + .3f, .1f}, {.5f, .3f, .9f}, .02f);
            p.of(grey).box({0, y + .3f, .555f}, {.3f, .2f, .02f});
        }
        l.pipe({{0, 3.35f, z}, {-1.4f, 3.35f, z}, {-1.4f, end, z}, {-1.4f, end, -.7f}}, .08f, .2f, 16);
        valve(l, at(-1.4f, r - .2f, z) * Mat4::rotation_z(kHalfPi), .08f, liquid);
        for (float y : {r - 1.6f, r + 1.7f}) {
            flange(l, {-1.4f, y, z}, Y, .08f);
            p.of(concrete).box({-1.4f, y + .3f, .11f}, {.4f, .28f, 1.02f}, .02f);
        }
        // Vapour balance line follows a meridian down from the crown.
        MaterialId vapour = finish("vapour_line", {.6f, .4f, .06f}, .5f, .45f, 0, .15f);
        float a = deg_to_rad(158);
        Path m{radial(a, .95f, top - .25f), radial(a, .95f, top + .2f)};
        for (float lat = 1.36f; lat > -.02f; lat -= .13f) m.push_back(surface(a, lat, .2f));
        m.push_back(radial(a, r + .2f, z));
        Vec3 turn = radial(a, r + .2f, z);
        m.push_back({-2.5f, turn.y, z});
        m.push_back({-2.5f, end, z});
        m.push_back({-2.5f, end, -.7f});
        p.of(vapour).pipe(m, .065f, .2f, 14);
        valve(p, at(-2.5f, r + .5f, z) * Mat4::rotation_z(kHalfPi), .065f, vapour);
        flange(p.of(vapour), {-2.5f, r - .2f, z}, Y, .065f);
        p.of(concrete).box({-2.5f, r + 1.5f, .12f}, {.36f, .26f, 1.05f}, .02f);
        for (float lat : {1.f, .55f, .1f}) p.of(paint).rod(surface(a, lat), surface(a, lat, .2f), .025f, 8);

        // Level gauge column between two small-bore tappings.
        float b = deg_to_rad(68);
        Vec3 lo = surface(b, -.75f), hi = surface(b, .5f);
        float x = r + .32f;
        p.of(zinc).pipe({lo, radial(b, x, lo.z), radial(b, x, hi.z), hi}, .024f, .09f, 8);
        for (int i = 0; i < 7; i++)
            p.of(steel).box(radial(b, x, lerpf(lo.z, hi.z, (i + 1) / 8.f)), {.09f, .09f, .5f}, .01f);
    }

    // Three spray rings: a crown weir, the equator and the lower temperate belt.
    void water() {
        auto w = group("Deluge piping", red, deluge);
        uint32_t nozzle = item("Spray nozzle", [&](Prototype &q) {
            Rig n{q.meshes[0], bronze, deluge};
            n.drum(.02f, .02f, -.02f, .06f, 8);
            n.drum(.012f, .034f, .06f, .1f, 10);
            n.drum(.034f, .034f, .115f, .12f, 10);
        });
        float a = deg_to_rad(205);
        for (auto [lat, off, n] : {std::array{1.12f, .3f, 16.f}, {.1f, .24f, 40.f}, {-.62f, .3f, 28.f}}) {
            float rr = (r + off) * std::cos(lat), z = mid + (r + off) * std::sin(lat);
            w.hoop(rr, z, lat > .5f ? .032f : .042f, 120, 10);
            for (int i = 0; i < int(n); i++) {
                float b = (i + .5f) * kTwoPi / n;
                Vec3 p = radial(b, rr, z), in = normalize(Z * mid - p);
                place(nozzle, facing(p + in * .03f, in), touch(p, deluge));
                if (i % 4 == 0) w.of(paint).rod(p, p + in * off, .014f, 6);
            }
        }
        Path up{radial(a, yard + .3f, -.5f), radial(a, yard + .3f, .5f), radial(a, r + .42f, .5f),
                radial(a, r + .42f, mid + .2f)};
        for (float lat = .2f; lat < 1.13f; lat += .13f) up.push_back(surface(a, lat, .34f));
        w.pipe(up, .06f, .22f, 14);
        for (float lat : {.1f, -.62f}) {
            float rr = (r + (lat > 0 ? .24f : .3f)) * std::cos(lat), z = mid + (r + .28f) * std::sin(lat);
            w.rod(radial(a, r + .42f, z), radial(a, rr, z), .045f, 10);
        }
        valve(w, Mat4::rotation_z(a) * at(r + 1.9f, 0, .5f), .06f, red);
        flange(w, radial(a, r + 1.1f, .5f), radial(a), .06f);

        for (float d : {-.55f, 2.4f}) { // Monitor guns at the kerb.
            auto h = w.in(Mat4::rotation_z(d + kPi * .5f) * at(yard + .15f, 0, 0));
            h.drum(.075f, .075f, -.4f, 1.05f, 16);
            h.drum(.13f, .13f, .28f, .33f, 18);
            h.of(steel).hoop(.14f, .8f, .012f, 20, 6);
            h.drum(.11f, .11f, 1.05f, 1.2f, 16);
            h.of(bronze).rod({0, 0, 1.2f}, {-.62f, 0, 1.62f}, .036f, 12);
            h.of(bronze).rod({-.62f, 0, 1.62f}, {-.8f, 0, 1.74f}, .055f, 12);
        }
    }

    void identity() {
        auto print = group("Stencil", black, sign);
        auto text = params.get_string("vessel_id", "V-" + std::to_string(501 + seed.child("id").value % 28));
        for (float a : {deg_to_rad(86.f), deg_to_rad(222.f)})
            letter(print, text, .17f * r, [&](float x, float y) {
                float lat = .4f + y / r;
                return surface(a + x / (r * std::cos(lat)), lat, .012f);
            });
    }

    void earthwork() {
        ground({}, Vec2(yard + .7f), .12f, [&](Vec3 p) {
            float d = length(Vec2{p.x, p.y});
            float shelter = .84f + .16f * smoothstep(r - 1, r + 1.2f, d);
            float leak = smoothstep(1.3f, .1f, std::hypot(p.x, p.y - 1.5f)) +
                         .6f * smoothstep(.8f, .1f, std::hypot(p.x + 1.4f, p.y - r));
            float track =
                smoothstep(.34f, .1f, std::abs(std::abs(p.x + 1.1f * std::sin(p.y * .16f) - r - 1.4f) - .82f));
            return Vec2{shelter * (1 + .12f * track), wear * .55f * leak};
        });
        auto k = group("Low spill kerb", concrete, kerb);
        for (int i = 0; i < 4; i++) {
            auto side = k.in(Mat4::rotation_z(i * kHalfPi) * at(yard - .1f, 0, 0));
            int n = std::max(2, int(yard / 1.5f));
            for (int j = 0; j < n; j++) {
                Rng q(seed.child("kerb", i * 50 + j));
                float l = 2 * (yard - .1f) / n, tilt = q.range(-.006f, .006f), tint = q.range(-.5f, .4f);
                side.in(Mat4::rotation_y(tilt))
                    .box({0, (j + .5f) * l - yard + .1f, -.08f}, {.2f, l - .012f, .72f}, .018f, tint);
            }
        }
        float area = yard - .5f;
        carpet("pad stone", 5200, [&](Rng &q, Vec3 &p, Vec3 &) {
            float x = q.range(-area, area), y = q.range(-area, area);
            p = {x, y, .014f};
            return gradient_noise(p * .9f) > -.25f && std::max(std::abs(x), std::abs(y)) < yard - .5f;
        });
        auto edge = [&](Rng &q, Vec3 &p, float off) {
            float s = q.range(-yard, yard);
            p = Mat4::rotation_z(q.range_int(0, 3) * kHalfPi).transform_point({yard + off, s, -.01f});
        };
        strew("spill", 2600, .042f, [&](Rng &q, Vec3 &p) {
            float off = q.normal(.35f, .28f);
            edge(q, p, off);
            return off > .05f;
        });
        sprout("kerb weeds", 260, [&](Rng &q, Vec3 &p) {
            float off = q.chance(.72f) ? q.range(.05f, .75f) : -.28f;
            edge(q, p, off);
            return gradient_noise(p * .55f) > -.02f;
        });
        for (int i = 0; i < legs; i++)
            sprout(("pier weeds " + std::to_string(i)).c_str(), 5, [&](Rng &q, Vec3 &p) {
                float a = i * kTwoPi / legs + kPi / legs, b = q.uniform() * kTwoPi;
                p = radial(a, r - .06f) + radial(b, post * 2.45f);
                return q.chance(.6f);
            });
        site({}, Vec2(yard + .5f), top, std::max(70.f, yard * 2.6f));
    }

    void build() {
        shell();
        supports();
        access();
        piping();
        water();
        identity();
        earthwork();
        deliver(4 * kPi * r * r * .038 * 7850 + legs * mid * kTwoPi * post * .012 * 7850 + legs * 2200.);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "spherical_lpg_hortonsphere";
    out.category = "structure.industrial";
    Sphere(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "spherical_lpg_hortonsphere", "structure.industrial",
    "Welded LPG storage sphere on braced tubular columns with meridian stair, relief stacks and deluge rings", generate)
