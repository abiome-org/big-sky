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
    MaterialId aluminum = finish("stucco_aluminium", {.55f, .56f, .565f}, .6f, .36f, .8f);
    MaterialId wool = finish("mineral_wool", {.31f, .245f, .13f}, .42f, .95f);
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

    // Insulated line: overlapped jacket sections under stainless bands. Every
    // section was rolled separately, so its sheen differs from the next. Loose
    // sections blow off in storms and leave the mineral wool bare.
    void lagging(const Rig &a, const Path &corners, float r, float bend, Seed key, float pitch = .92f) {
        constexpr int gores = 8;
        Path p = fillet(corners, bend, gores);
        int section = 0;
        for (size_t i = 0; i + 1 < p.size();) {
            // Elbow facets are much shorter than any straight, so gather them into one bend.
            size_t end = i + 1;
            float facet = .24f * bend;
            if (length(p[end] - p[i]) < facet)
                while (end + 1 < p.size() && length(p[end + 1] - p[end]) < facet) end++;
            bool elbow = end > i + 1;
            float l = length(p[i + 1] - p[i]);
            int n = elbow ? 1 : std::max(1, int(std::round(l / pitch)));
            for (int j = 0; j < n; j++) {
                Rng rng(key.child("lag", section++));
                float tone = rng.range(-.5f, .45f), swell = rng.range(0.f, .005f);
                bool lost = rng.chance(.3f * env.wind_damage);
                Path run(p.begin() + i, p.begin() + end + 1);
                if (!elbow) run = {lerp(p[i], p[end], float(j) / n), lerp(p[i], p[end], float(j + 1) / n)};
                MaterialId skin = lost ? wool : a.mat;
                a.add(hose(run, r + (lost ? -.02f : swell), 26, skin, a.part, false), tone);
                auto band = [&](Vec3 c, Vec3 d, float w) {
                    d = normalize(d) * w;
                    a.add(hose({c - d, c + d}, r + .0085f, 26, zinc, a.part));
                };
                band(run[0], run[1] - run[0], .012f);
                if (elbow)
                    for (size_t k = 2; k + 1 < run.size(); k += 2) band(run[k], run[k + 1] - run[k - 1], .006f);
                else if (l / n > .6f)
                    band((run[0] + run[1]) * .5f, run[1] - run[0], .008f);
            }
            i = end;
        }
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

struct Rack : Yard {
    float len = clampf(params.get_float("length", 18), 9, 60);
    float width = clampf(params.get_float("width", 5), 3.5f, 9);
    float high = clampf(params.get_float("height", 6.5f), 4.8f, 12);
    int bents = std::max(2, 1 + int(std::lround((len - 1.2f) / 5.6f)));
    float first = -.5f * len + .6f, bay = (len - 1.2f) / (bents - 1);
    float leg = .5f * width - .17f, pier = .38f;
    std::array<float, 2> tier{high - 2.15f, high - .06f}; // Top of steel.
    float bent(int i) const { return first + i * bay; }
    float midbay = bent((bents - 2) / 2) + .5f * bay; // The loops sit over a central bay.

    PartId base = out.register_part("Pier footings", "rack.foundation");
    PartId frame = out.register_part("Wide-flange bents and struts", "rack.frame");
    PartId brace = out.register_part("Bracing", "rack.bracing");
    PartId joint = out.register_part("Moment plates and bolting", "rack.connection");
    PartId line = out.register_part("Process and utility lines", "industrial.pipe");
    PartId shoe = out.register_part("Pipe shoes and guides", "industrial.pipe_support");
    PartId block = out.register_part("Isolation valves", "industrial.valve");
    PartId tray = out.register_part("Perforated cable trays", "industrial.cable_tray");
    PartId wire = out.register_part("Power and instrument cable", "industrial.cable");
    PartId ditch = out.register_part("Drain channel", "ground.drain");

    Vec3 coat = clamp(
        {params.get_float("paint_r", .105f), params.get_float("paint_g", .145f), params.get_float("paint_b", .148f)}, 0,
        .85f);
    MaterialId grey = structure();
    MaterialId white = finish("line_white", {.56f, .555f, .53f}, .56f, .42f, 0, .2f);
    MaterialId green = finish("water_green", {.05f, .16f, .085f}, .24f, .45f, 0, .2f);
    MaterialId buff = finish("line_primer", {.34f, .25f, .15f}, .4f, .55f);
    MaterialId bare = finish("bare_flange", {.3f, .3f, .295f}, .33f, .47f, .3f);

    // One pipe across the rack. A zero jacket means a bare, painted line.
    struct Service {
        int level;
        float y, r;
        MaterialId mat;
        bool lagged;
        MaterialId label;
        float valve; // Fraction along the segment, or below zero for none.
    };
    std::vector<Service> lines = services();

    using Yard::Yard;

    // Weathering exposes red oxide at edges, laps and column feet.
    MaterialId structure() {
        auto m = out.custom_materials.get(finish("structure_enamel", coat, luminance(coat) * 1.08f, .5f, 0, .1f));
        m.name = "weathered_structure_enamel";
        m.weathering_tint = {.17f, .062f, .025f};
        return out.custom_materials.register_material(m);
    }
    std::vector<Service> services() const {
        float k = width / 5;
        std::vector<Service> all{
            {0, -1.68f, .3f, aluminum, true, red, -1},    {0, -.98f, .125f, white, false, black, .2f},
            {0, -.36f, .22f, aluminum, true, yellow, -1}, {0, .5f, .27f, buff, false, green, .74f},
            {0, 1.42f, .15f, yellow, false, black, .24f}, {1, -1.72f, .23f, aluminum, true, green, -1},
            {1, -1.08f, .1f, red, false, white, .86f},    {1, -.42f, .2f, green, false, white, .13f},
            {1, .56f, .24f, aluminum, true, yellow, -1},  {1, 1.52f, .28f, aluminum, true, red, -1}};
        all.resize(std::clamp(int(std::lround(params.get_float("pipes", 10))), 2, 10));
        for (auto &s : all) s.y *= k;
        return all;
    }
    float lift(const Service &s) const { return s.lagged ? .12f : .012f; }
    float centre(const Service &s) const { return tier[s.level] + lift(s) + s.r; }

    void steelwork() {
        auto s = group("Bents", grey, frame);
        constexpr float d = .26f, b = .255f, web = .011f, t = .016f;
        for (int i = 0; i < bents; i++) {
            float x = bent(i);
            for (float e : ends) {
                float y = e * leg;
                s.wide({x, y, pier + .055f}, {x, y, tier[1] - .003f}, d, b, web, t, Y);
                foundation(s, x, y, i * 2 + (e > 0));
                for (float z : tier) // Column stiffeners line up with the beam flanges.
                    for (float q : {z - .012f, z - .3f})
                        for (float f : ends) s.box({x + f * .066f, y, q}, {.115f, d - 2 * t, .012f});
            }
            for (float z : tier) {
                float in = leg - .5f * d;
                s.wide({x, -in, z - .155f}, {x, in, z - .155f}, .31f, .2f, .009f, .015f);
                for (float e : ends) { // Bolted end plate.
                    auto p = s.as(joint).in(facing({x, e * in, z - .155f}, -e * Y));
                    p.box({0, -.03f, .01f}, {.215f, .46f, .02f}, .002f);
                    for (float u : {-.07f, .07f})
                        for (float v : {-.2f, -.11f, .06f, .14f}) bolt(p, {u, v - .015f, .02f}, Z, .019f);
                    s.bar({x, e * (in - .52f), z - .3f}, {x, e * (in + .01f), z - .8f}, .09f, .09f);
                }
            }
        }
        for (int i = 0; i + 1 < bents; i++)
            for (float e : ends) {
                float a = bent(i) + .008f, c = bent(i + 1) - .008f, y = e * leg;
                for (float z : {tier[0] - .62f, tier[1] - .14f}) {
                    s.wide({a, y, z}, {c, y, z}, .25f, .15f, .008f, .012f);
                    for (float x : {a + .11f, c - .11f}) {
                        s.as(joint).box({x, y + e * .012f, z}, {.2f, .012f, .18f}, .002f);
                        for (float v : {-.055f, .055f})
                            for (float u : {-.05f, .05f})
                                bolt(s.as(joint), {x + u, y + e * .018f, z + v}, e * Y, .017f);
                    }
                }
                // Intermediate beams halve the span between bents on the lower deck.
                if (e > 0) {
                    float x = .5f * (a + c);
                    s.wide({x, -leg, tier[0] - .1f}, {x, leg, tier[0] - .1f}, .2f, .13f, .007f, .011f);
                    for (float f : ends) s.box({x, f * leg, tier[0] - .35f}, {.12f, .12f, .32f});
                }
                if (i != 0 && i != bents - 2 && i != (bents - 2) / 2) continue;
                auto r = s.as(brace);
                bool cross = i != (bents - 2) / 2;
                float lo = pier + .5f, hi = tier[0] - .78f;
                if (cross) { // Crossed angles meet at a gusset.
                    if (i) continue;
                    for (float f : ends)
                        r.bar({f < 0 ? a + .13f : c - .13f, y + f * .012f, lo},
                              {f < 0 ? c - .13f : a + .13f, y + f * .012f, hi}, .012f, .1f);
                    for (float f : ends)
                        r.bar({f < 0 ? a + .13f : c - .13f, y + f * .035f, lo + .045f},
                              {f < 0 ? c - .13f : a + .13f, y + f * .035f, hi + .045f}, .07f, .01f);
                    r.box({.5f * (a + c), y, .5f * (lo + hi)}, {.32f, .03f, .32f});
                    for (float u : {-.09f, .09f})
                        for (float v : {-.09f, .09f})
                            bolt(r, {.5f * (a + c) + u, y + e * .016f, .5f * (lo + hi) + v}, e * Y, .017f);
                    for (float x : {a + .2f, c - .2f})
                        for (float z : {lo + .06f, hi - .06f}) r.box({x, y, z}, {.3f, .012f, .32f});
                }
            }
        // Raised steel carries the arms of the expansion loops.
        float half = .5f * bay;
        for (float y : {-.31f * width, .06f * width}) {
            float z = tier[1] + .93f;
            s.wide({midbay - half, y, z - .08f}, {midbay + half, y, z - .08f}, .16f, .15f, .007f, .01f);
            for (float e : ends) {
                s.wide({midbay + e * half, y, tier[1]}, {midbay + e * half, y, z - .16f}, .15f, .15f, .007f, .01f, Y);
                s.as(joint).box({midbay + e * half, y, tier[1] + .008f}, {.24f, .2f, .016f});
            }
        }
    }

    void foundation(const Rig &s, float x, float y, int id) {
        Rng q(seed.child("pier", id));
        float tint = q.range(-.4f, .3f), w = .62f;
        auto c = s.as(base).of(concrete);
        c.box({x, y, .5f * (pier - .9f)}, {w, w, pier + .9f}, .025f, tint);
        c.box({x, y, -.55f}, {1.7f, 1.7f, .5f}, .03f);
        c.box({x, y, pier + .017f}, {.44f, .44f, .04f}, .012f, .4f); // Dry-pack grout.
        s.as(joint).box({x, y, pier + .048f}, {.42f, .42f, .026f}, .003f);
        for (float u : ends)
            for (float v : ends) bolt(s.as(joint), {x + u * .165f, y + v * .165f, pier + .061f}, Z, .027f);
        if (id % 3 == 0)
            s.of(zinc).pipe({{x + .13f, y, pier + .5f},
                             {x + .24f, y, pier + .45f},
                             {x + w * .5f + .02f, y, pier - .02f},
                             {x + w * .5f + .03f, y, -.3f}},
                            .008f, 0, 6);
    }

    // Rust breaks through at column feet, along strut webs and on the bare lines.
    void corrosion() {
        for (int i = 0; i < int(64 * wear); i++) {
            Rng q(seed.child("scab", i));
            float e = q.chance(.62f) ? 1.f : -1.f, size = .03f + .11f * std::pow(q.uniform(), 1.8f);
            float x = bent(q.range_int(0, bents - 1)), z = pier + .14f + 1.6f * std::pow(q.uniform(), 2.f);
            float y = e * (leg + .1315f);
            x += q.range(-.05f, .05f);
            if (i % 3 == 1) { // Strut web.
                x = q.range(.06f, .94f) * (len - 1.2f) + first;
                z = tier[i % 2] - (i % 2 ? .1f : .6f);
                y = e * (leg + .0055f);
                size = std::min(size, .06f);
            }
            if (i % 3 != 2) {
                blemish(grey, frame, size, seed.child("oxide", i), [&](float u, float v) {
                    float w = i % 3 ? u : clampf(u, -.127f - (x - bentnear(x)), .127f - (x - bentnear(x)));
                    float t =
                        i % 3 ? clampf(v, tier[i % 2] - (i % 2 ? .24f : .72f) - z, .1f) : std::max(v, pier + .07f - z);
                    return Skin{{x - e * w, y, z + t}, Vec4(coat, luminance(coat) * 1.08f)};
                });
                continue;
            }
            const Service &s = lines[q.range_int(0, int(lines.size()) - 1)];
            if (s.lagged) continue;
            x = q.range(-.46f, .46f) * len;
            Vec4 tone(out.custom_materials.get(s.mat).reflectance.to_linear_srgb(),
                      out.custom_materials.get(s.mat).reflectance.nir_850nm());
            float a = kHalfPi - e * q.range(.2f, 1.6f);
            blemish(s.mat, line, .7f * s.r * (.3f + q.uniform()), seed.child("oxide", i), [&](float u, float v) {
                float t = a - e * v / s.r;
                return Skin{{x - e * u, s.y + (s.r + .0015f) * std::cos(t), centre(s) + (s.r + .0015f) * std::sin(t)},
                            tone};
            });
        }
    }
    float bentnear(float x) const { return first + bay * std::round((x - first) / bay); }

    // Lagged pipes slide on welded tees. Bare pipes sit on wear plates under U-bolts.
    void support(const Rig &s, float x, float y, float top, float r, bool lagged) {
        auto p = s.as(shoe).in(at(x, y, top));
        if (lagged) {
            p.of(steel).box({0, 0, .008f}, {.34f, .19f, .016f});
            p.of(steel).box({0, 0, .07f}, {.32f, .014f, .12f});
            for (float e : ends)
                p.of(zinc)
                    .in(at(e * .11f, 0, .12f + r) * Mat4::rotation_y(kHalfPi))
                    .drum(r + .012f, r + .012f, -.025f, .025f, 28);
            for (float e : ends) p.of(grey).box({0, e * .125f, .03f}, {.1f, .02f, .06f});
        } else {
            p.of(steel).box({0, 0, .005f}, {.16f, 1.2f * r, .012f});
            Path u{{0, -r - .012f, -.05f}};
            for (float t : spaced(0, kPi, 10))
                u.push_back({0, -(r + .012f) * std::cos(t), r + .012f + (r + .012f) * std::sin(t)});
            u.push_back({0, r + .012f, -.05f});
            p.of(zinc).pipe(u, .009f, 0, 6);
        }
    }

    void pipework() {
        auto p = group("Pipelines", white, line);
        float end = .5f * len;
        int loops = 0;
        for (size_t k = lines.size(); k-- > 0;) {
            const Service &s = lines[k];
            float z = centre(s), trim = s.lagged ? .42f : 0;
            float steelr = s.lagged ? s.r * .72f : s.r;
            auto a = p.of(s.mat);
            Path run{{-end + trim, s.y, z}, {end - trim, s.y, z}};
            bool loop = s.level == 1 && s.lagged && s.y > 0 && loops < 2;
            if (loop) {
                // Thermal growth is taken up by a raised loop over the other lines.
                float reach = .5f * bay - .62f - .72f * loops, up = tier[1] + .93f + .13f + s.r;
                float far = -.5f * width + .52f + .78f * loops;
                run = {run[0],
                       {midbay - reach, s.y, z},
                       {midbay - reach, s.y, up},
                       {midbay - reach, far, up},
                       {midbay + reach, far, up},
                       {midbay + reach, s.y, up},
                       {midbay + reach, s.y, z},
                       run[1]};
                for (float e : ends)
                    for (float y : {-.31f * width, .06f * width})
                        if (y > far + .3f) {
                            auto f = p.as(shoe).in(at(midbay + e * reach, y, up - s.r - .13f));
                            f.of(steel).box({0, 0, .01f}, {.2f, .3f, .02f});
                            f.of(steel).box({0, 0, .075f}, {.014f, .28f, .12f});
                        }
                loops++;
            }
            if (s.lagged)
                lagging(a, run, s.r, std::max(.3f, 1.7f * s.r), seed.child("line", k));
            else
                a.pipe(run, s.r, 0, 28);
            for (float e : ends) { // Break flange and blind at the module boundary.
                if (s.lagged) {
                    p.of(bare).rod({e * (end - trim - .01f), s.y, z}, {e * end, s.y, z}, steelr, 24);
                    p.of(zinc)
                        .in(facing({e * (end - trim), s.y, z}, e * X))
                        .drum(s.r + .004f, s.r + .004f, -.012f, .012f, 28);
                }
                auto f = p.of(s.lagged ? bare : s.mat);
                flange(f, {e * (end - .02f), s.y, z}, X, steelr);
                f.in(facing({e * end, s.y, z}, e * X))
                    .drum(steelr * 1.3f, steelr * 1.3f, -.02f, .012f + .03f * steelr, 30);
            }
            for (int i = 0; i < bents; i++) support(p, bent(i), s.y, tier[s.level], s.r, s.lagged);
            for (int i = 0; s.level == 0 && i + 1 < bents; i++)
                support(p, bent(i) + .5f * bay, s.y, tier[0], s.r, s.lagged);

            // Service bands follow the plant colour code.
            for (float u : {-.41f, .06f, .39f}) {
                float x = u * len;
                if (loop && std::abs(x - midbay) < .5f * bay) continue;
                auto c = p.in(at(x, s.y, z) * Mat4::rotation_y(kHalfPi));
                float r = s.r + (s.lagged ? .0105f : .002f);
                c.of(s.label).turn({{r, -.16f}, {r, .16f}}, 32);
                for (float e : ends) c.of(white).turn({{r, e * .2f - .03f}, {r, e * .2f + .03f}}, 32);
            }
            if (s.valve >= 0) {
                float x = (s.valve - .5f) * len, l = .19f + 1.05f * s.r;
                valve(p.as(block), at(x, s.y, z) * Mat4::rotation_x(s.level ? 0 : (s.y > 0 ? -kHalfPi : 0)), s.r,
                      k % 2 ? s.mat : bare);
                for (float e : ends) flange(a, {x + e * (l + .012f), s.y, z}, X, s.r);
            }
            for (float u : {-.27f, .3f}) // Field welds and mating flanges on the bare lines.
                if (!s.lagged) flange(a, {u * len + .23f * float(k % 4), s.y, z}, X, s.r);
        }
        drops(p);
    }

    // Branches come off the lower deck to a valve station at grade.
    void drops(const Rig &p) {
        for (size_t k : {size_t(4), size_t(1)}) {
            if (k >= lines.size()) continue;
            const Service &s = lines[k];
            float x = (k == 4 ? .31f : -.13f) * len, y = k == 4 ? leg - .5f : -leg + .62f, r = s.r * .62f,
                  z = centre(s);
            auto a = p.of(s.mat);
            a.in(at(x, s.y, z)).drum(s.r + .012f, r * 1.3f, -s.r - .1f, -.3f * s.r, 20);
            a.pipe({{x, s.y, z - .5f * s.r},
                    {x, s.y, z - s.r - .42f},
                    {x, y, z - s.r - .42f},
                    {x, y, .85f},
                    {x + 1.35f, y, .85f},
                    {x + 1.35f, y, -.5f}},
                   r, r * 2.8f, 18);
            valve(p.as(block), at(x, y, 1.75f) * Mat4::rotation_y(kHalfPi) * Mat4::rotation_x(k == 4 ? kPi : 0), r,
                  red);
            for (float e : ends) flange(a, {x, y, 1.75f + e * (.21f + 1.05f * r)}, Z, r);
            flange(a, {x + .72f, y, .85f}, X, r);
            a.in(facing({x, y, 2.45f}, k == 4 ? Y : -Y)).of(steel).drum(.065f, .065f, r + .04f, r + .09f, 20);
            a.of(zinc).rod({x, y, 2.45f}, {x, y + (k == 4 ? 1.f : -1.f) * (r + .05f), 2.45f}, .012f, 6);
            p.of(grey).as(shoe).box({x + .4f, y, .35f}, {.09f, .09f, .84f});
            p.of(concrete).as(base).box({x + .4f, y, -.1f}, {.4f, .4f, .4f}, .02f);
        }
    }

    // Slotted trays on outrigger brackets, with cable laid loosely between the ties.
    void trays() {
        auto s = group("Tray brackets", zinc, tray);
        constexpr float w = .46f;
        uint32_t panel = item("Perforated tray", [&](Prototype &q) {
            Rig t{q.meshes[0], zinc, tray};
            for (float e : ends) {
                t.box({0, e * w * .5f, .05f}, {1, .0025f, .1f});
                t.box({0, e * (w * .5f - .009f), .099f}, {1, .018f, .0025f});
            }
            for (int i = 0; i < 10; i++) t.box({i * .1f - .45f, 0, 0}, {.058f, w, .0022f});
            for (int i = 0; i < 6; i++) t.box({0, (i - 2.5f) * .088f, 0}, {1, .034f, .0024f});
        });
        std::array<CurveSet, 3> cable;
        MaterialId jackets[] = {black, finish("cable_grey", {.16f, .165f, .17f}, .2f, .55f),
                                finish("cable_orange", {.42f, .12f, .02f}, .5f, .5f)};
        for (int i = 0; i < 3; i++) {
            cable[i].name = "Tray cable";
            cable[i].type = CurveSet::CurveType::RoundBSpline;
            cable[i].material = jackets[i];
            cable[i].part = wire;
        }
        float end = .5f * len;
        for (int row = 0; row < 3; row++) {
            float side = row < 2 ? 1.f : -1.f, y = side * (leg + .43f), z = tier[1] - .72f - .52f * (row % 2);
            for (int i = 0; i < bents; i++) {
                float in = side * (leg + .13f);
                s.of(grey).bar({bent(i), in, z - .035f}, {bent(i), y + side * .27f, z - .035f}, .05f, .06f);
                s.of(grey).bar({bent(i), in, z - .33f}, {bent(i), y + side * .2f, z - .06f}, .04f, .04f);
                s.of(grey).box({bent(i), in + side * .004f, z - .18f}, {.14f, .012f, .42f});
            }
            int n = int(std::ceil(len));
            float l = len / n;
            for (int i = 0; i < n; i++) {
                float x = -end + (i + .5f) * l;
                place(panel, at(x, y, z) * Mat4::scale({l * .998f, 1, 1}), touch({x, y, z}, tray));
                if (i)
                    for (float e : ends) s.box({x - l * .5f, y + e * w * .5f, z + .05f}, {.14f, .007f, .07f});
                Rng q(seed.child("lid", row * 64 + i));
                float tone = q.range(-.4f, .4f);
                if (row == 0 && i > n * 2 / 3)
                    s.box({x, y, z + .104f}, {l * .995f, w + .012f, .003f}, 0, tone); // Sun cover.
            }
            for (int c = 0; c < 13; c++) {
                Rng q(seed.child("cable", row * 32 + c));
                float r = q.range(.008f, .021f), v = (c - 6) * .031f, tint = q.range(-.5f, .5f);
                int kind = q.chance(.12f) ? 2 : q.chance(.4f);
                Path run;
                std::vector<float> radii;
                for (float x = -end + .02f; x < end; x += .7f) {
                    float wander = q.normal(0, .016f), rise = q.range(0.f, .012f);
                    run.push_back({x, y + clampf(v + wander, -.2f, .2f), z + r + .004f + rise});
                    radii.push_back(r);
                }
                cable[kind].add_strand(run, radii, tint);
            }
            // Conduits leave the tray for the valve stations.
            float x = (row == 1 ? .28f : -.22f) * len, foot = side * (leg + .2f);
            s.pipe({{x, y - side * .1f, z + .03f}, {x, y - side * .1f, z - .25f}, {x, foot, z - .5f}, {x, foot, 1.3f}},
                   .017f, .12f, 8);
            s.of(grey).box({x, foot, 1.16f}, {.24f, .13f, .32f}, .012f);
            s.of(grey).box({x, foot, .45f}, {.06f, .06f, 1.15f});
        }
        for (auto &c : cable)
            if (!c.empty()) out.curves.push_back(std::move(c));
    }

    void earthwork() {
        Vec2 half{.5f * len + .55f, .5f * width + 2.1f};
        float gutter = -.5f * width - 1.35f;
        ground({}, half, .11f, [&](Vec3 p) {
            float track = smoothstep(.32f, .1f, std::abs(std::abs(p.y - .12f * std::sin(p.x * .4f)) - .82f));
            float drip = 0;
            for (auto &s : lines)
                if (s.valve >= 0)
                    drip = std::max(drip, smoothstep(.75f, .05f,
                                                     std::hypot(p.x - (s.valve - .5f) * len, p.y - s.y) +
                                                         .25f * gradient_noise(p * 3)));
            float lee = .88f + .12f * smoothstep(.45f * width, .6f * width, std::abs(p.y));
            return Vec2{lee * (1 + .16f * track), wear * .8f * drip};
        });
        // Precast channel units with slotted covers along the low side.
        auto d = group("Drain channel", concrete, ditch);
        int n = std::max(2, int(std::lround(len / 1.5f)));
        float l = len / n;
        for (int i = 0; i < n; i++) {
            Rng q(seed.child("channel", i));
            float tone = q.range(-.5f, .4f), dip = q.range(-.01f, .006f);
            auto u = d.in(at((i + .5f) * l - .5f * len, gutter, dip));
            for (float e : ends) u.box({0, e * .23f, -.17f}, {l - .012f, .1f, .44f}, .012f, tone);
            u.box({0, 0, -.33f}, {l - .012f, .4f, .1f}, 0, tone);
            for (int k = 0; k < 2; k++) grate(u.of(zinc), at((k - .5f) * l * .5f, 0, .044f), l * .49f, .37f);
        }
        carpet("corridor", int(58 * half.x * half.y), [&](Rng &q, Vec3 &p, Vec3 &) {
            float x = q.range(-1.f, 1.f), y = q.range(-1.f, 1.f);
            p = {x * (half.x - .35f), y * (half.y - .35f), .014f};
            float near = 9;
            for (int i = 0; i < bents; i++)
                near = std::min(near, std::max(std::abs(p.x - bent(i)), std::abs(std::abs(p.y) - leg)));
            return near > .55f && std::abs(p.y - gutter) > .5f && gradient_noise(p * .9f) > -.3f;
        });
        auto edge = [&](Rng &q, Vec3 &p, float off) {
            float s = q.range(-1.f, 1.f), e = q.chance(.5f) ? 1.f : -1.f;
            p = q.chance(.72f) ? Vec3{s * half.x, e * (half.y + off), -.015f}
                               : Vec3{e * (half.x + off), s * half.y, -.015f};
        };
        strew("spill", 3400, .036f, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.normal(-.12f, .2f));
            return true;
        });
        sprout("edge grass", 430, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.range(-.4f, .25f));
            return gradient_noise(p * .5f) > -.08f;
        });
        sprout("pier weeds", 110, [&](Rng &q, Vec3 &p) {
            float a = q.uniform() * kTwoPi;
            float e = q.chance(.5f) ? 1.f : -1.f;
            p = Vec3{bent(q.range_int(0, bents - 1)), e * leg, 0} + radial(a, .47f);
            return gradient_noise(p * 1.3f) > 0;
        });
        sprout("channel weeds", 90, [&](Rng &q, Vec3 &p) {
            float x = q.range(-.5f, .5f) * len;
            p = {x, gutter + (q.chance(.5f) ? .33f : -.33f), .01f};
            return gradient_noise(p * .8f) > .02f;
        });
        site({}, half - Vec2(.1f), high, std::max(70.f, len * 1.6f));
    }

    void build() {
        steelwork();
        pipework();
        corrosion();
        trays();
        earthwork();
        double steelmass = bents * (2 * high * 73. + 2 * width * 46.) + 4 * len * 30.;
        double pipes = 0;
        for (auto &s : lines) pipes += len * kTwoPi * s.r * (s.lagged ? .72 : 1.) * .009 * 7850 * 1.2;
        deliver(steelmass + pipes + bents * 2 * 1900. + 2600);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "pipe_rack_bridge_segment";
    out.category = "structure.industrial";
    Rack(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("pipe_rack_bridge_segment", "structure.industrial",
                    "Two-tier steel pipe rack with ten process lines, expansion loops, valve drops and cable trays",
                    generate)
