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

    // Rungs at 300 mm between flat stringers, with a hooped cage above 2.2 m.
    // The climber faces local -Z. Local Y is up from the foot.
    void ladder(const Rig &a, float h, bool cage = true) {
        for (float e : ends) a.box({e * .22f, h * .5f + .5f, 0}, {.012f, h + 1.1f, .062f});
        int n = int(h / .3f);
        for (int i = 1; i <= n; i++) a.rod({-.22f, i * .3f, 0}, {.22f, i * .3f, 0}, .0105f, 6);
        for (float y = .5f; y < h; y += 2.4f)
            for (float e : ends) a.bar({e * .22f, y, 0}, {e * .22f, y, -.24f}, .05f, .01f);
        if (!cage || h < 3) return;
        auto arc = [](float t) { return Vec3{.35f * std::cos(t), 0, .33f + .35f * std::sin(t)}; };
        int hoops = std::max(2, int((h - 1.2f) / 1.1f));
        for (int i = 0; i <= hoops; i++) {
            float y = lerpf(2.25f, h + 1.05f, float(i) / hoops);
            Vec3 last{-.22f, y, 0};
            for (int k = 0; k <= 12; k++) {
                Vec3 q = k == 12 ? Vec3{.22f, y, 0} : arc(kPi - kPi * (k - .5f) / 11) + Y * y;
                if (k == 0) q = {-.35f, y, .3f};
                a.in(Mat4{}).bar(last, q, .007f, .05f);
                last = q;
            }
        }
        for (int k = 0; k < 7; k++) {
            Vec3 q = arc(.08f + (kPi - .16f) * k / 6);
            a.rod(q + Y * 2.25f, q + Y * (h + 1.05f), .009f, 5);
        }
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

struct Column : Yard {
    float tall = clampf(params.get_float("height", 32), 18, 60);
    float r0 = clampf(params.get_float("diameter", 2.7f), 1.6f, 6) * .5f; // Stripping section.
    float r1 = r0 * clampf(params.get_float("top_ratio", .76f), .5f, 1);  // Rectifying section.
    int tiers = std::clamp(int(std::lround(params.get_float("platforms", 4))), 2, 7);
    float base = .62f, skirt = 3.7f, crown = tall - 2.75f;
    float neck = lerpf(skirt, crown, .485f), cone = 1.5f; // Swage between the two diameters.
    float ledge = 1.12f, overhead = deg_to_rad(322);
    float pipe_r = clampf(.27f * r0, .2f, .6f);
    float ex = r0 + 3.3f; // Exchanger bank centreline.
    Vec2 half{ex + 1.75f, 5.1f};

    PartId pedestal = out.register_part("Octagonal pedestal and plinths", "column.foundation");
    PartId support = out.register_part("Fireproofed skirt and anchor chairs", "column.skirt");
    PartId jacket = out.register_part("Insulated column shell", "column.shell");
    PartId deck = out.register_part("Service platforms", "structure.platform");
    PartId climb = out.register_part("Caged ladders", "structure.ladder");
    PartId line = out.register_part("Overhead and side draw lines", "industrial.pipe");
    PartId entry = out.register_part("Manways and nozzles", "industrial.nozzle");
    PartId heat = out.register_part("Shell and tube exchangers", "industrial.heat_exchanger");
    PartId pump = out.register_part("Bottoms pumps", "industrial.pump");
    PartId gauge = out.register_part("Instruments and lighting", "industrial.instrument");

    Vec3 sheen = clamp(
        {params.get_float("clad_r", .5f), params.get_float("clad_g", .51f), params.get_float("clad_b", .515f)}, 0, .9f);
    MaterialId clad = finish("column_cladding", sheen, luminance(sheen) * 1.06f, .37f, .78f);
    MaterialId grey = finish("structure_grey", {.2f, .215f, .22f}, .23f, .48f, 0, .12f);
    MaterialId bare = finish("heat_resistant_silver", {.34f, .345f, .34f}, .36f, .44f, .35f);
    MaterialId blue = finish("motor_blue", {.03f, .085f, .17f}, .13f, .45f, 0, .2f);
    MaterialId lens = finish("lamp_glass", {.6f, .6f, .55f}, .5f, .15f);
    MaterialId proofing = coat();

    using Yard::Yard;

    MaterialId coat() {
        auto m = out.custom_materials.get(concrete);
        m.name = "gunite_fireproofing";
        m.reflectance = Spectrum12::from_rgb_and_nir({.3f, .285f, .25f}, .33f);
        m.bump_strength = .34f;
        return out.custom_materials.register_material(m);
    }
    float shell(float z) const { return lerpf(r0, r1, smoothstep(neck, neck + cone, z)); }
    float tier(int i) const { return lerpf(base + 7.1f * tall / 32, crown - .75f, float(i) / (tiers - 1)); }
    float ladderaz(int i) const { return deg_to_rad(i % 2 ? 148.f : 96.f); }

    // Rolled jacket sheets lap downhill over mineral wool. Rain picks up
    // dirt at each lap, and storms peel loose panels off entirely.
    void vessel() {
        Vec3 shift = Rng(seed.child("clad")).unit_sphere() * 29;
        float course = 1.02f;
        int rows = std::max(4, int(std::lround((crown - skirt) / course)));
        course = (crown - skirt) / rows;
        auto sheet = [&](float a, float z, float &f, float &g) {
            float row = std::floor((z - skirt) / course), n = z < neck ? 4 : 3;
            float u = a / kTwoPi * n + .27f * std::fmod(row, 3.f), cell = std::floor(u);
            f = u - cell;
            g = (z - skirt) / course - row;
            return Vec3{std::fmod(cell, n) * 3.7f, row * 5.1f, 2} + shift;
        };
        std::vector<float> zs;
        for (int i = 0; i < rows; i++) // Pairs of rings at each lap keep its shadow line crisp.
            for (float g : {.004f, .02f, .11f, .24f, .4f, .56f, .72f, .86f, .96f, .996f})
                zs.push_back(skirt + (i + g) * course);
        shop.push_back(
            skin("Aluminium jacketing", clad, jacket, spaced(0, kTwoPi, 126), zs, true, [&](float a, float z) {
                float f, g;
                Vec3 id = sheet(a, z, f, g);
                float tone = value_noise(id) - .5f, r = shell(z), s = a * r;
                float runs = gradient_noise(Vec3{s * 5, z * .23f, 1} + shift) +
                             .6f * gradient_noise(Vec3{s * 13, z * .5f, 4} + shift);
                float dent = gradient_noise(Vec3{s * 1.6f, z * 1.7f, 7} + shift);
                bool lost = value_noise(id * 1.9f) < .42f * env.wind_damage;
                float below = 0; // Streaks start under platforms and at the sheet laps.
                for (int i = 0; i < tiers; i++)
                    if (z < tier(i)) below = std::max(below, std::exp((z - tier(i)) * .55f));
                float grime =
                    saturate(wear * (.14f + .85f * std::max(0.f, runs) * (.4f + below) + .4f * smoothstep(.9f, 1, g)));
                Vec3 c = sheen * (1 + .36f * tone + .07f * dent);
                c = lerp(c, c * Vec3{.5f, .45f, .38f}, grime);
                c = lerp(c, {.17f, .08f, .04f}, saturate(wear * .6f * smoothstep(.36f, .62f, runs) * (.3f + below)));
                float rr = r + .006f * (1 - g) + .0055f * dent + .004f * tone;
                if (lost) {
                    float edge = smoothstep(0, .05f, std::min({f, 1 - f, g * .4f, (1 - g) * .4f}));
                    c = lerp(c, Vec3{.27f, .205f, .105f} * (1 + 1.2f * dent + .5f * runs), edge);
                    rr -= .03f * edge * (1 + dent);
                }
                c = lerp(c, {.03f, .027f, .025f}, saturate(env.burn_severity * (1.35f - z / tall + .5f * runs)));
                return Skin{radial(a, rr, z), Vec4(c, luminance(c) * 1.06f), .2f * grime, 0};
            }));
        auto b = group("Jacket bands and trims", zinc, jacket);
        for (int i = 0; i <= 2 * rows; i++) {
            float z = skirt + i * course * .5f, r = shell(z) + .0095f, w = i % 2 ? .009f : .014f;
            float s = shell(z + w) - shell(z - w);
            b.turn({{r - s * .5f, z - w}, {r + s * .5f, z + w}}, 80);
            Rng q(seed.child("seal", i));
            float a = q.uniform() * kTwoPi;
            b.in(facing(radial(a, r, z), radial(a))).box({0, 0, .003f}, {.045f, .034f, .012f}, .003f); // Strap clip.
        }
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < 4; k++) {
                float z = skirt + (i + .12f) * course, n = z < neck ? 4 : 3;
                if (k >= n) continue;
                float a = (k - .27f * (i % 3)) * kTwoPi / n + .012f;
                for (int j = 0; j < 6; j++) {
                    float h = z + j * course * .15f;
                    bolt(b, radial(a, shell(h) + .004f, h), radial(a), .006f);
                }
            }
        std::vector<Vec2> head{{r1 + .012f, crown - .05f}};
        for (float t : spaced(0, 1.43f, 12))
            head.push_back({(r1 + .012f) * std::cos(t), crown + .55f * r1 * std::sin(t)});
        b.of(clad).turn(head, 64, true);
        for (int i = 0; i < 8; i++) { // Orange-peel seams over the top head.
            Path p;
            for (size_t k = 1; k + 1 < head.size(); k++)
                p.push_back(radial(i * kTwoPi / 8, head[k].x, head[k].y + .002f));
            b.pipe(p, .008f, 0, 5);
        }
    }

    void footing() {
        auto c = group("Pedestal", concrete, pedestal);
        float w = r0 + .62f;
        c.in(Mat4::rotation_z(kPi / 8))
            .turn({{w * 1.1f, -.95f}, {w * 1.1f, base - .11f}, {w * 1.1f - .035f, base - .075f}, {0, base - .075f}}, 8);
        c.turn({{r0 + .42f, base - .08f}, {r0 + .4f, base - .015f}, {0, base - .015f}}, 48); // Grout bed.
        auto s = group("Skirt", proofing, support);
        s.turn({{r0 + .045f, base + .3f}, {r0 + .045f, skirt - .06f}, {r0 - .02f, skirt + .02f}}, 72);
        s.of(grey).turn({{r0 + .01f, base}, {r0 + .01f, base + .32f}}, 72);
        s.of(grey).turn({{r0 + .34f, base - .02f}, {r0 + .34f, base + .025f}, {r0, base + .025f}}, 72);
        int n = std::max(12, 4 * int(std::lround(r0 * 3.7f)));
        for (int i = 0; i < n; i++) {
            auto k = s.of(grey).in(Mat4::rotation_z((i + .5f) * kTwoPi / n));
            for (float e : ends) k.box({r0 + .16f, e * .075f, base + .15f}, {.3f, .016f, .25f});
            k.box({r0 + .17f, 0, base + .285f}, {.31f, .2f, .028f}, .003f);
            k.of(steel).rod({r0 + .19f, 0, base}, {r0 + .19f, 0, base + .3f}, .02f, 8);
            bolt(k, {r0 + .19f, 0, base + .3f}, Z, .04f);
        }
        for (float a : {1.02f, 4.1f}) { // Access openings with a rolled sleeve.
            auto o = s.of(grey).in(facing(radial(a, r0 - .06f, base + 1.45f), radial(a)));
            o.turn({{.31f, 0}, {.31f, .2f}, {.29f, .2f}, {.29f, 0}}, 32);
            o.of(black).drum(.292f, .292f, .1f, .112f, 32);
        }
        for (int i = 0; i < 8; i++) {
            float a = (i + .5f) * kTwoPi / 8;
            auto o = s.of(grey).in(facing(radial(a, r0, skirt - .32f), radial(a)));
            o.turn({{.055f, 0}, {.055f, .11f}, {.045f, .11f}, {.045f, .02f}}, 14);
            o.of(black).drum(.046f, .046f, .05f, .055f, 14);
        }
        for (float a : {.6f, 3.4f})
            s.of(zinc).pipe({radial(a, r0 + .36f, base + .12f), radial(a, r0 + .5f, base),
                             radial(a, w * 1.1f, base - .05f), radial(a, w * 1.12f, -.2f)},
                            .01f, 0, 6);
    }

    void platforms() {
        auto s = group("Platform steelwork", yellow, deck);
        auto l = group("Ladders", yellow, climb);
        constexpr int bays = 20;
        float step = kTwoPi / bays;
        for (int i = 0; i < tiers; i++) {
            float z = tier(i), in = shell(z) + .1f, rim = shell(z) + ledge;
            if (i + 1 == tiers) rim += .12f;
            uint32_t wedge = item("Grating wedge " + std::to_string(int(in * 1000)), [&](Prototype &q) {
                Rig g{q.meshes[0], zinc, deck};
                int n = std::max(6, int(step * .5f * (in + rim) / .034f));
                for (int k = 0; k <= n; k++) {
                    float a = (float(k) / n - .5f) * step * .99f;
                    g.in(Mat4::rotation_z(a)).box({.5f * (in + rim), 0, -.015f}, {rim - in, .0055f, .03f});
                }
                for (int k = 0; k <= 9; k++) {
                    float q0 = lerpf(in + .01f, rim - .01f, k / 9.f), a = step * .495f;
                    g.bar(radial(-a, q0, -.004f), radial(a, q0, -.004f), .007f, .008f);
                }
            });
            float hatch = i ? ladderaz(i) : ladderaz(0);
            auto open = [&](float a) {
                auto near = [&](float b, float w) { return std::abs(std::remainder(a - b, kTwoPi)) < w; };
                return near(hatch, step * .62f) || (near(overhead, step * .9f) && z < crown);
            };
            // Contiguous runs of bays become separate decks, each with its own rail.
            int first = 0;
            while (!open((first - .5f) * step) || open((first + .5f) * step)) first++;
            for (int k = 0; k < bays;) {
                float a = (first + k) * step;
                if (open(a + step * .5f)) {
                    k++;
                    continue;
                }
                int n = 0;
                while (k + n < bays && !open(a + (n + .5f) * step)) {
                    place(wedge, Mat4::translation(Z * z) * Mat4::rotation_z(a + (n + .5f) * step),
                          touch(radial(a + n * step, rim, z), deck));
                    n++;
                }
                float b = a + n * step;
                Path path{radial(a, in, z)};
                for (int j = 0; j <= 3 * n; j++) path.push_back(radial(lerpf(a, b, j / (3.f * n)), rim, z));
                path.push_back(radial(b, in, z));
                rail(s, path, 1.07f, true, 1.1f);
                for (int j = 0; j < 3 * n; j++)
                    for (float q : {in, rim - .02f})
                        s.of(grey).bar(radial(lerpf(a, b, j / (3.f * n)), q, z - .1f),
                                       radial(lerpf(a, b, (j + 1) / (3.f * n)), q, z - .1f), .012f, .14f);
                for (int j = 0; j <= n; j += 2) {
                    float c = std::min(a + j * step + .02f, b - .02f);
                    s.of(grey).bar(radial(c, shell(z), z - .1f), radial(c, rim, z - .1f), .08f, .13f);
                    s.of(grey).bar(radial(c, shell(z - .95f), z - .95f), radial(c, rim - .16f, z - .15f), .06f, .06f);
                    s.of(clad)
                        .in(facing(radial(c, shell(z - .95f), z - .95f), radial(c)))
                        .box({0, 0, .006f}, {.2f, .26f, .014f}, .003f);
                }
                k += n;
            }
            // Ladder from the level below surfaces through the hatch.
            float foot = i ? tier(i - 1) : base - .07f, q = std::max(shell(foot + .5f), shell(z)) + .25f;
            ladder(l.in(facing(radial(hatch, q, foot), radial(hatch))), z - foot);
            for (float e : ends)
                l.of(grey).bar(radial(hatch + e * .13f, shell(z - .6f), z - .6f), radial(hatch + e * .13f, q, z - .6f),
                               .05f, .012f);
            entries(i, z);
            // Bulkhead lamp on a short mast.
            float a = overhead + 2.15f + .3f * i;
            auto lamp = s.as(gauge).of(grey);
            lamp.pipe({radial(a, rim, z + 1), radial(a, rim, z + 2.3f), radial(a, rim - .35f, z + 2.45f)}, .021f, .12f,
                      8);
            lamp.in(at(0, 0, 0))
                .of(lens)
                .in(Mat4::translation(radial(a, rim - .4f, z + 2.28f)))
                .drum(.05f, .075f, 0, .12f, 16);
            lamp.in(Mat4::translation(radial(a, rim - .4f, z + 2.4f))).drum(.14f, .06f, 0, .07f, 18);
        }
        // Hoisting davit and air terminal on the top deck.
        float z = tier(tiers - 1), q = shell(z) + .85f, a = overhead - 1.35f;
        auto d = s.of(yellow);
        d.pipe({radial(a, q, z), radial(a, q, z + 3.1f), radial(a - .25f, q + 1.25f, z + 3.35f)}, .055f, .45f, 14);
        d.of(steel).rod(radial(a - .25f, q + 1.2f, z + 3.33f), radial(a - .25f, q + 1.2f, z + 2.6f), .006f, 5);
        d.of(red).box(radial(a - .25f, q + 1.2f, z + 2.55f), {.09f, .14f, .2f}, .02f);
        d.of(zinc).rod(radial(overhead + 2.8f, r1 * .5f, crown + .4f), radial(overhead + 2.8f, r1 * .5f, tall + .75f),
                       .013f, 6);
    }

    void entries(int i, float z) {
        auto e = group("Manway", bare, entry);
        float a = deg_to_rad(i % 2 ? 48.f : 72.f), h = z + .98f;
        auto m = e.in(facing(radial(a, shell(h), h), radial(a)));
        m.of(clad).turn({{.42f, -.05f}, {.42f, .15f}, {.3f, .16f}}, 36);
        m.drum(.27f, .27f, 0, .27f, 32);
        for (float t : {.24f, .287f}) m.drum(.385f, .385f, t, t + .042f, 36);
        for (int k = 0; k < 20; k++) bolt(m, radial(k * kTwoPi / 20, .338f, .33f), Z, .019f);
        m.pipe({{-.45f, -.2f, .05f}, {-.45f, -.2f, .42f}, {-.45f, .5f, .42f}, {0, .5f, .42f}, {0, .38f, .42f}}, .02f,
               .1f, 8);
        // Small instrument tappings with a block valve and gauge.
        for (int k = 0; k < 3; k++) {
            float b = a - .75f - .42f * k, y = z + .55f + .33f * k;
            if (std::abs(std::remainder(b - overhead, kTwoPi)) < .5f) continue;
            auto n = e.in(facing(radial(b, shell(y), y), radial(b)));
            n.rod({0, 0, -.02f}, {0, 0, .3f}, .026f, 10);
            flange(n, {0, 0, .17f}, Z, .03f);
            auto g = n.as(gauge).of(k == 1 ? blue : steel);
            g.rod({0, 0, .28f}, {0, .17f, .28f}, .012f, 6);
            g.in(at(0, .24f, .28f)).drum(.07f, .07f, -.03f, .03f, 20);
            g.of(lens).in(at(0, .24f, .28f)).drum(.06f, .06f, .03f, .033f, 20);
        }
    }

    void piping() {
        auto p = group("Process lines", clad, line);
        // The vapour line loops over the crown and hangs beside the tower.
        float q = shell(skirt) + ledge - .22f, top = tall - .42f - pipe_r;
        Vec3 drop = radial(overhead, q);
        float down = 3.75f, tee = drop.y;
        lagging(
            p,
            {{0, 0, crown + .5f * r1}, {0, 0, top}, drop + Z * top, drop + Z * down, {ex, tee, down}, {ex, tee, 3.22f}},
            pipe_r, pipe_r * 2.1f, seed.child("vapour"));
        flange(p.of(bare), {0, 0, crown + .5f * r1 + .35f}, Z, pipe_r);
        flange(p.of(bare), {ex, tee, 3.3f}, Z, pipe_r);
        flange(p.of(bare), drop + Z * (down + 2.4f), Z, pipe_r);
        for (float z = down + 3.5f; z < top - 1; z += 4.2f) guide(p, overhead, q, pipe_r, z);

        struct Draw {
            float a, off, r, frac;
        };
        for (auto d : {Draw{3.55f, .33f, .13f, .93f}, {3.93f, .36f, .17f, .52f}, {4.32f, .31f, .1f, .28f}}) {
            float z = lerpf(skirt, crown, d.frac), x = shell(skirt) + d.off;
            Path run{radial(d.a, shell(z) - .05f, z), radial(d.a, x, z), radial(d.a, x, 1.05f)};
            Vec3 foot = radial(d.a, x);
            run.push_back({foot.x, -half.y + .4f, 1.05f});
            run.push_back({foot.x, -half.y + .4f, -.5f});
            lagging(p, run, d.r, d.r * 2.4f, seed.child("draw", int(d.a * 10)));
            flange(p.of(bare), radial(d.a, shell(z) + .12f, z), radial(d.a), d.r * .8f);
            for (float h = 5; h < z - 1; h += 4.1f) guide(p, d.a, x, d.r, h);
            valve(p, at(foot.x, foot.y - 1.2f, 1.05f) * Mat4::rotation_z(kHalfPi), d.r * .72f, bare);
            for (float e : ends) flange(p.of(bare), {foot.x, foot.y - 1.2f + e * .42f, 1.05f}, Y, d.r * .72f);
            p.of(concrete).as(pedestal).box({foot.x, -half.y + 1.05f, (1.05f - d.r) * .5f - .15f},
                                            {.34f, .34f, 1.05f - d.r + .3f}, .02f);
        }
        // Reboiler return and bottoms draw through the skirt.
        lagging(p,
                {{ex, 1.35f, 1.75f},
                 {ex, 1.35f, 2.02f},
                 {ex - 1.3f, 1.35f, 2.02f},
                 {ex - 1.3f, .5f, 4.55f},
                 {r0 * .8f, .5f, 4.55f}},
                .19f, .34f, seed.child("return"));
        lagging(p, {{0, 0, 1.3f}, {ex - .42f, .35f, 1.3f}}, .17f, .3f, seed.child("feed"));
        lagging(p,
                {{-r0 * .6f, 1.2f, 1.25f},
                 {-r0 - 1.35f, 1.2f, 1.25f},
                 {-r0 - 1.35f, 1.2f, .78f},
                 {-r0 - 1.75f, 1.2f, .78f}},
                .12f, .26f, seed.child("bottoms"));
        // Level bridle with a magnetic column.
        float b = deg_to_rad(20), x = shell(5) + .3f;
        for (float z : {4.3f, 6.7f}) p.of(bare).rod(radial(b, r0 - .05f, z), radial(b, x + .02f, z), .028f, 10);
        p.of(bare).rod(radial(b, x, 4.05f), radial(b, x, 6.95f), .045f, 14);
        p.of(zinc).as(gauge).box(radial(b, x + .06f, 5.5f), {.05f, .05f, 2.2f}, .008f);
        // Cable conduits climb between the ladders.
        for (int k = 0; k < 3; k++) {
            float a = 2.12f + .035f * k;
            Path c;
            for (float z = 1; z < crown - 1; z += .8f) c.push_back(radial(a, shell(z) + .06f, z));
            p.of(zinc).as(gauge).pipe(c, .014f + .004f * k, 0, 6);
        }
    }
    void guide(const Rig &p, float a, float q, float r, float z) {
        auto g = p.of(grey);
        auto f = g.in(Mat4::translation(radial(a, q, z)));
        f.turn({{r + .012f, -.05f}, {r + .024f, -.05f}, {r + .024f, .05f}, {r + .012f, .05f}}, 28);
        g.bar(radial(a, shell(z), z), radial(a, q - r, z), .09f, .1f);
    }

    // Two stacked TEMA shells: channel head to the north, floating head south.
    void exchangers() {
        auto s = group("Reboiler and condenser", bare, heat);
        float r = .47f, len = 4.6f;
        for (int i = 0; i < 2; i++) {
            float z = 1.24f + 1.33f * i;
            auto e = s.in(at(ex, -.35f, z) * Mat4::rotation_x(-kHalfPi)); // Local Z runs along +Y.
            auto body = i ? e : e.of(clad);
            int n = 6;
            for (int k = 0; k < n; k++) {
                Rng q(seed.child("shell", i * 10 + k));
                float tone = q.range(-.5f, .4f), a = lerpf(-len * .36f, len * .3f, float(k) / n),
                      b = lerpf(-len * .36f, len * .3f, (k + 1.f) / n);
                body.drum(r, r, a, b, 48, tone);
                if (!i)
                    e.of(zinc).drum(r + .006f, r + .006f, b - .012f, b + .012f, 48);
                else
                    e.drum(r + .004f, r + .004f, b - .01f, b + .01f, 48);
            }
            // Girth flanges, channel barrel and bolted cover.
            for (float g : {len * .3f, len * .3f + .085f, len * .49f}) e.drum(r + .12f, r + .12f, g, g + .075f, 48);
            e.drum(r, r, len * .3f + .1f, len * .5f, 40);
            e.drum(r + .12f, r + .12f, len * .49f + .085f, len * .49f + .16f, 48);
            for (int k = 0; k < 28; k++) {
                Vec3 c = radial(k * kTwoPi / 28, r + .075f);
                for (auto [lo, hi] :
                     {std::pair{len * .3f - .03f, len * .3f + .19f}, {len * .49f - .03f, len * .49f + .19f}}) {
                    e.of(steel).rod(c + Z * lo, c + Z * hi, .011f, 6);
                    e.of(steel).rod(c + Z * (hi - .03f), c + Z * (hi - .006f), .02f, 6);
                }
            }
            e.drum(r + .13f, r + .13f, -len * .36f - .07f, -len * .36f, 48);
            e.drum(r + .13f, r + .13f, -len * .36f - .15f, -len * .36f - .08f, 48);
            for (int k = 0; k < 28; k++) {
                Vec3 c = radial(k * kTwoPi / 28, r + .085f);
                e.of(steel).rod(c + Z * (-len * .36f - .18f), c + Z * (-len * .36f + .03f), .011f, 6);
            }
            std::vector<Vec2> head;
            for (float t : spaced(kHalfPi - .002f, 0, 10))
                head.push_back({(r + .06f) * std::cos(t), -len * .36f - .42f - .3f * std::sin(t)});
            head.push_back({r + .06f, -len * .36f - .15f});
            e.turn(head, 44, true);
            // Channel nozzles and cooling water connections.
            for (float d : ends) {
                auto q = s.in(at(ex, -.35f + len * .4f, z + d * r));
                if ((i == 0) == (d > 0)) {
                    if (i) continue;
                    q.rod({0, 0, -.05f}, {0, 0, 1.33f - 2 * r + .05f}, .14f, 22);
                    flange(q, {0, 0, .5f * (1.33f - 2 * r)}, Z, .14f);
                    continue;
                }
                Vec3 far{1.1f, 0, d * .28f};
                q.pipe({{0, 0, -d * .05f}, {0, 0, d * .28f}, far, {far.x, 0, -z - d * r - .6f}}, .125f, .24f, 18);
                flange(q, {0, 0, d * .1f}, Z, .125f);
                valve(q, at(far.x, 0, -z - d * r + .95f) * Mat4::rotation_y(kHalfPi) * Mat4::rotation_x(kPi), .125f,
                      i ? blue : bare);
            }
            for (float y : {-1.25f, .72f}) {
                auto f = s.of(grey).in(at(ex, -.35f + y, z));
                if (i) f.box({0, 0, -r - .1f}, {.62f, .16f, .3f}, .01f);
                f.box({0, 0, -r - .02f}, {.72f, .2f, .16f}, .01f);
                f.box({0, 0, -r - .115f}, {.86f, .26f, .03f});
                for (float e : ends) bolt(f, {e * .36f, 0, -r - .1f}, Z, .022f);
                if (!i)
                    f.of(concrete).as(pedestal).box({0, 0, -z * .5f - r * .5f - .29f}, {1.05f, .42f, z - r + .32f},
                                                    .025f);
            }
        }
    }

    void pumps() {
        auto s = group("Bottoms pumps", blue, pump);
        for (int i = 0; i < 2; i++) {
            auto f = s.in(at(-r0 - 2.15f, 1.2f + 1.55f * i, 0));
            f.of(concrete).as(pedestal).box({-.5f, 0, -.06f}, {2.35f, .82f, .72f}, .03f);
            f.of(grey).box({-.5f, 0, .345f}, {2.05f, .6f, .1f}, .01f);
            auto x = f.in(at(0, 0, .78f) * Mat4::rotation_y(-kHalfPi));
            x.of(bare).turn(
                {{0, -.3f}, {.12f, -.3f}, {.14f, -.12f}, {.27f, -.08f}, {.27f, .1f}, {.17f, .15f}, {.12f, .42f}}, 30);
            x.of(yellow).turn({{.13f, .4f}, {.13f, .72f}}, 20);
            x.drum(.22f, .22f, .72f, 1.42f, 30);
            for (int k = 0; k < 26; k++)
                x.in(Mat4::rotation_z(k * kTwoPi / 26)).box({.232f, 0, 1.05f}, {.045f, .007f, .6f});
            x.drum(.245f, .2f, 1.42f, 1.56f, 28);
            f.box({-1.05f, .27f, .82f}, {.26f, .16f, .22f}, .015f);
            for (float d : {-.9f, -1.3f}) f.box({d, 0, .47f}, {.1f, .42f, .17f});
            f.of(bare).box({0, 0, .5f}, {.2f, .34f, .24f}, .01f);
            auto l = f.as(line).of(bare);
            l.pipe({{0, 0, 1.03f}, {0, 0, 1.95f}, {-1.95f, 0, 1.95f}, {-1.95f, 0, -.5f}}, .075f, .2f, 16);
            flange(l, {0, 0, 1.08f}, Z, .075f);
            valve(l, at(0, 0, 1.5f) * Mat4::rotation_y(kHalfPi) * Mat4::rotation_x(kPi), .075f, bare);
            flange(l, {-1.05f, 0, 1.95f}, X, .075f);
            if (i)
                l.pipe({{.25f, 0, .78f}, {.52f, 0, .78f}, {.52f, -1.55f, .78f}}, .1f, .2f, 16);
            else
                flange(l, {.33f, 0, .78f}, X, .1f);
            l.of(zinc).pipe({{-1.05f, .35f, .82f}, {-1.05f, .55f, .82f}, {-1.05f, .55f, -.2f}}, .016f, .08f, 6);
        }
    }

    void earthwork() {
        ground({}, half, .1f, [&](Vec3 p) {
            float d = length(Vec2{p.x, p.y});
            float skirted = .8f + .2f * smoothstep(r0 + .7f, r0 + 1.7f, d);
            float drip = .85f * smoothstep(1.1f, .1f, std::hypot(p.x + r0 + 2.1f, (p.y - 1.9f) * .6f)) +
                         .6f * smoothstep(.8f, .1f, std::hypot(p.x - ex, p.y - 1.7f));
            float path = smoothstep(.55f, .15f, std::abs(p.y - 3.9f - .25f * std::sin(p.x * .7f)));
            return Vec2{skirted * (1 + .14f * path), wear * .75f * drip};
        });
        carpet("apron", int(105 * half.x), [&](Rng &q, Vec3 &p, Vec3 &) {
            float x = q.range(-1.f, 1.f), y = q.range(-1.f, 1.f);
            p = {x * (half.x - .4f), y * (half.y - .4f), .014f};
            bool plinth = std::abs(p.y - 2) < 1.45f && std::abs(p.x + r0 + 2.65f) < 1.45f;
            return length(p) > r0 + 1 && !plinth && gradient_noise(p * .9f) > -.3f;
        });
        auto edge = [&](Rng &q, Vec3 &p, float off) {
            float s = q.range(-1.f, 1.f), e = q.chance(.5f) ? 1.f : -1.f;
            p = q.chance(.5f) ? Vec3{s * half.x, e * (half.y + off), -.015f}
                              : Vec3{e * (half.x + off), s * half.y, -.015f};
        };
        strew("spill", 2600, .034f, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.normal(-.12f, .2f));
            return true;
        });
        sprout("edge grass", 330, [&](Rng &q, Vec3 &p) {
            edge(q, p, q.range(-.4f, .25f));
            return gradient_noise(p * .5f) > -.08f;
        });
        sprout("pedestal weeds", 40, [&](Rng &q, Vec3 &p) {
            p = radial(q.uniform() * kTwoPi, (r0 + .62f) * 1.12f, 0);
            return gradient_noise(p * 1.1f) > 0;
        });
        site({}, half - Vec2(.1f), tall, 70);
    }

    void build() {
        footing();
        vessel();
        platforms();
        piping();
        exchangers();
        pumps();
        earthwork();
        deliver((kTwoPi * r0 * (neck - base) + kTwoPi * r1 * (crown - neck)) * .022 * 7850 * 1.45 + tiers * 2100. +
                9800 + 21000);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out = {};
    out.asset_name = "refinery_distillation_column";
    out.category = "structure.industrial";
    Column(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "refinery_distillation_column", "structure.industrial",
    "Insulated fractionating tower with grated service platforms, caged ladders, vapour line and exchanger bank",
    generate)
