#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto zinc = mat_id(B::GalvanizedSteel);
constexpr auto dark = mat_id(B::DarkInterior);
constexpr Vec3 X{1, 0, 0};
constexpr Vec3 Z{0, 0, 1};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Elevation frames: x along the wall, y out of it, z up. Seen from outside, +x points left.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }
    void add(const Mesh &src, float tint = 0) const { append_mesh(m, src, xf, tint); }

    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p),
                    tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12, float r2 = -1) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r2 < 0 ? r : r2, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void ring(float z, float radius, float gauge, float h, MaterialId id, int n = 40) const {
        append_mesh(m, geom_ops::make_hollow_cylinder(radius - gauge, radius, h, n, 1, id, part),
                    xf * at(0, 0, z));
    }
};

template <class Point> Mesh grid(int nx, int ny, MaterialId id, PartId part, Point point) {
    Mesh m;
    m.default_part = part;
    m.default_material = id;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            // Values above one half select the road-lane wear model.
            m.uvs.push_back({.49f * u, .49f * v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

struct Hole {
    float x0, x1, z0, z1;
};

// Tile a wall rectangle around its openings with horizontal strips.
template <class Emit> void cells(float w, float h, const std::vector<Hole> &holes, Emit emit) {
    std::vector<float> xs{-w / 2, w / 2}, zs{0, h};
    for (auto &o : holes) {
        for (float x : {o.x0, o.x1})
            xs.push_back(clampf(x, -w / 2, w / 2));
        for (float z : {o.z0, o.z1})
            zs.push_back(clampf(z, 0, h));
    }
    std::sort(xs.begin(), xs.end());
    std::sort(zs.begin(), zs.end());
    for (size_t j = 0; j + 1 < zs.size(); j++) {
        if (zs[j + 1] - zs[j] < 1e-4f) continue;
        float z = (zs[j] + zs[j + 1]) / 2, start = xs[0];
        bool open = false;
        for (size_t i = 0; i + 1 < xs.size(); i++) {
            if (xs[i + 1] - xs[i] < 1e-4f) continue;
            float x = (xs[i] + xs[i + 1]) / 2;
            bool hole = std::any_of(holes.begin(), holes.end(), [&](const Hole &o) {
                return x > o.x0 && x < o.x1 && z > o.z0 && z < o.z1;
            });
            if (hole && open) emit(start, xs[i], zs[j], zs[j + 1]);
            if (!hole && !open) start = xs[i];
            open = !hole;
        }
        if (open) emit(start, xs.back(), zs[j], zs[j + 1]);
    }
}

struct Kit {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    // Frames keep references to these while later groups are added.
    std::deque<Mesh> meshes{};
    std::deque<CurveSet> curves{};
    float wear = saturate(.8f * env.weathering + .2f * env.age);
    float fade = .3f * saturate(.6f * env.age + .4f * env.weathering);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 31;

    PartId part(const char *label, const char *semantic) { return asset.register_part(label, semantic); }
    float size(const char *key, float standard, float lo, float hi) {
        return clampf(params.get_float(key, standard), lo, hi);
    }
    MaterialId finish(MaterialId source, const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(source);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = {.093f, .078f, .061f};
        return asset.custom_materials.register_material(m);
    }
    // Pigmented coating on sheet metal. Ultraviolet exposure chalks the binder.
    MaterialId enamel(const char *name, Vec3 rgb, float nir, float rough = .42f) {
        auto m = asset.custom_materials.get(mat_id(B::StandingSeamSteel));
        m.name = name;
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, Vec3(luminance(rgb) * .8f + .09f), fade), nir);
        m.roughness = rough + .2f * fade;
        m.metallic = m.anisotropy = 0;
        m.bump_strength = .012f;
        m.coat_weight = .16f * (1 - fade);
        m.weathering_tint = {.12f, .1f, .08f};
        return asset.custom_materials.register_material(m);
    }
    // Mineral surfaces: trowelled plaster, painted block and broom-finished paving.
    MaterialId mineral(const char *name, Vec3 rgb, float nir, D detail, float bump, float scale,
                       float rough = .87f) {
        auto m = asset.custom_materials.get(mat_id(B::LimeMortar));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = detail;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.roughness = rough;
        m.density_kg_m3 = 2200;
        m.weathering_tint = {.105f, .09f, .07f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId satin = finish(zinc, "brushed_stainless", {.53, .53, .51}, .52f, .29f);
    MaterialId bronze = finish(zinc, "anodized_bronze", {.05, .042, .035}, .08f, .36f);
    MaterialId rubber = finish(dark, "black_rubber", {.035, .034, .032}, .042f, .86f);

    Frame group(const char *name, PartId part, Mat4 xf = {}) {
        auto &m = meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    // Side 0 faces +y (the street); sides continue clockwise from above.
    static Mat4 side(int i, float hx, float hy) {
        return Mat4::rotation_z(-i * kHalfPi) * at(0, i % 2 ? hx : hy, 0);
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    void place(size_t id, Mat4 xf, const InstanceState &st = {}) { asset.instances[id].add(xf, st); }
    CurveSet &wires(const char *name, MaterialId id, PartId part) {
        auto &c = curves.emplace_back();
        c.name = name;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = id;
        c.part = part;
        return c;
    }

    // Deposits replace the substrate reflectance at each vertex, so spills and silt keep their own colour.
    struct Soiled {
        Frame f;
        Vec4 clean, dirt;
        std::vector<Vec4> albedo{};
        void coat(float amount) {
            float a = saturate(amount);
            albedo.push_back(clean * (1 - a) + dirt * a);
        }
        void commit(Mesh m) {
            m.vertex_albedo = std::move(albedo);
            albedo.clear();
            f.add(m);
        }
    };
    Soiled soiled(const Frame &f, const char *name, MaterialId id, Vec4 dirt) {
        auto &m = asset.custom_materials.get(id);
        return {group(name, f.part, f.xf), {m.reflectance.to_linear_srgb(), m.reflectance.nir_850nm()}, dirt};
    }
    static constexpr Vec4 oilFilm{.042f, .038f, .034f, .05f};
    static constexpr Vec4 dust{.17f, .142f, .105f, .22f};

    // Single-stroke capitals on a 4 by 6 grid; each digit pair is a point.
    static const char *strokes(char c) {
        switch (c) {
        case 'A':
            return "000516364540 0343";
        case 'B':
            return "063645443303 33424130 300006";
        case 'C':
            return "4536160501103041";
        case 'D':
            return "00062645412000";
        case 'E':
            return "40000646 0333";
        case 'F':
            return "000646 0333";
        case 'G':
            return "45361605011030414323";
        case 'H':
            return "0006 4046 0343";
        case 'I':
            return "0006";
        case 'K':
            return "0006 460340";
        case 'L':
            return "060040";
        case 'M':
            return "0006234640";
        case 'N':
            return "00064046";
        case 'O':
        case '0':
            return "103041453616050110";
        case 'P':
            return "00063645443303";
        case 'R':
            return "00063645443303 2340";
        case 'S':
            return "453616050413334241301001";
        case 'T':
            return "0646 2026";
        case 'U':
            return "060110304146";
        case 'V':
            return "062046";
        case 'W':
            return "0610243046";
        case 'Y':
            return "062346 2320";
        case '2':
            return "05163645440040";
        case '3':
            return "051636454433 1333424130 301001";
        case '4':
            return "30360242";
        case '5':
            return "4606033342413010";
        case '9':
            return "4333130405163645 45413010";
        default:
            return "";
        }
    }
    // Fabricated channel letters: a return in one colour and a face in another.
    void letters(Frame f, const std::string &text, float h, float depth, MaterialId side, MaterialId front,
                 float weight = .92f) {
        float u = h / 6, s = weight * u, width = 0;
        auto advance = [&](char c) { return (c == ' ' ? 3.2f : c == 'I' ? 1.75f : 5.7f) * u; };
        for (char c : text)
            width += advance(c);
        float pen = (width - 1.7f * u) / 2;
        int index = 0;
        for (char c : text) {
            Rng r(seed.child("letter", index++));
            bool lost = r.chance(.45f * env.wind_damage);
            Vec3 last{};
            bool start = true;
            for (const char *p = strokes(c); *p && !lost;) {
                if (*p == ' ') {
                    start = true;
                    p++;
                    continue;
                }
                Vec3 q{pen - (p[0] - '0') * u, 0, (p[1] - '0') * u};
                p += 2;
                auto joint = [&](float y, float d, float t, MaterialId id) {
                    f.rod(q + Vec3{0, y, 0}, q + Vec3{0, y + d, 0}, t / 2, id, 14);
                    if (start) return;
                    Vec3 delta = q - last;
                    f.local(Mat4::translation((q + last) / 2 + Vec3{0, y + d / 2, 0}) *
                            Mat4::rotation_y(-std::atan2(delta.z, delta.x)))
                        .box({}, {length(delta), d, t}, id);
                };
                joint(0, depth, s, side);
                joint(depth, .1f * std::min(depth, .05f), .9f * s, front);
                last = q;
                start = false;
            }
            pen -= advance(c);
        }
    }

    template <class Stain> void pave(Frame f, float w, float d, MaterialId id, float density, Stain stain) {
        f.box({0, 0, -.13f}, {w, d, .25f}, id, .01f);
        auto top = soiled(f, "Worn paving", id, oilFilm);
        top.commit(grid(int(w * density) + 1, int(d * density) + 1, id, f.part,
                        [&](float u, float v, SurfaceAttrs &a) {
                            Vec3 q{(u - .5f) * w, (v - .5f) * d, 0};
                            Vec3 p = f.xf.transform_point(q);
                            float oil = saturate(wear * stain(q));
                            float broad = fbm(phase + p * .7f, 4);
                            a.color_jitter = clampf(1.1f * broad, -1, 1);
                            top.coat(.75f * oil);
                            float low = smoothstep(.12f, .42f, fbm(phase * 2.f + p * .3f, 3));
                            a.moisture = saturate(.45f * oil + env.moisture * low * 1.1f);
                            return q;
                        }));
    }
    // Saw-cut slabs with individual pours, slightly out of plane.
    template <class Stain>
    void slabs(Frame f, float w, float d, int nx, int ny, MaterialId id, float thick, Stain stain) {
        f.box({0, 0, -thick / 2 - .02f}, {w - .02f, d - .02f, thick - .02f}, dark);
        auto top = soiled(f, "Finished slab faces", id, oilFilm);
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("slab", j).child(i));
                float tint = r.range(-.45f, .4f), dz = r.range(-.004f, .002f);
                float pw = w / nx - .012f, pd = d / ny - .012f;
                auto p = f.offset(((i + .5f) / nx - .5f) * w, ((j + .5f) / ny - .5f) * d, dz);
                p.box({0, 0, -thick / 2 - .003f}, {pw, pd, thick}, id, .006f, tint);
                int gx = std::max(2, int(pw * 7)), gy = std::max(2, int(pd * 7));
                Mat4 local = at(((i + .5f) / nx - .5f) * w, ((j + .5f) / ny - .5f) * d, dz);
                top.commit(grid(gx, gy, id, f.part, [&](float u, float v, SurfaceAttrs &a) {
                    Vec3 q = local.transform_point({(u - .5f) * (pw - .012f), (v - .5f) * (pd - .012f), 0});
                    Vec3 g = f.xf.transform_point(q);
                    float grime = fbm(phase + g * 1.7f, 4), gum = gradient_noise(phase + g * 9);
                    float oil = saturate(wear * stain(g));
                    a.color_jitter = clampf(tint + .8f * grime - .5f * smoothstep(.35f, .5f, gum), -1, 1);
                    a.wear = saturate(wear * (.3f + grime));
                    top.coat(.88f * oil);
                    a.moisture = env.moisture * smoothstep(.1f, .4f, grime);
                    return q;
                }));
            }
    }
    void curb(Frame f, float run, MaterialId id) {
        int n = std::max(1, int(std::round(run / 3.05f)));
        for (int i = 0; i < n; i++) {
            Rng r(seed.child("curb", i));
            float tint = r.range(-.4f, .3f);
            f.box({((i + .5f) / n - .5f) * run, 0, -.04f}, {run / n - .008f, .16f, .38f}, id, .018f, tint);
        }
    }
    // Paint worn away over the stone; short lengths keep the edge irregular.
    void stripe(Frame f, Vec2 a, Vec2 b, float width, MaterialId paint) {
        Vec2 delta = b - a;
        float len = length(delta);
        int n = std::max(1, int(len / .11f));
        auto p = f.offset(a.x, a.y, 0).local(Mat4::rotation_z(std::atan2(delta.y, delta.x)));
        Vec3 origin = p.xf.transform_point({});
        for (int i = 0; i < n; i++) {
            Vec3 q = p.xf.transform_point({(i + .5f) * len / n, 0, 0});
            Rng r(seed.child("paint", uint64_t(int64_t(origin.x * 97 + origin.y * 1013))).child(i));
            float thin = r.range(.86f, 1.03f), tint = r.range(-.5f, .3f), lost = r.uniform();
            if (lost < wear * smoothstep(.05f, .5f, fbm(phase + q * 1.3f, 3))) continue;
            p.box({(i + .5f) * len / n, 0, .0015f}, {len / n + .002f, width * thin, .003f}, paint, 0, tint);
        }
    }
    MaterialId traffic = mineral("traffic_paint", {.5, .49, .43}, .53f, D::AsphaltPaving, .12f, 24, .8f);
    MaterialId broom = mineral("broomed_concrete", {.275, .262, .232}, .29f, D::LimeMortar, .12f, 55);
    size_t bollard(PartId part, MaterialId paint, float r, float h) {
        Prototype p;
        p.name = "Pipe bollard";
        Frame a{p.meshes.emplace_back(), part};
        a.rod({0, 0, -.3f}, {0, 0, h}, r, paint, 24);
        for (int i = 0; i < 4; i++) {
            float a0 = i * kHalfPi / 4, a1 = (i + 1) * kHalfPi / 4;
            a.rod({0, 0, h + .55f * r * std::sin(a0)}, {0, 0, h + .55f * r * std::sin(a1)}, r * std::cos(a0),
                  paint, 24, r * std::cos(a1));
        }
        for (float z : {.62f, .8f})
            if (z < h - .06f) a.ring(z * h, r + .002f, .004f, .06f, satin, 24);
        a.rod({0, 0, -.02f}, {0, 0, .012f}, r + .035f, rubber, 24);
        return repeat(std::move(p));
    }

    // Loose stone collected at pavement edges and in gutters.
    size_t gravel(PartId part) {
        size_t first = asset.instances.size();
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.material = mat_id(i % 2 ? B::SierraGranite : B::GravelRoad);
            o.subdivisions = 1;
            o.part = part;
            Prototype p;
            p.name = "Loose stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", i), Vec3(1), o));
            repeat(std::move(p));
        }
        return first;
    }
    void chip(size_t stones, Rng &r, Vec3 p, float size) {
        InstanceState st;
        st.nir_scale = r.range(.5f, 1.25f);
        st.tint_scale = Vec3(st.nir_scale);
        float yaw = r.range(0, kTwoPi), sy = size * r.range(.55f, 1.f), sz = size * r.range(.35f, .7f);
        int variant = r.range_int(0, 4);
        place(stones + variant, Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, sy, sz}),
              st);
    }
    // Band of stone thinning away from a pavement edge running along the frame's x axis.
    void verge(size_t stones, Seed key, Frame f, float run, float reach, int count, float big = .035f) {
        for (int i = 0; i < count; i++) {
            Rng r(key.child(i));
            float u = r.range(-.5f, .5f) * run, v = std::abs(r.normal(0, .45f)) * reach;
            float s = .006f + big * std::pow(r.uniform(), 3.f);
            chip(stones, r, f.xf.transform_point({u, v, 0}), s);
        }
    }

    // Clipped evergreen shrubs and volunteer grass; both follow the season.
    size_t shrubs(PartId part) {
        size_t first = asset.instances.size();
        float cold = smoothstep(.3f, .5f, std::abs(env.season - .5f));
        auto leaf = asset.custom_materials.get(mat_id(B::LiveGrass));
        leaf.name = "privet_leaf";
        leaf.reflectance = Spectrum12::from_rgb_and_nir(
            lerp({.045, .082, .026}, {.085, .062, .03}, .7f * cold), .47f - .12f * cold);
        leaf.transmittance = Spectrum12::from_rgb_and_nir({.04, .09, .016}, .3f);
        auto green = asset.custom_materials.register_material(leaf);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Clipped shrub";
            auto &m = p.meshes.emplace_back();
            m.default_material = green;
            m.default_part = part;
            for (int k = 0; k < 2600; k++) {
                Rng r(seed.child("leaf", i).child(k));
                Vec3 n = r.unit_sphere();
                n.z = std::abs(n.z);
                float shell = 1 - .4f * r.uniform() * r.uniform();
                shell *= 1 + .24f * fbm(phase + n * 2.3f + Vec3(float(i)), 3);
                Vec3 c = n * Vec3{.42f, .42f, .56f} * shell + Vec3{0, 0, .05f};
                Vec3 tilt = r.unit_sphere();
                Basis b = Basis::from_normal(normalize(n + tilt * .8f));
                float s = r.range(.013f, .026f);
                uint32_t v = m.positions.size();
                for (Vec2 q : {Vec2{-1.5f, 0}, Vec2{0, -.7f}, Vec2{1.5f, 0}, Vec2{0, .7f}}) {
                    m.positions.push_back(c + b.tangent * (q.x * s) + b.bitangent * (q.y * s));
                    m.uvs.push_back({.5f + .5f * q.y, .5f + q.x / 3});
                }
                m.indices.insert(m.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
            }
            auto &twig = p.curves.emplace_back();
            twig.type = CurveSet::CurveType::RoundBSpline;
            twig.material = mat_id(B::PonderosaBarkOuter);
            twig.part = part;
            for (int k = 0; k < 26; k++) {
                Rng r(seed.child("twig", i).child(k));
                Vec3 n = r.unit_sphere();
                Vec3 tip = Vec3{n.x * .36f, n.y * .36f, .2f + .32f * std::abs(n.z)};
                twig.add_strand({{0, 0, -.05f}, {tip.x * .3f, tip.y * .3f, tip.z * .5f}, tip},
                                {.009f, .006f, .002f});
            }
            repeat(std::move(p));
        }
        return first;
    }
    size_t tufts(PartId part) {
        size_t first = asset.instances.size();
        float dry = saturate(.35f + .5f * std::abs(env.season - .4f) - .4f * env.moisture);
        for (int i = 0; i < 4; i++) {
            Prototype p;
            p.name = "Volunteer grass";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto &c : p.curves)
                c.part = part;
            for (int k = 0; k < 70; k++) {
                Rng r(seed.child("blade", i).child(k));
                Vec2 q = r.disk();
                float h = r.range(.07f, .24f), w = r.range(.0012f, .003f), tint = r.range(-1, 1);
                Vec3 root{.05f * q.x, .05f * q.y, -.02f}, bow{.13f * q.x, .13f * q.y, 0};
                p.curves[r.chance(dry)].add_strand(
                    {root, root + Z * (.6f * h) + bow * .3f, root + Z * h + bow}, {w, .8f * w, .0001f}, tint);
            }
            repeat(std::move(p));
        }
        return first;
    }
    void scatter(size_t first, Seed key, Frame f, float run, float reach, int count, float lo, float hi) {
        for (int i = 0; i < count; i++) {
            Rng r(key.child(i));
            float u = r.range(-.5f, .5f) * run, v = r.range(0, reach), yaw = r.range(0, kTwoPi);
            float s = r.range(lo, hi) * (1 - .8f * env.burn_severity);
            int variant = r.range_int(0, 3);
            place(first + variant, f.xf * at(u, v, 0) * Mat4::rotation_z(yaw) * Mat4::scale(s));
        }
    }

    void complete(float hx, float hy, Vec2 center, float target, double mass) {
        CutoutVolume pad;
        pad.center = {center.x, center.y, 0};
        pad.half_extents = {hx, hy, 1};
        pad.blend_width = 2.6f;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 1.6f * std::max(hx, hy) + 12;
        hint.slope_deg = .7f;
        hint.relief_amplitude = .3f;
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = 1.2f * std::max(hx, hy);
        hint.grass_density = 3.2f;
        hint.preferred_target_z = target;
        hint.preferred_camera_dist = 2.4f * std::max(hx, hy);
        asset.estimated_mass_kg = mass;
        for (auto &m : meshes)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        for (auto &c : curves)
            if (!c.empty()) asset.curves.push_back(std::move(c));
        geom_ops::populate_surface_attrs(asset);
        for (auto &m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        for (auto &g : asset.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Station : Kit {
    float x = .5f * size("length", 18, 12, 30), y = .5f * size("width", 10, 7, 16);
    float top = size("height", 5.2f, 4.4f, 6.6f), soffit = top - .95f;
    float ix = .48f * x, iy = .58f * y;
    float ax = x + 3.6f, ay = y + 3.6f;

    PartId steel = part("Canopy columns", "building.column");
    PartId canopy = part("Canopy deck and soffit", "building.roof");
    PartId fascia = part("Branded fascia", "building.sign");
    PartId lamps = part("Recessed luminaires", "building.light");
    PartId pumps = part("Fuel dispensers", "equipment.fuel_dispenser");
    PartId hoses = part("Hoses and nozzles", "equipment.hose");
    PartId island = part("Raised pump islands", "ground.curb");
    PartId posts = part("Crash bollards", "infrastructure.bollard");
    PartId bins = part("Waste and squeegee stations", "equipment.bin");
    PartId apron = part("Concrete forecourt", "ground.concrete");
    PartId street = part("Approach lane", "ground.asphalt");
    PartId utility = part("Tank fills and vents", "infrastructure.utility");
    PartId planting = part("Edge planting", "vegetation.shrub");

    Vec3 brandColor{params.get_float("brand_r", .022f), params.get_float("brand_g", .115f),
                    params.get_float("brand_b", .19f)};
    MaterialId white = enamel("canopy_white", {.63, .63, .6}, .66f);
    MaterialId brand = enamel("brand_teal", brandColor, .3f, .34f);
    MaterialId accent = enamel("brand_amber", {.62, .22, .018}, .6f, .36f);
    MaterialId yellow = enamel("safety_yellow", {.6, .36, .02}, .62f);
    MaterialId red = enamel("signal_red", {.4, .022, .015}, .5f);
    MaterialId green = enamel("diesel_green", {.02, .17, .05}, .18f);
    MaterialId panel = enamel("dispenser_grey", {.33, .335, .33}, .36f, .38f);
    MaterialId deck = enamel("deck_coating", {.47, .465, .44}, .5f, .6f);
    MaterialId lens = enamel("diffuser_lens", {.74, .75, .73}, .7f, .25f);
    MaterialId screen = finish(dark, "display_glass", {.018, .022, .026}, .03f, .09f);
    MaterialId concrete = mineral("forecourt_concrete", {.285, .272, .243}, .3f, D::LimeMortar, .13f, 50);
    MaterialId asphalt = mat_id(B::AsphaltWeathered);

    std::vector<Vec2> luminaires() const {
        std::vector<Vec2> v;
        for (float u : {-.76f, -.26f, .26f, .76f})
            for (float w : {-.82f, -.14f, .14f, .82f})
                v.push_back({u * x, w * y});
        return v;
    }

    void deckAndSoffit() {
        auto f = group("Canopy deck", canopy);
        // Interlocking roll-formed pans drain to a central valley.
        float z = top - .36f, inner = x - .1f, half = y - .1f;
        int pans = int(2 * inner / .406f);
        auto field = soiled(f, "Weathered deck pans", deck, dust);
        field.commit(grid(pans * 3, int(y * 14), deck, canopy, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{lerpf(-inner, inner, u), lerpf(-half, half, v), z};
            float valley = std::exp(-1.4f * std::abs(p.y)), edge = std::exp(-3 * (half - std::abs(p.y)));
            float soot = fbm(phase + p * Vec3{2.6f, .7f, 1}, 4);
            float dirt = saturate(wear * (.95f * valley + .8f * edge + 1.1f * smoothstep(-.1f, .4f, soot)));
            a.color_jitter = clampf(.5f * soot, -1, 1);
            field.coat(.6f * dirt);
            a.moisture = .7f * valley * env.moisture;
            p.z += .05f * std::abs(p.y) / y + env.snow_load * (.08f + .03f * soot);
            return p;
        }));
        for (int i = 1; i < pans; i++) {
            Rng r(seed.child("rib", i));
            float u = -inner + 2 * inner * i / pans, tint = r.range(-.35f, .1f);
            for (float s : {-1.f, 1.f})
                f.local(at(u, s * half / 2, z + .045f) * Mat4::rotation_x(s * .05f / y))
                    .box({}, {.034f, half, .05f}, deck, .004f, tint);
        }
        f.box({0, 0, z + .005f}, {2 * inner, .3f, .03f}, zinc, .004f, -.4f);
        for (Vec2 c : luminaires()) {
            f.box({c.x, c.y, z + .1f}, {.44f, .44f, .13f}, zinc, .008f);
            f.rod({c.x, c.y, z + .1f}, {c.x, std::copysign(.45f, c.y), z + .1f}, .014f, zinc, 8);
        }
        for (float s : {-1.f, 1.f})
            f.rod({-.76f * x, s * .45f, z + .1f}, {.76f * x, s * .45f, z + .1f}, .02f, zinc, 8);
        for (float s : {-1.f, 1.f}) {
            f.rod({s * ix, 0, z + .01f}, {s * ix, 0, z + .09f}, .13f, dark, 20, .1f);
            f.ring(z + .01f, .01f, .004f, .01f, zinc, 6);
        }
        std::vector<Hole> holes;
        for (Vec2 c : luminaires())
            holes.push_back({c.x - .3f, c.x + .3f, c.y + y - .3f, c.y + y + .3f});
        cells(2 * x - .12f, 2 * y, holes, [&](float x0, float x1, float y0, float y1) {
            f.box({(x0 + x1) / 2, (y0 + y1) / 2 - y, soffit + .05f}, {x1 - x0, y1 - y0, .06f}, white);
        });
        for (float u = -x + .305f; u < x - .1f; u += .305f)
            f.box({u, 0, soffit + .0195f}, {.008f, 2 * y - .1f, .002f}, bronze);
        auto l = f.as(lamps);
        for (Vec2 c : luminaires()) {
            auto a = l.offset(c.x, c.y, soffit);
            for (float s : {-1.f, 1.f}) {
                a.box({s * .315f, 0, .012f}, {.05f, .68f, .024f}, white, .004f);
                a.box({0, s * .315f, .012f}, {.58f, .05f, .024f}, white, .004f);
                a.box({s * .3f, 0, .065f}, {.012f, .6f, .1f}, satin);
                a.box({0, s * .3f, .065f}, {.6f, .012f, .1f}, satin);
            }
            a.box({0, 0, .1f}, {.6f, .6f, .02f}, lens);
            for (int i = 0; i < 16; i++)
                a.rod({(i % 4 - 1.5f) * .13f, (i / 4 - 1.5f) * .13f, .078f},
                      {(i % 4 - 1.5f) * .13f, (i / 4 - 1.5f) * .13f, .09f}, .032f, satin, 12);
        }
    }

    void fascias() {
        for (int i = 0; i < 4; i++) {
            auto f = group("Composite fascia", fascia, side(i, x, y) * at(0, 0, soffit));
            float half = i % 2 ? y : x;
            int n = int(std::round(2 * half / 2.4f));
            float w = 2 * half / n;
            for (int j = 0; j < n; j++) {
                Rng r(seed.child("fascia", i).child(j));
                float tint = r.range(-.12f, .12f), lean = r.range(-.004f, .004f);
                bool lost = r.chance(.35f * env.wind_damage);
                float u = (j + .5f) * w - half;
                f.box({u, -.075f, .48f}, {w - .05f, .05f, .86f}, zinc);
                if (lost) continue;
                auto p = f.offset(u, 0, 0).local(Mat4::rotation_x(lean));
                // Folded cassette with separate brand bands.
                p.box({0, -.02f, .665f}, {w - .008f, .045f, .57f}, white, .006f, tint);
                p.box({0, -.012f, .235f}, {w - .008f, .06f, .276f}, brand, .006f, tint);
                p.box({0, -.008f, .05f}, {w - .008f, .068f, .08f}, accent, .006f, tint);
            }
            f.box({0, -.05f, .965f}, {2 * half + .06f, .16f, .03f}, satin, .005f);
            f.box({0, -.05f, .005f}, {2 * half, .1f, .022f}, white, .004f);
            // Soot and rain films collect on the top third of the panels.
            int m = int(half * 7);
            for (int k = 0; k < m; k++) {
                Rng r(seed.child("streak", i).child(k));
                float u = r.range(-half + .1f, half - .1f), len = r.range(.08f, .42f) * wear;
                float broad = r.range(.006f, .022f);
                f.box({u, .0032f, .93f - len / 2}, {broad, .001f, len}, deck, 0, r.range(-1, -.2f));
            }
            if (i == 0) letters(f.offset(.42f * x, 0, .47f), "NORTHLINE", .38f, .05f, brand, brand, .8f);
            if (i == 0) letters(f.offset(-.62f * x, 0, .5f), "FUEL", .34f, .05f, accent, accent, .9f);
            if (i == 2) letters(f.offset(0, 0, .47f), "NORTHLINE", .38f, .05f, brand, brand, .8f);
            if (i % 2) letters(f.offset(0, 0, .48f), "NORTHLINE", .34f, .05f, brand, brand, .8f);
        }
    }

    size_t dispenser() {
        Prototype p;
        p.name = "Multi-hose dispenser";
        Frame a{p.meshes.emplace_back(), pumps};
        a.box({0, 0, .05f}, {1.12f, .6f, .1f}, bronze, .01f);
        a.box({0, 0, .52f}, {1.06f, .54f, .86f}, panel, .02f);
        a.box({0, 0, 1.25f}, {1.02f, .42f, .62f}, panel, .02f);
        for (float s : {-1.f, 1.f}) {
            a.box({s * .53f, 0, 1.1f}, {.075f, .56f, 2.02f}, satin, .018f);
            a.box({s * .57f, 0, .6f}, {.01f, .4f, .7f}, brand, .003f);
        }
        a.box({0, 0, 1.6f}, {1.02f, .5f, .1f}, satin, .01f);
        a.box({0, 0, 2.18f}, {1.2f, .62f, .32f}, brand, .03f);
        a.box({0, 0, 2.35f}, {1.12f, .54f, .035f}, panel, .01f);
        auto &hose = p.curves.emplace_back();
        hose.type = CurveSet::CurveType::RoundBSpline;
        hose.material = rubber;
        hose.part = hoses;
        MaterialId grade[] = {bronze, red, green};
        for (float s : {1.f, -1.f}) {
            auto f = a.local(Mat4::rotation_z(s < 0 ? kPi : 0));
            f.box({0, .274f, .52f}, {.94f, .012f, .74f}, brand, .005f);
            f.box({0, .282f, .56f}, {.94f, .006f, .07f}, accent, .002f);
            f.rod({.4f, .276f, .5f}, {.4f, .292f, .5f}, .022f, satin);
            // Display, card slot, keypad and receipt printer.
            f.box({.27f, .222f, 1.32f}, {.42f, .04f, .46f}, bronze, .01f);
            f.box({.27f, .243f, 1.43f}, {.34f, .006f, .18f}, screen, .002f);
            f.box({.38f, .247f, 1.22f}, {.12f, .012f, .16f}, satin, .004f);
            for (int i = 0; i < 12; i++)
                f.box({.38f + (i % 3 - 1) * .033f, .256f, 1.22f + (i / 4 - 1) * .038f}, {.022f, .008f, .024f},
                      bronze, .003f);
            f.box({.18f, .25f, 1.25f}, {.12f, .022f, .06f}, rubber, .006f);
            f.box({.18f, .247f, 1.14f}, {.1f, .012f, .03f}, screen, .003f);
            f.box({.27f, .235f, 1.72f}, {.4f, .008f, .15f}, screen, .003f);
            f.box({.27f, .24f, 1.72f}, {.36f, .004f, .11f}, lens, .002f, -.6f);
            for (int g = 0; g < 3; g++) {
                auto n = f.offset(-.06f - .15f * g, .21f, 0);
                n.box({0, .014f, 1.45f}, {.12f, .024f, .09f}, grade[g], .006f);
                n.box({0, .028f, 1.45f}, {.07f, .006f, .05f}, lens, .002f);
                n.box({0, -.01f, 1.17f}, {.125f, .05f, .36f}, rubber, .01f);
                // Nozzle hangs spout-down in its boot.
                n.box({0, .085f, 1.16f}, {.05f, .1f, .17f}, grade[g], .02f);
                n.rod({0, .085f, 1.09f}, {0, .03f, .98f}, .013f, satin, 10);
                n.rod({0, .16f, 1.09f}, {0, .15f, 1.25f}, .009f, satin, 8);
                n.box({0, .1f, 1.26f}, {.045f, .08f, .05f}, bronze, .014f);
                float u = -.06f - .15f * g, side = s;
                auto pt = [&](float dx, float y, float z) { return Vec3{side * (u + dx), side * y, z}; };
                float sag = .36f + .07f * g;
                hose.add_strand({pt(0, .2f, 2.04f), pt(0, .34f, 2.0f), pt(-.02f, .43f, 1.75f),
                                 pt(-.05f, .47f, 1.1f), pt(-.05f, .46f, sag + .1f), pt(-.03f, .42f, sag),
                                 pt(0, .38f, sag + .1f), pt(.01f, .36f, .9f), pt(0, .34f, 1.25f),
                                 pt(0, .31f, 1.31f)},
                                std::vector<float>(10, .014f));
            }
            letters(f.offset(0, .311f, 2.11f), "NORTHLINE", .12f, .004f, white, white);
        }
        return repeat(std::move(p));
    }

    size_t serviceBin() {
        Prototype p;
        p.name = "Waste and squeegee station";
        Frame a{p.meshes.emplace_back(), bins};
        a.box({0, 0, .5f}, {.46f, .46f, .94f}, bronze, .03f);
        a.box({0, 0, .03f}, {.5f, .5f, .06f}, rubber, .01f);
        a.box({0, 0, 1.02f}, {.5f, .5f, .1f}, brand, .02f);
        a.box({0, 0, 1.2f}, {.42f, .42f, .26f}, brand, .03f);
        for (float s : {-1.f, 1.f}) {
            a.box({0, s * .212f, 1.18f}, {.29f, .012f, .15f}, dark);
            a.box({0, s * .234f, .55f}, {.36f, .006f, .5f}, panel, .003f);
            // Washer-fluid bucket with a wooden-handled squeegee.
            a.box({s * .31f, 0, .68f}, {.17f, .28f, .26f}, accent, .025f);
            a.box({s * .31f, 0, .805f}, {.13f, .24f, .012f}, screen);
            a.rod({s * .31f, .03f, .74f}, {s * .39f, .1f, 1.33f}, .011f, mat_id(B::WeatheredTimber), 8);
            a.box({s * .39f, .1f, 1.34f}, {.03f, .2f, .05f}, rubber, .006f);
        }
        a.box({0, 0, 1.43f}, {.3f, .2f, .2f}, satin, .02f);
        a.box({0, .101f, 1.37f}, {.16f, .012f, .05f}, lens, .002f);
        return repeat(std::move(p));
    }

    void islands() {
        size_t pump = dispenser(), bin = serviceBin();
        size_t post = bollard(posts, yellow, .085f, 1.05f);
        int number = 0;
        const char *digits[] = {"I", "2", "3", "4"};
        for (float sy : {1.f, -1.f})
            for (float sx : {1.f, -1.f}) {
                auto f = group("Pump island and column", island, at(sx * ix, sy * iy, 0));
                float len = 1.75f, r = .6f;
                f.box({0, 0, .02f}, {2 * len, 2 * r, .26f}, broom, .015f);
                f.box({0, 0, .152f}, {2 * len, 2 * r - .14f, .012f}, broom, .003f, -.35f);
                for (float s : {-1.f, 1.f}) {
                    f.rod({s * len, 0, -.11f}, {s * len, 0, .15f}, r, broom, 36);
                    f.box({0, s * r, .075f}, {2 * len, .012f, .15f}, satin, .003f, -.3f);
                    Mesh nose = geom_ops::make_hollow_cylinder(r, r + .007f, .15f, 40, 1, satin, island);
                    append_mesh(f.m, nose, f.xf * at(s * len, 0, 0));
                    for (float t : {-1.f, 1.f}) {
                        Rng q(seed.child("post", number).child(uint64_t(s + 2)).child(uint64_t(t + 2)));
                        float tilt = q.range(-.02f, .02f), yaw = q.range(0, kTwoPi);
                        place(post, f.xf * at(s * (len + .2f), t * .3f, .14f) * Mat4::rotation_x(tilt) *
                                        Mat4::rotation_z(yaw));
                    }
                }
                place(pump, f.xf * at(-sx * .7f, 0, .15f));
                place(bin, f.xf * at(sx * 1.28f, 0, .15f));
                // Steel stanchion in a sectional aluminium shroud.
                auto c = f.as(steel).offset(sx * .42f, 0, .15f);
                float h = soffit - .13f;
                c.box({0, 0, h / 2}, {.42f, .42f, h}, zinc);
                for (int i = 0; i < 4; i++) {
                    auto p = c.local(side(i, .25f, .25f));
                    float z = 0;
                    for (float seg : {.95f, .32f, h - 1.27f}) {
                        Rng q(seed.child("shroud", number * 4 + i).child(uint64_t(seg * 100)));
                        p.box({0, -.012f, z + seg / 2}, {.488f, .024f, seg - .008f},
                              z == 0      ? brand
                              : seg < .4f ? accent
                                          : white,
                              .005f, q.range(-.15f, .15f));
                        z += seg;
                    }
                    p.box({0, .006f, .05f}, {.53f, .03f, .1f}, satin, .005f);
                    p.box({0, .02f, h - .05f}, {.6f, .06f, .1f}, white, .006f);
                }
                for (float t : {-1.f, 1.f}) {
                    auto sign = c.as(fascia).local(Mat4::rotation_z(t < 0 ? kPi : 0)).offset(0, .26f, 2.75f);
                    sign.box({0, .02f, 0}, {.42f, .03f, .42f}, brand, .008f);
                    letters(sign.offset(0, .035f, -.12f), digits[number], .24f, .003f, white, white, 1.1f);
                }
                auto k = c.offset(0, sy * .27f, 1.32f);
                k.box({0, 0, 0}, {.22f, .14f, .56f}, red, .015f);
                k.box({0, sy * .072f, .02f}, {.16f, .006f, .4f}, lens, .002f);
                number++;
            }
    }

    void forecourt() {
        auto f = group("Forecourt slabs", apron, at(0, 0, .03f));
        // Drips concentrate at the fuelling positions and in the wheel paths.
        slabs(f, 2 * ax, 2 * ay, int(std::round(ax / 1.6f)), int(std::round(ay / 1.6f)), concrete, .2f,
              [&](Vec3 p) {
                  float lane = 0;
                  for (float c : {0.f, iy + 2.1f, -iy - 2.1f})
                      lane = std::max(lane, std::exp(-1.1f * (p.y - c) * (p.y - c)));
                  float bay = std::exp(-.12f * std::pow(std::abs(p.x) - ix, 2.f));
                  float spots = smoothstep(.06f, .34f, fbm(phase + p * 2.7f, 4));
                  float film = smoothstep(-.1f, .4f, fbm(phase * 2.f + p * .55f, 4));
                  float wheel = std::exp(-9 * std::pow(std::abs(std::abs(p.y) - iy - 2.1f) - .78f, 2.f)) +
                                std::exp(-9 * std::pow(std::abs(p.y) - .85f, 2.f));
                  return .55f * wheel + lane * (.25f + bay * (.3f + 1.6f * spots)) + .45f * spots +
                         .35f * film;
              });
        auto u = group("Buried tank access", utility, at(0, 0, .03f));
        MaterialId lids[] = {white, red, green, yellow};
        for (int i = 0; i < 4; i++) {
            float px = -ax + 2.2f + 1.75f * i, py = -ay + 1.45f;
            u.box({px, py, -.02f}, {1.25f, 1.25f, .05f}, broom, .01f, .3f);
            u.rod({px, py, 0}, {px, py, .013f}, .47f, zinc, 40);
            u.rod({px, py, .01f}, {px, py, .019f}, .42f, bronze, 40);
            u.rod({px + .1f, py, .015f}, {px + .1f, py, .026f}, .16f, lids[i], 28);
            for (int k = 0; k < 6; k++)
                u.local(at(px, py, .02f) * Mat4::rotation_z(k * kPi / 3))
                    .box({.33f, 0, 0}, {.09f, .02f, .006f}, zinc);
        }
        for (float s : {-1.f, 1.f})
            for (int i = 0; i < int(x * 2); i++)
                u.box({(i + .5f) - x, s * (y + .35f), .002f}, {.985f, .16f, .014f}, i % 5 ? bronze : zinc,
                      .003f);
        for (int i = 0; i < 3; i++) {
            Vec3 p{ax - .5f - .32f * i, -ay + .5f, 0};
            u.rod(p - Z * .2f, p + Z * 3.7f, .03f, white, 12);
            u.rod(p + Z * 3.7f, p + Z * 3.82f, .055f, zinc, 12);
        }
        for (float z : {1.2f, 2.9f})
            u.box({ax - .82f, -ay + .5f, z}, {.85f, .06f, .05f}, zinc, .004f);
        // Air and water point beside the rear exit.
        auto air = u.offset(ax - 3.2f, -ay + .7f, 0);
        air.box({0, 0, .06f}, {.8f, .7f, .16f}, broom, .015f);
        air.box({0, 0, .75f}, {.48f, .36f, 1.25f}, red, .03f);
        air.box({0, .184f, .98f}, {.36f, .01f, .5f}, lens, .004f);
        air.box({0, .192f, 1.08f}, {.26f, .008f, .16f}, screen, .003f);
        auto &line = wires("Air hose", rubber, utility);
        std::vector<Vec3> loop;
        for (int k = 0; k <= 40; k++) {
            float t = k * .47f;
            loop.push_back(air.xf.transform_point({.29f, .15f * std::cos(t), .8f + .22f * std::sin(t)}) +
                           X * (.0016f * k));
        }
        line.add_strand(loop, std::vector<float>(loop.size(), .011f));

        auto c = f.as(island);
        for (float s : {-1.f, 1.f})
            curb(c.local(at(s * (ax + .08f), 0, 0) * Mat4::rotation_z(kHalfPi)), 2 * ay, broom);
        curb(c.offset(0, -ay - .08f, 0), 2 * ax + .32f, broom);
        pave(group("Approach lane", street, at(0, ay + 1.4f, .02f)), 2 * ax + .32f, 2.8f, asphalt, 5,
             [&](Vec3 q) { return .5f * std::exp(-2 * std::abs(std::abs(q.y) - .8f)); });
        auto line2 = group("Lane markings", apron, at(0, ay + 1.4f, .02f));
        stripe(line2, {-ax, .95f}, {ax, .95f}, .1f, traffic);
        for (float s : {-1.f, 1.f})
            stripe(line2.offset(0, 0, .011f), {s * ix - 2.3f, -1.55f}, {s * ix + 2.3f, -1.55f}, .1f, yellow);
    }

    void priceSign() {
        auto f = group("Price sign", fascia, at(ax - 2.1f, ay - .75f, .03f));
        f.as(island).box({0, 0, .1f}, {3.1f, 1.2f, .3f}, broom, .02f);
        f.box({0, 0, .5f}, {2.3f, .4f, .6f},
              mineral("sign_base", {.2, .17, .13}, .25f, D::StoneVeneer, .25f, 1), .01f);
        f.box({0, 0, 1.75f}, {2.4f, .32f, 1.95f}, white, .02f);
        f.box({0, 0, 2.5f}, {2.43f, .35f, .5f}, brand, .02f);
        const char *grades[] = {"REGULAR", "PREMIUM", "DIESEL"};
        const char *price[] = {"3 45", "4 09", "3 95"};
        for (float s : {1.f, -1.f}) {
            auto a = f.local(Mat4::rotation_z(s < 0 ? kPi : 0));
            letters(a.offset(0, .177f, 2.4f), "NORTHLINE", .22f, .006f, white, white);
            for (int i = 0; i < 3; i++) {
                float z = 1.9f - .46f * i;
                letters(a.offset(.6f, .161f, z), grades[i], .13f, .004f, bronze, bronze);
                a.box({-.58f, .162f, z + .07f}, {.94f, .012f, .36f}, screen, .004f);
                letters(a.offset(-.58f, .169f, z - .05f), price[i], .24f, .004f, accent, accent, .8f);
            }
        }
    }

    void edges() {
        size_t stones = gravel(apron), bush = shrubs(planting), grass = tufts(planting);
        for (int i = 0; i < 4; i++) {
            auto f = group("Verge", planting, side(i, ax + .17f, ay + (i ? .17f : 2.82f)));
            float run = 2 * (i % 2 ? ay : ax);
            verge(stones, seed.child("verge", i), f, run, .7f, int(run * 40));
            scatter(grass, seed.child("weeds", i), f, run, 1.1f, int(run * 9), .5f, 1.3f);
        }
        auto bed = at(ax - 2.1f, ay - .75f, .27f);
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("bed", i));
            float u = (i % 2 ? 1.f : -1.f) * r.range(1.25f, 1.4f), v = (i / 2 - 1) * .38f;
            float s = r.range(.42f, .6f), yaw = r.range(0, kTwoPi);
            place(bush + i % 4, bed * at(u, v, 0) * Mat4::rotation_z(yaw) * Mat4::scale(s));
        }
    }

    void build() {
        deckAndSoffit();
        fascias();
        islands();
        forecourt();
        priceSign();
        edges();
        double slab = 4. * ax * ay * .2 * 2300;
        complete(ax + .3f, ay + 1.6f, {0, 1.3f}, 2.4f, slab + 4. * x * y * 62 + 4 * 2100);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "gas_station_canopy";
    asset.category = "building.commercial";
    Station{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "gas_station_canopy", "building.commercial",
    "Fuel station island canopy with clad columns, multi-hose dispensers and concrete forecourt", generate)
