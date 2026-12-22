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
constexpr auto rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior);
constexpr auto glass = mat_id(B::ArchitecturalGlass);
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
    // ThinGlass evaluates the complete optical path through a single sheet.
    void pane(float w, float h, MaterialId id) const {
        Mesh p;
        p.default_material = id;
        p.default_part = part;
        p.positions = {{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}};
        p.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(m, p, xf);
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

    // Runoff is sampled in building coordinates so washes continue across panel joints.
    float runoff(Vec3 p, float down) const {
        float channels = fbm(phase + p * Vec3{9, 9, .7f}, 3);
        float splash = std::exp(-3.2f * std::max(0.f, p.z));
        return saturate(wear * (.55f * splash + std::exp(-1.1f * down) * (.2f + 1.3f * channels)));
    }
    void face(Frame f, float x0, float x1, float z0, float z1, float top, MaterialId skin, float tint = 0) {
        int nx = std::max(1, int((x1 - x0) * 5)), nz = std::max(1, int((z1 - z0) * 5));
        f.add(grid(nx, nz, skin, f.part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 q{lerpf(x1, x0, u), 0, lerpf(z0, z1, v)};
            Vec3 p = f.xf.transform_point(q);
            float rain = runoff(p, top - q.z);
            a.wear = .8f * rain;
            a.drip_factor = .7f * rain;
            a.moisture = .5f * rain * env.moisture;
            a.color_jitter = clampf(tint + .38f * fbm(phase + p * .9f, 3) - .35f * rain, -1, 1);
            return q;
        }));
    }
    void wall(Frame f, float w, float h, float thick, MaterialId skin, const std::vector<Hole> &holes = {},
              float tint = 0) {
        cells(w, h, holes, [&](float x0, float x1, float z0, float z1) {
            f.box({(x0 + x1) / 2, -thick / 2 - .004f, (z0 + z1) / 2}, {x1 - x0, thick, z1 - z0}, skin);
            face(f, x0, x1, z0, z1, h, skin, tint);
        });
    }

    struct Unit {
        size_t first;
        float length, course, depth, joint;
        MaterialId bed;
        float variety;
    };
    // Eight kiln variants, scaled to the cut length of each stretcher.
    Unit masonry(const char *name, MaterialId clay, MaterialId bed, PartId part, Vec3 dims, float chip,
                 float variety = 1) {
        Unit unit{asset.instances.size(), dims.x + .01f, dims.z + .01f, dims.y, .0095f, bed, variety};
        for (int i = 0; i < 8; i++) {
            Prototype p;
            p.name = name;
            auto m = geom_ops::make_beveled_box(dims * .5f, .0035f, clay, part);
            Vec3 offset = Rng(seed.child(name, i)).unit_sphere() * 13;
            for (size_t k = 0; k < m.positions.size(); k++) {
                auto &v = m.positions[k];
                Vec3 q = v * 39 + offset;
                v += Vec3{gradient_noise(q), gradient_noise(q + X * 7), gradient_noise(q + Z * 7)} *
                     (chip * (.5f + wear));
                m.attrs[k].drip_factor = variety * wear * (.25f + .4f * gradient_noise(q));
                m.attrs[k].color_jitter = variety * gradient_noise(q) * .32f;
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
        return unit;
    }
    void lay(Frame f, const Unit &b, Rng &r, float x, float z, float len, float high, bool upright = false) {
        Vec3 point = f.xf.transform_point({x, 0, z});
        float run =
            wear * saturate(.6f * std::exp(-3 * point.z) + .5f * fbm(phase + point * Vec3{7, 7, .6f}, 3));
        float batch = r.range(-.29f, .25f) + .3f * gradient_noise(phase + point * 1.3f);
        float tint = (1 + b.variety * batch) * (1 - .4f * run * std::sqrt(b.variety));
        float green = 1 + b.variety * r.range(-.14f, .13f), blue = 1 + b.variety * r.range(-.22f, .2f);
        InstanceState st;
        st.tint_scale = {tint, tint * green, tint * blue};
        st.nir_scale = tint;
        st.moisture = .4f * run * env.moisture;
        st.weathering = .5f * run * b.variety;
        float proud = r.range(-.0025f, .0025f), tilt = r.range(-.006f, .006f);
        Mat4 xf = f.xf * at(x, proud - b.depth / 2, z) * Mat4::rotation_y(tilt + (upright ? kHalfPi : 0));
        Vec3 s = upright ? Vec3{high, 1, len} : Vec3{len, 1, high};
        s = s / Vec3{b.length - .01f, 1, b.course - .01f};
        int variant = r.range_int(0, 7);
        place(b.first + variant, xf * Mat4::scale(s), st);
    }
    // Running bond, cut at jambs. Openings should land on whole courses.
    void bond(Frame f, Seed key, float w, float h, const Unit &b, const std::vector<Hole> &holes = {}) {
        cells(w, h, holes, [&](float x0, float x1, float z0, float z1) {
            // Hold the bed back from the wall ends so joints stay raked around corners.
            if (x0 < .01f - w / 2) x0 += .009f;
            if (x1 > w / 2 - .01f) x1 -= .009f;
            f.box({(x0 + x1) / 2, -.12f, (z0 + z1) / 2}, {x1 - x0, .222f, z1 - z0}, b.bed, 0, -.2f);
        });
        int rows = std::max(1, int(std::round(h / b.course))), n = std::max(1, int(std::round(w / b.length)));
        float pitch = h / rows, step = w / n;
        for (int j = 0; j < rows; j++) {
            float z = (j + .5f) * pitch;
            Seed row = key.child("course", j);
            for (int i = 0; i <= n; i++) {
                Rng r(row.child(i));
                float l = (i - .5f * (j & 1)) * step - w / 2;
                std::vector<Vec2> spans{{std::max(l, -w / 2), std::min(l + step, w / 2)}};
                for (auto &o : holes) {
                    if (z < o.z0 || z > o.z1) continue;
                    std::vector<Vec2> rest;
                    for (Vec2 s : spans) {
                        if (s.x < o.x0) rest.push_back({s.x, std::min(s.y, o.x0)});
                        if (s.y > o.x1) rest.push_back({std::max(s.x, o.x1), s.y});
                    }
                    spans = std::move(rest);
                }
                for (Vec2 s : spans)
                    if (s.y - s.x > .035f)
                        lay(f, b, r, (s.x + s.y) / 2, z, s.y - s.x - b.joint, pitch - b.joint);
            }
        }
    }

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

    // Thermally broken aluminium storefront. `door` is the first of `leaves` door lites.
    void storefront(Frame f, float w, float h, int n, int door, int leaves, MaterialId metal, PartId glazing,
                    PartId entry, float transom = 2.3f) {
        float pitch = w / n;
        auto leaf = [&](int i) { return i >= door && i < door + leaves; };
        auto g = f.as(glazing);
        for (int i = 0; i <= n; i++) {
            float u = (i - .5f * n) * pitch;
            f.box({u, 0, h / 2}, {.052f, .125f, h}, metal, .003f);
            f.box({u, .064f, h / 2}, {.03f, .012f, h}, metal);
            if (i == n) break;
            float c = u + pitch / 2, clear = pitch - .05f;
            if (transom < h - .2f) {
                f.box({c, 0, transom}, {clear, .12f, .055f}, metal, .003f);
                g.offset(c, .012f, transom + .02f).pane(clear, h - transom - .05f, glass);
            }
            float top = transom < h - .2f ? transom : h - .05f;
            if (!leaf(i)) {
                f.box({c, 0, .06f}, {clear, .125f, .12f}, metal, .003f);
                g.offset(c, .012f, .11f).pane(clear, top - .13f, glass);
                continue;
            }
            auto d = f.as(entry).offset(c, .012f, .012f);
            float hinge = (leaves == 1 || i == door) ? -1.f : 1.f;
            for (float s : {-1.f, 1.f})
                d.box({s * (clear / 2 - .038f), 0, top / 2 - .02f}, {.068f, .046f, top - .05f}, metal, .004f);
            d.box({0, 0, .11f}, {clear - .02f, .045f, .2f}, metal, .004f);
            d.box({0, .025f, .11f}, {clear - .06f, .004f, .16f}, satin);
            d.box({0, 0, top - .08f}, {clear - .02f, .045f, .09f}, metal, .004f);
            d.as(glazing).offset(0, 0, .2f).pane(clear - .13f, top - .32f, glass);
            float grip = -hinge * (clear / 2 - .1f);
            d.rod({grip, .075f, .85f}, {grip, .075f, 1.3f}, .013f, satin);
            for (float z : {.88f, 1.27f})
                d.rod({grip, .02f, z}, {grip, .075f, z}, .009f, satin, 8);
            d.box({0, -.06f, 1.02f}, {clear - .16f, .035f, .055f}, satin, .006f);
            d.box({hinge * .12f, -.06f, top - .06f}, {.27f, .06f, .06f}, metal, .006f);
        }
        f.box({0, 0, h - .03f}, {w + .05f, .13f, .062f}, metal, .003f);
        if (leaves) {
            float c = (door + .5f * leaves - .5f * n) * pitch;
            f.box({c, .02f, .008f}, {leaves * pitch, .28f, .018f}, satin, .004f);
        }
    }

    // Merchandise, counters and a suspended ceiling behind the glass (interior runs toward -y).
    void fitout(Frame f, Seed key, float w, float d, float h, bool retail = true, int cheeks = 3) {
        static const Vec3 hues[] = {{.42, .06, .04}, {.05, .13, .32}, {.5, .33, .05},
                                    {.07, .22, .1},  {.52, .49, .43}, {.2, .11, .06}};
        if (goods.empty())
            for (auto &c : hues)
                goods.push_back(enamel("packaging", c, .3f + .4f * c.x, .5f));
        f.box({0, -d / 2, .004f}, {w, d, .01f}, tile);
        f.box({0, -d / 2, h + .03f}, {w, d, .06f}, plaster);
        f.box({0, -d - .05f, h / 2}, {w, .1f, h}, plaster, 0, -.2f);
        for (int i = 0; i < 2; i++)
            if (cheeks >> i & 1)
                f.box({(i ? 1.f : -1.f) * (w / 2 + .04f), -d / 2, h / 2}, {.08f, d, h}, plaster);
        for (float x = -w / 2 + .6f; x < w / 2 - .3f; x += 1.22f)
            f.box({x, -d / 2, h - .004f}, {.024f, d, .012f}, satin);
        for (float x = -w / 2 + 1.2f; x < w / 2 - .6f; x += 2.44f)
            for (float y = 1.2f; y < d - .6f; y += 2.44f)
                f.box({x, -y, h - .008f}, {.6f, 1.2f, .022f}, goods[4], .004f, .8f);
        if (!retail) return;
        // Low window displays keep the deeper gondolas visible.
        int runs = std::max(1, int(w / 1.75f));
        for (int i = 0; i < runs; i++) {
            float x = ((i + .5f) / runs - .5f) * (w - .3f);
            Rng r(key.child("gondola", i));
            float near = r.range(1.2f, 1.9f), high = r.range(1.3f, 1.75f);
            float len = d - near - .7f;
            if (len < .6f) continue;
            f.box({x, -near - len / 2, high / 2}, {.05f, len, high}, plaster, .004f);
            for (int k = 0; k < 4; k++) {
                float z = .16f + k * (high - .2f) / 3.4f;
                f.box({x, -near - len / 2, z}, {.76f, len, .03f}, satin, .004f);
                for (float s : {-1.f, 1.f})
                    for (float y = near + .12f; y < near + std::min(len, 5.f) - .1f;) {
                        float a = r.range(.14f, .34f), tall = r.range(.12f, .29f);
                        float deep = r.range(.16f, .3f), tint = r.range(-.5f, .5f);
                        int hue = r.range_int(0, 5);
                        if (r.chance(.9f))
                            f.box({x + s * (.04f + deep / 2), -y - a / 2, z + .016f + tall / 2},
                                  {deep, a - .015f, tall}, goods[hue], 0, tint);
                        y += a;
                    }
            }
        }
    }
    std::vector<MaterialId> goods{};
    MaterialId tile = mineral("vinyl_floor", {.3, .27, .22}, .36f, D::LimeMortar, .01f, 60, .35f);
    MaterialId plaster = mineral("interior_plaster", {.56, .54, .49}, .6f, D::LimeMortar, .02f, 60);

    MaterialId membrane(const char *name, Spectrum12 spectrum, float rough, float emissivity) {
        auto m = asset.custom_materials.get(dark);
        m.name = name;
        m.reflectance = spectrum;
        m.roughness = rough;
        m.micro_detail = D::MembraneRoof;
        m.bump_strength = .06f;
        m.bump_scale = 12;
        m.density_kg_m3 = 950;
        m.thermal_emissivity = emissivity;
        m.combustibility = .39f;
        m.specific_heat_j_kgk = 1800;
        m.weathering_tint = {.115f, .09f, .066f};
        return asset.custom_materials.register_material(m);
    }
    // Low-slope field: overlapped sheets, ponding rings around low spots, silt along the parapet.
    void roofField(Frame a, float w, float d, float sheet, MaterialId ply, float budget,
                   float lift = .0045f) {
        struct Basin {
            Vec2 center, radii;
        };
        std::vector<Basin> pools(size_t(6 + w * d / 55));
        for (size_t i = 0; i < pools.size(); i++) {
            Rng r(seed.child("low_spot", i));
            float u = r.range(-.47f, .47f), v = r.range(-.47f, .47f);
            float across = r.range(.5f, 2.3f), along = r.range(.35f, 1.5f);
            pools[i] = {{u * w, v * d}, {across, along}};
        }
        a.box({0, 0, -.09f}, {w, d, .15f}, rubber);
        int strips = std::max(1, int(std::ceil(w / sheet)));
        auto field = soiled(a, "Weathered roof sheets", ply, dust);
        float width = w / strips, density = std::min(20.f, std::sqrt(budget / (w * d)));
        for (int i = 0; i < strips; i++) {
            Rng r(seed.child("roll", i));
            float left = i * width - w / 2, tint = r.range(-.32f, .12f);
            int nx = std::max(2, int(width * density)), ny = std::max(2, int(d * density));
            field.commit(grid(nx, ny, ply, a.part, [&](float u, float v, SurfaceAttrs &t) {
                Vec3 p{left + u * width, (v - .5f) * d, 0};
                float margin = std::min(w / 2 - std::abs(p.x), d / 2 - std::abs(p.y));
                float fuzz = fbm(phase + p * 1.9f, 4), silt = 0;
                for (auto &b : pools) {
                    float q = std::hypot((p.x - b.center.x) / b.radii.x, (p.y - b.center.y) / b.radii.y);
                    if (q > 1.5f) continue;
                    q += .3f * fuzz;
                    float rim = 1 - smoothstep(.015f, .13f, std::abs(q - 1));
                    silt = std::max(silt, .34f * (1 - smoothstep(.8f, 1.05f, q)) + .42f * rim);
                }
                float film = smoothstep(-.12f, .4f, fbm(phase * 3.f + p * Vec3{.45f, .3f, 1}, 4));
                float dirt = saturate(wear * (1.3f * silt + .75f * std::exp(-margin * 2.2f) + .55f * film));
                t.color_jitter = clampf(tint + .45f * fuzz, -1, 1);
                field.coat(.62f * dirt);
                t.moisture = dirt * (.2f + .7f * env.moisture);
                p.z = lift * fuzz + env.snow_load * (.06f + .04f * fuzz + .1f * std::exp(-margin * 2));
                return p;
            }));
            if (i && lift < .01f) a.box({left, 0, .001f}, {.08f, d, .009f}, ply, 0, tint - .5f);
            if (lift < .01f && r.chance(.8f * wear)) {
                float x = left + width * r.range(.25f, .75f), y = r.range(-.42f, .42f) * d;
                float len = r.range(.4f, 1.1f), turn = r.range(-.1f, .1f);
                a.offset(x, y, .005f)
                    .local(Mat4::rotation_z(turn))
                    .box({}, {.5f, len, .009f}, ply, .002f, .6f);
            }
        }
    }
    // Folded coping in shop lengths over the parapet's top edge.
    void coping(Frame f, float run, float thick, MaterialId metal, float length = 3.05f) {
        int n = std::max(1, int(std::ceil(run / length)));
        for (int j = 0; j < n; j++) {
            Rng r(seed.child("coping", j));
            float tint = r.range(-.2f, .2f);
            auto p = f.offset(run * ((j + .5f) / n - .5f), -thick / 2, 0);
            p.box({0, 0, .015f}, {run / n - .004f, thick + .07f, .03f}, metal, .004f, tint);
            for (float s : {-1.f, 1.f})
                p.box({0, s * (thick / 2 + .03f), -.045f}, {run / n - .004f, .012f, .11f}, metal, .003f,
                      tint);
            if (j) p.box({-run / n / 2, 0, .02f}, {.09f, thick + .085f, .026f}, metal, .004f, tint - .2f);
        }
    }

    // Packaged rooftop unit on a flashed curb: condenser fans on top, coil, economizer hood, service panels.
    size_t packagedUnit(PartId plant, MaterialId coating, float w, float d, float h, int fans) {
        Prototype p;
        p.name = "Packaged rooftop unit";
        Frame a{p.meshes.emplace_back(), plant};
        a.box({0, 0, .02f}, {w + .5f, d + .5f, .05f}, rubber, .012f);
        a.box({0, 0, .18f}, {w - .1f, d - .1f, .32f}, zinc, .008f);
        a.box({0, 0, .37f}, {w + .02f, d + .02f, .09f}, bronze, .008f);
        float z0 = .42f, top = z0 + h;
        a.box({0, 0, z0 + h / 2}, {w - .07f, d - .07f, h}, dark);
        float coil = w * (fans > 1 ? .5f : .42f);
        for (float s : {-1.f, 1.f}) {
            auto e = a.local(Mat4::rotation_z(s < 0 ? kPi : 0)).offset(0, d / 2 - .02f, z0);
            // Formed fins shade the coil; they stay legible in raking light.
            float c = s * (w / 2 - coil / 2);
            for (int i = 0; i < int(coil / .045f); i++)
                e.box({c - coil / 2 + .03f + i * .045f, 0, h / 2}, {.007f, .035f, h - .12f}, zinc);
            for (float z : {.04f, h / 2, h - .04f})
                e.box({c, .008f, z}, {coil, .05f, .05f}, coating, .005f);
            float rest = w - coil;
            int n = std::max(2, int(std::round(rest / .8f)));
            for (int i = 0; i < n; i++) {
                float u = -s * (w / 2 - (i + .5f) * rest / n);
                e.box({u, 0, h / 2}, {rest / n - .012f, .05f, h - .02f}, coating, .006f,
                      .12f * ((i & 1) - .5f));
                e.box({u + .3f * rest / n, .035f, h * .55f}, {.03f, .03f, .16f}, bronze, .006f);
                for (float k : {-.42f, .42f})
                    for (float z : {.08f, h - .08f})
                        e.rod({u + k * rest / n, .02f, z}, {u + k * rest / n, .034f, z}, .012f,
                              wear > .5f && z < .1f ? rust : zinc, 6);
            }
            for (float u : {-w / 2 + .03f, w / 2 - .03f, c - s * coil / 2})
                e.box({u, .006f, h / 2}, {.06f, .06f, h}, coating, .006f);
        }
        a.box({w / 2 - .02f, 0, z0 + h / 2}, {.04f, d - .06f, h - .03f}, coating, .006f);
        a.box({-w / 2 + .02f, 0, z0 + h / 2}, {.04f, d - .06f, h - .03f}, coating, .006f);
        // Outside-air hood, open below, over a bird screen.
        auto hood = a.offset(-w / 2 - .22f, 0, z0 + h * .62f);
        hood.local(Mat4::rotation_y(-.62f)).box({0, 0, .13f}, {.62f, d * .7f, .025f}, coating, .005f);
        for (float s : {-1.f, 1.f})
            hood.box({.06f, s * d * .35f, -.06f}, {.36f, .02f, .34f}, coating, .004f);
        hood.box({.21f, 0, -.08f}, {.02f, d * .66f, .4f}, zinc);
        a.box({0, 0, top + .02f}, {w + .07f, d + .07f, .05f}, coating, .01f);
        a.box({w / 2 - coil, 0, top + .048f}, {.02f, d + .06f, .012f}, bronze);
        a.box({-w * .27f, d * .1f, top + .05f}, {w * .3f, d * .55f, .012f}, coating, .004f, -.3f);
        float radius = std::min(.41f * d, fans > 1 ? .23f * coil : .42f * coil);
        for (int i = 0; i < fans; i++) {
            float across = fans > 1 ? (i % 2 ? .245f : -.245f) * coil : 0;
            float along = fans > 2 ? (i / 2 ? .24f : -.24f) * d : 0;
            auto fan = a.offset(w / 2 - coil / 2 + across, along, top + .045f);
            fan.rod({0, 0, 0}, {0, 0, .006f}, radius, dark, 40);
            fan.ring(0, radius + .03f, .04f, .12f, coating);
            fan.rod({0, 0, .01f}, {0, 0, .08f}, .2f * radius, bronze, 20);
            for (int k = 0; k < 4; k++)
                fan.local(Mat4::rotation_z(k * kHalfPi + i) * at(.56f * radius, 0, .05f) *
                          Mat4::rotation_x(.42f))
                    .box({}, {.74f * radius, .42f * radius, .006f}, satin, .002f);
            auto &wire = p.curves.emplace_back();
            wire.type = CurveSet::CurveType::RoundBSpline;
            wire.material = bronze;
            wire.part = plant;
            for (int k = 1; k <= 9; k++) {
                std::vector<Vec3> loop;
                for (int j = 0; j <= 34; j++) {
                    float t = kTwoPi * j / 32, q = radius * k / 9;
                    loop.push_back(fan.xf.transform_point({q * std::cos(t), q * std::sin(t), .118f}));
                }
                wire.add_strand(loop, std::vector<float>(loop.size(), .0035f));
            }
            for (int k = 0; k < 4; k++)
                fan.local(Mat4::rotation_z(k * kPi / 4))
                    .rod({-radius, 0, .112f}, {radius, 0, .112f}, .005f, bronze, 6);
        }
        a.box({-w * .1f, d / 2 + .09f, z0 + h * .45f}, {.22f, .12f, .34f}, zinc, .006f);
        a.rod({-w * .1f, d / 2 + .09f, z0 + h * .3f}, {-w * .1f, d / 2 + .09f, .02f}, .018f, zinc);
        a.rod({-w * .3f, -d / 2 - .1f, z0 + .1f}, {-w * .3f, -d / 2 - .1f, .02f}, .022f, bronze);
        a.rod({-w * .3f, -d / 2 - .1f, z0 + .1f}, {-w * .3f, -d / 2, z0 + .1f}, .022f, bronze);
        return repeat(std::move(p));
    }

    void plumbingVent(Frame a, float r, float h) {
        a.box({0, 0, .012f}, {5 * r + .2f, 5 * r + .2f, .03f}, rubber, .008f);
        a.rod({0, 0, 0}, {0, 0, .15f}, r + .07f, rubber, 20, r + .008f);
        a.ring(.1f, r, .008f, h - .1f, zinc, 20);
        a.rod({0, 0, .1f}, {0, 0, h - .06f}, r - .009f, dark, 16);
    }
    // Spun aluminium upblast fan on a curb; grease vapour stains the sheet downwind.
    void exhaustFan(Frame a, float s) {
        a.box({0, 0, .02f * s}, {1.15f * s, 1.15f * s, .05f * s}, rubber, .01f * s);
        a.box({0, 0, .2f * s}, {.78f * s, .78f * s, .38f * s}, zinc, .01f * s);
        a.box({0, 0, .4f * s}, {.88f * s, .88f * s, .04f * s}, satin, .008f * s);
        a.rod({0, 0, .42f * s}, {0, 0, .56f * s}, .3f * s, satin, 32, .42f * s);
        a.ring(.56f * s, .45f * s, .03f * s, .26f * s, satin, 40);
        a.rod({0, 0, .56f * s}, {0, 0, .6f * s}, .41f * s, dark, 32);
        a.rod({0, 0, .6f * s}, {0, 0, .84f * s}, .25f * s, satin, 32);
        a.rod({0, 0, .84f * s}, {0, 0, .93f * s}, .25f * s, satin, 32, .12f * s);
    }
    // Gas line on timber sleepers.
    void pipeRun(Frame a, Vec3 from, Vec3 to, float r, MaterialId id) {
        a.rod(from, to, r, id, 10);
        float len = length(to - from);
        Vec3 dir = (to - from) / len, side = cross(Z, dir);
        for (float s = .5f; s < len; s += 2.1f) {
            Vec3 p = from + dir * s;
            a.local(Mat4::from_basis(dir, side, Z, {p.x, p.y, 0}))
                .box({0, 0, (p.z - r) / 2}, {.11f, .32f, p.z - r}, mat_id(B::WeatheredTimber), .008f);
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

struct Plaza : Kit {
    float x = .5f * size("length", 32, 20, 60), y = .5f * size("depth", 13, 9, 24);
    int bays = std::max(2, int(std::round(2 * x / size("bay_width", 8, 6, 10))));
    float bay = 2 * x / bays, floorZ = .15f, deckZ = 4.35f, rear = 4.95f;

    PartId base = part("Slab and footing", "building.foundation");
    PartId walls = part("Stucco facade", "building.wall");
    PartId block = part("Painted masonry", "building.wall");
    PartId trim = part("Cornices and reveals", "building.trim");
    PartId metal = part("Aluminium framing", "building.window_frame");
    PartId glazing = part("Storefront glazing", "building.glass");
    PartId entry = part("Doors and hardware", "building.door");
    PartId rooms = part("Shop interiors", "building.interior");
    PartId shade = part("Metal awnings", "building.awning");
    PartId signs = part("Tenant signs", "building.sign");
    PartId cover = part("Roof membrane", "building.roof");
    PartId plant = part("Rooftop mechanical", "building.hvac");
    PartId drains = part("Scuppers and leaders", "building.drainage");
    PartId meters = part("Service equipment", "building.utility");
    PartId walk = part("Sidewalk and curb", "ground.sidewalk");
    PartId lot = part("Parking bay", "ground.asphalt");
    PartId street = part("Site furniture", "infrastructure.furniture");
    PartId planting = part("Foundation planting", "vegetation.shrub");

    MaterialId stucco(const char *name, Vec3 c) {
        return mineral(name, lerp(c, Vec3(.35f, .32f, .27f), .5f * fade), 1.12f * c.x, D::StuccoTrowel, .1f,
                       26);
    }
    MaterialId plaster3[3] = {stucco("stucco_sand", {.44, .345, .235}),
                              stucco("stucco_cream", {.53, .465, .35}),
                              stucco("stucco_terracotta", {.33, .155, .085})};
    MaterialId moulding = stucco("cornice_white", {.58, .55, .48});
    MaterialId stone = mineral("ledgestone", {.215, .175, .135}, .26f, D::StoneVeneer, .3f, 1);
    MaterialId cmu = mineral("painted_block", {.42, .355, .265}, .46f, D::LimeMortar, .16f, 48);
    MaterialId grout = mineral("painted_joint", {.33, .28, .21}, .38f, D::LimeMortar, .1f, 60);
    MaterialId frame = finish(zinc, "clear_anodized", {.36, .355, .34}, .34f, .38f);
    MaterialId awning = enamel("awning_bronze", {.052, .043, .035}, .12f);
    MaterialId awningGreen = enamel("awning_green", {.028, .09, .062}, .1f);
    MaterialId grey = enamel("equipment_beige", {.44, .425, .375}, .48f);
    MaterialId door = enamel("service_door", {.17, .14, .11}, .24f);
    MaterialId white = enamel("sign_white", {.67, .67, .63}, .68f);
    MaterialId red = enamel("sign_red", {.42, .025, .018}, .5f);
    MaterialId blue = enamel("sign_blue", {.02, .075, .25}, .28f);
    MaterialId yellow = enamel("pipe_yellow", {.55, .34, .03}, .6f);
    MaterialId ply = membrane("aged_tpo", Spectrum12::from_rgb_and_nir({.56, .55, .52}, .56f), .7f, .9f);

    float parapet(int i) const {
        const float heights[] = {5.75f, 6.9f, 5.5f, 6.35f};
        return heights[i % 4];
    }
    float proud(int i) const {
        const float steps[] = {.12f, .5f, 0.f, .3f};
        return steps[i % 4];
    }

    void slopedAwning(Frame f, float w) {
        constexpr float reach = 1.45f, drop = .75f;
        float slope = std::atan2(drop, reach), run = std::hypot(drop, reach);
        auto a = f.offset(0, .02f, 3.92f).local(Mat4::rotation_x(-slope));
        a.box({0, run / 2, 0}, {w, run, .02f}, awningGreen, .003f);
        int seams = int(std::round(w / .4f));
        for (int i = 0; i <= seams; i++) {
            Rng r(seed.child("pan", i));
            float u = (i - .5f * seams) * w / seams;
            a.box({u, run / 2, .028f}, {.022f, run, .045f}, awningGreen, .004f, r.range(-.2f, .2f));
        }
        f.box({0, reach + .02f, 3.12f}, {w + .02f, .03f, .17f}, awningGreen, .005f);
        for (int i = 0; i <= 4; i++) {
            float u = (i - 2.f) * (w - .1f) / 4;
            f.rod({u, .02f, 3.14f}, {u, reach, 3.14f}, .022f, awning);
            f.rod({u, .04f, 3.8f}, {u, reach - .05f, 3.16f}, .02f, awning);
        }
        for (float s : {-1.f, 1.f}) {
            Mesh cheek;
            cheek.default_material = awningGreen;
            cheek.default_part = shade;
            cheek.double_sided = true;
            float u = s * w / 2;
            cheek.positions = {{u, .02f, 3.92f}, {u, .02f, 3.1f}, {u, reach, 3.1f}, {u, reach, 3.18f}};
            cheek.indices = {0, 1, 2, 0, 2, 3};
            f.add(cheek);
        }
    }
    void flatAwning(Frame f, float w) {
        constexpr float reach = 1.6f, z = 3.28f;
        for (float s : {-1.f, 1.f}) {
            f.box({0, reach / 2 + s * (reach / 2 - .04f), z}, {w, .08f, .2f}, awning, .006f);
            f.box({s * (w / 2 - .04f), reach / 2, z}, {.08f, reach, .2f}, awning, .006f);
        }
        f.box({0, reach / 2, z + .04f}, {w - .1f, reach - .1f, .035f}, awning);
        for (int i = 1; i < int(w / .3f); i++)
            f.box({i * .3f - w / 2, reach / 2, z + .015f}, {.02f, reach - .14f, .03f}, awning, .002f);
        for (int i = 0; i < 4; i++) {
            float u = (i - 1.5f) * w / 3.5f;
            f.rod({u, .02f, z + 1.05f}, {u, reach - .25f, z + .1f}, .013f, frame, 10);
            f.box({u, .015f, z + 1.05f}, {.14f, .03f, .14f}, awning, .005f);
            f.rod({u - .03f, reach - .25f, z + .11f}, {u + .03f, reach - .25f, z + .11f}, .024f, zinc);
            f.rod({u, .85f, z - .1f}, {u, .85f, z + .02f}, .07f, awning, 20);
            f.rod({u, .85f, z - .105f}, {u, .85f, z - .098f}, .055f, white, 20);
        }
    }

    void shop(int i) {
        const char *names[] = {"HARDWARE", "MARKET", "LAUNDRY", "BAKERY", "BOOKS", "PHARMACY"};
        float cx = x - (i + .5f) * bay, p = proud(i), h = parapet(i) - floorZ, t = .32f;
        auto f = group("Shop front", walls, at(cx, y + p, floorZ));
        float half = bay / 2 - .68f, head = 3.02f;
        auto skin = plaster3[i % 3];
        wall(f, bay, h, t, skin, {{-half, half, 0, head}});
        // Raised bays return to the roof with their own coping.
        for (float s : {-1.f, 1.f}) {
            auto r = f.local(at(s * bay / 2, 0, 0) * Mat4::rotation_z(-s * kHalfPi));
            wall(r.offset(s * (p + 1.1f) / 2, 0, 0), p + 1.1f, h, .16f, skin);
            coping(r.offset(s * (p + 1.1f) / 2, 0, h), p + 1.1f, .18f, awning);
        }
        coping(f.as(trim).offset(0, 0, h), bay + .04f, t, awning);
        // Foam cornice built out in three steps; heights break with each tenant.
        float z = h - .1f;
        for (Vec3 step : {Vec3{.34f, .13f, 0}, Vec3{.22f, .17f, 0}, Vec3{.1f, .12f, 0}}) {
            f.as(trim).box({0, step.x / 2 - .02f, z - step.y / 2},
                           {bay + 1.6f * step.x, step.x + .04f, step.y}, moulding, .014f);
            z -= step.y;
        }
        // V-grooves divide the finish coat into workable fields.
        auto g = f.as(trim);
        for (float gz : {head + .34f, z - .28f})
            g.box({0, .0005f, gz}, {bay - .01f, .003f, .016f}, rubber);
        for (float s : {-1.f, 1.f}) {
            g.box({s * half, .0005f, (z - .28f + head + .34f) / 2}, {.014f, .003f, z - head - .62f}, rubber);
            float u = s * (half + bay / 2) / 2, w = bay / 2 - half;
            auto pier = f.offset(u, 0, 0);
            pier.box({0, .035f, .5f}, {w, .11f, 1.f}, stone, .012f);
            pier.box({0, .045f, 1.03f}, {w + .01f, .15f, .07f}, moulding, .012f);
            pier.as(street).box({0, .1f, 2.2f}, {.15f, .16f, .34f}, awning, .02f);
            pier.as(street).box({0, .1f, 2.02f}, {.11f, .12f, .02f}, white);
        }
        // Tenant glass sits deep in the opening, on a masonry bulkhead.
        int lights = std::max(4, int(std::round(2 * half / 1.02f)));
        int doorAt = (i % 2) ? lights / 2 - 1 : 1, leaves = i % 2 ? 2 : 1;
        auto s = f.as(metal).offset(0, -.42f, 0);
        storefront(s, 2 * half - .06f, head - .02f, lights, doorAt, leaves, i % 2 ? bronze : frame, glazing,
                   entry);
        for (float k : {-1.f, 1.f})
            f.box({k * (half - .014f), -.3f, head / 2}, {.03f, .28f, head}, skin);
        f.box({0, -.3f, head - .012f}, {2 * half, .28f, .03f}, skin);
        f.as(base).box({0, -.2f, -.03f}, {2 * half, .6f, .07f}, broom, .004f);
        fitout(s.as(rooms).offset(0, -.12f, 0), seed.child("tenant", i), bay - .3f, .55f * y, head);
        // Vinyl hours panel and posters break up the lower lites.
        for (int k = 0; k < 4; k++) {
            Rng r(seed.child("poster", i).child(k));
            int lite = r.range_int(0, lights - 1);
            float u = (lite + .5f - .5f * lights) * 2 * half / lights, pz = r.range(1.2f, 1.6f);
            float pw = r.range(.3f, .62f), ph = r.range(.4f, .8f);
            if (lite >= doorAt && lite < doorAt + leaves) pw = .3f, ph = .36f;
            s.as(signs).box({u, -.004f, pz}, {pw, .004f, ph}, goods[r.range_int(0, 5)], 0, .4f);
            s.as(signs).box({u, .0f, pz + .1f * ph}, {pw * .8f, .004f, ph * .4f}, white, 0, .3f);
        }
        if (i % 2)
            flatAwning(f.as(shade), 2 * half + .5f);
        else
            slopedAwning(f.as(shade), 2 * half + .3f);
        MaterialId colors[] = {red, blue, white, red};
        float lz = std::max(4.05f, .5f * (z - .28f + 3.95f) - .24f);
        letters(f.as(signs).offset(0, 0, lz),
                params.get_string("tenant_" + std::to_string(i + 1), names[i % 6]), .5f, .11f, bronze,
                colors[i % 4], .95f);
    }

    void shell() {
        auto f = group("Footing and slab", base);
        f.box({0, 0, (floorZ - .6f) / 2}, {2 * x + .04f, 2 * y + .04f, floorZ + .6f}, broom, .01f);
        auto unit = masonry("Split-face block", cmu, grout, block, {.39f, .1f, .19f}, .0012f, .22f);
        for (int i = 1; i < 4; i++) {
            bool end = i % 2;
            auto w = group("Masonry wall", block, side(i, x, y) * at(0, 0, floorZ));
            float run = end ? 2 * y - .4f : 2 * x, h = end ? rear + .35f : rear;
            std::vector<Hole> holes;
            if (!end)
                for (int k = 0; k < bays; k++) {
                    float u = (k + .5f) * bay - x + 1.6f;
                    holes.push_back({u - .55f, u + .55f, 0, 2.2f});
                }
            bond(w.offset(end ? (i == 1 ? .15f : -.15f) : 0, 0, 0), seed.child("block", i), run, h, unit,
                 holes);
            wall(w.as(cover).local(at(0, -.42f, deckZ - floorZ) * Mat4::rotation_z(kPi)), run,
                 h - deckZ + floorZ, .1f, ply);
            coping(w.as(trim).offset(0, .02f, h), run + (end ? 0 : .06f), .44f, zinc);
            for (auto &o : holes)
                service(w, .5f * (o.x0 + o.x1));
            if (end) continue;
            for (int k = 0; k <= bays; k++) {
                float u = clampf(k * bay - x, -x + .5f, x - .5f);
                leader(w.as(drains).offset(u, 0, 0), deckZ - floorZ);
            }
        }
        // Bond beam band breaks the long end walls.
        for (int i : {1, 3}) {
            auto w = group("Painted band", trim, side(i, x, y) * at(0, 0, floorZ));
            w.box({0, .006f, 4.05f}, {2 * y - .7f, .03f, .28f}, plaster3[2], .006f);
            for (float u : {-.45f * y, .45f * y}) {
                w.as(street).box({u, .1f, 3.2f}, {.36f, .2f, .22f}, awning, .02f);
                w.as(street).box({u, .11f, 3.08f}, {.3f, .16f, .03f}, white);
            }
        }
    }
    void service(Frame w, float u) {
        auto f = w.as(entry).offset(u, 0, 0);
        for (float s : {-1.f, 1.f})
            f.box({s * .52f, -.06f, 1.1f}, {.07f, .14f, 2.2f}, door, .005f);
        f.box({0, -.06f, 2.16f}, {1.1f, .14f, .08f}, door, .005f);
        f.box({0, -.09f, 1.07f}, {.98f, .05f, 2.1f}, door, .004f, .25f);
        f.box({0, -.062f, .2f}, {.9f, .006f, .32f}, satin, .002f);
        f.rod({.4f, -.06f, 1.02f}, {.4f, .02f, 1.02f}, .026f, satin);
        f.rod({.28f, .02f, 1.02f}, {.41f, .02f, 1.02f}, .012f, satin, 8);
        f.box({0, -.2f, 1.1f}, {1.1f, .1f, 2.2f}, rubber);
        f.box({0, .09f, 2.5f}, {.34f, .18f, .2f}, awning, .02f);
        f.box({0, .1f, 2.395f}, {.28f, .14f, .02f}, white);
        // Meter bank, conduit and gas set beside each tenant's door.
        auto e = w.as(meters).offset(u + 1.7f, 0, 0);
        e.box({0, .09f, 1.45f}, {.52f, .18f, .9f}, grey, .012f);
        e.box({0, .187f, 1.32f}, {.46f, .012f, .5f}, grey, .006f, -.2f);
        e.rod({0, .18f, 1.68f}, {0, .25f, 1.68f}, .085f, glassy, 24);
        e.rod({.12f, .07f, 1.9f}, {.12f, .07f, 4.7f}, .03f, zinc, 10);
        e.rod({-.12f, .07f, 0}, {-.12f, .07f, 1.02f}, .03f, zinc, 10);
        auto g = e.offset(.95f, .2f, 0);
        g.rod({0, 0, -.1f}, {0, 0, .55f}, .022f, grey, 10);
        g.box({.15f, 0, .72f}, {.26f, .17f, .32f}, grey, .05f);
        g.rod({0, 0, .55f}, {.3f, 0, .55f}, .022f, grey, 10);
        g.rod({.3f, 0, .55f}, {.3f, 0, 1.05f}, .022f, grey, 10);
        g.rod({.3f, 0, 1.05f}, {.3f, -.2f, 1.05f}, .022f, grey, 10);
    }
    MaterialId glassy = finish(dark, "meter_glass", {.06, .065, .068}, .08f, .1f);
    void leader(Frame a, float h) {
        a.box({0, .1f, h - .08f}, {.34f, .22f, .26f}, zinc, .012f);
        a.box({0, .1f, h + .06f}, {.38f, .25f, .04f}, zinc, .004f);
        a.box({0, .08f, h / 2}, {.11f, .1f, h - .36f}, zinc, .008f, -.2f);
        for (float z = .5f; z < h - .4f; z += 1.3f)
            a.box({0, .07f, z}, {.17f, .14f, .035f}, wear > .6f ? rust : zinc, .003f);
        a.local(at(0, .16f, .12f) * Mat4::rotation_x(.9f)).box({}, {.115f, .1f, .28f}, zinc, .008f);
    }

    void roofscape() {
        auto a = group("Roof field", cover, at(0, 0, deckZ));
        roofField(a, 2 * x - .7f, 2 * y - .7f, 3.05f, ply, 60000);
        size_t unit = packagedUnit(plant, grey, 2.25f, 1.35f, .98f, 2);
        auto k = group("Penetrations", plant, at(0, 0, deckZ));
        float gas = -.3f * y - 1.3f;
        for (int i = 0; i < bays; i++) {
            Rng r(seed.child("roof", i));
            float cx = (i + .5f) * bay - x;
            float u = cx + r.range(-.9f, .7f), v = -.3f * y + 1.1f + r.range(-.35f, .5f),
                  scale = r.range(.9f, 1.12f);
            bool turned = r.chance(.25f);
            place(unit,
                  at(u, v, 0) * at(0, 0, deckZ) * Mat4::rotation_z(turned ? kPi : 0) * Mat4::scale(scale));
            float vx = cx + r.range(1.6f, 2.7f), vy = r.range(-.62f, -.42f) * y;
            plumbingVent(k.offset(vx, vy, 0), .05f, r.range(.35f, .5f));
            plumbingVent(k.offset(vx - .8f, vy + .5f, 0), .04f, .32f);
            float fx = cx - r.range(1.8f, 2.9f), fy = r.range(.1f, .5f) * y, fs = r.range(.75f, 1.f);
            exhaustFan(k.offset(fx, fy, 0), fs);
            k.rod({u, gas, .16f}, {u, v - .7f, .16f}, .02f, yellow, 8);
            k.rod({u, v - .7f, .16f}, {u, v - .7f, .5f}, .02f, yellow, 8);
            for (int j = 0; j < 4; j++) {
                float shift = r.range(-.03f, .03f);
                k.box({u - 1.7f, v - .9f + .78f * j, .012f}, {.74f, .74f, .022f}, rubber, .006f, shift * 8);
            }
        }
        pipeRun(k, {-x + 1.2f, gas, .16f}, {x - 1.2f, gas, .16f}, .028f, yellow);
        // Bilco hatch above the last tenant's stock room.
        auto h = k.offset(-x + 1.6f, -.55f * y, 0);
        h.box({0, 0, .2f}, {1.05f, .92f, .4f}, zinc, .012f);
        h.box({0, 0, .43f}, {1.16f, 1.03f, .09f}, grey, .015f);
        h.rod({.3f, .52f, .47f}, {-.3f, .52f, .47f}, .018f, bronze, 8);
        // Braces hold up the taller false fronts.
        for (int i = 0; i < bays; i++)
            for (float s : {-.3f, .3f}) {
                float u = x - (i + .5f + s) * bay, h0 = parapet(i) - deckZ - .3f;
                float back = y + proud(i) - .36f;
                k.rod({u, back, h0}, {u, y - .35f - .8f * h0, .06f}, .035f, zinc, 8);
                k.box({u, y - .35f - .8f * h0, .03f}, {.3f, .3f, .05f}, rubber, .008f);
                float cx = x - (i + .5f) * bay;
                float gap = proud(i) + .08f;
                if (s > 0)
                    k.as(cover).box({cx, y - .37f + gap / 2, .004f}, {bay - .02f, gap, .03f}, ply, 0, -.35f);
                if (s > 0)
                    k.as(cover).box({cx, y + proud(i) - .345f, h0 / 2 + .1f}, {bay - .05f, .03f, h0 + .3f},
                                    ply, 0, -.25f);
            }
    }

    void ground() {
        float w = 2 * x + 1.6f, reach = 3.2f;
        auto f = group("Sidewalk", walk, at(0, y + reach / 2, floorZ));
        slabs(f, w, reach, 2 * int(std::round(w / 3.2f)), 2, broom, .2f, [&](Vec3 p) {
            float drip = std::exp(-9 * std::abs(p.y - y - 1.75f));
            return .22f * drip + .3f * smoothstep(.2f, .5f, fbm(phase + p * 2.1f, 3));
        });
        auto c = group("Curb", walk, at(0, y + reach + .08f, .01f));
        curb(c, w, broom);
        auto red2 = finish(broom, "curb_red", {.3, .05, .035}, .4f, .8f);
        for (int i = 0; i < 14; i++) {
            Rng r(seed.child("firelane", i));
            if (r.chance(.5f * wear)) continue;
            c.box({x - 1.f - i * .24f, .004f, .055f}, {.235f, .165f, .195f}, red2, .016f, r.range(-.3f, .2f));
        }
        float stall = 5.6f, front = y + reach + .16f;
        int n = 2 * bays * 3 / 2;
        float pitch = w / n;
        auto a = group("Parking bay", lot, at(0, front + stall / 2, .02f));
        pave(a, w, stall, mat_id(B::AsphaltWeathered), 7, [&](Vec3 p) {
            float u = std::remainder(p.x + (n % 2 ? 0 : pitch / 2), pitch);
            float spot = std::exp(-2.6f * std::hypot(u, .7f * (p.y + .9f)));
            return 1.2f * spot * smoothstep(-.3f, .3f, fbm(phase + p * 3.1f, 3)) +
                   .5f * std::exp(-3 * (p.y + stall / 2));
        });
        auto m = group("Stall markings", lot, at(0, front, .021f));
        for (int i = 0; i <= n; i++)
            stripe(m,
                   {i * pitch - w / 2 +
                        (i == 0   ? .06f
                         : i == n ? -.06f
                                  : 0),
                    .15f},
                   {i * pitch - w / 2 +
                        (i == 0   ? .06f
                         : i == n ? -.06f
                                  : 0),
                    stall - .3f},
                   .1f, traffic);
        auto access = mineral("access_blue", {.035, .1, .27}, .12f, D::AsphaltPaving, .1f, 24);
        int ada = n / 2;
        for (int k = 0; k < 9; k++)
            stripe(m, {(ada + .5f - .47f) * pitch - w / 2, .2f + k * .55f},
                   {(ada + .5f + .47f) * pitch - w / 2, .75f + k * .55f}, .09f, access);
        for (int i : {ada - 1, ada + 1}) {
            auto s = m.offset((i + .5f) * pitch - w / 2, 3.4f, 0);
            s.box({0, 0, .002f}, {1.2f, 1.2f, .003f}, access, 0, -.1f);
            // Wheelchair symbol reduced to its main strokes.
            for (int k = 0; k < 18; k++) {
                float t = kPi * (.62f + 1.35f * k / 18);
                s.box({.26f * std::cos(t), .26f * std::sin(t) + .12f, .005f}, {.085f, .085f, .003f}, traffic);
            }
            stripe(s.offset(0, 0, .003f), {.02f, -.38f}, {.02f, .1f}, .08f, traffic);
            stripe(s.offset(0, 0, .003f), {.02f, .08f}, {-.26f, .1f}, .08f, traffic);
            s.rod({.02f, -.46f, .004f}, {.02f, -.46f, .0065f}, .07f, traffic, 14);
        }
        for (int i = 0; i < n; i++) {
            if (i == ada) continue;
            Rng r(seed.child("stop", i));
            float skew = r.range(-.03f, .03f), dy = r.range(-.05f, .05f), tint = r.range(-.4f, .4f);
            auto p = m.offset((i + .5f) * pitch - w / 2, .62f + dy, 0).local(Mat4::rotation_z(skew));
            p.box({0, 0, .06f}, {1.75f, .17f, .13f}, broom, .035f, tint);
            for (float s : {-.6f, .6f})
                p.rod({s, 0, .12f}, {s, 0, .129f}, .016f, rust, 8);
        }
        // Accessible route: ramp down through the curb with a detectable strip.
        auto ramp = m.offset((ada + .5f) * pitch - w / 2, -.02f, 0);
        ramp.as(walk)
            .local(at(0, .32f, .055f) * Mat4::rotation_x(-.19f))
            .box({}, {1.6f, .85f, .06f}, broom, .005f, .2f);
        ramp.as(walk).box({0, -.55f, floorZ - .018f}, {1.5f, .6f, .012f}, yellow, .003f);
        furniture(reach);
        auto back = group("Rear service walk", walk, at(0, -y - .75f, .05f));
        slabs(back, 2 * x, 1.5f, 2 * bays, 1, broom, .2f, [&](Vec3) { return .25f; });
        size_t stones = gravel(walk), bush = shrubs(planting), grass = tufts(planting);
        for (int i = 1; i < 4; i++) {
            bool end = i % 2;
            Frame v{meshes.front(), planting, side(i, x + .02f, y + (end ? 0 : 1.5f))};
            float run = 2 * (end ? y : x);
            verge(stones, seed.child("verge", i), v, run, end ? .55f : .5f, int(run * 55), .04f);
            scatter(grass, seed.child("weeds", i), v, run, 1.1f, int(run * 5), .5f, 1.3f);
            if (!end) continue;
            for (int k = 0; k < 9; k++) {
                Rng r(seed.child("hedge", i).child(k));
                float u = ((k + .5f) / 9 - .5f) * (run - 1), yaw = r.range(0, kTwoPi),
                      s = r.range(.85f, 1.25f);
                place(bush + k % 4, v.xf * at(u, .62f, 0) * Mat4::rotation_z(yaw) *
                                        Mat4::scale(s * (1 - .7f * env.burn_severity)));
            }
        }
    }
    void furniture(float reach) {
        auto f = group("Benches and bins", street, at(0, y + reach - .75f, floorZ));
        size_t post = bollard(street, yellow, .075f, 1.f);
        for (int i = 0; i < bays; i++) {
            float u = x - i * bay - (i ? 0 : .8f);
            if (i % 2) {
                auto b = f.offset(u, 0, 0);
                for (int k = 0; k < 5; k++)
                    b.box({0, -.2f + k * .1f, .44f}, {1.6f, .08f, .035f}, mat_id(B::WeatheredTimber), .006f,
                          .1f * k - .2f);
                for (int k = 0; k < 3; k++)
                    b.box({0, .25f + k * .02f, .56f + k * .11f}, {1.6f, .03f, .085f},
                          mat_id(B::WeatheredTimber), .006f);
                for (float s : {-.65f, .65f}) {
                    b.box({s, 0, .21f}, {.05f, .46f, .42f}, bronze, .008f);
                    b.box({s, .27f, .6f}, {.05f, .05f, .5f}, bronze, .008f);
                }
            } else {
                bool blown = env.wind_damage > .6f;
                auto b = f.offset(u, 0, blown ? .3f : 0).local(Mat4::rotation_y(blown ? kHalfPi : 0));
                b.rod({0, 0, 0}, {0, 0, .82f}, .27f, bronze, 28);
                for (int k = 0; k < 22; k++) {
                    float t = kTwoPi * k / 22;
                    b.box({.28f * std::cos(t), .28f * std::sin(t), .42f}, {.022f, .022f, .72f}, awning);
                }
                b.rod({0, 0, .82f}, {0, 0, 1.f}, .29f, awning, 28, .16f);
                b.rod({0, 0, 1.f}, {0, 0, 1.004f}, .12f, dark, 20);
            }
        }
        for (int i = 0; i < 3; i++)
            place(post, at((i - 1) * 1.3f, y + reach - .22f, floorZ));
    }

    void build() {
        for (int i = 0; i < bays; i++)
            shop(i);
        shell();
        roofscape();
        ground();
        complete(x + 1.1f, y + 5.3f, {0, 3.6f}, 2.8f, 4. * x * y * 1150);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "strip_mall_storefront";
    asset.category = "building.commercial";
    Plaza{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "strip_mall_storefront", "building.commercial",
    "Four-tenant stucco strip retail center with stepped parapets, metal awnings and serviced roof", generate)
