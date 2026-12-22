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
    // Upright course carried on a steel angle over an opening.
    void soldiers(Frame f, Seed key, float w, float h, const Unit &b) {
        int n = int(std::round(w / b.course));
        f.box({0, -.12f, h / 2}, {w, .222f, h}, b.bed, 0, -.2f);
        for (int i = 0; i < n; i++) {
            Rng r(key.child("soldier", i));
            lay(f, b, r, ((i + .5f) / n - .5f) * w, h / 2, w / n - b.joint, h - b.joint, true);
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
    void arrow(Frame f, MaterialId paint) {
        stripe(f, {0, -1}, {0, .35f}, .16f, paint);
        for (int i = 0; i < 7; i++) {
            float w = .62f * (1 - (i + .5f) / 7);
            f.box({0, .35f + i * .11f, .0015f}, {w, .111f, .003f}, paint, 0, -.1f);
        }
    }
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

struct Restaurant : Kit {
    float x = .5f * size("length", 16, 12, 28), y = .5f * size("width", 10, 8, 18);
    float top = size("height", 5.1f, 4.4f, 7), tower = top + 1.35f, deckZ = top - .75f, floorZ = .15f;
    float wains = 1.05f, sill = .9f, head = 2.85f;
    float tx = -.42f * x, tw = 4.8f;
    float laneW = 3.4f, island = 1.25f;

    PartId base = part("Slab and footing", "building.foundation");
    PartId brickwork = part("Brick veneer", "building.wall");
    PartId cladding = part("Ribbed metal cladding", "building.wall");
    PartId trim = part("Flashing and coping", "building.trim");
    PartId metal = part("Aluminium framing", "building.window_frame");
    PartId glazing = part("Dining and service glazing", "building.glass");
    PartId entry = part("Doors and hardware", "building.door");
    PartId rooms = part("Dining room", "building.interior");
    PartId shade = part("Awnings", "building.awning");
    PartId signs = part("Signs and menu boards", "building.sign");
    PartId cover = part("Roof membrane", "building.roof");
    PartId plant = part("Kitchen exhaust and rooftop units", "building.hvac");
    PartId drains = part("Scuppers and leaders", "building.drainage");
    PartId kit = part("Service equipment", "building.utility");
    PartId walk = part("Sidewalk, curbs and patio", "ground.sidewalk");
    PartId lane = part("Drive-thru lane", "ground.asphalt");
    PartId furniture = part("Patio furniture", "infrastructure.furniture");
    PartId posts = part("Bollards and clearance bar", "infrastructure.bollard");
    PartId planting = part("Island planting", "vegetation.shrub");

    MaterialId clay = finish(mat_id(B::WeatheredRedBrick), "ironspot_brick", {.185, .078, .05}, .22f, .8f);
    MaterialId bed = finish(mat_id(B::LimeMortar), "joint_grey", {.2, .185, .16}, .23f, .88f);
    MaterialId charcoal = enamel("ribbed_charcoal", {.05, .054, .058}, .1f, .46f);
    MaterialId black = enamel("trim_black", {.028, .028, .028}, .05f);
    Vec3 brandColor{params.get_float("brand_r", .48f), params.get_float("brand_g", .075f),
                    params.get_float("brand_b", .018f)};
    MaterialId brand = enamel("brand_orange", brandColor, .55f, .36f);
    MaterialId white = enamel("sign_white", {.68, .68, .64}, .69f);
    MaterialId grey = enamel("equipment_grey", {.43, .425, .39}, .47f);
    MaterialId yellow = enamel("safety_yellow", {.58, .35, .02}, .62f);
    MaterialId green = enamel("umbrella_canvas", {.05, .095, .075}, .12f, .85f);
    MaterialId menu = enamel("menu_backlit", {.52, .43, .3}, .55f, .25f);
    MaterialId screen = finish(dark, "display_glass", {.02, .024, .028}, .03f, .1f);
    MaterialId cedar = finish(mat_id(B::WeatheredTimber), "cedar_slat", {.24, .125, .06}, .42f, .7f);
    MaterialId grease = finish(dark, "grease_film", {.038, .028, .018}, .06f, .3f);
    MaterialId ply =
        membrane("restaurant_tpo", Spectrum12::from_rgb_and_nir({.59, .58, .55}, .58f), .68f, .9f);
    MaterialId kerb = mineral("curb_concrete", {.29, .275, .245}, .31f, D::LimeMortar, .12f, 55);

    // Trapezoidal ribs on concealed fasteners, laid between the openings.
    void ribbed(Frame f, float w, float h, const std::vector<Hole> &holes = {}) {
        cells(w, h, holes, [&](float x0, float x1, float z0, float z1) {
            f.box({(x0 + x1) / 2, -.13f, (z0 + z1) / 2}, {x1 - x0, .2f, z1 - z0}, rubber);
            // Rib positions come from the whole elevation, so they line through above and below openings.
            constexpr float pitch = .15f;
            const Vec2 fold[] = {{0, -.03f}, {.3f, -.03f}, {.38f, 0}, {.62f, 0}, {.7f, -.03f}, {1, -.03f}};
            auto profile = [&](float x) {
                float t = x / pitch - std::floor(x / pitch);
                int i = 0;
                while (i < 4 && t > fold[i + 1].x)
                    i++;
                return lerpf(fold[i].y, fold[i + 1].y,
                             saturate((t - fold[i].x) / (fold[i + 1].x - fold[i].x)));
            };
            std::vector<float> xs{x0};
            for (int rib = int(std::floor(x0 / pitch)); rib * pitch < x1; rib++)
                for (int i = 0; i < 5; i++) {
                    float x = (rib + fold[i].x) * pitch;
                    if (x > xs.back() + .002f && x < x1 - .002f) xs.push_back(x);
                }
            xs.push_back(x1);
            int nx = int(xs.size()) - 1, nz = std::max(1, int((z1 - z0) * 3));
            f.add(grid(nx, nz, charcoal, f.part, [&](float u, float v, SurfaceAttrs &a) {
                float s = xs[nx - int(std::round(u * nx))];
                Vec3 q{s, profile(s), lerpf(z0, z1, v)};
                Vec3 p = f.xf.transform_point(q);
                float rain = runoff(p, h - q.z);
                a.color_jitter = clampf(.3f * fbm(phase + p * .8f, 3) - .3f * rain, -1, 1);
                a.wear = .6f * rain;
                a.drip_factor = .6f * rain;
                return q;
            }));
        });
    }

    Unit bricks{};
    // Brick to the sill, a cast ledge, then metal to the parapet.
    void elevation(Frame f, Seed key, float w, float h, std::vector<Hole> holes, float left, float right) {
        std::vector<Hole> low, high;
        for (auto o : holes) {
            if (o.z0 < wains) low.push_back({o.x0, o.x1, o.z0, std::min(o.z1, wains)});
            high.push_back({o.x0, o.x1, std::max(0.f, o.z0 - wains), o.z1 - wains});
        }
        float c = (left - right) / 2, run = w - left - right;
        for (auto *set : {&low, &high})
            for (auto &o : *set)
                o.x0 -= c, o.x1 -= c;
        bond(f.offset(c, 0, 0), key, run, wains, bricks, low);
        ribbed(f.as(cladding).offset(c, -.04f, wains), run, h - wains, high);
        cells(run, 1, low, [&](float x0, float x1, float, float z1) {
            if (z1 > .99f)
                f.as(trim).box({c + (x0 + x1) / 2, .015f, wains + .025f}, {x1 - x0, .14f, .06f}, kerb, .01f);
        });
        for (auto &o : holes) {
            // Folded head and jamb flashing around each punched opening.
            float u = (o.x0 + o.x1) / 2, ow = o.x1 - o.x0;
            f.as(trim).box({u, -.03f, o.z1 + .04f}, {ow + .16f, .12f, .08f}, black, .005f);
            for (float s : {-1.f, 1.f})
                f.as(trim).box({u + s * (ow / 2 + .035f), -.05f, (std::max(o.z0, 0.f) + o.z1) / 2},
                               {.07f, .2f, o.z1 - o.z0}, black, .005f);
            if (o.z0 > .1f)
                f.as(trim)
                    .local(at(u, .02f, o.z0 - .02f) * Mat4::rotation_x(-.1f))
                    .box({}, {ow + .14f, .2f, .05f}, kerb, .008f);
        }
        f.as(signs).box({c, .004f, h - .42f}, {run, .03f, .12f}, brand, .004f);
    }
    void window(Frame f, const Hole &o, int n) {
        auto s = f.as(metal).offset((o.x0 + o.x1) / 2, -.14f, o.z0);
        storefront(s, o.x1 - o.x0, o.z1 - o.z0, n, -1, 0, bronze, glazing, entry, 9);
    }

    void shell() {
        auto f0 = group("Footing and slab", base);
        f0.box({0, 0, (floorZ - .6f) / 2}, {2 * x - .02f, 2 * y - .02f, floorZ + .6f}, broom, .01f);
        bricks = masonry("Ironspot brick", clay, bed, brickwork, {.21f, .1f, .066f}, .0012f);
        float h = top - floorZ;
        auto front = group("Front elevation", brickwork, side(0, x, y) * at(0, 0, floorZ));
        float t1 = tx + tw / 2;
        std::vector<Hole> f;
        float span = x - t1, ww = std::min(2.7f, span / 3 - .5f);
        for (int i = 0; i < 3; i++) {
            float c = t1 + (i + .5f) * span / 3;
            f.push_back({c - ww / 2, c + ww / 2, sill, head});
        }
        elevation(front, seed.child("front"), 2 * x, h, f, t1 + x, 0);
        elevation(front, seed.child("corner"), 2 * x, h, {}, 0, x - tx + tw / 2);
        for (auto &o : f)
            window(front, o, 3);
        // Entry tower, full brick with a deep portal.
        float th = tower - floorZ, open = 1.75f;
        auto t = front.offset(tx, .55f, 0);
        bond(t, seed.child("tower"), tw, th, bricks, {{-open, open, 0, 3.225f}});
        soldiers(t.offset(0, .006f, 3.f), seed.child("lintel"), 2 * open, .225f, bricks);
        for (float s : {-1.f, 1.f}) {
            auto r = t.local(at(s * tw / 2, 0, 0) * Mat4::rotation_z(-s * kHalfPi));
            bond(r.offset(s * 1.55f, 0, 0), seed.child("return", s > 0), 2.9f, th, bricks);
            coping(r.as(trim).offset(s * 1.5f, .02f, th), 3.1f, .26f, black);
            f0.as(brickwork).box({tx + s * (open + .02f), y + .2f, floorZ + 1.5f}, {.04f, .64f, 3.f}, bed);
        }
        coping(t.as(trim).offset(0, .02f, th), tw + .06f, .26f, black);
        auto back = t.local(at(0, -3.f, deckZ - floorZ) * Mat4::rotation_z(kPi));
        wall(back.as(cover), tw - .2f, tower - deckZ, .15f, ply, {}, -.2f);
        t.as(cover).box({0, -1.5f, th - .5f}, {tw - .3f, 2.8f, .08f}, ply, 0, -.3f);
        t.as(brickwork).box({0, -.35f, 3.04f}, {2 * open, .7f, .06f}, cedar, .004f);
        // Horizontal cedar slats above the portal carry the sign.
        for (int i = 0; i < 9; i++) {
            Rng r(seed.child("slat", i));
            t.as(signs).box({0, .035f, 3.72f + .155f * i}, {tw - .7f, .045f, .13f}, cedar, .006f,
                            r.range(-.5f, .45f));
        }
        letters(t.as(signs).offset(0, .06f, 4.02f), params.get_string("store_name", "EMBER"), .72f, .12f,
                black, white, 1.f);
        auto door = t.as(metal).offset(0, -.6f, 0);
        storefront(door, 2 * open, 3, 4, 1, 2, bronze, glazing, entry, 2.35f);
        t.as(shade).box({0, .6f, 3.33f}, {2 * open + .7f, 1.2f, .12f}, black, .01f);
        for (float s : {-1.f, 1.f})
            t.as(shade).rod({s * open, .02f, 3.62f}, {s * open, 1.05f, 3.4f}, .014f, satin);

        std::vector<Hole> l{{-.72f * y, -.12f * y, sill, head}, {.1f * y, .7f * y, sill, head}};
        auto west = group("Dining elevation", brickwork, side(3, x, y) * at(0, 0, floorZ));
        elevation(west, seed.child("west"), 2 * y, h, l, .1f, .1f);
        for (auto &o : l)
            window(west, o, 3);

        auto east = group("Drive-thru elevation", brickwork, side(1, x, y) * at(0, 0, floorZ));
        std::vector<Hole> d{{-.62f * y, -.62f * y + 1.6f, sill, 2.2f},
                            {.2f * y - 1.05f, .2f * y + 1.05f, sill, 2.4f}};
        elevation(east, seed.child("east"), 2 * y, h, d, .1f, .1f);
        for (auto &o : d)
            service(east, o);

        auto rear = group("Kitchen elevation", brickwork, side(2, x, y) * at(0, 0, floorZ));
        Hole back1{-.3f * x - .6f, -.3f * x + .6f, 0, 2.25f};
        elevation(rear, seed.child("rear"), 2 * x, h, {back1}, 0, 0);
        kitchen(rear, back1);
        for (int i = 0; i < 4; i++) {
            auto w = group("Parapet", trim, side(i, x, y) * at(0, 0, floorZ));
            float run = 2 * (i % 2 ? y : x);
            coping(w.offset(0, .02f, h), run + .05f, .28f, black);
            wall(w.as(cover).local(at(0, -.25f, deckZ - floorZ) * Mat4::rotation_z(kPi)), run - .5f,
                 top - deckZ, .05f, ply, {}, -.2f);
        }
        // Dining room at the front, kitchen partition behind it.
        auto room = group("Dining room", rooms, at(-.02f * x, y - .5f, floorZ));
        fitout(room, seed.child("dining"), 2 * x - .7f, 7.8f, 3.1f, false, 2);
        room.box({.38f * x, -4.35f, 1.55f}, {1.2f * x, .12f, 3.1f}, plaster, 0, -.3f);
        room.box({-.22f * x, -6.1f, 1.55f}, {.12f, 3.4f, 3.1f}, plaster, 0, -.3f);
        for (int i = 0; i < 12; i++) {
            // The last tables fill the leg of the room beside the kitchen.
            float u = i < 9 ? (i - 4) * 1.6f : -.72f * x,
                  v = i < 9 ? -1.05f - 1.5f * (i % 2) : -3.9f - 1.4f * (i - 9);
            room.box({u, v, .74f}, {.95f, .7f, .04f}, cedar, .012f);
            room.rod({u, v, 0}, {u, v, .72f}, .035f, black);
            room.box({u, v, .02f}, {.45f, .45f, .025f}, black, .006f);
            for (float s : {-1.f, 1.f}) {
                room.box({u + s * .68f, v, .45f}, {.4f, .42f, .05f}, brand, .015f);
                room.box({u + s * .87f, v, .72f}, {.045f, .42f, .5f}, brand, .015f);
                room.box({u + s * .68f, v, .22f}, {.05f, .3f, .42f}, black);
            }
            room.rod({u, v, 1.95f}, {u, v, 3.1f}, .006f, black, 6);
            room.rod({u, v, 1.8f}, {u, v, 1.98f}, .17f, brand, 20, .05f);
        }
        room.box({.2f * x, -3.55f, .55f}, {.9f * x, .6f, 1.1f}, cedar, .01f);
        for (int i = 0; i < 4; i++)
            room.as(signs).box({.2f * x + (i - 1.5f) * 1.2f, -4.05f, 2.35f}, {1.12f, .05f, .62f}, menu, .006f,
                               .25f * (i % 2));
    }

    // Projecting pass-through with a sliding sash, stainless shelf and awning.
    void service(Frame f, const Hole &o) {
        float u = (o.x0 + o.x1) / 2, w = o.x1 - o.x0, h = o.z1 - o.z0;
        auto b = f.as(metal).offset(u, .3f, o.z0);
        b.box({0, -.2f, -.06f}, {w + .1f, .44f, .1f}, black, .01f);
        b.box({0, -.2f, h + .05f}, {w + .1f, .44f, .12f}, black, .01f);
        for (float s : {-1.f, 1.f}) {
            b.box({s * w / 2, 0, h / 2}, {.07f, .07f, h}, black, .005f);
            b.as(glazing).local(at(s * w / 2, -.2f, 0) * Mat4::rotation_z(kHalfPi)).pane(.36f, h, glass);
        }
        b.box({0, 0, h / 2}, {.05f, .06f, h}, black, .005f);
        b.as(glazing).offset(-w / 4, .01f, 0).pane(w / 2 - .06f, h, glass);
        b.as(glazing).offset(w / 4 - .24f, -.045f, 0).pane(w / 2 - .06f, h, glass);
        b.box({0, .16f, -.02f}, {w * .7f, .34f, .028f}, satin, .006f);
        b.box({0, .06f, -.12f}, {.05f, .16f, .14f}, satin, .006f);
        auto in = f.as(rooms).offset(u, -.1f, 0);
        in.box({0, -1.5f, 1.4f}, {w + 1.2f, .06f, 2.8f}, plaster, 0, -.4f);
        in.box({0, -.8f, .02f}, {w + 1.2f, 1.5f, .03f}, tile);
        in.box({0, -.8f, 2.85f}, {w + 1.2f, 1.5f, .05f}, plaster);
        for (float s : {-1.f, 1.f})
            in.box({s * (w / 2 + .6f), -.8f, 1.4f}, {.06f, 1.5f, 2.8f}, plaster, 0, -.5f);
        in.box({.2f, -.75f, 1.02f}, {.42f, .36f, .3f}, black, .02f);
        in.box({-.3f, -1.2f, .95f}, {w, .5f, .06f}, satin, .006f);
        auto a = f.as(shade).offset(u, 0, 0);
        float z = o.z1 + .75f, slope = std::atan2(.55f, 1.25f);
        auto s = a.offset(0, .02f, z).local(Mat4::rotation_x(-slope));
        s.box({0, .69f, 0}, {w + .8f, 1.38f, .025f}, brand, .004f);
        for (int i = 0; i <= 8; i++)
            s.box({(i / 8.f - .5f) * (w + .78f), .69f, .03f}, {.022f, 1.38f, .045f}, brand, .004f);
        a.box({0, 1.29f, z - .62f}, {w + .82f, .025f, .16f}, brand, .004f);
        for (float k : {-1.f, 1.f})
            a.rod({k * (w / 2 + .3f), .02f, z - .5f}, {k * (w / 2 + .3f), 1.25f, z - .55f}, .018f, black);
    }
    void kitchen(Frame rear, const Hole &o) {
        float u = (o.x0 + o.x1) / 2, w = o.x1 - o.x0;
        auto f = rear.as(entry).offset(u, -.08f, 0);
        f.box({0, 0, 1.1f}, {w - .06f, .05f, 2.2f}, grey, .004f, -.3f);
        f.box({0, .03f, .3f}, {w - .16f, .006f, .5f}, satin, .002f);
        f.rod({.45f, .02f, 1.02f}, {.45f, .09f, 1.02f}, .026f, satin);
        f.rod({.32f, .09f, 1.02f}, {.46f, .09f, 1.02f}, .012f, satin, 8);
        f.rod({0, .02f, 1.6f}, {0, .035f, 1.6f}, .03f, satin);
        f.box({0, -.15f, 1.1f}, {w, .1f, 2.2f}, rubber);
        auto e = rear.as(kit);
        e.box({u + 2.2f, .12f, 1.5f}, {.7f, .22f, 1.1f}, grey, .015f);
        e.box({u + 3.1f, .1f, 1.35f}, {.45f, .18f, .7f}, grey, .015f);
        for (float k : {2.05f, 2.35f, 3.1f})
            e.rod({u + k, .08f, 0}, {u + k, .08f, 1.f}, .028f, zinc, 10);
        e.rod({u + 2.2f, .08f, 2.f}, {u + 2.2f, .08f, top - .2f}, .035f, zinc, 10);
        auto g = e.offset(u - 1.7f, .25f, 0);
        g.rod({0, 0, -.1f}, {0, 0, .5f}, .024f, yellow, 10);
        g.box({.16f, 0, .75f}, {.32f, .2f, .4f}, grey, .06f);
        g.rod({.32f, 0, .5f}, {.32f, 0, 1.15f}, .024f, yellow, 10);
        g.rod({.32f, 0, 1.15f}, {.32f, -.22f, 1.15f}, .024f, yellow, 10);
        // Grease bin and stacked milk crates by the back door.
        e.box({u - 3.3f, .5f, .55f}, {1.1f, .75f, 1.f}, grey, .05f, -.7f);
        e.box({u - 3.3f, .5f, 1.08f}, {1.14f, .8f, .07f}, black, .02f);
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("crate", i));
            float turn = r.range(-.1f, .1f), tint = r.range(-.3f, .3f);
            e.local(at(u + 4.2f + .36f * (i % 2), .3f, .15f + .29f * (i / 2)) * Mat4::rotation_z(turn))
                .box({}, {.33f, .33f, .28f}, i % 3 ? brand : grey, .015f, tint);
        }
        for (float s : {-1.f, 1.f}) {
            auto a = rear.as(drains).offset(s * (x - .6f), 0, 0);
            float h = deckZ - floorZ;
            a.box({0, .12f, h - .08f}, {.34f, .22f, .28f}, black, .012f);
            a.box({0, .09f, h / 2}, {.11f, .1f, h - .36f}, black, .008f);
        }
    }

    void roofscape() {
        auto a = group("Roof field", cover, at(0, 0, deckZ));
        roofField(a, 2 * x - .5f, 2 * y - .5f, 1.98f, ply, 42000);
        auto k = group("Penetrations", plant, at(0, 0, deckZ));
        size_t unit = packagedUnit(plant, grey, 2.4f, 1.4f, 1.02f, 2);
        place(unit, at(.36f * x, .24f * y, deckZ));
        place(unit, at(-.05f * x, .28f * y, deckZ) * Mat4::rotation_z(kPi) * Mat4::scale(.92f));
        // Two hood exhausts and the tempered make-up air unit that replaces their flow.
        for (int i = 0; i < 2; i++) {
            float u = (.12f + .24f * i) * x, v = -.55f * y;
            exhaustFan(k.offset(u, v, 0), i ? 1.25f : 1.4f);
            k.box({u + .85f, v, .3f}, {.22f, .5f, .2f}, satin, .01f);
            for (int j = 0; j < 260; j++) {
                Rng r(seed.child("grease", i).child(j));
                float q = std::abs(r.normal(0, .5f)) + .45f, t = r.range(0, kTwoPi),
                      s = r.range(.015f, .085f) * (.4f + wear);
                float lift = r.range(.0025f, .0035f);
                k.as(cover)
                    .local(at(u + q * std::cos(t), v + q * std::sin(t) * .8f - .2f * q, .006f) *
                           Mat4::rotation_z(t))
                    .rod({0, 0, 0}, {0, 0, lift}, s, grease, 9);
            }
        }
        auto m = k.offset(-.3f * x, -.5f * y, 0);
        m.box({0, 0, .2f}, {2.3f, .95f, .4f}, zinc, .01f);
        m.box({0, 0, .75f}, {2.4f, 1.f, .75f}, grey, .015f);
        for (int i = 0; i < 9; i++)
            m.local(at(-1.21f, 0, .47f + .068f * i) * Mat4::rotation_y(.6f))
                .box({}, {.09f, .86f, .012f}, grey, .002f);
        for (float u : {-.4f, .4f})
            m.box({u, .505f, .75f}, {.02f, .012f, .68f}, bronze);
        m.box({0, 0, 1.14f}, {2.46f, 1.06f, .04f}, grey, .01f);
        // Walk-in cooler condensers on treated sleepers.
        for (int i = 0; i < 2; i++) {
            auto c = k.offset(-.72f * x, (-.62f + .42f * i) * y, 0);
            for (float s : {-.3f, .3f})
                c.box({s, 0, .06f}, {.1f, .9f, .12f}, mat_id(B::WeatheredTimber), .01f);
            c.box({0, 0, .48f}, {.85f, .8f, .7f}, grey, .02f);
            for (int j = 0; j < 14; j++)
                for (float s : {-1.f, 1.f})
                    c.box({0, s * .402f, .2f + .042f * j}, {.76f, .012f, .012f}, black);
            c.rod({0, 0, .83f}, {0, 0, .845f}, .31f, dark, 32);
            for (int j = 1; j < 5; j++)
                c.ring(.85f, .075f * j, .008f, .008f, black, 28);
            for (int j = 0; j < 4; j++)
                c.local(Mat4::rotation_z(j * kPi / 4))
                    .rod({-.31f, 0, .854f}, {.31f, 0, .854f}, .005f, black, 6);
        }
        pipeRun(k, {-.86f * x, -.12f * y, .15f}, {.72f * x, -.12f * y, .15f}, .024f, yellow);
        for (float u : {.1f, .62f, -.5f}) {
            float px = u * x;
            plumbingVent(k.offset(px, -.82f * y, 0), .045f, .4f);
        }
        for (int i = 0; i < 9; i++) {
            Rng r(seed.child("pad", i));
            float turn = r.range(-.02f, .02f), tint = r.range(-.6f, .2f);
            k.as(cover)
                .local(at(-.62f * x + .95f * i, .0f * y, .012f) * Mat4::rotation_z(turn))
                .box({}, {.9f, .7f, .022f}, grey, .006f, tint);
        }
        auto h = k.offset(.8f * x, -.62f * y, 0);
        h.box({0, 0, .2f}, {.95f, .85f, .4f}, zinc, .012f);
        h.box({0, 0, .43f}, {1.05f, .95f, .08f}, grey, .015f);
    }

    void ground() {
        size_t stones = gravel(walk), bush = shrubs(planting), grass = tufts(planting);
        size_t post = bollard(posts, yellow, .08f, 1.05f);
        float front = 3.4f, x1 = x + .75f, x2 = x1 + laneW, y1 = -y - island, y2 = y1 - laneW;
        auto grime = [&](Vec3 p) { return .4f * smoothstep(.1f, .5f, fbm(phase + p * 2, 3)) + .08f; };
        float west = -x - 1.7f;
        slabs(group("Front walk", walk, at((west + x1 - .16f) / 2, y + front / 2, floorZ)), x1 - .16f - west,
              front, 12, 2, broom, .2f, grime);
        slabs(group("Side walk", walk, at(-x - .85f, 0, floorZ)), 1.7f, 2 * y, 1, 6, broom, .2f, grime);
        slabs(group("Window strip", walk, at(x + .295f, 0, floorZ)), .59f, 2 * y, 1, 7, kerb, .2f, grime);
        slabs(group("Service walk", walk, at((west + x1) / 2 - .08f, y1 / 2 - y / 2 + .08f, floorZ)),
              x1 - west - .16f, island - .16f, 12, 1, broom, .2f, grime);
        auto c = group("Curbs", walk, at(0, 0, .01f));
        float y0 = y + front;
        curb(c.local(at(x1 - .08f, (y0 + y1) / 2, 0) * Mat4::rotation_z(kHalfPi)), y0 - y1, kerb);
        curb(c.offset((west + x1) / 2, y1 + .08f, 0), x1 - west, kerb);
        curb(c.offset((west + x1) / 2, y0 + .08f, 0), x1 - west, kerb);
        curb(c.local(at(x2 + .08f, (y0 + y2) / 2, 0) * Mat4::rotation_z(kHalfPi)), y0 - y2 + .3f, kerb);
        curb(c.offset((west + x2) / 2, y2 - .08f, 0), x2 - west, kerb);
        // One lane wraps the kitchen side and passes both service windows.
        auto track = [&](Vec3 p, float across, float stop) {
            float wheel = std::exp(-14 * std::pow(std::abs(across) - .78f, 2.f));
            float drip = std::exp(-7 * across * across) * (.45f + stop);
            return .3f * wheel + drip * smoothstep(-.2f, .35f, fbm(phase + p * 2.4f, 3));
        };
        auto a = group("Drive-thru lane", lane, at((x1 + x2) / 2, (y0 + y2) / 2, .02f));
        pave(a, laneW, y0 - y2, mat_id(B::AsphaltWeathered), 7, [&](Vec3 p) {
            return track(p, p.x, .9f * std::exp(-.2f * std::pow(p.y + (y0 + y2) / 2 + .1f * y, 2.f)));
        });
        auto b = group("Order lane", lane, at((west + x1) / 2, (y1 + y2) / 2, .021f));
        pave(b, x1 - west, laneW, mat_id(B::AsphaltWeathered), 7,
             [&](Vec3 p) { return track(p, p.y, .7f * std::exp(-.2f * p.x * p.x)); });
        auto m = group("Lane markings", lane, at(0, 0, .023f));
        float cy = (y1 + y2) / 2, cx = (x1 + x2) / 2;
        arrow(m.local(at(-.9f * x, cy, 0) * Mat4::rotation_z(-kHalfPi)), traffic);
        arrow(m.local(at(.85f * x, cy, 0) * Mat4::rotation_z(-kHalfPi)), traffic);
        arrow(m.offset(cx, .35f * y, 0), traffic);
        arrow(m.offset(cx, y + 1.6f, 0), traffic);
        Mat4 flat = Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(kPi);
        letters(m.local(at(.12f * x, cy - .35f, 0) * flat), "DRIVE THRU", .75f, .003f, traffic, traffic);
        stripe(m, {x1 + .12f, y0 - .1f}, {x2 - .12f, y0 - .1f}, .3f, traffic);
        stripe(m, {x1 + .1f, y1 - .1f}, {x1 + .1f, y0 - .4f}, .1f, yellow);
        orderPoint(group("Order point", signs, at(.05f * x, y1 + .55f, floorZ) * Mat4::rotation_z(kPi)));
        auto g = group("Clearance bar", posts, at(-.82f * x, y1 + .4f, floorZ));
        g.box({0, 0, .02f}, {.42f, .42f, .08f}, kerb, .01f);
        g.rod({0, 0, 0}, {0, 0, 3.1f}, .065f, black, 20);
        g.rod({0, 0, 3.02f}, {0, -laneW - .1f, 3.02f}, .045f, black);
        for (float v : {-.8f, -3.f})
            g.rod({0, v, 3.f}, {0, v, 2.82f}, .006f, zinc, 6);
        float swing = .05f + .5f * env.wind_damage;
        auto bar = g.local(at(0, -1.9f, 2.82f) * Mat4::rotation_y(swing) * Mat4::rotation_z(kHalfPi));
        bar.box({0, 0, -.1f}, {2.7f, .07f, .2f}, yellow, .02f);
        for (int i = 0; i < 8; i++)
            bar.local(at((i - 3.5f) * .34f, 0, -.1f) * Mat4::rotation_y(.5f))
                .box({}, {.1f, .074f, .19f}, black);
        g.local(at(.0f, 0, 2.2f) * Mat4::rotation_z(kHalfPi))
            .box({0, .08f, 0}, {.62f, .02f, .5f}, white, .008f);
        letters(g.as(signs).local(at(-.092f, 0, 2.1f) * Mat4::rotation_z(kHalfPi)), "9 FT", .22f, .003f,
                black, black);
        for (float v : {-.62f * y - .5f, -.2f * y - 1.6f, -.2f * y + 1.6f})
            place(post, at(x1 - .3f, -v - 2.f * .2f * y, floorZ));
        // Patio sets on the front walk.
        auto t = group("Patio sets", furniture, at(0, y + 1.75f, floorZ));
        for (int i = 0; i < 3; i++) {
            Rng r(seed.child("patio", i));
            float u = .84f * x - 2.35f * i, dv = r.range(-.12f, .12f), turn = r.range(-.3f, .3f),
                  tint = r.range(-.15f, .15f);
            auto s = t.offset(u, dv, 0).local(Mat4::rotation_z(turn));
            s.rod({0, 0, .7f}, {0, 0, .735f}, .5f, black, 32);
            s.rod({0, 0, 0}, {0, 0, .04f}, .3f, black, 28);
            s.rod({0, 0, 0}, {0, 0, 2.5f}, .022f, satin);
            for (int j = 0; j < 4; j++) {
                auto q = s.local(Mat4::rotation_z(j * kHalfPi + .6f));
                q.box({0, .82f, .45f}, {.42f, .42f, .03f}, bronze, .012f);
                q.box({0, 1.02f, .75f}, {.42f, .03f, .34f}, bronze, .012f);
                for (float e : {-.18f, .18f})
                    for (float g0 : {.64f, 1.f})
                        q.rod({e, g0, 0}, {e, g0, g0 > .9f ? .9f : .45f}, .011f, bronze, 8);
            }
            bool shut = env.season < .12f || env.wind_damage > .5f;
            float reach = shut ? .16f : 1.35f, drop = shut ? 1.3f : .48f;
            // Eight canvas gores sag between the ribs.
            s.add(grid(64, 8, green, furniture,
                       [&](float a0, float v, SurfaceAttrs &w) {
                           float phi = kTwoPi * a0, gore = std::abs(std::sin(4 * phi));
                           float q = reach * (.03f + .97f * v) * (1 - .06f * gore * v);
                           w.color_jitter = tint + .15f * gore;
                           return Vec3{q * std::cos(phi), q * std::sin(phi),
                                       2.5f - drop * v - .05f * gore * v};
                       }),
                  0);
            s.m.double_sided = true;
            s.rod({0, 0, 2.49f}, {0, 0, 2.58f}, .03f, satin, 12);
        }
        auto bin = t.offset(-.02f * x - 1.f, -1.1f, 0);
        bin.box({0, 0, .6f}, {.5f, .5f, 1.2f}, cedar, .02f);
        bin.box({0, 0, 1.22f}, {.56f, .56f, .06f}, black, .012f);
        bin.box({0, .252f, .98f}, {.32f, .01f, .17f}, dark);

        // Outer verge planting plus gravel along every free edge.
        auto edge = [&](int i, Mat4 xf, float run, float reach) {
            Frame v{c.m, planting, xf};
            verge(stones, seed.child("verge", i), v, run, .7f, int(run * 45), .04f);
            scatter(grass, seed.child("weeds", i), v, run, reach, int(run * 8), .5f, 1.4f);
        };
        edge(0, at(x2 + .18f, (y0 + y2) / 2, 0) * Mat4::rotation_z(-kHalfPi), y0 - y2, 1);
        edge(1, at((west + x2) / 2, y2 - .18f, 0) * Mat4::rotation_z(kPi), x2 - west, 1);
        edge(2, at(west - .02f, (y0 + y1) / 2, 0) * Mat4::rotation_z(kHalfPi), y0 - y1, .8f);
        edge(3, at((west + x1) / 2, y0 + .18f, 0), x1 - west, .8f);
        for (int k = 0; k < 13; k++) {
            Rng r(seed.child("hedge", k));
            float v = lerpf(y2 + 1, y0 - 2.5f, k / 12.f), yaw = r.range(0, kTwoPi), s = r.range(.9f, 1.3f);
            place(bush + k % 4, at(x2 + .72f, v, 0) * Mat4::rotation_z(yaw) *
                                    Mat4::scale(s * (1 - .7f * env.burn_severity)));
        }
        for (int k = 0; k < 12; k++) {
            Rng r(seed.child("bed", k));
            float v = lerpf(-y + .7f, y - .7f, k / 11.f), yaw = r.range(0, kTwoPi), s = r.range(.8f, 1.1f);
            place(bush + k % 4, at(west - .6f, v, 0) * Mat4::rotation_z(yaw) *
                                    Mat4::scale(s * (1 - .7f * env.burn_severity)));
        }
    }
    void orderPoint(Frame f) {
        // Three-panel menu board with speaker post, facing the lane.
        f.as(walk).box({0, 0, .03f}, {3.9f, .8f, .12f}, kerb, .015f);
        for (float s : {-1.25f, 1.25f})
            f.box({s, 0, 1.f}, {.14f, .14f, 2.f}, black, .01f);
        for (int i = -1; i <= 1; i++) {
            auto p = f.local(at(i * 1.18f, i ? .1f : 0, 1.72f) * Mat4::rotation_z(i * .16f));
            p.box({0, 0, 0}, {1.16f, .2f, 1.4f}, black, .02f);
            p.box({0, .103f, .02f}, {1.04f, .01f, 1.24f}, menu, .003f);
            p.box({0, .109f, .54f}, {1.f, .006f, .15f}, brand, .002f);
            for (int j = 0; j < 8; j++) {
                Rng r(seed.child("menu", i + 1).child(j));
                float z = .36f - .118f * j, len = r.range(.3f, .46f), tint = r.range(-.2f, .2f);
                p.box({.47f - len / 2, .109f, z}, {len, .006f, .026f}, black);
                p.box({-.39f, .109f, z}, {.11f, .006f, .026f}, black);
                if (j % 3 == 1)
                    p.box({-.12f, .109f, z}, {.24f, .006f, .2f}, j % 2 ? brand : cedar, .002f, tint);
            }
        }
        f.box({0, .1f, 2.5f}, {3.7f, .62f, .07f}, black, .012f);
        auto s = f.offset(-2.7f, .1f, 0);
        s.box({0, 0, .7f}, {.36f, .24f, 1.4f}, black, .02f);
        s.box({0, .123f, 1.12f}, {.28f, .01f, .26f}, screen, .003f);
        for (int i = 0; i < 6; i++)
            s.box({0, .123f, .72f + .035f * i}, {.2f, .008f, .012f}, satin);
    }

    void build() {
        shell();
        roofscape();
        ground();
        complete(x + 3.3f, y + 4.1f, {1.3f, -.6f}, 2.6f, 4. * x * y * 1250);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "drive_thru_restaurant";
    asset.category = "building.commercial";
    Restaurant{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "drive_thru_restaurant", "building.commercial",
    "Brick and metal quick-service restaurant with drive-thru lane, menu board and kitchen exhaust", generate)
