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

struct Corner : Kit {
    float x = .5f * size("length", 14, 10, 28), y = .5f * size("depth", 11, 8.5f, 22);
    static constexpr float floorZ = .15f, brick = .075f;
    // Storey heights are whole brick courses.
    float ground = 54 * brick, upper = 48 * brick, parapet = 14 * brick;
    float second = floorZ + ground, deckZ = second + upper, top = deckZ + parapet;
    float cut = 2.3f;

    PartId base = part("Stone foundation", "building.foundation");
    PartId walls = part("Face brick", "building.wall");
    PartId party = part("Common brick party wall", "building.wall");
    PartId trim = part("Stone sills and lintels", "building.trim");
    PartId cornice = part("Corbels and pressed-metal cornice", "building.cornice");
    PartId iron = part("Cast-iron storefront", "building.window_frame");
    PartId sash = part("Double-hung sash", "building.window_frame");
    PartId glazing = part("Glazing", "building.glass");
    PartId entry = part("Doors and hardware", "building.door");
    PartId rooms = part("Shop and apartments", "building.interior");
    PartId shade = part("Canvas awnings", "building.awning");
    PartId signs = part("Painted signs", "building.sign");
    PartId cover = part("Tar and gravel roof", "building.roof");
    PartId lights = part("Skylights", "building.skylight");
    PartId stack = part("Chimneys", "building.chimney");
    PartId plant = part("Rooftop services", "building.hvac");
    PartId drains = part("Downspouts", "building.drainage");
    PartId escape = part("Fire escape", "building.stairs");
    PartId walk = part("Sidewalk and curb", "ground.sidewalk");
    PartId street = part("Street edge", "ground.asphalt");
    PartId furniture = part("Street furniture", "infrastructure.furniture");
    PartId planting = part("Rear yard growth", "vegetation.shrub");

    MaterialId clay = finish(mat_id(B::WeatheredRedBrick), "pressed_red_brick", {.2, .068, .042}, .24f, .8f);
    MaterialId common = finish(mat_id(B::WeatheredRedBrick), "common_brick", {.215, .098, .062}, .26f, .85f);
    MaterialId bed = finish(mat_id(B::LimeMortar), "lime_joint", {.27, .225, .175}, .31f, .9f);
    MaterialId stone = mineral("limestone_trim", {.41, .355, .27}, .46f, D::LimeMortar, .14f, 40);
    MaterialId rubble = mineral("rubble_footing", {.19, .17, .145}, .24f, D::StoneVeneer, .3f, 1);
    Vec3 coat{params.get_float("trim_r", .018f), params.get_float("trim_g", .062f),
              params.get_float("trim_b", .046f)};
    MaterialId green = enamel("storefront_green", coat, .14f, .4f);
    MaterialId cream = enamel("sash_cream", {.52, .47, .36}, .6f, .45f);
    MaterialId gold = enamel("gilt_lettering", {.45, .26, .06}, .55f, .3f);
    MaterialId black = enamel("ironwork_black", {.022, .022, .022}, .04f, .5f);
    MaterialId canvas = mineral("awning_canvas", {.23, .045, .035}, .36f, D::LimeMortar, .04f, 90, .85f);
    MaterialId stripeCanvas = mineral("awning_stripe", {.52, .47, .37}, .6f, D::LimeMortar, .04f, 90, .85f);
    MaterialId grey = enamel("equipment_grey", {.42, .42, .39}, .46f);
    MaterialId tileCap = finish(mat_id(B::WeatheredRedBrick), "clay_coping", {.17, .085, .058}, .22f, .55f);
    MaterialId tar = mineral("flood_coat", {.036, .034, .032}, .045f, D::AsphaltPaving, .2f, 24, .8f);
    MaterialId ballast = mat_id(B::GravelRoad);
    MaterialId blind = mineral("roller_blind", {.42, .37, .27}, .5f, D::LimeMortar, .02f, 60);
    Unit face = masonry("Pressed face brick", clay, bed, walls, {.2f, .098f, .065f}, .001f, .8f);
    Unit rough = masonry("Common brick", common, bed, party, {.2f, .098f, .065f}, .002f, 1.05f);

    void window(Frame f, Seed key, float w, float h, bool dressed) {
        // Sash hang behind a one-brick reveal, upper light forward of the lower.
        Rng r(key);
        float raised = r.chance(.25f) ? r.range(.1f, .45f) : 0, drawn = r.range(.12f, .75f);
        bool lit = r.chance(.8f);
        auto a = f.as(trim);
        if (dressed) {
            a.box({0, -.01f, -.075f}, {w + .3f, .3f, .15f}, stone, .012f);
            a.box({0, .0f, h + .15f}, {w + .42f, .26f, .3f}, stone, .012f);
            a.box({0, .035f, h + .28f}, {w + .5f, .26f, .05f}, stone, .012f);
            a.box({0, .03f, h + .15f}, {.2f, .26f, .36f}, stone, .02f);
        } else
            a.box({0, .01f, -.04f}, {w + .1f, .24f, .075f}, stone, .01f);
        auto s = f.as(sash).offset(0, -.13f, 0);
        for (float k : {-1.f, 1.f}) {
            s.box({k * (w / 2 - .035f), 0, h / 2}, {.07f, .17f, h}, cream, .005f);
            f.box({k * (w / 2 + .01f), -.17f, h / 2}, {.02f, .14f, h}, bed);
        }
        s.box({0, 0, h - .035f}, {w, .17f, .07f}, cream, .005f);
        s.local(at(0, .03f, .03f) * Mat4::rotation_x(-.12f)).box({}, {w, .2f, .05f}, cream, .006f);
        float sw = w - .14f, half = h / 2 - .02f;
        for (int i = 0; i < 2; i++) {
            auto p = s.offset(0, i ? .025f : -.02f, i ? half + .01f : .055f + raised);
            for (float k : {-1.f, 1.f})
                p.box({k * (sw / 2 - .024f), 0, half / 2}, {.048f, .036f, half}, cream, .004f);
            p.box({0, 0, .03f}, {sw, .036f, i ? .045f : .075f}, cream, .004f);
            p.box({0, 0, half - .022f}, {sw, .036f, .045f}, cream, .004f);
            p.box({0, .004f, half / 2}, {.022f, .03f, half}, cream, .003f);
            float lean = r.range(-.005f, .005f);
            p.as(glazing)
                .offset(0, .002f, .03f)
                .local(Mat4::rotation_x(lean))
                .pane(sw - .08f, half - .05f, glass);
        }
        auto in = f.as(rooms);
        float depth = 1.6f;
        in.box({0, -depth, h / 2}, {w + 1.6f, .05f, h + .6f}, plaster, 0, -.6f);
        for (float k : {-1.f, 1.f})
            in.box({k * (w / 2 + .8f), -depth / 2 - .15f, h / 2}, {.05f, depth - .3f, h + .6f}, plaster, 0,
                   -.6f);
        in.box({0, -depth / 2 - .15f, h + .32f}, {w + 1.6f, depth - .3f, .05f}, plaster, 0, -.3f);
        in.box({0, -depth / 2 - .15f, -.3f}, {w + 1.6f, depth - .3f, .05f}, mat_id(B::WeatheredTimber));
        if (lit)
            in.box({0, -.25f, h - drawn * h / 2}, {sw, .008f, drawn * h}, blind, 0, r.range(-.4f, .3f));
        else
            for (float k : {-1.f, 1.f})
                in.add(grid(18, 1, blind, rooms, [&](float u, float v, SurfaceAttrs &) {
                    return Vec3{k * (w / 2 - .34f * u), -.27f + .025f * std::sin(u * 26), h * (1 - v)};
                }));
    }

    // Panelled bulkhead, plate glass and prism transom between cast pilasters.
    void bayFront(Frame f, Seed key, float w, float head) {
        float bulk = .62f, transom = head - .72f;
        auto a = f.as(iron).offset(0, -.16f, 0);
        a.box({0, 0, bulk / 2}, {w, .12f, bulk}, green, .006f);
        int panels = std::max(2, int(std::round(w / .8f)));
        for (int i = 0; i < panels; i++) {
            float u = ((i + .5f) / panels - .5f) * w, pw = w / panels - .12f;
            for (float k : {-1.f, 1.f}) {
                a.box({u + k * pw / 2, .068f, bulk / 2 + .02f}, {.03f, .025f, bulk - .2f}, green, .008f);
                a.box({u, .068f, bulk / 2 + .02f + k * (bulk / 2 - .1f)}, {pw + .03f, .025f, .03f}, green,
                      .008f);
            }
        }
        a.box({0, .03f, .05f}, {w, .14f, .1f}, stone, .01f);
        a.local(at(0, .05f, bulk + .02f) * Mat4::rotation_x(-.1f)).box({}, {w, .24f, .05f}, green, .008f);
        a.box({0, 0, transom}, {w, .13f, .09f}, green, .01f);
        a.box({0, 0, head - .03f}, {w, .13f, .07f}, green, .008f);
        int lites = std::max(1, int(std::round(w / 1.75f)));
        for (int i = 0; i <= lites; i++)
            a.box({(float(i) / lites - .5f) * w, 0, (bulk + head) / 2},
                  {i % lites ? .045f : .08f, .1f, head - bulk}, green, .008f);
        for (int i = 0; i < lites; i++)
            a.as(glazing)
                .offset(((i + .5f) / lites - .5f) * w, .01f, bulk + .03f)
                .pane(w / lites - .05f, transom - bulk - .06f, glass);
        // Four-inch prism tiles set in zinc cames.
        a.as(glazing).offset(0, .005f, transom + .04f).pane(w - .05f, head - transom - .1f, glass);
        for (int i = 1; i < int(w / .15f); i++)
            a.box({i * .15f - w / 2, .008f, (transom + head) / 2}, {.008f, .014f, head - transom - .12f},
                  zinc);
        for (float z = transom + .17f; z < head - .1f; z += .15f)
            a.box({0, .008f, z}, {w - .08f, .014f, .008f}, zinc);
        // Window display on a raised platform.
        auto d = f.as(rooms);
        d.box({0, -.62f, bulk / 2}, {w, .75f, bulk}, mat_id(B::WeatheredTimber), .004f);
        for (int i = 0; i < int(w / .45f); i++) {
            Rng r(key.child(i));
            float u = r.range(-.46f, .46f) * w, v = r.range(-.85f, -.4f), s = r.range(.12f, .3f),
                  z = r.range(.14f, .6f);
            float turn = r.range(-.5f, .5f), tint = r.range(-.4f, .3f);
            int hue = r.range_int(0, 5);
            d.local(at(u, v, bulk + z / 2) * Mat4::rotation_z(turn))
                .box({}, {s, s, z}, goods[hue], .01f, tint);
        }
    }
    void pilaster(Frame f, float head) {
        auto a = f.as(iron);
        a.box({0, -.06f, head / 2}, {.3f, .26f, head}, green, .008f);
        a.box({0, .0f, .24f}, {.38f, .3f, .48f}, green, .015f);
        a.box({0, .02f, .5f}, {.35f, .28f, .05f}, green, .012f);
        for (int i = -2; i <= 2; i++)
            a.rod({i * .048f, .07f, .62f}, {i * .048f, .07f, head - .45f}, .016f, green, 10);
        for (int i = 0; i < 3; i++)
            a.box({0, .02f + .02f * i, head - .3f + .1f * i}, {.34f + .04f * i, .28f + .03f * i, .07f}, green,
                  .012f);
        a.rod({0, .08f, head - .4f}, {0, .1f, head - .4f}, .05f, gold, 16);
    }
    void storeCornice(Frame f, float run, float corner) {
        // Riveted beam, painted sign frieze and a moulded storefront cornice.
        auto a = f.as(iron);
        a.box({0, -.08f, .1f}, {run, .3f, .2f}, green, .01f);
        for (float u = -run / 2 + .4f; u < run / 2 - .2f; u += 1.2f) {
            a.rod({u, .06f, .1f}, {u, .09f, .1f}, .07f, green, 20);
            a.rod({u, .08f, .1f}, {u, .105f, .1f}, .03f, gold, 12);
        }
        a.box({0, -.06f, .45f}, {run, .28f, .52f}, green, .006f, -.2f);
        for (float z : {.215f, .685f})
            a.box({0, .09f, z}, {run, .025f, .03f}, gold, .006f);
        const Vec3 steps[] = {{.12f, .06f, .74f}, {.2f, .07f, .8f}, {.32f, .05f, .86f}, {.36f, .03f, .9f}};
        for (Vec3 s : steps)
            a.box({corner * s.x / 2, s.x / 2 - .1f, s.z}, {run + s.x, s.x + .2f, s.y}, green, .012f);
        for (float u = -run / 2 + .2f; u < run / 2; u += .22f)
            a.box({u, .13f, .74f}, {.09f, .1f, .075f}, green, .01f);
    }
    // Brick corbels carry a bracketed sheet-metal cornice.
    void crown(Frame f, Seed key, float run, float corner) {
        for (int i = 0; i < 3; i++)
            bond(f.offset(corner * .015f * (i + 1), .03f * (i + 1), -.45f + 2 * brick * i),
                 key.child("corbel", i), run + .03f * (i + 1), 2 * brick, face);
        int n = int(run / .4f);
        for (int i = 0; i < n; i++) {
            Rng r(key.child("dentil", i));
            for (int j = 0; j < 3; j++)
                lay(f.offset(0, .06f, 0), face, r, ((i + .5f) / n - .5f) * run, -.49f - j * brick, .19f,
                    brick - .01f);
        }
        auto a = f.as(cornice);
        const Vec3 steps[] = {
            {.16f, .08f, .04f}, {.22f, .3f, .22f}, {.48f, .06f, .4f}, {.56f, .08f, .47f}, {.62f, .04f, .53f}};
        for (Vec3 s : steps)
            a.box({corner * s.x / 2, s.x / 2 - .1f, s.z}, {run + s.x, s.x + .2f, s.y}, green, .014f);
        int m = int(run / .82f);
        for (int i = 0; i <= m; i++) {
            float u = (float(i) / m - .5f) * (run - .1f);
            a.box({u, .28f, .26f}, {.13f, .3f, .2f}, green, .02f);
            a.box({u, .24f, .13f}, {.11f, .16f, .14f}, green, .03f);
            a.rod({u, .43f, .26f}, {u, .442f, .26f}, .035f, gold, 12);
            if (i < m)
                a.box({u + .5f * run / m, .125f, .22f}, {run / m - .3f, .02f, .17f}, green, .008f, .3f);
        }
    }

    void awning(Frame f, float w) {
        constexpr float reach = 1.25f, drop = .95f;
        float gust = .06f + .3f * env.wind_damage;
        int stripes = std::max(4, int(std::round(w / .26f)));
        auto a = f.as(shade);
        for (int i = 0; i < stripes; i++) {
            float x1 = w / 2 - i * w / stripes, x0 = x1 - w / stripes;
            auto id = i % 2 ? stripeCanvas : canvas;
            a.add(grid(4, 10, id, shade, [&](float u, float v, SurfaceAttrs &t) {
                Vec3 q{lerpf(x1, x0, u), .06f + reach * v, 0};
                q.z = drop * (1 - v) -
                      .07f * std::sin(kPi * v) * (.6f + gust * gradient_noise(phase + q * 3.f));
                t.color_jitter = .5f * fbm(phase + q * 2.2f, 3);
                t.wear = .7f * wear * saturate(v + t.color_jitter - .3f);
                return q;
            }));
            a.add(grid(8, 3, id, shade, [&](float u, float v, SurfaceAttrs &) {
                float scallop = .13f + .07f * std::sin(kPi * u);
                float flap = gust * .25f * v * gradient_noise(phase + Vec3{2.f * lerpf(x1, x0, u), 0, 0});
                return Vec3{lerpf(x0, x1, u), .06f + reach + flap, -scallop * v};
            }));
        }
        a.m.double_sided = true;
        for (float s : {-1.f, 1.f}) {
            a.rod({s * w / 2, .06f, 0}, {s * w / 2, .06f + reach, 0}, .013f, black, 8);
            a.rod({s * w / 2, .06f, drop - .02f}, {s * w / 2, .06f + reach, 0}, .013f, black, 8);
        }
        a.rod({-w / 2, .06f + reach, 0}, {w / 2, .06f + reach, 0}, .015f, black, 8);
        a.rod({-w / 2, .06f, drop + .02f}, {w / 2, .06f, drop + .02f}, .04f, black, 12);
    }

    float headZ = 40 * brick;

    void streetFronts() {
        // The sales floor runs the full width behind the chamfer, with a shallow bay up to the glass.
        auto shop = group("Shop floor", rooms, at(0, y - cut, floorZ));
        fitout(shop, seed.child("shop"), 2 * x - .9f, y, headZ + .3f);
        for (float z : {.004f, headZ + .33f})
            shop.box({.5f * cut, .5f * cut - .3f, z}, {2 * x - cut - .8f, cut - .6f, .02f},
                     z > 1 ? plaster : tile);
        // Front elevation: storefront stops at the chamfered corner entry.
        auto f = group("Main Street elevation", walls, side(0, x, y) * at(0, 0, floorZ));
        float pier = 6 * .21f / 2;
        float s0 = -x + cut, s1 = x - pier;
        bond(f.offset(x - pier / 2, 0, 0), seed.child("pier"), pier, ground, face);
        bays(f, s0, s1, 3, 0);
        auto g = group("Side street elevation", walls, side(3, x, y) * at(0, 0, floorZ));
        float w1 = y - cut, w0 = w1 - 3.1f;
        bays(g, w0, w1, 1, 1);
        // Beyond the display window the side wall is plain brick with a stair door.
        std::vector<Hole> holes{{-y + 3.2f, -y + 4.4f, 0, 34 * brick},
                                {-y + .9f, -y + 1.9f, 14 * brick, 34 * brick}};
        float run = w0 + y - .1f, c = (w0 - y + .1f) / 2;
        for (auto &o : holes)
            o.x0 -= c, o.x1 -= c;
        bond(g.offset(c, 0, 0), seed.child("side", 0), run, ground, face, holes);
        for (auto &o : holes) {
            float u = c + (o.x0 + o.x1) / 2, w = o.x1 - o.x0, h = o.z1 - o.z0;
            if (o.z0 > .1f) {
                window(g.offset(u, 0, o.z0), seed.child("shopwindow"), w, h, true);
                continue;
            }
            stairDoor(g.offset(u, 0, 0), w, h);
        }
        // Second storey spans the full corner over the cast-iron column.
        const float sill = 9 * brick, head = 35 * brick;
        auto storey = [&](Frame e, int n, float half, int id) {
            std::vector<Hole> open;
            for (int i = 0; i < n; i++) {
                float u = ((i + .5f) / n - .5f) * (2 * half - .7f);
                open.push_back({u - .52f, u + .52f, sill, head});
            }
            bond(e, seed.child("storey", id), 2 * half - (id ? .2f : 0), upper + parapet, face, open);
            for (int i = 0; i < n; i++)
                window(e.offset(.5f * (open[i].x0 + open[i].x1), 0, sill), seed.child("window", id).child(i),
                       1.04f, head - sill, true);
            e.as(trim).box({0, .02f, 5 * brick}, {2 * half + .06f, .14f, .12f}, stone, .014f);
        };
        storey(f.offset(0, 0, ground), 4, x, 0);
        storey(g.offset(0, 0, ground), 3, y, 1);
        storeCornice(f.offset(0, .02f, headZ), 2 * x, -1);
        storeCornice(g.offset((w0 + y) / 2, .02f, headZ), y - w0, 1);
        for (auto e : {f, g}) {
            bool main = e.xf.m[0] > .5f;
            crown(e.offset(0, 0, ground + upper + 6 * brick), seed.child("crown", main), 2 * (main ? x : y),
                  main ? -1.f : 1.f);
        }
        letters(f.as(signs).offset(-.4f, .11f, headZ + .27f), params.get_string("store_name", "MERCANTILE"),
                .34f, .02f, gold, gold, .95f);
        letters(g.as(signs).offset((w0 + w1) / 2, .11f, headZ + .29f), "EST I905", .28f, .02f, gold, gold,
                .95f);
        entrance();
    }
    void bays(Frame f, float a, float b, int n, int id) {
        float w = (b - a) / n;
        for (int i = 0; i <= n; i++)
            pilaster(f.offset(clampf(a + i * w, a + .15f, b - .15f), 0, 0), headZ);
        for (int i = 0; i < n; i++) {
            bayFront(f.offset(a + (i + .5f) * w, 0, 0), seed.child("bay", id * 8 + i), w - .3f, headZ);
            if (n == 1 || i % 2 == 0) awning(f.offset(a + (i + .5f) * w, .06f, headZ - .82f), w - .35f);
        }
        float c = (a + b) / 2;
        f.as(walls).box({c, -.25f, headZ + (ground - headZ) / 2}, {b - a, .3f, ground - headZ}, bed);
    }
    void entrance() {
        // Diagonal doorway under the overhanging second floor.
        Vec3 a{-x + cut, y, 0}, b{-x, y - cut, 0}, mid = (a + b) / 2;
        float w = length(a - b) - .3f;
        auto d = group("Corner entrance", iron, at(mid.x, mid.y, floorZ) * Mat4::rotation_z(kPi / 4));
        storefront(d.offset(0, -.1f, 0), w, headZ, 4, 1, 2, green, glazing, entry, 2.35f);
        for (float s : {-1.f, 1.f})
            pilaster(d.offset(s * (w / 2 + .1f), -.05f, 0), headZ);
        auto s = group("Corner soffit", iron, at(-x, y, floorZ));
        // Pressed-tin ceiling closes the chamfer.
        for (float z : {headZ + .02f, ground - .02f}) {
            Mesh m;
            m.default_material = z < headZ + .1f ? cream : bed;
            m.default_part = iron;
            m.positions = {{-.02f, .02f, z}, {cut, .02f, z}, {-.02f, -cut, z}};
            m.indices = {0, 1, 2};
            m.double_sided = true;
            s.add(m);
        }
        for (int i = 1; i < 6; i++) {
            float t = i * cut / 6;
            s.box({t / 2, -(cut - t), headZ + .012f}, {t, .025f, .02f}, cream, .004f);
            s.box({cut - t, -t / 2, headZ + .012f}, {.025f, t, .02f}, cream, .004f);
        }
        auto c = s.offset(.24f, -.24f, 0);
        c.box({0, 0, .14f}, {.46f, .46f, .28f}, green, .02f);
        c.rod({0, 0, .28f}, {0, 0, .4f}, .2f, green, 28, .15f);
        c.rod({0, 0, .4f}, {0, 0, headZ - .4f}, .13f, green, 28, .115f);
        for (int i = 0; i < 14; i++) {
            float t = kTwoPi * i / 14;
            c.rod({.128f * std::cos(t), .128f * std::sin(t), .5f},
                  {.114f * std::cos(t), .114f * std::sin(t), headZ - .5f}, .013f, green, 6);
        }
        c.rod({0, 0, headZ - .42f}, {0, 0, headZ - .16f}, .13f, green, 28, .22f);
        c.box({0, 0, headZ - .08f}, {.48f, .48f, .16f}, green, .02f);
    }
    void stairDoor(Frame f, float w, float h) {
        auto a = f.as(entry);
        a.as(trim).box({0, .02f, h + .1f}, {w + .5f, .26f, .2f}, stone, .012f);
        a.as(trim).box({0, .08f, -.05f}, {w + .1f, .5f, .14f}, stone, .015f);
        for (float s : {-1.f, 1.f})
            a.box({s * (w / 2 - .05f), -.12f, h / 2}, {.1f, .2f, h}, green, .008f);
        a.box({0, -.12f, 2.1f}, {w, .16f, .08f}, green, .008f);
        a.box({0, -.12f, h - .04f}, {w, .16f, .08f}, green, .008f);
        a.as(glazing).offset(0, -.12f, 2.14f).pane(w - .2f, h - 2.22f, glass);
        auto d = a.offset(0, -.16f, .03f);
        float dw = w - .22f;
        d.box({0, -.02f, 1.02f}, {dw, .03f, 2.02f}, green, .004f, .2f);
        for (float s : {-1.f, 1.f})
            d.box({s * (dw / 2 - .06f), .005f, 1.02f}, {.12f, .04f, 2.02f}, green, .006f);
        for (float z : {.12f, .92f, 1.45f, 1.96f})
            d.box({0, .005f, z}, {dw, .04f, .13f}, green, .006f);
        d.rod({dw / 2 - .07f, .02f, 1.f}, {dw / 2 - .07f, .08f, 1.f}, .028f, gold, 16);
        d.box({0, .03f, 1.45f}, {.26f, .012f, .05f}, gold, .004f);
        a.box({0, -.4f, h / 2}, {w, .04f, h}, dark);
    }

    void rearWalls() {
        auto e = group("Party wall", party, side(1, x, y) * at(0, 0, floorZ));
        float h = ground + upper + parapet;
        size_t before[8];
        for (int i = 0; i < 8; i++)
            before[i] = asset.instances[rough.first + i].count();
        bond(e, seed.child("party"), 2 * y - .2f, h, rough);
        // Whitewashed sign field, weathered back to clay brick by brick.
        for (int i = 0; i < 8; i++) {
            auto &g = asset.instances[rough.first + i];
            for (size_t k = before[i]; k < g.count(); k++) {
                float u = g.transforms[k].m[7], v = g.transforms[k].m[11];
                float su = u, sv = v - (second + .55f);
                if (std::abs(su) > 3.9f || sv < 0 || sv > 2.6f) continue;
                float keep = saturate(.95f - .5f * wear + .8f * fbm(phase + Vec3{u, v, 0} * 1.7f, 3));
                Vec3 paint{1.5f, 2.8f, 3.8f};
                auto &st = g.states[k];
                st.tint_scale = lerp(st.tint_scale, paint, .8f * keep);
                st.nir_scale = lerpf(st.nir_scale, 1.7f, .8f * keep);
            }
        }
        auto faded = mineral("faded_sign_black", lerp({.045, .04, .042}, {.17, .1, .08}, wear), .16f,
                             D::LimeMortar, .1f, 40);
        letters(e.as(signs).offset(0, .003f, second - floorZ + 1.75f), "HARDWARE", .95f, .001f, faded, faded,
                .95f);
        letters(e.as(signs).offset(0, .003f, second - floorZ + .72f), "SEED FEED", .6f, .001f, faded, faded,
                .9f);
        auto f = group("Rear elevation", party, side(2, x, y) * at(0, 0, floorZ));
        std::vector<Hole> holes{{-.6f, .6f, 0, 30 * brick},
                                {2.9f, 3.9f, 12 * brick, 30 * brick},
                                {-4.2f, -3.2f, 14 * brick, 30 * brick}};
        for (float u : {-4.4f, -1.5f, 1.5f, 4.4f})
            holes.push_back({u - .5f, u + .5f, ground + 9 * brick, ground + 33 * brick});
        std::vector<Hole> arches = holes;
        for (auto &o : arches)
            o.z1 += 3 * brick;
        bond(f, seed.child("rear"), 2 * x, h, rough, arches);
        for (size_t i = 0; i < holes.size(); i++) {
            Hole o = holes[i];
            float u = (o.x0 + o.x1) / 2, w = o.x1 - o.x0;
            soldiers(f.offset(u, 0, o.z1), seed.child("arch", i), w, 3 * brick, rough);
            if (o.z0 < .1f) {
                auto d = f.as(entry).offset(u, -.12f, 0);
                d.box({0, 0, 1.12f}, {w - .1f, .05f, 2.24f}, green, .006f, .2f);
                d.box({0, .03f, .35f}, {w - .2f, .006f, .5f}, zinc, .003f);
                for (float s : {-1.f, 1.f})
                    d.box({s * (w / 2 - .03f), .02f, 1.12f}, {.06f, .16f, 2.24f}, green, .006f);
                d.rod({.4f, .02f, 1.f}, {.4f, .08f, 1.f}, .028f, gold, 14);
                f.as(base).box({0, .5f, -.07f}, {1.8f, 1.f, .16f}, stone, .02f);
            } else
                window(f.offset(u, 0, o.z0), seed.child("rearwindow", i), w, o.z1 - o.z0, false);
        }
        // Iron balcony and drop ladder.
        auto b = f.as(escape).offset(-2.95f, .02f, ground + 6 * brick);
        float bw = 4.4f, reach = 1.05f;
        for (int i = 0; i < 9; i++)
            b.box({0, .1f + i * .12f, 0}, {bw, .05f, .03f}, black, .003f);
        for (float s : {-1.f, 0.f, 1.f}) {
            b.box({s * (bw / 2 - .05f), reach / 2, -.05f}, {.05f, reach, .07f}, black, .004f);
            b.rod({s * (bw / 2 - .05f), 0, -.9f}, {s * (bw / 2 - .05f), reach - .1f, -.08f}, .018f, black, 8);
        }
        for (float z : {.5f, 1.f}) {
            b.rod({-bw / 2, reach, z}, {bw / 2, reach, z}, .016f, black, 8);
            for (float s : {-1.f, 1.f})
                b.rod({s * bw / 2, 0, z}, {s * bw / 2, reach, z}, .016f, black, 8);
        }
        for (int i = 0; i <= 30; i++)
            b.rod({(i / 30.f - .5f) * bw, reach, 0}, {(i / 30.f - .5f) * bw, reach, 1.f}, .0075f, black, 6);
        for (float s : {-.21f, .21f})
            b.rod({1.6f + s, reach + .05f, -2.4f}, {1.6f + s, reach + .05f, 1.f}, .016f, black, 8);
        for (int i = 0; i < 8; i++)
            b.rod({1.39f, reach + .05f, -2.3f + i * .3f}, {1.81f, reach + .05f, -2.3f + i * .3f}, .011f,
                  black, 8);
        for (float s : {-1.f, 1.f}) {
            auto l = f.as(drains).offset(s * (x - .45f), 0, 0);
            l.box({0, .12f, deckZ - .25f}, {.36f, .24f, .3f}, zinc, .015f);
            l.rod({0, .1f, .2f}, {0, .1f, deckZ - .35f}, .05f, wear > .7f ? rust : zinc, 14);
            for (float z = 1; z < deckZ - .6f; z += 1.9f)
                l.box({0, .07f, z}, {.16f, .13f, .04f}, black, .004f);
        }
        auto m = f.as(plant).offset(1.7f, .02f, 1.5f);
        for (int i = 0; i < 3; i++) {
            m.box({i * .34f, .08f, 0}, {.26f, .14f, .4f}, grey, .012f);
            m.rod({i * .34f, .15f, .04f}, {i * .34f, .22f, .04f}, .08f, wiredBox, 20);
            m.rod({i * .34f, .07f, .2f}, {i * .34f, .07f, 2.1f}, .018f, zinc, 8);
        }
    }
    MaterialId wiredBox = finish(dark, "meter_glass", {.05, .055, .058}, .07f, .12f);

    void roofscape() {
        auto a = group("Roof field", cover, at(0, 0, deckZ));
        float w = 2 * x - .5f, d = 2 * y - .5f;
        a.box({0, 0, -.12f}, {w + .2f, d + .2f, .2f}, tar);
        auto bare = [&](Vec3 p) {
            // Wind scours the ballast; tar shows along the drainage path and patches.
            float scour = fbm(phase + p * .8f, 4) + .5f * std::exp(-1.6f * std::abs(p.y + .5f * d - .7f));
            return smoothstep(.17f, .42f, scour) * wear;
        };
        auto field = soiled(a, "Gravel ballast", ballast, {.04f, .038f, .035f, .05f});
        field.commit(grid(int(w * 11), int(d * 11), ballast, cover, [&](float u, float v, SurfaceAttrs &t) {
            Vec3 p{(u - .5f) * w, (v - .5f) * d, 0};
            float mound = fbm(phase + p * 2.4f, 4);
            field.coat(.85f * bare(p) + .25f * smoothstep(0, .4f, mound));
            t.color_jitter = mound;
            t.moisture = env.moisture * bare(p);
            p.z = .018f * mound + env.snow_load * (.08f + .05f * mound);
            return p;
        }));
        size_t stones = gravel(cover);
        for (int i = 0; i < int(w * d * 190 * (1 - .8f * env.snow_load)); i++) {
            Rng r(seed.child("ballast", i));
            float u = r.range(-.5f, .5f) * w, v = r.range(-.5f, .5f) * d, s = r.range(.009f, .026f);
            if (r.chance(bare({u, v, 0}))) continue;
            chip(stones, r, {u, v, deckZ + .004f}, s);
        }
        // Parapet backs, tar flashing and coping tiles.
        for (int i = 0; i < 4; i++) {
            auto p = group("Parapet", party, side(i, x, y) * at(0, 0, deckZ));
            float run = 2 * (i % 2 ? y : x);
            auto in = p.local(at(0, -.25f, 0) * Mat4::rotation_z(kPi));
            bond(in, seed.child("inner", i), run - .5f, parapet, rough);
            in.as(cover)
                .local(at(0, .035f, .13f) * Mat4::rotation_x(-.12f))
                .box({}, {run - .5f, .03f, .3f}, tar, .004f);
            int n = int(run / .6f);
            for (int k = 0; k < n; k++) {
                Rng r(seed.child("tile", i).child(k));
                float tint = r.range(-.5f, .4f), dz = r.range(-.004f, .004f), roll = r.range(-.01f, .01f);
                auto c = p.offset(((k + .5f) / n - .5f) * (run + .06f), -.11f, parapet + dz)
                             .local(Mat4::rotation_y(roll));
                c.box({0, 0, .02f}, {run / n - .008f, .34f, .05f}, i == 1 || i == 2 ? tileCap : stone, .012f,
                      tint);
                c.box({0, 0, .055f}, {run / n - .012f, .2f, .035f}, i == 1 || i == 2 ? tileCap : stone, .012f,
                      tint);
            }
        }
        for (int i = 0; i < 2; i++)
            skylight0(group("Ridge skylight", lights, at(-.36f * x + .66f * x * i, .22f * y, deckZ)));
        for (int i = 0; i < 2; i++) {
            auto c = group("Chimney", stack, at(x - .52f, -.45f * y + 1.02f * y * i, deckZ));
            float h = 27 * brick;
            for (int k = 0; k < 4; k++) {
                auto p = c.local(Mat4::rotation_z(kHalfPi) * side(k, .48f, .3f));
                bond(p, seed.child("chimney", i * 4 + k), k % 2 ? .6f : .96f, h, rough);
                bond(p.offset(0, .035f, h - 4 * brick), seed.child("cap", i * 4 + k), k % 2 ? .67f : 1.03f,
                     2 * brick, rough);
            }
            c.box({0, 0, h + .04f}, {.72f, 1.08f, .09f}, stone, .02f);
            for (float s : {-.24f, .24f}) {
                c.offset(0, s, 0).ring(h + .06f, .13f, .025f, .36f, tileCap, 20);
                c.offset(0, s, 0).rod({0, 0, h + .06f}, {0, 0, h + .3f}, .1f, dark, 16);
            }
            c.box({0, 0, .08f}, {.8f, 1.16f, .16f}, tar, .03f);
        }
        auto k = group("Roof services", plant, at(0, 0, deckZ));
        size_t unit = packagedUnit(plant, grey, 1.5f, .95f, .8f, 1);
        place(unit, at(-.12f * x, -.45f * y, deckZ));
        plumbingVent(k.offset(.42f * x, -.62f * y, 0), .055f, .5f);
        plumbingVent(k.offset(-.7f * x, -.2f * y, 0), .055f, .55f);
        exhaustFan(k.offset(.45f * x, -.18f * y, 0), .8f);
        pipeRun(k, {-.1f * x + .6f, -.72f * y, .14f}, {.8f * x, -.72f * y, .14f}, .022f, black);
        auto h = k.offset(-.68f * x, -.6f * y, 0);
        h.box({0, 0, .25f}, {.95f, .85f, .5f}, mat_id(B::WeatheredTimber), .01f);
        h.box({0, 0, .53f}, {1.08f, .98f, .07f}, zinc, .015f);
        // Flashed tar patches beside old penetrations.
        for (int i = 0; i < 7; i++) {
            Rng r(seed.child("patch", i));
            float u = r.range(-.42f, .42f) * w, v = r.range(-.42f, .42f) * d, turn = r.range(0, kPi);
            float pw = r.range(.4f, 1.1f), pd = r.range(.3f, .8f);
            k.as(cover)
                .local(at(u, v, .016f) * Mat4::rotation_z(turn))
                .box({}, {pw, pd, .022f}, tar, .008f, .3f);
        }
    }
    void skylight0(Frame a) {
        // Gabled wired-glass skylight over the stair hall and light well.
        float w = 1.5f, d = 2.4f, h = .45f, rise = .42f;
        a.box({0, 0, h / 2}, {w, d, h}, grey, .012f, -.4f);
        a.box({0, 0, .05f}, {w + .3f, d + .3f, .1f}, tar, .03f);
        a.box({0, 0, h - .01f}, {w + .1f, d + .1f, .05f}, zinc, .008f);
        float run = w / 2 + .06f, slope = std::atan2(rise, run), len = std::hypot(rise, run);
        for (float s : {-1.f, 1.f}) {
            auto p = a.local(at(s * run, 0, h + .02f) * Mat4::rotation_z(s > 0 ? 0 : kPi) *
                             Mat4::rotation_y(slope));
            p.box({-len / 2, 0, 0}, {len, d, .012f}, wiredTop, .002f);
            for (int i = 0; i <= 5; i++)
                p.box({-len / 2, (i / 5.f - .5f) * d, .014f}, {len, .035f, .03f}, zinc, .004f);
            p.box({-.01f, 0, .01f}, {.05f, d + .04f, .035f}, zinc, .004f);
            Mesh gable;
            gable.default_material = grey;
            gable.default_part = lights;
            gable.double_sided = true;
            float y0 = s * (d / 2 - .01f);
            gable.positions = {{-run, y0, h}, {run, y0, h}, {0, y0, h + rise}};
            gable.indices = {0, 1, 2};
            a.add(gable);
        }
        a.rod({0, -d / 2 - .03f, h + rise + .02f}, {0, d / 2 + .03f, h + rise + .02f}, .035f, zinc, 12);
    }
    MaterialId wiredTop = finish(dark, "skylight_wired_glass", {.1, .125, .125}, .11f, .12f);

    void ground0() {
        auto f0 = group("Footing", base);
        f0.box({0, 0, (floorZ - .8f) / 2}, {2 * x - .03f, 2 * y - .03f, floorZ + .8f}, rubble, .01f);
        f0.box({-.02f, 0, second - .15f}, {2 * x - .7f, 2 * y - .7f, .2f}, plaster);
        float reach = 3;
        auto grime = [&](Vec3 p) { return .45f * smoothstep(.1f, .45f, fbm(phase + p * 1.9f, 4)) + .12f; };
        slabs(group("Main Street walk", walk, at(-reach / 2, y + reach / 2, floorZ)), 2 * x + reach, reach,
              12, 2, broom, .2f, grime);
        slabs(group("Side street walk", walk, at(-x - reach / 2, 0, floorZ)), reach, 2 * y, 2, 8, broom, .2f,
              grime);
        auto c = group("Granite curbs", walk, at(0, 0, .01f));
        auto granite = mineral("granite_curb", {.235, .222, .2}, .26f, D::LimeMortar, .16f, 45);
        curb(c.offset(-reach / 2 - .08f, y + reach + .08f, 0), 2 * x + reach + .16f, granite);
        curb(c.local(at(-x - reach - .08f, reach / 2, 0) * Mat4::rotation_z(kHalfPi)), 2 * y + reach,
             granite);
        // Truncated-dome strip at the corner crossing.
        auto r = group("Corner ramp", walk, at(-x - 1.75f, y + 1.75f, floorZ) * Mat4::rotation_z(kPi / 4));
        auto cast = enamel("tactile_iron", {.16, .06, .03}, .2f, .6f);
        r.box({0, .55f, .002f}, {1.5f, .6f, .012f}, cast, .003f);
        for (int i = 0; i < 24 * 9; i++)
            r.rod({((i % 24) + .5f) * .06f - .72f, .3f + (i / 24) * .062f, .006f},
                  {((i % 24) + .5f) * .06f - .72f, .3f + (i / 24) * .062f, .014f}, .012f, cast, 7, .008f);
        float lane = 2.6f;
        auto wheel = [&](Vec3 q) {
            return .5f * std::exp(-2.f * std::abs(q.y + .9f)) +
                   .45f * smoothstep(.1f, .45f, fbm(phase + q * 2.2f, 4));
        };
        auto s = group("Main Street edge", street,
                       at(-reach / 2 - .08f - lane / 2, y + reach + .16f + lane / 2, .02f));
        pave(s, 2 * x + reach + .16f + lane, lane, mat_id(B::AsphaltWeathered), 7, wheel);
        auto t = group("Side street edge", street,
                       at(-x - reach - .16f - lane / 2, reach / 2 + .08f, .02f) * Mat4::rotation_z(kHalfPi));
        pave(t, 2 * y + reach + .16f, lane, mat_id(B::AsphaltWeathered), 7, wheel);
        auto m = group("Parking marks", street, at(0, y + reach + .16f, .021f));
        for (float u = -x + .6f; u < x; u += 6.1f)
            stripe(m, {u, .1f}, {u, 2.1f}, .1f, traffic);
        stripe(m, {-x + .6f, 2.1f}, {x - .05f, 2.1f}, .1f, traffic);
        for (int i = 0; i < 4; i++)
            stripe(m, {-x - 1.4f + .75f * i - .9f, .2f}, {-x - 1.4f + .75f * i - .9f, lane - .15f}, .36f,
                   traffic);
        lamp(group("Street lamp", furniture, at(-x + 3.6f, y + reach - .55f, floorZ)));
        auto k = group("Bench and hydrant", furniture, at(2.2f, y + .75f, floorZ));
        for (int i = 0; i < 6; i++)
            k.box({0, .02f + i * .075f, .44f}, {1.7f, .06f, .035f}, mat_id(B::WeatheredTimber), .006f,
                  .1f * (i % 3) - .1f);
        for (int i = 0; i < 4; i++)
            k.box({0, -.02f - .015f * i, .54f + .1f * i}, {1.7f, .03f, .075f}, mat_id(B::WeatheredTimber),
                  .006f, .1f * (i % 3));
        for (float u : {-.72f, .72f}) {
            k.box({u, .2f, .21f}, {.05f, .44f, .42f}, black, .012f);
            k.box({u, -.04f, .62f}, {.05f, .05f, .5f}, black, .012f);
            k.box({u, .22f, .62f}, {.05f, .42f, .04f}, black, .012f);
        }
        auto fire = enamel("hydrant_red", {.36, .028, .018}, .45f, .45f);
        auto y0 = k.offset(3.1f, reach - 1.2f, 0);
        y0.rod({0, 0, 0}, {0, 0, .06f}, .17f, fire, 20);
        y0.rod({0, 0, 0}, {0, 0, .58f}, .105f, fire, 24);
        y0.rod({0, 0, .56f}, {0, 0, .62f}, .15f, fire, 24);
        y0.rod({0, 0, .62f}, {0, 0, .74f}, .12f, fire, 24, .04f);
        y0.rod({0, 0, .74f}, {0, 0, .8f}, .025f, fire, 5);
        y0.rod({-.19f, 0, .42f}, {.19f, 0, .42f}, .05f, fire, 16);
        y0.rod({0, 0, .4f}, {0, .2f, .4f}, .065f, fire, 16);
        auto bin = k.offset(-2.1f, reach - 1.25f, 0);
        for (int i = 0; i < 20; i++) {
            float a = kTwoPi * i / 20;
            bin.rod({.21f * std::cos(a), .21f * std::sin(a), .04f},
                    {.27f * std::cos(a), .27f * std::sin(a), .86f}, .011f, black, 6);
        }
        bin.rod({0, 0, .05f}, {0, 0, .78f}, .19f, rubber, 24, .24f);
        bin.ring(.84f, .285f, .03f, .04f, black, 28);
        size_t stones = gravel(walk), bush = shrubs(planting), grass = tufts(planting);
        for (int i : {1, 2}) {
            Frame v{c.m, planting, side(i, x, y)};
            float run = 2 * (i == 1 ? y : x);
            verge(stones, seed.child("verge", i), v, run, 1.3f, int(run * 130), .05f);
            scatter(grass, seed.child("weeds", i), v, run, 1.5f, int(run * 11), .5f, 1.6f);
            for (int j = 0; j < 4; j++) {
                Rng q(seed.child("volunteer", i).child(j));
                float u = q.range(-.45f, .45f) * run, yaw = q.range(0, kTwoPi), sc = q.range(.6f, 1.2f);
                if (i == 2 && std::abs(u) < 1.3f) continue;
                place(bush + j, v.xf * at(u, .5f, 0) * Mat4::rotation_z(yaw) *
                                    Mat4::scale(sc * (1 - .7f * env.burn_severity)));
            }
        }
        Frame edge{c.m, planting, at(-x - reach / 2, y + reach + .16f + lane, 0)};
        verge(stones, seed.child("shoulder"), edge, 2 * x + reach + lane, .5f, 900, .03f);
    }
    void lamp(Frame a) {
        a.box({0, 0, .05f}, {.42f, .42f, .12f}, black, .02f);
        a.rod({0, 0, .1f}, {0, 0, .55f}, .16f, black, 24, .09f);
        a.rod({0, 0, .55f}, {0, 0, 3.4f}, .062f, black, 20, .045f);
        for (float z : {.56f, 1.2f, 3.2f})
            a.rod({0, 0, z}, {0, 0, z + .06f}, .085f, black, 20);
        a.rod({0, 0, 3.4f}, {0, 0, 3.55f}, .05f, black, 20, .14f);
        a.rod({0, 0, 3.55f}, {0, 0, 4.02f}, .13f, globe, 24, .2f);
        a.rod({0, 0, 4.02f}, {0, 0, 4.22f}, .24f, black, 24, .06f);
        a.rod({0, 0, 4.22f}, {0, 0, 4.36f}, .025f, black, 10, .004f);
        for (int i = 0; i < 6; i++) {
            float t = i * kPi / 3;
            a.rod({.135f * std::cos(t), .135f * std::sin(t), 3.55f},
                  {.205f * std::cos(t), .205f * std::sin(t), 4.02f}, .008f, black, 6);
        }
        a.rod({-.32f, 0, 3.05f}, {.32f, 0, 3.05f}, .014f, black, 8);
    }
    MaterialId globe = enamel("opal_glass", {.62, .6, .52}, .62f, .2f);

    void build() {
        streetFronts();
        rearWalls();
        roofscape();
        ground0();
        complete(x + 3, y + 3, {-2.7f, 2.7f}, 4.2f, 4. * x * y * 1900);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "corner_brick_shopfront";
    asset.category = "building.commercial";
    Corner{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "corner_brick_shopfront", "building.commercial",
    "Two-story Main Street corner block with cast-iron storefront, corbeled cornice and gravel roof",
    generate)
