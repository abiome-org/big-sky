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
    // Acrylic dome over a white light well.
    void skylight(Frame a, float w, float d, MaterialId frame, MaterialId dome, PartId lights) {
        a.box({0, 0, .02f}, {w + .34f, d + .34f, .05f}, rubber, .008f);
        a.box({0, 0, .15f}, {w + .08f, d + .08f, .28f}, frame, .008f);
        a.box({0, 0, .3f}, {w + .16f, d + .16f, .045f}, satin, .008f);
        a.add(grid(14, 14, dome, lights, [&](float u, float v, SurfaceAttrs &t) {
            float x = 2 * u - 1, y = 2 * v - 1;
            t.color_jitter = .5f * fbm(phase + a.xf.transform_point({x, y, 0}) * 3.f, 2) - .2f;
            return Vec3{.5f * w * x, .5f * d * y, .32f + .17f * std::sqrt((1 - x * x) * (1 - y * y))};
        }));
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

struct BigBox : Kit {
    float x = .5f * size("length", 44, 28, 90), y = .5f * size("depth", 30, 20, 70);
    float top = size("height", 8.5f, 6.5f, 12), deckZ = top - .95f, floorZ = .15f;
    float portal = -.16f * x;

    PartId base = part("Slab and footing", "building.foundation");
    PartId walls = part("Tilt-up panels", "building.wall");
    PartId trim = part("Reveals, sealant and coping", "building.trim");
    PartId gate = part("Entrance vestibule", "building.entrance");
    PartId canopy = part("Entrance canopy", "building.awning");
    PartId metal = part("Aluminium framing", "building.window_frame");
    PartId glazing = part("Entrance glazing", "building.glass");
    PartId entry = part("Sliding and service doors", "building.door");
    PartId rooms = part("Vestibule interior", "building.interior");
    PartId signs = part("Store signs", "building.sign");
    PartId dock = part("Loading dock", "building.loading_dock");
    PartId cover = part("TPO roof membrane", "building.roof");
    PartId plant = part("Rooftop units", "building.hvac");
    PartId lights = part("Skylights", "building.skylight");
    PartId drains = part("Roof drainage", "building.drainage");
    PartId carts = part("Shopping carts", "equipment.cart");
    PartId posts = part("Storefront bollards", "infrastructure.bollard");
    PartId walk = part("Sidewalk", "ground.sidewalk");
    PartId lane = part("Fire lane", "ground.asphalt");
    PartId yard = part("Truck apron", "ground.concrete");
    PartId planting = part("Edge planting", "vegetation.shrub");

    MaterialId paint(const char *name, Vec3 c) {
        return mineral(name, lerp(c, Vec3(.34f, .32f, .28f), .45f * fade), 1.1f * c.x, D::LimeMortar, .09f,
                       42, .8f);
    }
    MaterialId low = paint("panel_umber", {.16, .125, .095}), mid = paint("panel_tan", {.4, .335, .25});
    MaterialId high = paint("panel_cream", {.55, .5, .41});
    Vec3 brandColor{params.get_float("brand_r", .3f), params.get_float("brand_g", .045f),
                    params.get_float("brand_b", .03f)};
    MaterialId brand = paint("brand_stucco", brandColor);
    MaterialId white = enamel("sign_white", {.68, .68, .65}, .69f);
    MaterialId grey = enamel("equipment_grey", {.43, .43, .4}, .47f);
    MaterialId frame = finish(zinc, "clear_anodized", {.36, .355, .34}, .34f, .38f);
    MaterialId charcoal = enamel("canopy_charcoal", {.06, .062, .065}, .11f);
    MaterialId red = enamel("bollard_red", {.4, .03, .02}, .5f);
    MaterialId yellow = enamel("safety_yellow", {.58, .35, .02}, .62f);
    MaterialId green = enamel("compactor_green", {.035, .1, .06}, .11f, .5f);
    MaterialId doorPaint = enamel("dock_door", {.46, .45, .41}, .5f);
    MaterialId stone = mineral("split_face", {.2, .165, .13}, .25f, D::StoneVeneer, .3f, 1);
    MaterialId ply = membrane(
        "white_tpo", {{.50, .70, .73, .735, .735, .73, .725, .72, .715, .705, .69, .665}}, .62f, .9f);
    MaterialId acrylic = enamel("skylight_acrylic", {.7, .73, .74}, .66f, .16f);
    MaterialId bitumen = mineral("dock_seal", {.022, .021, .02}, .03f, D::LimeMortar, .1f, 60, .7f);

    // Three paint bands share the cast reveals at their edges.
    void tilt(Frame f, float w, float h, Seed key, std::vector<Hole> holes = {}) {
        const float zs[] = {0, 2.35f, h - 2.1f, h};
        MaterialId coat[] = {low, mid, high};
        float tint = Rng(key).range(-.16f, .16f);
        for (int i = 0; i < 3; i++) {
            std::vector<Hole> cut;
            for (Hole o : holes)
                if (o.z1 > zs[i] && o.z0 < zs[i + 1])
                    cut.push_back(
                        {o.x0, o.x1, std::max(0.f, o.z0 - zs[i]), std::min(o.z1, zs[i + 1]) - zs[i]});
            wall(f.offset(0, 0, zs[i]), w - .025f, zs[i + 1] - zs[i], .19f, coat[i], cut, tint);
            if (!i) continue;
            cells(w - .025f, 1, {}, [&](float x0, float x1, float, float) {
                float start = x0;
                for (auto &o : holes)
                    if (zs[i] > o.z0 && zs[i] < o.z1) {
                        f.as(trim).box({(start + o.x0) / 2, .0008f, zs[i]}, {o.x0 - start, .003f, .045f},
                                       rubber);
                        start = o.x1;
                    }
                f.as(trim).box({(start + x1) / 2, .0008f, zs[i]}, {x1 - start, .003f, .045f}, rubber);
            });
        }
        f.as(trim).box({-w / 2, -.03f, h / 2}, {.024f, .05f, h}, rubber);
        // Lifting inserts are patched after erection and telegraph through paint.
        for (float u : {-.27f, .27f})
            for (float z : {.62f * h, .36f * h}) {
                bool open = std::any_of(holes.begin(), holes.end(), [&](const Hole &o) {
                    return u * w > o.x0 - .2f && u * w < o.x1 + .2f && z > o.z0 - .2f && z < o.z1 + .2f;
                });
                if (!open) f.rod({u * w, -.01f, z}, {u * w, .0022f, z}, .085f, mid, 18);
            }
    }

    void shell() {
        auto f = group("Footing and slab", base);
        f.box({0, 0, (floorZ - .8f) / 2}, {2 * x + .05f, 2 * y + .05f, floorZ + .8f}, broom, .01f);
        float h = top - floorZ;
        for (int i = 0; i < 4; i++) {
            bool end = i % 2;
            float half = end ? y : x;
            int n = int(std::round(2 * half / 7.4f));
            float w = 2 * half / n;
            auto side0 = group("Tilt-up elevation", walls, side(i, x, y) * at(0, 0, floorZ));
            for (int k = 0; k < n; k++) {
                float u = (k + .5f) * w - half;
                std::vector<Hole> holes;
                if (i == 2 && k >= 1 && k <= 3) holes.push_back({-1.4f, 1.4f, 1.05f, 4.1f});
                if (i == 2 && k == 4) holes.push_back({-.55f, .55f, 1.05f, 3.2f});
                if (i == 0 && k == n - 1) holes.push_back({-1.9f, 1.9f, 0, 2.7f});
                if (end && k == n / 2) holes.push_back({-.55f, .55f, 0, 2.15f});
                auto p = side0.offset(u, 0, 0);
                tilt(p, w, h, seed.child("panel", i).child(k), holes);
                for (auto &o : holes) {
                    float c = .5f * (o.x0 + o.x1);
                    if (o.x1 - o.x0 < 1.3f)
                        manDoor(p.as(entry).offset(c, 0, o.z0), o.z1 - o.z0);
                    else if (i == 2)
                        bayDoor(p.as(dock).offset(c, 0, 0), o, k);
                    else
                        pickup(p, o);
                }
            }
            coping(side0.as(trim).offset(0, .01f, h), 2 * half + .04f, .3f, zinc);
            // Membrane turns up the inside face and terminates below the coping.
            wall(side0.as(cover).local(at(0, -.26f, deckZ - floorZ) * Mat4::rotation_z(kPi)), 2 * half - .5f,
                 top - deckZ, .05f, ply, {}, -.2f);
            if (i == 2)
                for (int k = 0; k <= n; k++)
                    leader(side0.as(drains).offset(clampf(k * w - half + .4f, -half + .5f, half - .5f), 0, 0),
                           h);
            if (i != 2)
                for (int k = 0; k < n; k++) {
                    auto l = side0.offset((k + .5f) * w - half, 0, h - 2.6f);
                    if (i == 0 && std::abs(l.xf.m[3] - portal) < 9) continue;
                    l.box({0, .13f, 0}, {.42f, .26f, .2f}, charcoal, .02f);
                    l.box({0, .14f, -.108f}, {.34f, .2f, .02f}, white);
                }
        }
    }
    void manDoor(Frame f, float h) {
        for (float s : {-1.f, 1.f})
            f.box({s * .52f, -.05f, h / 2}, {.07f, .13f, h}, charcoal, .005f);
        f.box({0, -.05f, h - .04f}, {1.1f, .13f, .08f}, charcoal, .005f);
        f.box({0, -.08f, h / 2 - .03f}, {.98f, .05f, h - .06f}, grey, .004f, -.2f);
        f.rod({.4f, -.06f, 1.02f}, {.4f, .02f, 1.02f}, .026f, satin);
        f.rod({.28f, .02f, 1.02f}, {.41f, .02f, 1.02f}, .012f, satin, 8);
        f.box({0, .1f, h + .35f}, {.34f, .18f, .2f}, charcoal, .02f);
    }
    void bayDoor(Frame f, const Hole &o, int number) {
        float w = o.x1 - o.x0, h = o.z1 - o.z0;
        // Sectional overhead door behind compression foam pads.
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("section", number).child(i));
            float dent = r.range(-.006f, .004f), tint = r.range(-.25f, .2f);
            f.box({0, -.14f + dent, o.z0 + (i + .5f) * h / 6}, {w, .05f, h / 6 - .012f}, doorPaint, .008f,
                  tint);
            for (float z : {-.12f, 0.f, .12f})
                f.box({0, -.112f + dent, o.z0 + (i + .5f) * h / 6 + z}, {w - .04f, .008f, .03f}, doorPaint,
                      .003f, tint);
        }
        f.box({.45f, -.108f, o.z0 + h * .58f}, {.62f, .016f, .2f}, bitumen, .006f);
        f.box({0, -.22f, o.z0 + h / 2}, {w, .05f, h}, dark);
        for (float s : {-1.f, 1.f}) {
            f.box({s * (w / 2 + .14f), .1f, o.z0 + h / 2 + .1f}, {.3f, .24f, h + .3f}, bitumen, .03f);
            f.box({s * (w / 2 + .14f), .224f, o.z0 + h / 2}, {.05f, .006f, h - .1f}, yellow);
            f.box({s * .72f, .11f, o.z0 - .22f}, {.28f, .22f, .42f}, rubber, .02f);
        }
        f.box({0, .1f, o.z1 + .22f}, {w + .58f, .26f, .42f}, bitumen, .03f);
        f.box({0, .02f, o.z0 - .06f}, {2.f, .16f, .1f}, zinc, .01f, -.4f);
        // Rubber transfer smears around the pads.
        for (int i = 0; i < 24; i++) {
            Rng r(seed.child("scuff", number).child(i));
            float u = r.range(-1.9f, 1.9f), z = r.range(.25f, .95f), len = r.range(.12f, .6f);
            float thick = r.range(.01f, .035f), tint = r.range(-.2f, .8f);
            f.box({u, .001f, z}, {len, .001f, thick}, bitumen, 0, tint);
        }
        const char *digits[] = {"I", "2", "3"};
        f.as(signs).box({0, .012f, o.z1 + .88f}, {.62f, .02f, .62f}, white, .004f);
        letters(f.as(signs).offset(0, .022f, o.z1 + .69f), digits[(number - 1) % 3], .38f, .003f, charcoal,
                charcoal);
    }
    void pickup(Frame p, const Hole &o) {
        float w = o.x1 - o.x0;
        auto s = p.as(metal).offset(0, -.13f, 0);
        storefront(s, w, o.z1, 4, 1, 2, frame, glazing, entry, 2.2f);
        fitout(s.as(rooms).offset(0, -.1f, 0), seed.child("pickup"), w + .4f, 4, o.z1);
        auto c = p.as(canopy);
        c.box({0, .95f, 3.15f}, {w + 1.2f, 1.9f, .16f}, charcoal, .01f);
        for (float u : {-.4f * w, .4f * w})
            c.rod({u, .02f, 4.2f}, {u, 1.6f, 3.23f}, .018f, satin);
        letters(p.as(signs).offset(0, 0, 4.35f), "PICKUP", .55f, .12f, charcoal, white);
    }
    void leader(Frame a, float h) {
        float z = deckZ - floorZ;
        a.box({0, .12f, z - .12f}, {.42f, .24f, .32f}, zinc, .012f);
        a.box({0, .12f, z + .05f}, {.46f, .27f, .04f}, zinc, .004f);
        a.box({0, .09f, z / 2}, {.15f, .13f, z - .4f}, zinc, .01f, -.2f);
        for (float k = .6f; k < z - .5f; k += 1.7f)
            a.box({0, .08f, k}, {.23f, .17f, .04f}, wear > .6f ? rust : zinc, .003f);
        a.box({0, .1f, .5f}, {.3f, .26f, 1.f}, yellow, .012f, -.3f);
    }

    void vestibule() {
        float w = 15, reach = 3.3f, h = top + 1.5f - floorZ, open = 5.3f, head = 4.35f;
        auto f = group("Entrance portal", gate, at(portal, y + reach, floorZ));
        wall(f, w, h, .3f, brand, {{-open, open, 0, head}});
        // Outer pylons stand proud of the header, making the stepped massing.
        for (float s : {-1.f, 1.f}) {
            float u = s * (open + w / 2) / 2, pw = w / 2 - open + .3f;
            auto p = f.offset(u, .55f, 0);
            wall(p, pw, h - 1.f, .55f, high);
            for (float k : {-1.f, 1.f})
                wall(p.local(at(k * pw / 2, 0, 0) * Mat4::rotation_z(-k * kHalfPi)).offset(k * .3f, 0, 0),
                     .6f, h - 1.f, .1f, high);
            p.box({0, .05f, .6f}, {pw + .1f, .12f, 1.2f}, stone, .015f);
            p.box({0, .06f, 1.24f}, {pw + .14f, .18f, .08f}, broom, .012f);
            for (float z : {2.9f, 4.4f, 5.9f})
                p.as(trim).box({0, .001f, z}, {pw - .02f, .004f, .04f}, rubber);
            coping(p.as(trim).offset(0, .02f, h - 1.f), pw + .08f, .6f, charcoal);
            auto side1 = f.local(at(s * w / 2, 0, 0) * Mat4::rotation_z(-s * kHalfPi));
            wall(side1.offset(s * (reach + 1.4f) / 2, 0, 0), reach + 1.4f, h, .3f, brand);
            coping(side1.as(trim).offset(s * (reach + 1.4f) / 2, .01f, h), reach + 1.4f, .34f, charcoal);
        }
        coping(f.as(trim).offset(0, .01f, h), w, .34f, charcoal);
        auto back = f.local(at(0, -reach - 1.4f, 0) * Mat4::rotation_z(kPi));
        wall(back.offset(0, 0, deckZ - floorZ), w, h - deckZ + floorZ, .2f, high);
        coping(back.as(trim).offset(0, .01f, h), w, .24f, charcoal);
        auto r = f.as(cover).offset(0, -(reach + 1.4f) / 2, h - .55f);
        r.box({0, 0, -.05f}, {w - .5f, reach + .9f, .1f}, ply, 0, -.15f);
        r.as(drains).rod({3, .8f, 0}, {3, .8f, .07f}, .16f, zinc, 20, .11f);
        r.as(plant).box({-3, 0, .02f}, {1.6f, 1.6f, .04f}, rubber, .008f);

        for (float z : {head + 1.35f, h - .5f})
            f.as(trim).box({0, .001f, z}, {2 * open, .004f, .04f}, rubber);
        letters(f.as(signs).offset(0, 0, head + 1.95f), params.get_string("store_name", "HARTWELL"), 1.25f,
                .2f, charcoal, white, 1.f);

        auto s = f.as(metal).offset(0, -.75f, 0);
        storefront(s, 2 * open, head - .02f, 10, 4, 2, frame, glazing, entry, 2.55f);
        for (float k : {-1.f, 1.f})
            f.box({k * open, -.5f, head / 2}, {.05f, .5f, head}, high);
        f.box({0, -.5f, head - .01f}, {2 * open, .5f, .04f}, white);
        fitout(s.as(rooms).offset(0, -.15f, 0), seed.child("vestibule"), 2 * open + .3f, 9, head);
        // Steel canopy with a standing-seam cover and lighting in the soffit.
        auto c = f.as(canopy);
        float cw = 2 * open + .2f, cr = 3.f, cz = head + .3f;
        c.box({0, cr / 2, cz + .1f}, {cw, cr, .05f}, charcoal, .004f);
        c.box({0, cr / 2, cz - .1f}, {cw - .1f, cr - .1f, .03f}, white, .004f, -.1f);
        for (float k : {-1.f, 1.f}) {
            c.box({k * cw / 2, cr / 2, cz}, {.09f, cr, .4f}, charcoal, .01f);
            c.box({k * (cw / 2 - .5f), cr - .35f, (cz - .2f) / 2}, {.3f, .3f, cz - .2f}, charcoal, .02f);
            c.box({k * (cw / 2 - .5f), cr - .35f, .35f}, {.52f, .52f, .7f}, broom, .02f);
        }
        c.box({0, cr, cz}, {cw + .09f, .09f, .42f}, charcoal, .01f);
        for (int i = 1; i < 26; i++)
            c.box({i * cw / 26 - cw / 2, cr / 2, cz + .145f}, {.025f, cr - .1f, .045f}, charcoal, .004f);
        for (int i = 0; i < 8; i++)
            c.box({(i % 4 - 1.5f) * 2.4f, i < 4 ? 1.f : 2.2f, cz - .118f}, {.5f, .5f, .015f}, acrylic, .004f);
    }

    size_t cart() {
        Prototype p;
        p.name = "Nested shopping cart";
        Frame a{p.meshes.emplace_back(), carts};
        for (float s : {-1.f, 1.f}) {
            a.rod({s * .26f, -.42f, .13f}, {s * .22f, .42f, .16f}, .012f, satin, 8);
            a.rod({s * .26f, -.42f, .13f}, {s * .27f, -.5f, .98f}, .012f, satin, 8);
            for (float v : {-.38f, .36f})
                a.rod({s * .24f - .015f, v, .06f}, {s * .24f + .015f, v, .06f}, .055f, rubber, 16);
        }
        a.rod({-.27f, -.52f, 1.f}, {.27f, -.52f, 1.f}, .018f, red, 10);
        auto &w = p.curves.emplace_back();
        w.type = CurveSet::CurveType::RoundBSpline;
        w.material = satin;
        w.part = carts;
        auto wire = [&](Vec3 a0, Vec3 b0) {
            w.add_strand({a0, lerp(a0, b0, .5f), b0}, {.0032f, .0032f, .0032f});
        };
        auto corner = [](float u, float v, float t) {
            float half = lerpf(.27f, .21f, v) * lerpf(.86f, 1, t);
            return Vec3{u * half, lerpf(-.48f, .46f, v),
                        lerpf(lerpf(.46f, .56f, v), lerpf(.98f, .88f, v), t)};
        };
        for (int i = 0; i <= 12; i++) {
            float t = i / 12.f;
            for (float s : {-1.f, 1.f}) {
                wire(corner(s, t, 0), corner(s, t, 1));
                if (i < 7) wire(corner(s, 0, i / 6.f), corner(s, 1, i / 6.f));
            }
            wire(corner(-1, t, 0), corner(1, t, 0));
            wire(corner(2 * t - 1, 0, 0), corner(2 * t - 1, 1, 0));
            wire(corner(2 * t - 1, 1, 0), corner(2 * t - 1, 1, 1));
        }
        return repeat(std::move(p));
    }

    void loadingYard() {
        auto f = group("Truck apron", yard, at(0, -y - 3.6f, .02f));
        slabs(f, 2 * x + 1, 7.2f, int(std::round(x / 1.9f)), 2, broom, .25f, [&](Vec3 p) {
            float dirt = smoothstep(-.1f, .4f, fbm(phase + p * 1.3f, 4));
            return .75f * dirt * std::exp(-.35f * (-y - p.y)) + .25f;
        });
        // Raised concrete landing with stairs and pipe rail at the drivers' door.
        int n = int(std::round(2 * x / 7.4f));
        float w = 2 * x / n;
        auto l = group("Dock landing", dock, side(2, x, y) * at(4.5f * w - x, 0, 0));
        l.box({0, .75f, .5f}, {2.2f, 1.5f, 1.38f}, broom, .02f);
        for (int i = 0; i < 6; i++)
            l.box({1.1f + .28f * (i + .5f), .7f, .5f * (1.19f - .2f * (i + 1)) - .1f},
                  {.29f, 1.2f, 1.19f - .2f * (i + 1) + .2f}, broom, .01f);
        for (float z : {.55f, 1.05f}) {
            l.rod({-1.05f, 1.42f, 1.19f + z}, {1.05f, 1.42f, 1.19f + z}, .022f, yellow);
            l.rod({1.05f, 1.42f, 1.19f + z}, {2.8f, 1.42f, z}, .022f, yellow);
            l.rod({-1.05f, .05f, 1.19f + z}, {-1.05f, 1.42f, 1.19f + z}, .022f, yellow);
        }
        for (float u : {-1.05f, 0.f, 1.05f})
            l.rod({u, 1.42f, 1.15f}, {u, 1.42f, 2.24f}, .022f, yellow);
        l.rod({2.8f, 1.42f, -.05f}, {2.8f, 1.42f, 1.05f}, .022f, yellow);
        // Self-contained compactor, hopper against the building.
        auto c = group("Waste compactor", dock, at(-x + 4.2f, -y - 1.6f, .03f));
        c.box({0, 0, 1.25f}, {5.4f, 2.1f, 2.1f}, green, .03f);
        c.box({3.4f, 0, .85f}, {1.6f, 1.8f, 1.3f}, green, .03f, -.2f);
        c.box({3.4f, 0, 1.55f}, {1.3f, 1.4f, .14f}, dark);
        for (int i = 0; i < 9; i++)
            for (float s : {-1.f, 1.f})
                c.box({(i - 4) * .62f, s * 1.08f, 1.25f}, {.1f, .09f, 2.f}, green, .012f, .2f);
        for (float s : {-1.f, 1.f})
            c.box({.4f, s * .8f, .1f}, {6.6f, .16f, .2f}, rust, .01f);
        auto t = group("Pad-mounted transformer", dock, at(x - 2.6f, -y - 1.6f, .05f));
        t.box({0, 0, .08f}, {2.2f, 1.9f, .24f}, broom, .02f);
        t.box({0, 0, .95f}, {1.7f, 1.4f, 1.5f}, green, .03f, .1f);
        t.box({0, 0, 1.73f}, {1.8f, 1.5f, .07f}, green, .015f, .3f);
        size_t post = bollard(posts, yellow, .085f, 1.05f);
        for (float u : {-1.5f, 1.5f})
            for (float v : {-1.3f, 0.f})
                place(post, t.xf * at(u, v, 0));
        for (int k = 1; k <= 3; k++)
            for (float s : {-1.f, 1.f})
                place(post, side(2, x, y) * at((k + .5f) * w - x + s * 2.1f, .9f, .02f));
    }

    void roofscape() {
        auto a = group("Roof field", cover, at(0, 0, deckZ));
        roofField(a, 2 * x - .55f, 2 * y - .55f, 3.05f, ply, 85000);
        auto k = group("Penetrations", plant, at(0, 0, deckZ));
        Prototype dome;
        dome.name = "Prismatic skylight";
        Frame d{dome.meshes.emplace_back(), lights};
        skylight(d, 1.22f, 2.44f, ply, acrylic, lights);
        size_t sky = repeat(std::move(dome));
        size_t unit = packagedUnit(plant, grey, 3.6f, 2.2f, 1.45f, 4);
        size_t small = packagedUnit(plant, grey, 2.3f, 1.4f, 1.f, 2);
        int nx = int(2 * x / 7.2f), ny = int(2 * y / 7.2f);
        float px = 2 * x / nx, py = 2 * y / ny;
        auto spot = [&](float i, float j) { return Vec3{(i + .5f) * px - x, (j + .5f) * py - y, 0}; };
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("bay", j).child(i));
                Vec3 p = spot(i, j);
                float du = r.range(-.03f, .03f), tint = r.range(.88f, 1.06f);
                InstanceState st;
                st.tint_scale = Vec3(tint);
                place(sky, at(p.x - .25f * px + du, p.y, deckZ), st);
                // Units follow the column grid on alternating bays.
                if ((i + 2 * j) % 3 == 1) {
                    float dv = r.range(-.3f, .3f), s = r.range(.92f, 1.04f);
                    bool turned = r.chance(.4f);
                    Vec3 q{std::clamp(p.x + .24f * px, -x + 3.6f, x - 3.f), p.y + dv, 0};
                    place(unit, at(q.x, q.y, deckZ) * Mat4::rotation_z(turned ? kPi : 0) * Mat4::scale(s));
                    for (int m = 0; m < 5; m++)
                        k.box({q.x - 1.6f + .8f * m, q.y - 1.8f, .013f}, {.76f, .76f, .024f}, grey, .006f,
                              -.5f);
                } else if (r.chance(.55f)) {
                    float vx = std::min(p.x + r.range(.12f, .34f) * px, x - 2.4f),
                          vy = p.y + r.range(-.35f, .35f) * py;
                    int kind = r.range_int(0, 2);
                    if (kind == 0)
                        exhaustFan(k.offset(vx, vy, 0), r.range(1.f, 1.3f));
                    else if (kind == 1)
                        place(small, at(vx, vy, deckZ));
                    else
                        plumbingVent(k.offset(vx, vy, 0), .08f, .5f);
                }
                if (j % 2 == 0 && i % 2) {
                    // Sump and strainer at the low point of the tapered insulation.
                    auto s = k.as(drains).offset(p.x + .02f * px, p.y + .47f * py, .004f);
                    s.box({0, 0, 0}, {1.3f, 1.3f, .012f}, ply, .003f, -.9f);
                    s.rod({0, 0, 0}, {0, 0, .1f}, .17f, bronze, 20, .12f);
                }
            }
        for (int j = 0; j < ny; j += 2) {
            float v = (j + .5f) * py - y + .31f * py + 1.2f;
            pipeRun(k, {-x + 2, v, .18f}, {x - 2, v, .18f}, .035f, yellow);
        }
        // Walkway pads lead from the hatch along the mechanical rows.
        auto m = k.as(cover);
        float route = -y + 1.9f;
        for (int i = 0; i < int((2 * x - 5) / .95f); i++) {
            Rng r(seed.child("pad", i));
            float dv = r.range(-.015f, .015f);
            m.box({-x + 2.6f + .95f * i, route + dv, .012f}, {.9f, .76f, .022f}, grey, .006f,
                  r.range(-.8f, -.4f));
        }
        auto h = k.offset(-x + 1.5f, route, 0);
        h.box({0, 0, .2f}, {1.05f, .92f, .4f}, zinc, .012f);
        h.box({0, 0, .43f}, {1.16f, 1.03f, .09f}, grey, .015f);
        for (float s : {-1.f, 1.f})
            for (float z : {.65f, 1.1f})
                h.rod({s * .62f, -.6f, z}, {s * .62f, .6f, z}, .02f, yellow, 8);
        for (float s : {-1.f, 1.f})
            for (float v : {-.6f, .6f})
                h.rod({s * .62f, v, 0}, {s * .62f, v, 1.12f}, .02f, yellow, 8);
    }

    void ground() {
        float w = 2 * x + 1, reach = 4.4f, wide = 15.6f;
        // Walk widens in front of the portal.
        auto f = group("Entrance walk", walk, at(0, y + reach / 2, floorZ));
        auto grime = [&](Vec3 p) { return .3f * smoothstep(.1f, .5f, fbm(phase + p * 1.8f, 3)) + .08f; };
        slabs(f, w, reach, 2 * int(std::round(w / 4)), 2, broom, .2f, grime);
        float out = 4.f, edge = y + reach;
        slabs(group("Portal plaza", walk, at(portal, edge + out / 2, floorZ)), wide, out, 6, 2, broom, .2f,
              grime);
        auto c = group("Curbs", walk, at(0, 0, .01f));
        float l0 = -x - .5f, l1 = portal - wide / 2, r0 = portal + wide / 2, r1 = x + .5f;
        curb(c.offset((l0 + l1) / 2, edge + .08f, 0), l1 - l0, broom);
        curb(c.offset((r0 + r1) / 2, edge + .08f, 0), r1 - r0, broom);
        for (float u : {l1 - .08f, r0 + .08f})
            curb(c.local(at(u, edge + out / 2, 0) * Mat4::rotation_z(kHalfPi)), out, broom);
        // Flush crossing in front of the doors, striped across the fire lane.
        float depth = 11.5f;
        auto a = group("Fire lane", lane, at(0, edge + depth / 2, .02f));
        pave(a, w, depth, mat_id(B::AsphaltWeathered), 5, [&](Vec3 p) {
            float track = std::exp(-3 * std::pow(std::abs(p.y - 2.3f) - .85f, 2.f));
            return .42f * track + .55f * smoothstep(.2f, .5f, fbm(phase + p * 2.3f, 3));
        });
        auto m = group("Lane markings", lane, at(0, edge, .021f));
        for (int i = 0; i < 10; i++)
            stripe(m, {portal + (i - 4.5f) * .95f, out + .4f}, {portal + (i - 4.5f) * .95f, depth - .6f},
                   .42f, traffic);
        stripe(m, {l0, depth - .35f}, {r1, depth - .35f}, .12f, traffic);
        auto fire = finish(traffic, "fire_lane_red", {.34, .045, .03}, .42f, .8f);
        for (Vec2 s : {Vec2{l0, l1}, Vec2{r0, r1}}) {
            stripe(m, {s.x + .1f, .4f}, {s.y - .1f, .4f}, .13f, fire);
            letters(
                m.local(at((s.x + s.y) / 2, 1.9f, 0) * Mat4::rotation_x(-kHalfPi) * Mat4::rotation_z(kPi)),
                s.y - s.x > 12 ? "FIRE LANE" : "FIRE", 1.f, .003f, fire, fire);
        }
        arrow(m.local(at(l0 + 6, 6.2f, 0) * Mat4::rotation_z(kHalfPi)), traffic);
        arrow(m.local(at(r1 - 5, 6.2f, 0) * Mat4::rotation_z(kHalfPi)), traffic);
        size_t post = bollard(posts, red, .1f, 1.f);
        for (int i = 0; i < 9; i++)
            place(post, at(portal + (i - 4) * 1.75f, edge + out - .45f, floorZ));
        size_t trolley = cart();
        for (int row = 0; row < 3; row++)
            for (int i = 0; i < 14; i++) {
                Rng r(seed.child("cart", row).child(i));
                float yaw = r.range(-.02f, .02f), du = r.range(-.02f, .02f);
                place(trolley,
                      at(portal + 9.2f + .7f * row + du, y + .85f + .2f * i, floorZ) * Mat4::rotation_z(yaw));
            }
        auto rail = group("Cart rail", carts, at(portal + 9.9f, y + 2.2f, floorZ));
        for (float s : {-1.f, 1.f})
            for (float z : {.45f, .9f})
                rail.rod({s * 1.15f, -1.8f, z}, {s * 1.15f, 1.8f, z}, .025f, satin);
        for (float s : {-1.f, 1.f})
            for (float v : {-1.8f, 0.f, 1.8f})
                rail.rod({s * 1.15f, v, 0}, {s * 1.15f, v, .9f}, .025f, satin);
        // Seasonal pallets displayed along the wall.
        auto pallets = group("Bagged goods", walk, at(0, y + 1.1f, floorZ));
        for (int i = 0; i < 5; i++) {
            Rng r(seed.child("pallet", i));
            float u = x - 9.5f + 1.7f * (i - 2.5f), h = r.range(3, 7);
            auto p = pallets.offset(u, 0, 0);
            for (int k = 0; k < 7; k++)
                p.box({(k - 3) * .19f, 0, .12f}, {.1f, 1.f, .02f}, mat_id(B::WeatheredTimber), .003f,
                      .1f * (k % 3));
            for (float s : {-.55f, 0.f, .55f})
                p.box({s, 0, .055f}, {.09f, 1.f, .1f}, mat_id(B::WeatheredTimber), .004f);
            int hue = r.range_int(0, 5);
            for (int j = 0; j < int(h); j++)
                for (int k = 0; k < 6; k++) {
                    float jx = r.range(-.02f, .02f), jy = r.range(-.02f, .02f), tint = r.range(-.3f, .3f);
                    p.box({((k % 3) - 1) * .41f + jx, (k / 3 - .5f) * .5f + jy, .19f + j * .125f},
                          {.39f, .48f, .12f}, goods[hue], .035f, tint);
                }
        }
        size_t stones = gravel(walk), bush = shrubs(planting), grass = tufts(planting);
        for (int i : {1, 3}) {
            auto strip = group("Side walk", walk, side(i, x + .6f, y) * at(0, 0, .04f));
            slabs(strip, 2 * y, 1.2f, int(y / 1.f), 1, broom, .2f, grime);
            Frame v{strip.m, planting, side(i, x + 1.2f, y)};
            verge(stones, seed.child("verge", i), v, 2 * y, .8f, int(y * 90), .05f);
            scatter(grass, seed.child("weeds", i), v, 2 * y, 1.2f, int(y * 14), .5f, 1.3f);
            for (int k = 0; k < 16; k++) {
                Rng r(seed.child("hedge", i).child(k));
                float u = ((k + .5f) / 16 - .5f) * (2 * y - 2), yaw = r.range(0, kTwoPi),
                      s = r.range(1.f, 1.5f);
                if (std::abs(u) > 2.5f)
                    place(bush + k % 4, v.xf * at(u, .7f, 0) * Mat4::rotation_z(yaw) *
                                            Mat4::scale(s * (1 - .7f * env.burn_severity)));
            }
        }
    }

    void build() {
        shell();
        vestibule();
        roofscape();
        loadingYard();
        ground();
        complete(x + 1.8f, y + 11.6f, {0, 4.4f}, 3.8f, 4. * x * y * 980);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "big_box_retail_store";
    asset.category = "building.commercial";
    BigBox{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("big_box_retail_store", "building.commercial",
                    "Tilt-up big-box store with stepped entrance portal, loading docks and white TPO roof",
                    generate)
