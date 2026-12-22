#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Vec3 radial(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

Mat4 along(Vec3 p, Vec3 axis) {
    auto b = Basis::from_normal(axis);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

// Drawing context: a target mesh, the semantic part and a local frame.
struct Kit {
    Mesh& m;
    PartId part;
    Mat4 xf{};

    Kit as(PartId p) const { return {m, p, xf}; }
    Kit in(const Mat4& t) const { return {m, part, xf * t}; }
    Kit at(Vec3 p) const { return in(Mat4::translation(p)); }
    void add(const Mesh& s, float tint = 0) const { geom_ops::append_mesh(m, s, xf, tint); }

    void box(Vec3 c, Vec3 size, Mat mat, float bevel = .002f, float tint = 0) const {
        at(c).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 16, float r2 = -1) const {
        in(along(a, b - a)).add(geom_ops::make_cylinder(r, r2 < 0 ? r : r2, length(b - a), n, 1, mat, part));
    }
    void pipe(Vec3 a, Vec3 b, float inner, float outer, Mat mat, int n = 32) const {
        in(along(a, b - a)).add(geom_ops::make_hollow_cylinder(inner, outer, length(b - a), n, 1, mat, part));
    }
    // Rectangular member from a to b. size.y is measured along up.
    void bar(Vec3 a, Vec3 b, Vec3 up, Vec2 size, Mat mat, float bevel = .0015f, float tint = 0) const {
        Vec3 d = normalize(b - a), x = normalize(cross(up, d));
        in(Mat4::from_basis(x, cross(d, x), d, (a + b) * .5f))
            .box({}, {size.x, size.y, length(b - a)}, mat, bevel, tint);
    }
    // Convex counterclockwise XY outline extruded along +Z.
    void prism(const std::vector<Vec2>& o, float h, Mat mat, float tint = 0) const {
        Mesh s;
        s.default_material = mat;
        s.default_part = part;
        uint32_t n = o.size();
        auto face = [&](std::vector<Vec3> p, Vec3 normal) {
            uint32_t base = s.positions.size();
            for (Vec3 q : p) {
                s.positions.push_back(q);
                s.normals.push_back(normal);
            }
            for (uint32_t i = 2; i < p.size(); ++i) s.indices.insert(s.indices.end(), {base, base + i - 1, base + i});
        };
        std::vector<Vec3> top, bottom;
        for (uint32_t i = 0; i < n; ++i) {
            Vec2 a = o[i], b = o[(i + 1) % n];
            top.push_back({a.x, a.y, h});
            bottom.push_back({o[n - 1 - i].x, o[n - 1 - i].y, 0});
            face({{a.x, a.y, 0}, {b.x, b.y, 0}, {b.x, b.y, h}, {a.x, a.y, h}}, normalize(Vec3{b.y - a.y, a.x - b.x, 0}));
        }
        face(top, Z);
        face(bottom, -Z);
        geom_ops::compute_tangents(s);
        add(s, tint);
    }
    // Surface of revolution about Z from (radius, z) points running up the
    // outside. Shallow joints stay smooth and sharper ones keep a crisp edge.
    void lathe(const std::vector<Vec2>& p, Mat mat, int n = 48) const {
        Mesh s;
        s.default_material = mat;
        s.default_part = part;
        auto normal = [&](size_t k) {
            Vec2 d = p[k + 1] - p[k];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        auto smooth = [&](size_t k) { return k > 0 && k + 1 < p.size() && dot(normal(k - 1), normal(k)) > .7f; };
        auto ring = [&](size_t k, Vec2 q) {
            for (int i = 0; i <= n; ++i) {
                float a = kTwoPi * (i % n) / n;
                s.positions.push_back(radial(a, p[k].x, p[k].y));
                s.normals.push_back(normalize(radial(a, q.x, q.y)));
            }
        };
        for (size_t k = 0; k + 1 < p.size(); ++k) {
            if (!smooth(k)) ring(k, normal(k));
            ring(k + 1, smooth(k + 1) ? normal(k) + normal(k + 1) : normal(k));
            for (int i = 0; i < n; ++i) {
                uint32_t d = s.positions.size() - n - 1 + i, c = d + 1, a = d - n - 1, b = a + 1;
                if (p[k].x > 1e-6f) s.indices.insert(s.indices.end(), {a, b, c});
                if (p[k + 1].x > 1e-6f) s.indices.insert(s.indices.end(), {a, c, d});
            }
        }
        geom_ops::compute_tangents(s);
        add(s);
    }
};

struct Rect {
    float x0, x1, y0, y1;
};

struct Site {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    float dirt = saturate(.75f * env.weathering + .25f * env.age);
    // Moisture above the ordinary dry-weather level wets joints and gutters.
    float damp = saturate((env.moisture - .3f) / .7f);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 29;
    // Kits keep references while later meshes are added.
    std::deque<Mesh> meshes{};
    std::deque<CurveSet> curves{};
    std::vector<InstanceGroup> repeats{};

    Mat register_like(B base, const char* name, D detail, Vec3 rgb, float nir, float rough) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        if (base == B::ArchitecturalGlass) m.mat_class = MaterialClass::OpaqueDielectric;
        m.weathering_tint = lerp(rgb, m.weathering_tint, .12f);
        return out.custom_materials.register_material(m);
    }
    PhysicalMaterial tuned(Mat id) const { return out.custom_materials.get(id); }

    // Pigmented coating. Ultraviolet exposure chalks the binder.
    Mat enamel(const char* name, Vec3 rgb, float nir, float rough = .42f, float coat = .2f) {
        float fade = .22f * dirt;
        auto m = tuned(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, Vec3(luminance(rgb) * .85f + .06f), fade), nir);
        m.roughness = rough + .5f * fade;
        m.roughness_variation = .08f;
        m.coat_weight = coat * (1 - 2 * fade);
        m.moisture_darkening = .1f;
        m.weathering_tint = {.13f, .11f, .085f};
        m.density_kg_m3 = 7850;
        return out.custom_materials.register_material(m);
    }
    Mat metal(const char* name, Vec3 rgb, float nir, float rough, float metallic = .9f, D detail = D::None) {
        auto m = tuned(mat_id(B::GalvanizedSteel));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metallic;
        m.weathering_tint = {.16f, .13f, .1f};
        return out.custom_materials.register_material(m);
    }
    Mat mineral(const char* name, Vec3 rgb, float nir, float bump, float scale, float rough = .96f) {
        auto m = tuned(mat_id(B::LimeMortar));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.roughness = rough;
        // Open pores and grit break up the grazing reflection.
        m.ior = 1.33f;
        m.density_kg_m3 = 2350;
        m.weathering_tint = {.11f, .1f, .08f};
        return out.custom_materials.register_material(m);
    }

    Mat zinc = metal("hot_dip_galvanizing", {.40f, .42f, .43f}, .36f, .44f, .8f, D::CorrugatedMetal);
    Mat rubber = enamel("black_elastomer", {.022f, .022f, .023f}, .035f, .66f, 0);
    Mat asphalt = mat_id(B::AsphaltWeathered);
    Mat concrete = mineral("broom_finished_concrete", {.262f, .247f, .212f}, .29f, .15f, 95);

    Kit mesh(const char* name, PartId part) {
        auto& m = meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    CurveSet& line(const char* name, PartId part, Mat mat) {
        auto& c = curves.emplace_back();
        c.name = name;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.part = part;
        c.material = mat;
        return c;
    }
    // Tripled end knots put the spline exactly on its two terminals.
    static void route(CurveSet& c, float r, std::vector<Vec3> p) {
        p.insert(p.begin(), p.front());
        p.push_back(p.back());
        c.add_strand(p, std::vector<float>(p.size(), r));
    }
    size_t repeat(Prototype p) {
        auto& g = repeats.emplace_back();
        g.prototype_index = out.add_prototype(std::move(p));
        return repeats.size() - 1;
    }
    template <class Build> size_t repeat(const char* name, PartId part, Build build) {
        Prototype p;
        p.name = name;
        build(Kit{p.meshes.emplace_back(), part});
        return repeat(std::move(p));
    }
    void place(size_t id, const Mat4& xf, float tone = 1) {
        InstanceState s;
        s.tint_scale = Vec3(tone);
        repeats[id].add(xf, s);
    }

    Vec4 base(Mat id) const {
        auto& r = out.custom_materials.get(id).reflectance;
        return {r.to_linear_srgb(), r.nir_850nm()};
    }
    static Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

    // Rectangular casting with an arrised top edge and embedded sides. The
    // height and colour fields are sampled at every vertex; courses adds
    // colour samples down the exposed sides.
    template <class Height, class Shade>
    void slab(Kit k, Rect r, float step, float arris, float depth, Mat mat, Height height, Shade shade, int courses = 0) const {
        struct Knot {
            float at, drop;
        };
        auto knots = [&](float a, float b) {
            int n = std::max(1, int(std::ceil((b - a - 2 * arris) / step)));
            std::vector<Knot> v{{a, depth}, {a, arris * .8f}};
            for (int i = courses; i > 0; --i) v.insert(v.end() - 1, {a, lerpf(arris, depth, i / (courses + 1.f))});
            for (int i = 0; i <= n; ++i) v.push_back({lerpf(a + arris, b - arris, float(i) / n), 0});
            v.push_back({b, arris * .8f});
            for (int i = 1; i <= courses; ++i) v.push_back({b, lerpf(arris, depth, i / (courses + 1.f))});
            v.push_back({b, depth});
            return v;
        };
        auto xs = knots(r.x0, r.x1), ys = knots(r.y0, r.y1);
        Mesh s;
        s.default_material = mat;
        s.default_part = k.part;
        uint32_t w = xs.size();
        for (auto& y : ys)
            for (auto& x : xs) {
                Vec3 p{x.at, y.at, 0};
                SurfaceAttrs a;
                float drop = std::max(x.drop, y.drop);
                p.z = height(p);
                p.z = drop == depth ? -depth : p.z - drop;
                s.vertex_albedo.push_back(shade(p, a));
                s.positions.push_back(p);
                s.attrs.push_back(a);
                uint32_t v = s.positions.size() - 1;
                if (v >= w && v % w) s.indices.insert(s.indices.end(), {v - w - 1, v - w, v, v - w - 1, v, v - 1});
            }
        geom_ops::compute_tangents(s);
        k.add(s);
    }

    // Markings are laid as short runs of cells. Worn cells are missing, so
    // the pavement itself shows through the scuffs.
    template <class Inside>
    void paint(Kit k, Vec2 half, float cell, Mat mat, float loss, Inside inside) const {
        Mesh s;
        s.default_material = mat;
        s.default_part = k.part;
        Vec4 color = base(mat);
        int nx = std::max(1, int(std::round(2 * half.x / cell))), ny = std::max(1, int(std::round(2 * half.y / cell)));
        Vec2 d{2 * half.x / nx, 2 * half.y / ny};
        auto worn = [&](Vec3 p) {
            float broad = fbm(phase + p * 1.9f, 3), grit = gradient_noise(p * 21 + phase) + .7f * gradient_noise(p * 47);
            return .75f * broad + .55f * grit > .62f - .55f * loss;
        };
        for (int j = 0; j < ny; ++j) {
            int start = -1;
            for (int i = 0; i <= nx; ++i) {
                Vec2 q{-half.x + (i + .5f) * d.x, -half.y + (j + .5f) * d.y};
                bool keep = i < nx && inside(q) && !worn(k.xf.transform_point({q.x, q.y, 0}));
                if (keep && start < 0) start = i;
                if (start >= 0 && (!keep || i - start >= 9)) {
                    uint32_t v = s.positions.size();
                    for (Vec2 c : {Vec2(start, j), Vec2(i, j), Vec2(i, j + 1), Vec2(start, j + 1)}) {
                        Vec3 p{c.x * d.x - half.x, c.y * d.y - half.y, 0};
                        Vec3 wp = k.xf.transform_point(p) + phase;
                        float film = saturate(dirt * (.24f + .55f * fbm(wp * 1.3f, 3) + .3f * gradient_noise(wp * 11)));
                        s.positions.push_back(p);
                        s.normals.push_back(Z);
                        s.vertex_albedo.push_back(mix(color, {.12f, .115f, .1f, .14f}, film));
                    }
                    s.indices.insert(s.indices.end(), {v, v + 1, v + 2, v, v + 2, v + 3});
                    start = keep ? i : -1;
                }
            }
        }
        if (s.indices.empty()) return;
        geom_ops::compute_tangents(s);
        k.add(s);
    }

    // Mean reflectance of a trafficked wearing course, with oil under parked cars.
    Vec4 pavement(Vec3 p, float oil) const {
        float broad = fbm(phase + p * .55f, 4), fine = fbm(phase + p * 3.1f, 3);
        Vec4 c = base(asphalt) * (1 + .3f * broad + .14f * fine);
        return mix(c, {.021f, .02f, .019f, .03f}, saturate(dirt * oil));
    }
    // Foot traffic, runoff and biological soiling on a cast slab.
    Vec4 walkway(Vec3 p, float tone, float edge) const {
        float broad = fbm(phase + p * .9f, 4), fine = fbm(phase + p * 6.5f, 3);
        float spots = smoothstep(.43f, .5f, gradient_noise(phase + p * 9.3f));
        float soil = saturate(dirt * (.24f + 1.05f * broad + .6f * fine + .5f * smoothstep(.07f, 0, edge) + .5f * spots));
        return mix(base(concrete) * (tone + .12f * fine), {.105f, .094f, .073f, .15f}, soil);
    }

    // Placement state already carries snow, wetting, soiling and scorch, so
    // the environment only shapes geometry and vertex colour here.
    void finish(const AABB& frame) {
        for (auto& m : meshes)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        for (auto& c : curves)
            if (!c.empty()) out.curves.push_back(std::move(c));
        for (auto& g : repeats)
            if (g.count()) out.instances.push_back(std::move(g));
        AttrBakeOptions bake;
        bake.ao_radius = .9f;
        bake.ao_samples = 24;
        geom_ops::populate_surface_attrs(out, bake);
        out.bounds = frame.valid() ? frame : geom_ops::compute_asset_bounds(out);
    }

    // Curled fallen leaves and grit collect along kerbs and in corners.
    void litter(PartId part, int count, float lift, const std::vector<Rect>& zones) {
        float autumn = smoothstep(.55f, .75f, env.season) * smoothstep(1.f, .82f, env.season);
        Mat dry = register_like(B::DryGrass, "fallen_leaf", D::FoliageNeedle, {.2f, .105f, .035f}, .4f, .8f);
        std::vector<size_t> ids;
        for (int v = 0; v < 4; ++v)
            ids.push_back(repeat("Fallen leaf", part, [&](Kit k) {
                Rng r(seed.child("leaf shape", v));
                Mesh s;
                s.default_material = dry;
                s.default_part = part;
                s.double_sided = true;
                float curl = r.range(.1f, .4f), width = r.range(.24f, .42f);
                for (int i = 0; i <= 6; ++i) {
                    float t = i / 6.f, w = width * std::pow(std::sin(kPi * std::min(.97f, t * .9f + .06f)), .8f);
                    for (int e = -1; e <= 1; ++e) {
                        s.positions.push_back({t - .5f, e * w, curl * t * t + .3f * w * std::abs(float(e))});
                        s.uvs.push_back({.5f + .3f * e, .4f * t});
                    }
                    for (uint32_t e = 0; i && e < 2; ++e) {
                        uint32_t a = 3 * i + e;
                        s.indices.insert(s.indices.end(), {a - 3, a + 1, a - 2, a - 3, a, a + 1});
                    }
                }
                geom_ops::compute_tangents(s);
                k.add(s);
            }));
        int n = int(count * (.45f + 1.8f * autumn));
        for (int i = 0; i < n; ++i) {
            Rng r(seed.child("leaf", i));
            const Rect& z = zones[r.range_int(0, int(zones.size()) - 1)];
            float x = r.range(z.x0, z.x1), y = lerpf(z.y0, z.y1, std::pow(r.uniform(), 1.6f));
            float yaw = r.uniform() * kTwoPi, size = r.range(.022f, .058f), tone = r.range(.5f, 1.35f);
            place(ids[i % 4], Mat4::translation({x, y, lift + .002f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), tone);
        }
    }
    // Volunteer grass rooted in joints and along the pavement edge.
    std::vector<size_t> tufts(PartId part) {
        std::vector<size_t> ids;
        float green = smoothstep(.08f, .3f, env.season) * smoothstep(.95f, .7f, env.season) * (1 - env.burn_severity);
        for (int v = 0; v < 6; ++v) {
            Prototype p;
            p.name = "Volunteer grass";
            CurveSet live, straw;
            live.material = mat_id(B::LiveGrass);
            straw.material = mat_id(B::DryGrass);
            live.part = straw.part = part;
            for (int j = 0; j < 46; ++j) {
                Rng r(seed.child("tuft", v).child("blade", j));
                Vec2 d = r.disk();
                float h = r.range(.05f, .17f), w = r.range(.0008f, .0021f), tint = r.range(-.8f, .8f);
                Vec3 dir{d.x, d.y, 0}, root = dir * .022f - Z * .01f;
                auto& set = r.chance(.25f + .6f * green) ? live : straw;
                set.add_strand({root, root + dir * (.18f * h) + Z * (.55f * h), root + dir * (.6f * h) + Z * (.92f * h), root + dir * (1.1f * h) + Z * h},
                               {w, w, .7f * w, .0001f}, tint);
            }
            for (auto* c : {&live, &straw})
                if (!c->empty()) p.curves.push_back(std::move(*c));
            ids.push_back(repeat(std::move(p)));
        }
        return ids;
    }
    void weeds(const std::vector<size_t>& ids, const char* tag, int count, Rect z, float height, float lo = .4f, float hi = 1.2f) {
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child(tag, i));
            float x = r.range(z.x0, z.x1), y = r.range(z.y0, z.y1);
            float yaw = r.uniform() * kTwoPi, size = r.range(lo, hi), tone = r.range(.6f, 1.1f);
            if (gradient_noise(phase + Vec3{x, y, 0} * 1.6f) < -.08f) continue;
            place(ids[r.range_int(0, int(ids.size()) - 1)], Mat4::translation({x, y, height}) * Mat4::rotation_z(yaw) * Mat4::scale(size), tone);
        }
    }

    // Half-cut monocrystalline laminate in an anodized frame, face up at z = 0.
    static constexpr float moduleW = 1.134f, moduleL = 2.278f;
    size_t pvModule(int variant, PartId cells, PartId frame, Mat laminate, Mat aluminum, Mat back) {
        Prototype p;
        p.name = "Monocrystalline PV module";
        Kit k{p.meshes.emplace_back(), frame};
        for (float s : {-1.f, 1.f}) {
            k.box({s * (moduleW * .5f - .008f), 0, -.0155f}, {.016f, moduleL, .035f}, aluminum, .0015f);
            k.box({0, s * (moduleL * .5f - .008f), -.0155f}, {moduleW, .016f, .035f}, aluminum, .0015f);
        }
        k.box({0, 0, -.007f}, {moduleW - .03f, moduleL - .03f, .005f}, back, 0);
        for (float x : {-.36f, 0.f, .36f}) k.box({x, .03f, -.019f}, {.075f, .1f, .018f}, rubber, .003f);
        Rng r(seed.child("module", variant));
        Vec3 drift = r.unit_sphere() * 40;
        Mesh g;
        g.name = "Laminated cells";
        g.default_material = laminate;
        g.default_part = cells;
        auto poly = [&](std::initializer_list<Vec2> ring, float z, Vec4 color) {
            uint32_t b = g.positions.size();
            for (Vec2 q : ring) {
                Vec3 v{q.x, q.y, z};
                float n = fbm(v * 4 + drift, 4);
                float film = saturate(dirt * (.02f + .05f * n + .32f * smoothstep(-.9f, -1.13f, q.y + .1f * n)));
                g.positions.push_back(v);
                g.normals.push_back(Z);
                g.vertex_albedo.push_back(mix(color, {.23f, .2f, .15f, .27f}, film));
            }
            for (uint32_t i = 2; i < ring.size(); ++i) g.indices.insert(g.indices.end(), {b, b + i - 1, b + i});
        };
        float hx = moduleW * .5f - .016f, hy = moduleL * .5f - .016f;
        for (int i = 0; i < 12; ++i) {
            float a = lerpf(-hy, hy, i / 12.f), b = lerpf(-hy, hy, (i + 1) / 12.f);
            poly({{-hx, a}, {hx, a}, {hx, b}, {-hx, b}}, 0, {.10f, .107f, .12f, .13f});
        }
        constexpr float cw = .1805f, ch = .1205f, gap = .0032f, cut = .012f;
        for (int half : {-1, 1})
            for (int j = 0; j < 9; ++j)
                for (int i = 0; i < 6; ++i) {
                    float x0 = (i - 3) * (cw + gap) + gap * .5f, x1 = x0 + cw;
                    float y = half * (.01f + (j + .5f) * (ch + gap)), y0 = y - ch * .5f, y1 = y + ch * .5f;
                    float tone = r.range(.84f, 1.18f), blue = r.range(.93f, 1.1f);
                    Vec4 c{.0095f * tone, .0135f * tone, .029f * tone * blue, .036f};
                    if (j % 2) poly({{x0, y0}, {x1, y0}, {x1, y1 - cut}, {x1 - cut, y1}, {x0 + cut, y1}, {x0, y1 - cut}}, .0007f, c);
                    else poly({{x0 + cut, y0}, {x1 - cut, y0}, {x1, y0 + cut}, {x1, y1}, {x0, y1}, {x0, y0 + cut}}, .0007f, c);
                }
        for (int half : {-1, 1})
            for (int i = 0; i < 6; ++i)
                for (int b = 0; b < 8; ++b) {
                    float x = (i - 3) * (cw + gap) + gap * .5f + (b + .5f) * cw / 8;
                    float a = half > 0 ? .012f : -.01f - 9 * (ch + gap), c = a + 9 * (ch + gap) - .004f;
                    poly({{x - .0004f, a}, {x + .0004f, a}, {x + .0004f, c}, {x - .0004f, c}}, .0013f, {.2f, .21f, .23f, .23f});
                }
        geom_ops::compute_tangents(g);
        geom_ops::ensure_attrs(g);
        p.meshes.push_back(std::move(g));
        return repeat(std::move(p));
    }

    // Single-stroke characters on a 4 by 6 grid; each digit pair is a point.
    static const char* strokes(char c) {
        switch (c) {
        case '1': return "0516 1610";
        case '2': return "05163645440040";
        case '3': return "05163645443313 334241301001";
        case '4': return "30360242";
        case 'A': return "000516364540 0343";
        case 'C': return "4536160501103041";
        case 'E': return "40000646 0333";
        case 'G': return "45361605011030414323";
        case 'H': return "0006 4046 0343";
        case 'I': return "0006";
        case 'N': return "00064046";
        case 'R': return "00063645443303 2340";
        case 'V': return "062046";
        default: return "";
        }
    }
    static float advance(char c) { return c == ' ' ? 3.2f : c == 'I' || c == '1' ? 2.6f : 5.8f; }
    // Distance from a point to the centred text skeleton, in grid units.
    static float lettering(std::string_view text, Vec2 q) {
        float pen = 0, best = 1e9f;
        for (char c : text) pen -= .5f * advance(c);
        pen += .9f;
        q.y += 3;
        for (char c : text) {
            Vec2 last;
            bool start = true;
            for (const char* p = strokes(c); *p;) {
                if (*p == ' ') {
                    start = true;
                    ++p;
                    continue;
                }
                Vec2 v{pen + (p[0] - '0'), float(p[1] - '0')};
                p += 2;
                if (!start) {
                    Vec2 e = v - last, d = q - last;
                    best = std::min(best, length(d - e * saturate(dot(d, e) / dot(e, e))));
                }
                last = v;
                start = false;
            }
            pen += advance(c);
        }
        return best;
    }

    static constexpr float pitch = 3, islandBack = -3.5f, islandFront = -1.95f, kerb = .15f;
    static constexpr float tilt = .122f, eave = 3.02f;

    PartId road = out.register_part("Parking bay asphalt", "road.asphalt");
    PartId marking = out.register_part("EV bay markings", "road.marking");
    PartId island = out.register_part("Kerbed concrete island", "road.curb");
    PartId stops = out.register_part("Wheel stops", "road.wheel_stop");
    PartId guard = out.register_part("Safety bollards", "structure.bollard");
    PartId dispenser = out.register_part("DC charging dispensers", "energy.ev_charger");
    PartId screen = out.register_part("Status displays", "energy.ev_display");
    PartId cable = out.register_part("CCS and NACS cables", "energy.ev_cable");
    PartId gear = out.register_part("Power cabinet", "energy.switchgear");
    PartId steel = out.register_part("Canopy steelwork", "structure.canopy");
    PartId cells = out.register_part("Photovoltaic laminate", "energy.solar_panel");
    PartId frames = out.register_part("Module frames", "energy.solar_frame");
    PartId lamps = out.register_part("Canopy luminaires", "structure.lighting");
    PartId growth = out.register_part("Verge plants and litter", "vegetation.grass");

    Mat white = enamel("dispenser_white", {.62f, .63f, .62f}, .64f, .3f, .5f);
    Mat charcoal = enamel("charcoal_powder_coat", {.034f, .037f, .041f}, .055f, .44f, .15f);
    Mat glass = enamel("display_glass", {.007f, .008f, .01f}, .012f, .07f, .9f);
    Mat green = enamel("charging_green", {.045f, .33f, .1f}, .46f, .38f, .3f);
    Mat glow = enamel("status_light_guide", {.17f, .72f, .35f}, .6f, .3f, .4f);
    Mat ink = enamel("display_glyphs", {.5f, .56f, .58f}, .5f, .3f, .3f);
    Mat yellow = enamel("safety_yellow", {.66f, .39f, .022f}, .6f, .42f, .25f);
    Mat red = enamel("emergency_red", {.48f, .022f, .016f}, .5f, .36f, .4f);
    Mat cabinetGrey = enamel("switchgear_grey", {.36f, .375f, .37f}, .42f, .43f, .2f);
    Mat aluminum = metal("anodized_aluminum", {.55f, .56f, .57f}, .52f, .33f);
    Mat stainless = metal("satin_stainless", {.5f, .5f, .485f}, .5f, .28f);
    Mat diffuser = enamel("led_diffuser", {.74f, .75f, .73f}, .7f, .35f, .2f);
    Mat whitePaint = register_like(B::DefaultNeutral, "road_paint", D::None, {.55f, .55f, .52f}, .57f, .7f);
    Mat greenPaint = register_like(B::DefaultNeutral, "ev_bay_paint", D::None, {.05f, .235f, .085f}, .33f, .72f);
    Mat laminate = register_like(B::ArchitecturalGlass, "solar_panel", D::None, {.012f, .018f, .038f}, .038f, .13f);

    float stall(int i) const { return (i - 1.5f) * pitch; }

    static std::vector<Vec2> rounded(float w, float d, float r) {
        std::vector<Vec2> o;
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i <= 5; ++i) {
                float a = (c + i / 5.f) * kHalfPi;
                float sx = c == 0 || c == 3 ? 1.f : -1.f, sy = c < 2 ? 1.f : -1.f;
                o.push_back({sx * (w * .5f - r) + r * std::cos(a), sy * (d * .5f - r) + r * std::sin(a)});
            }
        return o;
    }
    // Faces +Y: local x reads left to right for a viewer standing in front.
    static Mat4 facing(Vec3 p) { return Mat4::from_basis(-X, Z, Y, p); }

    void paving() {
        auto k = mesh("Bay wearing course", road);
        slab(k, {-6.6f, 6.6f, islandFront - .1f, 4.1f}, .05f, .004f, .1f, asphalt, [&](Vec3) { return .004f; },
             [&](Vec3 p, SurfaceAttrs& a) {
                 float x = p.x - pitch * std::floor(p.x / pitch) - pitch * .5f;
                 float n = fbm(phase + p * 2.3f, 3), oil = 0;
                 // Drips below the drive unit, and tyre scrub at the stop line.
                 oil += .75f * smoothstep(.7f, .1f, std::hypot(x * 1.2f, (p.y + .1f) * .7f) - .7f * n);
                 oil += .3f * smoothstep(.17f, .04f, std::abs(std::abs(x) - .79f)) * smoothstep(3.2f, -.6f, p.y);
                 oil += .5f * smoothstep(islandFront + .3f, islandFront, p.y + .2f * n);
                 a.moisture = damp * smoothstep(.1f, .34f, fbm(phase + p * .8f, 3)) * .5f;
                 float edge = std::min(6.6f - std::abs(p.x), 4.1f - p.y);
                 return mix(base(asphalt), pavement(p, oil), smoothstep(0, .5f, edge));
             });
        auto m = mesh("Bay markings", marking);
        float loss = .16f + .6f * env.weathering;
        auto all = [](Vec2) { return true; };
        for (int i = 0; i <= 4; ++i) {
            float x = (i - 2) * pitch;
            paint(m.at({x, .75f, .0065f}), {.05f, 2.55f}, .011f, whitePaint, loss, all);
            for (float s : {-1.f, 1.f})
                if (std::abs(x + s) < 6) paint(m.at({x + s * .13f, .75f, .0065f}), {.05f, 2.55f}, .011f, greenPaint, loss, all);
        }
        auto head = Mat4::rotation_z(kPi);
        for (int i = 0; i < 4; ++i) {
            // Green panel with a reversed-out border, plug pictogram and legend.
            auto f = m.at({stall(i), 2.08f, .0065f}).in(head);
            auto sign = [&](Vec2 q) {
                Vec2 a{std::abs(q.x), std::abs(q.y)};
                if (a.x > .82f || a.y > .98f) return 0;
                if (a.x > .76f || a.y > .92f) return 1;
                float legend = lettering("EV", Vec2{q.x, q.y - .42f} * (6 / .62f)) * .62f / 6;
                if (legend < .05f) return 1;
                Vec2 p{q.x, q.y + .38f};
                float body = std::max(std::abs(p.x) - .2f, std::abs(p.y) - .12f);
                float lead = std::max(std::abs(p.x) - .03f, std::abs(p.y + .26f) - .16f);
                float prongs = std::max(std::abs(std::abs(p.x) - .1f) - .028f, std::abs(p.y - .18f) - .09f);
                return std::min({body, lead, prongs}) < 0 ? 1 : 2;
            };
            paint(f, {.83f, .99f}, .011f, whitePaint, loss, [&](Vec2 q) { return sign(q) == 1; });
            paint(f, {.83f, .99f}, .011f, greenPaint, loss + .05f, [&](Vec2 q) { return sign(q) == 2; });
            const char* digits[] = {"1", "2", "3", "4"};
            paint(m.at({stall(i), 3.36f, .0065f}).in(head), {.2f, .24f}, .011f, whitePaint, loss,
                  [&](Vec2 q) { return lettering(digits[3 - i], q * 14.f) < .75f; });
        }
    }

    void platform() {
        auto k = mesh("Island slabs and kerbs", island);
        auto shade = [&](Rect r, float tone) {
            return [this, r, tone](Vec3 p, SurfaceAttrs& a) {
                float edge = std::min({p.x - r.x0, r.x1 - p.x, p.y - r.y0, r.y1 - p.y});
                a.moisture = .3f * damp * smoothstep(.05f, 0, edge);
                return walkway(p, tone, edge);
            };
        };
        auto cast = [&](Rect r, float top, float tone, float arris) {
            slab(k, r, .06f, arris, .32f, concrete, [&](Vec3 p) { return top + .0016f * gradient_noise(p * 5 + phase); }, shade(r, tone));
        };
        for (int i = 0; i < 8; ++i) {
            Rng r(seed.child("pour", i));
            float x = -6 + i * 1.5f, a = r.range(.87f, 1.08f), b = r.range(.92f, 1.12f), c = r.range(.9f, 1.1f);
            float settle = r.range(-.004f, .001f);
            bool first = i == 0, last = i == 7;
            cast({x + (first ? .156f : .003f), x + 1.5f - (last ? .156f : .003f), islandBack + .156f, islandFront - .156f}, kerb + settle, a, .007f);
            cast({x + .003f, x + 1.497f, islandFront - .15f, islandFront}, kerb + .003f, b, .017f);
            cast({x + .003f, x + 1.497f, islandBack, islandBack + .15f}, kerb + .003f, c, .017f);
        }
        for (float s : {-1.f, 1.f})
            cast({s * 5.925f - .075f, s * 5.925f + .075f, islandBack + .156f, islandFront - .156f}, kerb + .003f, 1, .017f);

        auto stop = repeat("Precast wheel stop", stops, [&](Kit w) {
            Mat4 lay = Mat4::from_basis(Y, Z, X, {-.9f, 0, 0});
            w.in(lay).prism({{-.075f, -.004f}, {.075f, -.004f}, {.072f, .05f}, {.042f, .115f}, {-.042f, .115f}, {-.072f, .05f}}, 1.8f, concrete);
            for (float x : {-.62f, .62f}) {
                w.rod({x, 0, .1f}, {x, 0, .118f}, .019f, rubber, 14);
                w.rod({x, 0, .1f}, {x, 0, .121f}, .0095f, zinc, 10);
            }
            for (float x : {-.45f, 0.f, .45f}) w.box({x, .0665f, .072f}, {.16f, .02f, .035f}, yellow, .004f);
        });
        auto post = repeat("Pipe bollard with sleeve", guard, [&](Kit b) {
            b.lathe({{.0f, -.4f}, {.066f, -.4f}, {.066f, .83f}, {.063f, .855f}, {.05f, .875f}, {.027f, .888f}, {0, .891f}}, yellow, 36);
            b.lathe({{.078f, 0}, {.095f, .004f}, {.095f, .012f}, {.067f, .018f}}, rubber, 36);
            for (float z : {.6f, .72f}) b.lathe({{.066f, z}, {.0672f, z + .001f}, {.0672f, z + .049f}, {.066f, z + .05f}}, diffuser, 36);
        });
        for (int i = 0; i < 4; ++i) {
            Rng r(seed.child("bay fittings", i));
            float yaw = r.range(-.018f, .018f), slip = r.range(-.05f, .05f);
            place(stop, Mat4::translation({stall(i) + slip, -1.18f, .003f}) * Mat4::rotation_z(yaw));
            for (float s : {-1.f, 1.f}) {
                float lean = r.range(-.012f, .012f), nod = r.range(-.01f, .014f), tone = r.range(.9f, 1.05f);
                place(post, Mat4::translation({stall(i) + s * .74f, islandFront - .33f, kerb}) * Mat4::rotation_x(nod) * Mat4::rotation_y(lean), tone);
            }
        }
    }

    size_t pedestal() {
        return repeat("150 kW dispenser", dispenser, [&](Kit k) {
            k.box({0, 0, .03f}, {.68f, .5f, .06f}, zinc, .004f);
            for (float x : {-.3f, .3f})
                for (float y : {-.21f, .21f}) k.rod({x, y, .055f}, {x, y, .083f}, .011f, stainless, 6);
            k.at({0, 0, .06f}).prism(rounded(.56f, .4f, .045f), 1.93f, charcoal);
            for (float s : {-1.f, 1.f}) {
                // Folded side shells stand proud of the dark core.
                k.at({s * .282f, 0, .1f}).prism(rounded(.086f, .455f, .032f), 1.86f, white);
                k.box({s * .2345f, .203f, 1.03f}, {.008f, .012f, 1.76f}, glow, .002f);
                for (int i = 0; i < 9; ++i) k.box({s * .3245f, -.02f, .24f + i * .03f}, {.006f, .24f, .013f}, charcoal, .001f);
            }
            k.at({0, 0, 1.985f}).prism(rounded(.6f, .42f, .045f), .022f, rubber);
            k.at({0, .01f, 2.005f}).prism(rounded(.67f, .5f, .055f), .048f, white);
            k.box({0, .203f, 1.47f}, {.43f, .02f, .62f}, rubber, .006f);
            k.as(screen).box({0, .211f, 1.47f}, {.4f, .012f, .59f}, glass, .004f);
            auto ui = k.as(screen).in(facing({0, .2176f, 1.47f}));
            for (int i = 0; i < 5; ++i) ui.box({-.105f + i * .036f, .05f, 0}, {.028f, .075f, .0008f}, i < 4 ? glow : charcoal, 0);
            ui.box({.085f, .05f, 0}, {.007f, .03f, .0008f}, glow, 0);
            for (float s : {-1.f, 1.f}) {
                ui.box({-.02f, .05f + s * .046f, 0}, {.206f, .004f, .0008f}, ink, 0);
                ui.box({-.02f + s * .101f, .05f, 0}, {.004f, .092f, .0008f}, ink, 0);
            }
            for (int i = 0; i < 4; ++i) ui.box({-.12f + .045f * (i % 2), -.07f - i * .034f, 0}, {.1f + .09f * (i % 2), .008f, .0008f}, ink, 0);
            ui.box({0, .225f, 0}, {.34f, .035f, .0008f}, green, 0);
            // Contactless reader below the display, tipped toward the driver.
            auto pay = k.in(Mat4::translation({.1f, .215f, 1.02f}) * Mat4::rotation_x(.35f));
            pay.box({}, {.13f, .035f, .17f}, rubber, .007f);
            pay.as(screen).box({0, .018f, .045f}, {.1f, .004f, .05f}, glass, .001f);
            for (int i = 0; i < 12; ++i) pay.box({-.032f + .032f * (i % 3), .0185f, .005f - .02f * (i / 3)}, {.022f, .004f, .012f}, ink, .001f);
            k.rod({-.12f, .19f, 1.02f}, {-.12f, .21f, 1.02f}, .042f, yellow, 28);
            k.rod({-.12f, .21f, 1.02f}, {-.12f, .24f, 1.02f}, .017f, red, 20);
            k.rod({-.12f, .232f, 1.02f}, {-.12f, .25f, 1.02f}, .029f, red, 28, .024f);
            // Cooling intake.
            k.box({0, .2f, .5f}, {.4f, .012f, .58f}, rubber, .003f);
            for (int i = 0; i < 17; ++i)
                k.in(Mat4::translation({0, .207f, .24f + i * .0325f}) * Mat4::rotation_x(-.6f)).box({}, {.38f, .026f, .003f}, charcoal, .0008f);
            for (float x : {-.21f, .21f})
                for (float z : {.16f, .84f, 1.14f, 1.83f}) k.rod({x, .19f, z}, {x, .204f, z}, .006f, stainless, 10);
            k.box({0, .202f, .125f}, {.12f, .006f, .036f}, aluminum, .001f);
            // Side holsters, cable glands and hangers.
            for (float s : {-1.f, 1.f}) {
                k.box({s * .345f, .06f, 1.27f}, {.05f, .13f, .2f}, charcoal, .012f);
                k.in(along({s * .355f, .06f, 1.24f}, normalize(Vec3{s * .8f, .1f, .5f}))).lathe({{.03f, -.03f}, {.047f, -.02f}, {.05f, .05f}, {.044f, .056f}, {.038f, .03f}}, rubber, 28);
                k.rod({s * .3f, -.06f, 1.86f}, {s * .4f, -.06f, 1.83f}, .034f, rubber, 24, .026f);
                k.rod({s * .32f, 0, .98f}, {s * .475f, 0, .99f}, .019f, stainless, 18);
                k.rod({s * .47f, 0, .99f}, {s * .485f, 0, .99f}, .032f, charcoal, 22);
            }
        });
    }

    // Plug with a pistol grip. The head points into the holster along -axis.
    void plug(Kit k, Vec3 seat, Vec3 axis, bool ccs) {
        Vec3 side = normalize(cross(Z, axis));
        auto f = k.in(Mat4::from_basis(side, cross(axis, side), axis, seat));
        f.lathe({{.034f, -.02f}, {.034f, .06f}, {.039f, .064f}, {.039f, .09f}, {.031f, .12f}, {0, .13f}}, rubber, 28);
        f.box({0, -.03f, .02f}, {ccs ? .06f : .034f, ccs ? .05f : .02f, .09f}, rubber, .012f);
        f.rod({0, 0, .1f}, {0, -.105f, .135f}, .019f, rubber, 20, .017f);
        f.box({0, .037f, .07f}, {.018f, .012f, .04f}, ccs ? yellow : stainless, .003f);
    }

    void chargers() {
        auto unit = pedestal();
        auto& leads = line("Liquid-cooled charging leads", cable, rubber);
        auto k = mesh("Charging connectors", cable);
        for (int i = 0; i < 4; ++i) {
            Vec3 o{stall(i), -2.72f, kerb};
            place(unit, Mat4::translation(o));
            for (float s : {-1.f, 1.f}) {
                Rng r(seed.child("lead", i * 2 + (s > 0)));
                float drop = r.range(.24f, .31f), wide = r.range(.17f, .21f), phase0 = r.range(-.2f, .2f), low = r.range(.0f, .1f);
                Vec3 axis = normalize(Vec3{s * .8f, .1f, .5f});
                Vec3 seat = o + Vec3{s * .355f, .06f, 1.24f} + axis * .03f;
                plug(k, seat, axis, s > 0);
                Vec3 grip = normalize(cross(axis, normalize(cross(Z, axis))));
                Vec3 tail = seat + axis * .135f - grip * .105f, exit = normalize(axis * .035f - grip * .105f);
                std::vector<Vec3> p{o + Vec3{s * .39f, -.06f, 1.833f}, o + Vec3{s * .43f, -.062f, 1.8f}, o + Vec3{s * .45f, -.085f, 1.68f},
                                    o + Vec3{s * .43f, -.13f, 1.35f}};
                // Wraps sag from the hanger and creep outward along it.
                constexpr int wraps = 2, n = 14;
                for (int j = 0; j <= wraps * n; ++j) {
                    float a = -.35f * kPi + phase0 + kTwoPi * j / n, t = float(j) / (wraps * n);
                    float h = drop + .035f * std::sin(a * .5f + i);
                    p.push_back(o + Vec3{s * (.372f + .078f * t + .008f * std::sin(a * 1.7f)), (wide + .02f * t) * std::sin(a), 1.035f - h + h * std::cos(a) - low * t * (1 - std::cos(a)) * .5f});
                }
                p.push_back(o + Vec3{s * .475f, .2f, .92f});
                p.push_back(tail + exit * .14f + Z * -.02f);
                p.push_back(tail + exit * .05f);
                p.push_back(tail);
                route(leads, .0145f, p);
            }
        }
    }

    void cabinet() {
        auto k = mesh("Rectifier and switchgear cabinet", gear).at({0, -2.93f, kerb});
        constexpr float w = 1.36f, d = .74f, h = 2.02f;
        k.box({0, 0, .05f}, {w - .06f, d - .06f, .1f}, charcoal, .004f);
        k.box({0, 0, .1f + (h - .1f) * .5f}, {w, d, h - .1f}, cabinetGrey, .008f);
        k.in(Mat4::translation({0, .01f, h + .025f}) * Mat4::rotation_x(-.03f)).box({}, {w + .07f, d + .09f, .035f}, white, .008f);
        for (float s : {-1.f, 1.f}) {
            auto door = k.at({s * w * .25f, d * .5f, 0});
            door.box({0, .006f, 1.05f}, {w * .5f - .022f, .024f, 1.82f}, cabinetGrey, .006f, s * .12f);
            for (float z : {.3f, 1.05f, 1.8f}) door.rod({s * (w * .25f - .012f), .02f, z - .05f}, {s * (w * .25f - .012f), .02f, z + .05f}, .01f, stainless, 12);
            for (float z : {.46f, 1.62f}) {
                door.box({0, .018f, z}, {.44f, .006f, .34f}, rubber, .002f);
                for (int i = 0; i < 11; ++i)
                    door.in(Mat4::translation({0, .026f, z - .15f + i * .03f}) * Mat4::rotation_x(-.65f)).box({}, {.45f, .03f, .003f}, cabinetGrey, .0008f);
            }
            // Side intakes and lifting eyes.
            for (int i = 0; i < 16; ++i) k.box({s * (w * .5f + .003f), 0, .5f + i * .055f}, {.008f, .46f, .02f}, charcoal, .001f);
            k.pipe({s * .55f, -.004f, h + .066f}, {s * .55f, .006f, h + .066f}, .014f, .024f, zinc, 20);
        }
        auto front = k.at({0, d * .5f + .018f, 0});
        front.box({.05f, .008f, 1.08f}, {.03f, .016f, .16f}, stainless, .005f);
        front.rod({.05f, .012f, 1.1f}, {.05f, .04f, 1.1f}, .011f, stainless, 14);
        front.box({.05f, .042f, 1.05f}, {.022f, .012f, .13f}, stainless, .004f);
        // Electrical hazard triangle and rating plate.
        auto label = front.in(facing({-.33f, .0015f, 1.13f}));
        label.prism({{-.085f, -.05f}, {.085f, -.05f}, {0, .097f}}, .0016f, rubber);
        label.prism({{-.068f, -.041f}, {.068f, -.041f}, {0, .077f}}, .0024f, yellow);
        label.prism({{-.004f, -.03f}, {.017f, .012f}, {.004f, .012f}, {.012f, .046f}, {-.016f, .004f}, {-.002f, .004f}}, .0031f, rubber);
        front.box({.33f, .001f, 1.13f}, {.16f, .003f, .1f}, aluminum, .001f);
        for (int i = 0; i < 5; ++i) front.box({.33f + .015f * (i % 2), .003f, 1.165f - i * .017f}, {.12f - .03f * (i % 2), .001f, .005f}, rubber, 0);
        // Feeder conduits rise out of the slab behind the cabinet.
        for (int i = 0; i < 3; ++i) {
            float x = .82f + i * .085f;
            k.rod({x, -.2f, -.2f}, {x, -.2f, .52f + i * .1f}, .026f, zinc, 20);
            k.rod({x, -.2f, .52f + i * .1f}, {w * .5f - .01f, -.2f, .52f + i * .1f}, .026f, zinc, 20);
            k.box({x, -.2f, .52f + i * .1f}, {.066f, .066f, .066f}, zinc, .012f);
        }
    }

    // Local roof frame: +Y runs upslope from the gutter to the leading edge.
    Mat4 roof() const { return Mat4::translation({0, islandBack + .02f, eave}) * Mat4::rotation_x(tilt); }
    static constexpr float deckLength = 2 * moduleL + .02f, deckWidth = 10 * (moduleW + .012f);

    void canopy() {
        auto k = mesh("Cantilevered canopy frame", steel);
        auto r = k.in(roof());
        constexpr float mast = .5f;
        for (float x : {-3.f, 3.f}) {
            float top = roof().transform_point({0, mast, -.1f}).z;
            Vec3 foot{x, islandBack + .02f + mast, kerb};
            k.box(foot + Z * .015f, {.52f, .56f, .03f}, charcoal, .004f);
            for (float a : {-1.f, 1.f})
                for (float b : {-1.f, 1.f}) {
                    Vec3 p = foot + Vec3{a * .2f, b * .22f, .028f};
                    k.rod(p, p + Z * .055f, .0125f, zinc, 12);
                    k.rod(p, p + Z * .022f, .023f, zinc, 6);
                }
            // Mast tapers toward the knee where the cantilever moment peaks.
            k.bar(foot + Z * -.3f, {x, foot.y, top - .12f}, Y, {.2f, .3f}, charcoal, .012f);
            for (float s : {-1.f, 1.f}) k.bar(foot + Vec3{0, s * .15f, .2f}, foot + Vec3{0, s * .235f, .03f}, X, {.012f, .012f}, charcoal);
            // Built-up arm: straight top flange, tapered web, folded bottom flange.
            auto arm = r.at({x, 0, 0});
            float y0 = .06f, y1 = deckLength - .06f, knee = mast + .22f;
            auto depth = [&](float y) { return y < knee ? lerpf(.2f, .42f, (y - y0) / (knee - y0)) : lerpf(.42f, .13f, (y - knee) / (y1 - knee)); };
            arm.box({0, (y0 + y1) * .5f, -.007f}, {.17f, y1 - y0, .014f}, charcoal);
            arm.in(Mat4::from_basis(Y, Z, X, {-.005f, 0, 0})).prism({{y0, -depth(y0)}, {knee, -depth(knee)}, {y1, -depth(y1)}, {y1, -.01f}, {y0, -.01f}}, .01f, charcoal);
            arm.bar({0, y0, -depth(y0)}, {0, knee, -depth(knee)}, Z, {.17f, .014f}, charcoal);
            arm.bar({0, knee, -depth(knee)}, {0, y1, -depth(y1)}, Z, {.17f, .014f}, charcoal);
            for (float y : {mast - .14f, mast + .14f})
                for (float s : {-1.f, 1.f}) arm.box({s * .045f, y, -.2f}, {.08f, .012f, .38f}, charcoal, .001f);
        }
        // Cee purlins, seated on clips.
        for (int i = 0; i < 5; ++i) {
            float y = .3f + i * (deckLength - .6f) / 4;
            auto p = r.at({0, y, .062f});
            p.box({}, {deckWidth - .1f, .003f, .124f}, zinc, 0);
            for (float s : {-1.f, 1.f}) {
                p.box({0, .026f, s * .0605f}, {deckWidth - .1f, .052f, .003f}, zinc, 0);
                p.box({0, .0515f, s * .054f}, {deckWidth - .1f, .003f, .014f}, zinc, 0);
            }
            for (float x : {-3.f, 3.f}) p.box({x, -.012f, .0f}, {.1f, .016f, .11f}, zinc);
        }
        for (float x : {-4.4f, -1.5f, 1.5f, 4.4f}) r.bar({x, .3f, .03f}, {x, deckLength - .3f, .03f}, Z, {.03f, .004f}, zinc);
        // Composite-metal fascia returns around the deck over a dark reveal.
        float hx = deckWidth * .5f + .05f, y0 = -.05f, y1 = deckLength + .05f;
        int panels = 6;
        for (int i = 0; i < panels; ++i) {
            float w = 2 * hx / panels, x = -hx + (i + .5f) * w;
            r.box({x, y1 + .012f, .045f}, {w - .008f, .024f, .29f}, white, .004f, .06f * (i % 2));
        }
        r.box({0, y1 - .004f, .04f}, {2 * hx, .02f, .29f}, charcoal);
        r.box({0, y1 + .025f, -.072f}, {2 * hx - .02f, .008f, .026f}, green, .002f);
        r.as(lamps).box({0, y1 + .004f, -.108f}, {2 * hx - .05f, .018f, .012f}, glow, .003f);
        for (float s : {-1.f, 1.f}) {
            r.box({s * (hx + .012f), (y0 + y1) * .5f, .045f}, {.024f, y1 - y0 + .03f, .29f}, white, .004f);
            r.box({s * (hx + .025f), (y0 + y1) * .5f, -.072f}, {.008f, y1 - y0, .026f}, green, .002f);
        }
        // Box gutter along the low edge with a downspout on the mast.
        r.box({0, y0 - .07f, -.03f}, {2 * hx, .13f, .006f}, white);
        for (float y : {y0 - .005f, y0 - .135f}) r.box({0, y, .02f}, {2 * hx, .006f, .1f}, white);
        for (float s : {-1.f, 1.f}) r.box({s * hx, y0 - .07f, .02f}, {.006f, .13f, .1f}, white);
        Vec3 spout = roof().transform_point({3, y0 - .07f, -.03f});
        Vec3 lower{3, islandBack + .3f, eave - .32f};
        k.rod(spout, lower, .038f, charcoal, 20);
        k.rod(lower, {3, lower.y, kerb + .16f}, .038f, charcoal, 20);
        k.rod({3, lower.y, kerb + .17f}, {3, lower.y - .16f, kerb + .07f}, .04f, charcoal, 20);
        // Linear luminaires, their conduit and junction boxes.
        for (float y : {1.35f, 3.45f}) {
            for (float x : {-4.4f, -1.5f, 1.5f, 4.4f}) {
                r.as(lamps).box({x, y, -.032f}, {1.5f, .11f, .05f}, aluminum, .008f);
                r.as(lamps).box({x, y, -.06f}, {1.46f, .085f, .014f}, diffuser, .005f);
            }
            r.rod({-4.9f, y + .13f, -.02f}, {4.9f, y + .13f, -.02f}, .0125f, zinc, 12);
            for (float x : {-3.f, 3.f}) r.box({x + .16f, y + .13f, -.03f}, {.11f, .11f, .06f}, zinc, .004f);
        }
        k.rod({-3 + .13f, islandBack + .45f, kerb}, {-3 + .13f, islandBack + .45f, eave - .1f}, .017f, zinc, 14);
        // Lettering on the leading fascia.
        auto s = mesh("Fascia lettering", steel).in(roof() * facing({0, y1 + .0248f, .062f}));
        paint(s, {1.15f, .1f}, .006f, charcoal, -1, [&](Vec2 q) { return lettering("EV CHARGING", q * (6 / .135f)) < .52f; });

        size_t modules[4];
        for (int i = 0; i < 4; ++i) modules[i] = pvModule(i, cells, frames, laminate, aluminum, white);
        auto clamp = repeat("Mid clamp", frames, [&](Kit c) {
            c.box({0, 0, .005f}, {.034f, .05f, .004f}, aluminum, .001f);
            c.rod({0, 0, .006f}, {0, 0, .013f}, .0065f, stainless, 6);
        });
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 10; ++i) {
                Rng q(seed.child("array", j * 10 + i));
                float x = (i - 4.5f) * (moduleW + .012f), y = (j + .5f) * moduleL + j * .02f;
                float skew = q.range(-.0012f, .0012f), lift = q.range(0, .002f), tone = q.range(.93f, 1.06f);
                place(modules[q.range_int(0, 3)], roof() * Mat4::translation({x, y, .165f + lift}) * Mat4::rotation_z(skew), tone);
                if (i < 9)
                    for (float t : {-.62f, .62f}) place(clamp, roof() * Mat4::translation({x + moduleW * .5f + .006f, y + t, .167f}));
            }
    }

    void surroundings() {
        litter(growth, 150, .004f, {{-5.9f, 5.9f, islandFront, islandFront + .35f}, {-5, 5, islandFront + .1f, 3}});
        auto t = tufts(growth);
        weeds(t, "back verge", 520, {-6.4f, 6.4f, islandBack - .75f, islandBack - .03f}, 0);
        weeds(t, "kerb weeds", 26, {-6, 6, islandFront + .005f, islandFront + .02f}, 0, .2f, .55f);
        auto& h = out.terrain_hint;
        h.patch_radius = 24;
        h.slope_deg = 0;
        h.relief_amplitude = .12f;
        h.accent_radius = 0;
        h.grass_density = 1.6f;
        h.preferred_camera_dist = 17;
        h.preferred_target_z = 1.5f;
        CutoutVolume pad;
        pad.half_extents = {21, 21, 1};
        pad.blend_width = 3;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
        pad.center = {0, 9, 0};
        pad.half_extents = {20, 11.2f, 1};
        pad.blend_width = .1f;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "ev_fast_charging_station";
    out.category = "structure.road";
    out.estimated_mass_kg = 31500;
    Site s{out, seed, env, params};
    s.paving();
    s.platform();
    s.chargers();
    s.cabinet();
    if (params.get_float("canopy", 1) >= .5f) s.canopy();
    s.surroundings();
    s.finish({});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("ev_fast_charging_station", "structure.road",
                    "Four-bay DC fast charging island under a cantilevered solar canopy", generate_asset)
