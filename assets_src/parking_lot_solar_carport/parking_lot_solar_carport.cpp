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
        case '-': return "0343";
        case '0': return "103041453616050110";
        case '1': return "0516 1610";
        case '2': return "05163645440040";
        case '3': return "05163645443313 334241301001";
        case '4': return "30360242";
        case '5': return "4606033342413010";
        case '6': return "36160501103041423303";
        case '7': return "064620";
        case '8': return "13334445361605041302011030414233";
        case '9': return "4333130405163645413010";
        case 'A': return "000516364540 0343";
        case 'C': return "4536160501103041";
        case 'E': return "40000646 0333";
        case 'L': return "060040";
        case 'N': return "00064046";
        case 'R': return "00063645443303 2340";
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

    float width = clampf(params.get_float("width", 16), 10, 24);
    float height = clampf(params.get_float("height", 3.6f), 3, 5);
    static constexpr float tilt = .105f, halfRun = 4.62f, stallDepth = 5.75f;
    int columns = int(width / (moduleW + .012f));
    float deckW = columns * (moduleW + .012f);
    // Top of the module plane at the central pier line.
    float ridge = height - std::sin(tilt) * halfRun;
    int bays = int(std::round(width / 2.66f));
    float stallW = width / bays;

    PartId road = out.register_part("Parking lot asphalt", "road.asphalt");
    PartId marking = out.register_part("Stall markings", "road.marking");
    PartId stops = out.register_part("Wheel stops", "road.wheel_stop");
    PartId footing = out.register_part("Concrete pier footings", "structure.foundation");
    PartId steel = out.register_part("Cantilever steelwork", "structure.steel");
    PartId purlin = out.register_part("Zee purlins", "structure.purlin");
    PartId cells = out.register_part("Photovoltaic laminate", "energy.solar_panel");
    PartId frames = out.register_part("Module frames", "energy.solar_frame");
    PartId electric = out.register_part("Inverters and conduit", "energy.inverter");
    PartId lamps = out.register_part("LED strip luminaires", "structure.lighting");
    PartId sign = out.register_part("Clearance and safety signs", "structure.sign");
    PartId growth = out.register_part("Litter and joint weeds", "vegetation.litter");

    Mat galvanized = metal("weathered_galvanized_section", {.31f, .325f, .33f}, .3f, .52f, .62f, D::CorrugatedMetal);
    Mat aluminum = metal("anodized_aluminum", {.56f, .57f, .58f}, .53f, .32f);
    Mat stainless = metal("stainless_fastener", {.5f, .5f, .485f}, .5f, .3f);
    Mat white = enamel("module_backsheet", {.58f, .585f, .58f}, .62f, .5f, .1f);
    Mat inverter = enamel("inverter_enamel", {.53f, .535f, .52f}, .56f, .4f, .25f);
    Mat dark = enamel("heat_sink_black", {.028f, .029f, .031f}, .045f, .5f, .05f);
    Mat yellow = enamel("safety_yellow", {.64f, .38f, .022f}, .58f, .45f, .2f);
    Mat red = enamel("isolator_red", {.46f, .022f, .016f}, .5f, .4f, .3f);
    Mat diffuser = enamel("led_diffuser", {.76f, .77f, .75f}, .7f, .35f, .2f);
    Mat pier = mineral("formed_pier_concrete", {.27f, .258f, .228f}, .3f, .085f, 60);
    Mat whitePaint = register_like(B::DefaultNeutral, "road_paint", D::None, {.55f, .55f, .52f}, .57f, .7f);
    Mat yellowPaint = register_like(B::DefaultNeutral, "edge_paint", D::None, {.52f, .315f, .03f}, .5f, .7f);
    Mat laminate = register_like(B::ArchitecturalGlass, "solar_panel", D::None, {.012f, .018f, .038f}, .038f, .13f);

    static Mat4 facing(Vec3 p) { return Mat4::from_basis(-X, Z, Y, p); }
    // Module plane: x along the row, y upslope toward the high edge.
    Mat4 deck() const { return Mat4::translation({0, 0, ridge}) * Mat4::rotation_x(tilt); }
    static constexpr int frameCount = 3;
    float frameX(int i) const { return (i - 1) * width * .355f; }

    void lot() {
        float hx = width * .5f + .5f;
        auto k = mesh("Lot wearing course", road);
        slab(k, {-hx, hx, -6.1f, 6.1f}, .065f, .004f, .1f, asphalt, [](Vec3) { return .004f; },
             [&](Vec3 p, SurfaceAttrs& a) {
                 float x = (p.x + width * .5f) / stallW, u = (x - std::floor(x) - .5f) * stallW, y = std::abs(p.y);
                 float n = fbm(phase + p * 2.1f, 3);
                 float bay = hash_float(uint32_t(int(std::floor(x)) + (p.y > 0 ? 40 : 90)));
                 float oil = (.25f + .9f * bay) * smoothstep(.62f, .06f, std::hypot(u * 1.2f, (y - 2.1f) * .75f) - .75f * n);
                 oil += .28f * smoothstep(.17f, .04f, std::abs(std::abs(u) - .77f)) * smoothstep(5.6f, 1.6f, y);
                 // Water shed by the low eave keeps a silty line under the drip edge.
                 float drip = smoothstep(.34f, .04f, std::abs(p.y + halfRun * .995f + .12f * n));
                 a.moisture = .45f * damp * drip;
                 float edge = std::min(hx - std::abs(p.x), 6.1f - y);
                 Vec4 c = pavement(p, oil * smoothstep(0, .5f, edge));
                 c = mix(c, {.105f, .092f, .07f, .14f}, .5f * dirt * drip);
                 return mix(base(asphalt), c, smoothstep(0, .6f, edge));
             });
        auto m = mesh("Stall striping", marking);
        float loss = .14f + .62f * env.weathering, z = .0065f;
        auto all = [](Vec2) { return true; };
        for (int side : {-1, 1})
            for (int i = 0; i <= bays; ++i)
                paint(m.at({i * stallW - width * .5f, side * (.55f + .5f * (stallDepth - .55f)), z}), {.05f, .5f * (stallDepth - .55f)}, .0125f, whitePaint, loss, all);
        for (int side : {-1, 1}) paint(m.at({0, side * .55f, z}), {width * .5f + .05f, .05f}, .0125f, yellowPaint, loss, all);
        // Hatched keep-out strip along the pier line.
        paint(m.at({0, 0, z}), {width * .5f, .47f}, .016f, yellowPaint, loss + .04f,
              [](Vec2 q) { float s = (q.x + q.y) / .9f; return s - std::floor(s) < .13f; });
        auto stop = repeat("Precast wheel stop", stops, [&](Kit w) {
            Mat4 lay = Mat4::from_basis(Y, Z, X, {-.915f, 0, 0});
            w.in(lay).prism({{-.075f, -.004f}, {.075f, -.004f}, {.072f, .05f}, {.042f, .115f}, {-.042f, .115f}, {-.072f, .05f}}, 1.83f, concrete);
            for (float x : {-.62f, .62f}) {
                w.rod({x, 0, .1f}, {x, 0, .118f}, .019f, dark, 14);
                w.rod({x, 0, .1f}, {x, 0, .121f}, .0095f, zinc, 10);
            }
        });
        for (int side : {-1, 1})
            for (int i = 0; i < bays; ++i) {
                Rng r(seed.child("stop", i + (side > 0) * 32));
                float slip = r.range(-.05f, .05f), yaw = r.range(-.02f, .02f), tone = r.range(.82f, 1.1f), dy = r.range(-.02f, .03f);
                if (r.chance(.08f * env.age)) yaw += .11f;
                place(stop, Mat4::translation({(i + .5f) * stallW - width * .5f + slip, side * (.86f + dy), .003f}) * Mat4::rotation_z(yaw), tone);
            }
    }

    void anchor(Kit k, Vec3 p) const {
        k.box(p + Z * .004f, {.055f, .055f, .008f}, zinc, .001f);
        k.rod(p + Z * .007f, p + Z * .028f, .021f, zinc, 6);
        k.rod(p + Z * .02f, p + Z * .07f, .0125f, zinc, 12);
    }

    // Vertical colour variation on poured piers: lift lines, splash and leaching.
    void piers() {
        auto k = mesh("Cast pier shafts", footing);
        auto trim = mesh("Pier guards", footing);
        for (int i = 0; i < frameCount; ++i) {
            constexpr float r = .305f, top = .92f;
            Mesh s = geom_ops::make_cylinder(r, r, top + .85f - .012f, 72, 44, pier, footing, false);
            auto tint = [&](Vec3 p) {
                float n = fbm(phase + p * Vec3{5, 5, 2.4f}, 4), low = smoothstep(.4f, 0, p.z + .25f * n);
                float streak = smoothstep(.1f, .5f, fbm(phase + p * Vec3{11, 11, .8f}, 3)) * smoothstep(-.1f, .9f, p.z);
                float lift = smoothstep(.012f, .002f, std::abs(p.z - .46f - .012f * n));
                float scuff = smoothstep(.36f, .5f, gradient_noise(phase + p * Vec3{4, 4, 21})) * smoothstep(.28f, .45f, p.z) * smoothstep(.75f, .55f, p.z);
                float soil = saturate(dirt * (.15f + .6f * low + .45f * streak + .4f * n + .4f * lift + .5f * scuff));
                return mix(base(pier) * (1.04f + .15f * n), {.098f, .086f, .066f, .14f}, soil);
            };
            for (auto& p : s.positions) {
                p += Vec3{frameX(i), 0, -.85f};
                s.vertex_albedo.push_back(tint(p));
            }
            k.add(s);
            // Trowelled chamfer and cap.
            Mesh c;
            c.default_material = pier;
            c.default_part = footing;
            const Vec2 rings[] = {{r, top - .012f}, {r - .016f, top + .004f}, {r * .6f, top + .007f}, {0, top + .008f}};
            for (Vec2 q : rings)
                for (int j = 0; j < 72; ++j) {
                    c.positions.push_back(radial(kTwoPi * j / 72, q.x, q.y) + X * frameX(i));
                    c.vertex_albedo.push_back(tint(c.positions.back()));
                }
            for (uint32_t a = 0; a < 3; ++a)
                for (uint32_t j = 0; j < 72; ++j) {
                    uint32_t p = a * 72 + j, q = a * 72 + (j + 1) % 72;
                    c.indices.insert(c.indices.end(), {p, q, q + 72, p, q + 72, p + 72});
                }
            geom_ops::compute_tangents(c);
            k.add(c);
            // Wrapped reflective bands.
            for (float z : {.53f, .72f}) trim.at({frameX(i), 0, z}).lathe({{r, 0}, {r + .003f, .002f}, {r + .003f, .098f}, {r, .1f}}, yellow, 72);
        }
    }

    void frame() {
        auto k = mesh("Columns and tapered arms", steel);
        constexpr float foot = .95f;
        // Module 35 mm, purlin 203 mm, then the top flange of the arm.
        constexpr float armTop = -.247f;
        for (int i = 0; i < frameCount; ++i) {
            Vec3 o{frameX(i), 0, foot};
            k.box(o + Z * -.012f, {.4f, .4f, .035f}, pier, .004f);
            k.box(o + Z * .018f, {.46f, .46f, .032f}, galvanized, .003f);
            for (float a : {-1.f, 1.f})
                for (float b : {-1.f, 1.f}) anchor(k, o + Vec3{a * .175f, b * .175f, .034f});
            float knee = ridge + armTop - .46f;
            // Wide-flange column, web across the lot.
            for (float s : {-1.f, 1.f}) k.bar(o + Vec3{0, s * .143f, .034f}, {o.x, s * .143f, knee}, Y, {.255f, .018f}, galvanized);
            k.bar(o + Z * .034f, {o.x, 0, knee}, Y, {.011f, .27f}, galvanized, .0005f);
            for (float s : {-1.f, 1.f})
                for (float t : {-1.f, 1.f})
                    k.in(Mat4::from_basis(Y * t, Z, X * t, {o.x - t * .006f + s * .0f, t * .15f, foot + .034f})).prism({{0, 0}, {.07f, 0}, {0, .16f}}, .012f, galvanized);
            k.box({o.x, 0, knee + .012f}, {.3f, .42f, .024f}, galvanized);
            auto a = k.in(deck() * Mat4::translation({o.x, 0, armTop}));
            float end = halfRun - .12f;
            for (float s : {-1.f, 1.f}) {
                // Haunched web and flanges, deepest at the column.
                auto side = a.in(Mat4::from_basis(Y * s, Z, X * s, {-.005f * s, 0, 0}));
                side.prism({{0, -.44f}, {.24f, -.44f}, {end, -.17f}, {end, -.008f}, {0, -.008f}}, .01f, galvanized);
                a.bar({0, 0, -.44f}, {0, s * .245f, -.44f}, Z, {.2f, .016f}, galvanized);
                a.bar({0, s * .24f, -.44f}, {0, s * end, -.17f}, Z, {.2f, .016f}, galvanized);
                a.box({0, s * end, -.09f}, {.2f, .012f, .18f}, galvanized);
                for (float y : {.13f, 1.6f, 3.1f}) {
                    float d = y < .24f ? .43f : lerpf(.44f, .17f, (y - .24f) / (end - .24f));
                    for (float t : {-1.f, 1.f}) a.box({t * .05f, s * y, -.5f * d - .004f}, {.088f, .01f, d - .022f}, galvanized, .0008f);
                }
                // Bolted splice in the outer arm.
                float y = 2.35f, d = lerpf(.44f, .17f, (y - .24f) / (end - .24f));
                a.box({0, s * y, -.5f * d}, {.012f + .014f, .34f, d * .62f}, galvanized, .001f);
                for (float u : {-.12f, -.045f, .045f, .12f})
                    for (float v : {-.2f, .2f}) a.rod({-.024f, s * y + u, (-.5f + v) * d}, {.024f, s * y + u, (-.5f + v) * d}, .0135f, zinc, 6);
            }
            a.box({0, 0, -.004f}, {.2f, 2 * end, .016f}, galvanized);
        }
        // Tube struts brace the arms against wind along the row.
        for (float y : {-2.6f, 2.6f})
            for (int i = 0; i + 1 < frameCount; ++i) {
                auto d = k.in(deck());
                d.rod({frameX(i), y, armTop - .13f}, {frameX(i + 1), y, armTop - .13f}, .038f, galvanized, 20);
            }
    }

    void purlins() {
        auto k = mesh("Zee purlins and sag rods", purlin).in(deck());
        float hx = deckW * .5f + .06f;
        constexpr float h = .2f, mid = -.143f;
        std::vector<float> rows;
        for (int j = 0; j < 4; ++j)
            for (float t : {-.62f, .62f}) rows.push_back((j - 1.5f) * (moduleL + .02f) + t);
        for (float y : rows) {
            k.box({0, y, mid}, {2 * hx, .0028f, h}, galvanized, 0);
            for (float s : {-1.f, 1.f}) {
                k.box({0, y + s * .032f, mid + s * (h * .5f - .0014f)}, {2 * hx, .066f, .0028f}, galvanized, 0);
                k.in(Mat4::translation({0, y + s * .069f, mid + s * (h * .5f - .009f)}) * Mat4::rotation_x(-.85f)).box({}, {2 * hx, .002f, .021f}, galvanized, 0);
            }
            for (int i = 0; i < frameCount; ++i) {
                k.box({frameX(i), y - .008f, mid - .01f}, {.12f, .01f, .17f}, galvanized, .001f);
                for (float x : {-.035f, .035f})
                    for (float z : {-.05f, .035f}) k.rod({frameX(i) + x, y - .025f, mid + z}, {frameX(i) + x, y + .02f, mid + z}, .0095f, zinc, 6);
            }
        }
        for (float x : {-.5f, -.18f, .18f, .5f})
            k.rod({x * deckW * .94f, rows.front(), mid + .04f}, {x * deckW * .94f, rows.back(), mid + .04f}, .008f, zinc, 8);
        // Eave trim and gutter along the low side.
        float low = -2 * (moduleL + .02f);
        k.box({0, -low + .022f, -.05f}, {2 * hx, .006f, .16f}, aluminum, .001f);
        k.box({0, low - .025f, -.07f}, {2 * hx, .005f, .12f}, aluminum, .001f);
        k.box({0, low - .09f, -.128f}, {2 * hx, .13f, .005f}, aluminum, .001f);
        k.box({0, low - .153f, -.08f}, {2 * hx, .005f, .1f}, aluminum, .001f);
        for (float s : {-1.f, 1.f}) k.box({s * hx, low - .09f, -.08f}, {.005f, .13f, .1f}, aluminum, .001f);
        for (int i = -6; i <= 6; ++i) k.box({i * hx / 6.2f, low - .09f, -.031f}, {.025f, .134f, .003f}, aluminum, .0005f);
        // The downspout follows the underside of the end arm to its column.
        auto d = mesh("Downspout", steel);
        float x = frameX(0) - .19f;
        std::vector<Vec3> p{deck().transform_point({x, low - .09f, -.13f}), deck().transform_point({x, low + .1f, -.42f}),
                            deck().transform_point({x, -.33f, -.74f}), {x, -.33f, 1.9f}, {x, -.33f, .14f}, {x, -.47f, .05f}};
        for (size_t i = 1; i < p.size(); ++i) {
            d.rod(p[i - 1], p[i], .038f, galvanized, 20);
            if (i + 1 < p.size()) d.rod(p[i] - normalize(p[i] - p[i - 1]) * .05f, p[i] + normalize(p[i + 1] - p[i]) * .05f, .044f, galvanized, 20);
        }
        for (float z : {1.15f, 1.8f}) d.box({x + .1f, -.33f, z}, {.2f, .1f, .03f}, galvanized);
    }

    void array() {
        size_t modules[4];
        for (int i = 0; i < 4; ++i) modules[i] = pvModule(i, cells, frames, laminate, aluminum, white);
        auto clamp = repeat("Mid clamp", frames, [&](Kit c) {
            c.box({0, 0, .005f}, {.036f, .05f, .004f}, aluminum, .001f);
            c.rod({0, 0, .006f}, {0, 0, .013f}, .0065f, stainless, 6);
        });
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < columns; ++i) {
                Rng r(seed.child("array", j * 64 + i));
                float x = (i - .5f * (columns - 1)) * (moduleW + .012f), y = (j - 1.5f) * (moduleL + .02f);
                float skew = r.range(-.0014f, .0014f), lift = r.range(0, .0025f), nod = r.range(-.0015f, .0015f), tone = r.range(.88f, 1.1f);
                int pick = r.range_int(0, 3);
                if (r.chance(.12f * env.wind_damage)) continue;
                place(modules[pick], deck() * Mat4::translation({x, y, lift}) * Mat4::rotation_z(skew) * Mat4::rotation_x(nod), tone);
                if (i + 1 < columns)
                    for (float t : {-.62f, .62f}) place(clamp, deck() * Mat4::translation({x + moduleW * .5f + .006f, y + t, .002f}));
            }
    }

    void services() {
        auto k = mesh("String inverters, raceways and disconnects", electric);
        auto d = k.in(deck());
        // Raceways run beside the pier line and drop at the middle column.
        for (float y : {-.42f, -.5f}) {
            d.rod({-deckW * .46f, y, -.262f}, {deckW * .46f, y, -.262f}, .0165f, zinc, 14);
            for (int i = -5; i <= 5; ++i) d.box({i * deckW * .083f, y, -.262f}, {.05f, .044f, .044f}, zinc, .004f);
        }
        for (int i = 0; i < frameCount; ++i) d.box({frameX(i) + .24f, -.46f, -.29f}, {.2f, .22f, .1f}, zinc, .005f);
        for (int i : {0, 1}) {
            float x = frameX(i * 2), face = .2f;
            for (float z : {1.45f, 2.05f}) k.box({x, .175f, z}, {.62f, .04f, .041f}, zinc);
            Vec3 c{x, face + .13f, 1.76f};
            k.box(c, {.56f, .21f, .74f}, inverter, .022f);
            k.box(c + Vec3{0, .108f, .14f}, {.42f, .01f, .32f}, inverter, .004f, .3f);
            k.box(c + Vec3{0, .114f, .2f}, {.13f, .004f, .055f}, dark, .001f);
            k.rod(c + Vec3{.12f, .1f, .2f}, c + Vec3{.12f, .116f, .2f}, .009f, yellow, 12);
            for (int f = 0; f < 15; ++f) k.box(c + Vec3{-.24f + f * .0343f, -.115f, 0}, {.005f, .05f, .66f}, dark, .001f);
            k.box(c + Vec3{0, .01f, -.4f}, {.44f, .15f, .09f}, dark, .008f);
            for (int g = 0; g < 5; ++g) k.rod(c + Vec3{-.16f + g * .08f, .02f, -.44f}, c + Vec3{-.16f + g * .08f, .02f, -.5f}, .014f, dark, 14);
            Vec3 b = c + Vec3{.42f, -.04f, -.05f};
            k.box(b, {.19f, .13f, .3f}, inverter, .008f);
            k.box(b + Vec3{0, .07f, .03f}, {.08f, .01f, .11f}, yellow, .003f);
            k.box(b + Vec3{0, .085f, .03f}, {.022f, .035f, .09f}, red, .006f);
            k.rod(c + Vec3{.16f, .02f, -.42f}, c + Vec3{.42f, -.02f, -.42f}, .0165f, zinc, 14);
            k.rod(b - Z * .14f, {b.x, b.y, .4f}, .0165f, zinc, 14);
            k.rod({b.x, b.y, .4f}, {b.x - .24f, .3f, .2f}, .0165f, zinc, 14);
            k.rod({b.x - .24f, .3f, .2f}, {b.x - .24f, .3f, -.3f}, .0165f, zinc, 14);
        }
        auto& strings = line("PV string leads", electric, dark);
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i + 1 < columns; ++i) {
                Rng r(seed.child("string", j * 64 + i));
                float x = (i - .5f * (columns - 1)) * (moduleW + .012f), y = (j - 1.5f) * (moduleL + .02f) + .02f, sag = r.range(.05f, .13f);
                auto at = [&](float u, float z) { return deck().transform_point({x + u, y, z}); };
                route(strings, .0035f, {at(.36f, -.03f), at(.5f, -.04f - sag * .7f), at(.63f, -.04f - sag), at(.72f, -.04f - sag * .5f), at(.786f, -.03f)});
            }
        // Luminaires hang in two continuous rows under the purlins.
        auto l = mesh("Vapour-tight LED strips", lamps).in(deck());
        for (float y : {-2.95f, 2.95f}) {
            int n = std::max(3, int(width / 2.6f));
            for (int i = 0; i < n; ++i) {
                float x = ((i + .5f) / n - .5f) * deckW * .95f;
                l.box({x, y, -.285f}, {1.52f, .1f, .045f}, aluminum, .012f);
                l.box({x, y, -.315f}, {1.48f, .082f, .035f}, diffuser, .014f);
                for (float s : {-1.f, 1.f}) l.box({x + s * .74f, y, -.3f}, {.05f, .104f, .062f}, inverter, .01f);
                for (float s : {-.5f, .5f}) l.rod({x + s, y, -.27f}, {x + s, y, -.24f}, .006f, zinc, 8);
            }
            l.rod({-deckW * .47f, y + .1f, -.262f}, {deckW * .47f, y + .1f, -.262f}, .0125f, zinc, 12);
        }
        // Clearance bar and number plate on the high edge.
        auto s = mesh("Sign plates", sign);
        auto high = deck();
        Vec3 p = high.transform_point({frameX(1), 2 * (moduleL + .02f) + .035f, -.17f});
        s.box(p, {1.5f, .006f, .2f}, yellow, .001f);
        auto t = mesh("Sign legends", sign).in(facing(p + Y * .0042f));
        float clear = (high.transform_point({0, -halfRun, -.38f}).z);
        int feet = int(clear / .3048f), inches = int((clear / .3048f - feet) * 12);
        std::string text = "CLEARANCE " + std::to_string(feet) + "-" + std::to_string(inches);
        paint(t, {.72f, .075f}, .005f, dark, -1, [&](Vec2 q) { return lettering(text, q * (6 / .105f)) < .5f; });
    }

    void surroundings() {
        float hx = width * .5f;
        litter(growth, 220, .004f, {{-hx, hx, -.2f, .2f}, {-hx, hx, .72f, .95f}, {-hx, hx, -.96f, -.72f}, {-hx, hx, -5, 5}});
        auto t = tufts(growth);
        for (int i = 0; i < frameCount; ++i) {
            float x = frameX(i);
            weeds(t, "pier weeds", 14, {x - .34f, x + .34f, -.35f, -.3f}, 0, .2f, .7f);
            weeds(t, "pier weeds north", 9, {x - .34f, x + .34f, .3f, .35f}, 0, .2f, .6f);
        }
        auto& h = out.terrain_hint;
        h.patch_radius = 34;
        h.slope_deg = 0;
        h.relief_amplitude = .15f;
        h.accent_radius = 0;
        h.grass_density = .8f;
        h.preferred_camera_dist = 22;
        h.preferred_target_z = 1.9f;
        CutoutVolume pad;
        pad.half_extents = {hx + 14, 21, 1};
        pad.blend_width = 4;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "parking_lot_solar_carport";
    out.category = "structure.energy";
    Site s{out, seed, env, params};
    out.estimated_mass_kg = 640 * s.width + 5200;
    s.lot();
    s.piers();
    s.frame();
    s.purlins();
    s.array();
    s.services();
    s.surroundings();
    s.finish({});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("parking_lot_solar_carport", "structure.energy",
                    "Dual-row cantilevered steel carport with a tilted photovoltaic deck", generate_asset)
