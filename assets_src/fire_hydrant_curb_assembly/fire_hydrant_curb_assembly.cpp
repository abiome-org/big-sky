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
    bool holds(Vec3 p, float pad = 0) const {
        return p.x > x0 - pad && p.x < x1 + pad && p.y > y0 - pad && p.y < y1 + pad;
    }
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

    // Single-stroke characters on a 4 by 6 grid; each digit pair is a point.
    static const char* strokes(char c) {
        switch (c) {
        case 'A': return "000516364540 0343";
        case 'E': return "40000646 0333";
        case 'G': return "45361605011030414323";
        case 'I': return "0006";
        case 'K': return "0006 460340";
        case 'N': return "00064046";
        case 'O': return "103041453616050110";
        case 'P': return "00063645443303";
        case 'R': return "00063645443303 2340";
        case 'T': return "0646 2026";
        case 'W': return "0610243046";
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

    // The road surface is z = 0; the walk stands one kerb reveal above it.
    static constexpr float walk = .15f, kerbBack = .62f, kerbFace = .8f;
    float reach = params.get_float("context", 1) >= .5f ? 7.5f : 1.5f;
    Rect drain{.42f, 1.16f, kerbFace + .03f, kerbFace + .45f};

    PartId road = out.register_part("Storm gutter asphalt", "road.asphalt");
    PartId paving = out.register_part("Concrete sidewalk", "road.sidewalk");
    PartId kerb = out.register_part("Granite kerb", "road.curb");
    PartId hydrant = out.register_part("Hydrant castings", "utility.hydrant");
    PartId nozzle = out.register_part("Hose caps and operating nut", "utility.hydrant_cap");
    PartId chain = out.register_part("Cap chains", "utility.hydrant_chain");
    PartId post = out.register_part("Galvanized sign post", "structure.sign_post");
    PartId plate = out.register_part("No-parking sign", "structure.sign");
    PartId castings = out.register_part("Drain grate and valve cover", "utility.manhole");
    PartId growth = out.register_part("Joint weeds and litter", "vegetation.litter");

    Mat red = coating("hydrant_red", {.29f, .015f, .009f}, .34f);
    Mat yellow = coating("hydrant_yellow", {.56f, .31f, .02f}, .55f);
    Mat iron = metal("handled_cast_iron", {.085f, .07f, .058f}, .12f, .58f, .35f, D::RustedMetal);
    Mat steel = metal("galvanized_chain", {.27f, .265f, .25f}, .27f, .5f, .75f);
    Mat aluminum = metal("sign_aluminum", {.5f, .51f, .515f}, .48f, .4f);
    Mat white = enamel("retroreflective_white", {.6f, .61f, .59f}, .62f, .33f, .35f);
    Mat signRed = enamel("sign_red", {.33f, .012f, .01f}, .5f, .33f, .35f);
    Mat black = enamel("hole_black", {.012f, .012f, .012f}, .02f, .8f, 0);
    Mat granite = mineral("split_granite", {.255f, .248f, .236f}, .28f, .17f, 48, .78f);

    Mat coating(const char* name, Vec3 rgb, float nir) {
        auto m = tuned(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = .37f;
        m.roughness_variation = .45f;
        m.coat_weight = .22f;
        m.moisture_darkening = .1f;
        m.weathering_tint = {.105f, .05f, .024f};
        m.micro_detail = D::RustedMetal;
        m.bump_strength = .022f;
        m.bump_scale = 70;
        m.density_kg_m3 = 7200;
        return out.custom_materials.register_material(m);
    }

    // Splits long profile spans so chips and runs can be coloured per vertex.
    static std::vector<Vec2> fine(const std::vector<Vec2>& p, float step = .005f) {
        std::vector<Vec2> q{p[0]};
        for (size_t i = 1; i < p.size(); ++i) {
            int n = std::max(1, int(std::ceil(length(p[i] - p[i - 1]) / step)));
            for (int k = 1; k <= n; ++k) q.push_back(p[i - 1] + (p[i] - p[i - 1]) * (float(k) / n));
        }
        return q;
    }

    // Paint fails on arrises, wrench flats and where water stands; rust then
    // runs down the coating below each break.
    void patina(Mesh& m, Vec3 origin) const {
        std::vector<Mat> material(m.positions.size());
        for (size_t t = 0; t < m.triangle_count(); ++t)
            for (int e = 0; e < 3; ++e) material[m.indices[3 * t + e]] = m.face_materials[t];
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i] - origin, q = phase + p;
            Vec4 c = base(material[i]);
            float n = .7f * fbm(q * 19, 4) + .42f * gradient_noise(q * 74);
            // Flange rims and the splash zone lose their coating first.
            float r = std::hypot(p.x, p.y);
            float rim = smoothstep(.126f, .145f, r) * (p.z < .1f || (p.z > .59f && p.z < .66f));
            float splash = smoothstep(.16f, .02f, p.z), top = smoothstep(.55f, .95f, m.normals[i].z);
            float loss = dirt * (.31f + .3f * rim + .28f * splash + .1f * top);
            float chip = smoothstep(.50f - loss, .53f - loss, n);
            float halo = smoothstep(.41f - loss, .50f - loss, n) * (1 - chip);
            float run = smoothstep(.1f, .5f, fbm(phase + Vec3{p.x * 34, p.y * 34, p.z * 2.6f}, 3)) * (.35f + .65f * smoothstep(.62f, .3f, p.z));
            float broad = fbm(q * 5, 3);
            if (material[i] == red || material[i] == yellow) {
                Vec3 chalk = lerp(c.xyz(), Vec3(luminance(c.xyz()) * .6f + .17f), dirt * (.05f + .2f * top + .14f * broad));
                c = {chalk * (1 + .22f * broad), c.w};
                c = mix(c, material[i] == red ? Vec4{.40f, .25f, .05f, .45f} : Vec4{.23f, .03f, .018f, .3f}, .75f * halo);
                c = mix(c, {.13f, .052f, .02f, .16f}, saturate(dirt * .8f * run));
                c = mix(c, {.085f, .072f, .055f, .12f}, saturate(dirt * .7f * splash));
                c = mix(c, Vec4(lerp(Vec3{.075f, .032f, .016f}, {.17f, .07f, .025f}, saturate(.5f + broad + n)), .14f), chip);
                m.attrs[i].wear = .7f * chip;
            } else c = mix(c, {.13f, .055f, .024f, .15f}, saturate(dirt * (.45f + broad)));
            m.vertex_albedo.push_back(c);
        }
    }

    void barrel() {
        auto root = mesh("Dry-barrel hydrant", hydrant).at({0, 0, walk});
        auto k = root;
        k.lathe({{.094f, -.45f}, {.094f, -.01f}}, red, 144);
        k.lathe(fine({{.094f, -.01f}, {.094f, .02f}, {.1f, .032f}, {.118f, .04f}, {.139f, .043f}, {.142f, .046f}, {.142f, .062f}, {.139f, .065f}, {.11f, .066f}}), red, 144);
        k.lathe({{.128f, .064f}, {.128f, .07f}}, black, 80);
        k.lathe(fine({{.11f, .069f}, {.139f, .07f}, {.142f, .073f}, {.142f, .089f}, {.139f, .092f}, {.12f, .095f}, {.108f, .104f}, {.1f, .122f}, {.0965f, .15f},
                      {.0955f, .285f}, {.099f, .29f}, {.102f, .296f}, {.099f, .302f}, {.0955f, .307f}, {.0958f, .34f}, {.1f, .368f}, {.111f, .39f}, {.119f, .408f}, {.121f, .43f},
                      {.121f, .535f}, {.118f, .556f}, {.111f, .572f}, {.113f, .584f}, {.13f, .59f}, {.146f, .593f}, {.149f, .597f}, {.149f, .611f}, {.146f, .614f}, {.12f, .615f}}), red, 160);
        k.lathe({{.137f, .613f}, {.137f, .62f}}, black, 80);
        // Bonnet: bolted flange, ribbed dome and stuffing-box boss.
        k.lathe(fine({{.12f, .619f}, {.146f, .62f}, {.149f, .623f}, {.149f, .636f}, {.146f, .64f}, {.126f, .643f}, {.121f, .652f}, {.119f, .672f}, {.111f, .7f}, {.096f, .727f},
                      {.076f, .748f}, {.057f, .76f}, {.05f, .768f}, {.049f, .786f}, {.045f, .79f}, {.03f, .791f}}), yellow, 160);
        for (int i = 0; i < 8; ++i) {
            // Pressed ribs follow the dome.
            auto rib = k.in(Mat4::rotation_z((i + .5f) * kPi / 4));
            const Vec2 arc[] = {{.119f, .655f}, {.117f, .68f}, {.107f, .708f}, {.09f, .733f}, {.066f, .754f}};
            for (int j = 0; j < 4; ++j) {
                Vec3 a{arc[j].x, 0, arc[j].y}, b{arc[j + 1].x, 0, arc[j + 1].y};
                Vec3 d = normalize(b - a) * .002f;
                rib.rod(a - d, b + d, .0052f, yellow, 12);
            }
        }
        for (int i = 0; i < 8; ++i) {
            Rng r(seed.child("flange bolt", i));
            for (int level = 0; level < 2; ++level) {
                float a = (i + .5f * level) * kPi / 4, twist = r.uniform() * kPi, z0 = level ? .593f : .043f, z1 = level ? .64f : .092f;
                Mat paint = level && r.chance(.6f) ? yellow : r.chance(.35f + .4f * env.weathering) ? iron : red;
                auto b = k.in(Mat4::translation(radial(a, .131f)) * Mat4::rotation_z(twist));
                b.rod({0, 0, z1 - .001f}, {0, 0, z1 + .002f}, .0135f, paint, 20);
                b.rod({0, 0, z1 + .002f}, {0, 0, z1 + .0125f}, .0115f, paint, 6);
                b.rod({0, 0, z1 + .012f}, {0, 0, z1 + .019f}, .0062f, iron, 12);
                b.rod({0, 0, z0 - .011f}, {0, 0, z0}, .0115f, paint, 6);
            }
        }
        // Pentagonal operating nut inside its weather shield.
        auto n = k.as(nozzle);
        n.lathe(fine({{.036f, .787f}, {.037f, .803f}, {.034f, .81f}, {.026f, .813f}, {.018f, .814f}}), yellow, 60);
        std::vector<Vec2> five;
        for (int i = 0; i < 5; ++i) {
            Vec3 v = radial(i * kTwoPi / 5 + .3f, .0205f);
            five.push_back({v.x, v.y});
        }
        n.at({0, 0, .81f}).prism(five, .037f, iron);
        n.at({0, 0, .847f}).lathe({{.0165f, 0}, {.013f, .003f}, {0, .0042f}}, iron, 20);
        // Raised maker's band without lettering, and an arrow for the opening direction.
        for (int i = -5; i <= 5; ++i) k.in(Mat4::rotation_z(kHalfPi + i * .07f)).box({.0985f, 0, .235f}, {.005f, .0068f, .03f}, red, .002f);

        outlet(k, X, .5f, .062f, .047f);
        outlet(k, -X, .5f, .062f, .047f);
        outlet(k, Y, .478f, .088f, .07f);
        patina(*(&root.m), {0, 0, walk});
        chains();
    }

    // Threaded nozzle and cap turned about a horizontal axis.
    void outlet(Kit k, Vec3 axis, float z, float boss, float cap) const {
        Mat4 f = Mat4::from_basis(cross(Z, axis), Z, axis, Z * z);
        auto o = k.in(f);
        o.lathe(fine({{boss + .008f, .095f}, {boss, .112f}, {boss - .003f, .126f}, {boss + .004f, .13f}, {boss + .004f, .139f}, {cap, .1395f}}), red, 80);
        auto c = o.as(nozzle);
        float r = cap + .004f, d = cap > .06f ? .046f : .04f;
        c.lathe(fine({{r, .1405f}, {r + .0035f, .143f}, {r + .0035f, .152f}, {r, .156f}, {r - .002f, .14f + d}, {r - .008f, .147f + d}, {r * .6f, .152f + d}, {.024f, .155f + d}, {.02f, .158f + d}}, .004f), yellow, 96);
        int lugs = cap > .06f ? 10 : 8;
        for (int i = 0; i < lugs; ++i) c.in(Mat4::rotation_z(i * kTwoPi / lugs)).box({r + .001f, 0, .165f}, {.008f, .011f, .026f}, yellow, .003f);
        std::vector<Vec2> five;
        for (int i = 0; i < 5; ++i) {
            Vec3 v = radial(i * kTwoPi / 5 + .7f, .0185f);
            five.push_back({v.x, v.y});
        }
        c.at({0, 0, .153f + d}).prism(five, .031f, yellow);
        // Chain collar behind the nut and its fixed eye on the barrel.
        c.pipe({0, 0, .1555f + d}, {0, 0, .159f + d}, .021f, .0255f, iron, 28);
        o.box({-.055f, -boss - .035f, .099f}, {.016f, .016f, .02f}, red, .004f);
    }

    void chains() {
        Prototype p;
        p.name = "Welded chain link";
        CurveSet c;
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = steel;
        c.part = chain;
        std::vector<Vec3> loop;
        for (int i = 0; i < 15; ++i) {
            float a = kTwoPi * i / 12;
            loop.push_back({.0066f * std::cos(a), 0, .0066f * std::sin(a) + .0062f * std::clamp(std::sin(a) * 3, -1.f, 1.f)});
        }
        c.add_strand(loop, std::vector<float>(loop.size(), .0019f));
        p.curves.push_back(std::move(c));
        auto link = repeat(std::move(p));
        struct Run {
            Vec3 a, b;
            float sag;
        };
        const Run runs[] = {{{.2f, .005f, .4775f}, {.108f, -.055f, .403f}, .075f}, {{-.2f, .005f, .4775f}, {-.108f, .055f, .403f}, .085f}, {{.004f, .206f, .4555f}, {.055f, .108f, .355f}, .09f}};
        for (auto& r : runs) {
            auto at = [&](float t) { return lerp(r.a, r.b, t) - Z * (4 * r.sag * t * (1 - t)) + Z * walk; };
            constexpr float pitch = .0205f;
            Vec3 last = at(0);
            int count = 0;
            for (int i = 1; i <= 600; ++i) {
                Vec3 q = at(i / 600.f);
                if (length(q - last) < pitch) continue;
                Vec3 d = normalize(q - last), side = normalize(cross(d, Vec3{.31f, .2f, .11f}));
                float roll = (count % 2) * kHalfPi + .3f * std::sin(count * 1.9f);
                Rng tint(seed.child("link", count));
                float tone = tint.range(.45f, 1.05f);
                place(link, Mat4::from_basis(side, cross(d, side), d, (q + last) * .5f) * Mat4::rotation_z(roll), tone);
                last = q;
                ++count;
            }
        }
    }

    void ground() {
        auto k = mesh("Gutter wearing course", road);
        auto lay = [&](Rect r) {
            slab(k, r, .042f, .0006f, .09f, asphalt, [&](Vec3 p) { return .004f + .0012f * gradient_noise(phase + p * 4) * smoothstep(.05f, .2f, p.y - kerbFace); },
                 [&](Vec3 p, SurfaceAttrs& a) {
                     float n = fbm(phase + p * 2.4f, 4), f = fbm(phase + p * 11, 3);
                     float gutter = smoothstep(.5f, .02f, p.y - kerbFace + .22f * n);
                     float silt = gutter * smoothstep(-.22f, .3f, n + .4f * f);
                     a.moisture = saturate(damp * (1.1f * smoothstep(.2f, 0, p.y - kerbFace + .1f * n) + .4f * smoothstep(.25f, 0, std::abs(p.x - .79f)) * gutter));
                     float edge = std::min(2.9f - p.y, reach + .8f - std::abs(p.x));
                     Vec4 c = mix(pavement(p, .35f * gutter), {.098f, .083f, .06f, .13f}, .75f * dirt * silt);
                     return mix(base(asphalt), c, smoothstep(0, .5f, edge));
                 });
        };
        float hx = reach + .8f;
        lay({-hx, drain.x0, kerbFace, 2.9f});
        lay({drain.x1, hx, kerbFace, 2.9f});
        lay({drain.x0, drain.x1, drain.y1, 2.9f});
        lay({drain.x0, drain.x1, kerbFace, drain.y0});

        auto g = mesh("Granite kerb stones", kerb);
        Rng cut(seed.child("stones"));
        float x = -reach;
        while (x < reach - .01f) {
            float w = std::min(cut.range(1.35f, 1.95f), reach - x), tone = cut.range(.82f, 1.14f), dz = cut.range(-.004f, .003f), warm = cut.range(-.03f, .03f);
            if (reach - x - w < .5f) w = reach - x;
            Rect r{x + .003f, x + w - .003f, kerbBack, kerbFace};
            slab(g, r, std::abs(x + .5f * w) < 2.6f ? .0135f : .036f, .013f, .3f, granite,
                 [&](Vec3 p) { return walk + dz + .0016f * gradient_noise(phase + p * 13); },
                 [&](Vec3 p, SurfaceAttrs& a) {
                     Vec3 q = phase + p;
                     float n = fbm(q * 7, 4), grit = gradient_noise(q * 62) + .5f * gradient_noise(q * 130);
                     Vec4 c = base(granite) * (tone * (1 + .16f * n));
                     c.x *= 1 + warm;
                     c.z *= 1 - warm;
                     float low = smoothstep(.11f, .0f, p.z + .03f * n);
                     c = mix(c, {.07f, .062f, .047f, .11f}, saturate(dirt * (.25f + .5f * n + .8f * low)));
                     // Brushed no-parking red, rubbed off by tyres along the arris.
                     float inside = std::min(p.x + 1.62f + .02f * grit, 1.93f - p.x + .02f * grit);
                     float arris = smoothstep(.035f, .0f, std::abs(p.y - kerbFace) + std::abs(p.z - walk));
                     float hold = .53f - .5f * dirt * (.55f + .75f * arris + .5f * low) - .75f * n - .33f * grit;
                     float red = smoothstep(0, .008f, inside) * smoothstep(-.03f, .04f, hold) * smoothstep(-.01f, .012f, p.z);
                     c = mix(c, mix({.29f, .016f, .011f, .34f}, {.16f, .075f, .055f, .2f}, saturate(dirt * (.4f + n))), red);
                     a.moisture = .5f * damp * low;
                     return c;
                 }, 7);
            x += w;
        }

        auto s = mesh("Sidewalk slabs", paving);
        constexpr float module = 1.5f;
        int half = int(std::ceil(reach / module));
        for (int j = 0; j < (reach > 2 ? 2 : 1); ++j)
            for (int i = -half; i < half; ++i) {
                Rng r(seed.child("walk", (i + 20) * 4 + j));
                float tone = r.range(.86f, 1.1f), dz = r.range(-.005f, .001f), tx = r.range(-.0015f, .0015f);
                float shift = -.75f;
                Rect q{i * module + shift + .003f, (i + 1) * module + shift - .003f, -.88f - (j ? module : 0) + .003f, j ? -.883f : kerbBack - .006f};
                bool mine = q.holds({0, 0, 0});
                slab(s, q, mine ? .02f : q.holds({0, -.3f, 0}, 1.1f) ? .034f : .07f, .007f, .13f, concrete,
                     [&](Vec3 p) { return walk + dz + tx * (p.x - q.x0) + .0014f * gradient_noise(phase + p * 6); },
                     [&](Vec3 p, SurfaceAttrs& a) {
                         float edge = std::min({p.x - q.x0, q.x1 - p.x, p.y - q.y0, q.y1 - p.y});
                         Vec4 c = walkway(p, tone, edge);
                         // Rust weeps from the barrel and follows the fall to the kerb.
                         float d = std::hypot(p.x, p.y), n = fbm(phase + p * 8, 4);
                         float weep = smoothstep(.36f, .14f, d + .1f * n) + .75f * smoothstep(.15f, .02f, std::abs(p.x - .03f + .13f * n)) * smoothstep(.62f, .1f, p.y) * (p.y > 0);
                         a.moisture = .4f * damp * smoothstep(.3f, .1f, d);
                         return mix(c, {.165f, .083f, .038f, .2f}, saturate(.62f * dirt * weep));
                     });
            }
        // A hand-trowelled grout ring closes the core around the barrel.
        Mesh ring;
        ring.default_material = concrete;
        ring.default_part = paving;
        const Vec2 rings[] = {{.09f, .012f}, {.13f, .013f}, {.17f, .012f}, {.2f, .008f}, {.215f, -.004f}};
        for (Vec2 q : rings)
            for (int j = 0; j < 96; ++j) {
                float a = kTwoPi * j / 96, n = gradient_noise(phase + radial(a, 2.4f));
                Vec3 p = radial(a, q.x * (1 + .09f * n), walk + q.y);
                ring.positions.push_back(p);
                ring.vertex_albedo.push_back(mix(walkway(p, .88f, 1), {.13f, .066f, .034f, .17f}, saturate(dirt * (.75f * smoothstep(.2f, .1f, q.x) + .5f * n))));
            }
        for (uint32_t i = 0; i < 4; ++i)
            for (uint32_t j = 0; j < 96; ++j) {
                uint32_t a = i * 96 + j, b = i * 96 + (j + 1) % 96;
                ring.indices.insert(ring.indices.end(), {b, a, a + 96, b, a + 96, b + 96});
            }
        geom_ops::compute_tangents(ring);
        s.add(ring);
    }

    void ironwork() {
        auto k = mesh("Catch-basin frame and grate", castings);
        Vec3 c{(drain.x0 + drain.x1) * .5f, (drain.y0 + drain.y1) * .5f, 0};
        float w = drain.x1 - drain.x0, d = drain.y1 - drain.y0;
        auto g = k.at(c);
        for (float s : {-1.f, 1.f}) {
            g.box({0, s * (d * .5f - .018f), -.05f}, {w, .036f, .11f}, iron, .005f);
            g.box({s * (w * .5f - .018f), 0, -.05f}, {.036f, d - .07f, .11f}, iron, .005f);
            // Brick chamber below the frame, open to a dark sump.
            g.box({0, s * (d * .5f + .02f), -.5f}, {w + .1f, .05f, .8f}, black, 0);
            g.box({s * (w * .5f + .02f), 0, -.5f}, {.05f, d + .1f, .8f}, black, 0);
        }
        g.box({0, 0, -.72f}, {w, d, .03f}, black, 0);
        int bars = 15;
        for (int i = 0; i < bars; ++i) g.box({((i + .5f) / bars - .5f) * (w - .076f), 0, -.022f}, {.021f, d - .066f, .042f}, iron, .004f);
        for (float y : {-.33f, 0.f, .33f}) g.box({0, y * (d - .08f), -.026f}, {w - .07f, .02f, .036f}, iron, .003f);

        // Cast valve box cover set flush in the walk.
        auto v = k.at({.52f, -.38f, walk + .001f});
        v.lathe({{.1f, -.05f}, {.1f, .002f}, {.097f, .004f}, {.081f, .004f}, {.08f, -.004f}}, iron, 64);
        v.lathe({{.078f, -.02f}, {.078f, .003f}, {.075f, .0045f}, {0, .0045f}}, iron, 64);
        for (int i = 0; i < 28; ++i) v.in(Mat4::rotation_z(i * kTwoPi / 28)).box({.068f, 0, .0055f}, {.009f, .005f, .003f}, iron, .001f);
        for (float s : {-1.f, 1.f}) v.box({s * .045f, 0, .0044f}, {.018f, .007f, .002f}, black, 0);
        auto legend = mesh("Valve cover legend", castings).in(Mat4::translation({.52f, -.36f, walk + .0072f}) * Mat4::rotation_z(kPi));
        paint(legend, {.045f, .012f}, .0011f, steel, -1, [&](Vec2 q) { return lettering("WATER", q * (6 / .016f)) < .55f; });
    }

    void signage() {
        Rng r(seed.child("sign"));
        float lean = r.range(-.012f, .012f) + .06f * env.wind_damage, nod = r.range(-.014f, .006f);
        Mat4 stand = Mat4::translation({-1.02f, .36f, walk}) * Mat4::rotation_x(nod) * Mat4::rotation_y(lean);
        auto k = mesh("Perforated square post", post).in(stand);
        constexpr float w = .0445f, top = 2.28f;
        k.box({0, 0, top * .5f - .2f}, {w, w, top + .4f}, zinc, .004f);
        k.box({0, 0, .02f}, {w + .013f, w + .013f, .3f}, zinc, .004f);
        k.box({0, 0, top + .001f}, {w - .008f, w - .008f, .002f}, black, 0);
        auto hole = repeat("Punched hole", post, [&](Kit h) { h.rod({0, 0, -.0005f}, {0, 0, .0006f}, .0056f, black, 14); });
        for (float z = .19f; z < top - .02f; z += .0254f)
            for (int s = 0; s < 4; ++s) place(hole, stand * Mat4::translation({0, 0, z}) * Mat4::rotation_z(s * kHalfPi) * along({w * .5f, 0, 0}, X));
        k.rod({0, w * .5f, .12f}, {0, w * .5f + .016f, .12f}, .011f, zinc, 6);

        constexpr float hx = .1525f, hy = .2285f;
        Mat4 face = stand * Mat4::from_basis(-X, Z, Y, {0, w * .5f + .0035f, 1.98f});
        auto p = mesh("Sign blank and bolts", plate).in(face);
        std::vector<Vec2> outline;
        for (int c = 0; c < 4; ++c)
            for (int i = 0; i <= 6; ++i) {
                float a = (c + i / 6.f) * kHalfPi;
                outline.push_back({(c == 0 || c == 3 ? 1 : -1) * (hx - .035f) + .035f * std::cos(a), (c < 2 ? 1 : -1) * (hy - .035f) + .035f * std::sin(a)});
            }
        p.prism(outline, .002f, aluminum);
        for (float y : {-.178f, .178f}) {
            p.rod({0, y, .002f}, {0, y, .0035f}, .011f, zinc, 20);
            p.rod({0, y, .003f}, {0, y, .0085f}, .0075f, zinc, 6);
        }
        auto field = [=](Vec2 q) {
            Vec2 a{std::abs(q.x) - (hx - .035f), std::abs(q.y) - (hy - .035f)};
            float edge = length(Vec2{std::max(a.x, 0.f), std::max(a.y, 0.f)}) + std::min(0.f, std::max(a.x, a.y)) - .035f;
            if (edge > -.002f) return 0;
            if (edge > -.012f && edge < -.006f) return 2;
            // Prohibition ring with a struck-out P, legend and arrow.
            Vec2 c{q.x, q.y - .085f};
            float d = length(c), slash = std::abs(c.x + c.y) * .7071f;
            if (std::abs(d - .075f) < .0085f || (d < .075f && slash < .0075f)) return 2;
            if (d < .062f && lettering("P", c * (6 / .078f)) < .9f) return 3;
            if (lettering("NO", (q - Vec2{0, -.045f}) * (6 / .043f)) < .72f) return 2;
            if (lettering("PARKING", (q - Vec2{0, -.105f}) * (6 / .036f)) < .7f) return 2;
            Vec2 b{std::abs(q.x), std::abs(q.y + .152f)};
            if (b.x < .062f && b.y < .0042f) return 2;
            if (b.x > .055f && b.x < .083f && b.y < (.083f - b.x) * .6f) return 2;
            return 1;
        };
        auto ink = mesh("Screened sign face", plate).in(face * Mat4::translation({0, 0, .0024f}));
        const Mat inks[] = {white, signRed, black};
        for (int i = 1; i <= 3; ++i) paint(ink, {hx, hy}, .0017f, inks[i - 1], -.9f + .55f * env.weathering, [&](Vec2 q) { return field(q) == i; });
    }

    void surroundings() {
        litter(growth, reach > 2 ? 190 : 60, .004f, {{-reach, reach, kerbFace + .01f, kerbFace + .3f}});
        std::vector<size_t> grit;
        for (int i = 0; i < 4; ++i)
            grit.push_back(repeat("Gutter grit", road, [&](Kit k) {
                RockOptions o;
                o.subdivisions = 1;
                o.part = road;
                k.add(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            }));
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("grain", i));
            float x = r.range(-reach, reach), y = kerbFace + .5f * std::pow(r.uniform(), 2.4f), u = r.uniform();
            float size = .0016f + .0075f * u * u * u, yaw = r.uniform() * kTwoPi, tone = r.range(.35f, 1.1f);
            if (drain.holds({x, y, 0}, .01f) || gradient_noise(phase + Vec3{x, y, 0} * 1.7f) < -.12f) continue;
            place(grit[i % 4], Mat4::translation({x, y, .0045f + size * .3f}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .75f, size * .6f}), tone);
        }
        auto t = tufts(growth);
        weeds(t, "kerb joint", int(9 * reach), {-reach, reach, kerbBack - .008f, kerbBack}, walk - .004f, .14f, .5f);
        weeds(t, "gutter joint", int(6 * reach), {-reach, reach, kerbFace, kerbFace + .012f}, .002f, .12f, .4f);
        for (int i = -2; i <= 2; ++i) weeds(t, "slab joint", 7, {i * 1.5f - .753f, i * 1.5f - .747f, -.88f, .6f}, walk - .004f, .1f, .36f);
        weeds(t, "post weeds", 5, {-1.06f, -.98f, .31f, .34f}, walk - .003f, .2f, .45f);
        weeds(t, "back edge", int(60 * reach), {-reach, reach, reach > 2 ? -2.75f : -1.2f, reach > 2 ? -2.36f : -.89f}, walk - .03f, .6f, 1.7f);
        auto& h = out.terrain_hint;
        h.patch_radius = 14;
        h.slope_deg = 0;
        h.relief_amplitude = .08f;
        h.accent_radius = 0;
        h.grass_density = 2.4f;
        h.preferred_camera_dist = 5;
        h.preferred_target_z = .55f;
        CutoutVolume pad;
        pad.blend_width = .25f;
        pad.center = {0, -8.4f, 0};
        pad.half_extents = {13.5f, 7.9f, 1};
        pad.target_z = walk - .035f;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
        pad.center = {0, 5.2f, 0};
        pad.half_extents = {13.5f, 4.5f, 1};
        pad.target_z = 0;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        CutoutVolume sump;
        sump.kind = CutoutVolume::Kind::TunnelHole;
        sump.center = {(drain.x0 + drain.x1) * .5f, (drain.y0 + drain.y1) * .5f, 0};
        sump.half_extents = {(drain.x1 - drain.x0) * .5f, (drain.y1 - drain.y0) * .5f, .5f};
        sump.radius = 0;
        out.cutouts.push_back(sump);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "fire_hydrant_curb_assembly";
    out.category = "structure.urban";
    out.estimated_mass_kg = 3900;
    Site s{out, seed, env, params};
    s.ground();
    s.barrel();
    s.ironwork();
    s.signage();
    s.surroundings();
    // Frame the hydrant bay itself. The kerb line runs on past it so the
    // street does not end at the asset; set context=0 for the bare bay.
    s.finish({{-1.3f, -.85f, -.45f}, {1.3f, 1.35f, 2.43f}});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("fire_hydrant_curb_assembly", "structure.urban",
                    "Cast-iron municipal hydrant beside a red-marked granite kerb with storm drain and sign post", generate_asset)
