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

    static constexpr float faceW = 14, faceH = 4.3f, splay = .2126f, apex = .42f;
    float height = clampf(params.get_float("height", 16), 11, 26);
    float mid = height - .12f - faceH * .5f, sill = height - .12f - faceH;
    float header = sill - .42f;

    PartId ground = out.register_part("Gravel apron", "terrain.gravel");
    PartId footing = out.register_part("Caisson foundation", "structure.foundation");
    PartId pole = out.register_part("Tubular monopole", "structure.pole");
    PartId truss = out.register_part("Back truss and uprights", "structure.steel");
    PartId panels = out.register_part("Sectional face panels", "billboard.panel");
    PartId print = out.register_part("Printed graphic", "billboard.graphic");
    PartId trim = out.register_part("Border trim", "billboard.trim");
    PartId walk = out.register_part("Service catwalk and handrails", "structure.catwalk");
    PartId ladder = out.register_part("Caged ladder", "structure.ladder");
    PartId lights = out.register_part("Luminaire outriggers", "structure.lighting");
    PartId service = out.register_part("Electrical service", "utility.electrical");
    PartId growth = out.register_part("Apron grasses", "vegetation.grass");

    Mat coat = enamel("pole_epoxy_brown", {.052f, .042f, .033f}, .085f, .52f, .08f);
    Mat primer = enamel("structural_grey_paint", {.115f, .118f, .115f}, .16f, .55f, .05f);
    Mat black = enamel("trim_black", {.018f, .018f, .019f}, .032f, .4f, .2f);
    Mat sheet = enamel("panel_backing", {.36f, .365f, .35f}, .41f, .55f, .05f);
    Mat vinyl = enamel("printed_vinyl", {.2f, .19f, .17f}, .3f, .52f, .06f);
    Mat lens = enamel("led_lens", {.62f, .64f, .62f}, .55f, .12f, .7f);
    Mat aluminum = metal("cast_aluminum", {.44f, .45f, .455f}, .42f, .42f);
    Mat pier = mineral("caisson_concrete", {.27f, .256f, .225f}, .3f, .13f, 55);

    // Faces converge toward +X. The local frame reads x right, y up and z
    // out toward an approaching driver.
    float gap(float x) const { return apex + (faceW * .5f - x) * splay; }
    Mat4 face(int side) const {
        float inv = 1 / std::sqrt(1 + splay * splay);
        Vec3 along = Vec3{1, -splay * side, 0} * inv, normal = Vec3{splay, float(side), 0} * inv;
        return Mat4::from_basis(along * -float(side), Z, normal, {0, side * gap(0), mid});
    }

    void foundation() {
        auto k = mesh("Caisson collar", footing);
        constexpr float r = 1.12f, top = .24f;
        Mesh s;
        s.default_material = pier;
        s.default_part = footing;
        const Vec2 rings[] = {{r + .02f, -1.4f}, {r + .015f, -.15f}, {r, .02f}, {r, .12f}, {r - .004f, top - .035f}, {r - .035f, top}, {r * .8f, top + .008f}, {r * .6f, top + .014f}, {r * .35f, top + .02f}};
        constexpr uint32_t n = 120;
        for (Vec2 q : rings)
            for (uint32_t j = 0; j < n; ++j) {
                float a = kTwoPi * j / n;
                Vec3 p = radial(a, q.x, q.y);
                float f = fbm(phase + p * 4, 4);
                p.x *= 1 + .006f * f;
                p.y *= 1 + .006f * f;
                float rust = smoothstep(.62f, .42f, q.x) * .5f + .55f * smoothstep(.25f, .5f, gradient_noise(phase + Vec3{a * 5, 0, 0}));
                float soil = saturate(dirt * (.3f + .7f * f + .6f * smoothstep(.14f, 0, p.z)));
                s.positions.push_back(p);
                s.vertex_albedo.push_back(mix(mix(base(pier) * (1 + .3f * f), {.1f, .085f, .062f, .15f}, soil), {.15f, .062f, .026f, .17f}, saturate(dirt * rust * .7f)));
            }
        for (uint32_t i = 0; i + 1 < std::size(rings); ++i)
            for (uint32_t j = 0; j < n; ++j) {
                uint32_t a = i * n + j, b = i * n + (j + 1) % n;
                s.indices.insert(s.indices.end(), {a, b, b + n, a, b + n, a + n});
            }
        geom_ops::compute_tangents(s);
        k.add(s);
        auto b = mesh("Base plate, gussets and anchor bolts", footing);
        b.at({0, 0, top + .012f}).lathe({{.4f, 0}, {.88f, 0}, {.88f, .055f}, {.5f, .056f}}, coat, 72);
        for (int i = 0; i < 16; ++i) {
            float a = (i + .5f) * kTwoPi / 16;
            auto q = b.in(Mat4::translation({0, 0, top + .066f}) * Mat4::rotation_z(a));
            q.rod({.77f, 0, -.1f}, {.77f, 0, .16f}, .022f, zinc, 14);
            for (float z : {0.f, .036f}) q.rod({.77f, 0, z}, {.77f, 0, z + .034f}, .042f, zinc, 6);
            q.in(Mat4::rotation_z(kPi / 16) * Mat4::from_basis(X, Z, -Y, {.52f, .009f, 0})).prism({{0, 0}, {.3f, 0}, {.3f, .05f}, {.05f, .34f}, {0, .34f}}, .018f, coat);
        }
    }

    float radius(float z) const { return z < height * .46f ? .533f : .457f; }

    void monopole() {
        auto k = mesh("Rolled pole shell", pole);
        Mesh s;
        s.default_material = coat;
        s.default_part = pole;
        constexpr uint32_t n = 96;
        const float bottom = .25f, top = header - .2f, step = height * .46f;
        int rows = int((top - bottom) / .075f);
        for (int j = 0; j <= rows; ++j)
            for (uint32_t i = 0; i < n; ++i) {
                float z = lerpf(bottom, top, float(j) / rows), a = kTwoPi * i / n;
                float r = lerpf(.533f, .457f, smoothstep(step - .12f, step + .12f, z));
                // Girth welds between rolled cans and the long seams joining them.
                float can = z / 2.44f, seam = std::abs(can - std::round(can)) * 2.44f;
                float lap = std::abs(std::remainder(a - 2.1f * std::floor(can), kTwoPi)) * r;
                float weld = std::max(smoothstep(.05f, .01f, seam), smoothstep(.024f, .006f, lap));
                Vec3 p = radial(a, r + .003f * weld, z), q = phase + p * Vec3{3, 3, .8f};
                float broad = fbm(q, 4), streak = smoothstep(.12f, .5f, fbm(phase + Vec3{a * 9, z * .22f, 3}, 3));
                float below = 1 - can + std::floor(can), run = smoothstep(.62f, 1.f, 1 - below) * streak;
                float splash = smoothstep(1.5f, .25f, z + .5f * broad);
                float rust = saturate(dirt * (.75f * weld * smoothstep(-.1f, .3f, broad) + .85f * run + .5f * splash * smoothstep(0, .35f, broad + .15f)));
                Vec4 c = base(coat) * (1.08f + .5f * broad);
                c = mix(c, {.13f, .115f, .092f, .17f}, saturate(dirt * (.1f + .3f * streak + .35f * splash)));
                s.vertex_albedo.push_back(mix(c, {.135f, .05f, .02f, .16f}, rust));
                s.positions.push_back(p);
                if (!j) continue;
                uint32_t v = j * n + i, w = j * n + (i + 1) % n;
                s.indices.insert(s.indices.end(), {v - n, w - n, w, v - n, w, v});
            }
        geom_ops::compute_tangents(s);
        k.add(s);
        auto m = mesh("Hand hole, bands and saddle", pole);
        m.box({.12f, .523f, 1.15f}, {.3f, .05f, .46f}, coat, .012f);
        m.box({.12f, .552f, 1.15f}, {.24f, .012f, .4f}, coat, .004f);
        for (float x : {-.09f, .09f})
            for (float z : {-.16f, .16f}) m.rod({.12f + x, .55f, 1.15f + z}, {.12f + x, .568f, 1.15f + z}, .012f, zinc, 6);
        m.box({-.2f, .52f, 1.95f}, {.36f, .05f, .22f}, aluminum, .002f);
        m.at({0, 0, step - .05f}).lathe({{.533f, 0}, {.546f, .01f}, {.546f, .05f}, {.52f, .08f}}, coat, 80);
        // Saddle stiffeners carry the header through the pole cap.
        m.at({0, 0, header - .33f}).lathe({{.457f, 0}, {.62f, 0}, {.62f, .04f}, {0, .041f}}, primer, 72);
        for (int i = 0; i < 8; ++i)
            m.in(Mat4::rotation_z(i * kPi / 4) * Mat4::from_basis(X, Z, -Y, {.45f, .01f, header - .33f})).prism({{0, -.4f}, {.16f, 0}, {0, 0}}, .02f, primer);
    }

    static constexpr int stations = 6;
    static float stationX(int i) { return -6.05f + i * 2.42f; }

    void wideFlange(Kit k, Vec3 a, Vec3 b, Vec3 up, float w, float d) const {
        Vec3 u = normalize(up - normalize(b - a) * dot(up, normalize(b - a)));
        for (float s : {-1.f, 1.f}) k.bar(a + u * (s * (d * .5f - .006f)), b + u * (s * (d * .5f - .006f)), u, {w, .012f}, primer, .001f);
        k.bar(a, b, u, {.008f, d - .02f}, primer, 0);
    }

    void backing() {
        auto k = mesh("Header, cross beams and back trusses", truss);
        k.rod({-6.35f, 0, header}, {6.35f, 0, header}, .305f, primer, 56);
        for (float s : {-1.f, 1.f}) {
            k.rod({s * 6.35f, 0, header}, {s * 6.375f, 0, header}, .33f, primer, 48);
            for (float x : {.62f, 1.4f}) k.pipe({s * x, 0, header}, {s * (x + .03f), 0, header}, .3f, .4f, primer, 48);
        }
        for (int i = 0; i < stations; ++i) {
            float x = stationX(i), reach = gap(x) - .3f;
            wideFlange(k, {x, -reach - .1f, sill - .0f}, {x, reach + .1f, sill}, Z, .15f, .23f);
            for (float s : {-1.f, 1.f}) k.box({x + s * .09f, 0, header + .27f}, {.016f, .5f, .2f}, primer);
            for (float s : {-1.f, 1.f}) {
                Vec3 foot{x, s * reach, sill + .1f}, crown{x, s * reach, height - .25f};
                wideFlange(k, foot, crown, Y, .13f, .17f);
                k.box({x, s * reach, sill + .125f}, {.2f, .24f, .018f}, primer);
                // Knee braces resolve wind on the face into the cross beam.
                if (reach > .75f) {
                    Vec3 low{x, s * std::max(.12f, reach - 1.75f), sill + .13f};
                    k.bar(low, {x, s * (reach - .08f), mid + 1.0f}, Y, {.076f, .076f}, primer);
                    k.bar({x, s * (reach - .08f), mid - .75f}, lerp(low, {x, s * (reach - .08f), mid + 1.0f}, .47f), Y, {.05f, .05f}, primer);
                }
            }
            for (float z : {mid + .15f, height - .5f}) k.bar({x, -reach, z}, {x, reach, z}, Z, {.076f, .076f}, primer);
            if (reach > .9f) k.rod({x, -reach, mid + .2f}, {x, reach, height - .55f}, .012f, zinc, 10);
        }
        for (int i = 0; i + 1 < stations; ++i)
            for (float s : {-1.f, 1.f}) {
                // Counter-braced panels in the plane of the uprights.
                Vec3 a{stationX(i), s * (gap(stationX(i)) - .38f), 0}, b{stationX(i + 1), s * (gap(stationX(i + 1)) - .38f), 0};
                float lo = sill + .3f, hi = height - .45f;
                if (i % 2) std::swap(lo, hi);
                k.rod(a + Z * lo, b + Z * hi, .014f, zinc, 10);
            }
        for (int side : {-1, 1}) {
            auto f = k.in(face(side));
            for (int j = 0; j < 6; ++j) {
                float y = -1.95f + j * .78f;
                f.box({0, y, -.112f}, {faceW - .25f, .064f, .006f}, zinc, 0);
                f.box({0, y - .03f, -.085f}, {faceW - .25f, .006f, .06f}, zinc, 0);
            }
        }
    }

    // Sun-bleached inks: chalking from the top, silt runs below the trim and
    // rust bleeding from panel fasteners.
    Vec4 ink(Vec3 c, Vec2 q, int side) const {
        Vec3 p{q.x, q.y, side * 7.f};
        float n = fbm(phase + p * .55f, 4), fine = fbm(phase + p * Vec3{9, 1.1f, 1}, 3);
        float bleach = saturate(dirt * (.13f + .3f * n + .1f * q.y / faceH));
        c = lerp(c, lerp(Vec3(luminance(c)), {.40f, .385f, .34f}, .5f), bleach);
        float run = smoothstep(.05f, .45f, fine) * smoothstep(-1.6f, 2.1f, q.y);
        float seam = q.x / 3.5f;
        run = std::max(run, .8f * smoothstep(.02f, .004f, std::abs(seam - std::round(seam)) * 3.5f));
        c = lerp(c, {.155f, .135f, .105f}, saturate(dirt * .42f * run));
        // Gale damage strips the skin back to the panels.
        if (env.wind_damage > .05f && fbm(phase + p * Vec3{.32f, .7f, 1}, 4) + .1f * q.x / faceW > .55f - .6f * env.wind_damage) c = {.31f, .31f, .29f};
        return {c, luminance(c) * 1.02f + .035f};
    }

    // One printed colour region between two profiles. Later layers sit
    // about a millimetre further out and all share the same slack ripple.
    template <class Lower, class Upper, class Color>
    void region(Kit k, int side, int layer, float x0, float x1, int nx, int ny, Lower lower, Upper upper, Color color) const {
        constexpr float hx = faceW * .5f - .05f, hy = faceH * .5f - .05f;
        Mesh s;
        s.default_material = vinyl;
        s.default_part = print;
        x0 = std::max(x0, -hx);
        x1 = std::min(x1, hx);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float x = lerpf(x0, x1, float(i) / nx), a = clampf(lower(x), -hy, hy), b = clampf(upper(x), a, hy);
                Vec2 q{x, lerpf(a, b, float(j) / ny)};
                float slack = .0045f * gradient_noise(phase + Vec3{q.x * 1.4f + q.y, q.y * .6f, side * 3.f});
                s.positions.push_back({q.x, q.y, .012f + slack + layer * .0011f});
                s.vertex_albedo.push_back(ink(color(q), q, side));
                if (!i || !j) continue;
                uint32_t v = j * (nx + 1) + i, w = v - nx - 1;
                s.indices.insert(s.indices.end(), {w - 1, w, v, w - 1, v, v - 1});
            }
        geom_ops::compute_tangents(s);
        k.add(s);
    }
    template <class Color> void disc(Kit k, int side, int layer, Vec2 c, float r, Color color) const {
        auto h = [=](float x) { return std::sqrt(std::max(0.f, r * r - (x - c.x) * (x - c.x))); };
        region(k, side, layer, c.x - r, c.x + r, 72, 14, [=](float x) { return c.y - h(x); }, [=](float x) { return c.y + h(x); }, color);
    }

    void landscape(Kit k, int side) const {
        auto low = [](float) { return -9.f; };
        auto high = [](float) { return 9.f; };
        region(k, side, 0, -9, 9, 260, 60, low, high, [](Vec2 q) {
            float t = saturate((q.y + 1) / 3.1f);
            return t < .5f ? lerp(Vec3{.50f, .27f, .12f}, {.46f, .38f, .24f}, 2 * t) : lerp(Vec3{.46f, .38f, .24f}, {.085f, .185f, .215f}, 2 * t - 1);
        });
        disc(k, side, 1, {3.1f, .55f}, .86f, [](Vec2) { return Vec3{.56f, .34f, .13f}; });
        disc(k, side, 2, {3.1f, .55f}, .66f, [](Vec2) { return Vec3{.62f, .49f, .26f}; });
        const Vec3 tones[] = {{.17f, .205f, .195f}, {.085f, .135f, .135f}, {.042f, .082f, .08f}, {.02f, .042f, .038f}};
        for (int i = 0; i < 4; ++i) {
            // Faceted ridgelines, coarser and darker toward the viewer.
            auto ridge = [i](float x) {
                float cell = 1.15f + .28f * i, u = x / cell + 5.3f * i, a = std::floor(u), t = u - a;
                auto peak = [&](float k) { return value_noise({k * 3.17f + .5f, i * 7.7f + .5f, 2.5f}); };
                return .62f - .56f * i + (.95f - .1f * i) * (lerpf(peak(a), peak(a + 1), t) - .35f);
            };
            Vec3 tone = tones[i];
            region(k, side, 3 + i, -9, 9, 340, 10, low, ridge, [=](Vec2 q) {
                float slope = ridge(q.x + .02f) - ridge(q.x - .02f);
                return tone * (slope > 0 ? 1.24f : .9f) * (1 + .3f * saturate(ridge(q.x) - q.y));
            });
        }
        region(k, side, 7, -9, 9, 220, 8, low, [](float x) { return -1.42f + .16f * std::sin(x * .42f + .8f); }, [](Vec2 q) { return lerp(Vec3{.27f, .15f, .035f}, {.13f, .068f, .02f}, saturate((-1.4f - q.y) / .7f)); });
        // Tapering lane drawn into the field.
        region(k, side, 8, -3.4f, .9f, 90, 6, [](float x) { return -2.2f + .2f * (x + 3.4f); }, [](float x) { return -1.98f + .148f * (x + 3.4f); }, [](Vec2) { return Vec3{.42f, .36f, .27f}; });
        for (int i = 0; i < 15; ++i) {
            Rng r(seed.child("print tree", i));
            float x = r.range(-6.6f, 6.6f), y = r.range(-1.75f, -1.3f), h = r.range(.45f, 1.05f), w = h * .2f;
            region(k, side, 9, x - w, x, 8, 3, [=](float) { return y; }, [=](float q) { return y + h * (1 - std::abs(q - x) / w); }, [](Vec2) { return Vec3{.012f, .028f, .022f}; });
            region(k, side, 9, x, x + w, 8, 3, [=](float) { return y; }, [=](float q) { return y + h * (1 - std::abs(q - x) / w); }, [](Vec2) { return Vec3{.026f, .052f, .037f}; });
        }
    }

    void geometric(Kit k, int side) const {
        auto low = [](float) { return -9.f; };
        auto high = [](float) { return 9.f; };
        region(k, side, 0, -9, 9, 260, 40, low, high, [](Vec2 q) { return lerp(Vec3{.52f, .47f, .37f}, {.45f, .42f, .345f}, saturate(q.y * .25f + .5f)); });
        const Vec3 tones[] = {{.25f, .06f, .026f}, {.05f, .125f, .13f}, {.36f, .185f, .035f}, {.018f, .036f, .05f}};
        for (int i = 0; i < 4; ++i) {
            float c = -5.7f + i * 1.75f, w = i % 2 ? .5f : .86f;
            region(k, side, 1 + i, c - w - 2.7f, c + w + 2.7f, 240, 10, [=](float x) { return (x - c - w) * 1.15f; }, [=](float x) { return (x - c + w) * 1.15f; }, [=](Vec2) { return tones[i]; });
        }
        disc(k, side, 6, {3.6f, -.1f}, 1.62f, [](Vec2) { return Vec3{.05f, .125f, .13f}; });
        disc(k, side, 7, {3.6f, -.1f}, 1.18f, [](Vec2 q) { return q.y > -.1f ? Vec3{.47f, .30f, .10f} : Vec3{.25f, .06f, .026f}; });
        region(k, side, 8, 1.4f, 9, 120, 5, [](float) { return -1.62f; }, [](float) { return -1.36f; }, [](Vec2) { return Vec3{.018f, .036f, .05f}; });
    }

    void faces() {
        auto k = mesh("Panels, trim and returns", panels);
        auto g = mesh("Printed vinyl", print);
        for (int side : {-1, 1}) {
            auto f = k.in(face(side));
            constexpr int n = 23;
            for (int i = 0; i < n; ++i) {
                float w = faceW / n, x = (i + .5f) * w - faceW * .5f;
                f.box({x, 0, -.02f}, {w - .004f, faceH - .04f, .035f}, sheet, .003f, .12f * (i % 2));
                f.box({x + w * .5f, 0, -.05f}, {.028f, faceH - .06f, .03f}, sheet, .002f);
            }
            auto t = f.as(trim);
            for (float s : {-1.f, 1.f}) {
                t.box({0, s * (faceH * .5f), .015f}, {faceW + .16f, .13f, .11f}, black, .012f);
                t.box({s * (faceW * .5f), 0, .015f}, {.13f, faceH - .13f, .11f}, black, .012f);
                for (int i = 0; i < 6; ++i) t.box({-faceW * .5f + (i + .5f) * faceW / 6, s * (faceH * .5f), .072f}, {.07f, .1f, .004f}, black, .001f);
            }
            if (side > 0) landscape(g.in(face(side)), side);
            else geometric(g.in(face(side)), side);
        }
    }

    void access() {
        // Bearing bars and cross rods leave the grating open to the ground.
        auto grate = repeat("Catwalk grating panel", walk, [&](Kit w) {
            for (int i = 0; i < 19; ++i) w.box({0, 0, -.27f + i * .03f}, {.992f, .025f, .004f}, zinc, 0);
            for (int i = 0; i < 10; ++i) w.box({-.45f + i * .1f, .008f, 0}, {.006f, .006f, .56f}, zinc, 0);
            for (float z : {-.29f, .29f}) w.box({0, -.008f, z}, {1, .05f, .006f}, zinc, .0008f);
            for (float x : {-.497f, .497f}) w.box({x, 0, 0}, {.005f, .03f, .57f}, zinc, 0);
        });
        auto fixture = repeat("LED sign luminaire", lights, [&](Kit l) {
            l.box({0, 0, 0}, {.62f, .07f, .3f}, aluminum, .016f);
            l.box({0, .038f, 0}, {.56f, .012f, .24f}, lens, .004f);
            for (int i = 0; i < 13; ++i) l.box({-.27f + i * .045f, -.055f, 0}, {.006f, .05f, .26f}, aluminum, .001f);
            l.box({0, -.09f, 0}, {.22f, .06f, .14f}, aluminum, .01f);
            for (float s : {-1.f, 1.f}) l.box({s * .325f, -.03f, 0}, {.012f, .14f, .05f}, zinc, .002f);
        });
        auto k = mesh("Catwalk brackets and handrails", walk);
        auto arms = mesh("Luminaire arms", lights);
        auto& feed = line("Luminaire whips", lights, rubber);
        for (int side : {-1, 1}) {
            Mat4 frame = face(side);
            auto f = k.in(frame);
            const float deck = -faceH * .5f - .52f, z0 = .16f;
            for (int i = 0; i < 14; ++i) {
                Rng r(seed.child("grate", i + 20 * (side > 0)));
                float tone = r.range(.85f, 1.1f), droop = r.range(-.004f, .002f);
                place(grate, frame * Mat4::translation({i - 6.5f, deck + droop, z0 + .31f}), tone);
            }
            for (int i = 0; i < 8; ++i) {
                float x = -6.86f + i * 1.96f;
                f.box({x, deck - .055f, z0 + .22f}, {.05f, .07f, .92f}, zinc, .003f);
                f.bar({x, deck - .08f, z0 + .5f}, {x, deck - .42f, -.2f}, Y, {.045f, .045f}, zinc);
                f.box({x, deck + .07f, -.18f}, {.06f, .95f, .06f}, zinc, .003f);
                float out = z0 + .64f;
                f.rod({x, deck - .08f, out}, {x, deck + 1.08f, out}, .0205f, zinc, 14);
            }
            for (float y : {.56f, 1.08f}) f.rod({-7, deck + y, z0 + .64f}, {7, deck + y, z0 + .64f}, .0175f, zinc, 14);
            for (float s : {-1.f, 1.f})
                for (float y : {.56f, 1.08f}) f.rod({s * 7, deck + y, z0 + .64f}, {s * 7, deck + y, .1f}, .0175f, zinc, 14);
            f.box({0, deck + .05f, z0 + .605f}, {14, .1f, .004f}, zinc, .0005f);
            auto a = arms.in(frame);
            for (int i = 0; i < 4; ++i) {
                float x = -5.25f + i * 3.5f;
                Vec3 root{x, deck - .1f, .1f}, tip{x, deck - .28f, 2.45f};
                a.bar(root, tip, Y, {.06f, .06f}, zinc);
                a.bar({x, deck - .46f, -.1f}, lerp(root, tip, .55f), Y, {.04f, .04f}, zinc);
                Vec3 head = tip + Vec3{0, .15f, 0};
                a.rod(tip + Y * .02f, head, .024f, zinc, 14);
                Vec3 aim = normalize(Vec3{0, .4f, 0} - head + X * x);
                Vec3 right = normalize(cross(aim, X));
                place(fixture, frame * Mat4::from_basis(X, aim, right * -1.f, head + aim * .11f) );
                auto at = [&](float u, float v, float w) { return frame.transform_point({x + u, v, w}); };
                route(feed, .008f, {at(.04f, deck - .1f, .2f), at(.05f, deck - .24f, 1.f), at(.05f, deck - .3f, 1.9f), at(.08f, deck - .36f, 2.35f), at(.03f, deck - .15f, 2.5f)});
            }
        }
        // Ladder and hoops stand off the pole on its +X side.
        auto l = mesh("Ladder rails, rungs and cage", ladder);
        float x = .533f + .2f, start = 2.7f, end = header - .5f;
        for (float s : {-1.f, 1.f}) l.box({x, s * .21f, (start + end) * .5f}, {.064f, .01f, end - start}, zinc, .001f);
        for (float z = start + .15f; z < end; z += .305f) l.rod({x, -.21f, z}, {x, .21f, z}, .0105f, zinc, 12);
        for (float z = start + .2f; z < end; z += 1.85f)
            for (float s : {-1.f, 1.f}) l.bar({radius(z) * .9f, s * .2f, z}, {x, s * .2f, z}, Z, {.01f, .06f}, zinc);
        constexpr float hoop = .37f;
        auto ring = [&](float t) { float a = lerpf(-2.13f, 2.13f, t); return Vec3{x + .3f + hoop * std::cos(a), hoop * std::sin(a), 0}; };
        float cage = start + 2.1f;
        for (float z = cage; z <= end + .01f; z += (end - cage) / 6)
            for (int i = 0; i < 22; ++i) {
                Vec3 a = ring(i / 22.f), b = ring((i + 1) / 22.f);
                l.bar(a + Z * z, b + Z * z, Z, {.006f, .055f}, zinc, 0);
            }
        for (int i = 0; i < 7; ++i) {
            Vec3 p = ring((i + .5f) / 7);
            l.rod(p + Z * cage, p + Z * end, .009f, zinc, 8);
        }
        // Locked climb guard over the lowest rungs.
        l.box({x + .05f, 0, start + .95f}, {.012f, .5f, 1.9f}, aluminum, .003f);
        l.box({x + .07f, .2f, start + 1.f}, {.03f, .05f, .08f}, black, .005f);
        // Landing between ladder head and header.
        l.box({x + .15f, 0, end + .03f}, {.9f, .8f, .04f}, zinc, .004f);
        for (float s : {-1.f, 1.f}) {
            for (float u : {-.25f, .56f}) l.rod({x + u, s * .39f, end}, {x + u, s * .39f, end + 1.1f}, .02f, zinc, 12);
            for (float z : {.55f, 1.1f}) l.rod({x - .25f, s * .39f, end + z}, {x + .56f, s * .39f, end + z}, .017f, zinc, 12);
        }
        auto e = mesh("Disconnect and riser", service);
        Mat4 back = Mat4::rotation_z(2.45f);
        auto q = e.in(back);
        q.box({.61f, 0, 1.55f}, {.17f, .42f, .6f}, primer, .008f);
        q.box({.7f, 0, 1.55f}, {.012f, .38f, .56f}, primer, .003f);
        q.box({.61f, .32f, 1.5f}, {.12f, .16f, .34f}, aluminum, .006f);
        for (float y : {-.12f, .08f}) q.rod({.6f, y, -.4f}, {.6f, y, 1.3f}, .024f, zinc, 16);
        q.rod({.56f, 0, 1.8f}, {.56f, 0, header - .5f}, .024f, zinc, 16);
        for (float z = 2.6f; z < header - .6f; z += 1.5f) q.box({.54f, 0, z}, {.09f, .12f, .03f}, zinc);
    }

    void apron() {
        std::vector<size_t> rocks;
        for (int i = 0; i < 6; ++i)
            rocks.push_back(repeat("Crushed gravel", ground, [&](Kit k) {
                RockOptions o;
                o.subdivisions = 1;
                o.fracture_strength = .4f;
                o.part = ground;
                k.add(geom_ops::make_displaced_rock(seed.child("gravel", i), Vec3(1), o));
            }));
        for (int i = 0; i < 9000; ++i) {
            Rng r(seed.child("chip", i));
            float a = r.uniform() * kTwoPi, u = r.uniform(), d = 1.08f + 1.9f * u;
            float yaw = r.uniform() * kTwoPi, size = r.range(.012f, .034f), tone = r.range(.42f, 1.05f), flat = r.range(.45f, .8f);
            if (u > .6f + .8f * gradient_noise(phase + radial(a) * 2) + .3f * r.normal(0, .5f)) continue;
            place(rocks[i % 6], Mat4::translation(radial(a, d, size * .22f)) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * flat}), tone);
        }
        auto t = tufts(growth);
        for (int i = 0; i < 1900; ++i) {
            Rng r(seed.child("apron weed", i));
            float a = r.uniform() * kTwoPi, d = 1.3f + 5.8f * r.uniform(), yaw = r.uniform() * kTwoPi, size = r.range(.6f, 1.9f), tone = r.range(.6f, 1.1f);
            Vec3 p = radial(a, d, -.01f) * Vec3{1, .84f, 1};
            if (gradient_noise(phase + p * .55f) + .3f * std::min(d - 2.4f, 1.f) - .12f * std::max(0.f, d - 5) < .08f) continue;
            place(t[r.range_int(0, 5)], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), tone);
        }
        auto& h = out.terrain_hint;
        h.patch_radius = 30;
        h.slope_deg = 1.2f;
        h.relief_amplitude = .22f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::GravelRoad);
        h.accent_radius = 2.6f;
        h.grass_density = 1.6f;
        h.preferred_camera_dist = 34;
        h.preferred_target_z = height * .56f;
        CutoutVolume pad;
        pad.half_extents = {1, 1, 1};
        pad.blend_width = 7;
        pad.surface_material = mat_id(B::GravelRoad);
        out.cutouts.push_back(pad);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "roadside_billboard_monopole";
    out.category = "structure.road";
    Site s{out, seed, env, params};
    out.estimated_mass_kg = 16500 + 480 * s.height;
    s.foundation();
    s.monopole();
    s.backing();
    s.faces();
    s.access();
    s.apron();
    s.finish({});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("roadside_billboard_monopole", "structure.road",
                    "Double-faced V billboard on a tubular steel monopole with catwalks and lighting", generate_asset)
