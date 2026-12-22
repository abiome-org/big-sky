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

constexpr Vec3 Z{0, 0, 1};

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

    // Road surface at z = 0. The walk stands one kerb reveal above it and
    // the ramp falls 1:13 to a flush lip at the gutter.
    static constexpr float walk = .15f, lip = .01f, run = 1.86f, throat = .76f, flare = 1.44f, kerbW = .16f;
    static constexpr float panel = throat + flare + .1f, rear = -run - .02f, bay = 1.52f;
    float reach = params.get_float("context", 1) >= .5f ? 8 : 3;
    int count = int(std::round(clampf(params.get_float("bollards", 5), 0, 9)));

    PartId road = out.register_part("Weathered asphalt gutter", "road.asphalt");
    PartId paving = out.register_part("Broom-finished sidewalk", "road.sidewalk");
    PartId ramp = out.register_part("Flared kerb ramp", "road.curb_ramp");
    PartId kerb = out.register_part("Granite kerb stones", "road.curb");
    PartId marking = out.register_part("Crosswalk bars", "road.marking");
    PartId tactile = out.register_part("Truncated-dome warning mat", "road.tactile_paving");
    PartId guard = out.register_part("Stainless security bollards", "structure.bollard");
    PartId castings = out.register_part("Utility covers", "utility.manhole");
    PartId growth = out.register_part("Joint weeds and litter", "vegetation.litter");

    bool painted = params.get_string("finish", "stainless") == "painted";
    Mat shell = painted ? enamel("bollard_paint", {.03f, .032f, .035f}, .05f, .4f, .3f) : brushed();
    Mat band = enamel("reflective_white", {.62f, .63f, .62f}, .64f, .28f, .4f);
    Mat bandRed = enamel("reflective_red", {.36f, .016f, .012f}, .45f, .28f, .4f);
    Mat cover = metal("spun_base_cover", {.42f, .42f, .405f}, .42f, .36f);
    Mat iron = metal("trafficked_cast_iron", {.095f, .085f, .076f}, .13f, .5f, .45f, D::RustedMetal);
    Mat safety = register_like(B::DefaultNeutral, "tactile_polymer", D::None, {.62f, .365f, .018f}, .58f, .55f);
    Mat granite = mineral("split_granite", {.255f, .248f, .236f}, .28f, .17f, 48, .78f);
    Mat apron = mineral("ramp_concrete", {.225f, .212f, .182f}, .255f, .2f, 80);
    Mat whitePaint = register_like(B::DefaultNeutral, "road_paint", D::None, {.55f, .55f, .52f}, .57f, .7f);

    Mat brushed() {
        auto m = tuned(mat_id(B::GalvanizedSteel));
        m.name = "brushed_316_stainless";
        m.micro_detail = D::None;
        m.reflectance = Spectrum12::from_rgb_and_nir({.52f, .515f, .495f}, .53f);
        m.roughness = .31f;
        m.anisotropy = .55f;
        m.weathering_tint = {.2f, .155f, .11f};
        return out.custom_materials.register_material(m);
    }

    // Finished level of the walk, ramp and flares.
    float level(Vec3 p) const {
        float t = saturate((p.y + run) / run), wing = flare * t + 1e-4f;
        float s = saturate((std::abs(p.x) - throat) / wing);
        return walk - (walk - lip) * t * (1 - s);
    }
    // Distance to the tooled joints that outline the ramp throat and flares.
    float joint(Vec3 p) const {
        if (p.y < -run) return 1;
        float t = (p.y + run) / run, x = std::abs(p.x);
        float slant = std::abs(x - throat - flare * t) * run / std::hypot(run, flare);
        return std::min({std::abs(x - throat), slant, std::abs(p.y + run)});
    }

    void street() {
        auto k = mesh("Gutter wearing course", road);
        float hx = reach + .7f, far = reach > 3 ? 6.4f : 2.6f;
        auto lay = [&](Rect r, float step) {
            slab(k, r, step, .001f, .1f, asphalt, [](Vec3) { return .004f; }, [&](Vec3 p, SurfaceAttrs& a) {
                float d = p.y - kerbW, n = fbm(phase + p * 2.2f, 4), f = fbm(phase + p * 9, 3);
                float gutter = smoothstep(.55f, .03f, d + .25f * n), silt = gutter * smoothstep(-.25f, .3f, n + .5f * f);
                float tracks = .22f * (smoothstep(.35f, .05f, std::abs(p.y - 1.75f)) + smoothstep(.35f, .05f, std::abs(p.y - 3.4f)));
                a.moisture = saturate(1.1f * damp * smoothstep(.24f, 0, d + .13f * n));
                Vec4 c = mix(pavement(p, .3f * gutter + tracks * (.4f + n)), {.1f, .085f, .061f, .135f}, .8f * dirt * silt);
                return mix(base(asphalt), c, smoothstep(0, .7f, std::min(far - p.y, hx - std::abs(p.x))));
            });
        };
        lay({-hx, hx, kerbW, 2.4f}, .055f);
        if (far > 2.6f) lay({-hx, hx, 2.4f, far}, .11f);
        auto m = mesh("Crosswalk bars", marking);
        for (int i = 0; i < (reach > 3 ? 5 : 2); ++i)
            paint(m.at({0, .98f + i * 1.12f, .0065f}), {1.32f, .24f}, .0085f, whitePaint, .2f + .62f * env.weathering, [](Vec2) { return true; });
    }

    // Quarry-split stones drop to the lip across the throat; the transition
    // stones on each side are cut to follow the flares.
    void stones() {
        auto g = mesh("Granite kerb", kerb);
        std::vector<float> cuts{-panel, -throat, 0, throat, panel};
        Rng r(seed.child("stones"));
        for (float side : {-1.f, 1.f})
            for (float x = panel; x < reach - .01f;) {
                float w = r.range(1.3f, 1.95f);
                x = reach - x - w < .55f ? reach : x + w;
                cuts.push_back(side * x);
            }
        std::sort(cuts.begin(), cuts.end());
        for (size_t i = 0; i + 1 < cuts.size(); ++i) {
            Rng q(seed.child("stone", i));
            float tone = q.range(.82f, 1.15f), warm = q.range(-.03f, .03f), dz = q.range(-.003f, .003f);
            bool core = std::abs(cuts[i] + cuts[i + 1]) < 7;
            slab(g, {cuts[i] + .0035f, cuts[i + 1] - .0035f, .006f, kerbW}, core ? .017f : .04f, .01f, .32f, granite,
                 [&](Vec3 p) { return level({p.x, 0, 0}) + dz * (level({p.x, 0, 0}) > .1f) + .0018f * gradient_noise(phase + p * 12); },
                 [&](Vec3 p, SurfaceAttrs& a) {
                     Vec3 v = phase + p;
                     float n = fbm(v * 7, 4), grit = gradient_noise(v * 58) + .6f * gradient_noise(v * 121);
                     Vec4 c = base(granite) * (tone * (1 + .2f * n + .26f * grit));
                     c.x *= 1 + warm;
                     c.z *= 1 - warm;
                     float low = smoothstep(.1f, 0, p.z + .03f * n);
                     // Tyres leave rubber along the exposed arris.
                     float scuff = smoothstep(.05f, .01f, std::abs(p.z - .118f)) * smoothstep(.1f, .4f, fbm(phase + Vec3{p.x * 2.1f, 0, 4}, 3)) * (p.y > kerbW - .02f);
                     c = mix(c, {.03f, .029f, .028f, .04f}, .65f * dirt * scuff);
                     a.moisture = .5f * damp * low;
                     return mix(c, {.075f, .066f, .049f, .115f}, saturate(dirt * (.2f + .55f * n + .75f * low)));
                 }, 5);
        }
    }

    void pavingSlabs() {
        auto s = mesh("Sidewalk slabs", paving);
        auto cast = [&](Rect q, float step, uint64_t id) {
            Rng r(seed.child("walk", id));
            float tone = r.range(.86f, 1.12f), dz = r.range(-.004f, .001f), tilt = r.range(-.0014f, .0014f);
            slab(s, q, step, .007f, .14f, concrete,
                 [&](Vec3 p) { return walk + dz + tilt * (p.x - q.x0) + .0014f * gradient_noise(phase + p * 6); },
                 [&](Vec3 p, SurfaceAttrs& a) {
                     float edge = std::min({p.x - q.x0, q.x1 - p.x, p.y - q.y0, q.y1 - p.y});
                     Vec4 c = walkway(p, tone, edge);
                     // Broom strokes run across the direction of travel.
                     float stroke = gradient_noise(phase + Vec3{p.x * 1.3f, p.y * 34, 1});
                     float post = 9;
                     for (int i = 0; i < count; ++i) post = std::min(post, std::hypot(p.x - postX(i), p.y - postY));
                     float halo = smoothstep(.3f, .1f, post + .1f * fbm(phase + p * 7, 3));
                     a.moisture = .35f * damp * smoothstep(.05f, 0, edge);
                     return mix(c * (1 + .1f * stroke), {.12f, .088f, .058f, .16f}, .5f * dirt * halo);
                 });
        };
        // Panels beside the ramp, then two full courses behind it.
        for (float side : {-1.f, 1.f})
            for (float x = panel; x < reach - .01f; x += bay) {
                float a = x + .003f, b = std::min(x + bay, reach) - .003f;
                if (b - a < .1f) continue;
                cast({side > 0 ? a : -b, side > 0 ? b : -a, rear + .003f, .001f}, x < 3 ? .032f : .06f, uint64_t(100 + side * x * 7));
            }
        int half = int(std::ceil(reach / bay));
        for (int j = 0; j < 2; ++j)
            for (int i = -half; i < half; ++i) {
                float x0 = std::max(-reach, i * bay), x1 = std::min(reach, (i + 1) * bay), y1 = rear - j * 1.3f;
                if (x1 - x0 > .1f) cast({x0 + .003f, x1 - .003f, y1 - 1.297f, y1 - .003f}, std::abs(i + .5f) < 2 ? .032f : .06f, 300 + j * 40 + i + half);
            }

        auto k = mesh("Ramp and flares", ramp);
        slab(k, {-panel + .003f, panel - .003f, rear + .003f, .001f}, .0205f, .004f, .2f, apron,
             [&](Vec3 p) { return level(p) - .0055f * smoothstep(.013f, .003f, joint(p)) + .0011f * gradient_noise(phase + p * 7); },
             [&](Vec3 p, SurfaceAttrs& a) {
                 float t = saturate((p.y + run) / run), n = fbm(phase + p * 3.3f, 4), f = fbm(phase + p * 13, 3);
                 Vec4 c = base(apron) * (1 + .17f * n);
                 bool wing = std::abs(p.x) > throat;
                 // The throat is broomed crosswise and the flares along the fall.
                 float stroke = wing ? gradient_noise(phase + Vec3{p.x * 33, p.y * 1.4f, 0}) : gradient_noise(phase + Vec3{p.x * 1.4f, p.y * 33, 0});
                 c = c * (1 + .13f * stroke);
                 float traffic = wing ? 0 : smoothstep(.72f, .2f, std::abs(p.x) + .2f * n);
                 float soil = dirt * (.2f + .6f * n + .4f * f + .3f * traffic + .75f * smoothstep(.02f, .004f, joint(p)) + .5f * smoothstep(.84f, 1.f, t + .08f * n));
                 a.moisture = damp * .7f * smoothstep(.8f, 1.f, t + .1f * n);
                 return mix(c, {.078f, .068f, .051f, .12f}, saturate(soil));
             });
    }

    static constexpr float postY = -2.32f;
    float postX(int i) const { return (i - .5f * (count - 1)) * (count > 1 ? std::min(1.2f, 5.2f / (count - 1)) : 0); }

    void warningMat() {
        // Mat frame: origin on the ramp plane, +Y falling toward the kerb.
        float slope = std::atan2(walk - lip, run);
        constexpr float depth = .61f, front = -.17f, pitch = .0605f;
        Mat4 f = Mat4::translation({0, front - depth * .5f, level({0, front - depth * .5f, 0}) + .0035f}) * Mat4::rotation_x(-slope);
        auto k = mesh("Tactile mat panels", tactile);
        auto wear = [&](Vec3 p) {
            Vec3 w = f.transform_point(p) + phase;
            float n = fbm(w * 3.4f, 4), g = fbm(w * 21, 3), path = smoothstep(.62f, .1f, std::abs(p.x) + .25f * n);
            float soil = saturate(dirt * (.13f + .62f * n + .45f * g + .27f * path));
            Vec4 c = mix(base(safety), {.44f, .315f, .12f, .47f}, .45f * dirt * (.5f + n));
            return mix(c, {.09f, .074f, .05f, .13f}, soil);
        };
        for (float side : {-1.f, 1.f}) {
            float x0 = side > 0 ? .0015f : -throat + .012f, x1 = side > 0 ? throat - .012f : -.0015f;
            slab(k.in(f), {x0, x1, -depth * .5f, depth * .5f}, .016f, .003f, .012f, safety, [](Vec3) { return .003f; }, [&](Vec3 p, SurfaceAttrs&) { return wear(p); });
        }
        // Domes share the soiling of the sheet, with clean polished crowns.
        auto d = mesh("Truncated domes", tactile);
        int nx = int((2 * throat - .05f) / pitch), ny = 10;
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Rng r(seed.child("dome", j * 64 + i));
                Vec3 c{(i - .5f * (nx - 1)) * pitch, (j - .5f * (ny - 1)) * pitch, .003f};
                if (r.chance(.05f * env.weathering)) continue;
                const Vec2 profile[] = {{.0138f, -.0005f}, {.0127f, .0016f}, {.0102f, .0041f}, {.0076f, .0049f}, {.004f, .0052f}, {0, .0053f}};
                Mesh s;
                s.default_material = safety;
                s.default_part = tactile;
                float rub = r.range(0, .35f) * dirt;
                for (Vec2 q : profile)
                    for (int e = 0; e < 16; ++e) {
                        Vec3 p = c + radial(kTwoPi * e / 16, q.x, q.y);
                        Vec4 w = mix(wear(p), {.075f, .061f, .041f, .11f}, .55f * dirt * smoothstep(.002f, -.0005f, q.y));
                        s.positions.push_back(p);
                        s.vertex_albedo.push_back(mix(w, {.5f, .37f, .15f, .52f}, rub * smoothstep(.004f, .005f, q.y)));
                    }
                for (uint32_t a = 0; a + 1 < std::size(profile); ++a)
                    for (uint32_t e = 0; e < 16; ++e) {
                        uint32_t p = a * 16 + e, q = a * 16 + (e + 1) % 16;
                        s.indices.insert(s.indices.end(), {p, q, q + 16});
                        if (a + 2 < std::size(profile)) s.indices.insert(s.indices.end(), {p, q + 16, p + 16});
                    }
                geom_ops::compute_tangents(s);
                d.in(f).add(s);
            }
        auto screws = mesh("Mat anchors", tactile).in(f);
        for (float x : {-.735f, -.395f, -.03f, .03f, .395f, .735f})
            for (float y : {-.29f, 0.f, .29f}) {
                screws.rod({x, y, .001f}, {x, y, .0042f}, .0075f, cover, 16);
                screws.box({x, y, .0042f}, {.009f, .0018f, .0006f}, iron, 0);
            }
    }

    void bollards() {
        constexpr float r = .0715f, h = 1.02f;
        auto unit = repeat("Fixed bollard", guard, [&](Kit k) {
            k.lathe({{r, -.42f}, {r, .0f}, {r, .5f}, {r, h - .03f}, {r - .003f, h - .016f}, {r - .012f, h - .006f}, {r - .028f, h}, {0, h + .003f}}, shell, 72);
            // Split flange cover, its gasket and set screws.
            k.lathe({{.138f, -.002f}, {.138f, .003f}, {.13f, .004f}}, rubber, 64);
            k.lathe({{.134f, .002f}, {.135f, .007f}, {.128f, .013f}, {.09f, .024f}, {r + .003f, .03f}, {r + .0025f, .042f}, {r, .043f}}, cover, 72);
            for (float a : {.4f, .4f + kPi}) k.rod(radial(a, r, .036f), radial(a, r + .006f, .036f), .0032f, iron, 10);
            for (int i = 0; i < 2; ++i) {
                float z = .73f + i * .1f;
                k.lathe({{r, z}, {r + .0009f, z + .0008f}, {r + .0009f, z + .0592f}, {r, z + .06f}}, i ? band : bandRed, 72);
            }
            for (float z : {.7f, .915f}) k.lathe({{r + .0002f, z}, {r - .0022f, z + .0012f}, {r - .0022f, z + .0038f}, {r + .0002f, z + .005f}}, iron, 72);
        });
        for (int i = 0; i < count; ++i) {
            Rng q(seed.child("post", i));
            float yaw = q.uniform() * kTwoPi, a = q.range(-.006f, .006f), b = q.range(-.006f, .006f), tone = q.range(.93f, 1.04f);
            // One post in the row has been nudged by a reversing van.
            if (i == 1) b += .03f * env.age + .12f * env.wind_damage;
            place(unit, Mat4::translation({postX(i), postY, walk}) * Mat4::rotation_x(a) * Mat4::rotation_y(b) * Mat4::rotation_z(yaw), tone);
        }
    }

    void covers() {
        auto k = mesh("Junction box lid", castings).in(Mat4::translation({-2.72f, -1.02f, walk + .001f}));
        for (float s : {-1.f, 1.f}) {
            k.box({s * .162f, 0, -.02f}, {.016f, .46f, .046f}, iron, .003f);
            k.box({0, s * .222f, -.02f}, {.31f, .016f, .046f}, iron, .003f);
            k.rod({0, s * .185f, 0}, {0, s * .185f, .005f}, .012f, cover, 6);
        }
        k.box({0, 0, -.02f}, {.304f, .424f, .046f}, iron, .002f);
        for (int j = 0; j < 13; ++j)
            for (int i = 0; i < 9; ++i) {
                Vec3 p{(i - 4) * .032f, (j - 6) * .032f, .0036f};
                if (std::abs(p.y) > .16f && std::abs(p.x) < .03f) continue;
                k.in(Mat4::translation(p) * Mat4::rotation_z((i + j) % 2 ? .785f : -.785f)).box({}, {.024f, .0065f, .0034f}, iron, .0013f);
            }
        auto m = mesh("Water shutoff lid", castings).at({2.62f, -1.45f, walk + .0015f});
        m.lathe({{.082f, -.05f}, {.082f, .002f}, {.079f, .003f}, {.066f, .003f}, {.065f, -.004f}}, iron, 56);
        m.lathe({{.063f, -.02f}, {.063f, .002f}, {.06f, .003f}, {0, .003f}}, iron, 56);
        for (int i = 0; i < 5; ++i) m.box({0, (i - 2) * .02f, .0036f}, {.09f - .012f * std::abs(i - 2), .007f, .002f}, iron, .0008f);
    }

    void surroundings() {
        litter(growth, reach > 3 ? 260 : 100, .005f, {{-reach, reach, kerbW + .01f, kerbW + .36f}, {-reach, reach, kerbW + .01f, kerbW + .2f}});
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
            float x = r.range(-reach, reach), y = kerbW + .6f * std::pow(r.uniform(), 2.3f), u = r.uniform();
            float size = .0018f + .009f * u * u * u, yaw = r.uniform() * kTwoPi, tone = r.range(.35f, 1.1f);
            if (gradient_noise(phase + Vec3{x, y, 0} * 1.7f) < -.12f) continue;
            place(grit[i % 4], Mat4::translation({x, y, .0045f + size * .3f}) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .75f, size * .6f}), tone);
        }
        auto t = tufts(growth);
        for (float s : {-1.f, 1.f}) {
            float a = s > 0 ? panel : -reach, b = s > 0 ? reach : -panel;
            weeds(t, s > 0 ? "kerb joint" : "kerb joint west", int(5 * reach), {a, b, .001f, .006f}, walk - .004f, .12f, .42f);
        }
        weeds(t, "gutter joint", int(5 * reach), {-reach, reach, kerbW, kerbW + .012f}, .002f, .1f, .36f);
        weeds(t, "course joint", int(3 * reach), {-reach, reach, rear - .003f, rear + .003f}, walk - .004f, .08f, .28f);
        float back = rear - 2.6f;
        weeds(t, "back edge", int(70 * reach), {-reach, reach, back - .42f, back - .01f}, walk - .03f, .6f, 1.7f);
        auto& h = out.terrain_hint;
        h.patch_radius = 17;
        h.slope_deg = 0;
        h.relief_amplitude = .08f;
        h.accent_radius = 0;
        h.grass_density = 2;
        h.preferred_camera_dist = 9;
        h.preferred_target_z = .3f;
        CutoutVolume pad;
        pad.blend_width = .2f;
        pad.center = {0, -8.9f, 0};
        pad.half_extents = {16.5f, 7.9f, 1};
        pad.target_z = walk - .035f;
        pad.surface_material = mat_id(B::SierraSoil);
        out.cutouts.push_back(pad);
        // Grade below the ramp stays under its lowest corner.
        pad.center = {0, -.9f, 0};
        pad.half_extents = {panel, .95f, 1};
        pad.target_z = -.06f;
        pad.blend_width = .15f;
        out.cutouts.push_back(pad);
        pad.center = {0, 8.1f, 0};
        pad.half_extents = {16.5f, 8, 1};
        pad.target_z = 0;
        pad.blend_width = .05f;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = AssetGeometry{};
    out.asset_name = "steel_bollards_curb_ramp";
    out.category = "structure.urban";
    out.estimated_mass_kg = 13800;
    Site s{out, seed, env, params};
    s.street();
    s.stones();
    s.pavingSlabs();
    s.warningMat();
    s.bollards();
    s.covers();
    s.surroundings();
    // Frame the six-metre ramp bay. The kerb line and walk run on past it so
    // the street does not end at the asset; set context=0 for the bare bay.
    s.finish({{-3, -3, -.42f}, {3, 2.3f, 1.18f}});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("steel_bollards_curb_ramp", "structure.urban",
                    "Flared accessible kerb ramp with tactile mat, granite kerb and stainless security bollards", generate_asset)
