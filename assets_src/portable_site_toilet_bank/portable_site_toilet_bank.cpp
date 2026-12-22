#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 Z{0, 0, 1};
constexpr Vec4 kSoil{.094f, .064f, .038f, .149f};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}

float bell(float x, float width) {
    return std::exp(-x * x / (width * width));
}

// The surface faces dP/du x dP/dv.
template <class F> Mesh grid(int nx, int ny, MaterialId id, PartId part, F point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
    for (int j = 0; j <= ny; j++)
        for (int i = 0; i <= nx; i++) {
            float u = float(i) / nx, v = float(j) / ny;
            SurfaceAttrs a;
            m.positions.push_back(point(u, v, a));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &s, float tint = 0) const { geom_ops::append_mesh(m, s, xf, tint); }
    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        local(Mat4::translation(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12, float tint = 0, float taper = 1) const {
        Basis f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, r * taper, length(b - a), n, 1, id, part), tint);
    }
};

struct Kit {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 37;

    PhysicalMaterial &tune(MaterialId id) {
        return const_cast<PhysicalMaterial &>(asset.custom_materials.get(id));
    }
    MaterialId finish(B source, const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(mat_id(source));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        // Capillary moisture dulls these finishes. The default film would glaze them.
        if (m.mat_class != MaterialClass::ThinGlass) m.coat_roughness = .75f;
        return asset.custom_materials.register_material(m);
    }
    // Coatings and plastics fade in soft hand-sized blotches.
    MaterialId coat(const char *name, Vec3 rgb, float nir, float rough) {
        auto id = finish(B::DarkInterior, name, rgb, nir, rough);
        auto &m = tune(id);
        m.micro_detail = D::StuccoTrowel;
        m.bump_scale = 2.6f;
        m.bump_strength = .012f;
        m.weathering_tint = {.17f, .135f, .095f};
        return id;
    }
    // Milled stock. The grain preset runs vertically and would cross flat boards.
    MaterialId timber(const char *name, Vec3 rgb, float nir, float rough) {
        auto id = finish(B::WeatheredTimber, name, rgb, nir, rough);
        auto &m = tune(id);
        m.micro_detail = D::StuccoTrowel;
        m.bump_scale = 9;
        m.bump_strength = .03f;
        return id;
    }
    Frame group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    void place(size_t group, Mat4 xf, float tone = 1) {
        InstanceState s;
        s.tint_scale = Vec3(tone);
        s.nir_scale = tone;
        asset.instances[group].add(xf, s);
    }

    // A thin graded blanket whose irregular rim feathers under the terrain pad.
    template <class F> void apron(PartId part, Vec3 center, Vec2 half, float res, F shade) {
        auto id = finish(B::SierraSoil, "compacted_earth", kSoil.xyz(), kSoil.w, .93f);
        tune(id).weathering_tint = kSoil.xyz() * 1.1f;
        std::vector<Vec4> color;
        auto g = grid(int(2 * half.x / res), int(2 * half.y / res), id, part, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{center.x + (2 * u - 1) * half.x, center.y + (2 * v - 1) * half.y, 0};
            float round = .5f * std::min(half.x, half.y);
            Vec2 d{std::abs(p.x - center.x) - half.x + round, std::abs(p.y - center.y) - half.y + round};
            float rim = round - length(Vec2{std::max(d.x, 0.f), std::max(d.y, 0.f)}) - std::min(0.f, std::max(d.x, d.y));
            rim += 1.1f * fbm(phase + p * .5f, 5) + .1f * gradient_noise(phase + p * 6) - .5f;
            float keep = smoothstep(.1f, 1.1f, rim);
            Vec4 c = kSoil;
            float z = shade(p, a, c) + .012f * fbm(phase + p * 2.3f, 4) + .004f * gradient_noise(phase + p * 17);
            color.push_back(mix(kSoil, c, keep));
            a.color_jitter = clampf(a.color_jitter + .7f * gradient_noise(phase + p * 2.37f), -1, 1);
            p.z = lerpf(-.085f, z + .006f, smoothstep(-.25f, .8f, rim));
            return p;
        });
        g.name = "Trodden ground";
        g.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(g));
    }
    // Sparse ruderal grass. The sampler returns a base point and its vigor in w.
    template <class F> void tufts(PartId part, int count, F sample) {
        CurveSet live, dry;
        live.name = "Green ruderal grass";
        dry.name = "Cured ruderal grass";
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = part;
        float green = saturate(.12f + .6f * env.moisture + .4f * bell(env.season - .3f, .18f));
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("tuft", i));
            Vec4 root = sample(r);
            if (root.w <= 0) continue;
            float size = root.w * r.range(.05f, .2f) * (1 - .8f * env.burn_severity);
            int blades = r.range_int(9, 26);
            bool fresh = r.chance(green);
            for (int j = 0; j < blades; j++) {
                Vec2 d = r.disk();
                Vec3 dir{d.x, d.y, 0}, base = root.xyz() + dir * (.03f + .12f * size) - Z * .02f;
                float h = size * r.range(.45f, 1.2f), w = r.range(.0009f, .0024f);
                Vec3 lean = dir * (h * r.range(.3f, 1.f));
                float tint = r.range(-.8f, .8f);
                auto &set = r.chance(.85f) == fresh ? live : dry;
                set.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * (h * (1 - .3f * length(d)))},
                               {w, w * .8f, .0001f}, tint);
            }
        }
        if (!live.empty()) asset.curves.push_back(std::move(live));
        if (!dry.empty()) asset.curves.push_back(std::move(dry));
    }
    std::vector<uint32_t> rocks{};
    void quarry(PartId part, Vec3 rgb, float nir, int detail) {
        auto id = finish(B::GravelRoad, "crushed_stone", rgb, nir, .88f);
        for (int i = 0; i < 7; i++) {
            Prototype p;
            p.name = "Crushed stone";
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = 14;
            o.fracture_strength = .42f;
            o.part = part;
            o.material = id;
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("rock", i), Vec3(1), o));
            rocks.push_back(asset.add_prototype(std::move(p)));
        }
    }
    static Mat4 tumble(Rng &r, Vec3 p, float size) {
        float yaw = r.range(0, kTwoPi), sy = r.range(.6f, .95f), sz = r.range(.42f, .75f);
        return Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(Vec3{1, sy, sz} * size);
    }
    static InstanceState fleck(Rng &r) {
        InstanceState s;
        float k = r.range(.5f, 1.25f), warm = r.range(-.07f, .1f);
        s.tint_scale = {k * (1 + warm), k, k * (1 - warm)};
        s.nir_scale = k;
        return s;
    }
    // Metre tiles share their stones, so a dense spread stays cheap.
    std::vector<size_t> spread{};
    void gravel(int perTile, Vec2 size) {
        for (int t = 0; t < 4; t++) {
            Prototype p;
            p.name = "Gravel tile";
            p.sub_instances.resize(rocks.size());
            for (size_t k = 0; k < rocks.size(); k++) p.sub_instances[k].prototype_index = rocks[k];
            for (int i = 0; i < perTile; i++) {
                Rng r(seed.child("tile", t).child(i));
                float px = r.range(-.5f, .5f), py = r.range(-.5f, .5f), q = r.uniform();
                float s = lerpf(size.x, size.y, q * q * q), pz = s * r.range(-.1f, .3f);
                Mat4 xf = tumble(r, {px, py, pz}, s);
                int kind = r.range_int(0, int(rocks.size()) - 1);
                p.sub_instances[kind].add(xf, fleck(r));
            }
            spread.push_back(repeat(std::move(p)));
        }
    }
    void tile(Rng &r, Vec3 p, bool rim) {
        int kind = r.range_int(0, 3), turn = r.range_int(0, 3);
        float tone = r.range(.92f, 1.08f);
        place(spread[kind], Mat4::translation(p) * Mat4::rotation_z(turn * kHalfPi), tone);
        if (!rim) return;
        // Skewed repeats break up the straight tile edge.
        float dx = r.range(-.3f, .3f), dy = r.range(-.3f, .3f), yaw = r.range(0, kTwoPi), size = r.range(.75f, 1.05f);
        place(spread[(kind + 1) % 4], at(p.x + dx, p.y + dy, p.z - .004f) * Mat4::rotation_z(yaw) * Mat4::scale({size, size, 1}), tone);
    }
    std::vector<size_t> loose{};
    void stone(Rng &r, Vec3 p, float size) {
        if (loose.empty())
            for (auto id : rocks) {
                asset.instances.emplace_back().prototype_index = id;
                loose.push_back(asset.instances.size() - 1);
            }
        Mat4 xf = tumble(r, p, size);
        int kind = r.range_int(0, int(loose.size()) - 1);
        asset.instances[loose[kind]].add(xf, fleck(r));
    }

    // Weather acts through instance state, so the whole asset is one placed body.
    void complete(float mass) {
        AttrBakeOptions o;
        o.ao_samples = 28;
        o.ao_radius = 1.1f;
        geom_ops::populate_surface_attrs(asset, o);
        // Rain shadows stay dusty. Without this the shader reads shelter as damp soil.
        for (auto &m : asset.meshes)
            if (m.name == "Trodden ground")
                for (auto &t : m.attrs) t.sky_exposure = std::max(t.sky_exposure, .9f);
        auto expose = [&](InstanceState &s) {
            s.weathering = .28f * wear;
            s.moisture = smoothstep(.4f, 1.1f, env.moisture);
            s.snow = saturate(env.snow_load);
            s.scorch = env.burn_severity;
        };
        for (auto &g : asset.instances)
            for (auto &s : g.states) expose(s);
        Prototype body;
        body.name = asset.asset_name;
        body.meshes = std::exchange(asset.meshes, {});
        body.curves = std::exchange(asset.curves, {});
        for (auto &m : body.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        InstanceState s;
        expose(s);
        auto id = repeat(std::move(body));
        asset.instances[id].add(Mat4{}, s);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

struct Sanitation : Kit {
    static constexpr float kDeck = .24f, kWall = 1.86f, kHalfW = .555f, kHalfD = .585f;
    int units = int(clampf(std::round(params.get_float("units", 4)), 1, 10));
    bool wash = params.get_float("handwash", 1) > .5f;
    float pitch = clampf(params.get_float("spacing", 1.225f), 1.16f, 2);
    float span = float(units) * pitch + (wash ? .96f : 0);
    float eave = kDeck + kWall;

    PartId shells = asset.register_part("Molded cabin walls", "portable_toilet.wall");
    PartId doors = asset.register_part("Louvered doors", "portable_toilet.door");
    PartId latches = asset.register_part("Latches and hinges", "portable_toilet.hardware");
    PartId roofs = asset.register_part("Translucent roofs", "portable_toilet.roof");
    PartId stacks = asset.register_part("PVC vent stacks", "portable_toilet.vent");
    PartId inside = asset.register_part("Tank and seat", "portable_toilet.interior");
    PartId skids = asset.register_part("Timber skids", "portable_toilet.skid");
    PartId sink = asset.register_part("Handwash station", "portable_toilet.sink");
    PartId pad = asset.register_part("Gravel pad", "ground.gravel");
    PartId weeds = asset.register_part("Pad edge grass", "vegetation.grass");

    const Vec4 cobalt{.005f, .046f, .185f, .28f}, forest{.012f, .062f, .03f, .24f}, tan_{.32f, .225f, .125f, .42f}, ash{.21f, .213f, .21f, .3f};
    MaterialId poly(const char *name, Vec4 c, float rough) {
        auto id = coat(name, c.xyz(), c.w, rough);
        tune(id).ior = 1.52f;
        tune(id).subsurface = .2f;
        tune(id).density_kg_m3 = 950;
        tune(id).combustibility = .45f;
        // Tone travels with the mesh, so the shader adds no blotches.
        tune(id).bump_strength = .02f;
        tune(id).bump_scale = 21;
        return id;
    }
    MaterialId shell = poly("molded_polyethylene", {.2f, .2f, .2f, .3f}, .47f);
    MaterialId blue = poly("cobalt_polyethylene", cobalt, .46f);
    MaterialId green = poly("forest_polyethylene", forest, .46f);
    MaterialId sand = poly("sandstone_polyethylene", tan_, .5f);
    MaterialId grey = poly("grey_polyethylene", ash, .5f);
    MaterialId base = poly("skid_pan_polyethylene", {.036f, .036f, .037f, .05f}, .62f);
    MaterialId white = poly("white_polyethylene", {.52f, .52f, .5f, .52f}, .45f);
    MaterialId pvc = coat("black_pvc", {.021f, .021f, .022f}, .03f, .4f);
    MaterialId rubber = coat("pump_rubber", {.028f, .027f, .026f}, .036f, .85f);
    MaterialId zinc = finish(B::GalvanizedSteel, "galvanized_hardware", {.34f, .34f, .33f}, .32f, .46f);
    MaterialId steel = finish(B::GalvanizedSteel, "stainless_fittings", {.46f, .46f, .45f}, .46f, .3f);
    MaterialId vacant = coat("vacant_green", {.02f, .3f, .06f}, .3f, .4f);
    MaterialId busy = coat("occupied_red", {.5f, .018f, .014f}, .5f, .4f);
    MaterialId blueInk = coat("sign_blue", {.02f, .07f, .27f}, .25f, .45f);
    MaterialId pine = timber("skid_timber", {.215f, .158f, .1f}, .36f, .86f);
    MaterialId rust = mat_id(B::RustedSteel), dark = mat_id(B::DarkInterior);
    MaterialId dome = roofing();

    MaterialId roofing() {
        auto m = asset.custom_materials.get(mat_id(B::LiveGrass));
        m.name = "translucent_roof_sheet";
        m.micro_detail = D::None;
        m.bump_strength = 0;
        m.reflectance = Spectrum12::from_rgb_and_nir({.49f, .5f, .485f}, .5f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.25f, .26f, .25f}, .32f);
        m.roughness = .42f;
        m.ior = 1.5f;
        m.coat_weight = .12f;
        m.coat_roughness = .3f;
        m.subsurface = 0;
        m.weathering_tint = {.23f, .205f, .15f};
        m.density_kg_m3 = 950;
        m.combustibility = .45f;
        return asset.custom_materials.register_material(m);
    }

    Mesh *skin = nullptr;
    // Molded sheet in a vertical frame: x across, y outward, z up. Tone holds mud, fading and rain tracks.
    template <class F> void sheet(Mat4 xf, float half, float lo, float hi, float res, Vec4 colour, float worn, PartId part, Seed key, F relief) {
        Vec3 n = Rng(key).unit_sphere() * 27;
        std::vector<Vec4> tone;
        auto g = grid(int(2 * half / res), int((hi - lo) / res), shell, part, [&](float u, float v, SurfaceAttrs &a) {
            float x = lerpf(half, -half, u), z = lerpf(lo, hi, v), y = relief(x, z);
            Vec3 q = n + Vec3{x, 0, z};
            float up = std::max(0.f, z - kDeck);
            float splash = std::exp(-up / .13f) * (.45f + .9f * saturate(.5f + fbm(q * 5.f, 4))) + .5f * smoothstep(.3f, .5f, gradient_noise(q * 38) + .35f * std::exp(-up / .3f)) * std::exp(-up / .35f);
            float track = std::max(0.f, fbm(n + Vec3{x * 14, 0, z * .6f}, 3) + .02f) * (.4f + .6f * smoothstep(kDeck, eave, z));
            float film = .16f + .22f * fbm(q * 1.6f, 4);
            float dirt = saturate(wear * (1.05f * splash + .75f * track + film));
            // Chalking lifts pigment on high, sunlit skin.
            Vec4 c = mix(colour, {.3f, .3f, .29f, .36f}, worn * wear * (.05f + .08f * smoothstep(.9f, 2.1f, z) + .1f * fbm(q * 2.2f, 3)));
            // Scuffs catch on the raised ribs.
            float scuff = smoothstep(.33f, .46f, gradient_noise(q * Vec3{6, 1, 31}) + .5f * gradient_noise(q * 13)) * smoothstep(-.004f, .004f, y);
            c = mix(c, {.34f, .34f, .33f, .4f}, .28f * wear * scuff);
            tone.push_back(mix(c, {.215f, .163f, .108f, .26f}, .82f * dirt));
            a.color_jitter = .14f * gradient_noise(q * 2.8f);
            return Vec3{x, y, z};
        });
        g.vertex_albedo = std::move(tone);
        g.double_sided = true;
        geom_ops::append_mesh(*skin, g, xf);
    }

    static float inset(float x, float z, float hx, float z0, float z1, float soft) {
        float d = std::min({hx - std::abs(x), z - z0, z1 - z});
        return smoothstep(0, soft, d);
    }

    size_t rivet = 0, lag = 0;
    void fixings() {
        Prototype p;
        p.name = "Aluminum rivet";
        Frame f{p.meshes.emplace_back(), latches};
        f.rod({0, 0, -.002f}, {0, 0, .0025f}, .0075f, steel, 12, 0, .8f);
        f.rod({0, 0, .002f}, {0, 0, .0032f}, .0028f, dark, 8);
        rivet = repeat(std::move(p));
        Prototype q;
        q.name = "Skid lag bolt";
        Frame g{q.meshes.emplace_back(), skids};
        g.rod({0, 0, 0}, {0, 0, .004f}, .022f, zinc, 16);
        g.rod({0, 0, .003f}, {0, 0, .015f}, .0125f, zinc, 6);
        lag = repeat(std::move(q));
    }

    void slats(Frame f, float half, float z0, int count, float step, MaterialId id) {
        // Louver blades shed rain outward over a dark opening.
        f.box({0, -.012f, z0 + .5f * float(count - 1) * step}, {2 * half + .01f, .004f, float(count) * step + .012f}, dark);
        for (int k = 0; k < count; k++) f.offset(0, .001f, z0 + k * step).local(Mat4::rotation_x(-.62f)).box({}, {2 * half, .032f, .0045f}, id, .0012f);
    }

    void cabin(Frame f, Seed key, Vec4 colour, MaterialId trim, bool occupied, float swing) {
        Rng r(key);
        float worn = r.range(.6f, 1.5f);
        // Skid pan with forklift pockets.
        auto pan = f.as(skids);
        pan.box({0, 0, kDeck - .05f}, {2 * kHalfW + .05f, 2 * kHalfD + .05f, .095f}, base, .014f);
        for (float s : {-1.f, 1.f})
            for (float t : {-.27f, .27f}) pan.box({t, s * (kHalfD + .024f), kDeck - .052f}, {.19f, .004f, .048f}, dark);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) place(lag, pan.xf * at(s * (kHalfW + .005f), t * .33f, kDeck - .0035f));

        auto wall = [&](int k) {
            constexpr float yaw[] = {0, -kHalfPi, kPi, kHalfPi};
            return f.local(Mat4::rotation_z(yaw[k]) * at(0, k & 1 ? kHalfW : kHalfD, 0));
        };
        // Sides and rear: two recessed fields with drawn horizontal ribs.
        for (int k = 1; k < 4; k++) {
            float half = (k & 1 ? kHalfD : kHalfW) - .045f;
            auto w = wall(k);
            sheet(w.xf, half, kDeck - .005f, eave, .0165f, colour, worn, shells, key.child("wall", k), [&](float x, float z) {
                float low = inset(x, z, half - .05f, kDeck + .1f, kDeck + .84f, .022f), high = inset(x, z, half - .05f, kDeck + .93f, eave - .3f, .022f);
                float field = std::max(low, high), rib = std::pow(.5f + .5f * std::cos(kTwoPi * (z - kDeck) / .092f), 1.6f);
                float stand = .55f * field * bell(std::remainder(x, .30f), .018f);
                float can = .003f * gradient_noise(phase + Vec3{x * 3 + k * 7.f, z * 2.6f, f.xf.m[3]});
                return -.02f * field + .0145f * field * rib + .012f * stand + can * (1 - field * .5f);
            });
            auto g = w.as(shells);
            slats(g.offset(0, .002f, 0), half - .1f, eave - .235f, 6, .032f, trim);
            for (float z : {eave - .27f, eave - .04f}) g.box({0, .006f, z}, {2 * half - .12f, .012f, .022f}, trim, .004f);
            for (float s : {-1.f, 1.f}) g.box({s * (half - .07f), .006f, eave - .155f}, {.022f, .012f, .24f}, trim, .004f);
            for (float s : {-1.f, 1.f})
                for (int j = 0; j < 8; j++) place(rivet, w.xf * at(s * (half + .012f), .0165f, kDeck + .12f + j * .235f) * Mat4::rotation_x(-kHalfPi));
        }
        // Extruded corner posts and a perimeter header lock the sheets together.
        auto g = f.as(shells);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) {
                g.box({s * (kHalfW - .022f), t * (kHalfD - .022f), (kDeck + eave) / 2}, {.076f, .076f, kWall}, trim, .017f, r.range(-.15f, .15f));
                g.box({s * (kHalfW - .012f), t * (kHalfD - .012f), kDeck + .03f}, {.09f, .09f, .06f}, trim, .014f);
            }
        for (float s : {-1.f, 1.f}) {
            g.box({0, s * (kHalfD - .015f), eave - .012f}, {2 * kHalfW - .02f, .06f, .056f}, trim, .012f);
            g.box({s * (kHalfW - .015f), 0, eave - .012f}, {.06f, 2 * kHalfD - .02f, .056f}, trim, .012f);
        }

        // Door surround and leaf.
        constexpr float leaf = .365f;
        float sillZ = kDeck + .045f, headZ = eave - .1f;
        auto front = wall(0);
        auto face = front.as(shells);
        for (float s : {-1.f, 1.f}) face.box({s * (leaf + .068f), -.018f, (sillZ + headZ) / 2}, {.125f, .052f, headZ - sillZ + .09f}, trim, .009f);
        face.box({0, -.018f, eave - .065f}, {2 * leaf + .25f, .052f, .085f}, trim, .009f);
        face.box({0, -.006f, kDeck + .02f}, {2 * leaf + .06f, .09f, .042f}, base, .008f);
        for (float s : {-1.f, 1.f})
            for (int j = 0; j < 7; j++) place(rivet, front.xf * at(s * (leaf + .105f), .0085f, kDeck + .16f + j * .265f) * Mat4::rotation_x(-kHalfPi));
        // The hinge is on local -x, so an open leaf swings toward the viewer.
        auto d = front.local(at(-leaf, .006f, 0) * Mat4::rotation_z(swing) * at(leaf, 0, 0)).as(doors);
        d.box({0, -.013f, (sillZ + headZ) / 2}, {2 * leaf - .012f, .012f, headZ - sillZ - .012f}, trim, .003f);
        sheet(d.xf, leaf - .004f, sillZ + .004f, headZ - .004f, .0125f, colour, worn, doors, key.child("door"), [&](float x, float z) {
            float low = inset(x, z, leaf - .06f, sillZ + .29f, sillZ + .76f, .018f), mid = inset(x, z, leaf - .06f, sillZ + .84f, headZ - .34f, .018f);
            float vert = std::pow(.5f + .5f * std::cos(kTwoPi * x / .076f), 1.5f), rim = 1 - inset(x, z, leaf - .012f, sillZ + .012f, headZ - .012f, .012f);
            return .012f - .02f * std::max(low, mid) + .013f * low * vert - .008f * rim + .0015f * gradient_noise(phase + Vec3{x * 4, z * 3, 9});
        });
        slats(d.offset(0, .0165f, 0), leaf - .09f, sillZ + .08f, 5, .034f, trim);
        slats(d.offset(0, .0165f, 0), leaf - .09f, headZ - .255f, 6, .034f, trim);
        for (float z : {sillZ + .148f, headZ - .17f}) {
            float tall = z < 1 ? .2f : .235f;
            for (float s : {-1.f, 1.f}) d.box({s * (leaf - .078f), .018f, z}, {.022f, .014f, tall}, trim, .004f), d.box({0, .018f, z + s * tall / 2}, {2 * leaf - .135f, .014f, .02f}, trim, .004f);
        }
        // Rotary latch with its indicator window, pull and spring hinge.
        auto h = d.as(latches);
        float lx = leaf - .052f, lz = kDeck + .93f;
        h.box({lx - .01f, .02f, lz}, {.092f, .02f, .17f}, base, .008f);
        h.box({lx - .01f, .0312f, lz + .045f}, {.062f, .004f, .03f}, white, .001f);
        h.box({lx - .01f, .0336f, lz + .045f}, {.052f, .003f, .021f}, occupied ? busy : vacant);
        h.rod({lx - .01f, .028f, lz - .03f}, {lx - .01f, .042f, lz - .03f}, .02f, base, 20);
        h.box({lx - .01f, .047f, lz - .03f}, {.012f, .012f, .05f}, base, .003f);
        for (float s : {-1.f, 1.f}) h.rod({lx - .013f, .014f, lz - .16f + s * .055f}, {lx - .013f, .052f, lz - .16f + s * .055f}, .0075f, base, 10);
        h.rod({lx - .013f, .05f, lz - .225f}, {lx - .013f, .05f, lz - .095f}, .0095f, base, 12);
        for (float z : {sillZ + .16f, (sillZ + headZ) / 2, headZ - .16f}) {
            h.rod({-leaf - .004f, .014f, z - .05f}, {-leaf - .004f, .014f, z + .05f}, .0085f, zinc, 12);
            h.box({-leaf + .034f, .0125f, z}, {.06f, .004f, .075f}, zinc, .001f);
            for (float s : {-.022f, .022f}) h.rod({-leaf + .044f, .014f, z + s}, {-leaf + .044f, .018f, z + s}, .0055f, steel, 8);
        }
        // Pictogram plate and a blank service label.
        auto sign = d.offset(-.01f, .0002f, sillZ + 1.12f).as(latches);
        sign.box({0, -.002f, 0}, {.17f, .012f, .21f}, white, .003f);
        for (float s : {-1.f, 1.f}) {
            auto m = sign.offset(s * .037f, .0045f, 0);
            m.rod({0, 0, .062f}, {0, .0016f, .062f}, .0125f, blueInk, 16);
            m.box({0, 0, .015f}, {.034f, .0025f, .062f}, blueInk);
            if (s > 0) m.box({0, 0, -.026f}, {.05f, .0025f, .034f}, blueInk);
            for (float t : {-.0085f, .0085f}) m.box({t, 0, -.05f}, {.0125f, .0025f, .07f}, blueInk);
        }
        d.as(latches).box({-.12f, .0006f, sillZ + .93f}, {.11f, .01f, .065f}, white, .001f, -.5f);

        fittings(f, key.child("fit"));
        cap(f, key.child("roof"));
        // The holding-tank stack climbs the rear wall and clears the ridge.
        auto v = f.as(stacks);
        float vx = -kHalfW + .17f, vy = -kHalfD - .05f, lean = r.range(-.012f, .012f), top = eave + .47f;
        v.rod({vx, vy, kDeck + .34f}, {vx + lean, vy, top}, .0445f, pvc, 28);
        v.rod({vx, vy, kDeck + .42f}, {vx, vy + .1f, kDeck + .34f}, .046f, pvc, 24);
        for (float z : {kDeck + .37f, kDeck + 1.12f, eave - .12f}) v.rod({vx, vy, z - .035f}, {vx, vy, z + .035f}, .0505f, pvc, 28, -.2f);
        v.offset(vx + lean, vy, top - .02f).add(geom_ops::make_hollow_cylinder(.046f, .056f, .05f, 28, 1, pvc, stacks));
        for (int k = 0; k < 4; k++) {
            float t = k * kHalfPi + .5f;
            v.box({vx + lean + .05f * std::cos(t), vy + .05f * std::sin(t), top + .045f}, {.008f, .008f, .06f}, pvc);
        }
        v.rod({vx + lean, vy, top + .072f}, {vx + lean, vy, top + .1f}, .078f, pvc, 28, 0, .55f);
        for (float z : {kDeck + .82f, eave - .32f}) {
            v.box({vx, vy + .018f, z}, {.15f, .05f, .026f}, zinc, .002f);
            for (float s : {-1.f, 1.f}) place(rivet, f.xf * at(vx + s * .063f, vy - .007f, z) * Mat4::rotation_x(kHalfPi));
        }
    }

    void fittings(Frame f, Seed key) {
        auto g = f.as(inside);
        g.box({0, 0, kDeck + .004f}, {2 * kHalfW - .1f, 2 * kHalfD - .1f, .012f}, base, .003f);
        g.box({0, -.33f, kDeck + .23f}, {2 * kHalfW - .12f, .44f, .46f}, grey, .025f);
        // Seat ring over an open drop.
        g.offset(.05f, -.31f, kDeck + .461f).add(grid(40, 14, white, inside, [](float u, float v, SurfaceAttrs &) {
            float t = u * kTwoPi, q = v * kTwoPi, ring = .155f + .042f * std::cos(q);
            return Vec3{ring * std::cos(t), 1.18f * ring * std::sin(t), .008f + .016f * std::sin(q)};
        }));
        g.rod({.05f, -.31f, kDeck + .459f}, {.05f, -.31f, kDeck + .464f}, .128f, dark, 28);
        g.box({kHalfW - .12f, .08f, kDeck + .72f}, {.12f, .3f, .24f}, grey, .035f);
        g.rod({-kHalfW + .13f, -.08f, kDeck + .78f}, {-kHalfW + .13f, .06f, kDeck + .78f}, .06f, white, 24);
    }

    // Hipped cap: a rolled skirt, pressed ribs and a ridge vent.
    void cap(Frame f, Seed key) {
        Vec3 n = Rng(key).unit_sphere() * 19;
        constexpr float hx = kHalfW + .045f, hy = kHalfD + .045f;
        auto g = f.as(roofs).offset(0, 0, eave + .012f);
        auto top = grid(84, 88, dome, roofs, [&](float u, float v, SurfaceAttrs &a) {
            float x = (2 * u - 1) * hx, y = (2 * v - 1) * hy;
            float in = std::min(hx - std::abs(x), hy - std::abs(y));
            float rise = std::min(1.f, std::max(0.f, in - .035f) / .43f), flat = smoothstep(0, .03f, in);
            float z = .058f * flat + .205f * (rise - .16f * smoothstep(.75f, 1, rise) * (1 - rise) * 4);
            float rib = std::abs(x) / hx > std::abs(y) / hy ? y : x;
            z += .011f * bell(std::remainder(rib, .19f), .026f) * smoothstep(.06f, .13f, in) * (1 - smoothstep(.36f, .43f, in));
            z += .003f * gradient_noise(n + Vec3{x * 3, y * 3, 0});
            float dust = saturate(.4f + 1.2f * fbm(n + Vec3{x, y, 0} * 3.4f, 4)) + .9f * std::exp(-in / .05f);
            a.wear = .5f * wear * dust;
            a.color_jitter = .25f * gradient_noise(n + Vec3{x, y, 1} * 5);
            return Vec3{x, y, z};
        });
        top.double_sided = true;
        g.add(top);
        for (float s : {-1.f, 1.f}) {
            g.box({0, s * hy, -.012f}, {2 * hx + .012f, .012f, .052f}, white, .005f, -.1f);
            g.box({s * hx, 0, -.012f}, {.012f, 2 * hy - .01f, .052f}, white, .005f, -.1f);
        }
        g.box({0, 0, .262f}, {.17f, .24f, .03f}, white, .012f, -.2f);
        for (float s : {-1.f, 1.f})
            for (float t : {-.4f, 0.f, .4f}) {
                place(rivet, g.xf * at(s * (hx + .006f), t, -.012f) * Mat4::rotation_y(s * kHalfPi));
                place(rivet, g.xf * at(t, s * (hy + .006f), -.012f) * Mat4::rotation_x(-s * kHalfPi));
            }
    }

    void station(Frame f, Seed key) {
        // Twin basins face front and rear around a shared supply column.
        constexpr float half = .36f, deep = .37f, z0 = kDeck, rim = kDeck + .82f;
        f.as(skids).box({0, 0, z0 - .05f}, {2 * half + .04f, 2 * deep + .04f, .095f}, base, .014f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) place(lag, f.xf * at(s * (half + .002f), t * .27f, z0 - .0035f));
        for (int k = 0; k < 4; k++) {
            float w = k & 1 ? deep : half, out = k & 1 ? half : deep;
            auto side = f.local(Mat4::rotation_z(k * -kHalfPi) * at(0, out - .012f, 0));
            sheet(side.xf, w - .012f, z0 - .004f, rim - .05f, .0135f, ash, 1, sink, key.child("panel", k), [&](float x, float z) {
                float field = inset(x, z, w - .075f, z0 + .1f, rim - .13f, .025f);
                return -.018f * field + .008f * field * std::pow(.5f + .5f * std::cos(kTwoPi * x / .11f), 2.f);
            });
        }
        auto g = f.as(sink);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) g.rod({s * (half - .035f), t * (deep - .035f), z0 - .004f}, {s * (half - .035f), t * (deep - .035f), rim - .03f}, .036f, grey, 20);
        // One pressed deck carries both bowls.
        auto bowl = grid(96, 100, grey, sink, [&](float u, float v, SurfaceAttrs &a) {
            float x = (2 * u - 1) * (half + .025f), y = (2 * v - 1) * (deep + .025f), dip = 0;
            for (float s : {-1.f, 1.f}) {
                float q = std::pow(std::pow(std::abs(x) / .235f, 2.8f) + std::pow(std::abs(y - s * .215f) / .125f, 2.8f), 1 / 2.8f);
                dip += .125f * smoothstep(1.02f, .45f, q) - .006f * bell(q - 1.07f, .06f);
            }
            float edge = std::min(half + .025f - std::abs(x), deep + .025f - std::abs(y));
            a.color_jitter = .3f * gradient_noise(phase + Vec3{x, y, 0} * 6) - 2 * dip;
            a.moisture = .6f * smoothstep(.05f, .11f, dip);
            return Vec3{x, y, rim - dip - .03f * (1 - smoothstep(0, .022f, edge))};
        });
        bowl.double_sided = true;
        g.add(bowl);
        g.box({0, 0, rim + .22f}, {.44f, .13f, .5f}, grey, .03f);
        g.box({0, 0, rim + .485f}, {.47f, .16f, .036f}, grey, .013f, .3f);
        for (float s : {-1.f, 1.f}) {
            auto c = g.local(Mat4::rotation_z(s > 0 ? 0 : kPi));
            for (float t : {-.115f, .115f}) {
                c.box({t, .1f, rim + .33f}, {.13f, .075f, .19f}, white, .014f, t);
                c.box({t, .138f, rim + .26f}, {.05f, .02f, .03f}, base, .005f);
            }
            c.box({0, .085f, rim + .33f}, {.075f, .05f, .16f}, base, .01f);
            // Bent spout, drain grate and foot pump.
            Vec3 a{0, .066f, rim + .1f}, b{0, .125f, rim + .135f}, e{0, .185f, rim + .115f}, t{0, .197f, rim + .075f};
            c.rod(a, b, .0085f, steel, 14);
            c.rod(b, e, .0085f, steel, 14);
            c.rod(e, t, .0085f, steel, 14);
            c.rod({0, .215f, rim - .127f}, {0, .215f, rim - .121f}, .024f, steel, 20);
            for (float x : {-.012f, 0.f, .012f}) c.rod({x, .215f, rim - .1215f}, {x, .215f, rim - .1205f}, .0035f, dark, 8);
            c.box({0, deep + .055f, z0 + .035f}, {.14f, .13f, .026f}, steel, .004f);
            c.box({0, deep + .05f, z0 + .075f}, {.105f, .11f, .035f}, rubber, .016f);
            for (int k = -2; k <= 2; k++) c.box({k * .019f, deep + .05f, z0 + .094f}, {.006f, .09f, .004f}, rubber, .001f);
        }
        // Filler caps on the fresh-water shoulder.
        g.rod({half - .075f, 0, rim - .002f}, {half - .075f, 0, rim + .022f}, .042f, base, 24);
        g.rod({-half + .075f, 0, rim - .002f}, {-half + .075f, 0, rim + .022f}, .042f, blueInk, 24);
    }

    void bank() {
        Mesh body;
        body.name = "Weathered polyethylene skins";
        skin = &body;
        auto f = group("Cabins and handwash", shells);
        float x0 = -span / 2;
        struct Livery { Vec4 colour; MaterialId trim; };
        const Livery colours[] = {{cobalt, blue}, {cobalt, blue}, {forest, green}, {tan_, sand}};
        for (int i = 0; i < units; i++) {
            Rng r(seed.child("cabin", i));
            float dx = r.range(-.014f, .014f), dy = r.range(-.025f, .025f), yaw = r.range(-.014f, .014f);
            bool occupied = i % 4 == 1;
            // One closer has failed, leaving that leaf ajar.
            float swing = i % 4 == 3 ? .46f + .5f * env.wind_damage : 0;
            auto &c = colours[i % 4];
            cabin(f.local(at(x0 + (i + .5f) * pitch + dx, dy, 0) * Mat4::rotation_z(yaw)), seed.child("body", i), c.colour, c.trim, occupied, swing);
        }
        if (wash) station(f.local(at(span / 2 - .44f, .06f, 0) * Mat4::rotation_z(-.03f)), seed.child("wash"));
        asset.meshes.push_back(std::move(body));
        skin = nullptr;
        // Paired runners take every pan, with crossers under the seams.
        auto s = group("Timber skids", skids);
        for (float y : {-.36f, .36f}) {
            Rng r(seed.child("runner", y > 0));
            float cut = r.range(-.5f, .5f), t0 = r.range(-.4f, .4f), t1 = r.range(-.4f, .4f);
            s.box({(x0 - .1f + cut) / 2, y, .062f}, {cut - x0 + .1f - .004f, .14f, .14f}, pine, .007f, t0);
            s.box({(span / 2 + .1f + cut) / 2, y, .062f}, {span / 2 + .1f - cut - .004f, .14f, .14f}, pine, .007f, t1);
            for (float e : {x0 - .1f, span / 2 + .1f}) {
                float dir = e < 0 ? -1.f : 1.f;
                s.rod({e - dir * .09f, y - .075f, .07f}, {e - dir * .09f, y + .075f, .07f}, .014f, rust, 12);
            }
            s.box({cut, y + .073f * (y > 0 ? 1.f : -1.f), .07f}, {.32f, .006f, .09f}, zinc, .001f);
            for (float t : {-.11f, -.045f, .045f, .11f}) place(rivet, at(cut + t, y + .076f * (y > 0 ? 1.f : -1.f), .07f) * Mat4::rotation_x(y > 0 ? -kHalfPi : kHalfPi) * Mat4::scale(1.6f));
        }
        for (int i = 0; i <= units; i++) {
            Rng r(seed.child("crosser", i));
            float x = clampf(x0 + i * pitch, x0 + .03f, span / 2 - .05f);
            s.box({x, 0, .1335f}, {.09f, 1.2f, .016f}, pine, .004f, r.range(-.7f, .5f));
        }
    }

    void ground() {
        float hx = span / 2 + .55f, hy = 1.55f, cy = .25f, gx = hx + .55f, gy = hy + .55f;
        apron(pad, {0, cy, 0}, {gx, gy}, .035f, [&](Vec3 p, SurfaceAttrs &a, Vec4 &c) {
            float edge = std::max(std::abs(p.x) - hx, std::abs(p.y - cy) - hy) + .45f * gradient_noise(phase + p * 1.9f);
            float rock = smoothstep(.3f, -.25f, edge), damp = smoothstep(.1f, .42f, fbm(phase + p * .8f, 4)), foot = 0;
            // Boots polish a path to every door, and the sink drips at its feet.
            for (int i = 0; i < units; i++) foot = std::max(foot, bell(p.x + span / 2 - (i + .5f) * pitch, .3f) * bell(p.y - 1.05f, .42f));
            float drip = wash ? bell(p.x - span / 2 + .44f, .3f) * bell(p.y - .72f, .25f) : 0;
            c = mix({.12f, .083f, .052f, .18f}, {.17f, .154f, .128f, .205f}, rock);
            c = mix(c, {.078f, .055f, .036f, .12f}, saturate(.4f * damp + .6f * foot + .8f * drip));
            a.moisture = saturate(env.moisture * .4f * damp + .7f * drip);
            return .012f - .016f * foot;
        });
        int nx = int(std::round(2 * hx)), ny = int(std::round(2 * hy));
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                Rng r(seed.child("spread", j * 64 + i));
                tile(r, {i + .5f - .5f * nx, cy + j + .5f - .5f * ny, .014f}, !i || !j || i == nx - 1 || j == ny - 1);
            }
        for (int i = 0; i < 2600; i++) {
            Rng r(seed.child("ballast", i));
            float x = r.range(-gx, gx), y = r.range(-gy, gy), q = r.uniform(), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            float out = std::max(std::abs(x) - .5f * nx, std::abs(y) - .5f * ny), size = .006f + .024f * q * q * q;
            if (rim < .16f || out < -.08f || !r.chance(std::exp(-std::max(out, 0.f) / .25f))) continue;
            stone(r, {x, y + cy, .004f}, size);
        }
        tufts(weeds, 190, [&](Rng &r) {
            float x = r.range(-gx, gx), y = r.range(-gy, gy), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            bool rear = std::abs(y + cy + .72f) < .12f && std::abs(x) < span / 2, ok = r.chance(saturate(smoothstep(.75f, .15f, rim) + .35f * float(rear)));
            return Vec4{x, y + cy, 0, ok ? r.range(.6f, 1.5f) : 0};
        });
    }

    void build() {
        asset.meshes.reserve(24);
        tune(steel).metallic = .8f;
        tune(zinc).metallic = .6f;
        tune(zinc).weathering_tint = {.16f, .12f, .085f};
        for (auto id : {pvc, rubber, base}) tune(id).weathering_tint = {.07f, .057f, .043f};
        quarry(pad, {.215f, .198f, .17f}, .25f, 2);
        gravel(900, {.006f, .021f});
        fixings();
        bank();
        ground();
        CutoutVolume cut;
        cut.center = {0, .25f, 0};
        cut.half_extents = {span / 2 + 1.05f, 2.05f, 1};
        cut.target_z = -.05f;
        cut.blend_width = 2;
        asset.cutouts.push_back(cut);
        auto &h = asset.terrain_hint;
        h.patch_radius = 28;
        h.accent_radius = 0;
        h.slope_deg = .7f;
        h.relief_amplitude = .22f;
        h.grass_density = .5f;
        h.preferred_camera_dist = 6;
        h.preferred_target_z = 1.15f;
        complete(105.f * float(units) + (wash ? 140.f : 0) + 160);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "portable_site_toilet_bank";
    asset.category = "structure.construction";
    Sanitation{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("portable_site_toilet_bank", "structure.construction",
                    "Row of molded polyethylene jobsite restrooms with translucent roofs, vent stacks and a dual-basin handwash station",
                    generate)
