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
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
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
    // Local z follows the member, local y leans toward the hint.
    Frame along(Vec3 a, Vec3 b, Vec3 hint = Z) const {
        Vec3 dir = normalize(b - a), side = normalize(cross(hint, dir));
        return local(Mat4::from_basis(side, cross(dir, side), dir, (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, Vec2 size, MaterialId id, float bevel = 0, float tint = 0, Vec3 hint = Z) const {
        along(a, b, hint).box({}, {size.x, size.y, length(b - a)}, id, bevel, tint);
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
    void board(Frame f, Seed key, Vec3 a, Vec3 b, Vec2 size, MaterialId id, Vec3 hint = Z) {
        Rng r(key);
        float tint = r.range(-.8f, .7f), roll = r.range(-.006f, .006f);
        f.along(a, b, hint).local(Mat4::rotation_z(roll)).box({}, {size.x, size.y, length(b - a)}, id, .003f, tint);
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

struct Scaffold : Kit {
    static constexpr float kTube = .0242f, kLift = 2.13f, kJack = .34f;
    int bays = int(clampf(std::round(params.get_float("length", 14) / 2.33f), 2, 12));
    int tiers = int(clampf(std::round(params.get_float("height", 10) / 2.4f), 1, 7));
    float hx = .5f * clampf(params.get_float("length", 14), 4, 30), wide = clampf(params.get_float("width", 1.52f), .9f, 2);
    float bay = 2 * hx / bays, hy = wide / 2;
    int stairBay = std::max(0, bays - 2);

    PartId standards = asset.register_part("Galvanized standards", "scaffold.standard");
    PartId ledgers = asset.register_part("Ledgers and guardrails", "scaffold.ledger");
    PartId braces = asset.register_part("Cross braces and rakers", "scaffold.brace");
    PartId joints = asset.register_part("Couplers and wedges", "scaffold.connection");
    PartId planks = asset.register_part("Scaffold planks", "scaffold.deck");
    PartId boards = asset.register_part("Toe boards", "scaffold.toe_board");
    PartId stairs = asset.register_part("Internal stair flights", "scaffold.stairs");
    PartId nets = asset.register_part("Debris safety netting", "scaffold.netting");
    PartId bases = asset.register_part("Screw jacks and mudsills", "scaffold.base");
    PartId gear = asset.register_part("Mason supplies", "object.construction");
    PartId pad = asset.register_part("Compacted ground", "ground.construction");
    PartId weeds = asset.register_part("Edge weeds", "vegetation.grass");

    MaterialId zinc = finish(B::GalvanizedSteel, "galvanized_tube", {.36f, .365f, .365f}, .33f, .48f);
    MaterialId cast = finish(B::GalvanizedSteel, "forged_coupler", {.23f, .22f, .2f}, .24f, .55f);
    MaterialId alu = finish(B::GalvanizedSteel, "scuffed_aluminum", {.42f, .42f, .415f}, .43f, .5f);
    MaterialId rust = finish(B::RustedSteel, "surface_rust", {.15f, .067f, .034f}, .2f, .84f);
    MaterialId lvl = timber("laminated_plank", {.27f, .195f, .118f}, .41f, .82f);
    MaterialId ply = timber("phenolic_plywood", {.115f, .066f, .037f}, .22f, .6f);
    MaterialId sill = timber("mudsill_timber", {.17f, .125f, .082f}, .31f, .88f);
    MaterialId tip = coat("plank_end_paint", {.42f, .035f, .02f}, .46f, .6f);
    MaterialId yellow = coat("toe_board_yellow", {.56f, .33f, .03f}, .55f, .6f);
    MaterialId block = finish(B::LimeMortar, "masonry_block", {.235f, .225f, .2f}, .26f, .93f);
    MaterialId bucket = coat("bucket_plastic", {.55f, .54f, .5f}, .56f, .45f);
    MaterialId black = coat("rope_and_rubber", {.03f, .029f, .028f}, .04f, .8f);
    MaterialId mortar = finish(B::LimeMortar, "wet_mortar", {.19f, .18f, .158f}, .2f, .8f);
    MaterialId green = mesh("green_debris_net", {.01f, .105f, .036f}, {.01f, .09f, .03f}, .4f);
    MaterialId blue = mesh("blue_debris_net", {.01f, .05f, .185f}, {.009f, .045f, .15f}, .38f);

    // Knitted polyethylene scatters light through each thin tape.
    MaterialId mesh(const char *name, Vec3 rgb, Vec3 through, float nir) {
        auto m = asset.custom_materials.get(mat_id(B::LiveGrass));
        m.name = name;
        m.micro_detail = D::None;
        m.bump_strength = 0;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.transmittance = Spectrum12::from_rgb_and_nir(through, .34f);
        m.roughness = .55f;
        m.coat_weight = .06f;
        m.subsurface = 0;
        m.weathering_tint = {.2f, .18f, .13f};
        m.density_kg_m3 = 950;
        m.combustibility = .5f;
        return asset.custom_materials.register_material(m);
    }

    float floorAt(int tier) const { return kJack + tier * kLift; }
    float post(int i) const { return -hx + i * bay; }

    size_t node = 0, clamp = 0;
    void hardware() {
        Prototype p;
        p.name = "Ring rosette with wedge heads";
        Frame f{p.meshes.emplace_back(), joints};
        f.rod({0, 0, -.004f}, {0, 0, .004f}, .061f, cast, 20);
        f.rod({0, 0, -.045f}, {0, 0, .045f}, .0275f, zinc, 16);
        for (int k = 0; k < 4; k++) {
            auto g = f.local(Mat4::rotation_z(k * kHalfPi));
            g.box({.052f, 0, 0}, {.05f, .034f, .062f}, cast, .006f);
            g.local(at(.052f, 0, .012f) * Mat4::rotation_y(.08f)).box({}, {.018f, .006f, .13f}, zinc, .001f);
        }
        node = repeat(std::move(p));
        Prototype q;
        q.name = "Swivel coupler";
        Frame c{q.meshes.emplace_back(), joints};
        c.add(geom_ops::make_hollow_cylinder(kTube, .034f, .056f, 18, 1, cast, joints));
        c.box({.04f, 0, .028f}, {.03f, .044f, .05f}, cast, .005f);
        c.rod({.047f, -.045f, .028f}, {.047f, .045f, .028f}, .007f, cast, 8);
        c.rod({.047f, .03f, .028f}, {.047f, .042f, .028f}, .013f, zinc, 6);
        clamp = repeat(std::move(q));
    }

    void tube(Frame f, Vec3 a, Vec3 b, Seed key, float r = kTube) {
        Rng g(key);
        f.rod(a, b, r, zinc, 14, g.range(-.55f, .45f));
    }

    void frame() {
        auto std_ = group("Standards", standards), led = group("Ledgers", ledgers), br = group("Bracing", braces), base = group("Mudsills and jacks", bases);
        float top = floorAt(tiers) + 1.12f;
        int id = 0;
        auto key = [&] { return seed.child("tube", id++); };
        for (int i = 0; i <= bays; i++)
            for (float s : {-1.f, 1.f}) {
                float x = post(i), y = s * hy;
                Rng r(seed.child("jack", i * 2 + (s > 0)));
                float collar = kJack - r.range(.02f, .1f), yaw = r.range(-.12f, .12f);
                // Threaded jack, wing nut and nailed base plate.
                base.rod({x, y, .052f}, {x, y, collar + .07f}, .0172f, cast, 14);
                for (float z = .07f; z < collar; z += .011f) base.rod({x, y, z}, {x, y, z + .005f}, .0196f, cast, 12, -.3f);
                base.offset(x, y, .049f).local(Mat4::rotation_z(yaw)).box({}, {.15f, .15f, .007f}, zinc, .001f, -.2f);
                base.rod({x, y, collar - .014f}, {x, y, collar + .014f}, .032f, cast, 14);
                base.offset(x, y, collar).local(Mat4::rotation_z(yaw * 9)).box({}, {.19f, .02f, .017f}, cast, .004f);
                for (float u : {-.055f, .055f}) base.rod({x + u, y + u, .05f}, {x + u, y + u, .057f}, .006f, rust, 8);
                float lean = r.range(-.006f, .006f), z = collar;
                for (int t = 0; t <= tiers; t++) {
                    float hi = t == tiers ? top : floorAt(t + 1) - .42f, a = z / top, b = hi / top;
                    tube(std_, {x + lean * a, y, z}, {x + lean * b, y, hi}, key());
                    if (t < tiers) std_.rod({x + lean * b, y, hi - .05f}, {x + lean * b, y, hi + .05f}, .0283f, cast, 14, .2f);
                    z = hi;
                }
                for (int t = 0; t <= tiers; t++) {
                    place(node, at(x, y, floorAt(t) - .02f), r.range(.8f, 1.15f));
                    if (t) place(node, at(x, y, floorAt(t) + .52f), r.range(.8f, 1.15f)), place(node, at(x, y, floorAt(t) + 1.03f), r.range(.8f, 1.15f));
                }
            }
        for (int t = 0; t <= tiers; t++) {
            float z = floorAt(t) - .02f;
            for (int i = 0; i <= bays; i++) {
                tube(led, {post(i), -hy, z}, {post(i), hy, z}, key());
                if (t && (i == 0 || i == bays))
                    for (float h : {.54f, 1.05f}) tube(led, {post(i), -hy, z + h}, {post(i), hy, z + h}, key());
            }
            for (int i = 0; i < bays; i++)
                for (float s : {-1.f, 1.f}) {
                    tube(led, {post(i), s * hy, z}, {post(i + 1), s * hy, z}, key());
                    // Guardrails close the outer face. The wall side keeps one rail.
                    if (t)
                        for (float h : {.54f, 1.05f})
                            if (s > 0 || h > 1) tube(led, {post(i), s * hy, z + h}, {post(i + 1), s * hy, z + h}, key());
                }
        }
        auto brace = [&](Vec3 a, Vec3 b) {
            tube(br, a, b, key(), .0212f);
            Vec3 d = normalize(b - a);
            for (Vec3 p : {a + d * .07f, b - d * .1f}) {
                Basis n = Basis::from_normal(d);
                place(clamp, Mat4::from_basis(n.tangent, n.bitangent, d, p));
            }
        };
        for (int t = 0; t < tiers; t++) {
            float a = floorAt(t) + .05f, b = floorAt(t + 1) - .1f;
            for (int i = 0; i < bays; i++) {
                bool entry = t == 0 && i == stairBay;
                if ((i + t) % 2 == 0 && !entry) {
                    brace({post(i), hy + .05f, a}, {post(i + 1), hy + .05f, b});
                    brace({post(i + 1), hy + .092f, a}, {post(i), hy + .092f, b});
                }
                if ((i + t) % 3 == 0) {
                    brace({post(i), -hy - .05f, a}, {post(i + 1), -hy - .05f, b});
                    brace({post(i + 1), -hy - .092f, a}, {post(i), -hy - .092f, b});
                }
            }
            for (int i = 0; i <= bays; i += bays) {
                float x = post(i) + (i ? .05f : -.05f);
                if (t % 2) brace({x, -hy, a}, {x, hy, b});
                else brace({x, hy, a}, {x, -hy, b});
            }
        }
        // Raking shores hold the run until it can be tied into a wall.
        if (params.get_float("rakers", 1) > .5f)
            for (int i = 0; i <= bays; i += std::max(1, bays / 3)) {
                float h = floorAt(std::min(2, tiers)) + .3f, out = hy + 2.35f, x = post(i) + .055f;
                brace({x, -hy, h}, {x, -out, .12f});
                brace({x, -hy, floorAt(1) - .2f}, {x, -hy - 2.35f * (1 - (floorAt(1) - .2f) / h) - .4f, floorAt(1) * .55f});
                tube(br, {x, -hy, .3f}, {x, -out + .1f, .22f}, key());
                base.box({x, -out, .035f}, {.6f, .24f, .06f}, sill, .005f, .2f);
                base.box({x, -out, .07f}, {.15f, .15f, .008f}, zinc, .001f);
            }
        // Continuous planks spread each pair of standards across the soil.
        for (float s : {-1.f, 1.f})
            for (int i = 0; i <= bays; i++) {
                Rng r(seed.child("sill", i * 2 + (s > 0)));
                float x = post(i) + r.range(-.12f, .12f), len = r.range(1.1f, 1.55f), tint = r.range(-.7f, .6f), yaw = r.range(-.05f, .05f);
                auto g = base.offset(x, s * hy, .008f).local(Mat4::rotation_z(yaw));
                g.box({0, 0, 0}, {len, .235f, .075f}, sill, .006f, tint);
                g.box({0, .235f * r.range(-.1f, .1f), -.06f}, {len * .8f, .25f, .06f}, sill, .006f, tint - .2f);
            }
    }

    void walkways() {
        auto f = group("Walk planks", planks), toe = group("Toe boards", boards);
        for (int t = 1; t <= tiers; t++) {
            float z = floorAt(t) + .012f;
            for (int i = 0; i < bays; i++) {
                bool hatch = i == stairBay;
                Rng pick(seed.child("bay", t * 16 + i));
                bool metal = hatch || (i + t) % 3 == 1;
                float x0 = post(i), y1 = hatch ? -.08f : hy - .03f, y0 = -hy + .03f;
                if (metal) {
                    // Plywood panels in hooked aluminum frames.
                    int n = std::max(1, int(std::round((y1 - y0) / .48f)));
                    float w = (y1 - y0) / n;
                    for (int k = 0; k < n; k++) {
                        Rng r(seed.child("panel", t * 256 + i * 16 + k));
                        float y = y0 + (k + .5f) * w, tint = r.range(-.7f, .7f);
                        f.box({x0 + bay / 2, y, z + .038f}, {bay - .12f, w - .06f, .011f}, ply, 0, tint);
                        for (float s : {-1.f, 1.f}) {
                            f.box({x0 + bay / 2, y + s * (w / 2 - .021f), z + .022f}, {bay - .08f, .03f, .054f}, alu, .003f, tint * .4f);
                            f.box({x0 + bay / 2 + s * (bay / 2 - .06f), y, z + .028f}, {.04f, w - .02f, .046f}, alu, .003f, tint * .4f);
                            for (float e : {-1.f, 1.f}) f.box({x0 + bay / 2 + s * (bay / 2 - .025f), y + e * (w / 2 - .07f), z + .032f}, {.075f, .035f, .02f}, cast, .004f);
                        }
                        for (int j = 1; j < 9; j++)
                            for (float s : {-1.f, 1.f}) f.rod({x0 + .1f + j * (bay - .2f) / 9, y + s * (w / 2 - .055f), z + .043f}, {x0 + .1f + j * (bay - .2f) / 9, y + s * (w / 2 - .055f), z + .0455f}, .005f, zinc, 8);
                    }
                } else {
                    int n = std::max(3, int((y1 - y0) / .243f));
                    float w = (y1 - y0) / n;
                    for (int k = 0; k < n; k++) {
                        Rng r(seed.child("plank", t * 256 + i * 16 + k));
                        float over = r.range(.13f, .27f), under = r.range(.13f, .27f), yaw = r.range(-.004f, .004f), tint = r.range(-.95f, .8f);
                        // Overlapping runs ride up over the previous bay.
                        float lift = (i % 2) * .04f, len = bay + over + under, sag = r.range(.004f, .016f);
                        float cx = x0 + bay / 2 + (over - under) / 2, cy = y0 + (k + .5f) * w, half = .116f;
                        auto g = f.offset(cx, cy, z + .02f + lift).local(Mat4::rotation_z(yaw));
                        auto curve = [&](float q) { return -sag * (1 - 4 * q * q); };
                        for (int j = 0; j < 4; j++) {
                            float a = j / 4.f - .5f, b = (j + 1) / 4.f - .5f;
                            g.bar({a * len, 0, curve(a)}, {b * len, 0, curve(b)}, {2 * half, .038f}, lvl, .003f, tint);
                        }
                        for (float s : {-1.f, 1.f}) {
                            g.box({s * (len / 2 + .0008f), 0, 0}, {.003f, 2 * half - .004f, .034f}, tip);
                            g.box({s * (len / 2 - .05f), 0, .0192f}, {.1f, 2 * half - .008f, .0015f}, tip, 0, r.range(-.5f, .5f));
                            g.rod({s * (len / 2 - .13f), -half - .002f, 0}, {s * (len / 2 - .13f), half + .002f, 0}, .005f, zinc, 8);
                        }
                    }
                }
                Rng r(seed.child("toe", t * 16 + i));
                float tint = r.range(-.6f, .6f);
                bool painted = r.chance(.35f);
                toe.box({x0 + bay / 2, hy - .045f, z + .125f}, {bay - .06f, .03f, .15f}, painted ? yellow : lvl, .002f, tint);
                if (i == 0 || i == bays - 1) {
                    float x = i ? post(bays) - .045f : post(0) + .045f;
                    toe.box({x, 0, z + .125f}, {.03f, 2 * hy - .12f, .15f}, painted ? lvl : yellow, .002f, -tint);
                }
                for (float u : {.12f, .88f}) toe.box({x0 + u * bay, hy - .027f, z + .13f}, {.035f, .007f, .19f}, zinc, .001f);
            }
        }
    }

    void flights() {
        auto f = group("Stair flights", stairs);
        float x0 = post(stairBay), y = hy * .5f - .02f, w = std::min(.56f, hy - .16f);
        for (int t = 0; t < tiers; t++) {
            bool back = t % 2;
            float lo = floorAt(t) + (t ? .05f : -.27f), hi = floorAt(t + 1) + .05f;
            Vec3 a{back ? x0 + bay - .2f : x0 + .2f, y, lo}, b{back ? x0 + .2f : x0 + bay - .2f, y, hi};
            for (float s : {-1.f, 1.f}) {
                Vec3 o = Y * (s * w / 2);
                f.bar(a + o, b + o, {.034f, .13f}, alu, .004f, s * .2f);
                // Rails return to posts at both landings.
                Vec3 up{0, 0, .82f};
                f.rod(a + o + up, b + o + up - Z * .02f, .017f, zinc, 12);
                for (float u : {.04f, .5f, .97f}) {
                    Vec3 p = lerp(a, b, u) + o;
                    f.rod(p, p + up - Z * (.02f * u), .015f, zinc, 10);
                }
            }
            int n = int((hi - lo) / .215f);
            for (int k = 1; k < n; k++) {
                Vec3 p = lerp(a, b, float(k) / n);
                f.box(p + Z * .01f, {.2f, w - .03f, .028f}, alu, .003f, .3f * float(k % 2) - .2f);
                for (float u : {-.07f, -.035f, 0.f, .035f, .07f}) f.box(p + Vec3{u, 0, .026f}, {.008f, w - .05f, .005f}, cast);
            }
            // Bottom step onto a leveling plank.
            if (t == 0) f.box({a.x - .08f, y, .02f}, {.5f, w + .2f, .06f}, sill, .005f);
        }
    }

    // Tape lattice laced to the outer tubes. Gaps between tapes let the frame show through.
    void drape(int i, int t0, int t1, MaterialId id, Seed key, float loose) {
        Rng r(key);
        Vec3 n = r.unit_sphere() * 23;
        float x0 = post(i) + .01f, z0 = floorAt(t0) - .12f, z1 = floorAt(t1) + 1.09f, h = z1 - z0;
        float torn = env.wind_damage;
        auto surface = [&](float u, float v) {
            float z = z0 + v * h, tie = std::abs(std::sin(kPi * (z - z0) / .52f));
            float body = std::pow(std::max(0.f, std::sin(kPi * u)), .55f);
            float fold = .035f * gradient_noise(n + Vec3{u * 7, z * .7f, 0}) + .02f * gradient_noise(n + Vec3{u * 15, z * 2.2f, 5});
            float belly = body * (.07f + .06f * gradient_noise(n + Vec3{u * 1.3f, z * .8f, 2})) + (1 - body) * .022f * tie;
            // A slack lower hem lifts away from the ledger.
            float flap = loose * std::exp(-v * h / .55f) * (.2f + .32f * gradient_noise(n + Vec3{u * 2.4f, 0, 1}));
            float curl = loose * std::exp(-v * h / .35f) * .3f * std::max(0.f, gradient_noise(n + Vec3{u * 1.9f, 3, 1}));
            return Vec3{x0 + u * (bay - .02f), hy + .115f + belly + fold + flap, z + curl};
        };
        Mesh m;
        m.default_material = id;
        m.default_part = nets;
        m.double_sided = true;
        auto ribbon = [&](bool across, float c, float half, float lo, float hi, int steps, float tint) {
            uint32_t base = m.positions.size();
            for (int k = 0; k <= steps; k++) {
                float s = lerpf(lo, hi, float(k) / steps);
                for (float e : {-1.f, 1.f}) {
                    Vec3 p = across ? surface(s, saturate(c + e * half / h)) : surface(saturate(c + e * half / bay), s);
                    SurfaceAttrs a;
                    a.color_jitter = tint;
                    m.positions.push_back(p);
                    m.uvs.push_back({s, e});
                    m.attrs.push_back(a);
                }
                if (k < steps) {
                    uint32_t q = base + 2 * k;
                    if (across) m.indices.insert(m.indices.end(), {q, q + 1, q + 2, q + 2, q + 1, q + 3});
                    else m.indices.insert(m.indices.end(), {q, q + 2, q + 1, q + 2, q + 3, q + 1});
                }
            }
        };
        constexpr float pitch = .0165f;
        for (int k = 0; k * pitch < h; k++) {
            float v = (k + .5f) * pitch / h, tone = .35f * gradient_noise(n + Vec3{0, k * .11f, 7});
            float gap = torn * smoothstep(.05f, .5f, fbm(n + Vec3{4, v * h * .8f, 0}, 3) + .3f * torn);
            if (gap > .04f) {
                float mid = .5f + .3f * gradient_noise(n + Vec3{8, v * h * .5f, 0});
                float a = saturate(mid - gap * .5f), b = saturate(mid + gap * .5f);
                if (a > .03f) ribbon(true, v, .0052f, 0, a, 8, tone);
                if (b < .97f) ribbon(true, v, .0052f, b, 1, 8, tone);
            } else
                ribbon(true, v, .0052f, 0, 1, 18, tone);
        }
        int cords = int(bay / .045f);
        for (int k = 0; k <= cords; k++) ribbon(false, float(k) / cords, .0026f, 0, 1, int(h / .14f), -.2f);
        for (float v : {.0f, .333f, .666f, 1.f}) ribbon(true, lerpf(.004f, .996f, v), .028f, 0, 1, 24, -.35f);
        for (float u : {.013f, .987f}) ribbon(false, u, .028f, 0, 1, int(h / .1f), -.35f);
        geom_ops::compute_tangents(m);
        m.name = "Debris netting";
        asset.meshes.push_back(std::move(m));
        // Cable ties at the reinforced hems.
        for (float z = z0 + .26f; z < z1; z += .52f)
            for (float u : {.012f, .988f}) {
                Vec3 p = surface(u, (z - z0) / h), q{u < .5f ? post(i) : post(i + 1), hy, z};
                ties->rod(p + Y * .004f, q, .0028f, black, 6);
                ties->rod(q - Z * .003f, q + Z * .003f, kTube + .004f, black, 12);
            }
    }
    Frame *ties = nullptr;

    void netting() {
        if (params.get_float("netting", 1) < .5f) return;
        auto f = group("Netting ties", nets);
        ties = &f;
        int last = tiers;
        for (int i = 0; i < std::max(1, bays / 2 + (bays > 5)); i++) {
            Rng r(seed.child("net", i));
            bool cobalt = i == bays / 2 - 1 || i == bays / 2;
            int from = i == bays / 2 ? std::max(1, last - 1) : i == 0 ? 1 : std::min(last, 2 - (i % 2));
            drape(i, from, last, cobalt ? blue : green, seed.child("drape", i), r.range(.12f, .75f) * (.6f + env.wind_damage));
        }
    }

    void supplies() {
        auto f = group("Mason supplies", gear);
        auto pile = [&](Vec3 c, int nx, int layers, Seed key) {
            for (int l = 0; l < layers; l++)
                for (int i = 0; i < nx; i++)
                    for (int s : {-1, 1}) {
                        Rng r(key.child(l * 64 + i * 2 + (s > 0)));
                        if (l == layers - 1 && r.chance(.35f)) continue;
                        float dx = r.range(-.006f, .006f), dy = r.range(-.006f, .006f), yaw = r.range(-.03f, .03f), tint = r.range(-.7f, .5f);
                        auto b = f.offset(c.x + (i - .5f * (nx - 1)) * .2f + dx, c.y + s * .2f + dy, c.z + .095f + l * .191f).local(Mat4::rotation_z(yaw));
                        for (float t : {-1.f, 1.f}) b.box({t * .078f, 0, 0}, {.034f, .39f, .19f}, block, .004f, tint);
                        for (float t : {-.178f, 0.f, .178f}) b.box({0, t, 0}, {.13f, .032f, .186f}, block, .002f, tint - .2f);
                    }
        };
        auto pail = [&](Vec3 p, float yaw) {
            auto g = f.offset(p.x, p.y, p.z).local(Mat4::rotation_z(yaw));
            g.add(geom_ops::make_cylinder(.13f, .15f, .36f, 28, 1, bucket, gear, false));
            g.rod({0, 0, .004f}, {0, 0, .27f}, .137f, mortar, 28);
            for (float z : {.29f, .345f}) g.offset(0, 0, z).add(geom_ops::make_hollow_cylinder(.146f, .158f, .012f, 28, 1, bucket, gear));
            for (int k = 0; k < 10; k++) {
                float a = kPi * k / 10, b = kPi * (k + 1) / 10;
                g.rod({.158f * std::cos(a), .06f * std::sin(a), .33f - .17f * std::sin(a)}, {.158f * std::cos(b), .06f * std::sin(b), .33f - .17f * std::sin(b)}, .003f, zinc, 6);
            }
        };
        if (tiers > 1) {
            pile({post(1) + .8f, -.25f, floorAt(2) + .055f}, 4, 2, seed.child("blocks", 1));
            pail({post(1) + 1.7f, -.2f, floorAt(2) + .055f}, .4f);
        }
        pail({post(bays - 1) + 1.1f, -.12f, floorAt(tiers) + .055f}, 1.2f);
        pile({post(std::max(1, bays - 1)) + 1.f, -.3f, floorAt(1) + .055f}, 5, 2, seed.child("blocks", 2));
        // Pallet of block and a mortar tub at the foot of the stair.
        float px = post(bays) + 1.15f, py = .15f;
        for (float s : {-.45f, 0.f, .45f}) f.box({px + s, py, .055f}, {.05f, 1, .09f}, sill, .003f, s);
        for (int k = 0; k < 7; k++) f.box({px, py - .45f + .15f * k, .11f}, {1.05f, .1f, .018f}, lvl, .002f, .2f * float(k % 3) - .3f);
        pile({px, py, .12f}, 5, 4, seed.child("blocks", 3));
        // Gin wheel on a cantilevered tube, with its rope tied off below.
        float gx = post(bays) + .02f, gz = floorAt(tiers) + 1.02f;
        f.rod({gx, -.45f, gz + .03f}, {gx, hy + .75f, gz + .03f}, kTube, zinc, 14);
        Vec3 w{gx, hy + .62f, gz - .19f};
        f.rod(w - X * .016f, w + X * .016f, .13f, cast, 28);
        f.rod(w - X * .024f, w + X * .024f, .02f, zinc, 12);
        for (float s : {-1.f, 1.f}) f.box(w + Vec3{s * .028f, 0, .09f}, {.008f, .035f, .22f}, cast, .002f);
        CurveSet c;
        c.name = "Hoist rope";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = timber("manila_rope", {.27f, .2f, .12f}, .38f, .9f);
        c.part = gear;
        auto drop = [&](float y, float foot, float sway) {
            std::vector<Vec3> p;
            for (int k = 0; k <= 12; k++) {
                float t = k / 12.f;
                p.push_back({w.x + sway * std::sin(t * 5), y, lerpf(w.z, foot, t)});
            }
            c.add_strand(p, std::vector<float>(p.size(), .009f));
        };
        drop(w.y + .132f, 1.05f, .02f);
        drop(w.y - .132f, .1f, .035f);
        std::vector<Vec3> coil;
        for (int k = 0; k < 90; k++) {
            float t = k * .42f, rad = .16f + .03f * std::sin(k * .31f);
            coil.push_back({w.x + rad * std::cos(t), w.y - .2f + rad * std::sin(t), .03f + .0009f * k});
        }
        c.add_strand(coil, std::vector<float>(coil.size(), .009f));
        asset.curves.push_back(std::move(c));
        // Dismantled stock beside the end bay.
        for (int k = 0; k < 9; k++) {
            Rng r(seed.child("spare", k));
            float x = -hx - .75f - .062f * float(k % 5), z = .035f + .05f * float(k / 5), skew = r.range(-.05f, .05f), shift = r.range(-.15f, .15f);
            tube(f, {x, -1.15f + shift, z}, {x + skew, 1.2f + shift, z}, seed.child("spare tube", k));
        }
        for (int k = 0; k < 5; k++) {
            Rng r(seed.child("spare plank", k));
            float skew = r.range(-.06f, .06f), shift = r.range(-.2f, .2f);
            board(f, seed.child("spare board", k), {-hx + .6f + shift, hy + 1.05f + .26f * float(k % 2) - skew, .03f + .039f * float(k / 2)}, {-hx + 3.5f + shift, hy + 1.05f + .26f * float(k % 2) + skew, .03f + .039f * float(k / 2)}, {.232f, .038f}, lvl);
        }
    }

    void ground() {
        float gx = hx + 2.3f, gy = hy + 3, cy = -.35f;
        apron(pad, {0, cy, 0}, {gx, gy}, .055f, [&](Vec3 p, SurfaceAttrs &a, Vec4 &c) {
            float under = float(std::abs(p.x) < hx && std::abs(p.y) < hy), walk = bell(p.y - hy - .8f + .2f * std::sin(p.x * .6f), .5f);
            float gravel = smoothstep(-.02f, .28f, fbm(phase + p * .55f, 5)), damp = smoothstep(.12f, .45f, fbm(phase + p * .6f + X * 20, 4));
            c = mix({.165f, .12f, .078f, .225f}, {.205f, .182f, .15f, .24f}, .85f * gravel);
            c = mix(c, {.082f, .057f, .035f, .13f}, .55f * damp);
            c = c * (1 - .16f * walk);
            // Mortar droppings set beneath the lifts.
            float spill = smoothstep(.3f, .42f, gradient_noise(phase + p * 3.1f) + .28f * gradient_noise(phase + p * 13)) * std::max(under, .5f * bell(p.y - hy, .5f));
            c = mix(c, {.29f, .277f, .245f, .31f}, .8f * spill);
            a.moisture = env.moisture * .35f * damp;
            return .006f * spill - .02f * walk;
        });
        for (int i = 0; i < 5200; i++) {
            Rng r(seed.child("ballast", i));
            float x = r.range(-gx, gx), y = r.range(-gy, gy), q = r.uniform(), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            float size = .009f + .034f * q * q * q;
            if (rim < .4f) continue;
            stone(r, {x, y + cy, .008f}, size);
        }
        auto f = group("Trimmings", gear);
        for (int k = 0; k < 16; k++) {
            Rng r(seed.child("offcut", k));
            float x = r.range(-hx, hx), y = r.range(-hy - .8f, hy + 1.1f), yaw = r.range(0, kPi), len = r.range(.12f, .7f);
            Vec3 d{std::cos(yaw) * len / 2, std::sin(yaw) * len / 2, 0}, c{x, y, .025f};
            board(f, seed.child("cut", k), c - d, c + d, {.089f, .038f}, lvl);
        }
        tufts(weeds, 260, [&](Rng &r) {
            float x = r.range(-gx, gx), y = r.range(-gy, gy), rim = std::min(gx - std::abs(x), gy - std::abs(y));
            bool ok = r.chance(smoothstep(1.5f, .3f, rim));
            return Vec4{x, y + cy, 0, ok ? r.range(.7f, 1.8f) : 0};
        });
    }

    void build() {
        asset.meshes.reserve(40);
        for (auto id : {zinc, cast, alu}) {
            tune(id).metallic = .55f;
            tune(id).weathering_tint = {.16f, .135f, .1f};
        }
        quarry(pad, {.21f, .19f, .16f}, .25f, 2);
        hardware();
        frame();
        walkways();
        flights();
        netting();
        supplies();
        ground();
        CutoutVolume cut;
        cut.center = {0, -.35f, 0};
        cut.half_extents = {hx + 2.2f, hy + 2.9f, 1};
        cut.target_z = -.05f;
        cut.blend_width = 2.5f;
        asset.cutouts.push_back(cut);
        auto &h = asset.terrain_hint;
        h.patch_radius = 40;
        h.accent_radius = 0;
        h.slope_deg = .8f;
        h.relief_amplitude = .28f;
        h.grass_density = .4f;
        h.preferred_camera_dist = 14;
        h.preferred_target_z = 4.4f;
        complete(9200);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "tubular_facade_scaffolding";
    asset.category = "structure.construction";
    Scaffold{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("tubular_facade_scaffolding", "structure.construction",
                    "Four-lift galvanized tube scaffold with plank decks, internal stairs, guardrails and debris netting",
                    generate)
