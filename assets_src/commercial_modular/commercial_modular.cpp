#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using geom_ops::append_mesh;
constexpr auto concrete = mat_id(B::WeatheredConcrete), cast = mat_id(B::CastConcrete);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), glass = mat_id(B::ArchitecturalGlass);
constexpr auto asphalt = mat_id(B::AsphaltWeathered), granite = mat_id(B::SierraGranite);
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float floorZ = .18f, lobby = 4.05f, storey = 3.45f;

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}

// Local elevations run across the bay, out toward the street and up.
struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = 0, float tint = 0) const {
        append_mesh(m, geom_ops::make_beveled_box(size * .5f, bevel, id, part), xf * Mat4::translation(p),
                    tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 12) const {
        Basis f = Basis::from_normal(b - a);
        append_mesh(m, geom_ops::make_cylinder(r, r, length(b - a), n, 1, id, part),
                    xf * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void rim(float z, float radius, float gauge, float h, MaterialId id, int n = 48) const {
        append_mesh(m, geom_ops::make_hollow_cylinder(radius - gauge, radius, h, n, 1, id, part),
                    xf * at(0, 0, z));
    }
    // ThinGlass evaluates the complete optical path through a single sheet.
    void pane(float w, float h, MaterialId id) const {
        Mesh pane;
        pane.default_material = id;
        pane.default_part = part;
        pane.positions = {{-w / 2, 0, 0}, {-w / 2, 0, h}, {w / 2, 0, h}, {w / 2, 0, 0}};
        pane.indices = {0, 1, 2, 0, 2, 3};
        append_mesh(m, pane, xf);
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
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = j * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    geom_ops::compute_tangents(m);
    return m;
}

struct Building {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float x = .5f * clampf(params.get_float("width", 18), 10, 40);
    float y = .5f * clampf(params.get_float("depth", 12.5f), 9.5f, 32);
    int levels = int(clampf(params.get_float("stories", 2), 1, 4));
    int units = int(clampf(params.get_float("hvac_count", 2), 1, 5));
    float parapet = clampf(params.get_float("parapet_height", .95f), .32f, 2.2f);
    bool shop = params.get_float("storefront", 1) > .5f;
    bool shade = shop && params.get_float("awning", 1) > .5f;
    bool solar = params.get_float("solar", 0) > .5f;
    float deck = floorZ + lobby + (levels - 1) * storey;
    float wear = saturate(env.weathering);
    std::string facade = params.get_string("facade_material", "brick");
    std::string roof = params.get_string("roof_material", "tpo_membrane");
    bool curtain = facade == "curtain_wall", brick = facade == "brick", gravel = roof == "gravel_ballast";
    Vec3 phase = Rng(seed.child("runoff")).unit_sphere() * 31;

    PartId base = asset.register_part("Stem and threshold", "building.foundation");
    PartId walls = asset.register_part("Exterior envelope", "building.wall");
    PartId joints = asset.register_part("Pointing and backer", "building.mortar");
    PartId trim = asset.register_part("Extrusions and sills", "building.window_frame");
    PartId glazing = asset.register_part("Insulated glazing", "building.glass");
    PartId rooms = asset.register_part("Floor plates and fitout", "building.interior");
    PartId entry = asset.register_part("Doors and hardware", "building.door");
    PartId canopy = asset.register_part("Suspended canopy", "building.awning");
    PartId cover = asset.register_part("Roof field and flashing", "building.roof");
    PartId drains = asset.register_part("Scuppers and leaders", "building.drainage");
    PartId plant = asset.register_part("Packaged mechanical plant", "building.hvac");
    PartId access = asset.register_part("Service access", "building.ladder");
    PartId lights = asset.register_part("Roof lights", "building.skylight");
    PartId pv = asset.register_part("Solar array", "building.solar");
    PartId walk = asset.register_part("Paving and curb", "ground.sidewalk");
    PartId lot = asset.register_part("Parking apron", "ground.asphalt");
    PartId verge = asset.register_part("Ornamental grasses", "vegetation.grass");

    MaterialId finish(MaterialId source, const char *name, Vec3 rgb, float nir, float rough) {
        auto m = asset.custom_materials.get(source);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = {.093f, .078f, .061f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId facing() {
        auto id = brick                          ? mat_id(B::WeatheredRedBrick)
                  : facade == "stucco"           ? mat_id(B::LimeMortar)
                  : facade == "corrugated_metal" ? mat_id(B::StandingSeamSteel)
                  : curtain                      ? dark
                                                 : cast;
        Vec3 c = brick                          ? Vec3{.203, .069, .042}
                 : facade == "stucco"           ? Vec3{.54, .45, .32}
                 : facade == "corrugated_metal" ? Vec3{.21, .245, .25}
                 : curtain                      ? Vec3{.028, .061, .073}
                                                : Vec3{.36, .329, .275};
        c = clamp({params.get_float("facade_r", c.x), params.get_float("facade_g", c.y),
                   params.get_float("facade_b", c.z)},
                  0, 1);
        return finish(id, "commercial_facing", c, saturate(c.x * 1.09f + .018f),
                      curtain                        ? .16f
                      : facade == "corrugated_metal" ? .42f
                                                     : .82f);
    }
    MaterialId skin = facing();
    MaterialId bronze = finish(zinc, "anodized_bronze", {.054, .044, .036}, .083f, .35f);
    MaterialId satin = finish(zinc, "brushed_stainless", {.55, .55, .52}, .54f, .27f);
    MaterialId chalk = finish(cast, "buff_limestone", {.495, .431, .329}, .54f, .74f);
    MaterialId bed = finish(mat_id(B::LimeMortar), "joint_sand", {.245, .195, .155}, .27f, .87f);
    MaterialId coating = finish(mat_id(B::StandingSeamSteel), "baked_enamel", {.53, .499, .433}, .56f, .44f);
    MaterialId caution = finish(mat_id(B::StandingSeamSteel), "safety_yellow", {.77, .413, .025}, .68f, .45f);
    MaterialId rubber = finish(dark, "walkway_rubber", {.076, .073, .062}, .084f, .86f);
    MaterialId membrane() {
        bool epdm = roof == "epdm_dark";
        auto m = asset.custom_materials.get(dark);
        m.name = epdm ? "epdm_membrane" : "tpo_membrane";
        // GDS377 black felt and GDS335 white fiberglass proxies, 400–950 nm.
        m.reflectance = epdm ? Spectrum12({.03799, .03798, .03822, .03868, .03934, .04029, .04134, .04267,
                                           .04431, .04758, .05182, .05902})
                             : Spectrum12({.53698, .81751, .83383, .84119, .83948, .83289, .82329, .81622,
                                           .80915, .79869, .78341, .75669});
        m.roughness = epdm ? .78f : .63f;
        m.micro_detail = D::MembraneRoof;
        m.bump_strength = epdm ? .07f : .06f;
        m.bump_scale = 12;
        m.density_kg_m3 = epdm ? 1150 : 920;
        m.thermal_emissivity = epdm ? .95f : .90f;
        m.combustibility = epdm ? .52f : .39f;
        m.specific_heat_j_kgk = epdm ? 1500 : 1900;
        m.weathering_tint = {.115, .09, .066};
        return asset.custom_materials.register_material(m);
    }
    MaterialId ply = membrane();
    MaterialId tinted() {
        auto m = asset.custom_materials.get(glass);
        m.name = "solar_control_glass";
        m.transmittance = Spectrum12::from_rgb_and_nir({.49, .635, .67}, .28f);
        m.ior = 1.73f;
        return asset.custom_materials.register_material(m);
    }
    MaterialId lowE = tinted();

    Frame group(const char *name, PartId part, Mat4 xf = {}) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, xf};
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    size_t blocks = 0;
    void clay() {
        blocks = asset.instances.size();
        for (int i = 0; i < 8; i++) {
            Prototype p;
            p.name = "Wirecut face brick";
            auto m = geom_ops::make_beveled_box({.105, .05, .033}, .0033f, skin, walls);
            Vec3 offset = Rng(seed.child("kiln", i)).unit_sphere() * 13;
            for (size_t k = 0; k < m.positions.size(); k++) {
                auto &v = m.positions[k];
                Vec3 q = v * 39 + offset;
                v += Vec3{gradient_noise(q), gradient_noise(q + Y), gradient_noise(q + Z)} *
                     (.0012f + .0027f * wear);
                auto &a = m.attrs[k];
                a.drip_factor = wear * (.37f + .52f * gradient_noise(q));
                a.curvature = std::abs(m.normals[k].y) < .95f ? .42f : 0;
                a.color_jitter = gradient_noise(q) * .32f;
            }
            p.meshes.push_back(std::move(m));
            repeat(std::move(p));
        }
    }

    // The field is sampled in building coordinates so washes continue over joints.
    float runoff(Vec3 p, float half, float down) const {
        float edge = std::exp(-15 * std::abs(half - std::abs(p.x)));
        float channels = fbm(phase + p * Vec3{11, 11, .86}, 3);
        float splash = std::exp(-3.5f * std::max(0.f, p.z - floorZ));
        return saturate(wear * (.65f * splash + std::exp(-1.23f * down) * (.29f + edge + 1.47f * channels)));
    }

    void bond(Frame f, Seed key, float w, float h, bool lintel) {
        int rows = std::max(1, int(std::round(h / .075f)));
        int ordinary = rows - (lintel ? 3 : 0);
        float pitch = h / rows;
        for (int j = 0; j < rows; j++) {
            bool soldier = j >= ordinary;
            int count = std::max(1, int(std::round(w / (soldier ? .075f : .222f))));
            float step = w / count, rise = pitch * (soldier ? 3 : 1);
            bool header = !soldier && (j & 1);
            Seed row = key.child("course", j);
            for (int i = 0; i < count + header; i++) {
                Rng r(row.child(i));
                float left = std::max(0.f, (i - .5f * header) * step),
                      right = std::min(w, (i + 1 - .5f * header) * step);
                float u = (left + right - w) * .5f, z = h - j * pitch - rise * .5f;
                Vec3 point = f.xf.transform_point({u, 0, z});
                float run = runoff({u, point.y, point.z}, w / 2, h - z);
                float tint =
                    (r.range(.68f, 1.25f) + .27f * gradient_noise(phase + point * 1.4f)) * (1 - .4f * run);
                InstanceState st;
                st.tint_scale = {tint, tint * r.range(.84f, 1.15f), tint * r.range(.74f, 1.22f)};
                st.nir_scale = tint;
                st.moisture = run * .53f * env.moisture;
                st.weathering = run * .6f;
                Mat4 xf = f.xf * at(u, r.range(-.052f, -.048f), z + r.range(-.001f, .001f)) *
                          Mat4::rotation_y(r.range(-.012f, .012f));
                if (soldier) xf = xf * Mat4::rotation_y(kHalfPi);
                float width = right - left - r.range(.008f, .011f), height = rise - .009f;
                Vec3 scale =
                    soldier ? Vec3{height / .21f, 1, width / .066f} : Vec3{width / .21f, 1, height / .066f};
                asset.instances[blocks + r.range_int(0, 7)].add(xf * Mat4::scale(scale), st);
            }
            if (soldier) break;
        }
    }
    size_t fixing = 0;
    void fixings() {
        Prototype p;
        Frame a{p.meshes.emplace_back(), walls};
        if (facade == "precast_concrete") {
            p.name = "Recessed form tie plug";
            a.local(Mat4::rotation_x(-kHalfPi)).rim(-.001f, .021f, .005f, .004f, cast, 16);
            a.rod({0, -.01f, 0}, {0, .0006f, 0}, .0164f, rubber, 16);
        } else {
            p.name = "Cladding screw and washer";
            a.rod({0, -.01f, 0}, {0, .008f, 0}, .008f, zinc, 6);
            a.rod({0, -.002f, 0}, {0, .003f, 0}, .013f, wear > .64f ? rust : bronze);
        }
        fixing = repeat(std::move(p));
    }

    void panel(Frame f, Seed key, float w, float h, bool lintel = false) {
        Rng r(key);
        if (brick) {
            f.as(joints).box({0, -.159f, h / 2}, {w, .302f, h}, bed, 0, -.32f);
            bond(f, key, w, h, lintel);
            return;
        }
        f.box({0, -.177f, h / 2}, {w, .266f, h}, rubber);
        if (curtain) {
            int lights = std::max(1, int(std::round(w / 1.23f)));
            for (int i = 0; i <= lights; i++) {
                float u = (i - .5f * lights) * w / lights;
                f.as(trim).box({u, .022f, h / 2}, {.051f, .08f, h}, bronze, .002f);
            }
            f.box({0, -.031f, h / 2}, {w - .012f, .035f, h - .014f}, skin, .003f);
            f.as(glazing).offset(0, -.006f, .005f).pane(w - .01f, h - .01f, lowE);
            return;
        }
        if (facade == "corrugated_metal") {
            int ribs = std::max(2, int(std::round(w / .152f)));
            auto sheet = grid(ribs * 8, 2, skin, walls, [&](float u, float v, SurfaceAttrs &a) {
                float corr = std::cos(u * ribs * kTwoPi);
                a.drip_factor = wear * .36f * (1 - corr);
                return Vec3{(.5f - u) * w, .014f * (corr - 1), h * v};
            });
            append_mesh(f.m, sheet, f.xf, r.range(-.21f, .21f));
            for (int i = 1; i < ribs; i += 3)
                for (float z : {.081f, h - .081f})
                    asset.instances[fixing].add(f.xf * at(w * (float(i) / ribs - .5f), 0, z));
            return;
        }
        bool stucco = facade == "stucco";
        int rows = stucco ? std::max(1, int(std::round(h / .85f))) : 1;
        float step = h / rows;
        for (int j = 0; j < rows; j++) {
            auto p = f.offset(0, 0, j * step);
            p.box({0, -.034f, step / 2}, {w - .014f, .048f, step - .016f}, skin, .006f);
            int nx = int(w * 10) + 2, nz = int(step * 7) + 2;
            auto face = grid(nx, nz, skin, walls, [&](float u, float v, SurfaceAttrs &a) {
                Vec3 q{(.5f - u) * (w - .018f), 0, .01f + v * (step - .02f)};
                float rain = runoff({q.x, 0, p.xf.m[11] + q.z}, w / 2, h - j * step - q.z);
                a.wear = rain;
                a.drip_factor = rain;
                a.moisture = rain * env.moisture;
                a.color_jitter = .46f * gradient_noise(phase + p.xf.transform_point(q) * 1.55f) - rain;
                q.y = -.011f * float(!u || !v || u == 1 || v == 1);
                return q;
            });
            append_mesh(f.m, face, p.xf, r.range(-.23f, .26f));
            if (!stucco)
                for (float s : {-1.f, 1.f})
                    for (float z : {.147f, h - .147f}) {
                        asset.instances[fixing].add(p.xf * at(s * (w / 2 - .135f), 0, z));
                    }
        }
    }

    void doors(Frame f, float w, float h) {
        constexpr float leaf = .92f, top = 2.22f;
        f.box({0, 0, .01f}, {2 * leaf + .12f, .33f, .02f}, satin, .004f);
        f.box({0, .49f, .009f}, {1.88f, .68f, .018f}, rubber, .006f);
        for (int i = -22; i <= 22; i++)
            f.box({i * .041f, .49f, .019f}, {.022f, .65f, .004f}, dark);
        for (float s : {-1.f, 1.f}) {
            auto d = f.offset(s * leaf * .5f, 0, 0);
            d.as(glazing).offset(0, 0, .18f).pane(leaf - .108f, top - .24f, glass);
            d.box({0, 0, .099f}, {leaf - .01f, .062f, .168f}, bronze, .003f);
            d.box({0, .033f, .086f}, {leaf - .025f, .006f, .123f}, satin, .002f);
            d.box({0, 0, top - .04f}, {leaf - .01f, .064f, .08f}, bronze, .003f);
            for (float e : {-1.f, 1.f}) {
                d.box({e * (leaf / 2 - .034f), 0, top / 2}, {.06f, .069f, top - .03f}, bronze, .003f);
                d.box({e * (leaf / 2 - .067f), .014f, 1.16f}, {.013f, .015f, 1.97f}, rubber, .002f);
                d.box({e * .34f, -.067f, 1.055f}, {.114f, .094f, .076f}, satin, .008f);
            }
            d.box({0, -.12f, 1.055f}, {.77f, .046f, .067f}, satin, .009f);
            float grip = -s * .374f;
            for (float z : {.87f, 1.42f}) {
                d.rod({grip, 0, z}, {grip, .112f, z}, .015f, satin);
                d.rod({grip, .031f, z}, {grip, .042f, z}, .027f, satin);
            }
            d.rod({grip, .112f, .81f}, {grip, .112f, 1.48f}, .016f, satin, 20);
            d.rod({-s * .43f, .033f, .73f}, {-s * .43f, .044f, .73f}, .021f, satin);
            d.box({s * .25f, -.081f, 2.16f}, {.26f, .088f, .075f}, satin, .007f);
            f.box({s * (leaf + .034f), 0, h / 2}, {.062f, .14f, h}, bronze, .003f);
            float side = w / 2 - leaf - .062f;
            f.as(glazing).offset(s * (w / 2 - side / 2), 0, .053f).pane(side, h - .088f, lowE);
            f.box({s * (w / 2 - side / 2), 0, .037f}, {side, .14f, .074f}, bronze, .003f);
            f.box({s * (w / 2 - .029f), 0, h / 2}, {.058f, .14f, h}, bronze, .003f);
            f.box({s * (w / 2 + .035f), .111f, h / 2}, {.075f, .39f, h}, bronze, .003f);
        }
        f.box({0, 0, top + .044f}, {w, .14f, .086f}, bronze, .004f);
        f.box({0, 0, h - .035f}, {w, .14f, .07f}, bronze, .004f);
        f.as(glazing).offset(0, 0, top + .083f).pane(2 * leaf, h - top - .12f, lowE);
    }

    void window(Frame f, Seed key, float w, float h, bool retail) {
        int n = std::max(2, int(std::round(w / (retail ? 1.f : 1.18f))));
        float pitch = (w - .056f) / n;
        auto frame = f.offset(0, curtain ? -.025f : -.128f, 0);
        for (int i = 0; i <= n; i++) {
            float u = (i - .5f * n) * pitch;
            frame.box({u, 0, h / 2}, {.056f, .148f, h}, bronze, .002f);
            frame.box({u, .075f, h / 2}, {.048f, .029f, h}, bronze, .003f);
            frame.box({u, .038f, h / 2}, {.079f, .017f, h}, rubber);
            if (i == n) break;
            Rng r(key.child("lite", i));
            auto bay = frame.offset(u + pitch / 2, .035f, .034f);
            bay.as(glazing)
                .local(Mat4::rotation_x(r.range(-.008f, .008f)))
                .pane(pitch - .047f, h - .06f, retail ? glass : lowE);
            if (!retail && r.chance(.71f)) {
                float drop = r.range(.13f, .88f) * h;
                bay.as(rooms).box({0, -.381f, h - drop / 2 - .024f}, {pitch - .012f, .01f, drop},
                                  r.chance(.6f) ? bed : concrete, 0, r.range(-.64f, .28f));
                bay.as(rooms).box({0, -.381f, h - drop - .024f}, {pitch, .026f, .026f}, bronze);
            }
        }
        for (float z : {.036f, h - .033f, retail ? 1.88f : h - .48f}) {
            frame.box({0, .004f, z}, {w, .15f, .062f}, bronze, .002f);
            frame.box({0, .078f, z}, {w, .027f, .049f}, bronze, .003f);
        }
        if (!curtain)
            f.local(Mat4::rotation_x(-.079f)).box({0, -.07f, .022f}, {w + .088f, .274f, .049f}, zinc, .004f);
    }

    void service(Frame f) {
        f.box({0, -.095f, 1.14f}, {1.21f, .19f, 2.28f}, bronze, .004f);
        f.box({0, -.041f, 1.097f}, {1.055f, .103f, 2.194f}, coating, .005f);
        f.box({0, .014f, .19f}, {1.024f, .012f, .34f}, zinc, .002f);
        f.rod({.418f, .007f, 1.02f}, {.418f, .093f, 1.02f}, .031f, satin);
        f.rod({.274f, .093f, 1.02f}, {.433f, .093f, 1.02f}, .017f, satin);
        for (float z : {.23f, 1.12f, 2.02f})
            f.rod({-.529f, .018f, z}, {-.529f, .018f, z + .108f}, .014f, zinc);
        f.box({0, .073f, 2.54f}, {.399f, .188f, .208f}, bronze, .02f);
        f.box({0, .162f, 2.511f}, {.336f, .071f, .122f}, coating, .019f);
        for (int i = -4; i <= 4; i++)
            f.box({i * .036f, .198f, 2.51f}, {.007f, .01f, .144f}, bronze);
        f.box({0, .58f, -.103f}, {1.7f, 1.19f, .19f}, concrete, .011f);
    }

    void awning(Frame f, int bays, float pitch) {
        float w = bays * pitch + .21f;
        f.box({0, .886f, 3.051f}, {w, 1.84f, .113f}, bronze, .009f);
        f.box({0, 1.799f, 3.021f}, {w + .034f, .086f, .204f}, bronze, .006f);
        f.box({0, 1.838f, 3.077f}, {w + .038f, .022f, .023f}, satin, .002f);
        for (int j = 0; j < 15; j++)
            f.box({0, .096f + .113f * j, 2.989f}, {w - .03f, .106f, .023f}, mat_id(B::WeatheredTimber), .002f,
                  .25f);
        for (int i = 0; i <= bays * 2; i++) {
            auto a = f.offset((i - bays) * pitch / 2, 0, 0);
            a.box({0, .88f, 3.026f}, {.061f, 1.809f, .206f}, bronze, .003f);
            if (i % 2) {
                a.rod({0, .85f, 2.911f}, {0, .85f, 2.946f}, .081f, bronze, 24);
                a.rod({0, .85f, 2.908f}, {0, .85f, 2.912f}, .058f, coating, 24);
                continue;
            }
            a.box({0, .026f, 3.848f}, {.15f, .064f, .247f}, bronze, .006f);
            Vec3 start{0, .054f, 3.85f}, end{0, 1.673f, 3.112f};
            a.rod(start, end, .018f, bronze);
            a.rod(lerp(start, end, .65f), lerp(start, end, .78f), .029f, satin, 8);
            for (auto p : {start, end})
                a.rod(p - X * .043f, p + X * .043f, .037f, bronze);
            for (float z : {3.766f, 3.934f})
                a.rod({0, .053f, z}, {0, .072f, z}, .016f, zinc, 6);
        }
    }

    float ladderX = 0;
    void elevation(int side) {
        bool end = side % 2, front = side == 0, rear = side == 2;
        float half = end ? y - .102f : x;
        auto f =
            group("Bay and pier elevation", walls, Mat4::rotation_z(-side * kHalfPi) * at(0, end ? x : y, 0));
        int bays = front ? 2 * int(std::round((half - 1.9f) / 3.69f)) + 1
                         : std::max(2, int(std::round(half / 1.89f)));
        float pier = curtain ? .106f : .72f;
        float pitch = (2 * half - pier - .28f) / bays;
        float clear = pitch - pier;
        auto key = seed.child("elevation", side);
        for (int k = 0; k < levels; k++) {
            auto floor = f.offset(0, 0, floorZ + (k ? lobby + (k - 1) * storey : 0));
            float h = k ? storey : lobby;
            float belt = curtain ? .065f : .225f;
            for (int i = 0; i <= bays; i++) {
                float u = (i - .5f * bays) * pitch;
                float extra = i == 0 || i == bays ? .14f : 0;
                auto bayKey = key.child("floor", k).child("bay", i);
                panel(floor.offset(u + std::copysign(extra / 2, u), 0, 0), bayKey.child("pier"), pier + extra,
                      h - belt);
                if (i == bays) break;
                auto a = floor.offset(u + pitch / 2, 0, 0);
                // Keep a blind bay for ladder standoffs, clear of opening lights.
                if (rear && i == bays - 1) {
                    ladderX = -u - pitch / 2;
                    panel(a, bayKey.child("ladder"), clear, h - belt);
                    continue;
                }
                bool retail = !k && front && shop;
                bool entrance = !k && front && i == bays / 2;
                bool back = !k && rear && i == bays / 2;
                float lo = (entrance || back) ? 0 : retail ? .375f : curtain ? .45f : .825f;
                float hi = back ? 2.28f : retail ? 3.075f : h - .75f;
                float w = back ? 1.21f : clear;
                if (back) {
                    for (float s : {-1.f, 1.f})
                        panel(a.offset(s * (clear + w) / 4, 0, 0), bayKey.child("return", s > 0),
                              (clear - w) / 2, hi);
                    service(a.as(entry));
                } else if (entrance) {
                    doors(a.as(entry).offset(0, -.303f, 0), clear, hi);
                } else {
                    if (retail) {
                        a.box({0, -.13f, .17f}, {clear, .31f, .34f}, granite, .006f);
                        a.box({0, -.115f, .35f}, {clear + .025f, .36f, .05f}, chalk, .005f);
                    } else
                        panel(a, bayKey.child("apron"), clear, lo);
                    window(a.offset(0, 0, lo).as(trim), bayKey, clear, hi - lo, retail);
                }
                panel(a.offset(0, 0, hi), bayKey.child("header"), clear, h - belt - hi, true);
            }
            float run = 2 * half + (end ? .1f : .19f);
            for (int j = 0; j < bays * 2; j++)
                floor.box({(j + .5f - bays) * run / (2 * bays), -.097f, h - belt / 2},
                          {run / (2 * bays) - .005f, .372f, belt}, curtain ? bronze : chalk, .007f);
            floor.box({0, .036f, h - belt}, {run, .117f, .044f}, curtain ? bronze : cast, .004f);
        }
        if (front && shade) awning(f.as(canopy).offset(0, 0, floorZ), bays, pitch);
    }
    void structure() {
        auto f = group("Footing and floor plates", base);
        f.box({0, 0, (floorZ - .55f) / 2}, {2 * x + .045f, 2 * y + .045f, floorZ + .55f}, concrete, .009f);
        for (int k = 0; k < levels; k++) {
            float z = floorZ + (k ? lobby + (k - 1) * storey : 0);
            float h = k ? storey : lobby;
            auto a = f.as(rooms).offset(0, 0, z);
            a.box({0, 0, h - .154f}, {2 * x - .46f, 2 * y - .46f, .258f}, concrete);
            a.box({0, 0, h - .385f}, {2 * x - .65f, 2 * y - .65f, .073f}, bed);
            a.box({0, 0, 0}, {2 * x - .58f, 2 * y - .58f, .009f}, rubber);
            a.box({0, 0, (h - .35f) / 2}, {1.46f * x, .17f, h - .35f}, dark);
            for (float s : {-1.f, 1.f}) {
                a.box({s * x * .724f, 0, (h - .35f) / 2}, {.127f, 1.39f * y, h - .35f}, rubber);
                for (float u = -x + 1.05f; u < x - .8f; u += 3.64f)
                    a.box({u, s * (y - 1.82f), (h - .35f) / 2}, {.324f, .324f, h - .35f}, cast, .014f);
            }
            for (float u = -x + .6f; u < x - .31f; u += .61f)
                a.box({u, 0, h - .43f}, {.022f, 2 * y - .65f, .022f}, zinc);
            for (float v = -y + .6f; v < y - .31f; v += 1.22f)
                a.box({0, v, h - .43f}, {2 * x - .65f, .024f, .022f}, zinc);
        }
        if (brick) clay();
        if (facade == "precast_concrete" || facade == "corrugated_metal") fixings();
        for (int i = 0; i < 4; i++)
            elevation(i);
    }

    void leader(Frame a) {
        a.box({0, -.096f, deck + .08f}, {.34f, .484f, .155f}, dark);
        a.box({0, .146f, deck - .058f}, {.44f, .301f, .308f}, zinc, .014f);
        a.box({0, .146f, deck + .081f}, {.478f, .327f, .047f}, satin, .004f);
        a.box({0, .146f, deck + .106f}, {.426f, .285f, .008f}, dark);
        a.box({0, .132f, deck / 2}, {.129f, .124f, deck - .42f}, zinc, .009f);
        for (float u : {-.04f, 0.f, .04f})
            a.box({u, .196f, deck / 2}, {.016f, .008f, deck - .42f}, zinc, .003f);
        for (float z = .42f; z < deck - .32f; z += 1.57f) {
            a.box({0, .098f, z}, {.169f, .225f, .046f}, bronze, .004f);
            for (float s : {-1.f, 1.f})
                a.rod({s * .064f, .21f, z}, {s * .064f, .218f, z}, .01f, wear > .49f ? rust : zinc, 6);
        }
        a.offset(0, .237f, .176f).local(Mat4::rotation_x(1.034f)).box({}, {.134f, .14f, .335f}, zinc, .009f);
        a.box({0, .49f, .008f}, {.437f, .821f, .098f}, concrete, .018f);
    }

    void perimeter() {
        for (int side = 0; side < 4; side++) {
            bool end = side % 2;
            float half = end ? y - .102f : x;
            auto a = group("Parapet and folded coping", cover,
                           Mat4::rotation_z(-side * kHalfPi) * at(0, end ? x : y, 0));
            float pos = half - .63f, cap = deck + parapet;
            auto section = [&](float u, float w, float z, int id) {
                auto p = a.offset(u, 0, deck + z);
                panel(p.as(walls), seed.child("parapet", side).child(id), w, parapet - z);
                p.box({0, -.315f, (parapet - z) / 2}, {w, .018f, parapet - z}, ply, 0, -.46f);
                if (!z)
                    p.offset(0, -.354f, .036f).local(Mat4::rotation_x(.79f)).box({}, {w, .117f, .013f}, ply);
            };
            if (side == 2) {
                section(0, 2 * pos - .34f, 0, 0);
                for (int s : {-1, 1}) {
                    section(s * pos, .34f, .156f, 2 + s);
                    section(s * (half - .23f), .46f, 0, 5 + s);
                    leader(a.as(drains).offset(s * pos, 0, 0));
                }
            } else
                section(0, 2 * half, 0, 0);
            float run = end ? 2 * y - .63f : 2 * x + .116f;
            int n = int(std::ceil(run / 2.37f));
            for (int j = 0; j < n; j++) {
                auto p = a.offset(run * ((j + .5f) / n - .5f), -.154f, cap);
                p.box({0, 0, .014f}, {run / n, .422f, .032f}, zinc, .003f, .18f * std::sin(j * 7.f));
                for (float s : {-1.f, 1.f}) {
                    p.box({0, s * .207f, -.044f}, {run / n, .016f, .128f}, zinc, .003f);
                    p.box({0, s * .213f, -.109f}, {run / n, .025f, .016f}, zinc, .003f);
                }
                if (j) p.box({-run / n / 2, 0, .027f}, {.052f, .443f, .028f}, satin, .003f);
            }
        }
        float h = deck + parapet;
        auto a = group("Rear access", access, at(ladderX, -y, 0) * Mat4::rotation_z(kPi));
        for (float u : {-.301f, .301f}) {
            a.box({u, .259f, h / 2 + .69f}, {.044f, .069f, h + .73f}, zinc, .005f);
            for (float z = .51f; z < h; z += 1.53f)
                a.box({u, .129f, z}, {.06f, .292f, .07f}, zinc, .004f);
            a.rod({u, .26f, h + 1.03f}, {u, -.38f, h + 1.03f}, .025f, zinc);
            a.rod({u, -.38f, h + 1.03f}, {u, -.38f, h - .076f}, .025f, zinc);
            a.box({u, -.333f, h - .072f}, {.073f, .15f, .076f}, zinc);
        }
        for (float z = .353f; z <= h + .07f; z += .301f)
            a.rod({-.31f, .265f, z}, {.31f, .265f, z}, .017f, zinc);
    }

    size_t stones = 0;
    void aggregate() {
        stones = asset.instances.size();
        for (int i = 0; i < 7; i++) {
            RockOptions o;
            o.material = i % 2 ? granite : mat_id(B::GravelRoad);
            o.subdivisions = 1;
            o.part = lot;
            Prototype p;
            p.name = "Screened stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("aggregate", i), Vec3(1), o));
            repeat(std::move(p));
        }
    }
    void chip(Rng &r, Vec3 p, float size, PartId part) {
        InstanceState st;
        st.part_override = part;
        st.nir_scale = r.range(.46f, 1.32f);
        st.tint_scale = Vec3(st.nir_scale);
        asset.instances[stones + r.range_int(0, 6)].add(
            Mat4::translation(p) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                Mat4::scale({size, size * r.range(.51f, 1.f), size * r.range(.32f, .74f)}),
            st);
    }

    void roofing() {
        float w = 2 * x - .61f, d = 2 * y - .61f;
        auto a = group("Insulated roof", cover, at(0, 0, deck));
        a.box({0, 0, -.08f}, {w, d, .131f}, rubber);
        struct Basin {
            Vec2 center, radii;
        };
        std::array<Basin, 11> pools;
        for (int i = 0; i < int(pools.size()); i++) {
            Rng r(seed.child("low_spot", i));
            pools[i] = {{r.range(-w * .46f, w * .46f), r.range(-d * .49f, d * .45f)},
                        {r.range(.49f, 1.98f), r.range(.3f, 1.21f)}};
        }
        int strips = gravel ? 1 : int(std::ceil(w / (roof == "epdm_dark" ? 3.02f : 1.83f)));
        float width = w / strips;
        for (int i = 0; i < strips; i++) {
            Rng r(seed.child("roll", i));
            float left = i * width - w / 2;
            float tint = r.range(-.41f, .1f);
            float resolution = std::min(22.f, std::sqrt(134000.f / (w * d)));
            auto m =
                grid(int(width * resolution), int(d * resolution), gravel ? mat_id(B::GravelRoad) : ply,
                     cover, [&](float u, float v, SurfaceAttrs &t) {
                         Vec3 p{left + u * width, (v - .5f) * d, 0};
                         float margin = std::min(w / 2 - std::abs(p.x), d / 2 - std::abs(p.y));
                         float fuzz = fbm(phase + p * 2.06f, 4);
                         float silt = 0;
                         for (auto &b : pools) {
                             float dist =
                                 std::hypot((p.x - b.center.x) / b.radii.x, (p.y - b.center.y) / b.radii.y) +
                                 .29f * fuzz;
                             float ring = 1 - smoothstep(.015f, .128f, std::abs(dist - 1));
                             silt = std::max(silt, .45f * (1 - smoothstep(.82f, 1.05f, dist)) + .7f * ring);
                         }
                         float dirt =
                             saturate(wear * (1.33f * silt + .98f * std::exp(-margin * 4) + .88f * fuzz));
                         t.color_jitter = clampf(tint + .49f * fuzz - 1.32f * dirt, -1, 1);
                         t.wear = dirt;
                         t.moisture = dirt * (.44f + .52f * env.moisture);
                         t.ao = 1 - .66f * dirt;
                         p.z = (gravel ? .019f : .0045f) * fuzz +
                               env.snow_load * (.058f + .037f * fuzz + .1f * std::exp(-margin * 2));
                         return p;
                     });
            append_mesh(a.m, m, a.xf);
            if (i) {
                a.box({left, 0, .001f}, {.082f, d, .009f}, ply, 0, tint - .63f);
                a.box({left + .037f, 0, .006f}, {.012f, d, .005f}, ply, 0, tint + .21f);
            }
            if (!gravel && r.chance(wear * .91f)) {
                float len = r.range(.31f, .76f);
                auto b = a.offset(left + width * r.range(.22f, .78f), r.range(-y + .94f, y - .94f), .004f)
                             .local(Mat4::rotation_z(r.range(-.1f, .1f)));
                b.box({}, {.39f, len, .007f}, rubber);
                b.box({0, 0, .004f}, {.365f, len - .023f, .005f}, roof == "epdm_dark" ? concrete : ply, 0,
                      .45f);
            }
        }
        if (gravel)
            for (int i = 0; i < std::min(123000, int(w * d * 405)); i++) {
                Rng r(seed.child("ballast", i));
                chip(r, {r.range(-w / 2, w / 2), r.range(-d / 2, d / 2), deck}, r.range(.011f, .04f), cover);
            }
    }
    void condenser(Frame a, CurveSet &wire) {
        a.rim(-.017f, .414f, .043f, .105f, bronze, 64);
        a.rim(.083f, .414f, .022f, .022f, zinc, 64);
        a.rod({0, 0, -.044f}, {0, 0, .061f}, .082f, zinc, 32);
        for (int i = 0; i < 5; i++) {
            auto b = a.local(Mat4::rotation_z(kTwoPi * i / 5));
            auto blade = grid(11, 5, satin, plant, [](float u, float v, SurfaceAttrs &) {
                return Vec3{.056f + .294f * u - .025f * v * v,
                            .126f * u * u + (v - .5f) * (.092f + .066f * u),
                            .033f + (v - .5f) * (.063f - .021f * u) + .009f * std::sin(v * kPi)};
            });
            append_mesh(a.m, blade, b.xf);
        }
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = bronze;
        wire.part = plant;
        for (int i = 1; i <= 16; i++) {
            float radius = .0247f * i;
            std::vector<Vec3> loop;
            for (int j = 0; j <= 54; j++) {
                float t = kTwoPi * j / 54;
                loop.push_back(a.xf.transform_point({radius * std::cos(t), radius * std::sin(t), .118f}));
            }
            wire.add_strand(loop, std::vector<float>(loop.size(), .0033f));
        }
        for (int j = 0; j < 12; j++) {
            auto spoke = a.local(Mat4::rotation_z(j * kTwoPi / 12));
            spoke.rod({0, 0, .113f}, {.402f, 0, .113f}, .0046f, bronze, 7);
            if (j % 2) spoke.rod({.403f, 0, .094f}, {.403f, 0, .124f}, .01f, zinc, 6);
        }
        a.rod({0, 0, .107f}, {0, 0, .128f}, .059f, bronze, 24);
    }

    void louver(Frame a, float w) {
        a.box({0, -.032f, 0}, {w, .041f, .774f}, dark);
        for (float s : {-1.f, 1.f}) {
            a.box({s * w / 2, .014f, 0}, {.043f, .102f, .814f}, coating, .005f);
            a.box({0, .014f, s * .393f}, {w, .102f, .038f}, coating, .004f);
        }
        for (int j = -6; j <= 6; j++) {
            auto fin = a.offset(0, .028f, j * .056f).local(Mat4::rotation_x(-.43f));
            fin.box({}, {w - .035f, .057f, .006f}, zinc, .0015f);
            fin.box({0, .026f, -.004f}, {w - .035f, .006f, .012f}, coating);
        }
        a.box({0, .067f, 0}, {.027f, .018f, .772f}, coating, .003f);
    }

    size_t packagedUnit() {
        Prototype p;
        p.name = "Twin condenser packaged air handler";
        Frame a{p.meshes.emplace_back(), plant};
        a.box({0, 0, .024f}, {2.65f, 1.72f, .075f}, rubber, .011f);
        a.box({0, 0, .196f}, {2.32f, 1.42f, .32f}, zinc, .009f);
        a.box({0, 0, .339f}, {2.52f, 1.58f, .116f}, bronze, .008f);
        a.box({0, 0, .406f}, {2.57f, 1.613f, .067f}, zinc, .007f);
        a.box({0, 0, .86f}, {2.454f, 1.478f, .89f}, dark);
        for (int s : {-1, 1}) {
            auto side = a.local(Mat4::rotation_z(s < 0 ? kPi : 0)).offset(0, .766f, .889f);
            louver(side.offset(-s * .391f, 0, 0), 1.598f);
            auto door = side.offset(s * .831f, 0, 0);
            door.box({0, .011f, 0}, {.792f, .074f, .919f}, coating, .009f);
            door.box({-.238f, .062f, -.022f}, {.043f, .047f, .223f}, bronze, .008f);
            for (float u : {-.348f, .348f})
                for (float z : {-.392f, 0.f, .392f}) {
                    bool oxide = wear > .34f && u > 0 && z < .1f;
                    door.rod({u, .046f, z}, {u, .052f, z}, .018f, oxide ? rust : zinc);
                    door.rod({u, .05f, z}, {u, .061f, z}, .01f, satin, 6);
                }
            door.box({.154f, .051f, .234f}, {.281f, .006f, .132f}, satin);
            door.box({.154f, .055f, .275f}, {.263f, .004f, .032f}, caution);
            for (int i = 0; i < 4; i++)
                door.box({.154f, .055f, .19f + i * .016f}, {.249f, .003f, .005f}, bronze);
            for (float u : {-1.234f, 1.234f})
                side.box({u, .008f, 0}, {.069f, .092f, .928f}, coating, .006f);
            auto end = a.local(Mat4::rotation_z(-s * kHalfPi)).offset(0, 1.246f, .889f);
            if (s < 0)
                louver(end, 1.483f);
            else
                for (int i = -1; i <= 1; i++) {
                    end.box({i * .501f, 0, 0}, {.491f, .067f, .919f}, coating, .006f, .09f * i);
                    for (int j = -2; j <= 2; j++)
                        end.box({i * .501f + j * .079f, .034f, 0}, {.021f, .009f, .79f}, coating, .003f);
                }
        }
        // A disconnect and a flexible whip feed the compressor compartment.
        auto feed = a.offset(1.273f, .315f, .615f);
        feed.box({.071f, 0, 0}, {.137f, .296f, .347f}, zinc, .006f);
        feed.box({.139f, 0, 0}, {.024f, .314f, .371f}, coating, .006f);
        feed.box({.16f, 0, .047f}, {.035f, .119f, .075f}, bronze, .004f);
        feed.box({.194f, 0, .064f}, {.067f, .063f, .03f}, caution, .004f);
        auto &whip = p.curves.emplace_back();
        whip.type = CurveSet::CurveType::RoundBSpline;
        whip.material = rubber;
        whip.part = plant;
        whip.add_strand({{1.346f, .313f, .456f},
                         {1.346f, .313f, .211f},
                         {1.351f, .29f, .132f},
                         {1.353f, .011f, .127f},
                         {1.35f, -.459f, .121f},
                         {1.274f, -.714f, .117f},
                         {1.21f, -.714f, .056f}},
                        {.018f, .018f, .018f, .018f, .018f, .018f, .018f});
        a.rod({1.212f, -.714f, .052f}, {1.212f, -.714f, .116f}, .054f, zinc);
        a.box({0, 0, 1.35f}, {2.61f, 1.662f, .087f}, coating, .01f);
        a.box({.45f, 0, 1.394f}, {.014f, 1.64f, .009f}, bronze);
        a.box({.862f, 0, 1.398f}, {.777f, 1.59f, .021f}, coating, .006f, -.23f);
        for (float u : {-.793f, .088f}) {
            auto fan = a.offset(u, 0, 1.41f);
            fan.rod({0, 0, -.025f}, {0, 0, -.009f}, .388f, dark, 64);
            condenser(fan, p.curves.emplace_back());
        }
        // Both insulated sections turn down into separately flashed roof boots.
        for (float u : {-.616f, .43f}) {
            auto d = a.offset(u, 0, 0);
            d.box({0, -2.09f, .039f}, {1.01f, .92f, .11f}, rubber, .009f);
            d.box({0, -2.09f, .132f}, {.876f, .81f, .128f}, zinc, .008f);
            d.box({0, -2.09f, .412f}, {.748f, .686f, .581f}, zinc, .008f);
            d.box({0, -1.604f, .757f}, {.749f, 1.668f, .519f}, zinc, .011f);
            for (float v : {-.888f, -1.451f, -2.019f, -2.399f})
                d.box({0, v, .757f}, {.78f, .036f, .545f}, satin, .004f);
            for (float s : {-1.f, 1.f}) {
                d.box({s * .308f, -1.344f, .072f}, {.204f, .328f, .16f}, rubber, .012f);
                d.rod({s * .308f, -1.344f, .131f}, {s * .308f, -1.344f, .473f}, .024f, zinc);
                d.rod({s * .318f, -2.091f, .19f}, {s * .318f, -2.091f, .234f}, .04f, bronze);
            }
            d.box({0, -1.344f, .48f}, {.946f, .079f, .049f}, zinc, .005f);
        }
        return repeat(std::move(p));
    }

    void hatch(Frame a) {
        a.box({0, 0, .045f}, {1.45f, 1.39f, .114f}, rubber, .012f);
        a.box({0, 0, .233f}, {1.21f, 1.15f, .406f}, zinc, .017f);
        a.box({0, 0, .438f}, {1.295f, 1.246f, .093f}, coating, .013f);
        a.box({0, 0, .487f}, {1.19f, 1.14f, .026f}, coating, .011f);
        for (float s : {-1.f, 1.f}) {
            a.rod({s * .701f, -.66f, 1.22f}, {s * .701f, .66f, 1.22f}, .024f, caution);
            a.rod({s * .701f, -.66f, .81f}, {s * .701f, .66f, .81f}, .019f, caution);
            for (float v : {-.66f, .66f}) {
                a.box({s * .701f, v, .115f}, {.145f, .145f, .078f}, bronze, .005f);
                a.rod({s * .701f, v, .09f}, {s * .701f, v, 1.24f}, .027f, caution);
            }
            a.rod({s * .36f - .11f, -.613f, .478f}, {s * .36f + .11f, -.613f, .478f}, .024f, bronze);
        }
        for (float z : {.81f, 1.22f})
            a.rod({-.7f, -.66f, z}, {.7f, -.66f, z}, .023f, caution);
        a.box({0, .62f, .389f}, {.144f, .071f, .148f}, bronze, .009f);
    }

    void dome(Frame a) {
        a.box({0, 0, .025f}, {1.69f, 1.33f, .081f}, rubber, .007f);
        a.box({0, 0, .196f}, {1.458f, 1.09f, .359f}, coating, .008f);
        a.box({0, 0, .353f}, {1.541f, 1.167f, .083f}, zinc, .007f);
        a.box({0, 0, .395f}, {1.433f, 1.059f, .017f}, rubber);
        a.box({0, 0, .406f}, {1.347f, .97f, .015f}, bed);
        auto shell = grid(32, 24, glass, lights, [](float u, float v, SurfaceAttrs &) {
            float x = 2 * u - 1, y = 2 * v - 1;
            return Vec3{.69f * x, .498f * y, .399f + .218f * std::sqrt((1 - x * x) * (1 - y * y))};
        });
        append_mesh(a.m, shell, a.xf);
    }

    void vent(Frame a, bool turbine) {
        a.box({0, 0, .021f}, {.61f, .61f, .067f}, rubber, .009f);
        float r = turbine ? .179f : .066f;
        append_mesh(a.m, geom_ops::make_cylinder(r + .1f, r + .014f, .191f, 24, 1, zinc, plant),
                    a.xf * at(0, 0, .043f));
        a.rim(.19f, r, .012f, turbine ? .224f : .474f, zinc, 24);
        if (!turbine) return;
        a.rod({0, 0, .394f}, {0, 0, .727f}, .179f, dark, 32);
        a.rod({0, 0, .72f}, {0, 0, .754f}, .205f, zinc, 32);
        for (int j = 0; j < 23; j++) {
            auto vane = grid(3, 12, zinc, plant, [&](float u, float v, SurfaceAttrs &) {
                float phi = j * kTwoPi / 23 + .42f * v + .28f * u;
                float rad = .193f + .078f * std::sin(v * kPi) - .041f * u;
                return Vec3{rad * std::cos(phi), rad * std::sin(phi), .388f + .346f * v};
            });
            append_mesh(a.m, vane, a.xf);
        }
    }
    void array() {
        auto mat = asset.custom_materials.get(dark);
        mat.name = "solar_panel";
        mat.reflectance =
            Spectrum12({.065, .060, .049, .036, .026, .021, .017, .014, .015, .019, .027, .045});
        mat.coat_weight = .38f;
        mat.roughness = .16f;
        mat.ior = 1.52f;
        mat.density_kg_m3 = 2460;
        mat.thermal_emissivity = .85f;
        mat.specific_heat_j_kgk = 760;
        auto silicon = asset.custom_materials.register_material(mat);
        Prototype p;
        p.name = "Ballasted photovoltaic module";
        Frame rack{p.meshes.emplace_back(), pv};
        auto panel = rack.offset(0, 0, .391f).local(Mat4::rotation_x(-.245f));
        panel.box({}, {1.061f, 1.839f, .044f}, satin, .004f);
        panel.box({0, 0, .026f}, {1.024f, 1.8f, .017f}, silicon, .003f);
        for (int i = -2; i <= 2; i++)
            panel.box({i * .17f, 0, .035f}, {.004f, 1.8f, .002f}, zinc);
        for (int i = -4; i <= 4; i++)
            panel.box({0, i * .18f, .035f}, {1.024f, .005f, .002f}, zinc);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) {
                auto foot = rack.offset(s * .431f, t * .714f, 0);
                foot.box({0, 0, .05f}, {.177f, .261f, .116f}, concrete, .007f);
                foot.rod({0, 0, .06f}, {0, 0, .37f - t * .18f}, .023f, zinc);
            }
        auto id = repeat(std::move(p));
        int n = int((2 * x - 2.4f) / 1.103f);
        int rows = std::max(1, int((y - 2.56f) / 2.27f));
        for (int j = 0; j < rows; j++)
            for (int i = 0; i < n; i++)
                asset.instances[id].add(at((i + .5f - n * .5f) * 1.103f, y - 1.594f - 2.27f * j, deck));
    }

    void equipment() {
        // Reserve disjoint strips for the hatch and vents, mechanical plant,
        // walkway, and front solar field. Narrow roofs use smaller package sizes.
        size_t unit = packagedUnit();
        float step = std::min(6.21f, (2 * x - 3.13f) / units);
        float scale = std::min(1.f, step / 2.922f);
        for (int i = 0; i < units; i++) {
            Rng r(seed.child("rtu", i));
            float u = (i + .5f - .5f * units) * step;
            asset.instances[unit].add(at(u, r.range(-.143f, .123f), deck) *
                                      Mat4::scale(scale * r.range(.91f, 1.f)));
        }
        auto a = group("Penetrations and service route", plant, at(0, 0, deck));
        float v = -y + 1.23f;
        hatch(a.as(access).offset(-x + 1.37f, v, 0));
        dome(a.as(lights).offset(0, v, 0));
        dome(a.as(lights).offset(x - 1.69f, v, 0));
        for (float s : {-1.f, 1.f}) {
            vent(a.offset(s * (x - 1.23f) * .536f, v + .12f, 0), true);
            vent(a.offset(s * (x - .917f), -.985f, 0), false);
            if (!solar) dome(a.as(lights).offset(s * .48f * x, y - 1.94f, 0));
        }
        auto mat = a.as(access);
        for (float u = -x + 1.28f; u < x - .89f; u += .705f)
            mat.box({u, 1.523f, .034f}, {.679f, .756f, .046f}, rubber, .007f, .22f * std::sin(u * 9));
        int n = int(std::round((1.2f - v - .7f) / .71f));
        float dy = (1.15f - v - .7f) / n;
        for (int j = 0; j < n; j++)
            mat.box({-x + 1.28f, 1.15f - (j + .5f) * dy, .034f}, {.679f, dy - .024f, .046f}, rubber, .007f);
        if (solar) array();
    }

    void landscaping() {
        size_t first = asset.instances.size();
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Fountain grass";
            p.curves.resize(2);
            p.curves[0].material = mat_id(B::LiveGrass);
            p.curves[1].material = mat_id(B::DryGrass);
            for (auto &c : p.curves)
                c.part = verge;
            for (int j = 0; j < 207; j++) {
                Rng r(seed.child("clump", i).child(j));
                Vec2 d = r.disk();
                Vec3 root{.094f * d.x, .094f * d.y, -.023f};
                float h = r.range(.36f, .87f) * (1 - .3f * length(d));
                Vec3 bow{d.x * .49f, d.y * .49f, 0};
                float w = r.range(.002f, .006f);
                bool dry = r.chance(.45f - .32f * env.moisture);
                p.curves[dry].add_strand({root, root + Z * h * .44f + bow * .12f,
                                          root + Z * h * .83f + bow * .39f, root + Z * h + bow * .76f,
                                          root + Z * h * (1 - .41f * length(d)) + bow},
                                         {w, w, .8f * w, .44f * w, .00012f}, r.range(-1, 1));
            }
            repeat(std::move(p));
        }
        if (shop) {
            auto pot = group("Weathering steel planters", walk, at(0, y + .602f, .164f));
            auto patina = finish(rust, "corten", {.218, .071, .024}, .26f, .69f);
            int bays = 2 * int(std::round((x - 1.9f) / 3.69f)) + 1;
            float width = (2 * x - 1.f) / bays;
            for (int i = 1; i < bays; i++) {
                float u = (i - .5f * bays) * width;
                auto a = pot.offset(u, 0, 0);
                a.box({0, 0, .05f}, {.566f, .457f, .102f}, bronze, .008f);
                a.box({0, 0, .276f}, {.677f, .554f, .435f}, patina, .008f);
                a.box({0, 0, .494f}, {.701f, .58f, .037f}, patina, .004f);
                a.box({0, 0, .511f}, {.644f, .532f, .015f}, mat_id(B::DampSoil));
                for (int j = 0; j < 18; j++) {
                    Rng r(seed.child("planter", i).child(j));
                    float k = r.range(.45f, .9f) * (1 - .83f * env.burn_severity);
                    asset.instances[first + r.range_int(0, 4)].add(
                        a.xf * at(r.range(-.22f, .22f), r.range(-.18f, .18f), .513f) *
                        Mat4::rotation_z(r.uniform() * kTwoPi) * Mat4::scale(k));
                }
            }
        }
        for (int s : {-1, 1}) {
            auto key = seed.child("verge", s > 0);
            for (int i = 0; i < y * 25; i++) {
                Rng r(key.child("grass", i));
                float v = r.range(-y - .27f, y - .45f);
                float k = r.range(.24f, 1.2f) * (1 - .85f * env.burn_severity);
                asset.instances[first + r.range_int(0, 4)].add(at(s * (x + r.range(.21f, 1.25f)), v, 0) *
                                                               Mat4::rotation_z(r.uniform() * kTwoPi) *
                                                               Mat4::scale(k));
            }
            for (int i = 0; i < y * 750; i++) {
                Rng r(key.child("grit", i));
                chip(r, {s * (x + r.range(.023f, 1.34f)), r.range(-y - .49f, y), 0}, r.range(.013f, .065f),
                     walk);
            }
        }
    }

    void site() {
        CutoutVolume pad;
        pad.center = {0, 4, 0};
        pad.half_extents = {x + 1.49f, y + 5.52f, 1};
        pad.blend_width = 2.7f;
        asset.cutouts.push_back(pad);
        auto &hint = asset.terrain_hint;
        hint.patch_radius = 50;
        hint.accent_radius = 25;
        hint.slope_deg = .62f;
        hint.grass_density = 5;
        hint.preferred_target_z = deck * .49f;
        auto f = group("Scored sidewalk and parking", walk, at(0, y, 0));
        int slabs = 2 * int(std::round((x + 1.2f) / 1.53f - .5f)) + 1;
        float w = 2 * x + 2.4f, pitch = w / slabs;
        for (int i = 0; i < slabs; i++) {
            Rng r(seed.child("slab", i));
            auto p = f.offset((i + .5f) * pitch - w / 2, 0, 0);
            // Lower the outer sidewalk panel to meet the pedestrian aisle.
            if (i == slabs / 2) {
                p.box({0, .663f, .055f}, {pitch - .011f, 1.316f, .228f}, cast, .006f);
                p.local(Mat4::from_basis(X, {0, 1, -.095f}, Z, {0, 2.077f, -.015f}))
                    .box({}, {pitch - .011f, 1.51f, .224f}, cast, .006f);
                continue;
            }
            for (int j = 0; j < 2; j++)
                p.box({0, .663f + 1.325f * j, .055f}, {pitch - .011f, 1.316f, .228f}, cast, .006f,
                      r.range(-.39f, .32f));
            p.box({0, 2.742f, .048f}, {pitch - .008f, .186f, .248f}, granite, .013f, r.range(-.42f, .31f));
        }
        auto a = f.as(lot);
        a.box({0, 5.88f, -.06f}, {w, 6.24f, .158f}, asphalt, .012f);
        int n = 2 * int((x + 1) / 2.68f) + 1;
        pitch = w / n;
        auto paving = grid(int(w * 11), 85, asphalt, lot, [&](float u, float v, SurfaceAttrs &t) {
            Vec3 p{w * (u - .5f), 2.81f + 6.19f * v, .025f};
            float center = std::abs(std::remainder(p.x, pitch));
            float stain = std::hypot(center * .84f, v * 4 - 1.13f) + .23f * fbm(phase + p * 4.1f, 3);
            float oil = (1 - smoothstep(.08f, .58f, stain)) * wear;
            float gutter = std::exp(-v * 21);
            t.color_jitter = clampf(.95f * fbm(phase + p * 1.54f, 4) - oil - gutter, -1, 1);
            t.moisture = oil + .51f * gutter;
            t.ao = 1 - oil;
            return p;
        });
        append_mesh(a.m, paving, a.xf);
        CurveSet cracks;
        cracks.name = "Asphalt shrinkage cracks";
        cracks.material = dark;
        cracks.part = lot;
        for (int i = 0; i < wear * 11; i++) {
            Rng r(seed.child("crack", i));
            Vec3 p{r.range(-w / 2 + .35f, w / 2 - .35f), r.range(3.05f, 8.92f), .025f};
            Vec2 d = r.disk() * .095f;
            for (int j = 0; j < 39; j++) {
                Vec2 step = d + r.disk() * .064f;
                Vec3 q = p + Vec3{step.x, step.y, 0};
                if (std::abs(q.x) > w / 2 || q.y > 9 || q.y < 2.82f) break;
                cracks.add_strand({a.xf.transform_point(p), a.xf.transform_point(q)}, {.005f, .004f});
                p = q;
            }
        }
        if (!cracks.empty()) asset.curves.push_back(std::move(cracks));
        auto stripe = finish(asphalt, "traffic_paint", {.55, .534, .421}, .57f, .83f);
        for (int i = 0; i < n; i++) {
            float u = (i + .5f) * pitch - w / 2;
            Rng r(seed.child("stall", i));
            auto p = a.offset(u, 3.552f + r.range(-.041f, .041f), .024f)
                         .local(Mat4::rotation_z(r.range(-.022f, .022f)));
            if (i != n / 2) {
                p.box({0, 0, .079f}, {1.796f, .191f, .158f}, concrete, .032f, r.range(-.41f, .47f));
                for (float s : {-1.f, 1.f}) {
                    p.rod({s * .621f, 0, .152f}, {s * .621f, 0, .163f}, .034f, dark);
                    p.rod({s * .621f, 0, .158f}, {s * .621f, 0, .168f}, .018f, wear > .38f ? rust : zinc, 7);
                }
            } else {
                for (int j = 0; j < 8; j++) {
                    a.offset(0, 3.52f + .579f * j, .026f)
                        .local(Mat4::rotation_z(.38f))
                        .box({}, {(pitch - .11f) / std::cos(.38f), .086f, .002f}, stripe, 0, -.35f);
                }
            }
            if (i)
                for (int j = 0; j < 94; j++) {
                    if (r.chance(.041f * wear)) continue;
                    a.box({u - pitch / 2, 2.907f + .058f * j, .026f}, {r.range(.081f, .104f), .058f, .002f},
                          stripe, 0, r.range(-.94f, .15f));
                }
        }
        for (int i = 0; i < int(138 * w); i++) {
            Rng r(seed.child("gutter", i));
            chip(r, {r.range(-w / 2, w / 2), y + 2.84f + std::abs(r.normal(0, .123f)), .025f},
                 r.range(.003f, .021f), lot);
        }
        landscaping();
    }

    void build() {
        structure();
        aggregate();
        roofing();
        perimeter();
        equipment();
        site();
        for (auto &m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                auto p = m.positions[i];
                auto &a = m.attrs[i];
                a.height_above_ground = p.z;
                if (p.z < deck && std::abs(p.x) < x - .28f && std::abs(p.y) < y - .28f)
                    a.sky_exposure = .055f;
                if (shade && p.z < 3.14f && p.y >= y && p.y < y + 1.8f && std::abs(p.x) < x)
                    a.sky_exposure *= .22f;
            }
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

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "commercial_modular";
    asset.category = "building";
    Building b{asset, seed, env, params};
    if (!b.brick && !b.curtain && b.facade != "precast_concrete" && b.facade != "stucco" &&
        b.facade != "corrugated_metal")
        return false;
    if (!b.gravel && b.roof != "tpo_membrane" && b.roof != "epdm_dark") return false;
    b.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "commercial_modular", "building",
    "Mixed-use commercial block with interchangeable cladding, storefront and serviced low-slope roof",
    generate)
