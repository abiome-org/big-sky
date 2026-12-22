#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

M finish(MaterialLibrary& lib, B base, const char* name, Vec3 rgb, float nir, float rough, D detail, float coat = 0) {
    auto m = lib.get(mat_id(base));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    // Loose or fibrous surfaces trap light and lack a coherent air-solid interface.
    if (detail == D::SoilGravel) m.ior = 1.17f;
    m.weathering_tint = rgb * .45f + Vec3{.04f, .031f, .02f};
    if (coat > 0) {
        m.coat_weight = coat;
        m.coat_roughness = .3f;
    }
    if (m.mat_class == MaterialClass::ThinFoliage) {
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .6f, nir * .6f);
        m.coat_weight = .06f;
        m.coat_roughness = .45f;
    }
    return lib.register_material(m);
}

// Regular grid with its own normals, so adjoining patches keep a hard arris.
template <class F> void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

void trim(Mesh& m) {
    if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
    geom_ops::ensure_attrs(m);
    // Nothing here is UV mapped, and shading derives its tangent from the normal.
    m.uvs.clear();
    m.tangents.clear();
    m.uvs.shrink_to_fit();
    m.tangents.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_materials.shrink_to_fit();
    m.face_parts.shrink_to_fit();
}

Mat4 along(Vec3 p, Vec3 axis) {
    auto f = Basis::from_normal(axis);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

// Everything sharing one coating. Colour, rust and runs are baked in asset space.
struct Coat {
    Mesh mesh;
    Vec3 rgb;
    float nir, rusty, grime;
    Vec3 off;
    PartId part = 0;

    Coat(M mat, Vec3 c, float ir, float rust, float dirt, Seed key) : rgb(c), nir(ir), rusty(rust), grime(dirt) {
        mesh.default_material = mat;
        off = Rng(key).unit_sphere() * 40;
    }

    void add(Mesh m, const Mat4& xf = {}, float bias = 0) {
        if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = xf.transform_point(m.positions[i]), n = normalize(xf.transform_vector(m.normals[i]));
            float cloud = fbm(off + p * Vec3{5, 5, 2.2f}, 3), fine = gradient_noise(off + p * 58);
            float run = smoothstep(.12f, .5f, gradient_noise(off + p * Vec3{17, 17, .8f})) * (1 - std::abs(n.z));
            float rust = smoothstep(.56f, .8f, .5f * rusty + .55f * cloud + .2f * fine + bias + .16f * smoothstep(.5f, .1f, p.z));
            Vec3 c = rgb * (1 + .1f * cloud + .06f * fine);
            float dirt = saturate(grime * (.45f * run + .3f * saturate(cloud + .25f) + .4f * smoothstep(.9f, .1f, p.z) + .25f * saturate(-n.z)));
            c = lerp(c, {.17f, .135f, .095f}, dirt);
            c = lerp(c, lerp({.165f, .064f, .026f}, {.075f, .033f, .018f}, saturate(.5f + cloud + fine)), .92f * rust);
            m.vertex_albedo.emplace_back(c, lerpf(lerpf(nir, .24f, dirt), .185f, rust));
        }
        if (m.face_materials.empty()) m.default_material = mesh.default_material;
        m.default_part = part;
        m.face_materials.clear();
        m.face_parts.clear();
        geom_ops::append_mesh(mesh, m, xf);
    }

    void box(const Mat4& xf, Vec3 half, float bevel = .004f, float bias = 0) {
        add(geom_ops::make_beveled_box(half, bevel, mesh.default_material, part), xf, bias);
    }
    // Panel subdivided for baked colour, with softly broken edges.
    void panel(const Mat4& xf, float w, float h) {
        Mesh m;
        patch(m, std::max(2, int(w / .035f)), std::max(2, int(h / .035f)), [&](float u, float v) {
            Vec3 p{(u - .5f) * w, (v - .5f) * h, 0};
            float rim = std::min(w * .5f - std::abs(p.x), h * .5f - std::abs(p.y));
            p.z = -.004f * smoothstep(.02f, 0, rim) + .0012f * gradient_noise(off + p * 4);
            return p;
        });
        add(std::move(m), xf);
    }
    void tube(const std::vector<Vec3>& path, float r, int n = 16) {
        Mesh m;
        for (size_t k = 0; k < path.size(); ++k) {
            Vec3 t = normalize(path[std::min(k + 1, path.size() - 1)] - path[k ? k - 1 : 0]);
            Vec3 u = normalize(cross(std::abs(t.z) > .95f ? X : Z, t)), v = cross(t, u);
            for (int i = 0; i < n; ++i) {
                float a = kTwoPi * i / n;
                m.positions.push_back(path[k] + (u * std::cos(a) + v * std::sin(a)) * r);
                if (!k) continue;
                uint32_t p = k * n + i, q = k * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {p - n, q - n, q, p - n, q, p});
            }
        }
        add(std::move(m));
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 16) { add(geom_ops::make_cylinder(r, r, length(b - a), n, std::max(1, int(length(b - a) / .08f)), mesh.default_material, part), along(a, b - a)); }
    void bolt(Vec3 p, Vec3 axis, float r) {
        Vec3 d = normalize(axis);
        add(geom_ops::make_cylinder(r * 1.5f, r * 1.5f, r * .3f, 14, 1, mesh.default_material, part), along(p, d), .08f);
        add(geom_ops::make_cylinder(r, r * .93f, r * 1.1f, 6, 1, mesh.default_material, part), along(p + d * (r * .3f), d), .08f);
    }
    // Surface of revolution about local Z. Sharp profile corners split into separate charts.
    void turn(const Mat4& xf, const std::vector<Vec2>& prof, int n, float bias = 0) {
        size_t start = 0;
        for (size_t i = 1; i < prof.size(); ++i) {
            bool last = i + 1 == prof.size();
            bool sharp = !last && dot((prof[i] - prof[i - 1]) * (1 / length(prof[i] - prof[i - 1])),
                                      (prof[i + 1] - prof[i]) * (1 / length(prof[i + 1] - prof[i]))) < .72f;
            if (!last && !sharp) continue;
            Mesh m;
            int rows = i - start;
            for (int j = 0; j <= rows; ++j)
                for (int k = 0; k < n; ++k) {
                    Vec2 q = prof[start + j];
                    m.positions.push_back(radial(kTwoPi * k / n) * std::max(q.x, 1e-4f) + Z * q.y);
                    if (!j) continue;
                    uint32_t a = j * n + k, b = j * n + (k + 1) % n;
                    m.indices.insert(m.indices.end(), {a - n, b - n, b, a - n, b, a});
                }
            add(std::move(m), xf, bias);
            start = i;
        }
    }
};

struct WindMachine {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float hub, span, facing, park;
    PartId towerPart, headPart, bladePart, enginePart, exhaustPart, panelPart, tankPart, padPart, gravelPart, fuelPart, grassPart;
    M enamel, gel, casting, housing, black, zinc, glass, amber, concrete, gravel, cured, green;
    Coat white, cover, iron, dark, bright;
    static constexpr float slab = .11f;
    static constexpr Vec3 engineAt{1.72f, 0, slab}, tankAt{-2.85f, -.55f, 0};

    static Vec3 colour(const AssetParams& p) {
        auto c = p.get_string("housing_color", "red");
        if (c == "blue") return {.028f, .07f, .165f};
        if (c == "green") return {.035f, .09f, .045f};
        if (c == "yellow") return {.42f, .245f, .025f};
        return {.205f, .032f, .022f};
    }

    WindMachine(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState e)
        : out(asset), seed(root), env(e),
          enamel(finish(asset.custom_materials, B::DefaultNeutral, "wind_tower_enamel", {.56f, .565f, .54f}, .6f, .46f, D::None, .14f)),
          gel(finish(asset.custom_materials, B::DefaultNeutral, "fan_blade_gelcoat", {.58f, .58f, .55f}, .6f, .36f, D::None, .25f)),
          casting(finish(asset.custom_materials, B::DefaultNeutral, "gearhead_cast_iron", {.1f, .1f, .1f}, .13f, .68f, D::None)),
          housing(finish(asset.custom_materials, B::DefaultNeutral, "engine_hood_enamel", {.2f, .032f, .022f}, .34f, .42f, D::None, .16f)),
          black(finish(asset.custom_materials, B::DefaultNeutral, "wind_machine_black", {.022f, .022f, .022f}, .035f, .62f, D::None)),
          zinc(finish(asset.custom_materials, B::GalvanizedSteel, "wind_machine_zinc", {.35f, .355f, .35f}, .29f, .48f, D::None)),
          white(enamel, {.565f, .57f, .545f}, .6f, .1f + .75f * e.weathering, .2f + .8f * e.weathering, root.child("white")),
          cover(housing, lerp(colour(params), Vec3{.25f, .13f, .1f}, .25f * e.weathering), .34f, .15f + .6f * e.weathering, .3f + .8f * e.weathering, root.child("hood")),
          iron(casting, {.105f, .106f, .105f}, .13f, .55f + .65f * e.weathering, .5f, root.child("iron")),
          dark(black, {.021f, .021f, .022f}, .035f, .15f + .4f * e.weathering, .5f, root.child("dark")),
          bright(zinc, {.33f, .335f, .33f}, .28f, .2f + .7f * e.weathering, .4f, root.child("bright")) {
        hub = clampf(params.get_float("height", 10.5f), 6, 14);
        span = clampf(params.get_float("fan_diameter", 5.5f), 3, 6.5f);
        facing = deg_to_rad(params.get_float("yaw_deg", 104));
        park = deg_to_rad(params.get_float("blade_angle_deg", 24));
        towerPart = out.register_part("Tapered steel tower", "wind_machine.tower");
        headPart = out.register_part("Rotating gearhead", "wind_machine.gearbox");
        bladePart = out.register_part("Fiberglass propeller", "wind_machine.blade");
        enginePart = out.register_part("Engine enclosure", "wind_machine.engine");
        exhaustPart = out.register_part("Exhaust and muffler", "wind_machine.exhaust");
        panelPart = out.register_part("Control panel", "wind_machine.control");
        tankPart = out.register_part("Propane supply tank", "wind_machine.fuel_tank");
        padPart = out.register_part("Concrete pads", "wind_machine.foundation");
        gravelPart = out.register_part("Gravel service apron", "ground.gravel");
        fuelPart = out.register_part("Fuel line and conduit", "wind_machine.piping");
        grassPart = out.register_part("Orchard floor", "vegetation.grass");
        auto& lib = out.custom_materials;
        auto z = lib.get(zinc);
        z.metallic = .55f; // patina scatters most of the reflection
        z.anisotropy = 0;
        lib.set_material(z);
        glass = finish(lib, B::DefaultNeutral, "gauge_lens", {.05f, .055f, .055f}, .06f, .08f, D::None, .6f);
        amber = finish(lib, B::DefaultNeutral, "panel_decal", {.46f, .27f, .02f}, .5f, .5f, D::None);
        concrete = finish(lib, B::WeatheredConcrete, "wind_machine_pad", {.225f, .212f, .183f}, .25f, .87f, D::LimeMortar);
        gravel = finish(lib, B::GravelRoad, "service_apron_gravel", {.165f, .146f, .12f}, .2f, .92f, D::SoilGravel);
        cured = finish(lib, B::DryGrass, "orchard_grass_cured", {.25f, .19f, .092f}, .4f, .66f, D::FoliageNeedle);
        green = finish(lib, B::LiveGrass, "orchard_grass_green", {.055f, .097f, .026f}, .5f, .5f, D::FoliageNeedle);
    }

    InstanceState state(float snow = 1) const {
        InstanceState s;
        s.weathering = .2f * env.weathering;
        s.moisture = smoothstep(.35f, 1, env.moisture);
        s.scorch = .75f * env.burn_severity;
        s.snow = snow * env.snow_load;
        return s;
    }
    void commit(Prototype p) {
        for (auto& m : p.meshes) trim(m);
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        g.add({}, state());
        out.instances.push_back(std::move(g));
    }

    float skin(float z) const { return lerpf(.262f, .142f, saturate((z - slab) / (hub - slab))); }

    void tower() {
        white.part = towerPart;
        float top = hub - .56f, joint = hub * .5f;
        // Rolled sections meet at a bolted flange. Faint waviness breaks the highlight.
        auto section = [&](float a, float b) {
            Mesh m;
            int rows = int((b - a) / .06f);
            patch(m, 72, rows, [&](float u, float v) {
                float z = lerpf(a, b, v), t = u * kTwoPi;
                float seam = .0022f * smoothstep(.03f, .008f, std::abs(std::remainder(t - 2.2f, kTwoPi)));
                float girth = .0026f * smoothstep(.012f, .003f, std::abs(std::remainder(z - a, 1.52f)));
                float dent = .0014f * gradient_noise(radial(t) * 1.4f + Z * z * 1.6f);
                return radial(t) * (skin(z) + seam + girth + dent) + Z * z;
            });
            geom_ops::compute_normals(m);
            for (int j = 0; j <= rows; ++j) m.normals[j * 73] = m.normals[j * 73 + 72] = normalize(m.normals[j * 73] + m.normals[j * 73 + 72]);
            white.add(std::move(m));
        };
        section(slab, joint);
        section(joint, top);
        auto flange = [&](float z, float wide, float thick, int count, bool up) {
            float r = skin(z);
            white.turn(Mat4::translation(Z * z), {{r, 0}, {wide - .003f, 0}, {wide, .003f}, {wide, thick - .003f}, {wide - .003f, thick}, {r, thick}}, 64, .1f);
            for (int i = 0; i < count; ++i) {
                Vec3 p = radial((i + .5f) * kTwoPi / count) * ((r + wide) * .5f + .012f);
                bright.part = towerPart;
                bright.bolt(p + Z * (z + thick), Z, .015f);
                if (up) bright.bolt(p + Z * z, -Z, .015f);
            }
        };
        flange(slab + .012f, .43f, .028f, 12, false);
        flange(joint - .022f, skin(joint) + .078f, .022f, 14, true);
        flange(joint, skin(joint) + .078f, .022f, 14, false);
        flange(top - .02f, skin(top) + .07f, .024f, 10, true);
        for (int i = 0; i < 12; ++i) {
            // Triangular gussets stiffen the base plate.
            Vec3 d = radial(i * kTwoPi / 12), s = cross(Z, d);
            float r = skin(slab) - .004f;
            Mesh m;
            for (float q : {-1.f, 1.f})
                patch(m, 1, 1, [&](float u, float v) { return d * (r + .125f * u * (1 - v) + .006f * v) + s * (q * .005f) + Z * (slab + .04f + .2f * v); }, q > 0);
            patch(m, 1, 1, [&](float u, float v) { return d * (r + .125f * (1 - v) + .006f * v) + s * ((u - .5f) * .01f) + Z * (slab + .04f + .2f * v); });
            white.add(std::move(m), {}, .05f);
        }
        // Lower right-angle drive takes power in from the engine.
        iron.part = towerPart;
        float shaft = slab + .82f, r = skin(shaft);
        Mat4 drive = along({r - .03f, 0, shaft}, X);
        iron.turn(drive, {{.17f, 0}, {.17f, .035f}, {.135f, .05f}, {.12f, .14f}, {.1f, .19f}, {.07f, .2f}, {.0f, .2f}}, 40);
        for (int i = 0; i < 8; ++i) bright.bolt(drive.transform_point(radial(i * kTwoPi / 8) * .152f + Z * .035f), X, .009f);
        // Mesh-free tubular shaft guard with split clamps.
        cover.part = enginePart;
        cover.rod({r + .15f, 0, shaft}, {engineAt.x - .8f, 0, shaft}, .068f, 28);
        for (float x : {r + .2f, engineAt.x - .87f}) bright.rod({x, 0, shaft}, {x + .025f, 0, shaft}, .073f, 28);
        // Inspection hatch, conduit and strapped cable up the shank.
        white.box(Mat4::rotation_z(1.9f) * Mat4::translation({skin(1.55f) - .012f, 0, 1.55f}), {.017f, .085f, .14f}, .006f, .06f);
        for (float a : {-1.f, 1.f})
            for (float b : {-1.f, 1.f}) bright.bolt(Mat4::rotation_z(1.9f).transform_point({skin(1.55f) + .004f, a * .066f, 1.55f + b * .118f}), radial(1.9f), .006f);
        bright.part = fuelPart;
        Vec3 d = radial(.72f);
        std::vector<Vec3> pipe;
        for (float z = slab; z < top - .1f; z += .25f) pipe.push_back(d * (skin(z) + .018f) + Z * z);
        bright.tube(pipe, .0125f, 12);
        for (float z = .7f; z < top; z += 1.15f) bright.box(Mat4::translation(d * (skin(z) + .012f) + Z * z) * Mat4::rotation_z(.72f), {.02f, .034f, .009f}, .002f);
    }

    void gearhead() {
        float top = hub - .56f, tilt = deg_to_rad(6);
        Vec3 plan = radial(facing), axis = normalize(plan - Z * std::tan(tilt)), side = cross(Z, plan);
        iron.part = headPart;
        Mat4 base = Mat4::translation(Z * top);
        // Slewing bearing, then a ribbed bell carrying the bevel gears.
        iron.turn(base, {{.0f, 0}, {.215f, 0}, {.222f, .01f}, {.222f, .05f}, {.2f, .062f}, {.2f, .1f}, {.232f, .112f}, {.232f, .15f}, {.18f, .165f}, {.165f, .24f},
                         {.17f, .33f}, {.19f, .4f}}, 64);
        Mat4 body = along(Z * hub, axis);
        iron.turn(body * Mat4::translation(Z * -.3f), {{.0f, 0}, {.1f, 0}, {.15f, .02f}, {.186f, .06f}, {.2f, .12f}, {.2f, .15f}, {.225f, .155f}, {.225f, .19f}, {.2f, .195f}, {.205f, .33f},
                         {.19f, .42f}, {.158f, .47f}, {.158f, .5f}, {.172f, .505f}, {.172f, .535f}, {.11f, .55f}, {.098f, .66f}, {.075f, .67f}, {.0f, .67f}}, 72);
        for (int i = 0; i < 12; ++i) {
            float a = i * kTwoPi / 12;
            iron.box(body * Mat4::rotation_z(a) * Mat4::translation({.197f, 0, .03f}), {.02f, .007f, .1f}, .004f);
            bright.part = headPart;
            bright.bolt(body.transform_point(radial(a + .26f) * .213f + Z * -.11f), axis, .009f);
            if (i % 2) bright.bolt(body.transform_point(radial(a) * .15f + Z * .235f), axis, .009f);
        }
        // Filler cap, breather, sight glass and lifting eye.
        iron.rod(Z * (hub + .17f) - plan * .06f, Z * (hub + .235f) - plan * .06f, .026f, 20);
        bright.rod(Z * (hub + .235f) - plan * .06f, Z * (hub + .262f) - plan * .06f, .034f, 6);
        std::vector<Vec3> eye;
        for (int i = 0; i <= 18; ++i) eye.push_back(Z * (hub + .24f + .036f * std::sin(i * kPi / 9 - kHalfPi)) + plan * (.1f + .036f * std::cos(i * kPi / 9 - kHalfPi)));
        iron.tube(eye, .010f, 10);
        bright.rod(Z * (hub - .03f) + side * .19f, Z * (hub - .03f) + side * .222f, .022f, 18);
        // Tail weight balances the overhung fan.
        iron.rod(Z * hub - axis * .29f, Z * hub - axis * .47f, .055f, 24);
        iron.turn(body * Mat4::translation(Z * -.6f), {{.0f, 0}, {.115f, 0}, {.128f, .013f}, {.128f, .147f}, {.115f, .16f}, {.0f, .16f}}, 44);
        propeller(body, .47f);
    }

    // Twisted, tapered and faintly coned airfoil lofted from a round root.
    void propeller(const Mat4& body, float ahead) {
        iron.part = headPart;
        Mat4 rotor = body * Mat4::translation(Z * ahead) * Mat4::rotation_z(park - facing - kHalfPi + kPi);
        // Local X of the rotor is made horizontal, then turned by the parked angle.
        Vec3 axis = normalize(body.transform_vector(Z)), flat = normalize(cross(Z, axis)), up = cross(axis, flat);
        Vec3 origin = body.transform_point(Z * ahead);
        rotor = Mat4::from_basis(flat * std::cos(park) + up * std::sin(park), up * std::cos(park) - flat * std::sin(park), axis, origin);
        iron.turn(rotor * Mat4::translation(Z * -.09f), {{.0f, 0}, {.15f, 0}, {.158f, .008f}, {.158f, .03f}, {.12f, .036f}, {.12f, .15f}, {.158f, .154f}, {.158f, .182f}, {.15f, .19f}, {.06f, .19f}, {.055f, .235f}, {.03f, .25f}, {0, .25f}}, 56);
        bright.part = headPart;
        for (float s : {-1.f, 1.f}) {
            // Forged clamp halves with U-bolts grip each blade shank.
            iron.box(rotor * Mat4::translation({s * .235f, 0, .005f}), {.115f, .086f, .078f}, .018f);
            for (float x : {.165f, .235f, .305f})
                for (float y : {-1.f, 1.f}) {
                    bright.bolt(rotor.transform_point({s * x, y * .066f, .083f}), axis, .0115f);
                    bright.bolt(rotor.transform_point({s * x, y * .066f, -.073f}), -axis, .0115f);
                }
        }
        Mesh fan;
        fan.default_material = gel;
        fan.default_part = bladePart;
        Vec3 off = Rng(seed.child("gelcoat")).unit_sphere() * 40;
        float R = span / 2, root = .24f;
        constexpr int around = 64, rows = 120;
        std::vector<Vec4> paint;
        for (float s : {-1.f, 1.f}) {
            Mat4 blade = rotor * (s < 0 ? Mat4::rotation_z(kPi) : Mat4{});
            uint32_t base = fan.positions.size();
            for (int j = 0; j <= rows; ++j) {
                float t = float(j) / rows, x = lerpf(root, R, 1 - std::pow(1 - t, 1.18f)), q = (x - root) / (R - root);
                float grow = smoothstep(.0f, .27f, q);
                float chord = lerpf(.12f, .415f, grow) * (1 - .47f * smoothstep(.22f, 1.05f, q));
                float tip = std::sqrt(std::max(0.f, 1 - std::pow(smoothstep(.925f, 1, q), 2.f)));
                chord *= lerpf(.16f, 1, tip);
                float twist = deg_to_rad(lerpf(37, 11, std::pow(q, .72f)));
                float thick = lerpf(1, lerpf(.2f, .1f, q), smoothstep(0, .24f, q)), cone = .055f * q * q + .02f * q;
                float sweep = -.05f * smoothstep(.55f, 1, q);
                for (int i = 0; i < around; ++i) {
                    float a = kTwoPi * i / around, c = .5f * (1 + std::cos(a)); // chordwise 1 at the trailing edge
                    // NACA four-digit thickness over a circular-arc camber.
                    float yt = 5 * (.2969f * std::sqrt(c) - .126f * c - .3516f * c * c + .2843f * c * c * c - .1036f * c * c * c * c);
                    float foil = std::copysign(yt * thick, std::sin(a)) + .055f * 4 * c * (1 - c) * smoothstep(.1f, .4f, q);
                    float disc = .5f * std::sin(a);
                    float mix = smoothstep(.02f, .22f, q);
                    Vec2 p{(c - lerpf(.5f, .34f, mix)) * chord + sweep, lerpf(disc, foil, mix) * chord};
                    float cs = std::cos(twist), sn = std::sin(twist);
                    Vec3 v{x, p.x * cs + p.y * sn, -p.x * sn + p.y * cs + cone};
                    fan.positions.push_back(blade.transform_point(v));
                    // Grit strips the leading edge to primer. Insects and dust streak aft of it.
                    Vec3 k = off + Vec3{x * s, p.x, p.y};
                    float cloud = fbm(k * 4, 3), fine = gradient_noise(k * 80);
                    float nose = smoothstep(.075f, .0f, c + .05f * fine) * smoothstep(.3f, .95f, q);
                    float streak = smoothstep(.1f, .5f, gradient_noise({x * 34 + off.x, c * 2.2f, s})) * smoothstep(.0f, .3f, q);
                    Vec3 rgb = Vec3{.585f, .585f, .555f} * (1 + .07f * cloud);
                    rgb = lerp(rgb, {.27f, .235f, .18f}, saturate((.18f + .5f * env.weathering) * (.6f * streak + .4f * saturate(cloud))));
                    rgb = lerp(rgb, {.2f, .165f, .12f}, .75f * nose * saturate(.4f + env.weathering));
                    paint.emplace_back(rgb, lerpf(.6f, .34f, saturate(nose + .3f * streak)));
                    if (!j) continue;
                    uint32_t u = base + j * around + i, w = base + j * around + (i + 1) % around;
                    fan.indices.insert(fan.indices.end(), {u - around, w - around, w, u - around, w, u});
                }
            }
            uint32_t rim = fan.positions.size() - around;
            for (int i = 1; i + 1 < around; ++i) fan.indices.insert(fan.indices.end(), {rim, rim + i, rim + i + 1});
        }
        // The section is traced clockwise when seen from the tip on both blades.
        Vec3 a = fan.positions[around * 60], b = fan.positions[around * 60 + 1], c = fan.positions[around * 61];
        Vec3 middle;
        for (int i = 0; i < around; ++i) middle += fan.positions[around * 60 + i] / float(around);
        if (dot(cross(b - a, c - a), a - middle) < 0)
            for (size_t i = 0; i < fan.indices.size(); i += 3) std::swap(fan.indices[i + 1], fan.indices[i + 2]);
        geom_ops::compute_normals(fan);
        fan.vertex_albedo = std::move(paint);
        Prototype p;
        p.name = "Twin-blade propeller";
        p.meshes.push_back(std::move(fan));
        commit(std::move(p));
    }

    void engine() {
        constexpr float hx = .84f, hy = .43f, z0 = slab + .17f, z1 = slab + 1.24f;
        const Vec3 e = engineAt;
        // Channel skid, cross members and rubber isolators.
        dark.part = cover.part = enginePart;
        for (float s : {-1.f, 1.f}) {
            dark.box(Mat4::translation({e.x, s * (hy - .06f), slab + .085f}), {hx + .12f, .035f, .06f}, .006f);
            for (float t : {-.7f, .0f, .7f}) dark.rod({e.x + t, s * (hy - .06f), slab}, {e.x + t, s * (hy - .06f), slab + .03f}, .045f, 20);
        }
        dark.box(Mat4::translation({e.x, 0, slab + .15f}), {hx, hy, .018f}, .004f);
        // Sheet-metal hood on corner posts, with recessed side doors.
        for (float a : {-1.f, 1.f})
            for (float b : {-1.f, 1.f}) cover.box(Mat4::translation({e.x + a * (hx - .025f), b * (hy - .025f), (z0 + z1) / 2}), {.025f, .025f, (z1 - z0) / 2}, .006f);
        for (float b : {-1.f, 1.f}) {
            Mat4 face = Mat4::translation({e.x, b * (hy - .008f), 0}) * Mat4::from_basis(X * -b, Z, Y * b, {});
            for (float z : {z0 + .02f, z1 - .02f}) cover.box(Mat4::translation({e.x, b * (hy - .02f), z}), {hx - .05f, .02f, .02f}, .004f);
            for (float d : {-1.f, 1.f}) {
                Mat4 door = face * Mat4::translation({d * .395f, (z0 + z1) / 2, 0});
                cover.panel(door, .77f, z1 - z0 - .09f);
                // Pressed louvres shed rain outward over dark slots.
                for (int k = 0; k < 9; ++k) {
                    float h = -.3f + k * .056f;
                    dark.box(door * Mat4::translation({0, h, .0015f}), {.25f, .009f, .001f}, 0);
                    Mesh fin;
                    patch(fin, 14, 6, [&](float u, float v) {
                        float edge = smoothstep(0, .06f, std::min(u, 1 - u));
                        return Vec3{(u - .5f) * .54f, h + .034f - .03f * v, .021f * edge * std::sin(v * kHalfPi) + .001f};
                    }, true);
                    fin.double_sided = true;
                    cover.add(std::move(fin), door);
                }
                bright.part = enginePart;
                bright.box(door * Mat4::translation({d * -.33f, .05f, .008f}), {.018f, .034f, .009f}, .004f);
                bright.rod(door.transform_point({d * -.33f, .05f, .015f}), door.transform_point({d * -.33f, .05f, .026f}), .010f, 14);
                for (float z : {-.36f, .33f}) dark.rod(door.transform_point({d * .372f, z - .04f, .006f}), door.transform_point({d * .372f, z + .04f, .006f}), .0075f, 12);
            }
        }
        // Crowned lid with a rolled drip edge.
        Mesh lid;
        patch(lid, 60, 34, [&](float u, float v) {
            float x = (2 * u - 1), y = (2 * v - 1), crown = .055f * (1 - y * y) + .002f * gradient_noise(Vec3{x * 5, y * 3, 2});
            float rib = .007f * smoothstep(.06f, .02f, std::abs(std::abs(x) - .5f));
            float edge = std::max(std::abs(x), std::abs(y));
            return Vec3{e.x + x * (hx + .03f), y * (hy + .035f), z1 + .012f + crown + rib - .022f * smoothstep(.975f, 1, edge)};
        });
        cover.add(std::move(lid));
        for (float b : {-1.f, 1.f}) {
            cover.box(Mat4::translation({e.x, b * (hy + .032f), z1 - .012f}), {hx + .032f, .003f, .019f}, .001f);
            cover.box(Mat4::translation({e.x + b * (hx + .027f), 0, z1 + .002f}), {.003f, hy + .034f, .03f}, .001f);
        }
        // Radiator end: core, protective bar grille, surround and filler neck.
        float gx = e.x + hx - .03f, gz = (z0 + z1) / 2;
        Mat4 front = Mat4::translation({gx, 0, gz}) * Mat4::from_basis(Y, Z, X, {});
        dark.box(front * Mat4::translation(Z * -.045f), {.365f, .45f, .02f}, .002f);
        for (int i = 0; i < 46; ++i) dark.box(front * Mat4::translation({-.35f + i * .7f / 45, 0, -.022f}), {.0016f, .44f, .004f}, 0);
        for (float s : {-1.f, 1.f}) {
            cover.box(front * Mat4::translation({s * .385f, 0, .012f}), {.024f, .5f, .02f}, .006f);
            cover.box(front * Mat4::translation({0, s * .478f, .012f}), {.4f, .024f, .02f}, .006f);
        }
        for (int i = 0; i < 25; ++i) bright.box(front * Mat4::translation({0, -.445f + i * .89f / 24, .014f}), {.365f, .0065f, .003f}, .001f);
        for (float x : {-.18f, 0.f, .18f}) bright.box(front * Mat4::translation({x, 0, .009f}), {.005f, .45f, .003f}, .001f);
        // Rear bulkhead with the shaft passing through a flanged collar.
        cover.panel(Mat4::translation({e.x - hx + .008f, 0, gz}) * Mat4::from_basis(-Y, Z, -X, {}), 2 * hy - .08f, z1 - z0);
        dark.rod({e.x - hx - .012f, 0, slab + .82f}, {e.x - hx + .02f, 0, slab + .82f}, .115f, 32);
        // Battery box and strap on the skid extension.
        dark.box(Mat4::translation({e.x - hx - .13f, -.27f, slab + .245f}), {.1f, .13f, .105f}, .012f);
        dark.box(Mat4::translation({e.x - hx - .13f, -.27f, slab + .358f}), {.106f, .136f, .012f}, .008f);

        // Exhaust climbs out through the lid into an absorptive muffler.
        iron.part = exhaustPart;
        Vec3 x{e.x - .3f, -.17f, z1 + .03f};
        iron.rod(x - Z * .05f, x + Z * .22f, .032f, 24);
        iron.turn(Mat4::translation(x + Z * .17f), {{.034f, 0}, {.06f, .012f}, {.081f, .045f}, {.084f, .06f}, {.084f, .5f}, {.081f, .515f}, {.06f, .548f}, {.034f, .56f}}, 36, .2f);
        for (float z : {.235f, .665f}) bright.rod(x + Z * z, x + Z * (z + .022f), .0875f, 36);
        iron.rod(x + Z * .72f, x + Z * 1.02f, .03f, 24);
        iron.turn(along(x + Vec3{.0f, .004f, 1.035f}, normalize(Vec3{-.5f, 0, .87f})), {{0, 0}, {.04f, 0}, {.042f, .004f}, {.038f, .009f}, {0, .012f}}, 28, .1f);
        iron.box(Mat4::translation(x + Vec3{.044f, 0, 1.02f}), {.012f, .012f, .02f}, .003f);
        // Pre-cleaner bowl for the air intake.
        Vec3 a{e.x + .3f, .12f, z1 + .06f};
        dark.rod(a - Z * .04f, a + Z * .12f, .036f, 24);
        dark.turn(Mat4::translation(a + Z * .12f), {{.036f, 0}, {.075f, .02f}, {.08f, .035f}, {.08f, .1f}, {.09f, .102f}, {.092f, .115f}, {.06f, .15f}, {0, .16f}}, 36);
    }

    void controls() {
        // Weatherproof cabinet on its own post, reached from the service apron.
        bright.part = panelPart;
        Vec3 p{.78f, .92f, 0};
        bright.box(Mat4::translation(p + Z * .7f), {.03f, .03f, .72f}, .005f);
        bright.box(Mat4::translation(p + Z * (slab * .0f + .012f)), {.085f, .085f, .008f}, .002f);
        cover.part = white.part = dark.part = panelPart;
        Mat4 c = Mat4::translation(p + Vec3{0, .1f, 1.28f}) * Mat4::from_basis(-X, Z, Y, {});
        white.box(c, {.21f, .27f, .075f}, .012f);
        white.box(c * Mat4::translation({0, .285f, .02f}) * Mat4::rotation_x(.17f), {.235f, .006f, .115f}, .003f);
        dark.box(c * Mat4::translation({0, .07f, .076f}), {.172f, .155f, .004f}, .002f);
        Prototype gauges;
        gauges.name = "Gauges and placards";
        Mesh lens;
        lens.default_material = glass;
        lens.default_part = panelPart;
        auto dial = [&](float x, float y, float r) {
            bright.turn(c * Mat4::translation({x, y, .079f}), {{r + .007f, 0}, {r + .007f, .009f}, {r, .012f}, {r - .002f, .004f}}, 32);
            geom_ops::append_mesh(lens, geom_ops::make_cylinder(r, r, .005f, 32, 1, glass, panelPart), c * Mat4::translation({x, y, .080f}));
            Mat4 needle = c * Mat4::translation({x, y, .0862f}) * Mat4::rotation_z(.7f + x * 9);
            geom_ops::append_mesh(lens, geom_ops::make_box({r * .38f, .0014f, .0006f}, amber, panelPart), needle * Mat4::translation({r * .3f, 0, 0}));
        };
        dial(-.095f, .145f, .046f);
        dial(.075f, .155f, .034f);
        dial(-.105f, .015f, .03f);
        dial(-.02f, .03f, .03f);
        geom_ops::append_mesh(lens, geom_ops::make_beveled_box({.15f, .036f, .0012f}, .0006f, amber, panelPart), c * Mat4::translation({0, -.17f, .0765f}));
        for (int i = 0; i < 3; ++i) bright.rod(c.transform_point({.06f + .042f * i, .045f, .079f}), c.transform_point({.06f + .042f * i, .045f, .098f}), .0085f, 14);
        iron.part = panelPart;
        cover.rod(c.transform_point({.105f, -.035f, .079f}), c.transform_point({.105f, -.035f, .112f}), .024f, 22);
        gauges.meshes.push_back(std::move(lens));
        commit(std::move(gauges));
        dark.part = fuelPart;
        // Armoured loom from the cabinet, dipping to grade and into the hood.
        std::vector<Vec3> loom;
        Vec3 a = p + Vec3{.0f, .08f, 1.01f}, b{engineAt.x - .55f, .43f, slab + .62f};
        for (int i = 0; i <= 26; ++i) {
            float t = i / 26.f;
            loom.push_back(lerp(a, b, t) - Z * (.52f * std::sin(kPi * std::pow(t, .8f))));
        }
        dark.tube(loom, .015f, 12);
    }

    void propane() {
        // 500 US gallon ASME vessel: 0.95 m shell with 2:1 elliptical heads.
        constexpr float r = .476f, half = 1.17f, head = .24f;
        const float z = .82f;
        white.part = tankPart;
        Mat4 v = Mat4::translation(tankAt + Z * z) * Mat4::rotation_z(deg_to_rad(4)) * Mat4::from_basis(Y, Z, X, {});
        std::vector<Vec2> prof;
        for (int i = 0; i <= 14; ++i) {
            float a = kHalfPi * i / 14;
            prof.push_back({r * std::sin(a), -half - head * std::cos(a)});
        }
        for (int i = 1; i <= 52; ++i) {
            float y = lerpf(-half, half, i / 52.f);
            prof.push_back({r + .003f * smoothstep(.012f, .003f, half - .03f - std::abs(y)), y});
        }
        for (int i = 1; i <= 14; ++i) {
            float a = kHalfPi * i / 14;
            prof.push_back({r * std::cos(a), half + head * std::sin(a)});
        }
        white.turn(v, prof, 96);
        // Hinged valve dome over the regulator, data plate, lifting lugs.
        Mat4 crown = v * Mat4::translation({0, r - .018f, 0}) * Mat4::rotation_x(-kHalfPi);
        white.turn(crown, {{.19f, 0}, {.19f, .09f}, {.202f, .094f}, {.202f, .11f}, {.18f, .15f}, {.12f, .182f}, {.05f, .195f}, {0, .197f}}, 52);
        bright.part = tankPart;
        bright.box(crown * Mat4::translation({0, .2f, .1f}), {.05f, .012f, .018f}, .004f);
        bright.box(v * Mat4::translation({r * .707f, r * .707f, .42f}) * Mat4::rotation_z(kPi / 4), {.004f, .05f, .085f}, .002f);
        for (float s : {-1.f, 1.f}) {
            white.box(v * Mat4::translation({0, r + .024f, s * .86f}), {.009f, .035f, .055f}, .006f);
            // Welded saddle legs on concrete blocks.
            for (float t : {-1.f, 1.f}) {
                white.box(v * Mat4::translation({t * .27f, -r + .02f, s * .82f}), {.035f, .16f, .05f}, .006f, .08f);
                white.box(v * Mat4::translation({t * .27f, -r - .135f, s * .82f}), {.065f, .006f, .075f}, .002f, .1f);
            }
        }
        // Copper-clad supply line, sleeved where it crosses the apron.
        dark.part = fuelPart;
        Vec3 a = crown.transform_point({.19f, .03f, .05f}), b{tankAt.x + .55f, .12f, .03f}, c{-.5f, .55f, .028f}, d{engineAt.x - .95f, .5f, .03f}, e{engineAt.x - .72f, .4f, slab + .3f};
        std::vector<Vec3> knots{a, a + Vec3{.32f, .3f, -.12f}, {a.x + .42f, a.y + .52f, .6f}, b, c, d, {e.x - .05f, e.y + .06f, .14f}, e}, line;
        for (size_t i = 0; i + 1 < knots.size(); ++i) {
            Vec3 p0 = knots[i ? i - 1 : 0], p1 = knots[i], p2 = knots[i + 1], p3 = knots[std::min(i + 2, knots.size() - 1)];
            for (int k = 0; k < 14; ++k) {
                float t = k / 14.f;
                line.push_back((p1 * 2 + (p2 - p0) * t + (p0 * 2 - p1 * 5 + p2 * 4 - p3) * (t * t) + (p1 * 3 - p0 - p2 * 3 + p3) * (t * t * t)) * .5f);
            }
        }
        line.push_back(e);
        dark.tube(line, .0135f, 12);
    }

    void ground() {
        Prototype p;
        p.name = "Pads and service apron";
        Mesh cast;
        cast.default_material = concrete;
        cast.default_part = padPart;
        auto block = [&](Vec3 lo, Vec3 hi, float yaw = 0) {
            geom_ops::append_mesh(cast, geom_ops::make_beveled_box((hi - lo) * .5f, .018f, concrete, padPart), Mat4::translation((lo + hi) * .5f) * Mat4::rotation_z(yaw));
        };
        block({-.85f, -.85f, -.75f}, {.75f, .85f, slab});
        block({.77f, -.68f, -.4f}, {engineAt.x + 1.13f, .68f, slab - .004f});
        block({.6f, .74f, -.5f}, {.96f, 1.1f, .012f});
        for (float s : {-1.f, 1.f}) {
            Vec3 q = tankAt + Mat4::rotation_z(deg_to_rad(4)).transform_vector(X) * (s * .82f);
            block(q + Vec3{-.14f, -.42f, -.35f}, q + Vec3{.14f, .42f, .205f}, deg_to_rad(4));
        }
        Mesh apron;
        apron.default_material = gravel;
        apron.default_part = gravelPart;
        Vec3 off = Rng(seed.child("gravel")).unit_sphere() * 40;
        patch(apron, 210, 130, [&](float u, float v) {
            Vec3 q{lerpf(-5.1f, 3.9f, u), lerpf(-2.6f, 2.7f, v), 0};
            return q + Z * (lerpf(-.07f, .012f, smoothstep(1.02f, .84f, margin(q, off))) + .014f * fbm(off + q * 6, 4) + .004f * gradient_noise(off + q * 27));
        });
        p.meshes.push_back(std::move(cast));
        p.meshes.push_back(std::move(apron));
        commit(std::move(p));
        std::array<InstanceGroup, 4> stones;
        for (int i = 0; i < 4; ++i) {
            RockOptions o;
            o.subdivisions = 1;
            o.material = i % 2 ? gravel : mat_id(B::SierraGranite);
            o.part = gravelPart;
            Prototype s;
            s.name = "Crushed stone";
            s.meshes.push_back(geom_ops::make_displaced_rock(seed.child("chip", i), {1, .8f, .62f}, o));
            stones[i].prototype_index = out.add_prototype(std::move(s));
        }
        for (int i = 0; i < 5200; ++i) {
            Rng r(seed.child("stone", i));
            float x = r.range(-5, 3.8f), y = r.range(-2.5f, 2.6f), yaw = r.uniform() * kTwoPi, size = .007f + .016f * std::pow(r.uniform(), 2.f);
            Vec3 q{x, y, 0};
            if (r.uniform() > smoothstep(1.06f, .85f, margin(q, off)) || onPad(q, .01f)) continue;
            InstanceState s;
            s.tint_scale = Vec3(r.range(.7f, 1.25f));
            s.snow = env.snow_load;
            stones[r.range_int(0, 3)].add(Mat4::translation(q + Z * (.013f + size * .2f)) * Mat4::rotation_z(yaw) * Mat4::scale(size), s);
        }
        for (auto& g : stones) out.instances.push_back(std::move(g));
    }

    static bool onPad(Vec3 q, float gap) {
        return (q.x > -.85f - gap && q.x < engineAt.x + 1.13f + gap && std::abs(q.y) < (q.x < .76f ? .85f : .68f) + gap) ||
               (std::abs(std::abs(q.x - tankAt.x) - .82f) < .16f + gap && std::abs(q.y - tankAt.y) < .46f + gap) ||
               (std::abs(q.x - .78f) < .18f + gap && std::abs(q.y - .92f) < .18f + gap);
    }
    static float margin(Vec3 q, Vec3 off) {
        return std::pow(std::pow(std::abs(q.x + .6f) / 4.2f, 3.2f) + std::pow(std::abs(q.y - .05f) / 2.25f, 3.2f), 1 / 3.2f) + .24f * fbm(off + q * .9f, 3);
    }

    uint32_t bunch(Seed key, int blades, float radius, float tall, float splay, float live, int culms) {
        Prototype p;
        p.name = "Grass crown";
        p.curves.resize(2);
        for (int j = 0; j < 2; ++j) {
            p.curves[j].material = j ? green : cured;
            p.curves[j].part = grassPart;
        }
        for (int i = 0; i < blades + culms; ++i) {
            Rng r(key.child("blade", i));
            bool culm = i >= blades;
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * radius, away = Vec3{d.x, d.y, 0} * .8f + radial(r.uniform() * kTwoPi) * .5f;
            float h = tall * r.range(.42f, 1.f) * (culm ? 1.5f : 1.f), arc = splay * r.range(.35f, 1.2f) * (culm ? .5f : 1.f);
            float w = culm ? .0008f : r.range(.0009f, .0021f), tint = r.range(-.9f, .75f);
            auto& set = p.curves[!culm && r.chance(live)];
            Vec3 a = root + away * (h * arc * .18f) + Z * (h * .5f), b = root + away * (h * arc * .55f) + Z * (h * (.86f - .12f * arc));
            Vec3 c = root + away * (h * arc) + Z * (h * (1 - .42f * arc));
            set.add_strand({root - Z * .02f, a, b, c}, {w, w, w * .75f, .0001f}, tint);
            for (int k = 0; culm && k < 10; ++k) {
                Vec3 q = lerp(b, c, .15f + .085f * k), o = radial(k * 2.4f) * .01f + normalize(c - b) * .02f;
                set.add_strand({q, q + o * .6f, q + o}, {.0004f, .0018f, .0003f}, tint);
            }
        }
        return out.add_prototype(std::move(p));
    }

    void sward() {
        float dormant = std::max(smoothstep(.16f, .05f, env.season), smoothstep(.75f, .92f, env.season));
        float live = saturate(.74f + .2f * smoothstep(.5f, .3f, env.season) + .3f * (env.moisture - .25f)) * (1 - .9f * dormant);
        float burn = smoothstep(.45f, .8f, env.burn_severity);
        std::array<InstanceGroup, 6> sets;
        for (int i = 0; i < 6; ++i) {
            bool sod = i > 1;
            sets[i].prototype_index = bunch(seed.child("bunch", i), sod ? 230 : 150, sod ? .18f : .06f, sod ? .06f + .018f * (i - 2) : .24f + .06f * i, sod ? .9f : .68f, live, sod ? 0 : 7);
        }
        Vec3 off = Rng(seed.child("gravel")).unit_sphere() * 40;
        for (int i = 0; i < 3400; ++i) {
            Rng r(seed.child("sod", i));
            float x = r.range(-5.5f, 4.2f), y = r.range(-2.9f, 2.9f), pick = r.uniform(), yaw = r.uniform() * kTwoPi, size = r.range(.75f, 1.2f);
            Vec3 q{x, y, -.004f};
            float m = margin(q, off), tone = r.range(.78f, 1.13f), patchy = gradient_noise(off + q * 1.3f);
            float fringe = smoothstep(.86f, 1.02f, m) * smoothstep(1.4f, .98f, m + .45f * patchy), invade = .11f * smoothstep(.1f, .5f, patchy);
            if (pick > fringe * (.62f + 1.1f * patchy) + invade || onPad(q, .03f)) continue;
            // Weeds stand tall where the mower cannot reach, around the vessel and pads.
            bool sheltered = onPad(q, .16f) || (std::abs(q.x - tankAt.x) < 1.3f && std::abs(q.y - tankAt.y) < .4f);
            InstanceState s = state(.7f);
            s.weathering = 0;
            s.tint_scale = {tone, tone * r.range(.96f, 1.04f), tone * r.range(.88f, 1.05f)};
            sets[sheltered || r.chance(.07f) ? r.range_int(0, 1) : r.range_int(2, 5)].add(Mat4::translation(q) * Mat4::rotation_z(yaw) * Mat4::scale(size * (1 - .6f * burn)), s);
        }
        for (auto& g : sets)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        tower();
        gearhead();
        engine();
        controls();
        propane();
        Prototype p;
        p.name = "Tower, gearhead, engine and tank";
        for (auto* c : {&white, &cover, &iron, &dark, &bright}) p.meshes.push_back(std::move(c->mesh));
        commit(std::move(p));
        ground();
        sward();
        CutoutVolume grade;
        grade.center = {-.6f, 0, 0};
        grade.half_extents = {4.5f, 2.5f, 1};
        grade.blend_width = 4;
        out.cutouts.push_back(grade);
        auto& h = out.terrain_hint;
        h.patch_radius = 34;
        h.slope_deg = .7f;
        h.relief_amplitude = .3f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 9;
        h.grass_density = 4;
        h.preferred_camera_dist = 22;
        h.preferred_target_z = hub - 2.6f;
        geom_ops::populate_surface_attrs(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 1150 + 620 + 390 + 5200; // tower and head, engine, vessel, concrete
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "orchard_wind_machine_fan";
    out.category = "structure.agricultural";
    WindMachine(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("orchard_wind_machine_fan", "structure.agricultural",
                    "Frost-protection orchard wind machine with twin-blade fan, engine housing and propane tank",
                    generate_asset)
