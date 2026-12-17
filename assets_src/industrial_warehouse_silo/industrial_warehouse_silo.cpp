#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using geom_ops::append_mesh;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr auto cast = mat_id(B::CastConcrete), cement = mat_id(B::WeatheredConcrete);
constexpr auto zinc = mat_id(B::GalvanizedSteel), rust = mat_id(B::RustedSteel);
constexpr auto dark = mat_id(B::DarkInterior), asphalt = mat_id(B::AsphaltWeathered);
constexpr float floorZ = 1.24f, pitch = .147f, bay = 4.5f, lip = 1.55f;
constexpr float radius = 2.63f, binSpacing = 6.24f, course = 1.016f, curb = .44f;

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

// The local front is -Y, with +X running to the right along the elevation.
struct Shop {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Shop local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop as(PartId id) const { return {mesh, id, frame}; }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part),
                    frame * Mat4::translation(p), tint);
    }
    void drum(float bottom, float top, float lo, float hi, MaterialId mat, int sides = 32) const {
        append_mesh(mesh, geom_ops::make_cylinder(bottom, top, hi - lo, sides, 1, mat, part),
                    frame * at(0, 0, lo));
    }
    void tube(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 10) const {
        auto f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a)).drum(r, r, 0, length(b - a), mat, sides);
    }
    Shop along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(Z, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId mat) const {
        along(a, b).box({}, {length(b - a), w, h}, mat);
    }
    void girder(Vec3 a, Vec3 b, float h, MaterialId mat) const {
        auto section = along(a, b);
        section.box({}, {length(b - a), .013f, h}, mat);
        for (float s : {-1.f, 1.f})
            section.box(Z * (s * h * .5f), {length(b - a), h * .72f, .018f}, mat, .002f);
    }
};

struct Works {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    int docks = std::lround(clampf(params.get_float("docks", 2), 0, 4));
    int silos = std::lround(clampf(params.get_float("silos", 2), 0, 3));
    bool vents = params.get_float("roof_vents", 1) > .5f;
    std::string skin = params.get_string("cladding", "corrugated_galvanized");
    bool tilt = skin == "tiltup_concrete", painted = skin == "painted_steel", iron = skin == "rusted_iron";
    float wear = saturate(env.weathering);
    float bank = docks * bay * .5f, landing = bank + .85f;
    // Leave room at the ends for a personnel door, stairs, ramp and leaders.
    float x = clampf(params.get_float("width", 22) * .5f, std::max(4.f, bank + 2.f), 30);
    float y = clampf(params.get_float("depth", 14) * .5f, 4, 20);
    float h = clampf(params.get_float("height", 7.2f), 6.8f, 18);
    float ridge = h + y * pitch, lights = h - 1.28f;
    int rings = std::max(10, int(std::ceil((ridge + 1.42f) / course)));
    float rim = curb + rings * course, peak = rim + 1.33f;
    float bin(int i) const { return x + 5.3f + i * binSpacing; }
    float door(int i) const { return (i + .5f) * bay - bank; }

    PartId base = asset.register_part("Stem walls and loading deck", "building.foundation");
    PartId wall = asset.register_part("Facade panels", "building.wall");
    PartId trim = asset.register_part("Flashings and framing", "building.framing");
    PartId roof = asset.register_part("Pitched sheet roof", "building.roof");
    PartId glass = asset.register_part("Fiberglass daylight strip", "building.glass");
    PartId drain = asset.register_part("Box gutters and leaders", "building.drainage");
    PartId vent = asset.register_part("Air handling and flues", "building.ventilation");
    PartId doors = asset.register_part("Overhead and personnel doors", "building.door");
    PartId seal = asset.register_part("Dock seals and bumpers", "building.dock_shelter");
    PartId leveler = asset.register_part("Pit and bridge plate", "building.dock_leveler");
    PartId safety = asset.register_part("Guard pipes and handrails", "infrastructure.barrier");
    PartId shade = asset.register_part("Loading canopy", "building.canopy");
    PartId access = asset.register_part("Caged ladders", "building.ladder");
    PartId shell = asset.register_part("Bolted bin rings", "silo.wall");
    PartId cones = asset.register_part("Bin covers and vents", "silo.roof");
    PartId bridge = asset.register_part("Auger gallery", "silo.conveyor");
    PartId yard = asset.register_part("Truck hardstand", "ground.pavement");
    PartId gravel = asset.register_part("Yard aggregate", "ground.gravel");
    PartId grass = asset.register_part("Volunteer grasses", "vegetation.grass");

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      B from = B::GalvanizedSteel) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        if (metal < .5f) m.weathering_tint = {.071, .052, .033};
        return asset.custom_materials.register_material(m);
    }
    MaterialId coating =
        finish("warehouse_polyester",
               clamp(Vec3{params.get_float("wall_r", .07f), params.get_float("wall_g", .185f),
                          params.get_float("wall_b", .22f)},
                     0, 1),
               .34f, .46f);
    MaterialId fascia = finish("petrol_blue_enamel", {.031, .082, .097}, .15f, .44f);
    MaterialId ivory = finish("chalked_door_enamel", {.57, .55, .466}, .56f, .55f);
    MaterialId yellow = finish("traffic_yellow", {.86, .445, .018}, .58f, .42f);
    MaterialId rubber = finish("tire_laminate", {.014, .013, .012}, .028f, .84f, 0, B::AsphaltWeathered);
    MaterialId vinyl = finish("reinforced_vinyl", {.023, .028, .033}, .046f, .59f);
    MaterialId frame = finish("mill_scale", {.068, .079, .078}, .112f, .54f, .59f);
    MaterialId dull = finish("zinc_carbonate", {.255, .278, .286}, .22f, .47f + .12f * wear, .77f);
    MaterialId bright = finish("hot_dip", {.36, .39, .406}, .26f, .33f + .12f * wear, .89f);
    MaterialId oxide = finish("red_oxide", {.195, .065, .025}, .204f, .75f, .14f, B::RustedSteel);
    MaterialId patina = finish("black_oxide", {.093, .053, .037}, .123f, .67f, .24f, B::RustedSteel);
    MaterialId exhaust = finish("soot_deposit", {.078, .071, .061}, .084f, .83f, .16f, B::RustedSteel);
    MaterialId hardstand() {
        // Traffic keeps the pores scoured. Use the aggregate and hairline
        // fracture field on the paving without the moss of sheltered walls.
        auto m = asset.custom_materials.get(cement);
        m.name = "traffic_polished_concrete";
        m.micro_detail = MicroDetailType::AsphaltPaving;
        m.bump_strength = .17f;
        m.roughness = .78f;
        m.weathering_tint = {.072f, .064f, .057f};
        return asset.custom_materials.register_material(m);
    }
    MaterialId pavement = hardstand();
    MaterialId lightPanel() {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = "opal_fiberglass";
        m.reflectance = Spectrum12::from_rgb_and_nir({.29, .34, .32}, .32);
        m.transmittance = Spectrum12::from_rgb_and_nir({.49, .55, .47}, .42);
        m.roughness = .33f;
        return asset.custom_materials.register_material(m);
    }
    MaterialId opal = lightPanel();

    Shop group(const char* name, PartId part, Mat4 frame = {}) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, frame};
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    InstanceGroup fasteners() {
        Prototype p;
        p.name = "Hex head and bonded washer";
        Shop a{p.meshes.emplace_back(), trim};
        a.drum(.017f, .017f, -.006f, .004f, frame, 12);
        a.drum(.012f, .011f, .004f, .017f, zinc, 6);
        return repeated(std::move(p));
    }
    InstanceGroup bolts = fasteners();
    void bolt(Shop a, Vec3 p, Vec3 normal, bool corroded = false) {
        auto f = Basis::from_normal(normal);
        InstanceState st;
        st.part_override = a.part;
        if (corroded) st.material_override = rust;
        bolts.add(a.frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p), st);
    }

    // Stock is lapped by a fraction of one corrugation. Keep the wave in
    // phase across the lap, raising the leading edge to clear the next sheet.
    void sheets(Shop a, Seed key, float span, float run, bool gable = false) {
        bool siding = a.part == wall, paintedRib = siding && painted;
        int n = std::max(1, int(std::round(span / 1.03f)));
        float width = span / n;
        int waves = std::max(1, int(std::round(width / (paintedRib ? .205f : .102f))));
        float period = width / waves, amp = paintedRib ? .017f : (siding ? .009f : .007f);
        for (int i = 0; i < n; i++) {
            Rng r(key.child("sheet", i));
            float u = (i + .5f) * width - span * .5f;
            float aging = wear * r.range(.28f, 1.24f);
            MaterialId mat = paintedRib ? coating
                                        : (iron && r.chance(.67f + .305f * wear)
                                               ? (r.chance(.32f) ? patina : oxide)
                                               : (r.chance(.24f + .74f * aging) ? dull : bright));
            // Preserve the transverse roll profile on long buildings. Lengthwise
            // samples only control weathering and slight bow between supports.
            int limit = std::clamp(int(234.f / (2 * x + y)), 3, 15);
            int rows = std::clamp(int(run * 2.6f), 2, limit);
            auto panel = a.local(at(u, run * .5f, 0));
            Vec3 center = panel.frame.transform_point({});
            bool flues =
                a.part == roof && vents && center.y > 0 && std::abs(center.x + .55f * x - .445f) < 1.76f;
            if (flues) rows = 42;
            Mesh m = geom_ops::make_corrugated_sheet(width + .027f, run, amp, period, .0016f,
                                                     waves * (paintedRib ? 12 : 8), rows, mat, a.part);
            Vec3 shift = r.unit_sphere() * 53;
            for (size_t k = 0; k < m.positions.size(); k++) {
                Vec3& p = m.positions[k];
                float along = p.y + run * .5f;
                float v = along / run;
                if (gable) p.y += v * pitch * (y - std::abs(u + p.x));
                float fall = run - along;
                float lap = smoothstep(width * .5f - .07f, width * .5f, p.x);
                if (paintedRib) {
                    float wave = std::sin(kTwoPi * p.x / period);
                    p.z += amp * (2 * smoothstep(.35f, .98f, wave) - 1 - wave);
                }
                Vec3 q = shift + Vec3{p.x * 12, along * .84f, 0};
                float wash = gradient_noise(q) + .48f * gradient_noise(q * 3.2f);
                float drip = saturate(aging * (.34f + 1.4f * wash + .54f * lap + .68f * std::exp(-fall * 3)));
                if (iron) drip = saturate(drip + wear * (.31f + wash));
                auto& t = m.attrs[k];
                t.drip_factor = drip;
                t.wear = drip;
                t.color_jitter = .54f * wash - .73f * drip;
                t.moisture = env.moisture * .41f * drip;
                if (flues) {
                    // Soot washes out of the flashing along the downhill flutes.
                    Vec3 world = panel.frame.transform_point(p);
                    float travel = world.y - .49f * y;
                    float dx = world.x + .55f * x;
                    float distance = std::min(std::abs(dx), std::abs(dx - .89f));
                    float soot =
                        saturate(wear * (1.42f + wash) * smoothstep(-.24f, .23f, travel) *
                                 smoothstep(.48f, .07f, distance) * std::exp(-.78f * std::max(0.f, travel)));
                    t.color_jitter -= 1.8f * soot;
                    t.drip_factor = saturate(t.drip_factor + soot);
                    t.wear = saturate(t.wear + soot);
                }
                p.z += .0037f * lap + .0021f * gradient_noise(q * .32f);
                if (!siding)
                    p.z +=
                        env.snow_load * (.073f + .045f * wash) * smoothstep(0, .22f, std::min(along, fall));
            }
            if (mat == oxide || mat == patina) {
                m.face_materials.resize(m.triangle_count(), mat);
                for (size_t f = 0; f < m.triangle_count(); f++) {
                    auto p = m.positions[m.indices[3 * f]];
                    float wash = fbm(shift + Vec3{p.x * 9, p.y * .77f, 0}, 3);
                    if (wash > .245f) m.face_materials[f] = patina;
                    if (wash < -.36f) m.face_materials[f] = rust;
                }
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);

            append_mesh(a.mesh, m, panel.frame, r.range(-.57f, .42f));
            if (!siding) {
                a.box({u - width * .5f, .5f * run, .018f}, {.028f, run, .051f}, mat, .004f);
                continue;
            }
            for (float z = .125f; z < run; z += 1.42f) {
                for (int j = 0; j < waves; j += 3) {
                    float pos = (j + .25f) * period - width * .5f;
                    float offset = (waves % 2 ? -amp : amp);
                    bool stain = r.chance(aging * (iron ? .93f : .34f));
                    bolt(a, {u + pos, z, offset + .003f}, Z, stain);
                    if (!stain) continue;
                    // Iron oxide bleeds down from the washer, tapering into the flute.
                    float len = std::min(z, r.range(.08f, .68f) * wear);
                    Mesh trail;
                    trail.default_part = wall;
                    trail.default_material = rust;
                    for (int k = 0; k <= 6; k++) {
                        float size = .014f * (1 - k * .15f) * r.range(.51f, 1.f);
                        for (float s : {-1.f, 1.f})
                            trail.positions.push_back({u + pos + s * size, z - len * k / 6, offset + .004f});
                        uint32_t b = 2 * k;
                        if (k)
                            trail.indices.insert(trail.indices.end(), {b - 2, b, b + 1, b - 2, b + 1, b - 1});
                    }
                    append_mesh(a.mesh, trail, a.frame);
                }
            }
        }
    }

    void facade(Shop a, Seed key, float span, float lo, float hi, bool gable = false) {
        if (tilt) {
            int n = std::max(1, int(std::round(span / 3.26f)));
            if (gable && n % 2) ++n;
            float w = span / n;
            for (int i = 0; i < n; i++) {
                Rng r(key.child("pour", i));
                float u = (i + .5f) * w - span * .5f;
                Mesh slab =
                    geom_ops::make_beveled_box({w * .5f - .011f, .109f, (hi - lo) * .5f}, .014f, cast, wall);
                if (gable) {
                    for (auto& p : slab.positions)
                        if (p.z > 0) p.z += pitch * (y - std::abs(u + p.x));
                    geom_ops::compute_normals(slab);
                    geom_ops::compute_tangents(slab);
                }
                append_mesh(a.mesh, slab, a.frame * at(u, .08f, (lo + hi) / 2), r.range(-.52f, .48f));
                if (i) {
                    float top = hi + (gable ? pitch * (y - std::abs(u - w / 2)) : 0);
                    a.box({u - w / 2, .01f, (lo + top) / 2}, {.045f, .042f, top - lo}, frame);
                }
                for (float z = lo + .48f; z < hi; z += 1.18f)
                    for (float s : {-1.f, 1.f})
                        a.tube({u + s * w * .37f, 0, z}, {u + s * w * .37f, -.031f, z}, .023f, cement);
            }
        } else {
            sheets(a.local(at(0, 0, lo) * Mat4::rotation_x(kHalfPi)), key, span, hi - lo, gable);
            for (float z = lo + 1.42f; z < hi; z += 1.42f) {
                a.as(trim).box({0, .081f, z}, {span, .135f, .14f}, frame);
                if (z < lo + 1.5f)
                    a.as(trim).box({0, -.014f, z - .028f}, {span, .019f, .021f}, iron ? patina : dull);
            }
            a.as(trim).box({0, -.018f, lo + .037f}, {span, .055f, .077f}, fascia, .005f);
        }
    }

    void strip(Shop a) {
        int n = int(std::ceil(x * 1.24f));
        float w = 2 * x / n;
        a.box({0, .62f, lights + .422f}, {2 * x, .057f, .844f}, frame);
        for (int i = 0; i < n; i++) {
            float u = (i + .5f) * w - x;
            a.box({u, .42f, lights + .42f}, {w - .12f, .021f, .81f}, i % 5 == 1 ? dull : frame);
            auto pane = geom_ops::make_corrugated_sheet(w, .827f, .004f, .081f, 0, 64, 1, opal, glass);
            append_mesh(a.mesh, pane, a.frame * at(u, -.016f, lights + .423f) * Mat4::rotation_x(kHalfPi));
            a.box({u - w / 2, -.027f, lights + .424f}, {.058f, .094f, .856f}, frame, .003f);
        }
        for (float z : {lights, lights + .85f}) a.box({0, -.04f, z}, {2 * x, .15f, .085f}, fascia, .006f);
    }

    void envelope() {
        auto slab = group("Reinforced stem and floor", base);
        slab.box({0, 0, (floorZ - .6f) * .5f}, {2 * x + .065f, 2 * y + .065f, floorZ + .6f}, cement, .019f);
        for (int s : {-1, 1}) {
            Shop a = group("Eaves elevation", wall, at(0, s * y, 0) * Mat4::rotation_z(s < 0 ? 0 : kPi));
            Seed key = seed.child("eaves", s + 1);
            float start = -x;
            auto opening = [&](float mid, float w, float z, int i) {
                float left = mid - w * .5f;
                facade(a.local(at((left + start) / 2, 0, 0)), key.child("pier", i), left - start, floorZ,
                       lights);
                facade(a.local(at(mid, 0, 0)), key.child("header", i), w, z, lights);
                a.as(trim).box({mid, .112f, z + .12f}, {w + .32f, .22f, .24f}, frame);
                start = mid + w * .5f;
            };
            if (s < 0) {
                if (docks) opening(-landing, 1.09f, floorZ + 2.23f, docks + 1);
                for (int i = 0; i < docks; i++) opening(door(i), 3.08f, 4.56f, i);
                opening(landing, 1.09f, floorZ + 2.23f, docks);
            }
            facade(a.local(at((x + start) * .5f, 0, 0)), key.child("end"), x - start, floorZ, lights);
            strip(a.as(trim));
            facade(a, key.child("top"), 2 * x, lights + .85f, h);
            for (float end : {-1.f, 1.f}) {
                a.as(trim).box({end * (x - .065f), -.042f, (floorZ + h) / 2}, {.22f, .055f, h - floorZ},
                               fascia, .005f);
                a.as(trim).box({end * (x + .02f), .061f, (floorZ + h) / 2}, {.062f, .2f, h - floorZ}, fascia,
                               .005f);
                a.as(trim).box({end * (x - .129f), .13f, (floorZ + h) / 2}, {.25f, .25f, h - floorZ}, frame);
            }
            auto end = group("Raked gable", wall, at(s * x, 0, 0) * Mat4::rotation_z(s * kHalfPi));
            facade(end, seed.child("gable", s + 1), 2 * y, floorZ, h, true);
            auto louver = end.as(vent).local(at(0, -.06f, h - .54f));
            louver.box({}, {1.98f, .109f, 1.04f}, dark);
            for (float side : {-1.f, 1.f})
                louver.box({side * .99f, -.062f, 0}, {.075f, .15f, 1.09f}, fascia, .004f);
            for (int j = -5; j <= 5; j++)
                louver.local(at(0, -.1f, j * .096f) * Mat4::rotation_x(.51f))
                    .box({}, {1.94f, .133f, .029f}, dull);
        }
        auto inside = group("Interior columns and partition", trim);
        inside.box({0, y * .5f, h * .5f}, {2 * x - .26f, .2f, h}, dark);
        for (int i = 0; i <= docks; i++)
            inside.box({i * bay - bank, -y + .18f, h * .5f}, {.195f, .31f, h}, frame);
    }

    void gutters(Shop a) {
        float z = h - .24f * pitch;
        auto edge = a.local(at(0, -.34f, z));
        edge.box({0, 0, -.183f}, {2 * x + .56f, .271f, .029f}, frame);
        for (float s : {-1.f, 1.f}) {
            edge.box({0, s * .127f, -.077f}, {2 * x + .56f, .02f, .22f}, fascia, .004f);
            edge.box({0, s * .127f, .022f}, {2 * x + .56f, .045f, .036f}, dull, .006f);
            edge.box({s * (x + .28f), 0, -.077f}, {.025f, .27f, .215f}, fascia);
            auto pipe = a.local(at(s * (x - .24f), 0, 0));
            TubeGraph path;
            path.name = "Leader and offset shoe";
            int parent = -1;
            for (Vec3 p : {Vec3{0, -.34f, z - .16f},
                           {0, -.34f, z - .38f},
                           {0, -.15f, z - .59f},
                           {0, -.15f, z - .82f},
                           {0, -.15f, .49f},
                           {0, -.15f, .29f},
                           {0, -.32f, .17f},
                           {0, -.54f, .132f}})
                parent = path.add_node({pipe.frame.transform_point(p), .089f, parent, dull, drain});
            TubeMeshOptions opt;
            opt.cap_tips = false;
            append_mesh(a.mesh, geom_ops::mesh_tube_graph(path, opt, seed.child("leader")));
            asset.skeletons.push_back(std::move(path));
            for (float k : {.54f, 1.53f, h * .51f, z - .84f}) {
                pipe.tube({0, -.15f, k}, {0, -.15f, k + .055f}, .098f, frame, 16);
                pipe.box({0, -.067f, k}, {.268f, .132f, .047f}, dull);
            }
            pipe.box({0, -.61f, .037f}, {.43f, .91f, .105f}, cement, .017f);
        }
        for (float u = -x; u <= x; u += 1.7f) edge.box({u, .044f, 0}, {.044f, .36f, .036f}, zinc);
    }

    void stack(Shop a, float height, float r) {
        a.drum(r * 1.28f, r, -.19f, .21f, frame);
        a.drum(r, r, .15f, height, dull);
        for (float z : {.21f, height * .68f, height - .03f})
            a.drum(r + .018f, r + .018f, z, z + .037f, frame);
        a.drum(.93f * r, .93f * r, height, height + .008f, dark);
        for (int i = 0; i < 3; i++) {
            Vec3 p = radial(kTwoPi * i / 3) * r;
            a.tube(p + Z * (height - .02f), p + Z * (height + r * .77f), .014f, frame);
        }
        a.drum(1.53f * r, .13f * r, height + .54f * r, height + 1.08f * r, bright);
    }

    void turbine(Shop a) {
        a.drum(.29f, .254f, -.13f, .32f, dull);
        a.drum(.28f, .28f, .29f, .34f, frame);
        a.drum(.197f, .197f, .31f, .737f, dark);
        // Individual twisted vanes leave open air between the rotating blades.
        Mesh blades;
        blades.default_material = bright;
        blades.default_part = vent;
        blades.double_sided = true;
        for (int j = 0; j < 24; j++) {
            for (int i = 0; i <= 10; i++) {
                float t = i * .1f, theta = j * kTwoPi / 24 + .51f * t;
                float r = .253f + .123f * std::sin(kPi * t);
                uint32_t k = blades.positions.size();
                for (float s : {0.f, 1.f})
                    blades.positions.push_back(radial(theta + s * .246f) * (r - s * .044f) +
                                               Z * (.335f + .406f * t));
                if (i) blades.indices.insert(blades.indices.end(), {k - 2, k - 1, k, k, k - 1, k + 1});
            }
        }
        append_mesh(a.mesh, blades, a.frame);
        a.drum(.262f, .099f, .737f, .789f, zinc);
        a.drum(.047f, .04f, .789f, .82f, frame);
    }

    void roofing() {
        for (int s : {-1, 1}) {
            float len = (y + .26f) * std::hypot(1.f, pitch);
            auto a = group("Roof slopes and folded barge caps", roof,
                           at(0, 0, ridge) * Mat4::rotation_z(s > 0 ? 0 : kPi) *
                               Mat4::rotation_x(-std::atan(pitch)));
            sheets(a, seed.child("slope", s + 1), 2 * x + .54f, len);
            a.box({0, len / 2, -.049f}, {2 * x + .49f, len, .066f}, frame);
            a.box({0, .108f, .055f}, {2 * x + .59f, .23f, .036f}, dull, .003f);
            for (float k : {-1.f, 1.f}) {
                a.box({k * (x + .264f), len * .5f, -.066f}, {.048f, len, .22f}, fascia, .004f);
                a.box({k * (x + .218f), len * .5f, .041f}, {.155f, len, .032f}, dull, .005f);
            }
            gutters(group("Rainwater disposal", drain, at(0, s * y, 0) * Mat4::rotation_z(s < 0 ? 0 : kPi)));
        }
        if (!vents) return;
        auto a = group("Louvered ridge monitor", vent, at(-.18f * x, 0, ridge));
        float w = x * .91f;
        a.box({0, 0, .229f}, {w, .74f, .62f}, dark);
        for (float s : {-1.f, 1.f}) {
            for (int j = 0; j < 5; j++)
                a.local(at(0, s * .41f, .109f + j * .103f) * Mat4::rotation_x(-s * .43f))
                    .box({}, {w, .137f, .035f}, dull);
            a.local(at(0, s * .31f, .64f) * Mat4::rotation_x(-s * .22f))
                .box({}, {w + .34f, .667f, .081f}, bright, .012f);
        }
        int posts = int(std::ceil(w / 1.35f));
        for (int i = 0; i <= posts; i++)
            a.box({w * (float(i) / posts - .5f), 0, .29f}, {.072f, .937f, .594f}, frame);
        for (int i = 0; i < 4; i++) {
            float u = (i - 1.5f) * x * .45f;
            auto fan = a.local(at(u + .18f * x, -.45f * y, -.45f * y * pitch));
            fan.local(Mat4::rotation_x(std::atan(pitch)))
                .box({0, 0, .039f}, {.86f, .84f, .09f}, frame, .009f);
            turbine(fan);
        }
        for (int i = 0; i < 2; i++) {
            auto flue = a.local(at(-.55f * x + .89f * i, .49f * y, -pitch * .49f * y));
            flue.local(Mat4::rotation_x(-std::atan(pitch))).box({0, 0, .032f}, {.85f, .93f, .094f}, dull);
            stack(flue, i ? 1.41f : 2.06f, i ? .155f : .244f);
        }
    }

    void ladder(Shop a, float top) {
        for (float s : {-1.f, 1.f}) {
            float u = .267f * s;
            a.box({u, -.295f, (top + 1.35f) / 2}, {.041f, .076f, top + .87f}, frame, .004f);
            for (float z = .43f; z < top; z += 1.51f) {
                a.box({u, -.131f, z}, {.055f, .364f, .053f}, dull);
                a.box({u, -.021f, z}, {.135f, .071f, .205f}, frame);
                for (float k : {-.068f, .068f}) bolt(a, {u, -.057f, z + k}, -Y);
            }
        }
        int steps = std::lround((top - .31f) / .297f);
        for (int j = 0; j <= steps; j++) {
            float z = lerpf(.31f, top, float(j) / steps);
            a.tube({-.28f, -.29f, z}, {.28f, -.29f, z}, .018f, zinc);
        }
        auto arc = [](int i, float z) {
            float angle = (i - 10) * kPi / 20;
            return Vec3{.388f * std::sin(angle), -.674f - .388f * std::cos(angle), z};
        };
        int hoops = int(std::ceil((top - 1.26f) / 1.15f));
        for (int j = 0; j <= hoops; j++) {
            float z = lerpf(2.31f, top + 1.05f, float(j) / hoops);
            for (int k = 0; k < 20; k++) a.beam(arc(k, z), arc(k + 1, z), .014f, .054f, dull);
            for (int k : {0, 20}) a.beam(arc(k, z), {k ? .267f : -.267f, -.297f, z}, .014f, .054f, dull);
        }
        for (int i : {0, 5, 10, 15, 20}) a.box(arc(i, (top + 3.36f) / 2), {.033f, .023f, top - 1.26f}, dull);
    }

    void bollard(Shop a, Seed key) {
        a.drum(.153f, .153f, -.09f, .081f, cement);
        if (tilt) {
            a.drum(.135f, .122f, .074f, 1.127f, cast);
            a.drum(.122f, .096f, 1.127f, 1.16f, cast);
            a.drum(.128f, .128f, .82f, .93f, yellow);
            return;
        }
        a.box({0, 0, .096f}, {.29f, .29f, .043f}, frame, .008f);
        for (float u : {-.11f, .11f})
            for (float v : {-.11f, .11f}) bolt(a, {u, v, .118f}, Z, true);
        a.drum(.091f, .091f, .114f, 1.19f, yellow);
        a.drum(.092f, .071f, 1.189f, 1.212f, yellow);
        a.drum(.071f, .026f, 1.212f, 1.226f, yellow);
        for (float z : {.72f, .956f}) a.drum(.092f, .092f, z, z + .112f, rubber);
        a.drum(.097f, .096f, .116f, .15f, wear > .34f ? rust : frame);
        Rng scuffs(key);
        for (int i = 0; i < int(88 * wear); i++) {
            float z = scuffs.range(.27f, .69f);
            float angle = scuffs.range(-2.43f, -.72f);
            a.local(Mat4::rotation_z(angle))
                .box({.091f, 0, z}, {.002f, scuffs.range(.006f, .031f), scuffs.range(.002f, .012f)},
                     scuffs.chance(.32f) ? rust : frame);
        }
    }

    void stairs(Shop a, bool ramp) {
        float run = ramp ? 8.65f : 1.86f;
        float rise = floorZ - .043f;
        auto level = [&](float v) { return floorZ - rise * v / run; };
        if (ramp) {
            Mesh wedge = geom_ops::make_beveled_box({.74f, run / 2, .72f}, .012f, cement, base);
            for (auto& p : wedge.positions) {
                p.y -= run * .5f;
                p.z += p.z > 0 ? level(-p.y) - .72f : .54f;
            }
            geom_ops::compute_normals(wedge);
            geom_ops::compute_tangents(wedge);
            append_mesh(a.mesh, wedge, a.frame);
            for (int j = 1; j < 34; j++)
                a.box({0, -run * j / 34, level(run * j / 34)}, {1.4f, .034f, .009f}, cast);
        } else {
            for (int i = 0; i < 6; i++) {
                float z = level(run * (i + 1) / 7);
                a.box({0, -.31f * (i + .5f), z * .5f - .051f}, {1.48f, .31f, z + .102f}, cement, .012f);
                a.box({0, -.31f * (i + 1) + .023f, z}, {1.36f, .055f, .005f}, yellow);
            }
        }
        a.part = safety;
        for (float s : {-1.f, 1.f}) {
            float u = s * .663f;
            int n = ramp ? 6 : 2;
            for (int i = 0; i <= n; i++) {
                float v = (run - .117f) * i / n;
                a.tube({u, -v, level(v) - .255f}, {u, -v, level(v) + 1.012f}, .028f, yellow);
            }
            a.tube({u, lip - .18f, floorZ}, {u, lip - .18f, floorZ + 1.01f}, .029f, yellow);
            for (float z : {.52f, 1.f}) {
                a.tube({u, lip - .18f, floorZ + z}, {u, -.01f, floorZ + z}, .026f, yellow);
                a.tube({u, 0, floorZ + z}, {u, -run, level(run) + z}, .026f, yellow);
            }
        }
    }

    void switchgear(Shop a) {
        for (int j = 0; j < 3; j++) {
            float u = .128f * j;
            a.tube({u, -.089f, .19f}, {u, -.089f, 1.64f}, .029f, dull);
            for (float z : {.32f, .86f, 1.38f}) a.tube({u, -.089f, z}, {u, -.089f, z + .047f}, .034f, frame);
        }
        a.box({.12f, -.15f, 1.98f}, {.683f, .325f, .986f}, frame, .016f);
        a.box({.12f, -.331f, 1.98f}, {.656f, .044f, .949f}, dull, .012f);
        a.box({.12f, -.171f, 2.493f}, {.732f, .444f, .051f}, dull, .009f);
        for (int i = 0; i < 6; i++)
            a.box({.1f, -.365f, 1.62f + i * .036f}, {.354f, .031f, .018f}, frame, .004f);
        for (float z : {1.68f, 2.27f}) a.box({-.203f, -.338f, z}, {.047f, .073f, .107f}, bright, .007f);
        a.box({.387f, -.367f, 1.99f}, {.038f, .058f, .134f}, frame, .006f);
        a.tube({.096f, -.353f, 2.224f}, {.096f, -.461f, 2.224f}, .136f, frame, 32);
        a.tube({.096f, -.46f, 2.224f}, {.096f, -.47f, 2.224f}, .115f, ivory, 32);
        a.box({.096f, -.474f, 2.237f}, {.131f, .009f, .048f}, dark);
        a.tube({.26f, -.092f, 2.52f}, {.26f, -.092f, 3.54f}, .024f, frame);
        a.box({.26f, -.089f, 3.58f}, {.195f, .171f, .19f}, dull, .014f);
        a.tube({.26f, -.092f, 3.57f}, {-.99f, -.092f, 3.57f}, .028f, frame);
        a.tube({-.99f, -.092f, 3.57f}, {-.99f, .01f, 3.57f}, .032f, frame);
        for (float u : {-.77f, -.24f}) a.box({u, -.063f, 3.565f}, {.046f, .14f, .067f}, bright);
    }

    void service(Shop a) {
        a.box({0, .042f, 1.11f}, {1.027f, .072f, 2.22f}, fascia, .007f);
        for (float s : {-1.f, 1.f}) a.box({s * .53f, 0, 1.124f}, {.094f, .22f, 2.25f}, frame, .008f);
        a.box({0, -.041f, 2.249f}, {1.195f, .215f, .106f}, frame, .004f);
        a.box({0, -.004f, .153f}, {.95f, .026f, .264f}, dull);
        a.box({0, -.008f, 1.624f}, {.596f, .036f, .569f}, dull, .008f);
        a.box({0, -.028f, 1.624f}, {.531f, .01f, .512f}, dark);
        a.box({0, -.046f, 1.624f}, {.525f, .008f, .51f}, mat_id(B::ArchitecturalGlass));
        a.box({-.396f, -.021f, .984f}, {.096f, .044f, .249f}, zinc, .007f);
        a.tube({-.398f, -.058f, 1}, {-.398f, -.114f, 1}, .024f, frame);
        a.tube({-.398f, -.111f, 1}, {-.271f, -.111f, 1}, .018f, zinc);
        a.box({0, -.146f, 2.59f}, {.476f, .299f, .211f}, frame, .016f);
        a.box({0, -.175f, 2.462f}, {.412f, .237f, .071f}, ivory, .021f);
    }

    void dock(Shop a, int id) {
        auto plate = a.as(leveler);
        plate.box({0, -lip / 2, floorZ - .227f}, {2.18f, lip, .022f}, dark);
        plate.box({0, -lip / 2, floorZ - .067f}, {2.091f, lip - .052f, .087f}, frame, .008f);
        plate.box({0, -lip + .009f, floorZ - .174f}, {2.067f, .046f, .312f}, dull, .007f);
        for (int i = -5; i <= 5; i++) {
            float u = i * .18f;
            plate.tube({u - .086f, -lip, floorZ - .045f}, {u + .086f, -lip, floorZ - .045f}, .039f,
                       i % 2 ? frame : rust);
            bolt(plate, {u, -lip - .019f, floorZ - .269f}, -Y);
        }
        for (int j = -14; j <= 14; j++)
            plate.box({j * .069f, -.83f, floorZ - .021f}, {.014f, 1.306f, .008f}, frame);
        auto cushion = a.as(seal);
        for (float s : {-1.f, 1.f}) {
            auto pad = cushion.local(at(s * 1.343f, -lip, .842f));
            // Compressed rubber leaves black transfer marks below the anchors.
            for (int k = 0; k < 3; k++) {
                float x0 = .095f * (k - 1);
                float len = .21f * wear * (k == 1 ? 1.7f : .8f);
                if (len > .001f) pad.box({x0, -.001f, -.37f - len * .5f}, {.015f, .003f, len}, exhaust);
            }
            pad.box({}, {.435f, .075f, .793f}, frame, .012f);
            pad.box({0, -.123f, 0}, {.327f, .212f, .73f}, rubber, .033f);
            for (int k = -6; k <= 6; k++) pad.box({0, -.229f, k * .05f}, {.288f, .018f, .044f}, vinyl, .004f);
            for (float z : {-.264f, .264f})
                for (float u : {-.118f, .118f}) bolt(pad, {u, -.238f, z}, -Y);
            bollard(a.as(safety).local(at(s * 1.837f, -lip - .46f, 0)),
                    seed.child("bollard", 2 * id + (s > 0)));
            a.box({s * 1.53f, .031f, 2.9f}, {.123f, .29f, 3.36f}, frame, .007f);
            a.box({s * 1.46f, .061f, 2.9f}, {.051f, .186f, 3.34f}, rubber, .005f);
            auto jamb = cushion.local(at(s * 1.64f, -.268f, 2.94f));
            jamb.box({}, {.323f, .536f, 3.41f}, vinyl, .053f);
            for (int j = -6; j <= 6; j++)
                jamb.box({0, -.263f, j * .241f}, {.302f, .031f, .224f}, rubber, .008f);
            jamb.box({0, -.283f, 0}, {.063f, .009f, 1.64f}, yellow);
            for (int j = -2; j <= 2; j++) jamb.box({0, -.29f, j * .27f}, {.088f, .006f, .041f}, vinyl);
            a.box({s * 1.921f, -.085f, 2.54f}, {.163f, .162f, .48f}, frame, .014f);
            for (float k : {-.096f, .096f})
                a.tube({s * 1.921f, -.15f, 2.54f + k}, {s * 1.921f, -.199f, 2.54f + k}, .053f,
                       k > 0 ? oxide : fascia, 16);
        }
        cushion.box({0, -.29f, 4.623f}, {3.66f, .59f, .39f}, vinyl, .059f);
        cushion.box({0, -.586f, 4.449f}, {3.52f, .031f, .174f}, rubber, .009f);
        float gap = id == 0 ? .396f : 0;
        a.box({0, 1.7f, 2.94f}, {4.3f, .18f, 3.42f}, dark);
        for (int j = 0; j < 8; j++) {
            float z = floorZ + gap + (j + .5f) * .417f;
            auto panel =
                geom_ops::make_corrugated_sheet(.411f, 3.05f, .006f, .0822f, .028f, 40, 2, ivory, doors);
            append_mesh(a.mesh, panel, a.frame * Mat4::from_basis(Z, -X, -Y, {0, .136f, z}),
                        .16f * std::sin(7.f * j + id));
            a.box({0, .146f, z - .208f}, {3.05f, .058f, .018f}, dull);
            for (float s : {-1.f, 1.f}) bolt(a, {s * 1.36f, .114f, z - .163f}, -Y);
        }
        a.box({0, .104f, floorZ + gap + .029f}, {3.01f, .126f, .069f}, rubber, .009f);
        for (float s : {-1.f, 1.f}) {
            auto grip = a.local(at(s * 1.09f, .085f, floorZ + gap + .207f));
            grip.box({}, {.218f, .067f, .11f}, dull, .009f);
            grip.box({0, -.037f, 0}, {.164f, .014f, .058f}, rubber);
        }
        // Enamel bay numbers above the wear curtains.
        auto sign = a.local(at(0, -.596f, 4.645f));
        sign.box({}, {.364f, .03f, .366f}, ivory, .009f);
        constexpr int masks[] = {6, 91, 79, 102};
        for (int j = 0; j < 7; j++)
            if (masks[id] & (1 << j)) {
                bool mid = j % 3 == 0;
                float u = mid || id == 0 ? 0 : (j <= 2 ? .072f : -.072f);
                float z = mid ? (j == 0 ? .13f : j == 3 ? -.13f : 0) : (j == 1 || j == 5 ? .065f : -.065f);
                sign.box({u, -.017f, z}, mid ? Vec3{.171f, .006f, .034f} : Vec3{.035f, .006f, .135f}, frame);
            }
    }

    void loading() {
        auto a = group("Loading platform", base, at(0, -y, 0));
        a.box({0, -lip / 2, .143f}, {2 * bank + 3.2f, lip, 1.486f}, cement, .012f);
        for (int j = 0; j <= docks; j++) {
            float u = j * bay - bank;
            a.box({u, -lip, .496f}, {.011f, .004f, .779f}, frame);
            for (float side : {-1.f, 1.f})
                for (float z : {.24f, .701f})
                    a.tube({u + side * .41f, -lip, z}, {u + side * .41f, -lip - .004f, z}, .023f, frame);
        }
        float start = -bank - 1.6f;
        for (int i = 0; i <= docks; i++) {
            float edge = i == docks ? bank + 1.6f : door(i) - 1.09f;
            a.box({(start + edge) / 2, -lip / 2, 1.06f}, {edge - start, lip, .36f}, cast, .015f);
            if (i == docks) break;
            auto bayDoor = a.local(at(door(i), 0, 0));
            bayDoor.box({0, -lip / 2, .95f}, {2.18f, lip, .146f}, cement, .009f);
            dock(bayDoor.as(doors), i);
            start = door(i) + 1.09f;
        }
        if (docks) service(a.as(doors).local(at(-landing, 0, floorZ) * Mat4::scale({-1, 1, 1})));
        service(a.as(doors).local(at(landing, 0, floorZ)));
        if (x > bank + 3.45f) switchgear(a.as(trim).local(at(landing + 1.95f, 0, 0)));
        for (int s : {-1, 1}) stairs(a.local(at(s * landing, -lip, 0)), s < 0);
        if (!docks) return;
        auto canopy = group("Cantilevered steel awning", shade,
                            at(0, -y, 5.47f) * Mat4::rotation_z(kPi) * Mat4::rotation_x(-.063f));
        sheets(canopy, seed.child("awning"), 2 * bank + .34f, 2.68f);
        canopy.box({0, 2.67f, -.061f}, {2 * bank + .41f, .083f, .224f}, fascia, .007f);
        for (float v : {.12f, 1.36f, 2.56f})
            canopy.box({0, v, -.066f}, {2 * bank + .28f, .072f, .106f}, frame);
        for (int j = 0; j <= docks; j++) {
            float u = j * bay - bank;
            canopy.girder({u, 0, -.213f}, {u, 2.62f, -.213f}, .174f, frame);
            canopy.girder({u, .034f, -1.21f}, {u, 2.156f, -.267f}, .126f, frame);
            canopy.box({u, .051f, -.706f}, {.25f, .116f, 1.329f}, dull, .005f);
        }
    }

    Prototype ring(int index) {
        Prototype p;
        p.name = "Ten-flute galvanized bin course";
        Mesh& m = p.meshes.emplace_back();
        m.default_part = shell;
        m.default_material = index ? bright : dull;
        constexpr int slices = 160, rows = 80;
        // Analytic tangents and normals close the circumferential seam and
        // maintain a continuous profile across adjacent bolted courses.
        for (int j = 0; j <= rows; j++) {
            float v = float(j) / rows, theta = kTwoPi * j / 8;
            float r = radius + .014f * std::cos(theta);
            float slope = -.014f * (10 * kTwoPi / course) * std::sin(theta);
            for (int i = 0; i <= slices; i++) {
                float u = float(i) / slices;
                Vec3 d = radial(i == slices ? 0 : u * kTwoPi);
                m.positions.push_back(d * r + Z * (v * course));
                m.normals.push_back(normalize(d - Z * slope));
                m.tangents.push_back(cross(Z, d));
                m.uvs.push_back({u, v});
                SurfaceAttrs t;
                t.curvature = .26f * std::cos(theta);
                t.wear = wear * (.155f + .58f * std::pow(v, 7.f));
                t.drip_factor = t.wear;
                t.color_jitter = .22f * gradient_noise(d * 11 + Z * v);
                m.attrs.push_back(t);
                if (i == slices || j == rows) continue;
                uint32_t b = j * (slices + 1) + i, c = b + slices + 1;
                m.indices.insert(m.indices.end(), {b, b + 1, c, c, b + 1, c + 1});
            }
        }
        return p;
    }

    void silo(int id, std::array<InstanceGroup, 2>& stock) {
        Seed key = seed.child("bin", id);
        auto a = group("Bin shell and compression posts", shell, at(bin(id), 0, 0));
        a.as(base).drum(radius + .33f, radius + .33f, -.6f, curb - .054f, cement, 96);
        a.as(base).drum(radius + .311f, radius + .263f, curb - .054f, curb, cast, 96);
        for (int j = 0; j < rings; j++) {
            Rng r(key.child("course", j));
            float z = curb + j * course;
            InstanceState st;
            float oxideLevel = wear * r.uniform();
            st.tint_scale = Vec3(r.range(.83f, 1.12f)) * (1 - .42f * oxideLevel);
            st.nir_scale = st.tint_scale.x;
            st.weathering = oxideLevel * .36f;
            st.moisture = env.moisture * .32f * std::exp(-j);
            stock[oxideLevel < .35f].add(a.frame * at(0, 0, z), st);
            a.local(at(0, 0, z)).drum(radius + .021f, radius + .019f, -.017f, .017f, dull, 120);
            for (int i = 0; i < 96; i++) {
                float theta = kTwoPi * i / 96;
                Vec3 d = radial(theta);
                bolt(a, d * (radius + .02f) + Z * z, d, r.chance(.18f * oxideLevel));
                if (i % 12 != 0) continue;
                for (int k = 1; k < 10; k++) {
                    Vec3 seam = radial(theta + (j % 2 ? .19f : .054f));
                    bolt(a, seam * (radius + .014f) + Z * (z + course * k / 10), seam,
                         r.chance(.22f * oxideLevel));
                }
            }
        }
        for (int i = 0; i < 12; i++) {
            auto rib = a.local(Mat4::rotation_z((i + .5f) * kTwoPi / 12) * at(0, -radius, 0));
            rib.box({0, -.031f, (rim + curb) / 2}, {.094f, .09f, rim - curb}, dull, .005f);
            rib.box({0, -.025f, curb + .046f}, {.27f, .269f, .093f}, frame, .007f);
            for (float s : {-1.f, 1.f}) {
                rib.box({s * .059f, -.017f, (rim + curb) / 2}, {.045f, .02f, rim - curb}, bright);
                bolt(rib, {s * .093f, -.11f, curb + .093f}, Z, true);
            }
        }
        auto cover = a.as(cones);
        cover.drum(radius + .095f, radius + .095f, rim - .084f, rim + .022f, frame, 96);
        cover.drum(radius + .13f, .287f, rim, peak, dull, 96);
        for (int i = 0; i < 32; i++) {
            auto seam = cover.local(Mat4::rotation_z(kTwoPi * i / 32));
            Vec3 from{radius + .128f, 0, rim + .016f}, to{.272f, 0, peak + .03f};
            seam.beam(from, to, .039f, .058f, bright);
            for (int k = 1; k < 5; k++) bolt(seam, lerp(from, to, k * .184f) + Z * .034f, Z);
        }
        cover.drum(.427f, .433f, peak - .069f, peak + .163f, frame);
        cover.drum(.47f, .361f, peak + .163f, peak + .269f, bright);
        for (float s : {-1.f, 1.f}) stack(cover.local(at(s * 1.22f, -1.15f, rim + .57f)), .42f, .163f);

        auto hatch = a.local(Mat4::rotation_z(.58f) * at(0, -radius, 1.24f));
        hatch.box({}, {.857f, .119f, 1.194f}, frame, .051f);
        hatch.box({0, -.071f, 0}, {.723f, .081f, 1.052f}, dull, .043f);
        for (float z : {-.39f, .39f}) hatch.box({-.278f, -.133f, z}, {.241f, .044f, .083f}, bright, .009f);
        hatch.tube({.21f, -.145f, -.079f}, {.21f, -.145f, .154f}, .022f, frame);
        for (float z : {-.079f, .154f}) hatch.tube({.21f, -.103f, z}, {.21f, -.15f, z}, .021f, frame);
        ladder(a.as(access).local(at(0, -radius, 0)), rim + .112f);
        // A line of serrated steps continues over the pitched cover.
        for (float s : {-1.f, 1.f}) {
            Vec3 foot{s * .31f, -radius - .307f, rim + .096f}, head{s * .31f, -.585f, peak + .478f};
            cover.beam(foot, head, .052f, .084f, frame);
            cover.tube(foot + Z * .91f, head + Z * .91f, .023f, dull);
            for (float t : {0.f, .5f, 1.f}) {
                Vec3 p = lerp(foot, head, t);
                cover.tube(p, p + Z * .91f, .021f, dull);
                if (t > .01f) cover.box(p - Z * .245f, {.053f, .061f, .5f}, frame);
            }
            if (s > 0)
                for (int i = 0; i < 10; i++) {
                    Vec3 p = lerp(foot, head, i / 9.f);
                    cover.box({0, p.y, p.z}, {.66f, .251f, .041f}, dull);
                }
        }
    }

    void conveyor() {
        float start = x - 1.56f, end = bin(silos - 1) + .86f, span = end - start;
        float deck = peak + .43f;
        auto a = group("Transfer tower and Warren truss", bridge, at(start, 0, deck));
        float rise = deck - ridge;
        for (float s : {-1.f, 1.f}) {
            float v = s * .563f;
            for (float k : {-1.f, 1.f}) {
                a.box({k * .69f, v, -rise / 2}, {.127f, .145f, rise + .38f}, frame);
                a.box({k * .69f, v, -rise}, {.42f, .42f, .135f}, dull);
                a.beam({-.69f * k, v, -rise}, {.69f * k, v, 0}, .071f, .064f, dull);
                a.beam({s * .69f, k * .56f, -rise}, {s * .69f, -k * .56f, 0}, .069f, .055f, dull);
            }
            a.box({span / 2, v, 0}, {span + .27f, .126f, .162f}, frame);
            // Split the south truss at stair landings. Paired end posts
            // take the diagonals, leaving the approach clear of steelwork.
            auto truss = [&](float lo, float hi) {
                float run = hi - lo;
                int n = 2 * int(std::ceil(run / 1.86f));
                a.box({(lo + hi) / 2, v, .973f}, {run, .087f, .09f}, frame);
                a.tube({lo, v, 1.241f}, {hi, v, 1.241f}, .025f, dull);
                for (int i = 0; i <= n; i++) {
                    float u = lo + run * i / n, z = (i % 2) * .973f;
                    if (i < n) a.beam({u, v, z}, {lo + run * (i + 1) / n, v, .973f - z}, .058f, .066f, dull);
                    a.box({u, v, z}, {.16f, .101f, .122f}, frame);
                    bolt(a, {u, v + s * .051f, z}, s * Y);
                    if (i % 2 == 0) a.box({u, v, .608f}, {.049f, .049f, 1.28f}, dull);
                }
            };
            float lo = 0;
            if (s < 0)
                for (int j = 0; j < silos; j++) {
                    float u = bin(j) - start;
                    truss(lo, u - .398f);
                    lo = u + .398f;
                }
            truss(lo, span);
        }
        for (int i = 0; i <= int(span / .119f); i++)
            a.box({i * .119f, 0, .044f}, {.096f, 1.09f, .044f}, dull);
        a.box({-.12f, 0, -rise / 2}, {.753f, .76f, rise + 1.22f}, fascia, .023f);
        a.box({-.49f, -.42f, .024f}, {.976f, .842f, .088f}, frame);
        a.box({-.485f, -.84f, .566f}, {.044f, .047f, 1.117f}, dull);
        for (float z : {.623f, 1.104f}) a.tube({-.98f, -.84f, z}, {0, -.56f, z}, .022f, dull);
        a.box({-.12f, 0, .65f}, {.99f, .92f, .166f}, dull, .025f);
        // The screw casing hugs the rear rail to leave a clear footway.
        auto screw = a.local(at(0, .289f, 0));
        screw.tube({0, 0, .443f}, {span, 0, .443f}, .192f, bright, 32);
        for (float u = .59f; u < span; u += 1.57f) {
            screw.tube({u, 0, .443f}, {u + .069f, 0, .443f}, .22f, frame, 24);
            screw.box({u, 0, .173f}, {.066f, .349f, .232f}, dull);
        }
        for (int i = 0; i < silos; i++) {
            float u = bin(i) - start;
            auto flow = a.local(at(u, 0, 0));
            flow.tube({0, 0, -.27f}, {0, .289f, .421f}, .162f, dull, 24);
            for (float s : {-1.f, 1.f}) {
                flow.beam({0, s * .53f, 0}, {0, s * .32f, -.28f}, .097f, .12f, frame);
                flow.box({s * .38f, 0, -.11f}, {.064f, 1.16f, .102f}, frame);
            }
        }
        auto motor = screw.local(at(span, 0, .443f));
        motor.tube({}, X * .43f, .216f, fascia, 24);
        for (int k = 0; k < 8; k++) motor.tube(X * (k * .042f), X * (k * .042f + .018f), .236f, dull, 24);
        ladder(a.as(access).local(at(-.67f, -.45f, -rise) * Mat4::rotation_z(-kHalfPi)), rise);
    }

    void storage() {
        auto a = group("Roof access", access, at(x, -.65f * y, 0) * Mat4::rotation_z(kHalfPi));
        a.box({0, -.105f, h + .35f * y * pitch + .082f}, {.65f, .354f, .037f}, dull);
        ladder(a, h + .35f * y * pitch + .105f);
        if (!silos) return;
        std::array<InstanceGroup, 2> stock = {repeated(ring(0)), repeated(ring(1))};
        for (int i = 0; i < silos; i++) silo(i, stock);
        for (auto& g : stock)
            if (g.count()) asset.instances.push_back(std::move(g));
        conveyor();
    }

    // Porous concrete absorbs hydraulic leaks in a ragged halo around the
    // darkest patch. Twin wheel tracks spread as a trailer swings into place.
    void paving(int i) {
        Rng r(seed.child("oil", i));
        std::array<Vec3, 12> drops;
        for (auto& d : drops) d = {r.normal(0, .374f), r.range(.39f, 8.2f), r.range(.072f, .436f)};
        auto& m = asset.meshes.emplace_back();
        m.name = "Oil and tire wear";
        m.default_part = yard;
        m.default_material = pavement;
        constexpr int n = 80;
        for (int slab = 0; slab < 2; slab++) {
            float tint = r.range(.85f, 1.09f);
            for (int j = 0; j <= n; j++)
                for (int k = 0; k <= n; k++) {
                    float u = (float(k) / n - .5f) * (bay - .018f);
                    float v = 4.48f * slab + .009f + 4.462f * (1 - float(j) / n);
                    Vec3 p{door(i) + u, -y - lip - v, .042f};
                    float rough = fbm(p * 6, 3);
                    float tread = std::abs(std::abs(u + .005f * v * v * std::sin(i * 5.f + 2)) - .94f);
                    float oil =
                        smoothstep(.54f, .04f, std::hypot(u - .14f, (v - 1.18f) * .67f) + .29f * rough);
                    for (auto drop : drops) {
                        float d = std::hypot(u - drop.x, (v - drop.y) * .65f) / drop.z;
                        oil = std::max(oil, smoothstep(1.67f, .065f, d + .81f * rough));
                    }
                    oil = saturate((.94f * oil + .09f * smoothstep(.64f, 0, std::abs(u))) * wear * 1.86f);
                    float tracks = smoothstep(.41f, .061f, tread + rough * .09f);
                    float grime = 1 - wear * tracks * (.74f + .43f * gradient_noise(p * Vec3{14, 1, 1}));
                    float tone = tint * grime * (1 + .47f * rough);
                    float joint = std::min({k, n - k, j, n - j}) == 0 ? 1.f : 0.f;
                    tone *= 1 - .39f * joint;
                    p.z -= .005f * joint;
                    m.vertex_albedo.emplace_back(lerp(Vec3{.212, .196, .173} * tone, {.025, .021, .017}, oil),
                                                 lerpf(.218f * tone, .039f, oil));
                    SurfaceAttrs t;
                    t.moisture = oil * .48f + env.moisture * .17f * tracks;
                    t.curvature = -.46f * joint;
                    m.attrs.push_back(t);
                    uint32_t b = m.positions.size(), c = b + n + 1;
                    m.positions.push_back(p);
                    m.uvs.push_back({u, -v});
                    if (j < n && k < n) m.indices.insert(m.indices.end(), {b, b + 1, c, c, b + 1, c + 1});
                }
        }
        geom_ops::compute_tangents(m);
    }

    void apron() {
        auto a = group("Truck approach and wheel guides", yard, at(0, -y, 0));
        a.box({0, -7.5f, -.106f}, {2 * x + 2.8f, 15, .255f}, asphalt, .012f);
        for (int i = 0; i < docks; i++) {
            auto lane = a.local(at(door(i), 0, 0));
            for (int j = 0; j < 2; j++) {
                float v = -lip - 2.24f - j * 4.48f;
                lane.box({0, v, -.031f}, {bay - .018f, 4.465f, .132f}, cement, .008f);
                lane.box({-bay / 2 + .062f, v, .044f}, {.092f, 4.412f, .005f}, yellow);
            }
        }
        if (docks) a.box({bank - .062f, -lip - 4.48f, .044f}, {.092f, 8.932f, .005f}, yellow);
        for (float s : {-1.f, 1.f}) {
            auto stop = a.local(at(s * (x - .26f), -11.34f, 0));
            stop.box({0, 0, .105f}, {1.79f, .213f, .166f}, cement, .032f);
            for (float u : {-.56f, .56f}) {
                stop.box({u, -.107f, .101f}, {.298f, .006f, .077f}, yellow);
                bolt(stop, {u, 0, .189f}, Z, true);
            }
        }
        for (int i = 0; i < int(62 * wear); i++) {
            Rng r(seed.child("crack", i));
            Vec3 p{r.range(-x, x), -r.range(1.6f, 14.66f), 0};
            float angle = r.uniform() * kTwoPi;
            for (int k = 0; k < 21; k++) {
                angle += r.range(-.66f, .66f);
                Vec3 q = p + radial(angle) * r.range(.046f, .244f);
                if (std::abs(q.x) > x + 1.31f || q.y < -14.94f || q.y > -.1f) break;
                float z = std::abs(p.x) < bank && p.y > -lip - 8.96f && p.y < -lip ? .043f : .022f;
                a.beam(p + Z * z, q + Z * z, r.range(.005f, .016f), .002f, rubber);
                p = q;
            }
        }
    }

    Prototype stalks(Seed key) {
        Prototype p;
        p.name = "Foxtail clump";
        p.curves.resize(2);
        for (int i = 0; i < 2; i++) {
            p.curves[i].part = grass;
            p.curves[i].material = mat_id(i ? B::LiveGrass : B::DryGrass);
        }
        for (int i = 0; i < 78; i++) {
            Rng r(key.child("blade", i));
            Vec2 bend = r.disk();
            Vec3 d{bend.x, bend.y, 0}, root = d * .057f - Z * .014f;
            float height = r.range(.16f, .42f), width = r.range(.0014f, .0034f);
            Vec3 tip = root + height * (d * .72f + X * .14f + Z * (1 - .59f * length_sq(d)));
            auto& c = p.curves[r.chance(.064f + .49f * env.moisture)];
            c.add_strand({root, lerp(root, tip, .34f) + Z * .064f, lerp(root, tip, .71f) + Z * .048f, tip},
                         {width, width * .88f, width * .47f, .00012f}, r.range(-.86f, .66f));
            if (i < 6) {
                Vec3 top = root + d * .128f + Z * r.range(.32f, .48f);
                p.curves[0].add_strand({root, top, top + Z * .028f, top + Z * .069f},
                                       {.0018f, .001f, .005f, .0004f});
            }
        }
        return p;
    }

    void ground() {
        float east = silos ? bin(silos - 1) + 4.42f : x + 2.7f;
        CutoutVolume pad;
        pad.center = {(east - x - 2.7f) / 2, -6, 0};
        pad.half_extents = {(east + x + 2.7f) / 2, y + 9.6f, 1};
        pad.surface_material = mat_id(B::GravelRoad);
        pad.blend_width = 3.2f;
        asset.cutouts.push_back(pad);
        auto& terrain = asset.terrain_hint;
        terrain.patch_radius = std::max(68.f, east + 16);
        terrain.accent_radius = 27;
        terrain.ground_material = terrain.accent_material = mat_id(B::GravelRoad);

        terrain.relief_amplitude = .61f;
        terrain.slope_deg = .7f;
        terrain.grass_density = 2;
        terrain.preferred_target_z = h * .71f;
        apron();
        for (int i = 0; i < docks; i++) paving(i);

        std::array<InstanceGroup, 6> rock, tuft;
        for (int i = 0; i < 6; i++) {
            RockOptions opts;
            opts.part = gravel;
            opts.subdivisions = 1;
            opts.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            Prototype p;
            p.name = "Crushed aggregate";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), opts));
            rock[i] = repeated(std::move(p));
            tuft[i] = repeated(stalks(seed.child("weed", i)));
        }
        auto scatter = [&](Seed key, Vec3 start, Vec3 direction, float width, bool joint = false) {
            for (int i = 0; i < int(length(direction) * (joint ? 13 : 234)); i++) {
                Rng r(key.child("scatter", i));
                Vec3 p =
                    start + direction * r.uniform() + normalize(cross(direction, Z)) * r.normal(0, width);
                float patch = gradient_noise(p * 1.46f);
                if (!r.chance(.53f + patch)) continue;
                bool blade = joint || r.chance(.058f);
                if (blade && r.chance(env.burn_severity * .94f)) continue;
                if (blade && p.y < -y - 14.8f && std::abs(p.x) < bank + .54f) continue;
                float scale = blade ? r.range(.24f, .98f) * (joint ? .39f : 1.f)
                                    : .005f + .052f * std::pow(r.uniform(), 3.f);
                float z = blade ? scale * (1 - .62f * env.snow_load) : scale * .53f;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.39f, 1.06f));
                auto xf = Mat4::translation(p) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                          Mat4::scale({scale, .79f * scale, z});
                (blade ? tuft : rock)[r.range_int(0, 5)].add(xf, st);
            }
        };
        for (int s : {-1, 1}) {
            scatter(seed.child("foot", s + 1), {s * (x + .23f), -y, 0}, Y * (2 * y), .16f);
            scatter(seed.child("road", s + 1), {s * (x + 1.54f), -y, 0}, -Y * 15, .19f);
        }
        scatter(seed.child("rear"), {-x, y + .32f, 0}, X * (2 * x), .25f);
        scatter(seed.child("front"), {-x, -y - .047f, .023f}, X * (2 * x), .021f, true);
        for (int i = 0; docks && i <= docks; i++)
            scatter(seed.child("joint", i), {i * bay - bank, -y - lip, .039f}, -Y * 2.1f, .009f, true);
        for (int i = 0; i < silos; i++)
            for (int j = 0; j < 36; j++) {
                Vec3 p{bin(i), 0, 0};
                Vec3 a = radial(kTwoPi * j / 36) * 3.09f, b = radial(kTwoPi * (j + 1) / 36) * 3.09f;
                scatter(seed.child("curb", i).child(j), p + a, b - a, .176f);
            }
        // Loose fines survive in the service yard outside the swept pavement.
        for (int i = 0; i < 24000; i++) {
            Rng r(seed.child("screenings", i));
            Vec3 p{r.range(-x - 2.41f, east), r.range(-y - 15.2f, y + 3.34f), 0};
            if ((std::abs(p.x) < x + 1.4f && p.y < -y) || (std::abs(p.x) < x && p.y < y)) continue;
            float patch = gradient_noise(p * .72f) + .4f * gradient_noise(p * 4);
            if (!r.chance(.53f + patch)) continue;
            float size = .006f + .042f * std::pow(r.uniform(), 3.f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.28f, .92f));
            auto xf = Mat4::translation(p) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                      Mat4::scale({size, .72f * size, .52f * size});
            rock[r.range_int(0, 5)].add(xf, st);
        }
        scatter(seed.child("asphalt_edge"), {-x - 1.35f, -y - 15.06f, 0}, X * (2 * x + 2.7f), .08f);
        for (auto& g : rock) asset.instances.push_back(std::move(g));
        for (auto& g : tuft)
            if (g.count()) asset.instances.push_back(std::move(g));
    }

    void build() {
        envelope();
        roofing();
        loading();
        storage();
        ground();
        asset.instances.push_back(std::move(bolts));
        for (auto& m : asset.meshes) {
            for (size_t i = 0; i < m.positions.size(); i++) {
                auto p = m.positions[i];
                auto& t = m.attrs[i];
                float wick = smoothstep(.73f, .01f, p.z);
                float under = smoothstep(2.69f, .54f, -p.y - y) * smoothstep(bank + .3f, bank, std::abs(p.x));
                if (p.y < -y && p.z < 5.28f && docks) t.sky_exposure *= 1 - .8f * under;
                t.height_above_ground = p.z;
                t.wear = saturate(t.wear + wear * (.09f + .31f * wick));
                t.moisture = saturate(t.moisture + wick * env.moisture * .34f);
            }
            // Assemblies are complete. Release geometric vector growth slack.
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "industrial_warehouse_silo";
    asset.category = "building";
    Works works{asset, seed, env, params};
    works.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("industrial_warehouse_silo", "building",
                    "Sheet steel warehouse with raised truck bays, grain bins and enclosed screw conveyor",
                    generate)
