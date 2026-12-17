#include "sierra/geom_ops.hpp"
#include "sierra/knowledge.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
using namespace sierra;
using M = MaterialId;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr M glass = mat_id(B::ArchitecturalGlass), dark = mat_id(B::DarkInterior),
            brick = mat_id(B::WeatheredRedBrick), mortar = mat_id(B::LimeMortar),
            concrete = mat_id(B::CastConcrete), zinc = mat_id(B::GalvanizedSteel),
            wood = mat_id(B::WeatheredTimber), iron = mat_id(B::DarkPaintedWood);
constexpr float floorZ = .54f, over = .68f, wingDepth = 3.55f, porchDepth = 2.08f;
Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}

// In a facade frame, +Y points into the garden. In a roof frame Y is
// horizontal run, Z is the vertical offset from the sheathing plane.
struct Frame {
    Mesh& mesh;
    PartId part;
    Mat4 xf{};
    Frame local(Mat4 m) const { return {mesh, part, xf * m}; }
    Frame shift(float x, float y, float z) const { return local(at(x, y, z)); }
    Frame as(PartId p) const { return {mesh, p, xf}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(mesh, m, xf, tint); }
    void box(Vec3 c, Vec3 size, M mat, float bevel = 0, float tint = 0) const {
        local(Mat4::translation(c)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float radius, M mat, int n = 12) const {
        auto f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(radius, radius, length(b - a), n, 1, mat, part));
    }
    void beam(Vec3 a, Vec3 b, float w, float h, M mat) const {
        Vec3 u = normalize(b - a), v = normalize(cross(Z, u));
        local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), w, h}, mat, .004f);
    }
    // Independent face normals keep creases sharp even on very thin stock.
    void face(Vec3 a, Vec3 b, Vec3 c, Vec3 d, M mat, float tint = 0) const {
        uint32_t k = mesh.positions.size();
        for (Vec3 p : {a, b, c, d}) mesh.positions.push_back(xf.transform_point(p));
        Vec3 u = mesh.positions[k + 1] - mesh.positions[k], v = mesh.positions[k + 3] - mesh.positions[k];
        Vec3 normal = normalize(cross(u, v));
        bool mirror = dot(cross(xf.transform_vector(X), xf.transform_vector(Y)), xf.transform_vector(Z)) < 0;
        mesh.normals.resize(k + 4, mirror ? -normal : normal);
        mesh.tangents.resize(k + 4, normalize(u));
        SurfaceAttrs attr;
        attr.color_jitter = tint;
        mesh.attrs.resize(k + 4, attr);
        if (mirror)
            mesh.indices.insert(mesh.indices.end(), {k, k + 2, k + 1, k, k + 3, k + 2});
        else
            mesh.indices.insert(mesh.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        mesh.face_materials.insert(mesh.face_materials.end(), 2, mat);
        mesh.face_parts.insert(mesh.face_parts.end(), 2, part);
    }
};

struct Opening {
    float x, w, z, h;
    int lights; // zero = entry, negative = overhead door
    float left() const { return x - w / 2; }
    float right() const { return x + w / 2; }
};

struct House {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    bool flag(const char* key, bool def = false) const { return params.get_float(key, def) >= .5f; }
    float x = .5f * clampf(params.get_float("width", 12), 10, 20);
    float y = .5f * clampf(params.get_float("depth", 9.5f), 7.8f, 15);
    float pitch = std::tan(deg_to_rad(clampf(params.get_float("roof_pitch_deg", 30), 20, 46)));
    float stories = params.get_float("stories", 1.5f);
    bool upper = stories >= 1.75f, dormer = stories > 1.25f && !upper;
    bool garage = flag("garage", true), porch = flag("porch", true), skirt = flag("wainscot", true);
    std::string wallStyle = params.get_string("wall_material", "lap_siding");
    std::string covering = params.get_string("roof_material", "shingle");
    bool metal = covering == "standing_seam", tile = covering == "clay_tile";
    // The default half story uses a knee wall and a shed dormer. At two
    // full stories the garage terminates against the upper wall instead.
    float eave = upper ? 6.02f : (dormer ? 3.73f : 3.48f);
    float plate = eave + over * pitch, run = y + over, ridge = eave + run * pitch;
    float wing = clampf(.365f * x, 1.95f, 2.55f), gx = -x + wing, gw = wing + over;
    float wingEave = upper ? 3.32f : eave;
    float left = garage ? gx + gw + .22f : -std::min(3.6f, x - .3f);
    float right = garage ? x - .12f : -left;
    float span = right - left, center = (left + right) / 2;
    float doorX = garage ? left + 1.33f : 0;
    float dormerHalf = std::min(2.04f, span * .34f);
    float wear = saturate(env.weathering);
    PartId base = out.register_part("Footing and stonework", "building.foundation");
    PartId walls = out.register_part("Envelope", "building.wall");
    PartId trim = out.register_part("Casings and sash", "building.window_frame");
    PartId glazing = out.register_part("Divided lights", "building.glass");
    PartId inside = out.register_part("Rooms and blinds", "building.interior");
    PartId entry = out.register_part("Entry and sidelights", "building.door");
    PartId overhead = out.register_part("Carriage door", "building.garage");
    PartId structure = out.register_part("Timbers and soffits", "building.framing");
    PartId portico = out.register_part("Veranda", "building.porch");
    PartId roof = out.register_part("Roof and flashings", "building.roof");
    PartId rain = out.register_part("Rainwater goods", "building.drainage");
    PartId stack = out.register_part("Chimney and vents", "building.chimney");
    PartId pv = out.register_part("Photovoltaics", "building.solar");
    PartId paving = out.register_part("Drive and walk", "ground.paving");
    PartId mulch = out.register_part("Bark and edging", "ground.litter");
    PartId shrub = out.register_part("Foundation planting", "vegetation.shrub");
    PartId grass = out.register_part("Lawn and sedges", "vegetation.grass");
    MaterialLibrary& lib = out.custom_materials;
    M id(const char* name) const { return lib.find_by_name(name); }
    M paint(M from, const char* name, Vec3 rgb, float nir, float rough) {
        auto m = lib.get(from);
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.weathering_tint = rgb * .45f + Vec3{.04f, .033f, .02f};
        return lib.register_material(m);
    }
    M finish(const char* source, std::string prefix) {
        auto m = lib.get(id(source));
        if (prefix == "wall" && m.micro_detail == MicroDetailType::WoodGrain) m.bump_strength *= .42f;
        Vec3 rgb = m.reflectance.to_linear_srgb();
        Vec3 tint{params.get_float(prefix + "_r", rgb.x), params.get_float(prefix + "_g", rgb.y),
                  params.get_float(prefix + "_b", rgb.z)};
        if (length_sq(tint - rgb) > 0)
            m.reflectance = Spectrum12::from_rgb_and_nir(clamp(tint, 0, 1), m.reflectance.nir_850nm());
        m.name = "craftsman_" + prefix;
        if (prefix == "roof" && !metal && !tile) m.bump_scale = 68;
        m.weathering_tint = clamp(tint, 0, 1) * .27f + Vec3{.066f, .059f, .038f};
        return lib.register_material(m);
    }
    M siding = finish(wallStyle == "brick"          ? "weathered_red_brick"
                      : wallStyle == "stucco"       ? "stucco_ochre"
                      : wallStyle == "board_batten" ? "wood_lap_siding_light_grey"
                                                    : "wood_lap_siding_sage",
                      "wall");
    M roofing = finish(metal  ? "standing_seam_steel"
                       : tile ? "terracotta_barrel_tile"
                              : "asphalt_shingle_charcoal",
                       "roof");
    M cream = id("wood_lap_siding_cream"), cedar = id("cedar_siding"),
      lead = id("standing_seam_weathered_zinc");
    M green = paint(iron, "spruce_enamel", {.024, .053, .041}, .135f, .56f);
    M stain = paint(cedar, "oiled_fir", {.153, .054, .018}, .34f, .44f);
    M brass = paint(zinc, "patinated_brass", {.49, .255, .064}, .46f, .38f);
    M linen = paint(dark, "linen", {.32, .262, .188}, .45f, .94f);
    M frost = paint(concrete, "settled_snow", {.83, .865, .91}, .74f, .87f);
    M flower = paint(mat_id(B::DryGrass), "salmon_florets", {.75, .095, .063}, .62f, .68f);
    M driveFinish() {
        auto m = lib.get(id("driveway_concrete"));
        // Broom finishing exposes fine aggregate. The joints are formed
        // by the individual slabs, so avoid a second world-space joint grid.
        m.name = "broom_finished_concrete";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_scale = 104;
        return lib.register_material(m);
    }
    M drive = driveFinish();
    M bonnet = paint(id("standing_seam_steel"), "bronze_rainware", {.049, .043, .034}, .118f, .43f);
    // All primary pieces share a mesh, with per-face semantic and finish IDs.
    Frame frame{out.meshes.emplace_back(), walls};
    std::array<InstanceGroup, 6> rocks{};

    // A single sheet per light. ThinGlass handles both interfaces.
    void lights(Frame a, Seed key, float w, float h, int n, M paint) {
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w - .045f) / 2, 0, 0}, {.045f, .056f, h}, paint, .003f);
            a.box({0, 0, s * (h - .047f) / 2}, {w - .09f, .058f, .047f}, paint, .003f);
        }
        float dx = (w - .09f) / n;
        for (int i = 0; i < n; i++) {
            Rng r(key.child("lite", i));
            auto pane = a.as(glazing)
                            .shift((i + .5f - n * .5f) * dx, -.012f, 0)
                            .local(Mat4::rotation_x(r.range(-.009f, .009f)));
            float u = dx * .5f + .001f, v = h * .5f - .044f;
            pane.face({-u, 0, -v}, {-u, 0, v}, {u, 0, v}, {u, 0, -v}, glass);
            if (i) a.box({(i - n * .5f) * dx, 0, 0}, {.024f, .041f, h - .09f}, paint, .003f);
        }
    }
    void casing(Frame a, float w, float h) {
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w / 2 + .055f), .025f, h / 2}, {.132f, .093f, h + .015f}, cream, .004f);
            a.box({s * (w / 2 - .012f), -.082f, h / 2}, {.042f, .235f, h}, cream, .002f);
            a.box({s * (w / 2 + .098f), .073f, h / 2}, {.026f, .021f, h}, cream, .005f);
        }
        a.box({0, -.063f, h - .01f}, {w, .215f, .038f}, cream);
        a.box({0, .03f, h + .065f}, {w + .273f, .104f, .133f}, cream, .005f);
        a.box({0, .057f, h + .136f}, {w + .335f, .146f, .034f}, cream, .004f);
        a.shift(0, .061f, h + .158f)
            .local(Mat4::rotation_x(-.065f))
            .box({}, {w + .36f, .16f, .013f}, lead, .002f);
    }
    void room(Frame exterior, float w, float h) {
        auto a = exterior.as(inside);
        a.box({0, -1.08f, h / 2}, {w + .14f, .07f, h + .24f}, dark);
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w / 2 + .043f), -.591f, h / 2}, {.072f, 1, h + .26f}, dark);
            a.box({0, -.584f, h / 2 + s * (h / 2 + .08f)}, {w + .1f, 1, .07f}, dark);
        }
    }
    void window(Frame a, Seed key, float w, float h, int count, bool shutters) {
        casing(a, w, h);
        room(a, w, h);
        a.shift(0, .005f, -.025f)
            .local(Mat4::rotation_x(-.075f))
            .box({}, {w + .34f, .331f, .068f}, cream, .006f);
        a.box({0, .039f, -.11f}, {w + .218f, .07f, .108f}, cream, .004f);
        if (env.snow_load > 0)
            a.box({0, .099f, .005f + .019f * env.snow_load}, {w + .25f, .127f, .042f * env.snow_load}, frost,
                  .015f);
        float dx = (w - .06f) / count;
        for (int i = 0; i < count; i++) {
            auto unit = a.shift((i + .5f - count * .5f) * dx, 0, 0);
            if (i) unit.box({-dx / 2, -.055f, h / 2}, {.061f, .197f, h}, cream, .004f);
            float top = h * .42f;
            lights(unit.shift(0, -.072f, h - top / 2 - .018f), key.child("head", i), dx - .048f, top, 3,
                   green);
            lights(unit.shift(0, -.116f, (h - top) / 2), key.child("lower", i), dx - .048f, h - top, 1,
                   green);
            unit.box({0, -.071f, h - top - .01f}, {dx - .052f, .113f, .036f}, cream, .003f);
            Rng r(key.child("shade", i));
            int slats = int(r.range(.04f, .39f) * h / .032f);
            for (int j = 0; j < slats; j++)
                unit.as(inside)
                    .shift(0, -.246f, h - .026f - j * .032f)
                    .local(Mat4::rotation_x(-.68f))
                    .box({}, {dx - .036f, .054f, .004f}, linen);
        }
        for (int s : {-1, 1}) {
            Rng r(key.child("curtain", s + 1));
            int folds = int(r.range(.11f, .31f) * w / .014f);
            auto fold = [&](int i, float z) {
                float u = .014f * i;
                return Vec3{s * (w * .505f - u - .028f * std::sin(z * 2)), -.362f + .028f * std::sin(u * 72),
                            z};
            };
            for (int j = 0; j < folds; j++)
                a.as(inside).face(fold(j, -.04f), fold(j, h + .05f), fold(j + 1, h + .05f),
                                  fold(j + 1, -.04f), linen);
            if (shutters) {
                auto b = a.shift(s * (w / 2 + .34f), .072f, h / 2);
                b.box({}, {.388f, .049f, h}, green, .004f);
                for (int i = -1; i <= 1; i++)
                    b.box({i * .122f, .03f, 0}, {.118f, .032f, h - .013f}, green, .002f, i * .25f);
                for (float z : {-.35f, .35f}) b.box({0, .054f, z * h}, {.39f, .027f, .092f}, iron, .003f);
            }
        }
    }
    void lamp(Frame a) {
        a.box({}, {.128f, .091f, .246f}, iron, .01f);
        a.rod({0, 0, .09f}, {0, .217f, .09f}, .016f, bonnet);
        auto b = a.shift(0, .198f, -.075f);
        b.rod({0, 0, .11f}, {0, 0, .18f}, .036f, brass);
        b.shift(0, 0, .094f).add(geom_ops::make_cylinder(.162f, .043f, .067f, 4, 1, bonnet, entry));
        b.box({0, 0, -.038f}, {.148f, .148f, .27f}, linen, .009f);
        for (float s : {-1.f, 1.f})
            for (float t : {-1.f, 1.f}) b.box({s * .077f, t * .077f, -.041f}, {.014f, .014f, .283f}, bonnet);
        for (float z : {-.185f, -.079f, .09f}) b.box({0, 0, z}, {.188f, .188f, .023f}, bonnet, .003f);
    }
    void panel(Frame a, float w, float h, M mat) {
        a.box({}, {w - .035f, .024f, h - .035f}, mat, .009f);
        for (float s : {-1.f, 1.f}) {
            a.box({s * (w - .021f) / 2, .011f, 0}, {.021f, .035f, h}, mat, .005f);
            a.box({0, .011f, s * (h - .021f) / 2}, {w - .04f, .035f, .021f}, mat, .005f);
        }
    }
    void entrance(Frame a, Seed key, float w, float h) {
        casing(a, w, h);
        room(a, w, h);
        a.box({0, -.036f, .024f}, {w, .319f, .05f}, wood, .004f);
        a.box({0, -.132f, .748f}, {.991f, .065f, 1.45f}, stain, .005f);
        for (int i = -1; i <= 1; i++) panel(a.shift(i * .28f, -.094f, .753f), .231f, 1.115f, stain);
        for (int s : {-1, 1}) {
            a.box({s * .46f, -.095f, h / 2}, {.096f, .083f, h}, stain, .004f);
            a.box({s * .544f, -.055f, h / 2}, {.073f, .176f, h}, cream, .004f);
            auto side = a.shift(s * .713f, -.09f, 0);
            side.box({0, 0, .419f}, {.271f, .083f, .84f}, green, .003f);
            panel(side.shift(0, .041f, .449f), .197f, .563f, green);
            lights(side.shift(0, 0, (h + .826f) / 2), key.child("side", s + 1), .273f, h - .826f, 1, green);
            for (int i = 1; i < 4; ++i)
                side.box({0, 0, .827f + (h - .827f) * i / 4}, {.201f, .05f, .027f}, green, .003f);
        }
        lights(a.shift(0, -.086f, (h + 1.45f) / 2), key, .84f, h - 1.45f, 4, stain);
        a.box({0, -.029f, 1.433f}, {.922f, .155f, .052f}, stain, .005f);
        for (int i = -2; i <= 2; i++) a.box({i * .197f, -.045f, 1.375f}, {.044f, .082f, .074f}, stain, .004f);
        a.box({-.406f, -.041f, 1.04f}, {.082f, .025f, .284f}, brass, .008f);
        for (float z : {.967f, 1.117f}) a.rod({-.406f, -.052f, z}, {-.406f, .025f, z}, .016f, brass);
        a.rod({-.406f, .025f, .96f}, {-.406f, .025f, 1.13f}, .019f, brass);
        lamp(a.shift(1.146f, .059f, 1.796f));
    }
    void garageDoor(Frame a, Seed key, float w, float h) {
        casing(a, w, h);
        room(a, w, h);
        float step = h / 4, dx = w / 4;
        for (int j = 0; j < 4; j++) {
            auto section = a.shift(0, -.115f, (j + .5f) * step);
            for (float s : {-1.f, 1.f})
                section.box({0, 0, s * (step - .093f) / 2}, {w - .041f, .082f, .088f}, stain, .004f);
            for (int i = 0; i < 4; i++) {
                auto bay = section.shift((i - 1.5f) * dx, 0, 0);
                for (float s : {-1.f, 1.f})
                    bay.box({s * (dx - .081f) / 2, 0, 0}, {.079f, .081f, step - .174f}, stain, .003f);
                if (j == 3)
                    lights(bay, key.child("transom", i), dx - .15f, step - .165f, 3, stain);
                else {
                    bay.box({0, -.031f, 0}, {dx - .138f, .049f, step - .163f}, stain, .002f);
                    panel(bay.shift(0, .002f, 0), dx - .151f, step - .173f, stain);
                }
            }
        }
        for (int s : {-1, 1}) {
            lamp(a.shift(s * (w / 2 + .29f), .064f, 2.039f));
            a.rod({s * .073f, -.064f, .847f}, {s * .073f, -.064f, 1.09f}, .018f, iron);
            for (float z : {.192f, h - step - .07f}) {
                a.box({s * (w / 2 - .239f), -.063f, z}, {.398f, .023f, .049f}, iron, .006f);
                for (int j = 0; j < 3; j++)
                    a.rod({s * (w / 2 - .078f - .146f * j), -.06f, z},
                          {s * (w / 2 - .078f - .146f * j), -.043f, z}, .012f, bonnet, 6);
            }
        }
    }

    // The core of a pier is mortared. The exposed faces use split stone
    // prototypes with broken corners, rather than uniformly scaled boulders.
    void stoneTypes() {
        for (int i = 0; i < int(rocks.size()); i++) {
            M mat = i % 3 == 0   ? id("river_cobbles")
                    : i % 3 == 1 ? id("fountain_sandstone")
                                 : mat_id(B::SierraGranite);
            auto block = geom_ops::make_beveled_box({.5f, .5f, .5f}, .084f, mat, base);
            Vec3 phase = Rng(seed.child("quarry", i)).unit_sphere() * 16;
            for (auto& p : block.positions) {
                Vec3 q = phase + p * 2.78f;
                p += Vec3{gradient_noise(q), gradient_noise(q + Y) * 2.7f, gradient_noise(q + Z)} * .107f;
            }
            geom_ops::compute_normals(block);
            Prototype proto;
            proto.name = "Split ledgestone";
            proto.meshes.push_back(std::move(block));
            rocks[i].prototype_index = out.add_prototype(std::move(proto));
        }
    }
    void ledge(Frame a, Seed key, float width, float height, int rows) {
        float dz = height / rows;
        a.box({0, .018f, height / 2}, {width, .065f, height}, mortar);
        for (int j = 0; j < rows; j++) {
            Rng r(key.child("course", j));
            float u = -width / 2;
            while (u < width / 2 - .01f) {
                float rem = width / 2 - u, w = r.range(.19f, .457f);
                if (rem - w < .16f) w = rem;
                InstanceState st;
                st.tint_scale = Vec3(r.range(.54f, 1.21f));
                st.moisture = env.moisture * .48f * (1 - float(j) / rows);
                float depth = r.range(.084f, .128f);
                rocks[r.range_int(0, 5)].add(a.xf * at(u + w / 2, .026f, (j + .5f) * dz) *
                                                 Mat4::rotation_y(r.range(-.027f, .027f)) *
                                                 Mat4::scale({w - .009f, depth, dz - .007f}),
                                             st);
                u += w;
            }
        }
    }
    template <class Emit>
    void segments(const std::vector<Opening>& holes, float lo, float hi, float z0, float z1, Emit emit) {
        for (auto& h : holes) {
            if (h.z >= z1 - .0001f || h.z + h.h <= z0 + .0001f || h.right() <= lo || h.left() >= hi) continue;
            if (h.left() > lo + .002f) emit(lo, h.left());
            lo = h.right();
        }
        if (hi > lo + .002f) emit(lo, hi);
    }
    void wall(Frame a, Seed key, float width, float bottom, float top, std::vector<Opening> holes,
              bool foundation = true, bool attic = false) {
        std::sort(holes.begin(), holes.end(), [](auto& l, auto& r) { return l.x < r.x; });
        float half = width / 2;
        // The top of a square-cut wall must clear the descending soffit
        // over the outside face of the corner trim.
        if (!attic && top > 3.405f) {
            a.box({0, -.103f, top - .083f}, {width - .044f, .208f, .174f}, green, .003f);
            top -= .133f;
        }
        bool masonry = !attic && wallStyle == "brick", plaster = !attic && wallStyle == "stucco";
        bool vertical = !attic && wallStyle == "board_batten";
        M face = attic ? cedar : siding;
        std::vector<float> levels{bottom, top};
        for (auto& h : holes) {
            levels.push_back(h.z);
            levels.push_back(h.z + h.h);
        }
        std::sort(levels.begin(), levels.end());
        // The inner leaf closes the reveals, and backs the recessed joints.
        for (size_t i = 1; i < levels.size(); i++) {
            float z = levels[i - 1], h = levels[i] - z;
            if (h < .001f) continue;
            segments(holes, -half, half, z, z + h, [&](float l, float r) {
                a.box({(r + l) / 2, -.102f, z + h / 2}, {r - l, .202f, h},
                      masonry   ? mortar
                      : plaster ? face
                                : wood);
            });
        }
        size_t start = a.mesh.positions.size();
        if (vertical || plaster) {
            int n = int(std::ceil(width / (vertical ? .269f : .083f)));
            for (int i = 0; i < n; i++) {
                float l = width * i / n - half, r = width * (i + 1) / n - half;
                Rng rand(key.child("board", i));
                float tint = rand.range(-.39f, .36f);
                for (size_t j = 1; j < levels.size(); j++) {
                    float z = levels[j - 1], h = levels[j] - z;
                    if (h < .001f) continue;
                    segments(holes, l, r, z, z + h, [&](float u, float v) {
                        if (vertical) {
                            a.box({(u + v) / 2, .009f, z + h / 2}, {v - u - .001f, .025f, h}, face, .002f,
                                  tint);
                            if (i && u == l)
                                a.box({u, .033f, z + h / 2}, {.046f, .028f, h}, face, .002f, tint * .6f);
                        } else {
                            int rows = int(std::ceil(h / .091f));
                            auto point = [&](float x, int k) {
                                float elev = z + h * k / rows;
                                return Vec3{x, .009f + .004f * gradient_noise(Vec3{x, 0, elev} * 7), elev};
                            };
                            for (int k = 0; k < rows; k++)
                                a.face(point(u, k), point(u, k + 1), point(v, k + 1), point(v, k), face);
                        }
                    });
                }
            }
        } else {
            int n = std::max(1, int(std::round((top - bottom) / (masonry ? .075f : .142f))));
            float dz = (top - bottom) / n;
            for (int i = 0; i < n; i++) {
                float z = bottom + dz * i;
                Rng r(key.child("course", i));
                float unit = masonry ? .222f : 3.57f;
                float origin = -half - unit * (masonry ? .5f * (i % 2) : r.uniform());
                segments(holes, -half, half, z, z + dz, [&](float l, float end) {
                    for (float u = origin; u < end; u += unit) {
                        float p = std::max(u, l), q = std::min(u + unit, end);
                        if (q - p < .014f) continue;
                        if (masonry) {
                            // Only the outer arrises are exposed. Return the
                            // bevel into the bed without tessellating hidden backs.
                            float d = r.range(.008f, .012f), t = r.range(-1, 1);
                            float z0 = z + .004f, z1 = z + dz - .004f;
                            p += .0045f;
                            q -= .0045f;
                            Vec3 v[4] = {{p + .003f, d, z0 + .003f},
                                         {p + .003f, d, z1 - .003f},
                                         {q - .003f, d, z1 - .003f},
                                         {q - .003f, d, z0 + .003f}};
                            Vec3 b[4] = {{p, -.002f, z0}, {p, -.002f, z1}, {q, -.002f, z1}, {q, -.002f, z0}};
                            a.face(v[0], v[1], v[2], v[3], face, t);
                            for (int j = 0; j < 4; j++)
                                a.face(b[j], b[(j + 1) % 4], v[(j + 1) % 4], v[j], face, t);
                        } else {
                            float tint = r.range(-.28f, .26f), d = r.range(.028f, .032f);
                            float low = z - .013f, high = z + dz;
                            int pieces = int(std::ceil((q - p) / .107f));
                            for (int j = 0; j < pieces; j++) {
                                float x0 = lerpf(p, q - .0018f, float(j) / pieces),
                                      x1 = lerpf(p, q - .0018f, float(j + 1) / pieces);
                                a.face({x0, d, low + .006f}, {x0, .009f, high}, {x1, .009f, high},
                                       {x1, d, low + .006f}, face, tint);
                            }
                            a.face({p, 0, low}, {p, d, low}, {q, d, low}, {q, 0, low}, face, tint - .55f);
                            a.face({p, d, low}, {p, d, low + .006f}, {q, d, low + .006f}, {q, d, low}, green,
                                   tint);
                            a.face({p, d, low}, {p, 0, low}, {p, 0, high}, {p, .009f, high}, face, tint);
                        }
                    }
                });
            }
        }
        for (size_t i = start; i < a.mesh.positions.size(); i++) {
            auto p = a.mesh.positions[i];
            float u = dot(p - a.xf.transform_point({}), a.xf.transform_vector(X));
            float wash = .56f * std::exp(-11 * std::abs(std::abs(u) - half + .223f));
            for (auto h : holes)
                if (h.z > p.z) {
                    float dist = std::abs(std::abs(u - h.x) - h.w / 2 - .112f);
                    wash += std::exp(-13 * dist - 1.85f * (h.z - p.z));
                }
            auto& t = a.mesh.attrs[i];
            t.drip_factor = saturate(wash * wear * 1.38f);
            t.ao = 1 - .31f * t.drip_factor;
            t.color_jitter -= .65f * t.drip_factor;
            t.sky_exposure = .52f * smoothstep(0, .92f, top - p.z);
        }
        if (foundation) {
            segments(holes, -half, half, .05f, .49f, [&](float l, float r) {
                auto b = a.as(base).shift((l + r) / 2, 0, 0);
                if (skirt) ledge(b, key.child("stone", int((l + half) * 100)), r - l, bottom - .07f, 4);
                b.box({0, .025f, bottom - .043f}, {r - l, .173f, .079f}, concrete, .008f);
            });
        }
        for (float s : {-1.f, 1.f})
            a.box({s * (half - .055f), .026f, (bottom + top) / 2}, {.128f, .086f, top - bottom}, cream,
                  .003f);
        for (size_t i = 0; i < holes.size(); i++) {
            auto h = holes[i];
            auto b = a.shift(h.x, 0, h.z);
            Seed k = key.child("opening", i);
            if (h.lights < 0)
                garageDoor(b.as(overhead), k, h.w, h.h);
            else if (h.lights == 0)
                entrance(b.as(entry), k, h.w, h.h);
            else
                window(b.as(trim), k, h.w, h.h, h.lights,
                       flag("shutters") && !attic && h.left() > -half + .64f && h.right() < half - .64f &&
                           (!i || h.left() - holes[i - 1].right() > 1.14f) &&
                           (i + 1 == holes.size() || holes[i + 1].left() - h.right() > 1.14f));
        }
    }
    void gable(Frame a, Seed key, float half, float z) {
        auto b = a.shift(0, 0, z);
        for (float s : {-1.f, 1.f}) {
            // Sloped closure behind the last sawn course of cedar.
            b.beam({0, -.063f, half * pitch - .153f}, {s * half, -.063f, -.153f}, .141f, .194f, green);
        }
        b.box({0, .027f, -.211f}, {half * 2 + .063f, .152f, .166f}, cream, .005f);
        b.box({0, .066f, -.13f}, {half * 2 + .077f, .126f, .043f}, green, .004f);
        b.box({0, -.059f, -.072f}, {2 * half - .21f, .145f, .146f}, cedar);
        int rows = int(std::ceil(half * pitch / .155f));
        float step = half * pitch / rows;
        for (int i = 0; i < rows; i++) {
            Rng r(key.child("shake", i));
            float extent = half - ((i + 1) * step + .062f) / pitch;
            if (extent < .01f) continue;
            b.box({0, -.072f, (i + .5f) * step}, {extent * 2, .147f, step + .001f}, iron);
            float u = -extent;
            while (u < extent - .008f) {
                float end = std::min(extent, u + r.range(.085f, .214f));
                float low = i * step - r.range(.008f, .022f);
                b.shift((u + end) / 2, .012f, (low + (i + 1) * step) / 2)
                    .local(Mat4::rotation_x(.088f))
                    .box({}, {end - u - .003f, .022f, (i + 1) * step - low}, cedar, 0, r.range(-.91f, .73f));
                u = end;
            }
        }
        float h = clampf(half * pitch * .33f, .25f, .6f);
        auto vent = b.shift(0, .057f, half * pitch * .43f);
        vent.box({}, {.67f, .064f, h}, dark);
        for (float s : {-1.f, 1.f}) {
            vent.box({s * .353f, .038f, 0}, {.068f, .088f, h + .118f}, cream, .004f);
            vent.box({0, .038f, s * (h / 2 + .027f)}, {.743f, .088f, .056f}, cream, .003f);
        }
        for (float u = -h / 2 + .037f; u < h / 2; u += .057f)
            vent.shift(0, .064f, u)
                .local(Mat4::rotation_x(-.62f))
                .box({}, {.645f, .079f, .021f}, green, .002f);
        for (float u : {-.78f * half, 0.f, .78f * half}) {
            float top = (half - std::abs(u)) * pitch - .223f;
            auto brace = b.shift(u, 0, top);
            brace.box({0, .312f, 0}, {.146f, .843f, .174f}, green, .005f);
            brace.box({0, .117f, -.265f}, {.141f, .141f, .571f}, green, .005f);
            brace.beam({0, .116f, -.49f}, {0, .54f, -.047f}, .109f, .121f, green);
            brace.rod({0, .728f, 0}, {0, .745f, 0}, .026f, brass, 8);
        }
    }
    void shell() {
        auto b = frame.as(base);
        b.box({0, 0, (floorZ - .55f) / 2}, {2 * x, 2 * y, floorZ + .55f}, concrete, .009f);
        auto a = frame.as(walls);
        std::vector<Opening> front{{doorX, 1.76f, floorZ, 2.233f, 0}};
        if (garage) {
            float roomW = right - doorX - 1.2f;
            front.push_back({right - roomW / 2 - .21f, std::min(2.85f, roomW - .31f), 1.24f, 1.525f, 3});
        } else
            for (float s : {-1.f, 1.f}) front.push_back({s * x * .55f, 2.15f, 1.24f, 1.525f, 2});
        float start = garage ? gx + wing : -x, mid = (x + start) / 2;
        for (auto& h : front) h.x -= mid;
        wall(a.shift(mid, y, 0), seed.child("veranda"), x - start, floorZ, upper ? 3.39f : plate, front);
        if (upper) {
            std::vector<Opening> upstairs{{x * .624f, 1.87f, 4.09f, 1.43f, 2}};
            if (!garage) upstairs.push_back({-x * .63f, 1.87f, 4.09f, 1.43f, 2});
            upstairs.push_back({garage ? left + .992f : 0, 1.25f, 4.09f, 1.43f, 1});
            wall(a.shift(0, y, 0), seed.child("upstairs"), 2 * x, 3.39f, plate, upstairs, false);
        }
        for (int i = 0; i <= int(upper); i++) {
            float bottom = i ? 3.39f : floorZ, top = !i && upper ? 3.39f : plate, z = i ? 4.03f : 1.24f;
            wall(a.local(at(0, -y, 0) * Mat4::rotation_z(kPi)), seed.child("back", i), 2 * x, bottom, top,
                 {{-x * .63f, 1.91f, z, 1.47f, 2},
                  {0, 1.18f, z + .27f, 1.2f, 1},
                  {x * .63f, 2.09f, z, 1.47f, 2}},
                 !i);
            for (int s : {-1, 1}) {
                auto end = a.local(at(s * x, 0, 0) * Mat4::rotation_z(-s * kHalfPi));
                std::vector<Opening> openings{{s * y * .53f, 1.79f, z, 1.49f, 2}};
                if (!garage || s > 0 || i) openings.push_back({-s * y * .49f, 1.83f, z, 1.49f, 2});
                wall(end, seed.child("end", s + 1).child(i), 2 * y, bottom, top, openings, !i);
                if (!i) gable(end, seed.child("rake", s + 1), y, plate);
            }
        }
        if (!garage) return;
        float head = wingEave + pitch * over;
        auto wingFront = a.shift(gx, y + wingDepth, 0);
        b.box({gx, y + wingDepth / 2, -.248f}, {2 * wing, wingDepth, .604f}, concrete, .006f);
        wall(wingFront, seed.child("carriage"), 2 * wing, .054f, head,
             {{0, wing * 2 - 1.04f, .054f, 2.48f, -1}}, false);
        gable(wingFront, seed.child("carriage_gable"), wing, head);
        for (int s : {-1, 1}) {
            auto flank = a.local(at(gx + s * wing, y + wingDepth / 2, 0) * Mat4::rotation_z(-s * kHalfPi));
            b.local(flank.xf).box({0, -.112f, .26f}, {wingDepth, .222f, .54f}, concrete);
            std::vector<Opening> holes;
            if (s < 0) holes.push_back({0, 1.43f, 1.492f, 1.14f, 2});
            wall(flank, seed.child("return", s + 1), wingDepth, floorZ, head, holes);
        }
    }

    // A strip is bounded by two rakes, a ridge, and a straight lower
    // edge. Clipping stock to that edge cuts both halves of a valley.
    struct Strip {
        float left, right, bottomL, bottomR, top;
        float low(float u) const { return lerpf(bottomL, bottomR, (u - left) / (right - left)); }
    };
    template <class Height>
    void skin(Frame a, Strip s, float lo, float hi, float y0, float y1, Height height, M material, float tint,
              bool lip) {
        lo = std::max(lo, s.left);
        hi = std::min(hi, s.right);
        y1 = std::min(y1, s.top);
        if (hi - lo < .0001f || y1 <= y0) return;
        std::array<Vec3, 6> p;
        int n = 0;
        Vec3 prev{lo, y1, 0};
        for (Vec3 q : {Vec3{lo, y0, 0}, Vec3{hi, y0, 0}, Vec3{hi, y1, 0}, Vec3{lo, y1, 0}}) {
            float d = q.y - s.low(q.x), e = prev.y - s.low(prev.x);
            if ((d < 0) != (e < 0)) p[n++] = lerp(prev, q, e / (e - d));
            if (d >= 0) p[n++] = q;
            prev = q;
        }
        if (n < 3) return;
        Mesh m;
        m.default_material = material;
        m.default_part = a.part;
        for (int i = 0; i < n; ++i) {
            p[i].z = height(p[i].x, p[i].y);
            m.positions.push_back(p[i]);
            if (i >= 2 && length_sq(cross(p[i - 1] - p[0], p[i] - p[0])) > 1e-16f)
                m.indices.insert(m.indices.end(), {0, uint32_t(i - 1), uint32_t(i)});
        }
        if (m.empty()) return;
        a.add(m, tint);
        if (lip)
            for (int i = 0; i < n; i++) {
                auto u = p[i], v = p[(i + 1) % n];
                if (v.x - u.x < .00001f) continue;
                a.face({u.x, u.y, -.002f}, {v.x, v.y, -.002f}, v, u, material, tint - .23f);
            }
    }
    float relief() const { return tile ? .079f : metal ? .044f : .021f; }
    void cover(Frame a, Seed key, Strip s, float slope, bool north = false) {

        a.as(structure).face({s.left, s.bottomL, -.052f}, {s.left, s.top, -.052f}, {s.right, s.top, -.052f},
                             {s.right, s.bottomR, -.052f}, wood);
        skin(a, s, s.left, s.right, 0, s.top, [](float, float) { return -.003f; }, iron, 0, false);
        float module = metal ? .448f : tile ? .237f : .326f;
        int columns = std::max(1, int(std::round((s.right - s.left) / module)));
        float step = (s.right - s.left) / columns;
        float scale = std::sqrt(1 + slope * slope);
        int rows = metal ? 1 : std::max(1, int(std::round(s.top * scale / (tile ? .346f : .144f))));
        float dz = s.top / rows;
        for (int j = 0; j < rows; j++) {
            Seed row = key.child("course", j);
            float shift = metal || tile ? 0 : step * ((j % 2) * .5f + Rng(row).range(.05f, .39f));
            for (int i = 0; i <= columns; ++i) {
                Rng r(row.child("unit", i));
                float l = s.left + i * step - shift, h = l + step;
                float tint = r.range(-.92f, .77f) * (metal ? .29f : 1.f);
                float v0 = dz * j, v1 = v0 + dz;
                if (v1 < std::min(s.low(l), s.low(h))) continue;
                if (metal) {
                    if (i == columns) continue;
                    skin(a, s, l, h, 0, s.top, [](float, float) { return .004f; }, roofing, tint, true);
                    float start = s.low(l), d = s.top - start;
                    if (d > .02f) {
                        a.box({l, start + d / 2, .021f}, {.014f, d, .042f}, roofing, .002f, tint);
                        a.box({l, start + d / 2, .043f}, {.026f, d, .01f}, roofing, .002f, tint);
                    }
                    for (float offset : {.24f, .76f}) {
                        float u = l + offset * step, v = s.low(u);
                        if (s.top > v + .01f)
                            a.box({u, (s.top + v) / 2, .005f}, {.018f, s.top - v, .006f}, roofing, .002f,
                                  tint);
                    }
                } else if (tile) {
                    if (i == columns) continue;
                    float lift = r.range(.054f, .063f);
                    auto barrel = [&](float u, float v) {
                        float f = (u - l) / step;
                        return .007f + lift * std::pow(std::max(0.f, std::sin(kPi * f)), 1.5f) +
                               .014f * (v1 - v) / dz;
                    };
                    for (int k = 0; k < 10; k++)
                        skin(a, s, l + step * k / 10, l + step * (k + 1) / 10, v0, v1 + .024f, barrel,
                             roofing, tint, true);
                } else {
                    float low = v0 + (j ? r.range(-.005f, .003f) : 0.f), lift = r.range(.012f, .017f);
                    auto height = [&](float, float v) { return .004f + (v1 - v) / dz * (lift - .004f); };
                    skin(a, s, l + .002f, h - .002f, low, v1 + .021f, height, roofing, tint, true);
                    if (north && wear > 0) {
                        Vec3 p = a.xf.transform_point({l, low, 0});
                        float damp = wear * (.48f + env.moisture) * (.75f + fbm(p * 1.19f, 3));
                        if (damp > r.range(.43f, 1.08f) && low > std::max(s.low(l), s.low(h)) + .05f &&
                            h < s.right && l > s.left) {
                            for (int k = 0; k < 6; k++) {
                                float u = lerpf(l, h, r.range(.14f, .86f)), v = low + r.range(.009f, .034f);
                                float w = r.range(.009f, .035f);
                                a.box({u, v, height(u, v)}, {w, w * .76f, .009f}, mat_id(B::MossLichen), 0,
                                      r.range(-1, 1));
                            }
                        }
                    }
                }
            }
        }
        if (env.snow_load > 0) {
            auto height = [&](float u, float v) {
                Vec3 p = a.xf.transform_point({u, v, 0});
                float edge = std::min({u - s.left, s.right - u, v - s.low(u), s.top - v});
                float drift =
                    .132f + .11f * fbm(p * 1.74f, 3) + .057f * std::exp(-4.f * std::abs(v - s.low(u)));
                float load = env.snow_load;
                float bank = load * (north ? 1.24f : .91f) * drift;
                return (bank + (tile ? .041f * load : 0.f)) * smoothstep(0, .224f, edge);
            };
            for (float u = s.left; u < s.right; u += .115f)
                for (float v = 0; v < s.top; v += .115f)
                    skin(a, s, u, u + .115f, v, v + .115f, height, frost, 0, false);
        }
    }
    void gutter(Frame a, float lo, float hi) {
        auto b = a.as(rain).shift(0, -.062f, -.073f);
        for (int i = 0; i < 14; i++) {
            float a0 = kPi * (i / 14.f - .5f), a1 = a0 + kPi / 14;
            auto p = [](float u, float f) { return Vec3{u, .079f * std::sin(f), -.079f * std::cos(f)}; };
            b.face(p(lo, a0), p(hi, a0), p(hi, a1), p(lo, a1), bonnet);
        }
        for (float v : {-.079f, .079f}) b.rod({lo, v, 0}, {hi, v, 0}, .008f, bonnet);
        for (float u : {lo, hi}) b.box({u, 0, -.035f}, {.007f, .151f, .071f}, bonnet, .003f);
        for (float u = lo + .19f; u < hi; u += .63f) {
            b.box({u, 0, -.009f}, {.025f, .17f, .008f}, lead);
            b.box({u, .083f, -.029f}, {.027f, .008f, .058f}, lead, .002f);
            b.rod({u, .052f, -.006f}, {u, .052f, .001f}, .008f, zinc, 6);
        }
        // Rolled lap joints with a band of sediment in the trough.
        for (float u = lo + .79f; u < hi - .03f; u += 2.64f) {
            for (int i = 0; i < 14; i++) {
                float angle = kPi * ((i + .5f) / 14 - .5f);
                b.local(Mat4::rotation_x(angle)).box({u, 0, -.079f}, {.037f, .019f, .007f}, lead);
            }
        }
        Vec3 pos = b.xf.transform_point({lo, 0, 0});
        Rng r(seed.child("silt", uint32_t(100 * (20 + pos.x) + 10000 * (20 + pos.y))));
        for (int i = 0; i < int((hi - lo) * wear * 26); i++) {
            float u = r.range(lo + .018f, hi - .018f), v = r.range(-.036f, .036f);
            b.shift(u, v, -.076f + 6.3f * v * v)
                .local(Mat4::rotation_z(r.range(-1, 1)))
                .box({}, {r.range(.013f, .057f), .014f, .007f}, mat_id(B::PineDuffLitter), 0,
                     r.range(-.87f, .35f));
        }
    }
    void downpipe(Frame a, float reach, float z) {
        TubeGraph pipe;
        pipe.name = "Swaged downspout";
        int parent = -1;
        for (auto p : std::array<Vec3, 10>{{{0, reach, z - .152f},
                                            {0, reach, z - .246f},
                                            {0, reach - .04f, z - .306f},
                                            {0, .186f, z - .54f},
                                            {0, .147f, z - .616f},
                                            {0, .147f, z - .75f},
                                            {0, .147f, .414f},
                                            {0, .147f, .284f},
                                            {0, .203f, .214f},
                                            {0, .442f, .133f}}})
            parent = pipe.add_node({a.xf.transform_point(p), .047f, parent, bonnet, rain});
        TubeMeshOptions opt;
        opt.cap_tips = false;
        opt.subdivisions_per_segment = 4;
        frame.add(geom_ops::mesh_tube_graph(pipe, opt, seed.child("spout", out.skeletons.size())));
        out.skeletons.push_back(std::move(pipe));
        a.rod({0, reach, z - .224f}, {0, reach, z - .157f}, .056f, bonnet);
        a.rod({0, reach, z - .149f}, {0, reach, z - .144f}, .039f, dark);
        a.rod({0, .147f, z - .716f}, {0, .147f, z - .687f}, .051f, bonnet);
        for (float h : {.45f, 1.57f, z - .786f}) {
            a.rod({0, .147f, h}, {0, .147f, h + .038f}, .052f, lead);
            a.box({0, .067f, h + .019f}, {.141f, .134f, .038f}, bonnet, .003f);
        }
        a.box({0, .55f, .029f}, {.339f, .69f, .081f}, concrete, .015f);
    }
    void eaves(Frame a, float lo, float hi) {
        if (hi - lo < .045f) return;
        float mid = (lo + hi) / 2, len = hi - lo;
        a.box({mid, .037f, -.098f}, {len, .051f, .188f}, cream, .004f);
        a.box({mid, .008f, -.024f}, {len, .026f, .051f}, lead, .002f);
        for (int j = 0; j < 6; j++)
            a.box({mid, .112f + j * .116f, -.062f}, {len, .114f, .022f}, cedar, .002f, j * .109f - .27f);
        int n = std::max(1, int(std::round(len / .486f)));
        for (int i = 0; i < n; i++) {
            float u = lo + (i + .5f) * len / n;
            a.box({u, .468f, -.183f}, {.096f, .826f, .221f}, green, .005f);
            a.box({u, .203f, -.314f}, {.103f, .294f, .052f}, green, .004f);
            a.rod({u, .057f, -.243f}, {u, .047f, -.243f}, .014f, brass, 8);
        }
        gutter(a, lo, hi);
    }
    void rake(Frame a, float u, float d) {
        a.box({u, d / 2, -.126f}, {.073f, d + .066f, .251f}, cream, .006f);
        a.box({u, d / 2, -.198f}, {.092f, d + .069f, .049f}, green, .003f);
        a.box({u, d / 2, .006f}, {.104f, d + .075f, .041f}, lead, .002f);
    }
    void cap(Frame a, float lo, float hi, float d) {
        int n = std::max(1, int(std::ceil((hi - lo) / (metal ? 1.86f : .273f))));
        float step = (hi - lo) / n;
        for (int i = 0; i < n; i++) {
            float u = lo + (i + .5f) * step;
            if (tile)
                a.rod({u - step / 2, d, .057f}, {u + step / 2 + .013f, d, .057f}, .121f, roofing, 16);
            else
                a.shift(u, d - .085f, metal ? .055f : .027f)
                    .local(Mat4::rotation_y(metal ? .002f : .023f))
                    .box({}, {step + .015f, .188f, .023f}, roofing, .003f, .31f * std::sin(i * 27.f));
        }
    }
    Frame slope(Vec3 origin, Vec3 along, Vec3 up, float gradient) {
        return frame.as(structure).local(Mat4::from_basis(along, up + Z * gradient, Z, origin));
    }
    void shedDormer(float v0, float v1) {
        float lo = center - dormerHalf, hi = center + dormerHalf;
        float z0 = eave + v0 * pitch, z1 = eave + v1 * pitch, height = std::min(1.76f, (z1 - z0) * .84f);
        float gradient = (z1 - z0 - height) / (v1 - v0);
        float y0 = run - v0;
        auto front = frame.as(walls).shift(center, y0, 0);
        wall(front, seed.child("dormer"), 2 * dormerHalf, z0 - .026f, z0 + height - .061f,
             {{0, 2 * dormerHalf - .69f, z0 + .246f, height - .581f, 4}}, false, true);
        for (int s : {-1, 1}) {
            auto side = frame.as(walls).local(at(center + s * dormerHalf, y0, z0) *
                                              Mat4::from_basis(-Y, s * X, Z, {}));
            for (float u = 0; u < v1 - v0; u += .143f) {
                float end = std::min(v1 - v0, u + .143f);
                side.face({u, 0, u * pitch - .06f}, {u, 0, height + gradient * u},
                          {end, 0, height + gradient * end}, {end, 0, pitch * end - .06f}, cedar,
                          std::sin(u * 56) * .38f);
                side.beam({u, .01f, u * pitch + .024f}, {end, .01f, end * pitch + .024f}, .136f, .121f, lead);
            }
        }
        float length = v1 - v0 + .438f;
        auto top = slope({0, y0 + .438f, z0 + height - .438f * gradient}, X, -Y, gradient);
        cover(top.as(roof), seed.child("dormer_cap"), {lo - .37f, hi + .37f, 0, 0, length}, gradient, true);
        eaves(top, lo - .37f, hi + .37f);
        for (float u : {lo - .37f, hi + .37f}) rake(top, u, length);
        top.box({center, length - .025f, relief()}, {hi - lo + .88f, .232f, .042f}, lead, .003f);
    }
    void roofs() {
        float end = x + over, v0 = over + .22f, v1 = run - .29f;
        for (int s : {-1, 1}) {
            auto main = slope({0, s * run, eave}, X, -s * Y, pitch);
            Seed key = seed.child("roof", s + 1);
            bool cross = garage && !upper && s > 0;
            float start = cross ? gx + gw : -end;
            if (cross) {
                cover(main.as(roof), key.child("west"), {-end, gx, 0, gw, run}, pitch, true);
                cover(main.as(roof), key.child("east"), {gx, start, gw, 0, run}, pitch, true);
            }
            if (dormer && s > 0) {
                float l = center - dormerHalf, r = center + dormerHalf;
                cover(main.as(roof), key.child("left"), {start, l, 0, 0, run}, pitch, true);
                cover(main.as(roof), key.child("right"), {r, end, 0, 0, run}, pitch, true);
                cover(main.as(roof), key.child("sill"), {l, r, 0, 0, v0}, pitch, true);
                cover(main.as(roof), key.child("head"), {l, r, v1, v1, run}, pitch, true);
                shedDormer(v0, v1);
            } else
                cover(main.as(roof), key, {start, end, 0, 0, run}, pitch, s > 0);
            eaves(main, start, end);
            for (float u : {-end, end}) rake(main, u, run);
            if (!tile || s == 1) cap(main.as(roof), -end - .048f, end + .048f, run);
            if (s < 0 || !porch || upper)
                for (int side : {-1, 1}) {
                    if (s > 0 && garage && side < 0) continue;
                    downpipe(frame.as(rain).local(at(side * (x - .196f), s * y, 0) *
                                                  Mat4::scale({1, float(s), 1})),
                             over + .062f, eave);
                }
            if (!garage) continue;
            auto wingRoof = slope({gx + s * gw, y + wingDepth + over, wingEave}, -Y, -s * X, pitch);
            float length = wingDepth + (upper ? over : 0);
            auto b = wingRoof.as(roof);
            cover(b, key.child("wing"), {0, length, 0, 0, gw}, pitch);
            if (!upper) {
                cover(b, key.child("valley"), {length, length + gw, 0, gw, gw}, pitch);
                b.beam({length, 0, relief()}, {length + gw, gw, relief()}, .245f, .019f, lead);
                b.rod({length, 0, relief() + .016f}, {length + gw, gw, relief() + .016f}, .014f, bonnet);
                length += gw;
            } else
                b.box({length - .038f, gw / 2, relief()}, {.108f, gw, .117f}, lead, .006f);
            if (!tile || s == 1) cap(b, -.057f, length, gw);
            eaves(wingRoof, 0, upper ? length : wingDepth);
            rake(wingRoof, 0, gw);
            downpipe(frame.as(rain).local(
                         Mat4::from_basis(Y, s * X, Z, {gx + s * wing, y + wingDepth - .226f, 0})),
                     over + .062f, wingEave);
        }
    }

    void fixtures() {
        float cx = x * .684f, cy = -y * .22f, foot = ridge + pitch * cy;
        auto a = frame.as(stack).shift(cx, cy, foot);
        float capZ = ridge - foot + .693f;
        int courses = int(std::ceil((capZ + .45f) / .075f));
        for (int i = 0; i < courses; i++) {
            Rng r(seed.child("clinker", i));
            float u = .448f + .024f * std::max(0, 4 - i), v = u - .111f, z = capZ - (i + .5f) * .075f;
            a.box({0, 0, z}, {2 * u - .018f, 2 * v - .018f, .075f}, mortar);
            for (float s : {-1.f, 1.f})
                for (int axis = 0; axis < 2; axis++) {
                    auto b = a.local(Mat4::rotation_z(axis * kHalfPi));
                    float half = axis ? v : u, depth = axis ? u : v;
                    bool header = (i + axis) % 2;
                    if (header) half -= .112f;
                    int count = 4 - axis - int(header);
                    for (int j = 0; j < count; j++)
                        b.box({half * ((2 * j + 1.f) / count - 1), s * (depth - .055f), z},
                              {2 * half / count - .009f, .11f, .066f}, brick, .003f, r.range(-1, 1));
                }
        }
        auto flashing = a.local(Mat4::from_basis(X, Y + pitch * Z, Z, {}));
        flashing.box({0, 0, relief()}, {1.215f, .97f, .035f}, lead, .003f);
        flashing.box({0, 0, .133f}, {.937f, .716f, .248f}, lead, .006f);
        flashing.box({0, 0, .239f}, {.965f, .743f, .045f}, bonnet, .004f);
        a.box({0, 0, capZ + .061f}, {1.196f, .976f, .129f}, concrete, .017f);
        for (float s : {-1.f, 1.f}) {
            auto flue = a.shift(s * .231f, 0, capZ + .12f);
            flue.add(geom_ops::make_hollow_cylinder(.12f, .153f, .256f, 24, 1, brick, stack));
            flue.shift(0, 0, .211f)
                .add(geom_ops::make_hollow_cylinder(.121f, .171f, .054f, 24, 1, brick, stack));
            flue.rod({}, {0, 0, .024f}, .124f, dark, 20);
        }
        for (float u : {-.73f, -.48f}) {
            float v = -y * .26f;
            auto vent = frame.as(stack).shift(u * x, v, ridge + v * pitch);
            vent.local(Mat4::from_basis(X, Y + pitch * Z, Z, {}))
                .box({0, 0, relief()}, {.44f, .51f, .037f}, lead, .003f);
            vent.rod({0, 0, -.097f}, {0, 0, .309f}, .102f, bonnet, 18);
            vent.shift(0, 0, .276f).add(geom_ops::make_cylinder(.171f, .082f, .09f, 16, 1, lead, stack));
        }
        if (!flag("solar")) return;
        auto rack = frame.as(pv).local(
            Mat4::from_basis(X, normalize(Y + pitch * Z), normalize(Z - pitch * Y), {0, -run, eave}));
        int n = int((2 * x - .9f) / 1.073f);
        for (int i = 0; i < n; i++) {
            auto module = rack.shift((i + .5f - n * .5f) * 1.073f, 1.513f, .172f);
            for (float t : {-.56f, .56f}) module.box({0, t, -.096f}, {1.075f, .045f, .17f}, lead);
            module.box({}, {1.055f, 1.787f, .055f}, zinc, .002f);
            for (int j = 0; j < 6; j++)
                for (int k = 0; k < 10; k++)
                    module.box({(j - 2.5f) * .17f, (k - 4.5f) * .175f, .029f}, {.168f, .173f, .009f},
                               id("solar_panel"));
        }
    }
    void veranda() {
        float deck = porch ? porchDepth : .613f, z = .509f;
        auto landing = frame.as(portico).shift(doorX, y, 0);
        for (int i = 0; i < 2; i++) {
            float h = z - (i + 1) * .154f;
            landing.box({0, deck + .166f + .331f * i, h / 2 - .11f}, {1.94f + i * .104f, .34f, h + .22f},
                        concrete, .011f);
            landing.box({0, deck + .183f + .331f * i, h - .018f}, {2.01f + i * .104f, .364f, .052f}, wood,
                        .007f);
        }
        if (!porch) {
            landing.box({0, deck / 2, z / 2 - .12f}, {2.12f, deck, z + .24f}, concrete, .009f);
            return;
        }
        auto a = frame.as(portico).shift(0, y, 0);
        a.box({center, deck / 2, .087f}, {span - .37f, deck, .71f}, concrete, .01f);
        a.box({center, deck, .365f}, {span - .342f, .089f, .193f}, green, .004f);
        for (int i = 0; i < 16; i++) {
            Rng r(seed.child("floorboard", i));
            float v = (i + .5f) * deck / 16;
            a.box({center, v, z - .033f}, {span - .293f, deck / 16 - .003f, .068f}, cedar, .004f,
                  r.range(-.52f, .56f));
            for (float u = left + .28f; u < right - .22f; u += .602f)
                a.rod({u, v, z}, {u, v, z + .003f}, .0045f, iron, 6);
        }
        float beam = 2.966f, postY = deck - .216f;
        float outer = deck + .524f, slopeP = std::min(.231f, (eave - 3.342f) / (outer - over));
        auto ceiling = slope({0, y + outer, 3.232f}, X, -Y, slopeP);
        cover(ceiling.as(roof), seed.child("canopy"), {left, right, 0, 0, outer}, slopeP, true);
        eaves(ceiling, left, right);
        for (float u : {left, right}) rake(ceiling, u, outer);
        ceiling.box({center, outer - .055f, relief()}, {span, .122f, .141f}, lead, .004f);
        for (int i = 0; i < 19; i++)
            a.box({center, (i + .5f) * .105f, 3.141f}, {span - .58f, .103f, .034f}, cedar, .002f,
                  std::sin(i * 47.f) * .28f);
        a.box({center, postY, beam + .08f}, {span - .46f, .249f, .295f}, cream, .006f);
        a.box({center, postY + .042f, beam + .194f}, {span - .33f, .275f, .066f}, green, .004f);
        a.box({center, postY + .067f, beam - .055f}, {span - .372f, .161f, .056f}, cream, .004f);
        for (float u : {left + .46f, right - .46f})
            a.box({u, postY / 2, beam + .108f}, {.22f, postY, .26f}, cream, .005f);
        std::vector<float> posts{left + .47f, doorX + 1.159f, right - .47f};
        if (!garage) posts.insert(posts.begin() + 1, doorX - 1.159f);
        for (size_t i = 0; i < posts.size(); i++) {
            float u = posts[i];
            auto b = a.shift(u, postY, 0);
            b.box({0, 0, .519f}, {.515f, .515f, 1.46f}, mortar);
            for (int k = 0; k < 4; k++)
                ledge(b.as(base).local(Mat4::rotation_z(k * kHalfPi)).shift(0, .241f, 0),
                      seed.child("pedestal", i).child(k), .578f, 1.23f, 9);
            b.box({0, 0, 1.27f}, {.723f, .723f, .101f}, concrete, .013f);
            b.box({0, 0, 1.347f}, {.554f, .554f, .069f}, green, .005f);
            b.box({0, 0, 1.397f}, {.487f, .487f, .053f}, cream, .006f);
            auto post = geom_ops::make_beveled_box({.221f, .221f, .734f}, .007f, cream, portico);
            for (auto& p : post.positions) {
                float taper = lerpf(1, .58f, (p.z + .734f) / 1.468f);
                p.x *= taper;
                p.y *= taper;
            }
            geom_ops::compute_normals(post);
            b.shift(0, 0, 2.15f).add(post);
            b.box({0, 0, 2.776f}, {.328f, .328f, .052f}, cream, .006f);
            b.box({0, 0, 2.824f}, {.386f, .386f, .054f}, green, .005f);
            b.box({0, 0, 2.887f}, {.47f, .47f, .081f}, cream, .005f);
            if (i == 0 || std::abs((u + posts[i - 1]) / 2 - doorX) < .23f) continue;
            float width = u - posts[i - 1] - .546f;
            auto rail = a.shift((u + posts[i - 1]) / 2, postY, 0);
            for (float h : {.661f, 1.145f}) rail.box({0, 0, h}, {width, .113f, .081f}, cream, .004f);
            rail.box({0, 0, 1.201f}, {width, .164f, .045f}, green, .006f);
            int n = int(width / .136f);
            for (int j = 0; j < n; j++)
                rail.box({width * ((j + .5f) / n - .5f), 0, .903f}, {.051f, .057f, .451f}, cream, .003f);
        }
        auto mat = landing.shift(0, .398f, z + .014f);
        mat.box({}, {.924f, .561f, .023f}, iron, .007f);
        for (int j = -11; j <= 11; j++)
            mat.box({0, j * .021f, .016f}, {.858f, .02f, .009f}, mat_id(B::PineDuffLitter));
        downpipe(a.as(rain).shift(right - .211f, postY + .138f, 0), outer - postY - .076f, 3.232f);
    }

    uint32_t sprig(Seed key, bool bloom) {
        Prototype p;
        p.name = bloom ? "Azalea flowers" : "Evergreen spray";
        auto& branch = p.curves.emplace_back();
        branch.part = shrub;
        branch.material = wood;
        branch.type = CurveSet::CurveType::RoundBSpline;
        auto& leaves = p.meshes.emplace_back();
        leaves.default_part = shrub;
        Frame f{leaves, shrub};
        for (int j = 0; j < 5; j++) {
            Rng r(key.child("bud", j));
            Vec3 start = Z * (j * .019f),
                 tip = radial(j * 2.4f) * (j ? .107f : 0.f) + Z * r.range(.157f, .24f);
            branch.add_strand({{}, start + Z * .017f, lerp(start, tip, .52f), tip},
                              {.004f, .003f, .002f, .0008f});
            for (int k = 0; k < 15; k++) {
                Vec3 root = lerp(start, tip, .19f + k * .056f), dir = radial(k * 2.4f + j);
                Vec3 half = cross(dir, Z) * r.range(.011f, .021f);
                Vec3 end = root + dir * r.range(.048f, .082f) + Z * r.range(-.026f, .052f);
                Vec3 q = lerp(root, end, .54f) + Z * .016f;
                M mat = r.chance(.45f) ? mat_id(B::PonderosaNeedleLive) : id("turfgrass");
                float tint = r.range(-.89f, .37f) + k * .032f;
                for (float s : {-1.f, 1.f})
                    f.face(root, lerp(root, q, .77f) + s * half - Z * .006f,
                           lerp(q, end, .38f) + s * half - Z * .007f, end, mat, tint);
            }
            if (bloom && j % 2 == 0) {
                for (int i = 0; i < 6; i++) {
                    Vec3 d = radial(i * kPi / 3) * .032f, v = cross(Z, d) * .45f;
                    f.face(tip, tip + d * .59f - v + Z * .015f, tip + d + Z * .011f,
                           tip + d * .59f + v + Z * .015f, flower, r.range(-.2f, .67f));
                }
                f.rod(tip, tip + Z * .019f, .005f, brass, 5);
            }
        }
        return out.add_prototype(std::move(p));
    }
    uint32_t bush(Seed key, uint32_t leaf, uint32_t flowers, bool flowering) {
        Prototype p;
        p.name = flowering ? "Azalea" : "Evergreen";
        auto& stems = p.curves.emplace_back();
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.part = shrub;
        stems.material = wood;
        p.sub_instances.resize(2);
        p.sub_instances[0].prototype_index = leaf;
        p.sub_instances[1].prototype_index = flowers;
        for (int i = 0; i < 147; i++) {
            Rng r(key.child("shoot", i));
            float t = r.range(-.46f, 1.f);
            Vec3 dir = radial(i * 2.4f) * std::sqrt(1 - t * t) + Z * t;
            Vec3 tip = Z * .347f + dir * r.range(.158f, .434f);
            stems.add_strand({-Z * .021f, Z * .176f, tip * .71f, tip}, {.011f, .007f, .003f, .0019f});
            auto f = Basis::from_normal(dir + Z * .48f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.56f, 1.24f)) * (.81f + .22f * t);
            st.instance_id = uint32_t(key.child("shoot", i).value);
            bool bud = flowering && r.chance(.32f) && t > .02f && env.season > .21f && env.season < .72f &&
                       env.snow_load < .1f;
            p.sub_instances[bud].add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, tip) *
                                         Mat4::scale(r.range(.73f, 1.16f)),
                                     st);
        }
        return out.add_prototype(std::move(p));
    }
    uint32_t tuft(Seed key, bool lawn) {
        Prototype p;
        p.name = lawn ? "Mown fescue" : "Sedge";
        p.curves.resize(2);
        for (int j = 0; j < 2; j++) {
            p.curves[j].part = grass;
            p.curves[j].material = j ? mat_id(B::DryGrass) : id("turfgrass");
        }
        int count = lawn ? 159 : 123;
        for (int i = 0; i < count; i++) {
            Rng r(key.child("blade", i));
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * (lawn ? .206f : .073f) - Z * .011f;
            float height = lawn ? r.range(.047f, .106f) : r.range(.146f, .413f);
            Vec3 bow = (radial(i * 2.4f) + X * .21f) * height * r.range(.19f, .87f);
            float width = r.range(.0013f, .0031f);
            p.curves[r.chance(lawn ? .064f : .18f)].add_strand(
                {root, root + Z * height * .58f + bow * .18f, root + Z * height * .87f + bow * .68f,
                 root + Z * height * r.range(.63f, 1.09f) + bow},
                {width, .96f * width, .64f * width, .00012f}, r.range(-.87f, .81f));
        }
        return out.add_prototype(std::move(p));
    }
    // Multi-stem serviceberries frame the ends of the foundation bed.
    // A fan of laterals shares the same terminal sprays as the understory.
    void serviceberry(Seed key, Vec3 origin, float scale, uint32_t foliage) {
        CurveSet stems;
        stems.name = "Serviceberry stems";
        stems.type = CurveSet::CurveType::RoundBSpline;
        stems.material = mat_id(B::PonderosaBarkOuter);
        stems.part = shrub;
        InstanceGroup shoots;
        shoots.prototype_index = foliage;
        auto point = [&](Vec3 p) { return origin + p * scale; };
        for (int i = 0; i < 7; i++) {
            Seed trunk = key.child("stem", i);
            Rng r(trunk);
            Vec3 axis = radial(i * 2.4f);
            float h = r.range(2.65f, 4.5f);
            Vec3 start = axis * .13f, middle = axis * r.range(.29f, .78f) + Z * (h * .37f);
            Vec3 top = axis * r.range(.62f, 1.23f) + Z * h;
            // Leader growth bends into the sky opening beyond the eaves.
            float side = origin.x < 0 ? -1.f : 1.f;
            top.x = side * std::max(.22f, side * top.x + .58f);
            stems.add_strand({point(start - Z * .18f), point(start + Z * .39f), point(middle), point(top)},
                             {.063f * scale, .057f * scale, .036f * scale, .009f * scale});
            for (int j = 0; j < 14; j++) {
                Seed branch = trunk.child("branch", j);
                Rng b(branch);
                float t = (j + b.uniform()) / 14;
                Vec3 fork = lerp(middle, top, t), dir = radial(j * 2.4f + i);
                Vec3 end = fork + dir * b.range(.38f, .99f) * (1 - .57f * t) + Z * b.range(.18f, .56f);
                end.x = side * std::max(-.13f, side * end.x);
                Vec3 bend = lerp(fork, end, .52f) - Z * .093f;
                stems.add_strand({point(fork), point(bend), point(end)},
                                 {.017f * scale, .011f * scale, .003f});
                for (int k = 0; k < 12; k++) {
                    Rng bud(branch.child("leaf", k));
                    Vec3 tip = lerp(bend, end, bud.range(.09f, 1.04f));
                    Vec3 shoot = normalize(dir * .41f + radial(k * 2.4f) + Z * bud.range(-.2f, 1.38f));
                    Basis basis = Basis::from_normal(shoot);
                    InstanceState state;
                    state.tint_scale = Vec3{.81f, 1.25f, .69f} * bud.range(.58f, 1.34f);
                    if (bud.uniform() > env.burn_severity * .93f)
                        shoots.add(
                            Mat4::from_basis(basis.tangent, basis.bitangent, basis.normal, point(tip)) *
                                Mat4::scale(scale * bud.range(.97f, 1.64f)),
                            state);
                }
            }
        }
        out.curves.push_back(std::move(stems));
        out.instances.push_back(std::move(shoots));
    }
    void garden() {
        auto path = frame.as(paving);
        float front = y + (porch ? porchDepth : .613f), far = y + 8.55f;
        CutoutVolume pad;
        pad.half_extents = {x + 2.21f, y + 2.15f, 1};
        pad.blend_width = 2.9f;
        out.cutouts.push_back(pad);
        pad.center = {0, y + 4.43f, 0};
        pad.half_extents = {x + 2.14f, 6.374f, 1};
        out.cutouts.push_back(pad);
        auto slabs = [&](float u, float v, float width, int cols, int rows) {
            float dy = (far - v) / rows, dx = width / cols;
            path.box({u, (v + far) / 2, -.048f}, {width - .04f, far - v - .03f, .152f}, iron);
            for (int j = 0; j < rows; j++)
                for (int i = 0; i < cols; i++) {
                    Rng r(seed.child("slab", j).child(i));
                    path.box({u + (i + .5f - cols * .5f) * dx, v + (j + .5f) * dy, -.072f},
                             {dx - .015f, dy - .015f, .234f}, drive, .006f, r.range(-.29f, .26f));
                }
        };
        slabs(doorX, front + .656f, 1.538f, 1, 5);
        if (garage) slabs(gx, y + wingDepth, 2 * wing - .331f, 2, 3);
        float pavement = x + 1.57f;
        int scores = int(std::ceil(pavement * 2 / 1.57f));
        for (int i = 0; i < scores; i++)
            path.box({pavement * ((2 * i + 1.f) / scores - 1), far + .642f, -.072f},
                     {2 * pavement / scores - .009f, 1.276f, .234f}, drive, .005f,
                     .177f * std::sin(i * 45.f));
        uint32_t leaves = sprig(seed.child("leaves"), false), blossoms = sprig(seed.child("florets"), true);
        serviceberry(seed.child("east_tree"), {x + 1.64f, -y + .75f, 0}, 1.07f, leaves);
        serviceberry(seed.child("west_tree"), {-x - 1.64f, y - .79f, 0}, 1.16f, leaves);
        std::array<InstanceGroup, 4> plants;
        for (int i = 0; i < 4; i++)
            plants[i].prototype_index = bush(seed.child("shrub", i), leaves, blossoms, i % 2);
        InstanceGroup sedge, lawn, chips;
        sedge.prototype_index = tuft(seed.child("sedge"), false);
        lawn.prototype_index = tuft(seed.child("lawn"), true);
        Prototype litter;
        litter.name = "Bark mulch";
        auto& bits = litter.meshes.emplace_back();
        Frame f{bits, mulch};
        for (int i = 0; i < 42; i++) {
            Rng r(seed.child("bark", i));
            Vec2 d = r.disk() * .165f;
            f.local(at(d.x, d.y, r.range(-.014f, .017f)) * Mat4::rotation_z(r.uniform() * kPi) *
                    Mat4::rotation_x(r.range(-.48f, .48f)))
                .box({}, {r.range(.034f, .116f), r.range(.015f, .044f), .017f},
                     mat_id(B::PonderosaBarkFissure), 0, r.range(-1, 1));
        }
        chips.prototype_index = out.add_prototype(std::move(litter));
        auto bed = [&](Seed key, Mat4 xf, float length, float width, float size) {
            if (length < .27f) return;
            frame.as(mulch).local(xf).box({length / 2, width / 2, -.083f}, {length, width, .225f},
                                          id("forest_duff"), .023f);
            for (int i = 0; i < int(length * width * 25); i++) {
                Rng r(key.child("mulch", i));
                float u = r.range(0, length), v = r.range(.02f, width);
                chips.add(xf * at(u, v, .031f) * Mat4::rotation_z(r.uniform() * kPi));
                if (r.chance(.26f))
                    sedge.add(xf * at(u, v, .028f) * Mat4::rotation_z(r.uniform() * kTwoPi) *
                              Mat4::scale(r.range(.38f, .99f)));
            }
            int n = std::max(1, int(length / (size * .875f)));
            for (int i = 0; i < n; i++) {
                Rng r(key.child("plant", i));
                float scale = size * r.range(.75f, 1.14f);
                float h = scale * r.range(.69f, 1.42f) * (1 - .76f * env.burn_severity);
                InstanceState state;
                state.tint_scale = {r.range(.42f, 1.08f), r.range(.93f, 1.48f), r.range(.61f, 1.04f)};
                plants[r.range_int(0, 3)].add(
                    xf * at((i + .5f) * length / n, r.range(.41f, .64f) * width, .018f) *
                        Mat4::rotation_z(i * 2.4f) * Mat4::scale({scale, scale, h}),
                    state);
            }
        };
        for (int s : {-1, 1}) {
            float dx = s > 0 ? x - doorX - 1.02f : doorX - (garage ? gx + wing : -x) - 1.02f;
            bed(seed.child("entry_bed", s + 1), Mat4::from_basis(s * X, Y, Z, {doorX + s * 1.04f, front, 0}),
                dx, 1.21f, .888f);
            float len = 2 * y + (s < 0 && garage ? wingDepth : front - y + .38f);
            bed(seed.child("side_bed", s + 1), Mat4::from_basis(Y, s * X, Z, {s * x, -y, 0}), len, 1.34f,
                1.17f);
        }
        bed(seed.child("rear_bed"), Mat4::from_basis(X, -Y, Z, {-x, -y, 0}), 2 * x, .94f, .777f);
        if (garage)
            bed(seed.child("wing_bed"), at(gx + wing - .091f, y + wingDepth, 0), doorX - gx - wing - .86f,
                1.107f, .669f);
        for (int i = 0; i < 9; i++) {
            RockOptions o;
            o.subdivisions = 2;
            o.part = paving;
            auto stone = geom_ops::make_displaced_rock(seed.child("step", i), {.352f, .238f, .103f}, o);
            for (auto& p : stone.positions) p.z = std::min(p.z, .051f + .006f * gradient_noise(p * 24));
            geom_ops::compute_normals(stone);
            path.shift(x + 1.715f + .068f * std::sin(3 * i), y + 2.31f - .575f * i, 0).add(stone);
        }
        // Use the same graded field as the terrain pass. Sparse peripheral
        // tufts blend into the uncut grass beyond the apron.
        out.terrain_hint.relief_amplitude = 0;
        out.terrain_hint.slope_deg = .63f;
        for (int i = 0; i < int((2 * x + 11.f) * (17.f + 2 * y) * 21); i++) {
            Rng r(seed.child("sod", i));
            float u = r.range(-x - 5.5f, x + 5.5f), v = r.range(-y - 2.2f, far + 6.25f);
            float edge = std::min(x + 5.5f - std::abs(u), far + 6.25f - v);
            if (r.uniform() > smoothstep(0, 3.03f, edge)) continue;
            if (v < front + 1.077f && std::abs(u) < x + 1.14f) continue;
            if (v >= far - .067f && v <= far + 1.37f && std::abs(u) < pavement + .058f) continue;
            if (v < far + .076f && (std::abs(u - doorX) < .85f ||
                                    (garage && (std::abs(u - gx) < wing - .09f ||
                                                (v < y + wingDepth + 1.04f && u < doorX && u > -x - 1.26f)))))
                continue;
            if (std::abs(u - x - 1.71f) < .33f && v > y - 2.45f && v < y + 2.55f) continue;
            float h = r.range(.68f, 1.19f) + .51f * gradient_noise({u, v, 0});
            float z = geom_ops::sample_terrain_height(u, v, out.terrain_hint, out.cutouts, seed);
            InstanceState st;
            st.tint_scale = {.73f, 1.21f, .86f};
            lawn.add(at(u, v, z) * Mat4::rotation_z(r.uniform() * kTwoPi) * Mat4::scale({1.27f, 1.27f, h}),
                     st);
        }
        if (porch) {
            for (int s : {-1, 1}) {
                auto pot = frame.as(portico).shift(doorX + s * .966f, y + .453f, .51f);
                pot.add(geom_ops::make_cylinder(.152f, .207f, .326f, 32, 1, brick, portico));
                pot.rod({0, 0, .28f}, {0, 0, .35f}, .224f, brick, 32);
                pot.rod({0, 0, .349f}, {0, 0, .356f}, .191f, mat_id(B::DampSoil), 32);
                pot.rod({0, 0, .007f}, {0, 0, .034f}, .17f, brick, 32);
                plants[1].add(pot.xf * at(0, 0, .345f) * Mat4::rotation_z(2.617f * s) * Mat4::scale(.43f));
            }
        }
        for (auto& g : plants) out.instances.push_back(std::move(g));
        for (auto* g : {&lawn, &sedge, &chips}) out.instances.push_back(std::move(*g));
        auto& terrain = out.terrain_hint;
        terrain.ground_material = mat_id(B::MossLichen);
        terrain.accent_material = mat_id(B::SierraSoil);
        terrain.patch_radius = 46;
        terrain.accent_radius = 14;
        terrain.grass_density = 2.6f;
        terrain.preferred_target_z = 2.81f;
    }
    void build() {
        stoneTypes();
        shell();
        roofs();
        fixtures();
        veranda();
        garden();
        for (auto& g : rocks)
            if (g.count()) out.instances.push_back(std::move(g));
        auto& m = frame.mesh;
        m.name = "Craftsman bungalow";
        for (size_t i = 0; i < m.positions.size(); i++) {
            auto& t = m.attrs[i];
            Vec3 p = m.positions[i];
            t.height_above_ground = p.z;
            float splash = 1 - smoothstep(0, .68f, p.z);
            t.moisture = env.moisture * (.034f + .52f * splash + .29f * t.drip_factor);
            t.wear = wear * (.07f + .4f * splash + .41f * t.drip_factor);
            if (p.z < plate && std::abs(p.x) < x && std::abs(p.y) < y) t.sky_exposure *= .15f;
            if (porch && p.z < 3.19f && p.y > y && p.y < y + porchDepth && p.x > left && p.x < right)
                t.sky_exposure *= .16f;
        }
        // The shader uses spatial microdetail. It derives a tangent from the
        // face normal when no UV parameterization is needed.
        m.tangents.clear();
        m.uvs.clear();
        m.tangents.shrink_to_fit();
        m.uvs.shrink_to_fit();
        m.positions.shrink_to_fit();
        m.normals.shrink_to_fit();
        m.attrs.shrink_to_fit();
        m.indices.shrink_to_fit();
        m.face_parts.shrink_to_fit();
        m.face_materials.shrink_to_fit();
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "suburban_craftsman";
    asset.category = "building";
    static const KnowledgeLibrary catalog;
    catalog.register_materials(asset.custom_materials);
    if (!asset.custom_materials.find_by_name("wood_lap_siding_sage")) return false;
    House{asset, seed, env, params}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET(
    "suburban_craftsman", "building",
    "Craftsman bungalow with a stone-pier veranda, divided lights, shed dormer and carriage wing", generate)
