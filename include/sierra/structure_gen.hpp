#pragma once

// Shared generation core for houses, shacks, tents and other small structures.
//
//   bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
//       auto p = StructureParams::from_asset_params(in, {.width = 4.6f, .depth = 3.6f, .roof_type = RoofType::Shed,
//           .wall_material = "corrugated_metal", .roof_material = "corrugated_metal", .roof_weights = .6f},
//           {.width = {3, 8}, .depth = {2.6f, 7}});
//       StructureKit kit(out, p, seed, env);
//       auto roof = RoofSpec::from(p);
//       add_foundation_skirt(kit, {{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}}, p.foundation_height);
//       for (auto side : kWallSides) {
//           Opening holes[] = {window_opening(0, 1.1f, {.width = .9f, .height = 1})};
//           add_wall(kit, wall_frame(kit.group("Walls", kit.parts.wall), roof, side), seed.child("wall", int(side)),
//                    roof_wall_area(roof, side, p.foundation_height), {}, holes);
//       }
//       auto covering = kit.group("Roof", kit.parts.roof);
//       auto surface = add_roof_envelope(kit, covering, roof, seed.child("roof"));
//       scatter_roof_clutter(kit, covering, surface, seed.child("clutter"));
//       add_feathered_apron(kit, {{-p.width / 2, -p.depth / 2}, {p.width / 2, p.depth / 2}});
//       return kit.finish(2400);
//   }
//
// Axes. The site frame is the asset frame: Z up, metres, grade at z = 0, street toward +Y, ridge along X.
// A surface frame (`facing`, `slope`) is seen from outside: X runs right, Y runs up the surface, Z points outward.
// Windows, doors, claddings and roof coverings are all authored in surface frames.

#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <array>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace sierra::structgen {

enum class RoofType : uint8_t { Gable, Hip, Gambrel, Shed, Flat, Parapet, Mansard, Arched, Conical, Tent };
RoofType parse_roof_type(std::string_view name); // throws std::invalid_argument
std::string_view roof_type_name(RoofType type);

// Spelled in lower case with underscores, such as side_hung.
enum class DoorKind : uint8_t { Plank, Sheet, Steel, Curtain, Roller, None };
enum class ShutterKind : uint8_t { None, Propped, SideHung, Grille, Louvre };
enum class StairKind : uint8_t { None, ExteriorWood, ExteriorConcrete, Ladder };
enum class LeanToSide : uint8_t { None, Left, Right, Rear, Front };
enum class AwningKind : uint8_t { None, CorrugatedVeranda, TarpPoles, StripedCanvas, ConcreteCanopy };

// Accepted range per dimension. Overrides are clamped before the roof is derived from them.
struct StructureLimits {
    Vec2 width{.5f, 300}, depth{.5f, 300}, stories{.5f, 60}, eave_height{.3f, 250};
};

// Every field is also the tile/CLI parameter of the same name. A plugin supplies its own architectural defaults.
struct StructureParams {
    // Heights are metres above grade. Width runs along the street (X), depth away from it (Y).
    float width = 10, depth = 8, stories = 1;
    float eave_height = 3;
    // Zero derives this from roof_pitch_deg. The top of the wall for a parapet roof.
    float ridge_height = 0;
    float roof_pitch_deg = 30; // mean pitch from eave to ridge
    RoofType roof_type = RoofType::Gable;
    float wing_ratio = 0;  // secondary wing width as a fraction of the main width
    float porch_depth = 0; // zero omits the porch
    float foundation_height = .3f;

    // Preset tag (see material_presets) or a material name from the knowledge library.
    std::string wall_material = "lap_siding", roof_material = "shingle", trim_material = "painted_trim";
    // Linear RGB multipliers from wall_r/g/b, roof_r/g/b and trim_r/g/b. NIR reflectance is never tinted.
    Vec3 wall_tint{1}, roof_tint{1}, trim_tint{1};
    float window_ratio = .18f; // glazed fraction of the facade
    std::string style{};
    float site_context = 1; // extent of the surrounding yard, 0 for placement into a compiled tile

    // Densities. Zero emits nothing and any positive value asks for at least one item.
    float roof_debris = 0, roof_weights = 0;
    // Probabilities that this seed carries the attachment. One always does. Solar and HVAC also scale their count.
    float roof_tarp_patch = 0, roof_solar = 0, roof_hvac = 0, roof_chimney = 0, roof_antenna = 0, roof_water_tank = 0;

    // Facade and history. An unset field leaves the plugin to its own design.
    // Below 2^24. Decides openings, sheets, repairs and paint apart from size, and may build the plan mirrored.
    std::optional<uint32_t> facade_seed{};
    std::optional<float> door_position{};    // 0 .. 1 along the front, seen from the street
    Vec3 door_tint{1};                       // linear RGB multipliers from door_r/g/b
    std::optional<DoorKind> door_kind{};
    std::optional<ShutterKind> shutter_kind{};
    std::optional<int> window_count{};       // windows per storey of the street front, at most 4
    // Names from sheet_finishes() and their weights, such as "zinc:3,rust:2,blue:1".
    std::vector<std::pair<std::string, float>> panel_mix{};
    // Shared wall, seen from the street: no opening on that side, and nothing reaches past its plane.
    bool party_left = false, party_right = false;
    std::optional<StairKind> stair_kind{};   // exterior stairs
    bool roof_access = false;                // a flat roof in use, with starters for the next storey
    std::optional<LeanToSide> lean_to{};     // extension in another material, seen from the street
    float lean_to_depth = 0;                 // zero leaves the depth to the plugin
    bool shopfront = false;
    std::string sign_text{};
    std::optional<AwningKind> awning_kind{};
    std::optional<float> condition{}, wealth{}; // 0 .. 1, joint controls over repair, finish and fittings
    std::optional<float> yard_goods{};       // 0 .. 1, household goods apart from site_context

    // Where the plugin draws its entrance, 0 .. 1 as above. Set by the plugin, never a parameter.
    float native_door = .5f;

    std::set<std::string, std::less<>> overrides{}; // names the caller supplied

    // eave_height follows `stories`, and ridge_height or roof_pitch_deg follows whichever of the pair was given.
    static StructureParams from_asset_params(const AssetParams& params, const StructureParams& defaults,
                                             const StructureLimits& limits = {});
    static StructureParams from_asset_params(const AssetParams& params) { return from_asset_params(params, StructureParams()); }
    bool has(std::string_view name) const { return overrides.contains(name); }
    float roof_run() const; // horizontal distance from eave to ridge
};

// pow() of a slightly negative float32 difference is NaN.
inline float safe_pow(float base, float exponent) { return std::pow(std::max(0.f, base), exponent); }

Vec3 apply_tint(Vec3 base_rgb, Vec3 tint);
// Tint the bands up to 720 nm and keep the infrared tail, so vegetation and paint contrast at 850 nm survives.
Spectrum12 tint_spectrum(const Spectrum12& spectrum, Vec3 tint);

struct Rect2D {
    Vec2 lo, hi;
    static Rect2D at(float center_x, float bottom_y, float width, float height) {
        return {{center_x - width / 2, bottom_y}, {center_x + width / 2, bottom_y + height}};
    }
    Vec2 size() const { return hi - lo; }
    Vec2 center() const { return (lo + hi) * .5f; }
    bool contains(Vec2 p, float margin = 0) const {
        return p.x > lo.x - margin && p.x < hi.x + margin && p.y > lo.y - margin && p.y < hi.y + margin;
    }
};

using Polygon2D = std::vector<Vec2>;
Polygon2D rect_polygon(const Rect2D& r);
// Keep the half plane dot(normal, p) <= offset of a convex polygon.
Polygon2D clip_polygon(const Polygon2D& polygon, Vec2 normal, float offset);
float polygon_area(std::span<const Vec2> polygon);
// Counterclockwise about the centroid. Angles are computed once before sorting: recomputing them inside the
// comparator lets fused multiply-adds break its ordering, and std::sort then writes out of bounds.
void sort_polygon_ccw(std::vector<Vec2>& points);

// A wall elevation or roof slope: disjoint convex counterclockwise pieces minus rectangular openings.
struct WallArea {
    std::vector<Polygon2D> pieces{};
    std::vector<Rect2D> holes{};
    float inward_fall = 0; // descent of the roof per metre into the wall, on the high side of a shed roof

    static WallArea rectangle(const Rect2D& r) { return {{rect_polygon(r)}, {}}; }
    Rect2D bounds() const;
    float area() const; // openings excluded
    // Convex parts of `shape` inside the area and outside the openings, without collinear points or slivers.
    std::vector<Polygon2D> cut(std::span<const Vec2> shape) const;
};

// Which cut edges of a tile receive a side face down to its base.
enum PanelEdges : int { kNoEdges = 0, kButtEdge = 1, kSideEdges = 2, kTopEdge = 4, kAllEdges = 7 };

struct SheetSpec {
    float pitch = .076f, amplitude = .009f; // wavelength and half depth of the corrugation
    float curl = .02f;                      // lifted cut ends, metres
    float rust = 0;                         // 0 clean .. 1 mostly scale
    int samples_per_wave = 8;
};

// A drawing cursor: a mesh, a semantic part and a transform. Copies are cheap and share the mesh.
struct Frame {
    Mesh& mesh;
    PartId part = 0;
    Mat4 xf{};
    float sky_exposure = 1; // open-sky fraction multiplied into added vertices
    float height_lift = 0;  // keeps drained surfaces out of the damp zone near grade

    Frame as(PartId id) const { return {mesh, id, xf, sky_exposure, height_lift}; }
    Frame under(float open_sky) const { return {mesh, part, xf, sky_exposure * open_sky, height_lift}; }
    Frame lifted(float height) const { return {mesh, part, xf, sky_exposure, height_lift + height}; }
    Frame local(const Mat4& m) const { return {mesh, part, xf * m, sky_exposure, height_lift}; }
    Frame offset(float x, float y, float z) const { return local(Mat4::translation({x, y, z})); }
    // Surface frame of a vertical wall. `outward` is a horizontal unit vector in this frame.
    Frame facing(Vec3 origin, Vec3 outward) const;
    // Surface frame of a roof slope. Y climbs from the eave at `rise_per_run` against `outward`.
    Frame slope(Vec3 eave, Vec3 outward, float rise_per_run) const;

    void add(const Mesh& source, float tint = 0) const;
    void box(Vec3 center, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const;
    void rod(Vec3 a, Vec3 b, float radius, MaterialId mat, int sides = 12, float tint = 0, float taper = 1) const;
    // Rectangular stock. `up` orients the height dimension.
    void beam(Vec3 a, Vec3 b, float width, float height, MaterialId mat, Vec3 up = {0, 0, 1}, float bevel = .003f,
              float tint = 0) const;
    // Flat convex polygon, counterclockwise from its visible side. Degenerate triangles are dropped.
    void poly(std::span<const Vec3> points, MaterialId mat, float tint = 0) const;
    void poly(std::initializer_list<Vec3> points, MaterialId mat, float tint = 0) const {
        poly(std::span(points.begin(), points.size()), mat, tint);
    }
    // Single glass sheet in the XY plane, centered on the origin. ThinGlass models both air interfaces.
    void pane(float width, float height, MaterialId glass) const;
    // Revolve (radius, z) points about Z. The profile climbs along the outside of the solid.
    void lathe(std::span<const Vec2> profile, MaterialId mat, int sides = 24, float tint = 0) const;
    // Round tube through a smooth curve. Capped at both ends.
    void pipe(std::span<const Vec3> path, float radius, MaterialId mat, int sides = 10, float tint = 0) const;
    // Loose sheet centered in the XY plane with ridges along Y. Faces past the rust threshold use `scale`.
    void corrugated_sheet(Seed key, float width, float length, MaterialId metal, MaterialId scale,
                          const SheetSpec& spec = {}, float tint = 0) const;
    // Bowed pole or hewn squared timber between two points.
    void weathered_timber(Seed key, Vec3 a, Vec3 b, Vec2 half, MaterialId mat, bool round = false,
                          float bow = .012f) const;
    // Clip `shape` to `area` and raise it to `height(p)`. A curved covering passes its own surface normal.
    void panel(const WallArea& area, std::span<const Vec2> shape, const std::function<float(Vec2)>& height,
               MaterialId mat, float tint = 0, int edges = kNoEdges, float base = 0,
               const std::function<Vec3(Vec2)>& normal = {}) const;
};

namespace detail {
void finish_grid(Mesh& mesh); // throws std::domain_error on a non-finite position
}

// (nx + 1) x (ny + 1) vertices from point(u, v) or point(u, v, SurfaceAttrs&), facing dP/du x dP/dv.
// u and v are exact at both ends and stay inside [0, 1].
template <class Point> Mesh make_grid(int nx, int ny, MaterialId mat, PartId part, Point point) {
    nx = std::max(1, nx);
    ny = std::max(1, ny);
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    size_t count = size_t(nx + 1) * (ny + 1);
    m.positions.reserve(count);
    m.attrs.reserve(count);
    m.uvs.reserve(count);
    m.indices.reserve(6ull * nx * ny);
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float u = saturate(float(i) / nx), v = saturate(float(j) / ny);
            SurfaceAttrs a;
            if constexpr (std::is_invocable_v<Point&, float, float, SurfaceAttrs&>)
                m.positions.push_back(point(u, v, a));
            else
                m.positions.push_back(point(u, v));
            m.attrs.push_back(a);
            m.uvs.push_back({u, v});
            if (i == nx || j == ny) continue;
            uint32_t k = uint32_t(j) * (nx + 1) + i, b = k + nx + 1;
            m.indices.insert(m.indices.end(), {k, k + 1, b, b, k + 1, b + 1});
        }
    detail::finish_grid(m);
    return m;
}

// Geometry implied by a wall or roof material.
enum class Covering : uint8_t {
    Smooth, Lap, Shingle, Shake, Slate, BoardBatten, Brick, Block, Corrugated, StandingSeam, BarrelTile, Membrane, Cloth
};

struct MaterialPreset {
    std::string_view name;
    BuiltinMaterial base;
    Vec3 rgb;
    float nir, roughness;
    MicroDetailType detail;
    float bump_strength, bump_scale;
    Covering covering;
};
std::span<const MaterialPreset> material_presets();
// Covering for a preset tag or a knowledge-library material name.
Covering covering_of(std::string_view material);

// Finishes that salvaged sheet, shutters and lean-tos come in.
struct SheetFinish {
    enum Stock : uint8_t { Corrugated, Plywood, Boards, Tarpaulin };
    std::string_view name;
    Vec3 rgb;
    float nir;
    float rust; // share of the sheet gone to scale
    Stock stock = Corrugated;
};
std::span<const SheetFinish> sheet_finishes();

// Draws finishes by weight. Throws std::invalid_argument for a name that is not in sheet_finishes().
class SheetMix {
public:
    explicit SheetMix(std::span<const std::pair<std::string, float>> mix);
    const SheetFinish& pick(Rng& r) const;

private:
    std::vector<std::pair<const SheetFinish*, float>> entries_;
    float total_ = 0;
};

// Creates spectral materials in an asset's own library. Opaque finishes get a dull wet coat, because the default
// film glazes damp walls, and lose the cast-concrete and granite details, which grow moss on sheltered faces.
class MaterialKit {
public:
    explicit MaterialKit(AssetGeometry& asset) : library_(asset.custom_materials) {}

    const PhysicalMaterial& get(MaterialId id) const { return library_.get(id); }
    // New reflectance on the physical properties of a built-in.
    MaterialId finish(BuiltinMaterial base, std::string name, Vec3 rgb, float nir, float roughness, Vec3 tint = Vec3(1));
    // Tinted copy that keeps the source spectrum shape and NIR.
    MaterialId tinted(MaterialId base, std::string name, Vec3 tint);
    // The next three return the material they made before when a name is asked for again.
    // Woven or coated fabric that glows when backlit.
    MaterialId cloth(std::string name, Vec3 rgb, float nir, Vec3 transmitted, float nir_transmitted, Vec3 tint = Vec3(1));
    MaterialId sheet(const SheetFinish& finish);
    MaterialId paint(const std::string& name, Vec3 rgb, float nir, float roughness);
    // Preset tag, material of this asset, or knowledge-library name, in that order. Throws std::invalid_argument.
    MaterialId named(std::string_view material, Vec3 tint = Vec3(1));
    template <class Edit> void tune(MaterialId id, Edit edit) {
        if (id < mat_id(BuiltinMaterial::BuiltinCount)) return;
        PhysicalMaterial m = library_.get(id);
        edit(m);
        m.id = id;
        library_.set_material(std::move(m));
    }

private:
    MaterialId add(PhysicalMaterial m);
    MaterialLibrary& library_;
};

// What one facade decides for the whole building, resolved from the parameters.
struct Facade {
    Seed key;            // from facade_seed, or from the building's own seed without one
    bool varied = false; // the caller gave a facade_seed
    bool handed = false; // drawn as designed and mirrored left for right by StructureKit::finish
    float condition = .6f, wealth = .5f;
    // Zero where the plugin keeps its own finish.
    std::array<MaterialId, 4> doors{}; // neighbouring entrances of one building differ
    MaterialId shutter = 0, drape = 0, roller = 0, sign = 0, ink = 0;
    std::array<MaterialId, 5> packets{}; // stock on the shelves of a shop
};

struct StructureMaterials {
    // Resolved from StructureParams, tints included.
    MaterialId wall, roof, trim;
    MaterialId glass, dark, plaster, curtain, door, metal, flashing, rust, brick, concrete, mortar, timber, board, rubber;
    MaterialId tarp_blue, tarp_orange, cord, plastic, solar_cell, clay, soil, snow;
    StructureMaterials(MaterialKit& kit, const StructureParams& params);
};

struct StructureParts {
    PartId foundation, wall, trim, glass, interior, door, roof, drainage, chimney, stairs, frame, solar, hvac;
    PartId ballast, debris, tarpaulin, antenna, water_tank, ground, grass;
    explicit StructureParts(AssetGeometry& asset);
};

struct Opening;
struct DoorSpec;

// Everything the assemblies need. Meshes opened with group() keep stable addresses until finish() moves them
// into the asset, so frames stay valid while other groups are opened.
class StructureKit {
public:
    StructureKit(AssetGeometry& asset, const StructureParams& params, Seed seed, const EnvState& env);
    StructureKit(const StructureKit&) = delete;
    StructureKit& operator=(const StructureKit&) = delete;

    AssetGeometry& asset;
    const StructureParams params;
    const Seed seed;
    const EnvState env;
    const float wear;  // 0 .. 1 from weathering and age
    const Vec3 phase;  // noise offset for this seed
    MaterialKit materials;
    const StructureMaterials mat;
    const StructureParts parts;
    const Facade facade;
    // Outer faces of the walls in the asset frame. Party walls stand on its X planes. A plugin whose plan is not
    // width by depth about the origin sets it before building.
    Rect2D house;

    // Whether a frame draws into a group, whose axes are the asset's, rather than into a prototype.
    bool owns(const Frame& f) const;
    // Whether the wall behind a surface frame is shared with a neighbour, or faces the street. False inside prototypes.
    bool shared(const Frame& wall) const;
    bool street(const Frame& wall) const;
    // Leave out the openings of a shared wall. add_wall does this itself.
    void keep_private(const Frame& wall, std::vector<Opening>& openings) const;
    // Horizontal position of the entrance between lo and hi on the street elevation, which reads left to right.
    float entrance(float native, float lo, float hi) const;
    // The door as the facade wants it when it stands on the street at ground level, for plugins that instance their
    // joinery. add_door_assembly does this itself.
    DoorSpec street_door(const Frame& opening, DoorSpec spec) const;

    // Openings built so far on the outside of the house, in the asset frame.
    struct Fixture {
        enum class Kind : uint8_t { Door, Window, Shop } kind;
        Vec3 at;      // bottom centre
        Vec3 outward;
        Vec2 size;
    };
    mutable std::vector<Fixture> fixtures{};
    void record(Fixture::Kind kind, const Frame& opening, Vec2 size) const;

    Frame group(std::string name, PartId part);
    // Add a mesh that carries its own vertex_albedo. A mesh takes reflectance either from its vertices or from its
    // materials, so these gather beside the group of `f`. A prototype keeps the material alone.
    void add_painted(const Frame& f, Mesh mesh) const;
    // Index of a new instance group in asset.instances for a repeated component.
    size_t repeat(Prototype prototype);
    // Move the groups into the asset, bake surface attributes and measure bounds. False if nothing was built.
    bool finish(float mass_kg, const AttrBakeOptions& bake = {.ao_samples = 24, .ao_radius = 1.1f});

private:
    void trim_at_party_walls();
    void mirror();
    mutable std::deque<Mesh> groups_;
    mutable std::map<const Mesh*, Mesh*> painted_;
};

// --- Walls and openings -------------------------------------------------------------------------------------

enum class Sash : uint8_t { DoubleHung, Casement, Sliding, Fixed };
enum class Header : uint8_t { None, Casing, Lintel, SoldierCourse };
enum class WindowCover : uint8_t { None, Curtain, Blind };

struct WindowSpec {
    float width = .9f, height = 1.3f; // rough opening
    Sash sash = Sash::DoubleHung;
    int columns = 2, rows = 2; // panes per sash
    float recess = .08f;       // glass plane behind the sheathing
    float casing = .1f;        // side trim width, 0 for masonry openings
    Header header = Header::Casing;
    WindowCover cover = WindowCover::Curtain;
    float shutter = 0;   // louvered leaf width, 0 omits the pair
    float room = 1.1f;   // depth of the dark room behind, 0 where the plugin models an interior
    MaterialId frame = 0, shutter_material = 0; // 0 uses the trim and door finishes
    bool glazed = true;  // otherwise an open hole in its frame
};

enum class DoorLeaf : uint8_t { Paneled, Glazed, Plank, Corrugated, Flush, Steel, Curtain, Roller, Open };
DoorLeaf leaf_of(DoorKind kind);
struct DoorSpec {
    float width = .92f, height = 2.05f;
    DoorLeaf leaf = DoorLeaf::Paneled;
    float recess = .06f, casing = .1f;
    Header header = Header::Casing;
    float ajar = 0;         // radians, inward about the hinge
    bool hinge_left = true; // seen from outside
    float awning = 0;       // projection of a storm awning, 0 omits it
    float stoop_drop = 0;   // threshold height above grade, stepped down to it
    float room = 1.1f;
    MaterialId material = 0; // 0 uses the door finish
};

// Origin at the bottom center of the rough opening, on the sheathing plane of a surface frame. shutter_kind, condition
// and wealth decide what covers a window. door_kind, door_tint and the facade decide the leaf of a street door.
void add_recessed_window(const StructureKit& kit, Frame wall, Seed key, const WindowSpec& spec);
void add_door_assembly(const StructureKit& kit, Frame wall, Seed key, const DoorSpec& spec);

// Trading front under a roller shutter: a walk-in bay, or a hatch with a counter when the sill is raised.
struct ShopSpec {
    float width = 2, height = 2.1f;
    bool counter = false; // sill at the height of the opening's lower edge
    float lowered = .15f; // share of the opening behind the shutter
};
void add_shopfront(const StructureKit& kit, Frame wall, Seed key, const ShopSpec& spec);

struct Opening {
    enum class Kind : uint8_t { Void, Window, Door, Shop } kind = Kind::Void;
    Rect2D rect;
    WindowSpec window{};
    DoorSpec door{};
    ShopSpec shop{};
};
Opening window_opening(float center_x, float sill_y, const WindowSpec& spec);
Opening door_opening(float center_x, float threshold_y, const DoorSpec& spec);
Opening shop_opening(float center_x, float sill_y, const ShopSpec& spec);

// The openings add_wall will build on a wall: none when it is shared, and the street front rearranged for shopfront and
// window_count. For walls that a plugin clads itself.
std::vector<Opening> arrange_openings(const StructureKit& kit, Frame wall, const WallArea& area, std::vector<Opening> openings);

struct CourseSpec {
    float exposure = .14f, narrow = .2f, wide = .4f, thickness = .01f;
    float drop = 0;     // uneven butts
    float tone = .5f;   // per-piece tint range
    float gap = .001f;  // open side joint
    float cant = 0;     // cross tilt that breaks up sun glare
};
CourseSpec course_spec(Covering covering);

// Overlapping rows of shingles, shakes, slate or clapboard over a backing sheet.
void add_courses(Frame surface, const WallArea& area, Seed key, const CourseSpec& spec, MaterialId mat,
                 MaterialId backing, float wind_damage = 0);
// Running-bond units over a mortar bed.
void add_masonry(Frame surface, const WallArea& area, Seed key, MaterialId unit, MaterialId mortar,
                 Vec2 module = {.2032f, .0677f}, float joint = .01f);
// Any covering, chosen by its enum.
void add_cladding(const StructureKit& kit, Frame surface, const WallArea& area, Seed key, Covering covering,
                  MaterialId mat);

struct WallSpec {
    MaterialId material = 0; // 0 uses kit.mat.wall with the covering implied by wall_material
    Covering covering = Covering::Smooth; // read only with an explicit material
    float thickness = .16f;               // plaster leaf offset, 0 omits it
    float corner_board = 0;               // trim width at both ends
};
// Cladding, inner leaf, and the window and door assemblies of one elevation. An opening that does not fit inside
// `area` is left out, so a low eave_height cannot push a window through the roof. Shared walls get none, and
// shopfront and window_count rearrange the street front.
void add_wall(const StructureKit& kit, Frame wall, Seed key, WallArea area, const WallSpec& spec,
              std::span<const Opening> openings);

// --- Roofs --------------------------------------------------------------------------------------------------

enum class Gutter : uint8_t { None, HalfRound, KStyle };
enum class WallSide : uint8_t { Front, Right, Rear, Left }; // +Y, +X, -Y, -X
inline constexpr std::array kWallSides{WallSide::Front, WallSide::Right, WallSide::Rear, WallSide::Left};

// Centered on the frame origin with the ridge along X. A shed roof drains toward the front.
struct RoofSpec {
    RoofType type = RoofType::Gable;
    float width = 10, depth = 8, eave_z = 3, ridge_z = 5;
    float overhang = .4f; // eaves
    float rake = .3f;     // gable ends
    float fascia = .18f;  // board height, 0 for bare edges
    bool soffit = true;   // boxed eaves
    Gutter gutter = Gutter::KStyle;
    bool downspouts = true;
    float sag = .05f; // cloth deflection of a tent
    MaterialId material = 0; // 0 uses kit.mat.roof
    Covering covering = Covering::Shingle;
    static RoofSpec from(const StructureParams& params); // covering implied by roof_material
};

// Height and unit normal in the frame the roof was built in.
struct RoofSurface {
    std::function<float(float, float)> z;
    std::function<Vec3(float, float)> n;
    Rect2D bounds; // usable extent, inside parapets and eaves
};
// The weather surface of a spec, without geometry.
RoofSurface roof_surface(const RoofSpec& spec);

// Surface frame of a wall plane with its origin at grade, and the elevation from base_z up to the roof underside.
// A conical roof stands on a round wall, so its four elevations are only the tangent rectangles.
Frame wall_frame(Frame site, const RoofSpec& roof, WallSide side);
WallArea roof_wall_area(const RoofSpec& roof, WallSide side, float base_z);

// Covering, ridge and hip caps, soffits, fascia, rakes, parapets, gutters, downspouts and settled snow.
RoofSurface add_roof_envelope(const StructureKit& kit, Frame site, const RoofSpec& spec, Seed key);

// --- Roof attachments ---------------------------------------------------------------------------------------

struct RoofClutterCount {
    int tires = 0, blocks = 0, stones = 0, debris = 0, tarps = 0, chimneys = 0, water_tanks = 0, hvac_units = 0,
        solar_panels = 0, antennas = 0;
    int total() const {
        return tires + blocks + stones + debris + tarps + chimneys + water_tanks + hvac_units + solar_panels + antennas;
    }
};
// Place everything the roof_* parameters ask for without overlaps. Loose items stay off slopes steeper than 38
// degrees. The layout depends only on `key`, the parameters and the surface.
RoofClutterCount scatter_roof_clutter(const StructureKit& kit, Frame site, const RoofSurface& roof, Seed key);

// Origin at the underside with Z up, unless noted.
void add_tire(const StructureKit& kit, Frame f, Seed key, float outer_radius = .31f, float width = .185f);
void add_concrete_block(const StructureKit& kit, Frame f, Seed key);
void add_field_stone(Frame f, Seed key, float radius);
void add_stovepipe(const StructureKit& kit, Frame f, float height, float radius = .055f);
void add_masonry_chimney(const StructureKit& kit, Frame f, Seed key, Vec2 size, float height, int flues = 1);
void add_water_tank(const StructureKit& kit, Frame f, Seed key, float radius, float height);
void add_mini_split(const StructureKit& kit, Frame f, Seed key);  // condenser on sleepers
void add_evap_cooler(const StructureKit& kit, Frame f, Seed key); // louvered box with a duct
void add_solar_panel(const StructureKit& kit, Frame f, float width = 1.03f, float length = 1.7f); // tilted by `f`
void add_tv_antenna(const StructureKit& kit, Frame f, Seed key, float height);
void add_satellite_dish(const StructureKit& kit, Frame f, Seed key, float radius = .38f);
// Draped over the roof surface and tied to its edges, or pinned under stones when `weighted`.
void add_repair_tarp(const StructureKit& kit, Frame site, const RoofSurface& roof, Seed key, Vec2 center, Vec2 size,
                     float yaw, bool weighted);

// --- Street front, extensions and belongings ----------------------------------------------------------------

// Pen strokes of a capital, digit or sign on a grid 4 wide and 6 high, as pairs of digits x and y from the lower left.
// A space lifts the pen. Empty for a character it does not have.
std::string_view letter_strokes(char c);

// Hand-painted capitals, digits and - & . ' centred on the origin of a surface frame. Reads correctly on a mirrored plan.
void add_lettering(const StructureKit& kit, Frame wall, Seed key, std::string_view text, Vec2 size, MaterialId ink);
void add_sign_board(StructureKit& kit, Frame wall, Seed key, std::string_view text, Vec2 size);

// Projects from a wall at `top` above the origin of its surface frame, whose Y = 0 is grade.
void add_awning(StructureKit& kit, Frame wall, Seed key, AwningKind kind, float width, float depth, float top);

// Shed-roofed room against one side, in a material the house does not use. Origin at grade on the wall line, facing out.
struct LeanToSpec {
    float length = 3, depth = 1.8f, top = 2.2f; // top is where its roof meets the wall
    bool street_left = false, street_right = false; // which end shows on the street and carries the door
};
void add_lean_to(StructureKit& kit, Frame wall, Seed key, const LeanToSpec& spec);

// Climbs along a wall towards +X of its surface frame to a landing at `rise`, with the foot at `from`. Grade is Y = 0.
void add_exterior_stair(StructureKit& kit, Frame wall, Seed key, StairKind kind, float from, float rise, float width = .82f);

// Column starters, washing, a tank and stored blocks on a level roof at deck_z inside `deck`.
void add_roof_terrace(StructureKit& kit, const Rect2D& deck, float deck_z, float parapet_z, Seed key);

// Drums, cans, buckets, benches, stock, washing and firewood along the walls. `amount` runs 0 .. 1.
void add_yard_goods(StructureKit& kit, Seed key, float amount, std::span<const Rect2D> keep_clear = {});

// Everything the facade parameters ask for around a finished house: awning, sign, lean-to, stairs, terrace, repairs,
// fittings and yard goods. Emits nothing when none is given. Call it before StructureKit::finish.
struct Dressing {
    bool sheltered = false; // a porch already covers the entrance, so awnings go over the windows
    float eave = 0;         // lowest roof edge above the walls, 0 uses eave_height
    float front_eave = 0;   // roof edge above the street wall, 0 uses eave
    float front = 0;        // street face for awnings and goods, 0 uses the plane of the entrance
    std::optional<Rect2D> terrace{};   // level roof that roof_access may use
    float terrace_z = 0, parapet_z = 0;
    std::vector<Rect2D> keep_clear{};  // plan areas that belongings must not enter
    bool plain_front = true;           // the walls are flat enough for lean-tos, patches and fittings
    bool plain_sides = true;
    bool canvas = false;               // nothing hangs on the walls, so a sign stands on its own posts
};
void dress_facade(StructureKit& kit, const Dressing& dressing = {});

// --- Site ---------------------------------------------------------------------------------------------------

// Perimeter wall from top_z down to -embed, so a building seats on sloped terrain.
void add_foundation_skirt(StructureKit& kit, const Rect2D& footprint, float top_z, float embed = .9f,
                          float projection = .03f, MaterialId mat = 0);
void add_flatten_cutout(AssetGeometry& asset, const Rect2D& footprint, float target_z = 0, float margin = .4f,
                        float blend_width = 1.5f, MaterialId surface = 0);

enum class ApronCover : uint8_t { Earth, Gravel, Turf };
struct ApronSpec {
    ApronCover cover = ApronCover::Earth;
    float margin = 1.8f; // reach beyond the footprint at site_context = 1
    float cell = .06f;
    float grass = .25f; // tufts along the rim, 0 .. 1
};
// Irregular graded blanket whose rim sinks below grade. Its reach and grass scale with params.site_context, and
// nothing is emitted at or below .01. Returns whether it was built.
bool add_feathered_apron(StructureKit& kit, const Rect2D& footprint, const ApronSpec& spec = {});

} // namespace sierra::structgen
