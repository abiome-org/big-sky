#include "atcor.hpp"
#include "plugin_options.hpp"
#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"
#include "sierra/renderer.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr Vec3 up{0, 0, 1};
constexpr float datum = 1060;
constexpr Vec2 swath{12, -24}, focus{45, 0};
constexpr float roadHalf = 3.35f, yardZ = 4.25f;
constexpr float orbitalGsd = .30f, offNadir = 11;

// Design stations are in the culvert frame (+X along the road, +Y downstream).
// Rotate into east, north, elevation above sea level only at placement.
const Mat4 world = Mat4::translation(up * datum) * Mat4::rotation_z(-kPi / 6);
const Mat4 local = world.inverse_affine();

Vec3 xyz(Vec2 p, float z = 0) { return {p.x, p.y, z}; }
Vec2 xy(Vec3 p) { return {p.x, p.y}; }
Vec2 site(Vec2 en) { return xy(local.transform_vector(xyz(en))); }
Vec2 direction(float angle) { return {std::cos(angle), std::sin(angle)}; }
float square(float x) { return x * x; }
float field(Vec2 p, float scale, float layer) { return gradient_noise(xyz(p / scale, layer)); }

float roadY(float x) {
    if (x < 0)
        return 28 * smoothstep(10, 104, -x) - 66 * smoothstep(104, 233, -x);
    return -12 * smoothstep(9, 86, x) + 71 * smoothstep(86, 226, x) - 38 * smoothstep(226, 342, x);
}

float roadSlope(float x) { return roadY(x + .5f) - roadY(x - .5f); }

float creekX(float y) {
    float t = smoothstep(7, 40, std::abs(y));
    return t * (16 * std::sin(.039f * y) - 7 * std::sin(.075f * y) +
                3.2f * std::sin(.165f * y + .73f) + 2.7f * fbm({y * .084f, 2, 1}, 3));
}

float stage(float y) { return -.26f - .008f * y - .09f * smoothstep(5, 7, y); }

float creekWidth(float y) {
    float pools = gradient_noise({y * .091f, 5, 1}) + .55f * std::sin(.18f * y);
    return lerpf(.78f, 2.03f + 1.03f * pools, smoothstep(5, 16, std::abs(y)));
}

constexpr Vec2 house{52, 45}, barn{77, 39};
constexpr float houseYaw = .21f, barnYaw = -.16f;

float padDistance(Vec2 p, Vec2 center, float yaw, Vec2 half) {
    Vec2 d = p - center;
    return std::max(std::abs(dot(d, direction(yaw))) - half.x,
                    std::abs(dot(d, direction(yaw + kHalfPi))) - half.y);
}

// Two wheel paths sweep into a shared apron between the porch and sliding doors.
float driveX(float y) { return 47 + 17 * smoothstep(-9, 35, y); }

struct Land {
    float road, channel, bank, drive, yard, moisture, stone, grove, z;
};

struct Watershed {
    float crest, bore;
    Vec2 offset;

    Watershed(const AssetGeometry& culvert, Seed seed) {
        const auto& cuts = culvert.cutouts;
        auto cut = [&](CutoutVolume::Kind kind) -> const CutoutVolume& {
            auto it = std::find_if(cuts.begin(), cuts.end(), [=](const auto& c) { return c.kind == kind; });
            if (it == cuts.end()) throw std::runtime_error("Missing culvert earthworks");
            return *it;
        };
        crest = cut(CutoutVolume::Kind::EmbankmentBerm).target_z;
        bore = cut(CutoutVolume::Kind::TunnelHole).radius;
        offset = Rng(seed).disk() * 430;
    }

    float roadZ(float x) const {
        float t = std::max(0.f, std::abs(x) - 9);
        return crest + .056f * (t - 28 * (1 - std::exp(-t / 28)));
    }

    Land sample(Vec2 p) const {
        const auto [x, y] = p;
        Vec2 q = p + offset;
        float large = fbm(xyz(q / 84, 8), 4), folds = field(q, 36, 10);
        float fine = field(q, 5, 6);
        float street = (y - roadY(x)) / std::hypot(1.f, roadSlope(x));
        float road = std::abs(street);
        float channel = x - creekX(y), bank = std::abs(channel) - creekWidth(y);
        float dx = (x - driveX(y)) / std::hypot(1.f, driveX(y + .5f) - driveX(y - .5f));
        float drive = street < 0 || y > 37 ? 100 : std::abs(dx);
        float yard = std::min({padDistance(p, house, houseYaw, {8, 9}),
                               padDistance(p, barn, barnYaw, {10, 7}),
                               length((p - Vec2{63, 33}) * Vec2{.74f, 1}) - 8.7f});

        // Broader valley than the active channel. Draws concentrate moisture
        // on their way down to the floodplain, leaving exposed ridge noses.
        float valley = std::abs(x - 14 * std::sin(.039f * y));
        float rise = 1 - std::exp(-valley / 144);
        float draw = 1 - smoothstep(.01f, .25f, std::abs(field(q, 64, 2) + .31f * folds));
        float rough = fbm(xyz(q / 13, 13), 4);
        float ridge = 15.7f + 14 * large + 4 * folds - 2.6f * draw;
        float stone = smoothstep(.23f, .66f, .88f * folds + .66f * rough + .46f * rise + large - .2f * draw);
        float moisture = saturate(.16f + .4f * draw - .16f * rise + .28f * large +
                                  .83f * (1 - smoothstep(0, 24, bank)));
        float grove = saturate(.44f + 1.32f * field(q, 76, 4) + 1.04f * field(q, 25, 7) +
                               .53f * rough + .45f * moisture - .87f * stone);
        float hills = rise * ridge + 1.2f * rough + .26f * fine + .93f * stone;
        float shallows = field(q, 2.3f, 9);
        float alluvium = smoothstep(-.86f, .94f, bank + .64f * fine + .55f * shallows) * .68f - .38f;
        float z = stage(y) + alluvium + smoothstep(0, 26, bank) * hills +
                  .092f * smoothstep(0, 2, bank) * fine + .16f * shallows;

        z = lerpf(yardZ, z, smoothstep(0, 10, yard));
        float grade = lerpf(roadZ(47), yardZ, smoothstep(-4, 23, y));
        z = lerpf(grade, z, smoothstep(2, 12, drive));
        float pavement = roadZ(x) + .026f * (roadHalf - road);
        float feather = 4.1f + std::min(10.f, 1.6f * std::abs(z - pavement));
        z = lerpf(pavement, z, smoothstep(roadHalf + .73f, roadHalf + feather, road));

        // Grade back to the wingwalls and excavate through the berm. The
        // independent crowned pavement spans the pipe and covers the cut.
        if (std::abs(y) < 12 && std::abs(x) < 7) {
            float side = bore + .55f + .54f * std::max(0.f, std::abs(y) - roadHalf - 1);
            float cut = smoothstep(side - .2f, side + .48f, std::abs(x));
            float bed = stage(y) + lerpf(-.55f, alluvium, smoothstep(6, 9, std::abs(y)));
            z = lerpf(lerpf(bed, z, cut), z, smoothstep(8, 12, std::abs(y)));
        }
        return {road, channel, bank, drive, yard, moisture, stone, grove, z};
    }
};

LoadedAssetPlugin load(const fs::path& dir, const std::string& name) {
    auto path = dir / (name + ".so");
    auto plugin = LoadedAssetPlugin::load(path);
    if (!plugin.valid()) throw std::runtime_error("Cannot load " + path.string());
    return plugin;
}

void generate(AssetGeometry& a, const LoadedAssetPlugin& plugin, Seed key,
              const AssetParams& params = {}, const EnvState& env = {}) {
    if (!plugin.generate(key, params, env, a))
        throw std::runtime_error("Failed to generate " + std::string(plugin.info().name));
}

void place(RenderScene& scene, const AssetGeometry& a, Mat4 transform, InstanceState state = {}) {
    scene.assets.push_back({&a, Mat4d::from_mat4(world * transform), state});
}

void crossing(AssetGeometry& a, const fs::path& dir, Seed key) {
    generate(a, load(dir, "concrete_culvert"), key,
             {{{"road_width", 2 * roadHalf + .64f}, {"diameter", 2.4f}}, {}}, {.moisture = .67f});
    // Retain the engineered assembly. The plugin's demonstration reach,
    // gravel road and scatter would overlap the continuous watershed.
    std::erase_if(a.meshes, [&](const Mesh& m) {
        auto& type = a.parts.at(m.default_part).semantic_class;
        return !type.starts_with("culvert.") && type != "road.guardrail";
    });
    a.instances.clear();
    a.prototypes.clear();
    a.curves.clear();
}

MaterialId spectrum(MaterialLibrary& lib, B base, std::string name, Vec3 rgb, float nir) {
    auto m = lib.get(mat_id(base));
    m.name = std::move(name);
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    return lib.register_material(m);
}

void quad(Mesh& m, uint32_t a, uint32_t b, uint32_t c, uint32_t d, MaterialId material) {
    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
    m.face_materials.insert(m.face_materials.end(), 2, material);
}

void corridors(AssetGeometry& a, const Watershed& w) {
    auto stripe = spectrum(a.custom_materials, B::AsphaltWeathered, "worn yellow paint", {.34, .22, .047}, .33);
    auto white = spectrum(a.custom_materials, B::AsphaltWeathered, "faded edge line", {.23, .22, .20}, .26);
    auto seal = spectrum(a.custom_materials, B::AsphaltWeathered, "asphalt repair", {.047, .045, .043}, .062);
    auto& road = a.meshes.emplace_back();
    constexpr float lanes[] = {-4.65f, -roadHalf, -3.14f, -3.04f, -2.89f, -2.53f, -2.23f, -1.22f, -.86f, -.52f,
                               -.16f, -.055f, .055f, .16f,
                               .52f, .86f, 1.22f, 2.23f, 2.53f, 2.89f, 3.04f, 3.14f, roadHalf, 4.65f};
    constexpr int n = std::size(lanes);
    for (int i = -1800; i <= 1800; ++i) {
        float x = i * .2f, slope = roadSlope(x);
        Vec2 normal = Vec2{-slope, 1} / std::hypot(1.f, slope);
        for (int j = 0; j < n; ++j) {
            float s = lanes[j], d = std::abs(s);
            float wear = gradient_noise({x * .17f, s * .69f, 2});
            float track = std::min(std::abs(d - 2.53f), std::abs(d - .86f));
            float edge = smoothstep(3, 3.4f, d);
            Vec2 p = Vec2{x, roadY(x)} + normal * (s + edge * (.11f * wear + .04f * std::sin(5 * x)));
            // Run the aggregate below grade at the outer seam, past the
            // headwall on the short span where the surface covers the bore.
            float z = w.roadZ(p.x) + .026f * (roadHalf - d) + .055f - .11f * smoothstep(3.3f, 4.6f, d);
            auto k = uint32_t(road.positions.size());
            road.positions.push_back(xyz(p, z));
            SurfaceAttrs attrs;
            attrs.color_jitter = .74f * wear - .82f * (1 - smoothstep(0, .33f, track)) +
                                 .24f * edge + .59f * field(p, 8, 5);
            road.attrs.push_back(attrs);
            if (i == -1800 || !j) continue;
            float mid = .5f * std::abs(s + lanes[j - 1]);
            float paint = wear + .42f * field(p, .43f, 43);
            MaterialId mat = mat_id(B::AsphaltWeathered);
            if (mid > roadHalf) mat = mat_id(B::GravelRoad);
            else if (mid > 0 && mid < .16f && paint > -.32f) mat = stripe;
            else if (mid > 3.04f && mid < 3.14f && paint > -.11f && (s < 0 || std::abs(x - 47) > 5)) mat = white;
            else if (gradient_noise({x * .14f, s * .92f, 5}) > .56f) mat = seal;
            quad(road, k - n - 1, k - 1, k, k - n, mat);
        }
    }
    geom_ops::compute_normals(road);

    auto& water = a.meshes.emplace_back();
    for (int i = -3000; i <= 3000; ++i) {
        float y = i * .1f;
        float width = creekWidth(y) + lerpf(.13f, 1.32f, smoothstep(5, 8, std::abs(y)));
        for (int j = 0; j <= 20; ++j) {
            float x = creekX(y) + (j - 10) * .1f * width;
            auto k = uint32_t(water.positions.size());
            water.positions.push_back({x, y, stage(y) + .009f * field({x, y}, .29f, 3)});
            if (i > -3000 && j) quad(water, k - 22, k - 21, k, k - 1, mat_id(B::ShallowWater));
        }
    }
    geom_ops::compute_normals(water);
}

enum class Guild { Oak, Willow, Manzanita };

void broadleaf(AssetGeometry& tree, Seed seed, Guild guild) {
    bool willow = guild == Guild::Willow, oak = guild == Guild::Oak;
    float h = oak ? 8.6f : willow ? 5.1f : 2.1f;
    float spread = oak ? 4.1f : willow ? 2.45f : 1.65f;
    auto leaf = tree.custom_materials.get(mat_id(B::LiveGrass));
    leaf.name = oak ? "black oak" : willow ? "willow" : "manzanita";
    leaf.reflectance = Spectrum12::from_rgb_and_nir(
        oak ? Vec3{.085, .132, .034} : willow ? Vec3{.081, .178, .049} : Vec3{.095, .133, .071},
        willow ? .58f : .54f);
    leaf.transmittance = Spectrum12::from_rgb_and_nir({.032, .074, .019}, .32f);
    leaf.roughness = .54f;
    auto material = tree.custom_materials.register_material(leaf);
    tree.asset_name = leaf.name;

    // Each branch tip carries an instanced fan of short shoots. Individually
    // angled laminae leave gaps for both the solar and the sensor rays.
    Prototype fan;
    Mesh blades;
    blades.default_material = material;
    CurveSet twigs;
    twigs.material = mat_id(B::WeatheredTimber);
    for (int i = 0; i < 17; ++i) {
        Rng r(seed.child("shoot", i));
        float r_xy = r.range(.18f, .64f);
        float r_z = r.range(.11f, .66f);
        Vec3 tip = xyz(direction(i * 2.4f) * r_xy, r_z);
        Vec3 mid = tip * .56f + up * .13f;
        if (willow) tip.z -= .39f;
        twigs.add_strand({{}, mid, tip}, {.012f, .007f, .002f});
        for (int j = 0; j < 15; ++j) {
            float t = r.range(.12f, 1);
            Vec3 stem = t < .5f ? mid * (2 * t) : lerp(mid, tip, 2 * t - 1);
            Vec3 axis = normalize(xyz(direction(j * 2.4f + i), r.range(-.9f, .86f) - (willow ? .6f : 0)));
            Vec3 jitter_u = r.unit_sphere() * .62f;
            float w_blade = willow ? .021f : r.range(.032f, .058f);
            Vec3 side = normalize(cross(axis, up + jitter_u)) * w_blade;
            Vec3 end = stem + axis * r.range(.105f, .204f);
            Vec3 center = lerp(stem, end, .48f);
            auto k = uint32_t(blades.positions.size());
            blades.positions.insert(blades.positions.end(), {stem, center - side, end, center + side});
            blades.indices.insert(blades.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
    }
    fan.meshes.push_back(std::move(blades));
    fan.curves.push_back(std::move(twigs));
    InstanceGroup sprays{tree.add_prototype(std::move(fan)), {}, {}};
    auto& wood = tree.skeletons.emplace_back();
    auto limb = [&](Vec3 p, float radius, int parent, uint8_t order) {
        return wood.add_node({p, radius, parent, mat_id(B::PonderosaBarkFissure), 0, order});
    };
    int root = limb(-up * .32f, .033f * h, -1, 0);
    int fork = limb(up * h * (oak ? .24f : .05f), .026f * h, root, 0);
    for (int i = 0; i < 9; ++i) {
        Seed key = seed.child("scaffold", i);
        Rng r(key);
        float az = i * 2.4f + r.range(-.45f, .45f);
        float reach = i < 2 ? .24f : r.range(.51f, .92f);
        Vec3 leader = xyz(direction(az) * (spread * reach), h * (r.range(.88f, 1.03f) - .32f * reach));
        int bend = limb(lerp(wood.nodes[fork].pos, leader, .54f) + r.unit_sphere() * (.08f * h),
                        .014f * h, fork, 1);
        for (int j = 0; j < 5; ++j) {
            Rng branch(key.child("branch", j));
            Vec3 bud = leader + branch.unit_sphere() * (.29f * spread);
            int node = limb(bud, .005f * h, bend, 2);
            int count = oak ? 9 : willow ? 7 : 4;
            for (int k = 0; k < count; ++k) {
                Vec3 dir_b = branch.unit_sphere();
                float dist_b = spread * branch.range(.07f, .27f);
                Vec3 tip = bud + dir_b * dist_b;
                limb(tip, .0016f * h, node, 3);
                float scale = branch.range(.78f, 1.13f) * (oak ? 1 : willow ? .89f : .62f);
                InstanceState state;
                state.tint_scale = Vec3(branch.range(.73f, 1.18f));
                sprays.add(Mat4::translation(tip) * Mat4::rotation_z(k * 2.4f) *
                           Mat4::rotation_x(branch.range(-1, 1)) * Mat4::scale(scale), state);
            }
        }
    }
    tree.instances.push_back(std::move(sprays));
    tree.meshes.push_back(geom_ops::mesh_tube_graph(wood, {8, 4, 1}, seed.child("wood")));
}

struct Crown {
    Vec2 point;
    float radius;
};

// Sample continuous habitat fields before competitive spacing. A hard minimum
// on trunks still allows overlapping crowns, particularly in mixed-age stands.
struct Forest {
    static constexpr float heights[] = {8, 9, 10, 11, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 25, 28, 17, 23};
    std::array<AssetGeometry, std::size(heights)> pines;
    std::array<AssetGeometry, 12> hardwoods;
    std::vector<Crown> canopy;

    bool crowded(Vec2 p, float radius) const {
        for (auto c : canopy)
            if (dot(c.point - p, c.point - p) < square(.43f * (c.radius + radius))) return true;
        return false;
    }

    void grow(RenderScene& scene, const Watershed& w, const fs::path& dir, Seed seed) {
        auto pine = load(dir, "ponderosa_pine");
        std::array<size_t, std::size(heights)> needles{};
        for (size_t i = 0; i < pines.size(); ++i) {
            Seed key = seed.child("pine", i);
            Rng r(key);
            float h = heights[i];
            bool dead = i >= 16;
            EnvState env;
            env.age = h / 29;
            env.moisture = dead ? .01f : r.range(.22f, .68f);
            env.wind_damage = dead ? .57f : r.range(0, .15f);
            env.season = dead ? .81f : .53f;
            auto& tree = pines[i];
            generate(tree, pine, key, {{{"height", h}, {"dbh", h * r.range(.029f, .042f)},
                                        {"crown_ratio", r.range(.59f, .76f)}}, {}}, env);
            // Discard the plugin's sloped inspection floor. Litter and rock
            // placement here depend on the actual terrain under each tree.
            std::erase_if(tree.meshes, [&](const Mesh& m) {
                return tree.parts[m.default_part].semantic_class.starts_with("ground.");
            });
            auto litter = [&](const CurveSet& c) { return tree.parts[c.part].semantic_class == "ground.litter"; };
            std::erase_if(tree.curves, litter);
            std::erase_if(tree.instances, [&](const InstanceGroup& g) {
                auto& curves = tree.prototypes[g.prototype_index].curves;
                return !curves.empty() && std::all_of(curves.begin(), curves.end(), litter);
            });
            for (auto& g : tree.instances) {
                auto& proto = tree.prototypes[g.prototype_index];
                for (auto& c : proto.curves)
                    if (tree.parts[c.part].semantic_class == "tree.foliage") {
                        if (dead) c.material = mat_id(B::PonderosaNeedleDry);
                        // The plugin uses three linear segments per needle.
                        needles[i] += g.count() * c.segment_count() / 3;
                    }
            }
        }
        size_t total = 0;
        for (int i = 0; i < 60000 && canopy.size() < 1920; ++i) {
            Rng r(seed.child("conifer site", i));
            Vec2 p = site(swath + Vec2{r.range(-260, 260), r.range(-190, 190)});
            Land l = w.sample(p);
            if (l.drive < 6 || l.yard < 14 || l.road < 7.5f ||
                l.bank < 10 + 6 * l.moisture + 5 * field(p, 32, 1) ||
                !r.chance(.004f + .94f * square(l.grove) * l.grove)) continue;
            float age = r.uniform() + .19f * (l.moisture - .3f);
            int j = age < .18f ? r.range_int(0, 3) : age < .51f ? r.range_int(4, 8)
                  : age < .9f ? r.range_int(9, 13) : r.range_int(14, 15);
            if (r.chance(.015f)) j = r.range_int(16, 17);
            float radius = .217f * heights[j];
            if (crowded(p, radius)) continue;
            InstanceState state;
            state.instance_id = i + 1;
            state.weathering = r.range(.015f, .14f);
            Vec3 base_tint = j >= 16 ? Vec3{.69, .48, .47} : Vec3{r.range(.52f, .83f), .91f, .87};
            state.tint_scale = base_tint * r.range(.61f, 1.09f);
            float width = r.range(.91f, 1.2f);
            float yaw = r.uniform() * kTwoPi;
            float h_scale = r.range(.94f, 1.05f);
            place(scene, pines[j], Mat4::translation(xyz(p, l.z - .1f)) * Mat4::rotation_z(yaw) *
                  Mat4::scale({width, width, h_scale}), state);
            canopy.push_back({p, radius * width});
            total += needles[j];
        }
        std::cout << canopy.size() << " pines from " << pines.size() << " prototypes, " << total << " needles\n";

        for (size_t i = 0; i < hardwoods.size(); ++i)
            broadleaf(hardwoods[i], seed.child("hardwood", i), i < 6 ? Guild::Oak :
                      i < 9 ? Guild::Willow : Guild::Manzanita);
        std::array<int, 3> counts{};
        for (int i = 0; i < 15000; ++i) {
            Rng r(seed.child("understory site", i));
            Vec2 p = site(swath + Vec2{r.range(-255, 255), r.range(-180, 180)});
            bool riparian = i >= 13800;
            if (riparian) {
                p.y = r.range(-240, 240);
                float side_c = r.chance(.5f) ? 1.f : -1.f;
                p.x = creekX(p.y) + side_c * (creekWidth(p.y) + r.range(.4f, 9));
            }
            Land l = w.sample(p);
            bool oak = i < 5600;
            if (l.drive < (oak ? 5 : 3) || l.yard < (oak ? 8 : 2) || l.bank < (oak ? 6.f : riparian ? .65f : 2.f) ||
                l.road < (oak ? 7.4f : 5.2f) || (std::abs(p.x) < 8 && std::abs(p.y) < 15)) continue;
            float scrub = field(p + w.offset, 17, 3);
            float probability = oak ? .19f + .29f * l.moisture - .14f * l.grove - .16f * l.stone :
                                riparian ? .25f + .8f * scrub : .24f + .91f * scrub + (l.road < 10 ? .21f : 0);
            if (!r.chance(probability)) continue;
            float s = r.range(.56f, 1.29f) * (riparian ? .83f : 1);
            if (oak && crowded(p, 4 * s)) continue;
            if (oak) canopy.push_back({p, 4 * s});
            int j = oak ? r.range_int(0, 5) : riparian ? r.range_int(6, 8) : r.range_int(9, 11);
            InstanceState state;
            Vec3 hw_tint{r.range(.72f, 1.15f), 1, r.range(.78f, 1.19f)};
            state.tint_scale = hw_tint * r.range(.69f, 1.19f);
            float yaw_h = r.uniform() * kTwoPi;
            float sz_h = s * r.range(.79f, 1.12f);
            place(scene, hardwoods[j], Mat4::translation(xyz(p, l.z - .07f)) *
                  Mat4::rotation_z(yaw_h) * Mat4::scale({s, s, sz_h}), state);
            ++counts[oak ? 0 : riparian ? 1 : 2];
        }
        std::cout << counts[0] << " oaks, " << counts[1] << " willows, " << counts[2] << " manzanitas\n";
    }
};

void terrain(RenderScene& scene, const Watershed& w, const Forest& trees, Seed seed) {
    auto& m = scene.terrain;
    auto& lib = scene.materials;
    auto hay = spectrum(lib, B::SierraSoil, "cured annual grass", {.244, .19, .109}, .348f);
    auto straw = spectrum(lib, B::SierraSoil, "wild oats", {.30, .25, .154}, .401f);
    auto loam = spectrum(lib, B::SierraSoil, "thin grass over loam", {.175, .133, .083}, .239f);
    auto turf = spectrum(lib, B::PineDuffLitter, "green sward", {.104, .13, .047}, .361f);
    auto sedge = spectrum(lib, B::DampSoil, "wet sedge", {.069, .115, .034}, .409f);
    auto litter = spectrum(lib, B::PineDuffLitter, "shaded duff", {.069, .049, .029}, .138f);
    auto grit = spectrum(lib, B::GravelRoad, "decomposed granite", {.263, .232, .182}, .31f);

    constexpr float pitch = .4f;
    constexpr int nx = 1451, ny = 1151;
    constexpr Vec2 corner = swath - Vec2{290, 230};
    std::vector<float> shade(nx * ny);
    for (auto c : trees.canopy) {
        Vec2 center = (xy(world.transform_vector(xyz(c.point))) - corner) / pitch;
        float span = 1.65f * c.radius / pitch;
        for (int y = std::max(0, int(center.y - span)); y <= center.y + span && y < ny; ++y)
            for (int x = std::max(0, int(center.x - span)); x <= center.x + span && x < nx; ++x)
                shade[y * nx + x] += 1 - smoothstep(.12f * span, span, length(center - Vec2{float(x), float(y)}));
    }

    m.positions.resize(nx * ny);
    m.attrs.resize(nx * ny);
    m.indices.reserve(6 * (nx - 1) * (ny - 1));
    m.face_materials.reserve(2 * (nx - 1) * (ny - 1));
    std::vector<Land> land(nx * ny);
    for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
        int i = y * nx + x;
        Rng r(seed.child(i));
        Vec2 en = corner + (Vec2{float(x), float(y)} + r.disk() * .23f) * pitch;
        land[i] = w.sample(site(en));
        m.positions[i] = xyz(en, datum + land[i].z);
        if (x && y) quad(m, i - nx - 1, i - nx, i, i - 1, 0);
    }
    geom_ops::compute_normals(m);
    std::vector<MaterialId> cover(nx * ny);
    for (int i = 0; i < nx * ny; ++i) {
        auto& l = land[i];
        Vec2 p = site(xy(m.positions[i]));
        float grain = field(p, .9f, 9);
        float patch = fbm(xyz(p / 9, 5), 4) + .27f * grain;
        float slope = 1 - m.normals[i].z;
        float duff = shade[i] + .29f * l.grove + .5f * patch;
        float soil = .66f * patch + .4f * field(p, 29, 4) - .1f * l.grove - 1.5f * slope;
        soil += .26f * (hash_float(i) - .5f);
        auto& a = m.attrs[i];
        a.height_above_ground = 0;
        a.color_jitter = .81f * grain + 1.08f * patch;
        a.moisture = .22f * l.moisture;
        MaterialId id = soil > .17f ? straw : soil > -.11f ? hay : soil > -.33f ? loam : mat_id(B::SierraSoil);
        if (l.moisture - .6f * patch > .55f) id = turf;
        if (duff > .41f) id = duff > .85f ? litter : mat_id(B::PineDuffLitter);
        if (l.stone + 1.7f * slope + .37f * patch > .68f && l.z > 4)
            id = mat_id(duff > .53f ? B::SierraGraniteMossy : B::SierraGranite);
        float bar = 1.8f + 3 * patch + 1.55f * std::copysign(1.f, l.channel) * std::sin(p.y * .18f);
        if (l.bank < 5.1f + 5 * patch) id = sedge;
        if (l.bank < bar) id = grain > -.15f ? grit : mat_id(B::GravelRoad);
        if (l.bank < .38f + .65f * grain) id = mat_id(B::DampSoil);
        if (l.bank < 0) id = grit;

        float apron = std::min({length((p - Vec2{63, 34}) * Vec2{.78f, 1}) - 9,
                                length((p - barn) * Vec2{.68f, 1}) - 6, length(p - house) - 6.7f});
        apron += 4.6f * patch;
        float track = l.drive + .39f * grain;
        float driveWidth = 1.86f + 2.7f * (1 - smoothstep(3, 8, l.road));
        if (apron < 1.3f) id = soil > 0 ? hay : loam;
        if (track < driveWidth + .51f || apron < 0) {
            id = patch > -.17f ? mat_id(B::GravelRoad) : loam;
            if (track < driveWidth || apron < -3.1f) {
                id = grit;
                a.color_jitter -= .83f * (1 - smoothstep(.02f, .46f, std::abs(l.drive - .86f)));
            }
        }
        if (l.road < 4.94f + 1.1f * patch) id = mat_id(B::GravelRoad);
        cover[i] = id;
    }
    for (size_t i = 0; i < m.triangle_count(); ++i) {
        auto t = m.indices.data() + 3 * i;
        m.face_materials[i] = cover[cover[t[0]] == cover[t[2]] ? t[0] : t[1]];
    }
    auto bounds = geom_ops::compute_mesh_bounds(m);
    std::cout << m.triangle_count() << " terrain triangles, " << bounds.min.z << " to " << bounds.max.z << " m ASL\n";
}

void scatter(RenderScene& scene, const Watershed& w, Seed seed) {
    auto& groups = scene.terrain_instances;
    auto add = [&](Prototype proto) {
        groups.push_back({uint32_t(scene.terrain_prototypes.size()), {}, {}});
        scene.terrain_prototypes.push_back(std::move(proto));
    };
    constexpr int rocks = 16;
    for (int i = 0; i < rocks; ++i) {
        RockOptions o;
        o.subdivisions = i < 8 ? 3 : 1;
        o.fracture_strength = .48f;
        o.fracture_planes = 14;
        o.ridge_strength = .26f;
        Prototype block;
        block.meshes.push_back(geom_ops::make_displaced_rock(seed.child("joint", i), Vec3(1), o));
        add(std::move(block));
    }
    auto stone = [&](Rng& r, Vec2 p, float z, Vec3 axes, float angle) {
        int j = axes.x > .55f ? r.range_int(0, 7) : r.range_int(8, 15);
        InstanceState state;
        state.tint_scale = Vec3(r.range(.56f, 1.13f));
        state.weathering = r.range(.01f, .42f);
        groups[j].add(world * Mat4::translation(xyz(p, z)) * Mat4::rotation_z(angle) *
                      Mat4::rotation_y(r.range(-.22f, .22f)) * Mat4::scale(axes), state);
    };

    // Joint sets persist across each bench. Small fragments break away and
    // travel further downhill than the embedded slabs.
    for (int i = 0; i < 2800; ++i) {
        Rng r(seed.child("talus", i));
        Vec2 center = site(swath + Vec2{r.range(-250, 250), r.range(-174, 174)});
        Land l = w.sample(center);
        if (l.bank < 10 || l.yard < 4 || !r.chance(.045f + .67f * l.stone)) continue;
        float radius = r.range(.65f, 1.65f) * (.54f + 1.37f * l.stone);
        float strike = .6f + .52f * field(center, 48, 3);
        Vec2 downhill{l.channel < 0 ? 1.f : -1.f, 0};
        for (int j = 0; j < 18; ++j) {
            float s = radius * (j < 4 ? r.range(.64f, 1.28f) : r.range(.09f, .38f));
            Vec2 p = center + r.disk() * (radius * (j < 4 ? 1.51f : 3)) + downhill * (radius - s);
            Land g = w.sample(p);
            if (g.drive < 3 + s || g.road < 5 + s || g.yard < 2 + s || g.bank < 2 + s) continue;
            Vec3 axes_s{s, s * r.range(.39f, .93f), s * r.range(.31f, .75f)};
            float angle_s = strike + r.range(-.39f, .39f);
            stone(r, p, g.z, axes_s, angle_s);
        }
    }

    // Concentrate bed load at riffles and against the flared returns.
    for (int i = 0; i < 15800; ++i) {
        Rng r(seed.child("cobble", i));
        float y = r.range(-244, 209);
        if (std::abs(y) < 5.6f) continue;
        float bank = r.range(-2.4f, 2.8f);
        Vec2 p{creekX(y) + (r.chance(.5f) ? -1 : 1) * (creekWidth(y) + bank), y};
        Land l = w.sample(p);
        bool riprap = std::abs(y) < 10 && l.bank > .28f;
        float riffle = field(p, 6, 7);
        if (!riprap && !r.chance(.46f + riffle - .17f * std::abs(l.bank))) continue;
        float s = riprap ? r.range(.24f, .63f) : .068f + .57f * std::pow(r.uniform(), 4.f);
        Vec3 axes_c{s, s * .81f, s * r.range(.51f, .97f)};
        float angle_c = r.uniform() * kTwoPi;
        stone(r, p, l.z + .23f * s, axes_c, angle_c);
    }
    size_t stones = 0;
    for (auto& g : groups) stones += g.count();

    for (int i = 0; i < 6; ++i) {
        Rng r(seed.child("bunch", i));
        CurveSet blades;
        blades.material = mat_id(i < 3 ? B::LiveGrass : B::DryGrass);
        for (int j = 0; j < 145; ++j) {
            Vec3 base = xyz(r.disk() * .21f, -.083f);
            Vec2 tip_xy = r.disk() * .47f;
            float tip_z = r.range(.19f, .75f);
            Vec3 tip = base + xyz(tip_xy, tip_z);
            blades.add_strand({base, lerp(base, tip, .63f) + up * .16f, tip},
                              {.009f, .006f, .0006f}, r.range(-.91f, .88f));
        }
        Prototype bunch;
        bunch.curves.push_back(std::move(blades));
        add(std::move(bunch));
    }
    int tufts = 0;
    for (int i = 0; i < 58000; ++i) {
        Rng r(seed.child("grass", i));
        Vec2 p = site(swath + Vec2{r.range(-236, 236), r.range(-163, 163)});
        if (i < 14500) {
            p.y = r.range(-237, 202);
            float side_g = r.chance(.5f) ? -1.f : 1.f;
            p.x = creekX(p.y) + side_g * (creekWidth(p.y) + r.range(.15f, 6));
        }
        Land l = w.sample(p);
        if (l.drive < 2.36f || l.yard < 0 || l.bank < .08f || l.road < 4.55f ||
            !r.chance(.68f + field(p, 4, 15) - .55f * l.stone)) continue;
        bool green = l.bank < 5 || l.moisture > .6f;
        float scale = r.range(.47f, 1.31f);
        int gi = r.range_int(0, 2);
        float yaw_g = r.uniform() * kTwoPi;
        groups[rocks + (green ? 0 : 3) + gi].add(
            world * Mat4::translation(xyz(p, l.z)) * Mat4::rotation_z(yaw_g) * Mat4::scale(scale));
        ++tufts;
    }

    TubeGraph deadwood;
    int logs = 0;
    for (int i = 0; i < 680; ++i) {
        Rng r(seed.child("windthrow", i));
        Vec2 p = site(swath + Vec2{r.range(-245, 245), r.range(-170, 170)});
        float az_w = r.range(0, kTwoPi);
        Vec2 delta = direction(az_w) * r.range(3, 11);
        Land a = w.sample(p), b = w.sample(p + delta);
        if (std::min(a.road, b.road) < 6 || std::min(a.drive, b.drive) < 4 ||
            std::min(a.yard, b.yard) < 5 || std::min(a.bank, b.bank) < 0 ||
            !r.chance(.19f + .45f * a.grove)) continue;
        float radius = r.range(.11f, .33f);
        auto mat = mat_id(r.chance(.6f) ? B::WeatheredTimber : B::PonderosaBarkOuter);
        Vec3 foot = world.transform_point(xyz(p, a.z + .71f * radius));
        Vec3 tip = world.transform_point(xyz(p + delta, b.z + .34f * radius));
        int node = deadwood.add_node({foot, radius, -1, mat});
        for (int j = 1; j <= 6; ++j) {
            Vec3 here = lerp(foot, tip, j / 6.f);
            node = deadwood.add_node({here, radius * (1 - .10f * j), node, mat});
            if (r.chance(.71f)) {
                Vec3 dir_d = r.unit_sphere();
                float len_d = r.range(.21f, .93f);
                deadwood.add_node({here + dir_d * len_d, .032f, node, mat, 0, 1});
            }
        }
        ++logs;
    }
    Prototype timber;
    timber.meshes.push_back(geom_ops::mesh_tube_graph(deadwood, {8, 5, 1}, seed.child("fallen")));
    add(std::move(timber));
    groups.back().add({});
    std::cout << stones << " rocks, " << tufts << " grass clumps, " << logs << " logs\n";
}

void parkedPickup(AssetGeometry& a) {
    auto& m = a.meshes.emplace_back();
    auto paint = spectrum(a.custom_materials, B::StandingSeamSteel, "ivory enamel", {.43, .411, .349}, .47f);
    auto frame = Mat4::translation({58.6f, 33.1f, yardZ}) * Mat4::rotation_z(.32f);
    auto panel = [&](Vec3 p, Vec3 size, MaterialId material, float pitch = 0) {
        geom_ops::append_mesh(m, geom_ops::make_beveled_box(size * .5f, .028f, material),
                              frame * Mat4::translation(p) * Mat4::rotation_y(pitch));
    };
    auto dark = mat_id(B::DarkInterior);
    panel({0, 0, .6f}, {5.3f, 1.93f, .52f}, paint);
    panel({-1.09f, 0, 1}, {3.13f, 1.96f, .38f}, paint);
    panel({-.5f, 0, 1.47f}, {1.77f, 1.8f, .63f}, mat_id(B::StandingSeamSteel));
    panel({-1.63f, 0, 1.46f}, {.09f, 1.8f, .91f}, mat_id(B::ArchitecturalGlass), .77f);
    panel({-.43f, 0, 1.84f}, {1.85f, 1.84f, .115f}, paint);
    panel({1.48f, 0, .87f}, {2.16f, 1.76f, .086f}, dark);
    panel({2.58f, 0, 1.04f}, {.13f, 1.94f, .43f}, paint);
    for (float side : {-1.f, 1.f}) {
        panel({1.5f, side * .91f, 1.04f}, {2.17f, .13f, .43f}, paint);
        panel({-.61f, side * .91f, 1.45f}, {.085f, .08f, .72f}, paint);
        panel({-1.29f, side * 1.04f, 1.42f}, {.19f, .27f, .13f}, dark);
        for (float x : {-1.76f, 1.68f})
            geom_ops::append_mesh(m, geom_ops::make_cylinder(.4f, .4f, .28f, 16, 1, dark),
                                  frame * Mat4::translation({x, side * 1.015f, .39f}) *
                                  Mat4::rotation_x(side * kHalfPi));
    }
}

void outbuilding(AssetGeometry& a, const Watershed& w, Seed seed) {
    auto& m = a.meshes.emplace_back();
    auto zinc = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    zinc.name = "oxidized zinc";
    zinc.roughness = .56f;
    zinc.metallic = .69f;
    zinc.reflectance = Spectrum12::from_rgb_and_nir({.22, .245, .25}, .24f);
    auto roofMat = a.custom_materials.register_material(zinc);
    auto frame = Mat4::translation(xyz(barn, yardZ)) * Mat4::rotation_z(barnYaw);
    auto box = [&](Vec3 p, Vec3 size, B material, float tint = 0) {
        geom_ops::append_mesh(m, geom_ops::make_box(size * .5f, mat_id(material)),
                              frame * Mat4::translation(p), tint);
    };
    box({0, 0, 0}, {12, 7.4f, .43f}, B::CastConcrete);
    box({0, 0, 1.8f}, {11.5f, 7.1f, 3.4f}, B::DarkInterior);
    for (float side : {-1.f, 1.f}) {
        for (int i = -25; i <= 25; ++i)
            box({i * .235f, side * 3.62f, 1.86f}, {.23f, .095f, 3.49f}, B::WeatheredTimber, hash_float(i + 25) - .6f);
        for (int i = -15; i <= 15; ++i) {
            if (side < 0 && std::abs(i) < 8) continue;
            float h = 4.7f - .079f * std::abs(i);
            box({side * 5.97f, i * .235f, .14f + h / 2}, {.09f, .23f, h}, B::WeatheredTimber);
        }
        // Corrugations run down the pitch. Overlapping sheets vary in oxidation.
        for (int j = 0; j < 12; ++j) {
            auto sheet = geom_ops::make_corrugated_sheet(1.093f, 4.38f, .011f, .077f, .002f, 144, 3,
                                                         roofMat);
            auto roof = Mat4::translation({(j - 5.5f) * 1.09f, side * 2.053f, 4.28f}) *
                        Mat4::rotation_x(-side * .345f);
            geom_ops::append_mesh(m, sheet, frame * roof, Rng(seed.child("panel", j)).range(-.79f, .19f));
        }
    }
    box({0, 0, 5.04f}, {13.2f, .26f, .097f}, B::StandingSeamSteel);
    auto tank = spectrum(a.custom_materials, B::DefaultNeutral, "green water tank", {.047, .087, .068}, .122f);
    auto cistern = frame * Mat4::translation({4.74f, -5.45f, -.17f});
    geom_ops::append_mesh(m, geom_ops::make_cylinder(1.24f, 1.24f, 2.66f, 32, 1, tank), cistern);
    geom_ops::append_mesh(m, geom_ops::make_cylinder(1.26f, .39f, .28f, 32, 1, tank),
                          cistern * Mat4::translation(up * 2.66f));
    geom_ops::append_mesh(m, geom_ops::make_cylinder(.4f, .4f, .1f, 16, 1, mat_id(B::StandingSeamSteel)),
                          cistern * Mat4::translation(up * 2.94f));
    box({-6.06f, 2.46f, 1.75f}, {.12f, 2.4f, 3.19f}, B::DarkPaintedWood);
    box({-6.09f, .32f, 3.54f}, {.17f, 6.3f, .12f}, B::RustedSteel);
    // Stacked firewood against the back wall.
    for (int i = 0; i < 156; ++i) {
        Rng r(seed.child("fuel", i));
        auto log = geom_ops::make_cylinder(.094f, .087f, r.range(.42f, .55f), 6, 1, mat_id(B::PonderosaBarkOuter));
        geom_ops::append_mesh(m, log, frame * Mat4::translation({.18f * (i % 26) - 2.4f, 4.73f, .1f + .17f * (i / 26)}) *
                              Mat4::rotation_x(kHalfPi), r.range(-.6f, .7f));
    }
    auto& rails = a.curves.emplace_back();
    rails.material = mat_id(B::WeatheredTimber);
    rails.type = CurveSet::CurveType::RoundBSpline;
    auto fence = [&](Vec2 from, Vec2 to) {
        int n = int(length(to - from) / 2.8f);
        Vec3 prev;
        for (int i = 0; i <= n; ++i) {
            Vec2 p = from + (to - from) * (float(i) / n);
            Vec3 base = xyz(p, w.sample(p).z);
            auto post = geom_ops::make_box({.083f, .083f, .8f}, mat_id(B::WeatheredTimber));
            geom_ops::append_mesh(m, post, Mat4::translation(base + up * .5f));
            if (i) for (float z : {.54f, 1.08f})
                rails.add_strand({prev + up * z, base + up * z}, {.064f, .056f});
            prev = base;
        }
    };
    fence({29, 11}, {43, 7});
    fence({59, 4}, {100, 9});
    fence({100, 9}, {106, 52});
    fence({106, 52}, {75, 57});
    fence({29, 11}, {24, 54});
}

struct Options {
    fs::path assets = "build/assets", out = "renders/sierra_satellite";
    uint64_t seed = 247;
    int spp = 96;
    bool denoise = false;
    bool atmo_showcase = false;
    bool toa = false;
    cli::AtcorRange atcor{1.0f, 1.0f};
    ColorProfile color_profile = ColorProfile::Natural;
    AtmospherePreset preset = AtmospherePreset::SierraRural;
    bool preset_explicit = false;
    cli::PluginOptions plugins;
};

SatelliteImage acquire(const RenderScene& scene, const Options& opts, bool aerial,
                       int width_override = 0, int height_override = 0) {
    Vec2 center = aerial ? focus : swath;
    CameraSpec camera;
    camera.width = width_override > 0 ? width_override : (aerial ? 1280 : 1536);
    camera.height = height_override > 0 ? height_override : (aerial ? 800 : 1024);
    camera.up = up;
    camera.orthographic = true;
    camera.gsd_meters = aerial ? .15f : orbitalGsd;
    camera.sensor_altitude_m = aerial ? 12000 : 617000;
    camera.look_at = {center.x, center.y, datum + 5};
    double along = (camera.sensor_altitude_m - camera.look_at.z) * std::tan(deg_to_rad(offNadir));
    camera.position = {center.x, center.y - along, camera.sensor_altitude_m};
    RenderOptions render;
    render.render_nir = true;
    render.seed = opts.seed;
    render.spp = opts.spp;
    render.denoise = opts.denoise;
    render.max_bounces = 4;
    auto result = render_scene(scene, camera, render);
    std::cout << camera.width << 'x' << camera.height << " at " << camera.gsd_meters << " m, "
              << result.root_instances << " root and " << result.child_instances << " shared placements, "
              << result.total_rays << " rays. BVH " << result.build_ms / 1000 << "s, trace "
              << result.trace_ms / 1000 << "s, denoise " << result.denoise_ms / 1000 << "s\n";
    SatelliteSensorSpec sensor;
    sensor.seed = opts.seed;
    sensor.mtf_nyquist = aerial ? .18f : .14f;
    sensor.pansharpen_ratio = aerial ? 2 : 4;
    sensor.snr_ref = 140;
    sensor.bit_depth = 11;
    sensor.dra = !opts.toa;
    sensor.atcor_strength = opts.atcor.sample(opts.seed);
    sensor.color_profile = opts.color_profile;
    return apply_satellite_sensor(result, sensor);
}

void render_oblique(const RenderScene& scene, const Watershed& w, const Options& opts,
                    const fs::path& path, const Vec2& cam_xy, float cam_alt_above_ground,
                    const Vec2& look_xy, float look_alt_above_ground, float vfov_deg, float exposure_ev) {
    CameraSpec cam;
    cam.width = 1280;
    cam.height = 720;
    cam.up = up;
    cam.vfov_deg = vfov_deg;
    Vec3 cam_pos = world.transform_point(xyz(cam_xy, w.sample(cam_xy).z + cam_alt_above_ground));
    Vec3 look_pos = world.transform_point(xyz(look_xy, w.sample(look_xy).z + look_alt_above_ground));
    cam.position = Vec3d(cam_pos);
    cam.look_at = Vec3d(look_pos);
    RenderOptions ro;
    ro.spp = opts.spp;
    ro.max_bounces = 5;
    ro.denoise = true;
    ro.render_nir = false;
    ro.seed = opts.seed;
    auto res = render_scene(scene, cam, ro);
    if (!save_beauty_png(path.string(), res.denoised_hdr, res.width, res.height, exposure_ev))
        throw std::runtime_error("Cannot save " + path.string());
    std::cout << path << " " << res.width << 'x' << res.height << " trace "
              << res.trace_ms / 1000 << "s, denoise " << res.denoise_ms / 1000 << "s\n";
}

SatelliteImage crop(const SatelliteImage& full) {
    // Crop the sampled bands so both views share optics, noise and parallax.
    // The display stretch is subsequently evaluated on each extent.
    SatelliteImage part{1024, 768, {}, {}, full.sensor, full.path_reflectance, full.panel_reflectance,
                        full.gsd_m};
    int x = (full.width - part.width) / 2 + std::lround((focus.x - swath.x) / orbitalGsd);
    int y = (full.height - part.height) / 2 -
            std::lround((focus.y - swath.y) * std::cos(deg_to_rad(offNadir)) / orbitalGsd);
    if (x < 0 || y < 0 || x + part.width > full.width || y + part.height > full.height)
        throw std::out_of_range("Inspection crop falls outside the swath");
    part.rgb.reserve(part.width * part.height);
    part.nir_850.reserve(part.width * part.height);
    for (int j = 0; j < part.height; ++j) {
        int i = (y + j) * full.width + x;
        part.rgb.insert(part.rgb.end(), full.rgb.begin() + i, full.rgb.begin() + i + part.width);
        part.nir_850.insert(part.nir_850.end(), full.nir_850.begin() + i, full.nir_850.begin() + i + part.width);
    }
    return part;
}

void run(const Options& opts) {
    auto start = Clock::now();
    fs::create_directories(opts.out);
    Seed seed = Seed::from_u64(opts.seed);
    RenderScene scene;
    scene.sky.sun_elevation_deg = 48;
    scene.sky.sun_azimuth_deg = -58;
    scene.sky.sun_angular_radius_deg = .267f;
    scene.sky.turbidity = 2.6f;
    auto set_atmosphere = [&](AtmospherePreset preset) {
        scene.sky.atmosphere = make_atmosphere_preset(preset);
        opts.plugins.apply(scene.sky.atmosphere);
        scene.sky.atmosphere.site_elevation_m = datum;
        scene.sky.atmosphere.datum_z_m = datum;
    };
    if (opts.preset_explicit || !opts.plugins.overrides.empty() || !opts.plugins.plugins.empty())
        set_atmosphere(opts.preset);
    AssetGeometry culvert, cottage, works;
    crossing(culvert, opts.assets, seed.child("crossing"));
    Watershed w(culvert, seed.child("valley"));
    place(scene, culvert, {});
    generate(cottage, load(opts.assets, "weathered_brick_house"), seed.child("cottage"));
    place(scene, cottage, Mat4::translation(xyz(house, yardZ)) * Mat4::rotation_z(kPi + houseYaw));
    corridors(works, w);
    outbuilding(works, w, seed.child("barn"));
    parkedPickup(works);
    place(scene, works, {});
    Forest forest;
    forest.grow(scene, w, opts.assets, seed.child("forest"));
    terrain(scene, w, forest, seed.child("ground"));
    scatter(scene, w, seed.child("scatter"));
    std::cout << "Generation " << std::chrono::duration<double>(Clock::now() - start).count() << "s\n";

    auto save = [&](auto writer, const char* file, const SatelliteImage& image) {
        auto path = opts.out / file;
        if (!writer(path, image)) throw std::runtime_error("Cannot save " + path.string());
        std::cout << path << '\n';
    };

    if (opts.atmo_showcase) {
        // Compare distinct parametric atmospheric profiles over the identical 3.61B-needle watershed.
        // Use a gentle partial display correction (atcor 0.25) so atmospheric haze, smoke, and cloud
        // shadows remain physically legible across orbital acquisitions.
        Options sat_opts = opts;
        sat_opts.atcor = {0.25f, 0.25f};

        // 1. AlpineClear (AOD 0.04, dry alpine column)
        scene.sky.sun_elevation_deg = 48;
        scene.sky.sun_azimuth_deg = -58;
        set_atmosphere(AtmospherePreset::AlpineClear);
        auto alpine = acquire(scene, sat_opts, false, 1280, 800);
        save(save_satellite_rgb_png, "01_alpine_clear_rgb.png", alpine);

        // 2. ValleyInversion (1350 m PBL inversion cap, AOD 0.38, PWV 2.6, 6S adjacency scatter)
        set_atmosphere(AtmospherePreset::ValleyInversion);
        auto inversion = acquire(scene, sat_opts, false, 1280, 800);
        save(save_satellite_rgb_png, "02_valley_inversion_rgb.png", inversion);

        // 3. WildfireSmoke (boundary + lofted 2.8 km biomass smoke slab, AOD ~1.15, alpha 1.90, SSA 0.84)
        // RGB is heavily veiled in amber-brown haze while 850 nm CIR cuts cleanly through fine smoke.
        set_atmosphere(AtmospherePreset::WildfireSmoke);
        auto smoke = acquire(scene, sat_opts, false, 1280, 800);
        save(save_satellite_rgb_png, "03_wildfire_smoke_rgb.png", smoke);
        save(save_satellite_cir_png, "03_wildfire_smoke_cir.png", smoke);

        // 4. PartlyCloudyCirrus (broken cumulus casting offset soft cool-blue cloud shadows + 10.5 km cirrus)
        set_atmosphere(AtmospherePreset::PartlyCloudyCirrus);
        scene.sky.atmosphere.adjacency_strength = 0.14f;
        Options cloud_opts = opts;
        cloud_opts.atcor = {0.45f, 0.45f};
        auto cloudy = acquire(scene, cloud_opts, false, 1280, 800);
        save(save_satellite_rgb_png, "04_partly_cloudy_rgb.png", cloudy);

        // 5. Oblique Sierra ridge vistas under MorningValleyFog (low golden sun) and WildfireSmoke
        // Watershed coordinates sit at world z ≈ datum (1060 m ASL), creek around datum - 1.5 m.
        scene.sky.sun_elevation_deg = 11;
        scene.sky.sun_azimuth_deg = 55;
        set_atmosphere(AtmospherePreset::MorningValleyFog);
        scene.sky.atmosphere.fog_top_z_m = 5.5f;
        scene.sky.atmosphere.fog_falloff_m = 6.5f;
        scene.sky.atmosphere.fog_extinction_550 = 0.011f;
        scene.sky.atmosphere.fog_patchiness = 0.55f;
        render_oblique(scene, w, opts, opts.out / "05_oblique_morning_fog.png",
                       {-105, -75}, 34.0f, {38, 28}, 6.0f, 34.0f, 0.25f);

        scene.sky.sun_elevation_deg = 22;
        scene.sky.sun_azimuth_deg = -45;
        set_atmosphere(AtmospherePreset::WildfireSmoke);
        render_oblique(scene, w, opts, opts.out / "06_oblique_wildfire_smoke.png",
                       {-105, -75}, 34.0f, {38, 28}, 6.0f, 34.0f, 0.40f);
        return;
    }

    auto full = acquire(scene, opts, false);
    save(save_satellite_rgb_png, "wv3_030m_rgb.png", full);
    save(save_satellite_cir_png, "wv3_030m_cir.png", full);
    save(save_ndvi_png, "wv3_030m_ndvi.png", full);
    auto part = crop(full);
    save(save_satellite_rgb_png, "wv3_030m_crop_rgb.png", part);
    save(save_satellite_cir_png, "wv3_030m_crop_cir.png", part);
    save(save_satellite_rgb_png, "aerial_015m_rgb.png", acquire(scene, opts, true));
}
} // namespace

int main(int argc, char** argv) try {
    std::cout << std::unitbuf;
    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg = argv[i];
        auto value = [&]() -> std::string_view {
            if (++i == argc) throw std::invalid_argument("Missing value for " + std::string(arg));
            return argv[i];
        };
        auto number = [&](auto& n) {
            auto s = value();
            auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
            if (error != std::errc{} || end != s.data() + s.size())
                throw std::invalid_argument("Invalid value for " + std::string(arg));
        };
        if (arg == "--help") {
            std::cout << "sierra_sat [--assets DIR] [--out DIR] [--seed N] [--spp N] [--denoise]\n"
                      << "           [--atmo-preset NAME] [--atcor 0..1|MIN..MAX] [--toa] [--atmo-showcase]\n"
                      << "           [--color-profile natural|maxar|maxar-pan]\n"
                      << "Capture a 30 cm orbital swath, 1:1 crops and a 15 cm aerial view,\n"
                      << "or run --atmo-showcase to compare parametric atmospheric profiles.\n"
                      << "Presets: alpine, rural, inversion, smoke, cloudy, fog, marine, legacy.\n" << cli::plugin_usage;
            return 0;
        }
        if (arg == "--assets") opts.assets = value();
        else if (arg == "--out") opts.out = value();
        else if (arg == "--seed") number(opts.seed);
        else if (arg == "--spp") number(opts.spp);
        else if (arg == "--denoise") opts.denoise = true;
        else if (arg == "--toa") opts.toa = true;
        else if (arg == "--atcor") opts.atcor = cli::parse_atcor(value());
        else if (arg == "--color-profile") opts.color_profile = parse_color_profile(value());
        else if (arg == "--atmo-showcase") opts.atmo_showcase = true;
        else if (arg == "--atmo-preset") {
            opts.preset = atmosphere_preset(value());
            opts.preset_explicit = true;
        }
        else if (!opts.plugins.parse(arg,value)) throw std::invalid_argument("Unknown option " + std::string(arg));
    }
    if (opts.spp < 1) throw std::invalid_argument("Samples per pixel must be positive");
    run(opts);
} catch (const std::exception& e) {
    std::cerr << "sierra_sat: " << e.what() << '\n';
    return 1;
}
