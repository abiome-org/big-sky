#include "sierra/ground_gen.hpp"
#include "parallel.hpp"

#include <deque>
#include <map>
#include <stdexcept>
#include <string>

namespace sierra::ground {
namespace {
using geom_ops::poisson_disk;
using F = GroundFamily;
using Biome = GroundBiome;

constexpr PartId kSoilPart = 1, kRockPart = 2, kGrassPart = 3, kRoadPart = 5;

struct Traits {
    std::string_view name;
    // Bare materials: linear RGB + 850 nm
    Vec4 soil, rock;
    // Population weights
    float conifer, broadleaf, moss, bunch, scree;
    float litter_floor;  // Litter that lies in the open, away from any mapped canopy
    float gravel_floor, burn_floor;
    // Prototype character
    float cured;         // Dry share of turf blades
    float needle_length; // Metres
};

constexpr std::array<Traits, kGroundBiomeCount> kTraits{{
    {"default", {.094f, .064f, .038f, .15f}, {.205f, .192f, .172f, .235f}, .35f, .35f, .08f, .30f, .04f, .06f, .04f, 0,
            .16f, .085f},
    {"montane_conifer", {.085f, .060f, .038f, .15f}, {.205f, .195f, .178f, .235f}, 1, .02f, .30f, .16f, .06f, .30f, .02f,
            0, .18f, .125f},
    {"temperate_broadleaf", {.062f, .044f, .028f, .13f}, {.150f, .141f, .124f, .19f}, .10f, 1, .20f, .08f, .01f, .28f, 0,
            0, .12f, .060f},
    {"mediterranean_savanna", {.145f, .090f, .050f, .22f}, {.250f, .226f, .182f, .27f}, .05f, .45f, 0, .85f, .05f, .05f,
            .04f, 0, .28f, .090f},
    {"boreal_taiga", {.044f, .032f, .021f, .11f}, {.150f, .148f, .138f, .19f}, .90f, .12f, .75f, .12f, .02f, .34f, 0, 0,
            .16f, .021f},
    {"arid_chaparral", {.205f, .148f, .094f, .27f}, {.225f, .164f, .116f, .26f}, .06f, .14f, 0, .70f, .13f, .02f, .12f, 0,
            .28f, .040f},
    {"post_wildfire_burn", {.070f, .053f, .038f, .13f}, {.168f, .158f, .145f, .20f}, .30f, .05f, 0, .10f, .05f, .06f, .02f,
            .55f, .24f, .110f},
    {"camp_earth", {.135f, .098f, .062f, .21f}, {.196f, .181f, .156f, .23f}, .06f, .10f, 0, .28f, .02f, .02f, .10f, 0, .24f, .080f},
    {"informal_settlement", {.150f, .099f, .060f, .22f}, {.186f, .166f, .141f, .22f}, 0, .08f, 0, .38f, .02f, .02f, .24f,
            0, .27f, .080f},
    {"riparian_valley", {.058f, .044f, .029f, .12f}, {.158f, .152f, .137f, .20f}, .12f, .60f, .42f, .14f, .01f, .10f, .03f,
            0, .12f, .070f},
}};
// How readily each layer of the undergrowth takes hold. The rest is up to light, moisture and the understory mask.
struct Flora {
    float fern, forb, grass, seedling, conifer, broadleaf, bramble, shrub, willow;
    float wild; // plants that need no understory mask
};
constexpr std::array<Flora, kGroundBiomeCount> kFlora{{
    /* default */               {.30f, .60f, .60f, .30f, .30f, .45f, .30f, .50f, .50f, 0},
    /* montane_conifer */       {.70f, .60f, .55f, 1.0f, 1.0f, .08f, .15f, .75f, .60f, 1},
    /* temperate_broadleaf */   {1.0f, .85f, .55f, .05f, .05f, 1.0f, .85f, .55f, .60f, 1},
    /* mediterranean_savanna */ {.04f, .45f, 1.0f, .03f, .04f, .50f, .30f, 1.0f, .50f, 1},
    /* boreal_taiga */          {.60f, .70f, .40f, .90f, 1.0f, .12f, .10f, .80f, .75f, 1},
    /* arid_chaparral */        {0, .20f, .50f, .02f, .04f, .12f, .05f, 1.0f, .30f, 1},
    /* post_wildfire_burn */    {.45f, .80f, .45f, .70f, .06f, .20f, .10f, .40f, .30f, 1},
    /* camp_earth */            {0, .30f, .35f, 0, 0, .10f, .10f, .20f, .15f, .25f},
    /* informal_settlement */   {0, .35f, .35f, 0, 0, .10f, .15f, .20f, .15f, .25f},
    /* riparian_valley */       {.80f, .90f, .90f, .10f, .12f, .60f, .55f, .50f, 1.0f, 1},
}};

const Traits& traits(Biome b) { return kTraits.at(size_t(b)); }

struct Materials {
    MaterialId soil, clod, humus, silt, fines, gravel, buff, charcoal, rock, rock_dark, cobble, cobble_pale, cobble_dark;
    MaterialId needle, needle_old, russet, tan, mold, leaf_bed, wood, bark, cone;
    MaterialId sward, blade, thatch, forb, seed, straw, sedge, moss, moss_tip, lichen;
    MaterialId char_wood, scorched, ash;
    MaterialId fern, herb, stalk, needle_live, leaf_live, leaf_bramble, leaf_shrub, leaf_willow, twig_bark, cane, manzanita, osier;
    MaterialId flower_white, flower_yellow, flower_violet;
    MaterialId foil, wrap_red, wrap_blue, paper, card, lumber, brick, film_white, film_blue, film_clear, glass_green, glass_brown;
};

Materials make_materials(MaterialLibrary& library, const Traits& t) {
    using D = MicroDetailType;
    std::string prefix = "ground/" + std::string(t.name) + "/";
    auto base = [&](const char* name, D detail, Vec4 c, float roughness, float bump, float scale) {
        PhysicalMaterial m;
        m.name = prefix + name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
        m.roughness = roughness;
        m.roughness_variation = .06f;
        m.coat_roughness = .78f;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.thermal_emissivity = .95f;
        m.density_kg_m3 = 1500;
        return m;
    };
    auto mineral = [&](const char* name, Vec4 c, float roughness = .9f, D detail = D::LimeMortar, float scale = 70) {
        return library.set_material(base(name, detail, c, roughness, .26f, scale));
    };
    auto organic = [&](const char* name, D detail, Vec4 c, float roughness, float scale) {
        auto m = base(name, detail, c, roughness, .2f, scale);
        m.density_kg_m3 = 350;
        m.specific_heat_j_kgk = 1600;
        m.combustibility = .85f;
        return library.set_material(std::move(m));
    };
    auto foliage = [&](const char* name, Vec4 c, Vec4 through, bool live) {
        auto m = base(name, D::FoliageNeedle, c, live ? .62f : .80f, .04f, 220);
        m.mat_class = MaterialClass::ThinFoliage;
        m.transmittance = Spectrum12::from_rgb_and_nir(through.xyz(), through.w);
        m.ior = 1.42f;
        m.coat_weight = live ? .10f : 0;
        m.coat_roughness = live ? .42f : .78f;
        m.subsurface = live ? .3f : .12f;
        m.moisture_darkening = .15f;
        m.density_kg_m3 = live ? 850 : 420;
        m.specific_heat_j_kgk = live ? 3000 : 1550;
        m.combustibility = live ? .35f : .97f;
        return library.set_material(std::move(m));
    };
    auto shade = [](Vec4 c, Vec3 rgb, float nir) { return Vec4(c.xyz() * rgb, c.w * nir); };
    auto blend = [](Vec4 a, Vec4 b, float f) { return Vec4(lerp(a.xyz(), b.xyz(), f), lerpf(a.w, b.w, f)); };
    // Broken aggregate is quarried nearby, so it keeps some of the native rock color.
    auto stone = [&](Vec3 c, float nir) { return blend(Vec4(c, nir), t.rock, .4f); };

    Materials m{};
    m.soil = mineral("soil", t.soil, .94f, D::SoilGravel, 55);
    // The soil and duff shaders draw cracks, pebbles and litter at field scale, which suits beds.
    // Loose pieces get plain mineral grain.
    m.clod = mineral("clod", t.soil, .94f, D::LimeMortar, 85);
    m.humus = mineral("humus", blend({.040f, .026f, .016f, .115f}, t.soil, .35f), .95f, D::ForestDuff, 60);
    m.silt = mineral("silt", shade(t.soil, {.72f, .76f, .80f}, .74f), .86f, D::SoilGravel, 70);
    m.fines = mineral("gravel_fines", blend(t.soil, t.rock, .38f), .94f, D::SoilGravel, 60);
    m.gravel = mineral("gravel", stone({.172f, .163f, .148f}, .20f));
    m.buff = mineral("gravel_buff", stone({.225f, .187f, .139f}, .25f));
    m.charcoal = mineral("gravel_charcoal", stone({.072f, .070f, .067f}, .10f));
    m.rock = mineral("rock", t.rock, .88f, D::LimeMortar, 34);
    m.rock_dark = mineral("rock_dark", shade(t.rock, {.62f, .60f, .58f}, .66f), .90f, D::LimeMortar, 34);
    m.cobble = mineral("cobble", stone({.138f, .134f, .124f}, .175f), .80f, D::LimeMortar, 45);
    m.cobble_pale = mineral("cobble_pale", stone({.232f, .214f, .184f}, .26f), .82f, D::LimeMortar, 45);
    m.cobble_dark = mineral("cobble_dark", {.058f, .058f, .055f, .085f}, .78f, D::LimeMortar, 45);

    m.needle = foliage("needle", {.190f, .098f, .038f, .27f}, {.050f, .028f, .010f, .10f}, false);
    m.needle_old = foliage("needle_weathered", {.105f, .072f, .044f, .20f}, {.020f, .014f, .008f, .06f}, false);
    m.russet = foliage("leaf_russet", {.118f, .062f, .032f, .25f}, {.050f, .022f, .008f, .13f}, false);
    m.tan = foliage("leaf_tan", {.176f, .121f, .070f, .27f}, {.062f, .040f, .018f, .14f}, false);
    m.mold = organic("leaf_mold", D::LimeMortar, blend({.050f, .031f, .018f, .13f}, t.soil, .35f), .95f, 48);
    m.leaf_bed = organic("leaf_bed", D::ForestDuff, blend({.052f, .033f, .019f, .14f}, t.soil, .30f), .95f, 60);
    m.wood = organic("twig", D::WoodGrain, {.112f, .082f, .056f, .21f}, .90f, 90);
    m.bark = organic("bark", D::BarkFissure, {.108f, .060f, .036f, .19f}, .93f, 60);
    m.cone = organic("cone", D::BarkFissure, {.120f, .066f, .030f, .21f}, .86f, 90);

    m.sward = organic("sward", D::FoliageNeedle, {.036f, .038f, .018f, .30f}, .95f, 180);
    m.blade = foliage("blade", blend({.066f, .108f, .032f, .48f}, {.120f, .122f, .050f, .42f},
            smoothstep(.17f, .30f, t.cured)), {.042f, .076f, .016f, .34f}, true);
    m.thatch = foliage("thatch", {.260f, .188f, .088f, .28f}, {.090f, .064f, .026f, .16f}, false);
    m.forb = foliage("forb", {.054f, .104f, .030f, .50f}, {.030f, .062f, .012f, .33f}, true);
    m.seed = foliage("seed_head", {.225f, .158f, .080f, .28f}, {.050f, .034f, .016f, .12f}, false);
    m.straw = foliage("straw", {.305f, .218f, .098f, .28f}, {.110f, .076f, .030f, .16f}, false);
    m.sedge = foliage("sedge", {.042f, .094f, .024f, .46f}, {.030f, .070f, .012f, .32f}, true);
    m.moss = organic("moss", D::LimeMortar, {.024f, .034f, .008f, .36f}, .95f, 130);
    m.moss_tip = foliage("moss_tip", {.060f, .088f, .016f, .44f}, {.036f, .048f, .008f, .29f}, true);
    m.lichen = organic("lichen", D::LimeMortar, {.112f, .130f, .088f, .38f}, .95f, 160);

    m.char_wood = organic("char", D::WoodGrain, {.017f, .015f, .014f, .028f}, .93f, 120);
    m.scorched = mineral("scorched_soil", {.036f, .030f, .025f, .05f}, .95f, D::SoilGravel, 60);
    m.ash = mineral("ash", {.150f, .142f, .130f, .175f}, .96f, D::LimeMortar, 90);

    // Shade leaves are thin and pass much of the light. In dry country leaves turn stiff, pale and grey.
    float dry = smoothstep(.17f, .30f, t.cured);
    m.fern = foliage("fern", {.052f, .100f, .024f, .47f}, {.048f, .104f, .014f, .38f}, true);
    m.herb = foliage("herb", blend({.050f, .098f, .028f, .49f}, {.090f, .112f, .050f, .44f}, dry),
            {.044f, .094f, .016f, .37f}, true);
    m.stalk = foliage("stalk", {.098f, .108f, .044f, .42f}, {.020f, .026f, .008f, .15f}, true);
    m.needle_live = foliage("needle_live", {.036f, .066f, .026f, .42f}, {.012f, .022f, .006f, .18f}, true);
    m.leaf_live = foliage("leaf_live", blend({.056f, .104f, .028f, .50f}, {.066f, .082f, .038f, .42f}, dry),
            {.056f, .110f, .014f, .38f}, true);
    m.leaf_bramble = foliage("leaf_bramble", {.044f, .080f, .026f, .46f}, {.038f, .076f, .012f, .35f}, true);
    m.leaf_shrub = foliage("leaf_shrub", blend({.044f, .076f, .028f, .45f}, {.092f, .110f, .066f, .43f}, dry),
            {.026f, .046f, .010f, .28f}, true);
    m.leaf_willow = foliage("leaf_willow", {.080f, .112f, .052f, .47f}, {.050f, .086f, .020f, .34f}, true);
    m.twig_bark = organic("twig_bark", D::BarkFissure, {.092f, .070f, .050f, .20f}, .90f, 120);
    m.cane = organic("cane", D::WoodGrain, {.118f, .062f, .044f, .26f}, .72f, 90);
    m.manzanita = organic("shrub_bark", D::WoodGrain, blend({.088f, .066f, .050f, .20f}, {.142f, .058f, .036f, .26f}, dry),
            .68f, 80);
    m.osier = organic("osier", D::WoodGrain, {.150f, .108f, .050f, .28f}, .66f, 80);
    m.flower_white = foliage("flower_white", {.62f, .61f, .56f, .60f}, {.20f, .20f, .18f, .22f}, false);
    m.flower_yellow = foliage("flower_yellow", {.66f, .42f, .030f, .58f}, {.20f, .12f, .008f, .24f}, false);
    m.flower_violet = foliage("flower_violet", {.175f, .110f, .43f, .55f}, {.060f, .036f, .150f, .24f}, false);

    // Rubbish weathers: colours bleach and dust settles on everything.
    auto litter = [&](const char* name, D detail, Vec4 c, float roughness, float through = 0) {
        auto m = base(name, detail, c, roughness, .12f, 45);
        if (through > 0) {
            m.mat_class = MaterialClass::ThinFoliage;
            m.transmittance = Spectrum12::from_rgb_and_nir(c.xyz() * through, c.w * through);
            m.coat_weight = .35f;
            m.coat_roughness = .28f;
            m.density_kg_m3 = 920;
        }
        m.combustibility = through > 0 ? .8f : 0;
        return library.set_material(std::move(m));
    };
    m.foil = litter("foil", D::None, {.42f, .41f, .39f, .44f}, .36f);
    m.wrap_red = litter("wrapper_red", D::None, {.300f, .052f, .040f, .38f}, .44f);
    m.wrap_blue = litter("wrapper_blue", D::None, {.062f, .130f, .285f, .34f}, .46f);
    m.paper = litter("paper", D::None, {.440f, .420f, .370f, .52f}, .88f, .25f);
    m.card = litter("cardboard", D::WoodGrain, {.285f, .192f, .112f, .42f}, .92f);
    m.lumber = litter("lumber", D::WoodGrain, {.270f, .192f, .118f, .40f}, .86f);
    m.brick = litter("brick", D::LimeMortar, {.235f, .098f, .062f, .30f}, .93f);
    m.film_white = litter("film_white", D::None, {.46f, .46f, .44f, .50f}, .50f, .65f);
    m.film_blue = litter("film_blue", D::None, {.070f, .185f, .330f, .42f}, .50f, .60f);
    m.film_clear = litter("film_clear", D::None, {.150f, .180f, .180f, .20f}, .26f, 1.8f);
    m.glass_green = litter("glass_green", D::None, {.030f, .072f, .034f, .10f}, .10f);
    m.glass_brown = litter("glass_brown", D::None, {.070f, .032f, .012f, .10f}, .10f);
    return m;
}

Vec3 xyz(Vec2 p, float z = 0) { return {p.x, p.y, z}; }
Vec3 heading(float a, float z = 0) { return {std::cos(a), std::sin(a), z}; }
float turn(Rng& rng) { return kTwoPi * rng.uniform(); }

// An outline whose radius wanders with direction, so no footprint reads as a disc.
struct Outline {
    float radius, a, b, c;
    Outline(Rng& rng, float r) : radius(r) {
        a = turn(rng);
        b = turn(rng);
        c = turn(rng);
    }
    // 0 at the centre, 1 on the outline
    float at(Vec2 p) const {
        float t = std::atan2(p.y, p.x);
        float edge = .90f + .10f * std::sin(2 * t + a) + .07f * std::sin(3 * t + b) + .05f * std::sin(7 * t + c);
        return length(p) / (radius * edge);
    }
};

// Poisson points with a dense core and a ragged fringe. The spacing opens up until at most `most` remain.
std::vector<Vec2> feathered(Seed seed, const Outline& outline, float spacing, size_t most, float core = .5f) {
    for (int attempt = 0;; ++attempt) {
        Rng rng(seed.child("fringe", attempt));
        std::vector<Vec2> kept;
        for (Vec2 p : poisson_disk(seed.child("points", attempt), Vec2(-outline.radius), Vec2(outline.radius), spacing)) {
            float r = outline.at(p);
            float keep = 1 - .88f * smoothstep(core, 1.05f, r);
            bool chosen = rng.chance(keep);
            if (r < 1.1f && chosen) kept.push_back(p);
        }
        if (kept.size() <= most) return kept;
        spacing *= std::max(1.02f, std::sqrt(float(kept.size()) / float(most)));
    }
}

struct Foundry {
    Prototype proto;
    Mesh broken;  // Faceted: no vertex normals
    Mesh rounded; // Smooth vertex normals
    Mesh leaves;  // Smooth, two-sided, with blade coordinates in uv
    std::deque<CurveSet> strands; // strand() hands out references that must outlive later insertions

    static void vertex(Mesh& m, Vec3 p, float jitter, float ao = 1) {
        SurfaceAttrs a;
        a.color_jitter = clampf(jitter, -1, 1);
        a.ao = ao;
        a.height_above_ground = std::max(0.f, p.z);
        a.sky_exposure = .94f;
        m.positions.push_back(p);
        m.attrs.push_back(a);
    }
    static void face(Mesh& m, uint32_t a, uint32_t b, uint32_t c, MaterialId material, PartId part) {
        Vec3 n = cross(m.positions[b] - m.positions[a], m.positions[c] - m.positions[a]);
        if (!(length_sq(n) > 1e-18f)) return;
        m.indices.insert(m.indices.end(), {a, b, c});
        m.face_materials.push_back(material);
        m.face_parts.push_back(part);
    }

    CurveSet& strand(MaterialId material, PartId part, CurveSet::CurveType type = CurveSet::CurveType::FlatLinear) {
        for (auto& s : strands)
            if (s.material == material && s.part == part && s.type == type) return s;
        auto& s = strands.emplace_back();
        s.material = material;
        s.part = part;
        s.type = type;
        return s;
    }

    // Copy a solid, dropping its frames. Undersides are darkened where stones rest on each other.
    void solid(Mesh& dst, const Mesh& src, const Mat4& xf, MaterialId material, PartId part, float jitter) {
        uint32_t base = dst.positions.size();
        float lo = 1e9f, hi = -1e9f;
        for (Vec3 p : src.positions) {
            float z = xf.transform_point(p).z;
            lo = std::min(lo, z);
            hi = std::max(hi, z);
        }
        for (Vec3 p : src.positions) {
            Vec3 q = xf.transform_point(p);
            vertex(dst, q, jitter, .62f + .38f * smoothstep(0, .6f, (q.z - lo) / std::max(1e-6f, hi - lo)));
        }
        for (size_t i = 0; i < src.indices.size(); i += 3)
            face(dst, base + src.indices[i], base + src.indices[i + 1], base + src.indices[i + 2], material, part);
    }

    struct Stone {
        float size;            // Longest diameter
        float flat = .62f;     // Height / length
        float narrow = .78f;   // Width / length
        int detail = 0;        // Icosphere subdivisions
        float angular = .45f;  // Depth of the cleavage planes
        float rough = .24f;
        float sink = .3f;      // Share of the height below z
        float tilt = .3f;
    };
    void stone(Mesh& dst, Rng& rng, Vec3 at, const Stone& s, MaterialId material, PartId part) {
        RockOptions o;
        o.subdivisions = s.detail;
        o.fracture_planes = s.angular > .1f ? 7 : 1;
        o.fracture_strength = s.angular;
        o.ridge_strength = s.rough;
        o.micro_roughness = .25f * s.rough;
        o.flatten_bottom = 0;
        Seed shape(rng.next_u64());
        float width = s.narrow * rng.range(.8f, 1.2f);
        float height = s.flat * rng.range(.8f, 1.2f);
        float spin = turn(rng), yaw = turn(rng), axis = turn(rng);
        float lean = s.tilt * rng.range(-1, 1);
        float jitter = rng.range(-.9f, .9f);
        auto rock = geom_ops::make_displaced_rock(shape, Vec3(1), o);
        // The spin turns the icosahedral lattice inside the flattened envelope.
        Vec3 half = Vec3{1, width, height} * (.5f * s.size);
        Mat4 xf = Mat4::rotation_axis(heading(axis), lean) * Mat4::rotation_z(yaw) * Mat4::scale(half) *
                  Mat4::rotation_axis(normalize(heading(axis, .7f)), spin);
        at.z += half.z * (1 - 2 * s.sink);
        solid(dst, rock, Mat4::translation(at) * xf, material, part, jitter);
    }

    // A stack of beds split along parallel cleavage planes.
    void slab(Rng& rng, Vec3 at, float size, const Materials& mat) {
        float width = size * rng.range(.5f, .85f), height = size * rng.range(.18f, .42f);
        int sides = rng.range_int(4, 7);
        int beds = rng.range_int(1, 3);
        float yaw = turn(rng), axis = turn(rng);
        float lean = rng.range(.03f, .42f);
        auto material = rng.chance(.74f) ? mat.rock : mat.rock_dark;
        float jitter = rng.range(-.65f, .65f);
        Mat4 xf = Mat4::translation(at + Vec3{0, 0, .04f * height}) * Mat4::rotation_axis(heading(axis), lean) *
                  Mat4::rotation_z(yaw);
        std::vector<Vec2> ring;
        for (int i = 0; i < sides; ++i) {
            float a = kTwoPi * (i + rng.range(-.27f, .27f)) / sides;
            float r = rng.range(.82f, 1.08f);
            ring.push_back({.5f * size * r * std::cos(a), .5f * width * r * std::sin(a)});
        }
        float z = -.5f * height;
        for (int bed = 0; bed < beds; ++bed) {
            float top = bed + 1 == beds ? .5f * height : z + height / beds * rng.range(.75f, 1.2f);
            float inset = bed ? rng.range(.72f, .97f) : 1;
            float dx = bed * rng.range(-.07f, .07f) * size;
            float dy = bed * rng.range(-.07f, .07f) * size;
            float slope = rng.range(-.05f, .05f);
            uint32_t base = broken.positions.size();
            for (float level : {z, top})
                for (Vec2 p : ring) {
                    float batter = level == top ? rng.range(.86f, .99f) : 1;
                    float dz = level == top ? slope * p.x + rng.range(-.02f, .02f) * height : 0;
                    Vec3 q = xf.transform_point({p.x * inset * batter + dx, p.y * inset * batter + dy, level + dz});
                    vertex(broken, q, jitter + .12f * bed, level == top ? 1 : .7f);
                }
            for (int i = 0; i < sides; ++i) {
                uint32_t a = base + i, b = base + (i + 1) % sides;
                face(broken, a, b, b + sides, material, kRockPart);
                face(broken, a, b + sides, a + sides, material, kRockPart);
                if (i > 1) {
                    face(broken, base, base + i, base + i - 1, material, kRockPart);
                    face(broken, base + sides, base + sides + i - 1, base + sides + i, material, kRockPart);
                }
            }
            z = top - .02f * height;
        }
    }

    // A height field on a jittered polar grid. `height` returns z, and `tone` the color jitter at each vertex.
    // A frayed bed loses facets toward its outline, so the ground below shows through before the bed ends.
    template <class Height, class Tone>
    void mound(Mesh& dst, Rng& rng, Vec2 center, float radius, int rings, int sectors, MaterialId material, PartId part,
               Height height, Tone tone, const Outline* fray = nullptr) {
        uint32_t base = dst.positions.size();
        auto put = [&](Vec2 p) { vertex(dst, xyz(p, height(p)), tone(p)); };
        put(center);
        for (int j = 1; j <= rings; ++j)
            for (int i = 0; i < sectors; ++i) {
                float wobble = rng.range(-.32f, .32f), swing = rng.range(-.3f, .3f);
                float r = radius * (j + (j < rings ? wobble : 0)) / rings;
                float a = kTwoPi * (i + .5f * (j & 1) + swing) / sectors;
                put(center + Vec2{std::cos(a), std::sin(a)} * r);
            }
        auto add = [&](uint32_t a, uint32_t b, uint32_t c) {
            // Nothing below the skirt can ever show.
            auto& p = dst.positions;
            if (std::max({p[a].z, p[b].z, p[c].z}) <= -.022f) return;
            Vec3 mid = (p[a] + p[b] + p[c]) / 3;
            if (fray && rng.chance(.95f * smoothstep(.30f, .88f, fray->at({mid.x, mid.y})))) return;
            face(dst, a, b, c, material, part);
        };
        auto id = [&](int j, int i) { return j ? base + 1 + (j - 1) * sectors + (i + sectors) % sectors : base; };
        for (int j = 0; j < rings; ++j)
            for (int i = 0; i < sectors; ++i) {
                if (!j) {
                    add(base, id(1, i), id(1, i + 1));
                } else if (j & 1) { // The next ring is turned back by half a sector
                    add(id(j, i), id(j + 1, i), id(j + 1, i + 1));
                    add(id(j, i), id(j + 1, i + 1), id(j, i + 1));
                } else {
                    add(id(j, i), id(j + 1, i), id(j, i + 1));
                    add(id(j, i + 1), id(j + 1, i), id(j + 1, i + 1));
                }
            }
    }

    // A fallen stick resting near z.
    void twig(Rng& rng, Vec3 at, float length, float radius, MaterialId material, PartId part = kSoilPart) {
        float yaw = turn(rng), rise = rng.range(-.05f, .16f), bend = 0;
        float tint = rng.range(-.8f, .8f);
        std::vector<Vec3> pts;
        std::vector<float> radii;
        Vec3 p = at - heading(yaw) * (.5f * length);
        for (int i = 0; i < 4; ++i) {
            pts.push_back(p);
            radii.push_back(radius * (1 - .19f * i));
            bend += rng.range(-.32f, .32f);
            p += heading(yaw + bend, rise) * (length / 3);
            rise *= .5f;
        }
        strand(material, part, CurveSet::CurveType::RoundBSpline).add_strand(pts, radii, tint);
    }

    // A leaf blade curled along its midrib and cupped across it. Lobes follow from the width profile.
    enum class LeafShape { Ovate, Oak, Maple };
    void leaf(Rng& rng, Vec3 at, float size, LeafShape shape, MaterialId material, PartId part, float curl,
              float pitch_range = .42f) {
        float yaw = turn(rng);
        float pitch = pitch_range * rng.range(-1, 1), roll = pitch_range * rng.range(-1, 1);
        float bend = curl * rng.range(.35f, 1.3f);
        float cup = curl * rng.range(-.15f, .75f);
        bool face_down = rng.chance(.35f);
        float jitter = rng.range(-.85f, .85f);
        Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_y(pitch) * Mat4::rotation_x(roll);
        uint32_t base = leaves.positions.size();
        auto put = [&](float u, float v) {
            // Arc length runs along the midrib, so curled leaves keep their size.
            float a = bend * (u - .5f), k = std::max(1e-3f, std::abs(bend));
            float x = size * std::sin(k * (u - .5f)) / k;
            float z = size * (1 - std::cos(a)) / k + cup * std::abs(v) * size * .8f;
            if (face_down) z = -z + .12f * size * curl;
            vertex(leaves, xf.transform_point({x, v * size, z}), jitter);
            leaves.uvs.push_back({saturate(.5f + v), u});
        };
        auto tri = [&](uint32_t a, uint32_t b, uint32_t c) { face(leaves, base + a, base + b, base + c, material, part); };
        if (shape == LeafShape::Maple) {
            constexpr float lobe[] = {.16f, .43f, .25f, .56f, .27f, .62f, .27f, .56f, .25f, .43f, .16f};
            put(.24f, 0);
            for (int i = 0; i < 11; ++i) {
                float a = 2.62f * (i - 5) / 5, r = lobe[i] * rng.range(.88f, 1.1f);
                put(.34f + r * std::cos(a), r * std::sin(a));
            }
            for (int i = 1; i < 11; ++i) tri(0, i, i + 1);
            return;
        }
        bool oak = shape == LeafShape::Oak;
        int n = oak ? 6 : 3;
        for (int i = 0; i <= n; ++i) {
            float u = float(i) / n;
            float w = .27f * std::sqrt(std::max(0.f, std::sin(kPi * std::min(1.f, .05f + .95f * u))));
            if (oak) w *= i & 1 ? 1.12f : .55f;
            w = std::max(w, .012f);
            float left = w * rng.range(.88f, 1.1f), right = w * rng.range(.88f, 1.1f);
            put(u, -left);
            put(u, 0);
            put(u, right);
        }
        for (int i = 0; i < n; ++i)
            for (uint32_t s = 0; s < 2; ++s) {
                uint32_t a = 3 * i + s;
                tri(a, a + 3, a + 4);
                tri(a, a + 4, a + 1);
            }
    }

    // Let the leaf that begins at vertex `first` down until it touches the ground, `gap` above it when others lie beneath.
    template <class Height>
    void settle(size_t first, float gap, Height height) {
        float clear = 1e9f;
        for (size_t i = first; i < leaves.positions.size(); ++i) {
            Vec3 v = leaves.positions[i];
            clear = std::min(clear, v.z - std::max(0.f, height(Vec2{v.x, v.y})));
        }
        for (size_t i = first; i < leaves.positions.size(); ++i) {
            leaves.positions[i].z += gap - clear;
            leaves.attrs[i].height_above_ground = std::max(0.f, leaves.positions[i].z);
        }
    }

    // One arched grass blade rooted below grade.
    void blade(CurveSet& set, Vec3 root, Vec3 lean, float height, float radius, float tint, int spans = 2,
               float droop = 0, float depth = .022f) {
        std::vector<Vec3> pts;
        std::vector<float> radii;
        for (int i = 0; i <= spans; ++i) {
            float t = float(i) / spans;
            float z = height * (t * (1 + .45f * (1 - t)) - droop * t * t * t) - depth * (1 - t);
            pts.push_back(root + lean * (t * t * .8f + .2f * t) + Vec3{0, 0, z});
            radii.push_back(radius * (i == spans ? .12f : 1 - .22f * t));
        }
        set.add_strand(pts, radii, tint);
    }

    Prototype finish(std::string name) {
        proto.name = std::move(name);
        for (Mesh* m : {&broken, &rounded, &leaves}) {
            if (m->indices.empty()) continue;
            // Culled skirts leave unused vertices behind.
            std::vector<uint32_t> remap(m->positions.size(), ~0u);
            Mesh packed;
            for (auto i : m->indices) {
                if (remap[i] == ~0u) {
                    remap[i] = packed.positions.size();
                    packed.positions.push_back(m->positions[i]);
                    packed.attrs.push_back(m->attrs[i]);
                    if (!m->uvs.empty()) packed.uvs.push_back(m->uvs[i]);
                }
                packed.indices.push_back(remap[i]);
            }
            packed.face_materials = std::move(m->face_materials);
            packed.face_parts = std::move(m->face_parts);
            packed.default_material = packed.face_materials.front();
            packed.default_part = packed.face_parts.front();
            packed.double_sided = m == &leaves;
            if (m != &broken) geom_ops::compute_normals(packed);
            packed.positions.shrink_to_fit();
            packed.normals.shrink_to_fit();
            packed.uvs.shrink_to_fit();
            packed.attrs.shrink_to_fit();
            packed.indices.shrink_to_fit();
            packed.face_materials.shrink_to_fit();
            packed.face_parts.shrink_to_fit();
            proto.meshes.push_back(std::move(packed));
        }
        for (auto& s : strands) {
            if (s.empty()) continue;
            s.vertices.shrink_to_fit();
            s.indices.shrink_to_fit();
            s.vertex_tints.shrink_to_fit();
            s.vertex_v.shrink_to_fit();
            proto.curves.push_back(std::move(s));
        }
        proto.meshes.shrink_to_fit();
        proto.curves.shrink_to_fit();
        return std::move(proto);
    }
};

struct Recipe {
    const Traits& biome;
    const Materials& mat;
    Seed seed;
    int variant;
    float radius;
    bool forbs;
};

// Fractal relief with its own origin for every prototype.
struct Relief {
    Vec3 origin;
    explicit Relief(Rng& rng) {
        Vec3 d = rng.unit_sphere();
        origin = d * 53;
    }
    float operator()(Vec2 p, float frequency, int octaves = 3) const {
        return fbm(xyz(p) * frequency + origin, octaves);
    }
};

void soil_clods(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    // One or two crusted rises, then crumbs that gather on and around them.
    int rises = 1 + r.variant % 2;
    std::vector<Vec3> hills; // xy and reach
    for (int i = 0; i < rises; ++i) {
        float a = turn(rng), d = r.radius * rng.range(.08f, .42f), reach = r.radius * rng.range(.30f, .46f);
        hills.push_back({d * std::cos(a), d * std::sin(a), reach});
        Vec2 c{hills.back().x, hills.back().y};
        float top = rng.range(.016f, .034f);
        f.mound(f.broken, rng, c, reach, 6, 17, r.mat.soil, kSoilPart,
                [&](Vec2 p) {
                    float u = length(p - c) / reach + .34f * relief(p, 9);
                    return top * (1 - smoothstep(.05f, .88f, u)) * (1 + .75f * relief(p, 26, 2)) - .03f * smoothstep(.55f, 1, u);
                },
                [&](Vec2 p) { return .8f * relief(p, 14); });
    }
    for (Vec2 p : feathered(r.seed.child("clods"), outline, .080f, 65, .45f)) {
        float mound = 0;
        for (Vec3 h : hills) mound = std::max(mound, 1 - length(p - Vec2{h.x, h.y}) / h.z);
        float core = 1 - saturate(outline.at(p));
        float u = rng.uniform();
        float size = .013f + (.022f + .036f * core) * u * u + .010f * u;
        bool pebble = rng.chance(.34f);
        Foundry::Stone s{.size = size};
        s.detail = size > .042f;
        if (pebble) {
            s.sink = .40f + .15f * u;
            s.angular = .32f;
            s.rough = .16f;
            s.flat = .58f;
        } else { // Clods crumble to blunt, porous lumps
            s.angular = .38f;
            s.rough = .46f;
            s.flat = .74f;
            s.sink = .36f;
        }
        MaterialId stone = rng.chance(.5f) ? r.mat.gravel : r.mat.buff;
        f.stone(f.broken, rng, xyz(p, .018f * saturate(1.4f * mound)), s, pebble ? stone : r.mat.clod, kSoilPart);
    }
}

void gravel_carpet(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .30f * relief(p, 11);
        return .007f * (1 - smoothstep(.1f, .8f, u)) + .022f * relief(p, 19) - .003f - .03f * smoothstep(.5f, .95f, u);
    };
    f.mound(f.broken, rng, {}, r.radius, 11, 30, r.mat.fines, kSoilPart, bed,
            [&](Vec2 p) { return -.25f + .9f * relief(p, 17); }, &outline);
    for (Vec2 p : feathered(r.seed.child("stones"), outline, .044f, 120, .6f)) {
        float core = 1 - saturate(outline.at(p));
        float u = rng.uniform();
        // Coarse pockets collect among the fines, with smaller grains at their edges.
        float pocket = smoothstep(-.22f, .25f, relief(p, 6));
        float size = .012f + (.024f + .034f * pocket + .01f * core) * u * u;
        Foundry::Stone s{.size = size};
        s.angular = .54f;
        s.rough = .20f;
        s.flat = .66f;
        s.sink = .55f - .15f * pocket;
        s.tilt = .55f;
        float tone = rng.uniform();
        auto material = tone < .56f ? r.mat.gravel : tone < .82f ? r.mat.buff : r.mat.charcoal;
        f.stone(f.broken, rng, xyz(p, std::max(-.004f, bed(p))), s, material, kSoilPart);
    }
}

void pine_cone(Foundry& f, Rng& rng, Vec3 at, float length, MaterialId material) {
    float yaw = turn(rng), pitch = rng.range(-.25f, .25f), jitter = rng.range(-.5f, .5f);
    float phase = turn(rng);
    float radius = .30f * length;
    Mat4 xf = Mat4::translation(at + Vec3{0, 0, .75f * radius}) * Mat4::rotation_z(yaw) * Mat4::rotation_y(pitch);
    constexpr int rows = 7, around = 7;
    auto profile = [&](float t) { return radius * std::sqrt(std::max(0.f, std::sin(kPi * (.10f + .84f * t)))); };
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < around; ++i) {
            float t = (j + .5f) / rows, a = phase + kTwoPi * (i + .5f * (j & 1)) / around;
            float r0 = .45f * profile(t), r1 = profile(t) * 1.08f, half = .62f * kPi / around;
            float x0 = length * (t - .5f), x1 = x0 + .15f * length;
            uint32_t base = f.broken.positions.size();
            for (Vec3 q : {Vec3{x0, r0, -half}, Vec3{x0, r0, half}, Vec3{x1, r1, half}, Vec3{x1, r1, -half}}) {
                Vec3 local{q.x, q.y * std::cos(a + q.z), q.y * std::sin(a + q.z)};
                f.vertex(f.broken, xf.transform_point(local), jitter + (q.y == r1 ? .35f : -.3f), q.y == r1 ? 1 : .4f);
            }
            f.face(f.broken, base, base + 1, base + 2, material, kSoilPart);
            f.face(f.broken, base, base + 2, base + 3, material, kSoilPart);
        }
}

void conifer_duff(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .75f * relief(p, 5);
        return .013f * (1 - smoothstep(.1f, .85f, u)) * (1 + .8f * relief(p, 7)) + .006f * relief(p, 24, 2) -
               .030f * smoothstep(.55f, .95f, u);
    };
    f.mound(f.broken, rng, {}, r.radius, 15, 38, r.mat.humus, kSoilPart, bed,
            [&](Vec2 p) { return .9f * relief(p, 12); }, &outline);
    auto& fresh = f.strand(r.mat.needle, kSoilPart);
    auto& old = f.strand(r.mat.needle_old, kSoilPart);
    float reach = r.biome.needle_length;
    auto rest = [&](Vec2 p) { return std::max(-.004f, bed(p)); }; // Litter lies on the bed or the open ground
    bool fir = reach < .035f; // Fir and spruce shed short single needles, pines shed fascicles
    size_t budget = fir ? 1700 : 820, laid = 0;
    // Drifts share a direction, as wind and slope wash comb the thatch.
    float comb = turn(rng);
    for (int guard = 0; laid < budget && guard < 9000; ++guard) {
        Vec2 d = rng.disk();
        Vec2 p = d * (1.12f * r.radius);
        float keep = 1 - .94f * smoothstep(.35f, 1.08f, outline.at(p));
        if (!rng.chance(keep)) continue;
        float yaw = rng.chance(.38f) ? comb + rng.normal(0, .45f) : turn(rng);
        float len = reach * rng.range(.62f, 1.18f), lift = rng.range(.001f, .013f);
        float bow = rng.range(-.22f, .22f), tilt = rng.range(-.012f, .016f);
        float tint = rng.range(-.8f, .8f);
        auto& set = rng.chance(.62f) ? fresh : old;
        int count = fir ? 1 : rng.range_int(1, 3);
        for (int k = 0; k < count; ++k) {
            float a = yaw + .13f * (k - .5f * (count - 1));
            Vec2 x{std::cos(a), std::sin(a)}, y{-x.y, x.x};
            Vec2 tip = p + x * len + y * (bow * len);
            Vec3 start = xyz(p, rest(p) + lift), end = xyz(tip, rest(tip) + lift + tilt);
            float w = fir ? .00092f : .00074f;
            if (fir) {
                set.add_strand({start, end}, {w, .5f * w}, tint);
            } else {
                Vec2 mid = p + x * (.52f * len) + y * (.12f * bow * len);
                float z = std::max(rest(mid) + lift, .5f * (start.z + end.z)) + .003f;
                set.add_strand({start, xyz(mid, z), end}, {w, w, .4f * w}, tint);
            }
            ++laid;
        }
    }
    int sticks = rng.range_int(7, 12);
    for (int i = 0; i < sticks; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.78f * r.radius);
        float len = rng.range(.06f, .24f), w = rng.range(.0014f, .0042f);
        f.twig(rng, xyz(p, bed(p) + .009f), len, w, r.mat.wood);
    }
    int flakes = rng.range_int(12, 20);
    for (int i = 0; i < flakes; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.85f * r.radius);
        Foundry::Stone s{.size = rng.range(.014f, .042f)};
        s.flat = .16f;
        s.narrow = .6f;
        s.sink = 0;
        s.tilt = .4f;
        f.stone(f.broken, rng, xyz(p, bed(p) + .004f), s, r.mat.bark, kSoilPart);
    }
    int cones = 2 + rng.range_int(0, 2);
    for (int i = 0; i < cones; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.62f * r.radius);
        float len = fir ? rng.range(.028f, .046f) : rng.range(.050f, .082f);
        pine_cone(f, rng, xyz(p, bed(p)), len, r.mat.cone);
    }
}

void broadleaf_litter(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .75f * relief(p, 5);
        return .008f * (1 - smoothstep(0, .7f, u)) * (1 + .8f * relief(p, 9)) + .006f * relief(p, 26, 2) -
               .034f * smoothstep(.3f, .9f, u);
    };
    // The mold thins into the soil. Torn edges would read as a plate.
    f.mound(f.rounded, rng, {}, r.radius, 10, 26, r.mat.leaf_bed, kSoilPart, bed, [&](Vec2 p) { return .9f * relief(p, 13); });
    // Evergreen oaks of dry country drop small stiff leaves.
    bool small = r.biome.cured > .25f;
    using Shape = Foundry::LeafShape;
    int layer = 0;
    for (Vec2 p : feathered(r.seed.child("leaves"), outline, small ? .046f : .058f, small ? 220 : 165, .35f)) {
        float pick = rng.uniform();
        Shape shape = small || pick < .42f ? Shape::Ovate : pick < .74f ? Shape::Oak : Shape::Maple;
        float size = small ? rng.range(.034f, .066f) : rng.range(.066f, .124f);
        auto material = rng.chance(.52f) ? r.mat.russet : r.mat.tan;
        // Those beneath are pressed flat. Every fourth is a late arrival, still curled.
        int over = layer++ % 4;
        bool fresh = over == 3;
        size_t first = f.leaves.positions.size();
        f.leaf(rng, xyz(p), size, shape, material, kSoilPart, (small ? .8f : 1.2f) * (fresh ? 1 : .4f), fresh ? .30f : .10f);
        f.settle(first, .0005f + .0022f * over, bed);
    }
    int sticks = rng.range_int(6, 11);
    for (int i = 0; i < sticks; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.8f * r.radius);
        float len = rng.range(.08f, .30f), w = rng.range(.0016f, .0052f);
        f.twig(rng, xyz(p, std::max(0.f, bed(p)) + .012f), len, w, r.mat.wood);
    }
    int crumbs = rng.range_int(16, 26);
    for (int i = 0; i < crumbs; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.92f * r.radius);
        Foundry::Stone s{.size = rng.range(.008f, .024f)};
        f.stone(f.broken, rng, xyz(p, std::max(0.f, bed(p))), s, r.mat.mold, kSoilPart);
    }
}

// A flat grass blade of three triangles, twisted a little along its length.
void ribbon(Foundry& f, Vec3 root, Vec3 lean, float height, float half, float tint, float droop, MaterialId material) {
    Vec3 x = normalize(lean), y{-x.y, x.x, 0};
    uint32_t base = f.leaves.positions.size();
    auto put = [&](float t, float side, float width) {
        float z = height * (t * (1 + .45f * (1 - t)) - droop * t * t * t) - .022f * (1 - t);
        Vec3 c = root + lean * (t * t * .8f + .2f * t) + Vec3{0, 0, z + .5f * side * width};
        f.vertex(f.leaves, c + y * (side * width), tint);
        f.leaves.uvs.push_back({.5f + .5f * side, t});
    };
    put(0, -1, half);
    put(0, 1, half);
    put(.55f, -1, .9f * half);
    put(.55f, 1, .9f * half);
    put(1, 0, 0);
    f.face(f.leaves, base, base + 2, base + 3, material, kGrassPart);
    f.face(f.leaves, base, base + 3, base + 1, material, kGrassPart);
    f.face(f.leaves, base + 2, base + 4, base + 3, material, kGrassPart);
}

void turf(Foundry& f, const Recipe& r, float width, float tallest) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    float grain = 1 / r.radius;
    // Matted stems and stolons close the canopy between clumps and hide the terrain mesh.
    auto mat = [&](Vec2 p) {
        float u = outline.at(p) + .60f * relief(p, 3.1f * grain);
        float body = 1 - smoothstep(.35f, 1, u);
        return tallest * body * (.03f + .50f * relief(p, 6.5f * grain)) + .16f * tallest * relief(p, 14 * grain, 2) -
               .034f * smoothstep(.45f, .95f, u);
    };
    f.mound(f.rounded, rng, {}, r.radius, 14, 38, r.mat.sward, kGrassPart, mat,
            [&](Vec2 p) { return clampf(1.5f * relief(p, 6 * grain), -.9f, .9f); });
    auto& live = f.strand(r.mat.blade, kGrassPart);
    auto& dry = f.strand(r.mat.thatch, kGrassPart);
    int laid = 0;
    constexpr int kSegments = 1500;
    auto clumps = feathered(r.seed.child("clumps"), outline, .085f * r.radius, 190, .6f);
    // Visit clumps in a mixed order so that running out of blades thins the sward evenly.
    for (size_t i = clumps.size(); i > 1; --i) std::swap(clumps[i - 1], clumps[rng.range_int(0, int(i) - 1)]);
    for (int pass = 0; pass < 3; ++pass)
        for (size_t c = 0; c < clumps.size(); ++c) {
            Rng local(r.seed.child("clump", c).child(pass));
            Vec2 p = clumps[c];
            float fringe = smoothstep(.5f, 1, outline.at(p));
            float vigor = saturate(.62f + 1.1f * relief(p, 2.4f * grain, 2)) * (1 - .5f * fringe);
            float height = tallest * (.34f + .66f * vigor);
            Vec3 sweep = heading(kTwoPi * relief(p, 1.7f * grain, 2)) * .35f;
            float cured = clampf(r.biome.cured * (1 + 1.6f * relief(p, 4 * grain, 2)), .04f, .6f);
            float tone = .55f * relief(p, 3.3f * grain, 2);
            for (int k = 0; k < 4 && laid < kSegments; ++k) {
                float a = turn(local), spread = local.uniform();
                Vec3 out = heading(a);
                Vec3 root = xyz(p) + out * (.07f * r.radius * spread);
                bool brown = local.chance(cured);
                float h = height * local.range(.45f, 1.15f) * (brown ? .72f : 1);
                float reach = h * local.range(.45f, 1.25f) * (brown ? 1.3f : 1);
                float w = width * local.range(.68f, 1.25f);
                float tint = clampf(tone + local.range(-.55f, .55f), -.8f, .8f);
                float droop = local.range(0, .55f);
                root.z = std::min(0.f, mat(p));
                Vec3 lean = normalize(out + sweep) * reach;
                // Half the blades are true surfaces: a curve always turns its full width to the ray, a ribbon does not.
                if (k & 1) {
                    ribbon(f, root, lean, h, 1.35f * w, tint, droop, brown ? r.mat.thatch : r.mat.blade);
                } else {
                    f.blade(brown ? dry : live, root, lean, h, w, tint, 2, droop);
                    laid += 2;
                }
            }
        }
    // Seed stalks stand above the sward.
    auto& stalks = f.strand(r.mat.seed, kGrassPart);
    int seeds = 6 + int(26 * r.biome.cured);
    for (int i = 0; i < seeds; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.72f * r.radius);
        float a = turn(rng), h = tallest * rng.range(1.05f, 1.55f), w = .42f * width;
        float tint = rng.range(-.6f, .6f);
        Vec3 lean = heading(a) * (h * rng.range(.12f, .4f));
        Vec3 root = xyz(p, -.02f);
        stalks.add_strand({root, root + lean * .4f + Vec3{0, 0, .74f * h}, root + lean * .75f + Vec3{0, 0, .92f * h},
                           root + lean + Vec3{0, 0, h}}, {w, w, 1.9f * w, .3f * w}, tint);
    }
    if (!r.forbs) return;
    int rosettes = rng.range_int(18, 30);
    for (int i = 0; i < rosettes; ++i) {
        Vec2 d = rng.disk();
        Vec2 p = d * (.74f * r.radius);
        bool clover = rng.chance(.64f);
        float phase = turn(rng), z = std::max(0.f, mat(p)) + tallest * rng.range(.10f, .34f);
        int petals = clover ? 3 : rng.range_int(4, 6);
        float len = (clover ? rng.range(.012f, .020f) : rng.range(.030f, .062f)) * (.6f + .55f * r.radius);
        float jitter = rng.range(-.6f, .7f);
        for (int k = 0; k < petals; ++k) {
            float a = phase + kTwoPi * k / petals, wide = clover ? .46f : .19f;
            Vec3 x = heading(a), y{-x.y, x.x, 0}, c = xyz(p, clover ? z : .35f * z);
            float rise = rng.range(.05f, .42f) * len;
            uint32_t base = f.leaves.positions.size();
            for (Vec3 q : {Vec3{0, 0, 0}, Vec3{.55f, -wide, .8f}, Vec3{1, 0, .75f}, Vec3{.55f, wide, .8f}, Vec3{.5f, 0, .45f}}) {
                f.vertex(f.leaves, c + x * (q.x * len) + y * (q.y * len) + Vec3{0, 0, q.z * rise}, jitter);
                f.leaves.uvs.push_back({.5f + q.y, q.x});
            }
            for (uint32_t q = 0; q < 4; ++q) f.face(f.leaves, base + q, base + (q + 1) % 4, base + 4, r.mat.forb, kGrassPart);
        }
        if (clover) f.strand(r.mat.forb, kGrassPart).add_strand({xyz(p, -.018f), xyz(p, z)}, {.45f * width, .35f * width}, 0);
    }
}

struct Tussock {
    int blades, spans;
    float height, spread, arch, droop, radius;
    MaterialId main, second;
    float second_share, second_height;
};
void tussock(Foundry& f, Rng& rng, Vec2 at, float scale, const Tussock& t) {
    float tone = rng.range(-.35f, .35f), wind = turn(rng);
    auto& main = f.strand(t.main, kGrassPart);
    auto& second = f.strand(t.second, kGrassPart);
    for (int i = 0; i < t.blades; ++i) {
        Vec2 d = rng.disk();
        float swing = rng.range(-.7f, .7f);
        float out = std::atan2(d.y, d.x) + swing;
        // Blades at the rim of the crown splay outward, those in the core stand up.
        float open = .22f + .78f * length(d);
        bool alt = rng.chance(t.second_share);
        float h = scale * t.height * rng.range(.52f, 1.12f) * (1 - .32f * open) * (alt ? t.second_height : 1);
        float reach = h * t.arch * open * rng.range(.65f, 1.35f);
        float w = t.radius * rng.range(.7f, 1.3f), tint = clampf(tone + rng.range(-.55f, .55f), -.8f, .8f);
        float droop = t.droop * open * rng.range(.4f, 1.3f);
        Vec3 root = xyz(at + d * (scale * t.spread));
        f.blade(alt ? second : main, root, heading(out) * reach + heading(wind) * (.10f * h), h, w, tint, t.spans, droop, .028f);
    }
}

// Raised root crown, so that a tussock grows out of the ground instead of piercing it.
void crown(Foundry& f, Rng& rng, const Relief& relief, Vec2 at, float radius, float height, MaterialId material, PartId part) {
    f.mound(f.broken, rng, at, radius, 3, 11, material, part,
            [&](Vec2 p) {
                float u = length(p - at) / radius + .3f * relief(p, 16, 2);
                return height * (1 - smoothstep(.1f, .85f, u)) - .03f * smoothstep(.55f, 1, u);
            },
            [&](Vec2 p) { return .7f * relief(p, 21, 2); });
}

std::vector<Vec3> tufts(Rng& rng, float radius, int count) {
    std::vector<Vec3> at{Vec3{0, 0, 1}};
    Vec2 shift = rng.disk();
    at[0] += xyz(shift * (.13f * radius));
    float phase = turn(rng);
    for (int i = 1; i < count; ++i) {
        float a = phase + kTwoPi * (i + rng.range(-.25f, .25f)) / (count - 1);
        float r = radius * rng.range(.42f, .78f), scale = rng.range(.42f, .82f);
        at.push_back({r * std::cos(a), r * std::sin(a), scale});
    }
    return at;
}

void bunchgrass(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Relief relief(rng);
    auto at = tufts(rng, r.radius, 3 + r.variant % 3);
    float total = 0;
    for (Vec3 t : at) total += t.z;
    for (Vec3 t : at) {
        Vec2 p{t.x, t.y};
        crown(f, rng, relief, p, .115f * t.z, .020f, r.mat.soil, kSoilPart);
        tussock(f, rng, p, t.z,
                {.blades = int(500 * t.z / total), .spans = 3, .height = .34f, .spread = .052f, .arch = .85f, .droop = .42f,
                 .radius = .00125f, .main = r.mat.straw, .second = r.mat.blade, .second_share = .17f, .second_height = .62f});
        auto& heads = f.strand(r.mat.seed, kGrassPart);
        int stems = std::max(2, int(9 * t.z));
        for (int i = 0; i < stems; ++i) {
            float a = turn(rng), h = t.z * rng.range(.36f, .52f), tint = rng.range(-.6f, .6f);
            Vec3 lean = heading(a) * (h * rng.range(.15f, .5f)), root = xyz(p, -.025f);
            heads.add_strand({root, root + lean * .42f + Vec3{0, 0, .68f * h}, root + lean * .74f + Vec3{0, 0, .87f * h},
                              root + lean + Vec3{0, 0, .97f * h}}, {.0008f, .0008f, .0030f, .0006f}, tint);
        }
        // A few broad basal blades that catch light as ribbons.
        int broad = int(10 * t.z);
        for (int i = 0; i < broad; ++i) {
            float a = turn(rng), len = t.z * rng.range(.12f, .23f), h = len * rng.range(.35f, .85f);
            float jitter = rng.range(-.6f, .6f);
            auto material = rng.chance(.45f) ? r.mat.blade : r.mat.straw;
            Vec3 x = heading(a), y{-x.y, x.x, 0};
            uint32_t base = f.leaves.positions.size();
            for (int k = 0; k <= 3; ++k) {
                float u = k / 3.f, w = .0034f * (1 - .8f * u * u);
                Vec3 c = xyz(p, h * std::sin(2.2f * u) - .022f * (1 - u)) + x * (.02f + len * u);
                for (float side : {-1.f, 1.f}) {
                    f.vertex(f.leaves, c + y * (side * w) + Vec3{0, 0, .25f * w * side}, jitter);
                    f.leaves.uvs.push_back({.5f + .5f * side, u});
                }
            }
            for (uint32_t k = 0; k < 3; ++k) {
                f.face(f.leaves, base + 2 * k, base + 2 * k + 2, base + 2 * k + 3, material, kGrassPart);
                f.face(f.leaves, base + 2 * k, base + 2 * k + 3, base + 2 * k + 1, material, kGrassPart);
            }
        }
    }
}

void riparian_sedge(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Relief relief(rng);
    auto at = tufts(rng, r.radius, 4 + r.variant % 2);
    float total = 0;
    for (Vec3 t : at) total += t.z;
    for (Vec3 t : at) {
        Vec2 p{t.x, t.y};
        crown(f, rng, relief, p, .15f * t.z, .030f, r.mat.silt, kSoilPart);
        tussock(f, rng, p, t.z,
                {.blades = int(430 * t.z / total), .spans = 4, .height = .66f, .spread = .070f, .arch = .80f, .droop = .62f,
                 .radius = .0021f, .main = r.mat.sedge, .second = r.mat.thatch, .second_share = .11f, .second_height = .55f});
    }
}

void moss_cushion(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    std::vector<Vec4> pillows; // xy, reach, height
    for (Vec2 p : feathered(r.seed.child("pillows"), outline, .21f * r.radius, 26, .6f)) {
        float reach = r.radius * rng.range(.15f, .31f), height = rng.range(.024f, .062f);
        pillows.push_back({p.x, p.y, reach, height * (1 - .5f * saturate(outline.at(p)))});
    }
    auto bed = [&](Vec2 p) {
        // A smooth maximum creases where pillows meet, without a fold sharper than the mesh.
        float sum = 0;
        for (Vec4 c : pillows) {
            float u = length(p - Vec2{c.x, c.y}) / c.z;
            float h = c.w * std::sqrt(std::max(0.f, 1 - u * u));
            sum += h * h * h * h;
        }
        float u = outline.at(p) + .60f * relief(p, 6);
        return std::sqrt(std::sqrt(sum)) * (1 + .35f * relief(p, 22, 2)) - .013f - .03f * smoothstep(.5f, .95f, u);
    };
    f.mound(f.rounded, rng, {}, r.radius, 17, 42, r.mat.moss, kGrassPart, bed,
            [&](Vec2 p) { return clampf(1.3f * relief(p, 10), -.9f, .9f); }, &outline);
    auto& fuzz = f.strand(r.mat.moss_tip, kGrassPart);
    int laid = 0;
    for (int guard = 0; laid < 1750 && guard < 8000; ++guard) {
        Vec2 d = rng.disk();
        Vec2 p = d * r.radius;
        float z = bed(p);
        if (z < .003f) continue;
        constexpr float e = .004f;
        Vec3 n = normalize(Vec3{bed(p - Vec2{e, 0}) - bed(p + Vec2{e, 0}), bed(p - Vec2{0, e}) - bed(p + Vec2{0, e}), 2 * e});
        Vec3 stray = rng.unit_sphere();
        float len = rng.range(.007f, .018f), tint = clampf(1.2f * relief(p, 10) + rng.range(-.4f, .4f), -.8f, .8f);
        Vec3 root = xyz(p, z - .003f);
        fuzz.add_strand({root, root + normalize(n + stray * .55f) * len}, {.0017f, .0004f}, tint);
        ++laid;
    }
    int mats = rng.range_int(0, 3);
    for (int i = 0; i < mats; ++i) {
        Vec2 d = rng.disk();
        Vec2 c = d * (.7f * r.radius);
        float reach = rng.range(.030f, .065f);
        f.mound(f.broken, rng, c, reach, 4, 13, r.mat.lichen, kGrassPart,
                [&](Vec2 p) {
                    float u = length(p - c) / reach + .4f * relief(p, 40, 2);
                    return std::max(0.f, bed(p)) + .009f * (1 - smoothstep(.3f, .85f, u)) * (1 + 1.4f * relief(p, 95, 2)) -
                           .03f * smoothstep(.6f, 1, u);
                },
                [&](Vec2 p) { return relief(p, 60, 2); });
    }
}

void scree_talus(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .35f * relief(p, 4);
        return .030f * (1 - smoothstep(.1f, .75f, u)) + .075f * relief(p, 7) - .014f - .04f * smoothstep(.4f, .9f, u);
    };
    f.mound(f.broken, rng, {}, r.radius, 12, 30, r.mat.fines, kRockPart, bed, [&](Vec2 p) { return relief(p, 8); }, &outline);
    int blocks = 0;
    for (Vec2 p : feathered(r.seed.child("blocks"), outline, .21f * r.radius, 22, .5f)) {
        // The first pair are the large blocks that trap the rest.
        float size = blocks < 1 ? rng.range(.62f, .95f) : blocks < 5 ? rng.range(.28f, .52f) : rng.range(.12f, .27f);
        Vec2 at = blocks < 1 ? p * .35f : p;
        f.slab(rng, xyz(at, bed(at)), size, r.mat);
        ++blocks;
    }
    for (Vec2 p : feathered(r.seed.child("chips"), outline, .090f * r.radius, 74, .6f)) {
        float u = rng.uniform();
        Foundry::Stone s{.size = .026f + .080f * u * u};
        s.flat = .36f;
        s.angular = .55f;
        s.sink = .42f + .12f * u;
        s.tilt = .7f;
        f.stone(f.broken, rng, xyz(p, bed(p)), s, rng.chance(.7f) ? r.mat.rock : r.mat.rock_dark, kRockPart);
    }
}

void river_cobble(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .30f * relief(p, 7);
        return .010f * (1 - smoothstep(.2f, .9f, u)) + .010f * relief(p, 15) - .004f - .032f * smoothstep(.6f, 1, u);
    };
    f.mound(f.broken, rng, {}, r.radius, 8, 22, r.mat.silt, kSoilPart, bed, [&](Vec2 p) { return relief(p, 16); });
    int laid = 0, lead = 4 + r.variant % 3;
    for (Vec2 p : feathered(r.seed.child("cobbles"), outline, .066f, 80, .65f)) {
        float size = laid < lead ? rng.range(.11f, .19f) : laid < 28 ? rng.range(.048f, .105f) : rng.range(.018f, .044f);
        RockOptions o;
        o.subdivisions = laid < 28;
        o.fracture_planes = 1;
        o.fracture_strength = .08f;
        o.ridge_strength = .09f;
        o.micro_roughness = .012f;
        o.flatten_bottom = 0;
        Seed shape(rng.next_u64());
        float width = rng.range(1.05f, 1.45f), flat = rng.range(.42f, .68f);
        float yaw = rng.normal(0, .38f), dip = rng.range(.12f, .52f), roll = rng.range(-.14f, .14f);
        float jitter = rng.range(-.9f, .9f), tone = rng.uniform(), spin = turn(rng);
        // Currents stack flat stones like shingles: long axis across the flow, dipping upstream.
        Vec3 half = Vec3{1 / width, 1, flat} * (.5f * size);
        auto rock = geom_ops::make_displaced_rock(shape, Vec3(1), o);
        Vec3 at = xyz(p, bed(p) + (.05f + .14f * jitter) * half.z);
        Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::rotation_y(-dip) * Mat4::rotation_x(roll) *
                  Mat4::scale(half) * Mat4::rotation_axis({.3f, .5f, .8f}, spin);
        auto material = tone < .5f ? r.mat.cobble : tone < .76f ? r.mat.cobble_pale : r.mat.cobble_dark;
        f.solid(f.rounded, rock, xf, material, kSoilPart, jitter);
        ++laid;
    }
}

void burn_debris(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Outline outline(rng, r.radius);
    Relief relief(rng);
    auto bed = [&](Vec2 p) {
        float u = outline.at(p) + .38f * relief(p, 6);
        return .010f * (1 - smoothstep(.1f, .85f, u)) * (1 + relief(p, 11)) + .007f * relief(p, 24, 2) - .002f -
               .032f * smoothstep(.55f, 1, u);
    };
    f.mound(f.broken, rng, {}, r.radius, 14, 34, r.mat.scorched, kSoilPart, bed, [&](Vec2 p) { return relief(p, 13); }, &outline);
    auto place = [&](float share) {
        Vec2 d = rng.disk();
        return d * (share * r.radius);
    };
    int pockets = rng.range_int(3, 6);
    for (int i = 0; i < pockets; ++i) {
        Vec2 c = place(.74f);
        float reach = rng.range(.045f, .125f);
        f.mound(f.broken, rng, c, reach, 5, 15, r.mat.ash, kSoilPart,
                [&](Vec2 p) {
                    float u = length(p - c) / reach + .55f * relief(p, 17);
                    return std::max(0.f, bed(p)) + .007f * (1 - smoothstep(.2f, .8f, u)) + .003f * relief(p, 70, 2) -
                           .034f * smoothstep(.55f, .95f, u);
                },
                [&](Vec2 p) { return -.2f + .9f * relief(p, 30, 2); });
    }
    // Split, tapering brands left from branches and roots.
    int brands = rng.range_int(12, 18);
    for (int i = 0; i < brands; ++i) {
        Vec2 p = place(.82f);
        float len = i < 3 ? rng.range(.16f, .30f) : rng.range(.04f, .13f), wide = len * rng.range(.10f, .21f);
        float yaw = turn(rng), pitch = rng.range(-.16f, .16f), jitter = rng.range(-.7f, .7f);
        Mat4 xf = Mat4::translation(xyz(p, std::max(0.f, bed(p)) + .32f * wide)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(pitch);
        constexpr int sides = 5, cuts = 4;
        uint32_t base = f.broken.positions.size();
        for (int j = 0; j < cuts; ++j)
            for (int k = 0; k < sides; ++k) {
                float u = float(j) / (cuts - 1), a = kTwoPi * k / sides;
                float radius = .5f * wide * (1 - .55f * u) * rng.range(.62f, 1.2f);
                float shift = (j == 0 || j + 1 == cuts) ? rng.range(-.10f, .10f) * len : 0;
                f.vertex(f.broken, xf.transform_point(
                                    {len * (u - .5f) + shift, radius * std::cos(a), radius * std::sin(a)}), jitter);
            }
        for (uint32_t k = 0; k < sides; ++k) {
            for (uint32_t j = 0; j + 1 < cuts; ++j) {
                uint32_t a = base + j * sides + k, b = base + j * sides + (k + 1) % sides;
                f.face(f.broken, a, a + sides, b + sides, r.mat.char_wood, kSoilPart);
                f.face(f.broken, a, b + sides, b, r.mat.char_wood, kSoilPart);
            }
            if (k < 2) continue;
            f.face(f.broken, base, base + k - 1, base + k, r.mat.char_wood, kSoilPart);
            uint32_t end = base + (cuts - 1) * sides;
            f.face(f.broken, end, end + k, end + k - 1, r.mat.char_wood, kSoilPart);
        }
    }
    for (Vec2 p : feathered(r.seed.child("crumbs"), outline, .070f, 64, .55f)) {
        bool coal = rng.chance(.58f);
        float u = rng.uniform();
        Foundry::Stone s{.size = coal ? .010f + .022f * u : .014f + .038f * u * u};
        s.angular = .5f;
        s.rough = .3f;
        f.stone(f.broken, rng, xyz(p, std::max(-.002f, bed(p))), s, coal ? r.mat.char_wood : r.mat.scorched, kSoilPart);
    }
    int sticks = rng.range_int(16, 24);
    for (int i = 0; i < sticks; ++i) {
        Vec2 p = place(.85f);
        float len = rng.range(.05f, .24f), w = rng.range(.0012f, .0038f);
        f.twig(rng, xyz(p, std::max(0.f, bed(p)) + .008f), len, w, r.mat.char_wood);
    }
    // Stubble burned down to the root crowns
    auto& stubble = f.strand(r.mat.char_wood, kSoilPart);
    for (int i = 0; i < 170; ++i) {
        Vec2 p = place(.9f);
        float a = turn(rng), h = rng.range(.010f, .042f), tint = rng.range(-.7f, .7f);
        f.blade(stubble, xyz(p), heading(a) * (.6f * h), h, .0009f, tint);
    }
}

// Undergrowth ------------------------------------------------------------------
//
// Woody plants, brambles and ferns repeat one leafy piece many times. That piece is a prototype of its own, authored
// along +X from its base with its upper side toward +Z, and the plant holds instances of it.

constexpr PartId kWoodPart = 10, kLeafPart = 11, kShrubPart = 12, kObjectPart = 13;

struct Lamina {
    float length, width;
    float widest = .42f; // share of the length at which it is broadest
    float fold = .30f;   // rise of the edges above the midrib
    float droop = .25f;
    int steps = 3;
};
void lamina(Foundry& f, Vec3 at, Vec3 along, Vec3 up, const Lamina& l, MaterialId material, PartId part, float jitter) {
    Vec3 x = normalize(along), side = cross(up, x);
    Vec3 y = length_sq(side) > 1e-6f ? normalize(side) : Vec3{-x.y, x.x, 0}, z = cross(x, y);
    float skew = std::log(.5f) / std::log(l.widest);
    uint32_t base = f.leaves.positions.size();
    auto put = [&](float u, float v, float half) {
        Vec3 p = at + x * (l.length * u) - Vec3{0, 0, .5f * l.droop * l.length * u * u}
                 + y * (v * half) + z * (std::abs(v) * l.fold * half);
        f.vertex(f.leaves, p, jitter);
        f.leaves.uvs.push_back({.5f + .5f * v, u});
    };
    put(0, 0, 0);
    for (int i = 1; i < l.steps; ++i) {
        float u = float(i) / l.steps, half = .5f * l.width * std::sin(kPi * std::pow(u, skew));
        for (float v : {-1.f, 0.f, 1.f}) put(u, v, half);
    }
    put(1, 0, 0);
    auto tri = [&](uint32_t a, uint32_t b, uint32_t c) { f.face(f.leaves, base + a, base + b, base + c, material, part); };
    uint32_t tip = 3 * (l.steps - 1) + 1;
    for (uint32_t s = 0; s < 2; ++s) {
        tri(0, 1 + s, 2 + s);
        for (uint32_t i = 0; i + 2 < uint32_t(l.steps); ++i) {
            uint32_t a = 1 + 3 * i + s;
            tri(a, a + 3, a + 4);
            tri(a, a + 4, a + 1);
        }
        tri(tip - 3 + s, tip, tip - 2 + s);
    }
}

// A tapering woody or herbaceous stem through the given points.
void stem(Foundry& f, const std::vector<Vec3>& points, float thick, float thin, MaterialId material, PartId part, float tint = 0) {
    std::vector<float> radii;
    for (size_t i = 0; i < points.size(); ++i) radii.push_back(lerpf(thick, thin, float(i) / (points.size() - 1)));
    f.strand(material, part, CurveSet::CurveType::RoundBSpline).add_strand(points, radii, tint);
}

// A crooked stem that grows from `at` and bends toward the light. Returns its joints.
std::vector<Vec3> grow_stem(Rng& rng, Vec3 at, Vec3 toward, float length, int joints, float crook, float lift) {
    std::vector<Vec3> out{at};
    Vec3 d = normalize(toward);
    for (int i = 0; i < joints; ++i) {
        Vec3 stray = rng.unit_sphere();
        d = normalize(d + stray * crook + Vec3{0, 0, lift});
        out.push_back(out.back() + d * (length / joints));
    }
    return out;
}

// Frame with +X along a direction, +Z as near to the zenith as it gets, rolled about its own axis.
Mat4 along(Vec3 at, Vec3 direction, float roll, float scale) {
    Vec3 x = normalize(direction);
    Vec3 y = std::abs(x.z) > .98f ? Vec3{0, 1, 0} : normalize(cross({0, 0, 1}, x));
    return Mat4::from_basis(x, y, cross(x, y), at) * Mat4::rotation_x(roll) * Mat4::scale(scale);
}

struct Shoots {
    uint32_t frond, bracken, branch, pine, spray, sprig, twiglet, withy; // the first of each pair of variants
};
struct Growth {
    Foundry& f;
    const Recipe& r;
    std::map<uint32_t, InstanceGroup> groups{};

    void hang(uint32_t shoot, const Mat4& xf, float shade = 0, MaterialId other = 0) {
        InstanceState state;
        state.tint_scale = Vec3{1 + .6f * shade, 1 + .5f * shade, 1 + .3f * shade};
        state.nir_scale = 1 + .3f * shade;
        state.material_override = other;
        groups[shoot].add(xf, state);
    }
    void finish() {
        for (auto& [shoot, group] : groups) {
            group.prototype_index = shoot;
            f.proto.sub_instances.push_back(std::move(group));
        }
    }
};

constexpr float kFrond = .62f;
void frond(Foundry& f, const Recipe& r) { // sword fern: one row of blades on each side of the rib
    Rng rng(r.seed);
    auto rib = [](float u) { return Vec3{kFrond * u * (1 - .10f * u * u), 0, -.30f * kFrond * u * u}; };
    std::vector<Vec3> line;
    for (int i = 0; i <= 5; ++i) line.push_back(rib(i / 5.f));
    stem(f, line, .0022f, .0005f, r.mat.stalk, kShrubPart);
    constexpr int pairs = 27;
    float tone = rng.range(-.25f, .25f);
    for (int i = 0; i < pairs; ++i) {
        float u = .14f + .85f * i / (pairs - 1);
        float reach = .125f * kFrond / .62f * std::pow(std::sin(kPi * clampf(.18f + .80f * u, 0, .985f)), .75f);
        for (float side : {-1.f, 1.f}) {
            float bend = rng.range(-.10f, .10f), size = reach * rng.range(.88f, 1.08f), jitter = tone + rng.range(-.25f, .25f);
            lamina(f, rib(u), {.30f + bend, side, .10f}, {0, 0, 1},
                   {.length = size, .width = clampf(.15f * size, .005f, .014f), .widest = .25f, .fold = .29f, .droop = .35f},
                           r.mat.fern, kShrubPart, jitter);
        }
    }
}
void bracken(Foundry& f, const Recipe& r) { // a broad triangle, twice divided
    Rng rng(r.seed);
    auto rib = [](float u) { return Vec3{kFrond * u, 0, -.16f * kFrond * u * u}; };
    std::vector<Vec3> line;
    for (int i = 0; i <= 4; ++i) line.push_back(rib(i / 4.f));
    stem(f, line, .0026f, .0006f, r.mat.stalk, kShrubPart);
    float tone = rng.range(-.25f, .25f);
    for (int i = 0; i < 11; ++i) {
        float u = .06f + .90f * i / 10.f, reach = .40f * kFrond * std::pow(1 - .94f * u, .85f);
        for (float side : {-1.f, 1.f}) {
            Vec3 d = normalize(Vec3{.42f + rng.range(-.06f, .06f), side, .04f});
            Vec3 n{-d.y, d.x, 0};
            int leaflets = std::max(3, int(9 * reach / (.40f * kFrond)));
            stem(f, {rib(u), rib(u) + d * (.5f * reach), rib(u) + d * reach - Vec3{0, 0, .10f * reach}}, .0009f, .0003f,
                    r.mat.stalk, kShrubPart);
            for (int k = 0; k < leaflets; ++k) {
                float v = (k + .7f) / leaflets, size = .30f * reach * (1 - .72f * v) + .008f;
                float jitter = tone + rng.range(-.3f, .3f);
                Vec3 at = rib(u) + d * (reach * v) - Vec3{0, 0, .10f * reach * v * v};
                for (float s : {-1.f, 1.f})
                    lamina(f, at, d * .45f + n * s, {0, 0, 1},
                            {.length = size, .width = .38f * size, .widest = .3f, .fold = .15f, .droop = .3f},
                           r.mat.fern, kShrubPart, jitter);
            }
            lamina(f, rib(u) + d * reach * .96f - Vec3{0, 0, .09f * reach}, d, {0, 0, 1},
                    {.length = .09f * reach + .012f, .width = .010f}, r.mat.fern, kShrubPart, tone);
        }
    }
}

// Needles on every side of a twig but mostly to its flanks, with a little of the wood showing.
void needles(Foundry& f, Rng& rng, Vec3 a, Vec3 b, float spacing, float length, float radius, float splay, MaterialId material) {
    auto& set = f.strand(material, kLeafPart);
    Vec3 x = normalize(b - a), y = std::abs(x.z) > .95f ? Vec3{0, 1, 0} : normalize(cross({0, 0, 1}, x)), z = cross(x, y);
    int n = std::max(1, int(sierra::length(b - a) / spacing));
    for (int i = 0; i < n; ++i) {
        float u = rng.uniform(), turnabout = turn(rng), size = length * rng.range(.75f, 1.15f), tint = rng.range(-.6f, .6f);
        Vec3 out = y * std::cos(turnabout) + z * (.65f * std::sin(turnabout) + .12f);
        Vec3 root = lerp(a, b, u);
        set.add_strand({root, root + normalize(x * (1 - splay) + out * splay) * size}, {radius, .45f * radius}, tint);
    }
}

constexpr float kBranch = .42f;
template <bool pine> void conifer_branch(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    float needle = pine ? clampf(r.biome.needle_length * .62f, .035f, .075f) : .021f;
    float spacing = pine ? .0032f : .0030f, radius = pine ? .00075f : .0010f;
    auto rib = [](float u) { return Vec3{kBranch * u, 0, -.08f * kBranch * std::sin(kPi * u)}; };
    stem(f, {rib(0), rib(.35f), rib(.7f), rib(1)}, .0042f, .0013f, r.mat.twig_bark, kWoodPart);
    needles(f, rng, rib(pine ? .35f : .2f), rib(1), spacing, needle, radius, pine ? .5f : .72f, r.mat.needle_live);
    int pairs = pine ? 3 : 6;
    for (int i = 0; i < pairs; ++i)
        for (float side : {-1.f, 1.f}) {
            float u = .22f + .66f * (i + rng.range(-.15f, .15f)) / std::max(1, pairs - 1);
            float size = kBranch * (.44f - .30f * u) * rng.range(.8f, 1.15f);
            Vec3 a = rib(u), b = a + normalize(Vec3{.85f, side * rng.range(.75f, 1.05f), rng.range(-.04f, .16f)}) * size;
            stem(f, {a, lerp(a, b, .5f), b}, .0021f, .0009f, r.mat.twig_bark, kWoodPart);
            needles(f, rng, lerp(a, b, pine ? .4f : .08f), b, spacing, needle, radius, pine ? .5f : .72f, r.mat.needle_live);
        }
}

constexpr float kSpray = .34f;
void broadleaf_spray(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    std::vector<Vec3> line = grow_stem(rng, {}, {1, 0, .05f}, kSpray, 4, .13f, 0);
    stem(f, line, .0024f, .0008f, r.mat.twig_bark, kWoodPart);
    bool stiff = r.biome.cured > .25f; // dry-country oaks
    constexpr int leaves = 9;
    for (int i = 0; i < leaves; ++i) {
        float u = .18f + .82f * i / (leaves - 1), k = u * 4;
        int j = std::min(3, int(k));
        Vec3 at = lerp(line[j], line[j + 1], k - j);
        float side = i + 1 == leaves ? 0 : i & 1 ? 1 : -1;
        float size = (stiff ? rng.range(.040f, .060f) : rng.range(.070f, .110f)) * (i == 0 ? .7f : 1);
        float jitter = rng.range(-.5f, .5f);
        Vec3 d{rng.range(.45f, .9f), side * rng.range(.7f, 1.f), rng.range(-.05f, .30f)};
        Vec3 up{rng.range(-.35f, .35f), rng.range(-.35f, .35f), 1};
        Vec3 root = at + normalize(d) * (.16f * size);
        stem(f, {at, root}, .0007f, .0006f, r.mat.stalk, kLeafPart);
        lamina(f, root, d, up, {.length = size, .width = size * rng.range(.50f, .66f), .widest = .45f, .fold = .22f,
                .droop = .45f, .steps = 5},
               r.mat.leaf_live, kLeafPart, jitter);
    }
}

void bramble_sprig(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    Vec3 fork{.055f, 0, .018f};
    stem(f, {{}, fork * .5f + Vec3{0, 0, .004f}, fork}, .0010f, .0007f, r.mat.stalk, kShrubPart);
    int count = r.variant & 1 ? 5 : 3;
    for (int i = 0; i < count; ++i) {
        float a = (i - .5f * (count - 1)) * (count == 5 ? .72f : 1.25f);
        float size = (.062f - .008f * std::abs(a)) * rng.range(.9f, 1.1f);
        float jitter = rng.range(-.4f, .4f);
        lamina(f, fork + heading(a) * .006f, heading(a, .12f), {0, 0, 1},
                {.length = size, .width = .62f * size, .widest = .42f, .fold = .28f, .droop = .5f, .steps = 5},
               r.mat.leaf_bramble, kShrubPart, jitter);
    }
}

constexpr float kTwiglet = .15f;
void shrub_twiglet(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    auto line = grow_stem(rng, {}, {1, 0, 0}, kTwiglet, 3, .14f, 0);
    stem(f, line, .0017f, .0007f, r.mat.manzanita, kShrubPart);
    constexpr int leaves = 21;
    float phase = turn(rng);
    for (int i = 0; i < leaves; ++i) {
        float u = .08f + .92f * i / (leaves - 1), k = u * 3, a = phase + 2.4f * i;
        int j = std::min(2, int(k));
        float size = rng.range(.026f, .040f), jitter = rng.range(-.6f, .6f);
        Vec3 out{.55f + .5f * u, std::cos(a), std::sin(a)}, up{-.6f, rng.range(-.4f, .4f), rng.range(.3f, 1.f)};
        lamina(f, lerp(line[j], line[j + 1], k - j), out, up,
                {.length = size, .width = .58f * size, .widest = .5f, .fold = .18f, .droop = .05f},
               r.mat.leaf_shrub, kShrubPart, jitter);
    }
}

constexpr float kWithy = .40f;
void willow_withy(Foundry& f, const Recipe& r) {
    Rng rng(r.seed);
    auto line = grow_stem(rng, {}, {1, 0, 0}, kWithy, 4, .07f, 0);
    stem(f, line, .0022f, .0006f, r.mat.osier, kShrubPart);
    constexpr int leaves = 21;
    float phase = turn(rng);
    for (int i = 0; i < leaves; ++i) {
        float u = .06f + .94f * i / (leaves - 1), k = u * 4, a = phase + 2.4f * i;
        int j = std::min(3, int(k));
        float size = rng.range(.055f, .088f) * (1.1f - .35f * u), jitter = rng.range(-.6f, .6f);
        lamina(f, lerp(line[j], line[j + 1], k - j), {1.0f, .8f * std::cos(a), .8f * std::sin(a)},
                {-.8f, rng.range(-.3f, .3f), .7f},
               {.length = size, .width = .17f * size, .widest = .4f, .fold = .25f, .droop = .25f}, r.mat.leaf_willow,
                       kShrubPart, jitter);
    }
}

void fern(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    if (g.r.variant == 3) { // bracken rises on single stalks from a creeping root
        for (int i = 0; i < 5; ++i) {
            Vec2 d = rng.disk();
            float a = turn(rng), tall = rng.range(.28f, .56f), size = rng.range(.75f, 1.2f), roll = rng.range(-.25f, .25f);
            float shade = rng.range(-.12f, .12f);
            Vec3 foot = xyz(d * .34f, -.03f), top = foot + heading(a) * (.18f * tall) + Vec3{0, 0, tall};
            stem(g.f, {foot, lerp(foot, top, .5f) - heading(a) * (.05f * tall), top}, .0036f, .0026f, g.r.mat.stalk, kShrubPart);
            g.hang(s.bracken + i % 2, along(top, heading(a, rng.range(.15f, .55f)), roll, size), shade);
            // The lowest pair is nearly as large as the rest of the frond.
            for (float side : {-1.f, 1.f})
                g.hang(s.bracken + 1 - i % 2, along(top - Vec3{0, 0, .05f}, heading(a + side * 1.15f, .15f), -side * .15f,
                        .62f * size), shade);
        }
        return;
    }
    int fronds = 11 + 2 * g.r.variant;
    float phase = turn(rng);
    for (int i = 0; i < fronds; ++i) {
        float a = phase + 2.4f * i + rng.range(-.25f, .25f), inner = float(i) / fronds;
        float pitch = lerpf(.62f, 1.25f, inner) + rng.range(-.14f, .14f), size = lerpf(1.18f, .80f, inner) * rng.range(.85f, 1.12f);
        float roll = rng.range(-.35f, .35f), shade = rng.range(-.14f, .14f);
        g.hang(s.frond + i % 2, along(heading(a, 0) * .025f - Vec3{0, 0, .02f}, heading(a, std::tan(pitch)), roll, size), shade);
    }
    // Last year's fronds lie brown around the foot.
    for (int i = 0; i < 4; ++i) {
        float a = turn(rng), size = rng.range(.65f, 1.f), roll = rng.range(-.3f, .3f), rise = rng.range(.14f, .30f);
        g.hang(s.frond + i % 2, along(heading(a) * .02f + Vec3{0, 0, .02f}, heading(a, rise), roll, size), 0, g.r.mat.russet);
    }
}

void conifer_sapling(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    float tall = std::array{.78f, 1.12f, 1.55f, 1.32f}[g.r.variant];
    bool pine = g.r.variant == 3 || (g.r.variant == 1 && g.r.biome.needle_length > .07f);
    uint32_t shoot = pine ? s.pine : s.branch;
    auto trunk = grow_stem(rng, {0, 0, -.04f}, {0, 0, 1}, tall + .04f, 6, .055f, .06f);
    stem(g.f, trunk, .0125f * tall, .0022f, g.r.mat.twig_bark, kWoodPart);
    auto at = [&](float u) {
        float k = clampf(u, 0, .9999f) * 6;
        return lerp(trunk[int(k)], trunk[int(k) + 1], k - int(k));
    };
    int whorls = int(tall / (pine ? .19f : .125f));
    float phase = turn(rng);
    for (int w = 0; w < whorls; ++w) {
        float u = .13f + .82f * (w + .5f) / whorls;
        int arms = pine ? rng.range_int(4, 5) : rng.range_int(4, 6);
        phase += .9f;
        for (int i = 0; i < arms; ++i) {
            float a = phase + kTwoPi * (i + rng.range(-.22f, .22f)) / arms, v = u + rng.range(-.025f, .025f);
            float reach = tall * (.36f * std::pow(1 - v, .8f) + .055f) * rng.range(.75f, 1.15f);
            float rise = lerpf(pine ? .45f : .02f, 1.25f, v * v) + rng.range(-.15f, .15f), roll = rng.range(-.2f, .2f);
            float shade = rng.range(-.12f, .10f) + .10f * v;
            g.hang(shoot + rng.range_int(0, 1), along(at(v), heading(a, rise), roll, std::min(1.25f, reach / kBranch)), shade);
        }
    }
    g.hang(shoot, along(at(.88f), {0, 0, 1}, 0, .40f * (.6f + .4f * tall)), .12f);
}

void broadleaf_sapling(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    float tall = std::array{.85f, 1.25f, 1.70f}[g.r.variant];
    int leaders = g.r.variant == 1 ? 2 : 1;
    for (int k = 0; k < leaders; ++k) {
        float lean = turn(rng);
        Vec3 foot = heading(lean) * (.03f * k) - Vec3{0, 0, .04f};
        float size = tall * (k ? .78f : 1);
        auto trunk = grow_stem(rng, foot, heading(lean, 4.5f), size, 6, .13f, .16f);
        stem(g.f, trunk, .0085f * size + .002f, .0018f, g.r.mat.twig_bark, kWoodPart);
        int limbs = int(11 * size);
        for (int i = 0; i < limbs; ++i) {
            float u = .30f + .66f * (i + rng.uniform()) / limbs, q = u * 6;
            Vec3 at = lerp(trunk[int(q)], trunk[std::min(6, int(q) + 1)], q - int(q));
            float a = 2.4f * i + rng.range(-.4f, .4f), reach = size * (.34f - .22f * u) * rng.range(.7f, 1.2f);
            float rise = rng.range(.35f, .9f);
            auto limb = grow_stem(rng, at, heading(a, rise), reach, 3, .15f, .06f);
            stem(g.f, limb, .0036f, .0014f, g.r.mat.twig_bark, kWoodPart);
            for (int j = 1; j <= 3; ++j) {
                float turn_out = (j & 1 ? .8f : -.8f) * (j < 3), roll = rng.range(-.3f, .3f), fit = rng.range(.65f, 1.05f);
                float shade = rng.range(-.14f, .14f);
                Vec3 d = limb[j] - limb[j - 1];
                float yaw = std::atan2(d.y, d.x) + turn_out, rise = rng.range(0.f, .5f);
                g.hang(s.spray + rng.range_int(0, 1), along(limb[j], heading(yaw, rise), roll, fit), shade);
            }
        }
        g.hang(s.spray, along(trunk.back(), trunk.back() - trunk[5], 0, .8f), .08f);
    }
}

void bramble(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    int canes = 9 + 2 * g.r.variant;
    for (int i = 0; i < canes; ++i) {
        float a = kTwoPi * (i + rng.range(-.4f, .4f)) / canes, reach = rng.range(.55f, 1.15f), top = rng.range(.38f, .92f);
        float swing = rng.range(-.7f, .7f);
        Vec2 d = rng.disk();
        Vec3 foot = xyz(d * .16f, -.03f);
        auto cane = [&](float t) {
            Vec3 h = heading(a + swing * t);
            return foot + h * (reach * t) + Vec3{0, 0, 4 * top * t * (1 - .93f * t) * (1 - .07f * t)};
        };
        std::vector<Vec3> line;
        for (int k = 0; k <= 7; ++k) line.push_back(cane(k / 7.f));
        stem(g.f, line, .0052f, .0016f, g.r.mat.cane, kShrubPart, rng.range(-.5f, .5f));
        int sprigs = int(24 * (.6f + .5f * reach));
        for (int k = 0; k < sprigs; ++k) {
            float t = .10f + .90f * (k + rng.uniform()) / sprigs, side = k & 1 ? 1 : -1;
            float yaw = a + swing * t + side * rng.range(.6f, 1.5f), rise = rng.range(-.1f, .65f), roll = rng.range(-.4f, .4f);
            float size = rng.range(.75f, 1.35f), shade = rng.range(-.18f, .14f);
            // Late leaves redden.
            g.hang(s.sprig + (k >> 1) % 2, along(cane(t), heading(yaw, rise), roll, size), shade,
                    rng.chance(.05f) ? g.r.mat.russet : 0);
        }
    }
}

void shrub(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    float tall = std::array{.90f, 1.25f, 1.55f, 1.85f}[g.r.variant];
    int stems = rng.range_int(5, 7);
    float phase = turn(rng);
    for (int i = 0; i < stems; ++i) {
        float a = phase + kTwoPi * (i + rng.range(-.3f, .3f)) / stems, lean = rng.range(.9f, 2.4f);
        float size = tall * rng.range(.75f, 1.05f);
        auto main = grow_stem(rng, heading(a) * (.05f * tall) - Vec3{0, 0, .05f}, heading(a, lean), .52f * size, 4, .22f, .05f);
        stem(g.f, main, .0095f * tall + .003f, .0062f, g.r.mat.manzanita, kShrubPart, rng.range(-.5f, .5f));
        int forks = rng.range_int(3, 4);
        for (int j = 0; j < forks; ++j) {
            Vec3 from = main[std::min(4, 2 + j)];
            float b = a + rng.range(-1.3f, 1.3f), up = rng.range(.7f, 2.0f);
            auto limb = grow_stem(rng, from, heading(b, up), .30f * size, 3, .24f, .10f);
            stem(g.f, limb, .0058f, .0034f, g.r.mat.manzanita, kShrubPart);
            for (int k = 0; k < 4; ++k) {
                Vec3 tip = limb[std::min(3, 1 + k)];
                float c = b + rng.range(-1.6f, 1.6f), climb = rng.range(.5f, 1.8f);
                auto twig = grow_stem(rng, tip, heading(c, climb), .20f * size * rng.range(.6f, 1.1f), 2, .22f, .08f);
                stem(g.f, twig, .0030f, .0016f, g.r.mat.manzanita, kShrubPart);
                for (int m = 0; m < 4; ++m) {
                    float yaw = c + 2.1f * m + rng.range(-.5f, .5f), rise = rng.range(.4f, 2.2f), roll = turn(rng);
                    float fit = rng.range(.8f, 1.25f), shade = rng.range(-.16f, .16f);
                    g.hang(s.twiglet + rng.range_int(0, 1),
                            along(twig[std::min(2, 1 + m % 2)], heading(yaw, rise), roll, fit), shade);
                }
            }
        }
    }
}

void willow(Growth& g, const Shoots& s) {
    Rng rng(g.r.seed);
    float tall = std::array{1.35f, 1.80f, 2.20f}[g.r.variant];
    int whips = 13 + 3 * g.r.variant;
    for (int i = 0; i < whips; ++i) {
        Vec2 d = rng.disk();
        float out = length(d), size = tall * rng.range(.62f, 1.05f) * (1 - .22f * out);
        auto whip = grow_stem(rng, xyz(d * .28f, -.05f), Vec3{d.x * .55f, d.y * .55f, 1.6f}, size, 5, .085f, .05f);
        stem(g.f, whip, .0052f, .0016f, g.r.mat.osier, kShrubPart, rng.range(-.5f, .5f));
        int shoots = int(5.5f * size);
        for (int k = 0; k < shoots; ++k) {
            float u = .24f + .72f * (k + rng.uniform()) / shoots, q = u * 5;
            Vec3 at = lerp(whip[int(q)], whip[std::min(5, int(q) + 1)], q - int(q));
            float a = 2.4f * k + rng.range(-.5f, .5f), rise = rng.range(1.0f, 2.6f), roll = turn(rng);
            float fit = rng.range(.65f, 1.1f) * (1.1f - .35f * u);
            float shade = rng.range(-.14f, .14f);
            g.hang(s.withy + k % 2, along(at, heading(a, rise), roll, fit), shade);
        }
        g.hang(s.withy, along(whip[5], whip[5] - whip[4], 0, .6f), .08f);
    }
}

void conifer_seedling(Growth& g, const Shoots&) {
    auto& f = g.f;
    Rng rng(g.r.seed);
    int plants = 1 + g.r.variant;
    for (int p = 0; p < plants; ++p) {
        Vec2 d = rng.disk();
        float tall = rng.range(.17f, .46f) / (1 + .25f * p);
        auto trunk = grow_stem(rng, xyz(d * (p ? .24f : .02f), -.025f), {0, 0, 1}, tall, 4, .07f, .1f);
        stem(f, trunk, .0034f, .0012f, g.r.mat.twig_bark, kWoodPart);
        needles(f, rng, trunk[1], trunk[4], .0045f, .026f, .0008f, .75f, g.r.mat.needle_live);
        int arms = int(24 * tall) + 3;
        for (int i = 0; i < arms; ++i) {
            float u = .28f + .66f * i / arms, q = u * 4, a = 2.4f * i, reach = tall * (.46f - .34f * u) * rng.range(.75f, 1.2f);
            Vec3 at = lerp(trunk[int(q)], trunk[int(q) + 1], q - int(q)), end = at + normalize(heading(a, .25f + .9f * u)) * reach;
            stem(f, {at, lerp(at, end, .5f), end}, .0014f, .0007f, g.r.mat.twig_bark, kWoodPart);
            needles(f, rng, lerp(at, end, .1f), end, .0036f, .022f, .0008f, .72f, g.r.mat.needle_live);
        }
    }
}

void forb(Growth& g, const Shoots&) {
    auto& f = g.f;
    auto& mat = g.r.mat;
    Rng rng(g.r.seed);
    enum { Aster, Lupine, Carpet, Nettle, Yarrow };
    const int kind = g.r.variant;
    auto petals = [&](Vec3 c, float radius, int n, float rise, float width, MaterialId material) {
        float phase = turn(rng), jitter = rng.range(-.3f, .3f);
        for (int i = 0; i < n; ++i)
            lamina(f, c, heading(phase + kTwoPi * i / n, rise), {0, 0, 1},
                    {.length = radius, .width = width, .widest = .6f, .fold = .1f, .droop = .3f, .steps = 2},
                   material, kGrassPart, jitter);
    };
    int plants = std::array{9, 7, 26, 13, 8}[kind];
    float spread = std::array{.27f, .26f, .33f, .24f, .28f}[kind];
    for (int i = 0; i < plants; ++i) {
        Vec2 d = rng.disk();
        Vec3 foot = xyz(d * spread, -.02f);
        float edge = 1 - .3f * length(d), a = turn(rng), tone = rng.range(-.35f, .35f);
        bool cured = rng.chance(.5f * g.r.biome.cured);
        auto leaf = cured ? mat.thatch : mat.herb;
        if (kind == Carpet) {
            float tall = rng.range(.07f, .16f) * edge;
            Vec3 top = foot + heading(a) * (.15f * tall) + Vec3{0, 0, tall + .02f};
            stem(f, {foot, top}, .0013f, .0010f, mat.stalk, kGrassPart);
            int whorl = rng.range_int(4, 6);
            for (int k = 0; k < whorl; ++k)
                lamina(f, top, heading(a + kTwoPi * k / whorl, .12f), {0, 0, 1},
                       {.length = rng.range(.040f, .064f), .width = .034f, .widest = .5f, .fold = .16f, .droop = .5f,
                               .steps = 4}, leaf, kGrassPart, tone);
            if (rng.chance(.3f)) petals(top + Vec3{0, 0, .018f}, .013f, 4, .25f, .012f, mat.flower_white);
            continue;
        }
        float tall = (kind == Nettle ? rng.range(.24f, .46f)
                                 : kind == Aster ? rng.range(.18f, .42f) : rng.range(.20f, .44f)) * edge;
        auto line = grow_stem(rng, foot, heading(a, 5), tall + .02f, 4, .11f, .12f);
        auto at = [&](float u) {
            float q = clampf(u, 0, .999f) * 4;
            return lerp(line[int(q)], line[int(q) + 1], q - int(q));
        };
        stem(f, line, .0021f, .0010f, mat.stalk, kGrassPart);
        if (kind == Lupine) {
            for (int k = 0; k < 6; ++k) {
                float yaw = a + 2.4f * k;
                Vec3 from = at(.06f + .09f * k), hub = from + heading(yaw, .85f) * rng.range(.05f, .085f);
                stem(f, {from, hub}, .0009f, .0007f, mat.stalk, kGrassPart);
                for (int m = 0; m < 7; ++m)
                    lamina(f, hub, heading(yaw + kTwoPi * m / 7, .22f), {0, 0, 1},
                            {.length = rng.range(.032f, .046f), .width = .010f, .widest = .6f, .fold = .5f, .droop = .15f},
                                    leaf, kGrassPart, tone);
            }
            if (!cured && rng.chance(.7f))
                for (int k = 0; k < 24; ++k) {
                    float u = .60f + .40f * k / 24.f;
                    lamina(f, at(u), heading(2.4f * k, .5f), {0, 0, 1},
                            {.length = .014f - .007f * (u - .6f) / .4f, .width = .008f, .fold = .8f, .steps = 2},
                                    mat.flower_violet, kGrassPart,
                           rng.range(-.4f, .4f));
                }
            continue;
        }
        if (kind == Yarrow) {
            for (int k = 0; k < 8; ++k) { // feathered leaves
                float yaw = a + 2.4f * k, size = rng.range(.06f, .10f) * (1 - .06f * k);
                Vec3 from = at(.05f + .09f * k), way = normalize(heading(yaw, .55f)), wide{-way.y, way.x, 0};
                for (int m = 1; m < 6; ++m)
                    for (float side : {-1.f, 1.f})
                        lamina(f, from + way * (size * m / 6.f), way * .7f + wide * side, {0, 0, 1},
                                {.length = .20f * size, .width = .0055f, .steps = 2}, leaf, kGrassPart, tone);
                stem(f, {from, from + way * size}, .0009f, .0005f, mat.stalk, kGrassPart);
            }
            for (int k = 0; k < 13; ++k) { // a flat umbel
                Vec2 q = rng.disk();
                Vec3 hub = line.back() + xyz(q * .030f, .022f - .010f * dot(q, q));
                stem(f, {line.back(), hub}, .0006f, .0005f, mat.stalk, kGrassPart);
                petals(hub, .0075f, 5, .1f, .007f, cured ? mat.seed : mat.flower_white);
            }
            continue;
        }
        int pairs = kind == Nettle ? 6 : 4;
        for (int k = 0; k < pairs; ++k)
            for (float side : {0.f, kPi}) {
                float u = .08f + .82f * k / (pairs - 1);
                float size = (kind == Nettle ? .072f : .088f) * (1.05f - .55f * u) * rng.range(.8f, 1.15f);
                lamina(f, at(u), heading(a + side + 1.57f * k, .45f), {0, 0, 1},
                        {.length = size, .width = size * (kind == Nettle ? .46f : .34f), .widest = .38f, .fold = .24f,
                                .droop = .8f, .steps = 4},
                       leaf, kGrassPart, tone + rng.range(-.15f, .15f));
            }
        if (kind == Aster && rng.chance(.65f)) {
            petals(line.back(), .019f, 10, .14f, .0065f, cured ? mat.seed : mat.flower_yellow);
            Foundry::Stone eye{.size = .010f};
            f.stone(f.rounded, rng, line.back(), eye, mat.seed, kGrassPart);
        }
    }
}

void woodland_grass(Growth& g, const Shoots&) {
    Rng rng(g.r.seed);
    for (Vec3 t : tufts(rng, .30f, 2 + g.r.variant))
        tussock(g.f, rng, {t.x, t.y}, t.z,
                {.blades = int(150 * t.z), .spans = 4, .height = .38f, .spread = .060f, .arch = 1.15f, .droop = .68f,
                        .radius = .0017f,
                 .main = g.r.mat.blade, .second = g.r.mat.straw, .second_share = .10f + .9f * g.r.biome.cured,
                         .second_height = .85f});
}

void twig_fall(Growth& g, const Shoots&) {
    auto& f = g.f;
    Rng rng(g.r.seed);
    float radius = g.r.radius;
    int sticks = 13 + 4 * g.r.variant;
    for (int i = 0; i < sticks; ++i) {
        Vec2 d = rng.disk();
        bool branch = i < 2;
        float size = branch ? rng.range(.45f, .85f) : rng.range(.12f, .42f);
        float thick = branch ? rng.range(.009f, .016f) : rng.range(.0022f, .0055f);
        float a = turn(rng), z = thick + rng.range(0.f, .012f), tint = rng.range(-.7f, .7f);
        auto line = grow_stem(rng, xyz(d * (.62f * radius), z) - heading(a) * (.5f * size),
                heading(a, rng.range(-.01f, .05f)), size, 4, .16f, 0);
        for (Vec3& p : line) p.z = clampf(p.z, .6f * thick, .05f);
        stem(f, line, thick, .45f * thick, g.r.mat.wood, kSoilPart, tint);
        int forks = branch ? 4 : rng.range_int(0, 2);
        for (int k = 0; k < forks; ++k) {
            Vec3 from = line[1 + k % 4];
            float b = a + (k & 1 ? 1 : -1) * rng.range(.4f, 1.f), len = size * rng.range(.18f, .4f), up = rng.range(0.f, .35f);
            stem(f, {from, from + heading(b, up) * (.5f * len), from + heading(b, .6f * up) * len}, .5f * thick,
                    .2f * thick, g.r.mat.wood, kSoilPart, tint);
        }
    }
    // Bark comes off as strips that roll up along the grain while they dry.
    int curls = 7 + 2 * g.r.variant;
    for (int i = 0; i < curls; ++i) {
        Vec2 d = rng.disk();
        float len = rng.range(.06f, .24f), roll = rng.range(.010f, .024f), arc = rng.range(1.6f, 4.2f), yaw = turn(rng);
        float jitter = rng.range(-.8f, .8f);
        float dip = rng.range(-.08f, .08f), over = turn(rng);
        Mat4 xf = Mat4::translation(xyz(d * (.8f * radius), .7f * roll)) * Mat4::rotation_z(yaw)
                  * Mat4::rotation_y(dip) * Mat4::rotation_x(over);
        uint32_t base = f.leaves.positions.size();
        constexpr int along_n = 4, across = 6;
        for (int j = 0; j <= along_n; ++j)
            for (int k = 0; k <= across; ++k) {
                float u = float(j) / along_n, t = arc * (float(k) / across - .5f) * (1 - .25f * u), wide = roll * (1 + .35f * u);
                float ragged = (j == 0 || j == along_n) ? rng.range(-.06f, .06f) * len : 0;
                f.vertex(f.leaves, xf.transform_point({len * (u - .5f) + ragged, wide * std::sin(t), -wide * std::cos(t)}), jitter);
                f.leaves.uvs.push_back({float(k) / across, u});
            }
        for (uint32_t j = 0; j < along_n; ++j)
            for (uint32_t k = 0; k < across; ++k) {
                uint32_t a = base + j * (across + 1) + k, b = a + across + 1;
                f.face(f.leaves, a, b, b + 1, g.r.mat.bark, kSoilPart);
                f.face(f.leaves, a, b + 1, a + 1, g.r.mat.bark, kSoilPart);
            }
    }
}

void leaf_drift(Growth& g, const Shoots&) {
    auto& f = g.f;
    Rng rng(g.r.seed);
    Relief relief(rng);
    // Steep toward the obstacle at -Y, thinning out on the open side.
    auto heap = [&](Vec2 p) {
        float x = p.x / .56f, y = (p.y + .10f) / (p.y < -.10f ? .10f : .26f);
        float u = x * x + y * y + .5f * relief(p, 5);
        return .085f * std::max(0.f, 1 - u) * (1 + .5f * relief(p, 9)) - .03f * smoothstep(.75f, 1.2f, u);
    };
    f.mound(f.rounded, rng, {}, .56f, 10, 26, g.r.mat.leaf_bed, kSoilPart, heap, [&](Vec2 p) { return relief(p, 13); });
    bool small = g.r.biome.cured > .25f;
    for (int i = 0; i < (small ? 260 : 170); ++i) {
        Vec2 d = rng.disk();
        Vec2 p{.60f * d.x, -.06f + .25f * d.y};
        float pick = rng.uniform(), size = small ? rng.range(.030f, .055f) : rng.range(.055f, .105f);
        float lift = rng.range(.001f, .012f);
        auto material = rng.chance(.55f) ? g.r.mat.russet : g.r.mat.tan;
        size_t first = f.leaves.positions.size();
        using Shape = Foundry::LeafShape;
        f.leaf(rng, xyz(p), size, small || pick < .5f ? Shape::Ovate : pick < .85f ? Shape::Oak : Shape::Maple,
               material, kSoilPart, 1.35f, .75f);
        f.settle(first, lift, heap);
    }
    for (int i = 0; i < 6; ++i) {
        Vec2 d = rng.disk();
        Vec2 p{.5f * d.x, -.05f + .2f * d.y};
        float len = rng.range(.08f, .28f), w = rng.range(.0015f, .004f);
        f.twig(rng, xyz(p, std::max(0.f, heap(p)) + .015f), len, w, g.r.mat.wood);
    }
}

// Rubbish -----------------------------------------------------------------------

// A thin sheet that has been crumpled, trodden or folded. `height` displaces it.
template <class Height>
void sheet(Foundry& f, const Mat4& xf, Vec2 size, int cols, int rows, MaterialId material, float jitter, Height height) {
    uint32_t base = f.leaves.positions.size();
    for (int j = 0; j <= rows; ++j)
        for (int i = 0; i <= cols; ++i) {
            Vec2 p{(float(i) / cols - .5f) * size.x, (float(j) / rows - .5f) * size.y};
            Vec3 q = height(p);
            f.vertex(f.leaves, xf.transform_point(q), jitter);
            f.leaves.uvs.push_back({float(i) / cols, float(j) / rows});
        }
    for (int j = 0; j < rows; ++j)
        for (int i = 0; i < cols; ++i) {
            uint32_t a = base + j * (cols + 1) + i, b = a + cols + 1;
            f.face(f.leaves, a, a + 1, b + 1, material, kObjectPart);
            f.face(f.leaves, a, b + 1, b, material, kObjectPart);
        }
}
void film(Foundry& f, Rng& rng, Vec2 at, float size, MaterialId material) {
    Relief relief(rng);
    float yaw = turn(rng), aspect = rng.range(.55f, .95f), jitter = rng.range(-.4f, .4f);
    sheet(f, Mat4::translation(xyz(at)) * Mat4::rotation_z(yaw), {size, aspect * size}, 11, 9, material, jitter, [&](Vec2 p) {
        // Gathered folds pull the outline in and stand up where nothing holds them.
        float fold = ridged_fbm(xyz(p) * (3.2f / size) + relief.origin, 3), pull = 1 - .28f * relief(p, 2.6f / size);
        return Vec3{p.x * pull + .05f * size * relief(p + Vec2(9), 4 / size), p.y * pull,
                .004f + .16f * size * std::max(0.f, fold - .25f)};
    });
}
void card(Foundry& f, Rng& rng, Vec2 at, float size, MaterialId material) {
    Relief relief(rng);
    float yaw = turn(rng), crease = rng.range(-.2f, .3f) * size, bend = rng.range(.15f, .8f), aspect = rng.range(.5f, .9f);
    float jitter = rng.range(-.6f, .6f);
    float warp = rng.range(.01f, .04f);
    sheet(f, Mat4::translation(xyz(at)) * Mat4::rotation_z(yaw), {size, aspect * size}, 8, 6, material, jitter, [&](Vec2 p) {
        float past = std::max(0.f, p.x - crease), torn = 1 + .10f * relief(p, 9 / size);
        return Vec3{(p.x - past * (1 - std::cos(bend))) * torn, p.y * torn,
                .004f + past * std::sin(bend) + warp * std::abs(relief(p, 4 / size))};
    });
}
// A hollow vessel: a can or a bottle, flattened by a foot and lying on its side.
void vessel(Foundry& f, Rng& rng, Vec2 at, std::span<const Vec2> profile, float crush, MaterialId material) {
    constexpr int around = 12;
    Relief relief(rng);
    float yaw = turn(rng), jitter = rng.range(-.3f, .3f), spin = turn(rng), widest = 0;
    for (Vec2 p : profile) widest = std::max(widest, p.y);
    Mat4 xf = Mat4::translation(xyz(at, widest * (1 - crush) - .002f)) * Mat4::rotation_z(yaw);
    uint32_t base = f.leaves.positions.size();
    for (Vec2 p : profile)
        for (int i = 0; i <= around; ++i) {
            float a = spin + kTwoPi * i / around;
            float dent = 1 + .22f * crush * relief({p.x * 14, float(std::cos(a))}, 1.7f);
            f.vertex(f.leaves, xf.transform_point({p.x, p.y * std::cos(a) * dent * (1 + .35f * crush),
                    p.y * std::sin(a) * dent * (1 - crush)}), jitter);
            f.leaves.uvs.push_back({float(i) / around, p.x});
        }
    for (uint32_t j = 0; j + 1 < profile.size(); ++j)
        for (uint32_t i = 0; i < around; ++i) {
            uint32_t a = base + j * (around + 1) + i, b = a + around + 1;
            f.face(f.leaves, a, b, b + 1, material, kObjectPart);
            f.face(f.leaves, a, b + 1, a + 1, material, kObjectPart);
        }
}
void shards(Foundry& f, Rng& rng, Vec2 at, int count, MaterialId material) {
    for (int i = 0; i < count; ++i) {
        Vec2 d = rng.disk();
        float size = rng.range(.008f, .034f), yaw = turn(rng), lean = rng.range(-.5f, .5f), thick = .0022f;
        Mat4 xf = Mat4::translation(xyz(at + d * .10f, .35f * size * std::abs(lean) + .003f))
                  * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean);
        uint32_t base = f.broken.positions.size();
        float a0 = rng.range(-.2f, .2f), a1 = rng.range(1.7f, 2.6f), a2 = rng.range(3.6f, 4.8f), reach = rng.range(.5f, .9f);
        for (float z : {0.f, thick})
            for (Vec3 p : {heading(a0) * size, heading(a1) * (size * reach), heading(a2) * (size * .6f)})
                f.vertex(f.broken, xf.transform_point(p + Vec3{0, 0, z}), 0);
        for (uint32_t k = 0; k < 3; ++k) {
            uint32_t a = base + k, b = base + (k + 1) % 3;
            f.face(f.broken, a, b, b + 3, material, kObjectPart);
            f.face(f.broken, a, b + 3, a + 3, material, kObjectPart);
        }
        f.face(f.broken, base, base + 2, base + 1, material, kObjectPart);
        f.face(f.broken, base + 3, base + 4, base + 5, material, kObjectPart);
    }
}
void offcut(Foundry& f, Rng& rng, Vec2 at, float size, MaterialId material) {
    float wide = rng.range(.018f, .045f), thick = rng.range(.009f, .020f), yaw = turn(rng), jitter = rng.range(-.7f, .7f);
    float bevel = rng.range(-.02f, .02f);
    Mat4 xf = Mat4::translation(xyz(at, .5f * thick)) * Mat4::rotation_z(yaw) * Mat4::rotation_y(rng.range(-.03f, .03f));
    uint32_t base = f.broken.positions.size();
    for (float x : {-.5f, .5f})
        for (Vec2 q : {Vec2{-1, -1}, Vec2{1, -1}, Vec2{1, 1}, Vec2{-1, 1}})
            f.vertex(f.broken, xf.transform_point({x * size + bevel * q.x, .5f * wide * q.x, .5f * thick * q.y}), jitter);
    for (uint32_t k = 0; k < 4; ++k) {
        uint32_t a = base + k, b = base + (k + 1) % 4;
        f.face(f.broken, a, a + 4, b + 4, material, kObjectPart);
        f.face(f.broken, a, b + 4, b, material, kObjectPart);
    }
    f.face(f.broken, base, base + 1, base + 2, material, kObjectPart);
    f.face(f.broken, base, base + 2, base + 3, material, kObjectPart);
    f.face(f.broken, base + 4, base + 6, base + 5, material, kObjectPart);
    f.face(f.broken, base + 4, base + 7, base + 6, material, kObjectPart);
}

void refuse(Growth& g, const Shoots&) {
    auto& f = g.f;
    auto& mat = g.r.mat;
    Rng rng(g.r.seed);
    auto spot = [&](float share = .8f) {
        Vec2 d = rng.disk();
        return d * (share * g.r.radius);
    };
    constexpr Vec2 can[] = {{-.058f, 0}, {-.058f, .026f}, {-.052f, .033f}, {-.018f, .033f}, {.018f, .033f}, {.052f, .033f},
            {.060f, .025f}, {.057f, 0}};
    constexpr Vec2 bottle[] = {{-.105f, 0}, {-.105f, .028f}, {-.095f, .033f}, {-.04f, .031f}, {0, .033f}, {.045f, .032f},
            {.075f, .020f}, {.092f, .012f}, {.110f, .012f}, {.110f, 0}};
    auto wrappers = [&](int n) {
        for (int i = 0; i < n; ++i) {
            Vec2 p = spot();
            float size = rng.range(.045f, .11f), pick = rng.uniform();
            film(f, rng, p, size, pick < .35f ? mat.paper : pick < .6f ? mat.wrap_red : pick < .8f ? mat.wrap_blue : mat.foil);
        }
    };
    auto cards = [&](int n, float lo, float hi, float share) {
        for (int i = 0; i < n; ++i) {
            Vec2 p = spot(share);
            float size = rng.range(lo, hi);
            card(f, rng, p, size, mat.card);
        }
    };
    auto offcuts = [&](int n, float lo, float hi) {
        for (int i = 0; i < n; ++i) {
            Vec2 p = spot();
            float size = rng.range(lo, hi);
            offcut(f, rng, p, size, mat.lumber);
        }
    };
    auto trodden = [&](std::span<const Vec2> profile, float lo, float hi, MaterialId material) {
        Vec2 p = spot();
        float crush = rng.range(lo, hi);
        vessel(f, rng, p, profile, crush, material);
    };
    switch (g.r.variant) {
    case 0: // a torn carrier bag and what blew in with it
        film(f, rng, spot(.4f), .30f, mat.film_white);
        wrappers(4);
        break;
    case 1:
        trodden(can, .15f, .5f, mat.foil);
        trodden(can, .4f, .72f, mat.wrap_red);
        shards(f, rng, spot(.5f), 11, mat.glass_green);
        wrappers(2);
        break;
    case 2:
        cards(1, .24f, .30f, .4f);
        cards(3, .06f, .13f, .8f);
        offcuts(2, .10f, .24f);
        break;
    case 3:
        trodden(bottle, .2f, .5f, mat.film_clear);
        wrappers(3);
        offcuts(2, .06f, .16f);
        break;
    case 4: // demolition crumbs
        shards(f, rng, spot(.4f), 15, mat.glass_brown);
        for (int i = 0; i < 9; ++i) {
            Vec2 p = spot(.9f);
            Foundry::Stone s{.size = rng.range(.015f, .065f)};
            f.stone(f.broken, rng, xyz(p), s, i % 3 ? mat.brick : mat.gravel, kObjectPart);
        }
        offcuts(1, .12f, .30f);
        break;
    default: {
        film(f, rng, spot(.5f), .22f, mat.film_blue);
        trodden(can, .5f, .7f, mat.wrap_blue);
        cards(1, .10f, .14f, .8f);
        // A loose end of twine
        Vec2 from = spot(.5f);
        float way = turn(rng);
        auto line = grow_stem(rng, xyz(from, .003f), heading(way), .5f, 9, .75f, 0);
        for (Vec3& p : line) p.z = .003f;
        stem(f, line, .0014f, .0014f, mat.wrap_blue, kObjectPart);
        wrappers(2);
    }
    }
}

struct ShootSpec {
    const char* name;
    void (*build)(Foundry&, const Recipe&);
};
constexpr std::array<ShootSpec, 8> kShoots{{ // in the order of Shoots, two variants each
    {"frond", frond},
    {"bracken", bracken},
    {"fir_branch", conifer_branch<false>},
    {"pine_branch", conifer_branch<true>},
    {"spray", broadleaf_spray},
    {"bramble_sprig", bramble_sprig},
    {"twiglet", shrub_twiglet},
    {"withy", willow_withy},
}};
struct StratumSpec {
    const char* name;
    int variants;
    float radius;
    PartId part;
    bool live;
    void (*build)(Growth&, const Shoots&);
};
constexpr std::array<StratumSpec, kGroundStratumCount> kStrata{{
    {"fern", 4, .60f, kShrubPart, true, fern},
    {"forb", 5, .33f, kGrassPart, true, forb},
    {"woodland_grass", 3, .40f, kGrassPart, true, woodland_grass},
    {"conifer_seedling", 3, .22f, kLeafPart, true, conifer_seedling},
    {"conifer_sapling", 4, .45f, kLeafPart, true, conifer_sapling},
    {"broadleaf_sapling", 3, .50f, kLeafPart, true, broadleaf_sapling},
    {"bramble", 3, .95f, kShrubPart, true, bramble},
    {"shrub", 4, .75f, kShrubPart, true, shrub},
    {"willow_thicket", 3, .65f, kShrubPart, true, willow},
    {"twig_fall", 3, .50f, kSoilPart, false, twig_fall},
    {"leaf_drift", 3, .55f, kSoilPart, false, leaf_drift},
    {"refuse", 6, .32f, kObjectPart, false, refuse},
}};

struct FamilySpec {
    const char* name;
    int variants;
    float radius;
    PartId part;
    bool live;
    void (*build)(Foundry&, const Recipe&);
};
constexpr std::array<FamilySpec, kGroundFamilyCount> kFamilies{{
    {"soil_clods", 4, .70f, kSoilPart, false, soil_clods},
    {"gravel_carpet", 4, .50f, kSoilPart, false, gravel_carpet},
    {"conifer_duff", 4, .75f, kSoilPart, false, conifer_duff},
    {"broadleaf_litter", 4, .75f, kSoilPart, false, broadleaf_litter},
    {"turf_fine", 4, .36f, kGrassPart, true, [](Foundry& f, const Recipe& r) { turf(f, r, .0013f, .070f); }},
    {"turf_med", 4, .72f, kGrassPart, true, [](Foundry& f, const Recipe& r) { turf(f, r, .0021f, .100f); }},
    {"turf_coarse", 4, 1.40f, kGrassPart, true, [](Foundry& f, const Recipe& r) { turf(f, r, .0036f, .135f); }},
    {"bunchgrass", 4, .50f, kGrassPart, false, bunchgrass},
    {"moss_cushion", 3, .50f, kGrassPart, true, moss_cushion},
    {"scree_talus", 4, 1.00f, kRockPart, false, scree_talus},
    {"river_cobble", 4, .55f, kSoilPart, false, river_cobble},
    {"riparian_sedge", 3, .60f, kGrassPart, true, riparian_sedge},
    {"burn_char_debris", 3, .70f, kSoilPart, false, burn_debris},
}};

// Mean reflectance weighted by the area each primitive presents to the zenith.
void measure(GroundFamilyInfo& info, std::span<const Prototype> prototypes, const std::vector<Prototype>& all,
        const MaterialLibrary& library) {
    Vec3 rgb;
    float nir = 0, total = 0;
    auto add = [&](MaterialId id, float area) {
        const auto& r = library.get(id).reflectance;
        rgb += r.to_linear_srgb() * area;
        nir += r.nir_850nm() * area;
        total += area;
    };
    for (auto& proto : prototypes) {
        for (auto& m : proto.meshes) {
            for (size_t i = 0; i < m.triangle_count(); ++i) {
                Vec3 a = m.positions[m.indices[3 * i]], b = m.positions[m.indices[3 * i + 1]];
                Vec3 c = m.positions[m.indices[3 * i + 2]];
                float up = cross(b - a, c - a).z;
                if (std::max({a.z, b.z, c.z}) > 0) add(m.face_materials[i],
                        .5f * (m.double_sided ? std::abs(up) : std::max(0.f, up)));
            }
            for (Vec3 p : m.positions) info.height = std::max(info.height, p.z);
        }
        for (auto& c : proto.curves) {
            for (auto i : c.indices) {
                Vec4 a = c.vertices[i], b = c.vertices[i + 1];
                add(c.material, (a.w + b.w) * length(Vec2{b.x - a.x, b.y - a.y}));
            }
            for (Vec4 p : c.vertices) info.height = std::max(info.height, p.z);
        }
        // Shoots lie at every angle, so their whole surface stands in for what they show from above.
        for (auto& g : proto.sub_instances)
            for (auto& xf : g.transforms)
                for (auto& m : all[g.prototype_index].meshes) {
                    float scale = length(xf.transform_vector({1, 0, 0}));
                    for (size_t i = 0; i < m.triangle_count(); ++i) {
                        Vec3 a = m.positions[m.indices[3 * i]], b = m.positions[m.indices[3 * i + 1]];
                        Vec3 c = m.positions[m.indices[3 * i + 2]];
                        add(m.face_materials[i], .25f * length(cross(b - a, c - a)) * scale * scale);
                    }
                    for (Vec3 p : m.positions) info.height = std::max(info.height, xf.transform_point(p).z);
                }
    }
    info.albedo = rgb / total;
    info.nir = nir / total;
}
} // namespace

GroundBiome parse_ground_biome(std::string_view name) {
    for (size_t i = 0; i < kTraits.size(); ++i)
        if (kTraits[i].name == name) return GroundBiome(i);
    throw std::invalid_argument("Unknown ground biome: " + std::string(name));
}

std::string_view ground_biome_name(GroundBiome biome) { return traits(biome).name; }

GroundPalette GroundPalette::build(MaterialLibrary& library, Seed seed, GroundBiome biome, bool include_forbs) {
    GroundPalette palette;
    palette.biome = biome;
    auto& t = traits(biome);
    auto materials = make_materials(library, t);
    size_t total = 0;
    for (auto& f : kFamilies) total += f.variants;
    for (auto& s : kStrata) total += s.variants;
    palette.prototypes.reserve(total + 2 * kShoots.size());
    for (size_t i = 0; i < kFamilies.size(); ++i) {
        auto& spec = kFamilies[i];
        auto& info = palette.families[i];
        info = {uint32_t(palette.prototypes.size()), uint32_t(spec.variants), spec.radius, 0, spec.part, spec.live};
        for (int v = 0; v < spec.variants; ++v) {
            Foundry foundry;
            spec.build(foundry, {t, materials, seed.child(spec.name, v), v, spec.radius, include_forbs});
            palette.prototypes.push_back(foundry.finish("ground_" + std::string(spec.name)));
        }
        measure(info, palette.variants(GroundFamily(i)), palette.prototypes, library);
    }
    const uint32_t shoot = uint32_t(palette.prototypes.size());
    const Shoots shoots{shoot, shoot + 2, shoot + 4, shoot + 6, shoot + 8, shoot + 10, shoot + 12, shoot + 14};
    for (auto& spec : kShoots)
        for (int v = 0; v < 2; ++v) {
            Foundry foundry;
            spec.build(foundry, {t, materials, seed.child(spec.name, v), v, 0, include_forbs});
            palette.prototypes.push_back(foundry.finish("ground_shoot_" + std::string(spec.name)));
        }
    for (size_t i = 0; i < kStrata.size(); ++i) {
        auto& spec = kStrata[i];
        auto& info = palette.strata[i];
        info = {uint32_t(palette.prototypes.size()), uint32_t(spec.variants), spec.radius, 0, spec.part, spec.live};
        for (int v = 0; v < spec.variants; ++v) {
            Foundry foundry;
            Recipe recipe{t, materials, seed.child(spec.name, v), v, spec.radius, include_forbs};
            Growth growth{foundry, recipe};
            spec.build(growth, shoots);
            growth.finish();
            palette.prototypes.push_back(foundry.finish("ground_" + std::string(spec.name)));
        }
        measure(info, palette.variants(GroundStratum(i)), palette.prototypes, library);
    }
    return palette;
}

AssetStats GroundPalette::stats() const {
    AssetGeometry asset;
    asset.prototypes = prototypes;
    return geom_ops::compute_asset_stats(asset);
}

size_t GroundPopulation::count() const {
    size_t n = 0;
    for (auto& g : groups) n += g.count();
    return n;
}

size_t GroundPopulation::count(const GroundPalette& palette, GroundFamily family) const {
    auto& info = palette.info(family);
    size_t n = 0;
    for (uint32_t i = 0; i < info.count; ++i) n += groups.at(info.first + i).count();
    return n;
}

size_t GroundPopulation::count(const GroundPalette& palette, GroundStratum stratum) const {
    auto& info = palette.info(stratum);
    size_t n = 0;
    for (uint32_t i = 0; i < info.count; ++i) n += groups.at(info.first + i).count();
    return n;
}

namespace {
float slope_of(const GroundSample& s) {
    return s.slope_deg >= 0 ? s.slope_deg : rad_to_deg(std::acos(clampf(normalize(s.normal).z, -1, 1)));
}
bool natural(int part) { return part >= 1 && part <= 3; }
constexpr float kWheelOffset = .775f, kTwoLanes = 2.6f; // metres from the middle of a lane, half width with two lanes
bool on_track(const GroundSample& s) { return s.road_unpaved && s.road_dist <= 0; }
bool open_ground(const GroundSample& s) {
    return s.paving_clearance >= 0 && s.water_dist >= 0 && (natural(s.part) || on_track(s)) &&
           (s.road_unpaved || s.road_dist >= 0);
}

struct Populator {
    const GroundPalette& palette;
    const GroundQuery& query;
    const Traits& biome;
    float density, cell;
    Vec3 noise_origin{};

    struct Placement {
        uint32_t prototype;
        float rank;  // The budget keeps the lowest ranks
        float girth; // Radius of a shrub or sapling, which stands only where no earlier one crowds it. 0 for the rest
        Mat4 transform;
        InstanceState state;
    };
    std::vector<Placement> placed{};

    enum class Pose { Lie, Grow, Flow };
    struct Layer {
        F family;
        float cover;             // Footprint area laid down per unit of ground area
        Pose pose = Pose::Lie;
        float size = 1;          // Scale multiplier
        float overhang = .10f;   // Metres the footprint may pass the waterline
        float squash = 1;        // Vertical scale, for compacted surfaces
        bool feature = false;    // Follows a road, bank or boundary: last to go when over budget
        bool wet = false;        // Takes a damp sheen from the bank
        float scorch = 0;
    };

    float noise(Vec2 p, float frequency, float channel) const {
        return gradient_noise(Vec3{p.x * frequency, p.y * frequency, channel} + noise_origin);
    }

    // Pull an instance toward the measured color of its site. Live foliage keeps its red edge, and earth
    // stays inside the reflectance range of dry minerals.
    void harmonize(InstanceState& state, const GroundFamilyInfo& info, const GroundSample& s) const {
        if (!s.has_albedo_prior) return;
        Vec3 prior = vmax(s.albedo_rgbnir.xyz(), Vec3(.008f));
        float prior_nir = std::max(.01f, s.albedo_rgbnir.w);
        float ndvi = (prior_nir - prior.x) / (prior_nir + prior.x);
        bool grass = info.part == kGrassPart;
        // A crown or a lawn in the prior says nothing about the soil and litter below it.
        float trust = grass ? .72f : .72f * (1 - .85f * smoothstep(.22f, .48f, ndvi)) * (1 - .6f * saturate(s.canopy));
        float level = clampf(luminance(prior) / std::max(.01f, luminance(info.albedo)), .5f, grass ? 2.2f : 2.6f);
        Vec3 hue = prior / info.albedo / std::max(1e-4f, luminance(prior) / std::max(.01f, luminance(info.albedo)));
        Vec3 target = clamp(hue, .72f, 1.38f) * level;
        float cap = grass ? .34f : .42f;
        for (int k = 0; k < 3; ++k) {
            float tint = lerpf(1, target[k], trust);
            state.tint_scale[k] *= std::min(tint, std::max(1.f, cap / std::max(.01f, info.albedo[k])));
        }
        float lo = info.live ? std::max(.62f, .30f / info.nir) : .5f;
        float hi = info.live ? std::max(1.f, .55f / info.nir) : std::max(1.f, .40f / info.nir);
        state.nir_scale *= clampf(lerpf(1, prior_nir / info.nir, trust), std::min(1.f, lo), hi);
    }

    void lay(const Layer& layer, Vec2 center, float size, Rng& rng) {
        auto& info = palette.info(layer.family);
        float scale = clampf(.80f * size / info.radius, .72f, std::max(1.5f, .8f * cell)) * layer.size;
        float expected = density * layer.cover * size * size / (kPi * info.radius * info.radius * scale * scale);
        if (!(expected > 0)) return;
        float draw = rng.uniform();
        int count = int(expected + draw);
        for (int i = 0; i < count; ++i) {
            // Every draw happens before any rejection, so a changed neighborhood never shifts later instances.
            float jx = rng.uniform(), jy = rng.uniform(), yaw = turn(rng);
            float grow = rng.range(.80f, 1.22f), stretch = rng.range(.86f, 1.12f), rise = rng.range(.82f, 1.18f);
            float shade = rng.normal(0, .075f), rank = rng.uniform();
            uint32_t variant = rng.range_int(0, int(info.count) - 1);
            Vec2 p = center + Vec2{jx - .5f, jy - .5f} * size;
            if (p.x < query.min_xy.x || p.y < query.min_xy.y || p.x > query.max_xy.x || p.y > query.max_xy.y) continue;
            auto s = query.sample(p);
            if (!open_ground(s)) continue;
            float reach = std::min(s.paving_clearance, s.water_dist + (info.live ? -.12f : layer.overhang));
            if (!s.road_unpaved) reach = std::min(reach, s.road_dist + .12f); // Grit spills a hand's width onto asphalt
            float k = std::min(scale * grow, reach / (info.radius * std::max(1.f, stretch)));
            if (k < .26f) continue;
            place(layer, info, s, p, k, stretch, rise * layer.squash, yaw, shade,
                  layer.feature ? .35f * rank : rank, info.first + variant);
        }
    }

    void place(const Layer& layer, const GroundFamilyInfo& info, const GroundSample& s, Vec2 p, float k, float stretch,
               float rise, float yaw, float shade, float rank, uint32_t prototype) {
        Vec3 n = normalize(s.normal);
        if (layer.pose == Pose::Flow && length(s.flow_dir) > 1e-6f)
                yaw = std::atan2(s.flow_dir.y, s.flow_dir.x) + .25f * (yaw / kPi - 1);
        // The base plane always follows the slope. Plants still grow most of the way toward the zenith.
        Vec3 h = heading(yaw);
        Vec3 x = normalize(h - n * dot(h, n)), y = cross(n, x);
        Vec3 up = layer.pose == Pose::Grow ? normalize(lerp(n, {0, 0, 1}, .7f)) : n;
        Mat4 xf = Mat4::from_basis(x * k, y * (k * stretch), up * (k * rise), xyz(p, s.z));

        InstanceState state;
        float macro = noise(p, .16f, 3.7f) + .5f * noise(p, .61f, 9.1f);
        float damp = info.live ? 0 : .30f * saturate(s.moisture);
        float gain = clampf((1 + shade + .13f * macro) * (1 - damp), .5f, 1.35f);
        state.tint_scale = Vec3{1 + .035f * macro, 1, 1 - .045f * macro} * gain;
        state.nir_scale = gain;
        harmonize(state, info, s);
        if (layer.wet) state.moisture = .42f * (1 - smoothstep(.05f, .9f, s.water_dist));
        state.scorch = saturate(layer.scorch);
        if (on_track(s) && info.part == kSoilPart) {
            state.part_override = kRoadPart;
            state.instance_id = s.road_instance_id;
        }
        placed.push_back({prototype, rank, 0, xf, state});
    }

    bool intricate(const GroundSample& s, float size) const {
        float near = .75f * size;
        return std::abs(s.paving_clearance) < near + .6f || std::abs(s.road_dist) < near + 1.1f ||
               std::abs(s.water_dist) < near + 2.4f;
    }

    void visit(Vec2 center, float size, Seed seed) {
        auto s = query.sample(center);
        if (s.paving_clearance < -.75f * size || s.water_dist < -.75f * size) return;
        // Shares of soil, rock and grass around the cell. Mixed shares feather one cover into the next.
        std::array<float, 4> share{};
        float warp = .3f * size * noise(center, .83f, 5.3f);
        for (Vec2 d : {Vec2{0, 0}, Vec2{.42f, .34f}, Vec2{-.36f, .43f}, Vec2{-.43f, -.35f}, Vec2{.35f, -.42f}}) {
            int part = s.part;
            if (d.x != 0) part = query.sample(center + d * size + Vec2{warp, -warp}).part;
            if (natural(part)) share[part] += .2f;
        }
        if (on_track(s)) share = {0, 1, 0, 0};
        bool mixed = std::max({share[1], share[2], share[3]}) < .99f;
        if (size > .75f && (mixed || intricate(s, size))) {
            for (int i = 0; i < 4; ++i)
                visit(center + Vec2{i & 1 ? .25f : -.25f, i & 2 ? .25f : -.25f} * size, .5f * size, seed.child(i));
            return;
        }
        compose(s, share, mixed, center, size, seed);
    }

    void compose(const GroundSample& s, const std::array<float, 4>& share, bool mixed, Vec2 p, float size, Seed seed) {
        float wear = saturate(s.wear), canopy = saturate(s.canopy), moist = saturate(s.moisture);
        float burn = saturate(std::max(s.burn, biome.burn_floor * (.75f + .9f * noise(p, .11f, 1.9f))));
        float alive = 1 - smoothstep(.15f, .8f, burn);
        float slope = slope_of(s);
        // Bank, shoulder and steepness override the mapped landcover.
        float bank = s.water_dist >= -.5f * size ? 1 - smoothstep(1.3f, 2.4f, s.water_dist) : 0;
        float steep = smoothstep(28, 40, slope) * (1 - bank);
        float rock = std::max(share[2], steep * (share[1] + share[3]));
        float soil = share[1] * (1 - steep), grass = share[3] * (1 - steep);
        bool track = on_track(s);
        float shoulder = s.road_unpaved ? .55f : .32f;
        float verge = !track && s.road_dist > -.5f * size ? std::exp(-std::max(0.f, s.road_dist) / shoulder) : 0;
        // Patches a few metres wide, then clumps
        float patch = noise(p, .19f, 0) + .6f * noise(p, .47f, 2.3f);
        float clump = saturate(.5f + 1.7f * noise(p, .8f, 7.7f));

        std::array<Layer, 16> layers;
        size_t n = 0;
        auto add = [&](Layer l) {
            if (l.cover > .004f) layers[n++] = l;
        };
        if (track) {
            // Wheels press two tracks into the bed and throw loose stone to the crown and edges.
            float rut = 0, stone = saturate(std::max(s.road_gravel, s.gravel));
            if (float half = s.road_half_width; half > 0) {
                float off = half + s.road_dist, u = off / half;
                // The ruts that earthwork presses into the terrain lie at the same places.
                float lane = half < kTwoLanes ? 0 : .5f * half, wheel = std::min(kWheelOffset, half - .3f);
                for (float x : {lane - wheel, lane + wheel})
                    rut = std::max(rut, std::exp(-(off - std::abs(x)) * (off - std::abs(x)) / (.36f * .36f)));
                add({.family = F::Bunchgrass, .cover = .22f * (1 - smoothstep(.05f, .22f, u)) * (1 - wear) * clump * alive,
                     .pose = Pose::Grow, .size = .55f, .feature = true});
            }
            add({.family = F::GravelCarpet, .cover = 3.6f * stone * (1 - .5f * rut), .size = .9f, .squash = 1 - .42f * rut,
                    .feature = true});
            add({.family = F::SoilClods, .cover = .25f + .25f * rut + .35f * (1 - stone), .size = .75f, .squash = .55f, .feature = true});
            return emit(layers, n, p, size, seed);
        }
        // Litter gathers where a trunk, rock or root stops it, as long as there are trees to shed it.
        float shaded = std::max(canopy, biome.litter_floor * saturate(.8f + 1.5f * patch));
        shaded = saturate(shaded + s.drift * std::max(.8f * canopy, 2 * biome.litter_floor));
        // Drops from the eaves wash the fines out of a narrow strip and leave the pebbles.
        float splash = s.wall_dist >= 0 ? (1 - smoothstep(.16f, .52f, s.wall_dist + .12f * patch)) * (1 - .6f * canopy) : 0;
        float litter = shaded * alive * (1 - .82f * wear) * (soil + .22f * grass);
        float duff = 3.7f * biome.conifer * litter, leaves = 3.5f * biome.broadleaf * litter;
        float moss = 1.5f * biome.moss * (.12f + .55f * canopy + .75f * moist) * saturate(.35f + 1.8f * patch) * alive *
                     (1 - wear) * (soil + .10f * grass + .2f * rock);
        float gravel = saturate(std::max(s.gravel, biome.gravel_floor * saturate(.55f + 1.6f * patch)));
        float covered = saturate(.55f * (duff + leaves));
        bool edge = mixed || verge > .05f;

        add({.family = F::SoilClods, .cover = (1.05f * soil * (1 - .75f * covered) + grass * (.07f + .55f * wear + .22f *
                saturate(-patch))) *
                                              (1 - .5f * gravel), .feature = edge});
        add({.family = F::GravelCarpet,
             .cover = (soil + .6f * grass) * (2.8f * gravel * smoothstep(.04f, .22f,
                     gravel) + (s.road_unpaved ? 1.7f * s.road_gravel : .8f) * verge + 2.4f * soil * splash) + .38f * rock,
             .size = .9f, .feature = edge});
        add({.family = F::ConiferDuff, .cover = duff});
        add({.family = F::BroadleafLitter, .cover = leaves});
        add({.family = F::MossCushion, .cover = moss, .size = .8f});
        add({.family = F::BurnCharDebris, .cover = 2.0f * burn * (soil + .75f * grass + .25f * rock)});

        F sward = size <= .75f ? F::TurfFine : size <= 1.5f ? F::TurfMed : F::TurfCoarse;
        add({.family = sward,
             .cover = 3.6f * grass * (1 - .78f * wear) * (1 - .55f * smoothstep(.35f, .95f, burn)) * (1 - .35f * bank) *
                      (1 - .25f * saturate(-1.5f * patch)),
             .pose = Pose::Grow, .size = .95f, .squash = (1 - .45f * wear) * clampf(.95f + .5f * patch, .65f, 1.25f),
                     .feature = mixed,
             .scorch = .9f * smoothstep(.2f, .7f, burn)});
        // Tufts keep off trodden earth, and prefer sun and the edges of paths.
        float untrodden = 1 - smoothstep(.45f, .65f, wear);
        float weeds = soil * (.62f * biome.bunch + .30f * verge + .5f * splash) + grass * (.30f * biome.bunch *
                saturate(.4f - patch) + .16f * verge);
        add({.family = F::Bunchgrass, .cover = weeds * untrodden * clump * (1 - .6f * canopy) * (1 - .8f * bank) * alive,
             .pose = Pose::Grow, .size = .85f, .feature = verge > .1f});
        add({.family = F::ScreeTalus, .cover = 1.9f * rock, .overhang = 0});
        add({.family = F::ScreeTalus, .cover = .9f * biome.scree * soil * (1 - bank) * saturate(1.6f * patch) * (1 - wear) *
                (1 + 2 * smoothstep(12, 28, slope)),
             .size = .55f, .overhang = 0});
        add({.family = F::RiverCobble, .cover = 2.3f * bank * (1 - .5f * grass) * (1 - .5f * saturate(1.4f * patch)),
                .pose = Pose::Flow, .size = .9f,
             .overhang = .45f, .feature = true, .wet = true});
        float damp_margin = bank * (.35f + .65f * smoothstep(.1f, .7f, s.water_dist));
        add({.family = F::RiparianSedge, .cover = .85f * damp_margin * saturate(.35f + 1.5f * patch + .5f * clump) * alive *
                (1 - wear),
             .pose = Pose::Grow, .size = .85f, .overhang = .25f, .feature = true});
        emit(layers, n, p, size, seed);
    }

    // Undergrowth: plants per square metre at a point, each kind in its own patches.
    std::array<float, kGroundStratumCount> undergrowth(const GroundSample& s, Vec2 p) const {
        using S = GroundStratum;
        std::array<float, kGroundStratumCount> rate{};
        auto set = [&](S kind, float x) { rate[size_t(kind)] = std::max(0.f, x); };
        auto grove = [&](float frequency, float channel) {
            return smoothstep(0, .34f, noise(p, frequency, channel) + .4f * noise(p, 3.3f * frequency, channel + 13.7f));
        };
        auto& flora = kFlora[size_t(palette.biome)];
        float wear = saturate(s.wear), canopy = saturate(s.canopy), moist = saturate(s.moisture), under = saturate(s.understory);
        float shelter = std::max(0.f, s.shelter_dist), wall = std::max(0.f, s.wall_dist);
        bool track = on_track(s);
        if (s.refuse > .01f) {
            // The wind drops what it carries at the foot of a wall or a fence, and feet clear the middle of a lane.
            float lee = std::exp(-std::max(0.f, wall - .15f) / .28f), kerb = s.road_dist > 0 ? std::exp(-s.road_dist / .35f) : 0;
            set(S::Refuse, saturate(s.refuse) * (.22f + 5 * lee + 1.8f * kerb + .8f * s.drift)
                           * (.35f + 1.2f * grove(.55f, 31.3f)) * (track ? .15f : 1));
        }
        if (track) return rate;
        float burn = saturate(std::max(s.burn, biome.burn_floor * .8f));
        float dead = 1 - smoothstep(.15f, .8f, s.burn);
        float wild = dead * (1 - smoothstep(.22f, .55f, wear)) * (1 - .8f * smoothstep(.3f, .7f, s.gravel)) *
                     (1 - smoothstep(34, 46, slope_of(s))) * (s.part == kRockPart ? .12f : 1);
        float rough = std::max(under, flora.wild) * wild;
        float hug = std::exp(-shelter / .55f);
        float light = 1 - .55f * canopy, damp = smoothstep(.08f, .45f, std::max(.9f * canopy, moist));
        // Bare ground between the patches keeps the floor readable.
        set(S::Fern, flora.fern * rough * damp * (.05f + (.9f + .9f * under) * grove(.21f, 41.1f) + .9f * hug));
        set(S::Forb, flora.forb * rough * (1 - .45f * canopy) * (.10f + 1.5f * grove(.33f, 47.9f) + .9f * hug));
        set(S::WoodlandGrass, flora.grass * rough * (1 - .35f * canopy) * (.06f + 1.9f * grove(.27f, 53.3f) + 1.1f * hug));
        set(S::ConiferSeedling, flora.seedling * wild * under * light * (.04f + .75f * grove(.17f, 59.7f)));
        set(S::ConiferSapling, flora.conifer * wild * under * light * (.06f + .62f * grove(.15f, 61.1f)));
        set(S::BroadleafSapling, flora.broadleaf * wild * under * light * (.06f + .60f * grove(.16f, 67.3f)));
        set(S::Bramble, flora.bramble * wild * under * (.02f + .60f * grove(.14f, 71.9f)));
        set(S::Shrub, flora.shrub * wild * under * light * (.06f + .95f * grove(.13f, 73.7f)));
        float bank = 1 - smoothstep(.8f, 3.f, s.water_dist);
        set(S::WillowThicket, flora.willow * wild * std::max(under, .35f * flora.wild * bank)
                                  * smoothstep(.42f, .75f, std::max(moist, bank)) *
                                  (.05f + .75f * grove(.18f, 79.3f)));
        float sheds = saturate(biome.conifer + biome.broadleaf);
        set(S::TwigFall, sheds * dead * (1 - .8f * wear) * canopy
                             * (.12f + .45f * grove(.4f, 83.9f) + .8f * hug) * (1 - .5f * burn));
        float edge = std::min(shelter, wall);
        set(S::LeafDrift, biome.broadleaf * dead * std::max(canopy, .5f * s.drift) * (1 - .5f * wear) * 2.6f
                              * std::exp(-edge * edge / .05f) *
                              grove(.6f, 89.3f));
        return rate;
    }

    struct Woody {
        Vec2 at;
        float radius;
    };
    std::map<std::pair<int, int>, std::vector<Woody>> thicket{}; // by cells of 2 m

    bool crowded(Vec2 p, float radius) {
        int cx = int(std::floor(p.x / 2)), cy = int(std::floor(p.y / 2));
        for (int y = cy - 1; y <= cy + 1; ++y)
            for (int x = cx - 1; x <= cx + 1; ++x)
                if (auto it = thicket.find({x, y}); it != thicket.end())
                    for (auto& w : it->second)
                        if (length(w.at - p) < .55f * (w.radius + radius)) return true;
        thicket[{cx, cy}].push_back({p, radius});
        return false;
    }

    void plant(Vec2 lo, float size, Seed seed) {
        using S = GroundStratum;
        // Trials per square metre bound the sum of all rates. Wide cells of large areas spread the low plants out.
        const float trials = 6 / std::max(1.f, cell);
        Rng rng(seed);
        float expected = trials * size * size, whole = std::floor(expected);
        int count = int(whole) + rng.chance(expected - whole);
        for (int i = 0; i < count; ++i) {
            Rng local(seed.child(uint64_t(i)));
            float jx = local.uniform(), jy = local.uniform(), pick = local.uniform() * trials, rank = local.uniform();
            float yaw = turn(local), grow = local.range(.78f, 1.22f), stretch = local.range(.90f, 1.10f);
            float rise = local.range(.86f, 1.16f);
            float shade = local.normal(0, .08f), lean = local.range(0, .10f), away = turn(local), draw = local.uniform();
            Vec2 p = lo + Vec2{jx, jy} * size;
            if (p.x > query.max_xy.x || p.y > query.max_xy.y) continue;
            auto s = query.sample(p);
            if (!open_ground(s)) continue;
            auto rate = undergrowth(s, p);
            size_t kind = 0;
            auto low = [](size_t k) {
                return k == size_t(S::Fern) || k == size_t(S::Forb) || k == size_t(S::WoodlandGrass) || k >= size_t(S::TwigFall);
            };
            for (; kind < rate.size(); ++kind) {
                float share = density * rate[kind] / (low(kind) ? std::max(1.f, cell) : 1);
                if (pick < share) break;
                pick -= share;
            }
            if (kind == rate.size()) continue;
            const auto stratum = S(kind);
            auto& info = palette.info(stratum);
            bool woody = stratum >= S::ConiferSapling && stratum <= S::WillowThicket;
            bool litter = stratum >= S::TwigFall;
            // Branches may reach over an edge, but stems keep off it.
            float reach = std::min(s.paving_clearance, s.water_dist + (litter ? .1f : -.12f));
            if (!s.road_unpaved) reach = std::min(reach, s.road_dist);
            float k = grow;
            if (stratum == S::LeafDrift || stratum == S::Refuse)
                k = std::min(k, std::max(.55f, (reach + .16f) / (.7f * info.radius)));
            else k = std::min(k, (reach + .03f) / ((woody ? .55f : .8f) * info.radius));
            if (k < (woody ? .62f : .5f)) continue;
            if (woody && s.shelter_dist < .22f) continue;
            if (!woody && s.shelter_dist < (litter ? -.05f : .04f)) continue;

            Vec3 n = normalize(s.normal), h = heading(yaw);
            if (stratum == S::LeafDrift) {
                // Lie along whatever stopped the leaves, with the heap against it.
                auto edge = [&](Vec2 q) {
                    auto t = query.sample(q);
                    return std::min({t.shelter_dist, t.wall_dist, 9.f});
                };
                constexpr float e = .2f;
                Vec2 out{edge(p + Vec2{e, 0}) - edge(p - Vec2{e, 0}), edge(p + Vec2{0, e}) - edge(p - Vec2{0, e})};
                if (length(out) > .05f) h = normalize(Vec3{out.y, -out.x, 0});
            }
            Vec3 up = litter ? n : normalize(lerp(n, Vec3{0, 0, 1} + heading(away) * lean, woody ? .92f : .75f));
            Vec3 x = normalize(h - up * dot(h, up)), y = cross(up, x);
            Mat4 xf = Mat4::from_basis(x * k, y * (k * stretch), up * (k * rise), xyz(p, s.z));
            InstanceState state;
            float macro = noise(p, .16f, 3.7f), gain = clampf(1 + shade + .12f * macro, .7f, 1.3f);
            // Plants in the open are paler and yellower than those in the shade.
            float sun = info.live ? .10f * (1 - saturate(s.canopy)) * (1 - saturate(s.moisture)) : 0;
            state.tint_scale = Vec3{1 + .05f * macro + 1.6f * sun, 1 + .4f * sun, 1 - .04f * macro} * gain;
            state.nir_scale = gain;
            state.scorch = info.live ? .8f * smoothstep(.2f, .7f, s.burn) : 0;
            if (litter && !on_track(s)) state.moisture = .3f * saturate(s.moisture);
            uint32_t variant = std::min(info.count - 1, uint32_t(draw * info.count));
            placed.push_back({info.first + variant, woody ? .15f * rank : .7f * rank, woody ? k * info.radius : 0, xf, state});
        }
    }

    void emit(const std::array<Layer, 16>& layers, size_t n, Vec2 p, float size, Seed seed) {
        for (size_t i = 0; i < n; ++i) {
            // A stream per layer: one cover never reshuffles another.
            Rng rng(seed.child(uint64_t(layers[i].family) * 32 + i));
            lay(layers[i], p, size, rng);
        }
    }
};
} // namespace

GroundPopulation populate_ground(const GroundPalette& palette, const GroundQuery& q) {
    Vec2 span = q.max_xy - q.min_xy;
    if (!q.sample) throw std::invalid_argument("Ground query needs a sampler");
    if (!(span.x > 0 && span.y > 0 && std::isfinite(span.x) && std::isfinite(span.y)))
        throw std::invalid_argument("Ground query needs a finite, nonempty domain");
    if (!(q.detail_density >= 0 && std::isfinite(q.detail_density)))
        throw std::invalid_argument("Ground detail density must be finite and nonnegative");
    GroundPopulation result;
    result.groups.resize(palette.prototypes.size());
    for (size_t i = 0; i < result.groups.size(); ++i) result.groups[i].prototype_index = uint32_t(i);
    size_t budget = size_t(double(q.max_instances) * q.detail_density);
    if (!budget) return result;

    // Layered covers need roughly three instances per open cell.
    double area = double(span.x) * span.y;
    float cell = float(std::clamp(std::sqrt(3. * area / double(q.max_instances)), 1., 3.));
    int cols = std::max(1, int(std::ceil(span.x / cell))), rows = std::max(1, int(std::ceil(span.y / cell)));
    result.cell_m = cell;
    Rng origin(q.seed.child("noise"));
    Vec3 direction = origin.unit_sphere();
    Populator engine{palette, q, traits(palette.biome), q.detail_density, cell, direction * 211};
    // Every cell draws from a seed of its own, so rows grow side by side and join in order.
    std::vector<Populator> cover(rows, engine), plants(rows, engine);
    parallel_for(rows, [&](size_t y) {
        for (int x = 0; x < cols; ++x)
            cover[y].visit(q.min_xy + Vec2{x + .5f, y + .5f} * cell, cell, q.seed.child("cell", y * cols + x));
    });
    // Corners are rounded step by step, so that every compiler puts the plants in the same places.
    std::vector<float> north;
    for (int y = 0; y < rows; ++y) north.push_back(y * cell);
    parallel_for(rows, [&](size_t y) {
        for (int x = 0; x < cols; ++x)
            plants[y].plant({std::fma(float(x), cell, q.min_xy.x), q.min_xy.y + north[y]}, cell, q.seed.child("undergrowth", y * cols + x));
    });
    for (auto* rows : {&cover, &plants})
        for (auto& row : *rows)
            for (auto& p : row.placed)
                if (!p.girth || !engine.crowded({p.transform.m[3], p.transform.m[7]}, p.girth)) engine.placed.push_back(p);

    // Thin evenly across the domain when over budget. Ties go to the earlier placement.
    auto& placed = engine.placed;
    result.candidates = placed.size();
    std::vector<uint8_t> keep(placed.size(), 1);
    if (placed.size() > budget) {
        std::vector<uint32_t> order(placed.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = uint32_t(i);
        std::nth_element(order.begin(), order.begin() + budget, order.end(), [&](uint32_t a, uint32_t b) {
            return placed[a].rank != placed[b].rank ? placed[a].rank < placed[b].rank : a < b;
        });
        for (size_t i = budget; i < order.size(); ++i) keep[order[i]] = 0;
    }
    for (size_t i = 0; i < placed.size(); ++i)
        if (keep[i]) result.groups[placed[i].prototype].add(placed[i].transform, placed[i].state);
    return result;
}

void append_ground(GroundPalette&& palette, GroundPopulation&& population, std::vector<Prototype>& prototypes,
                   std::vector<InstanceGroup>& instances) {
    if (population.groups.size() != palette.prototypes.size())
        throw std::invalid_argument("Ground population belongs to another palette");
    std::vector<uint32_t> moved(palette.prototypes.size(), ~0u);
    auto move = [&](uint32_t index) {
        if (moved[index] == ~0u) {
            moved[index] = uint32_t(prototypes.size());
            prototypes.push_back(std::move(palette.prototypes[index]));
        }
        return moved[index];
    };
    for (auto& group : population.groups) {
        if (!group.count()) continue;
        group.prototype_index = move(group.prototype_index);
        // A shoot is never populated itself, so whichever plant comes first brings it along.
        const uint32_t self = group.prototype_index;
        for (size_t i = 0; i < prototypes[self].sub_instances.size(); ++i) {
            uint32_t shoot = move(prototypes[self].sub_instances[i].prototype_index);
            prototypes[self].sub_instances[i].prototype_index = shoot;
        }
        instances.push_back(std::move(group));
    }
}

} // namespace sierra::ground
