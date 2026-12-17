#include "sierra/material.hpp"
#include "sierra/geometry.hpp"
#include "sierra/events.hpp"

namespace sierra {

Vec3 Spectrum12::to_linear_srgb() const {
    // Integrate piecewise-linear band responses at 1 nm from 400 to 720 nm
    // against CIE 1931 2° CMFs and D65, convert XYZ to sRGB, normalize white.
    // CIE datasets 10.25039/CIE.DS.xvudnb9b and 10.25039/CIE.DS.hjfjmt59.
    constexpr Vec3 weights[] = {
        {0.012472708f, -0.011259867f, 0.083036423f},  {0.048370738f, -0.057334767f, 0.599642301f},
        {-0.128685397f, 0.100532764f, 0.402114240f},  {-0.286279231f, 0.458833811f, 0.002912323f},
        {0.170124721f, 0.452236842f, -0.056764304f},  {0.719679735f, 0.090383275f, -0.025718451f},
        {0.401119378f, -0.026883815f, -0.004756043f}, {0.059897253f, -0.006151320f, -0.000444277f},
        {0.003300092f, -0.000356922f, -0.000022213f}};
    Vec3 rgb;
    for (int i = 0; i < 9; ++i) rgb += weights[i] * v[i];
    return rgb;
}

Spectrum12 Spectrum12::from_rgb_and_nir(const Vec3& rgb, float nir) {
    // Smooth right inverse of the projection, minimizing slope and curvature
    // while preserving flat neutrals. Saturated primaries can exceed the
    // physical reflectance gamut of nine linearly interpolated visible knots.
    constexpr Vec3 basis[] = {{.01509843f, -.02504749f, 1.00994906f}, {.04515741f, -.08101878f, 1.03586137f},
                              {-.010627f, .27875603f, .73187097f},    {-.06505665f, 1.0452165f, .01984015f},
                              {.0072778f, 1.02584687f, -.03312467f},  {.70779799f, .24931394f, .04288807f},
                              {1.00572068f, -.03445984f, .02873916f}, {1.00662645f, -.0133245f, .00669805f},
                              {1.00035512f, -.00016429f, -.00019083f}};
    Spectrum12 s;
    for (int i = 0; i < 9; ++i) s.v[i] = saturate(dot(basis[i], rgb));
    s.v[9] = lerpf(s.v[8], saturate(nir), smoothstep(720, 850, 780));
    s.v[10] = s.v[11] = saturate(nir);
    return s;
}

MaterialLibrary::MaterialLibrary() {
    using B = BuiltinMaterial;
    using D = MicroDetailType;
    using C = MaterialClass;
    materials_.resize(mat_id(B::BuiltinCount));
    // Representative dry-surface spectra. Densities are bulk values for
    // loose material and tissue/solid values for individual elements.
    auto add = [&](B id, const char* name, D detail, Spectrum12 reflectance, float roughness, float bump,
                   float frequency, float emissivity, float density, float specific_heat,
                   float fuel = 0) -> PhysicalMaterial& {
        auto& m = materials_[mat_id(id)];
        m.id = mat_id(id);
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = reflectance;
        m.roughness = roughness;
        m.bump_strength = bump;
        m.bump_scale = frequency;
        m.thermal_emissivity = emissivity;
        m.density_kg_m3 = density;
        m.specific_heat_j_kgk = specific_heat;
        m.combustibility = fuel;
        return m;
    };
    auto rgb = [](float r, float g, float b, float nir) { return Spectrum12::from_rgb_and_nir({r, g, b}, nir); };
    add(B::DefaultNeutral, "default_neutral", D::None, Spectrum12(.18f), .65, 0, 1, .92, 1000, 1000);
    add(B::PonderosaBarkOuter, "ponderosa_bark_outer", D::BarkFissure,
        {{.033, .038, .044, .06, .081, .12, .15, .17, .19, .215, .24, .25}}, .86, .48, 10, .96, 340, 1550, .62);
    add(B::PonderosaBarkFissure, "ponderosa_bark_fissure", D::BarkFissure, rgb(.046, .026, .016, .095), .93, .36,
        16, .96, 340, 1550, .72);
    add(B::PonderosaSapwood, "ponderosa_sapwood", D::WoodGrain, rgb(.52, .34, .165, .56), .69, .15, 55, .92, 450,
        1650, .64);
    add(B::PineCone, "pine_cone", D::BarkFissure, rgb(.124, .065, .024, .22), .81, .26, 65, .95, 400, 1550, .84);
    add(B::PineDuffLitter, "pine_duff_litter", D::ForestDuff, rgb(.115, .059, .025, .185), .91, .42, 37, .96, 115,
        1500, .97);
    auto foliage = [&](B id, const char* name, Spectrum12 r, Spectrum12 t, bool live) {
        auto& m = add(id, name, D::FoliageNeedle, r, live ? .42f : .66f, .052, 280, .98, live ? 870 : 430,
                      live ? 3100 : 1550, live ? .34 : .98);
        m.mat_class = C::ThinFoliage;
        m.subsurface = live ? .35f : .13f;
        m.transmittance = t;
        m.ior = 1.43f;
        m.coat_weight = live ? .28f : .065f;
        m.coat_roughness = .22f;
        m.moisture_darkening = .13f;
    };
    foliage(B::PonderosaNeedleLive, "ponderosa_needle_live",
            {{.027, .029, .033, .057, .084, .052, .036, .027, .218, .424, .46, .405}},
            {{.007, .009, .013, .032, .059, .029, .016, .009, .119, .258, .29, .22}}, true);
    foliage(B::PonderosaNeedleDry, "ponderosa_needle_dry", rgb(.28, .148, .043, .37), rgb(.13, .075, .025, .26),
            false);
    foliage(B::LiveGrass, "live_grass", {{.032, .036, .047, .088, .133, .078, .047, .034, .28, .501, .535, .477}},
            {{.012, .015, .021, .061, .104, .055, .032, .017, .202, .354, .374, .32}}, true);
    foliage(B::DryGrass, "dry_grass", rgb(.39, .276, .11, .46), rgb(.224, .162, .066, .34), false);
    add(B::MossLichen, "moss_lichen", D::ForestDuff,
        {{.024, .029, .036, .06, .093, .074, .057, .047, .181, .37, .41, .36}}, .94, .32, 120, .98, 240, 2800,
        .42);

    add(B::WeatheredRedBrick, "weathered_red_brick", D::BrickMasonry,
        {{.041, .045, .048, .056, .073, .149, .199, .219, .231, .243, .25, .26}}, .81, .23, 45, .93, 1840, 840);
    add(B::LimeMortar, "lime_mortar", D::LimeMortar, rgb(.344, .307, .246, .365), .89, .285, 130, .94, 1750, 890);
    add(B::CastConcrete, "cast_concrete", D::ConcreteCast, rgb(.269, .258, .227, .286), .74, .142, 31, .94, 2380,
        880);
    add(B::WeatheredConcrete, "weathered_concrete", D::ConcreteCast, rgb(.201, .187, .157, .226), .86, .245, 35,
        .95, 2320, 890);
    add(B::ConcreteDampAlgae, "concrete_damp_algae", D::ConcreteCast, rgb(.081, .09, .055, .166), .59, .19, 37,
        .97, 2390, 960);
    add(B::SierraGranite, "sierra_granite", D::GraniteMineral, rgb(.261, .244, .222, .281), .72, .235, 85, .91,
        2670, 790);
    add(B::SierraGraniteMossy, "sierra_granite_mossy", D::GraniteMineral, rgb(.162, .163, .109, .29), .83, .26, 76,
        .95, 2650, 810);
    add(B::WeatheredTimber, "weathered_timber", D::WoodGrain, rgb(.201, .149, .1, .307), .8, .21, 41, .93, 510,
        1650, .69);
    add(B::DarkPaintedWood, "dark_painted_wood", D::WoodGrain, rgb(.044, .037, .028, .078), .54, .068, 62, .91,
        510, 1650, .63)
        .coat_weight = .11;
    auto steel = [&](B id, const char* name, Spectrum12 r, float rough, float metal, float emissivity, D d) {
        auto& m = add(id, name, d, r, rough, d == D::RustedMetal ? .21 : .058, 54, emissivity, 7850, 480);
        m.mat_class = C::Conductor;
        m.anisotropy = metal > .3f ? .42f : 0;
        m.metallic = metal;
        m.moisture_darkening = .08;
        m.weathering_tint = {.19, .054, .016};
    };
    steel(B::StandingSeamSteel, "standing_seam_steel", rgb(.081, .094, .1, .118), .39, .32, .81,
          D::CorrugatedMetal);
    steel(B::GalvanizedSteel, "galvanized_steel", rgb(.39, .408, .423, .25), .365, .94, .34, D::CorrugatedMetal);
    steel(B::RustedSteel, "rusted_steel", rgb(.177, .063, .023, .187), .79, .19, .85, D::RustedMetal);
    auto& glass =
        add(B::ArchitecturalGlass, "architectural_glass", D::None, Spectrum12(.042f), .024, 0, 1, .84, 2500, 750);
    glass.mat_class = C::ThinGlass;
    glass.ior = 1.52;
    glass.transmittance = rgb(.873, .908, .894, .832);
    glass.roughness_variation = glass.moisture_darkening = 0;
    add(B::DarkInterior, "dark_interior", D::None, rgb(.008, .007, .006, .009), .98, 0, 1, .95, 750, 1100);
    add(B::SierraSoil, "sierra_soil", D::SoilGravel, rgb(.094, .064, .038, .149), .91, .38, 50, .95, 1390, 1030);
    add(B::DampSoil, "damp_soil", D::SoilGravel, rgb(.046, .032, .018, .075), .66, .28, 55, .98, 1620, 1580);
    add(B::GravelRoad, "gravel_road", D::SoilGravel, rgb(.185, .162, .134, .219), .86, .42, 28, .93, 1780, 850);
    add(B::AsphaltWeathered, "asphalt_weathered", D::AsphaltPaving, rgb(.059, .058, .056, .081), .88, .22, 24, .95,
        2300, 920);
    auto& water = add(B::ShallowWater, "shallow_water", D::WaterRipple,
                      {{.028, .036, .041, .037, .029, .018, .011, .006, .004, .002, .001, .0003}}, .048, .075, 8,
                      .985, 998, 4182);
    water.mat_class = C::Water;
    water.ior = 1.333f;
    water.transmittance = rgb(.54, .723, .756, .037);
    water.moisture_darkening = 0;
    water.roughness_variation = .012;
}
const MaterialLibrary& MaterialLibrary::default_library() {
    static const MaterialLibrary lib;
    return lib;
}

const PhysicalMaterial& MaterialLibrary::get(MaterialId id) const {
    return id < materials_.size() ? materials_[id] : materials_[0];
}

MaterialId MaterialLibrary::find_by_name(const std::string& name) const {
    for (const auto& m : materials_)
        if (m.name == name) return m.id;
    return 0;
}

MaterialId MaterialLibrary::register_material(PhysicalMaterial mat) {
    mat.id = static_cast<MaterialId>(materials_.size());
    materials_.push_back(std::move(mat));
    return materials_.back().id;
}

MaterialId MaterialLibrary::set_material(PhysicalMaterial mat) {
    auto id = mat.id;
    if (id >= materials_.size() || materials_[id].name != mat.name) id = find_by_name(mat.name);
    if (materials_[id].name != mat.name) return register_material(std::move(mat));
    mat.id = id;
    materials_[id] = std::move(mat);
    return id;
}

void MaterialLibrary::merge_from(const MaterialLibrary& other) {
    if (this == &other) return;
    for (size_t i = static_cast<size_t>(BuiltinMaterial::BuiltinCount); i < other.materials_.size(); ++i) {
        register_material(other.materials_[i]);
    }
}

namespace {
struct Detail {
    float height = 0;
    float gain = 1;
    float roughness = 0;
    Vec3 tint{1};
};

// Coordinates are in units of the characteristic feature size. Derive
// relief and color together so occluded cracks follow the displaced ridges.
Detail sample_detail(MicroDetailType type, Vec3 p) {
    using D = MicroDetailType;
    Detail d;
    switch (type) {
    case D::BarkFissure: {
        // Split plates into irregular longitudinal fibers. Domain warp
        // interrupts the cracks before they form a regular cellular net.
        p.z *= .23f;
        float warp = gradient_noise(p * .68f);
        p += Vec3{.58f, -.37f, .19f} * warp;
        float fiber = gradient_noise(p * Vec3{4, 4, 1.6f});
        Vec2 cell = worley_noise(p + Vec3(.12f * fiber));
        float groove = (1 - smoothstep(.006f, .135f, cell.y - cell.x)) * (.7f + .5f * warp);
        float fleck = gradient_noise(p * Vec3{10, 10, 6});
        d.height = .098f * fiber + .027f * fleck - .20f * groove;
        d.gain = 1 + .41f * fiber + .28f * fleck + .3f * warp - .71f * groove;
        d.tint = {1, .95f - .06f * groove, .86f - .14f * groove};
        break;
    }
    case D::ClapboardSiding:
    case D::CedarShake:
    case D::BoardAndBatten:
    case D::StoneVeneer:
    case D::RunningBondBrick: {
        // Wall coordinates are in metres, so head joints wrap consistently
        // across window bays and story boundaries on the same elevation.
        bool brick = type == D::RunningBondBrick, stone = type == D::StoneVeneer;
        bool lap = type == D::ClapboardSiding, vertical = type == D::BoardAndBatten;
        float pitch = brick ? .075f : stone ? .165f : lap ? .147f : .196f;
        float row = vertical ? 0 : std::floor(p.z / pitch);
        float width = brick ? .225f : stone ? .402f : vertical ? .31f : .135f;
        float offset = brick ? row * .5f : value_noise({row, 17, 3});
        float grain = gradient_noise(p * (lap ? Vec3{6, 5, 287} : Vec3{212, 4, 8}));
        float u = p.x / width + offset;
        float v = p.z / pitch;
        if (stone) {
            u += .04f * gradient_noise(p * 17);
            v += .054f * gradient_noise(p * 14);
        }
        float tone = value_noise({lap ? 0 : std::floor(u), row, 12}) - .5f;
        float dx = width * std::abs(u - std::round(u));
        float dz = pitch * std::abs(v - std::round(v));
        float gap = lap ? dz : vertical ? dx : std::min(dx, dz);
        if (stone || brick) {
            float joint = 1 - smoothstep(.002f, stone ? .012f : .006f, gap);
            float coarse = gradient_noise(p * 39);
            d.height = .082f * coarse + .044f * grain - .32f * joint;
            d.gain = 1 + .39f * tone + .22f * grain + .25f * coarse;
            d.tint = lerp({1, 1 + .27f * tone, 1 + .45f * tone}, {1.18f, 1.7f, 1.9f}, joint);
        } else {
            float seam = 1 - smoothstep(.0004f, .004f, gap);
            float batten = vertical ? 1 - smoothstep(.018f, .024f, dx) : 0;
            d.height = .043f * grain + .24f * batten - .19f * seam;
            d.gain = 1 + (lap ? .09f : .27f) * tone + .15f * grain - .41f * seam + .06f * batten;
            if (!vertical) d.gain *= 1 - .11f * smoothstep(.85f, 1, v - std::floor(v));
        }
        d.roughness = tone - grain;
        break;
    }
    case D::StuccoTrowel: {
        float swirl = gradient_noise(p * Vec3{.18f, .18f, .33f});
        float tooth = gradient_noise(p * 1.85f + Vec3(swirl));
        float ridges = smoothstep(-.18f, .25f, tooth + swirl * .38f);
        d.height = .099f * ridges + .068f * tooth + .12f * swirl;
        d.gain = .94f + .12f * ridges + .18f * tooth + .12f * swirl;
        d.roughness = .5f - ridges;
        break;
    }
    case D::SnowSparkle: {
        float ice = gradient_noise(p);
        d.height = .12f * ice;
        d.gain = 1 + .055f * ice;
        d.roughness = -ice;
        break;
    }
    case D::WoodGrain: {
        p.z *= .085f;
        float curl = gradient_noise(p * .38f);
        float rings = std::sin(6 * (length(Vec2{p.x, p.y}) + curl));
        float grain = gradient_noise(p * 4);
        d.height = .1f * rings + .046f * grain;
        d.gain = 1 + .16f * rings + .18f * grain + .17f * curl;
        break;
    }
    case D::FoliageNeedle: {
        float wax = gradient_noise(p);
        d.height = .22f * wax;
        d.gain = 1 + .1f * wax;
        d.roughness = -wax;
        break;
    }
    case D::BrickMasonry:
    case D::LimeMortar: {
        bool brick = type == D::BrickMasonry;
        float sand = gradient_noise(p * 4);
        float clay = gradient_noise(p * Vec3{.65, .65, 1.7});
        float pits = smoothstep(.34, .65, sand);
        d.height = .048f * sand + .106f * clay - .065f * pits;
        d.gain = 1 + (brick ? .33f : .19f) * clay + .26f * sand - .43f * pits;
        if (brick) d.tint = {1, 1 + .24f * clay, 1 + .35f * clay};
        d.roughness = clay - sand;
        break;
    }
    case D::ConcreteCast: {
        float aggregate = gradient_noise(p * 2.3f);
        float pores = smoothstep(.36, .63, gradient_noise(p * 6));
        float board = gradient_noise(p * Vec3{.07, .07, 1.2});
        d.height = .091f * aggregate - .04f * pores + .073f * board;
        d.gain = 1 + .27f * aggregate + .13f * board - .49f * pores;
        d.roughness = pores - aggregate;
        break;
    }
    case D::GraniteMineral: {
        // Multi-scale Sierra granite: broad tonal mottling + salt-and-pepper quartz/feldspar/biotite crystals.
        Vec3 mp = p * 0.08f;
        float broad = fbm(mp, 3);
        float medium = fbm(p * 0.35f, 3);
        Vec3 wp = p * 0.16f + Vec3{broad * 1.6f, medium * 1.6f, broad * 1.2f};
        Vec2 macro_cell = worley_noise(wp);
        float seam = (1.0f - smoothstep(0.0f, 0.035f, macro_cell.y - macro_cell.x)) * smoothstep(0.15f, 0.65f, -broad);
        Vec2 cell = worley_noise(p * 0.85f);
        float grain = gradient_noise(p * 2.4f);
        float mica = 1.0f - smoothstep(0.14f, 0.32f, cell.x + 0.09f * grain);
        float quartz = smoothstep(0.24f, 0.48f, cell.y - cell.x);
        d.tint = lerp({1.08f, 1.01f, 0.94f}, {1.15f, 1.19f, 1.24f}, quartz);
        d.gain = (1.0f - 0.78f * mica) * (1.0f + 0.28f * grain + 0.24f * broad + 0.14f * medium) * (1.0f - 0.42f * seam);
        d.height = 0.16f * broad + 0.09f * medium - 0.18f * seam + 0.045f * grain + 0.055f * quartz - 0.055f * mica;
        d.roughness = 0.22f * seam - 0.55f * quartz - 0.45f * mica;
        break;
    }
    case D::CorrugatedMetal:
    case D::RustedMetal: {
        float spangle = value_noise(p * 3) - .5f;
        float streak = gradient_noise(p * Vec3{1, 1, .15});
        float rust = type == D::RustedMetal ? smoothstep(-.23, .3, streak + .6f * spangle) : 0;
        d.height = .044f * spangle + .052f * streak + .12f * rust;
        d.gain = 1 + .28f * spangle + .2f * streak;
        d.tint = {1 + .36f * rust, 1 - .28f * rust, 1 - .55f * rust};
        d.roughness = rust + spangle;
        break;
    }
    case D::SoilGravel:
    case D::ForestDuff: {
        float gravel = gradient_noise(p);
        Vec3 q = type == D::ForestDuff ? p * Vec3{.47, 4, 2} : p * 3.5f;
        float debris = gradient_noise(q);
        float fleck = smoothstep(.2, .52, debris);
        float grit = gradient_noise(p * 8.7f);
        float needle = smoothstep(.38f, .56f, gradient_noise({.34f * p.x - .21f * p.y,
                                                               6 * p.y + 3.7f * p.x, p.z}));
        d.height = .17f * gravel + .052f * debris + .035f * fleck + .014f * grit + .026f * needle;
        d.gain = 1 + .54f * gravel + .41f * debris + .48f * fleck + .29f * grit + .36f * needle;
        d.tint = {1 + .38f * needle, 1 + .1f * fleck, 1 + .24f * fleck - .3f * needle};
        break;
    }
    case D::WaterRipple: {
        float swell = gradient_noise(p * Vec3{.5, 1.7, 1});
        d.height = .43f * swell + .11f * gradient_noise(p * 3.8f);
        break;
    }
    case D::ShingleRoof: {
        // Courses follow the roof slope. Half-tab offsets break up vertical
        // joints, with a narrow occluded strip under each 14 cm exposure.
        float row = std::floor(p.y / .14f);
        float tab_x = p.x / .32f + .5f * row;
        float lip = 1 - smoothstep(0, .022f, p.y - .14f * row);
        float joint = 1 - smoothstep(0, .008f, .32f * std::abs(tab_x - std::round(tab_x)));
        float tab = value_noise({std::floor(tab_x), row, 0}) - .5f;
        float grit = gradient_noise(p * 48);
        d.height = .075f * grit + .055f * tab - .16f * lip - .09f * joint;
        d.gain = (.93f + .34f * grit + .28f * tab) * (1 - .49f * lip) * (1 - .4f * joint);
        d.tint = {1 + .04f * tab, 1 + .01f * tab, 1 - .04f * tab};
        d.roughness = .25f * grit - .18f * tab;
        break;
    }
    case D::AsphaltPaving: {
        float agg = gradient_noise(p * 2.4f);
        float grit = gradient_noise(p * 8.1f);
        float pebble = smoothstep(.23f, .56f, gradient_noise(p * 4.6f));
        d.height = .095f * agg + .028f * grit + .042f * pebble;
        d.gain = .97f + .37f * agg + .33f * grit + .51f * pebble;
        d.tint = {1 + .08f * pebble, 1 + .03f * pebble, 1 - .07f * agg};
        d.roughness = .22f * agg - .14f * pebble;
        break;
    }
    case D::MembraneRoof: {
        float grain = gradient_noise(p * 1.4f);
        float seam_x = std::abs(std::sin(p.x * .145f));
        float seam = 1.f - smoothstep(0.f, .045f, seam_x);
        float dust = fbm(p * .055f, 3);
        d.height = .03f * grain + .06f * seam;
        d.gain = (1 + .10f * grain + .16f * dust) * (1 - .14f * seam);
        d.tint = {1 + .03f * dust, 1 + .01f * dust, 1 - .04f * dust};
        d.roughness = .24f * dust + .15f * seam;
        break;
    }
    case D::None:
        break;
    }
    return d;
}

// Use the same fractured plates for relief, carbon reflectance and the
// hot seams where oxygen reaches the still-burning material.
void burn(EvaluatedSurface& s, Vec3 pos, Vec3 geom, Vec2 uv, float crevice, float severity, float temperature,
          bool bark) {
    bool foliage = s.mat_class == MaterialClass::ThinFoliage;
    float patch = fbm(pos * .83f, 4);
    float grain = fbm(pos * 28, 3);
    float seam = 0;
    float charred = smoothstep(.12f, .64f, severity);
    if (foliage) {
        float wilt = smoothstep(.06f, .34f, severity);
        float roast = smoothstep(.34f, .56f, severity);
        float mottle = 1 + .48f * patch + .25f * grain;
        Vec3 dry = lerp({.125f, .108f, .058f}, {.062f, .040f, .024f}, roast);
        s.albedo = lerp(s.albedo, dry * mottle, wilt);
        s.nir_reflectance = lerpf(s.nir_reflectance, lerpf(.22f, .055f, roast), wilt);
        // Thin margins and tips lose moisture before the midrib.
        float margin = smoothstep(.72f, .99f, std::max(std::abs(2 * uv.x - 1), uv.y));
        charred = smoothstep(.50f, .64f, severity + roast * margin * (.15f + .06f * grain));
        s.bump_normal = normalize(s.bump_normal + Basis::from_normal(geom).tangent *
                                  ((2 * uv.x - 1) * margin * roast * .28f));
    }
    if (!foliage || temperature > 480) {
        Vec3 q = pos * (bark ? Vec3{22, 22, 9} : Vec3{12, 12, 8}) + Vec3(.38f * grain);
        auto crack = [](Vec3 p) {
            Vec2 cell = worley_noise(p);
            return 1 - smoothstep(.008f, .085f, cell.y - cell.x);
        };
        seam = crack(q);
        if (!foliage) {
            auto frame = Basis::from_normal(geom);
            auto slope = [&](Vec3 axis) {
                return axis * (crack(q + axis * .055f) - crack(q - axis * .055f));
            };
            Vec3 gradient = slope(frame.tangent) + slope(frame.bitangent);
            s.bump_normal = normalize(s.bump_normal + gradient * ((bark ? .96f : .35f) * charred));
        }
        if (temperature > 480) {
            float oxygen = smoothstep(-.25f, .25f, patch + grain);
            float pockets = smoothstep(.32f, .56f, grain + .4f * patch);
            float glow = std::max(seam * oxygen, pockets);
            if (bark) glow = std::max(glow, seam * smoothstep(-.4f, .14f, patch + .52f * grain));
            s.thermal_k = lerpf(480, temperature, glow);
            if (glow > 0) {
                auto spectrum = blackbody_radiance_12(s.thermal_k);
                s.emission = vmax(Vec3{}, spectrum.to_linear_srgb()) * glow;
                s.nir_emission = spectrum.nir_850nm() * glow;
            }
        }
    }
    float carbon = 1 + .48f * patch - .52f * seam;
    if (bark) carbon *= clampf(1.42f + .95f * grain + .83f * gradient_noise(pos * 9), .4f, 2.8f);
    s.albedo = lerp(s.albedo, Vec3{.016f, .015f, .014f} * carbon, charred);
    s.nir_reflectance = lerpf(s.nir_reflectance, .02f * carbon, charred);
    s.roughness = lerpf(s.roughness, .95f, charred);
    if (!foliage && geom.z > .55f && severity > .64f) {
        float ash = smoothstep(.64f, .9f, severity) * smoothstep(.55f, .94f, geom.z)
                    * smoothstep(.26f, .55f, patch + .4f * grain + crevice + .21f * seam);
        s.albedo = lerp(s.albedo, {.46f, .44f, .41f}, ash);
        s.nir_reflectance = lerpf(s.nir_reflectance, .43f, ash);
        s.emission *= 1 - ash;
        s.nir_emission *= 1 - ash;
    }
}

Vec3 rain_ripples(Vec3 pos) {
    // Overlapping decimetre rings. Taper each wave packet before it leaves
    // the neighboring cells, so the normal is continuous across cell edges.
    Vec2 p{pos.x * 5, pos.y * 5};
    Vec2 base{std::floor(p.x), std::floor(p.y)};
    Vec3 slope;
    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
        Vec2 cell = base + Vec2{float(i), float(j)};
        uint32_t h = uint32_t(int64_t(cell.x)) * 0x8da6b343u + uint32_t(int64_t(cell.y)) * 0xd8163841u;
        Vec2 d = p - cell - Vec2{hash_float(h), hash_float(h + 1)};
        float r = length(d);
        float age = hash_float(h + 2);
        float front = r - (.14f + .64f * age);
        if (std::abs(front) >= .22f) continue;
        float envelope = (1 - smoothstep(.04f, .22f, std::abs(front))) * (1 - .72f * age);
        slope += Vec3{d.x, d.y, 0} * (.042f * envelope * std::sin(55 * front) / std::max(.08f, r));
    }
    return slope;
}

void snow_relief(EvaluatedSurface& s, Vec3 pos, Vec3 n, float snow) {
    float drift = fbm(pos * Vec3{.57f, 2.1f, .8f}, 3);
    float phase = 17 * (pos.y - .32f * pos.x) + 9 * drift + 3 * gradient_noise(pos * .65f);
    float ripple = gradient_noise(pos * Vec3{2.3f, 7, 1});
    float ridge = (.034f + .026f * drift) * std::cos(phase) + .024f * ripple;
    Vec3 slope{.029f * drift - .32f * ridge, ridge, 0};
    s.bump_normal = normalize(lerp(s.bump_normal, normalize(n + slope), snow));
    // Let the BSDF and incident light determine which ice facets sparkle.
    float ice = smoothstep(.76f, .95f, value_noise(pos * 310));
    s.coat_weight = saturate(s.coat_weight + .65f * ice * snow);
    s.coat_roughness = lerpf(s.coat_roughness, .105f, snow);
}
} // namespace

EvaluatedSurface evaluate_surface_material(const PhysicalMaterial& mat, const Vec3& world, const Vec3& local,
                                           const Vec3& geom, const Vec3& normal, const Vec3& tangent,
                                           const Vec2& uv, const SurfaceAttrs& a, const InstanceState& state,
                                           Vec4 measured, float blend) {
    using D = MicroDetailType;
    EvaluatedSurface s;
    s.mat_class = mat.mat_class;
    s.tangent = tangent;
    s.anisotropy = mat.anisotropy;
    s.subsurface = mat.subsurface;
    s.ior = mat.ior;
    s.metallic = mat.metallic;
    s.coat_roughness = mat.coat_roughness;
    Vec3 n = normalize(normal);
    s.bump_normal = n;
    TextureSample tex{};
    if (mat.textures) tex = mat.textures->sample(uv);
    if (tex.has_metallic) s.metallic = saturate(tex.metallic);
    if (tex.has_normal) {
        Vec3 t = tangent - n * dot(n, tangent);
        t = length_sq(t) > 1e-8f ? normalize(t) : Basis::from_normal(n).tangent;
        Vec3 b = cross(n, t);
        Vec3 tn = normalize(t * tex.tangent_normal.x + b * tex.tangent_normal.y + n * tex.tangent_normal.z);
        if (dot(tn, geom) * dot(n, geom) > 0) {
            n = tn;
            s.bump_normal = tn;
        }
    }
    // Large world coordinates may already have lost the mantissa bits
    // needed for millimeter relief. Keep that detail in the asset frame.
    Vec3 detail_pos = max_component(abs_v(world)) * mat.bump_scale > 32768 ? local : world;
    Vec3 p = detail_pos * mat.bump_scale;
    bool coursed = mat.micro_detail == D::ClapboardSiding || mat.micro_detail == D::CedarShake ||
                   mat.micro_detail == D::BoardAndBatten || mat.micro_detail == D::RunningBondBrick ||
                   mat.micro_detail == D::StoneVeneer;
    Vec3 along;
    if (coursed) {
        along = std::abs(geom.z) < .99f ? normalize(cross(Vec3{0, 0, 1}, geom)) : Vec3{1, 0, 0};
        s.tangent = along;
        p = {dot(local, along), 0, local.z};
    }
    bool standing = mat.micro_detail == D::CorrugatedMetal && mat.name.starts_with("standing_seam_");
    bool roof = mat.micro_detail == D::ShingleRoof || standing;
    Vec3 upslope;
    if (roof) {
        along = std::abs(geom.z) < .99999f ? normalize(cross(Vec3{0,0,1}, geom)) : Vec3{1,0,0};
        upslope = cross(geom, along);
        p = {dot(local, along), dot(local, upslope), 0};
        s.tangent = standing ? upslope : along;
    }
    auto detail = [&](Vec3 q) {
        if (!standing) return sample_detail(mat.micro_detail, q);
        auto sheet = sample_detail(mat.micro_detail, q * mat.bump_scale);
        float rib = 1 - smoothstep(.006f, .016f, std::abs(q.x - .46f * std::round(q.x / .46f)));
        sheet.height += .94f * rib;
        sheet.gain *= 1 - .24f * rib;
        return sheet;
    };
    Detail d = detail(p);
    if (mat.micro_detail == D::None && (mat.name == "road_paint" || mat.name == "edge_paint")) {
        // Scuffed binder and small aggregate losses in thermoplastic.
        float wear = smoothstep(.08f, .54f, gradient_noise(world * 3) + .6f * gradient_noise(world * 81));
        d.gain = .96f - .32f * wear;
        d.roughness = .32f * wear;
    }
    if (mat.bump_strength > 0 && mat.micro_detail != D::None && mat.bump_scale > 0) {
        Vec3 t = tangent - n * dot(n, tangent);
        t = length_sq(t) > 1e-8f ? normalize(t) : Basis::from_normal(n).tangent;
        Vec3 b = cross(n, t);
        constexpr float step = .014f;
        auto slope = [&](Vec3 dir) {
            Vec3 delta = coursed ? Vec3{dot(dir, along), 0, dir.z} * .0007f : dir * step;
            if (roof) delta = Vec3{dot(dir, along), dot(dir, upslope), 0} * .001f;
            return (detail(p + delta).height - d.height) / step;
        };
        Vec3 gradient = (t * slope(t) + b * slope(b)) * mat.bump_strength;
        Vec3 perturbed = normalize(n - gradient);
        if (dot(perturbed, geom) * dot(n, geom) > 0) s.bump_normal = perturbed;
    }
    float variation = 0;
    if (mat.micro_detail != D::None && mat.micro_detail != D::WaterRipple) {
        // Multi-scale heterogeneity: centimeter micro-grain + 1.8 m and 6 m
        // world-scale weathering so surfaces never read as flat color at aerial GSD.
        bool is_foliage = mat.mat_class == MaterialClass::ThinFoliage || mat.micro_detail == D::FoliageNeedle;
        // Always drive multi-meter heterogeneity from world coordinates so instanced
        // foliage shoots vary organically across the 3D crown and across neighboring trees.
        Vec3 mp = world;
        float fine = gradient_noise(local * 2.7f) + .45f * gradient_noise(local * 18);
        float macro = .65f * gradient_noise(mp * .55f) + .45f * gradient_noise(mp * .17f);
        variation = .65f * fine + .85f * macro;
        if (is_foliage) {
            float crown_mottle = .60f * gradient_noise(mp * .85f) + .40f * gradient_noise(mp * .24f);
            d.gain *= 1 + .11f * fine + .16f * crown_mottle;
            d.tint *= Vec3{1 + .07f * crown_mottle, 1 + .04f * crown_mottle, 1 - .08f * crown_mottle};
        } else {
            d.gain *= 1 + .16f * fine + .15f * macro;
            d.tint *= Vec3{1 + .045f * macro, 1 + .015f * macro, 1 - .05f * macro};
        }
        if (mat.micro_detail == D::ConcreteCast) {
            // The measured top layer is already integrated over the pores.
            // Avoid darkening exposed pavement twice with the cast relief.
            if (blend > 0 && geom.z > .9f) s.bump_normal = normalize(lerp(s.bump_normal, n, .66f * blend));
            // Meter-scale poured slab joints and slab-to-slab tonal variation.
            Vec2 slab_cell{std::floor(world.x * .45f), std::floor(world.y * .45f)};
            float slab_tone = value_noise(Vec3{slab_cell.x, slab_cell.y, 1.3f}) - .5f;
            float jx = std::abs(world.x * .45f - std::round(world.x * .45f));
            float jy = std::abs(world.y * .45f - std::round(world.y * .45f));
            float joint = 1.f - smoothstep(0.f, .022f, std::min(jx, jy));
            d.gain *= (1 + .13f * slab_tone) * (1 - .22f * joint);
        } else if (mat.micro_detail == D::ShingleRoof) {
            // Multi-scale architectural shingle variegation, down-slope rainwater streaks,
            // and sun-fading so roofs never read as flat uniform polygons from overhead.
            float blotch = fbm(world * Vec3{.42f, .42f, .65f}, 3);
            float tab_var = gradient_noise(world * 1.9f);
            float streak_z = fbm(world * Vec3{1.15f, 1.15f, .28f}, 2);
            d.gain *= 1 + .20f * blotch + .11f * tab_var + .09f * streak_z;
            d.tint *= Vec3{1 + .05f * blotch, 1 + .02f * tab_var, 1 - .05f * blotch};
            float moss_patch = smoothstep(.24f, .70f, blotch + .35f * (1 - saturate(a.sky_exposure)));
            d.tint = lerp(d.tint, {.86f, .95f, .80f}, .26f * moss_patch);
            d.roughness += .16f * blotch;
        } else if (mat.micro_detail == D::AsphaltPaving) {
            // Broad resurface patches, plus wheel-track wear lanes when road UVs are set.
            float patch = fbm(world * .22f, 3);
            float repair = smoothstep(.32f, .62f, fbm(world * .11f + Vec3{7.3f, -4.1f, 0.f}, 2));
            d.gain *= (1 + .13f * patch) * (1 - .14f * repair);
            // Interrupted thermal splits and short forks. Each path is
            // single-valued along its length, so it cannot close into a ring.
            float along = .81f * world.x + .586f * world.y;
            float across = .81f * world.y - .586f * world.x;
            float band = std::round(across / 2.7f);
            float seed = hash_float(uint32_t(int(band)));
            Vec3 q{along, band, seed};
            float lateral = across - 2.7f * band + 1.6f * (seed - .5f) +
                            .39f * fbm(q * 1.4f, 5) + .022f * gradient_noise(world * 41);
            float branch = along * .83f + seed;
            float t = branch - std::floor(branch);
            float fork = lateral - (seed < .5f ? -1 : 1) * t * (.54f + .2f * gradient_noise(q * 13));
            float crack = std::max(1 - smoothstep(.001f, .007f, std::abs(lateral)),
                                   (1 - smoothstep(.001f, .004f, std::abs(fork))) * (1 - smoothstep(0, .55f, t)));
            crack *= smoothstep(-.1f, .24f, gradient_noise(q * .67f + Vec3(4.5f)));
            d.gain *= 1 - .74f * crack;
            if (uv.y > .5f) {
                float u = saturate(std::abs(uv.x) + .029f * gradient_noise(world * .36f));
                auto sq = [](float x) { return x * x; };
                // Dual tire tracks per travel lane (~0.46 and ~0.74 of half-width)
                // polish slightly brighter; lane center oil strip & curb gutter darken.
                float track = std::exp(-sq((u - .46f) / .14f)) + .65f * std::exp(-sq((u - .74f) / .12f));
                float oil = std::exp(-sq((u - .58f) / .09f));
                float gutter = smoothstep(.80f, .99f, u);
                d.gain *= 1 + .09f * track - .07f * oil - .11f * gutter;
                d.roughness += -.42f * track + .14f * gutter;
            }
        } else if (mat.micro_detail == D::MembraneRoof) {
            // Ponding/dust rings, roll seams, and rooftop aging blotches on flat roofs.
            float pond = fbm(world * .21f + Vec3{3.1f, -1.7f, 0.f}, 3);
            float ring = smoothstep(.15f, .60f, std::abs(pond));
            float roll = 1.f - smoothstep(0.f, .05f, std::abs(std::sin(world.x * 1.05f)));
            d.gain *= (.91f - .17f * ring + .12f * pond) * (1 - .15f * roll);
            d.tint = lerp(d.tint, {.92f, .90f, .84f}, .32f * ring);
            d.roughness += .16f * ring;
        }
    }
    // The materials-only pass strips micro_detail while retaining the
    // substrate material and the moisture response.
    bool lawn = mat.mat_class == MaterialClass::OpaqueDielectric &&
                (mat.micro_detail == D::FoliageNeedle || mat.name.ends_with("/ground"));
    if (lawn && mat.micro_detail != D::None) {
        Vec3 blade{.83f * world.x + .56f * world.y, .83f * world.y - .56f * world.x, world.z};
        float tips = gradient_noise(blade * Vec3{47, 245, 23});
        float thatch = gradient_noise(blade * Vec3{198, 38, 31});
        float dry = smoothstep(.22f, .64f, thatch + .35f * variation);
        d.gain *= 1 + .5f * tips + .3f * thatch;
        d.tint *= Vec3{1 + .45f * dry, 1 - .11f * dry, 1 - .22f * dry};
        s.bump_normal = normalize(n + Vec3{tips, thatch, 0} * .82f);
    }
    if (mat.micro_detail == D::FoliageNeedle && mat.mat_class == MaterialClass::ThinFoliage) {
        float tip = saturate(uv.y);
        d.tint *= Vec3{.83f + .44f * tip, .93f + .16f * tip, 1 - .09f * tip};
    }
    // Survey texels specify the mean reflectance. Apply microrelief, grain,
    // wetting and surface state to that base even on a fully measured mesh.
    Vec3 rgb = lerp(mat.reflectance.to_linear_srgb(), measured.xyz(), blend);
    float nir = lerpf(mat.reflectance.nir_850nm(), measured.w, blend);
    if (tex.has_albedo) {
        rgb = lerp(tex.albedo, measured.xyz(), blend);
        if (tex.has_nir) {
            nir = lerpf(tex.nir, measured.w, blend);
        } else {
            // Physically plausible NIR lift when an imported texture only provides RGB.
            float est_nir = mat.mat_class == MaterialClass::ThinFoliage
                ? clampf(0.35f + 0.35f * tex.albedo.y, 0.20f, 0.65f)
                : clampf(luminance(tex.albedo) * 1.08f, 0.02f, 0.92f);
            nir = lerpf(est_nir, measured.w, blend);
        }
    }
    if (tex.has_emission) {
        s.emission = vmax(Vec3(0.0f), tex.emission);
        s.nir_emission = luminance(s.emission) * 0.5f;
    }
    if (mat.mat_class == MaterialClass::Water || mat.mat_class == MaterialClass::ThinGlass) {
        s.albedo = clamp(rgb * state.tint_scale, 0, 1);
        s.nir_reflectance = saturate(nir * state.nir_scale);
        s.roughness = clampf(mat.roughness, 0.012f, 1.0f);
        s.coat_weight = 0.0f;
        if (mat.mat_class == MaterialClass::Water) s.thermal_k = 288;
        s.transmittance = clamp(mat.transmittance.to_linear_srgb() * state.tint_scale, 0, 1);
        s.nir_transmittance = saturate(mat.transmittance.nir_850nm());
        return s;
    }
    float jitter = clampf(a.color_jitter, -1, 1);
    float exposure = saturate(a.sky_exposure);
    float base_ao = tex.has_ao ? a.ao * saturate(tex.ao) : a.ao;
    float crevice = saturate(.67f * (1 - base_ao) - .55f * a.curvature);
    float wear = saturate(a.wear + state.weathering * (.45f + .4f * exposure + .3f * saturate(a.curvature)));
    float streak = a.drip_factor * value_noise(world * Vec3{16, 16, .65});
    float damp = saturate(1 - smoothstep(.025, .63, a.height_above_ground + .18f * variation));
    float wet = saturate(state.moisture + a.moisture + .37f * streak + .16f * damp * (1 - exposure));
    float stain = saturate(wear * (.22f + .33f * crevice + .24f * streak + .19f * variation) + .13f * streak);
    float gain = d.gain * (1 + .23f * jitter) * (1 - .27f * crevice) * (1 - wet * mat.moisture_darkening);
    Vec3 color = rgb * d.tint * state.tint_scale;
    color *= Vec3{1 + .09f * jitter, 1, 1 - .12f * jitter};
    s.albedo = lerp(color * gain, mat.weathering_tint, stain);
    s.nir_reflectance = lerpf(nir * gain * state.nir_scale, .139f, stain);
    float base_rough = tex.has_roughness ? saturate(tex.roughness) : mat.roughness;
    s.roughness = base_rough + mat.roughness_variation * (d.roughness + .44f * variation + .37f * wear);
    s.roughness *= 1 - .42f * wet;
    s.coat_weight = saturate(mat.coat_weight + .48f * wet);
    if (mat.name == "solar_panel") {
        // A textured anti-reflection layer replaces the bare glass
        // interface. A water film can still produce a separate glint.
        s.ior = std::sqrt(mat.ior);
        s.roughness = std::hypot(s.roughness, .35f);
        s.coat_weight = .48f * wet;
    }
    if (mat.micro_detail == D::ConcreteCast || mat.micro_detail == D::GraniteMineral) {
        float sheltered = .44f * (1 - exposure) + .65f * crevice;
        float growth = saturate(.61f * damp + .51f * wet + sheltered + .28f * wear);
        float patch = gradient_noise(world * 7) + .49f * gradient_noise(world * 33);
        float moss = .76f * smoothstep(.52, 1.21, growth + .52f * patch);
        s.albedo = lerp(s.albedo, {.064, .083, .029}, moss);
        s.nir_reflectance = lerpf(s.nir_reflectance, .355, moss);
        s.roughness += .116f * moss;
    }
    float scorch = saturate(state.scorch);
    float snow = saturate(state.snow * exposure * smoothstep(.08, .75, geom.z));
    if (mat.mat_class == MaterialClass::ThinFoliage)
        s.thermal_k = 288 + 7 * exposure;
    else if (mat.micro_detail == D::AsphaltPaving || mat.micro_detail == D::MembraneRoof ||
             mat.micro_detail == D::ShingleRoof || mat.micro_detail == D::CorrugatedMetal)
        s.thermal_k += 13 * exposure * (1 - wet) * saturate(1.35f - 3 * luminance(s.albedo));
    s.thermal_k = std::max(s.thermal_k, state.char_temp_k);
    if (scorch > 0 || state.char_temp_k > 480) {
        burn(s, detail_pos, geom, uv, crevice, scorch, state.char_temp_k,
             mat.micro_detail == D::BarkFissure || mat.micro_detail == D::WoodGrain);
        scorch = std::max(scorch, smoothstep(.34f, .64f, scorch));
    }
    s.coat_weight *= 1 - scorch;
    if (state.moisture > 0) {
        float horiz = smoothstep(.18f, .78f, geom.z);
        float wall_base = (1 - horiz) * (.20f + .35f * (1 - smoothstep(.1f, 1.3f, a.height_above_ground)));
        float film = smoothstep(0, .72f, state.moisture) * saturate(horiz + wall_base);
        s.coat_weight = lerpf(s.coat_weight, .85f, film);
        s.coat_roughness = lerpf(s.coat_roughness, .08f - .05f * wet, film);
    }
    s.albedo = lerp(s.albedo, {.88f, .91f, .95f}, snow);
    s.nir_reflectance = lerpf(s.nir_reflectance, .74f, snow);
    s.roughness = clampf(lerpf(s.roughness, .84f, snow), .012, 1);
    s.thermal_k = lerpf(s.thermal_k, 271, snow);
    s.emission *= 1 - snow;
    s.nir_emission *= 1 - snow;
    float clear = (1 - scorch) * (1 - snow);
    s.metallic *= clear;
    s.coat_weight *= 1 - snow;
    s.albedo = clamp(s.albedo, 0, 1);
    s.nir_reflectance = saturate(s.nir_reflectance);
    s.transmittance =
        vmin(Vec3(1) - s.albedo, clamp(mat.transmittance.to_linear_srgb() * state.tint_scale * clear, 0, 1));
    s.nir_transmittance = std::min(1 - s.nir_reflectance, saturate(mat.transmittance.nir_850nm() * clear));
    s.subsurface = lerpf(s.subsurface * (1 - scorch), .72f, snow);
    s.anisotropy *= clear;
    if (mat.micro_detail == D::SnowSparkle) {
        snow_relief(s, detail_pos, n, 1);
        s.thermal_k = 271;
    }
    if (state.moisture > .25f || snow > 0) {
        // Capillary moisture can polish a porous base. On saturated walls
        // runoff prevents a continuous reflective sheet from forming.
        if (geom.z < .78f) {
            float runoff = (1 - smoothstep(.18f, .78f, geom.z)) * smoothstep(.25f, .7f, state.moisture);
            float base = 1 - smoothstep(.1f, 1.3f, a.height_above_ground);
            s.coat_weight = lerpf(s.coat_weight, (.05f + .06f * base) * (1 - snow), runoff);
            s.coat_roughness = lerpf(s.coat_roughness, .46f, runoff);
            s.roughness = lerpf(s.roughness, std::max(.58f, mat.roughness * .91f), runoff * (1 - snow));
        }
        if (!lawn && geom.z > .88f && state.moisture > .82f) {
            float pool = smoothstep(.82f, .97f, state.moisture);
            s.coat_weight = .88f * (1 - snow);
            s.coat_roughness = lerpf(.04f, .018f, pool);
            s.bump_normal = normalize(lerp(s.bump_normal, geom, pool) + rain_ripples(detail_pos));
        }
        if (snow > 0) snow_relief(s, detail_pos, n, snow);
    }
    // Rain wets individual blades. Standing water has its own surface mesh.
    if (lawn && snow == 0) {
        s.roughness = clampf(.95f + .045f * variation, .92f, .97f);
        s.coat_weight = 0;
        s.ior = 1.14f;
    }
    return s;
}

} // namespace sierra
