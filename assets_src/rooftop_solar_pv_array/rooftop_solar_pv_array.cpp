#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

Vec3 polar(float a, float r = 1, float z = 0) { return {r * std::cos(a), r * std::sin(a), z}; }

// Replace every interior corner of a polyline with a short bend, as a conduit
// bender or a pressed elbow would.
std::vector<Vec3> fillet(const std::vector<Vec3>& pts, float radius) {
    std::vector<Vec3> out{pts.front()};
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
        Vec3 in = pts[i - 1] - pts[i], on = pts[i + 1] - pts[i];
        float cut = std::min(radius, .47f * std::min(length(in), length(on)));
        Vec3 a = pts[i] + normalize(in) * cut, b = pts[i] + normalize(on) * cut;
        for (int k = 0; k <= 6; ++k) {
            float t = k / 6.f;
            out.push_back(lerp(lerp(a, pts[i], t), lerp(pts[i], b, t), t));
        }
    }
    out.push_back(pts.back());
    return out;
}

// Fabrication frame: everything is appended to one mesh, in a movable local frame.
struct Kit {
    Mesh& mesh;
    PartId part = 0;
    Mat4 frame{};

    Kit in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Kit at(Vec3 p) const { return in(Mat4::translation(p)); }
    Kit turn(float yaw) const { return in(Mat4::rotation_z(yaw)); }
    Kit as(PartId id) const { return {mesh, id, frame}; }

    void add(const Mesh& src, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(mesh, src, frame * xf, tint);
    }
    void box(Vec3 c, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), Mat4::translation(c), tint);
    }
    // Vertical frustum from z0 to z1.
    void drum(Vec3 c, float r0, float r1, float h, MaterialId mat, int sides = 24, float tint = 0) const {
        add(geom_ops::make_cylinder(r0, r1, h, sides, 1, mat, part), Mat4::translation(c), tint);
    }
    void ring(Vec3 c, float inner, float outer, float h, MaterialId mat, int sides = 32) const {
        add(geom_ops::make_hollow_cylinder(inner, outer, h, sides, 1, mat, part), Mat4::translation(c));
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId mat, int sides = 8, float tint = 0) const {
        auto f = Basis::from_normal(normalize(b - a));
        add(geom_ops::make_cylinder(r, r, length(b - a), sides, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a), tint);
    }
    void sweep(const std::vector<Vec2>& profile, const std::vector<Vec3>& path, MaterialId mat, Vec3 up = Z,
               bool closed = true, bool caps = false, float tint = 0) const {
        std::vector<SweepKnot> knots;
        for (Vec3 p : path) knots.push_back({p, Vec2(1)});
        SweepOptions o;
        o.up = up;
        o.steps_per_span = 1;
        o.closed_profile = closed;
        o.cap_ends = caps;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(profile, knots, o), {}, tint);
    }
    void pipe(const std::vector<Vec3>& corners, float r, MaterialId mat, float bend = .12f, int sides = 12,
              float tint = 0) const {
        std::vector<Vec2> circle;
        for (int i = 0; i < sides; ++i) {
            Vec3 p = polar(kTwoPi * i / sides, r);
            circle.push_back({p.x, p.y});
        }
        auto path = fillet(corners, bend);
        Vec3 run = normalize(path[1] - path[0]);
        sweep(circle, path, mat, std::abs(run.z) > .9f ? X : Z, true, true, tint);
    }
    // Local X follows the member and local Z stays as near to `up` as it can.
    Kit along(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a), v = normalize(cross(up, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void bar(Vec3 a, Vec3 b, float w, float h, MaterialId mat, Vec3 up = Z, float bevel = 0,
             float tint = 0) const {
        along(a, b, up).box({}, {length(b - a), w, h}, mat, bevel, tint);
    }
    void ibeam(Vec3 a, Vec3 b, float h, float w, MaterialId mat, Vec3 up = Z, float tint = 0) const {
        auto k = along(a, b, up);
        float len = length(b - a), flange = std::max(.008f, h * .055f);
        k.box({}, {len, std::max(.006f, h * .035f), h - 2 * flange}, mat, 0, tint);
        for (float s : {-1.f, 1.f}) k.box(Z * (s * (h - flange) * .5f), {len, w, flange}, mat, .0015f, tint);
    }
    void angle(Vec3 a, Vec3 b, float leg, MaterialId mat, Vec3 up = Z, float tint = 0) const {
        auto k = along(a, b, up);
        float len = length(b - a), t = std::max(.004f, leg * .1f);
        k.box({0, 0, t * .5f}, {len, leg, t}, mat, 0, tint);
        k.box({0, (t - leg) * .5f, leg * .5f}, {len, t, leg}, mat, 0, tint);
    }
};

// Regular surface with measured per-vertex reflectance.
Mesh sheet(int nx, int ny, MaterialId mat, PartId part, const std::function<Vec3(float, float)>& position,
           const std::function<Vec4(Vec3)>& reflectance) {
    Mesh m;
    m.default_material = mat;
    m.default_part = part;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            Vec3 p = position(float(i) / nx, float(j) / ny);
            m.positions.push_back(p);
            m.uvs.push_back({p.x, p.y});
            m.vertex_albedo.push_back(reflectance(p));
            if (i == nx || j == ny) continue;
            uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
    geom_ops::compute_normals(m);
    geom_ops::compute_tangents(m);
    geom_ops::ensure_attrs(m);
    return m;
}

struct Shop {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;

    MaterialId make(const char* name, B base, D detail, Vec3 rgb, float nir, float rough, float metal = 0,
                    float bump = .06f, float scale = 40, float coat = 0, Vec3 grime = {.12f, .105f, .08f}) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.bump_strength = bump;
        m.bump_scale = scale;
        m.coat_weight = coat;
        m.weathering_tint = grime;
        return asset.custom_materials.register_material(m);
    }
    // Meshes are addressed by reference while an assembly is built.
    Mesh& mesh(const char* name) {
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return m;
    }
    InstanceGroup repeat(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }
    void finish(float ground_z) {
        AttrBakeOptions bake;
        bake.ground_z = ground_z;
        geom_ops::populate_surface_attrs(asset, bake);
        // Prototype heights are local to the prototype. Clear them so that
        // rising damp is only applied to parts built in place.
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

constexpr float moduleW = 1.134f, moduleL = 1.722f, frameH = .035f;

struct Array : Shop {
    float width = clampf(params.get_float("width", 14), 8, 40);
    float depth = clampf(params.get_float("depth", 10), 5, 30);
    float tilt = deg_to_rad(clampf(params.get_float("tilt_deg", 10), 3, 25));
    float deck = .36f, wall = .2f;
    float rowDepth = moduleL * std::cos(tilt), rise = moduleL * std::sin(tilt);
    float pitch = rowDepth + .40f + .55f * rise;
    float lowEdge = .115f; // Underside of the frame at the drip edge, above the deck.
    float inX = width * .5f - wall, inY = depth * .5f - wall;
    int columns = std::max(2, int((2 * inX - 2.05f) / (moduleW + .016f)));
    int rows = std::clamp(int(std::lround(params.get_float("rows", 4))), 1,
                          std::max(1, 1 + int((2 * inY - .9f - rowDepth) / pitch)));
    float span = columns * (moduleW + .016f);
    float left = -inX + .42f, right = left + span;
    float aisle = right + .34f;
    float dirt = saturate(.25f + .75f * env.weathering);

    PartId pStructure = asset.register_part("Roof edge and parapet", "building.wall");
    PartId pRoof = asset.register_part("TPO membrane", "building.roof");
    PartId pCoping = asset.register_part("Metal coping", "building.flashing");
    PartId pCells = asset.register_part("Photovoltaic laminate", "energy.solar_panel");
    PartId pFrame = asset.register_part("Anodized module frames", "energy.solar_frame");
    PartId pRack = asset.register_part("Racking and wind deflectors", "energy.racking");
    PartId pBallast = asset.register_part("Concrete ballast", "energy.ballast");
    PartId pPower = asset.register_part("Combiner and disconnect", "energy.electrical");
    PartId pConduit = asset.register_part("EMT conduit runs", "energy.conduit");
    PartId pPads = asset.register_part("Walkway pads", "building.roof_walkway");
    PartId pVent = asset.register_part("Drain and vent stacks", "building.drainage");

    MaterialId tpo = make("weathered_tpo", B::WeatheredConcrete, D::StuccoTrowel, {.50f, .50f, .475f}, .50f,
                          .62f, 0, .035f, 26);
    MaterialId laminate = make("solar_panel", B::ArchitecturalGlass, D::None, {.012f, .018f, .038f}, .038f, .13f,
                               0, 0, 1, .4f, {.022f, .024f, .032f});
    MaterialId anodized = make("anodized_aluminum", B::GalvanizedSteel, D::None, {.56f, .57f, .58f}, .55f, .34f,
                               .9f);
    MaterialId zinc = make("rack_galvanizing", B::GalvanizedSteel, D::CorrugatedMetal, {.37f, .39f, .40f}, .33f,
                           .43f, .8f, .03f, 60);
    MaterialId emt = make("emt_electrogalvanized", B::GalvanizedSteel, D::CorrugatedMetal, {.46f, .48f, .49f},
                          .42f, .33f, .88f, .015f, 50);
    MaterialId block = make("ballast_block", B::WeatheredConcrete, D::LimeMortar, {.245f, .235f, .212f}, .27f, .9f,
                            0, .26f, 65);
    MaterialId precast = make("precast_spandrel", B::CastConcrete, D::LimeMortar, {.30f, .285f, .25f}, .32f, .84f,
                              0, .12f, 45);
    MaterialId coping = make("kynar_coping", B::GalvanizedSteel, D::None, {.20f, .215f, .225f}, .24f, .42f);
    MaterialId pad = make("walkway_pad", B::AsphaltWeathered, D::AsphaltPaving, {.135f, .137f, .135f}, .15f, .9f,
                          0, .16f, 30);
    MaterialId rubber = make("epdm", B::AsphaltWeathered, D::None, {.022f, .022f, .022f}, .032f, .8f);
    MaterialId enclosure = make("ansi61_enamel", B::GalvanizedSteel, D::None, {.40f, .415f, .41f}, .42f, .4f);
    MaterialId signal = make("signal_red", B::GalvanizedSteel, D::None, {.46f, .024f, .018f}, .5f, .42f);
    MaterialId amber = make("label_amber", B::GalvanizedSteel, D::None, {.74f, .36f, .02f}, .6f, .5f);
    MaterialId ink = make("label_ink", B::AsphaltWeathered, D::None, {.02f, .02f, .02f}, .05f, .6f);
    MaterialId paper = make("label_white", B::GalvanizedSteel, D::None, {.62f, .62f, .60f}, .64f, .5f);
    MaterialId iron = make("cast_iron", B::RustedSteel, D::RustedMetal, {.085f, .062f, .05f}, .12f, .72f, .3f, .1f,
                           40);

    float rowY(int r) const { return inY - .50f - r * pitch - rowDepth * .5f; }

    // Water stands along the seams and around the drain and leaves tide marks.
    Vec4 membrane(Vec3 p) const {
        float broad = fbm(Vec3{p.x * .31f, p.y * .36f, 4.2f}, 4);
        float fine = fbm(p * 2.6f + Vec3(9), 4);
        float low = broad + .16f * fine;
        float pond = smoothstep(.02f, .20f, low);
        float tide = std::exp(-std::pow((low - .045f) / .022f, 2.f));
        float drain = length(Vec2{p.x - drainPos().x, p.y - drainPos().y});
        float silt = std::exp(-drain * 1.25f) * (.75f + .9f * fine);
        float edge = std::exp(-7 * std::min(inX - std::abs(p.x), inY - std::abs(p.y)));
        float grime = saturate(dirt * (.13f + .24f * pond + .28f * tide + .40f * silt + .24f * edge + .20f * fine));
        Vec3 clean{params.get_float("roof_r", .55f), params.get_float("roof_g", .55f),
                   params.get_float("roof_b", .525f)};
        Vec3 c = lerp(clean * (1 + .06f * fine), {.17f, .148f, .112f}, grime);
        return {c, lerpf(.53f, .22f, grime)};
    }
    Vec3 drainPos() const { return {right + .72f, -inY + .85f, deck}; }

    void roof() {
        auto& body = mesh("Parapet and roof edge");
        Kit k{body, pStructure};
        float hx = width * .5f, hy = depth * .5f, top = deck + .13f;
        k.box({0, 0, (deck - .47f) * .5f}, {width - .02f, depth - .02f, deck + .43f}, precast, .01f);
        for (int side = 0; side < 4; ++side) {
            bool gable = side % 2;
            float run = gable ? depth : width, off = gable ? hx : hy;
            auto edge = k.turn(side * kHalfPi).at({0, off - wall * .5f, 0});
            edge.box({0, 0, (top - .45f) * .5f}, {run, wall, top + .45f}, precast, .008f);
            // A shadow reveal and vertical joints divide the spandrel into panels.
            edge.box({0, wall * .5f + .002f, deck - .13f}, {run - .01f, .012f, .022f}, ink);
            int panels = std::max(2, int(std::round(run / 2.33f)));
            for (int i = 1; i < panels; ++i)
                edge.box({run * (float(i) / panels - .5f), wall * .5f + .001f, (deck - .30f) * .5f}, {.014f, .012f, deck + .32f}, ink);
            // The membrane turns up the inside face under a termination bar.
            edge.as(pRoof).box({0, -wall * .5f - .003f, deck + .075f}, {run - 2 * wall, .008f, .15f}, tpo, .002f);
            edge.as(pRoof).in(Mat4::translation({0, -wall * .5f - .022f, deck + .021f}) * Mat4::rotation_x(.785f))
                .box({}, {run - 2 * wall, .062f, .006f}, tpo);
            auto cap = edge.as(pCoping);
            int lengths = std::max(1, int(std::round(run / 3.02f)));
            Rng r(seed.child("coping", side));
            for (int i = 0; i < lengths; ++i) {
                float w = run / lengths, x = (i + .5f) * w - run * .5f;
                float tone = r.range(-.3f, .3f);
                cap.in(Mat4::translation({x, 0, top + .012f}) * Mat4::rotation_x(.035f))
                    .box({}, {w - .006f, wall + .045f, .016f}, coping, .003f, tone);
                cap.box({x, wall * .5f + .019f, top - .035f}, {w - .006f, .006f, .10f}, coping, .001f, tone);
                cap.box({x, -wall * .5f - .019f, top - .022f}, {w - .006f, .005f, .07f}, coping, .001f, tone);
                if (i) cap.box({x - w * .5f, 0, top + .018f}, {.09f, wall + .05f, .012f}, coping, .002f, .3f);
            }
        }
        auto deckMesh = sheet(190, 140, tpo, pRoof,
                              [&](float u, float v) {
                                  Vec3 p{lerpf(-inX, inX, u), lerpf(-inY, inY, v), deck};
                                  p.z += .004f + .0025f * gradient_noise(p * 2.1f);
                                  return p;
                              },
                              [&](Vec3 p) { return membrane(p); });
        deckMesh.name = "Membrane field";
        asset.meshes.push_back(std::move(deckMesh));

        // Heat-welded laps: a raised sheet edge with a dirt line against it.
        auto& laps = mesh("Welded laps and patches");
        Kit l{laps, pRoof};
        for (float y = -inY + 1.42f; y < inY - .2f; y += 1.83f) {
            l.box({0, y, deck + .0075f}, {2 * inX, .11f, .004f}, tpo, .001f, .14f);
            l.box({0, y - .058f, deck + .0072f}, {2 * inX, .006f, .003f}, pad);
        }
        for (int i = 0; i < 7; ++i) {
            Rng r(seed.child("patch", i));
            float x = r.range(-inX + .5f, inX - .5f), y = r.range(-inY + .4f, inY - .4f);
            float w = r.range(.16f, .42f), h = r.range(.14f, .30f), yaw = r.range(-.12f, .12f);
            l.at({x, y, deck + .0085f}).turn(yaw).box({}, {w, h, .005f}, tpo, .002f, .4f);
        }
    }

    // One laminate, laid out in half-cut cells with the pseudo-square corners
    // of the parent wafer on alternate rows.
    Mesh glass(Seed key, float lowSide) const {
        Mesh m;
        m.default_material = laminate;
        m.default_part = pCells;
        Rng r(key);
        Vec3 drift = r.unit_sphere() * 40;
        auto film = [&](Vec3 p) {
            float low = lowSide * p.y / (moduleL * .5f);
            float n = fbm(p * 5 + drift, 4);
            float band = smoothstep(.80f, 1.0f, low + .10f * n);
            return saturate(dirt * (.010f + .022f * n + .34f * band));
        };
        auto poly = [&](std::initializer_list<Vec2> ring, float z, Vec4 color) {
            uint32_t base = m.positions.size();
            for (Vec2 q : ring) {
                Vec3 p{q.x, q.y, z};
                float dust = film(p);
                m.positions.push_back(p);
                m.normals.push_back(Z);
                m.uvs.push_back(q);
                Vec3 c = lerp(color.xyz(), {.235f, .205f, .155f}, dust);
                m.vertex_albedo.push_back({c, lerpf(color.w, .27f, dust)});
            }
            for (uint32_t i = 2; i < ring.size(); ++i) m.indices.insert(m.indices.end(), {base, base + i - 1, base + i});
        };
        float hx = moduleW * .5f - .008f, hy = moduleL * .5f - .008f;
        constexpr int strips = 12;
        for (int i = 0; i < strips; ++i) {
            float a = lerpf(-hy, hy, float(i) / strips), b = lerpf(-hy, hy, float(i + 1) / strips);
            poly({{-hx, a}, {hx, a}, {hx, b}, {-hx, b}}, 0, {.075f, .08f, .092f, .10f});
        }
        constexpr float cw = .182f, ch = .0905f, gap = .0024f, chamfer = .013f;
        for (int half : {-1, 1})
            for (int j = 0; j < 9; ++j)
                for (int i = 0; i < 6; ++i) {
                    float x = (i - 2.5f) * (cw + gap), y = half * (.011f + (j + .5f) * (ch + gap));
                    float x0 = x - cw * .5f, x1 = x + cw * .5f, y0 = y - ch * .5f, y1 = y + ch * .5f;
                    float tone = r.range(.82f, 1.2f), blue = r.range(.92f, 1.12f);
                    Vec4 c{.0085f * tone, .0120f * tone, .0235f * tone * blue, .034f};
                    float e = chamfer;
                    if (j % 2) poly({{x0, y0}, {x1, y0}, {x1, y1 - e}, {x1 - e, y1}, {x0 + e, y1}, {x0, y1 - e}}, .0007f, c);
                    else poly({{x0 + e, y0}, {x1 - e, y0}, {x1, y0 + e}, {x1, y1}, {x0, y1}, {x0, y0 + e}}, .0007f, c);
                }
        for (int half : {-1, 1})
            for (int i = 0; i < 6; ++i)
                for (int b = 0; b < 7; ++b) {
                    float x = (i - 2.5f) * (cw + gap) + (b - 3) * cw / 7;
                    float a = half * .012f, c = half * (.011f + 9 * (ch + gap));
                    poly({{x - .00032f, std::min(a, c)}, {x + .00032f, std::min(a, c)}, {x + .00032f, std::max(a, c)},
                          {x - .00032f, std::max(a, c)}}, .0014f, {.20f, .21f, .23f, .23f});
                }
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
        return m;
    }

    Prototype module(int variant) {
        Prototype p;
        p.name = "Monocrystalline module";
        Kit k{p.meshes.emplace_back(), pFrame};
        for (float s : {-1.f, 1.f}) {
            k.box({s * (moduleW * .5f - .006f), 0, -frameH * .5f + .002f}, {.012f, moduleL, frameH}, anodized, .001f);
            k.box({0, s * (moduleL * .5f - .006f), -frameH * .5f + .002f}, {moduleW, .012f, frameH}, anodized, .001f);
            k.box({s * (moduleW * .5f - .022f), 0, -frameH + .003f}, {.03f, moduleL, .002f}, anodized);
        }
        k.box({0, 0, -.006f}, {moduleW - .02f, moduleL - .02f, .004f}, paper);
        k.as(pPower).box({0, -moduleL * .06f, -.019f}, {.11f, .09f, .022f}, ink, .004f);
        auto g = glass(seed.child("laminate", variant), 1);
        if (variant >= 3) {
            // Guano: a spattered core with a few satellite drops.
            Rng r(seed.child("guano", variant));
            float cx = r.range(-.4f, .4f), cy = r.range(-.6f, .4f);
            Kit d{p.meshes.front(), pCells};
            for (int i = 0; i < 9; ++i) {
                Vec2 o = r.disk();
                float s = i ? r.range(.003f, .009f) : .02f, stretch = r.range(1, 2.2f);
                d.in(Mat4::translation({cx + o.x * .055f, cy + o.y * .07f, .001f}) * Mat4::scale({1, stretch, 1}))
                    .drum({}, s, s * .6f, .0016f, paper, 9);
            }
        }
        p.meshes.push_back(std::move(g));
        return p;
    }

    void array() {
        std::array<InstanceGroup, 5> modules;
        for (int i = 0; i < 5; ++i) modules[i] = repeat(module(i));
        Prototype cmu;
        cmu.name = "Solid cap block";
        cmu.meshes.push_back(geom_ops::make_beveled_box({.197f, .097f, .049f}, .006f, block, pBallast));
        auto ballast = repeat(std::move(cmu));
        Prototype clamp;
        clamp.name = "Mid clamp";
        {
            Kit k{clamp.meshes.emplace_back(), pRack};
            k.box({0, 0, .004f}, {.042f, .05f, .005f}, anodized, .001f);
            k.box({0, 0, -.016f}, {.013f, .05f, .04f}, anodized);
            k.drum({0, 0, .0065f}, .0075f, .007f, .007f, zinc, 6);
        }
        auto clamps = repeat(std::move(clamp));

        auto& rackMesh = mesh("Ballasted racking");
        auto& shield = mesh("Wind deflectors");
        Kit rack{rackMesh, pRack}, sheetMetal{shield, pRack};
        float zc = deck + lowEdge + frameH + rise * .5f;
        for (int r = 0; r < rows; ++r) {
            Rng settle(seed.child("row", r));
            float y = rowY(r), front = y + rowDepth * .5f, back = y - rowDepth * .5f;
            for (int c = 0; c < columns; ++c) {
                Rng rng(seed.child("module", r * 100 + c));
                float x = left + (c + .5f) * span / columns;
                float seat = rng.range(-.0035f, .0035f), roll = rng.range(-.0028f, .0028f);
                float slope = rng.range(-.0045f, .0045f), pick = rng.uniform(), tone = rng.range(.86f, 1.14f);
                bool torn = rng.chance(.3f * env.wind_damage);
                if (torn && rng.chance(.5f)) continue;
                if (torn) { roll += .05f; slope += .11f; seat += .06f; }
                InstanceState st;
                st.tint_scale = Vec3(tone);
                int variant = pick < .32f ? 0 : pick < .62f ? 1 : pick < .90f ? 2 : pick < .96f ? 3 : 4;
                modules[variant].add(Mat4::translation({x, y, zc + seat}) * Mat4::rotation_x(-tilt + slope) *
                                         Mat4::rotation_y(roll), st);
            }
            for (int c = 0; c <= columns; ++c) {
                float x = left + c * span / columns;
                if (c == 0) x += .012f;
                if (c == columns) x -= .012f;
                // Slip sheet, continuous base rail, front saddle and rear post.
                rack.box({x, y - .02f, deck + .010f}, {.17f, rowDepth + .66f, .006f}, rubber);
                rack.box({x, y - .02f, deck + .027f}, {.058f, rowDepth + .60f, .028f}, zinc, .002f);
                for (float s : {-1.f, 1.f})
                    rack.box({x + s * .024f, y - .02f, deck + .052f}, {.004f, rowDepth + .60f, .026f}, zinc);
                rack.box({x, front - .06f, deck + .075f}, {.046f, .05f, .10f}, zinc, .003f);
                float high = deck + lowEdge + rise - .012f;
                rack.box({x, back + .07f, (deck + .03f + high) * .5f}, {.046f, .036f, high - deck - .03f}, zinc, .002f);
                rack.bar({x, back + .09f, high - .06f}, {x, back + .42f, deck + .045f}, .03f, .004f, zinc);
                for (float v : {-.36f, .36f}) {
                    Mat4 seat = Mat4::translation({x, y, zc}) * Mat4::rotation_x(-tilt) * Mat4::translation({0, v * moduleL, .001f});
                    clamps.add(seat);
                }
                // Trays hang between base rails, with the caps laid in the aisle.
                bool perimeter = r == 0 || r == rows - 1 || c == 0 || c == columns;
                auto lay = [&](float by, int count, uint64_t tag) {
                    rack.box({x, by, deck + .043f}, {.46f, .225f, .003f}, zinc);
                    for (float s : {-1.f, 1.f}) rack.box({x, by + s * .112f, deck + .056f}, {.46f, .003f, .026f}, zinc);
                    for (int b = 0; b < count; ++b) {
                        Rng q(seed.child("ballast", tag).child(b));
                        float dx = q.range(-.018f, .018f), dy = q.range(-.006f, .006f), yaw = q.range(-.03f, .03f);
                        InstanceState st;
                        st.tint_scale = Vec3(q.range(.74f, 1.18f));
                        ballast.add(Mat4::translation({x + dx, by + dy, deck + .094f + .099f * b}) * Mat4::rotation_z(yaw), st);
                    }
                };
                uint64_t tag = r * 1000 + c;
                lay(front + .145f, r == 0 && c % 2 == 0 ? 2 : 1, tag * 2);
                if (r == rows - 1) lay(back - .30f, perimeter && c % 3 != 1 ? 2 : 1, tag * 2 + 1);
            }
            // Folded deflectors close the tall edge of the row.
            float top = deck + lowEdge + rise + .012f;
            for (int c = 0; c < columns; ++c) {
                float x = left + (c + .5f) * span / columns, w = span / columns - .006f;
                float tone = settle.range(-.35f, .35f), kick = settle.range(-.004f, .004f);
                Vec3 a{x, back - .012f, top}, b{x, back - .15f + kick, deck + .062f};
                Vec3 slope = normalize(b - a), out = normalize(cross(slope, X));
                if (out.y > 0) out = -out;
                auto panel = sheetMetal.in(Mat4::from_basis(X, cross(out, X), out, (a + b) * .5f));
                float h = length(b - a);
                panel.box({}, {w, h, .0025f}, zinc, 0, tone);
                for (float s : {-.27f, .27f}) panel.box({0, s * h, .004f}, {w - .10f, .022f, .007f}, zinc, .003f, tone);
                sheetMetal.box({x, back - .001f, top + .001f}, {w, .028f, .0025f}, zinc, 0, tone);
                sheetMetal.box({x, back - .166f + kick, deck + .061f}, {w, .034f, .0025f}, zinc, 0, tone);
                for (float s : {-1.f, 1.f})
                    for (float v : {-.38f, .38f}) panel.drum({s * (w * .5f - .03f), v * h, .001f}, .008f, .007f, .006f, anodized, 6);
            }
        }
        for (auto& g : modules) place(std::move(g));
        place(std::move(ballast));
        place(std::move(clamps));
    }

    void electrical() {
        auto& m = mesh("Combiner, disconnect and conduit");
        Kit k{m, pConduit};
        float first = rowY(0), last = rowY(rows - 1);
        float boxX = aisle + .52f, boxY = first + .15f, runZ = deck + .13f;
        CurveSet leads;
        leads.name = "PV source circuits";
        leads.type = CurveSet::CurveType::RoundBSpline;
        leads.material = rubber;
        leads.part = pPower;
        auto strap = [&](Vec3 p, float reach) {
            k.box(p + Z * -.034f, {reach, .042f, .022f}, zinc, .002f);
            k.box({p.x, p.y, deck + .052f}, {reach + .05f, .10f, .088f}, rubber, .012f);
        };
        // One pair of home runs per row drops into a trunk parallel to the aisle.
        for (int r = 0; r < rows; ++r) {
            float y = rowY(r) - rowDepth * .36f, x = right + .08f;
            float lane = aisle + (r % 2) * .052f;
            float z = deck + lowEdge + rise * .78f;
            k.as(pPower).box({x, y, z - .07f}, {.10f, .17f, .20f}, enclosure, .008f);
            k.as(pPower).box({x + .052f, y, z - .07f}, {.006f, .15f, .18f}, enclosure, .003f);
            k.rod({x, y, deck + .05f}, {x, y, z - .16f}, .013f, zinc);
            k.pipe({{x, y + .05f, z - .165f}, {x, y + .05f, runZ}, {lane, y + .05f, runZ}, {lane, y + .42f, runZ}},
                   .0135f, emt, .10f);
            for (int w = 0; w < 4; ++w) {
                Rng q(seed.child("lead", r * 8 + w));
                float dy = (w - 1.5f) * .026f, sag = q.range(.05f, .12f), reach = q.range(.35f, .7f);
                Vec3 a{x - .05f, y + dy, z - .05f}, b{x - reach, y + dy + .05f, z + .012f};
                leads.add_strand({a, lerp(a, b, .3f) - Z * sag, lerp(a, b, .7f) - Z * (sag * .8f), b},
                                 {.0034f, .0034f, .0034f, .0034f}, q.range(-.4f, .4f));
            }
        }
        float start = last - rowDepth * .36f + .05f;
        k.pipe({{aisle, start, runZ}, {aisle, boxY - .36f, runZ}, {boxX - .10f, boxY - .36f, runZ},
                {boxX - .10f, boxY - .06f, runZ}, {boxX - .10f, boxY - .06f, deck + .50f}}, .0175f, emt, .13f);
        if (rows > 1)
            k.pipe({{aisle + .052f, rowY(1 + (rows - 2) / 2 * 2) - rowDepth * .36f + .05f, runZ},
                    {aisle + .052f, boxY - .42f, runZ}, {boxX - .03f, boxY - .42f, runZ},
                    {boxX - .03f, boxY - .06f, runZ}, {boxX - .03f, boxY - .06f, deck + .50f}}, .0175f, emt, .13f);
        for (float y = start + .35f; y < boxY - .5f; y += 1.22f) {
            strap({aisle + .026f, y, runZ}, .20f);
            for (float o : {0.f, .052f}) {
                k.rod({aisle + o, y - .055f, runZ}, {aisle + o, y - .02f, runZ}, .0235f, zinc, 10);
                k.box({aisle + o, y, runZ + .008f}, {.05f, .022f, .026f}, zinc, .008f);
            }
        }

        // Strut stand facing the front of the array, carrying a combiner and a
        // fused disconnect side by side.
        auto s = k.as(pPower).at({boxX, boxY, deck});
        for (float x : {-.36f, .36f}) {
            s.box({x, -.03f, .60f}, {.041f, .041f, 1.12f}, zinc, .002f);
            s.box({x, .0f, .035f}, {.19f, .52f, .055f}, rubber, .012f);
            s.box({x, 0, .073f}, {.10f, .42f, .020f}, zinc, .002f);
            s.bar({x, -.05f, .58f}, {x, -.19f, .08f}, .036f, .006f, zinc);
        }
        for (float z : {.50f, .98f}) s.box({0, 0, z}, {.86f, .022f, .041f}, zinc, .002f);
        s.box({-.16f, .115f, .74f}, {.43f, .20f, .56f}, enclosure, .012f);
        s.box({-.16f, .222f, .74f}, {.405f, .016f, .535f}, enclosure, .006f, .25f);
        s.box({-.16f, .13f, 1.028f}, {.47f, .27f, .014f}, enclosure, .004f, .3f);
        for (float z : {.56f, .92f}) s.box({.045f, .236f, z}, {.03f, .02f, .055f}, zinc, .003f);
        s.box({.225f, .095f, .77f}, {.26f, .16f, .42f}, enclosure, .010f, -.2f);
        s.box({.225f, .181f, .77f}, {.24f, .013f, .40f}, enclosure, .005f);
        s.box({.368f, .10f, .80f}, {.022f, .06f, .10f}, ink, .004f);
        s.bar({.386f, .10f, .79f}, {.386f, .16f, .92f}, .02f, .034f, signal, X, .004f);
        auto label = [&](Vec3 c, float w, float h, MaterialId top) {
            s.box(c, {w, .0024f, h}, paper);
            s.box(c + Vec3{0, .0011f, h * .34f}, {w, .0024f, h * .32f}, top);
            for (int i = 0; i < 4; ++i)
                s.box(c + Vec3{-w * .06f * (i % 2), .0011f, h * (.08f - .14f * i)}, {w * (.82f - .12f * (i % 2)), .0024f, h * .045f}, ink);
        };
        label({-.19f, .232f, .84f}, .17f, .125f, signal);
        label({-.19f, .232f, .67f}, .14f, .085f, amber);
        label({.225f, .189f, .87f}, .13f, .095f, amber);
        s.pipe({{-.02f, .10f, .47f}, {-.02f, .10f, .36f}, {.21f, .10f, .36f}, {.21f, .10f, .56f}}, .017f, emt, .06f);
        s.pipe({{.29f, .08f, .57f}, {.29f, .08f, .22f}, {.29f, -.55f, .22f}, {.29f, -.55f, -.02f}}, .021f, emt, .12f);
        s.as(pRoof).drum({.29f, -.55f, 0}, .095f, .06f, .10f, tpo, 20);
        s.as(pRoof).drum({.29f, -.55f, 0}, .17f, .165f, .011f, tpo, 24);
        asset.curves.push_back(std::move(leads));
    }

    void furniture() {
        auto& m = mesh("Walkway, drain and vents");
        Kit k{m, pPads};
        float x = (aisle + .15f + inX) * .5f + .10f;
        for (float y = -inY + 1.75f; y < rowY(0) - .75f; y += .79f) {
            Rng r(seed.child("pad", std::lround((y + 100) * 100)));
            float yaw = r.range(-.012f, .012f), dx = r.range(-.012f, .012f), tone = r.range(-.45f, .45f);
            auto p = k.at({x + dx, y, deck + .011f}).turn(yaw);
            p.box({}, {.66f, .75f, .010f}, pad, .003f, tone);
            for (int i = -4; i <= 4; ++i) p.box({i * .07f, 0, .0062f}, {.032f, .71f, .004f}, pad, .001f, tone - .2f);
        }
        auto d = k.as(pVent).at(drainPos());
        d.ring({0, 0, .003f}, .10f, .19f, .012f, iron, 32);
        for (int i = 0; i < 16; ++i) {
            float a = kTwoPi * i / 16;
            d.pipe({polar(a, .125f, .01f), polar(a, .118f, .075f), polar(a, .062f, .115f), polar(a, .012f, .122f)}, .0055f, iron, .05f, 6);
        }
        d.ring({0, 0, .07f}, .112f, .126f, .012f, iron, 28);
        d.drum({0, 0, .112f}, .036f, .028f, .016f, iron, 16);
        d.drum({0, 0, .0f}, .1f, .1f, .006f, ink, 20);
        for (int i = 0; i < 2; ++i) {
            auto v = k.as(pVent).at({inX - .33f, -inY + .42f + i * 6.4f, deck});
            if (v.frame.m[7] > inY - .3f) continue;
            v.drum({0, 0, 0}, .165f, .16f, .010f, tpo, 28);
            v.drum({0, 0, .008f}, .088f, .057f, .13f, tpo, 24);
            v.ring({0, 0, .02f}, .045f, .053f, .36f, i ? iron : paper, 24);
            v.ring({0, 0, .132f}, .050f, .063f, .014f, zinc, 24);
            v.drum({0, 0, .03f}, .045f, .045f, .25f, ink, 16);
        }
    }

    void setting() {
        CutoutVolume grade;
        grade.half_extents = {width * .5f + .5f, depth * .5f + .5f, 1};
        grade.blend_width = 3;
        grade.surface_material = mat_id(B::AsphaltWeathered);
        asset.cutouts.push_back(grade);
        auto& t = asset.terrain_hint;
        t.patch_radius = 30;
        t.slope_deg = .4f;
        t.relief_amplitude = .12f;
        t.ground_material = t.accent_material = mat_id(B::AsphaltWeathered);
        t.scatter_grass = false;
        t.preferred_camera_dist = 15;
        t.preferred_target_z = .7f;
        asset.estimated_mass_kg = width * depth * (deck + .4f) * 900. + rows * columns * (21.5 + 34);
    }

    void build() {
        roof();
        array();
        electrical();
        furniture();
        setting();
        finish(deck - .45f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "rooftop_solar_pv_array";
    out.category = "structure.energy";
    out.meshes.reserve(64);
    Array{{out, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("rooftop_solar_pv_array", "structure.energy",
                    "Ballasted monocrystalline PV array on a weathered TPO roof with wind deflectors and combiner",
                    generate_asset)
