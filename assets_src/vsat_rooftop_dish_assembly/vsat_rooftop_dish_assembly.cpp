#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <utility>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1.f, 1.f};

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Vec3 radial(float a) {
    return {std::cos(a), std::sin(a), 0};
}
Mat4 facing(Vec3 p, Vec3 normal) {
    auto f = Basis::from_normal(normal);
    return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p);
}

// A fabrication bench: one mesh, one semantic part and a local work frame.
struct Shop {
    Mesh* mesh;
    PartId part;
    Mat4 frame{};
    Shop local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, float tint = 0) const { geom_ops::append_mesh(*mesh, m, frame, tint); }
    void box(Vec3 p, Vec3 size, MaterialId mat, float bevel = 0, float tint = 0) const {
        local(at(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void drum(float lo, float hi, float r0, float r1, MaterialId mat, int n = 32) const {
        local(at(Z * lo)).add(geom_ops::make_cylinder(r0, r1, hi - lo, n, 1, mat, part));
    }
    void tube(Vec3 a, Vec3 b, float r, MaterialId mat, int n = 8) const {
        local(facing(a, b - a)).add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, mat, part));
    }
    Shop along(Vec3 a, Vec3 b) const {
        Vec3 u = normalize(b - a), v = normalize(cross(std::abs(u.z) > .999f ? Y : Z, u));
        return local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId mat, float bevel = 0) const {
        along(a, b).box({}, {length(b - a), w, h}, mat, bevel);
    }
    // Flat charts keep folded plate, chamfers and facets crisp.
    void polygon(const std::vector<Vec3>& p, MaterialId mat, float tint = 0) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.positions = p;
        for (uint32_t i = 2; i < p.size(); i++) m.indices.insert(m.indices.end(), {0u, i - 1, i});
        Vec3 u = normalize(p[1] - p[0]), n = normalize(cross(u, p[2] - p[0])), v = cross(n, u);
        for (Vec3 q : p) m.uvs.push_back({dot(q - p[0], u), dot(q - p[0], v)});
        geom_ops::compute_tangents(m);
        add(m, tint);
    }
    // Join two counterclockwise rings, the second lying above the first.
    void loft(const std::vector<Vec3>& a, const std::vector<Vec3>& b, MaterialId mat, bool top = true,
              bool bottom = false, float tint = 0) const {
        size_t n = a.size();
        for (size_t i = 0; i < n; i++) polygon({a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]}, mat, tint);
        if (top) polygon(b, mat, tint);
        if (bottom) polygon({a.rbegin(), a.rend()}, mat, tint);
    }
};

struct Site {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    float wear = saturate(env.weathering), old = saturate(env.age);
    std::deque<Mesh> work;

    Site(AssetGeometry& out, Seed key, const EnvState& state, const AssetParams& options)
        : asset(out), seed(key), env(state), params(options) {}

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      D detail = D::None, float scale = 3, float bump = .008f) {
        auto m = asset.custom_materials.get(mat_id(metal > .5f ? B::GalvanizedSteel : B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.bump_scale = scale;
        m.bump_strength = bump;
        m.moisture_darkening = .1f;
        m.weathering_tint = metal > .5f ? Vec3{.16f, .155f, .145f} : Vec3{.17f, .145f, .11f};
        m.thermal_emissivity = metal > .5f ? .32f : .91f;
        m.density_kg_m3 = 7850;
        return asset.custom_materials.register_material(m);
    }
    MaterialId variant(B from, const char* name, float gain, float rough) {
        auto m = asset.custom_materials.get(mat_id(from));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(m.reflectance.to_linear_srgb() * gain,
                                                     m.reflectance.nir_850nm() * gain);
        m.roughness = rough;
        return asset.custom_materials.register_material(m);
    }

    MaterialId zinc = finish("galvanized_weathered", {.31f, .325f, .33f}, .27f, .46f + .12f * wear, .72f,
                             D::CorrugatedMetal, 9, .03f);
    MaterialId bright = finish("galvanized_bright", {.42f, .435f, .44f}, .34f, .38f, .85f, D::CorrugatedMetal, 9, .02f);
    MaterialId dark = finish("black_polymer", {.021f, .021f, .022f}, .04f, .55f);
    MaterialId yellow = finish("safety_yellow", {.6f, .34f, .02f}, .55f, .5f);
    MaterialId red = finish("aviation_red_lens", {.4f, .012f, .01f}, .42f, .12f);
    MaterialId footing = variant(B::CastConcrete, "broomed_footing", 1.05f - .12f * wear, .82f);
    [[maybe_unused]] static constexpr MaterialId rust = mat_id(B::RustedSteel), hole = mat_id(B::DarkInterior);

    Shop shop(const char* name, PartId part, Mat4 frame = {}) {
        auto& m = work.emplace_back();
        m.name = name;
        return {&m, part, frame};
    }
    Shop prototype(Prototype& p, const char* name, PartId part) {
        p.name = name;
        return {&p.meshes.emplace_back(), part, {}};
    }
    InstanceGroup repeated(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }

    InstanceGroup bolts(PartId part, float r = .022f) {
        Prototype p;
        auto a = prototype(p, "Hex bolt and washer", part);
        a.drum(-.006f, .006f, r * 1.5f, r * 1.5f, bright, 12);
        a.drum(.006f, r * 1.4f, r, r * .97f, zinc, 6);
        return repeated(std::move(p));
    }

    // Bake exposure on the assembled structure, then let runoff and splash
    // age it: streaks follow plumb faces and grime climbs from grade.
    void seal() {
        for (auto& m : work)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        work.clear();
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = 1.8f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i], n = m.normals[i];
                auto& t = m.attrs[i];
                float plumb = 1 - std::abs(n.z), wick = smoothstep(.8f, 0, p.z);
                float wash = saturate(.45f + .9f * gradient_noise(p * Vec3{2.6f, 2.6f, .35f}));
                t.height_above_ground = p.z + .3f;
                t.drip_factor = saturate(t.drip_factor + .7f * wear * plumb * wash);
                t.wear = saturate(t.wear + wear * (.04f + .14f * wash + .16f * wick + .08f * old));
                // Broad chalking keeps coated plate from shading as one flat value.
                t.color_jitter = clampf(t.color_jitter + .16f * fbm(p * .7f, 3) + .06f * gradient_noise(p * 4), -1, 1);
                t.moisture = saturate(t.moisture + env.moisture * (.12f * wick + .08f * (1 - t.sky_exposure)));
            }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct RooftopTerminal : Site {
    using Site::Site;
    float A = clampf(params.get_float("diameter", 2.4f), 1.2f, 3.8f), k = A / 2.4f;
    float focus = .62f * A, low = .055f * A; // Offset paraboloid; the lower rim clears the axis.
    float el = deg_to_rad(clampf(params.get_float("elevation", 49), 8, 75));
    float az = deg_to_rad(params.get_float("azimuth", 118));
    float half = 1.5f * std::max(1.f, k), roof = .06f, top = roof + .115f;
    float mast = top + 1.32f * k, pad = half + 1.35f;

    PartId membrane = asset.register_part("TPO roof membrane", "building.roof_membrane");
    PartId mat = asset.register_part("Slip sheets and walkway pads", "building.roof_protection");
    PartId sled = asset.register_part("Galvanized ballast sled", "telecom.mount");
    PartId block = asset.register_part("CMU ballast", "telecom.ballast");
    PartId face = asset.register_part("Offset reflector", "telecom.reflector");
    PartId frame = asset.register_part("Reflector back frame", "telecom.backup_structure");
    PartId drive = asset.register_part("Azimuth and elevation jackscrews", "telecom.drive");
    PartId arm = asset.register_part("Feed boom", "telecom.feed_support");
    PartId radio = asset.register_part("BUC, LNB and feed horn", "telecom.feed");
    PartId cable = asset.register_part("Coax and waveguide", "telecom.cable");
    PartId tray = asset.register_part("Cable tray", "telecom.cable_tray");
    PartId rod = asset.register_part("Lightning arrestor mast", "structure.lightning_protection");
    PartId grit = asset.register_part("Roof ballast stone", "ground.gravel");

    MaterialId tpo = finish("tpo_membrane", Vec3{.6f, .605f, .59f} * (1 - .22f * wear - .08f * old), .56f, .62f, 0, D::LimeMortar, 9, .012f);
    MaterialId tpoLap = finish("tpo_weld_lap", Vec3{.63f, .635f, .62f} * (1 - .14f * wear), .58f, .55f);
    MaterialId walk = finish("walkway_tread", Vec3{.24f, .25f, .255f}, .25f, .8f, 0, D::LimeMortar, 60, .1f);
    MaterialId rubber = finish("epdm_slip_sheet", {.028f, .028f, .028f}, .045f, .85f);
    MaterialId cmu = finish("cmu_ballast", Vec3{.27f, .262f, .24f} * (1 - .15f * wear), .29f, .93f, 0, D::LimeMortar, 85, .3f);
    MaterialId shell = finish("reflector_gelcoat", Vec3{.64f, .645f, .625f} * (1 - .1f * old), .61f, .5f);
    MaterialId rear = finish("reflector_rear_coat", {.43f, .44f, .435f}, .42f, .6f);
    MaterialId cast = finish("cast_aluminum_radio", {.47f, .48f, .48f}, .46f, .5f);
    MaterialId horn = finish("anodized_horn", {.52f, .53f, .54f}, .5f, .36f, .8f);
    MaterialId window = finish("feed_window", {.62f, .6f, .54f}, .62f, .3f);
    MaterialId copper = finish("copper_ground", {.3f, .135f, .07f}, .4f, .5f, .8f);
    MaterialId edge = finish("coping_metal", {.33f, .34f, .345f}, .33f, .42f);
    InstanceGroup fixings = bolts(sled, .0095f);
    CurveSet coax;

    // Mount frame carries azimuth. +Y points under the beam.
    Mat4 mount = at(Z * mast) * Mat4::rotation_z(az - kHalfPi);
    float cy = low + A * .5f; // Aperture centre above the paraboloid axis.
    float depth(float x, float y) const { return (x * x + y * y) / (4 * focus); }
    // Reflector frame: x across, y up the aperture, z along the beam, centred on the dish.
    Mat4 beam = mount * at({0, .43f * k, .3f * k}) * Mat4::rotation_x(el - kHalfPi) * Mat4::rotation_z(kPi) * at({0, 0, .16f * k});
    Vec3 surface(float r, float t, float lift = 0) const {
        float x = A * .5f * r * std::cos(t), y = A * .5f * r * std::sin(t) + cy;
        Vec3 n = normalize(Vec3{-x / (2 * focus), -y / (2 * focus), 1});
        return Vec3{x, y - cy, depth(x, y) - depth(0, cy)} + n * lift;
    }

    void bolt(PartId part, const Mat4& xf, Vec3 p, Vec3 n, float s = 1) {
        InstanceState st;
        st.part_override = part;
        fixings.add(xf * facing(p, n) * Mat4::scale(s), st);
    }
    // Hot-rolled angle: heel at the line, legs along the two given directions.
    void angle(const Shop& a, Vec3 p, Vec3 q, Vec3 u, Vec3 v, float leg, float t = .006f) {
        Vec3 dir = normalize(q - p);
        float l = length(q - p);
        for (int i = 0; i < 2; i++) {
            Vec3 w = i ? v : u, n = i ? u : v;
            Vec3 y = w, z = cross(dir, y);
            a.local(Mat4::from_basis(dir, y, z, (p + q) * .5f + w * (leg * .5f) + n * (t * .5f))).box({}, {l, leg, t}, zinc, .001f);
        }
    }

    void roofing() {
        auto a = shop("Roof section", membrane);
        a.box({0, 0, -.12f}, {2 * pad, 2 * pad, .3f}, edge, .012f);
        // Sheets run full width, lapped and hot-air welded with a slight ridge.
        constexpr int nx = 96, ny = 96;
        Mesh m;
        m.default_material = tpo;
        m.default_part = membrane;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float x = lerpf(-pad + .05f, pad - .05f, float(i) / nx), y = lerpf(-pad + .05f, pad - .05f, float(j) / ny);
                float pucker = .0035f * fbm(Vec3{x * 1.1f, y * 1.1f, 3}, 3);
                m.positions.push_back({x, y, roof - .008f + pucker});
                m.uvs.push_back({x, y});
                SurfaceAttrs t;
                // Ponding leaves silt rings in the shallow depressions.
                float pond = smoothstep(.05f, .3f, fbm(Vec3{x * .8f, y * .8f, 7}, 3));
                t.wear = wear * .45f * pond;
                t.moisture = saturate(env.moisture - .45f) * pond;
                m.attrs.push_back(t);
                if (i == nx || j == ny) continue;
                uint32_t q = j * (nx + 1) + i, w = q + nx + 1;
                m.indices.insert(m.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
            }
        geom_ops::compute_tangents(m);
        a.add(m);
        for (float y = -pad + .62f; y < pad; y += 1.52f) {
            a.box({0, y, roof - .004f}, {2 * pad - .1f, .11f, .009f}, tpoLap, .003f);
            a.box({0, y - .058f, roof - .003f}, {2 * pad - .1f, .009f, .009f}, tpo, .002f);
        }
        a.box({1.1f * half, 0, roof - .004f}, {.11f, 2 * pad - .1f, .008f}, tpoLap, .003f);
        for (int i = 0; i < 4; i++) {
            auto e = a.local(Mat4::rotation_z(kHalfPi * i));
            e.box({0, pad - .02f, roof + .012f}, {2 * pad + .06f, .1f, .05f}, edge, .008f);
            e.box({0, pad + .025f, -.05f}, {2 * pad + .06f, .02f, .2f}, edge, .004f);
            e.box({0, pad - .13f, roof - .001f}, {2 * pad - .2f, .13f, .01f}, tpoLap, .003f);
        }
        // Traction pads lead to the service side of the terminal.
        auto w = shop("Walkway pads", mat);
        for (int i = 0; i < 6; i++) {
            Rng r(seed.child("walkway", i));
            float skew = r.normal(0, .012f), dx = r.normal(0, .008f);
            float y = -pad + .55f + i * .89f;
            if (y > pad - .3f) break;
            auto p = w.local(at({-half - .72f + dx, y, roof + .006f}) * Mat4::rotation_z(skew));
            p.box({}, {.76f, .84f, .012f}, walk, .004f, r.range(-.2f, .15f));
            for (int j = 0; j < 13; j++) p.box({0, -.37f + j * .0616f, .008f}, {.7f, .022f, .006f}, walk, .002f);
        }
    }

    void ballast() {
        auto s = shop("Sled", sled), m = shop("Slip sheets", mat);
        float in = half - .47f;
        for (float e : sides) {
            m.box({e * (half - .235f), 0, roof + .006f}, {.56f, 2 * half + .1f, .014f}, rubber, .003f);
            m.box({0, e * (half - .235f), roof + .005f}, {2 * half - 1.04f, .56f, .013f}, rubber, .003f);
            // Paired angles form the block trays on all four sides.
            for (float u : {half, in}) {
                Vec3 inward = X * (u == half ? -e : e);
                angle(s, {e * u, -half, roof + .02f}, {e * u, half, roof + .02f}, inward, Z, .075f);
                Vec3 into = Y * (u == half ? -e : e);
                angle(s, {-half, e * u, roof + .026f}, {half, e * u, roof + .026f}, into, Z, .075f);
            }
            for (int i = 0; i < 9; i++) {
                float t = lerpf(-half + .1f, half - .1f, i / 8.f);
                s.box({e * (half + in) * .5f, t, roof + .021f}, {.46f, .04f, .006f}, zinc);
                s.box({t, e * (half + in) * .5f, roof + .024f}, {.04f, .46f, .006f}, zinc);
            }
            for (float f : sides) {
                s.box({e * (half - .04f), f * (half - .04f), roof + .062f}, {.13f, .13f, .008f}, bright, .002f);
                for (float x : sides)
                    for (float y : sides) bolt(sled, {}, {e * (half - .04f) + x * .036f, f * (half - .04f) + y * .036f, roof + .066f}, Z);
                // Radial base rails meet under the mast.
                angle(s, {e * in, f * in, top - .05f}, {e * .1f, f * .1f, top - .05f}, normalize(Vec3{-f * e * e, e * f * f, 0}) * -1.f, Z, .08f);
            }
        }
        // Two-core block: eight inch face, webs and visible hollow cells.
        Prototype p;
        auto b = prototype(p, "Concrete masonry unit", block);
        constexpr float L = .397f, W = .194f, H = .194f, wall = .034f;
        for (float e : sides) {
            b.box({0, e * (W - wall) * .5f, 0}, {L, wall, H}, cmu, .004f);
            b.box({e * (L - wall) * .5f, 0, 0}, {wall, W - 2 * wall + .004f, H}, cmu, .003f);
        }
        b.box({}, {.036f, W - 2 * wall + .004f, H - .006f}, cmu, .003f);
        auto units = repeated(std::move(p));
        auto stack = [&](Vec3 c, float yaw, int serial) {
            Rng r(seed.child("block", serial));
            int layers = params.get_float("ballast_layers", 0) > 0 ? int(params.get_float("ballast_layers", 2)) : (r.chance(.62f) ? 2 : 1);
            if (r.chance(.06f)) return;
            for (int j = 0; j < layers; j++) {
                float turn = yaw + r.normal(0, .022f), dx = r.normal(0, .007f), dy = r.normal(0, .007f), tone = r.range(.78f, 1.13f);
                InstanceState st;
                st.tint_scale = Vec3(tone);
                st.weathering = wear * r.uniform() * .4f;
                units.add(at(c + Vec3{dx, dy, roof + .03f + H * (j + .5f)}) * Mat4::rotation_z(turn), st);
            }
        };
        int serial = 0;
        float mid = (half + in) * .5f;
        int n = int((2 * half - .16f) / .208f), m2 = int((2 * in - .1f) / .208f);
        for (float e : sides) {
            for (int i = 0; i < n; i++) stack({e * mid, (i - (n - 1) * .5f) * .208f, 0}, 0, serial++);
            for (int i = 0; i < m2; i++) stack({(i - (m2 - 1) * .5f) * .208f, e * mid, 0}, kHalfPi, serial++);
        }
        place(std::move(units));

        // Sch 40 mast, base plate and four knee struts to the tray corners.
        float r0 = .084f * k;
        s.box({0, 0, top + .006f}, {.46f * k, .46f * k, .014f}, zinc, .003f);
        s.drum(top, mast - .02f, r0, r0, zinc, 40);
        s.drum(top + .012f, top + .03f, r0 + .014f, r0 + .002f, zinc, 40);
        s.drum(mast - .52f * k, mast - .44f * k, r0 + .016f, r0 + .016f, bright, 40);
        for (float e : sides)
            for (float f : sides) {
                Vec3 foot{e * (in + .03f), f * (in + .03f), roof + .12f}, head{e * r0 * .8f, f * r0 * .8f, mast - .48f * k};
                s.tube(foot, head, .024f, zinc, 16);
                for (Vec3 q : {foot, head}) {
                    Vec3 u = normalize(head - foot);
                    s.along(q - u * .05f, q + u * .05f).box({}, {.17f, .012f, .07f}, bright, .003f);
                    bolt(sled, {}, q + normalize(cross(Z, u)) * .008f, normalize(cross(Z, u)), 1.2f);
                }
                Vec3 o{e * .19f * k, f * .19f * k, top + .013f};
                bolt(sled, {}, o, Z, 1.8f);
            }
        for (float e : sides) {
            angle(s, {-in, e * .16f, top - .045f}, {in, e * .16f, top - .045f}, Y * -e, Z, .075f);
            s.beam({e * .5f, -in, top - .055f}, {e * .5f, in, top - .055f}, .06f, .04f, zinc);
        }
    }

    void reflector() {
        auto a = shop("Reflector", face, beam);
        constexpr int nr = 22, nt = 96;
        for (int side = 0; side < 2; side++) {
            Mesh m;
            m.default_material = side ? rear : shell;
            m.default_part = face;
            for (int i = 0; i <= nr; i++)
                for (int j = 0; j <= nt; j++) {
                    float r = float(i) / nr, t = kTwoPi * j / nt;
                    m.positions.push_back(surface(r, t, side ? -.028f * k : 0));
                    m.uvs.push_back({r, t});
                    SurfaceAttrs s;
                    // Dust films the lower bowl and rain draws it to the rim.
                    float sill = saturate(.5f - .75f * r * std::sin(t));
                    s.drip_factor = side ? 0 : wear * .7f * sill * sill;
                    s.wear = side ? 0 : wear * .3f * sill * sill;
                    m.attrs.push_back(s);
                    if (i == nr || j == nt) continue;
                    uint32_t q = i * (nt + 1) + j, w = q + nt + 1;
                    if (side) m.indices.insert(m.indices.end(), {q, q + 1, w + 1, q, w + 1, w});
                    else m.indices.insert(m.indices.end(), {q, w + 1, q + 1, q, w, w + 1});
                }
            geom_ops::compute_tangents(m);
            a.add(m);
        }
        // Rolled lip turns back over the core.
        std::vector<SweepKnot> path;
        for (int j = 0; j <= 72; j++) path.push_back({surface(1, kTwoPi * (j == 72 ? .0001f : j / 72.f + .0001f), -.017f * k), Vec2{1}});
        std::vector<Vec2> bead;
        for (int i = 0; i < 12; i++) bead.push_back({.019f * k * std::cos(kTwoPi * i / 12), .024f * k * std::sin(kTwoPi * i / 12)});
        SweepOptions o;
        o.steps_per_span = 1;
        o.material = shell;
        o.part = face;
        a.add(geom_ops::sweep_profile(bead, path, o));
        for (int i = 0; i < 4; i++) {
            Vec3 c = surface(.56f, kPi * (.25f + .5f * i), .001f);
            for (float s : sides) bolt(face, beam, c + X * (s * .05f), Z, .75f);
        }

        // Molded hat ribs, square ring frame and gusseted canister behind.
        auto f = shop("Back frame", frame, beam);
        for (int i = 0; i < 12; i++) {
            float t = kTwoPi * i / 12;
            for (int j = 0; j < 7; j++) {
                float r0 = lerpf(.2f, .97f, j / 7.f), r1 = lerpf(.2f, .97f, (j + 1) / 7.f);
                f.beam(surface(r0, t, -.045f * k), surface(r1, t, -.045f * k), .055f * k, .04f * k * (1.3f - r0), rear, .005f);
            }
        }
        std::array<Vec3, 4> node;
        for (int i = 0; i < 4; i++) {
            float t = kPi * (.25f + .5f * i);
            Vec3 s = surface(.56f, t, -.03f);
            node[i] = s - Z * (.15f * k); // The frame follows the tilted offset section.
            f.tube(node[i], s, .026f * k, zinc, 16);
            f.local(facing(s, surface(.56f, t, 1) - surface(.56f, t))).drum(-.012f, 0, .075f * k, .075f * k, zinc, 24);
        }
        for (int i = 0; i < 4; i++) f.beam(node[i], node[(i + 1) % 4], .06f * k, .06f * k, zinc, .004f);
        for (float e : sides) f.beam({e * .2f * k, node[0].y, node[0].z}, {e * .2f * k, node[2].y, node[2].z}, .06f * k, .09f * k, zinc, .004f);
        Vec3 seat = (node[0] + node[2]) * .5f;
        f.local(at(seat) * Mat4::rotation_x(std::atan(cy / (2 * focus)))).box({0, 0, -.05f * k}, {.56f * k, .4f * k, .022f}, zinc, .004f);
    }

    void positioner() {
        auto a = shop("Positioner", drive, mount);
        a.drum(-.36f * k, .02f, .12f * k, .12f * k, zinc, 40);
        a.drum(.02f, .05f, .16f * k, .16f * k, zinc, 40);
        // Clevis cheeks rise to the elevation pivot beneath the reflector.
        Vec3 pivot{0, .43f * k, .3f * k};
        for (float s : sides) {
            float x0 = s * .2f * k, x1 = x0 + s * .014f;
            if (s < 0) std::swap(x0, x1);
            std::vector<Vec3> p{{x1, -.13f * k, -.02f}, {x1, .16f * k, -.05f}, {x1, pivot.y + .07f * k, pivot.z - .07f * k},
                                {x1, pivot.y + .05f * k, pivot.z + .07f * k}, {x1, .1f * k, .22f * k}, {x1, -.13f * k, .16f * k}}, q = p;
            for (auto& v : q) v.x = x0;
            for (size_t i = 0; i < p.size(); i++) {
                size_t j = (i + 1) % p.size();
                a.polygon({q[i], q[j], p[j], p[i]}, zinc);
            }
            a.polygon(p, zinc);
            a.polygon({q.rbegin(), q.rend()}, zinc);
            bolt(drive, mount, {s * .216f * k, pivot.y, pivot.z}, X * s, 2.2f);
        }
        a.tube(pivot - X * (.25f * k), pivot + X * (.25f * k), .024f * k, bright, 24);
        a.box({0, -.02f, .06f}, {.41f * k, .3f * k, .012f}, zinc);
        // Reflector lugs fall onto the same pin.
        auto l = shop("Elevation lugs", drive, beam);
        for (float s : sides) l.box({s * .165f * k, 0, -.2f * k}, {.014f, .2f * k, .2f * k}, zinc, .003f);
        // Elevation screw: trunnion block on the mast, clevis high on the frame.
        Vec3 foot{0, -.21f * k, -.2f * k}, tip = mount.inverse_affine().transform_point(beam.transform_point((surface(.56f, kPi * .25f, -.03f) + surface(.56f, kPi * .75f, -.03f)) * .5f - Z * (.19f * k)));
        Vec3 u = normalize(tip - foot);
        a.box(foot + Y * (.05f * k), {.09f * k, .16f * k, .1f * k}, zinc, .006f);
        a.tube(foot - u * (.18f * k), foot + u * (.46f * k), .034f * k, zinc, 24);
        a.tube(foot, tip, .016f * k, bright, 20);
        for (int i = 0; i < 38; i++) {
            Vec3 c = foot + u * ((.47f + .011f * i) * k);
            if (length(c - foot) < length(tip - foot) - .05f) a.tube(c, c + u * .005f, .0195f * k, bright, 14);
        }
        a.box(tip, {.07f * k, .07f * k, .07f * k}, zinc, .006f);
        a.tube(foot - u * (.26f * k), foot - u * (.18f * k), .022f, dark, 12);
        // Azimuth screw spans the split collar.
        for (float s : sides) a.box({s * .19f * k, -.12f * k, -.3f * k}, {.05f, .1f, .06f}, zinc, .005f);
        a.tube({-.34f * k, -.15f * k, -.3f * k}, {.34f * k, -.15f * k, -.3f * k}, .013f, bright, 16);
        for (float s : {-.27f, -.13f, .13f, .27f}) a.tube({s * k - .012f, -.15f * k, -.3f * k}, {s * k + .012f, -.15f * k, -.3f * k}, .024f, zinc, 6);
        a.box({.17f * k, .06f * k, -.2f * k}, {.012f, .1f, .14f}, yellow, .002f);
    }

    void feed() {
        // The phase centre sits at the paraboloid focus, below the clear beam.
        Vec3 phase{0, -cy, focus - depth(0, cy)}, aim = normalize(surface(.04f, -kHalfPi) - phase);
        Vec3 root = surface(.97f, -kHalfPi, -.07f * k) - Y * (.03f * k), end = phase - aim * (.36f * k) - Y * (.07f * k);
        auto a = shop("Feed boom", arm, beam);
        a.beam(root, end, .09f * k, .1f * k, zinc, .008f);
        a.box(root + Y * (.05f * k), {.3f * k, .1f * k, .02f}, zinc, .003f);
        a.beam(root, (surface(.56f, kPi * 1.25f, -.03f) + surface(.56f, kPi * 1.75f, -.03f)) * .5f - Z * (.15f * k), .07f * k, .08f * k, zinc, .006f);
        for (float s : sides) {
            Vec3 lug = surface(.93f, -kHalfPi + s * 1.2f, .004f);
            Vec3 join = lerp(root, end, .9f) + X * (s * .05f * k);
            a.tube(lug, join, .014f * k, zinc, 14);
            a.box(lug, {.05f, .05f, .03f}, zinc, .005f);
            bolt(arm, beam, join, X * s, 1.2f);
        }
        auto f = shop("Feed package", radio, beam * facing(phase, aim));
        f.drum(-.21f * k, 0, .034f * k, .085f * k, horn, 40);
        for (int i = 0; i < 5; i++) f.drum((-.17f + .035f * i) * k, (-.162f + .035f * i) * k, (.05f + .0085f * i) * k, (.05f + .0085f * i) * k, horn, 40);
        f.drum(0, .008f, .092f * k, .092f * k, horn, 40);
        f.drum(.008f, .012f, .08f * k, .078f * k, window, 40);
        f.drum(-.3f * k, -.21f * k, .034f * k, .034f * k, cast, 28);
        f.box({0, 0, -.33f * k}, {.085f * k, .085f * k, .1f * k}, cast, .006f);
        for (float z : {-.215f, -.28f}) f.drum(z * k - .004f, z * k + .004f, .05f * k, .05f * k, bright, 28);
        // Receive arm with reject filter and LNB, square to the transmit path.
        f.beam({.04f * k, 0, -.33f * k}, {.22f * k, 0, -.33f * k}, .044f * k, .03f * k, cast, .004f);
        f.box({.29f * k, 0, -.33f * k}, {.14f * k, .07f * k, .06f * k}, cast, .01f);
        f.tube({.36f * k, 0, -.33f * k}, {.39f * k, 0, -.33f * k}, .008f, bright, 10);

        // Finned BUC underslung on the boom.
        Vec3 along = normalize(end - root), down = normalize(cross(X, along));
        if (down.y > 0) down = down * -1.f;
        auto b = shop("BUC", radio, beam * Mat4::from_basis(cross(along, down), along, down, lerp(root, end, .73f) + down * (.17f * k)));
        b.box({}, {.2f * k, .4f * k, .13f * k}, cast, .008f);
        for (int i = 0; i < 15; i++) {
            float x = (-.091f + .013f * i) * k;
            b.box({x, 0, .088f * k}, {.0035f, .39f * k, .05f * k}, cast);
        }
        for (float s : sides) b.box({s * .105f * k, 0, -.05f * k}, {.022f, .3f * k, .022f}, bright, .003f);
        b.box({.02f, .13f * k, -.0f}, {.206f * k, .1f, .06f}, window, .002f);
        // Rigid waveguide jumper back to the orthomode transducer.
        Vec3 w0 = b.frame.transform_point({0, .2f * k, 0}), w1 = f.frame.transform_point({0, 0, -.38f * k});
        auto g = shop("Waveguide jumper", cable);
        Vec3 bend = lerp(w0, w1, .5f) - Z * (.05f * k);
        g.beam(w0, bend, .04f * k, .022f * k, copper, .003f);
        g.beam(bend, w1, .04f * k, .022f * k, copper, .003f);
        for (Vec3 q : {w0, w1}) g.box(q, {.055f * k, .055f * k, .055f * k}, bright, .005f);

        auto world = [&](Vec3 p) { return beam.transform_point(p); };
        Vec3 lnb = f.frame.transform_point({.39f * k, 0, -.33f * k}), buc = b.frame.transform_point({0, -.21f * k, 0});
        Vec3 heel = world(root - Z * .05f), knee = mount.transform_point({0, -.02f, -.45f * k}), foot{.1f, .08f, top + .06f};
        for (int i = 0; i < 3; i++) {
            Vec3 o = X * (.018f * (i - 1)), s = i ? buc + o : lnb;
            Vec3 midway = world(lerp(root, end, .4f) - Y * .07f) + o;
            std::vector<Vec3> run{s, s - Z * .09f, lerp(s, midway, .6f) - Z * .05f, midway, heel + o - Z * .03f,
                                  lerp(heel, knee, .5f) - Z * (.15f + .03f * i) + o, knee + o * 2 + radial(az) * .1f, lerp(knee, foot, .5f) + o + radial(az) * .1f, foot + o};
            coax.add_strand(run, std::vector<float>(run.size(), i == 2 ? .0055f : .0075f), .1f * i);
        }
        // Drip-looped feeders then lie in the tray to the roof penetration.
        for (int i = 0; i < 3; i++) {
            float y = -.05f + .035f * i;
            std::vector<Vec3> run{foot + X * (.018f * (i - 1)), {.35f, .05f + y, top + .02f}, {.9f, y, top + .012f}, {half - .1f, y, trayZ + .02f},
                                  {half + .4f, y, trayZ + .012f}, {pad - .5f, y, trayZ + .012f}, {pad - .36f, y * .7f, trayZ + .1f}, {pad - .34f, y * .4f, roof + .1f}};
            coax.add_strand(run, std::vector<float>(run.size(), i == 2 ? .0055f : .0075f), .15f * i);
        }
    }
    float trayZ = top + .33f;

    void routing() {
        auto t = shop("Cable tray", tray);
        float x0 = half - .62f, x1 = pad - .48f;
        for (float s : sides) t.beam({x0, s * .1f, trayZ + .02f}, {x1, s * .1f, trayZ + .02f}, .012f, .065f, zinc);
        for (float x = x0 + .06f; x < x1; x += .15f) t.beam({x, -.1f, trayZ}, {x, .1f, trayZ}, .022f, .012f, zinc);
        for (float x : {half + .14f, x1 - .1f}) {
            t.box({x, 0, roof + .05f}, {.14f, .4f, .09f}, rubber, .01f);
            for (float s : sides) t.tube({x, s * .13f, roof + .09f}, {x, s * .13f, trayZ + .05f}, .008f, zinc);
            t.beam({x, -.16f, trayZ - .02f}, {x, .16f, trayZ - .02f}, .04f, .024f, zinc);
        }
        // Flashed pitch pocket and weatherhead.
        auto p = t.local(at({pad - .34f, 0, 0}));
        p.box({0, 0, roof + .004f}, {.44f, .44f, .008f}, tpoLap, .003f);
        p.box({0, 0, roof + .05f}, {.24f, .24f, .1f}, edge, .006f);
        p.box({0, 0, roof + .1f}, {.21f, .21f, .008f}, rubber);
        p.drum(roof + .1f, trayZ - .02f, .042f, .042f, zinc, 20);

        // Arrestor enclosure and ground bar on the sled corner.
        auto a = shop("Arrestor mast", rod);
        Vec3 c{-half + .235f, -half + .235f, 0};
        c.x += .3f, c.y += .3f;
        float high = std::max(3.55f * k, mast + 1.9f * k);
        a.box(c + Z * (roof + .035f), {.34f, .34f, .02f}, zinc, .003f);
        a.tube(c + Z * roof, c + Z * (high - .8f), .024f, zinc, 20);
        a.tube(c + Z * (high - .85f), c + Z * high, .008f, copper, 12);
        a.local(at(c + Z * high)).drum(0, .06f, .008f, .0006f, copper, 12);
        a.local(at(c + Z * (high - .87f))).drum(0, .05f, .03f, .016f, bright, 16);
        for (int i = 0; i < 3; i++) {
            Vec3 d = radial(kPi * .25f + kTwoPi * i / 3) * .42f;
            a.tube(c + d + Z * (roof + .05f), c + Z * (roof + .9f), .012f, zinc, 12);
            a.box(c + d + Z * (roof + .035f), {.12f, .12f, .05f}, i ? zinc : rubber, .004f);
        }
        a.box(c + Vec3{.07f, 0, 1.12f}, {.1f, .2f, .28f}, edge, .008f);
        for (int i = 0; i < 3; i++) a.tube(c + Vec3{.08f, -.06f + .06f * i, .93f}, c + Vec3{.08f, -.06f + .06f * i, .99f}, .011f, bright, 12);
        a.box(c + Vec3{.05f, 0, .62f}, {.012f, .26f, .05f}, copper, .002f);
        CurveSet earth;
        earth.name = "Bonding conductor";
        earth.type = CurveSet::CurveType::RoundBSpline;
        earth.material = copper;
        earth.part = rod;
        earth.add_strand({c + Vec3{.06f, .1f, .62f}, c + Vec3{.12f, .16f, .3f}, c + Vec3{.3f, .3f, roof + .03f}, {-.6f, -.45f, roof + .02f}, {-.2f, -.16f, top + .02f}, {-.09f, -.04f, top + .2f}},
                         std::vector<float>(6, .0045f));
        earth.add_strand({c + Vec3{.06f, -.1f, .62f}, c + Vec3{.02f, -.16f, .25f}, c + Vec3{-.1f, -.5f, roof + .02f}, {c.x - .2f, -pad + .4f, roof + .012f}, {c.x - .2f, -pad - .02f, roof + .03f}},
                         std::vector<float>(5, .0045f));
        asset.curves.push_back(std::move(earth));
        // Equipment tag on the mast.
        a.local(mount).box({0, .125f * k, -.62f * k}, {.11f, .006f, .15f}, yellow, .001f);
    }

    void surroundings() {
        CutoutVolume deck;
        deck.half_extents = {pad + .3f, pad + .3f, 1};
        deck.surface_material = mat_id(B::AsphaltWeathered);
        deck.blend_width = .4f;
        asset.cutouts.push_back(deck);
        auto& h = asset.terrain_hint;
        // Dark bituminous roofing continues beyond the white terminal section.
        h.ground_material = h.accent_material = mat_id(B::AsphaltWeathered);
        h.slope_deg = 0;
        h.relief_amplitude = .015f;
        h.patch_radius = 14;
        h.accent_radius = 5;
        h.scatter_grass = false;
        h.preferred_camera_dist = 7.5f * k;
        h.preferred_target_z = 1.5f * k;
        std::array<InstanceGroup, 5> stones;
        for (int i = 0; i < 5; i++) {
            RockOptions o;
            o.part = grit;
            o.subdivisions = 2;
            o.fracture_planes = 3;
            o.fracture_strength = .12f;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            Prototype p;
            p.name = "River gravel";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("gravel", i), Vec3(1), o));
            stones[i] = repeated(std::move(p));
        }
        for (int i = 0; i < 9000; i++) {
            Rng r(seed.child("ballast", i));
            float s = r.range(-pad - .3f, pad + .3f), out = std::abs(r.normal(0, .2f));
            int side = r.range_int(0, 3);
            float size = r.range(.008f, .021f), yaw = r.uniform() * kTwoPi, flat = r.range(.5f, .8f), tone = r.range(.55f, 1.15f);
            int kind = r.range_int(0, 4);
            Vec3 p = Mat4::rotation_z(kHalfPi * side).transform_point({s, pad + .06f + out, size * .3f});
            InstanceState st;
            st.tint_scale = Vec3(tone);
            stones[kind].add(at(p) * Mat4::rotation_z(yaw) * Mat4::scale({size, size * .8f, size * flat}), st);
        }
        for (auto& g : stones) place(std::move(g));
    }

    void build() {
        coax.name = "Feeder coax";
        coax.type = CurveSet::CurveType::RoundBSpline;
        coax.material = dark;
        coax.part = cable;
        roofing();
        ballast();
        reflector();
        positioner();
        feed();
        routing();
        surroundings();
        place(std::move(fixings));
        asset.curves.push_back(std::move(coax));
        seal();
        asset.estimated_mass_kg = 560 * k * k + 16.5 * 78;
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "vsat_rooftop_dish_assembly";
    out.category = "structure.telecom";
    RooftopTerminal terminal{out, seed, env, params};
    terminal.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("vsat_rooftop_dish_assembly", "structure.telecom",
                    "2.4 m offset VSAT terminal on a block-ballasted non-penetrating roof sled",
                    generate)
