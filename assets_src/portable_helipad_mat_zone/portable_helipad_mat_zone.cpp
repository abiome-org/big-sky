#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Points = std::vector<Vec3>;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
constexpr Vec4 kSoil{.094f, .064f, .038f, .149f};

Mat4 at(float x, float y, float z) {
    return Mat4::translation({x, y, z});
}
Vec4 mix(Vec4 a, Vec4 b, float t) {
    return a * (1 - t) + b * t;
}

// The surface faces dP/du x dP/dv.
template <class F> Mesh grid(int nx, int ny, MaterialId id, PartId part, F point) {
    Mesh m;
    m.default_material = id;
    m.default_part = part;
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

// Catmull-Rom through the points, t in [0, 1].
Vec3 along(const Points &p, float t) {
    int n = int(p.size()) - 1;
    float s = clampf(t, 0, 1) * n;
    int i = std::min(int(s), n - 1);
    float f = s - i;
    Vec3 b = p[i], c = p[i + 1];
    Vec3 a = i ? p[i - 1] : b * 2 - c, d = i + 2 <= n ? p[i + 2] : c * 2 - b;
    return (b * 2 + (c - a) * f + (a * 2 - b * 5 + c * 4 - d) * (f * f) + (b * 3 - a - c * 3 + d) * (f * f * f)) * .5f;
}

struct Frame {
    Mesh &m;
    PartId part;
    Mat4 xf{};
    Frame as(PartId id) const { return {m, id, xf}; }
    Frame local(Mat4 t) const { return {m, part, xf * t}; }
    Frame offset(float x, float y, float z) const { return local(at(x, y, z)); }

    void add(const Mesh &s, float tint = 0) const { geom_ops::append_mesh(m, s, xf, tint); }
    template <class F> void sheet(int nx, int ny, MaterialId id, F point, float tint = 0) const {
        add(grid(nx, ny, id, part, point), tint);
    }
    void box(Vec3 p, Vec3 size, MaterialId id, float bevel = .004f, float tint = 0) const {
        local(Mat4::translation(p)).add(geom_ops::make_beveled_box(size * .5f, bevel, id, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, MaterialId id, int n = 10, float tint = 0, float taper = 1) const {
        Basis f = Basis::from_normal(b - a);
        local(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r, r * taper, length(b - a), n, 1, id, part), tint);
    }
    // Rectangular section, width horizontal and height in the vertical plane of the member.
    void beam(Vec3 a, Vec3 b, float w, float h, MaterialId id, float bevel = .003f, float tint = 0) const {
        Vec3 x = normalize(b - a), y = std::abs(x.z) > .999f ? Y : normalize(cross(Z, x));
        local(Mat4::from_basis(x, y, cross(x, y), (a + b) * .5f))
            .box({}, {length(b - a), w, h}, id, bevel, tint);
    }
    // Profile knots are {radius, height}, walked up the outside and in over the top.
    void lathe(const std::vector<Vec2> &p, MaterialId id, int n = 32, bool smooth = false, float tint = 0) const {
        int spans = int(p.size()) - 1;
        auto ring = [&](float u, float s) {
            int i = std::min(int(s), spans - 1);
            float r = lerpf(p[i].x, p[i + 1].x, s - i), z = lerpf(p[i].y, p[i + 1].y, s - i);
            return Vec3{r * std::cos(u * kTwoPi), r * std::sin(u * kTwoPi), z};
        };
        if (smooth) return sheet(n, spans, id, [&](float u, float v, SurfaceAttrs &) { return ring(u, v * spans); }, tint);
        for (int i = 0; i < spans; i++)
            sheet(n, 1, id, [&](float u, float v, SurfaceAttrs &) { return ring(u, i + v); }, tint);
    }
    // Swept round section with a rotation-minimizing frame. Radius may vary along the run.
    template <class R> void hose(const Points &path, int sides, int rings, MaterialId id, R radius, float tint = 0) const {
        Vec3 axis{};
        sheet(sides, rings, id, [&](float u, float v, SurfaceAttrs &) {
            Vec3 dir = normalize(along(path, std::min(1.f, v + .002f)) - along(path, std::max(0.f, v - .002f)));
            if (!u) axis = v == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            return along(path, v) + (axis * std::cos(u * kTwoPi) + cross(dir, axis) * std::sin(u * kTwoPi)) * radius(v);
        }, tint);
    }
    void pipe(const Points &path, float r, MaterialId id, int sides = 8, int rings = 24, float tint = 0) const {
        hose(path, sides, rings, id, [=](float) { return r; }, tint);
    }
};

struct Finish {
    float metal = 0, coat = 0;
    D detail = D::LimeMortar;
    float scale = 24, bump = .05f;
};

struct Site {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.55f * env.weathering + .45f * env.age), wet = saturate(env.moisture);
    Vec3 phase = Rng(seed.child("phase")).unit_sphere() * 23;

    Site(AssetGeometry &a, Seed s, const EnvState &e, const AssetParams &p) : asset(a), seed(s), env(e), params(p) {
        asset.meshes.reserve(64); // Frames keep references into this vector.
    }
    PartId part(const char *label, const char *semantic) { return asset.register_part(label, semantic); }
    Frame group(const char *name, PartId id, Mat4 xf = {}) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, id, xf};
    }
    MaterialId finish(const char *name, Vec3 rgb, float nir, float rough, Finish f = {}) {
        auto m = asset.custom_materials.get(mat_id(f.metal > .3f ? B::GalvanizedSteel : B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.micro_detail = f.detail;
        m.bump_scale = f.scale;
        m.bump_strength = f.bump;
        m.roughness = rough;
        m.roughness_variation = .08f;
        m.metallic = f.metal;
        m.coat_weight = f.coat;
        m.moisture_darkening = .16f;
        m.weathering_tint = lerp(rgb, {.17f, .125f, .08f}, .62f);
        m.thermal_emissivity = f.metal > .3f ? .35f : .92f;
        m.density_kg_m3 = f.metal > .3f ? 2700 : 1200;
        return asset.custom_materials.register_material(m);
    }
    size_t repeat(Prototype p) {
        auto &g = asset.instances.emplace_back();
        g.prototype_index = asset.add_prototype(std::move(p));
        return asset.instances.size() - 1;
    }
    // Graded surface laid over the flattened pad. The color returns to the surrounding
    // soil and the skirt dives below it, so the edge has no visible seam.
    template <class F> void ground(PartId id, Vec2 half, float cell, float feather, F surface) {
        auto m = asset.custom_materials.get(mat_id(B::SierraSoil));
        m.name = "graded_ground";
        m.bump_scale = 34;
        MaterialId soil = asset.custom_materials.register_material(m);
        std::vector<Vec4> color;
        auto g = grid(int(2 * half.x / cell), int(2 * half.y / cell), soil, id, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{(2 * u - 1) * half.x, (2 * v - 1) * half.y, 0};
            float edge = std::min(half.x - std::abs(p.x), half.y - std::abs(p.y));
            float reach = edge + 1.2f * fbm(phase + p * .7f, 4) * smoothstep(0, .9f, edge);
            float in = smoothstep(0, .9f, reach);
            Vec4 tone = kSoil;
            surface(p, a, tone);
            p.z = lerpf(-.05f, -.003f, smoothstep(0, .35f, edge)) + (p.z + .015f) * in;
            color.push_back(mix(kSoil, tone, smoothstep(.55f, .55f + feather, reach)));
            return p;
        });
        g.name = "Graded ground";
        g.vertex_albedo = std::move(color);
        asset.meshes.push_back(std::move(g));
    }
    template <class F> void stones(PartId id, Vec2 half, int count, float largest, F height) {
        std::array<size_t, 5> kinds;
        for (int i = 0; i < 5; i++) {
            Prototype p;
            p.name = "Loose stone";
            RockOptions o;
            o.subdivisions = 1;
            o.part = id;
            o.material = mat_id(i % 2 ? B::GravelRoad : B::SierraGranite);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone shape", i), Vec3(1), o));
            kinds[i] = repeat(std::move(p));
        }
        for (int i = 0; i < count; i++) {
            Rng r(seed.child("stone", i));
            float x = r.range(-half.x, half.x), y = r.range(-half.y, half.y);
            float size = .006f + largest * std::pow(r.uniform(), 3.5f), yaw = r.range(0, kTwoPi);
            float sy = size * r.range(.55f, .95f), sz = size * r.range(.4f, .7f);
            float shade = r.range(.45f, 1.1f);
            float z = height(x, y);
            if (z < -.5f) continue;
            InstanceState st;
            st.tint_scale = Vec3{1, .93f, .84f} * shade;
            st.nir_scale = shade;
            asset.instances[kinds[r.range_int(0, 4)]].add(at(x, y, z + sz * .25f) * Mat4::rotation_z(yaw) *
                                                              Mat4::scale({size, sy, sz}), st);
        }
    }
    void finalize(float mass, Vec2 pad) {
        CutoutVolume cut;
        cut.half_extents = {pad.x, pad.y, 1};
        cut.blend_width = 3.5f;
        asset.cutouts.push_back(cut);
        // Hold raw terrain below the graded surface so its ruts and hollows stay open.
        cut.kind = CutoutVolume::Kind::ChannelTrough;
        cut.half_extents = {pad.x - 1, pad.y - 1, 1};
        cut.target_z = -.16f;
        cut.blend_width = .5f;
        asset.cutouts.push_back(cut);
        asset.estimated_mass_kg = mass;
        geom_ops::populate_surface_attrs(asset);
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Helipad : Site {
    using Site::Site;
    static constexpr float plank = 3.658f, course = .61f, gap = .007f, ramp = .34f;
    static constexpr float bed = .022f, deck = bed + .038f;
    static constexpr int rows = 24;
    static constexpr float edge = rows * course; // 14.64 m, four planks or twenty-four courses

    struct Rect {
        float x0, x1, y0, y1;
        float z, cx, pitch; // settled plane of the plank top
    };
    std::vector<Rect> planks;

    PartId mat = part("Aluminum mat planks", "helipad.mat");
    PartId ramps = part("Edge ramps", "helipad.ramp");
    PartId marking = part("Touchdown markings", "helipad.marking");
    PartId wearmark = part("Skid scuffs and chips", "helipad.wear");
    PartId anchor = part("Ground anchors", "helipad.anchor");
    PartId light = part("Solar perimeter lights", "helipad.light");
    PartId extinguisher = part("Wheeled fire extinguisher", "equipment.fire_extinguisher");
    PartId sock = part("Windsock", "equipment.windsock");
    PartId spare = part("Spare matting", "equipment.mat_bundle");
    PartId earth = part("Leveled earth", "ground.soil");
    PartId rock = part("Loose stone", "ground.gravel");

    MaterialId grit = finish("nonskid_coating", {.088f, .094f, .083f}, .125f, .84f, {.scale = 105, .bump = .3f});
    MaterialId alloy = finish("extruded_aluminum", {.43f, .435f, .43f}, .46f, .44f, {.metal = .72f, .detail = D::CorrugatedMetal, .scale = 30, .bump = .05f});
    MaterialId rubbed = finish("rubbed_aluminum", {.36f, .362f, .355f}, .4f, .5f, {.metal = .55f, .scale = 60});
    MaterialId yellow = finish("marking_yellow", {.63f, .375f, .018f}, .6f, .66f, {.scale = 70, .bump = .22f});
    MaterialId white = finish("marking_white", {.66f, .66f, .62f}, .64f, .66f, {.scale = 70, .bump = .22f});
    MaterialId rubber = finish("skid_rubber", {.05f, .05f, .047f}, .07f, .85f);
    MaterialId black = finish("satin_black", {.015f, .015f, .016f}, .03f, .5f);
    MaterialId steel = finish("bright_steel", {.44f, .44f, .43f}, .48f, .36f, {.metal = .85f});
    MaterialId red = finish("extinguisher_red", {.42f, .014f, .011f}, .46f, .3f, {.coat = .55f});
    MaterialId strap = finish("ratchet_webbing", {.6f, .14f, .012f}, .58f, .8f);
    MaterialId orange = finish("windsock_nylon", {.68f, .135f, .01f}, .64f, .7f, {.scale = 90});
    MaterialId bright = finish("windsock_white", {.64f, .63f, .59f}, .64f, .72f, {.scale = 90});
    MaterialId green = finish("green_lens", {.012f, .33f, .085f}, .3f, .12f, {.coat = .8f});
    MaterialId amber = finish("amber_lens", {.68f, .24f, .006f}, .5f, .12f, {.coat = .8f});
    MaterialId cell = finish("solar_cell", {.012f, .017f, .045f}, .06f, .16f, {.coat = .7f});
    MaterialId timber = mat_id(B::WeatheredTimber);

    // Raised non-skid top with a narrow machined arris. Extra stations keep the
    // shading of the arris from bleeding into the field.
    void lay(Frame f, float length, float depth, float tint, Vec3 world) {
        constexpr float bevel = .006f;
        auto station = [&](float t, int n, float size) {
            int i = int(t * n + .5f);
            if (i <= 0) return 0.f;
            if (i >= n) return size;
            if (i == 1) return bevel;
            if (i == n - 1) return size - bevel;
            return lerpf(bevel * 2.2f, size - bevel * 2.2f, float(i - 2) / (n - 4));
        };
        int nx = std::max(8, int(length / .14f)) + 4, ny = 9;
        f.sheet(nx, ny, grit, [&](float u, float v, SurfaceAttrs &a) {
            Vec3 p{station(u, nx, length) - length * .5f, station(v, ny, depth) - depth * .5f, 0};
            bool rim = u == 0 || v == 0 || u == 1 || v == 1;
            Vec3 w = world + p;
            // Rotor wash leaves dust in the lee and along the outer courses.
            float out = std::max(std::abs(w.x), std::abs(w.y)) / edge;
            float dust = fbm(phase + w * .42f, 4) + .5f * gradient_noise(phase + Vec3{w.x * .8f, w.y * 5, 3});
            a.wear = saturate(wear * (.42f + .85f * dust + .7f * std::pow(2 * out, 7.f)));
            a.color_jitter = tint + .35f * gradient_noise(phase + w * 2.6f);
            a.moisture = wet * smoothstep(.1f, .5f, gradient_noise(phase + w * .35f)) * .5f;
            p.z = rim ? .033f : .038f;
            return p;
        });
        f.box({0, 0, .0165f}, {length, depth, .033f}, alloy, 0, tint);
        // Hinge rail and end lock stay bare where the coating stops.
        f.box({0, depth * .5f - .007f, .0362f}, {length - .01f, .009f, .004f}, alloy, 0);
        f.box({length * .5f - .011f, 0, .0362f}, {.014f, depth - .02f, .004f}, alloy, 0);
        for (float s : {-.17f, .17f}) f.box({0, s * depth, .0378f}, {length - .06f, .0035f, .0016f}, rubbed, 0);
    }
    void deckwork() {
        Frame f = group("Matting", mat);
        for (int j = 0; j < rows; j++) {
            float y = (j + .5f) * course - edge * .5f;
            float x = -edge * .5f;
            bool shifted = j & 1;
            for (int i = 0; i < 4 + shifted; i++) {
                float len = shifted && (i == 0 || i == 4) ? plank * .5f : plank;
                Rng r(seed.child("plank", j * 8 + i));
                float dz = r.range(-.0012f, .0012f), tilt = r.range(-.0011f, .0011f), tint = r.range(-.55f, .55f);
                if (r.chance(.07f)) tint = .95f; // replacement planks have not weathered in
                Vec3 c{x + len * .5f, y, bed + dz};
                lay(f.local(Mat4::translation(c) * Mat4::rotation_y(tilt)), len - gap, course - gap, tint, c);
                planks.push_back({x + gap * .5f + .004f, x + len - gap * .5f - .004f, y - (course - gap) * .5f + .004f, y + (course - gap) * .5f - .012f,
                                  c.z + .038f, c.x, std::tan(tilt)});
                x += len;
            }
        }
    }

    // Paint sits on the planks only, so every marking breaks at the joints.
    static std::vector<Vec2> clip(std::vector<Vec2> poly, const Rect &r) {
        auto cut = [&](auto dist) {
            std::vector<Vec2> out;
            for (size_t i = 0; i < poly.size(); i++) {
                Vec2 a = poly[i], b = poly[(i + 1) % poly.size()];
                float da = dist(a), db = dist(b);
                if (da >= 0) out.push_back(a);
                if ((da < 0) != (db < 0)) out.push_back(a + (b - a) * (da / (da - db)));
            }
            poly = std::move(out);
        };
        cut([&](Vec2 p) { return p.x - r.x0; });
        cut([&](Vec2 p) { return r.x1 - p.x; });
        cut([&](Vec2 p) { return p.y - r.y0; });
        cut([&](Vec2 p) { return r.y1 - p.y; });
        return poly;
    }
    void paint(Mesh &m, const std::vector<Vec2> &shape, MaterialId id, float lift) {
        for (size_t k = 0; k < planks.size(); k++) {
            auto poly = clip(shape, planks[k]);
            if (poly.size() < 3) continue;
            uint32_t base = m.positions.size();
            for (Vec2 p : poly) {
                m.positions.push_back({p.x, p.y, planks[k].z - planks[k].pitch * (p.x - planks[k].cx) + lift});
                m.normals.push_back(Z);
                m.uvs.push_back(p);
                SurfaceAttrs a;
                a.color_jitter = .5f * hash_float(uint32_t(k)) - .3f;
                a.wear = saturate(wear * (.55f + .9f * fbm(phase + Vec3{p.x, p.y, 0} * .9f, 3)));
                m.attrs.push_back(a);
            }
            for (uint32_t i = 2; i < poly.size(); i++) {
                m.indices.insert(m.indices.end(), {base, base + i - 1, base + i});
                m.face_materials.push_back(id);
                m.face_parts.push_back(marking);
            }
        }
    }
    void markings() {
        Mesh &m = group("Pad markings", marking).m;
        auto rect = [&](float x0, float x1, float y0, float y1, MaterialId id) {
            // Cells short enough to carry the wear field across long strokes.
            int nx = std::max(1, int((x1 - x0) / .4f)), ny = std::max(1, int((y1 - y0) / .4f));
            for (int j = 0; j < ny; j++)
                for (int i = 0; i < nx; i++) {
                    float a = lerpf(x0, x1, float(i) / nx), b = lerpf(x0, x1, float(i + 1) / nx);
                    float c = lerpf(y0, y1, float(j) / ny), d = lerpf(y0, y1, float(j + 1) / ny);
                    paint(m, {{a, c}, {b, c}, {b, d}, {a, d}}, id, .0009f);
                }
        };
        constexpr float e = edge * .5f - .2f, w = .32f;
        rect(-e, e, e - w, e, yellow);
        rect(-e, e, -e, w - e, yellow);
        rect(-e, w - e, w - e, e - w, yellow);
        rect(e - w, e, w - e, e - w, yellow);
        constexpr int n = 128;
        float r1 = clampf(params.get_float("circle_radius", 4.6f), 3, 6), r0 = r1 - .34f;
        for (int i = 0; i < n; i++) {
            float a = i * kTwoPi / n, b = (i + 1) * kTwoPi / n;
            auto on = [](float r, float t) { return Vec2{r * std::cos(t), r * std::sin(t)}; };
            paint(m, {on(r0, a), on(r1, a), on(r1, b), on(r0, b)}, yellow, .0009f);
        }
        MaterialId letter = params.get_string("letter_color", "white") == "yellow" ? yellow : white;
        rect(-1.38f, -.8f, -1.9f, 1.9f, letter);
        rect(.8f, 1.38f, -1.9f, 1.9f, letter);
        rect(-.8f, .8f, -.29f, .29f, letter);
        geom_ops::compute_tangents(m);
    }

    void scuffs() {
        Mesh &m = group("Traffic wear", wearmark).m;
        auto patch = [&](Rng &r, Vec2 c, float len, float wide, float angle, int n, float rough, MaterialId id, float lift) {
            std::vector<Vec2> poly;
            for (int i = 0; i < n; i++) {
                float a = i * kTwoPi / n, k = r.range(1 - rough, 1 + .25f * rough);
                Vec2 q{len * k * std::cos(a), wide * k * std::sin(a)};
                poly.push_back(c + Vec2{q.x * std::cos(angle) - q.y * std::sin(angle), q.x * std::sin(angle) + q.y * std::cos(angle)});
            }
            paint(m, poly, id, lift);
        };
        int chips = int(1300 * wear);
        for (int i = 0; i < chips; i++) {
            Rng r(seed.child("chip", i));
            Vec2 d = r.disk();
            bool rim = r.chance(.4f);
            Vec2 c = d * 5.2f;
            if (rim) {
                float along = r.range(-6.9f, 6.9f), side = r.chance(.5f) ? 1 : -1, across = side * r.range(6.75f, 7.15f);
                c = r.chance(.5f) ? Vec2{along, across} : Vec2{across, along};
            }
            float size = .007f + .04f * std::pow(r.uniform(), 3.f), stretch = r.range(.4f, 1.f), turn = r.range(0, kPi);
            patch(r, c, size, size * stretch, turn, 7, .45f, r.chance(.3f) ? rubbed : grit, .0014f);
        }
        // Paired skids drag short parallel streaks near the touchdown point.
        for (int i = 0; i < 26; i++) {
            Rng r(seed.child("skid", i));
            Vec2 d = r.disk() * 3.1f;
            float turn = kHalfPi + r.normal(0, .16f), len = r.range(.1f, .42f), wide = r.range(.008f, .026f);
            MaterialId id = r.chance(.55f) ? rubber : rubbed;
            Vec2 side{-std::sin(turn), std::cos(turn)};
            for (float s : {-1.1f, 1.1f})
                for (int k = 0; k < 2; k++) {
                    float off = r.range(-.05f, .05f), slip = r.range(-.2f, .2f);
                    patch(r, d + side * (s + off) + Vec2{std::cos(turn), std::sin(turn)} * slip, len, wide, turn, 12, .12f, id, .0019f);
                }
        }
        geom_ops::compute_tangents(m);
    }

    void border() {
        Frame f = group("Ramp sections", ramps);
        constexpr float half = edge * .5f, piece = plank * .5f;
        for (int s = 0; s < 4; s++) {
            Frame side = f.local(Mat4::rotation_z(s * kHalfPi));
            for (int i = 0; i < 8; i++) {
                float x = -half + (i + .5f) * piece;
                Rng r(seed.child("ramp", s * 8 + i));
                float tint = r.range(-.4f, .3f), settle = r.range(-.004f, .002f);
                // Serrated tread: alternating risers across the slope.
                constexpr int teeth = 9;
                side.sheet(1, teeth * 2, alloy, [&](float u, float v, SurfaceAttrs &a) {
                    int k = int(v * teeth * 2 + .5f);
                    float t = 1 - k / float(teeth * 2);
                    a.wear = wear * t;
                    return Vec3{x + (.5f - u) * (piece - .012f), half + .008f + ramp * t, lerpf(deck - .002f, .006f + settle, t) + (k & 1 ? .0045f : 0)};
                }, tint);
                side.box({x, half + .012f, .03f}, {piece - .014f, .01f, .05f}, alloy, .001f, tint);
                for (float e : {-.32f, .32f}) {
                    Vec3 p{x + e * piece * 1.55f, half + ramp * .72f, .03f};
                    side.as(anchor).box(p, {.1f, .075f, .009f}, steel, .003f);
                    side.as(anchor).rod(p + Vec3{0, 0, -.35f}, p + Vec3{0, .012f, .042f}, .0125f, steel, 8);
                    side.as(anchor).rod(p + Vec3{0, .012f, .036f}, p + Vec3{0, .013f, .048f}, .026f, mat_id(B::RustedSteel), 10);
                }
            }
            // Quarter-round corner casting.
            side.sheet(10, 6, alloy, [&](float u, float v, SurfaceAttrs &) {
                float a = kHalfPi * (1 - u), r = ramp * (1 - v);
                return Vec3{half + .004f + r * std::cos(a), half + .004f + r * std::sin(a), lerpf(.006f, deck - .002f, v)};
            });
            // Screw anchor and ratchet strap pulling the corner outward.
            Frame c = f.as(anchor).local(Mat4::rotation_z(s * kHalfPi) * at(half, half, 0) * Mat4::rotation_z(kPi * .25f));
            c.box({-.06f, 0, deck + .008f}, {.24f, .16f, .012f}, steel, .004f);
            for (float y : {-.05f, .05f}) c.rod({-.12f, y, deck}, {-.12f, y, deck + .026f}, .015f, steel, 6);
            c.beam({.04f, 0, deck + .02f}, {.98f, 0, .07f}, .05f, .005f, strap, .001f);
            c.box({.45f, 0, deck + .015f}, {.15f, .075f, .045f}, steel, .008f);
            c.beam({.36f, 0, deck + .045f}, {.55f, 0, deck + .06f}, .045f, .018f, black);
            c.rod({1.12f, 0, -.5f}, {.99f, 0, .13f}, .019f, steel, 10);
            c.hose({{.93f, -.035f, .1f}, {.99f, -.05f, .155f}, {1.04f, 0, .17f}, {.99f, .05f, .155f}, {.93f, .035f, .1f}}, 7, 18, steel, [](float) { return .011f; });
        }
    }

    size_t lamp(MaterialId lens, const char *name) {
        Prototype p;
        p.name = name;
        Frame f{p.meshes.emplace_back(), light};
        f.lathe({{.155f, 0}, {.155f, .018f}, {.14f, .028f}, {.118f, .04f}, {.112f, .085f}, {.1f, .1f}, {.062f, .104f}}, yellow, 32);
        f.lathe({{.101f, .099f}, {.098f, .106f}, {.064f, .108f}}, cell, 32);
        for (int i = 0; i < 8; i++) {
            float a = i * kTwoPi / 8;
            f.rod({.064f * std::cos(a), .064f * std::sin(a), .1085f}, {.099f * std::cos(a), .099f * std::sin(a), .107f}, .0013f, steel, 4);
        }
        f.lathe({{.056f, .1f}, {.056f, .14f}, {.05f, .162f}, {.036f, .178f}, {.017f, .187f}, {0, .189f}}, lens, 26, true);
        for (int i = 0; i < 6; i++) f.lathe({{.0565f, .108f + i * .006f}, {.0595f, .111f + i * .006f}, {.0565f, .114f + i * .006f}}, lens, 26);
        for (int i = 0; i < 3; i++) {
            float a = i * kTwoPi / 3;
            f.rod({.137f * std::cos(a), .137f * std::sin(a), -.12f}, {.137f * std::cos(a), .137f * std::sin(a), .036f}, .008f, steel, 6);
        }
        return repeat(std::move(p));
    }
    void lights() {
        size_t go = lamp(green, "Green boundary light"), caution = lamp(amber, "Amber boundary light");
        constexpr float r = edge * .5f + ramp + .22f;
        for (int s = 0; s < 4; s++)
            for (int i = 0; i < 4; i++) {
                Rng k(seed.child("lamp", s * 4 + i));
                float jx = k.range(-.05f, .05f), jy = k.range(-.03f, .03f), yaw = k.range(0, kTwoPi);
                float along = -r + (i + .5f) * r * .5f;
                asset.instances[i & 1 ? caution : go].add(Mat4::rotation_z(s * kHalfPi) * at(along + jx, r + jy, .016f) * Mat4::rotation_z(yaw));
            }
    }

    void wheel(Frame f, float r, float w) {
        // Axle on local Z.
        f.lathe({{r * .7f, -w * .5f}, {r * .93f, -w * .5f}, {r, -w * .3f}, {r, w * .3f}, {r * .93f, w * .5f}, {r * .7f, w * .5f}}, rubber, 30);
        f.lathe({{0, -w * .28f}, {r * .7f, -w * .42f}, {r * .7f, w * .42f}, {r * .22f, w * .2f}, {r * .2f, w * .5f}, {0, w * .5f}}, bright, 24);
    }
    void cart(Mat4 xf) {
        Frame f = group("Wheeled dry chemical unit", extinguisher, xf);
        Frame lean = f.offset(0, 0, .27f).local(Mat4::rotation_x(-.16f));
        lean.lathe({{0, -.03f}, {.12f, -.015f}, {.18f, .04f}, {.2f, .11f}, {.2f, .8f}, {.185f, .88f}, {.13f, .945f}, {.055f, .965f}, {.055f, 1.02f}, {0, 1.02f}}, red, 36, true);
        lean.lathe({{.2015f, .36f}, {.2015f, .64f}}, bright, 36);
        lean.lathe({{.203f, .2f}, {.206f, .21f}, {.206f, .23f}, {.203f, .24f}}, steel, 36);
        lean.offset(.285f, -.03f, 0).lathe({{0, .02f}, {.065f, .04f}, {.07f, .08f}, {.07f, .58f}, {.03f, .66f}, {.03f, .71f}, {0, .71f}}, green, 20, true);
        lean.pipe({{.285f, -.03f, .7f}, {.24f, -.02f, .84f}, {.12f, 0, 1.03f}, {0, 0, 1.03f}}, .009f, steel, 7, 20);
        lean.rod({0, 0, 1.01f}, {0, .1f, 1.06f}, .02f, steel, 10);
        for (float x : {-.24f, .24f}) {
            lean.pipe({{x, -.2f, -.06f}, {x, -.24f, .4f}, {x, -.24f, .95f}, {x, -.34f, 1.2f}}, .016f, red, 9, 24);
            lean.rod({x, -.24f, .15f}, {x * .7f, -.1f, .15f}, .014f, red, 8);
        }
        lean.rod({-.24f, -.34f, 1.2f}, {.24f, -.34f, 1.2f}, .018f, black, 10);
        f.rod({-.37f, -.05f, .23f}, {.37f, -.05f, .23f}, .016f, steel, 10);
        for (float s : {-1.f, 1.f}) wheel(f.offset(s * .36f, -.05f, .23f).local(Mat4::rotation_y(s * kHalfPi)), .23f, .075f);
        f.pipe({{-.12f, .22f, .2f}, {-.12f, .26f, .02f}, {.12f, .26f, .02f}, {.12f, .22f, .2f}}, .014f, red, 8, 20);
        // Fifteen metres of hose hung in loops from the rack.
        Points coil;
        for (int i = 0; i <= 44; i++) {
            float a = i * kTwoPi / 11, r = .175f + .012f * std::sin(i * 1.7f);
            coil.push_back({-.2f - .012f * i / 11.f - .02f * (i % 3), .06f + r * std::cos(a) * .75f, .55f + r * std::sin(a) * 1.35f});
        }
        lean.pipe(coil, .0155f, black, 8, 176);
        lean.rod({-.24f, .2f, .5f}, {-.24f, .28f, .84f}, .022f, black, 10, 0, .6f);
    }

    void windsock(Mat4 xf) {
        Frame f = group("Mast and sock", sock, xf);
        constexpr float top = 4.05f;
        for (int i = 0; i < 3; i++) {
            float a = i * kTwoPi / 3 + .5f;
            Vec3 foot{.62f * std::cos(a), .62f * std::sin(a), .015f};
            f.beam({0, 0, .82f}, foot, .035f, .035f, steel);
            f.beam({0, 0, .2f}, foot * .55f + Z * .1f, .022f, .022f, steel);
            f.box(foot, {.14f, .14f, .012f}, steel, .003f);
            f.rod(foot - Z * .3f, foot + Z * .05f, .01f, steel, 7);
        }
        f.rod({0, 0, .05f}, {0, 0, 2.1f}, .03f, bright, 16);
        f.rod({0, 0, 2.05f}, {0, 0, top}, .022f, bright, 14);
        f.rod({0, 0, 2.02f}, {0, 0, 2.12f}, .037f, black, 14);
        // Wire frame holds the throat open; the tail droops as the wind drops.
        float blow = .55f + .45f * saturate(env.wind_damage), fall = 1.05f * (1 - blow);
        Points spine;
        Vec3 p{.09f, 0, top - .02f};
        for (int i = 0; i <= 10; i++) {
            spine.push_back(p);
            float pitch = fall * smoothstep(0, .6f, i / 10.f);
            p += Vec3{std::cos(pitch), .06f * std::sin(i * .9f), -std::sin(pitch)} * .185f;
        }
        auto section = [&](float v0, float v1, MaterialId id) {
            Points run;
            for (int i = 0; i <= 8; i++) run.push_back(along(spine, lerpf(v0, v1, i / 8.f)));
            f.hose(run, 30, 10, id, [&](float v) {
                float t = lerpf(v0, v1, v);
                return lerpf(.23f, .115f, t) * (1 + .06f * gradient_noise(phase + Vec3{t * 11, 0, 0}) * t);
            });
        };
        section(0, .2f, orange);
        section(.2f, .4f, bright);
        section(.4f, .6f, orange);
        section(.6f, .8f, bright);
        section(.8f, 1, orange);
        for (float t : {0.f, .19f}) {
            Vec3 c = along(spine, t);
            Points ring;
            for (int i = 0; i <= 20; i++) ring.push_back(c + Vec3{0, std::cos(i * kTwoPi / 20), std::sin(i * kTwoPi / 20)} * lerpf(.235f, .215f, t * 5));
            f.pipe(ring, .007f, steel, 6, 40);
        }
        for (float s : {-1.f, 1.f}) f.rod({0, 0, top + s * .1f - .02f}, {.09f, 0, top + s * .23f - .02f}, .006f, steel, 6);
        f.rod({0, 0, top - .14f}, {0, 0, top + .12f}, .03f, black, 12);
        CurveSet guys;
        guys.name = "Mast guys";
        guys.type = CurveSet::CurveType::RoundBSpline;
        guys.material = steel;
        guys.part = sock;
        for (int i = 0; i < 3; i++) {
            float a = i * kTwoPi / 3 + 1.5f;
            Vec3 foot = xf.transform_point({1.05f * std::cos(a), 1.05f * std::sin(a), .05f}), head = xf.transform_point({0, 0, 2.05f});
            guys.add_strand({head, lerp(head, foot, .33f), lerp(head, foot, .66f), foot}, {.004f, .004f, .004f, .004f});
            Vec3 l{1.05f * std::cos(a), 1.05f * std::sin(a), 0};
            f.rod(l * 1.03f - Z * .25f, l + Z * .07f, .01f, steel, 7);
        }
        asset.curves.push_back(std::move(guys));
    }

    void bundle(Mat4 xf) {
        Frame f = group("Banded spare planks", spare, xf);
        for (float x : {-.72f, .72f}) f.box({x, 0, .045f}, {.1f, .66f, .09f}, timber, .006f);
        for (int i = 0; i < 4; i++) {
            Rng r(seed.child("spare", i));
            float sx = r.range(-.03f, .03f), yaw = r.range(-.012f, .012f);
            lay(f.offset(sx, 0, .09f + .041f * i).local(Mat4::rotation_z(yaw)), plank * .5f, course, -.2f, {9, 9, 0});
        }
        for (float x : {-.55f, .55f}) {
            f.box({x, 0, .257f}, {.032f, .625f, .003f}, steel, 0);
            for (float s : {-1.f, 1.f}) f.box({x, s * .312f, .17f}, {.032f, .003f, .17f}, steel, 0);
        }
        f.rod({-.8f, .1f, .27f}, {.35f, -.12f, .27f}, .013f, mat_id(B::RustedSteel), 8);
    }

    void site() {
        constexpr float toe = edge * .5f + ramp;
        ground(earth, {9.15f, 9.15f}, .075f, .6f, [&](Vec3 &p, SurfaceAttrs &a, Vec4 &tone) {
            float out = std::max(std::abs(p.x), std::abs(p.y)) - toe;
            float broad = fbm(phase + p * .6f, 4), grit = gradient_noise(phase + p * 8);
            // Rotor wash scours fines off the pad margin and strews them radially.
            float angle = std::atan2(p.y, p.x), rays = gradient_noise(phase + Vec3{std::cos(angle), std::sin(angle), 0} * 13);
            float scour = std::exp(-std::pow(out / .7f, 2.f)) * (.7f + .8f * rays);
            tone = {.139f + .045f * broad, .101f + .034f * broad, .064f + .023f * broad, .19f};
            tone = mix(tone, {.245f, .195f, .133f, .29f}, saturate(.75f * scour));
            p.z = .008f * broad + .004f * grit;
            if (out < -.04f) p.z = -.004f;
            else p.z += .008f * saturate(1 - out / .25f) * (.6f + rays);
            a.moisture = wet * .4f * saturate(.4f + broad);
            a.color_jitter = .3f * grit;
        });
        stones(rock, {8.8f, 8.8f}, 9000, .03f, [](float x, float y) {
            return std::max(std::abs(x), std::abs(y)) < toe + .03f ? -1.f : .012f;
        });
    }

    void build() {
        deckwork();
        markings();
        scuffs();
        border();
        lights();
        windsock(at(6.1f, -8.35f, .012f) * Mat4::rotation_z(.5f));
        cart(at(-2.3f, -8.3f, .012f) * Mat4::rotation_z(.45f));
        bundle(at(-6.4f, -8.45f, .012f) * Mat4::rotation_z(.05f));
        if (env.snow_load > .02f) {
            MaterialId snow = finish("settled_snow", {.8f, .84f, .88f}, .74f, .9f, {.detail = D::SnowSparkle});
            group("Drifted snow", mat).sheet(90, 90, snow, [&](float u, float v, SurfaceAttrs &) {
                Vec3 p{(u - .5f) * edge, (v - .5f) * edge, 0};
                float drift = fbm(phase + p * Vec3{.5f, 1.1f, 1}, 4) + env.snow_load - .45f;
                p.z = deck + .07f * drift - .004f;
                return p;
            });
        }
        site();
    }
};

bool generate_asset(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "portable_helipad_mat_zone";
    out.category = "structure.emergency";
    Helipad pad(out, seed, env, params);
    pad.build();
    auto &h = out.terrain_hint;
    h.patch_radius = 20;
    h.slope_deg = 1;
    h.relief_amplitude = .3f;
    h.accent_material = mat_id(B::SierraSoil);
    h.accent_radius = 10; // also sets the reach of scattered grass and stones
    h.grass_density = .5f;
    h.preferred_camera_dist = 20;
    h.preferred_target_z = .8f;
    pad.finalize(5900, {9.1f, 9.1f});
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("portable_helipad_mat_zone", "structure.emergency",
                    "Expeditionary aluminum AM-2 mat helipad with ramps, markings, solar lights, fire cart and windsock",
                    generate_asset)
