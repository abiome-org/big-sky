#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Kind = CutoutVolume::Kind;
using Path = std::vector<Vec3>;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

// Writes members of one semantic part into a mesh, in a movable local frame.
struct Pen {
    Mesh* mesh;
    PartId part;
    Mat4 frame{};

    Pen in(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    void add(const Mesh& m, const Mat4& xf = {}, float tint = 0) const {
        geom_ops::append_mesh(*mesh, m, frame * xf, tint);
    }
    // X runs from a to b, Z stays as close to `up` as the member allows.
    Pen along(Vec3 a, Vec3 b, Vec3 up = Z) const {
        Vec3 u = normalize(b - a);
        if (std::abs(dot(u, up)) > .999f) up = std::abs(u.x) < .9f ? X : Y;
        Vec3 v = normalize(cross(up, u));
        return in(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f));
    }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = 0, float tint = 0) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(p), tint);
    }
    void bar(Vec3 a, Vec3 b, float w, float h, Mat mat, Vec3 up = Z) const {
        along(a, b, up).box({}, {length(b - a), w, h}, mat);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 10) const {
        auto f = Basis::from_normal(normalize(b - a));
        add(geom_ops::make_cylinder(r, r, length(b - a), n, 1, mat, part),
            Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void drum(Vec3 p, float r0, float r1, float h, Mat mat, int n = 24) const {
        add(geom_ops::make_cylinder(r0, r1, h, n, 1, mat, part), at(p));
    }
    // Tube along a polyline. Corners share one mitred ring.
    void pipe(const Path& p, float r, Mat mat, int n = 10, bool closed = false) const {
        Mesh m = blank(mat);
        size_t count = p.size() + closed;
        Vec3 u;
        float run = 0;
        for (size_t j = 0; j < count; ++j) {
            size_t k = j % p.size();
            Vec3 prev = p[k ? k - 1 : closed ? p.size() - 1 : 0];
            Vec3 next = p[k + 1 < p.size() ? k + 1 : closed ? 0 : k];
            Vec3 d = normalize(normalize(next - p[k]) * float(length(next - p[k]) > 0) +
                               normalize(p[k] - prev) * float(length(p[k] - prev) > 0));
            u = j ? normalize(u - d * dot(u, d)) : Basis::from_normal(d).tangent;
            Vec3 v = cross(d, u);
            if (j) run += length(p[k] - prev);
            for (int i = 0; i <= n; ++i) {
                Vec3 q = radial(i == n ? 0 : kTwoPi * i / n);
                Vec3 normal = u * q.x + v * q.y;
                m.positions.push_back(p[k] + normal * r);
                m.normals.push_back(normal);
                m.uvs.push_back({float(i) / n, run});
                if (!j || i == n) continue;
                uint32_t c = m.positions.size() - 1, a = c - n - 1;
                m.indices.insert(m.indices.end(), {a, a + 1, c + 1, a, c + 1, c});
            }
        }
        geom_ops::compute_tangents(m);
        add(m);
    }
    template <class F> void grid(int nx, int ny, Mat mat, F point, bool flip = false) const {
        Mesh m = blank(mat);
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                float u = float(i) / nx, v = float(j) / ny;
                m.positions.push_back(point(u, v));
                m.uvs.push_back({u, v});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_tangents(m);
        add(m);
    }
    // Rounded block divided finely enough to carry painted stains.
    void cast(Vec3 p, Vec3 size, Mat mat, float step, float round = .03f) const {
        Mesh m = blank(mat);
        Vec3 h = size * .5f, inner = h - Vec3(round);
        auto stations = [&](int i) {
            int n = std::max(1, int(std::ceil(2 * inner[i] / step)));
            std::vector<float> s{-h[i]};
            for (int k = 0; k <= n; ++k) s.push_back(lerpf(-inner[i], inner[i], float(k) / n));
            s.push_back(h[i]);
            return s;
        };
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3, k = (i + 2) % 3;
            auto us = stations(j), vs = stations(k);
            for (float s : sides) {
                uint32_t base = m.positions.size(), row = us.size();
                for (size_t b = 0; b < vs.size(); ++b)
                    for (size_t a = 0; a < us.size(); ++a) {
                        Vec3 q;
                        q[i] = s * h[i], q[j] = us[a], q[k] = vs[b];
                        Vec3 core = vmax(-inner, vmin(inner, q)), n = normalize(q - core);
                        m.positions.push_back(core + n * round);
                        m.normals.push_back(n);
                        m.uvs.push_back({us[a], vs[b]});
                        if (a + 1 == us.size() || b + 1 == vs.size()) continue;
                        uint32_t v0 = base + b * row + a, v1 = v0 + 1, v2 = v1 + row, v3 = v0 + row;
                        if (s < 0) std::swap(v1, v3);
                        m.indices.insert(m.indices.end(), {v0, v1, v2, v0, v2, v3});
                    }
            }
        }
        geom_ops::compute_tangents(m);
        add(m, at(p));
    }
    Mesh blank(Mat mat) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        return m;
    }
};

// Shared bookkeeping: finishes, prototypes, fasteners and vertex painting.
struct Yard {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    Vec3 offset = Rng(seed.child("exposure")).unit_sphere() * 29;
    float grime = saturate(.4f * env.age + .6f * env.weathering);

    // Share of leaves still green: dormant in winter, cured by late autumn.
    float lush = lerpf(.3f, 1, smoothstep(.02f, .28f, env.season)) * lerpf(1, .45f, smoothstep(.68f, .95f, env.season));

    float noise(Vec3 p, float scale, int octaves = 3) const { return fbm(offset + p * scale, octaves); }

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.coat_weight = coat;
        if (metal < .3f) m.anisotropy = 0;
        if (base == B::DefaultNeutral) {
            // Chalked enamel over primed steel.
            m.micro_detail = MicroDetailType::CorrugatedMetal;
            m.bump_strength = .02f;
            m.bump_scale = 9;
            m.moisture_darkening = .1f;
            m.weathering_tint = rgb * .4f + Vec3{.055f, .032f, .017f};
        }
        return out.custom_materials.register_material(m);
    }

    // Opaque turbid or aerated water. Colour comes from the painted vertices.
    Mat turbid(const char* name, float bump, float frequency, float rough) {
        auto m = out.custom_materials.get(mat_id(B::ShallowWater));
        m.name = name;
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.transmittance = Spectrum12(0.f);
        m.weathering_tint = {.2f, .21f, .19f};
        m.bump_strength = bump;
        m.bump_scale = frequency;
        m.roughness = rough;
        return out.custom_materials.register_material(m);
    }

    Mesh mesh(const char* name) const {
        Mesh m;
        m.name = name;
        return m;
    }

    uint32_t prototype(const char* name, Mesh m) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(m));
        uint32_t id = out.instances.size(), proto = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = proto;
        return id;
    }

    // Domed rivet or bolt head of unit radius, axis +Z.
    uint32_t rivets(PartId part, Mat mat) {
        Mesh m = mesh("Rivet head");
        Pen pen{&m, part};
        pen.drum({0, 0, -.1f}, 1, .86f, .42f, mat, 8);
        pen.drum({0, 0, .32f}, .86f, .4f, .3f, mat, 8);
        return prototype("Rivet head", std::move(m));
    }
    void rivet(uint32_t id, const Mat4& frame, Vec3 p, Vec3 normal, float r) {
        auto f = Basis::from_normal(normalize(normal));
        InstanceState st;
        st.tint_scale = Vec3(.7f + .45f * value_noise((p + offset) * 17));
        out.instances[id].add(frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::scale(r), st);
    }

    void stone(uint32_t first, int count, Rng& rng, Vec3 p, float size, float wet = 0, Vec3 tint = Vec3(1)) {
        float yaw = rng.uniform() * kTwoPi, tilt = rng.range(-.5f, .5f), roll = rng.range(-.4f, .4f);
        float sy = size * rng.range(.62f, .95f), sz = size * rng.range(.5f, .85f);
        InstanceState st;
        st.tint_scale = tint * rng.range(.7f, 1.15f);
        st.moisture = wet;
        out.instances[first + rng.range_int(0, count - 1)].add(
            at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll) *
                Mat4::scale({size, sy, sz}),
            st);
    }

    void grade(Kind kind, Vec3 center, Vec2 half, float level, float blend, Mat surface = 0) {
        CutoutVolume c;
        c.kind = kind;
        c.center = center;
        c.half_extents = {half.x, half.y, 1};
        c.target_z = level;
        c.blend_width = blend;
        c.surface_material = surface;
        out.cutouts.push_back(c);
    }

    static Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
    // Replaces a mesh's flat colour with a field of position and normal.
    template <class F> static void paint(Mesh& m, F colour) {
        m.vertex_albedo.resize(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); ++i)
            m.vertex_albedo[i] = colour(m.positions[i], m.normals[i], m.attrs[i]);
    }

    void part_attrs(float tone) {
        for (auto& m : out.meshes)
            for (size_t i = 0; i < m.positions.size(); ++i) {
                float n = noise(m.positions[i], 1.7f);
                m.attrs[i].color_jitter = clampf(m.attrs[i].color_jitter + tone * n, -1, 1);
                m.attrs[i].wear = saturate(grime * (.35f + .7f * n));
            }
    }
};

// Stepped wave-return seawall. X runs along the shore, +Y points out to sea and
// z = 0 is the still-water line.
struct Seawall : Yard {
    static constexpr float half = 9, walk = 4.38f, crown = 5.04f, land = -6.9f;
    PartId wall = out.register_part("Wave-return wall", "seawall.concrete");
    PartId steps = out.register_part("Stepped apron", "seawall.steps");
    PartId armour = out.register_part("Basalt armour", "seawall.riprap");
    PartId paving = out.register_part("Promenade paving", "road.promenade");
    PartId rail = out.register_part("Pedestrian railing", "seawall.railing");
    PartId seat = out.register_part("Benches and street furniture", "furniture.bench");
    PartId sand = out.register_part("Beach", "terrain.sand");
    PartId surf = out.register_part("Surf", "water.surf");
    PartId wrack = out.register_part("Strandline debris", "terrain.litter");
    PartId grass = out.register_part("Marram and turf", "vegetation.grass");

    Mat concrete, slab, band, basalt, moss, zinc, teak, cast_iron, asphalt, white, red, beach, water,
        lens, driftwood, weed;
    Vec4 fresh;
    uint32_t bolt_id;
    Mesh body = mesh("Seawall concrete"), walkway = mesh("Promenade"), fittings = mesh("Street furniture"),
         rocks = mesh("Basalt armour");

    Seawall(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : Yard{a, s, e} {
        // Local quarries supply granite or limestone where basalt is scarce.
        auto quarry = p.get_string("armour", "basalt");
        fresh = quarry == "granite" ? Vec4{.2f, .188f, .172f, .23f} : quarry == "limestone" ? Vec4{.31f, .285f, .23f, .36f}
                                                                                          : Vec4{.058f, .057f, .054f, .07f};
        concrete = finish("Marine concrete", B::WeatheredConcrete, {.23f, .215f, .185f}, .26f, .86f);
        slab = finish("Promenade flag", B::CastConcrete, {.235f, .222f, .192f}, .27f, .82f);
        band = finish("Basalt sett", B::CastConcrete, {.085f, .083f, .08f}, .1f, .8f);
        basalt = finish("Dark basalt", B::SierraGranite, fresh.xyz() * .87f, fresh.w * .88f, .8f);
        moss = finish("Algae on basalt", B::SierraGranite, {.034f, .043f, .015f}, .2f, .72f);
        zinc = finish("Galvanized railing", B::GalvanizedSteel, {.36f, .375f, .385f}, .33f, .44f, .75f);
        teak = finish("Weathered hardwood", B::WeatheredTimber, {.155f, .105f, .066f}, .28f, .72f);
        cast_iron = finish("Painted cast iron", B::DefaultNeutral, {.022f, .03f, .03f}, .035f, .42f, 0, .15f);
        asphalt = mat_id(B::AsphaltWeathered);
        white = finish("Lamp enamel", B::DefaultNeutral, {.5f, .5f, .47f}, .5f, .45f, 0, .1f);
        red = finish("Lifebuoy red", B::DefaultNeutral, {.46f, .03f, .018f}, .45f, .42f, 0, .15f);
        lens = finish("Opal lens", B::DefaultNeutral, {.62f, .62f, .58f}, .55f, .25f, 0, .2f);
        driftwood = finish("Driftwood", B::WeatheredTimber, {.2f, .165f, .125f}, .33f, .85f);
        weed = finish("Bladder wrack", B::DefaultNeutral, {.03f, .021f, .009f}, .16f, .5f, 0, .2f);
        auto m = out.custom_materials.get(mat_id(B::DampSoil));
        m.name = "Beach sand";
        m.reflectance = Spectrum12::from_rgb_and_nir({.2f, .158f, .108f}, .3f);
        m.bump_scale = 130;
        m.bump_strength = .07f;
        m.moisture_darkening = .3f;
        m.weathering_tint = {.12f, .098f, .07f};
        beach = out.custom_materials.register_material(m);
        water = turbid("Shoaling water", .07f, 4.2f, .055f);
        bolt_id = rivets(rail, zinc);
    }

    float shore(float x) const { return 12.6f + 2.1f * noise({x, 3, 0}, .11f) + .7f * noise({x, 7, 0}, .5f); }

    float beach_z(float x, float y) const {
        float z = .8f - .092f * (y - 4) - .0016f * std::pow(std::max(0.f, y - 13), 2.f);
        z += .16f * noise({x, y * .7f, 5}, .16f) * smoothstep(3, 8, y);
        // Scour hollows form at the toe of the armour.
        if (std::abs(x) < half + 3) z -= .1f * std::exp(-std::pow((y - 9.4f) / .9f, 2.f)) * (.7f + noise({x, 0, 2}, .8f));
        z += .4f * smoothstep(7, 3, y) * smoothstep(half, half + 7, std::abs(x));
        return z + .007f * noise({x, y * 2.4f, 1}, 2.6f);
    }

    void earth() {
        auto& h = out.terrain_hint;
        h.patch_radius = 82;
        h.slope_deg = 0;
        h.relief_amplitude = .14f;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 16;
        h.grass_density = 1.6f;
        h.preferred_target_z = 2.6f;
        h.preferred_camera_dist = 34;
        grade(Kind::EmbankmentBerm, {0, -80, 0}, {300, 79.4f}, walk - .06f, 5.2f);
        grade(Kind::FlattenPad, {0, -3.6f, 0}, {half + .2f, 3.7f}, walk - .16f, 1.6f, mat_id(B::GravelRoad));
        grade(Kind::ChannelTrough, {0, 76, 0}, {300, 65}, -3.4f, 6);
        // Excavation for the footing, hidden behind the return walls.
        grade(Kind::ChannelTrough, {0, 2.6f, 0}, {half - .25f, 2.4f}, -.6f, .2f, mat_id(B::DampSoil));
    }

    static std::vector<std::vector<Vec2>> profile() {
        std::vector<std::vector<Vec2>> charts;
        charts.push_back({{-.42f, walk - .4f}, {-.42f, crown - .05f}});
        charts.push_back({{-.42f, crown - .05f}, {-.4f, crown - .015f}, {-.36f, crown}, {.42f, crown + .045f}, {.5f, crown + .035f}, {.555f, crown - .02f}, {.56f, crown - .07f}});
        std::vector<Vec2> curl{{.56f, crown - .07f}, {.545f, crown - .13f}, {.5f, crown - .165f}};
        for (int k = 0; k <= 12; ++k) {
            float a = kHalfPi * k / 12;
            curl.push_back({.5f - .5f * std::sin(a), crown - .18f - .85f * (1 - std::cos(a))});
        }
        for (int k = 1; k <= 12; ++k) {
            float t = k / 12.f;
            curl.push_back({.95f * std::pow(t, 2.3f), lerpf(crown - 1.03f, 1.98f, std::pow(t, .92f))});
        }
        charts.push_back(curl);
        float y = .95f, z = 1.98f;
        for (int k = 0; k < 4; ++k) {
            charts.push_back({{y, z}, {y + .72f, z - .012f}, {y + .755f, z - .035f}});
            float next = k == 3 ? -.7f : z - .42f;
            charts.push_back({{y + .755f, z - .035f}, {y + .765f, z - .06f}, {y + .765f, next}});
            y += .765f, z = next;
        }
        return charts;
    }

    void seawall() {
        auto charts = profile();
        int nx = 150;
        for (size_t c = 0; c < charts.size(); ++c) {
            // Even divisions along each chart keep stains smooth.
            std::vector<Vec2> fine{charts[c].front()};
            for (size_t i = 0; i + 1 < charts[c].size(); ++i) {
                Vec2 a = charts[c][i], b = charts[c][i + 1];
                int n = std::max(1, int(std::ceil(length(b - a) / .13f)));
                for (int k = 1; k <= n; ++k) fine.push_back(a + (b - a) * (float(k) / n));
            }
            int ny = fine.size() - 1;
            Pen{&body, c < 3 ? wall : steps}.grid(nx, ny, concrete, [&](float u, float v) {
                float x = (2 * u - 1) * half;
                Vec2 q = fine[std::lround(v * ny)];
                // Chipped arrises on the treads and a slight cast waviness.
                float chip = c > 3 && c % 2 == 1 ? .05f * smoothstep(.16f, .5f, noise({x, float(c), 0}, 1.7f, 4)) * smoothstep(.12f, 0, std::abs(q.y - fine[1].y)) : 0;
                return Vec3{x, q.x + .006f * noise({x, q.x, q.y}, .8f) - chip, q.y};
            }, true);
        }
        for (float s : sides) {
            Pen pen{&body, wall};
            for (auto& c : charts) {
                int n = c.size() - 1;
                pen.grid(8, n, concrete, [&](float u, float v) {
                    Vec2 q = c[std::lround(v * n)];
                    return Vec3{s * half, lerpf(-.6f, q.x, u), q.y};
                }, s > 0);
            }
            // Wing walls turn back into the bank.
            pen.cast({s * (half + .19f), 1.05f, 2.1f}, {.36f, 3.4f, 5.75f}, concrete, .2f, .03f);
            pen.cast({s * (half + .19f), 3.55f, .9f}, {.36f, 1.7f, 3.2f}, concrete, .2f, .03f);
            pen.cast({s * (half + .19f), -1.7f, 3.9f}, {.36f, 2.2f, 2.15f}, concrete, .2f, .03f);
        }
        // Weep pipes drain the backfill above the first step.
        Pen drain{&fittings, wall};
        for (int i = -5; i <= 5; ++i) {
            float x = i * 1.68f + .1f;
            drain.add(geom_ops::make_hollow_cylinder(.04f, .05f, .3f, 18, 1, cast_iron, wall), Mat4::from_basis(X, Z, -Y, {x, .56f, 2.62f}));
            drain.rod({x, .3f, 2.62f}, {x, .4f, 2.62f}, .041f, mat_id(B::DarkInterior), 14);
        }
    }

    void promenade() {
        Pen pen{&walkway, paving};
        // Flags with setts along the wall, the kerb and every sixth course.
        const float unit = .6f;
        for (int i = 0; i < 30; ++i)
            for (int j = 0; j < 10; ++j) {
                float x = -half + unit * (i + .5f), y = -.44f - unit * (j + .5f);
                float settle = .006f * noise({x, y, 2}, .7f) + .004f * (hash_float(i * 31 + j * 7) - .5f);
                float tone = .75f * (hash_float(i * 71 + j * 13) - .5f);
                if (j == 0 || i % 10 == 0) {
                    for (int a = 0; a < 3; ++a)
                        for (int b = 0; b < 3; ++b)
                            pen.box({x + .2f * (a - 1), y + .2f * (b - 1), walk - .04f + settle}, {.19f, .19f, .08f}, band, .008f, tone + .3f * (hash_float(i * 9 + a * 5 + b + j) - .5f));
                    continue;
                }
                pen.box({x, y, walk - .04f + settle}, {unit - .008f, unit - .008f, .08f}, slab, .005f, tone);
            }
        for (int i = 0; i < 20; ++i) pen.cast({-half + .45f + .9f * i, land + .36f, walk - .06f}, {.892f, .15f, .3f}, slab, .5f, .015f);
        // The older asphalt footpath carries on along the bank.
        for (float s : sides) {
            pen.grid(120, 12, asphalt, [&](float u, float v) {
                float x = half + .02f + 60 * u, y = lerpf(-5.4f, -1.6f, v) - 1.1f * smoothstep(0, 9, x - half) + .9f * noise({s * x, 0, 4}, .05f);
                y += .13f * noise({s * x, y, 9}, 1.4f) * std::abs(2 * v - 1);
                float e = std::abs(2 * v - 1);
                return Vec3{s * x, y, geom_ops::sample_terrain_height(s * x, y, out.terrain_hint, out.cutouts, seed) + lerpf(.05f, -.03f, std::pow(e, 6.f)) +
                                          .03f * smoothstep(half + 2, half, x)};
            }, s < 0);
        }
    }

    void furniture() {
        Pen r{&fittings, rail};
        // Railing panels stop at the expansion joints. Posts sit on base plates.
        for (int i = 0; i < 3; ++i) {
            float a = -half + .16f + 6 * i, b = a + 5.68f, y = -.16f, z = crown + .015f;
            for (float h : {.3f, .56f, .84f}) r.pipe({{a, y, z + h}, {b, y, z + h}}, h > .8f ? .026f : .019f, zinc, 12);
            for (float x : {a, b}) {
                Vec3 out_dir = X * (x == a ? -1.f : 1.f);
                r.pipe({{x, y, z + .84f}, Vec3{x, y, z + .82f} + out_dir * .055f, Vec3{x, y, z + .7f} + out_dir * .09f, Vec3{x, y, z + .44f} + out_dir * .09f,
                        Vec3{x, y, z + .32f} + out_dir * .055f, {x, y, z + .3f}}, .019f, zinc, 10);
            }
            for (int k = 0; k <= 4; ++k) {
                float x = lerpf(a + .12f, b - .12f, k / 4.f);
                r.rod({x, y, z}, {x, y, z + .85f}, .024f, zinc, 14);
                r.box({x, y, z + .007f}, {.15f, .15f, .014f}, zinc, .002f);
                for (float e : sides)
                    for (float f : sides) rivet(bolt_id, Mat4{}, {x + e * .055f, y + f * .055f, z + .014f}, Z, .011f);
            }
        }
        Pen pen{&fittings, seat};
        for (Vec3 p : {Vec3{-3.5f, -3.3f, walk}, Vec3{3.9f, -3.3f, walk}}) bench(pen, p);
        for (float x : {-7.7f, 7.4f}) {
            Vec3 p{x, -5.6f, walk};
            pen.drum(p, .17f, .16f, .05f, cast_iron, 24);
            pen.drum(p + Z * .05f, .1f, .085f, .75f, cast_iron, 24);
            pen.drum(p + Z * .8f, .11f, .06f, .08f, cast_iron, 24);
            pen.drum(p + Z * .88f, .055f, .042f, 3.1f, cast_iron, 18);
            pen.drum(p + Z * 3.98f, .06f, .17f, .1f, cast_iron, 24);
            pen.drum(p + Z * 4.08f, .15f, .2f, .3f, lens, 24);
            pen.drum(p + Z * 4.38f, .25f, .05f, .14f, cast_iron, 24);
            pen.drum(p + Z * 4.52f, .02f, .008f, .1f, cast_iron, 10);
        }
        // Slatted litter bin, rescue post and interpretation board.
        Vec3 bin{.35f, -4.1f, walk};
        pen.drum(bin + Z * .04f, .24f, .25f, .72f, mat_id(B::DarkInterior), 24);
        for (int k = 0; k < 22; ++k) {
            Vec3 d = radial(kTwoPi * k / 22);
            pen.bar(bin + d * .28f + Z * .05f, bin + d * .285f + Z * .8f, .055f, .02f, teak, d);
        }
        for (float z : {.05f, .8f}) pen.add(geom_ops::make_hollow_cylinder(.235f, .3f, .04f, 28, 1, cast_iron, seat), at(bin + Z * z));
        Vec3 post{-6.3f, -.85f, walk};
        pen.box(post + Z * .8f, {.09f, .09f, 1.6f}, teak, .008f);
        pen.box(post + Vec3{0, -.05f, 1.42f}, {.66f, .04f, .76f}, white, .01f);
        Path ring;
        for (int k = 0; k < 28; ++k) ring.push_back(post + Vec3{.27f * std::cos(kTwoPi * k / 28), -.12f, 1.42f + .27f * std::sin(kTwoPi * k / 28)});
        pen.pipe(ring, .055f, red, 12, true);
        for (int k = 0; k < 4; ++k) {
            float a = kTwoPi * (k + .5f) / 4;
            Vec3 c = post + Vec3{.27f * std::cos(a), -.12f, 1.42f + .27f * std::sin(a)}, t{-std::sin(a) * .035f, 0, std::cos(a) * .035f};
            pen.rod(c - t, c + t, .058f, white, 12);
        }
        Vec3 board{7.1f, -1.15f, walk};
        for (float e : sides) pen.box(board + Vec3{e * .42f, 0, .5f}, {.06f, .06f, 1}, cast_iron, .005f);
        pen.in(at(board + Z * 1.05f) * Mat4::rotation_x(.5f)).box({}, {1.05f, .66f, .04f}, cast_iron, .008f);
        pen.in(at(board + Z * 1.05f) * Mat4::rotation_x(.5f)).box({0, 0, .022f}, {.98f, .59f, .006f}, white);
        for (int i = 0; i < 4; ++i)
            for (float s : sides) {
                if (i == 1 || i == 2) continue;
                Vec3 p{s * (half - .3f), -1.5f - 1.35f * i, walk};
                pen.drum(p, .085f, .075f, .82f, cast_iron, 20);
                pen.drum(p + Z * .82f, .09f, .04f, .07f, cast_iron, 20);
                pen.drum(p + Z * .66f, .083f, .082f, .06f, white, 20);
            }
    }

    void bench(const Pen& root, Vec3 p) {
        auto pen = root.in(at(p));
        for (float x : {-.82f, 0.f, .82f}) {
            // Scrolled iron frame: foot, seat bearer, raked back and arm.
            pen.pipe({{x, .3f, 0}, {x, .27f, .2f}, {x, .24f, .4f}, {x, -.16f, .39f}, {x, -.24f, .46f}, {x, -.34f, .86f}}, .022f, cast_iron, 10);
            pen.pipe({{x, -.34f, 0}, {x, -.28f, .16f}, {x, -.17f, .38f}}, .022f, cast_iron, 10);
            pen.box({x, .3f, .008f}, {.08f, .12f, .016f}, cast_iron, .003f);
            pen.box({x, -.34f, .008f}, {.08f, .12f, .016f}, cast_iron, .003f);
            if (x != 0) pen.pipe({{x, .24f, .4f}, {x, .29f, .6f}, {x, .2f, .66f}, {x, -.28f, .65f}}, .017f, cast_iron, 10);
        }
        for (int k = 0; k < 6; ++k) pen.box({0, .235f - .075f * k, .425f + .004f * (k % 2)}, {1.95f, .06f, .034f}, teak, .006f, .5f * (hash_float(k * 7 + int(p.x * 10 + 90)) - .5f));
        for (int k = 0; k < 4; ++k) {
            float t = .2f + .24f * k;
            pen.in(at({0, lerpf(-.21f, -.32f, t), lerpf(.46f, .88f, t)}) * Mat4::rotation_x(-1.33f)).box({}, {1.95f, .075f, .028f}, teak, .006f, .5f * (hash_float(k * 5 + int(p.x * 10 + 90)) - .5f));
        }
    }

    static float armour_z(float y) { return 1.66f - 1.1f * smoothstep(4.2f, 9.8f, y); }

    // Splits shared vertices where joint planes meet, so arrises stay crisp.
    static void crease(Mesh& m) {
        std::vector<Vec3> face(m.triangle_count());
        std::vector<std::vector<uint32_t>> around(m.positions.size());
        for (uint32_t f = 0; f < face.size(); ++f) {
            Vec3 a = m.positions[m.indices[3 * f]], b = m.positions[m.indices[3 * f + 1]], c = m.positions[m.indices[3 * f + 2]];
            face[f] = cross(b - a, c - a);
            for (int k = 0; k < 3; ++k) around[m.indices[3 * f + k]].push_back(f);
        }
        uint32_t original = m.positions.size();
        for (uint32_t v = 0; v < original; ++v) {
            std::vector<std::pair<Vec3, uint32_t>> sheets;
            for (uint32_t f : around[v]) {
                size_t s = 0;
                while (s < sheets.size() && dot(normalize(sheets[s].first), normalize(face[f])) < .86f) ++s;
                if (s == sheets.size()) {
                    uint32_t id = s ? uint32_t(m.positions.size()) : v;
                    if (s) {
                        m.positions.push_back(Vec3(m.positions[v]));
                        m.uvs.push_back(v < m.uvs.size() ? Vec2(m.uvs[v]) : Vec2{});
                    }
                    sheets.push_back({{}, id});
                }
                sheets[s].first += face[f];
                for (int k = 0; k < 3; ++k)
                    if (m.indices[3 * f + k] == v) m.indices[3 * f + k] = sheets[s].second;
            }
        }
        m.uvs.resize(m.positions.size());
        m.normals.clear();
        m.tangents.clear();
        m.attrs.clear();
        geom_ops::compute_tangents(m);
        geom_ops::ensure_attrs(m);
    }

    void revetment() {
        // Large blocks are individual meshes, so the tide band crosses each face.
        auto spots = geom_ops::poisson_disk(seed.child("blocks"), {-half - 2.8f, 4.7f}, {half + 2.8f, 9.6f}, 1.16f);
        int count = 0;
        for (Vec2 p : spots) {
            Rng rng(seed.child("block", count));
            float size = rng.range(1.25f, 1.85f) * lerpf(1.05f, .82f, smoothstep(5, 9.6f, p.y));
            RockOptions o;
            o.subdivisions = 3;
            o.fracture_planes = 20;
            o.fracture_strength = .7f;
            o.ridge_strength = .045f;
            o.micro_roughness = .016f;
            o.flatten_bottom = 0;
            o.material = basalt;
            o.part = armour;
            float ry = rng.range(.72f, 1.f), rz = rng.range(.66f, .9f);
            auto rock = geom_ops::make_displaced_rock(seed.child("block shape", count), {size, size * ry, size * rz}, o);
            crease(rock);
            float yaw = rng.uniform() * kTwoPi, tilt = rng.range(-.45f, .45f), roll = rng.range(-.4f, .4f), lift = rng.range(-.16f, .2f);
            float edge = smoothstep(half - .3f, half + 2.6f, std::abs(p.x));
            Vec3 c{p.x, p.y, armour_z(p.y) - .4f * size + lift + .4f * edge};
            Pen{&rocks, armour}.add(rock, at(c) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll), .5f * (rng.uniform() - .5f));
            ++count;
        }
        uint32_t first = out.instances.size();
        for (int i = 0; i < 7; ++i) {
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 16;
            o.fracture_strength = .66f;
            o.ridge_strength = .06f;
            o.material = basalt;
            o.part = armour;
            auto rock = geom_ops::make_displaced_rock(seed.child("rubble shape", i), Vec3(1), o);
            crease(rock);
            prototype("Basalt rubble", std::move(rock));
        }
        Rng rng(seed.child("rubble"));
        auto drop = [&](float x, float y, float z, float size) {
            size_t before[7];
            for (int i = 0; i < 7; ++i) before[i] = out.instances[first + i].count();
            stone(first, 7, rng, {x, y, z}, size, z < .9f ? .5f : 0);
            for (int i = 0; i < 7; ++i)
                if (out.instances[first + i].count() > before[i] && z < .85f && noise({x, y, 4}, 1.2f) > -.18f)
                    out.instances[first + i].states.back().material_override = moss;
        };
        for (int i = 0; i < 520; ++i) {
            float x = rng.range(-half - 2.4f, half + 2.4f), y = rng.range(4.3f, 9.7f), size = rng.range(.3f, .75f);
            drop(x, y, armour_z(y) - .75f + .45f * rng.uniform(), size);
        }
        // Displaced stones and shingle on the lower beach and the flanking banks.
        for (int i = 0; i < 900; ++i) {
            float t = rng.uniform(), size = .03f + .2f * std::pow(rng.uniform(), 4.f);
            float x = rng.range(-26, 26), y = 9.2f + 3.6f * t * t;
            drop(x, y, beach_z(x, y) + size * .1f, size);
        }
        for (int i = 0; i < 420; ++i) {
            float s = rng.chance(.5f) ? 1.f : -1.f, t = rng.uniform();
            float x = s * (half + 1 + 26 * t * t), y = rng.range(2.6f, 5.4f), size = rng.range(.15f, .95f) * (1 - .6f * t);
            float ground = std::max(beach_z(x, y), geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed));
            drop(x, y, ground + .1f * size, size);
        }
    }

    // Bore fronts steepen toward the beach and leave lace behind them.
    struct Water {
        float z, foam, depth;
    };
    Water wave(float x, float y) const {
        float d = y - shore(x);
        const float line[] = {2.1f, 6.4f, 12.4f, 20.5f, 30.5f, 42, 55, 69};
        const float tall[] = {.07f, .2f, .36f, .46f, .42f, .4f, .38f, .36f};
        const float white[] = {.9f, 1, 1, .5f, .0f, 0, 0, 0};
        float z = 0, foam = 0;
        for (int k = 0; k < 8; ++k) {
            float bend = (1.1f + .32f * k) * noise({x, k * 9.f, 6}, .075f, 2) * 1.8f + .3f * noise({x, k * 5.f, 2}, .7f);
            float q = d - line[k] - bend, gap = .55f + .9f * noise({x, k * 4.f, 11}, .13f) * 1.7f;
            float crest = tall[k] * clampf(1 + 1.3f * noise({x, k * 3.f, 1}, .1f), .35f, 1.5f);
            float front = .24f + .1f * k + .12f * k * (k > 2), back = 1.1f + .62f * k;
            z += crest * (q < 0 ? std::exp(-q * q / (front * front)) : std::exp(-std::pow(q / back, 1.3f)));
            float curl = q < 0 ? std::exp(-q * q / (front * front * 1.6f)) : std::exp(-q / (.55f + .16f * k));
            foam = std::max(foam, white[k] * curl * saturate(.35f + gap * 1.4f));
        }
        Vec3 warp{x + .45f * noise({x, y, 21}, .9f), y + .45f * noise({x, y, 27}, .9f), 0};
        Vec2 cell = worley_noise(offset + warp * 1.25f);
        Vec2 fine = worley_noise(offset + warp * 3.3f);
        float web = smoothstep(.2f, .02f, cell.y - cell.x) + .55f * smoothstep(.22f, .03f, fine.y - fine.x);
        float residue = std::exp(-std::max(0.f, d) / 9) * smoothstep(-.3f, .28f, noise({x, y, 13}, .28f));
        float hem = std::exp(-std::pow((d - .1f) / .13f, 2.f));
        foam = saturate(foam * (.72f + .5f * noise({x, y, 17}, 2.2f, 4)) + .8f * web * residue * (.4f + foam) + .75f * hem);
        float bed = beach_z(x, y);
        z = std::max(z * smoothstep(0, 3.5f, d) - .015f, bed + .012f + .4f * z * smoothstep(0, 2, d));
        z += .05f * foam * noise({x, y, 19}, 3.1f) * smoothstep(1, 4, d) + .03f * noise({x, y * 1.5f, 23}, .8f, 4) * smoothstep(3, 14, d);
        return {z, foam, z - bed};
    }

    void coast() {
        Mesh m = mesh("Beach");
        Pen pen{&m, sand};
        pen.grid(230, 120, beach, [&](float u, float v) {
            float t = 2 * u - 1, x = 78 * t * (.3f + .7f * t * t), y = 2.4f + 24 * v;
            return Vec3{x, y, beach_z(x, y)};
        });
        out.meshes.push_back(std::move(m));

        Mesh w = mesh("Surf");
        Pen s{&w, surf};
        s.grid(300, 250, water, [&](float u, float v) {
            float t = 2 * u - 1, x = 80 * t * (.29f + .71f * t * t);
            float y = shore(x) + 96 * v * (.16f + .84f * v * v);
            return Vec3{x, y, wave(x, y).z};
        });
        out.meshes.push_back(std::move(w));
    }

    void strandline() {
        Rng rng(seed.child("wrack"));
        CurveSet fronds;
        fronds.name = "Kelp fronds";
        fronds.material = weed;
        fronds.part = wrack;
        for (int i = 0; i < 260; ++i) {
            float x = rng.range(-26, 26), y = shore(x) - 1.9f + .3f * rng.normal() + .5f * noise({x, 0, 31}, .4f);
            if (y < 9.4f && std::abs(x) < half + 2) y = 9.7f + .3f * rng.uniform();
            for (int k = 0; k < 5; ++k) {
                float a = rng.uniform() * kTwoPi, len = rng.range(.08f, .34f), curl = rng.range(-.8f, .8f);
                Vec3 p{x, y, 0};
                std::vector<Vec3> path;
                for (int j = 0; j < 5; ++j) {
                    path.push_back({p.x, p.y, beach_z(p.x, p.y) + .012f});
                    p += radial(a + curl * j * .5f) * (len / 4);
                }
                fronds.add_strand(path, {.004f, .009f, .012f, .009f, .003f}, rng.range(-.8f, .8f));
            }
        }
        out.curves.push_back(std::move(fronds));
        Pen pen{&fittings, wrack};
        for (int i = 0; i < 4; ++i) {
            float x = i < 2 ? -13.f - 5 * i : 5.5f + 8 * (i - 2), y = shore(x) - 2.3f, a = rng.range(-.5f, .5f), len = rng.range(.6f, 1.5f);
            if (std::abs(x) < half + 2) y = std::max(y, 10.1f);
            Path log;
            for (int k = 0; k < 6; ++k) {
                Vec3 q = Vec3{x, y, 0} + radial(a + .06f * k) * (len * (k / 5.f - .5f));
                q.z = beach_z(q.x, q.y) + .05f;
                log.push_back(q);
            }
            pen.pipe(log, .055f, driftwood, 12);
        }
        // Marram on the banks, short turf behind the promenade.
        for (int kind = 0; kind < 2; ++kind) {
            CurveSet live, dry;
            live.name = kind ? "Marram leaves" : "Turf leaves";
            dry.name = "Dead leaves";
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = grass;
            for (int i = 0; i < (kind ? 90 : 80); ++i) {
                Vec2 d = rng.disk();
                float h = kind ? rng.range(.35f, .8f) : rng.range(.05f, .13f), shade = rng.range(-.7f, .7f);
                float base = kind ? .1f : .2f, w = kind ? .0032f : .0022f;
                Vec3 b{d.x * base, d.y * base, -.03f}, lean = Vec3{d.x + .25f, d.y - .3f, 0} * (h * .45f);
                (rng.chance((kind ? .62f : .82f) * lush) ? live : dry)
                    .add_strand({b, b + lean * .3f + Z * (h * .55f), b + lean * .8f + Z * (h * .88f), b + lean * 1.3f + Z * (h * .93f)}, {w, w * .9f, w * .6f, .0003f}, shade);
            }
            Prototype tuft;
            tuft.name = kind ? "Marram tussock" : "Turf tuft";
            tuft.curves = {live, dry};
            uint32_t id = out.instances.size(), proto = out.add_prototype(std::move(tuft));
            out.instances.emplace_back().prototype_index = proto;
            for (int i = 0; i < (kind ? 3200 : 14000); ++i) {
                float s = rng.chance(.5f) ? 1.f : -1.f;
                float x = kind ? s * (half + .7f + 40 * std::pow(rng.uniform(), 1.3f)) : rng.range(-32, 32);
                float y = kind ? rng.range(-.8f, 4.6f) : land - .1f - 22 * std::pow(rng.uniform(), 1.4f);
                float yaw = rng.range(-.5f, .5f), size = rng.range(.6f, 1.35f);
                float path = -4.6f + .9f * noise({x, 0, 4}, .05f);
                if (std::abs(x) > half + 5 && std::abs(y - path) < 2.6f) continue;
                if (std::abs(x) <= half + 5 && std::abs(x) > half && y > -7 && y < -1.4f) continue;
                if (noise({x, y, 0}, kind ? .55f : .4f) < (kind ? -.1f : -.32f)) continue;
                float z = std::max(geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed), y > 2.4f ? beach_z(x, y) - .1f : -9.f);
                InstanceState st;
                st.tint_scale = Vec3(rng.range(.7f, 1.2f));
                out.instances[id].add(at({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
            }
        }
    }

    // Splash zone zonation: salt-bleached cap, black lichen, green algae, wrack.
    Vec4 marine(Vec3 p, Vec3 n, Vec4 clean, SurfaceAttrs& a, float vigour) const {
        float ragged = p.z + .32f * noise(p, .8f, 4) + .12f * noise(p, 3.3f, 3);
        float speckle = noise(p, 7, 3);
        Vec4 c = clean * (1 + .3f * noise(p, .6f, 3) + .22f * speckle);
        Vec4 salt{.19f, .183f, .166f, .22f}, lichen{.036f, .035f, .029f, .06f}, algae{.045f, .062f, .015f, .3f}, wrack_tone{.021f, .017f, .008f, .14f};
        c = mix(c, salt, vigour * .55f * smoothstep(1.2f, 1.55f, ragged) * smoothstep(2.3f, 1.7f, ragged) * smoothstep(-.05f, .3f, speckle));
        c = mix(c, lichen, vigour * .75f * smoothstep(1.75f, 1.2f, ragged));
        c = mix(c, algae, vigour * smoothstep(1.25f, .85f, ragged) * saturate(.62f + 1.4f * noise(p, 1.6f, 3) + .3f * n.z));
        c = mix(c, wrack_tone, vigour * .85f * smoothstep(.55f, .2f, ragged));
        a.moisture = saturate(std::max(a.moisture, .5f * smoothstep(1.3f, .3f, ragged)));
        a.height_above_ground = std::max(1.f, p.z);
        a.wear *= .3f;
        return c;
    }

    Vec4 cast_tone(Vec3 p, Vec3 n, SurfaceAttrs& a) const {
        Vec4 c = Vec4{.25f, .233f, .198f, .275f} * (1 + .25f * (value_noise({std::floor((p.x + half) / 6), std::floor(p.z / 1.2f), 2}) - .5f));
        float runs = fbm(offset + Vec3{p.x * 2.6f, p.y * .4f + p.z * .13f, 3}, 4);
        c = mix(c, {.063f, .06f, .046f, .1f}, grime * .8f * smoothstep(.0f, .4f, runs) * (n.z < .8f ? 1 : .35f));
        // Rust and lime weep below the drains, dark sealant in the movement joints.
        float drain = std::abs(std::remainder(p.x - .1f, 1.68f));
        if (p.y > .1f && p.z < 2.64f && p.z > 1.5f) c = mix(c, {.09f, .055f, .028f, .14f}, .7f * smoothstep(.16f, .02f, drain + .05f * runs));
        float joint = std::abs(std::remainder(p.x + 3, 6));
        c = c * (1 - .7f * smoothstep(.045f, .015f, joint));
        if (p.z > 2 && n.z < .8f) c = c * (1 - .22f * smoothstep(.03f, .008f, std::abs(std::remainder(p.x, 1.2f))));
        // The wall stands behind the armour and is wetted less often.
        a.sky_exposure = std::max(a.sky_exposure, .75f);
        return marine(p + Z * .55f, n, c, a, .8f);
    }

    void complete() {
        for (auto* m : {&body, &walkway, &fittings, &rocks}) out.meshes.push_back(std::move(*m));
        geom_ops::populate_surface_attrs(out);
        part_attrs(.25f);
        for (auto& m : out.meshes) {
            if (m.name == "Promenade" || m.name == "Street furniture")
                for (auto& a : m.attrs) a.height_above_ground = 1.3f;
            if (m.name == "Seawall concrete") paint(m, [&](Vec3 p, Vec3 n, SurfaceAttrs& a) { return cast_tone(p, n, a); });
            if (m.name == "Basalt armour")
                paint(m, [&](Vec3 p, Vec3 n, SurfaceAttrs& a) {
                    return marine(p, n, fresh * (1 + .5f * a.color_jitter), a, 1);
                });
            if (m.name == "Beach")
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    // Swash keeps the lower beach saturated and mirror-smooth.
                    float edge = shore(p.x) - p.y, ragged = edge + .8f * noise(p, .5f, 4);
                    float wet = smoothstep(3.1f, 1.1f, ragged);
                    Vec4 dry{.235f, .19f, .13f, .33f}, damp{.085f, .066f, .043f, .115f};
                    Vec4 c = mix(dry, damp, std::max(wet, .8f * smoothstep(8.5f, 3.4f, ragged)));
                    c = c * (1 + .2f * noise(p, .9f, 4) + .12f * noise(p, 6, 2));
                    float lag = std::exp(-std::pow((edge - 1.7f + .6f * noise(p, .35f)) / .1f, 2.f));
                    c = mix(c, {.05f, .038f, .022f, .12f}, .55f * lag * smoothstep(-.1f, .2f, noise(p, 2.4f)));
                    a = {};
                    a.height_above_ground = 1;
                    a.sky_exposure = 1 - wet;
                    a.moisture = .85f * wet;
                    return c;
                });
            if (m.name == "Surf")
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    a = {};
                    a.sky_exposure = 0;
                    auto w = wave(p.x, p.y);
                    float d = std::max(0.f, w.depth + .05f * noise(p, .7f));
                    Vec4 c = mix({.078f, .063f, .043f, .06f}, {.042f, .055f, .043f, .02f}, smoothstep(.02f, .5f, d));
                    c = mix(c, {.0095f, .023f, .025f, .006f}, smoothstep(.4f, 3.2f, d));
                    return mix(c, {.66f, .68f, .67f, .52f}, w.foam);
                });
        }
    }

    void build() {
        earth();
        seawall();
        promenade();
        furniture();
        revetment();
        coast();
        strandline();
        complete();
        out.bounds = {{-half - .6f, land - .3f, -.2f}, {half + .6f, 15.2f, 7.4f}};
        out.estimated_mass_kg = 6.4e5;
    }
};

// Assets stay resident, so return the slack left by incremental growth.
void trim(AssetGeometry& out) {
    auto fit = [](auto&... v) { (v.shrink_to_fit(), ...); };
    auto meshes = [&](std::vector<Mesh>& list) {
        for (auto& m : list)
            fit(m.positions, m.normals, m.tangents, m.uvs, m.attrs, m.indices, m.face_materials, m.face_parts, m.vertex_albedo);
    };
    meshes(out.meshes);
    for (auto& p : out.prototypes) meshes(p.meshes);
    for (auto& g : out.instances) fit(g.transforms, g.states);
}

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "coastal_seawall_revetment";
    out.category = "structure.maritime";
    Seawall(out, seed, env, params).build();
    trim(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("coastal_seawall_revetment", "structure.maritime",
                    "Wave-return seawall with stepped apron, basalt toe armour, promenade and breaking surf",
                    generate_asset)
