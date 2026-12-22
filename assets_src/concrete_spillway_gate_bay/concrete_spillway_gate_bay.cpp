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
    Pen as(PartId id) const { return {mesh, id, frame}; }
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
    void beam(Vec3 a, Vec3 b, float depth, float width, Mat mat, Vec3 up = Z) const {
        auto s = along(a, b, up);
        float run = length(b - a), t = std::max(.008f, depth * .05f);
        s.box({}, {run, t, depth - 2 * t}, mat);
        for (float e : sides) s.box({0, 0, e * (depth - t) * .5f}, {run, width, t}, mat);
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
    // Vertical extrusion of a convex counterclockwise plan.
    void prism(const std::vector<Vec2>& plan, float z0, float z1, Mat mat, float step, float smooth = .8f) const {
        Mesh m = blank(mat);
        size_t n = plan.size();
        int rows = std::max(1, int(std::ceil((z1 - z0) / step)));
        auto facing = [&](size_t i) {
            Vec2 d = plan[(i + 1) % n] - plan[i % n];
            return normalize(Vec3{d.y, -d.x, 0});
        };
        for (size_t i = 0; i < n; ++i) {
            Vec2 a = plan[i], b = plan[(i + 1) % n];
            Vec3 here = facing(i), na = facing(i + n - 1), nb = facing(i + 1);
            na = dot(na, here) > smooth ? normalize(na + here) : here;
            nb = dot(nb, here) > smooth ? normalize(nb + here) : here;
            int cols = std::max(1, int(std::ceil(length(b - a) / step)));
            uint32_t base = m.positions.size();
            for (int r = 0; r <= rows; ++r)
                for (int c = 0; c <= cols; ++c) {
                    float u = float(c) / cols;
                    Vec2 q = a + (b - a) * u;
                    m.positions.push_back({q.x, q.y, lerpf(z0, z1, float(r) / rows)});
                    m.normals.push_back(normalize(lerp(na, nb, u)));
                    m.uvs.push_back({u, float(r) / rows});
                    if (r == rows || c == cols) continue;
                    uint32_t v = base + r * (cols + 1) + c;
                    m.indices.insert(m.indices.end(),
                                     {v, v + 1, v + cols + 2, v, v + cols + 2, v + cols + 1});
                }
        }
        for (float end : sides) {
            uint32_t base = m.positions.size();
            for (Vec2 q : plan) {
                m.positions.push_back({q.x, q.y, end < 0 ? z0 : z1});
                m.normals.push_back(Z * end);
                m.uvs.push_back(q);
            }
            for (uint32_t i = 1; i + 1 < n; ++i)
                m.indices.insert(m.indices.end(),
                                 {base, base + (end > 0 ? i : i + 1), base + (end > 0 ? i + 1 : i)});
        }
        geom_ops::compute_tangents(m);
        add(m);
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

    // One square metre of welded bar grating.
    uint32_t grating(PartId part, Mat mat) {
        Mesh m = mesh("Bar grating");
        Pen pen{&m, part};
        for (int i = 0; i < 20; ++i) pen.box({(i + .5f) / 20 - .5f, 0, -.0175f}, {.006f, 1, .035f}, mat);
        for (int i = 0; i < 8; ++i) pen.box({0, (i + .5f) / 8 - .5f, -.004f}, {1, .009f, .008f}, mat);
        return prototype("Bar grating", std::move(m));
    }
    // Fills a rectangle whose normal is the frame's +Z.
    void grate(uint32_t id, const Mat4& frame, float w, float d) {
        int nx = std::max(1, int(std::round(w))), ny = std::max(1, int(std::round(d)));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                InstanceState st;
                st.tint_scale = Vec3(.82f + .3f * hash_float(i * 131 + j * 17 + id));
                out.instances[id].add(frame * at({w * ((i + .5f) / nx - .5f), d * ((j + .5f) / ny - .5f), 0}) *
                                          Mat4::scale({w / nx, d / ny, 1}),
                                      st);
            }
    }

    // Stanchions and two rails along a polyline at walking level.
    void railing(const Pen& pen, const Path& p, Mat mat, float h = 1.07f, float gap = 1.6f, float r = .021f,
                 float toe = .1f) const {
        for (float z : {h, h * .53f}) {
            Path rail;
            for (Vec3 q : p) rail.push_back(q + Z * z);
            pen.pipe(rail, z == h ? r : r * .8f, mat, 8, length(p.front() - p.back()) < .001f);
        }
        for (size_t i = 0; i + 1 < p.size(); ++i) {
            int n = std::max(1, int(std::ceil(length(p[i + 1] - p[i]) / gap)));
            for (int k = i ? 1 : 0; k <= n; ++k) {
                Vec3 q = lerp(p[i], p[i + 1], float(k) / n);
                pen.rod(q, q + Z * h, r, mat, 8);
                pen.box(q + Z * .008f, {.09f, .09f, .016f}, mat);
            }
            if (toe > 0) pen.bar(p[i] + Z * (toe * .5f + .01f), p[i + 1] + Z * (toe * .5f + .01f), .006f, toe, mat);
        }
    }

    uint32_t stones(const char* name, PartId part, Mat mat, int count, int subdivisions, float fracture) {
        uint32_t first = out.instances.size();
        for (int i = 0; i < count; ++i) {
            RockOptions o;
            o.part = part;
            o.material = mat;
            o.subdivisions = subdivisions;
            o.fracture_strength = fracture;
            o.fracture_planes = 14;
            prototype(name, geom_ops::make_displaced_rock(seed.child(name, i), Vec3(1), o));
        }
        return first;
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

// A three-bay gated overflow section. X runs along the dam axis and +Y is
// downstream. Tailwater is the z = 0 datum.
struct Spillway : Yard {
    static constexpr float crest = 7.8f, pool = 12.55f, pier_top = 14.3f, deck = 15.3f;
    static constexpr float apron = -2.6f, toe = 13.4f, basin_end = 27, wall_in = 12, wall_out = 13.5f;
    static constexpr float radius = 6.53f, trunnion_y = 5.6f, trunnion_z = 10.6f;
    static constexpr float bay = 6.4f, pier_half = 1.2f; // three clear bays between two piers
    static constexpr float sill = -.443f, lip = .42f;    // skin angles above the trunnion plane

    PartId mass = out.register_part("Ogee and stilling basin", "dam.spillway");
    PartId pier = out.register_part("Piers and training walls", "dam.pier");
    PartId gate = out.register_part("Radial gates", "dam.gate");
    PartId bridge = out.register_part("Road and hoist bridge", "dam.bridge");
    PartId hoist = out.register_part("Gate hoists", "dam.machinery");
    PartId crane = out.register_part("Stoplog gantry crane", "dam.crane");
    PartId rail = out.register_part("Guardrail and ladders", "dam.railing");
    PartId lake = out.register_part("Headpond", "water.reservoir");
    PartId tail = out.register_part("Tailwater", "water.river");
    PartId armour = out.register_part("Riprap", "terrain.rock");
    PartId road = out.register_part("Crest road", "road.asphalt");
    PartId verge = out.register_part("Embankment grass", "vegetation.grass");
    PartId boom = out.register_part("Debris boom", "dam.boom");

    float opening[3];
    Mat concrete, steel, dark, yellow, galv, rust, rope, asphalt, line, glass, cab, orange, water,
        foam, black;
    uint32_t rivet_id, grate_id;
    Mesh cast = mesh("Mass concrete"), works = mesh("Bridge concrete"), iron = mesh("Gate steelwork"),
         plant = mesh("Hoists and crane"), guard = mesh("Railings");
    CurveSet ropes;

    Spillway(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : Yard{a, s, e} {
        float open = clampf(p.get_float("gate_opening_m", .75f), 0, 3);
        opening[0] = 0;
        opening[1] = open;
        opening[2] = open * .55f;
        concrete = finish("Dam concrete", B::WeatheredConcrete, {.21f, .195f, .165f}, .24f, .87f);
        auto tint = p.get_string("gate_color", "grey_green");
        Vec3 paint = tint == "red_oxide" ? Vec3{.19f, .045f, .026f} : tint == "blue" ? Vec3{.05f, .1f, .16f}
                                                                                     : Vec3{.11f, .15f, .135f};
        steel = finish("Gate enamel", B::DefaultNeutral, paint, .16f, .5f, 0, .1f);
        dark = finish("Machinery grey", B::DefaultNeutral, {.12f, .13f, .135f}, .15f, .45f, 0, .12f);
        yellow = finish("Crane yellow", B::DefaultNeutral, {.61f, .33f, .022f}, .58f, .42f, 0, .15f);
        galv = finish("Weathered zinc", B::GalvanizedSteel, {.31f, .325f, .335f}, .3f, .52f, .7f);
        rust = finish("Scoured rail steel", B::RustedSteel, {.07f, .048f, .035f}, .12f, .72f, .1f);
        rope = finish("Greased wire rope", B::DefaultNeutral, {.045f, .043f, .04f}, .06f, .5f, .3f);
        asphalt = mat_id(B::AsphaltWeathered);
        line = finish("Road marking", B::DefaultNeutral, {.56f, .55f, .5f}, .55f, .7f);
        glass = mat_id(B::ArchitecturalGlass);
        black = mat_id(B::DarkInterior);
        cab = finish("Cab enamel", B::DefaultNeutral, {.55f, .55f, .52f}, .55f, .4f, 0, .15f);
        orange = finish("Boom floats", B::DefaultNeutral, {.62f, .13f, .018f}, .55f, .55f);
        water = turbid("Headpond surface", .05f, 2.4f, .05f);
        foam = turbid("Aerated tailwater", .16f, 5, .16f);
        rivet_id = rivets(gate, steel);
        grate_id = grating(bridge, galv);
        ropes.name = "Hoist ropes";
        ropes.type = CurveSet::CurveType::RoundBSpline;
        ropes.material = rope;
        ropes.part = hoist;
    }

    static float bay_x(int i) { return (i - 1) * (bay + 2 * pier_half); }

    // Overflow profile: WES crest, 0.78:1 face, then the bucket.
    static float ogee(float y) {
        if (y < 0) return crest - .55f * std::pow(-y / 2.2f, 2.2f);
        constexpr float tangent = 5.5f, slope = 1.0f;
        auto weir = [](float t) { return crest - .137f * std::pow(t, 1.85f); };
        float z = y < tangent ? weir(y) : weir(tangent) - slope * (y - tangent);
        float lift = smoothstep(9.2f, 13.4f, y);
        return std::max(apron, z) + .22f * lift * (1 - smoothstep(13.4f, 14.6f, y));
    }

    static float bend(float y) { return 17 * std::pow(std::max(0.f, y - 46) / 100, 1.7f) * (y > 46); }

    static float wall_top(float y) {
        return y < 10.5f ? deck : std::max(2.95f, deck - .918f * (y - 10.5f));
    }

    void earth() {
        auto& h = out.terrain_hint;
        h.patch_radius = 92;
        h.slope_deg = 0;
        h.relief_amplitude = .35f;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 23;
        h.grass_density = 1.5f;
        h.preferred_target_z = 7.2f;
        h.preferred_camera_dist = 60;
        grade(Kind::EmbankmentBerm, {0, 95, 0}, {95, 110}, 2.3f, 6);
        for (float s : sides) grade(Kind::EmbankmentBerm, {s * 84, -42, 0}, {14, 44}, 17, 24);
        grade(Kind::EmbankmentBerm, {0, -84, 0}, {98, 12}, 18, 26);
        grade(Kind::EmbankmentBerm, {0, 1.5f, 0}, {110, 6.5f}, 15.02f, 18, mat_id(B::GravelRoad));
        grade(Kind::ChannelTrough, {0, -2, 0}, {wall_out - .3f, 29.2f}, apron - .9f, .25f, mat_id(B::DampSoil));
        // The outlet channel widens and bends away once clear of the armour.
        for (float y = 34; y < 180; y += 9)
            grade(Kind::ChannelTrough, {bend(y), y, 0}, {9.5f + .03f * y, 8}, -2.4f, 7.5f, mat_id(B::DampSoil));
    }

    void overflow() {
        Pen pen{&cast, mass};
        // The rounded crest and chute follow equal steps in arc length.
        std::vector<Vec2> arc;
        for (float y = -2.2f; y < 15; y += .02f) arc.push_back({y, ogee(y)});
        std::vector<Vec2> even{arc.front()};
        for (Vec2 q : arc)
            if (length(q - even.back()) >= .17f) even.push_back(q);
        int rows = even.size() - 1;
        for (int b = 0; b < 3; ++b)
            pen.grid(int(8.1f / .17f), rows, concrete, [&](float u, float v) {
                Vec2 q = even[std::lround(v * rows)];
                float x = bay_x(b) + (u - .5f) * 8;
                // Formed lift joints leave shallow steps down the chute.
                float joint = 1 - smoothstep(.0f, .1f, std::abs(std::remainder(q.x, 1.9f)));
                return Vec3{x, q.x, q.y - .012f * joint + .008f * noise({x, q.x, 0}, 2)};
            });
        pen.grid(100, 30, concrete, [&](float u, float v) {
            return Vec3{lerpf(-wall_in, wall_in, u), -2.2f - .25f * (1 - v), lerpf(-3, ogee(-2.2f), v)};
        });
        // Chute blocks, floor and dentated end sill of the hydraulic-jump basin.
        pen.cast({0, 20.7f, apron - .5f}, {24.4f, 13, 1}, concrete, .6f);
        for (int i = 0; i < 11; ++i) pen.cast({-11 + i * 2.2f, 13.6f, apron + .5f}, {1, 1.4f, 1.1f}, concrete, .5f);
        for (int i = 0; i < 10; ++i) pen.cast({-9.9f + i * 2.2f, 19, apron + .7f}, {1.05f, 1.1f, 1.5f}, concrete, .5f);
        pen.cast({0, basin_end - .5f, apron + .55f}, {24.4f, 1.3f, 1.4f}, concrete, .4f);
    }

    void piers() {
        Pen pen{&cast, pier};
        for (float s : sides) {
            float x = s * (bay * .5f + pier_half);
            auto plan = [&](float half, float up, float down, float blunt) {
                std::vector<Vec2> p;
                for (int k = 0; k <= 14; ++k) {
                    float a = kPi + kPi * k / 14;
                    p.push_back({x + half * std::cos(a), up + 1.45f * half * std::sin(a)});
                }
                p.push_back({x + half, down - blunt});
                p.push_back({x + half * .55f, down});
                p.push_back({x - half * .55f, down});
                p.push_back({x - half, down - blunt});
                return p;
            };
            pen.prism(plan(pier_half, -4.6f, 9.4f, .8f), -3.2f, pier_top - .55f, concrete, .22f);
            // Corbelled cap under the bridge bearings.
            pen.prism(plan(pier_half + .12f, -4.6f, 9.5f, .8f), pier_top - .55f, pier_top, concrete, .3f);
            // Sheet-pile nosing on the ice line, bolted to the cast nose.
            Pen nose{&iron, pier};
            nose.grid(20, 24, rust, [&](float u, float v) {
                float a = kPi * (1.16f + .68f * u);
                return Vec3{x + (pier_half + .025f) * std::cos(a), -4.6f + 1.45f * (pier_half + .025f) * std::sin(a),
                            lerpf(9.5f, 13.4f, v)};
            });
            for (int k = 0; k < 14; ++k)
                for (float side : sides) {
                    float a = kPi * (1.5f + side * .31f);
                    Vec3 n = normalize(Vec3{std::cos(a) * 1.45f, std::sin(a), 0});
                    rivet(rivet_id, Mat4{}, Vec3{x + (pier_half + .03f) * std::cos(a),
                                                 -4.6f + 1.45f * (pier_half + .03f) * std::sin(a), 9.65f + k * .275f},
                          n, .028f);
                }
        }
        for (float s : sides) {
            // Training walls retain the embankment. Pour joints break each 4.5 m bay.
            float y = -7.6f;
            while (y < basin_end + .4f) {
                float next = std::min(basin_end + .5f, y + 4.4f);
                pen.grid(int((next - y) / .2f), 72, concrete, [&](float u, float v) {
                    float yy = lerpf(y + .012f, next - .012f, u);
                    return Vec3{s * wall_in, yy, lerpf(-3.2f, wall_top(yy), v)};
                }, s > 0);
                pen.grid(int((next - y) / .3f), 40, concrete, [&](float u, float v) {
                    float yy = lerpf(y + .012f, next - .012f, u);
                    return Vec3{s * wall_out, yy, lerpf(-3.2f, wall_top(yy), v)};
                }, s < 0);
                Vec3 a{s * (wall_in + wall_out) * .5f, y + .02f, wall_top(y) + .07f};
                Vec3 b{a.x, next - .02f, wall_top(next) + .07f};
                if (y < 10.5f && next > 10.5f) {
                    Vec3 m{a.x, 10.5f, deck + .07f};
                    coping(pen, a, m);
                    coping(pen, m, b);
                } else
                    coping(pen, a, b);
                y = next;
            }
            for (float end : {-7.6f, basin_end + .5f})
                pen.grid(8, 60, concrete, [&](float u, float v) {
                    return Vec3{s * lerpf(wall_in, wall_out, u), end, lerpf(-3.2f, wall_top(end), v)};
                }, (s > 0) == (end > 0));
        }
    }

    void coping(const Pen& pen, Vec3 a, Vec3 b) {
        pen.along(a, b).cast({}, {length(b - a), wall_out - wall_in + .16f, .18f}, concrete, .3f, .03f);
    }

    // Built at the trunnion, with the skin facing upstream (-Y).
    void radial_gate(int index) {
        float x0 = bay_x(index), half = bay * .5f - .03f;
        float turn = opening[index] / radius;
        Mat4 frame = at({x0, trunnion_y, trunnion_z}) * Mat4::rotation_x(-turn);
        Pen pen{&iron, gate};
        auto g = pen.in(frame);
        auto skin = [&](float a, float r) { return Vec3{0, -r * std::cos(a), r * std::sin(a)}; };
        for (float r : {radius, radius - .022f})
            g.grid(40, 36, steel, [&](float u, float v) {
                float x = (2 * u - 1) * half;
                // Plates dish slightly between the welded ribs.
                float dish = .006f * std::cos(kTwoPi * x / .64f);
                return X * x + skin(lerpf(sill, lip, v), r - dish);
            }, r == radius);
        for (float a : {sill, lip}) {
            Vec3 p = skin(a, radius - .05f), t = {0, std::sin(a), std::cos(a)};
            g.bar(p - X * half, p + X * half, .13f, .03f, steel, t);
        }
        auto arc = [&](float x, float r, float w, float depth) {
            constexpr int n = 14;
            for (int k = 0; k < n; ++k) {
                float a = lerpf(sill, lip, float(k) / n), b = lerpf(sill, lip, float(k + 1) / n);
                Vec3 p = X * x + skin(a, r), q = X * x + skin(b, r);
                g.bar(p, q, w, depth, steel, skin((a + b) * .5f, 1));
            }
        };
        int ribs = 11;
        for (int i = 0; i < ribs; ++i) {
            float x = lerpf(-half + .05f, half - .05f, float(i) / (ribs - 1));
            arc(x, radius - .11f, .016f, .17f);
            arc(x, radius - .2f, .11f, .016f);
            for (int k = 0; k < 26; ++k) {
                float a = lerpf(sill + .02f, lip - .02f, k / 25.f);
                rivet(rivet_id, frame, X * x + skin(a, radius), skin(a, 1), .017f);
            }
        }
        const float levels[] = {-.31f, -.02f, .29f};
        float arm = half * .62f;
        for (float a : levels) {
            // Plate girders carry the ribs to the arms.
            Vec3 n = skin(a, 1);
            Vec3 c = skin(a, radius - .46f);
            g.beam(c - X * half, c + X * half, .5f, .26f, steel, n);
            for (int k = 0; k < 15; ++k) {
                float x = lerpf(-half + .2f, half - .2f, k / 14.f);
                g.in(Mat4::from_basis(X, normalize(cross(n, X)), n, c + X * x)).box({}, {.014f, .22f, .44f}, steel);
                for (float e : sides)
                    rivet(rivet_id, frame, c + X * (x + .1f) - n * .255f + normalize(cross(n, X)) * (e * .08f), -n,
                          .016f);
            }
            for (float s : sides) {
                Vec3 far = c - n * .24f + X * (s * arm), hub = X * (s * (half - .32f)) + n * .42f;
                g.beam(far, hub, .3f, .24f, steel, X);
                Vec3 knee = lerp(far, hub, .1f);
                g.beam(knee, c - n * .24f + X * (s * (arm - .75f)), .14f, .12f, steel, X);
            }
        }
        for (float s : sides) {
            auto node = [&](int l, float t) {
                Vec3 n = skin(levels[l], 1);
                return lerp(skin(levels[l], radius - .7f) + X * (s * arm), X * (s * (half - .32f)) + n * .42f, t);
            };
            for (float t : {.18f, .45f, .7f})
                for (int l : {0, 1}) g.beam(node(l, t), node(l + 1, t), .13f, .1f, steel, X);
            for (int l : {0, 1}) {
                g.beam(node(l, .18f), node(l + 1, .45f), .1f, .09f, steel, X);
                g.beam(node(l + 1, .45f), node(l, .7f), .1f, .09f, steel, X);
            }
            // Cast hub, pin and yoke on the pier corbel.
            Vec3 hub = X * (s * (half - .32f));
            g.rod(hub - X * .3f, hub + X * .3f, .4f, steel, 28);
            g.rod(hub - X * .36f, hub + X * .36f, .17f, dark, 20);
            g.box(hub - Y * .35f, {.4f, .5f, .8f}, steel, .02f);
            Pen fixed{&iron, gate};
            Vec3 seat{x0 + s * (half - .3f), trunnion_y + .32f, trunnion_z};
            fixed.box(seat + Y * .28f, {.62f, .5f, 1.05f}, dark, .03f);
            for (float z : {-.38f, .38f})
                for (float e : {-.2f, .2f})
                    rivet(rivet_id, Mat4{}, seat + Vec3{e, -.0f, z}, -Y, .04f);
            Pen{&cast, pier}.cast(seat + Vec3{s * .05f, .95f, -.25f}, {.95f, 1.1f, 1.9f}, concrete, .25f);
            // Embedded side seal guides.
            fixed.grid(1, 24, dark, [&](float u, float v) {
                Vec3 p = skin(lerpf(sill - .03f, lip + .16f, v), radius - .3f + .5f * u);
                return Vec3{x0 + s * (bay * .5f - .006f), trunnion_y + p.y, trunnion_z + p.z};
            }, s > 0);
        }
        // Paired ropes rise from lifting lugs on the wet face.
        for (float s : sides)
            for (float d : {-.09f, 0.f, .09f}) {
                Path p;
                for (int k = 0; k <= 8; ++k)
                    p.push_back(frame.transform_point(X * (s * (half - .5f) + d) +
                                                      skin(lerpf(sill + .1f, lip, k / 8.f), radius + .045f)));
                p.push_back({x0 + s * (half - .5f) + d, -1.05f, deck + .55f});
                ropes.add_strand(p, std::vector<float>(p.size(), .017f));
            }
    }

    void bridges() {
        Pen pen{&works, bridge};
        // Hoist platform upstream, two-lane service road downstream.
        for (int i = 0; i < 3; ++i) {
            float x = bay_x(i), len = bay + 2 * pier_half - .03f;
            for (float y : {-1.75f, .35f, 1.95f, 3.6f, 5.25f, 6.9f})
                pen.cast({x, y, pier_top + .36f}, {len, .42f, .66f}, concrete, .35f, .025f);
            pen.cast({x, -1.75f, deck - .16f}, {len, .95f, .3f}, concrete, .35f);
            pen.cast({x, .3f, deck - .16f}, {len, .75f, .3f}, concrete, .35f);
            pen.cast({x, 4.4f, deck - .16f}, {len, 6.1f, .3f}, concrete, .4f);
            for (float y : {1.28f, 7.42f}) pen.cast({x, y, deck + .12f}, {len, .3f, .26f}, concrete, .3f);
            Pen{&plant, road}.grid(24, 14, asphalt, [&](float u, float v) {
                return Vec3{x + (u - .5f) * len, lerpf(1.43f, 7.27f, v), deck + .008f + .035f * (1 - std::abs(2 * v - 1))};
            });
            grate(grate_id, at({x, -.67f, deck}), bay - 1.6f, 1.15f);
        }
        for (float s : sides) {
            // Abutment slab ties the bridge to the crest.
            pen.cast({s * 12.75f, -1.4f, deck - .16f}, {1.6f, 5.5f, .34f}, concrete, .35f);
            Pen{&plant, road}.grid(70, 14, asphalt, [&](float u, float v) {
                float x = 11.5f + 34 * u, y = lerpf(1.43f, 7.27f, v);
                float ragged = .16f * noise({x, y, 4}, 1.4f) * std::abs(2 * v - 1);
                return Vec3{s * x, y + ragged, deck + .008f + .035f * (1 - std::abs(2 * v - 1)) -
                                                .24f * smoothstep(14, 20, x)};
            }, s < 0);
        }
        auto stripe = [&](float x, float y, float len, float w) {
            float drop = .24f * smoothstep(14, 20, std::abs(x));
            Pen{&plant, road}.box({x, y, deck + .043f - .035f * std::abs(y - 4.35f) / 2.92f - drop},
                                  {len, w, .006f}, line);
        };
        for (int i = -9; i <= 9; ++i) stripe(i * 4.f, 4.35f, 1.9f, .11f);
        for (int i = -18; i <= 18; ++i)
            for (float s : sides) stripe(i * 2.f, 4.35f + s * 2.55f, 1.9f, .09f);
        Pen g{&guard, rail};
        railing(g, {{-13.6f, 7.42f, deck + .25f}, {13.6f, 7.42f, deck + .25f}}, galv, .95f, 1.8f, .026f, 0);
        railing(g, {{-13.6f, 1.28f, deck + .25f}, {13.6f, 1.28f, deck + .25f}}, galv, .95f, 1.8f, .026f, 0);
        railing(g, {{-13.6f, -4.72f, deck + .02f}, {-13.6f, -7.4f, deck + .16f}}, yellow);
        railing(g, {{13.6f, -4.72f, deck + .02f}, {13.6f, -7.4f, deck + .16f}}, yellow);
        for (float s : sides) {
            Path p;
            for (float y : {8.f, 10.5f, 13.5f, 17.f, 20.5f, 24.f, basin_end + .3f})
                p.push_back({s * (wall_in + .75f), y, wall_top(y) + .16f});
            railing(g, p, galv, 1.07f, 1.7f, .022f, 0);
        }
        // Tapered steel lamp standards at the curb.
        for (int i : {-1, 1}) {
            Vec3 p{i * (bay * .5f + pier_half), 7.45f, deck + .25f};
            g.drum(p, .085f, .05f, 5.2f, galv, 12);
            g.pipe({p + Z * 5.1f, p + Vec3{0, -.3f, 5.42f}, p + Vec3{0, -1.3f, 5.5f}}, .035f, galv, 8);
            g.box(p + Vec3{0, -1.55f, 5.5f}, {.24f, .62f, .1f}, dark, .03f);
        }
    }

    void hoists() {
        Pen pen{&plant, hoist};
        for (int i = 0; i < 3; ++i) {
            float x = bay_x(i), z = deck;
            for (float s : sides) {
                Vec3 c{x + s * (bay * .5f - .55f), -1.05f, z + .62f};
                pen.box({c.x, c.y, z + .06f}, {1.15f, 1.35f, .12f}, dark, .01f);
                pen.rod(c - X * .33f, c + X * .33f, .33f, dark, 28);
                for (int k = 0; k < 9; ++k)
                    pen.rod(c + X * (-.28f + .07f * k), c + X * (-.245f + .07f * k), .352f, rope, 24);
                for (float e : sides) {
                    pen.rod(c + X * (e * .36f), c + X * (e * .4f), .45f, dark, 28);
                    pen.box(c + Vec3{e * .47f, 0, -.28f}, {.09f, .5f, .7f}, dark, .01f);
                }
                pen.box(c + Vec3{-s * .72f, 0, -.05f}, {.42f, .82f, .98f}, steel, .05f);
            }
            pen.rod({x - 2, -1.05f, z + .62f}, {x + 2, -1.05f, z + .62f}, .045f, galv, 14);
            for (float e : {-1.05f, 1.05f}) pen.box({x + e, -1.05f, z + .32f}, {.12f, .3f, .7f}, dark, .01f);
            // Central motor, brake and gear reducer.
            pen.box({x, -1.05f, z + .46f}, {.9f, .75f, .85f}, steel, .06f);
            pen.rod({x + .45f, -1.62f, z + .5f}, {x + .45f, -2.12f, z + .5f}, .2f, dark, 20);
            for (int k = 0; k < 9; ++k) {
                Vec3 d{std::cos(k * .7f), 0, std::sin(k * .7f)};
                pen.bar(Vec3{x + .45f, -1.66f, z + .5f} + d * .205f, Vec3{x + .45f, -2.05f, z + .5f} + d * .205f, .012f,
                        .03f, dark, d);
            }
            pen.box({x - 1.1f, -1.95f, z + .72f}, {.62f, .3f, 1.1f}, cab, .02f);
            pen.box({x - 1.1f, -2.11f, z + .86f}, {.4f, .012f, .5f}, dark, .003f);
            pen.pipe({{x - 1.1f, -1.95f, z + .1f}, {x - .4f, -1.95f, z + .06f}, {x + .45f, -1.8f, z + .06f}}, .03f, galv, 8);
        }
    }

    void gantry() {
        Pen pen{&plant, crane};
        const float x = 5.2f, z = deck;
        // Runway spans between piers on its own upstream girder.
        for (float y : {-4.15f, 1.0f})
            pen.bar({-13.6f, y, z + .14f}, {13.6f, y, z + .14f}, .075f, .13f, rust);
        Pen{&works, bridge}.cast({0, -4.15f, z - .28f}, {27.2f, .62f, .7f}, concrete, .4f);
        Pen{&works, bridge}.cast({0, -3.1f, z - .1f}, {27.2f, 1.75f, .16f}, concrete, .4f);
        for (float y : {-4.15f, 1.0f}) {
            pen.box({x, y, z + .58f}, {3.9f, .34f, .42f}, yellow, .02f);
            for (float e : sides) {
                for (float w : {-.42f, .42f}) {
                    Vec3 p{x + e * 1.45f + w, y, z + .39f};
                    pen.rod(p - Y * .07f, p + Y * .07f, .2f, dark, 20);
                }
                Vec3 foot{x + e * 1.5f, y, z + .8f}, head{x + e * 1.05f, y, z + 4.1f};
                pen.beam(foot, head, .36f, .28f, yellow, X);
                pen.box({x + e * 2.02f, y, z + .5f}, {.16f, .2f, .24f}, black, .04f);
            }
            pen.beam({x - 1.25f, y, z + 2.4f}, {x + 1.25f, y, z + 2.4f}, .22f, .16f, yellow);
            pen.beam({x - 1.4f, y, z + 4.2f}, {x + 1.4f, y, z + 4.2f}, .4f, .3f, yellow);
        }
        for (float e : sides) {
            pen.beam({x + e * .95f, -5.6f, z + 4.62f}, {x + e * .95f, 1.7f, z + 4.62f}, .56f, .26f, yellow);
            pen.box({x + e * .95f, -1.9f, z + 4.93f}, {.06f, 7.2f, .06f}, dark);
        }
        // Trolley, drum and hook block over the stoplog slot.
        pen.box({x, -3.2f, z + 5.1f}, {2.2f, 1.7f, .14f}, dark, .01f);
        pen.rod({x - .7f, -3.2f, z + 5.5f}, {x + .7f, -3.2f, z + 5.5f}, .28f, dark, 24);
        pen.box({x + .75f, -2.75f, z + 5.45f}, {.5f, .55f, .55f}, yellow, .04f);
        pen.box({x - .8f, -2.75f, z + 5.35f}, {.35f, .6f, .4f}, dark, .03f);
        pen.box({x, -3.2f, z + 2.3f}, {.5f, .24f, .42f}, yellow, .04f);
        pen.pipe({{x, -3.2f, z + 2.1f}, {x, -3.2f, z + 1.92f}, {x + .11f, -3.2f, z + 1.82f}, {x + .05f, -3.2f, z + 1.7f},
                  {x - .08f, -3.2f, z + 1.72f}}, .03f, dark, 8);
        for (float dx : {-.15f, .15f})
            for (float dy : {-.05f, .05f})
                ropes.add_strand({{x + dx, -3.2f + dy, z + 5.3f}, {x + dx, -3.2f + dy, z + 3.8f},
                                  {x + dx, -3.2f + dy, z + 2.45f}}, {.012f, .012f, .012f});
        // Operator's cab hangs on the downstream leg.
        Vec3 c{x - 1.75f, .55f, z + 3.05f};
        pen.box(c - Z * .85f, {1.2f, 1.4f, .1f}, yellow, .01f);
        pen.box(c + Z * .95f, {1.3f, 1.5f, .1f}, yellow, .02f);
        pen.box(c - Z * .5f, {1.16f, 1.36f, .65f}, yellow, .02f);
        for (float e : sides)
            for (float f : sides) pen.bar(c + Vec3{e * .55f, f * .65f, -.2f}, c + Vec3{e * .55f, f * .65f, .92f}, .07f, .07f, yellow);
        pen.box(c + Z * .36f, {1.08f, 1.28f, 1.05f}, black);
        for (float e : sides) {
            pen.box(c + Vec3{e * .562f, 0, .36f}, {.008f, 1.22f, 1.05f}, glass);
            pen.box(c + Vec3{0, e * .662f, .36f}, {1.02f, .008f, 1.05f}, glass);
        }
        railing(pen.as(crane), {{x + 1.45f, -5.3f, z + 4.9f}, {x + 1.45f, 1.5f, z + 4.9f}}, yellow, 1, 1.4f, .02f);
        pen.box({x + 1.27f, -1.9f, z + 4.87f}, {.5f, 6.9f, .03f}, galv);
        // Rung ladder up the downstream frame.
        for (float e : {-.22f, .22f}) pen.rod({x + 1.9f + e, 1.25f, z + .8f}, {x + 1.9f + e, 1.25f, z + 5.8f}, .02f, yellow, 8);
        for (int k = 0; k < 16; ++k)
            pen.rod({x + 1.68f, 1.25f, z + 1 + k * .3f}, {x + 2.12f, 1.25f, z + 1 + k * .3f}, .012f, yellow, 6);
        railing(Pen{&guard, rail}, {{-13.6f, -4.62f, deck + .02f}, {13.6f, -4.62f, deck + .02f}}, yellow, 1.07f, 1.7f);
    }

    // Boils over the jump, long windrows of foam and dark upwelling slicks.
    float froth(float x, float y) const {
        float warp = noise({x, y, 1}, .33f);
        Vec3 q{x + 1.7f * warp, y * .42f + 1.1f * noise({x, y, 6}, .5f), 2};
        float web = 1 - std::abs(noise(q, 1.25f, 5)) * 3.6f;
        float cells = noise({x, y, 8}, 1.9f, 4);
        float out_flow = 0;
        for (int b = 0; b < 3; ++b) {
            float d = std::abs(x - bay_x(b) - .8f * warp) - bay * .5f;
            float side = 1 - smoothstep(-.7f, 1.6f + .16f * (y - toe), d);
            float force = saturate(opening[b] * 1.7f);
            out_flow = std::max(out_flow, side * force * std::exp(-std::max(0.f, y - toe - 1.4f) / (8 + 9 * force)));
        }
        float calm = .16f + .84f * out_flow;
        return saturate(1.75f * out_flow * out_flow + calm * (.95f * web - .26f) + .8f * out_flow * cells -
                        .25f * smoothstep(25, 60, y));
    }

    void waters() {
        Mesh river = mesh("Tailwater");
        Pen r{&river, tail};
        r.grid(120, 260, foam, [&](float u, float v) {
            float y = 9.6f + 158 * v * (.22f + .78f * v * v);
            float half = y < basin_end ? wall_in + .15f : 12.3f + 7 * smoothstep(basin_end, 33, y) + .03f * (y - 27);
            float x = bend(y) + (2 * u - 1) * half;
            float f = froth(x, y), near = std::exp(-std::max(0.f, y - toe) / 7);
            float boil = noise({x, y, 3}, .8f, 4) * (.12f + .5f * near * f) + .06f * noise({x, y, 5}, 3) * f;
            return Vec3{x, y, boil + .1f * near * f};
        });
        out.meshes.push_back(std::move(river));

        Mesh sheet = mesh("Gate discharge");
        Pen s{&sheet, tail};
        for (int b = 0; b < 3; ++b) {
            if (opening[b] < .05f) continue;
            float depth = opening[b] * .62f;
            s.grid(44, 110, foam, [&](float u, float v) {
                float y = lerpf(-.35f, 14.4f, v), x = (u - .5f) * (bay - .04f);
                float thin = depth * lerpf(1, .42f, smoothstep(0, 7, y));
                float rough = noise({x + bay_x(b), y * .25f, 9}, 2.6f, 4) * (.02f + .13f * smoothstep(1.5f, 9, y));
                float dy = ogee(y + .1f) - ogee(y - .1f);
                Vec3 n = normalize(Vec3{0, -dy, .2f});
                return Vec3{bay_x(b) + x, y, ogee(y)} + n * (thin + rough);
            });
        }
        if (!sheet.empty()) out.meshes.push_back(std::move(sheet));

        Mesh top = mesh("Headpond");
        Pen h{&top, lake};
        auto swell = [&](float x, float y) {
            return pool + .035f * noise({x, y * 1.6f, 0}, .45f, 4) - .05f * std::exp(-(y + 1) * (y + 1) * .3f);
        };
        h.grid(120, 90, water, [&](float u, float v) {
            float t = 2 * u - 1, x = 76 * t * (.35f + .65f * t * t);
            float y = -2 - 74 * (1 - v) * (.3f + .7f * (1 - v));
            return Vec3{x, y, swell(x, y)};
        });
        for (int b = 0; b < 3; ++b)
            h.grid(30, 10, water, [&](float u, float v) {
                float x = bay_x(b) + (u - .5f) * bay, y = lerpf(-2, -.42f, v);
                return Vec3{x, y, swell(x, y)};
            });
        out.meshes.push_back(std::move(top));
    }

    void debris_boom() {
        Mesh m = mesh("Boom float");
        Pen pen{&m, boom};
        pen.in(Mat4::rotation_y(kHalfPi)).drum({0, 0, -.62f}, .23f, .23f, 1.24f, orange, 20);
        for (float e : sides) {
            pen.rod({e * .62f, 0, 0}, {e * .7f, 0, 0}, .1f, galv, 12);
            pen.rod({e * .3f, 0, 0}, {e * .34f, 0, 0}, .238f, rope, 20);
        }
        auto id = prototype("Boom float", std::move(m));
        Path cable;
        auto lay = [&](float t) {
            float x = lerpf(-46, 46, t);
            return Vec3{x, -17.5f - 8 * (1 - std::pow(x / 46, 2.f)) + .4f * noise({x, 0, 0}, .2f), pool + .05f};
        };
        for (int i = 0; i < 61; ++i) {
            float t = (i + .5f) / 61;
            Vec3 p = lay(t), d = lay(t + .004f) - lay(t - .004f);
            float bob = .05f * noise(p, .8f);
            out.instances[id].add(at(p + Z * bob) * Mat4::rotation_z(std::atan2(d.y, d.x)) * Mat4::rotation_x(9 * bob));
            cable.push_back(p + Z * bob);
        }
        ropes.add_strand(cable, std::vector<float>(cable.size(), .02f));
    }

    void rocks() {
        uint32_t first = stones("Quarry stone", armour, mat_id(B::SierraGranite), 7, 2, .5f);
        Rng rng(seed.child("riprap"));
        auto drop = [&](float x, float y, float size, float wet) {
            float z = geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
            Vec3 tint = z < .25f ? Vec3{.5f, .52f, .45f} : Vec3{.92f, .88f, .82f};
            stone(first, 7, rng, {x, y, z + size * .12f}, size, wet, tint);
        };
        for (int i = 0; i < 4200; ++i) {
            // Wave protection upstream and scour armour beside the outlet channel.
            float s = rng.chance(.5f) ? 1.f : -1.f;
            float t = rng.uniform(), q = rng.uniform(), size = .2f + .34f * rng.uniform() * rng.uniform();
            if (i % 5 < 2)
                drop(s * lerpf(wall_out + .2f, 46, t), lerpf(-10.5f, -6.2f, q), size, .1f);
            else {
                float y = lerpf(basin_end + .6f, 92, t * (.35f + .65f * t));
                float ragged = 1.6f * noise({s * 9, y, 0}, .3f) + .03f * y;
                drop(bend(y) + s * (ragged + lerpf(11, 17, q)), y, size * 1.15f, .2f);
            }
        }
        for (int i = 0; i < 700; ++i) {
            float s = rng.chance(.5f) ? 1.f : -1.f;
            float y = rng.range(9, basin_end + 1), x = wall_out + .1f + 1.7f * std::pow(rng.uniform(), 1.6f);
            float size = rng.range(.12f, .34f);
            drop(s * x, y, size, 0);
        }
        // Tussocks on the downstream face, thinning toward the gravel crest.
        CurveSet live, dry;
        live.name = dry.name = "Slope grass";
        live.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        live.part = dry.part = verge;
        Prototype tuft;
        tuft.name = "Bunchgrass";
        for (int i = 0; i < 70; ++i) {
            Vec2 d = rng.disk();
            float h = rng.range(.14f, .36f), shade = rng.range(-.7f, .7f);
            Vec3 b{d.x * .12f, d.y * .12f, -.03f}, lean{d.x * .2f, d.y * .2f, 0};
            (rng.chance(.6f * lush) ? live : dry)
                .add_strand({b, b + lean * .4f + Z * (h * .6f), b + lean + Z * h}, {.0032f, .0026f, .0004f}, shade);
        }
        tuft.curves = {live, dry};
        uint32_t id = out.instances.size();
        uint32_t proto = out.add_prototype(std::move(tuft));
        out.instances.emplace_back().prototype_index = proto;
        for (int i = 0; i < 24000; ++i) {
            float s = rng.chance(.5f) ? 1.f : -1.f;
            float x = s * rng.range(wall_out + .4f, 56), y = 8.6f + 62 * std::pow(rng.uniform(), 1.4f);
            float yaw = rng.uniform() * kTwoPi, size = rng.range(.6f, 1.6f);
            if (std::abs(x - bend(y)) < 18 + .04f * y && y > basin_end) continue;
            if (noise({x, y, 0}, .35f) < -.12f + .1f * rng.uniform()) continue;
            float z = geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.7f, 1.2f));
            out.instances[id].add(at({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
    }

    // Lift lines, runoff, lime and biological growth on the exposed concrete.
    Vec4 stain(Vec3 p, Vec3 n, SurfaceAttrs& a) const {
        bool chute = std::abs(p.x) < wall_in - .05f && p.y > -2.3f && p.y < 15 && n.z > .25f && p.z < crest + .1f;
        bool wall = std::abs(n.z) < .4f;
        float water = p.y < -.5f ? p.z - pool : p.z - .1f;
        float broad = noise(p, .45f), mottled = noise(p, 2.1f, 4);
        Vec3 pour{std::floor(p.x / 2.4f), std::floor(p.y / 4.4f), std::floor(p.z / 1.5f)};
        Vec4 c{.235f, .218f, .184f, .255f};
        c = c * (1 + .28f * (value_noise(pour + offset) - .5f) + .3f * broad + .16f * mottled);
        float across = std::abs(n.x) > .6f ? p.y : p.x;
        float runs = fbm(offset + Vec3{across * 2.7f, chute ? p.y * .12f : p.z * .1f, 3}, 4);
        float drip = smoothstep(.02f, .42f, runs) * (wall ? 1 : chute ? .95f : .2f);
        Vec4 soot{.062f, .06f, .047f, .1f}, lime{.43f, .41f, .36f, .43f}, algae{.034f, .043f, .019f, .15f};
        c = mix(c, soot, grime * .8f * drip);
        if (wall) {
            float lift = std::abs(std::remainder(p.z - .4f, 1.5f));
            c = c * (1 - .42f * (1 - smoothstep(.006f, .04f, lift)));
            float leach = smoothstep(.3f, .5f, fbm(offset + Vec3{across * 5, p.z * .25f, 7}, 3));
            c = mix(c, lime, .55f * grime * leach * smoothstep(-.1f, -.7f, std::remainder(p.z - .4f, 1.5f)));
        }
        if (chute) {
            // Worn aggregate where flow scours, black crust along the dry margins.
            float edge = 1e3f;
            for (int b = 0; b < 3; ++b) edge = std::min(edge, std::abs(std::abs(p.x - bay_x(b)) - bay * .5f));
            float crust = smoothstep(1.2f, .1f, edge + .7f * mottled) + smoothstep(3.4f, .4f, p.z + mottled);
            c = mix(c, algae, saturate(.72f * crust + .3f * runs) * (.5f + .5f * grime));
            a.moisture = saturate(.3f + .5f * drip + .4f * crust);
        }
        float band = smoothstep(1.7f, .15f, water + .8f * noise({across, 0, 2}, 1.1f)) * smoothstep(-.4f, .1f, water + .3f);
        if (water < 2.2f && !chute) {
            c = mix(c, algae, .88f * band);
            a.moisture = std::max(a.moisture, .75f * band);
        }
        a.height_above_ground = std::max(.35f, water);
        a.wear *= .35f;
        return c;
    }

    void complete() {
        for (auto* m : {&cast, &works, &iron, &plant, &guard}) out.meshes.push_back(std::move(*m));
        out.curves.push_back(std::move(ropes));
        geom_ops::populate_surface_attrs(out);
        part_attrs(.3f);
        for (auto& m : out.meshes) {
            if (m.name == "Mass concrete" || m.name == "Bridge concrete")
                paint(m, [&](Vec3 p, Vec3 n, SurfaceAttrs& a) { return stain(p, n, a); });
            else if (m.name == "Headpond")
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    a = {};
                    a.sky_exposure = 0;
                    float silt = noise(p, .08f, 4);
                    return Vec4{.019f, .034f, .029f, .008f} * (1 + .7f * silt);
                });
            else if (m.name == "Tailwater" || m.name == "Gate discharge")
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    a = {};
                    a.sky_exposure = 0;
                    float f = m.name == "Tailwater"
                                  ? froth(p.x, p.y)
                                  : saturate(smoothstep(.4f, 6.5f, p.y) * .95f +
                                             .55f * noise({p.x, p.y * .13f, 4}, 2.3f, 4) * smoothstep(-.5f, 2, p.y));
                    f *= .82f + .5f * noise(p, 4.5f, 3);
                    return mix({.024f, .041f, .034f, .012f}, {.64f, .67f, .66f, .5f}, saturate(f));
                });
        }
    }

    void build() {
        earth();
        overflow();
        piers();
        for (int i = 0; i < 3; ++i) radial_gate(i);
        bridges();
        hoists();
        gantry();
        waters();
        debris_boom();
        rocks();
        complete();
        // Frame the structure. Water and banks continue well past it.
        out.bounds = {{-wall_out - .5f, -7.6f, -.5f}, {wall_out + .5f, basin_end + .5f, deck + 5.9f}};
        out.estimated_mass_kg = 9.6e6;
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
    out.asset_name = "concrete_spillway_gate_bay";
    out.category = "structure.maritime";
    Spillway(out, seed, env, params).build();
    trim(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("concrete_spillway_gate_bay", "structure.maritime",
                    "Gated ogee spillway bays with radial gates, hoist bridge, gantry crane and stilling basin",
                    generate_asset)
