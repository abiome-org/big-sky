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

// Lower gates of a barge lock. The channel runs along Y and the closed leaves
// point upstream (-Y) into the head they retain. Coping stands just above grade.
struct Lock : Yard {
    static constexpr float clear = 4, wall = 7, reach = 10, cope = .42f, floor = -8.4f;
    static constexpr float quoin_y = -.6f, rise = 1.62f, leaf_top = .1f;

    PartId walls = out.register_part("Chamber walls", "lock.wall");
    PartId edge = out.register_part("Safety edge marking", "lock.marking");
    PartId gate = out.register_part("Miter gate leaves", "lock.gate");
    PartId walk = out.register_part("Gate walkway", "lock.walkway");
    PartId ram = out.register_part("Hydraulic strut actuators", "lock.actuator");
    PartId fittings = out.register_part("Bollards and ladders", "lock.mooring");
    PartId rail = out.register_part("Railings", "lock.railing");
    PartId kiosk = out.register_part("Control kiosk", "building.kiosk");
    PartId upper = out.register_part("Upper pool", "water.canal");
    PartId lower = out.register_part("Lower pool", "water.canal");
    PartId paving = out.register_part("Lockside paving", "road.pavement");
    PartId armour = out.register_part("Bank stone", "terrain.rock");
    PartId verge = out.register_part("Bank grass and reeds", "vegetation.grass");

    float high, low, leaf, swing;
    Mat concrete, steel, rust, yellow, galv, black, iron, chrome, timber, white, roof, glass, red,
        green, water, brick;
    uint32_t rivet_id, grate_id;
    Mesh cast = mesh("Lock concrete"), slabs = mesh("Lockside slabs"), work = mesh("Gate leaves"),
         plant = mesh("Lock equipment"), guard = mesh("Handrails");
    CurveSet cables;

    Lock(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p) : Yard{a, s, e} {
        high = clampf(p.get_float("upper_level", -.95f), -2.4f, -.5f);
        low = clampf(p.get_float("lower_level", -4.4f), -6.5f, high - .4f);
        swing = std::atan2(rise, clear + .12f);
        leaf = std::hypot(rise, clear + .12f);
        concrete = finish("Lock wall concrete", B::WeatheredConcrete, {.21f, .195f, .165f}, .24f, .86f);
        steel = finish("Tarred gate steel", B::DefaultNeutral, {.034f, .038f, .039f}, .055f, .46f, 0, .12f);
        rust = finish("Pitted rust", B::DefaultNeutral, {.062f, .047f, .036f}, .11f, .86f);
        yellow = finish("Safety yellow", B::DefaultNeutral, {.6f, .37f, .02f}, .58f, .5f, 0, .06f);
        galv = finish("Weathered zinc", B::GalvanizedSteel, {.31f, .325f, .335f}, .3f, .5f, .7f);
        iron = finish("Bollard black", B::DefaultNeutral, {.028f, .028f, .03f}, .04f, .42f, 0, .15f);
        chrome = finish("Piston rod", B::GalvanizedSteel, {.52f, .53f, .54f}, .6f, .16f, .95f);
        timber = finish("Wet oak", B::WeatheredTimber, {.075f, .058f, .04f}, .17f, .82f);
        white = finish("Kiosk panel", B::DefaultNeutral, {.56f, .56f, .52f}, .55f, .5f, 0, .08f);
        roof = finish("Kiosk roof", B::DefaultNeutral, {.075f, .083f, .088f}, .12f, .55f);
        red = finish("Signal red", B::DefaultNeutral, {.45f, .025f, .018f}, .45f, .42f, 0, .15f);
        green = finish("Signal green", B::DefaultNeutral, {.02f, .19f, .07f}, .15f, .42f, 0, .15f);
        brick = finish("Paver red", B::WeatheredRedBrick, {.12f, .078f, .062f}, .18f, .85f);
        glass = mat_id(B::ArchitecturalGlass);
        black = mat_id(B::DarkInterior);
        water = turbid("Canal surface", .045f, 3.1f, .045f);
        rivet_id = rivets(gate, steel);
        grate_id = grating(walk, galv);
        cables.name = "Hoses and staff lines";
        cables.type = CurveSet::CurveType::RoundBSpline;
        cables.material = iron;
        cables.part = ram;
    }

    static float half_width(float y) {
        float d = std::abs(y) - reach;
        return d < 0 ? clear + .95f : 4.2f + .87f * std::min(d, 7.f) + 6 * smoothstep(7, 12, d);
    }

    void earth() {
        auto& h = out.terrain_hint;
        h.patch_radius = 70;
        h.slope_deg = 0;
        h.relief_amplitude = .16f;
        h.ground_material = mat_id(B::MossLichen);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 16;
        h.grass_density = 2.2f;
        h.preferred_target_z = -1.1f;
        h.preferred_camera_dist = 33;
        grade(Kind::FlattenPad, {0, 0, 0}, {15, 18}, 0, 12);
        for (float s : sides) {
            float bed = s > 0 ? floor : floor + 3.4f, blend = s > 0 ? 7.5f : 5;
            for (float y = 27; y < 130; y += 12)
                grade(Kind::ChannelTrough, {0, s * y, 0}, {6.2f, 8}, bed, blend, mat_id(B::DampSoil));
            // Splayed approach walls hold the bank where the canal narrows.
            for (float e : sides) {
                Vec3 along = normalize(Vec3{e * .87f, s, 0}), in = normalize(Vec3{-e, s * .87f, 0});
                Vec3 c = Vec3{e * (clear + 3.6f), s * (reach + 4.1f), 0} + in * 1.75f;
                grade(Kind::ChannelTrough, c, {4.3f, 1.9f}, bed, .22f, mat_id(B::DampSoil));
                out.cutouts.back().axis_x = along;
                out.cutouts.back().axis_y = cross(Z, along);
            }
        }
        grade(Kind::ChannelTrough, {0, 0, 0}, {wall - .4f, reach - .35f}, floor - .4f, .25f, mat_id(B::DampSoil));
        grade(Kind::ChannelTrough, {0, 13, 0}, {4.75f, 3.6f}, floor, .2f, mat_id(B::DampSoil));
        grade(Kind::ChannelTrough, {0, -13, 0}, {4.75f, 3.6f}, floor + 3.4f, .2f, mat_id(B::DampSoil));
    }

    void chamber() {
        Pen pen{&cast, walls};
        pen.box({0, 0, floor - .3f}, {2 * wall, 2 * reach, .6f}, concrete, .02f);
        for (float s : sides) {
            // Mass wall behind, facing panels in front. Gaps form the gate
            // recess, ladder pocket and stoplog slots.
            auto block = [&](float y0, float y1, float x0, float x1, float z0, float z1, float step) {
                pen.cast({s * (x0 + x1) * .5f, (y0 + y1) * .5f, (z0 + z1) * .5f}, {x1 - x0, y1 - y0, z1 - z0}, concrete,
                         step, .02f);
            };
            float top = cope - .3f;
            block(-reach, reach, clear + .92f, wall, floor, top, .34f);
            const Vec2 faces[] = {{-reach, -8.75f}, {-8.35f, -5.55f}, {quoin_y + .02f, 3.9f}, {4.5f, 7.9f}, {8.3f, reach}};
            for (Vec2 f : faces) block(f.x, f.y, clear, clear + .95f, floor, top, .17f);
            // Coping stones, cut around the same openings.
            for (Vec2 f : faces) {
                int n = std::max(1, int(std::round((f.y - f.x) / 1.9f)));
                for (int i = 0; i < n; ++i) {
                    float a = lerpf(f.x, f.y, float(i) / n) + .006f, b = lerpf(f.x, f.y, float(i + 1) / n) - .006f;
                    Pen{&slabs, walls}.cast({s * (clear + .5f), (a + b) * .5f, cope - .15f}, {1.06f, b - a, .3f}, concrete,
                                            .25f, .025f);
                }
                Pen mark{&slabs, edge};
                mark.box({s * (clear + .13f), (f.x + f.y) * .5f, cope + .003f}, {.17f, f.y - f.x - .04f, .006f}, yellow);
                mark.box({s * (clear - .034f), (f.x + f.y) * .5f, cope - .085f}, {.012f, f.y - f.x - .04f, .13f}, yellow);
            }
            for (int i = 0; i < 10; ++i)
                Pen{&slabs, walls}.cast({s * (clear + 1.99f), -9 + 2.f * i, cope - .15f}, {1.93f, 1.985f, .3f}, concrete, .3f,
                                        .02f);
            // Hollow quoin.
            Pen q{&cast, walls};
            q.grid(10, 50, concrete, [&](float u, float v) {
                float a = kPi * (1 + .5f * u);
                return Vec3{s * (clear + .62f + .5f * std::cos(a)), quoin_y + .02f + .3f * std::sin(a),
                            lerpf(floor, top, v)};
            }, s < 0);
            // Oak rubbing strakes bolted along the chamber face.
            for (float z : {-.75f, -2.1f, -3.45f})
                for (Vec2 f : {Vec2{.4f, 3.75f}, Vec2{4.65f, 7.75f}}) {
                    Pen t{&plant, fittings};
                    t.box({s * (clear - .06f), (f.x + f.y) * .5f, z}, {.13f, f.y - f.x, .24f}, timber, .02f, .3f * noise({f.x, z, s}, 3));
                    for (float y = f.x + .25f; y < f.y; y += .7f)
                        rivet(rivet_id, Mat4{}, {s * (clear - .125f), y, z}, X * -s, .03f);
                }
            for (float e : sides) splay(s, e);
        }
        // Miter sill below the leaves.
        for (float s : sides) {
            Vec3 a{s * (clear + .1f), quoin_y + .35f, floor + .3f}, b{0, quoin_y - rise + .4f, floor + .3f};
            pen.bar(a, b, .6f, .7f, concrete);
        }
    }

    void splay(float s, float e) {
        Pen pen{&cast, walls};
        Vec3 a{s * clear, e * reach, 0}, b{s * (clear + 6.1f), e * (reach + 7), 0};
        Vec3 back = normalize(Vec3{s, -e * .87f, 0});
        float drop = e > 0 ? 3.6f : 1.35f, base = e > 0 ? floor : floor + 3.4f;
        auto top = [&](float t) { return cope - .15f - drop * smoothstep(.15f, 1, t); };
        for (float w : {0.f, .7f})
            pen.grid(54, 42, concrete, [&](float u, float v) {
                Vec3 p = lerp(a, b, u) + back * w;
                p.z = lerpf(base, top(u), v);
                return p;
            }, (s * e > 0) == (w == 0));
        pen.grid(1, 30, concrete, [&](float u, float v) {
            Vec3 p = b + back * (.7f * u);
            p.z = lerpf(base, top(1), v);
            return p;
        }, s * e > 0);
        for (int k = 0; k < 6; ++k) {
            float t0 = k / 6.f + .001f, t1 = (k + 1) / 6.f - .001f;
            Vec3 p = lerp(a, b, t0) + back * .35f + Z * (top(t0) + .07f);
            Vec3 q = lerp(a, b, t1) + back * .35f + Z * (top(t1) + .07f);
            Pen{&slabs, walls}.along(p, q).cast({}, {length(q - p), .84f, .16f}, concrete, .3f, .02f);
        }
        railing(Pen{&guard, rail}, {a + back * .5f + Z * (cope + .02f), lerp(a, b, .3f) + back * .5f + Z * (top(.3f) + .15f),
                                    lerp(a, b, .6f) + back * .5f + Z * (top(.6f) + .15f), b + back * .5f + Z * (top(1) + .15f)},
                galv, 1.07f, 1.5f, .022f, 0);
    }

    // Leaf coordinates: X from quoin to miter, +Y downstream, Z up.
    Mat4 leaf_frame(float s) const {
        Vec3 u = normalize(Vec3{-s * (clear + .12f), -rise, 0});
        Vec3 v = s > 0 ? cross(u, Z) * 1.f : cross(Z, u);
        if (v.y < 0) v = -v;
        return Mat4::from_basis(u, v, Z, {s * (clear + .12f), quoin_y, 0});
    }

    void gates() {
        for (float s : sides) {
            Mat4 frame = leaf_frame(s);
            Pen pen{&work, gate};
            auto g = pen.in(frame);
            float h = leaf_top - floor - .35f, mid = leaf_top - h * .5f, len = leaf - .08f;
            // Skin plates in three welded strakes on the wet face.
            for (int k = 0; k < 6; ++k) {
                float z0 = leaf_top - h * (k + 1) / 6, z1 = leaf_top - h * k / 6;
                for (int i = 0; i < 3; ++i)
                    g.box({len * (i + .5f) / 3, .012f + .004f * ((i + k) % 2), (z0 + z1) * .5f},
                          {len / 3 - .004f, .016f, z1 - z0 - .004f}, steel, 0, .5f * noise({s * i, float(k), 2}, 3));
            }
            const int girders = 9;
            const float depth = .46f;
            for (int k = 0; k <= girders; ++k) {
                float z = leaf_top - .06f - (h - .12f) * k / girders;
                g.box({len * .5f, depth * .5f, z}, {len, depth, .016f}, steel);
                g.box({len * .5f, depth, z}, {len, .018f, .19f}, steel, .004f);
                g.box({len * .5f, .03f, z}, {len, .014f, .16f}, steel);
                for (float x = .12f; x < len - .05f; x += .13f)
                    for (float e : sides) {
                        rivet(rivet_id, frame, {x, depth + .009f, z + e * .062f}, Y, .0155f);
                        if (z > high - .4f) rivet(rivet_id, frame, {x, .003f, z + e * .055f}, -Y, .0155f);
                    }
            }
            for (int i = 0; i <= 5; ++i) {
                // Vertical diaphragms with laced flanges.
                float x = lerpf(.12f, len - .1f, i / 5.f);
                g.box({x, depth * .5f, mid}, {.014f, depth - .02f, h - .1f}, steel);
                g.box({x, depth + .014f, mid}, {.17f, .014f, h - .05f}, steel);
                for (float z = leaf_top - .2f; z > floor + 2.9f; z -= .14f)
                    for (float e : sides) rivet(rivet_id, frame, {x + e * .056f, depth + .02f, z}, Y, .0155f);
                for (int k = 0; k < girders; ++k)
                    if (i < 5) {
                        float zz = leaf_top - .06f - (h - .12f) * (k + .5f) / girders;
                        g.box({x + .4f, .07f, zz}, {.01f, .1f, h / girders - .05f}, steel);
                    }
            }
            // Adjustable diagonals square the leaf under its own weight.
            float z_top = leaf_top - .25f, z_bottom = floor + .8f;
            for (float e : {-.09f, .09f}) {
                g.bar({.2f + e, depth + .034f, z_top}, {len - .2f + e, depth + .034f, z_bottom}, .1f, .014f, steel, Y);
                g.bar({len - .2f + e, depth + .05f, z_top}, {.2f + e, depth + .05f, z_bottom}, .1f, .014f, steel, Y);
            }
            g.box({.24f, depth + .05f, z_top}, {.5f, .02f, .42f}, steel, .004f);
            g.box({len - .24f, depth + .06f, z_top}, {.5f, .02f, .42f}, steel, .004f);
            // Quoin post, pintle strap, and the oak miter post.
            g.rod({.0f, .17f, floor + .1f}, {.0f, .17f, leaf_top + .18f}, .19f, steel, 24);
            g.rod({.0f, .17f, leaf_top + .18f}, {.0f, .17f, leaf_top + .62f}, .09f, rust, 18);
            g.box({len + .02f, .2f, mid}, {.16f, .42f, h}, timber, .02f);
            Pen fixed{&plant, ram};
            Vec3 pin = frame.transform_point({0, .17f, leaf_top + .46f});
            for (float t : {.55f, -.15f}) {
                Vec3 tail{s * (clear + 1.75f), quoin_y + t * 1.7f, cope + .07f};
                fixed.bar(pin, tail, .16f, .06f, steel);
                fixed.box(tail, {.42f, .36f, .12f}, steel, .015f);
                for (float e : sides)
                    for (float f : sides) rivet(rivet_id, Mat4{}, tail + Vec3{e * .14f, f * .11f, .06f}, Z, .03f);
            }
            fixed.drum(pin - Z * .05f, .17f, .17f, .1f, steel, 24);
            // Footway brackets, grating and rails.
            float deck = cope + .06f, inner = .02f, wide = .86f;
            for (int i = 0; i <= 5; ++i) {
                float x = lerpf(.3f, len - .04f, i / 5.f);
                g.bar({x, inner - .06f, deck - .08f}, {x, wide + .06f, deck - .08f}, .07f, .08f, steel);
                g.bar({x, depth, leaf_top - .5f}, {x, wide, deck - .12f}, .05f, .05f, steel, X);
                g.bar({x, .2f, leaf_top - .05f}, {x, .2f, deck - .1f}, .07f, .07f, steel, X);
            }
            for (float y : {inner - .05f, wide + .05f})
                g.box({len * .5f + .1f, y, deck - .055f}, {len - .15f, .05f, .12f}, yellow, .005f);
            grate(grate_id, frame * at({len * .5f + .13f, (inner + wide) * .5f, deck}), len - .22f, wide - inner);
            Pen r{&guard, walk, frame};
            for (float y : {inner - .03f, wide + .04f})
                railing(r, {{.42f, y, deck}, {len - .03f, y, deck}}, yellow, 1.1f, .95f, .021f, .1f);
            actuator(s, frame);
            // Paddle rack and spindle for the leaf sluice.
            g.box({len * .62f, -.12f, deck + .42f}, {.2f, .16f, .84f}, steel, .02f);
            g.rod({len * .62f, -.12f, deck + .8f}, {len * .62f, -.12f, deck + 1.35f}, .024f, rust, 10);
            g.rod({len * .62f, -.12f, deck - .1f}, {len * .62f, -.12f, high - 1}, .03f, rust, 10);
        }
    }

    void actuator(float s, const Mat4& frame) {
        Pen pen{&plant, ram};
        Vec3 lug = frame.transform_point({1.75f, .62f, cope + .3f});
        Vec3 root{s * (clear + 2.05f), 2.9f, cope + .52f}, d = normalize(lug - root);
        Vec3 gland = root + d * (length(lug - root) * .56f);
        pen.box({root.x, root.y + .1f, cope + .16f}, {.95f, 1.25f, .32f}, steel, .03f);
        for (float e : sides) pen.box({root.x + e * .24f, root.y, cope + .5f}, {.07f, .5f, .5f}, steel, .02f);
        pen.rod(root - X * .33f, root + X * .33f, .07f, chrome, 16);
        pen.rod(root - d * .16f, gland, .135f, galv, 28);
        pen.rod(root - d * .2f, root - d * .1f, .165f, steel, 28);
        pen.rod(gland - d * .14f, gland + d * .02f, .168f, steel, 28);
        pen.rod(gland, lug, .062f, chrome, 20);
        pen.rod(lug - Z * .22f, lug + Z * .14f, .08f, steel, 18);
        pen.box(lug, {.24f, .24f, .15f}, steel, .02f);
        for (float t : {.1f, .92f}) {
            Vec3 port = lerp(root, gland, t) + Z * .14f;
            pen.drum(port, .035f, .035f, .07f, steel, 10);
            Vec3 tail{s * (clear + 2.75f), 3.3f + .15f * t, cope + .1f};
            cables.add_strand({port + Z * .06f, port + Z * .22f, lerp(port, tail, .5f) + Z * .3f, tail + Z * .1f, tail},
                              std::vector<float>(5, .017f));
        }
        // Checker-plate covers over the hydraulic trench.
        for (int i = 0; i < 5; ++i)
            pen.box({s * (clear + 2.62f), 3.9f + i * .92f, cope + .006f}, {.46f, .9f, .012f}, galv, .003f, .2f * (i % 2));
        pen.box({s * (clear + 2.5f), 8.75f, cope + .55f}, {.7f, .5f, 1.1f}, white, .02f);
        pen.box({s * (clear + 2.14f), 8.75f, cope + .6f}, {.01f, .4f, .8f}, galv, .003f);
    }

    void bollard(Vec3 p) {
        Pen pen{&plant, fittings};
        pen.drum(p, .25f, .25f, .035f, iron, 28);
        pen.drum(p + Z * .035f, .15f, .125f, .34f, iron, 24);
        pen.drum(p + Z * .375f, .125f, .2f, .07f, yellow, 24);
        pen.drum(p + Z * .445f, .2f, .17f, .06f, yellow, 24);
        pen.drum(p + Z * .505f, .17f, .06f, .025f, yellow, 24);
        for (int k = 0; k < 6; ++k) rivet(rivet_id, Mat4{}, p + radial(k * kTwoPi / 6) * .2f + Z * .035f, Z, .022f);
    }

    void furniture() {
        Pen pen{&plant, fittings};
        for (float s : sides) {
            for (float y : {-9.2f, -7.f, 1.4f, 6.2f, 9.2f}) bollard({s * (clear + .62f), y, cope});
            // Recessed ladder and its grab hoops.
            float x = clear + .32f, y = 4.2f;
            for (float e : sides) {
                pen.bar({s * x, y + e * .21f, floor + 1}, {s * x, y + e * .21f, cope - .02f}, .06f, .014f, rust, Y);
                pen.pipe({{s * x, y + e * .27f, cope - .1f}, {s * x, y + e * .27f, cope + .75f},
                          {s * (x + .12f), y + e * .27f, cope + .92f}, {s * (x + .55f), y + e * .27f, cope + .92f},
                          {s * (x + .68f), y + e * .27f, cope + .78f}, {s * (x + .68f), y + e * .27f, cope}}, .022f, yellow, 10);
            }
            for (float z = floor + 1.2f; z < cope; z += .28f) pen.rod({s * x, y - .21f, z}, {s * x, y + .21f, z}, .013f, rust, 8);
            pen.box({s * (clear + .75f), y, cope - .06f}, {.5f, .6f, .1f}, concrete);
            // Staff gauge with alternating decimetre blocks.
            pen.box({s * (clear - .008f), 7.05f, -2.4f}, {.012f, .2f, 5.1f}, white);
            for (int k = 0; k < 25; ++k)
                pen.box({s * (clear - .017f), 7.05f + (k % 2 ? .045f : -.045f), -4.85f + k * .2f}, {.006f, .09f, .1f}, iron);
            // Line hooks set into the wall.
            for (float yy : {2.2f, 5.6f, 9.f})
                for (float z : {-1.5f, -2.85f}) {
                    pen.box({s * (clear - .008f), yy, z}, {.016f, .34f, .42f}, rust, .003f);
                    pen.rod({s * (clear - .05f), yy, z - .12f}, {s * (clear - .05f), yy, z + .12f}, .025f, rust, 10);
                    pen.rod({s * clear, yy, z}, {s * (clear - .05f), yy, z}, .02f, rust, 8);
                }
            railing(Pen{&guard, rail}, {{s * (wall - .12f), reach - .1f, cope}, {s * (wall - .12f), 1.f, cope}}, galv, 1.07f, 1.6f, .022f, 0);
            railing(Pen{&guard, rail}, {{s * (wall - .12f), -1.2f, cope}, {s * (wall - .12f), s > 0 ? -3.1f : -reach + .1f, cope}}, galv,
                    1.07f, 1.6f, .022f, 0);
        }
        // Lamps, traffic signal and lifebuoy.
        for (Vec3 p : {Vec3{-wall + .45f, -7.4f, cope}, Vec3{wall - .45f, 7.4f, cope}}) {
            float s = p.x > 0 ? -1.f : 1.f;
            pen.drum(p, .14f, .14f, .03f, galv, 20);
            pen.drum(p, .075f, .045f, 5.4f, galv, 14);
            pen.pipe({p + Z * 5.35f, p + Vec3{s * .3f, 0, 5.55f}, p + Vec3{s * 1.1f, 0, 5.62f}}, .03f, galv, 8);
            pen.box(p + Vec3{s * 1.35f, 0, 5.62f}, {.62f, .22f, .09f}, roof, .03f);
        }
        Vec3 sig{-wall + .6f, 6.4f, cope};
        pen.drum(sig, .05f, .05f, 2.7f, galv, 12);
        pen.box(sig + Z * 2.75f, {.3f, .22f, .8f}, iron, .03f);
        for (int k = 0; k < 2; ++k) {
            pen.rod(sig + Vec3{0, .11f, 2.95f - .4f * k}, sig + Vec3{0, .135f, 2.95f - .4f * k}, .1f, k ? green : red, 20);
            pen.box(sig + Vec3{0, .19f, 3.07f - .4f * k}, {.24f, .16f, .012f}, iron);
        }
        for (float s : sides) {
            Vec3 p{s * (wall - .25f), s > 0 ? 4.6f : 2.6f, cope};
            pen.drum(p, .03f, .03f, 1.25f, galv, 10);
            pen.box(p + Z * 1.3f, {.12f, .62f, .74f}, white, .03f);
            Path ring;
            for (int k = 0; k < 24; ++k) ring.push_back(p + Vec3{-s * .1f, .24f * std::cos(k * kTwoPi / 24), 1.3f + .24f * std::sin(k * kTwoPi / 24)});
            pen.pipe(ring, .05f, red, 10, true);
        }
    }

    void cabin() {
        Pen pen{&plant, kiosk};
        Vec3 c{wall - 1.25f, -5.2f, cope};
        const float w = 2.3f, d = 3.3f, h = 2.75f;
        pen.box(c + Z * .06f, {w + .25f, d + .25f, .12f}, concrete, .02f);
        pen.box(c + Z * .55f, {w, d, .9f}, white, .015f);
        pen.box(c + Z * (h - .16f), {w, d, .32f}, white, .015f);
        for (float e : sides)
            for (float f : sides) pen.box(c + Vec3{e * (w * .5f - .06f), f * (d * .5f - .06f), h * .5f}, {.12f, .12f, h}, white, .01f);
        // Glazed control room with a desk and chair silhouette inside.
        pen.box(c + Z * 1.02f, {w - .1f, d - .1f, .03f}, black);
        pen.box(c + Vec3{-.55f, 0, 1.12f}, {.6f, 2.2f, .2f}, roof, .03f);
        pen.box(c + Vec3{-.5f, -.4f, 1.42f}, {.05f, .6f, .36f}, black);
        pen.box(c + Vec3{.25f, .2f, 1.35f}, {.42f, .45f, .7f}, black, .06f);
        for (float e : sides) {
            int n = 3;
            for (int i = 0; i < n; ++i) {
                float y = c.y - d * .5f + .12f + (d - .24f) * (i + .5f) / n;
                pen.box({c.x + e * (w * .5f - .05f), y, c.z + 1.72f}, {.012f, (d - .24f) / n - .06f, 1.36f}, glass);
                if (i) pen.box({c.x + e * (w * .5f - .05f), y - (d - .24f) / n * .5f, c.z + 1.72f}, {.07f, .06f, 1.4f}, roof);
            }
            pen.box({c.x, c.y + e * (d * .5f - .05f), c.z + 1.72f}, {w - .26f, .012f, 1.36f}, glass);
            pen.box({c.x, c.y + e * (d * .5f - .04f), c.z + 1.72f}, {.06f, .07f, 1.4f}, roof);
            pen.box({c.x + e * (w * .5f - .03f), c.y, c.z + 1.02f}, {.1f, d - .2f, .05f}, roof, .01f);
            pen.box({c.x, c.y + e * (d * .5f - .03f), c.z + 1.02f}, {w - .2f, .1f, .05f}, roof, .01f);
        }
        pen.box(c + Vec3{.35f, d * .5f + .012f, 1.14f}, {.92f, .05f, 2.08f}, roof, .01f);
        pen.box(c + Vec3{.35f, d * .5f + .03f, 1.55f}, {.62f, .04f, .95f}, glass);
        pen.rod(c + Vec3{0, d * .5f + .05f, 1.05f}, c + Vec3{0, d * .5f + .05f, 1.35f}, .014f, galv, 8);
        pen.box(c + Z * (h + .05f), {w + .75f, d + .75f, .12f}, roof, .03f);
        pen.box(c + Z * (h + .13f), {w + .5f, d + .5f, .05f}, roof, .01f);
        pen.box(c + Vec3{.3f, -.7f, h + .38f}, {.75f, .55f, .45f}, white, .03f);
        pen.drum(c + Vec3{.3f, -.7f, h + .6f}, .2f, .2f, .015f, black, 20);
        pen.drum(c + Vec3{-.7f, .9f, h + .15f}, .018f, .012f, 1.9f, galv, 8);
        for (int k = 0; k < 3; ++k) pen.rod(c + Vec3{-.95f, .9f, h + 1.2f + .28f * k}, c + Vec3{-.45f, .9f, h + 1.2f + .28f * k}, .008f, galv, 6);
        pen.pipe({c + Vec3{w * .5f + .06f, d * .5f - .1f, h}, c + Vec3{w * .5f + .06f, d * .5f - .1f, .2f}, c + Vec3{w * .5f + .3f, d * .5f - .1f, .08f}}, .035f, roof, 10);
    }

    void surrounds() {
        // Block paving behind each wall breaks up into grass at its outer edge.
        Mesh m = mesh("Block paving");
        Pen pen{&m, paving};
        for (float s : sides)
            for (int j = 0; j < 101; ++j)
                for (int i = 0; i < 11; ++i) {
                    float x = wall + .11f + i * .202f + (j % 2) * .05f, y = -10 + j * .2f;
                    float fray = noise({s * x, y, 3}, .8f);
                    if (i > 7 && i - 7 > 3 * (fray + .65f)) continue;
                    float settle = .012f * noise({s * x, y, 1}, 2.f) - .05f * (i > 8);
                    pen.box({s * x, y, .035f + settle}, {.196f, .194f, .08f}, paver(i, j, s), 0,
                            .5f * (hash_float(i * 97 + j * 13 + (s > 0)) - .5f));
                }
        out.meshes.push_back(std::move(m));

        uint32_t first = stones("Bank stone", armour, mat_id(B::SierraGranite), 6, 2, .45f);
        Rng rng(seed.child("banks"));
        for (int i = 0; i < 2600; ++i) {
            float s = rng.chance(.5f) ? 1.f : -1.f, e = rng.chance(.62f) ? 1.f : -1.f;
            float y = reach + 6.6f + 42 * std::pow(rng.uniform(), 1.5f), span = rng.uniform();
            float shore = e > 0 ? lerpf(8.6f, 12.4f, span) : lerpf(8.3f, 11.f, span);
            float x = s * (shore + .8f * noise({s * 4, e * y, 0}, .35f));
            float size = .13f + .3f * rng.uniform() * rng.uniform();
            float z = geom_ops::sample_terrain_height(x, e * y, out.terrain_hint, out.cutouts, seed);
            float level = e > 0 ? low : high;
            if (z > level + 1.9f) continue;
            stone(first, 6, rng, {x, e * y, z + size * .15f}, size, .1f,
                  z < level + .2f ? Vec3{.45f, .5f, .4f} : Vec3{.85f, .82f, .75f});
        }
        reeds(rng);
    }
    Mat paver(int i, int j, float s) const { return i == 0 || i == 8 || hash_float(i * 53 + j * 7 + (s > 0 ? 3 : 0)) < .03f ? brick : concrete; }

    void reeds(Rng& rng) {
        for (int kind = 0; kind < 2; ++kind) {
            CurveSet live, dry;
            live.name = kind ? "Reed blades" : "Turf blades";
            dry.name = "Seeding stems";
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            live.part = dry.part = verge;
            int count = kind ? 40 : 75;
            for (int i = 0; i < count; ++i) {
                Vec2 d = rng.disk();
                float h = kind ? rng.range(.6f, 1.35f) : rng.range(.09f, .27f), shade = rng.range(-.7f, .7f);
                Vec3 b{d.x * .17f, d.y * .17f, -.04f}, lean = Vec3{d.x, d.y, 0} * (h * .42f);
                float w = kind ? .0055f : .0026f;
                (rng.chance((kind ? .8f : .72f) * lush) ? live : dry)
                    .add_strand({b, b + lean * .25f + Z * (h * .5f), b + lean * .7f + Z * (h * .85f), b + lean * 1.2f + Z * (h * .95f)},
                                {w, w * .9f, w * .55f, .0003f}, shade);
            }
            Prototype tuft;
            tuft.name = kind ? "Reed clump" : "Turf tuft";
            tuft.curves = {live, dry};
            uint32_t id = out.instances.size(), proto = out.add_prototype(std::move(tuft));
            out.instances.emplace_back().prototype_index = proto;
            for (int i = 0; i < (kind ? 1500 : 15000); ++i) {
                float s = rng.chance(.5f) ? 1.f : -1.f, e = rng.chance(.55f) ? 1.f : -1.f;
                float x = s * rng.range(kind ? 8.f : 7.3f, kind ? 12.f : 26.f), y = e * rng.range(kind ? 17.f : 0.f, 46);
                float yaw = rng.uniform() * kTwoPi, size = rng.range(.65f, 1.45f);
                float z = geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed);
                float level = e > 0 ? low : high;
                bool shore = z > level - .25f && z < level + .35f;
                if (kind ? !shore || noise({x, y, 5}, .25f) < .05f : z < level + .3f) continue;
                if (!kind && std::abs(y) < 10.2f && std::abs(x) < 8.9f) continue;
                if (!kind && noise({x, y, 0}, .5f) < -.24f + .2f * rng.uniform()) continue;
                InstanceState st;
                st.tint_scale = Vec3(rng.range(.7f, 1.2f));
                out.instances[id].add(at({x, y, z}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
            }
        }
    }

    // The closed leaves form the waterline boundary on both sides.
    float gate_line(float x) const { return quoin_y - rise * (1 - std::min(1.f, std::abs(x) / (clear + .12f))); }

    // Seepage at the miter and quoins, fading into drifting suds.
    float suds(float x, float y) const {
        float d = y - gate_line(x) - .5f;
        float seam = std::exp(-square(x / .55f)) + .7f * std::exp(-square((std::abs(x) - clear) / .4f));
        float lace = 1 - 4.4f * std::abs(noise({x, y * .7f, 5}, 1.6f, 4));
        return saturate((seam * std::exp(-d / 1.6f) * 1.4f + .34f * std::exp(-d / 5.5f)) * (.55f + .8f * lace));
    }
    static float square(float x) { return x * x; }

    void waters() {
        for (float e : sides) {
            Mesh m = mesh(e > 0 ? "Lower pool" : "Upper pool");
            Pen pen{&m, e > 0 ? lower : upper};
            pen.grid(70, 190, water, [&](float u, float v) {
                float t = 2 * u - 1, far = 125 * v * (.12f + .88f * v * v);
                float x0 = t * (clear + .9f), line = gate_line(x0) + (e > 0 ? .06f : -.01f);
                float y = line + e * far;
                float w = lerpf(clear + .9f, half_width(y), smoothstep(0, .15f, std::abs(y) - reach));
                float x = t * w;
                float ripple = .012f * noise({x, y, e}, 1.4f, 4) + (e > 0 ? .05f * suds(x, y) * noise({x, y, 2}, 4) : 0);
                return Vec3{x, y, (e > 0 ? low : high) + ripple};
            }, e < 0);
            out.meshes.push_back(std::move(m));
        }
        // Thin sheets leak past the seals and break up on the girders.
        Mesh leak = mesh("Seepage");
        Pen pen{&leak, lower};
        Rng rng(seed.child("leaks"));
        for (int i = 0; i < 26; ++i) {
            bool centre = i % 3 != 0;
            float side = i % 2 ? 1.f : -1.f;
            float x = centre ? side * rng.range(.02f, .2f) : side * rng.range(clear - .42f, clear - .12f);
            float z = rng.range(low + .5f, high - .1f), w = rng.range(.02f, .06f), throwout = rng.range(.15f, .5f);
            float y = gate_line(x) + .42f;
            pen.grid(3, 14, water, [&](float u, float v) {
                float fall = (z - low) * v;
                return Vec3{x + (u - .5f) * w * (1 + 2.4f * v), y + throwout * std::sqrt(v) + .02f * std::cos(u * 6), z - fall};
            });
        }
        leak.double_sided = true;
        out.meshes.push_back(std::move(leak));
    }

    Vec4 stain(Vec3 p, Vec3 n, SurfaceAttrs& a) const {
        bool deck = n.z > .6f;
        float level = p.y > gate_line(p.x) ? low : high, above = p.z - level;
        // Tow wash and floods wet the downstream walls a metre above the lower pool.
        float wetted = level == low ? low + .85f : high;
        float across = std::abs(n.x) > .6f ? p.y : p.x;
        float mottled = noise(p, 2.1f, 4);
        Vec4 c{.225f, .208f, .175f, .245f};
        c = c * (1 + .3f * noise(p, .5f) + .2f * mottled);
        c = c * (1 + .22f * (value_noise(Vec3{std::floor(p.x), std::floor(p.y / 1.99f), 3} + offset) - .5f));
        float runs = fbm(offset + Vec3{across * 3.1f, p.z * .12f, 3}, 4);
        Vec4 soot{.058f, .056f, .044f, .095f}, algae{.031f, .033f, .019f, .11f}, slime{.022f, .024f, .016f, .06f},
            ochre{.13f, .066f, .028f, .17f};
        if (deck) {
            c = mix(c, {.13f, .13f, .1f, .2f}, grime * .5f * smoothstep(-.05f, .35f, noise(p, 1.1f, 4)));
            float moss = smoothstep(.12f, .4f, noise(p, 3.1f, 4)) * smoothstep(5.4f, 6.8f, std::abs(p.x));
            c = mix(c, {.06f, .075f, .026f, .3f}, .6f * moss);
        } else {
            c = mix(c, soot, grime * .85f * smoothstep(-.05f, .38f, runs));
            float band = smoothstep(.55f, -.15f, p.z - wetted + .5f * noise(p, .9f, 4) + .14f * runs);
            // Hulls scour the growth thin at fender height.
            float coat = saturate(.6f + 1.25f * noise({across, p.z * .5f, 6}, .9f, 5) - .1f * (p.z - low));
            c = mix(c, algae, coat * band);
            c = mix(c, slime, .75f * smoothstep(1.3f, .1f, above + .5f * mottled));
            float lift = std::abs(std::remainder(p.z + .12f, 1.35f));
            c = c * (1 - .4f * (1 - smoothstep(.01f, .06f, lift)));
            float iron_run = smoothstep(.4f, .62f, fbm(offset + Vec3{across * 4, p.z * .2f, 9}, 3)) * smoothstep(-6, 0, p.z);
            c = mix(c, ochre, .65f * grime * iron_run);
            a.moisture = saturate(.65f * band);
        }
        a.height_above_ground = deck ? 1.2f : std::max(.45f, p.z - wetted + .4f);
        a.wear *= .35f;
        return c;
    }

    void complete() {
        for (auto* m : {&cast, &slabs, &work, &plant, &guard}) out.meshes.push_back(std::move(*m));
        out.curves.push_back(std::move(cables));
        geom_ops::populate_surface_attrs(out);
        part_attrs(.35f);
        for (auto& m : out.meshes) {
            if (m.name == "Lock concrete")
                paint(m, [&](Vec3 p, Vec3 n, SurfaceAttrs& a) { return stain(p, n, a); });
            else if (m.name == "Lockside slabs") {
                m.vertex_albedo.clear();
                for (auto& a : m.attrs) a.height_above_ground = 1.5f;
                for (size_t i = 0; i < m.positions.size(); ++i)
                    m.attrs[i].color_jitter = clampf(1.1f * noise(m.positions[i], 1.3f, 4) - .2f, -1, 1);
            } else if (m.name == "Gate leaves") {
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    float n = noise(m.positions[i], 2.3f, 4), up = m.positions[i].z - low;
                    m.attrs[i].height_above_ground = up;
                    m.attrs[i].moisture = .6f * smoothstep(1.4f, .1f, up + n);
                    m.attrs[i].wear = saturate(grime * (.75f + 1.6f * n));
                }
            } else if (m.name == "Seepage" || m.name.ends_with("pool"))
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    a = {};
                    a.sky_exposure = 0;
                    if (m.name == "Seepage") return Vec4{.42f, .45f, .44f, .36f} * (.65f + .7f * value_noise(p * 21));
                    float silt = 1 + .6f * noise(p, .16f, 4);
                    if (m.name == "Lower pool")
                        return mix(Vec4{.032f, .037f, .021f, .018f} * silt, {.55f, .56f, .5f, .45f}, suds(p.x, p.y));
                    // Duckweed gathers against the leaves and in the lee of the walls.
                    float d = gate_line(p.x) - p.y, near = std::exp(-d / 1.1f) + .55f * smoothstep(1.2f, .2f, half_width(p.y) - .9f - std::abs(p.x));
                    float weed = smoothstep(.5f, .62f, near * .62f + .75f * noise(p, 1.1f, 5) + .12f);
                    a.moisture = 0;
                    return mix(Vec4{.027f, .034f, .02f, .015f} * silt, {.075f, .13f, .022f, .42f}, .85f * weed);
                });
        }
    }

    void build() {
        earth();
        chamber();
        gates();
        furniture();
        cabin();
        waters();
        surrounds();
        complete();
        out.bounds = {{-wall - .8f, -reach - 1.2f, low}, {wall + .8f, reach + 1.6f, 3.6f}};
        out.estimated_mass_kg = 4.1e6;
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
    out.asset_name = "canal_lock_miter_gate";
    out.category = "structure.maritime";
    Lock(out, seed, env, params).build();
    trim(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("canal_lock_miter_gate", "structure.maritime",
                    "Navigation lock head with riveted miter gates, footway, strut actuators and control kiosk",
                    generate_asset)
