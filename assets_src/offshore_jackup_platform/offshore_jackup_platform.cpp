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

// Wind sea and swell on a polar mesh. Waves shorter than the local cell are
// left to the ripple normals of the water material.
struct Sea {
    struct Train {
        Vec2 dir;
        float k, amp, phase, length;
    };
    std::vector<Train> trains;

    Sea(Seed seed, float heading, float height) {
        for (int i = 0; i < 34; ++i) {
            Rng rng(seed.child("wave", i));
            float length = .55f * std::pow(1.125f, float(i)) * rng.range(.93f, 1.07f);
            float spread = rng.normal(0, .62f), a = heading + spread;
            float share = std::pow(length / 30, .92f) * rng.range(.5f, 1.2f);
            trains.push_back({{std::cos(a), std::sin(a)}, kTwoPi / length, height * share, rng.uniform() * kTwoPi, length});
        }
    }
    Vec3 surface(float x, float y, float cell = 0) const {
        Vec3 p{x, y, 0};
        for (auto& t : trains) {
            float keep = cell > 0 ? smoothstep(2.2f, 5, t.length / cell) : 1;
            if (keep <= 0) continue;
            float w = t.k * (t.dir.x * x + t.dir.y * y) + t.phase, a = t.amp * keep;
            p.z += a * std::sin(w);
            p.x += .8f * a * t.dir.x * std::cos(w);
            p.y += .8f * a * t.dir.y * std::cos(w);
        }
        return p;
    }
    // Rings widen geometrically once past the finely divided centre.
    template <class Foam>
    Mesh mesh(const char* name, PartId part, Mat clear, Mat aerated, Vec3 tint, float extent, float step, int spokes,
              float growth, Foam foam) const {
        Mesh m;
        m.name = name;
        m.default_part = part;
        m.default_material = clear;
        std::vector<float> radii{0};
        while (radii.back() < extent) radii.push_back(radii.back() + std::max(step, radii.back() * growth));
        std::vector<float> white;
        for (float r : radii)
            for (int i = 0; i < spokes; ++i) {
                Vec3 d = radial(kTwoPi * i / spokes);
                float cell = std::max(std::max(step, r * growth), kTwoPi * r / spokes);
                Vec3 p = surface(d.x * r, d.y * r, cell);
                float f = r < 90 ? foam(p.x, p.y) : 0;
                white.push_back(f);
                p.z += .05f * f;
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                Vec3 tone = lerp(tint, Vec3{.6f, .64f, .64f}, f);
                m.vertex_albedo.push_back({tone, lerpf(.004f, .46f, f)});
                SurfaceAttrs a;
                a.sky_exposure = 0;
                m.attrs.push_back(a);
            }
        for (size_t j = 0; j + 1 < radii.size(); ++j)
            for (int i = 0; i < spokes; ++i) {
                uint32_t a = j * spokes + i, b = j * spokes + (i + 1) % spokes, c = b + spokes, d = a + spokes;
                auto triangle = [&](uint32_t p, uint32_t q, uint32_t r) {
                    m.indices.insert(m.indices.end(), {p, q, r});
                    m.face_materials.push_back(std::max({white[p], white[q], white[r]}) > .015f ? aerated : clear);
                };
                triangle(a, d, c);
                if (j) triangle(a, c, b);
            }
        geom_ops::compute_tangents(m);
        return m;
    }
};

// Mobile production unit standing on three lattice legs. Sea level is z = 0,
// the hull is jacked to a 13.5 m air gap and the helideck lies off the bow (-X).
struct Jackup : Yard {
    static constexpr float keel = 13.5f, deck = 17, tier = 4.1f;
    PartId hull = out.register_part("Jacked hull", "platform.hull");
    PartId leg = out.register_part("Lattice legs", "platform.leg");
    PartId jacks = out.register_part("Jacking frames", "platform.jacking");
    PartId frame = out.register_part("Process module steel", "platform.structure");
    PartId process = out.register_part("Separators and vessels", "platform.process");
    PartId piping = out.register_part("Process piping", "platform.piping");
    PartId quarters = out.register_part("Living quarters", "building.quarters");
    PartId pad = out.register_part("Helideck", "platform.helideck");
    PartId net = out.register_part("Helideck safety net", "platform.net");
    PartId crane = out.register_part("Pedestal crane", "platform.crane");
    PartId boat = out.register_part("Lifeboats and davits", "platform.lifeboat");
    PartId flare = out.register_part("Flare boom", "platform.flare");
    PartId rail = out.register_part("Handrails and stairs", "platform.railing");
    PartId cargo = out.register_part("Deck cargo", "platform.cargo");
    PartId ocean = out.register_part("Sea surface", "water.ocean");

    struct Leg {
        float x, y, turn;
    };
    const Leg legs[3] = {{-6.4f, -6.5f, .52f}, {9.1f, -6.5f, .52f}, {1.7f, 6.4f, -.52f}};
    const std::vector<Vec2> plan = {{-11.6f, -7.2f}, {-9.2f, -10}, {12, -10}, {13.6f, -8.4f},
                                    {13.6f, 8.4f},   {12, 10},     {-9.2f, 10}, {-11.6f, 7.2f}};
    float expanse, leg_top;
    Mat grey, navy, white, yellow, zinc, alloy, lagging, orange, red, blue, green, black, glass,
        rust, weed, plate, fan, rope, clear, foam, burnt, mark;
    Sea sea;
    uint32_t grate_id, bolt_id;
    Mesh plating = mesh("Hull plating"), decks = mesh("Deck plating"), steel = mesh("Module steelwork"),
         lattice = mesh("Conductors and caissons"), plant = mesh("Process plant"), house = mesh("Accommodation"),
         guard = mesh("Handrails"), rig = mesh("Crane and flare");
    CurveSet lines, mesh_net;

    Jackup(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p)
        : Yard{a, s, e}, sea(s.child("sea"), .9f, .075f + .12f * e.wind_damage) {
        expanse = clampf(p.get_float("water_radius", 1200), 30, 4000);
        leg_top = clampf(p.get_float("leg_top", 33), 24, 60);
        grey = finish("Structural grey", B::DefaultNeutral, {.27f, .285f, .285f}, .3f, .48f, 0, .08f);
        navy = finish("Hull blue", B::DefaultNeutral, {.045f, .085f, .13f}, .1f, .45f, 0, .12f);
        white = finish("Quarters white", B::DefaultNeutral, {.6f, .605f, .58f}, .58f, .42f, 0, .12f);
        yellow = finish("Safety yellow", B::DefaultNeutral, {.62f, .36f, .016f}, .6f, .43f, 0, .12f);
        orange = finish("Rescue orange", B::DefaultNeutral, {.63f, .115f, .012f}, .58f, .33f, 0, .3f);
        red = finish("Firewater red", B::DefaultNeutral, {.34f, .026f, .016f}, .36f, .42f, 0, .15f);
        blue = finish("Container blue", B::DefaultNeutral, {.028f, .085f, .19f}, .16f, .45f, 0, .12f);
        green = finish("Helideck green", B::DefaultNeutral, {.028f, .1f, .052f}, .11f, .74f);
        mark = finish("Helideck markings", B::DefaultNeutral, {.6f, .6f, .56f}, .58f, .7f);
        fan = finish("Fan blades", B::DefaultNeutral, {.07f, .075f, .08f}, .09f, .5f);
        weed = finish("Splash zone fouling", B::DefaultNeutral, {.032f, .034f, .02f}, .09f, .85f);
        rust = finish("Salt rust", B::DefaultNeutral, {.115f, .054f, .027f}, .16f, .85f);
        burnt = finish("Heat-scaled steel", B::DefaultNeutral, {.05f, .038f, .032f}, .07f, .8f, .2f);
        rope = finish("Wire rope", B::DefaultNeutral, {.05f, .05f, .048f}, .06f, .5f, .3f);
        zinc = finish("Galvanized steel", B::GalvanizedSteel, {.33f, .345f, .355f}, .31f, .5f, .7f);
        alloy = finish("Aluminium cladding", B::GalvanizedSteel, {.5f, .51f, .52f}, .55f, .36f, .85f);
        lagging = finish("Insulation jacket", B::GalvanizedSteel, {.44f, .45f, .455f}, .48f, .44f, .6f);
        plate = finish("Non-skid deck", B::AsphaltWeathered, {.085f, .1f, .093f}, .12f, .85f);
        black = mat_id(B::DarkInterior);
        glass = mat_id(B::ArchitecturalGlass);
        auto w = out.custom_materials.get(mat_id(B::ShallowWater));
        w.name = "Open water";
        w.transmittance = Spectrum12::from_rgb_and_nir({.4f, .66f, .67f}, .02f);
        w.bump_scale = 2.1f;
        w.bump_strength = .085f;
        w.roughness = .05f;
        clear = out.custom_materials.register_material(w);
        foam = turbid("Broken water", .12f, 4, .11f);
        grate_id = grating(frame, zinc);
        bolt_id = rivets(frame, zinc);
        lines.name = "Wires and stays";
        lines.type = CurveSet::CurveType::RoundBSpline;
        lines.material = rope;
        lines.part = crane;
        mesh_net.name = "Safety net";
        mesh_net.material = zinc;
        mesh_net.part = net;
    }

    void platform() {
        Pen pen{&plating, hull};
        pen.prism(plan, keel, deck - .02f, navy, .55f);
        Pen top{&decks, hull};
        top.grid(100, 80, plate, [&](float u, float v) {
            float y = lerpf(-10, 10, v), a = std::abs(y);
            float x0 = -11.6f + 2.4f * std::max(0.f, a - 7.2f) / 2.8f, x1 = 13.6f - 1.6f * std::max(0.f, a - 8.4f) / 1.6f;
            return Vec3{lerpf(x0, x1, u), y, deck + .008f * noise({x0 + u * 25, y, 0}, .6f)};
        });
        for (size_t i = 0; i < plan.size(); ++i) {
            Vec2 a = plan[i], b = plan[(i + 1) % plan.size()];
            Vec3 p{a.x, a.y, deck}, q{b.x, b.y, deck}, n = normalize(cross(q - p, Z));
            // Rub rails, fish plate and shell stiffeners.
            for (float z : {-.12f, -1.75f, -3.3f}) pen.bar(p + Z * z + n * .06f, q + Z * z + n * .06f, .14f, .16f, z > -1 ? yellow : navy);
            pen.bar(p + Z * .07f, q + Z * .07f, .02f, .16f, grey);
            int count = std::max(1, int(length(q - p) / .95f));
            for (int k = 1; k < count; ++k) {
                Vec3 c = lerp(p, q, float(k) / count) + n * .035f;
                pen.bar(c - Z * 3.25f, c - Z * .2f, .07f, .025f, navy, n);
            }
        }
        // Perimeter rail opens at the davits and along the helideck stair.
        Pen g{&guard, rail};
        auto run = [&](Vec3 a, Vec3 b) { railing(g, {a, b}, yellow, 1.1f, 1.6f, .024f, .12f); };
        const float in = .16f;
        run({-9.1f, 10 - in, deck}, {2.9f, 10 - in, deck});
        run({10.4f, 10 - in, deck}, {11.9f, 10 - in, deck});
        run({11.9f, 10 - in, deck}, {13.6f - in, 8.3f, deck});
        run({13.6f - in, 8.3f, deck}, {13.6f - in, -.6f, deck});
        run({13.6f - in, -3.4f, deck}, {13.6f - in, -8.3f, deck});
        run({13.6f - in, -8.3f, deck}, {11.9f, -10 + in, deck});
        run({11.9f, -10 + in, deck}, {5.2f, -10 + in, deck});
        run({-2.5f, -10 + in, deck}, {-9.1f, -10 + in, deck});
        run({-9.1f, -10 + in, deck}, {-11.6f + in, -7.1f, deck});
        run({-11.6f + in, -7.1f, deck}, {-11.6f + in, 7.1f, deck});
        // Conductors, seawater caissons and the export riser under the hull.
        Pen wet{&lattice, leg};
        for (int i = 0; i < 6; ++i) wet.rod({5.2f + 1.1f * (i % 3), -.7f + 1.4f * (i / 3), -9}, {5.2f + 1.1f * (i % 3), -.7f + 1.4f * (i / 3), keel}, .22f, i % 2 ? rust : yellow, 18);
        for (float y : {-9.2f, 9.2f}) wet.rod({-3.6f, y, -5}, {-3.6f, y, deck - 1}, .28f, grey, 18);
        wet.rod({13.2f, 3.4f, -9}, {13.2f, 3.4f, deck + 1.6f}, .17f, orange, 16);
        for (float z : {3.f, 8.f, 12.f}) wet.beam({5, 0, z}, {7.6f, 0, z}, .3f, .2f, grey);
    }

    static Mat4 stand(const Leg& l) { return at({l.x, l.y, 0}) * Mat4::rotation_z(l.turn); }

    void legwork() {
        const float bay = 2.85f, r = 1.8f;
        // One leg and its jackhouse serve all three stations.
        Mesh whole = mesh("Lattice leg and jackhouse");
        {
            Pen pen{&whole, leg};
            auto chord = [&](int i) { return radial(kTwoPi * i / 3) * r; };
            auto tone = [&](float z) { return z < 1.2f ? weed : z < 4.6f ? rust : grey; };
            int count = int((leg_top + 12) / bay);
            for (int k = 0; k < count; ++k) {
                float z0 = -12 + k * bay, z1 = z0 + bay, mid = (z0 + z1) * .5f;
                for (int i = 0; i < 3; ++i) {
                    Vec3 a = chord(i), b = chord((i + 1) % 3), c = lerp(a, b, .5f);
                    // Chords split at the splash zone so the coating bands stay crisp.
                    for (int h = 0; h < 3; ++h)
                        pen.rod(a + Z * lerpf(z0, z1, h / 3.f), a + Z * lerpf(z0, z1, (h + 1) / 3.f), .21f, tone(lerpf(z0, z1, (h + .5f) / 3)), 18);
                    pen.rod(a + Z * z0, b + Z * z0, .1f, tone(z0), 12);
                    pen.rod(a + Z * z0, c + Z * z1, .095f, tone(mid), 12);
                    pen.rod(b + Z * z0, c + Z * z1, .095f, tone(mid), 12);
                    pen.rod(c + Z * z0, lerp(b, chord((i + 2) % 3), .5f) + Z * z0, .06f, tone(z0), 8);
                    if (z1 < keel - 6) continue;
                    // Rack teeth on the jacking stretch of the chord.
                    Vec3 d = normalize(a);
                    pen.bar(a + d * .23f + Z * z0, a + d * .23f + Z * z1, .1f, .09f, tone(mid), d);
                    for (int t = 0; t < 9; ++t) {
                        float z = z0 + bay * (t + .5f) / 9;
                        pen.box(a + d * .3f + Z * z, {.1f + .04f * std::abs(d.x), .1f + .04f * std::abs(d.y), .15f}, tone(mid));
                    }
                }
            }
            float cap = -12 + count * bay;
            for (int i = 0; i < 3; ++i) {
                pen.rod(chord(i) + Z * cap, chord((i + 1) % 3) + Z * cap, .1f, grey, 12);
                pen.rod(chord(i) + Z * cap, chord(i) + Z * (cap + .25f), .23f, yellow, 18);
            }
            pen.rod(chord(0) + Z * cap, chord(0) + Z * (cap + 1.5f), .035f, zinc, 8);
            pen.drum(chord(0) + Z * (cap + 1.5f), .09f, .09f, .2f, red, 14);
            for (float z = deck + 1; z < cap; z += .32f) {
                Vec3 a = lerp(chord(1), chord(2), .4f), b = lerp(chord(1), chord(2), .6f);
                pen.rod(a + Z * z + X * -.14f, b + Z * z + X * -.14f, .014f, yellow, 6);
            }
            // Jackhouse: three portal towers with pinion drives and a guide ring.
            Pen j{&whole, jacks};
            for (int i = 0; i < 3; ++i) {
                Vec3 d = radial(kTwoPi * i / 3), t{-d.y, d.x, 0};
                auto local = j.in(Mat4::from_basis(d, t, Z, d * r + Z * deck));
                for (float e : sides) local.box({.35f, e * .52f, 1.9f}, {.95f, .1f, 3.8f}, yellow, .02f);
                local.box({.62f, 0, 3.86f}, {1.5f, 1.3f, .16f}, yellow, .02f);
                for (int k = 0; k < 4; ++k) {
                    float z = .55f + .85f * k;
                    local.rod({.62f, -.78f, z}, {.62f, .78f, z}, .3f, grey, 22);
                    local.rod({.62f, .78f, z}, {.62f, 1.18f, z}, .2f, blue, 18);
                    for (int h = 0; h < 6; ++h) for (auto& l : legs) rivet(bolt_id, stand(l) * local.frame, Vec3{.62f + .24f * std::cos(h * kTwoPi / 6), -.785f, z + .24f * std::sin(h * kTwoPi / 6)}, -Y, .024f);
                }
                j.bar(chord(i) * 1.5f + Z * (deck + 3.7f), chord((i + 1) % 3) * 1.5f + Z * (deck + 3.7f), .22f, .3f, yellow);
                j.bar(chord(i) * 1.55f + Z * (deck + .15f), chord((i + 1) % 3) * 1.55f + Z * (deck + .15f), .22f, .3f, grey);
            }
        }
        for (size_t i = 0; i < whole.positions.size(); ++i) {
            float n = noise(whole.positions[i], 1.7f, 4);
            whole.attrs[i].color_jitter = .3f * n;
            whole.attrs[i].wear = saturate(grime * (.45f + n));
        }
        auto id = prototype("Lattice leg and jackhouse", std::move(whole));
        for (auto& l : legs) out.instances[id].add(stand(l));
    }

    void vessel(const Pen& pen, Vec3 c, float r, float len, Mat mat) {
        auto v = pen.in(at(c));
        v.grid(36, 22, mat, [&](float a, float b) {
            float s = 2 * b - 1, body = len * .5f - r * .5f;
            float t = std::abs(s), end = saturate((t - .7f) / .3f);
            float x = t < .7f ? t / .7f * body : body + r * .5f * std::sin(end * kHalfPi);
            return Vec3{std::copysign(x, s), 0, 0} + Vec3{0, std::cos(kTwoPi * a), std::sin(kTwoPi * a)} * (r * std::cos(end * kHalfPi) + .002f);
        });
        for (float e : {-.36f, -.12f, .12f, .36f}) v.rod({e * len - .02f, 0, 0}, {e * len + .02f, 0, 0}, r + .012f, zinc, 32);
        for (float e : {-.3f, .3f}) {
            v.box({e * len, 0, -r * .85f}, {.22f, r * 1.6f, r * .75f}, grey, .01f);
            v.box({e * len, 0, -r * 1.22f}, {.45f, r * 1.75f, .05f}, grey);
        }
        for (float e : {-.27f, .02f, .24f}) {
            v.rod({e * len, 0, r * .9f}, {e * len, 0, r + .35f}, .11f, mat, 14);
            v.rod({e * len, 0, r + .3f}, {e * len, 0, r + .37f}, .19f, zinc, 18);
        }
        v.rod({len * .5f - r * .4f, 0, 0}, {len * .5f + .16f, 0, 0}, .28f, zinc, 20);
    }

    void stair(Vec3 low, Vec3 high, float width) {
        Pen pen{&guard, rail};
        Vec3 run = high - low, flat = normalize(Vec3{run.x, run.y, 0}), side = cross(Z, flat) * (width * .5f);
        for (float e : sides) {
            pen.bar(low + side * e, high + side * e, .03f, .22f, grey);
            for (float h : {.95f, .5f}) pen.pipe({low + side * e + Z * h, high + side * e + Z * h}, .022f, yellow, 8);
            for (int k = 0; k <= 4; ++k) pen.rod(lerp(low, high, k / 4.f) + side * e, lerp(low, high, k / 4.f) + side * e + Z * .95f, .02f, yellow, 8);
        }
        int n = std::max(2, int(run.z / .22f));
        for (int k = 1; k < n; ++k)
            pen.in(Mat4::from_basis(flat, cross(Z, flat), Z, lerp(low, high, float(k) / n))).box({}, {.25f, width, .035f}, zinc);
    }

    void module() {
        Pen pen{&steel, frame};
        const float xs[] = {-2.5f, 1.2f, 4.9f, 8.6f, 12.3f}, half = 3.05f;
        for (float x : xs)
            for (float s : sides) pen.beam({x, s * half, deck}, {x, s * half, deck + 2 * tier + .1f}, .34f, .3f, grey, X);
        for (int level : {1, 2}) {
            float z = deck + level * tier;
            for (float s : sides) pen.beam({xs[0] - .5f, s * half, z - .2f}, {xs[4] + .5f, s * half, z - .2f}, .4f, .24f, grey);
            for (float x = xs[0]; x < xs[4] + .1f; x += 1.85f) pen.beam({x, -half - .7f, z - .19f}, {x, half + .7f, z - .19f}, .34f, .2f, grey);
            grate(grate_id, at({4.9f, 0, z + .03f}), xs[4] - xs[0] + 1, 2 * half + 1.5f);
            float e = half + .74f, a = xs[0] - .48f, b = xs[4] + .48f;
            railing(Pen{&guard, rail}, {{a, -e, z + .03f}, {b, -e, z + .03f}, {b, e, z + .03f}, {a, e, z + .03f}, {a, -e + 1.3f, z + .03f}}, yellow, 1.1f, 1.7f, .023f, .11f);
        }
        for (int level : {0, 1})
            for (int i : {0, 3})
                for (float s : sides) {
                    float z = deck + level * tier;
                    pen.rod({xs[i], s * half, z + .15f}, {xs[i + 1], s * half, z + tier - .4f}, .07f, grey, 12);
                    pen.rod({xs[i + 1], s * half, z + .15f}, {xs[i], s * half, z + tier - .4f}, .07f, grey, 12);
                }
        Pen v{&plant, process};
        // Production train: free-water knockout, separators, treaters, coolers.
        vessel(v, {1.4f, -1.6f, deck + 1.5f}, 1.02f, 6.8f, lagging);
        vessel(v, {8.4f, -1.7f, deck + 1.35f}, .88f, 5.6f, white);
        vessel(v, {9.3f, 1.5f, deck + 1.2f}, .72f, 5, lagging);
        vessel(v, {2.6f, -1.7f, deck + tier + 1.45f}, 1.05f, 7.4f, white);
        vessel(v, {9.4f, -2.1f, deck + tier + 1.05f}, .66f, 5, lagging);
        for (int i = 0; i < 4; ++i) {
            Vec3 p{6.6f + 1.45f * i, 1.55f, deck + tier + .05f};
            float r = i % 2 ? .4f : .52f, h = i % 2 ? 2.4f : 4.9f;
            v.drum(p, r * 1.15f, r * 1.05f, .45f, grey, 24);
            v.drum(p + Z * .45f, r, r, h, i % 2 ? white : lagging, 28);
            v.drum(p + Z * (.45f + h), r, r * .35f, r * .5f, i % 2 ? white : lagging, 28);
            for (float z = 1; z < h; z += .9f) v.drum(p + Z * (.45f + z), r + .013f, r + .013f, .04f, zinc, 28);
            v.rod(p + Z * (.4f + h), p + Z * (1.35f + h), .07f, zinc, 12);
        }
        cooler(v, {.1f, -1.2f, deck + 2 * tier + .05f}, 4.2f, 3.6f, 2);
        cooler(v, {10.1f, 1.5f, deck + 2 * tier + .05f}, 3.6f, 2.6f, 2);
        generator(v, {6.1f, -1.6f, deck + 2 * tier + .05f});
        // Switchgear room and chemical tanks along the top level.
        v.box({.2f, 2.2f, deck + 2 * tier + 1.2f}, {4.4f, 1.7f, 2.3f}, white, .03f);
        v.box({.2f, 2.2f, deck + 2 * tier + 2.4f}, {4.6f, 1.9f, .1f}, grey, .02f);
        for (int i = 0; i < 5; ++i) v.box({-1.5f + i * .85f, 3.06f, deck + 2 * tier + 1.2f}, {.62f, .02f, 1.75f}, i % 2 ? grey : zinc, .005f);
        for (int i = 0; i < 3; ++i) {
            v.drum({4.1f + i * .95f, 2.5f, deck + 2 * tier + .06f}, .4f, .4f, 1.2f, i == 1 ? blue : white, 22);
            v.drum({4.1f + i * .95f, 2.5f, deck + 2 * tier + 1.26f}, .4f, .1f, .12f, white, 22);
        }
        pipework();
        stair({-3.6f, -3.3f, deck}, {.6f, -4.35f + .25f, deck + tier}, .8f);
        stair({8.8f, 4.35f, deck}, {4.6f, 4.35f, deck + tier}, .8f);
        stair({4.6f, 4.35f, deck + tier}, {8.8f, 4.35f, deck + 2 * tier}, .8f);
    }

    void cooler(const Pen& pen, Vec3 c, float w, float d, int fans) {
        for (float e : sides)
            for (float f : sides) pen.bar(c + Vec3{e * (w * .5f - .1f), f * (d * .5f - .1f), 0}, c + Vec3{e * (w * .5f - .1f), f * (d * .5f - .1f), 1.2f}, .14f, .14f, grey);
        pen.box(c + Z * 1.42f, {w, d, .5f}, alloy, .015f);
        for (int i = 0; i < fans; ++i) {
            Vec3 p = c + Vec3{w * ((i + .5f) / fans - .5f), 0, 1.67f};
            float r = std::min(w / fans, d) * .44f;
            pen.add(geom_ops::make_hollow_cylinder(r, r + .05f, .38f, 36, 1, alloy, pen.part), at(p));
            pen.drum(p + Z * .02f, r, r, .01f, black, 36);
            pen.drum(p + Z * .12f, .16f, .13f, .17f, fan, 18);
            for (int k = 0; k < 6; ++k)
                pen.in(at(p + Z * .2f) * Mat4::rotation_z(k * kTwoPi / 6 + .3f * i) * at(X * (r * .55f)) * Mat4::rotation_x(.35f)).box({}, {r * .8f, .25f, .02f}, fan);
            for (float g : {.35f, .7f, .98f}) {
                Path ring;
                for (int k = 0; k < 30; ++k) ring.push_back(p + radial(kTwoPi * k / 30) * (r * g) + Z * .38f);
                pen.pipe(ring, .009f, zinc, 5, true);
            }
            for (int k = 0; k < 8; ++k) pen.rod(p + radial(kTwoPi * k / 8) * .16f + Z * .38f, p + radial(kTwoPi * k / 8) * r + Z * .38f, .009f, zinc, 5);
        }
    }

    void generator(const Pen& pen, Vec3 c) {
        pen.box(c + Z * .1f, {3.5f, 2.3f, .2f}, grey, .02f);
        pen.box(c + Z * 1.35f, {3.3f, 2.1f, 2.3f}, white, .04f);
        for (int i = 0; i < 9; ++i) pen.box(c + Vec3{-1.2f + .1f * i, 1.06f, 1.5f}, {.05f, .03f, 1.2f}, grey);
        pen.box(c + Vec3{.85f, 1.06f, 1.2f}, {.85f, .03f, 1.9f}, grey, .008f);
        pen.box(c + Vec3{-.9f, 0, 2.8f}, {1.1f, 1.6f, .65f}, alloy, .03f);
        for (float y : {-.55f, .5f}) {
            pen.drum(c + Vec3{.8f, y, 2.5f}, .33f, .33f, 2.6f, alloy, 26);
            pen.drum(c + Vec3{.8f, y, 5.1f}, .27f, .27f, .8f, burnt, 24);
            pen.drum(c + Vec3{.8f, y, 5.91f}, .25f, .25f, .01f, black, 24);
            for (float z : {3.1f, 4.4f}) pen.drum(c + Vec3{.8f, y, z}, .35f, .35f, .05f, zinc, 26);
        }
    }

    void pipework() {
        Pen pen{&plant, piping};
        const Mat coats[] = {zinc, lagging, grey, white, red, zinc, yellow, lagging};
        // Racks carry headers along the module. Risers and drops leave at tees.
        for (int rack = 0; rack < 4; ++rack) {
            float side = rack % 2 ? 1.f : -1.f, z = deck + tier * (rack / 2 + 1) - .78f;
            for (int i = 0; i < 7; ++i) {
                Rng rng(seed.child("header", rack * 16 + i));
                float r = i % 3 == 0 ? .13f : i % 3 == 1 ? .085f : .055f;
                float y = side * (3.32f + .1f) - side * i * .31f + side * .5f;
                float x0 = rng.range(-2.7f, -1), x1 = rng.range(9, 12.8f);
                float drop = rng.range(1.1f, 2.7f), jog = rng.range(2, 8), shift = rng.range(-.16f, .16f);
                Mat m = coats[rng.range_int(0, 7)];
                float zz = z - r + .13f;
                pen.pipe({{x0, y, zz - drop}, {x0, y, zz - .14f}, {x0 + .04f, y, zz - .04f}, {x0 + .14f, y, zz}, {jog, y, zz},
                          {jog + .3f, y + shift, zz}, {x1 - .14f, y + shift, zz}, {x1 - .04f, y + shift, zz - .04f}, {x1, y + shift, zz - .14f},
                          {x1, y + shift, zz - drop * .8f}}, r, m, 12);
                for (float x : {x0 + 1.6f, x1 - 1.4f}) pen.rod({x - .03f, y + shift * (x > jog), zz}, {x + .03f, y + shift * (x > jog), zz}, r * 1.7f, zinc, 14);
                if (i % 2) {
                    // Gate valve with a rising stem and handwheel.
                    Vec3 c{lerpf(x0, jog, .55f), y, zz};
                    pen.box(c + Z * (r * 1.2f), {r * 2.4f, r * 2, r * 2.8f}, i % 4 == 1 ? blue : red, .01f);
                    pen.rod(c, c + Z * (r + .3f), .018f, zinc, 8);
                    Path wheel;
                    for (int k = 0; k < 16; ++k) wheel.push_back(c + radial(kTwoPi * k / 16) * .14f + Z * (r + .3f));
                    pen.pipe(wheel, .012f, red, 6, true);
                }
            }
            for (float x = -2; x < 12.5f; x += 1.85f) pen.bar({x, side * 1.55f, z - .1f}, {x, side * 4, z - .1f}, .1f, .1f, grey);
        }
        // Vessel tie-ins rise through the module between the levels.
        for (int i = 0; i < 9; ++i) {
            Rng rng(seed.child("riser", i));
            float x = -1.4f + i * 1.45f, y = rng.range(-.55f, .35f), r = rng.range(.05f, .12f), top = rng.range(1.2f, 1.95f) * tier;
            float bend = rng.range(-1.6f, 1.6f);
            pen.pipe({{x, y, deck + .1f}, {x, y, deck + top - .2f}, {x, y + .04f * bend, deck + top - .04f}, {x, y + .2f * bend, deck + top}, {x, y + bend, deck + top}},
                     r, coats[(i * 3 + 1) % 8], 12);
            pen.rod({x, y, deck + .55f}, {x, y, deck + .6f}, r * 1.7f, zinc, 14);
        }
        // Export line, flare header and the deluge main around the deck edge.
        pen.pipe({{12.6f, 0, deck + 2}, {13, 0, deck + 1.8f}, {13.2f, 1.5f, deck + 1.7f}, {13.2f, 3.2f, deck + 1.66f}, {13.2f, 3.4f, deck + 1.4f}, {13.2f, 3.4f, deck - 1}}, .15f, orange, 16);
        pen.pipe({{5, 3.95f, deck + 7}, {11.8f, 3.95f, deck + 7}, {12.8f, 2.8f, deck + 6.6f}, {13, -.6f, deck + 4.2f}, {13.2f, -1.7f, deck + 2.1f}}, .16f, lagging, 16);
        pen.pipe({{-3.4f, -9.4f, deck + .3f}, {4.9f, -9.4f, deck + .3f}, {5, -8.9f, deck + .3f}, {5, -5, deck + .3f}, {5, -4, deck + .5f}, {5, -3.9f, deck + 3}}, .09f, red, 12);
    }

    void cabins() {
        Pen pen{&house, quarters};
        const Vec3 c{-7.6f, 2.9f, deck};
        const float w = 6.4f, d = 10.6f, h = 3.15f;
        for (int level = 0; level < 2; ++level) {
            Vec3 p = c + Z * (.12f + level * h);
            pen.box(p + Z * (h * .5f), {w, d, h - .02f}, white, .05f);
            pen.box(p + Z * (h - .07f), {w + .16f, d + .16f, .14f}, blue, .015f);
            // Pressed stiffening ribs, windows with deep gaskets and doors.
            for (int side = 0; side < 4; ++side) {
                float run = side < 2 ? d : w, off = side < 2 ? w * .5f : d * .5f, s = side % 2 ? 1.f : -1.f;
                Mat4 f = side < 2 ? Mat4::from_basis(Y, X * s, Z, p + X * (s * off)) : Mat4::from_basis(X, Y * s, Z, p + Y * (s * off));
                auto wall = pen.in(f);
                int n = int(run / 1.32f);
                for (int i = 0; i < n; ++i) {
                    float x = run * ((i + .5f) / n - .5f);
                    wall.box({x + run / n * .5f - .01f, .012f, h * .5f}, {.045f, .03f, h - .35f}, white, .008f);
                    bool door = level == 0 && (i == 1 + side);
                    if (door) {
                        wall.box({x, .03f, 1.08f}, {.95f, .07f, 2.08f}, grey, .015f);
                        wall.box({x, .07f, 1.55f}, {.3f, .02f, .42f}, black, .005f);
                        wall.rod({x + .32f, .1f, .95f}, {x + .32f, .1f, 1.25f}, .014f, zinc, 8);
                    } else if ((i + level + side) % 5 != 4) {
                        wall.box({x, .02f, 1.72f}, {.8f, .06f, .92f}, grey, .02f);
                        wall.box({x, .048f, 1.72f}, {.64f, .012f, .76f}, black);
                        wall.box({x, .062f, 1.72f}, {.62f, .008f, .74f}, glass);
                    }
                }
            }
        }
        float roof = deck + .12f + 2 * h;
        railing(Pen{&guard, rail}, {{c.x - w * .5f, c.y - d * .5f, roof}, {c.x + w * .5f, c.y - d * .5f, roof}, {c.x + w * .5f, c.y + d * .5f, roof}, {c.x - 1, c.y + d * .5f, roof}}, yellow, 1.1f, 1.6f, .023f, .1f);
        pen.box({c.x, c.y, roof + .012f}, {w - .3f, d - .3f, .025f}, grey);
        // Air handlers, radio mast, radome and duct runs on the roof.
        for (int i = 0; i < 2; ++i) {
            Vec3 u{c.x + 1.5f, c.y - 3.8f + 2.7f * i, roof + .1f};
            pen.box(u + Z * .55f, {2.1f, 1.7f, 1.1f}, alloy, .03f);
            pen.drum(u + Vec3{.45f, 0, 1.1f}, .52f, .52f, .14f, zinc, 28);
            pen.drum(u + Vec3{.45f, 0, 1.245f}, .46f, .46f, .01f, black, 28);
            for (int k = 0; k < 7; ++k) pen.box(u + Vec3{-.95f + .1f * k, .86f, .6f}, {.05f, .02f, .8f}, grey);
            pen.bar(u + Vec3{-1.05f, 0, .5f}, u + Vec3{-2.8f, 0, .5f}, .6f, .5f, alloy);
        }
        Vec3 mast{c.x - .6f, c.y - 4.4f, roof};
        for (int i = 0; i < 3; ++i) {
            Vec3 a = mast + radial(kTwoPi * i / 3) * .42f, b = mast + radial(kTwoPi * (i + 1) / 3) * .42f;
            pen.rod(a, a + Z * 7, .035f, red, 8);
            for (int k = 0; k < 9; ++k) pen.rod(a + Z * (k * .78f), b + Z * ((k + 1) * .78f), .016f, k % 4 < 2 ? red : white, 6);
        }
        pen.bar(mast + Vec3{-.8f, 0, 5.6f}, mast + Vec3{.9f, 0, 5.6f}, .06f, .06f, zinc);
        for (float x : {-.75f, -.3f, .85f}) pen.rod(mast + Vec3{x, 0, 5.6f}, mast + Vec3{x, 0, 7.6f + x}, .014f, white, 6);
        pen.drum(mast + Vec3{.9f, 1.4f, 0}, .28f, .28f, .5f, white, 20);
        pen.grid(28, 14, white, [&](float u, float v) {
            float b = -.6f + (kHalfPi + .6f) * v;
            return mast + Vec3{.9f, 1.4f, 1.05f} + (radial(kTwoPi * u) * std::cos(b) + Z * std::sin(b)) * .72f;
        });
        // External stair serves both storeys from the main deck.
        stair({-3.7f, -1.6f, deck}, {-3.7f, 2.6f, deck + h + .1f}, .8f);
        stair({-3.7f, 3.8f, deck + h + .1f}, {-3.7f, 8, roof}, .8f);
        Pen{&steel, frame}.box({-3.7f, 3.2f, deck + h}, {1.2f, 1.6f, .08f}, grey);
    }

    static constexpr float pad_r = 6.3f, pad_z = 26.4f;
    static Vec3 pad_c() { return {-13.1f, 6, pad_z}; }
    static Vec3 octagon(float a, float r) {
        // Distance to the flat of a regular octagon at azimuth a.
        float wedge = kPi / 4, local = std::remainder(a, wedge);
        return radial(a) * (r / std::cos(local));
    }

    void helideck() {
        Pen pen{&house, pad};
        Vec3 c = pad_c();
        const float flat = pad_r * std::cos(kPi / 8);
        std::vector<Vec2> outline;
        for (int k = 0; k < 8; ++k) {
            Vec3 p = c + radial(kPi / 8 + k * kPi / 4) * pad_r;
            outline.push_back({p.x, p.y});
        }
        pen.prism(outline, pad_z - .22f, pad_z - .02f, alloy, 2);
        pen.grid(160, 34, green, [&](float u, float v) { return c + octagon(kTwoPi * u, flat * v) + Z * (.004f * noise({u * 9, v, 0}, 1)); });
        auto ring = [&](float r0, float r1, bool eight, Mat m, float z) {
            pen.grid(144, 2, m, [&](float u, float v) {
                float r = lerpf(r0, r1, v), a = kTwoPi * u;
                return c + (eight ? octagon(a, r) : radial(a) * r) + Z * z;
            });
        };
        ring(flat - .42f, flat - .14f, true, mark, .012f);
        ring(2.75f, 3.3f, false, yellow, .012f);
        auto sign = pen.in(at(c) * Mat4::rotation_z(.42f));
        for (float e : sides) sign.box({e * .82f, 0, .012f}, {.42f, 2.9f, .012f}, mark);
        sign.box({0, 0, .012f}, {1.3f, .42f, .012f}, mark);
        // Obstacle-free sector chevron on the seaward rim.
        for (float e : sides) sign.bar({e * .1f, 5.35f, .012f}, {e * .75f, 4.75f, .012f}, .2f, .012f, black);
        for (int k = 0; k < 24; ++k) pen.drum(c + octagon(kTwoPi * k / 24, flat - .06f), .06f, .05f, .07f, k % 2 ? green : yellow, 10);
        for (int i = -4; i <= 4; ++i)
            for (int j = -4; j <= 4; ++j) {
                Vec3 q{i * 1.12f, j * 1.12f, .008f};
                if (length(Vec2{q.x, q.y}) < flat - .7f) pen.drum(c + q, .055f, .055f, .008f, black, 8);
            }
        // Outrigger frames sag slightly under chain-link safety netting.
        for (int k = 0; k < 8; ++k) {
            Vec3 a = c + radial(kPi / 8 + k * kPi / 4) * pad_r, b = c + radial(kPi / 8 + (k + 1) * kPi / 4) * pad_r;
            Vec3 n = normalize((a + b) * .5f - c), t = normalize(b - a);
            Vec3 oa = a + (n - t * std::tan(kPi / 8)) * 1.45f + Z * .12f, ob = b + (n + t * std::tan(kPi / 8)) * 1.45f + Z * .12f;
            a = a - Z * .22f, b = b - Z * .22f;
            pen.rod(oa, ob, .04f, zinc, 10);
            for (int i = 0; i <= 4; ++i) pen.rod(lerp(a, b, i / 4.f), lerp(oa, ob, i / 4.f), .032f, zinc, 8);
            auto cloth = [&](float u, float v) { return lerp(lerp(a, b, u), lerp(oa, ob, u), v) - Z * (.13f * std::sin(kPi * v)); };
            for (int family = 0; family < 2; ++family) {
                int n0 = family ? 44 : 12;
                for (int i = 0; i <= n0; ++i) {
                    std::vector<Vec3> p;
                    for (int j = 0; j <= 6; ++j) p.push_back(family ? cloth(float(i) / n0, j / 6.f) : cloth(j / 6.f, float(i) / n0));
                    mesh_net.add_strand(p, std::vector<float>(p.size(), .0055f), 0);
                }
            }
        }
        Pen s{&steel, frame};
        for (int i = -2; i <= 2; ++i) {
            float y = c.y + i * 2.3f, half = std::min(flat, pad_r - .35f * std::abs(i)) - .7f * (std::abs(i) == 2);
            s.beam({c.x - half + .1f, y, pad_z - .46f}, {c.x + half - .1f, y, pad_z - .46f}, .46f, .24f, grey);
        }
        for (float x : {-3.4f, 0.f, 3.2f}) s.beam({c.x + x, c.y - 4.8f, pad_z - .86f}, {c.x + x, c.y + 4.8f, pad_z - .86f}, .42f, .22f, grey);
        // Raking struts return the cantilever to the hull and quarters.
        for (float y : {-3.6f, 0.f, 3.f}) {
            Vec3 foot{y > 2 ? -9.6f : -11.3f, c.y + y - .3f, deck + .1f};
            s.rod(foot, {c.x - 2.8f, c.y + y, pad_z - 1.05f}, .19f, grey, 20);
            s.rod({-10.7f, c.y + y * .8f - .3f, deck + 6.4f}, {c.x + 3.2f, c.y + y, pad_z - 1.05f}, .15f, grey, 18);
            s.rod(lerp(foot, {c.x - 2.8f, c.y + y, pad_z - 1.05f}, .62f), {c.x + 1.3f, c.y + y, pad_z - 1.05f}, .1f, grey, 14);
        }
        s.rod({-11.5f, 2.4f, deck + 1.5f}, {-13.8f, 7.2f, pad_z - 3.2f}, .09f, grey, 12);
        s.rod({-11.5f, 7.2f, deck + 1.5f}, {-13.8f, 2.4f, pad_z - 3.2f}, .09f, grey, 12);
        stair({-6.6f, 7.6f, deck + 6.42f}, {-7.4f, 7.2f, pad_z - .3f}, .9f);
        // Windsock and foam monitors.
        Vec3 w = c + Vec3{6.7f, -5.4f, -2};
        pen.rod(w, w + Z * 4.6f, .035f, white, 10);
        Pen sock = pen.in(at(w + Z * 4.45f) * Mat4::rotation_z(.9f) * Mat4::rotation_y(1.78f));
        for (int k = 0; k < 5; ++k) sock.drum({0, 0, k * .34f}, .2f - .022f * k, .178f - .022f * k, .34f, k % 2 ? white : orange, 16);
        for (float e : sides) {
            Vec3 m = c + octagon(e * .95f + .15f, flat + .1f);
            pen.drum(m - Z * .3f, .09f, .09f, .75f, red, 14);
            pen.rod(m + Z * .42f, m + Z * .62f - normalize(m - c) * .55f, .055f, red, 12);
        }
    }

    // Box-section lattice of four chords, tapering along its length.
    void truss(const Pen& pen, Vec3 a, Vec3 b, float w0, float w1, int bays, float r, Mat mat, Mat alternate) const {
        Vec3 d = normalize(b - a), side = normalize(cross(Z, d)), over = cross(d, side);
        auto corner = [&](int i, float t) {
            float w = lerpf(w0, w1, t) * .5f, ex = i & 1 ? 1.f : -1.f, ey = i & 2 ? 1.f : -1.f;
            return lerp(a, b, t) + side * (w * ex) + over * (w * ey);
        };
        const int faces[4][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}};
        for (int k = 0; k < bays; ++k) {
            float t0 = float(k) / bays, t1 = float(k + 1) / bays;
            Mat m = k % 4 < 2 ? mat : alternate;
            for (int i = 0; i < 4; ++i) pen.rod(corner(i, t0), corner(i, t1), r, m, 10);
            for (auto& f : faces) {
                pen.rod(corner(f[k % 2], t0), corner(f[1 - k % 2], t1), r * .55f, m, 8);
                pen.rod(corner(f[0], t1), corner(f[1], t1), r * .5f, m, 8);
            }
        }
    }

    void lifting() {
        Pen pen{&rig, crane};
        Vec3 base{11.2f, 6.9f, deck};
        pen.drum(base, .85f, .72f, 8.6f, yellow, 36);
        pen.drum(base, 1.15f, 1.15f, .12f, grey, 36);
        for (float z : {2.8f, 5.6f}) pen.drum(base + Z * z, .84f, .84f, .07f, yellow, 36);
        pen.drum(base + Z * 8.6f, 1.12f, 1.12f, .35f, grey, 40);
        for (int k = 0; k < 20; ++k) rivet(bolt_id, Mat4{}, base + radial(kTwoPi * k / 20) * 1 + Z * 8.95f, Z, .035f);
        Vec3 aim = normalize(Vec3{-.57f, -.82f, 0}), side = cross(Z, aim);
        auto house_frame = Mat4::from_basis(aim, side, Z, base + Z * 9);
        auto h = pen.in(house_frame);
        h.box({-1, 0, .16f}, {4, 2.5f, .3f}, yellow, .03f);
        h.box({-1.75f, 0, 1.15f}, {2.3f, 2.3f, 1.7f}, yellow, .06f);
        h.box({-2.95f, 0, .8f}, {.5f, 2.4f, 1.1f}, grey, .06f);
        h.box({.55f, 1.35f, 1.1f}, {1.6f, 1.15f, 1.7f}, white, .06f);
        h.box({.6f, 1.35f, 1.3f}, {1.64f, 1.02f, 1}, black);
        h.box({.62f, 1.35f, 1.3f}, {1.67f, 1.18f, .96f}, glass);
        h.rod({-1.6f, .5f, 2}, {-1.6f, .5f, 2.9f}, .09f, burnt, 14);
        for (float y : {-.75f, .75f}) {
            h.rod({-.35f, y, .3f}, {-1.1f, y * .6f, 4.3f}, .1f, yellow, 14);
            h.rod({-2.6f, y, .3f}, {-1.1f, y * .6f, 4.3f}, .08f, yellow, 14);
        }
        h.rod({-1.1f, -.6f, 4.3f}, {-1.1f, .6f, 4.3f}, .13f, grey, 18);
        for (float x : {-.35f, .35f}) h.rod({x - .3f, -.6f, .62f}, {x - .3f, .6f, .62f}, .24f, rope, 22);
        Vec3 heel = house_frame.transform_point({.75f, 0, .6f}), tip = heel + aim * 15.4f + Z * 2.7f;
        truss(pen, heel, tip, 1.05f, .5f, 17, .06f, yellow, yellow);
        pen.rod(tip - side * .4f, tip + side * .4f, .3f, grey, 22);
        Vec3 top = house_frame.transform_point({-1.1f, 0, 4.4f});
        for (float e : {-.35f, .35f}) {
            lines.add_strand({top + side * e, lerp(top, tip, .5f) + side * (e * .8f) - Z * .1f, lerp(heel, tip, .94f) + side * (e * .6f) + Z * .3f}, {.02f, .02f, .02f});
            lines.add_strand({tip + side * (e * .4f) - Z * .2f, tip + side * (e * .4f) - Z * 1, tip + side * (e * .4f) - Z * 2.1f}, {.012f, .012f, .012f});
        }
        pen.box(tip - Z * 2.3f, {.34f, .34f, .5f}, yellow, .05f);
        pen.pipe({tip - Z * 2.5f, tip - Z * 2.75f, tip + X * .1f - Z * 2.87f, tip + X * .13f - Z * 3}, .035f, grey, 8);

        // Flare boom with walkway, twin headers and scorched tip.
        Pen f{&rig, flare};
        Vec3 root{13.5f, -2, deck + 1.1f}, end = root + Vec3{9.6f, -2.6f, 7.8f};
        truss(f, root, end, 1.7f, .75f, 13, .075f, grey, grey);
        Vec3 run = normalize(end - root);
        for (float e : {-.22f, .24f}) {
            Vec3 o = normalize(cross(Z, run)) * e;
            f.rod(root + o - run * .6f, end + o + run * .9f, e < 0 ? .13f : .08f, e < 0 ? lagging : zinc, 16);
            f.rod(end + o + run * .7f, end + o + run * 2.1f, e < 0 ? .2f : .12f, burnt, 20);
        }
        f.rod(end + run * 1.9f - side * .5f, end + run * 1.9f + side * .5f, .04f, burnt, 10);
        for (float e : sides) {
            Vec3 a{13.3f, -2 + e * 1.05f, deck + 6.2f};
            f.beam({13.3f, -2 + e * 1.05f, deck}, a, .28f, .24f, grey, X);
            lines.add_strand({a, lerp(a, end, .5f) - Z * .12f, end - run * 1.2f + Z * .4f}, {.024f, .024f, .024f});
        }
        f.beam({13.3f, -3.05f, deck + 6.2f}, {13.3f, -.95f, deck + 6.2f}, .24f, .2f, grey);
    }

    void lifeboats() {
        for (float s : sides) {
            Pen pen{&rig, boat, at({s > 0 ? 6.6f : 1.4f, s * 11.35f, deck + .45f}) * Mat4::rotation_z(s > 0 ? 0 : kPi)};
            // Totally enclosed craft: fair hull, canopy, cockpit, keel and skeg.
            const float len = 6.4f;
            pen.grid(44, 40, orange, [&](float u, float v) {
                float t = 2 * v - 1, fine = std::pow(std::max(0.f, 1 - std::pow(std::abs(t), 3.2f)), .55f), a = kTwoPi * u;
                float c = std::cos(a), q = std::sin(a);
                float half = 1.14f * fine * std::copysign(std::pow(std::abs(c), .72f), c);
                float z = q < 0 ? -.95f * std::pow(-q, .85f) * lerpf(.45f, 1, fine) : 1.12f * std::pow(q, .8f) * lerpf(.4f, 1, fine);
                return Vec3{t * len * .5f, half, z};
            });
            pen.pipe([&] {
                Path p;
                for (int i = 0; i < 48; ++i) {
                    float a = kTwoPi * i / 48, t = std::cos(a);
                    float fine = std::pow(std::max(0.f, 1 - std::pow(std::abs(t), 3.2f)), .55f);
                    p.push_back({t * len * .505f, std::copysign(1.17f * fine, std::sin(a)), .02f});
                }
                return p;
            }(), .075f, white, 10, true);
            pen.box({-1.75f, 0, 1.22f}, {1.05f, .95f, .62f}, orange, .12f);
            for (float e : sides) {
                pen.box({-1.75f, e * .47f, 1.3f}, {.72f, .06f, .26f}, black, .02f);
                for (float x : {-.4f, .5f, 1.4f}) pen.rod({x, e * .92f, .6f}, {x, e * 1.0f, .62f}, .15f, black, 16);
                pen.box({.4f, e * 1.13f, .33f}, {3.2f, .02f, .16f}, white);
            }
            pen.box({0, 0, -.98f}, {4.6f, .1f, .2f}, orange, .02f);
            // Gravity davits cradle the boat clear of the hull side.
            for (float x : {-2.1f, 2.1f}) {
                pen.pipe({{x, -1.75f, -.4f}, {x, -1.72f, 1.9f}, {x, -1.5f, 2.5f}, {x, -.9f, 2.8f}, {x, .12f, 2.78f}}, .13f, yellow, 12);
                pen.beam({x, -3.1f, -.35f}, {x, .35f, -1.25f}, .28f, .22f, yellow);
                pen.rod({x, -2.9f, -.3f}, {x, -1.68f, 1.7f}, .085f, yellow, 12);
                pen.rod({x - .09f, .05f, 2.66f}, {x + .09f, .05f, 2.66f}, .17f, grey, 18);
                Vec3 p = pen.frame.transform_point({x, .05f, 2.6f}), q = pen.frame.transform_point({x, 0, 1});
                lines.add_strand({p, lerp(p, q, .5f), q}, {.018f, .018f, .018f});
            }
            pen.box({0, -2.5f, .1f}, {1, .7f, .85f}, grey, .04f);
            pen.rod({-.8f, -2.5f, .3f}, {.8f, -2.5f, .3f}, .22f, rope, 20);
        }
    }

    void clutter() {
        Pen pen{&plant, cargo};
        auto box = [&](Vec3 p, Vec3 size, float yaw, Mat m) {
            auto c = pen.in(at(p) * Mat4::rotation_z(yaw));
            c.box({0, 0, size.z * .5f}, size, m, .02f);
            int n = int(size.x / .22f);
            for (int i = 0; i < n; ++i)
                for (float s : sides) c.box({size.x * ((i + .5f) / n - .5f), s * (size.y * .5f + .012f), size.z * .5f}, {.1f, .03f, size.z - .3f}, m);
            for (int i = 0; i < n; ++i) c.box({size.x * ((i + .5f) / n - .5f), 0, size.z + .008f}, {.1f, size.y - .25f, .02f}, m);
            for (float x : sides)
                for (float y : sides) c.box({x * (size.x * .5f - .06f), y * (size.y * .5f - .06f), size.z * .5f}, {.13f, .13f, size.z + .03f}, m);
        };
        box({6.4f, 8, deck}, {6, 2.4f, 2.5f}, .02f, blue);
        box({4.4f, -8, deck}, {3, 2.4f, 2.5f}, -.03f, orange);
        box({1.1f, -7.9f, deck}, {3, 2.4f, 2.4f}, .03f, white);
        box({-2.1f, -8, deck}, {2.4f, 2.1f, 1.3f}, .1f, red);
        for (int i = 0; i < 5; ++i) {
            // Pallet tanks in galvanized cages.
            Vec3 p{-9.9f + 1.3f * (i % 3), -4.6f + 1.35f * (i / 3), deck};
            pen.box(p + Z * .08f, {1.1f, 1, .15f}, grey);
            pen.box(p + Z * .68f, {1, .92f, 1}, white, .08f);
            for (float x : {-.53f, -.18f, .18f, .53f})
                for (float s : sides) pen.bar(p + Vec3{x, s * .49f, .1f}, p + Vec3{x, s * .49f, 1.2f}, .02f, .02f, zinc);
        }
        for (int i = 0; i < 7; ++i) pen.rod({-2.8f, 8.4f + .24f * (i % 4) + .12f * (i / 4), deck + .14f + .2f * (i / 4)}, {-.9f, 8.4f + .24f * (i % 4) + .12f * (i / 4), deck + .14f + .2f * (i / 4)}, .1f, i % 3 ? rust : zinc, 14);
        for (int i = 0; i < 6; ++i) pen.drum({12.6f, -5.2f - .64f * (i % 3), deck + .9f * (i / 3)}, .29f, .29f, .87f, i % 4 ? blue : red, 20);
        for (Vec3 p : {Vec3{-11, -6.6f, deck}, Vec3{13, 8, deck}, Vec3{13, -8.2f, deck}, Vec3{-9, 9.4f, deck}}) {
            pen.rod(p, p + Z * 4.6f, .05f, grey, 10);
            Vec3 in = normalize(Vec3{-p.x, -p.y, 0});
            pen.box(p + Z * 4.6f + in * .18f, {.42f, .34f, .16f}, grey, .03f);
        }
    }

    // Water piles against each chord and trails a short broken wake.
    float broken(float x, float y) const {
        float f = 0;
        for (auto& l : legs)
            for (int i = 0; i < 3; ++i) {
                Vec3 c = Vec3{l.x, l.y, 0} + radial(l.turn + kTwoPi * i / 3) * 1.8f;
                Vec3 q{x - c.x, y - c.y, 0}, flow{std::cos(.9f), std::sin(.9f), 0};
                float down = dot(q, flow), across = std::abs(q.x * flow.y - q.y * flow.x), r = length(q);
                float collar = std::exp(-std::pow(std::max(0.f, r - .24f) / .3f, 2.f));
                float wake = down > 0 ? std::exp(-down / 3.6f) * std::exp(-std::pow(across / (.3f + .13f * down), 2.f)) : 0;
                f = std::max(f, .9f * collar + .75f * wake);
            }
        float patch = noise({x, y, 4}, 1.5f, 4);
        f = saturate(f * (.45f + 2.2f * patch));
        return f < .06f ? 0 : f;
    }

    void complete() {
        for (auto* m : {&plating, &decks, &steel, &lattice, &plant, &house, &guard, &rig}) out.meshes.push_back(std::move(*m));
        out.curves.push_back(std::move(lines));
        out.curves.push_back(std::move(mesh_net));
        geom_ops::populate_surface_attrs(out);
        part_attrs(.25f);
        for (auto& m : out.meshes) {
            for (auto& a : m.attrs) a.height_above_ground = 2;
            if (m.name == "Hull plating")
                for (size_t i = 0; i < m.positions.size(); ++i) {
                    Vec3 p = m.positions[i];
                    float run = std::abs(m.normals[i].x) > .7f ? p.y : p.x;
                    float streak = fbm(offset + Vec3{run * 2.4f, p.z * .14f, 1}, 4);
                    m.attrs[i].drip_factor = saturate(2.2f * streak) * grime;
                    m.attrs[i].wear = saturate(grime * (.5f + 2.6f * streak));
                }
            if (m.name == "Deck plating")
                paint(m, [&](Vec3 p, Vec3, SurfaceAttrs& a) {
                    // Non-skid coating scuffs to primer and rust along the walkways.
                    float n = noise(p, .7f, 5), scuff = noise(p, 2.6f, 4);
                    Vec4 c = Vec4{.075f, .1f, .088f, .11f} * (1 + .5f * n);
                    c = mix(c, {.13f, .068f, .036f, .17f}, grime * smoothstep(.12f, .36f, scuff + .5f * n));
                    float lane = std::min(std::abs(std::abs(p.y) - 4.9f), std::abs(p.x + 3.1f));
                    if (lane > .5f && lane < .6f) c = mix(c, {.52f, .32f, .03f, .5f}, .75f * smoothstep(.2f, -.1f, scuff));
                    a.moisture = .3f * smoothstep(.1f, .35f, noise(p, .35f, 3));
                    return c;
                });
        }
        out.meshes.push_back(sea.mesh("Sea surface", ocean, clear, foam, {.0019f, .0066f, .0098f}, expanse, .27f, 420,
                                      .021f, [&](float x, float y) { return broken(x, y); }));
    }

    void build() {
        out.terrain_hint.enabled = false;
        out.terrain_hint.scatter_grass = false;
        out.terrain_hint.preferred_target_z = 15.5f;
        out.terrain_hint.preferred_camera_dist = 74;
        platform();
        legwork();
        module();
        cabins();
        helideck();
        lifting();
        lifeboats();
        clutter();
        complete();
        out.bounds = {{-20.8f, -12.8f, -.5f}, {23.8f, 13.6f, leg_top + 1}};
        out.estimated_mass_kg = 5.8e6;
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
    out.asset_name = "offshore_jackup_platform";
    out.category = "structure.maritime";
    Jackup(out, seed, env, params).build();
    trim(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("offshore_jackup_platform", "structure.maritime",
                    "Three-legged jack-up production platform with helideck, quarters, process module, crane and flare",
                    generate_asset)
