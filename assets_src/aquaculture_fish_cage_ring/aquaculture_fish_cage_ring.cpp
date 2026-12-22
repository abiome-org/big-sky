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
    // Rings widen geometrically past the centre, except across the foamed band (x to y), which stays fine.
    template <class Foam>
    Mesh mesh(const char* name, PartId part, Mat clear, Mat aerated, Vec3 tint, float extent, float step, int spokes,
              float growth, Vec2 band, Foam foam) const {
        Mesh m;
        m.name = name;
        m.default_part = part;
        m.default_material = clear;
        std::vector<float> radii{0};
        auto width = [&](float r) { return r > band.x && r < band.y ? .045f : std::max(step, r * growth); };
        while (radii.back() < extent) radii.push_back(radii.back() + width(radii.back()));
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

// Twin-collar polar circle pen. Still water is z = 0 at the ring's centre.
struct Pen16 : Yard {
    static constexpr int bays = 28;
    PartId collar = out.register_part("HDPE floating collar", "aquaculture.collar");
    PartId bracket = out.register_part("Brackets and stanchions", "aquaculture.bracket");
    PartId net = out.register_part("Fish net", "aquaculture.net");
    PartId cover = out.register_part("Bird net", "aquaculture.birdnet");
    PartId feeder = out.register_part("Rotary feed spreader", "aquaculture.feeder");
    PartId buoy = out.register_part("Mooring buoys", "aquaculture.buoy");
    PartId line = out.register_part("Mooring and bridle lines", "aquaculture.mooring");
    PartId stock = out.register_part("Salmon", "animal.fish");
    PartId ocean = out.register_part("Sea surface", "water.ocean");

    float outer, inner, expanse;
    Mat hdpe, faded, fouled, twine, birdtwine, rope, yellow, zinc, grey, fish, clear, foam, hose, white;
    Sea sea;
    uint32_t bolt_id;
    Mesh pipes = mesh("Collar pipes"), kit = mesh("Feed system");
    CurveSet lines;

    Pen16(AssetGeometry& a, Seed s, const EnvState& e, const AssetParams& p)
        : Yard{a, s, e}, sea(s.child("sea"), 2.2f, .036f + .06f * e.wind_damage) {
        outer = .5f * clampf(p.get_float("diameter", 16), 10, 40);
        inner = outer - .82f;
        expanse = clampf(p.get_float("water_radius", 900), 20, 3000);
        hdpe = plastic("UV-black polyethylene", {.0125f, .0125f, .013f}, .016f, .5f);
        faded = plastic("Chalked polyethylene", {.02f, .0205f, .021f}, .024f, .58f);
        fouled = plastic("Fouled polyethylene", {.026f, .031f, .014f}, .09f, .8f);
        twine = netting("Knotless net", {.011f, .013f, .011f});
        birdtwine = netting("Bird net twine", {.012f, .013f, .013f});
        rope = plastic("Mooring rope", {.085f, .095f, .08f}, .2f, .85f);
        hose = plastic("Feed hose", {.028f, .03f, .034f}, .035f, .4f);
        yellow = finish("Buoy yellow", B::DefaultNeutral, {.64f, .39f, .012f}, .62f, .42f, 0, .2f);
        white = finish("Float shell", B::DefaultNeutral, {.5f, .51f, .5f}, .52f, .45f, 0, .1f);
        zinc = finish("Dull zinc", B::GalvanizedSteel, {.33f, .345f, .355f}, .31f, .5f, .75f);
        grey = plastic("Moulded rotor", {.1f, .11f, .115f}, .13f, .45f);
        fish = plastic("Salmon back", {.014f, .017f, .018f}, .03f, .32f);
        auto w = out.custom_materials.get(mat_id(B::ShallowWater));
        w.name = "Open water";
        w.transmittance = Spectrum12::from_rgb_and_nir({.52f, .74f, .72f}, .03f);
        w.bump_scale = 3.4f;
        w.bump_strength = .05f;
        w.roughness = .04f;
        clear = out.custom_materials.register_material(w);
        foam = turbid("Foam flecks", .08f, 6, .09f);
        bolt_id = rivets(bracket, zinc);
        lines.name = "Ropes";
        lines.type = CurveSet::CurveType::RoundBSpline;
        lines.material = rope;
        lines.part = line;
    }

    Mat plastic(const char* name, Vec3 rgb, float nir, float rough) {
        Mat id = finish(name, B::DefaultNeutral, rgb, nir, rough);
        auto m = out.custom_materials.get(id);
        m.micro_detail = MicroDetailType::StuccoTrowel;
        m.bump_strength = .012f;
        m.bump_scale = 40;
        m.weathering_tint = {.036f, .037f, .034f};
        m.ior = 1.3f;
        m.density_kg_m3 = 955;
        m.combustibility = .5f;
        m.name += " skin";
        return out.custom_materials.register_material(m);
    }

    // Braided multifilament scatters light, so it lacks the sheen of the pipe.
    Mat netting(const char* name, Vec3 rgb) {
        auto m = out.custom_materials.get(plastic(name, rgb, .02f, .95f));
        m.name += " braid";
        // The matte fibre response also keeps a rain film off the strands.
        m.micro_detail = MicroDetailType::FoliageNeedle;
        m.weathering_tint = rgb * 1.4f;
        return out.custom_materials.register_material(m);
    }

    // The flexible collar rides the swell but damps its short components.
    float ride(float a) const { return .55f * sea.surface(outer * std::cos(a), outer * std::sin(a), 1.4f).z; }
    Vec3 ring(float r, float a, float z) const { return radial(a) * r + Z * (z + ride(a)); }

    void collars() {
        Pen pen{&pipes, collar};
        const float d = .225f;
        for (float r : {outer - d, inner}) {
            // Upper skin is chalked, the waterline carries weed.
            pen.grid(320, 28, hdpe, [&](float u, float v) {
                float a = kTwoPi * u, b = kTwoPi * v;
                float ovality = 1 + .012f * std::sin(5 * a);
                return ring(r + d * std::cos(b), a, .055f + d * ovality * std::sin(b));
            });
            // Butt-fusion weld beads.
            for (int k = 0; k < 8; ++k) {
                float a = kTwoPi * (k + .37f) / 8;
                Vec3 t{-std::sin(a), std::cos(a), 0};
                for (float e : {-.011f, .011f}) {
                    Path bead;
                    for (int j = 0; j < 24; ++j) {
                        float b = kTwoPi * j / 24;
                        bead.push_back(ring(r + (d + .004f) * std::cos(b), a, .055f + (d + .004f) * std::sin(b)) + t * e);
                    }
                    pen.pipe(bead, .008f, hdpe, 6, true);
                }
            }
        }
        // Handrail, slightly polygonal between the stanchions.
        Path top, mid;
        for (int i = 0; i < bays * 5; ++i) {
            float a = kTwoPi * i / (bays * 5), sag = .012f * (1 - std::cos(kTwoPi * i / 5));
            top.push_back(ring(inner - .075f - sag, a, 1.08f - sag));
            mid.push_back(ring(inner - .06f - sag, a, .62f - sag));
        }
        pen.pipe(top, .062f, faded, 14, true);
        pen.pipe(mid, .028f, faded, 10, true);
        Path sinker;
        for (int i = 0; i < 96; ++i) sinker.push_back(ring(inner - .35f, kTwoPi * i / 96, -4.6f));
        pen.pipe(sinker, .11f, fouled, 10, true);
    }

    void brackets() {
        Mesh m = mesh("Moulded bracket");
        Pen pen{&m, bracket};
        const float gap = outer - .225f - inner, d = .225f, z = .055f;
        // Clamps around both pipes, webbed spacer, foot plate and post.
        for (float x : {0.f, gap}) {
            pen.grid(28, 6, faded, [&](float u, float v) {
                float b = kTwoPi * u, y = lerpf(-.12f, .12f, v), bulge = .028f * (1 - std::pow(std::abs(2 * v - 1), 6.f));
                float r = d + .004f + bulge;
                return Vec3{x + r * std::cos(b), y, z + r * std::sin(b)};
            }, true);
            for (float e : sides) pen.box({x + e * (d + .05f), 0, z}, {.07f, .2f, .09f}, faded, .012f);
        }
        for (float y : {-.075f, .075f}) {
            pen.box({gap * .5f, y, z + .1f}, {gap - 2 * d + .06f, .022f, .3f}, faded, .005f);
            pen.box({gap * .5f, y, z + d + .02f}, {gap, .03f, .05f}, faded, .008f);
        }
        pen.box({gap * .5f, 0, z + d + .055f}, {gap + .28f, .24f, .03f}, faded, .01f);
        for (int k = 0; k < 6; ++k) pen.box({gap * (.1f + .16f * k), 0, z + d + .074f}, {.02f, .22f, .01f}, faded);
        pen.rod({-.02f, 0, z + d}, {-.075f, 0, 1.08f}, .055f, faded, 16);
        pen.rod({-.02f, 0, z + d}, {-.03f, 0, z + d + .22f}, .078f, faded, 16);
        pen.bar({.3f, 0, z + d + .05f}, {-.04f, 0, .72f}, .05f, .045f, faded, Y);
        pen.rod({-.075f, -.09f, 1.08f}, {-.075f, .09f, 1.08f}, .082f, faded, 16);
        pen.rod({-.06f, -.06f, .62f}, {-.06f, .06f, .62f}, .046f, faded, 12);
        // Net hook on the inside of the post.
        pen.pipe({{-.1f, 0, .98f}, {-.17f, 0, .98f}, {-.19f, 0, 1.02f}, {-.18f, 0, 1.06f}}, .011f, zinc, 8);
        auto id = prototype("Moulded bracket", std::move(m));
        for (int i = 0; i < bays; ++i) {
            float a = kTwoPi * i / bays, tilt = .02f * noise({float(i), 0, 0}, .9f);
            InstanceState st;
            st.tint_scale = Vec3(.85f + .4f * hash_float(i + 11));
            Mat4 xf = at(ring(inner, a, 0)) * Mat4::rotation_z(a) * Mat4::rotation_x(tilt);
            out.instances[id].add(xf, st);
            for (float x : {.0f, .59f})
                for (float y : {-.08f, .08f}) rivet(bolt_id, xf, {x, y, .355f}, Z, .017f);
        }
    }

    // Net panels are stored once per bay. Each panel follows the ring's arc.
    template <class F>
    uint32_t net_panel(const char* name, PartId part, Mat mat, int across, int down, float knot,
                       F shape) {
        CurveSet c;
        c.name = name;
        c.material = mat;
        c.part = part;
        for (int i = 0; i < across; ++i) {
            std::vector<Vec3> p;
            for (int j = 0; j <= down; ++j) p.push_back(shape(float(i) / across, float(j) / down));
            c.add_strand(p, std::vector<float>(p.size(), knot), .3f * std::sin(i * 2.4f));
        }
        for (int j = 0; j <= down; ++j) {
            std::vector<Vec3> p;
            for (int i = 0; i <= 8; ++i) p.push_back(shape(i / 8.f, float(j) / down));
            c.add_strand(p, std::vector<float>(p.size(), j == 0 ? knot * 2.5f : knot), .3f * std::sin(j * 1.7f));
        }
        Prototype p;
        p.name = name;
        p.curves.push_back(std::move(c));
        uint32_t id = out.instances.size(), proto = out.add_prototype(std::move(p));
        out.instances.emplace_back().prototype_index = proto;
        return id;
    }

    static constexpr float hub_r = 1.9f, hub_z = 2.05f;
    void nets() {
        const float arc = kTwoPi / bays;
        auto place = [&](uint32_t id, bool floats) {
            for (int i = 0; i < bays; ++i) {
                float a = arc * i;
                out.instances[id].add(Mat4::rotation_z(a) * at(Z * (floats ? ride(a + arc * .5f) : 0)));
            }
        };
        float top = inner - .16f;
        place(net_panel("Jump net", net, twine, 26, 17, .0032f, [&](float u, float v) {
            float slack = .05f * std::sin(kPi * u) * std::sin(kPi * v);
            return radial(arc * u) * (top - .02f - slack - .16f * v) + Z * (1.04f - 1.12f * v);
        }), true);
        place(net_panel("Submerged net", net, twine, 16, 26, .006f, [&](float u, float v) {
            float belly = .22f * std::sin(kPi * v);
            return radial(arc * u) * (top - .2f + belly) + Z * (-.06f - 4.5f * v);
        }), false);
        place(net_panel("Bird net", cover, birdtwine, 13, 34, .0034f, [&](float u, float v) {
            float sag = .46f * std::sin(kPi * std::pow(v, .8f)) + .035f * std::cos(kTwoPi * u) * (1 - v);
            return radial(arc * u) * lerpf(top + .02f, hub_r, v) + Z * (lerpf(1.1f, hub_z, v) - sag);
        }), true);
        // Net crown over the spreader.
        place(net_panel("Bird net crown", cover, birdtwine, 4, 9, .0034f, [&](float u, float v) {
            return radial(arc * u) * (hub_r * (1 - .86f * v)) + Z * (hub_z + .04f - .05f * std::sin(kPi * v));
        }), false);
        // Bridle ropes carry the net from hub ring to collar.
        for (int i = 0; i < bays; i += 2) {
            float a = arc * i;
            Path p;
            for (int j = 0; j <= 8; ++j) {
                float v = j / 8.f;
                p.push_back(radial(a) * lerpf(top + .05f, hub_r, v) + Z * (lerpf(1.1f + ride(a), hub_z, v) - .4f * std::sin(kPi * std::pow(v, .8f))));
            }
            lines.add_strand(p, std::vector<float>(p.size(), .0045f));
        }
        // Mort-ropes tie the net to the rail and run to the sinker.
        for (int i = 0; i < bays; ++i) {
            float a = arc * i;
            lines.add_strand({ring(inner - .2f, a, .98f), ring(inner - .26f, a, .4f), ring(inner - .3f, a, -.3f), ring(inner - .35f, a, -4.6f)},
                             {.007f, .007f, .008f, .009f});
        }
    }

    void feed_system() {
        Pen pen{&kit, feeder};
        // Hub float with raised hoop, legs, mast and off-balance rotor arm.
        Path hoop, tyre;
        for (int i = 0; i < 64; ++i) hoop.push_back(radial(kTwoPi * i / 64) * hub_r + Z * hub_z);
        for (int i = 0; i < 56; ++i) tyre.push_back(radial(kTwoPi * i / 56) * 1.25f + Z * .07f);
        pen.pipe(hoop, .032f, faded, 12, true);
        pen.pipe(tyre, .17f, hdpe, 20, true);
        for (int k = 0; k < 6; ++k) {
            float a = kTwoPi * (k + .2f) / 6;
            pen.pipe({radial(a) * 1.25f + Z * .2f, radial(a) * 1.5f + Z * 1.2f, radial(a) * hub_r + Z * hub_z}, .027f, faded, 10);
            pen.rod(radial(a) * 1.25f + Z * .1f, radial(a) * .16f + Z * .34f, .034f, faded, 12);
            pen.box(radial(a) * 1.25f + Z * .22f, {.16f, .16f, .1f}, faded, .02f);
        }
        pen.drum({0, 0, -.25f}, .19f, .19f, .62f, grey, 28);
        pen.drum({0, 0, .37f}, .24f, .24f, .035f, zinc, 28);
        pen.drum({0, 0, .4f}, .075f, .075f, .72f, zinc, 20);
        pen.drum({0, 0, 1.06f}, .12f, .12f, .14f, grey, 24);
        Path arm{{0, 0, 1.14f}, {0, 0, 1.3f}, {.07f, .02f, 1.42f}, {.22f, .06f, 1.48f}, {.55f, .14f, 1.5f}, {.86f, .3f, 1.47f}, {1, .5f, 1.42f}};
        pen.pipe(arm, .046f, grey, 16);
        pen.rod({1, .5f, 1.42f}, {1.03f, .57f, 1.4f}, .056f, grey, 16);
        pen.bar({0, 0, 1.24f}, {.55f, .14f, 1.46f}, .012f, .05f, zinc, Y);
        for (int k = 0; k < 8; ++k) rivet(bolt_id, Mat4{}, radial(kTwoPi * k / 8) * .2f + Z * .405f, Z, .016f);
        // Feed hose snakes across the pen and away toward the barge.
        Path run;
        for (int i = 0; i <= 150; ++i) {
            float t = i / 150.f, r = lerpf(.3f, 42, t * (.5f + .5f * t));
            float a = -2.42f + .8f * std::sin(r * .34f) * smoothstep(1, 6, r) / std::max(r, 1.f) + .006f * r;
            Vec3 p = radial(a) * r;
            float lift = .27f * std::exp(-square((r - (inner + outer) * .5f) / .62f));
            float ends = .28f * smoothstep(1.7f, .3f, r);
            p.z = .75f * sea.surface(p.x, p.y, .6f).z + .035f - .4f * smoothstep(27, 40, r) + lift + ends + .12f * smoothstep(.9f, 0, std::abs(r - 1.3f));
            run.push_back(p);
        }
        pen.pipe(run, .057f, hose, 14);
        for (size_t i = 60; i < run.size(); i += 9) pen.rod(run[i], lerp(run[i], run[i + 1 < run.size() ? i + 1 : i - 1], .8f), .083f, hose, 14);
        // Camera winch post and oxygen probe on the walkway.
        float a = .86f;
        Vec3 p = ring(inner + .3f, a, .36f);
        pen.box(p + Z * .03f, {.4f, .4f, .06f}, faded, .01f);
        pen.rod(p, p + Z * 1.55f, .035f, zinc, 14);
        pen.box(p + Z * 1.32f, {.3f, .2f, .4f}, white, .025f);
        pen.rod(p + Z * 1.5f, p + Z * 1.5f - radial(a) * 1.4f, .022f, zinc, 10);
        lines.add_strand({p + Z * 1.5f - radial(a) * 1.38f, p + Z * .9f - radial(a) * 1.38f, p - radial(a) * 1.38f, p - radial(a) * 1.38f - Z * 2},
                         std::vector<float>(4, .005f));
        // Navigation lantern and pen number board.
        a = 2.05f;
        p = ring(inner - .06f, a, 1.1f);
        pen.rod(p, p + Z * .85f, .024f, zinc, 12);
        pen.drum(p + Z * .85f, .075f, .075f, .1f, grey, 20);
        pen.drum(p + Z * .95f, .06f, .045f, .11f, yellow, 20);
        pen.in(at(ring(inner - .02f, 1.33f, .86f)) * Mat4::rotation_z(1.33f)).box({}, {.012f, .52f, .34f}, yellow, .004f);
    }

    static float square(float x) { return x * x; }

    void moorings() {
        Mesh m = mesh("Mooring buoy");
        Pen pen{&m, buoy};
        // Rotationally moulded can with a moulded eye through each end.
        std::vector<Vec2> shape{{0, -.62f}, {.2f, -.6f}, {.4f, -.48f}, {.52f, -.28f}, {.55f, 0}, {.52f, .28f}, {.4f, .48f}, {.2f, .6f}, {0, .62f}};
        pen.grid(40, 32, yellow, [&](float u, float v) {
            float t = v * (shape.size() - 1);
            int i = std::min(int(t), int(shape.size()) - 2);
            Vec2 q = shape[i] + (shape[i + 1] - shape[i]) * (t - i);
            float b = -kHalfPi + kPi * v;
            Vec3 smooth = radial(kTwoPi * u) * (.55f * std::pow(std::max(0.f, std::cos(b)), .72f)) + Z * (.62f * std::sin(b));
            return lerp(smooth, radial(kTwoPi * u) * q.x + Z * q.y, .25f);
        });
        pen.drum({0, 0, -.045f}, .572f, .572f, .09f, yellow, 40);
        pen.drum({0, 0, .55f}, .13f, .1f, .16f, yellow, 20);
        Path eye;
        for (int i = 0; i < 20; ++i) eye.push_back(Vec3{.09f * std::cos(kTwoPi * i / 20), 0, .77f + .09f * std::sin(kTwoPi * i / 20)});
        pen.pipe(eye, .02f, zinc, 10, true);
        auto id = prototype("Mooring buoy", std::move(m));
        float c = outer * .86f + 3.1f;
        for (int k = 0; k < 4; ++k) {
            float sx = k & 1 ? 1.f : -1.f, sy = k & 2 ? 1.f : -1.f;
            Vec3 p{sx * c + .4f * noise({float(k), 1, 0}, 1), sy * c + .4f * noise({float(k), 5, 0}, 1), 0};
            p.z = .8f * sea.surface(p.x, p.y, .4f).z + .1f;
            float lean = .17f + .1f * noise({float(k), 9, 0}, 1);
            float yaw = std::atan2(-p.y, -p.x);
            InstanceState st;
            st.tint_scale = Vec3(.9f + .15f * hash_float(k + 5));
            out.instances[id].add(at(p) * Mat4::rotation_z(yaw) * Mat4::rotation_y(lean), st);
            // Two bridles to the collar and a chafe-weighted leg to the anchor.
            for (float e : {-.26f, .26f}) {
                float a = std::atan2(p.y, p.x) + e;
                Vec3 q = ring(outer + .02f, a, .05f), d = q - p;
                Path rope_path;
                for (int j = 0; j <= 10; ++j) {
                    float t = j / 10.f;
                    Vec3 r = p + d * t - Z * (.05f + .5f * std::sin(kPi * t));
                    rope_path.push_back(r);
                }
                lines.add_strand(rope_path, std::vector<float>(rope_path.size(), .018f));
                Path wrap;
                for (int j = 0; j < 14; ++j) {
                    float b = kTwoPi * j / 13;
                    wrap.push_back(ring(outer - .225f + .24f * std::cos(b), a, .055f + .24f * std::sin(b)));
                }
                lines.add_strand(wrap, std::vector<float>(wrap.size(), .018f));
            }
            Vec3 away = normalize(Vec3{p.x, p.y, 0});
            lines.add_strand({p - Z * .5f, p + away * 1.5f - Z * 1.4f, p + away * 4 - Z * 3.5f, p + away * 9 - Z * 7.5f}, std::vector<float>(4, .024f));
        }
    }

    void salmon() {
        Mesh m = mesh("Salmon");
        Pen pen{&m, stock};
        pen.grid(12, 18, fish, [&](float u, float v) {
            float body = std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .72f))), .8f) * .5f + .06f;
            Vec3 d = radial(kTwoPi * u);
            return Vec3{(.5f - v) * .72f, .024f * std::sin(5 * v) + d.x * .075f * body, d.y * .135f * body};
        });
        pen.grid(1, 4, fish, [&](float u, float v) { return Vec3{-.34f - .13f * u, .02f, (v - .5f) * (.06f + .17f * u)}; });
        m.double_sided = true;
        auto id = prototype("Salmon", std::move(m));
        Rng rng(seed.child("school"));
        for (int i = 0; i < 260; ++i) {
            float r = lerpf(1.7f, inner - .8f, std::sqrt(rng.uniform())), a = rng.uniform() * kTwoPi;
            float depth = -.22f - 1.5f * rng.uniform(), size = rng.range(.8f, 1.25f), veer = rng.normal(0, .22f);
            // The school circles the pen in one direction.
            out.instances[id].add(at(radial(a) * r + Z * depth) * Mat4::rotation_z(a + kHalfPi + veer) * Mat4::scale(size));
        }
    }

    // Lapping foam on the collar, feed slick inside, wind streaks outside.
    float flecks(float x, float y) const {
        float r = std::hypot(x, y), a = std::atan2(y, x);
        float broken = noise({x, y, 4}, 2.3f, 3), patch = noise({x, y, 8}, .45f);
        float lee = .5f + .5f * std::cos(a - 2.2f);
        float lap = std::exp(-square((r - outer - .03f) / .11f)) + .6f * std::exp(-square((r - inner + .27f) / .1f));
        float drift = r > outer ? lee * std::exp(-(r - outer) / .8f) : .5f * std::exp(-square((r - 1.7f) / .5f));
        // Bubbles gather in lacy clots with open water between.
        float lace = smoothstep(-.3f, .35f, noise({x, y, 12}, 6.5f, 2));
        float f = saturate(lap * lace * (.2f + 1.9f * broken + 1.1f * patch) + drift * smoothstep(.2f, .55f, broken + .5f * patch) * .28f);
        return .62f * smoothstep(.05f, 1, f);
    }

    void complete() {
        out.meshes.push_back(std::move(pipes));
        out.meshes.push_back(std::move(kit));
        out.curves.push_back(std::move(lines));
        geom_ops::populate_surface_attrs(out);
        part_attrs(.4f);
        auto& m = out.meshes.front();
        m.face_materials.resize(m.triangle_count(), hdpe);
        for (size_t f = 0; f < m.triangle_count(); ++f) {
            Vec3 p = (m.positions[m.indices[3 * f]] + m.positions[m.indices[3 * f + 1]] + m.positions[m.indices[3 * f + 2]]) / 3;
            float slime = .045f + .09f * noise(p, 2.4f, 4);
            if (p.z < slime && p.z > -1) m.face_materials[f] = fouled;
        }
        for (size_t i = 0; i < m.positions.size(); ++i) {
            Vec3 p = m.positions[i];
            // Gull lime and salt dull the walkway side.
            m.attrs[i].moisture = .8f * smoothstep(.24f, .06f, p.z);
            m.attrs[i].height_above_ground = 1.2f;
            m.attrs[i].wear = saturate(grime * (.4f + 1.8f * noise(p, 1.9f, 4)));
        }
        out.meshes.push_back(sea.mesh("Sea surface", ocean, clear, foam, {.0022f, .0072f, .0078f}, expanse, .11f, 640,
                                      .026f, {inner - .6f, outer + .55f}, [&](float x, float y) { return flecks(x, y); }));
    }

    void build() {
        out.terrain_hint.enabled = false;
        out.terrain_hint.scatter_grass = false;
        out.terrain_hint.preferred_target_z = .75f;
        out.terrain_hint.preferred_camera_dist = 25;
        collars();
        brackets();
        nets();
        feed_system();
        moorings();
        salmon();
        complete();
        float half = outer * .86f + 3.9f;
        out.bounds = {{-half, -half, -.35f}, {half, half, 2.2f}};
        out.estimated_mass_kg = 4300;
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
    out.asset_name = "aquaculture_fish_cage_ring";
    out.category = "structure.maritime";
    Pen16(out, seed, env, params).build();
    trim(out);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("aquaculture_fish_cage_ring", "structure.maritime",
                    "Floating twin-collar HDPE salmon pen with bird net, rotary feeder and mooring buoys",
                    generate_asset)
