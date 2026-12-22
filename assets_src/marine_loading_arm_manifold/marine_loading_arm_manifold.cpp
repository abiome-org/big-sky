#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using geom_ops::append_mesh;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Poly = std::vector<Vec2>;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float ends[] = {-1.f, 1.f};

Mat4 at(float x, float y, float z) { return Mat4::translation({x, y, z}); }

// Drawing frame of a face: x to the viewer's right, y up, z outward.
Mat4 facing(Vec3 o, Vec3 n, Vec3 up = Z) { return Mat4::from_basis(cross(up, n), up, n, o); }

// Centred rolled section with its corner radius cut as a chamfer.
Poly rect(float w, float h, float c = 0) {
    float x = .5f * w, y = .5f * h;
    if (c <= 0) return {{-x, -y}, {x, -y}, {x, y}, {-x, y}};
    return {{c - x, -y}, {x - c, -y}, {x, c - y}, {x, y - c}, {x - c, y}, {c - x, y}, {-x, y - c}, {-x, c - y}};
}

// Replace the corners of a polyline with short arcs.
Path fillet(const Path &p, float r, int n = 5) {
    Path q{p.front()};
    for (size_t i = 1; i + 1 < p.size(); i++) {
        Vec3 a = p[i - 1] - p[i], b = p[i + 1] - p[i];
        float d = std::min({r, .48f * length(a), .48f * length(b)});
        Vec3 s = p[i] + normalize(a) * d, e = p[i] + normalize(b) * d;
        for (int k = 0; k <= n; k++) {
            float t = float(k) / n;
            q.push_back(s * ((1 - t) * (1 - t)) + p[i] * (2 * t * (1 - t)) + e * (t * t));
        }
    }
    q.push_back(p.back());
    return q;
}

// Parabolic hang between two anchors, denser than a B-spline needs.
Path sag(Vec3 a, Vec3 b, float drop, int n = 10) {
    Path p;
    for (int i = 0; i <= n; i++) {
        float t = float(i) / n;
        p.push_back(lerp(a, b, t) - Z * (4 * drop * t * (1 - t)));
    }
    return p;
}

// Stencil capitals on a 4 x 6 grid. Digit pairs are pen positions, spaces lift the pen.
const char *glyph(char c) {
    static const std::map<char, const char *> pen = {
        {'A', "0004264440 0242"}, {'B', "00063645443303 3342413000"}, {'C', "4536160501103041"},
        {'D', "00063645413000"}, {'E', "46060040 0333"}, {'F', "460600 0333"}, {'G', "4536160501103041 4323"},
        {'H', "0006 4046 0343"}, {'I', "2026"}, {'K', "0006 4602 1340"}, {'L', "060040"}, {'M', "0006234640"},
        {'N', "00064046"}, {'O', "100105163645413010"}, {'P', "00063645443303"}, {'R', "00063645443303 2340"},
        {'S', "453616050413334241301001"}, {'T', "0646 2620"}, {'U', "060110304146"}, {'V', "062046"},
        {'W', "0610243046"}, {'X', "0046 0640"}, {'Y', "0623 4623 2320"}, {'0', "100105163645413010"},
        {'1', "152620"}, {'2', "0516364544000040"}, {'3', "05163645443313 334241301001"}, {'4', "30360242"},
        {'5', "460603334241301001"}, {'6', "4536160501103041423303"}, {'7', "064610"},
        {'8', "13040516364544331302011030414233"}, {'9', "011030414536160504133344"}, {'-', "1333"}, {'.', "2021"}};
    auto it = pen.find(c);
    return it == pen.end() ? "" : it->second;
}

struct Rig {
    Mesh *mesh;
    PartId part;
    MaterialId mat;
    Mat4 frame{};
    float tint = 0;

    Rig in(const Mat4 &f) const { return {mesh, part, mat, frame * f, tint}; }
    Rig in(Vec3 p) const { return in(Mat4::translation(p)); }
    Rig of(MaterialId m) const { return {mesh, part, m, frame, tint}; }
    Rig as(PartId p) const { return {mesh, p, mat, frame, tint}; }
    Rig shade(float t) const { return {mesh, part, mat, frame, t}; }
    void add(const Mesh &m) const { append_mesh(*mesh, m, frame, tint); }
    void box(Vec3 c, Vec3 size, float bevel = 0) const {
        in(c).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part));
    }
    // Convex section swept from a to b, optionally tapering. Stations along
    // the run keep baked occlusion local to the joints of a long member.
    void prism(const Poly &s, Vec3 a, Vec3 b, Vec3 up = Z, float pitch = 1.7f, Vec2 taper = {1, 1}) const {
        Vec3 d = normalize(b - a);
        if (std::abs(dot(d, up)) > .999f) up = std::abs(d.y) < .9f ? Y : X;
        Vec3 r = normalize(cross(up, d)), u = cross(d, r);
        int rows = std::max(1, int(std::ceil(length(b - a) / pitch)));
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto put = [&](Vec2 q, float t, Vec3 n) {
            q = {q.x * lerpf(1, taper.x, t), q.y * lerpf(1, taper.y, t)};
            m.positions.push_back(lerp(a, b, t) + r * q.x + u * q.y);
            m.normals.push_back(n);
            m.uvs.push_back({q.x + q.y, t});
        };
        for (size_t i = 0; i < s.size(); i++) {
            Vec2 p = s[i], q = s[(i + 1) % s.size()], e = q - p;
            Vec3 n = normalize(r * e.y - u * e.x);
            uint32_t k = m.positions.size();
            for (int j = 0; j <= rows; j++) {
                put(p, float(j) / rows, n);
                put(q, float(j) / rows, n);
                uint32_t c = k + 2 * j;
                if (j < rows) m.indices.insert(m.indices.end(), {c, c + 1, c + 3, c, c + 3, c + 2});
            }
        }
        for (int e = 0; e < 2; e++) {
            uint32_t k = m.positions.size();
            for (Vec2 q : s) put(q, e, d * (e ? 1.f : -1.f));
            for (uint32_t i = 2; i < s.size(); i++)
                m.indices.insert(m.indices.end(), {k, k + (e ? i - 1 : i), k + (e ? i : i - 1)});
        }
        add(m);
    }
    void beam(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        prism(rect(w, h, .08f * std::min(w, h)), a, b, up);
    }
    // Flat plate cut to a convex outline in the XY plane of the frame.
    void plate(const Poly &s, float t) const { prism(s, Z * (-.5f * t), Z * (.5f * t), Y); }
    void cone(Vec3 a, Vec3 b, float r0, float r1, int n = 16) const {
        auto f = Basis::from_normal(b - a);
        float l = length(b - a);
        in(Mat4::from_basis(f.tangent, f.bitangent, f.normal, a))
            .add(geom_ops::make_cylinder(r0, r1, l, n, std::max(1, int(l / 2.4f)), mat, part));
    }
    void tube(Vec3 a, Vec3 b, float r, int n = 8) const { cone(a, b, r, r, n); }
    // Welded I section with its web along up.
    void iron(Vec3 a, Vec3 b, float w, float h, Vec3 up = Z) const {
        Vec3 d = normalize(b - a), u = normalize(up - d * dot(up, d));
        float t = std::max(.012f, .06f * h);
        prism(rect(.6f * t, h - 2 * t), a, b, up);
        for (float s : ends) prism(rect(w, t), a + u * (s * .5f * (h - t)), b + u * (s * .5f * (h - t)), up);
    }
    // Round bar or hose along a polyline with a transported frame.
    void pipe(const Path &p, float r, int n = 10) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        Vec3 side;
        float run = 0;
        for (size_t j = 0; j < p.size(); j++) {
            Vec3 d = normalize((j + 1 < p.size() ? normalize(p[j + 1] - p[j]) : Vec3{}) +
                               (j ? normalize(p[j] - p[j - 1]) : Vec3{}));
            side = j ? normalize(side - d * dot(side, d)) : Basis::from_normal(d).tangent;
            Vec3 over = cross(d, side);
            if (j) run += length(p[j] - p[j - 1]);
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * i / n;
                Vec3 o = side * std::cos(a) + over * std::sin(a);
                uint32_t k = m.positions.size(), q = k + n + 1;
                m.positions.push_back(p[j] + o * r);
                m.normals.push_back(o);
                m.uvs.push_back({a * r, run});
                if (i < n && j + 1 < p.size()) m.indices.insert(m.indices.end(), {k, k + 1, q + 1, k, q + 1, q});
            }
        }
        add(m);
    }
    // Turned profile in (radius, height) about Z. Rising runs face outward.
    void turn(const Poly &s, int n = 24, bool smooth = false) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        auto slope = [&](size_t j) {
            Vec2 d = s[j + 1] - s[j];
            return Vec2{d.y, -d.x} / std::max(1e-9f, length(d));
        };
        for (size_t j = 0; j + 1 < s.size(); j++) {
            Vec2 low = slope(j), high = low;
            if (smooth && j) low = low + slope(j - 1);
            if (smooth && j + 2 < s.size()) high = high + slope(j + 1);
            for (int e = 0; e < 2; e++)
                for (int i = 0; i <= n; i++) {
                    Vec2 q = s[j + e], w = e ? high : low;
                    float a = kTwoPi * i / n, c = std::cos(a), v = std::sin(a);
                    uint32_t k = m.positions.size(), t = k + n + 1;
                    m.positions.push_back({q.x * c, q.x * v, q.y});
                    m.normals.push_back(normalize(Vec3{w.x * c, w.x * v, w.y}));
                    m.uvs.push_back({a, q.y});
                    if (!e && i < n) m.indices.insert(m.indices.end(), {k, k + 1, t + 1, k, t + 1, t});
                }
        }
        add(m);
    }
    // Painted marking: a one-sided convex outline in the XY plane of the frame.
    void flat(const Poly &s) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        for (uint32_t i = 0; i < s.size(); i++) {
            m.positions.push_back({s[i].x, s[i].y, 0});
            m.normals.push_back(Z);
            m.uvs.push_back(s[i]);
            if (i > 1) m.indices.insert(m.indices.end(), {0u, i - 1, i});
        }
        add(m);
    }
    // Stencilled lettering centred on the frame origin.
    void print(const std::string &text, float h) const {
        float g = h / 6.9f, w = .9f * g, pen = -.5f * (6.2f * g * text.size() - 2.2f * g);
        for (char c : text) {
            std::string p;
            std::vector<std::string> runs{""};
            for (const char *k = glyph(c); *k; ++k)
                *k == ' ' ? runs.push_back("") : runs.back().push_back(*k);
            for (auto &run : runs)
                for (size_t i = 0; i + 3 < run.size(); i += 2) {
                    Vec2 a{pen + (run[i] - '0') * g, (run[i + 1] - '3') * g};
                    Vec2 b{pen + (run[i + 2] - '0') * g, (run[i + 3] - '3') * g};
                    Vec2 d = (b - a) / std::max(1e-6f, length(b - a)), n{-d.y * .5f * w, d.x * .5f * w};
                    a = a - d * (.42f * w), b = b + d * (.42f * w);
                    flat({a - n, b - n, b + n, a + n});
                }
            pen += 6.2f * g;
        }
    }
    // Tubular guardrail standing on a path, with knee rail and toe board.
    void rail(const Path &p, float h = 1.1f, float gap = 1.6f, float r = .022f) const {
        for (size_t i = 0; i + 1 < p.size(); i++) {
            Vec3 a = p[i], b = p[i + 1];
            int n = std::max(1, int(std::ceil(length(b - a) / gap)));
            for (int k = i ? 1 : 0; k <= n; k++) {
                Vec3 q = lerp(a, b, float(k) / n);
                tube(q, q + Z * h, r, 6);
            }
            tube(a + Z * h, b + Z * h, r, 6);
            tube(a + Z * (.55f * h), b + Z * (.55f * h), .8f * r, 6);
            if (std::abs(a.z - b.z) < .05f) prism(rect(.008f, .12f), a + Z * .06f, b + Z * .06f);
        }
    }
    // Grated walkway on edge channels. The mask adds rails to the left (1) or right (2) of travel.
    void walk(Vec3 a, Vec3 b, float w, MaterialId grate, int mask = 3) const {
        Vec3 d = normalize(b - a), l = normalize(cross(Z, d));
        of(grate).prism(rect(w, .035f), a - Z * .02f, b - Z * .02f);
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.05f, .14f), a + o - Z * .06f, b + o - Z * .06f);
            if (mask & (s > 0 ? 1 : 2)) rail({a + o, b + o});
        }
    }
    void stair(Vec3 a, Vec3 b, float w, MaterialId grate, bool rails = true) const {
        Vec3 h = b - a;
        h.z = 0;
        Vec3 d = normalize(h), l = cross(Z, d);
        int n = std::max(2, int(std::round((b.z - a.z) / .2f)));
        for (int i = 1; i < n; i++) of(grate).in(Mat4::from_basis(d, l, Z, lerp(a, b, float(i) / n))).box({}, {.27f, w, .035f});
        for (float s : ends) {
            Vec3 o = l * (s * .5f * w);
            prism(rect(.045f, .22f), a + o, b + o);
            if (rails) rail({a + o, b + o}, 1.05f, 1.5f);
        }
    }
    // Rung ladder rising from p. n points away from the wall; hoops start at 2.3 m.
    void ladder(Vec3 p, Vec3 n, float h, bool cage = true) const {
        Vec3 l = cross(Z, n);
        for (float s : ends) prism(rect(.06f, .014f), p + l * (s * .22f), p + l * (s * .22f) + Z * (h + 1), n);
        for (float z = .25f; z < h; z += .3f) tube(p - l * .22f + Z * z, p + l * .22f + Z * z, .011f, 5);
        if (!cage || h < 3.2f) return;
        auto hoop = [&](float a) { return p + l * (.36f * std::cos(a)) + n * (.36f + .36f * std::sin(a)); };
        for (float z = 2.3f; z < h + 1; z += .9f) {
            Path q{p - l * .22f + Z * z};
            for (int i = 8; i >= 0; i--) q.push_back(hoop(-.45f + (kPi + .9f) * i / 8) + Z * z);
            q.push_back(p + l * .22f + Z * z);
            pipe(q, .012f, 4);
        }
        for (int i = 1; i < 6; i++) {
            Vec3 q = hoop(kPi * i / 6);
            tube(q + Z * 2.3f, q + Z * (h + 1), .009f, 4);
        }
    }
    // Rust breaking through the paint, with a stain running down the frame's -Y.
    void scab(Rng &r, float size, float run) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        constexpr int n = 13;
        float phase = r.range(0, 99);
        m.positions.push_back({});
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n, c = std::cos(a), s = std::sin(a);
            float q = size * (.62f + .75f * gradient_noise({2.1f * c + phase, 2.1f * s, phase}));
            m.positions.push_back({q * c, q * s * .7f - (s < -.7f ? run * r.uniform() : 0), 0});
            m.indices.insert(m.indices.end(), {0u, uint32_t(i + 1), uint32_t((i + 1) % n + 1)});
        }
        m.normals.assign(m.positions.size(), Z);
        add(m);
    }
    // Bolted flange pair on a pipe of radius r running along n.
    void flange(Vec3 c, Vec3 n, float r, MaterialId bolt, int k = 12) const {
        n = normalize(n);
        float R = 1.5f * r + .03f;
        for (float s : ends) tube(c + n * (s * .012f), c + n * (s * (.03f + .13f * r)), R, 28);
        auto f = Basis::from_normal(n);
        for (int i = 0; i < k; i++) {
            float a = kTwoPi * (i + .5f) / k;
            Vec3 o = c + (f.tangent * std::cos(a) + f.bitangent * std::sin(a)) * (.5f * (R + r) + .012f);
            of(bolt).tube(o - n * (.07f + .16f * r), o + n * (.07f + .16f * r), .013f + .02f * r, 6);
        }
    }
};

// Two-pack coating over primed plate. Chalking is folded into the reflectance.
MaterialId paint(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough = .46f, float coat = .12f) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.mat_class = MaterialClass::OpaqueDielectric;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.metallic = 0;
    m.anisotropy = 0;
    m.roughness = rough;
    m.coat_weight = coat;
    m.coat_roughness = .3f;
    m.bump_strength = .03f;
    m.weathering_tint = {.105f, .07f, .046f};
    m.thermal_emissivity = .91f;
    return a.custom_materials.register_material(m);
}

MaterialId metal(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, float metallic) {
    auto m = a.custom_materials.get(mat_id(B::GalvanizedSteel));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.metallic = metallic;
    m.weathering_tint = {.12f, .075f, .045f};
    return a.custom_materials.register_material(m);
}

// Dielectric without pattern: rubber, plastics, road paint.
MaterialId plain(AssetGeometry &a, const char *name, Vec3 rgb, float nir, float rough, D detail = D::None) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    m.weathering_tint = {.085f, .074f, .06f};
    return a.custom_materials.register_material(m);
}

// Trafficked paving keeps its pores scoured, so it borrows the aggregate and
// crack field of asphalt instead of the mossy cast-concrete response.
MaterialId pavement(AssetGeometry &a, const char *name, Vec3 rgb, float nir) {
    auto m = a.custom_materials.get(mat_id(B::AsphaltWeathered));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.bump_strength = .15f;
    m.roughness = .82f;
    m.weathering_tint = rgb * .38f;
    return a.custom_materials.register_material(m);
}

// Streaks gather on steep plate, chalk and dust on ledges. The renderer turns
// the drip channel into vertical runs in world space.
void weather(AssetGeometry &a, Seed seed, float amount) {
    Vec3 o = Rng(seed).unit_sphere() * 40;
    auto coat = [&](Mesh &m) {
        for (size_t i = 0; i < m.positions.size(); i++) {
            auto &t = m.attrs[i];
            float blotch = fbm(o + m.positions[i] * .43f, 3), steep = 1 - std::abs(m.normals[i].z);
            t.wear = saturate(t.wear + amount * (.24f + .55f * blotch));
            t.drip_factor = saturate(amount * steep * (.62f + 1.1f * blotch));
            t.color_jitter = clampf(t.color_jitter + .3f * blotch, -1, 1);
        }
    };
    for (auto &m : a.meshes) geom_ops::ensure_attrs(m), coat(m);
    for (auto &p : a.prototypes)
        for (auto &m : p.meshes) geom_ops::ensure_attrs(m), coat(m);
}

// Cone fender pair behind a rubbing panel, hung from the cope (z = 0), facing +Y.
void fender(Rig p, MaterialId rust, MaterialId chain) {
    p.box({0, .82f, -1.75f}, {2.1f, .1f, 3.5f}, .04f);
    for (float s : ends)
        for (float z : {-.75f, -2.6f}) {
            p.in(Mat4::translation({s * .5f, 0, z}) * Mat4::rotation_x(-kHalfPi))
                .turn({{.44f, 0}, {.44f, .08f}, {.25f, .3f}, {.33f, .6f}, {.36f, .78f}, {0, .78f}}, 18, true);
            p.of(chain).tube({s * .95f, .02f, z + .5f}, {s * .95f, .78f, z - .1f}, .035f, 6);
        }
    for (float z : {-.6f, -1.75f, -2.9f})
        for (float x : {-.7f, 0.f, .7f}) p.of(rust).tube({x, .86f, z}, {x, .885f, z}, .05f, 8);
}

// Mean water level is z = 0. The ship lies off +Y; the trestle arrives from -Y.
constexpr float deck = 4.2f, halfX = 6.f, halfY = 4.f, slabT = .85f, trestleY = -10.6f, seabed = -3.2f;
constexpr float pipeZ = deck + .78f, headerY = -1.75f, armY = 1.55f;

struct Jetty {
    AssetGeometry &out;
    Seed seed;
    const EnvState &env;
    float wear, tide, reach;

    PartId piles = out.register_part("Piles and pile caps", "infrastructure.pile");
    PartId slab = out.register_part("Dolphin deck", "infrastructure.quay");
    PartId growth = out.register_part("Tidal fouling", "marine.fouling");
    PartId berth = out.register_part("Fenders, hooks and ladder", "infrastructure.mooring");
    PartId risers = out.register_part("Riser columns", "loading_arm.base");
    PartId arms = out.register_part("Articulated arms", "loading_arm.structure");
    PartId product = out.register_part("Product piping", "loading_arm.pipe");
    PartId weights = out.register_part("Counterweights", "loading_arm.counterweight");
    PartId couplers = out.register_part("Emergency release couplers", "loading_arm.coupler");
    PartId header = out.register_part("Pipe headers and valves", "pipeline.manifold");
    PartId booth = out.register_part("Control booth", "building.control");
    PartId monitor = out.register_part("Fire monitor tower", "safety.fire_monitor");
    PartId access = out.register_part("Guardrails, stairs and gratings", "infrastructure.barrier");
    PartId trestle = out.register_part("Approach trestle", "infrastructure.trestle");
    PartId ropes = out.register_part("Pantograph cables", "loading_arm.cable");
    PartId marks = out.register_part("Deck markings", "ground.marking");

    MaterialId blue{}, silver{}, clad{}, white{}, yellow{}, red{}, grate{}, steel{}, stud{}, rope{}, black{}, dark{}, rust{}, glass{}, lens{}, precast{}, topping{}, mussel{}, algae{}, orange{}, line{}, stain{};

    void materials(const std::string &color) {
        if (color == "green") blue = paint(out, "arm_green", {.02f, .13f, .08f}, .2f);
        else if (color == "white") blue = paint(out, "arm_white", {.52f, .525f, .51f}, .57f);
        else blue = paint(out, "arm_blue", {.014f, .085f, .245f}, .14f, .4f, .2f);
        silver = metal(out, "aluminium_enamel", {.42f, .43f, .435f}, .42f, .42f, .55f);
        clad = metal(out, "insulation_jacket", {.5f, .51f, .515f}, .48f, .33f, .85f);
        white = paint(out, "booth_white", {.55f, .555f, .535f}, .6f);
        yellow = paint(out, "safety_yellow", {.62f, .33f, .016f}, .57f);
        red = paint(out, "fire_red", {.38f, .02f, .014f}, .42f, .38f, .2f);
        orange = paint(out, "lifebuoy_orange", {.62f, .13f, .015f}, .6f);
        grate = metal(out, "galvanised_grating", {.2f, .212f, .22f}, .19f, .56f, .6f);
        steel = metal(out, "machined_steel", {.33f, .325f, .315f}, .33f, .34f, .9f);
        stud = metal(out, "cadmium_stud", {.24f, .21f, .14f}, .22f, .44f, .8f);
        rope = metal(out, "greased_wire_rope", {.06f, .058f, .054f}, .07f, .5f, .5f);
        black = plain(out, "fender_rubber", {.018f, .018f, .018f}, .03f, .78f);
        lens = metal(out, "lamp_lens", {.64f, .65f, .64f}, .6f, .16f, .3f);
        precast = pavement(out, "marine_precast_concrete", {.215f, .202f, .172f}, .24f);
        topping = pavement(out, "deck_topping_concrete", {.2f, .19f, .166f}, .235f);
        mussel = plain(out, "mussel_band", {.022f, .021f, .022f}, .035f, .6f, D::BarkFissure);
        algae = plain(out, "tidal_algae", {.036f, .05f, .022f}, .24f, .74f, D::ForestDuff);
        line = plain(out, "edge_paint", {.52f, .3f, .03f}, .5f, .7f);
        stain = plain(out, "rust_wash", {.12f, .062f, .032f}, .15f, .8f, D::AsphaltPaving);
        dark = mat_id(B::DarkInterior), rust = mat_id(B::RustedSteel), glass = mat_id(B::ArchitecturalGlass);
    }

    Rig make(const char *name, PartId part, MaterialId mat, Mat4 f = {}) {
        auto &m = out.meshes.emplace_back();
        m.name = name;
        m.default_material = mat;
        m.default_part = part;
        return {&m, part, mat, f};
    }
    uint32_t proto(const char *name, PartId part, MaterialId mat, auto build) {
        Prototype p;
        p.name = name;
        p.meshes.emplace_back().name = name;
        build(Rig{&p.meshes[0], part, mat});
        return out.add_prototype(std::move(p));
    }
    void place(uint32_t id, const std::vector<Mat4> &xf) {
        InstanceGroup g;
        g.prototype_index = id;
        for (auto &m : xf) g.add(m, {.instance_id = uint32_t(g.count() + 1)});
        out.instances.push_back(std::move(g));
    }

    // Fouling collar: a noisy sleeve that thins toward the top of its zone.
    void collar(Rig r, Vec3 base, Vec3 axis, float rad, float lo, float hi, float thick, Seed key) {
        Vec3 o = Rng(key).unit_sphere() * 30;
        Mesh m;
        m.default_material = r.mat;
        m.default_part = growth;
        constexpr int n = 40;
        int rows = std::max(6, int((hi - lo) / .05f));
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * (i % n) / n, t = float(j) / rows;
                Vec3 d{std::cos(a), std::sin(a), 0};
                float edge = .16f * gradient_noise(o + d * 1.7f), z = lerpf(lo, hi + edge, t);
                Vec3 q = o + d * (rad * 7) + Z * (z * 7);
                float bump = thick * (.55f + .8f * gradient_noise(q) + .5f * gradient_noise(q * 2.7f)) * smoothstep(1, .62f, t);
                m.positions.push_back(base + axis * z + d * (rad + (j == rows ? -.012f : std::max(.002f, bump))));
                m.uvs.push_back({a, z});
                uint32_t k = j * (n + 1) + i, u = k + n + 1;
                if (i < n && j < rows) m.indices.insert(m.indices.end(), {k, k + 1, u + 1, k, u + 1, u});
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rows; j++) m.normals[j * (n + 1) + n] = m.normals[j * (n + 1)] = normalize(m.normals[j * (n + 1)] + m.normals[j * (n + 1) + n]);
        r.add(m);
    }

    void substructure() {
        auto r = make("Piles", piles, precast);
        auto f = make("Fouling", growth, mussel);
        int id = 0;
        auto pile = [&](float x, float y, float rad, Vec3 lean) {
            Vec3 axis = normalize(Z + lean), top{x, y, deck - slabT - .3f}, foot = top - axis * ((top.z - seabed) / axis.z), water = top - axis * (top.z / axis.z);
            r.shade(.25f * gradient_noise({x * 3.1f, y * 3.1f, .4f})).tube(foot, top, rad, 36);
            r.shade(-.2f).box({x, y, deck - slabT - .24f}, {2.9f * rad, 2.9f * rad, .5f}, .03f);
            Seed key = seed.child("pile", id++);
            collar(f.of(algae), water, axis / axis.z, rad, .1f, .62f + tide, .018f, key.child("algae"));
            collar(f, water, axis / axis.z, rad, -.9f, .2f + .55f * tide, .05f, key.child("mussel"));
        };
        for (float x : {-4.9f, -1.65f, 1.65f, 4.9f})
            for (float y : {-2.95f, 2.75f}) pile(x, y, .43f, {});
        for (float s : ends) pile(s * 3.3f, 0, .38f, {s * .13f, -.02f, 0});
        for (float s : ends) pile(s * 1.2f, trestleY + .9f, .34f, {-s * .07f, 0, 0});

        auto d = make("Deck slab", slab, precast);
        d.box({0, 0, deck - .5f * slabT}, {2 * halfX, 2 * halfY, slabT}, .06f);
        for (float x : {-4.9f, -1.65f, 1.65f, 4.9f}) d.shade(-.15f).box({x, 0, deck - slabT - .14f}, {1.05f, 2 * halfY - .5f, .4f}, .04f);
        // Topping bays with sealed joints, and a kerb that keeps spills on deck.
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 2; j++) {
                Rng g(seed.child("bay", i * 2 + j));
                float t = g.range(-.35f, .3f);
                d.of(topping).shade(t).box({(i - 1.5f) * 2.87f, (j - .5f) * 3.7f, deck + .012f}, {2.855f, 3.685f, .03f}, .004f);
            }
        for (float s : ends) {
            d.box({0, s * (halfY - .13f), deck + .1f}, {2 * halfX, .24f, .22f}, .03f);
            d.box({s * (halfX - .13f), 0, deck + .1f}, {.24f, 2 * halfY - .5f, .22f}, .03f);
            d.of(line).as(marks).box({0, s * (halfY - .13f), deck + .213f}, {2 * halfX - .1f, .16f, .008f});
        }
        // Rust weeps from scuppers and reinforcement near the soffit.
        auto w = make("Weeps", slab, stain);
        for (int i = 0; i < int(6 + 26 * wear); i++) {
            Rng g(seed.child("weep", i));
            float s = g.chance(.5f) ? 1.f : -1.f, u = g.range(-halfX + .5f, halfX - .5f), z = g.range(deck - .55f, deck - .12f), size = g.range(.015f, .05f), run = g.range(.1f, .4f);
            if (g.chance(.6f)) w.in(facing({u, s * (halfY + .003f), z}, Y * s)).scab(g, size, run);
            else w.in(facing({s * (halfX + .003f), u * .62f, z}, X * s)).scab(g, size, run);
        }
        for (int i = 0; i < 16; i++) {
            Rng g(seed.child("drip", i));
            float x = g.range(-5, 5), y = g.range(-3, 3), size = g.range(.06f, .26f);
            w.in(at(x, y, deck + .029f + .0002f * i) * Mat4::rotation_z(g.range(0, 6))).scab(g, size, .3f * size);
        }
    }

    void mooring() {
        place(proto("Panel fender", berth, black, [&](Rig p) { fender(p, rust, rope); }), {at(-3.3f, halfY, deck - .15f), at(3.3f, halfY, deck - .15f)});
        // Quick-release mooring hooks at the seaward corners.
        place(proto("Quick release hook", berth, yellow, [&](Rig p) {
                  p.of(precast).box({0, 0, .16f}, {.95f, .95f, .3f}, .03f);
                  p.box({0, -.08f, .55f}, {.5f, .55f, .5f}, .05f);
                  p.of(black).tube({0, -.08f, .8f}, {0, -.08f, 1.08f}, .17f, 20);
                  for (float s : ends) {
                      p.in(facing({s * .14f, .3f, .55f}, X * s)).plate({{-.28f, -.13f}, {.3f, -.13f}, {.3f, .08f}, {-.28f, .14f}}, .07f);
                      p.of(steel).pipe(fillet({{s * .14f, .5f, .5f}, {s * .14f, .82f, .5f}, {s * .14f, .86f, .72f}, {s * .14f, .7f, .78f}}, .12f), .045f, 10);
                  }
              }), {at(-5.15f, 3.05f, deck), at(5.15f, 3.05f, deck)});
        auto r = make("Boat ladder", berth, yellow);
        Vec3 n = X;
        for (float s : ends) {
            r.tube({halfX + .16f, 1.f + s * .24f, -.7f}, {halfX + .16f, 1.f + s * .24f, deck + 1.25f}, .03f, 8);
            for (float z : {.6f, 2.6f, 4.f}) r.tube({halfX, 1.f + s * .24f, z}, {halfX + .16f, 1.f + s * .24f, z}, .022f, 6);
        }
        for (float z = -.6f; z < deck + .2f; z += .3f) r.tube(Vec3{halfX + .16f, .76f, z}, Vec3{halfX + .16f, 1.24f, z}, .016f, 6);
        for (float s : ends) r.of(black).box(n * (halfX + .1f) + Vec3{0, 1.f + s * .7f, 2.3f}, {.2f, .22f, 3.6f}, .04f);
        // Lifebuoys on the rail.
        for (Vec3 c : {Vec3{halfX - .08f, -1.6f, deck + .85f}, Vec3{-halfX + .08f, 1.6f, deck + .85f}}) {
            float s = std::copysign(1.f, c.x);
            auto b = r.in(facing(c + X * (s * .1f), X * s));
            for (int i = 0; i < 8; i++) {
                Path q;
                for (int k = 0; k <= 5; k++) q.push_back({.29f * std::cos(kTwoPi * (i + k / 5.f) / 8), .29f * std::sin(kTwoPi * (i + k / 5.f) / 8), 0});
                b.of(i % 2 ? white : orange).pipe(q, .062f, 10);
            }
        }
    }

    // Gate valve on a horizontal run along n, with yoke and actuator above.
    void valve(Rig r, Vec3 c, Vec3 n, float rad, bool motor) {
        r.of(blue).tube(c - n * (1.5f * rad), c + n * (1.5f * rad), 1.12f * rad, 24);
        r.of(blue).cone(c, c + Z * (2.3f * rad), 1.25f * rad, .95f * rad, 24);
        for (float s : ends) r.flange(c + n * (s * 1.75f * rad), n, rad, stud, 10);
        r.of(blue).tube(c + Z * (2.3f * rad), c + Z * (2.55f * rad), 1.35f * rad, 24);
        Vec3 l = cross(Z, n), t = c + Z * (4.6f * rad);
        for (float s : ends) r.of(blue).beam(c + l * (s * .55f * rad) + Z * (2.5f * rad), t + l * (s * .3f * rad), .04f, .05f);
        r.of(steel).tube(c + Z * (2.4f * rad), t + Z * (motor ? .1f : .35f), .022f, 8);
        if (motor) {
            r.of(yellow).box(t + Z * .16f, {.32f, .32f, .32f}, .06f);
            r.of(yellow).tube(t + Z * .16f, t + Z * .16f + l * .42f, .1f, 18);
            r.of(dark).box(t + Z * .16f - l * .17f, {.16f, .03f, .16f}, .01f);
        } else {
            Path ring;
            for (int i = 0; i <= 24; i++) ring.push_back(t + Vec3{.24f * std::cos(kTwoPi * i / 24), .24f * std::sin(kTwoPi * i / 24), .2f});
            r.of(red).pipe(ring, .017f, 6);
            for (int i = 0; i < 4; i++) r.of(red).tube(t + Z * .2f, ring[i * 6], .012f, 5);
        }
    }

    void manifold(const std::vector<float> &xs) {
        auto r = make("Product lines", header, silver);
        constexpr float rad = .17f;
        for (size_t i = 0; i < xs.size(); i++) {
            float x = xs[i];
            r.of(i == 1 ? clad : silver).pipe({{x, trestleY, pipeZ}, {x, headerY - 1.1f, pipeZ}}, i == 1 ? .23f : rad, 28);
            r.pipe({{x, headerY - 1.12f, pipeZ}, {x, armY - .55f, pipeZ}}, rad, 28);
            r.pipe(fillet({{x, armY - .56f, pipeZ}, {x, armY, pipeZ}, {x, armY, pipeZ + .65f}}, .3f, 8), rad, 28);
            valve(r, {x, headerY - .45f, pipeZ}, Y, rad, true);
            r.flange({x, trestleY + .08f, pipeZ}, Y, rad, stud);
            valve(r, {x, .35f, pipeZ}, Y, rad, false);
            r.flange({x, armY - .62f, pipeZ}, Y, rad, stud);
            r.flange({x, armY, pipeZ + .62f}, Z, rad, stud);
            for (float y : {-3.2f, -.75f, .95f}) {
                r.of(blue).iron({x - .3f, y, deck + .34f}, {x + .3f, y, deck + .34f}, .14f, .2f);
                for (float s : ends) r.of(blue).box({x + s * .22f, y, deck + .14f}, {.1f, .12f, .26f});
                r.of(precast).box({x, y, deck + .05f}, {.8f, .4f, .1f}, .02f);
                r.of(steel).box({x, y, pipeZ - rad - .03f}, {.22f, .14f, .1f}, .01f);
            }
            // Drain and vapour connections in small bore.
            r.pipe(fillet({{x + rad, -.2f, pipeZ}, {x + .42f, -.2f, pipeZ}, {x + .42f, -.2f, deck + .32f}, {x + .42f, headerY + .55f, deck + .32f}}, .1f), .032f, 10);
            r.of(red).box({x + .42f, -.2f, pipeZ - .18f}, {.09f, .09f, .11f}, .015f);
            r.of(steel).tube({x, -1.1f, pipeZ + rad}, {x, -1.1f, pipeZ + rad + .2f}, .016f, 6);
            r.of(white).tube({x - .035f, -1.1f, pipeZ + rad + .26f}, {x + .035f, -1.1f, pipeZ + rad + .26f}, .075f, 18);
        }
        // Common header ties the lines together behind the valves.
        r.pipe({{xs.front() - .7f, headerY + .55f, pipeZ}, {xs.back() + .7f, headerY + .55f, pipeZ}}, .13f, 24);
        for (float s : ends) {
            float x = s < 0 ? xs.front() - .7f : xs.back() + .7f;
            r.flange({x, headerY + .55f, pipeZ}, X, .13f, stud, 8);
            r.of(blue).tube({x + s * .06f, headerY + .55f, pipeZ}, {x + s * .1f, headerY + .55f, pipeZ}, .21f, 24);
        }
        r.pipe({{xs.front() - .4f, headerY + .55f, deck + .32f}, {xs.back() + .9f, headerY + .55f, deck + .32f}}, .045f, 12);
        // Fire main in red along the west edge.
        r.of(red).pipe(fillet({{-5.65f, trestleY, deck + .42f}, {-5.65f, -3.3f, deck + .42f}, {-5.65f, 2.2f, deck + .42f}, {-5.65f, 2.2f, deck + 1.f}}, .16f), .09f, 18);
        r.of(red).pipe(fillet({{-5.65f, -3.45f, deck + .42f}, {4.7f, -3.45f, deck + .42f}, {4.7f, -3.3f, deck + 1.f}}, .16f), .075f, 16);
        r.of(red).tube({-5.65f, 2.2f, deck + 1.f}, {-5.65f, 2.2f, deck + 1.12f}, .14f, 18);
        for (float s : ends) r.of(red).tube({-5.65f, 2.2f, deck + .86f}, {-5.65f + s * .22f, 2.2f, deck + .86f}, .05f, 12);
        // Steel drip tray under the risers.
        auto t = make("Drip tray", header, grate);
        float a = xs.front() - .7f, b = xs.back() + .85f;
        t.box({.5f * (a + b), armY + .1f, deck + .045f}, {b - a, 1.75f, .03f});
        for (float s : ends) {
            t.box({.5f * (a + b), armY + .1f + s * .875f, deck + .1f}, {b - a, .03f, .16f});
            t.box({s < 0 ? a : b, armY + .1f, deck + .1f}, {.03f, 1.75f, .16f});
        }
    }

    // Articulated arm. Angles in degrees from the horizontal, positive up, measured toward the ship.
    void arm(float x, float inner, float outer, int tag) {
        constexpr float R = .155f, off = .62f, L1 = 5.05f, L2 = 4.7f;
        const float zT = deck + 4.55f;
        auto s = make("Riser column", risers, blue);
        auto p = make("Arm piping", product, silver);
        auto a = make("Arm structure", arms, blue);
        auto w = make("Counterweight", weights, blue);
        // Riser: stiffened column with the product pipe standing in front.
        s.of(precast).box({x, armY, deck + .1f}, {1.3f, 1.3f, .2f}, .03f);
        s.box({x, armY - .42f, deck + .24f}, {1.f, .62f, .06f}, .01f);
        s.prism(rect(.44f, .44f, .03f), {x, armY - .45f, deck + .2f}, {x, armY - .45f, zT + .2f}, Y, 1.4f, {.86f, .86f});
        for (int k = 0; k < 4; k++) s.of(stud).tube({x + (k % 2 ? .4f : -.4f), armY - .42f + (k < 2 ? .22f : -.22f), deck + .22f}, {x + (k % 2 ? .4f : -.4f), armY - .42f + (k < 2 ? .22f : -.22f), deck + .36f}, .025f, 6);
        for (float e : ends) s.in(facing({x + e * .235f, armY - .45f, deck + .27f}, X * e)).plate({{-.3f, 0}, {.3f, 0}, {.05f, .5f}, {-.05f, .5f}}, .02f);
        for (float z : {1.9f, 3.4f}) {
            s.box({x, armY - .12f, deck + z}, {.5f, .5f, .07f}, .01f);
            s.of(steel).tube({x, armY, deck + z - .06f}, {x, armY, deck + z + .06f}, R + .035f, 24);
        }
        p.tube({x, armY, pipeZ + .6f}, {x, armY, zT - .5f}, R, 28);
        p.flange({x, armY, zT - .62f}, Z, R, stud);
        // Vertical slew swivel, then the trunnion elbow out to the arm plane.
        p.of(steel).tube({x, armY, zT - .5f}, {x, armY, zT - .24f}, R + .07f, 32);
        p.pipe(fillet({{x, armY, zT - .26f}, {x, armY, zT}, {x + off - .2f, armY, zT}}, .24f, 8), R, 28);
        p.of(steel).tube({x + .2f, armY, zT}, {x + .42f, armY, zT}, R + .08f, 32);
        s.of(yellow).in(facing({x, armY - .69f, deck + 2.7f}, -Y)).box({}, {.34f, .34f, .02f}, .005f);
        s.of(white).in(facing({x, armY - .225f, deck + 1.35f}, Y)).print("A" + std::to_string(tag), .3f);

        float i = deg_to_rad(inner), o = deg_to_rad(outer);
        Vec3 T{x + off, armY, zT}, u{0, std::cos(i), std::sin(i)}, nu{0, -std::sin(i), std::cos(i)};
        Vec3 A = T + u * L1, v{0, std::cos(o), std::sin(o)}, nv{0, -std::sin(o), std::cos(o)};
        // Inboard arm: pipe slung beneath a tapering box beam that runs on to the counterweight.
        p.pipe(fillet({{x + .4f, armY, zT}, T, T + u * .6f}, .24f, 8), R, 28);
        p.tube(T + u * .55f, A - u * .5f, R, 28);
        for (float k : {.8f, L1 - .75f}) p.flange(T + u * k, u, R, stud);
        p.pipe(fillet({A - u * .52f, A, A - X * .3f}, .24f, 8), R, 28);
        Vec3 back = T + nu * .42f - u * 2.75f, front = A + nu * .36f;
        a.prism(rect(.26f, .42f, .02f), T + nu * .4f, front, X, 1.2f, {.62f, .8f});
        a.prism(rect(.26f, .4f, .02f), T + nu * .4f, back, X, 1.2f, {1, .85f});
        for (int k = 0; k < 5; k++) a.prism(rect(.05f, .14f), T + u * (.9f + .82f * k) + nu * .1f, T + u * (.9f + .82f * k) + nu * .34f, X);
        for (float e : ends) a.in(Mat4::from_basis(u, nu, cross(u, nu), T + X * (e * .19f) + nu * .16f)).plate({{-.34f, -.3f}, {.34f, -.3f}, {.5f, .4f}, {-.5f, .4f}}, .035f);
        for (int k = 0; k < 4; k++) w.shade(k % 2 ? -.2f : .15f).prism(rect(.98f, .34f, .03f), back + u * (.1f + .27f * k), back + u * (.355f + .27f * k), nu);
        w.of(steel).tube(back + u * .02f - X * .36f, back + u * .02f + X * .36f, .03f, 8);
        w.of(yellow).prism(rect(1.f, .06f), back + u * .08f + nu * .2f, back + u * 1.2f + nu * .2f, nu);
        // Pantograph sheaves carry the outboard balance over the trunnion and apex.
        auto sheave = [&](Vec3 c, float rad) {
            Rig q = a.in(facing(c, X, Z));
            Path ring;
            for (int k = 0; k <= 40; k++) ring.push_back({rad * std::cos(kTwoPi * k / 40), rad * std::sin(kTwoPi * k / 40), 0});
            q.of(silver).pipe(ring, .045f, 8);
            for (int k = 0; k < 6; k++) q.of(silver).tube({}, ring[k * 6 + 2], .024f, 6);
            q.of(steel).tube(Z * -.09f, Z * .09f, .11f, 20);
        };
        Vec3 sx = X * .36f;
        sheave(T + sx, .56f), sheave(A + sx, .5f);
        a.of(steel).tube(T + X * .1f, T + sx, .08f, 16), a.of(steel).tube(A + X * .1f, A + sx, .07f, 16);
        a.prism(rect(.1f, .2f), T + sx + v * -.3f, T + sx - v * 1.5f, X);
        w.box(T + sx + X * .12f - v * 1.45f, {.34f, .4f, .4f}, .03f);

        // Outboard arm folds back into the riser plane.
        Vec3 O = A - X * off, E = O + v * L2;
        p.of(steel).tube(A - X * .2f, A - X * .42f, R + .075f, 32);
        p.pipe(fillet({A - X * .4f, O, O + v * .55f}, .24f, 8), R, 28);
        p.tube(O + v * .5f, E - v * .3f, .9f * R, 28);
        for (float k : {.7f, L2 - .5f}) p.flange(O + v * k, v, .9f * R, stud);
        a.prism(rect(.17f, .26f, .015f), O + nv * .3f - v * .25f, E + nv * .24f - v * .45f, X, 1.2f, {.7f, .7f});
        for (int k = 0; k < 4; k++) a.prism(rect(.04f, .11f), O + v * (.85f + 1.02f * k) + nv * .08f, O + v * (.85f + 1.02f * k) + nv * .28f, X);

        // Triple swivel hangs plumb, then the double-valve release coupler and QC/DC.
        auto c = make("Release coupler", couplers, silver);
        Vec3 h = E + Vec3{0, .02f, -.42f};
        c.pipe(fillet({E - v * .32f, E, h, h + Y * .34f}, .2f, 8), .9f * R, 26);
        c.of(steel).tube(E + Z * -.26f, E + Z * -.1f, R + .055f, 28);
        c.of(steel).tube(h + Y * .2f, h + Y * .36f, R + .055f, 28);
        c.pipe(fillet({h + Y * .34f, h + Vec3{0, .62f, 0}, h + Vec3{0, .62f, -.3f}}, .2f, 8), .9f * R, 26);
        Vec3 q = h + Vec3{0, .62f, -.3f};
        c.of(steel).tube(q, q - Z * .13f, R + .055f, 28);
        c.of(red).tube(q - Z * .13f, q - Z * .37f, R + .09f, 28);
        c.of(yellow).tube(q - Z * .37f, q - Z * .43f, R + .14f, 28);
        c.of(red).tube(q - Z * .43f, q - Z * .67f, R + .09f, 28);
        for (float e : ends) {
            c.of(yellow).box(q + Vec3{e * .32f, 0, -.4f}, {.12f, .16f, .46f}, .02f);
            c.of(steel).tube(q + Vec3{e * .32f, .09f, -.6f}, q + Vec3{e * .32f, .09f, -.2f}, .03f, 10);
        }
        c.of(blue).tube(q - Z * .67f, q - Z * .84f, R + .05f, 28);
        for (int k = 0; k < 5; k++) {
            float g = kTwoPi * k / 5 + .3f;
            Vec3 d{std::cos(g), std::sin(g), 0};
            c.of(yellow).beam(q + d * (R + .1f) - Z * .7f, q + d * (R + .13f) - Z * 1.f, .06f, .08f);
            c.of(steel).box(q + d * (R + .07f) - Z * 1.f, {.09f, .09f, .06f}, .01f);
        }
        c.of(black).tube(q - Z * .84f, q - Z * .93f, R + .09f, 28);
        // Hydraulic hose loops back along the outboard arm.
        for (float e : {-.05f, .05f}) c.of(black).pipe(fillet({q + Vec3{.3f, e, -.25f}, h + Vec3{.42f, .3f + e, -.1f}, E + X * (.24f + e) - v * .2f, E - v * .9f + X * (.17f + e * .5f)}, .3f, 6), .017f, 8);
        a.of(black).tube(O + v * .5f + X * .12f + nv * .2f, E - v * .9f + X * .12f + nv * .2f, .014f, 6);

        CurveSet g;
        g.name = "Pantograph cables";
        g.type = CurveSet::CurveType::RoundBSpline;
        g.material = rope;
        g.part = ropes;
        for (float e : ends) {
            auto path = sag(T + sx + nu * (e * .56f), A + sx + nu * (e * .5f), .02f, 6);
            g.add_strand(path, std::vector<float>(path.size(), .013f));
        }
        out.curves.push_back(std::move(g));
        auto b = make("Arm rust", arms, rust);
        for (int k = 0; k < int(22 * wear); k++) {
            Rng n(seed.child("scab", tag * 100 + k));
            float e = n.chance(.5f) ? 1.f : -1.f, z = deck + .5f + 3.8f * std::pow(n.uniform(), 1.6f), t = n.range(-.15f, .15f), size = n.range(.007f, .025f), run = n.range(.03f, .2f);
            float half = .22f * lerpf(1, .86f, (z - deck - .2f) / 4.55f) + .004f;
            b.in(facing({x + e * half, armY - .45f + t, z}, X * e)).scab(n, size, run);
        }
    }

    void control() {
        constexpr float cx = -4.35f, cy = -2.35f, z = deck + 2.9f, W = 2.3f, D2 = 2.2f, H = 2.35f;
        auto r = make("Control booth", booth, white);
        auto f = make("Booth steelwork", booth, blue);
        for (float s : ends)
            for (float t : ends) {
                f.iron({cx + s * 1.05f, cy + t * 1.f, deck + .05f}, {cx + s * 1.05f, cy + t * 1.f, z - .2f}, .2f, .2f, Y);
                f.box({cx + s * 1.05f, cy + t * 1.f, deck + .05f}, {.4f, .4f, .04f}, .005f);
            }
        for (float s : ends) {
            f.iron({cx - 1.35f, cy + s * 1.f, z - .13f}, {cx + 1.95f, cy + s * 1.f, z - .13f}, .14f, .24f);
            f.beam({cx + s * 1.05f, cy - 1.f, deck + .25f}, {cx + s * 1.05f, cy + 1.f, z - .3f}, .08f, .08f);
        }
        f.beam({cx - 1.05f, cy - 1.f, z - .3f}, {cx + 1.05f, cy - 1.f, deck + .25f}, .08f, .08f);
        f.of(grate).box({cx + .3f, cy, z - .01f}, {3.4f, 2.5f, .04f});
        r.box({cx, cy, z + .08f}, {W, D2, .12f}, .02f);
        r.box({cx, cy, z + H + .06f}, {W + .5f, D2 + .5f, .14f}, .04f);
        r.of(grate).box({cx - .3f, cy - .3f, z + H + .3f}, {.9f, .7f, .36f}, .05f);
        r.of(dark).tube({cx - .3f, cy - .3f, z + H + .48f}, {cx - .3f, cy - .3f, z + H + .5f}, .26f, 20);
        // Insulated panels below a ribbon of raked glazing.
        for (float s : ends) {
            for (float t : ends) r.beam({cx + s * (.5f * W - .05f), cy + t * (.5f * D2 - .05f), z + .1f}, {cx + s * (.5f * W - .05f), cy + t * (.5f * D2 - .05f), z + H}, .11f, .11f);
            r.box({cx + s * (.5f * W - .04f), cy, z + .55f}, {.07f, D2 - .1f, .85f}, .01f);
            r.box({cx + s * (.5f * W - .04f), cy, z + H - .15f}, {.07f, D2 - .1f, .3f}, .01f);
            r.box({cx, cy + s * (.5f * D2 - .04f), z + .55f}, {W - .1f, .07f, .85f}, .01f);
            r.box({cx, cy + s * (.5f * D2 - .04f), z + H - .15f}, {W - .1f, .07f, .3f}, .01f);
            r.of(glass).box({cx + s * (.5f * W - .04f), cy, z + 1.49f}, {.012f, D2 - .2f, 1.05f});
            r.of(glass).box({cx, cy + s * (.5f * D2 - .04f), z + 1.49f}, {W - .2f, .012f, 1.05f});
            r.beam({cx, cy + s * (.5f * D2 - .04f), z + .95f}, {cx, cy + s * (.5f * D2 - .04f), z + 2.06f}, .06f, .06f);
        }
        r.of(blue).box({cx + .5f * W + .005f, cy - .45f, z + 1.12f}, {.05f, .85f, 2.0f}, .01f);
        r.of(glass).box({cx + .5f * W + .034f, cy - .45f, z + 1.62f}, {.01f, .5f, .7f});
        r.of(dark).box({cx, cy + .55f, z + .75f}, {W - .5f, .6f, .85f}, .05f);
        r.of(dark).box({cx - .1f, cy - .2f, z + .75f}, {.5f, .5f, .9f}, .05f);
        r.of(red).in(facing({cx, cy + .5f * D2 + .003f, z + .55f}, Y)).print("BERTH 3", .34f);
        auto a = make("Booth access", access, yellow);
        a.rail({{cx + 1.35f, cy - 1.25f, z}, {cx + 2.f, cy - 1.25f, z}, {cx + 2.f, cy - .55f, z}});
        a.rail({{cx + 2.f, cy + .3f, z}, {cx + 2.f, cy + 1.25f, z}, {cx + 1.3f, cy + 1.25f, z}});
        a.stair({cx + 1.6f, cy + 4.15f, deck + .02f}, {cx + 1.6f, cy + 1.25f, z}, .7f, grate);
        // Whip aerial and wind sock on the booth roof.
        a.of(white).tube({cx + .9f, cy + .8f, z + H}, {cx + .9f, cy + .8f, z + H + 2.2f}, .022f, 8);
        float droop = lerpf(.75f, .1f, saturate(.3f + env.wind_damage));
        Vec3 d = normalize(Vec3{.9f, -.35f, -droop}), m{cx + .9f, cy + .8f, z + H + 2.1f};
        for (int i = 0; i < 5; i++) a.of(i % 2 ? white : orange).cone(m + d * (.06f + .18f * i), m + d * (.24f + .18f * i), .11f - .012f * i, .098f - .012f * i, 14);
    }

    void firetower() {
        constexpr float cx = 4.7f, cy = -2.75f, top = deck + 6.6f, w = .62f;
        auto r = make("Monitor tower", monitor, red);
        for (float s : ends)
            for (float t : ends) {
                r.prism(rect(.11f, .11f), {cx + s * w, cy + t * w, deck}, {cx + s * .48f, cy + t * .48f, top}, X, 1.6f);
                r.of(precast).box({cx + s * w, cy + t * w, deck + .06f}, {.42f, .42f, .16f}, .02f);
            }
        constexpr int bays = 5;
        for (int i = 0; i < bays; i++) {
            float z0 = deck + (top - deck) * i / bays, z1 = deck + (top - deck) * (i + 1) / bays, a = lerpf(w, .48f, float(i) / bays), b = lerpf(w, .48f, float(i + 1) / bays);
            for (int k = 0; k < 4; k++) {
                float c = std::cos(kHalfPi * k), s = std::sin(kHalfPi * k), f = i % 2 ? 1.f : -1.f;
                auto pt = [&](float u, float v, float z) { return Vec3{cx + c * u - s * v, cy + s * u + c * v, z}; };
                r.beam(pt(-b, b, z1), pt(b, b, z1), .06f, .06f);
                r.beam(pt(-f * a, a, z0 + .05f), pt(f * b, b, z1 - .05f), .05f, .05f);
            }
        }
        auto a = make("Tower platform", access, yellow);
        a.of(grate).box({cx, cy, top + .03f}, {2.2f, 2.2f, .05f});
        for (float s : ends) a.beam({cx - 1.1f, cy + s * 1.08f, top - .05f}, {cx + 1.1f, cy + s * 1.08f, top - .05f}, .07f, .14f), a.beam({cx + s * 1.08f, cy - 1.1f, top - .05f}, {cx + s * 1.08f, cy + 1.1f, top - .05f}, .07f, .14f);
        a.rail({{cx + .35f, cy - 1.08f, top + .05f}, {cx - 1.08f, cy - 1.08f, top + .05f}, {cx - 1.08f, cy + 1.08f, top + .05f}, {cx + 1.08f, cy + 1.08f, top + .05f}, {cx + 1.08f, cy - 1.08f, top + .05f}}, 1.1f, 1.1f);
        a.ladder({cx + .66f, cy - .02f, deck + .1f}, X, top - deck, true);
        // Rising main, slewing base and foam nozzle trained on the berth.
        r.pipe(fillet({{cx, cy, deck + .6f}, {cx, cy, top + .6f}}, .1f), .09f, 18);
        r.flange({cx, cy, top + .4f}, Z, .09f, stud, 8);
        r.of(steel).tube({cx, cy, top + .58f}, {cx, cy, top + .72f}, .15f, 24);
        r.pipe(fillet({{cx, cy, top + .7f}, {cx, cy, top + .95f}, {cx - .3f, cy, top + .95f}, {cx - .3f, cy, top + 1.3f}, {cx, cy + .02f, top + 1.32f}, {cx, cy + .4f, top + 1.42f}}, .14f, 6), .08f, 16);
        Vec3 n = normalize(Vec3{-.12f, 1, .16f}), o{cx, cy + .35f, top + 1.4f};
        r.cone(o, o + n * 1.f, .085f, .065f, 18), r.cone(o + n * 1.f, o + n * 1.38f, .1f, .13f, 20);
        r.of(yellow).box(o + Vec3{.2f, -.3f, -.2f}, {.26f, .3f, .24f}, .04f);
        // Area light mast bracketed off the tower.
        r.of(grate).tube({cx + .55f, cy - .55f, top}, {cx + .55f, cy - .55f, top + 2.7f}, .045f, 10);
        for (float s : ends) {
            auto l = r.in(Mat4::translation({cx + .55f + s * .32f, cy - .5f, top + 2.62f}) * Mat4::rotation_x(.7f));
            l.of(grate).box({}, {.46f, .34f, .14f}, .03f), l.of(lens).box({0, 0, -.072f}, {.38f, .26f, .01f});
        }
        r.of(grate).tube({cx + .15f, cy - .55f, top + 2.6f}, {cx + .95f, cy - .55f, top + 2.6f}, .03f, 8);
    }

    void approach() {
        auto r = make("Trestle", trestle, precast);
        r.box({0, trestleY + .9f, deck - .55f}, {7.2f, .9f, .75f}, .05f);
        auto s = make("Trestle steel", trestle, blue);
        for (float x : {-3.4f, -1.2f, 1.2f, 3.5f}) s.iron({x, trestleY, deck - .02f - .15f}, {x, -halfY - .02f, deck - .02f - .15f}, .2f, .34f);
        for (float y : {trestleY + .3f, trestleY + 2.4f, trestleY + 4.5f}) {
            s.iron({-3.6f, y, deck + .17f}, {3.7f, y, deck + .17f}, .16f, .2f);
            for (float x : {-1.9f, .35f, 2.6f}) s.beam({x - .1f, y - .9f, deck - .1f}, {x + .1f, y + .9f, deck - .1f}, .05f, .07f);
        }
        auto a = make("Trestle walkway", access, yellow);
        a.walk({5.0f, trestleY, deck + .24f}, {5.0f, -halfY + .3f, deck + .24f}, 1.05f, grate);
        for (float y : {trestleY + .9f, trestleY + 3.6f}) a.of(blue).iron({3.4f, y, deck + .05f}, {5.6f, y, deck + .05f}, .14f, .2f);
        // Cable ladder with instrument and power runs.
        for (float e : ends) s.of(grate).prism(rect(.03f, .11f), {-4.25f + e * .24f, trestleY, deck + .42f}, {-4.25f + e * .24f, -3.5f, deck + .42f});
        for (float y = trestleY + .2f; y < -3.5f; y += .3f) s.of(grate).box({-4.25f, y, deck + .38f}, {.48f, .03f, .02f});
        for (int i = 0; i < 6; i++) s.of(black).tube({-4.42f + .068f * i, trestleY, deck + .42f}, {-4.42f + .068f * i, -3.5f, deck + .42f}, .014f + .003f * (i % 3), 8);
        for (float y : {trestleY + .9f, trestleY + 3.6f, trestleY + 5.9f}) s.beam({-5.6f, y, deck + .3f}, {-3.4f, y, deck + .3f}, .08f, .1f);
    }

    void guards() {
        auto a = make("Deck guardrails", access, yellow);
        float x = halfX - .13f, y = halfY - .13f, z = deck + .21f;
        a.rail({{-x, -y, z}, {-x, y, z}, {-1.2f, y, z}}, 1.1f, 1.5f);
        a.rail({{1.2f, y, z}, {x, y, z}, {x, 1.45f, z}}, 1.1f, 1.5f);
        a.rail({{x, .55f, z}, {x, -y, z}, {5.7f, -y, z}}, 1.1f, 1.5f);
        a.rail({{4.3f, -y, z}, {-x, -y, z}}, 1.1f, 1.5f);
        // Chains close the gap where couplers swing outboard.
        CurveSet c;
        c.name = "Rail chains";
        c.type = CurveSet::CurveType::RoundBSpline;
        c.material = yellow;
        c.part = access;
        for (float h : {.6f, 1.05f}) {
            auto p = sag({-1.2f, y, z + h}, {1.2f, y, z + h}, .16f, 10);
            c.add_strand(p, std::vector<float>(p.size(), .012f));
        }
        out.curves.push_back(std::move(c));
        // Hydraulic power pack and local control console.
        auto h = make("Hydraulic power pack", header, white);
        h.box({3.95f, .25f, deck + .72f}, {.72f, 1.25f, .9f}, .05f);
        h.of(blue).box({3.95f, .25f, deck + .18f}, {.85f, 1.4f, .2f}, .02f);
        h.of(black).tube({3.95f, -.1f, deck + 1.18f}, {3.95f, -.1f, deck + 1.55f}, .13f, 20);
        for (int i = 0; i < 3; i++) h.of(red).tube({4.1f, .45f + .16f * i, deck + 1.18f}, {4.1f, .45f + .16f * i, deck + 1.75f}, .055f, 14);
        h.box({-1.55f, 2.95f, deck + .62f}, {.7f, .4f, 1.1f}, .04f);
        h.of(dark).in(at(-1.55f, 2.86f, deck + 1.2f) * Mat4::rotation_x(.5f)).box({}, {.66f, .4f, .05f}, .01f);
        for (int i = 0; i < 6; i++) h.of(i % 3 ? yellow : red).in(at(-1.55f, 2.86f, deck + 1.2f) * Mat4::rotation_x(.5f)).tube({-.24f + .1f * i, 0, .02f}, {-.24f + .1f * i, 0, .07f}, .02f, 8);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &out) {
    out.asset_name = "marine_loading_arm_manifold";
    out.category = "structure.maritime";
    out.meshes.reserve(80); // Rigs keep pointers into this list while they build.
    float wear = saturate(env.weathering * (.55f + .7f * env.age));
    float reach = saturate(params.get_float("deployed", 1));
    Jetty c{out, seed, env, wear, .25f + .3f * env.age, reach};
    c.materials(params.get_string("color", "blue"));
    std::vector<float> xs{-1.55f, .6f, 2.75f};
    c.substructure();
    c.mooring();
    c.manifold(xs);
    // Two arms stand parked; the third is luffed out toward the ship's manifold.
    Rng pose(seed.child("pose"));
    float a = pose.range(84, 88), b = pose.range(87, 91), p = pose.range(-83, -80), q = pose.range(-86, -83);
    c.arm(xs[0], a, p, 1);
    c.arm(xs[1], b, q, 2);
    c.arm(xs[2], lerpf(86, 66, reach), lerpf(-82, -52, reach), 3);
    c.control();
    c.firetower();
    c.approach();
    c.guards();
    weather(out, seed.child("weather"), wear);

    auto &h = out.terrain_hint;
    h.patch_radius = 900;
    h.slope_deg = 0;
    h.relief_amplitude = 0;
    h.ground_material = h.accent_material = mat_id(B::ShallowWater);
    h.accent_radius = 0;
    h.scatter_grass = false;
    h.preferred_camera_dist = 16;
    h.preferred_target_z = 6.8f;
    // The open water beside the jetty carries no scattered stones.
    CutoutVolume berth;
    berth.half_extents = {9, 14, 2};
    berth.blend_width = 0;
    berth.surface_material = mat_id(B::ShallowWater);
    out.cutouts = {berth};
    out.estimated_mass_kg = 5.4e5;
    geom_ops::populate_surface_attrs(out);
    out.bounds = geom_ops::compute_asset_bounds(out);
    return true;
}

} // namespace

SIERRA_DEFINE_ASSET("marine_loading_arm_manifold", "structure.maritime",
                    "Oil and LNG jetty manifold with three counterweighted marine loading arms on a piled dolphin", generate)
