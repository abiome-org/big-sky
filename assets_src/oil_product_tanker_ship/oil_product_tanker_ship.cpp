#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
constexpr float kSides[]{1, -1};
float sq(float v) {
    return v * v;
}
float bell(float v) {
    return std::exp(-v * v);
}
Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Mat4 yaw(float rad) {
    return Mat4::rotation_z(rad);
}

// Fabrication helper. The bow points along +X, port is +Y, and z = 0 is the waterline.
struct Shop {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Shop local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Shop as(PartId id) const { return {mesh, id, frame}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = 0, float tint = 0) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p), tint);
    }
    void drum(Vec3 base, float r0, float r1, float h, Mat mat, int sides = 14) const {
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r0, r1, h, sides, 1, mat, part), frame * at(base));
    }
    void tube(Vec3 a, Vec3 b, float r, Mat mat, int sides = 7) const {
        auto f = Basis::from_normal(b - a);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(b - a), sides, 1, mat, part),
                              frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    // Rectangular section member with its depth in the vertical plane.
    void beam(Vec3 a, Vec3 b, float width, float depth, Mat mat) const {
        Vec3 u = normalize(b - a), v = cross(Z, u);
        v = length_sq(v) > 1e-6f ? normalize(v) : Y;
        local(Mat4::from_basis(u, v, cross(u, v), (a + b) * .5f)).box({}, {length(b - a), width, depth}, mat);
    }
    // Box girder tapering from section (w0, d0) to (w1, d1).
    void girder(Vec3 a, Vec3 b, Vec2 s0, Vec2 s1, Mat mat) const {
        Vec3 u = normalize(b - a), v = normalize(cross(Z, u)), n = cross(u, v);
        for (int k = 0; k < 4; k++) {
            auto corner = [&](int i, float t) {
                float y = i == 0 || i == 3 ? .5f : -.5f, z = i < 2 ? .5f : -.5f;
                return lerp(a, b, t) + v * (y * lerpf(s0.x, s1.x, t)) + n * (z * lerpf(s0.y, s1.y, t));
            };
            patch(1, 1, mat, [&](float p, float q) { return corner(p < .5f ? k : (k + 1) % 4, q); }, true);
        }
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    // Continuous round section along a path that never runs vertical.
    void hose(const std::vector<Vec3>& path, float r, Mat mat, int sides = 12) const {
        int n = path.size() - 1;
        patch(sides, n + 2, mat, [&](float u, float v) {
            int j = int(std::lround(v * (n + 2))), i = std::clamp(j - 1, 0, n);
            Vec3 d = normalize(path[std::min(i + 1, n)] - path[std::max(i - 1, 0)]);
            Vec3 side = normalize(cross(Z, d)), up = cross(d, side);
            float a = u * kTwoPi, k = j == 0 || j == n + 2 ? 0.f : r;
            return path[i] + side * (k * std::cos(a)) + up * (k * std::sin(a));
        });
    }
    // Closed counterclockwise ring lofted between two heights with an outward batter.
    void band(const std::vector<Vec2>& ring, float z0, float z1, float out0, float out1, Mat mat) const {
        for (size_t i = 0; i < ring.size(); i++) {
            size_t k = (i + 1) % ring.size();
            patch(1, 1, mat, [&](float u, float v) {
                Vec2 p = offset(ring, u < .5f ? i : k, v < .5f ? out0 : out1);
                return Vec3{p.x, p.y, v < .5f ? z0 : z1};
            });
        }
    }
    void slab(const std::vector<Vec2>& ring, float z, float out, Mat mat, bool down = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        uint32_t n = ring.size();
        for (uint32_t i = 0; i < n; i++) {
            Vec2 p = offset(ring, i, out);
            m.positions.push_back({p.x, p.y, z});
            if (i > 1) m.indices.insert(m.indices.end(), {0, i - down, i - !down});
        }
        geom_ops::append_mesh(mesh, m, frame);
    }
    void prism(const std::vector<Vec2>& ring, float z0, float z1, Mat mat, float out = 0) const {
        band(ring, z0, z1, out, out, mat);
        slab(ring, z1, out, mat);
        slab(ring, z0, out, mat, true);
    }
    static Vec2 offset(const std::vector<Vec2>& ring, size_t i, float out) {
        size_t n = ring.size();
        auto edge = [&](Vec2 a, Vec2 b) {
            Vec2 d = b - a;
            float l = std::max(1e-6f, length(d));
            return Vec2{d.y / l, -d.x / l};
        };
        Vec2 a = edge(ring[(i + n - 1) % n], ring[i]), b = edge(ring[i], ring[(i + 1) % n]);
        return ring[i] + (a + b) * (out / std::max(.25f, 1 + dot(a, b)));
    }
};

// Sign writer's stencil on a 4 by 6 grid. Digit pairs are points, spaces lift the brush.
std::string_view glyph(char c) {
    static constexpr std::string_view letters[]{
        "0004264440 0242", "000636454433033342413000", "4536160501103041", "00063645413000", "46060040 0333",
        "460600 0333", "45361605011030414323", "0006 4046 0343", "2026", "4641301001", "0006 4602 1340", "060040",
        "0006234640", "00064046", "100105163645413010", "00063645433202", "100105163645413010 2240",
        "00063645433202 2240", "453616050413334241301001", "0646 2620", "060110304146", "062046", "0610233046",
        "0046 0640", "062346 2320", "06460040"};
    static constexpr std::string_view digits[]{
        "100105163645413010", "152620", "05163645440040", "05163645443313 334241301001", "30360242",
        "460603334241301001", "4536160501103041423303", "064610", "13040516364544331302011030414233",
        "0110304145361605041343"};
    if (c >= 'A' && c <= 'Z') return letters[c - 'A'];
    if (c >= '0' && c <= '9') return digits[c - '0'];
    return c == '-' ? "1333" : "";
}
float advance(char c) {
    return c == 'I' || c == '1' || c == ' ' ? .56f : .92f;
}
float text_width(std::string_view s, float height) {
    float sum = -.25f;
    for (char c : s) sum += advance(c);
    return height * sum;
}
// `place` maps text coordinates (right, up) in metres onto the surface being lettered.
template <class F> void write_text(const Shop& shop, std::string_view s, float height, float stroke, Mat mat, F place) {
    float unit = height / 6, pen = 0;
    for (size_t k = 0; k < s.size(); pen += advance(s[k]) * height, k++) {
        float left = pen - (s[k] == 'I' || s[k] == '1' ? 1.1f * unit : 0);
        Vec2 last{};
        bool down = false;
        auto g = glyph(s[k]);
        for (size_t i = 0; i < g.size(); i += 2) {
            if (g[i] == ' ') {
                down = false;
                i--;
                continue;
            }
            Vec2 p{float(g[i] - '0') * unit + left, float(g[i + 1] - '0') * unit};
            if (down) {
                Vec2 d = p - last;
                d = d / length(d);
                Vec2 a = last - d * (stroke * .5f), b = p + d * (stroke * .5f), w = Vec2{-d.y, d.x} * (stroke * .5f);
                int n = std::max(1, int(length(b - a) / .5f));
                shop.patch(n, 1, mat, [&](float u, float v) { return place(a + (b - a) * u + w * (2 * v - 1)); });
            }
            last = p;
            down = true;
        }
    }
}

// Lines plan. Waterlines are blended from a fine entrance and run low down to a
// flared bow and a broad transom at the deck.
struct Lines {
    float length, beam, draft, depth;   // depth is the main deck height above the waterline amidships
    float sheer_fwd, sheer_aft;         // Extra deck height at the ends
    float rake, counter;                // Stem overhang and stern overhang
    float entry_low, entry_high;        // Entrance length at the waterline and at the deck
    float run, transom, bilge;          // Run length, transom width fraction, bilge radius
    float knuckle = .9f;                // Height at which the transom begins
    bool double_ended = false;

    float deck(float t) const {
        float f = saturate((t - .62f) / .38f), a = saturate((.25f - t) / .25f);
        return depth + sheer_fwd * f * f + sheer_aft * a * a;
    }
    float rise(float z) const { return saturate(z / (depth + sheer_fwd)); }
    float stem(float z) const { return length * .5f - rake * std::pow(1 - rise(z), 1.35f); }
    float stern(float z) const {
        if (double_ended) return -stem(z);
        return -length * .5f + counter * std::pow(saturate((knuckle - z) / (knuckle + draft)), .62f);
    }
    float entrance(float d, float z) const {
        float s = smoothstep(0, 1, rise(z));
        float r = saturate(d / lerpf(entry_low, entry_high, s));
        return std::pow(1 - std::pow(1 - r, lerpf(1.9f, 2.5f, s)), lerpf(.98f, .6f, s));
    }
    float half(float x, float z) const {
        float f = entrance(stem(z) - x, z);
        if (double_ended)
            f *= entrance(x - stern(z), z);
        else {
            float r = saturate((x - stern(z)) / run), h = smoothstep(-.8f * draft, knuckle, z);
            float deep = 1 - sq(1 - r), high = transom + (1 - transom) * (1 - std::pow(1 - r, 2.4f));
            f *= lerpf(deep, high, h) * (1 - .13f * std::pow(1 - saturate((x - stern(z)) / (.13f * beam)), 2.6f));
        }
        float h = std::min(bilge, z + draft);
        float turn = beam * .5f - bilge + std::sqrt(std::max(0.f, sq(bilge) - sq(bilge - h)));
        return f * turn;
    }
    Vec3 point(float t, float z, float side = 1, float out = 0) const {
        float x = lerpf(stern(z), stem(z), t);
        return {x, side * (half(x, z) + out), z};
    }
    Vec3 skin(float x, float z, float side) const { return {x, side * half(x, z), z}; }
    // Plate frame with +Y outboard and +Z up the plating.
    Mat4 plate(float x, float z, float side) const {
        Vec3 along = skin(x + .15f, z, side) - skin(x - .15f, z, side);
        Vec3 up = normalize(skin(x, z + .15f, side) - skin(x, z - .15f, side));
        Vec3 n = normalize(cross(up, along)) * side;
        return Mat4::from_basis(cross(n, up), n, up, skin(x, z, side));
    }
    // The transom plate bows aft between the quarters.
    Vec3 stern_face(float v, float z) const {
        float x = stern(z), b = half(x, z);
        return {x - .042f * beam * (1 - v * v), v * b, z};
    }
    float station(float x) const { return saturate((x + length * .5f) / length); }
};

enum Face { Port, Starboard, Fore, Aft, HullPort, HullStarboard, Transom };
struct Streak {
    int face;
    float s, z, width, drop, strength;
};

struct Vessel {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Lines lines;
    Vessel(AssetGeometry& asset, Seed seed, const EnvState& env, const AssetParams& params, const Lines& lines)
        : asset(asset), seed(seed), env(env), params(params), lines(lines) {}
    float wear = saturate(env.weathering);
    float corrosion = saturate(.18f + .52f * env.weathering + .45f * (env.age - .5f));
    Vec3 offset = Rng(seed.child("noise")).unit_sphere() * 37;
    Mesh steel, skin, water, foam; // Assembled fittings, coated plating, the sea and its broken water
    std::vector<Streak> streaks;

    PartId hull = asset.register_part("Hull plating", "ship.hull");
    PartId deck = asset.register_part("Weather deck", "ship.deck");
    PartId house = asset.register_part("Superstructure", "ship.superstructure");
    PartId glazing = asset.register_part("Marine glazing", "ship.window");
    PartId gear = asset.register_part("Deck machinery", "ship.machinery");
    PartId rigging = asset.register_part("Masts and rails", "ship.rigging");
    PartId rescue = asset.register_part("Lifesaving appliances", "ship.lifeboat");
    PartId sea = asset.register_part("Harbor water", "water.surface");
    PartId wash = asset.register_part("Wake foam", "water.foam");

    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(B::DefaultNeutral));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = lerp(rgb * .62f, {.13f, .085f, .05f}, .3f);
        m.roughness = rough;
        m.roughness_variation = .07f;
        m.moisture_darkening = .1f;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = .16f;
        m.thermal_emissivity = metal > .5f ? .35f : .9f;
        m.density_kg_m3 = 7850;
        return asset.custom_materials.register_material(m);
    }
    // Alkyd over mill plate. The pigment arrives per vertex from the paint functions.
    Mat coating(const char* name, float rough, float coat, float relief) {
        auto m = asset.custom_materials.get(finish(name, Vec3(.3f), .3f, rough, 0, coat));
        m.name = std::string(name) + "_plate";
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 1.7f;
        m.bump_strength = relief;
        m.weathering_tint = {.17f, .125f, .09f};
        return asset.custom_materials.register_material(m);
    }
    Mat topcoat = coating("marine_topcoat", .4f, .3f, .012f);
    Mat white = finish("superstructure_white", {.63f, .635f, .61f}, .6f, .42f, 0, .25f);
    Mat glass = finish("bridge_glazing", {.011f, .015f, .017f}, .02f, .045f);
    Mat black = finish("bitumen_black", {.018f, .018f, .019f}, .025f, .62f);
    Mat grey = finish("machinery_grey", {.2f, .21f, .21f}, .22f, .55f);
    Mat zinc = finish("galvanized_fitting", {.36f, .37f, .37f}, .34f, .46f, .55f);
    Mat rust = finish("scaled_steel", {.13f, .056f, .026f}, .19f, .88f);
    Mat orange = finish("rescue_orange", {.62f, .115f, .012f}, .62f, .38f, 0, .4f);
    Mat yellow = finish("safety_yellow", {.6f, .37f, .025f}, .6f, .5f);
    Mat rope = finish("mooring_line", {.36f, .32f, .22f}, .42f, .9f);
    Mat lettering = finish("sign_white", {.66f, .66f, .63f}, .62f, .5f);

    Shop fit(PartId part) { return {steel, part}; }

    // Coated panel with pigment evaluated at the grid vertices.
    template <class P, class C>
    void panel(PartId part, int cols, int rows, P point, C pigment, bool flip = false, Mat mat = 0) {
        uint32_t base = skin.positions.size();
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = base + j * (cols + 1) + i, b = a + 1, d = a + cols + 1, c = d + 1;
                Vec3 p = point(float(i) / cols, float(j) / rows);
                skin.positions.push_back(p);
                skin.vertex_albedo.push_back(pigment(p));
                skin.uvs.push_back({float(i) / cols, float(j) / rows});
                if (i == cols || j == rows) continue;
                if (flip) std::swap(b, d);
                skin.indices.insert(skin.indices.end(), {a, b, c, a, c, d});
                skin.face_parts.insert(skin.face_parts.end(), 2, part);
                skin.face_materials.insert(skin.face_materials.end(), 2, mat ? mat : topcoat);
            }
    }

    // Iron oxide carried downhill from fittings, scuppers and chipped edges.
    float stain(int face, float s, float z) const {
        float sum = 0;
        for (auto& r : streaks) {
            float dz = r.z - z;
            if (r.face != face || dz < -.12f || dz > r.drop || std::abs(s - r.s) > 3 * r.width) continue;
            float fall = dz / r.drop;
            float core = bell((s - r.s + .1f * gradient_noise({s, z * .5f, r.s})) / (r.width * (.6f + .7f * fall)));
            sum += r.strength * core * std::pow(1 - std::max(0.f, fall), 1.4f) *
                   (.62f + .9f * value_noise({s * 7, z * .45f, r.s}));
        }
        return saturate(sum * (.45f + 1.7f * corrosion));
    }
    static Vec4 oxide(Vec4 base, float amount) {
        Vec4 r{.23f, .092f, .036f, .24f};
        return base * (1 - amount) + r * amount;
    }
    Vec4 shade(Vec4 c, float gain) const { return {c.xyz() * gain, c.w * gain}; }

    void seed_streaks(int face, float s0, float s1, float z, float every, float drop, float strength) {
        Rng rng(seed.child("streaks", streaks.size() * 8 + face));
        for (float s = s0; s < s1;) {
            float step = every * rng.range(.45f, 1.6f);
            float w = rng.range(.11f, .34f), d = drop * rng.range(.35f, 1.1f);
            float k = strength * rng.range(.3f, 1.f);
            streaks.push_back({face, s, z, w, d, k});
            s += step;
        }
    }

    struct Livery {
        Vec4 topside, boot, antifouling;
        float line; // Top of the boot topping above the waterline
    };
    Vec4 hull_pigment(Vec3 p, const Livery& c, bool below) const {
        float side = p.y >= 0 ? 1.f : -1.f;
        int face = side > 0 ? HullPort : HullStarboard;
        if (!lines.double_ended && p.x < lines.stern(p.z) - .02f) face = Transom;
        float s = face == Transom ? p.y : p.x;
        Vec4 base = below ? c.boot : c.topside;
        // Shop primer batches leave a faint tone difference from plate to plate.
        float strake = std::floor(p.z / 2.3f), butt = std::floor((s + 3.7f * strake) / 8.4f);
        float tone = value_noise({butt, strake, side * 3 + offset.x}) - .5f;
        float cloud = fbm(Vec3{s * .16f, p.z * .5f, side * 5} + offset, 4);
        base = shade(base, 1 + .13f * tone + .24f * wear * cloud);
        // Chalking dulls the coat where fenders and tugs have rubbed it.
        float rub = bell((p.z - lines.depth * .42f) / (lines.depth * .2f)) *
                    smoothstep(.1f, .5f, fbm(Vec3{s * .22f, p.z * 1.9f, side} + offset, 4));
        base = base * (1 - .32f * wear * rub) + Vec4{.17f, .16f, .15f, .19f} * (.32f * wear * rub);
        float chip = smoothstep(.34f, .5f, fbm(Vec3{s * .9f, p.z * 2.3f, side * 2} + offset, 4) + .1f * rub);
        base = oxide(base, .5f * chip * corrosion);
        base = oxide(base, .88f * stain(face, s, p.z));
        // Slime and drying salt mark the wind-and-water strake.
        float weed = 1 - smoothstep(.05f, .75f, p.z + .35f * gradient_noise({s * .7f, side, offset.y}));
        base = base * (1 - .6f * weed) + Vec4{.028f, .034f, .017f, .1f} * (.6f * weed);
        float salt = bell((p.z - 1.1f) / .35f) * smoothstep(.0f, .5f, gradient_noise({s * 1.7f, p.z, side}));
        return base * (1 - .12f * salt) + Vec4{.4f, .4f, .38f, .4f} * (.12f * salt);
    }
    // Welded shell between two height functions of the station.
    template <class Lo, class Hi>
    void shell(float t0, float t1, Lo lo, Hi hi, float cell, const Livery& c, bool below = false, float out = 0,
               bool inner = false) {
        int cols = std::max(4, int((t1 - t0) * lines.length / cell));
        int rows = std::max(2, int((hi(.5f * (t0 + t1)) - lo(.5f * (t0 + t1))) / (below ? 3 * cell : cell)));
        for (float side : kSides)
            panel(hull, cols, rows,
                  [&](float u, float v) {
                      // Gather stations toward the ends where the waterlines turn hardest.
                      float g = t0 == 0 || t1 == 1 ? u - .72f * std::sin(kTwoPi * u) / kTwoPi : u;
                      if (t0 > 0) g = 1 - std::pow(1 - u, 1.45f);
                      float t = lerpf(t0, t1, g), z = lerpf(lo(t), hi(t), v);
                      Vec3 p = lines.point(t, z, side, out);
                      // Plating draws in a few millimetres between frames.
                      float pant = .009f * fbm(Vec3{p.x * .42f, side * 9, z * .55f} + offset, 2);
                      p.y += side * pant * smoothstep(0, .02f, 1 - t);
                      return p;
                  },
                  [&](Vec3 p) { return hull_pigment(p, c, below); }, (side > 0) != inner);
    }
    void stern_text(std::string_view s, float z, float height, float stroke) {
        write_text(fit(hull), s, height, stroke, lettering, [&](Vec2 p) {
            float y = .5f * text_width(s, height) - p.x;
            return lines.stern_face(y / lines.half(lines.stern(z), z), z + p.y) - Vec3{.03f, 0, 0};
        });
    }
    void transom(float z0, float z1, const Livery& c, bool below) {
        panel(hull, 48, std::max(2, int((z1 - z0) / .25f)),
              [&](float u, float v) {
                  return lines.stern_face(1 - 2 * u, lerpf(z0, z1, v));
              },
              [&](Vec3 p) { return hull_pigment(p, c, below); });
    }
    Vec4 deck_pigment(Vec3 p, Vec4 base) const {
        float cloud = fbm(p * .33f + offset, 4), fine = fbm(p * 2.1f + offset, 3);
        base = shade(base, 1 + .3f * cloud + .16f * fine);
        float worn = smoothstep(.12f, .5f, fbm(p * .7f + offset * 1.7f, 4));
        base = base * (1 - .35f * worn * wear) + Vec4{.13f, .11f, .095f, .15f} * (.35f * worn * wear);
        return oxide(base, .75f * corrosion * smoothstep(.2f, .48f, fbm(p * 1.3f - offset, 4)));
    }
    template <class H> void deck_plate(float t0, float t1, H height, float inset, Vec4 color, float cell = .5f) {
        int cols = std::max(2, int((t1 - t0) * lines.length / cell));
        int rows = std::max(2, int(lines.beam / cell));
        panel(deck, cols, rows,
              [&](float u, float v) {
                  float g = t1 == 1 ? 1 - std::pow(1 - u, 1.5f) : u, t = lerpf(t0, t1, g), z = height(t);
                  Vec3 e = lines.point(t, z);
                  float y = (2 * v - 1) * std::max(0.f, e.y - inset);
                  return Vec3{e.x, y, z - .0008f * sq(y)};
              },
              [&](Vec3 p) { return deck_pigment(p, color); });
    }
    // Deck sliver between the after perpendicular and the bowed transom.
    void taffrail(float z, Vec4 color) {
        panel(deck, 24, 1,
              [&](float u, float v) {
                  Vec3 p = lines.stern_face(1 - 2 * u, z);
                  return Vec3{lerpf(p.x, lines.stern(z) + .02f, v), p.y, z - .001f * sq(p.y)};
              },
              [&](Vec3 p) { return deck_pigment(p, color); });
        std::vector<Vec3> path;
        for (int i = 0; i <= 12; i++) path.push_back(lines.stern_face(.97f - .1617f * i, z) + Vec3{.2f, 0, 0});
        rail(path);
    }
    void hull_text(std::string_view s, float x, float z, float side, float height, float stroke, Mat mat,
                   bool centered = true) {
        float start = centered ? -.5f * text_width(s, height) : 0;
        write_text(fit(hull), s, height, stroke, mat, [&](Vec2 p) {
            auto f = lines.plate(x - side * (start + p.x), z + p.y, side);
            return f.transform_point({0, .02f, 0});
        });
    }
    void draft_marks(float x, float side, float top) {
        for (int k = 2; k * .5f < top; k++) {
            int metres = int(lines.draft) + k / 2;
            std::string s = k % 2 ? "-" : std::to_string(metres);
            hull_text(s, x, k * .5f, side, .3f, .055f, lettering);
        }
    }

    // --- Sea state ---
    float speed = saturate(params.get_float("speed", .45f));
    float wave(float x, float y) const {
        float reach = length(Vec2{x, y}) / lines.length;
        float fade = std::exp(-sq(reach / 1.5f));
        Vec3 p{x, y, offset.z};
        float h = .3f * gradient_noise(p * Vec3{.085f, .13f, 1}) + .17f * gradient_noise(p * Vec3{.21f, .34f, 1}) +
                  .075f * gradient_noise(p * Vec3{.55f, .8f, 1});
        // Divergent wave trains spread from the bow and quarters inside the Kelvin wedge.
        float wake = 0, scale = lines.length;
        for (float start : {lines.stem(0) - .5f, lines.stern(0) + .03f * scale}) {
            float s = start - x, r = std::abs(y);
            if (s <= 0) continue;
            float crest = r - .3f * s - .22f * lines.beam;
            wake += bell(crest / (.035f * scale + .09f * s)) * std::cos(kTwoPi * (s * .55f + r * 1.1f) / (.05f * scale)) *
                    smoothstep(0, .08f * scale, s) * std::exp(-s / (1.1f * scale));
        }
        return fade * (h * (.5f + .012f * std::min(scale, 60.f)) + wake * speed * .0022f * std::min(scale, 90.f));
    }
    float prop_wash(float x, float y) const {
        float s = lines.stern(0) + .015f * lines.length - x;
        if (s < 0) return 0;
        float meander = .06f * lines.beam * gradient_noise({x * .05f, offset.x, 0}) * saturate(s / 10);
        float w = lines.beam * (.27f + .0045f * s);
        return speed * bell((y - meander) / w) * std::exp(-s / (.36f * lines.length)) * 1.75f * smoothstep(0, 3, s + 1);
    }
    void make_sea() {
        float radius = params.get_float("sea_radius", 9000);
        if (radius <= 0) return;
        auto m = asset.custom_materials.get(mat_id(B::ShallowWater));
        m.name = "harbor_water";
        m.reflectance = Spectrum12::from_rgb_and_nir({.019f, .035f, .032f}, .007f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.2f, .36f, .3f}, .01f);
        m.roughness = .06f;
        m.bump_scale = 1.25f;
        m.bump_strength = .105f;
        water.name = "harbor_water";
        water.default_material = asset.custom_materials.register_material(m);
        water.default_part = sea;
        float cell = lines.length / 140;
        auto axis = [&](float core) {
            std::vector<float> v;
            float d = cell;
            for (float x = cell * .5f; x < radius; x += d) {
                v.push_back(x);
                if (x > core) d *= 1.12f;
            }
            v.push_back(radius);
            std::vector<float> out;
            for (size_t i = v.size(); i-- > 0;) out.push_back(-v[i]);
            out.insert(out.end(), v.begin(), v.end());
            return out;
        };
        auto xs = axis(.62f * lines.length), ys = axis(.5f * lines.length);
        uint32_t nx = xs.size(), ny = ys.size();
        for (uint32_t j = 0; j < ny; j++)
            for (uint32_t i = 0; i < nx; i++) {
                float x = xs[i], y = ys[j];
                water.positions.push_back({x, y, wave(x, y)});
                water.uvs.push_back({x, y});
                // Suspended silt drifts in tidal bands, and each wavelet turns its face to
                // or from the sun, which modulates the light welling back out of it.
                float silt = 1 + .5f * fbm(Vec3{x * .011f, y * .026f, 1} + offset, 4);
                float face = 6 * (wave(x + .4f, y) - wave(x - .4f, y)) - 4 * (wave(x, y + .4f) - wave(x, y - .4f));
                float spacing = std::max(xs[std::min(i + 1, nx - 1)] - x, ys[std::min(j + 1, ny - 1)] - y);
                // Chop keeps equal contrast per octave and sheds what the grid cannot carry.
                float chop = 0;
                for (float span = 4 * cell; span < 60 * cell; span *= 1.9f)
                    chop += smoothstep(2.f, 5.f, span / spacing) * gradient_noise(Vec3{x, y * 1.7f, span} * (1 / span) + offset);
                silt *= std::max(.35f, 1 - .3f * face * (1 - smoothstep(1.2f, 9.f, spacing / cell)) + .23f * chop);
                float churn = saturate(prop_wash(x, y) * (.75f + .6f * chop));
                Vec4 deep{.019f * silt, .035f * silt, .032f * silt, .007f}, milky{.15f, .235f, .22f, .06f};
                water.vertex_albedo.push_back(deep * (1 - churn) + milky * churn);
                if (i + 1 == nx || j + 1 == ny) continue;
                uint32_t a = j * nx + i, b = a + 1, d = a + nx, c = d + 1;
                water.indices.insert(water.indices.end(), {a, b, c, a, c, d});
            }
        make_foam();
    }
    float froth(float x, float y) const {
        float t = lines.station(x), f = 0, scale = lines.length;
        float edge = std::abs(y) - lines.half(clampf(x, lines.stern(0), lines.stem(0)), 0);
        bool abeam = x > lines.stern(0) && x < lines.stem(0) + .3f;
        if (abeam) {
            float bow = smoothstep(.72f, .97f, t);
            f = (.2f + .5f * speed * (1 - .7f * t)) * std::exp(-std::max(0.f, edge) / (.25f + .006f * scale));
            // The bow wave peels away from the entrance.
            float crest = edge - .16f * (lines.stem(0) - x);
            f += speed * 1.25f * bow * bell(crest / (.006f * scale + .25f));
        }
        f += 1.05f * prop_wash(x, y);
        Vec3 p{x, y, offset.x};
        // Ruptured bubble rafts: broad lumps, torn by a fine cellular net as they thin.
        p *= 95 / scale;
        float lump = fbm(p * Vec3{.3f, .55f, 1}, 4);
        Vec2 cell = worley_noise(p * Vec3{.8f, 1.2f, 1} + Vec3(.8f * lump));
        float net = 1 - smoothstep(.04f, .42f, cell.y - cell.x);
        return f - .8f + saturate(2.4f * f) * (.62f * net + .55f * lump + .3f * gradient_noise(p * 2.7f));
    }
    void make_foam() {
        auto id = finish("foam", {.34f, .39f, .38f}, .27f, .9f);
        foam.name = "wake_foam";
        foam.default_material = id;
        foam.default_part = wash;
        float cell = std::max(.09f, lines.length / 480);
        float x0 = lines.stern(0) - .62f * lines.length, y0 = -1.15f * lines.beam;
        int nx = int((lines.stem(0) + 1 - x0) / cell), ny = int(-2 * y0 / cell);
        std::vector<float> field(size_t(nx + 1) * (ny + 1));
        std::vector<uint32_t> index(field.size(), ~0u);
        auto xy = [&](int k) { return Vec2{x0 + cell * (k % (nx + 1)), y0 + cell * (k / (nx + 1))}; };
        for (size_t k = 0; k < field.size(); k++) {
            Vec2 p = xy(k);
            field[k] = froth(p.x, p.y);
        }
        auto vertex = [&](Vec2 p) {
            foam.positions.push_back({p.x, p.y, wave(p.x, p.y) + .02f});
            return uint32_t(foam.positions.size() - 1);
        };
        // Neighbouring triangles share the vertices cut on their common edge.
        std::vector<std::array<uint32_t, 3>> cuts(field.size(), {~0u, ~0u, ~0u});
        auto cut = [&](int a, int b) {
            if (a > b) std::swap(a, b);
            auto& id = cuts[a][b - a == 1 ? 0 : b - a == nx + 1 ? 1 : 2];
            if (id == ~0u) {
                Vec2 p = xy(a), q = xy(b);
                id = vertex(p + (q - p) * (field[a] / (field[a] - field[b])));
            }
            return id;
        };
        // Clip each grid triangle against the froth contour.
        auto clip = [&](std::array<int, 3> tri) {
            uint32_t out[4];
            int n = 0;
            for (int i = 0; i < 3; i++) {
                int a = tri[i], b = tri[(i + 1) % 3];
                if (field[a] > 0) {
                    if (index[a] == ~0u) index[a] = vertex(xy(a));
                    out[n++] = index[a];
                }
                if ((field[a] > 0) != (field[b] > 0)) out[n++] = cut(a, b);
            }
            for (int i = 2; i < n; i++) foam.indices.insert(foam.indices.end(), {out[0], out[i - 1], out[i]});
        };
        for (int j = 0; j < ny; j++)
            for (int i = 0; i < nx; i++) {
                int a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                clip({a, b, c});
                clip({a, c, d});
            }
    }

    uint32_t proto(const char* name, Mesh mesh) {
        Prototype p;
        p.name = name;
        p.meshes.push_back(std::move(mesh));
        uint32_t id = asset.add_prototype(std::move(p));
        asset.instances.push_back({id, {}, {}});
        return id;
    }
    void put(uint32_t id, Mat4 xf, Vec3 tint = Vec3(1), float nir = 1) {
        InstanceState s;
        s.instance_id = asset.instances[id].count() + 1;
        s.tint_scale = tint;
        s.nir_scale = nir;
        asset.instances[id].add(xf, s);
    }
    void launch(float camera, float target, float tonnes) {
        steel.name = "outfit";
        skin.name = "coated_plating";
        asset.meshes.push_back(std::move(steel));
        asset.meshes.push_back(std::move(skin));
        // Frame and place the vessel by its own extents. The sea is context that runs to the horizon.
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        make_sea();
        for (Mesh* m : {&water, &foam})
            if (!m->empty()) asset.meshes.push_back(std::move(*m));
        for (auto& m : asset.meshes) geom_ops::compute_tangents(m);
        std::erase_if(asset.instances, [](const InstanceGroup& g) { return !g.count(); });
        geom_ops::populate_surface_attrs(asset);
        asset.estimated_mass_kg = tonnes * 1000.;
        auto& h = asset.terrain_hint;
        h.enabled = false;
        h.scatter_grass = false;
        h.slope_deg = h.relief_amplitude = 0;
        h.patch_radius = lines.length;
        h.ground_material = h.accent_material = mat_id(B::ShallowWater);
        h.preferred_camera_dist = camera;
        h.preferred_target_z = target;
    }

    // --- Rails and access ---
    uint32_t rail_bay = make_rail(), stair_flight = make_stair(), ladder_bay = make_ladder();
    uint32_t make_rail() {
        Mesh m;
        Shop s{m, rigging};
        s.tube({0, 0, -.03f}, {0, 0, 1.06f}, .026f, white, 6);
        for (float z : {.38f, .72f, 1.06f}) s.tube({0, 0, z}, {1.5f, 0, z}, z > 1 ? .025f : .017f, white, 5);
        return proto("rail_bay", std::move(m));
    }
    uint32_t make_stair() {
        Mesh m;
        Shop s{m, rigging};
        for (float y : {-.4f, .4f}) {
            s.beam({0, y, 0}, {1.9f, y, 2.7f}, .04f, .2f, white);
            s.tube({0, y, .95f}, {1.9f, y, 3.65f}, .022f, white, 5);
            for (float t : {.02f, .5f, .98f}) s.tube({1.9f * t, y, 2.7f * t}, {1.9f * t, y, 2.7f * t + .95f}, .02f, white, 5);
        }
        for (int i = 1; i < 12; i++) s.box({1.9f * i / 12, 0, 2.7f * i / 12}, {.24f, .78f, .03f}, zinc);
        return proto("inclined_ladder", std::move(m));
    }
    uint32_t make_ladder() {
        Mesh m;
        Shop s{m, rigging};
        for (float y : {-.21f, .21f}) s.tube({0, y, 0}, {0, y, 1.5f}, .02f, white, 5);
        for (int i = 0; i < 5; i++) s.tube({0, -.21f, .15f + .3f * i}, {0, .21f, .15f + .3f * i}, .013f, white, 5);
        return proto("ladder_section", std::move(m));
    }
    void ladder(Vec3 base, float height, float heading) {
        int n = std::max(1, int(std::round(height / 1.5f)));
        for (int i = 0; i < n; i++)
            put(ladder_bay, at(base + Z * (height * i / n)) * yaw(heading) * Mat4::scale({1, 1, height / n / 1.5f}));
    }
    void rail(const std::vector<Vec3>& path) {
        for (size_t i = 1; i < path.size(); i++) {
            Vec3 d = path[i] - path[i - 1];
            float len = length(d);
            if (len < .2f) continue;
            int n = std::max(1, int(std::round(len / 1.5f)));
            Vec3 u = d / len, v = normalize(cross(Z, u));
            for (int k = 0; k < n; k++)
                put(rail_bay, Mat4::from_basis(u, v, Z, path[i - 1] + d * (float(k) / n)) *
                                  Mat4::scale({len / n / 1.5f, 1, 1}));
        }
    }
    template <class H> void deck_rail(float t0, float t1, H height, float inset = .18f) {
        int n = std::max(1, int((t1 - t0) * lines.length / 3));
        for (float side : kSides) {
            std::vector<Vec3> path;
            for (int i = 0; i <= n; i++) {
                float t = lerpf(t0, t1, float(i) / n), z = height(t);
                Vec3 p = lines.point(t, z);
                path.push_back({p.x, side * (p.y - inset), z});
            }
            rail(path);
        }
    }

    // --- Ground tackle and mooring outfit ---
    uint32_t bollard = make_bollard(), windlass = make_windlass(), fairlead = make_fairlead();
    uint32_t mushroom = make_mushroom(), gooseneck = make_gooseneck();
    uint32_t make_bollard() {
        Mesh m;
        Shop s{m, gear};
        s.box({0, 0, .05f}, {1.7f, .62f, .1f}, black, .02f);
        for (float x : {-.5f, .5f}) {
            s.drum({x, 0, .08f}, .21f, .21f, .62f, black, 14);
            s.drum({x, 0, .66f}, .27f, .25f, .08f, black, 14);
        }
        s.drum({-.5f, 0, .2f}, .27f, .27f, .3f, rope, 12);
        return proto("twin_bollard", std::move(m));
    }
    uint32_t make_windlass() {
        Mesh m;
        Shop s{m, gear};
        s.box({0, 0, .12f}, {2.1f, 4.6f, .24f}, grey, .03f);
        for (float y : {-1.9f, -.75f, .75f, 1.9f}) s.box({0, y, .75f}, {.7f, .16f, 1.15f}, grey, .04f);
        s.tube({0, -2.5f, .95f}, {0, 2.5f, .95f}, .11f, zinc, 10);
        for (float y : {-1.33f, 1.33f}) {
            s.tube({0, y - .42f, .95f}, {0, y + .42f, .95f}, .42f, rope, 16);
            for (float e : {-.45f, .45f}) s.tube({0, y + e - .04f, .95f}, {0, y + e + .04f, .95f}, .68f, grey, 18);
        }
        for (float y : {-2.35f, 2.35f}) s.tube({0, y - .2f, .95f}, {0, y + .2f, .95f}, .27f, zinc, 12);
        s.tube({0, -.38f, .95f}, {0, .38f, .95f}, .5f, rust, 14);
        s.box({-.95f, .1f, .75f}, {.7f, 1.05f, .85f}, grey, .08f);
        s.tube({-.95f, .7f, .8f}, {-.95f, 1.25f, .8f}, .26f, grey, 12);
        return proto("anchor_windlass", std::move(m));
    }
    uint32_t make_fairlead() {
        Mesh m;
        Shop s{m, gear};
        s.box({0, 0, .1f}, {1.25f, .45f, .2f}, black, .03f);
        for (float x : {-.42f, .42f}) s.drum({x, 0, .15f}, .14f, .14f, .5f, zinc, 12);
        s.box({0, 0, .72f}, {1.2f, .36f, .1f}, black, .03f);
        for (float x : {-.6f, .6f}) s.box({x, 0, .42f}, {.1f, .34f, .6f}, black, .02f);
        return proto("roller_fairlead", std::move(m));
    }
    uint32_t make_mushroom() {
        Mesh m;
        Shop s{m, gear};
        s.drum({0, 0, 0}, .21f, .21f, .85f, white, 12);
        s.drum({0, 0, .78f}, .4f, .36f, .14f, white, 14);
        s.drum({0, 0, .92f}, .36f, .1f, .12f, white, 14);
        return proto("mushroom_ventilator", std::move(m));
    }
    uint32_t make_gooseneck() {
        Mesh m;
        Shop s{m, gear};
        s.tube({0, 0, 0}, {0, 0, .72f}, .085f, white, 9);
        Vec3 last{0, 0, .72f};
        for (int i = 1; i <= 6; i++) {
            float a = kPi * i / 6;
            Vec3 p{.18f - .18f * std::cos(a), 0, .72f + .18f * std::sin(a)};
            s.tube(last, p, .085f, white, 9);
            last = p;
        }
        s.drum({.36f, 0, .5f}, .13f, .13f, .2f, yellow, 10);
        return proto("tank_air_pipe", std::move(m));
    }
    void anchor(float x, float z, float side) {
        auto f = lines.plate(x, z, side);
        auto s = fit(gear).local(f);
        // Cast bolster round the hawsepipe with the stockless anchor housed hard up.
        for (int i = 0; i < 20; i++) {
            float a = kTwoPi * i / 20, b = kTwoPi * (i + 1) / 20;
            auto ring = [](float q) { return Vec3{.78f * std::cos(q), .1f, 1.02f * std::sin(q)}; };
            s.tube(ring(a), ring(b), .17f, black, 7);
        }
        s.local(at({0, .05f, 0}) * Mat4::rotation_x(-kHalfPi)).drum({}, .72f, .72f, .02f, black, 18);
        s.box({0, .34f, -.35f}, {.3f, .28f, 2.1f}, rust, .05f);
        s.box({0, .36f, -1.42f}, {1.7f, .5f, .46f}, rust, .1f);
        for (float e : {-1.f, 1.f}) {
            s.patch(1, 6, rust, [&](float u, float v) {
                float w = .34f * (1 - v * v);
                return Vec3{e * (.62f + .16f * v) + (u - .5f) * w, .56f + .07f * v, -1.4f + 1.35f * v};
            });
            s.beam({e * .62f, .47f, -1.4f}, {e * .77f, .46f, -.15f}, .2f, .14f, rust);
        }
        int face = side > 0 ? HullPort : HullStarboard;
        for (float dx : {-.55f, 0.f, .4f}) streaks.push_back({face, x + dx, z - .9f, .28f, z * 1.02f, .8f});
    }

    // --- Accommodation block ---
    uint32_t portlight = make_portlight(), door = make_door(), raft = make_raft(), lifebuoy = make_lifebuoy();
    uint32_t make_portlight() {
        Mesh m;
        Shop s{m, glazing};
        s.box({0, .012f, 0}, {.9f, .05f, .8f}, glass, .02f);
        for (float x : {-.48f, .48f}) s.as(house).box({x, .02f, 0}, {.075f, .09f, .96f}, white, .015f);
        for (float z : {-.44f, .44f}) s.as(house).box({0, .02f, z}, {.9f, .09f, .075f}, white, .015f);
        s.as(house).box({0, .06f, .53f}, {1.08f, .13f, .03f}, white);
        return proto("portlight", std::move(m));
    }
    uint32_t make_door() {
        Mesh m;
        Shop s{m, house};
        s.box({0, .02f, .98f}, {.98f, .07f, 2.f}, white, .03f);
        s.box({0, .06f, 1.f}, {.78f, .05f, 1.78f}, grey, .05f);
        s.as(glazing).box({0, .09f, 1.48f}, {.3f, .02f, .34f}, glass, .02f);
        for (float z : {.35f, 1.f, 1.65f}) s.tube({.3f, .1f, z}, {.42f, .1f, z + .08f}, .018f, zinc, 5);
        return proto("weathertight_door", std::move(m));
    }
    uint32_t make_raft() {
        Mesh m;
        Shop s{m, rescue};
        s.tube({-.7f, 0, .55f}, {.7f, 0, .55f}, .36f, white, 14);
        for (float x : {-.35f, .35f}) s.tube({x - .03f, 0, .55f}, {x + .03f, 0, .55f}, .375f, black, 14);
        for (float x : {-.5f, .5f}) s.box({x, 0, .14f}, {.08f, .8f, .28f}, zinc);
        return proto("liferaft_canister", std::move(m));
    }
    uint32_t make_lifebuoy() {
        Mesh m;
        Shop s{m, rescue};
        for (int i = 0; i < 12; i++) {
            float a = kTwoPi * i / 12, b = kTwoPi * (i + 1) / 12;
            s.tube({.3f * std::cos(a), .06f, .3f * std::sin(a)}, {.3f * std::cos(b), .06f, .3f * std::sin(b)}, .07f,
                   i % 3 ? orange : white, 6);
        }
        return proto("lifebuoy", std::move(m));
    }
    // Wall-mounted parts have local +Y pointing away from the bulkhead.
    static Mat4 on_wall(int face, Vec3 p) {
        constexpr float turn[]{0, kPi, -kHalfPi, kHalfPi};
        return at(p) * yaw(turn[face]);
    }
    Mat enamel = finish("superstructure_enamel", {.6f, .6f, .57f}, .58f, .44f, 0, .22f);
    Vec4 house_pigment(int face, float s, Vec3 p, Vec4 base) const {
        float cloud = fbm(p * .4f + offset, 4);
        base = shade(base, 1 + .05f * wear * cloud);
        float grime = smoothstep(.05f, .55f, fbm(Vec3{s * 2.6f, p.z * .16f, float(face)} + offset, 4));
        base = base * (1 - .2f * wear * grime) + Vec4{.2f, .17f, .13f, .24f} * (.2f * wear * grime);
        return oxide(base, .8f * stain(face, s, p.z));
    }
    // One deck of plated bulkheads in the plan rectangle [x0, x1] x [-hw, hw].
    void bulkheads(float x0, float x1, float hw, float z0, float z1, Vec4 color, float cell = .3f) {
        int rows = std::max(2, int((z1 - z0) / cell));
        for (int face = Port; face <= Aft; face++) {
            bool flank = face <= Starboard;
            float len = flank ? x1 - x0 : 2 * hw;
            seed_streaks(face, flank ? x0 : -hw, flank ? x1 : hw, z1 - .1f, 3.1f, z1 - z0, .5f);
            panel(house, std::max(2, int(len / cell)), rows,
                  [&](float u, float v) {
                      float z = lerpf(z0, z1, v);
                      if (face == Port) return Vec3{lerpf(x1, x0, u), hw, z};
                      if (face == Starboard) return Vec3{lerpf(x0, x1, u), -hw, z};
                      if (face == Fore) return Vec3{x1, lerpf(-hw, hw, u), z};
                      return Vec3{x0, lerpf(hw, -hw, u), z};
                  },
                  [&](Vec3 p) { return house_pigment(face, flank ? p.x : p.y, p, color); }, false, enamel);
        }
    }
    void windows(int face, float plane, float s0, float s1, float z, float pitch, float w = 1, float h = 1) {
        int n = std::max(1, int((s1 - s0) / pitch));
        for (int i = 0; i < n; i++) {
            float s = lerpf(s0, s1, (i + .5f) / n);
            Vec3 p = face <= Starboard ? Vec3{s, plane, z} : Vec3{plane, s, z};
            put(portlight, on_wall(face, p) * Mat4::scale({w, 1, h}));
            if (hash_float(uint32_t(i * 7 + int(z * 13) + face * 101)) < .4f)
                streaks.push_back({face, s + .4f, z - .45f * h, .07f, 1.3f, .55f});
        }
    }
    void deck_slab(float x0, float x1, float hw, float z, Mat top) {
        fit(house).box({(x0 + x1) * .5f, 0, z - .09f}, {x1 - x0, 2 * hw, .18f}, white, .02f);
        fit(deck).box({(x0 + x1) * .5f, 0, z + .006f}, {x1 - x0 - .12f, 2 * hw - .12f, .02f}, top);
    }
    // Wheelhouse with a raked window band, an oversailing roof and open wings to the ship's side.
    void wheelhouse(float x0, float x1, float hw, float z, float wing, float wing_depth, Mat top) {
        float cut = std::min(1.4f, .3f * hw);
        std::vector<Vec2> ring{{x0, -hw}, {x1 - cut * .6f, -hw}, {x1, -hw + cut}, {x1, hw - cut}, {x1 - cut * .6f, hw}, {x0, hw}};
        auto s = fit(house);
        s.band(ring, z, z + 1.02f, 0, 0, white);
        fit(glazing).band(ring, z + 1.02f, z + 2.2f, -.05f, .17f, glass);
        s.band(ring, z + .97f, z + 1.05f, .06f, .06f, white);
        s.band(ring, z + 2.2f, z + 2.72f, .24f, .3f, white);
        s.slab(ring, z + 2.2f, .24f, white, true);
        s.prism(ring, z + 2.72f, z + 2.84f, white, .5f);
        fit(deck).slab(ring, z + 2.85f, .42f, top);
        for (size_t i = 0; i < ring.size(); i++) {
            Vec2 a = ring[i], b = ring[(i + 1) % ring.size()];
            Vec2 d = (b - a) / length(b - a), n{d.y, -d.x};
            int count = std::max(1, int(length(b - a) / 1.25f));
            for (int k = 0; k <= count; k++) {
                Vec2 p = a + (b - a) * (float(k) / count);
                Vec2 lo = p - n * .03f, hi = p + n * .2f;
                s.beam({lo.x, lo.y, z + 1.f}, {hi.x, hi.y, z + 2.24f}, .085f, .07f, white);
            }
        }
        if (wing <= hw + .3f) return;
        float xw = x1 - cut * .6f - .2f, xm = xw - wing_depth * .5f, span = wing - hw;
        for (float e : kSides) {
            float ym = e * (hw + span * .5f);
            s.box({xm, ym, z - .08f}, {wing_depth, span, .2f}, white, .02f);
            fit(deck).box({xm, ym, z + .03f}, {wing_depth - .1f, span - .1f, .02f}, top);
            for (float x : {xw, xw - wing_depth}) s.box({x, ym, z + .57f}, {.08f, span, 1.18f}, white, .02f);
            s.box({xm, e * wing, z + .57f}, {wing_depth, .08f, 1.18f}, white, .02f);
            s.box({xm, e * wing, z + 1.18f}, {wing_depth + .1f, .16f, .05f}, grey, .01f);
            s.box({xw, ym, z + 1.18f}, {.16f, span, .05f}, grey, .01f);
            s.box({xw - .45f, e * (wing - .55f), z + .62f}, {.5f, .6f, 1.1f}, grey, .05f);
            for (float x : {xw - .25f, xw - wing_depth + .25f}) s.beam({x, e * hw, z - 1.7f}, {x, e * (wing - .5f), z - .16f}, .12f, .2f, white);
            // Side light screens, red to port and green to starboard.
            fit(rigging).box({xw + .12f, e * (wing - .5f), z + .8f}, {.35f, .5f, .45f}, e > 0 ? port_light : starboard_light, .02f);
        }
    }
    Mat port_light = finish("port_sidelight", {.42f, .012f, .012f}, .4f, .3f, 0, .5f);
    Mat starboard_light = finish("starboard_sidelight", {.012f, .2f, .05f}, .15f, .3f, 0, .5f);

    // --- Navigation outfit ---
    void satcom(Vec3 p, float r) {
        auto s = fit(rigging);
        s.drum(p, .12f, .12f, .5f, white, 8);
        s.drum(p + Z * .45f, r * .72f, r, r * .55f, white, 16);
        s.patch(18, 7, white, [&](float u, float v) {
            float a = u * kTwoPi, b = v * kHalfPi;
            return p + Vec3{r * std::cos(a) * std::cos(b), r * std::sin(a) * std::cos(b), .45f + r * (.55f + std::sin(b))};
        });
    }
    void radar(Vec3 p, float span, float heading) {
        auto s = fit(rigging).local(at(p) * yaw(heading));
        s.drum({0, 0, 0}, .2f, .16f, .42f, white, 10);
        s.box({0, 0, .54f}, {.2f, span, .22f}, white, .05f);
        s.box({.1f, 0, .54f}, {.03f, span * .94f, .13f}, grey);
    }
    // Tapered signal mast with radar platforms, yard, halyards and whips.
    void signal_mast(Vec3 p, float height, float spread) {
        auto s = fit(rigging).local(at(p));
        s.drum({0, 0, 0}, .042f * height, .02f * height, height, white, 12);
        for (float e : kSides) s.tube({-1.3f, e * .95f, 0}, {-.1f, e * .08f, height * .62f}, .07f, white, 7);
        for (float f : {.42f, .7f}) {
            s.box({.65f, 0, height * f}, {1.6f, 1.5f, .07f}, white, .01f);
            s.tube({.1f, 0, height * f - .8f}, {1.2f, 0, height * f - .05f}, .05f, white, 6);
        }
        radar(p + Vec3{.8f, 0, height * .42f + .04f}, 3.4f, .5f);
        radar(p + Vec3{.8f, 0, height * .7f + .04f}, 2.4f, -.8f);
        s.tube({0, -spread, height * .84f}, {0, spread, height * .84f}, .05f, white, 7);
        for (float e : kSides) {
            s.tube({0, e * spread, height * .84f}, {0, e * spread, height * .84f + 1.1f}, .025f, white, 5);
            for (float k : {.45f, .8f}) s.tube({0, e * spread * k, height * .84f}, {-.6f, e * spread * k * 1.3f, .1f}, .008f, zinc, 4);
        }
        for (float f : {.3f, .56f, .92f, 1.f}) s.drum({.24f, 0, height * f}, .11f, .11f, .24f, black, 8);
        s.tube({0, 0, height}, {0, 0, height + 1.8f}, .02f, white, 5);
        ladder(p + Vec3{-.36f, 0, 0}, height * .8f, 0);
    }

    // Streamlined stack casing. `mark` paints a band between two height fractions.
    void funnel(Vec3 p, Vec3 size, float rake, Mat body, Mat mark, Vec2 stripe) {
        auto s = fit(house).local(at(p));
        auto ring = [&](float u, float z, float out) {
            float a = u * kTwoPi, c = std::cos(a), d = std::sin(a);
            auto power = [](float k) { return std::copysign(std::pow(std::abs(k), .52f), k); };
            float taper = 1 - .1f * z / size.z;
            return Vec3{(size.x * .5f + out) * power(c) * taper - rake * z, (size.y * .5f + out) * power(d) * taper, z};
        };
        float cuts[]{0, stripe.x * size.z, stripe.y * size.z, .86f * size.z, size.z};
        Mat coats[]{body, mark, body, black};
        for (int k = 0; k < 4; k++)
            s.patch(48, 2, coats[k], [&](float u, float v) { return ring(u, lerpf(cuts[k], cuts[k + 1], v), 0); });
        for (float z : {.86f * size.z, size.z})
            for (int i = 0; i < 48; i++) s.tube(ring(i / 48.f, z, .02f), ring((i + 1) / 48.f, z, .02f), .06f, black, 5);
        s.patch(48, 3, black, [&](float u, float v) {
            Vec3 e = ring(u, size.z - .35f, -.05f), c{-rake * size.z, 0, size.z - .35f};
            return lerp(e, c, v);
        });
        // Uptakes from the main engine, generators and boiler.
        float top = size.z;
        s.tube({-rake * top + .2f * size.x, 0, top - .5f}, {-rake * top + .12f * size.x, 0, top + 1.15f}, .1f * size.y + .08f, zinc, 16);
        s.tube({-rake * top + .2f * size.x, 0, top + .9f}, {-rake * top + .115f * size.x, 0, top + 1.2f}, .1f * size.y + .11f, black, 16);
        for (float y : {-.26f, 0.f, .26f})
            s.tube({-rake * top - .18f * size.x, y * size.y, top - .5f}, {-rake * top - .24f * size.x, y * size.y, top + .75f}, .13f, rust, 10);
        for (float e : kSides)
            for (int i = 0; i < 9; i++) {
                float z = .1f * size.z + .13f * i;
                s.box({-rake * z - .12f * size.x, e * (size.y * .5f * (1 - .1f * z / size.z) + .02f), z}, {.34f * size.x, .07f, .05f}, black);
            }
        ladder(p + Vec3{-size.x * .5f - rake * size.z * .5f - .1f, 0, 0}, size.z, 0);
    }

    // --- Survival craft ---
    void capsule(Shop s, float len, float beam) {
        // Totally enclosed lifeboat: a moulded hull with a raked stem under a low canopy.
        auto shape = [&](float t, float a, float grow) {
            float ends = t > 0 ? std::pow(t, 2.3f) : std::pow(-t, 5.f);
            float r = std::pow(std::max(0.f, 1 - ends), .62f);
            float c = std::cos(a), d = std::sin(a);
            float w = std::copysign(std::pow(std::abs(c), .7f), c), h = std::copysign(std::pow(std::abs(d), .85f), d);
            float keel = t > 0 ? 1 - .35f * t * t : 1;
            return Vec3{t * len * .5f + (h > 0 ? 0 : .06f * len * t * h), w * (r * beam * .5f + grow), h * (h > 0 ? r * .42f : keel * std::sqrt(r) * .4f) * beam};
        };
        s.patch(28, 30, orange, [&](float u, float v) { return shape(-std::cos(v * kPi), u * kTwoPi, 0); });
        s.box({-.27f * len, 0, .43f * beam}, {.19f * len, .5f * beam, .32f * beam}, orange, .1f * beam);
        for (float x : {-.172f, -.368f}) s.as(glazing).box({x * len, 0, .5f * beam}, {.03f, .38f * beam, .13f * beam}, glass);
        for (float e : kSides) {
            std::vector<Vec3> strake;
            for (int i = 0; i <= 18; i++) strake.push_back(shape(lerpf(-.97f, .97f, i / 18.f), e > 0 ? 0 : kPi, .015f));
            s.hose(strake, .055f, white, 7);
            for (float t : {-.42f, -.2f, .02f, .24f}) {
                Vec3 p = shape(t, e > 0 ? .62f : kPi - .62f, .01f);
                s.as(glazing).local(at(p) * Mat4::rotation_x(e * .5f)).box({}, {.42f, .05f, .2f}, glass, .02f);
            }
        }
        s.tube({-.5f * len, 0, -.24f * beam}, {-.535f * len, 0, -.24f * beam}, .13f * beam, black, 12);
    }
    void capsule_boat(Vec3 p, float side, float len, Mat arms) {
        capsule(fit(rescue).local(at(p)), len, 2.5f);
        auto s = fit(gear);
        for (float x : {-.36f * len, .36f * len}) {
            Vec3 foot = p + Vec3{x, -side * 1.75f, -1.55f}, knee = p + Vec3{x, -side * 1.55f, 1.6f}, head = p + Vec3{x, side * .1f, 2.35f};
            s.beam(foot, knee, .24f, .3f, arms);
            s.beam(knee, head, .22f, .3f, arms);
            s.tube(head, p + Vec3{x, 0, 1.25f}, .02f, black, 5);
            s.box(p + Vec3{x, side * .02f, -1.4f}, {.24f, 1.7f, .2f}, arms);
        }
        s.box(p + Vec3{0, -side * 1.7f, -1.15f}, {1.1f, .7f, .8f}, grey, .06f);
    }
};

struct ProductTanker : Vessel {
    using Vessel::Vessel;
    static constexpr float house_aft = -46, house_fwd = -36.5f, bow_break = .91f, tank_fwd = 44, tank_aft = -33;
    PartId piping = asset.register_part("Cargo piping", "ship.piping");
    PartId catwalk = asset.register_part("Elevated catwalk", "ship.walkway");
    Mat lagging = finish("aluminium_lagging", {.5f, .515f, .52f}, .5f, .3f, .72f);
    Mat pipe_red = finish("fire_main_red", {.33f, .018f, .014f}, .35f, .45f, 0, .2f);
    Mat pipe_green = finish("ballast_green", {.03f, .12f, .06f}, .15f, .5f);
    Mat oxide_paint = finish("deck_oxide", {.17f, .043f, .028f}, .22f, .68f);
    Mat house_green = finish("house_deck_green", {.024f, .066f, .042f}, .11f, .72f);
    Mat funnel_blue = finish("funnel_teal", {.014f, .1f, .12f}, .09f, .4f, 0, .3f);
    uint32_t valve = 0, pump = 0, flange = 0, pv_vent = 0, tank_hatch = 0, support = 0, grating = 0, gauge = 0;

    float main_deck(float t) const { return lines.deck(t); }
    float forecastle(float t) const { return lines.deck(t) + 2.4f; }
    float dz(float x, float y) const { return main_deck(lines.station(x)) - .0008f * sq(y); }

    template <class F> uint32_t part(const char* name, PartId id, F build) {
        Mesh m;
        build(Shop{m, id});
        return proto(name, std::move(m));
    }
    void make_fittings() {
        flange = part("pipe_flange", piping, [&](Shop s) {
            // Unit pipe bore along X.
            for (float x : {-.035f, .035f}) s.tube({x - .025f, 0, 0}, {x + .025f, 0, 0}, 1.f, zinc, 16);
            s.tube({-.012f, 0, 0}, {.012f, 0, 0}, .92f, black, 16);
        });
        valve = part("gate_valve", piping, [&](Shop s) {
            s.box({0, 0, 0}, {.42f, .5f, .5f}, pipe_red, .08f);
            for (float x : {-.26f, .26f}) s.tube({x - .035f, 0, 0}, {x + .035f, 0, 0}, .3f, zinc, 14);
            s.drum({0, 0, .2f}, .15f, .1f, .42f, pipe_red, 10);
            s.tube({0, 0, .55f}, {0, 0, .92f}, .03f, zinc, 6);
            for (int i = 0; i < 12; i++) {
                float a = kTwoPi * i / 12, b = kTwoPi * (i + 1) / 12;
                s.tube({.27f * std::cos(a), .27f * std::sin(a), .86f}, {.27f * std::cos(b), .27f * std::sin(b), .86f}, .022f, yellow, 5);
            }
            s.tube({-.27f, 0, .86f}, {.27f, 0, .86f}, .015f, yellow, 4);
            s.tube({0, -.27f, .86f}, {0, .27f, .86f}, .015f, yellow, 4);
        });
        pump = part("deepwell_pump_head", piping, [&](Shop s) {
            s.drum({0, 0, 0}, .55f, .55f, .12f, oxide_paint, 18);
            s.drum({0, 0, .12f}, .36f, .33f, .7f, grey, 16);
            s.drum({0, 0, .82f}, .42f, .42f, .08f, zinc, 16);
            s.drum({0, 0, .9f}, .27f, .25f, .75f, funnel_blue, 14);
            s.tube({0, 0, .5f}, {.85f, 0, .5f}, .17f, lagging, 12);
        });
        pv_vent = part("high_velocity_vent", piping, [&](Shop s) {
            s.drum({0, 0, 0}, .24f, .2f, .3f, oxide_paint, 12);
            s.drum({0, 0, .2f}, .11f, .11f, 2.6f, oxide_paint, 10);
            s.drum({0, 0, 2.75f}, .24f, .2f, .42f, pipe_red, 12);
            s.drum({0, 0, 3.17f}, .12f, .15f, .2f, zinc, 10);
            for (float e : kSides) s.tube({e * .5f, 0, 0}, {0, 0, 1.6f}, .03f, oxide_paint, 5);
        });
        tank_hatch = part("tank_access_hatch", piping, [&](Shop s) {
            s.drum({0, 0, 0}, .52f, .52f, .7f, oxide_paint, 18);
            s.drum({0, 0, .7f}, .62f, .6f, .1f, white, 18);
            for (int i = 0; i < 8; i++) {
                float a = kTwoPi * i / 8;
                s.box({.58f * std::cos(a), .58f * std::sin(a), .68f}, {.09f, .09f, .22f}, zinc);
            }
            s.tube({-.3f, 0, .82f}, {.3f, 0, .82f}, .025f, black, 5);
        });
        gauge = part("tank_washing_machine", piping, [&](Shop s) {
            s.drum({0, 0, 0}, .2f, .2f, .3f, oxide_paint, 10);
            s.drum({0, 0, .3f}, .1f, .1f, .55f, zinc, 8);
            s.drum({0, 0, .8f}, .17f, .15f, .25f, yellow, 10);
        });
        support = part("pipe_rack_frame", piping, [&](Shop s) {
            for (float y : {-1.f, 0.f, 1.f}) s.box({0, y, .24f}, {.16f, .05f, .5f}, oxide_paint);
            s.box({0, 0, .5f}, {.2f, 2.1f, .1f}, oxide_paint);
        });
        grating = part("catwalk_bay", catwalk, [&](Shop s) {
            // Three metres of grating on channel stringers with a trestle at its start.
            for (float e : kSides) {
                s.box({1.5f, e * .62f, 0}, {3.f, .07f, .2f}, yellow);
                s.beam({0, e * .62f, -.05f}, {0, e * .95f, -2.05f}, .12f, .12f, grey);
            }
            for (int i = 0; i < 20; i++) s.box({.075f + .15f * i, 0, .07f}, {.05f, 1.18f, .05f}, zinc);
            for (int i = 0; i < 5; i++) s.box({1.5f, -.48f + .24f * i, .09f}, {3.f, .03f, .05f}, zinc);
            s.box({0, 0, -.14f}, {.12f, 1.3f, .12f}, grey);
            s.beam({0, -.8f, -1.2f}, {0, .8f, -1.2f}, .07f, .07f, grey);
        });
    }

    void line(std::vector<Vec3> p, float r, Mat mat, float every = 9) {
        auto s = fit(piping);
        for (size_t i = 1; i < p.size(); i++) {
            s.tube(p[i - 1], p[i], r, mat, r > .12f ? 12 : 7);
            Vec3 d = p[i] - p[i - 1];
            float len = length(d);
            Vec3 u = d / len;
            if (i > 1) s.local(at(p[i - 1])).box({}, Vec3(1.55f * r), mat, .6f * r);
            auto f = Basis::from_normal(u);
            for (float k = every * .4f; k < len - .3f; k += every)
                put(flange, Mat4::from_basis(u, f.tangent, f.bitangent, p[i - 1] + u * k) * Mat4::scale({1, r * 1.55f, r * 1.55f}));
        }
    }

    void build_cargo_deck() {
        constexpr int tanks = 6;
        float z = dz(0, 0);
        // Longitudinal cargo, stripping, vapour and inert gas headers beside the catwalk.
        struct Header {
            float y, r, x0, x1;
            Mat mat;
        };
        const Header headers[]{{1.75f, .2f, -30, 39, lagging},  {2.4f, .2f, -30, 30, lagging},  {3.05f, .2f, -30, 20, lagging},
                               {3.65f, .15f, -30, 41, lagging}, {-1.75f, .2f, -30, 34, lagging}, {-2.4f, .2f, -30, 25, lagging},
                               {-3.05f, .2f, -30, 15, lagging}, {-3.75f, .27f, -34, 42, oxide_paint}, {4.15f, .08f, -34, 43, pipe_red},
                               {4.45f, .055f, -34, 43, pipe_green}, {-4.35f, .06f, -34, 43, grey}, {-4.6f, .045f, -34, 43, grey}};
        for (auto& h : headers) line({{h.x0, h.y, z + .62f + h.r}, {h.x1, h.y, z + .62f + h.r}}, h.r, h.mat, 6.4f + 7 * h.r);
        for (int i = 0; i < 24; i++)
            for (float e : kSides) put(support, at({-31.5f + 3.2f * i, e * 3.05f, dz(0, 3)}) * Mat4::scale({1, 1.6f, 1.12f}));
        // Expansion loops keep the hot lines from buckling the deck.
        for (float e : kSides)
            for (float x : {-20.f, 19.f})
                for (int k = 0; k < 2; k++) {
                    float y = e * (1.75f + .65f * k), top = z + 1.75f + .5f * k, w = 1.25f - .3f * k;
                    line({{x - w, y, z + .85f}, {x - w, y, top}, {x + w, y, top}, {x + w, y, z + .85f}}, .17f, lagging, 20);
                }
        for (int i = 0; i < tanks; i++) {
            float x = lerpf(tank_aft, tank_fwd, (i + .5f) / tanks), edge = lines.half(x + 4, z);
            for (float e : kSides) {
                float y = e * std::min(6.7f, edge - 1.9f);
                put(pump, at({x - 2.2f, y, dz(x, y)}) * yaw(e > 0 ? -kHalfPi : kHalfPi));
                line({{x - 2.2f, y - e * .8f, z + .5f}, {x - 2.2f, e * 4.9f, z + .5f}, {x - 2.2f, e * 4.9f, z + 1.55f}, {x - 2.2f, e * (1.75f + .65f * (i % 3)), z + 1.55f}, {x - 2.2f, e * (1.75f + .65f * (i % 3)), z + .9f}}, .13f, lagging, 2.6f);
                put(valve, at({x - 2.2f, e * 5.6f, z + .5f}) * yaw(kHalfPi));
                put(tank_hatch, at({x + 1.4f, y, dz(x, y)}));
                put(pv_vent, at({x + 3.4f, e * 5.3f, dz(x, 5)}));
                line({{x + 3.4f, e * 5.3f, z + .45f}, {x + 3.4f, e * 3.9f, z + .75f}}, .1f, oxide_paint, 9);
                for (float d : {-4.4f, .1f, 4.6f}) put(gauge, at({x + d, e * (std::abs(y) + .7f), dz(x, y)}));
                line({{x - 4.8f, e * 4.2f, z + .5f}, {x - 4.8f, e * (edge - 1.4f), z + .5f}, {x - 4.8f, e * (edge - 1.4f), z + .15f}}, .05f, e > 0 ? pipe_red : grey, 9);
                put(gooseneck, at({x - 5.6f, e * (edge - .7f), dz(x, edge)}));
            }
            // Deck transverse stiffeners stand above the plating between tanks.
            float bx = lerpf(tank_aft, tank_fwd, float(i) / tanks), hb = lines.half(bx, z) - 1.f;
            for (float e : kSides) fit(deck).box({bx, e * (hb * .5f + 2.5f), z + .12f}, {.12f, hb - 5, .34f}, oxide_paint);
            for (float q : {.33f, .67f}) {
                float sx = bx + q * (tank_fwd - tank_aft) / tanks, h2 = lines.half(sx, z) - 1.f;
                for (float e : kSides) fit(deck).box({sx, e * (h2 * .5f + 2.5f), z + .04f}, {.08f, h2 - 5, .2f}, oxide_paint);
            }
        }
        manifold(5.f, z);
    }

    void manifold(float x, float z) {
        auto s = fit(piping);
        // Drip trays, presentation flanges and crossovers on both beams.
        for (float e : kSides) {
            float face = e * (lines.beam * .5f - 3.f);
            s.box({x, face + e * .5f, z + .32f}, {11.4f, 2.f, .5f}, oxide_paint, .03f);
            s.box({x, face + e * .5f, z + .6f}, {11.f, 1.7f, .05f}, zinc);
            for (int i = 0; i < 5; i++) {
                float px = x - 4.4f + 2.2f * i;
                line({{px, e * (1.9f + .55f * (i % 3)), z + 1.25f}, {px, face, z + 1.25f}}, .2f, lagging, 2.9f);
                put(valve, at({px, face - e * 1.1f, z + 1.25f}) * yaw(kHalfPi) * Mat4::scale(1.35f));
                s.tube({px, face, z + 1.25f}, {px, face + e * .32f, z + 1.25f}, .2f, zinc, 14);
                s.tube({px, face + e * .3f, z + 1.25f}, {px, face + e * .38f, z + 1.25f}, .36f, i == 2 ? yellow : pipe_red, 18);
                s.box({px, face - e * .25f, z + .82f}, {.3f, .14f, .5f}, oxide_paint);
            }
            rail({{x - 5.6f, e * (lines.beam * .5f - 1.35f), z + .55f}, {x + 5.6f, e * (lines.beam * .5f - 1.35f), z + .55f}});
        }
        for (int i = 0; i < 5; i++) line({{x - 4.4f + 2.2f * i, -2.f, z + 1.25f}, {x - 4.4f + 2.2f * i, 2.f, z + 1.25f}}, .18f, lagging, 9);
        // Hose-handling cranes at the two ends of the manifold.
        for (float e : kSides) hose_crane({x + e * 7.4f, e * 4.6f, z}, e);
    }

    void hose_crane(Vec3 p, float e) {
        auto s = fit(gear);
        s.drum(p, .62f, .5f, 6.4f, white, 18);
        s.drum(p, .85f, .66f, .45f, white, 18);
        s.drum(p + Z * 6.4f, .6f, .6f, .22f, black, 18);
        ladder(p + Vec3{-.62f, 0, .2f}, 6, 0);
        auto g = s.local(at(p + Z * 6.6f) * yaw(e > 0 ? kPi - .06f : .06f));
        g.box({-.35f, 0, .65f}, {1.5f, 1.15f, 1.3f}, white, .08f);
        g.box({-.1f, .9f, .7f}, {.8f, .7f, 1.25f}, grey, .06f);
        Vec3 heel{.25f, 0, 1.f}, knee{7.f, 0, 3.f}, tip{12.4f, 0, 2.2f};
        g.beam(heel, knee, .42f, .62f, white);
        g.beam(knee, tip, .3f, .42f, white);
        g.tube({.35f, 0, .35f}, lerp(heel, knee, .46f) - Z * .3f, .1f, zinc, 9);
        g.tube(lerp(heel, knee, .6f) + Z * .5f, lerp(knee, tip, .3f) + Z * .3f, .08f, zinc, 8);
        for (float k : {.15f, .45f, .75f}) g.box(lerp(heel, knee, k) + Z * .02f, {.35f, .44f, .66f}, yellow);
        g.tube(tip, tip - Z * 2.6f, .018f, black, 5);
        g.box(tip - Z * 2.8f, {.28f, .22f, .5f}, yellow, .05f);
        // Boom crutch.
        Vec3 q{9.6f, 0, -6.6f};
        g.beam(q, {9.6f, 0, 2.2f}, .2f, .2f, white);
    }

    void build_catwalk() {
        float z = dz(0, 0) + 2.05f;
        int bays = int((bow_break * lines.length - lines.length * .5f - house_fwd - 1.5f) / 3);
        for (int i = 0; i < bays; i++) put(grating, at({house_fwd + .5f + 3 * i, 0, z}));
        float x0 = house_fwd + .5f, x1 = x0 + 3 * bays;
        for (float e : kSides) rail({{x0, e * .6f, z + .1f}, {x1, e * .6f, z + .1f}});
        for (float x : {-16.f, 5.f, 26.f})
            for (float e : kSides) put(stair_flight, at({x, e * .75f + e * 1.45f, z - 2.03f}) * yaw(e > 0 ? -kHalfPi : kHalfPi) * Mat4::scale({.75f, 1, .76f}));
        // Foam monitors on platforms along the walk.
        auto s = fit(gear);
        for (float x : {-26.f, -5.5f, 15.5f, 35.f}) {
            s.drum({x, 0, z + .1f}, .16f, .13f, 2.2f, pipe_red, 10);
            s.box({x, 0, z + 2.3f}, {1.4f, 1.4f, .06f}, zinc);
            s.tube({x, 0, z + 2.3f}, {x, 0, z + 2.95f}, .1f, pipe_red, 9);
            s.tube({x - .25f, 0, z + 2.9f}, {x + 1.25f, .12f, z + 3.25f}, .085f, pipe_red, 9);
        }
        fit(piping).tube({x0, .74f, z - .25f}, {x1, .74f, z - .25f}, .07f, pipe_red, 7);
        fit(piping).tube({x0, -.74f, z - .25f}, {x1, -.74f, z - .25f}, .05f, grey, 6);
    }

    void build_hull(const Livery& c) {
        auto main = [&](float t) { return main_deck(t); };
        auto fore = [&](float t) { return forecastle(t); };
        auto keel = [&](float) { return -lines.draft; };
        auto boot = [&](float) { return c.line; };
        shell(0, 1, keel, boot, .4f, c, true);
        shell(0, 1, boot, [&](float t) { return main(t) + .16f; }, .25f, c);
        shell(bow_break, 1, [&](float t) { return main(t) + .16f; }, [&](float t) { return fore(t) + 1.05f; }, .24f, c);
        shell(bow_break, 1, [&](float t) { return fore(t) + .02f; }, [&](float t) { return fore(t) + 1.05f; }, .5f, c, false, -.14f, true);
        transom(-lines.draft, c.line, c, true);
        transom(c.line, main(0) + .16f, c, false);
        Vec4 red{.125f, .034f, .022f, .17f}, green{.027f, .07f, .044f, .12f};
        deck_plate(0, bow_break + .004f, main, .02f, red, .42f);
        deck_plate(bow_break, 1, fore, .1f, green, .35f);
        taffrail(main(0), red);
        auto s = fit(hull);
        Vec3 lo = lines.point(bow_break, main(bow_break)), hi = lines.point(bow_break, fore(bow_break));
        s.patch(1, 1, white, [&](float u, float v) {
            return Vec3{lo.x - .05f, (1 - 2 * u) * lerpf(lo.y, hi.y, v), lerpf(lo.z, hi.z, v)};
        });
        for (float y : {-3.f, 3.f}) put(door, on_wall(Aft, {lo.x - .08f, y, lo.z}));
        for (float side : kSides) {
            Vec3 last{};
            for (int i = 0; i <= 40; i++) {
                float t = lerpf(bow_break, 1, 1 - sq(1 - i / 40.f));
                Vec3 p = lines.point(t, fore(t) + 1.05f, side, -.07f);
                if (i) s.tube(last, p, .1f, black, 7);
                if (i % 3 == 1 && i < 38) s.beam(p - Z * .1f, Vec3{p.x, p.y - side * .7f, p.z - 1.f}, .03f, .1f, white);
                last = p;
            }
            anchor(49.6f, 4.9f, side);
            draft_marks(52.6f, side, 4.2f);
            draft_marks(-1.5f, side, 3.f);
            draft_marks(-54.4f, side, 3.f);
            hull_text(params.get_string("ship_name", "SABLE TRADER"), 50.2f, 6.6f, side, .82f, .14f, lettering);
        }
        stern_text(params.get_string("ship_name", "SABLE TRADER"), 3.2f, .85f, .14f);
        stern_text(params.get_string("port_name", "VALLETTA"), 2.3f, .55f, .09f);
    }

    void build_house() {
        constexpr float tier = 2.7f;
        float z = main_deck(lines.station(-41));
        Vec4 cream{.61f, .605f, .57f, .59f};
        bulkheads(-52.f, house_fwd, 8.5f, z, z + tier, cream);
        deck_slab(-53.f, house_fwd + .5f, 9.4f, z + tier, house_green);
        for (int i = 1; i < 5; i++) {
            float lo = z + tier * i, x0 = i < 2 ? -50.6f : house_aft, hw = i < 2 ? 6.2f : 7.f;
            bulkheads(x0, house_fwd, hw, lo, lo + tier, cream);
            deck_slab(x0 - 1.4f, house_fwd + (i == 4 ? .9f : .35f), hw + (i < 2 ? 2.6f : 1.2f), lo + tier, house_green);
            for (int face : {Port, Starboard}) {
                float plane = face == Port ? hw : -hw;
                windows(face, plane, house_aft + 2.1f, house_fwd - .7f, lo + 1.5f, 1.85f, .8f, .85f);
                put(door, on_wall(face, {house_aft + 1.1f, plane, lo}));
            }
            windows(Fore, house_fwd, -hw + .5f, hw - .5f, lo + 1.5f, 1.8f, .95f, .9f);
            float e = hw + (i < 2 ? 2.47f : 1.07f), xf = house_fwd + .2f, xa = x0 - 1.25f;
            rail({{xf, e, lo + tier}, {xa, e, lo + tier}, {xa, -e, lo + tier}, {xf, -e, lo + tier}});
            float way = i % 2 ? 1.f : -1.f;
            for (float side : kSides)
                put(stair_flight, at({x0 - .7f, side * (hw - 2.3f) - way * .95f, lo}) * yaw(way > 0 ? kHalfPi : -kHalfPi));
        }
        rail({{house_fwd + .3f, 9.25f, z + tier}, {-46.6f, 9.25f, z + tier}});
        rail({{house_fwd + .3f, -9.25f, z + tier}, {-46.6f, -9.25f, z + tier}});
        for (int face : {Port, Starboard}) {
            float plane = face == Port ? 8.5f : -8.5f;
            windows(face, plane, -50, house_fwd - 1, z + 1.55f, 2.5f, .6f, .6f);
            // Enclosed boats lie in gravity davits on the boat deck.
            capsule_boat({-42.4f, face == Port ? 8.3f : -8.3f, z + tier + 1.65f}, face == Port ? 1 : -1, 6.8f, white);
            for (float x : {-48.f, -50.f}) put(raft, at({x, plane * .98f, z + tier}));
        }
        windows(Fore, house_fwd, -7.8f, 7.8f, z + 1.55f, 2.7f, .6f, .6f);
        float bridge = z + tier * 5;
        wheelhouse(house_aft + .8f, house_fwd + .3f, 5.6f, bridge, lines.beam * .5f, 3.1f, house_green);
        write_text(fit(house), "NO SMOKING", .62f, .12f, pipe_red, [&](Vec2 p) {
            return Vec3{house_fwd + .32f, p.x - .5f * text_width("NO SMOKING", .62f), bridge + .19f + p.y};
        });
        float roof = bridge + 2.86f, xa = house_aft + 1, xf = house_fwd - .2f;
        rail({{xf, 5.4f, roof}, {xa, 5.4f, roof}, {xa, -5.4f, roof}, {xf, -5.4f, roof}, {xf, 5.4f, roof}});
        signal_mast({-41.4f, 0, roof}, 7.4f, 2.3f);
        satcom({-43.5f, 3.5f, roof}, .75f);
        satcom({-43.4f, -3.6f, roof}, .5f);
        fit(rigging).drum({-38.4f, 0, roof}, .27f, .23f, 1.1f, white, 12);
        for (float y : {-4.6f, 2.5f, 4.5f}) fit(rigging).tube({-39.4f, y, roof}, {-39.4f, y, roof + 4.2f}, .018f, white, 5);
        float casing = z + tier * 2 + .05f;
        fit(house).box({-49.3f, 0, casing + 1.4f}, {4.6f, 5.8f, 2.8f}, white, .08f);
        for (float side : kSides)
            for (int i = 0; i < 10; i++) fit(house).box({-49.3f, side * 2.92f, casing + .6f + .18f * i}, {2.2f, .06f, .06f}, grey);
        funnel({-49.1f, 0, casing + 2.8f}, {4.2f, 4.5f, 6.8f}, .08f, funnel_blue, yellow, {.46f, .58f});
    }

    void build_decks() {
        auto main = [&](float t) { return main_deck(t); };
        deck_rail(.05f, bow_break - .002f, main);
        for (float side : kSides) {
            float zf = forecastle(.95f), za = main_deck(.03f);
            put(windlass, at({51.1f, side * 2.4f, zf - .03f}) * Mat4::scale({.9f, .7f, .9f}));
            put(bollard, at({49.f, side * 6.f, zf - .08f}) * yaw(side * -.35f));
            put(bollard, at({53.8f, side * 2.4f, zf + .06f}) * yaw(side * -.8f));
            put(fairlead, at({51.5f, side * 4.9f, zf}) * yaw(side * -.55f));
            put(bollard, at({-55.f, side * 5.8f, za}));
            put(windlass, at({-54.4f, side * 2.8f, za}) * Mat4::scale({.75f, .5f, .85f}));
            put(fairlead, at({-56.7f, side * 4.f, za}) * yaw(kHalfPi));
            put(mushroom, at({48.2f, side * 3.2f, zf - .1f}));
            fit(gear).tube({51.5f, side * 3.f, zf + .95f}, {51.5f, side * 4.9f, zf + .5f}, .035f, rope, 5);
            for (int i = 0; i < 5; i++) put(bollard, at({-28.f + 16.f * i, side * 8.45f, main_deck(.5f) - .06f}));
            // Walkway edging and the helicopter winching circle.
            for (int i = 0; i < 37; i++) fit(deck).box({-33.f + 2.05f * i, side * 7.9f, dz(0, 7.9f) + .012f}, {1.95f, .1f, .012f}, yellow);
        }
        for (int i = 0; i < 40; i++) {
            float a = kTwoPi * i / 40, b = kTwoPi * (i + 1) / 40;
            Vec3 c{30.5f, 6.2f, 0};
            Vec3 p = c + Vec3{std::cos(a), std::sin(a), 0} * 2.3f, q = c + Vec3{std::cos(b), std::sin(b), 0} * 2.3f;
            p.z = dz(p.x, p.y) + .02f;
            q.z = dz(q.x, q.y) + .02f;
            fit(deck).beam(p, q, .16f, .012f, yellow);
        }
        auto s = fit(rigging);
        Vec3 foot{47.1f, 0, forecastle(.92f) - .15f};
        s.drum(foot, .28f, .14f, 9.8f, white, 12);
        for (float side : kSides) s.tube(foot + Vec3{-1.f, side, 0}, foot + Vec3{-.1f, 0, 5.6f}, .07f, white, 7);
        s.box(foot + Vec3{.35f, 0, 7.2f}, {1.1f, 1.1f, .07f}, white);
        for (float h : {7.3f, 9.8f}) s.drum(foot + Vec3{.3f, 0, h}, .13f, .13f, .28f, black, 8);
        s.tube(foot + Z * 9.4f, {56.2f, 0, forecastle(1) + 1.f}, .014f, zinc, 4);
        ladder(foot + Vec3{-.4f, 0, 0}, 7.2f, 0);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "oil_product_tanker_ship";
    out.category = "vehicle.maritime";
    Lines lines{.length = 115, .beam = 19, .draft = 7.4f, .depth = 4.4f, .sheer_fwd = .75f, .sheer_aft = .35f,
                .rake = 4.8f, .counter = 5.f, .entry_low = 26, .entry_high = 16, .run = 29, .transom = .8f, .bilge = 1.7f};
    ProductTanker ship(out, seed, env, params, lines);
    Vec3 paint{params.get_float("paint_r", .024f), params.get_float("paint_g", .023f), params.get_float("paint_b", .024f)};
    Vessel::Livery livery{{paint, .035f}, {.185f, .024f, .018f, .25f}, {.14f, .024f, .018f, .21f}, 1.25f};
    for (int face : {HullPort, HullStarboard}) {
        ship.seed_streaks(face, -54, 46, 4.5f, 3.4f, 4.2f, .9f);
        ship.seed_streaks(face, 47, 55, 7.2f, 2.4f, 4.6f, .7f);
    }
    ship.seed_streaks(Transom, -7, 7, 4.6f, 2.f, 3.2f, .75f);
    ship.make_fittings();
    ship.build_hull(livery);
    ship.build_cargo_deck();
    ship.build_catwalk();
    ship.build_house();
    ship.build_decks();
    ship.launch(1.5f * lines.length, 7, 12900);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("oil_product_tanker_ship", "vehicle.maritime",
                    "115 m product tanker with lagged cargo headers, catwalk, manifold and hose cranes", generate_asset)
