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
    Mat rubber = finish("fender_rubber", {.026f, .025f, .024f}, .034f, .84f);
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
    // Path round the bow at a given height, offset square to the waterline.
    template <class H> std::vector<Vec3> girdle(float t0, H height, float out, int n = 48) const {
        std::vector<Vec3> p;
        for (int i = -n; i <= n; i++) {
            float k = std::abs(float(i)) / n, t = lerpf(t0, 1, 1 - std::pow(k, 1.6f));
            p.push_back(lines.point(t, height(t), i < 0 ? 1.f : -1.f));
        }
        auto q = p;
        for (int i = 0; i <= 2 * n; i++) {
            Vec3 d = q[std::min(i + 1, 2 * n)] - q[std::max(i - 1, 0)];
            p[i] += normalize(Vec3{-d.y, d.x, 0}) * out;
        }
        return p;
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

};

struct HarborTug : Vessel {
    using Vessel::Vessel;
    static constexpr float bulwark = 1.02f, house_aft = -2.6f, house_fwd = 7.f;
    PartId fender = asset.register_part("Rubber fendering", "ship.fender");
    PartId towing = asset.register_part("Towing gear", "ship.towing");
    PartId fire = asset.register_part("Fire monitors", "ship.firefighting");
    Mat red = finish("working_red", {.33f, .018f, .013f}, .36f, .4f, 0, .3f);
    Mat buff = finish("stack_buff", {.46f, .25f, .07f}, .48f, .42f, 0, .25f);
    Mat deck_green = finish("tug_deck_green", {.026f, .07f, .044f}, .12f, .74f);
    Mat hawser = finish("hmpe_hawser", {.42f, .33f, .1f}, .5f, .88f);
    Mat scuffed = finish("scuffed_rubber", {.048f, .046f, .043f}, .055f, .93f);
    uint32_t tire = 0, shackle = 0;

    float main_deck(float t) const { return lines.deck(t); }
    float top(float t) const { return lines.deck(t) + bulwark; }

    void make_prototypes() {
        Mesh m;
        Shop s{m, fender};
        // Aircraft-pattern tyre hung on two chains. Local +Y faces outboard.
        s.patch(30, 14, rubber, [&](float u, float v) {
            float a = u * kTwoPi, b = v * kTwoPi;
            float c = std::cos(b), d = std::sin(b);
            float r = .4f + .17f * std::copysign(std::pow(std::abs(c), .7f), c);
            float groove = c > .75f && std::abs(std::abs(d) - .3f) < .12f ? .018f : 0;
            return Vec3{(r - groove) * std::cos(a), .16f + .15f * std::copysign(std::pow(std::abs(d), .75f), d), (r - groove) * std::sin(a)};
        });
        for (int i = 0; i < 24; i++) {
            float a = kTwoPi * i / 24;
            s.local(at({.565f * std::cos(a), .16f, .565f * std::sin(a)}) * Mat4::rotation_y(-a)).box({}, {.025f, .22f, .06f}, scuffed);
        }
        for (float e : kSides)
            for (int i = 0; i < 9; i++) {
                float t = i / 9.f;
                Vec3 p{e * lerpf(.27f, .4f, t), .14f - .1f * t, .42f + 1.05f * t};
                s.box(p, i % 2 ? Vec3{.05f, .018f, .13f} : Vec3{.018f, .05f, .13f}, rust, .008f);
            }
        tire = proto("tire_fender", std::move(m));
        Mesh k;
        Shop q{k, fender};
        for (int i = 0; i < 16; i++) {
            float a = kTwoPi * i / 16, b = kTwoPi * (i + 1) / 16;
            q.tube({0, std::cos(a), std::sin(a)}, {0, std::cos(b), std::sin(b)}, .045f, rust, 5);
        }
        shackle = proto("fender_chain", std::move(k));
    }

    void build_hull(const Livery& c, const Livery& rail_coat) {
        auto main = [&](float t) { return main_deck(t); };
        auto cap = [&](float t) { return top(t); };
        auto keel = [&](float) { return -lines.draft; };
        auto boot = [&](float) { return c.line; };
        shell(0, 1, keel, boot, .2f, c, true);
        shell(0, 1, boot, main, .1f, c);
        shell(0, 1, main, cap, .11f, rail_coat);
        shell(0, 1, [&](float t) { return main(t) - .02f; }, cap, .3f, rail_coat, false, -.1f, true);
        transom(-lines.draft, c.line, c, true);
        transom(c.line, main(0), c, false);
        transom(main(0), top(0), rail_coat, false);
        panel(hull, 24, 4, [&](float u, float v) { return lines.stern_face(2 * u - 1, lerpf(main(0) - .02f, top(0), v)) + Vec3{.1f, 0, 0}; },
              [&](Vec3 p) { return hull_pigment(p, rail_coat, false); });
        deck_plate(0, 1, main, .08f, {.03f, .075f, .048f, .125f}, .16f);
        taffrail_plate(main(0));
        auto s = fit(hull);
        auto capping = girdle(0, cap, -.05f, 90);
        s.hose(capping, .085f, black, 9);
        std::vector<Vec3> aft;
        for (int i = 0; i <= 24; i++) aft.push_back(lines.stern_face(1 - i / 12.f, top(0)) + Vec3{.05f, 0, 0});
        s.hose(aft, .085f, black, 9);
        // Bulwark stays and freeing ports.
        for (float side : kSides)
            for (int i = 0; i < 24; i++) {
                float t = .03f + .038f * i;
                Vec3 a = lines.point(t, top(t) - .1f, side, -.12f), b = lines.point(t, main(t), side, -.55f);
                s.beam(a, b, .04f, .12f, red);
                if (i % 4 == 2) {
                    auto f = lines.plate(a.x + .5f, main(t) + .22f, side);
                    s.local(f).box({0, .006f, 0}, {.62f, .02f, .2f}, black, .01f);
                    streaks.push_back({side > 0 ? HullPort : HullStarboard, a.x + .5f, main(t) + .1f, .2f, 1.3f, .8f});
                }
            }
    }
    void taffrail_plate(float z) {
        panel(deck, 24, 1,
              [&](float u, float v) {
                  Vec3 p = lines.stern_face(1 - 2 * u, z);
                  return Vec3{lerpf(p.x + .08f, lines.stern(z) + .02f, v), p.y, z - .0008f * sq(p.y)};
              },
              [&](Vec3 p) { return deck_pigment(p, {.03f, .075f, .048f, .125f}); });
    }

    void build_fenders() {
        auto s = fit(fender);
        // Main bow roll at the capping, with a second course bearing under it.
        auto roll = girdle(.79f, [&](float t) { return top(t) - .34f; }, .4f, 60);
        s.hose(roll, .47f, rubber, 26);
        auto lower = girdle(.8f, [&](float t) { return top(t) - 1.16f; }, .24f, 60);
        s.hose(lower, .33f, rubber, 20);
        auto third = girdle(.83f, [&](float t) { return top(t) - 1.78f; }, .16f, 60);
        s.hose(third, .24f, rubber, 16);
        auto lash = [&](const std::vector<Vec3>& p, float r, int step, int from) {
            for (size_t i = from; i + from < p.size(); i += step) {
                Vec3 d = normalize(p[std::min(i + 1, p.size() - 1)] - p[i - 1]), y = normalize(cross(Z, d));
                put(shackle, Mat4::from_basis(d, y, cross(d, y), p[i]) * Mat4::scale({1, r, r}));
            }
        };
        lash(roll, .485f, 7, 4);
        lash(lower, .345f, 9, 6);
        // Compression scuffs on the crown of the roll where it works against ships' plating.
        for (size_t i = 6; i + 6 < roll.size(); i += 3) {
            Vec3 d = normalize(roll[i + 1] - roll[i - 1]), y = normalize(cross(d, Z));
            float w = .2f + .16f * value_noise({float(i), 3, 1});
            s.local(Mat4::from_basis(d, y, cross(d, y), roll[i] + y * .462f)).box({}, {.3f, .025f, w}, scuffed, .01f);
        }
        // D-section belting runs aft and wraps the quarters.
        for (float side : kSides) {
            for (float lift : {0.f, -.62f}) {
                std::vector<Vec3> belt;
                for (int i = 0; i <= 48; i++) {
                    float t = lerpf(.018f, .81f, i / 48.f);
                    belt.push_back(lines.point(t, main_deck(t) - .12f + lift, side, .06f));
                }
                s.hose(belt, lift < 0 ? .12f : .17f, rubber, 12);
            }
            for (int i = 0; i < 9; i++) {
                float t = .1f + .083f * i, x = lerpf(-lines.length * .5f, lines.length * .5f, t);
                float z = main_deck(t) - .62f + .08f * value_noise({float(i), side, 2});
                auto f = lines.plate(x, z, side);
                Vec3 n = f.transform_vector(Y);
                n = normalize(Vec3{n.x, n.y, 0});
                float roll_angle = .5f * value_noise({float(i), side, 7});
                put(tire, Mat4::from_basis(cross(n, Z), n, Z, lines.skin(x, z, side) + n * .17f) * Mat4::rotation_y(.12f * (roll_angle - .25f)));
            }
        }
        std::vector<Vec3> stern;
        for (int i = 0; i <= 24; i++) stern.push_back(lines.stern_face(.97f - i * .97f / 12, main_deck(0) - .1f) - Vec3{.2f, 0, 0});
        s.hose(stern, .3f, rubber, 18);
    }

    std::vector<Vec2> plan(float x0, float x1, float hw, float r) const {
        std::vector<Vec2> ring{{x0, hw}, {x0, -hw}};
        for (int i = 0; i <= 10; i++) {
            float a = -kHalfPi + kPi * i / 10;
            float c = std::cos(a), s = std::sin(a);
            ring.push_back({x1 - r + r * std::pow(std::max(0.f, c), .7f), hw * std::copysign(std::pow(std::abs(s), .55f), s)});
        }
        return ring;
    }

    void build_house() {
        auto s = fit(house);
        float z0 = main_deck(.5f) - .05f, z1 = z0 + 2.55f, z2 = z1 + 2.4f;
        auto lower = plan(house_aft, house_fwd, 3.15f, 2.4f), mid = plan(house_aft + 1.6f, house_fwd - 1.3f, 2.65f, 1.7f);
        s.band(lower, z0, z0 + .42f, 0, 0, red);
        s.band(lower, z0 + .42f, z1, 0, 0, white);
        s.prism(lower, z1 - .06f, z1 + .06f, white, .5f);
        fit(deck).slab(lower, z1 + .07f, .42f, deck_green);
        s.band(mid, z1, z2, 0, 0, white);
        s.band(mid, z2 - .3f, z2 - .12f, .012f, .012f, red);
        s.prism(mid, z2 - .06f, z2 + .06f, white, .55f);
        fit(deck).slab(mid, z2 + .07f, .47f, deck_green);
        for (int face : {Port, Starboard}) {
            float e = face == Port ? 1.f : -1.f;
            for (float x : {.4f, 2.f, 3.6f}) put(portlight, on_wall(face, {x, e * 3.15f, z0 + 1.62f}) * Mat4::scale({.62f, 1, .62f}));
            for (float x : {1.6f, 3.1f}) put(portlight, on_wall(face, {x, e * 2.65f, z1 + 1.45f}) * Mat4::scale({.85f, 1, .8f}));
            put(door, on_wall(face, {-1.5f, e * 3.15f, z0 + .12f}) * Mat4::scale({.85f, 1, .95f}));
            put(door, on_wall(face, {-.2f, e * 2.65f, z1 + .06f}) * Mat4::scale({.85f, 1, .95f}));
            put(lifebuoy, on_wall(face, {-.5f, e * 3.15f, z0 + 1.45f}));
            put(raft, at({-1.7f, e * 2.6f, z1 + .06f}) * Mat4::scale(.8f));
            // Welded grab rails and scupper pipes down the casing.
            fit(rigging).tube({-.3f, e * 3.24f, z0 + 1.05f}, {4.2f, e * 3.24f, z0 + 1.05f}, .022f, white, 6);
            for (float x : {-.3f, 1.2f, 2.7f, 4.2f}) fit(rigging).tube({x, e * 3.14f, z0 + 1.05f}, {x, e * 3.24f, z0 + 1.05f}, .016f, white, 5);
            fit(rigging).tube({-2.3f, e * 3.21f, z0}, {-2.3f, e * 3.21f, z1}, .045f, white, 8);
        }
        for (float y : {-.85f, .85f}) {
            put(portlight, on_wall(Fore, {house_fwd - .03f, y, z0 + 1.62f}) * Mat4::scale({.62f, 1, .62f}));
            put(portlight, on_wall(Fore, {house_fwd - 1.33f, y, z1 + 1.45f}) * Mat4::scale({.85f, 1, .8f}));
        }
        write_text(s, params.get_string("ship_name", "BRANT"), .5f, .09f, red, [&](Vec2 p) { return Vec3{3.85f - p.x, 2.665f, z1 + .35f + p.y}; });
        write_text(s, params.get_string("ship_name", "BRANT"), .5f, .09f, red, [&](Vec2 p) { return Vec3{1.5f + p.x, -2.665f, z1 + .35f + p.y}; });
        auto guard = [&](const std::vector<Vec2>& ring, float z, float out) {
            std::vector<Vec3> path;
            for (size_t i = 0; i < ring.size(); i++) {
                Vec2 p = Shop::offset(ring, (i + 1) % ring.size(), out);
                path.push_back({p.x, p.y, z});
            }
            path.push_back(path.front());
            rail(path);
        };
        guard(lower, z1 + .06f, .4f);
        guard(mid, z2 + .06f, .45f);
        put(stair_flight, at({-4.45f, 0, z0}) * Mat4::scale({.95f, .9f, 2.6f / 2.7f}));
        put(stair_flight, at({-2.35f, 1.6f, z1 + .06f}) * Mat4::scale({.8f, .85f, 2.4f / 2.7f}));
        pilot_house(z2 + .06f);
    }

    // All-round wheelhouse: deep raked panes, eyebrow and tilted skylights for ship-handling under flare.
    void pilot_house(float z) {
        auto s = fit(house);
        std::vector<Vec2> ring{{-.1f, -1.35f}, {.75f, -2.05f}, {3.1f, -2.05f}, {4.35f, -1.05f}, {4.35f, 1.05f}, {3.1f, 2.05f}, {.75f, 2.05f}, {-.1f, 1.35f}};
        s.band(ring, z, z + .66f, 0, 0, white);
        s.band(ring, z + .62f, z + .7f, .05f, .05f, black);
        fit(glazing).band(ring, z + .66f, z + 2.12f, -.03f, .26f, glass);
        s.band(ring, z + 2.12f, z + 2.24f, .33f, .33f, white);
        fit(glazing).band(ring, z + 2.24f, z + 2.52f, .28f, -.12f, glass);
        s.prism(ring, z + 2.52f, z + 2.66f, white, -.06f);
        fit(deck).slab(ring, z + 2.67f, -.12f, deck_green);
        for (size_t i = 0; i < ring.size(); i++) {
            Vec2 a = ring[i], b = ring[(i + 1) % ring.size()], d = (b - a) / length(b - a), n{d.y, -d.x};
            int count = std::max(1, int(std::round(length(b - a) / 1.15f)));
            for (int k = 0; k < count; k++) {
                Vec2 p = k ? a + (b - a) * (float(k) / count) : a;
                Vec2 out = k ? n : (Shop::offset(ring, i, 1) - a);
                Vec2 lo = p - out * .01f, hi = p + out * .285f, up = p - out * .1f, eave = p + out * .3f;
                s.beam({lo.x, lo.y, z + .64f}, {hi.x, hi.y, z + 2.16f}, k ? .07f : .13f, .08f, white);
                s.beam({eave.x, eave.y, z + 2.2f}, {up.x, up.y, z + 2.55f}, .07f, .07f, white);
                // Wipers parked on the lower rubber.
                if (n.x > -.2f && k % 2 == 0) s.tube({p.x + n.x * .1f + d.x * .3f, p.y + n.y * .1f + d.y * .3f, z + .8f}, {p.x + n.x * .24f + d.x * .55f, p.y + n.y * .24f + d.y * .55f, z + 1.6f}, .014f, black, 4);
            }
        }
        float roof = z + 2.67f;
        signal_mast({1.f, 0, roof}, 5.2f, 1.25f);
        satcom({2.9f, 1.25f, roof}, .3f);
        satcom({3.3f, -.9f, roof}, .2f);
        auto r = fit(rigging);
        for (float e : kSides) {
            r.tube({.2f, e * 1.3f, roof}, {.2f, e * 1.3f, roof + 3.1f}, .013f, white, 5);
            // Searchlights on the forward corners.
            r.drum({3.6f, e * .95f, roof}, .05f, .05f, .28f, white, 7);
            r.tube({3.45f, e * .95f, roof + .42f}, {3.85f, e * .95f, roof + .39f}, .17f, black, 14);
            r.tube({3.84f, e * .95f, roof + .39f}, {3.87f, e * .95f, roof + .388f}, .15f, lettering, 14);
            r.box({2.2f, e * 2.3f, z + 2.3f}, {.45f, .12f, .24f}, e > 0 ? port_light : starboard_light, .02f);
            monitor({.6f, e * 2.75f, z - .02f}, e * .25f);
        }
        r.tube({3.9f, 0, roof}, {3.9f, 0, roof + .5f}, .03f, white, 6);
        r.tube({3.7f, -.28f, roof + .2f}, {4.05f, -.28f, roof + .2f}, .09f, buff, 10);
    }

    // Remote water cannon: riser, swivel body and long tapered barrel.
    void monitor(Vec3 p, float heading) {
        auto s = fit(fire).local(at(p) * yaw(heading));
        s.box({0, 0, .03f}, {.9f, .9f, .06f}, zinc);
        s.drum({0, 0, .05f}, .2f, .2f, .06f, red, 14);
        s.drum({0, 0, .05f}, .115f, .115f, .75f, red, 14);
        s.drum({0, 0, .74f}, .17f, .17f, .16f, red, 14);
        s.tube({0, -.19f, 1.02f}, {0, .19f, 1.02f}, .17f, red, 14);
        s.tube({-.2f, 0, .98f}, {.3f, 0, 1.1f}, .13f, red, 12);
        auto b = s.local(at({.3f, 0, 1.1f}) * Mat4::rotation_y(kHalfPi - .24f));
        b.drum({0, 0, 0}, .12f, .075f, 1.25f, red, 14);
        b.drum({0, 0, 1.2f}, .11f, .13f, .22f, black, 14);
        s.tube({-.12f, .24f, .85f}, {.45f, .24f, 1.05f}, .035f, zinc, 7);
    }

    void winch(Vec3 p, float scale, bool aft) {
        auto s = fit(towing).local(at(p) * yaw(aft ? kPi : 0) * Mat4::scale(scale));
        s.box({0, 0, .1f}, {2.2f, 3.9f, .2f}, grey, .03f);
        for (float y : {-1.25f, 1.25f}) {
            s.box({0, y, .62f}, {1.1f, .14f, 1.f}, grey, .04f);
            s.tube({0, y - .16f, 1.05f}, {0, y - .09f, 1.05f}, .92f, red, 30);
            s.tube({0, y + .09f, 1.05f}, {0, y + .16f, 1.05f}, .92f, red, 30);
        }
        s.tube({0, -1.12f, 1.05f}, {0, 1.12f, 1.05f}, .5f, black, 24);
        // Hawser lies in overlapping turns, layer on layer.
        for (int layer = 0; layer < 3; layer++) {
            float r = .55f + .085f * layer;
            int turns = 20 - layer;
            for (int i = 0; i < turns; i++) {
                float y = -1.f + 2.f * (i + .5f * (layer % 2)) / 20 + .02f * value_noise({float(i), float(layer), 0});
                for (int k = 0; k < 18; k++) {
                    float a = kTwoPi * k / 18, b = kTwoPi * (k + 1) / 18;
                    if (layer < 2 && k % 3) continue;
                    s.tube({r * std::cos(a), y + .005f * k, 1.05f + r * std::sin(a)}, {r * std::cos(b), y + .005f * k, 1.05f + r * std::sin(b)}, .055f, hawser, 5);
                }
            }
        }
        s.tube({0, 1.4f, 1.05f}, {0, 2.05f, 1.05f}, .3f, grey, 16);
        s.box({-.1f, -1.72f, .8f}, {.95f, .6f, 1.1f}, grey, .1f);
        s.box({.75f, 1.32f, 1.05f}, {.18f, .24f, 1.f}, yellow, .03f);
    }

    void h_bitt(Vec3 p, float scale) {
        auto s = fit(towing).local(at(p) * Mat4::scale(scale));
        s.box({0, 0, .04f}, {1.f, 2.5f, .08f}, grey, .02f);
        for (float y : {-.78f, .78f}) {
            s.drum({0, y, 0}, .25f, .25f, 1.5f, black, 20);
            s.drum({0, y, 1.5f}, .32f, .28f, .09f, yellow, 20);
            s.beam({-.75f, y, .02f}, {-.15f, y, .9f}, .1f, .3f, grey);
        }
        s.tube({0, -1.2f, .95f}, {0, 1.2f, .95f}, .21f, black, 18);
    }

    void build_deck_gear() {
        float za = main_deck(.2f), zf = main_deck(.86f);
        winch({-6.9f, 0, za}, 1, true);
        h_bitt({-10.1f, 0, za + .05f}, .95f);
        winch({9.f, 0, zf - .15f}, .66f, false);
        h_bitt({11.3f, 0, main_deck(.905f) - .03f}, .72f);
        auto s = fit(towing);
        // Hawser leads: aft over the bitt to the taffrail, forward through the bow staple.
        s.hose({{-7.7f, .3f, za + 1.6f}, {-9.1f, .2f, za + 1.28f}, {-10.1f, .12f, za + 1.14f}, {-11.6f, .05f, za + 1.06f}, {-13.4f, 0, za + 1.12f}}, .055f, hawser, 8);
        s.hose({{9.4f, .1f, zf + .85f}, {10.4f, .05f, zf + .95f}, {11.3f, 0, zf + 1.05f}, {12.6f, 0, top(.95f) - .05f}}, .045f, hawser, 8);
        for (float side : kSides) {
            s.drum({-12.6f, side * .62f, za - .05f}, .15f, .13f, 1.1f, zinc, 14);
            s.box({12.7f, side * .55f, top(.95f) - .3f}, {.4f, .22f, 1.f}, grey, .06f);
            put(bollard, at({-11.2f, side * 3.4f, main_deck(.1f) - .02f}) * yaw(.1f * side) * Mat4::scale(.62f));
            put(bollard, at({-4.8f, side * 4.05f, main_deck(.33f) - .02f}) * Mat4::scale(.62f));
            put(bollard, at({7.6f, side * 3.75f, main_deck(.77f) - .02f}) * yaw(-.25f * side) * Mat4::scale(.62f));
            for (float x : {-8.7f, -5.4f}) put(mushroom, at({x, side * 2.95f, main_deck(.25f) - .03f}) * Mat4::scale({.75f, .75f, .9f}));
            put(gooseneck, at({-12.f, side * 3.1f, za - .03f}) * yaw(side));
            put(gooseneck, at({1.f, side * 4.4f, main_deck(.53f) - .03f}));
        }
        s.tube({12.7f, -.6f, top(.95f) + .18f}, {12.7f, .6f, top(.95f) + .18f}, .13f, zinc, 12);
        s.tube({-13.55f, -1.5f, za + .72f}, {-13.55f, 1.5f, za + .72f}, .16f, zinc, 16);
        // Spare hawser flaked down in a coil on the working deck.
        std::vector<Vec3> coil;
        for (int i = 0; i < 190; i++) {
            float a = i * .27f, layer = std::floor(i / 64.f);
            float r = .92f - .0062f * (i % 64);
            coil.push_back({-9.f + r * std::cos(a), -2.7f + r * std::sin(a), za + .05f + .085f * layer + .0002f * i});
        }
        s.hose(coil, .05f, hawser, 7);
        // Flush hatches and a portable salvage pump box.
        for (float y : {-1.6f, 1.6f}) {
            fit(gear).drum({-11.9f, y, za - .02f}, .38f, .38f, .1f, black, 18);
            fit(gear).tube({-12.1f, y, za + .1f}, {-11.7f, y, za + .1f}, .02f, zinc, 5);
        }
        fit(gear).box({-4.6f, -2.5f, za + .4f}, {1.2f, .8f, .8f}, yellow, .05f);
        for (float side : kSides) {
            auto st = fit(house);
            st.box({-3.6f, side * 1.85f, za + 1.3f}, {1.9f, 1.2f, 2.6f}, white, .1f);
            for (int i = 0; i < 9; i++) st.box({-3.6f, side * 2.47f, za + .75f + .15f * i}, {1.25f, .05f, .06f}, grey);
            funnel({-3.5f, side * 1.85f, za + 2.55f}, {1.55f, 1.05f, 3.6f}, .17f, buff, black, {.62f, .72f});
        }
    }
    void letter_hull() {
        std::string name = params.get_string("ship_name", "BRANT");
        for (float side : kSides) {
            hull_text(name, 6.2f, main_deck(.77f) + .34f, side, .42f, .075f, lettering);
            draft_marks(-11.3f, side, 1.2f);
        }
        stern_text(name, main_deck(0) + .36f, .4f, .07f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "harbor_tugboat";
    out.category = "vehicle.maritime";
    Lines lines{.length = 27.2f, .beam = 9.6f, .draft = 3.6f, .depth = 1.55f, .sheer_fwd = 1.55f, .sheer_aft = .1f,
                .rake = 1.1f, .counter = 1.6f, .entry_low = 9.5f, .entry_high = 6.6f, .run = 7.5f, .transom = .86f, .bilge = 1.9f,
                .knuckle = .4f};
    HarborTug tug(out, seed, env, params, lines);
    Vec3 paint{params.get_float("paint_r", .3f), params.get_float("paint_g", .017f), params.get_float("paint_b", .012f)};
    Vessel::Livery black{{.02f, .02f, .021f, .028f}, {.14f, .026f, .02f, .21f}, {.12f, .024f, .02f, .19f}, .28f};
    Vessel::Livery red{{paint, .34f}, black.boot, black.antifouling, .28f};
    for (int face : {HullPort, HullStarboard}) {
        tug.seed_streaks(face, -12.5f, 9, 1.35f, 1.9f, 1.5f, .8f);
        tug.seed_streaks(face, -12.5f, 12, 2.55f, 2.4f, .9f, .5f);
    }
    tug.make_prototypes();
    tug.build_hull(black, red);
    tug.build_fenders();
    tug.build_house();
    tug.build_deck_gear();
    tug.letter_hull();
    tug.launch(1.5f * lines.length, 3.4f, 520);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("harbor_tugboat", "vehicle.maritime",
                    "28 m azimuth stern-drive harbor tug with roll fenders, towing winch and fire monitors", generate_asset)
