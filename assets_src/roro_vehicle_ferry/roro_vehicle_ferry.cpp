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

struct RoroFerry : Vessel {
    using Vessel::Vessel;
    static constexpr float upper = 7.45f, sun = 10.35f, ramp_x = 33.4f, salon = 24.5f;
    PartId ramp = asset.register_part("Loading ramps", "ship.ramp");
    PartId cars = asset.register_part("Embarked vehicles", "vehicle.car");
    PartId bench_part = asset.register_part("Passenger benches", "ship.furniture");
    Mat accent = finish("trim_teal", {.012f, .085f, .1f}, .08f, .4f, 0, .3f);
    Mat ochre = finish("funnel_ochre", {.46f, .2f, .02f}, .47f, .4f, 0, .3f);
    Mat deck_blue = finish("promenade_deck", {.035f, .075f, .085f}, .1f, .7f);
    Mat timber = finish("bench_slats", {.2f, .1f, .042f}, .36f, .62f);
    Mat ceiling = finish("car_deck_overhead", {.42f, .43f, .41f}, .43f, .6f);
    Mat tread = finish("ramp_tread_plate", {.15f, .15f, .145f}, .17f, .6f, .35f);
    Mat stripe = finish("lane_paint", {.5f, .5f, .46f}, .5f, .7f);
    Mat headlamp = finish("lamp_lens", {.5f, .52f, .53f}, .5f, .12f, 0, .6f);
    Mat tail = finish("tail_lens", {.3f, .01f, .01f}, .3f, .2f, 0, .6f);
    uint32_t bench = 0, frame = 0, column = 0;
    std::vector<uint32_t> fleet;

    static std::vector<Vec2> rounded(float x, float y, float r, int n = 7) {
        std::vector<Vec2> ring;
        for (int q = 0; q < 4; q++)
            for (int i = 0; i <= n; i++) {
                float a = kHalfPi * (q + float(i) / n);
                float cx = q == 0 || q == 3 ? x - r : r - x, cy = q < 2 ? y - r : r - y;
                ring.push_back({cx + r * std::cos(a), cy + r * std::sin(a)});
            }
        return ring;
    }

    // Pressed body with tumblehome, glasshouse and four wheels. `h` is roof height.
    uint32_t make_car(const char* name, Vec3 rgb, float len, float width, float h, float hood, float boot) {
        Mat paint = finish(name, rgb, .09f + .8f * luminance(rgb), .3f, .15f, .8f);
        Mesh m;
        Shop s{m, cars};
        float L = len * .5f, W = width * .5f, belt = h * .58f, sill = .24f;
        auto body = [&](float u, float v) {
            float x = lerpf(-L, L, u), t = std::abs(x) / L;
            float nose = 1 - .16f * std::pow(t, 6.f), top = belt - (x > L - hood ? .13f * sq((x - L + hood) / hood) : 0) - .02f * t;
            float a = v * kPi, c = std::cos(a), d = std::sin(a);
            float y = W * nose * std::copysign(std::pow(std::abs(c), .22f), c);
            return Vec3{x * (1 - .02f * (1 - d)), y, sill + (top - sill) * std::pow(std::max(0.f, d), .3f)};
        };
        s.patch(26, 20, paint, body, true);
        for (float e : kSides)
            s.patch(16, 1, black, [&](float u, float v) {
                Vec3 p = body(e > 0 ? 1 : 0, u);
                return lerp(p, Vec3{e * L, 0, .4f}, v);
            }, e < 0);
        float front = L - hood, rear = -L + boot;
        auto cabin = [&](float u, float v, float grow) {
            float x0 = lerpf(rear - .12f, rear + .34f, v), x1 = lerpf(front + .34f, front - .42f, v);
            return Vec3{lerpf(x0, x1, u), W * lerpf(.94f, .74f, v) + grow, lerpf(belt - .04f, h, v)};
        };
        for (float e : kSides) {
            s.as(glazing).patch(6, 1, glass, [&](float u, float v) { Vec3 p = cabin(u, v * .88f, 0); return Vec3{p.x, e * p.y, p.z}; }, e > 0);
            for (float u : {0.f, .36f, .7f, 1.f}) s.beam(Vec3{cabin(u, 0, 0).x, e * cabin(u, 0, .008f).y, belt - .03f}, Vec3{cabin(u, .95f, 0).x, e * cabin(u, .95f, .008f).y, h - .04f}, .07f, .05f, paint);
        }
        for (float e : {0.f, 1.f})
            s.as(glazing).patch(1, 1, glass, [&](float u, float v) { Vec3 p = cabin(e, v * .92f, 0); return Vec3{p.x, (2 * u - 1) * p.y, p.z}; }, e < .5f);
        s.patch(8, 8, paint, [&](float u, float v) {
            Vec3 p = cabin(u, 1, .03f);
            float y = 2 * v - 1;
            return Vec3{p.x, y * p.y, h + .05f * (1 - sq(y)) - .05f * sq(2 * u - 1)};
        });
        for (float x : {-L * .6f, L * .62f})
            for (float e : kSides) {
                s.tube({x, e * (W - .2f), .32f}, {x, e * (W + .012f), .32f}, .32f, rubber, 18);
                s.tube({x, e * (W - .02f), .32f}, {x, e * (W + .02f), .32f}, .2f, zinc, 12);
            }
        for (float e : kSides) {
            s.box({L - .07f, e * W * .66f, belt * .72f}, {.1f, .36f, .14f}, headlamp, .03f);
            s.box({-L + .05f, e * W * .68f, belt * .78f}, {.08f, .3f, .15f}, tail, .02f);
            s.box({front - .02f, e * (W + .08f), belt + .06f}, {.12f, .2f, .13f}, paint, .03f);
        }
        return proto(name, std::move(m));
    }
    uint32_t make_lorry() {
        Mesh m;
        Shop s{m, cars};
        Mat cab = finish("lorry_cab", {.3f, .02f, .015f}, .33f, .35f, 0, .6f);
        s.box({-1.2f, 0, 2.05f}, {6.2f, 2.4f, 2.45f}, white, .04f);
        s.box({-.6f, 0, .72f}, {7.6f, .9f, .2f}, black);
        s.box({2.95f, 0, 1.45f}, {1.75f, 2.2f, 1.7f}, cab, .14f);
        s.as(glazing).box({3.8f, 0, 1.75f}, {.06f, 1.85f, .72f}, glass, .03f);
        for (float e : kSides) {
            s.as(glazing).box({3.1f, e * 1.09f, 1.78f}, {.85f, .04f, .6f}, glass, .03f);
            for (float x : {2.7f, -2.6f}) s.tube({x, e * .8f, .46f}, {x, e * 1.13f, .46f}, .46f, rubber, 18);
            s.box({3.82f, e * .85f, .95f}, {.06f, .32f, .18f}, headlamp, .02f);
        }
        return proto("box_lorry", std::move(m));
    }

    void make_prototypes() {
        {
            Mesh m;
            Shop s{m, bench_part};
            for (int i = 0; i < 4; i++) s.box({0, -.2f + .13f * i, .45f}, {2.4f, .1f, .035f}, timber, .01f);
            for (int i = 0; i < 3; i++) s.box({0, .27f + .03f * i, .58f + .14f * i}, {2.4f, .035f, .11f}, timber, .01f);
            for (float x : {-1.f, 0.f, 1.f}) {
                s.box({x, 0, .22f}, {.06f, .42f, .44f}, zinc);
                s.beam({x, .24f, .4f}, {x, .35f, .95f}, .05f, .05f, zinc);
            }
            bench = proto("slatted_bench", std::move(m));
        }
        {
            // Overhead deck beam with service pipes and a luminaire.
            Mesh m;
            Shop s{m, house};
            s.box({0, 0, -.2f}, {.14f, 14.9f, .4f}, ceiling);
            s.box({0, 0, -.41f}, {.3f, 14.9f, .03f}, ceiling);
            for (float y : {-4.4f, 4.4f}) s.box({1.1f, y, -.1f}, {1.3f, .16f, .1f}, headlamp, .02f);
            frame = proto("deck_transverse", std::move(m));
        }
        {
            Mesh m;
            Shop s{m, house};
            s.box({0, 0, 1.55f}, {.62f, .3f, 3.1f}, white, .05f);
            for (float e : kSides) s.patch(8, 1, white, [&](float u, float v) {
                // Radiused gusset where the web meets the fascia.
                float a = u * kHalfPi;
                Vec3 arc{e * (.31f + .75f * (1 - std::cos(a))), .1f, 2.35f + .75f * std::sin(a)}, corner{e * .31f, .1f, 3.1f};
                return lerp(arc, corner, v);
            }, e > 0);
            column = proto("web_column", std::move(m));
        }
        fleet = {make_car("car_silver", {.33f, .345f, .36f}, 4.5f, 1.8f, 1.46f, 1.15f, .8f),
                 make_car("car_graphite", {.035f, .038f, .043f}, 4.7f, 1.86f, 1.68f, 1.05f, .25f),
                 make_car("car_white", {.58f, .585f, .57f}, 4.3f, 1.78f, 1.5f, 1.f, .3f),
                 make_car("car_red", {.27f, .012f, .012f}, 4.1f, 1.74f, 1.48f, .95f, .35f),
                 make_car("car_blue", {.018f, .06f, .15f}, 4.6f, 1.82f, 1.47f, 1.15f, .75f),
                 make_car("van_white", {.57f, .57f, .55f}, 5.4f, 1.96f, 2.3f, .75f, .06f), make_lorry()};
    }

    void build_hull(const Livery& c) {
        auto deck_z = [&](float) { return lines.depth; };
        shell(0, 1, [&](float) { return -lines.draft; }, [&](float) { return c.line; }, .3f, c, true);
        shell(0, 1, [&](float) { return c.line; }, [&](float) { return lines.depth + .1f; }, .2f, c);
        deck_plate(0, 1, deck_z, .02f, {.05f, .058f, .056f, .07f}, .35f);
        // Heavy steel belting takes the berth dolphins.
        auto s = fit(hull);
        for (float end : {1.f, -1.f}) {
            auto path = girdle(.5f, [&](float) { return lines.depth - .22f; }, .06f, 60);
            for (auto& p : path) p.x *= end, p.y *= end;
            s.hose(path, .2f, black, 10);
            for (auto& p : path) p.z -= .82f;
            s.hose(path, .1f, accent, 8);
        }
    }

    void build_car_deck() {
        float z = lines.depth;
        auto s = fit(house);
        // Side casings are solid to waist height, then open between web columns.
        for (float side : kSides) {
            float y = side * 7.6f;
            for (float e : {1.f, -1.f}) s.box({e * 15.15f, y, z + .62f}, {30.3f, .3f, 1.24f}, white, .02f);
            s.box({0, y, z + 1.26f}, {60.6f, .42f, .08f}, accent, .02f);
            for (int i = 0; i <= 14; i++) put(column, at({-30.1f + 4.3f * i, y, z + 1.25f}));
            s.box({0, y, upper - .62f}, {61.6f, .34f, .92f}, white, .02f);
            s.box({0, y + side * .18f, upper - .98f}, {61.6f, .03f, .16f}, accent);
            std::string line = params.get_string("line_name", "ARDEN CROSSINGS");
            write_text(s, line, .5f, .085f, accent, [&](Vec2 p) {
                return Vec3{-side * (p.x - .5f * text_width(line, .5f)), y + side * .185f, upper - .8f + p.y};
            });
            std::string name = params.get_string("ship_name", "ISLE OF ARDEN");
            for (float x : {-21.5f, 21.5f})
                write_text(s, name, .7f, .12f, accent, [&](Vec2 p) {
                    return Vec3{x - side * (p.x - .5f * text_width(name, .7f)), y + side * .16f, z + .3f + p.y};
                });
            for (float x : {-10.8f, -2.2f, 10.7f}) put(lifebuoy, on_wall(side > 0 ? Port : Starboard, {x, y + side * .16f, z + .7f}));
            // Inner shelf and pipe run make the opening read as a structure with depth.
            for (float pz : {upper - 1.25f, upper - 1.45f}) s.tube({-30.f, side * 7.25f, pz}, {30.f, side * 7.25f, pz}, .06f, pz > upper - 1.3f ? orange : zinc, 7);
        }
        // Midline casing holds stairs, uptakes and lockers.
        for (float e : {1.f, -1.f}) s.box({e * 9.5f, 0, (z + upper) * .5f}, {9.f, 1.9f, upper - z - .1f}, white, .1f);
        for (float x : {-12.8f, -6.4f, 6.4f, 12.8f})
            for (int face : {Port, Starboard}) put(door, on_wall(face, {x, face == Port ? .95f : -.95f, z}));
        for (int i = 0; i < 16; i++) put(frame, at({-31.f + 4.13f * i, 0, upper - .17f}));
        auto d = fit(deck);
        for (float y : {-6.7f, -4.f, -1.32f, 1.32f, 4.f, 6.7f})
            for (int i = 0; i < 26; i++) {
                bool solid = std::abs(y) < 2 || std::abs(y) > 5;
                d.box({-31.2f + 2.5f * i, y, z + .008f - .0008f * sq(y)}, {solid ? 2.5f : 1.35f, .15f, .016f}, solid ? stripe : yellow);
            }
        float load = saturate(params.get_float("load", .85f));
        for (int lane = 0; lane < 4; lane++) {
            float y = (lane - 1.5f) * 2.7f + (lane < 2 ? -.02f : .02f);
            Rng rng(seed.child("lane", lane));
            float x = -30.4f + rng.range(0.f, .8f);
            while (x < 28.6f) {
                bool lorry = rng.chance(.12f);
                int kind = lorry ? 6 : rng.range_int(0, 5);
                float len = lorry ? 8.2f : kind == 5 ? 5.4f : 4.6f;
                if (x + len > 31) break;
                float gap = rng.range(.55f, 1.3f), dy = rng.range(-.12f, .12f), skew = rng.range(-.015f, .015f);
                float tint = rng.range(.8f, 1.15f);
                bool full = rng.chance(load);
                if (full) put(fleet[kind], at({x + len * .5f, y + dy, z - .0008f * sq(y)}) * yaw(skew), Vec3(tint), tint);
                x += len + gap;
            }
        }
    }

    // Stiffened plate ramp raised for sea, hinged on the car deck threshold.
    void build_ramps() {
        float z = lines.depth;
        for (float e : {1.f, -1.f}) {
            auto s = fit(ramp).local((e > 0 ? Mat4{} : yaw(kPi)) * at({ramp_x, 0, z + .2f}) * Mat4::rotation_y(-deg_to_rad(38)));
            s.box({3.f, 0, 0}, {6.f, 8.6f, .14f}, tread, .02f);
            s.box({6.5f, 0, .1f}, {1.1f, 8.3f, .08f}, tread, .02f);
            for (int i = 0; i < 9; i++) s.box({3.f, -4.1f + 1.025f * i, -.3f}, {5.9f, .1f, .5f}, accent);
            for (float x : {.4f, 1.9f, 3.4f, 4.9f, 5.95f}) s.box({x, 0, -.3f}, {.1f, 8.4f, .46f}, accent);
            for (int i = 0; i < 18; i++) s.box({.35f + .32f * i, 0, .085f}, {.05f, 8.2f, .035f}, black);
            for (float k : kSides) {
                s.box({3.f, k * 4.26f, .28f}, {6.f, .1f, .56f}, yellow, .02f);
                s.tube({0, k * 3.9f, -.05f}, {0, k * 4.6f, -.05f}, .22f, grey, 12);
            }
            auto w = fit(ramp).local(e > 0 ? Mat4{} : yaw(kPi));
            float c = std::cos(deg_to_rad(38)), d = std::sin(deg_to_rad(38));
            for (float k : kSides) {
                Vec3 tip{ramp_x + 5.2f * c, k * 4.5f, z + .2f + 5.2f * d}, head{ramp_x - 2.f, k * 4.9f, upper + .9f};
                w.tube(head, tip, .035f, black, 6);
                w.tube({ramp_x - .3f, k * 4.9f, z + .5f}, lerp(Vec3{ramp_x, k * 4.6f, z + .2f}, tip, .55f), .13f, grey, 10);
                w.tube(lerp(Vec3{ramp_x - .3f, k * 4.9f, z + .5f}, lerp(Vec3{ramp_x, k * 4.6f, z + .2f}, tip, .55f), .5f), lerp(Vec3{ramp_x, k * 4.6f, z + .2f}, tip, .62f), .07f, zinc, 8);
                // Portal post carrying the hoist sheave.
                w.box({ramp_x - 2.2f, k * 5.1f, (z + upper + 1.2f) * .5f}, {.7f, .55f, upper + 1.2f - z}, white, .05f);
                w.tube({ramp_x - 2.f, k * 4.9f - .15f, upper + .9f}, {ramp_x - 2.f, k * 4.9f + .15f, upper + .9f}, .4f, black, 14);
                w.beam({ramp_x - 3.4f, k * 7.4f, z + .62f}, {ramp_x + .9f, k * 5.4f, z + .62f}, .14f, 1.2f, white);
            }
            w.box({ramp_x - 2.2f, 0, upper + .75f}, {.6f, 10.2f, .7f}, white, .05f);
            for (float y : {-1.2f, 1.2f}) w.box({ramp_x - 1.86f, y, upper + .78f}, {.08f, .5f, .3f}, y < 0 ? port_light : headlamp, .03f);
        }
    }

    void build_passenger_decks() {
        auto s = fit(house);
        auto plan = rounded(32.2f, 7.9f, 4.4f, 9);
        s.prism(plan, upper - .16f, upper, white);
        fit(deck).slab(plan, upper + .012f, -.1f, deck_blue);
        // Salon: continuous dark glazing between a dado and a deep eyebrow.
        auto room = rounded(salon, 6.05f, 2.6f, 8);
        s.band(room, upper, upper + .82f, 0, 0, white);
        fit(glazing).band(room, upper + .82f, upper + 2.12f, -.06f, -.06f, glass);
        s.band(room, upper + 2.12f, upper + 2.8f, 0, 0, white);
        s.band(room, upper + .8f, upper + .86f, .05f, .05f, accent);
        for (float z : {.82f, 2.12f}) s.slab(room, upper + z, 0, white, z > 1);
        for (size_t i = 0; i < room.size(); i++) {
            Vec2 a = room[i], b = room[(i + 1) % room.size()], d = (b - a) / length(b - a), n{d.y, -d.x};
            int count = std::max(1, int(length(b - a) / 1.7f));
            for (int k = 0; k < count; k++) {
                Vec2 p = a + (b - a) * (float(k) / count) - n * .02f;
                s.local(at({p.x, p.y, upper + 1.47f}) * yaw(std::atan2(d.y, d.x))).box({}, {k % 4 ? .07f : .24f, .1f, 1.32f}, white);
            }
        }
        for (int face : {Port, Starboard})
            for (float x : {-20.f, -7.f, 7.f, 20.f}) put(door, on_wall(face, {x, face == Port ? 6.05f : -6.05f, upper}));
        auto roof = rounded(salon + 1.6f, 7.7f, 3.4f, 9);
        s.prism(roof, sun - .14f, sun, white);
        fit(deck).slab(roof, sun + .012f, -.12f, deck_blue);
        for (int i = 0; i < 12; i++)
            for (float e : kSides) s.tube({-23.1f + 4.2f * i, e * 7.45f, upper}, {-23.1f + 4.2f * i, e * 7.45f, sun - .1f}, .06f, white, 8);
        auto loop = [&](const std::vector<Vec2>& ring, float z) {
            std::vector<Vec3> path;
            for (size_t i = 0; i <= ring.size(); i++) {
                Vec2 p = Shop::offset(ring, i % ring.size(), -.12f);
                path.push_back({p.x, p.y, z});
            }
            rail(path);
        };
        loop(plan, upper);
        loop(roof, sun);
        // Benches: outward along the promenade, in ranks on the end decks and the sun deck.
        for (int i = 0; i < 9; i++)
            for (float e : kSides) put(bench, at({-20.4f + 5.1f * i + (i > 4 ? .3f : -.3f), e * 6.42f, upper}) * yaw(e > 0 ? kPi : 0) * Mat4::scale({1, .8f, 1}));
        for (float e : kSides)
            for (int row = 0; row < 3; row++)
                for (float y : {-3.9f, -1.3f, 1.3f, 3.9f}) put(bench, at({e * (26.6f + 1.25f * row), y, upper}) * yaw(e * kHalfPi));
        for (float e : kSides)
            for (int row = 0; row < 4; row++)
                for (float y : {-1.35f, 1.35f, 4.f, -4.f}) put(bench, at({e * (8.4f + 1.35f * row), y, sun}) * yaw(e * kHalfPi));
    }

    void pilot_house(float e) {
        // Raised octagonal wheelhouse facing its own end of the vessel.
        Mat4 f = (e > 0 ? Mat4{} : yaw(kPi)) * at({20.6f, 0, 0});
        auto s = fit(house).local(f);
        std::vector<Vec2> base{{-2.4f, -2.9f}, {1.5f, -2.9f}, {2.5f, -1.6f}, {2.5f, 1.6f}, {1.5f, 2.9f}, {-2.4f, 2.9f}};
        float z = sun + 1.35f;
        s.prism(base, sun, z, white);
        s.band(base, z - .1f, z + .02f, .1f, .1f, accent);
        s.band(base, z, z + .92f, 0, 0, white);
        s.as(glazing).band(base, z + .92f, z + 2.02f, -.04f, .17f, glass);
        s.band(base, z + 2.02f, z + 2.36f, .26f, .3f, white);
        s.slab(base, z + 2.02f, .26f, white, true);
        s.prism(base, z + 2.36f, z + 2.46f, white, .55f);
        s.as(deck).slab(base, z + 2.47f, .45f, deck_blue);
        for (size_t i = 0; i < base.size(); i++) {
            Vec2 a = base[i], b = base[(i + 1) % base.size()], d = (b - a) / length(b - a), n{d.y, -d.x};
            int count = std::max(1, int(length(b - a) / 1.1f));
            for (int k = 0; k <= count; k++) {
                Vec2 p = a + (b - a) * (float(k) / count), lo = p - n * .02f, hi = p + n * .2f;
                s.beam({lo.x, lo.y, z + .9f}, {hi.x, hi.y, z + 2.05f}, .08f, .07f, white);
            }
        }
        for (float side : kSides) {
            s.box({.6f, side * 4.1f, z - .04f}, {2.2f, 2.5f, .12f}, white, .02f);
            for (float x : {-.5f, 1.7f}) s.box({x, side * 4.1f, z + .52f}, {.06f, 2.5f, 1.1f}, white, .01f);
            s.box({.6f, side * 5.35f, z + .52f}, {2.2f, .06f, 1.1f}, white, .01f);
            s.tube({.6f, side * 5.1f, sun}, {.6f, side * 5.1f, z - .1f}, .07f, white, 8);
            s.as(rigging).box({1.75f, side * 5.1f, z + .8f}, {.2f, .3f, .3f}, (side * e > 0) ? port_light : starboard_light, .02f);
        }
        Vec3 top = f.transform_point({-.6f, 0, z + 2.5f});
        radar(top + Z * .9f, 2.6f, e * .7f);
        fit(rigging).drum(top, .1f, .08f, .95f, white, 8);
        for (float y : {-2.4f, 2.4f}) fit(rigging).tube(top + Y * y, top + Y * y + Z * 3.4f, .015f, white, 5);
        s.as(rigging).drum({1.2f, 1.9f, z + 2.48f}, .16f, .16f, .3f, white, 10);
        put(stair_flight, f * at({-3.8f, 1.8f, sun}) * Mat4::scale({.72f, 1, 1.35f / 2.7f}));
    }

    void build_upperworks() {
        pilot_house(1);
        pilot_house(-1);
        for (float side : kSides) {
            funnel({0, side * 3.5f, sun}, {3.3f, 2.1f, 5.4f}, 0, ochre, accent, {.55f, .7f});
            for (float x : {-13.2f, 13.2f}) {
                capsule_boat({x, side * 7.7f, sun + 1.75f}, side, 6.2f, white);
            }
            for (float x : {-4.9f, 4.9f, -6.9f, 6.9f}) put(raft, at({x, side * 6.6f, sun}));
        }
        signal_mast({0, 0, sun}, 9.2f, 2.f);
        satcom({-3.2f, 0, sun + .3f}, .55f);
        auto s = fit(gear);
        for (float x : {-15.4f, -5.2f, 5.2f, 15.4f}) {
            s.box({x, 0, sun + .5f}, {1.5f, 1.3f, 1.f}, white, .05f);
            for (int i = 0; i < 5; i++) s.box({x, 0, sun + .25f + .14f * i}, {1.54f, 1.f, .04f}, grey);
        }
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "roro_vehicle_ferry";
    out.category = "vehicle.maritime";
    Lines lines{.length = 75, .beam = 16, .draft = 3.6f, .depth = 2.35f, .sheer_fwd = 0, .sheer_aft = 0,
                .rake = 3.4f, .counter = 0, .entry_low = 19, .entry_high = 9.5f, .run = 20, .transom = .8f, .bilge = 1.9f,
                .double_ended = true};
    RoroFerry ship(out, seed, env, params, lines);
    Vec3 paint{params.get_float("paint_r", .013f), params.get_float("paint_g", .06f), params.get_float("paint_b", .085f)};
    Vessel::Livery livery{{paint, .05f}, {.15f, .026f, .02f, .22f}, {.13f, .024f, .02f, .2f}, .5f};
    for (int face : {HullPort, HullStarboard}) ship.seed_streaks(face, -34, 34, 2.4f, 2.6f, 2.4f, .7f);
    ship.make_prototypes();
    ship.build_hull(livery);
    ship.build_car_deck();
    ship.build_ramps();
    ship.build_passenger_decks();
    ship.build_upperworks();
    ship.launch(1.5f * lines.length, 6, 2650);
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("roro_vehicle_ferry", "vehicle.maritime",
                    "75 m double-ended vehicle ferry with open car deck, raised ramps and twin funnels", generate_asset)
