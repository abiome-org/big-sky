#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
using Path = std::vector<Vec3>;
using Outline = std::vector<Vec2>;
constexpr Vec3 X{1, 0, 0};
constexpr Vec3 Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

Mat4 at(Vec3 p) {
    return Mat4::translation(p);
}
Vec3 polar(float a, float r, float y = 0) {
    return {r * std::cos(a), y, r * std::sin(a)};
}
float bell(float x) {
    return std::exp(-x * x);
}

// Triangle soup that is welded once its crease normals are known.
struct Soup {
    Path p;
    std::vector<uint32_t> i;
    void tri(Vec3 a, Vec3 b, Vec3 c) {
        uint32_t n = p.size();
        p.insert(p.end(), {a, b, c});
        i.insert(i.end(), {n, n + 1, n + 2});
    }
    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        tri(a, b, c);
        tri(a, c, d);
    }
    // Closed solids are oriented by their signed volume, so callers may list
    // sections in either direction.
    Mesh weld(Mat mat, PartId part, float crease, bool solid = true) const {
        double volume = 0;
        for (size_t k = 0; k < i.size(); k += 3)
            volume += dot(p[i[k]] - p[0], cross(p[i[k + 1]] - p[0], p[i[k + 2]] - p[0]));
        bool flip = solid && volume < 0;
        std::unordered_map<uint64_t, std::vector<uint32_t>> cells;
        auto key = [](Vec3 q) {
            uint64_t h = 0;
            for (int a = 0; a < 3; a++) h = splitmix64(h ^ uint64_t(int64_t(std::lround(q[a] * 20000.f))));
            return h;
        };
        Path face(i.size() / 3);
        for (size_t k = 0; k < i.size(); k += 3) {
            face[k / 3] = cross(p[i[k + 1]] - p[i[k]], p[i[k + 2]] - p[i[k]]) * (flip ? -1.f : 1.f);
            for (int c = 0; c < 3; c++) cells[key(p[i[k + c]])].push_back(k + c);
        }
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        m.indices.resize(i.size());
        std::unordered_map<uint64_t, std::vector<uint32_t>> welded;
        for (size_t k = 0; k < i.size(); k++) {
            Vec3 q = p[i[k]], own = normalize(face[k / 3]), n = face[k / 3];
            uint64_t cell = key(q);
            for (uint32_t o : cells[cell])
                if (o / 3 != k / 3 && dot(normalize(face[o / 3]), own) > crease) n += face[o / 3];
            n = normalize(n);
            auto& bucket = welded[cell];
            auto it = std::find_if(bucket.begin(), bucket.end(),
                                   [&](uint32_t v) { return dot(m.normals[v], n) > .9995f; });
            if (it == bucket.end()) {
                bucket.push_back(m.positions.size());
                m.positions.push_back(q);
                m.normals.push_back(n);
                it = bucket.end() - 1;
            }
            m.indices[k] = *it;
        }
        if (flip)
            for (size_t k = 0; k < i.size(); k += 3) std::swap(m.indices[k + 1], m.indices[k + 2]);
        geom_ops::compute_tangents(m);
        return m;
    }
};

float turn(Vec2 a, Vec2 b, Vec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}
std::vector<std::array<int, 3>> earclip(const Outline& q) {
    std::vector<int> ring(q.size());
    for (size_t k = 0; k < q.size(); k++) ring[k] = k;
    std::vector<std::array<int, 3>> out;
    while (ring.size() > 3) {
        size_t n = ring.size(), best = n;
        float shape = -1;
        for (size_t k = 0; k < n; k++) {
            Vec2 a = q[ring[(k + n - 1) % n]], b = q[ring[k]], c = q[ring[(k + 1) % n]];
            float area = turn(a, b, c);
            if (area <= 0) continue;
            bool clear = std::none_of(ring.begin(), ring.end(), [&](int v) {
                Vec2 p = q[v];
                return turn(a, b, p) > 0 && turn(b, c, p) > 0 && turn(c, a, p) > 0;
            });
            float score = area / (dot(c - a, c - a) + 1e-9f);
            // Symmetric outlines tie; the margin keeps the choice independent of rounding.
            if (clear && score > shape + 1e-4f) {
                shape = score;
                best = k;
            }
        }
        if (best == n) best = 0;
        out.push_back({ring[(best + n - 1) % n], ring[best], ring[(best + 1) % n]});
        ring.erase(ring.begin() + best);
    }
    out.push_back({ring[0], ring[1], ring[2]});
    return out;
}
// Round every corner whose legs leave room for the radius.
Outline fillet(const Outline& q, float r, int steps = 4) {
    Outline out;
    size_t n = q.size();
    for (size_t k = 0; k < n; k++) {
        Vec2 a = q[(k + n - 1) % n] - q[k], b = q[(k + 1) % n] - q[k];
        float la = length(a), lb = length(b), s = std::min({r, .45f * la, .45f * lb});
        Vec2 p = q[k] + a * (s / la), c = q[k] + b * (s / lb);
        for (int j = 0; j <= steps; j++) {
            float t = float(j) / steps, u = 1 - t;
            out.push_back(p * (u * u) + q[k] * (2 * u * t) + c * (t * t));
        }
    }
    return out;
}

struct Kit {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Kit local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Kit as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh& m, Mat4 xf = {}) const { geom_ops::append_mesh(mesh, m, frame * xf); }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .008f) const {
        add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), at(p));
    }
    void cone(Vec3 p, Vec3 q, float r0, float r1, Mat mat, int n = 14) const {
        auto b = Basis::from_normal(q - p);
        add(geom_ops::make_cylinder(r0, r1, length(q - p), n, 1, mat, part),
            Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 14) const { cone(p, q, r, r, mat, n); }
    // A rectangular bar between two points, with its height held near vertical.
    void bar(Vec3 p, Vec3 q, float width, float height, Mat mat, float bevel = .006f) const {
        Vec3 d = normalize(q - p), side = std::abs(d.z) > .98f ? Y : normalize(cross(Z, d));
        add(geom_ops::make_beveled_box({length(q - p) * .5f, width * .5f, height * .5f}, bevel, mat, part),
            Mat4::from_basis(d, side, cross(d, side), (p + q) * .5f));
    }
    // Flame-cut plate: an arbitrary outline between two depths. The arrises
    // are chamfered so that edges catch light.
    template <class F>
    void plate(Outline q, float w0, float w1, Mat mat, float bevel, F place, float crease = .8f) const {
        float area = 0;
        size_t n = q.size();
        for (size_t k = 0; k < n; k++) area += turn({}, q[k], q[(k + 1) % n]);
        if (area < 0) std::reverse(q.begin(), q.end());
        Outline inner(n);
        for (size_t k = 0; k < n; k++) {
            Vec2 a = q[k] - q[(k + n - 1) % n], b = q[(k + 1) % n] - q[k];
            Vec2 na = Vec2{-a.y, a.x} / length(a), nb = Vec2{-b.y, b.x} / length(b);
            Vec2 miter = na + nb;
            inner[k] = q[k] + miter * (bevel / std::max(.35f, .5f * dot(miter, miter)));
        }
        float b = std::copysign(std::min(bevel, .45f * std::abs(w1 - w0)), w1 - w0);
        Soup s;
        for (auto t : earclip(inner)) {
            s.tri(place(inner[t[0]], w1), place(inner[t[1]], w1), place(inner[t[2]], w1));
            s.tri(place(inner[t[0]], w0), place(inner[t[2]], w0), place(inner[t[1]], w0));
        }
        for (size_t k = 0; k < n; k++) {
            size_t j = (k + 1) % n;
            s.quad(place(q[k], w0 + b), place(q[j], w0 + b), place(q[j], w1 - b), place(q[k], w1 - b));
            s.quad(place(q[k], w1 - b), place(q[j], w1 - b), place(inner[j], w1), place(inner[k], w1));
            s.quad(place(inner[k], w0), place(inner[j], w0), place(q[j], w0 + b), place(q[k], w0 + b));
        }
        add(s.weld(mat, part, crease));
    }
    void profile(const Outline& xz, float y0, float y1, Mat mat, float bevel = .008f) const {
        plate(xz, y0, y1, mat, bevel, [](Vec2 q, float w) { return Vec3{q.x, w, q.y}; });
    }
    void plan(const Outline& xy, float z0, float z1, Mat mat, float bevel = .008f) const {
        plate(xy, z0, z1, mat, bevel, [](Vec2 q, float w) { return Vec3{q.x, q.y, w}; });
    }
    void section(const Outline& yz, float x0, float x1, Mat mat, float bevel = .008f) const {
        plate(yz, x0, x1, mat, bevel, [](Vec2 q, float w) { return Vec3{w, q.x, q.y}; });
    }
    // Skin a sequence of matching convex sections.
    void loft(const std::vector<Path>& rings, Mat mat, float crease = .8f) const {
        Soup s;
        size_t n = rings[0].size();
        for (size_t k = 0; k + 1 < rings.size(); k++)
            for (size_t j = 0; j < n; j++)
                s.quad(rings[k][j], rings[k][(j + 1) % n], rings[k + 1][(j + 1) % n], rings[k + 1][j]);
        for (size_t j = 1; j + 1 < n; j++) {
            s.tri(rings.front()[0], rings.front()[j + 1], rings.front()[j]);
            s.tri(rings.back()[0], rings.back()[j], rings.back()[j + 1]);
        }
        add(s.weld(mat, part, crease));
    }
    // Revolve (axial, radius) pairs about local Y.
    void lathe(const Outline& q, Mat mat, int n = 64, float crease = .8f) const {
        Soup s;
        for (int j = 0; j < n; j++) {
            float a = kTwoPi * j / n, b = kTwoPi * (j + 1) / n;
            for (size_t k = 0; k + 1 < q.size(); k++) {
                Vec3 p0 = polar(a, q[k].y, q[k].x), p1 = polar(b, q[k].y, q[k].x);
                Vec3 p2 = polar(b, q[k + 1].y, q[k + 1].x), p3 = polar(a, q[k + 1].y, q[k + 1].x);
                if (q[k].y > 1e-5f) s.tri(p0, p2, p1);
                if (q[k + 1].y > 1e-5f) s.tri(p0, p3, p2);
            }
        }
        add(s.weld(mat, part, crease, false));
    }
    // Bent tube with mitre-free corners: handrails, hoses and conduit.
    void pipe(const Path& path, float r, Mat mat, float bend = .08f, int n = 8) const {
        Path c{path.front()};
        for (size_t k = 1; k + 1 < path.size(); k++) {
            Vec3 a = path[k - 1] - path[k], b = path[k + 1] - path[k];
            float la = length(a), lb = length(b), s = std::min({bend, .48f * la, .48f * lb});
            Vec3 p = path[k] + a * (s / la), q = path[k] + b * (s / lb);
            for (int j = 0; j <= 5; j++) {
                float t = j / 5.f, u = 1 - t;
                c.push_back(p * (u * u) + path[k] * (2 * u * t) + q * (t * t));
            }
        }
        c.push_back(path.back());
        Soup s;
        Path last;
        Vec3 axis = Basis::from_normal(c[1] - c[0]).tangent;
        for (size_t k = 0; k < c.size(); k++) {
            Vec3 d = normalize(c[std::min(k + 1, c.size() - 1)] - c[k ? k - 1 : 0]);
            axis = normalize(axis - d * dot(axis, d));
            Path ring;
            for (int j = 0; j < n; j++) {
                float a = kTwoPi * j / n;
                ring.push_back(c[k] + (axis * std::cos(a) + cross(d, axis) * std::sin(a)) * r);
            }
            for (int j = 0; j < n; j++) {
                int l = (j + 1) % n;
                if (k) s.quad(last[j], last[l], ring[l], ring[j]);
                if (!k) s.tri(c[0], ring[l], ring[j]);
                if (k + 1 == c.size()) s.tri(c[k], ring[j], ring[l]);
            }
            last = ring;
        }
        add(s.weld(mat, part, .55f));
    }
    void pane(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Mat mat) const {
        Soup s;
        s.quad(a, b, c, d);
        add(s.weld(mat, part, .8f, false));
    }
    // Hex heads on a bolt circle about an axis.
    void bolts(Vec3 center, Vec3 axis, float circle, int n, float r, Mat mat, float phase = 0) const {
        auto b = Basis::from_normal(axis);
        for (int k = 0; k < n; k++) {
            float a = kTwoPi * k / n + phase;
            Vec3 p = center + (b.tangent * std::cos(a) + b.bitangent * std::sin(a)) * circle;
            rod(p, p + b.normal * r * 1.15f, r, mat, 6);
        }
    }
    // Double-acting cylinder with gland, clevis eyes and cross pins along `pin`.
    void ram(Vec3 a, Vec3 b, float r, float stroke, Mat barrel, Mat chrome, Mat steel, Vec3 pin = Y) const {
        Vec3 d = normalize(b - a), g = lerp(a, b, stroke);
        rod(a + d * r * .8f, g, r, barrel, 20);
        rod(g - d * r * .7f, g + d * r * .12f, r * 1.13f, barrel, 20);
        rod(g, b - d * r * .6f, r * .56f, chrome, 18);
        for (Vec3 e : {a, b}) {
            rod(e - pin * r * .72f, e + pin * r * .72f, r * .95f, steel, 16);
            rod(e - pin * r * 1.2f, e + pin * r * 1.2f, r * .42f, steel, 10);
        }
        Vec3 out = normalize(cross(d, pin));
        if (out.z < 0) out = -out;
        for (float t : {.2f, .93f}) {
            Vec3 p = lerp(a, g, t) + out * r * .9f;
            rod(p, p + out * r * .4f, r * .2f, steel, 8);
        }
        rod(lerp(a, g, .2f) + out * r * 1.24f, lerp(a, g, .93f) + out * r * 1.24f, r * .11f, steel, 6);
    }
    // Welded guard: round bars laid across a bilinear opening.
    void screen(Vec3 a, Vec3 b, Vec3 c, Vec3 d, int across, int up, float r, Mat mat) const {
        Vec3 n = normalize(cross(b - a, d - a)) * r;
        for (int i = 1; i < across; i++) {
            float t = float(i) / across;
            rod(lerp(a, b, t) + n, lerp(d, c, t) + n, r, mat, 6);
        }
        for (int i = 1; i < up; i++) {
            float t = float(i) / up;
            rod(lerp(a, d, t) - n * .6f, lerp(b, c, t) - n * .6f, r, mat, 6);
        }
    }
    // Stencilled fleet numbers, drawn as thin strokes on a panel.
    void digits(const std::string& text, Vec3 origin, Vec3 right, Vec3 up, float h, Mat mat) const {
        static const std::vector<Outline> strokes[10]{
            {{{0, 0}, {.5, 0}, {.5, 1}, {0, 1}, {0, 0}}},
            {{{.1, .8}, {.3, 1}, {.3, 0}}},
            {{{0, 1}, {.5, 1}, {.5, .5}, {0, .5}, {0, 0}, {.5, 0}}},
            {{{0, 1}, {.5, 1}, {.5, 0}, {0, 0}}, {{.1, .5}, {.5, .5}}},
            {{{0, 1}, {0, .45}, {.5, .45}}, {{.4, .75}, {.4, 0}}},
            {{{.5, 1}, {0, 1}, {0, .55}, {.5, .55}, {.5, 0}, {0, 0}}},
            {{{.5, 1}, {0, 1}, {0, 0}, {.5, 0}, {.5, .5}, {0, .5}}},
            {{{0, 1}, {.5, 1}, {.15, 0}}},
            {{{0, 0}, {.5, 0}, {.5, 1}, {0, 1}, {0, 0}}, {{0, .5}, {.5, .5}}},
            {{{.5, .5}, {0, .5}, {0, 1}, {.5, 1}, {.5, 0}, {0, 0}}}};
        Vec3 n = cross(right, up);
        float pen = 0;
        for (char c : text) {
            if (c >= '0' && c <= '9')
                for (auto& line : strokes[c - '0'])
                    for (size_t k = 1; k < line.size(); k++) {
                        Vec2 a = line[k - 1], b = line[k], d = (b - a) / length(b - a);
                        Vec2 e = d * .065f, s = Vec2{-d.y, d.x} * .065f;
                        auto p = [&](Vec2 q) { return origin + (right * (q.x + pen) + up * q.y) * h + n * .003f; };
                        pane(p(a - e - s), p(b + e - s), p(b + e + s), p(a - e + s), mat);
                    }
            pen += .74f;
        }
    }
};

struct Soil {
    Vec3 rgb;
    float nir;
    float splash;  // e-folding height of thrown dirt, in metres
    float settle;  // Dust cover on upward faces
};

struct Machine {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Soil soil;
    float worn = saturate(.18f + .5f * env.weathering + .32f * env.age);
    float wet = saturate(env.moisture), burn = saturate(env.burn_severity);

    // Kits hold references into the mesh list, so it must never reallocate.
    Kit group(const char* name, PartId part) {
        asset.meshes.reserve(64);
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(B::DarkInterior));
        m.name = name;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.016f, .014f, .013f}, .9f * burn),
                                                     lerpf(nir, .03f, .9f * burn));
        m.weathering_tint = lerp(rgb, soil.rgb, .8f);
        m.roughness = rough;
        m.roughness_variation = .3f;
        m.moisture_darkening = .18f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .16f + .16f * worn;
        m.density_kg_m3 = metal > 0 ? 7850 : 1150;
        return asset.custom_materials.register_material(m);
    }
    // Two-pack enamel over steel, with the fine orange peel of a sprayed coat.
    Mat enamel(const char* name, Vec3 rgb, float nir) {
        rgb = lerp(rgb, Vec3(luminance(rgb)) * 1.08f, .1f * env.age);
        auto m = asset.custom_materials.get(finish(name, rgb, nir, .42f, 0, .5f - .28f * worn));
        m.name = std::string(name) + "_enamel";
        m.micro_detail = MicroDetailType::CorrugatedMetal;
        m.bump_scale = 420;
        m.bump_strength = .012f;
        m.density_kg_m3 = 7850;
        return asset.custom_materials.register_material(m);
    }
    Mat glazing(const char* name, float t) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.8f, .93f, .9f} * t * (1 - .8f * burn), .5f * t);
        return asset.custom_materials.register_material(m);
    }

    Mat rubber = finish("carbon_black_rubber", {.026f, .025f, .024f}, .042f, .84f);
    Mat black = finish("satin_black_paint", {.021f, .021f, .022f}, .035f, .5f, 0, .15f);
    Mat dark = finish("recess_shadow", {.007f, .007f, .007f}, .012f, .92f);
    Mat steel = finish("mill_steel", {.17f, .162f, .152f}, .21f, .52f, .55f);
    Mat bright = finish("abraded_steel", {.42f, .41f, .39f}, .46f, .36f, .85f);
    Mat chrome = finish("hard_chrome", {.62f, .63f, .65f}, .64f, .14f, .97f);
    Mat hose = finish("hydraulic_hose", {.016f, .016f, .017f}, .03f, .58f);
    Mat amber = finish("amber_lens", {.62f, .16f, .008f}, .4f, .2f, 0, .7f);
    Mat red = finish("red_lens", {.36f, .012f, .01f}, .33f, .2f, 0, .7f);
    Mat lamp = finish("lamp_reflector", {.66f, .68f, .7f}, .68f, .2f, .3f, .8f);

    // Bare plate worked bright by soil, with flash rust in the lee of scratches.
    Mat scoured(const char* name, Vec3 rgb, float nir, float metal) {
        auto m = asset.custom_materials.get(finish(name, rgb, nir, .46f, metal));
        m.name = std::string(name) + "_scoured";
        m.micro_detail = MicroDetailType::RustedMetal;
        m.bump_scale = 9;
        m.bump_strength = .03f;
        return asset.custom_materials.register_material(m);
    }
    // Split long edges until dirt masks have vertices to live on. The test uses
    // edge length only, so coincident edges of neighbouring plates split alike.
    void tessellate(Mesh& m, float edge) const {
        for (int pass = 0; pass < 9; pass++) {
            std::unordered_map<uint64_t, uint32_t> mids;
            std::vector<uint32_t> out;
            std::vector<MaterialId> mats;
            std::vector<PartId> parts;
            bool any = false;
            auto split = [&](uint32_t a, uint32_t b) -> int64_t {
                if (length(m.positions[a] - m.positions[b]) <= edge) return -1;
                any = true;
                uint64_t key = uint64_t(std::min(a, b)) << 32 | std::max(a, b);
                auto [it, fresh] = mids.try_emplace(key, uint32_t(m.positions.size()));
                if (fresh) {
                    m.positions.push_back((m.positions[a] + m.positions[b]) * .5f);
                    m.normals.push_back(normalize(m.normals[a] + m.normals[b]));
                    m.tangents.push_back(normalize(m.tangents[a] + m.tangents[b]));
                    m.uvs.push_back((m.uvs[a] + m.uvs[b]) * .5f);
                }
                return it->second;
            };
            for (size_t t = 0; t < m.indices.size(); t += 3) {
                uint32_t v[3]{m.indices[t], m.indices[t + 1], m.indices[t + 2]};
                Mat mat = m.face_materials[t / 3];
                PartId part = m.face_parts[t / 3];
                auto emit = [&](uint32_t a, uint32_t b, uint32_t c) {
                    out.insert(out.end(), {a, b, c});
                    mats.push_back(mat);
                    parts.push_back(part);
                };
                int64_t e[3]{split(v[0], v[1]), split(v[1], v[2]), split(v[2], v[0])};
                int count = (e[0] >= 0) + (e[1] >= 0) + (e[2] >= 0);
                if (count == 3) {
                    emit(v[0], e[0], e[2]);
                    emit(e[0], v[1], e[1]);
                    emit(e[2], e[1], v[2]);
                    emit(e[0], e[1], e[2]);
                } else if (count == 0) {
                    emit(v[0], v[1], v[2]);
                } else {
                    int k = 0;
                    while (count == 1 ? e[k] < 0 : e[(k + 2) % 3] >= 0) k++;
                    uint32_t a = v[k], b = v[(k + 1) % 3], c = v[(k + 2) % 3];
                    if (count == 1) {
                        emit(a, e[k], c);
                        emit(e[k], b, c);
                    } else {
                        uint32_t ab = e[k], bc = e[(k + 1) % 3];
                        emit(ab, b, bc);
                        emit(a, ab, bc);
                        emit(a, bc, c);
                    }
                }
            }
            m.indices = std::move(out);
            m.face_materials = std::move(mats);
            m.face_parts = std::move(parts);
            if (!any) break;
        }
        m.attrs.resize(m.positions.size());
    }

    // Bind an albedo to every vertex: base coat, thrown and settled soil, worn
    // arrises, rust weeping from them, and snow. `lift` is the height of the
    // mesh origin above ground for instanced parts.
    void grime(Mesh& m, float amount, float lift = 0) const {
        const auto& lib = asset.custom_materials;
        std::vector<Mat> own(m.positions.size());
        for (size_t t = 0; t < m.indices.size(); t++) own[m.indices[t]] = m.face_materials[t / 3];
        Vec3 shift = Rng(seed.child("grime")).unit_sphere() * 23;
        m.vertex_albedo.resize(m.positions.size());
        m.albedo_blend = 1;
        for (size_t v = 0; v < m.positions.size(); v++) {
            const auto& mat = lib.get(own[v]);
            Vec3 rgb = mat.reflectance.to_linear_srgb();
            float nir = mat.reflectance.nir_850nm();
            Vec3 p = m.positions[v], n = m.normals[v], q = p + shift;
            auto& a = m.attrs[v];
            float z = std::max(0.f, p.z + lift);
            a.height_above_ground = z;
            float broad = fbm(q * 1.3f, 3), fine = gradient_noise(q * 9), fleck = gradient_noise(q * 31);
            float streak = gradient_noise(q * Vec3{11, 11, .9f});
            float crevice = saturate(1.25f * (1 - a.ao));
            float up = smoothstep(.35f, .95f, n.z), wall = 1 - std::abs(n.z);
            float thrown = std::exp(-z / soil.splash) * (.95f + 1.1f * broad + .5f * fine);
            float settled = up * soil.settle * (.8f + .9f * broad + .5f * fine);
            float k = saturate(amount * worn * 1.35f *
                               (thrown + settled + .38f * crevice + .14f * wall * streak + .04f + .2f * broad));
            bool painted = mat.micro_detail == MicroDetailType::CorrugatedMetal;
            if (painted) {
                float arris = smoothstep(.12f, .6f, a.curvature);
                float chip = smoothstep(.28f, .5f, fleck + .62f * arris + .3f * fine - .42f + .3f * worn);
                rgb = lerp(rgb, {.105f, .062f, .042f}, .8f * chip * worn);
                nir = lerpf(nir, .15f, .8f * chip * worn);
                float weep = wall * smoothstep(.3f, .62f, streak + .25f * broad) * smoothstep(.3f, 1.f, worn);
                rgb = lerp(rgb, rgb * Vec3{.62f, .47f, .38f}, .5f * weep);
            }
            rgb = lerp(rgb, soil.rgb * (1 + .35f * fine) * (1 - .38f * wet), .9f * k);
            nir = lerpf(nir, soil.nir * (1 - .38f * wet), .9f * k);
            float snow = saturate(1.5f * env.snow_load * a.sky_exposure * smoothstep(.45f, .85f, n.z) +
                                  .6f * fine * env.snow_load - .1f);
            snow *= smoothstep(0, .06f, env.snow_load) * smoothstep(.3f, .7f, n.z);
            rgb = lerp(rgb, {.8f, .84f, .89f}, snow);
            nir = lerpf(nir, .72f, snow);
            m.vertex_albedo[v] = Vec4(clamp(rgb, 0, 1), saturate(nir));
            a.wear = .55f * k * (1 - snow);
            a.moisture = .5f * wet * k;
            a.color_jitter = clampf(a.color_jitter + .22f * broad, -1, 1);
        }
    }
    std::vector<uint32_t> stones(const char* tag, int count, Mat mat, PartId part, int detail = 2) {
        std::vector<uint32_t> ids;
        for (int k = 0; k < count; k++) {
            Seed s = seed.child(tag, k);
            Rng rng(s);
            RockOptions o;
            o.subdivisions = detail;
            o.fracture_planes = 13;
            o.fracture_strength = .46f;
            o.ridge_strength = .06f;
            o.flatten_bottom = .1f;
            o.material = mat;
            o.part = part;
            float ry = rng.range(.62f, .95f), rz = rng.range(.5f, .82f);
            Mesh rock = geom_ops::make_displaced_rock(s.child("shape"), {1, ry, rz}, o);
            // Broken faces are planar, so rebuild the normals with creases.
            Soup soup{rock.positions, rock.indices};
            Prototype p;
            p.name = tag;
            p.meshes.push_back(soup.weld(mat, part, .9f));
            p.meshes[0].attrs.resize(p.meshes[0].positions.size());
            ids.push_back(asset.add_prototype(std::move(p)));
        }
        return ids;
    }
    Mat4 tumble(Rng& rng, Vec3 p, float size, float tilt = kPi) const {
        float a = rng.uniform() * kTwoPi, b = rng.range(-tilt, tilt), c = rng.range(-tilt, tilt);
        return at(p) * Mat4::rotation_z(a) * Mat4::rotation_x(b) * Mat4::rotation_y(c) * Mat4::scale(size);
    }
    // Needles, twigs, chips and tufts across disturbed forest soil.
    template <class F, class G>
    void litter(PartId part, Vec2 center, float rx, float ry, F height, G bare) {
        CurveSet needles, twigs, green, dry;
        needles.material = mat_id(B::PonderosaNeedleDry);
        twigs.material = mat_id(B::PonderosaBarkOuter);
        twigs.type = CurveSet::CurveType::RoundBSpline;
        green.material = mat_id(B::LiveGrass);
        dry.material = mat_id(B::DryGrass);
        for (auto* c : {&needles, &twigs, &green, &dry}) c->part = part;
        auto spot = [&](Rng& rng) {
            float x = center.x + rng.range(-rx, rx), y = center.y + rng.range(-ry, ry);
            return Vec3{x, y, height(x, y)};
        };
        auto inside = [&](Vec3 p) {
            return std::pow(std::abs((p.x - center.x) / rx), 3.f) +
                       std::pow(std::abs((p.y - center.y) / ry), 3.f) <
                   .55f;
        };
        for (int i = 0; i < int(rx * ry * 1100); i++) {
            Rng rng(seed.child("needle", i));
            Vec3 p = spot(rng);
            if (!inside(p) || rng.uniform() < .85f * bare(p) + .35f * gradient_noise(p * 1.7f)) continue;
            float a = rng.uniform() * kTwoPi, len = rng.range(.06f, .15f), lift = rng.range(.002f, .022f);
            float tint = rng.range(-1.f, .7f);
            Vec3 d{std::cos(a), std::sin(a), 0}, q = p + d * len;
            q.z = height(q.x, q.y);
            needles.add_strand({p + Z * .003f, (p + q) * .5f + Z * lift, q + Z * .004f}, {.0011f, .001f, .0005f},
                               tint);
        }
        for (int i = 0; i < int(rx * ry * 16); i++) {
            Rng rng(seed.child("twig", i));
            Vec3 p = spot(rng);
            if (!inside(p)) continue;
            float a = rng.uniform() * kTwoPi, len = .12f + .6f * std::pow(rng.uniform(), 3.f);
            float bend = rng.range(-.25f, .25f), r = .0035f + .012f * len * rng.uniform();
            Vec3 d{std::cos(a), std::sin(a), 0}, side{-d.y, d.x, 0}, m = p + d * len * .5f + side * bend * len,
                                                                     q = p + d * len;
            m.z = height(m.x, m.y);
            q.z = height(q.x, q.y);
            twigs.add_strand({p + Z * r, m + Z * r * 1.6f, q + Z * r}, {r, r * .8f, r * .4f},
                             rng.range(-.5f, .8f));
        }
        float lush = std::exp(-std::pow((env.season - .4f) / .24f, 2.f));
        for (int i = 0; i < int(rx * ry * 9); i++) {
            Rng rng(seed.child("tuft", i));
            Vec3 p = spot(rng);
            if (!inside(p) || bare(p) > .25f || gradient_noise(p * .9f) < .02f) continue;
            float size = rng.range(.07f, .24f) * (1 - .6f * env.snow_load);
            int blades = rng.range_int(8, 20);
            for (int j = 0; j < blades; j++) {
                Vec2 o = rng.disk();
                float h = size * rng.range(.5f, 1.2f), w = rng.range(.001f, .0022f), tint = rng.range(-.8f, .8f);
                Vec3 b = p + Vec3{o.x, o.y, 0} * .035f, lean{o.x * h * .8f, o.y * h * .8f, 0};
                (rng.chance(.25f + .6f * lush) ? green : dry)
                    .add_strand({b - Z * .01f, b + lean * .3f + Z * h * .6f, b + lean + Z * h * .85f},
                                {w, w * .8f, .0002f}, tint);
            }
        }
        for (auto* c : {&needles, &twigs, &green, &dry})
            if (!c->empty()) asset.curves.push_back(std::move(*c));
    }
    // Bucked stem from butt to top: fissured bark, with the saw face showing
    // growth rings, a darker heart and radial drying checks.
    void stem(Seed key, Vec3 a, Vec3 b, float r0, float r1, Mat bark, Mat wood, PartId part) {
        Vec3 shift = Rng(key).unit_sphere() * 27;
        auto basis = Basis::from_normal(b - a);
        float len = length(b - a);
        constexpr int n = 60;
        int rows = std::max(6, int(len / .04f));
        // Furrows run with the grain and are bridged by short plates.
        auto furrow = [&](Vec3 q) {
            Vec3 w = q + Vec3(.16f * gradient_noise(q * 3 + shift));
            Vec2 cell = worley_noise(Vec3{w.x * 3.1f, w.y * 3.1f, w.z * 2.1f} + shift);
            return 1 - smoothstep(.02f, .42f, cell.y - cell.x);
        };
        auto radius = [&](float u, float t) {
            float ang = u * kTwoPi;
            Vec3 q{std::cos(ang), std::sin(ang), t * len};
            float fissure = furrow(q);
            return lerpf(r0, r1, t) * (1 + .05f * gradient_noise(q * 1.4f + shift) +
                                       .035f * gradient_noise(q * 6 + shift) - .075f * fissure);
        };
        auto point = [&](float u, float t, float scale) {
            float ang = u * kTwoPi, r = radius(u, t) * scale;
            Vec3 bow = basis.tangent * (.012f * len * std::sin(kPi * t));
            return a + basis.normal * (len * t) + bow + basis.tangent * (r * std::cos(ang)) +
                   basis.bitangent * (r * std::sin(ang));
        };
        Mesh m;
        m.name = "Bark";
        m.default_material = bark;
        m.default_part = part;
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= n; i++) {
                m.positions.push_back(point(float(i) / n, float(j) / rows, 1));
                m.uvs.push_back({float(i) / n, float(j) / rows * len});
                float ang = float(i) / n * kTwoPi;
                Vec3 q{std::cos(ang), std::sin(ang), float(j) / rows * len};
                float scuff = smoothstep(.2f, .5f, fbm(q * Vec3{1.5f, 1.5f, .8f} + shift, 3)) * .6f;
                Vec3 rgb = lerp({.17f, .1f, .06f}, {.042f, .028f, .02f}, .85f * furrow(q));
                rgb = lerp(rgb * (1 + .5f * gradient_noise(q * 7 + shift)), {.3f, .175f, .09f}, scuff);
                m.vertex_albedo.push_back(Vec4(rgb * (1 - .35f * wet), .21f + .16f * scuff));
                if (i == n || j == rows) continue;
                uint32_t v = j * (n + 1) + i, w = v + n + 1;
                m.indices.insert(m.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
            }
        geom_ops::compute_normals(m);
        for (int j = 0; j <= rows; j++) m.normals[j * (n + 1)] = m.normals[j * (n + 1) + n];
        geom_ops::compute_tangents(m);
        m.attrs.resize(m.positions.size());
        asset.meshes.push_back(std::move(m));
        Mesh c;
        c.name = "Saw face";
        c.default_material = wood;
        c.default_part = part;
        c.albedo_blend = 1;
        constexpr int rings = 24;
        for (float t : {0.f, 1.f}) {
            uint32_t base = c.positions.size();
            for (int j = 0; j <= rings; j++)
                for (int i = 0; i <= n; i++) {
                    float u = float(i) / n, k = float(j) / rings;
                    c.positions.push_back(point(u, t, k));
                    float ring = .5f + .5f * std::sin(k * 58 + 2 * gradient_noise(c.positions.back() * 9 + shift));
                    float check = smoothstep(.36f, .5f, gradient_noise(Vec3{u * 26, t, 0} + shift)) *
                                  smoothstep(1.f, .25f, k);
                    Vec3 rgb = lerp({.47f, .3f, .145f}, {.33f, .17f, .075f}, .75f * smoothstep(.62f, .45f, k));
                    rgb = rgb * (.8f + .26f * ring) * (1 - .5f * check);
                    if (j == rings) rgb = {.09f, .05f, .028f};
                    c.vertex_albedo.push_back(Vec4(rgb * (1 - .3f * wet), .5f * (1 - .25f * check)));
                    if (i == n || j == rings) continue;
                    uint32_t v = base + j * (n + 1) + i, w = v + n + 1;
                    if (t > 0)
                        c.indices.insert(c.indices.end(), {v, w + 1, v + 1, v, w, w + 1});
                    else
                        c.indices.insert(c.indices.end(), {v, v + 1, w + 1, v, w + 1, w});
                }
        }
        c.normals.resize(c.positions.size());
        for (size_t v = 0; v < c.normals.size(); v++)
            c.normals[v] = basis.normal * (v < c.normals.size() / 2 ? -1.f : 1.f);
        geom_ops::compute_tangents(c);
        c.attrs.resize(c.positions.size());
        asset.meshes.push_back(std::move(c));
    }
    // Trafficked ground under the machine. The rim dives under the terrain on
    // an irregular line, and shares its material so no seam shows.
    template <class F>
    void ground(PartId part, Vec2 center, float rx, float ry, float cell, Mat mat, F height) {
        Vec3 shift = Rng(seed.child("ground")).unit_sphere() * 19;
        int nx = int(2 * rx / cell), ny = int(2 * ry / cell);
        Mesh m;
        m.name = "Working surface";
        m.default_material = mat;
        m.default_part = part;
        auto point = [&](int i, int j) {
            float x = rx * (2.f * i / nx - 1), y = ry * (2.f * j / ny - 1);
            float d = std::pow(std::pow(std::abs(x / rx), 3.f) + std::pow(std::abs(y / ry), 3.f), 1 / 3.f);
            float rim = smoothstep(.5f, .99f, d + .16f * fbm(Vec3{x, y, 0} * 1.3f + shift, 4));
            return Vec3{x + center.x, y + center.y, lerpf(height(x + center.x, y + center.y), -.09f, rim)};
        };
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                m.positions.push_back(point(i, j));
                m.uvs.push_back({m.positions.back().x, m.positions.back().y});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                if ((i + j) % 2)
                    m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                else
                    m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        m.attrs.resize(m.positions.size());
        for (size_t v = 0; v < m.positions.size(); v++)
            m.attrs[v].color_jitter = gradient_noise(m.positions[v] * 2.37f + shift);
        asset.meshes.push_back(std::move(m));

        CutoutVolume pad;
        pad.center = {center.x, center.y, 0};
        pad.half_extents = {rx * .95f, ry * .95f, 1};
        pad.target_z = -.045f;
        pad.blend_width = 3;
        pad.surface_material = mat;
        asset.cutouts.push_back(pad);
        auto& hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat;
        hint.slope_deg = .5f;
        hint.relief_amplitude = .22f;
        hint.accent_radius = std::max(rx, ry) + std::abs(center.x);
    }
    // The terrain around the pad carries neutral attributes. Ease the baked ones
    // back to neutral so shading is continuous across the rim.
    void bake() {
        geom_ops::populate_surface_attrs(asset);
        for (auto& m : asset.meshes)
            if (m.name == "Working surface")
                for (auto& a : m.attrs) {
                    a.height_above_ground = 0;
                    a.curvature = 0;
                    a.sky_exposure = smoothstep(.1f, .8f, a.sky_exposure);
                    a.ao = smoothstep(0, .8f, a.ao);
                }
    }
};

// Tracked levelling feller-buncher in its travel pose. +X is the felling head;
// the undercarriage is centred behind the origin so the reach stays balanced.
struct FellerBuncher : Machine {
    static constexpr float cx = -1.3f, gauge = 1.29f, shoe = .6f;
    static constexpr float half = 1.86f, wheelR = .43f, axleZ = .485f;
    float level = clampf(params.get_float("level_deg", 0), -12, 12);

    PartId track = asset.register_part("Grouser track chain", "vehicle.track");
    PartId under = asset.register_part("High-clearance undercarriage", "vehicle.chassis");
    PartId house = asset.register_part("Upper house and engine enclosure", "vehicle.body");
    PartId cab = asset.register_part("ROPS/FOPS forestry cab", "vehicle.cab");
    PartId glass = asset.register_part("Polycarbonate glazing", "vehicle.glass");
    PartId boom = asset.register_part("Boom and stick", "vehicle.boom");
    PartId hydraulic = asset.register_part("Cylinders and hoses", "vehicle.hydraulics");
    PartId head = asset.register_part("Disc-saw felling head", "vehicle.implement");
    PartId light = asset.register_part("Work lamps", "vehicle.lamp");
    PartId timber = asset.register_part("Fresh stumps and slash", "vegetation.stump");
    PartId soilPart = asset.register_part("Disturbed forest floor", "ground.forest_floor");

    Vec3 coat() const {
        auto name = params.get_string("color", "yellow");
        if (name == "orange") return {.56f, .125f, .01f};
        if (name == "green") return {.035f, .14f, .045f};
        return {.66f, .27f, .005f};
    }
    Mat paint = enamel("forestry_yellow", coat(), .6f);
    Mat accent = enamel("charcoal_grey", {.045f, .046f, .048f}, .07f);
    Mat window = glazing("polycarbonate", .5f);
    Mat shoeSteel = scoured("polished_grouser", {.16f, .14f, .118f}, .19f, .5f);
    Mat sawSteel = finish("saw_disc", {.33f, .32f, .3f}, .37f, .34f, .8f);
    Mat bark = logBark(), wood = mat_id(B::PonderosaSapwood);

    Mat logBark() {
        auto m = asset.custom_materials.get(mat_id(B::PonderosaBarkOuter));
        m.name = "bucked_pine_bark";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_scale = 34;
        m.bump_strength = .32f;
        return asset.custom_materials.register_material(m);
    }

    // Position and heading around the track loop, measured at the pin line.
    Mat4 loop(float s) const {
        float arc = kPi * wheelR, straight = 2 * half, total = 2 * (arc + straight);
        s = s - total * std::floor(s / total);
        Vec3 p, d;
        if (s < straight) {
            p = {half - s, 0, axleZ - wheelR};
            d = -X;
        } else if (s < straight + arc) {
            float a = -kHalfPi - (s - straight) / wheelR;
            p = Vec3{-half, 0, axleZ} + polar(a, wheelR);
            d = {std::sin(a), 0, -std::cos(a)};
        } else if (s < 2 * straight + arc) {
            float t = s - straight - arc;
            p = {-half + t, 0,
                 axleZ + wheelR -
                     .035f * std::sin(kPi * t / straight) * std::abs(std::sin(1.5f * kPi * t / straight))};
            d = X;
        } else {
            float a = kHalfPi - (s - 2 * straight - arc) / wheelR;
            p = Vec3{half, 0, axleZ} + polar(a, wheelR);
            d = {std::sin(a), 0, -std::cos(a)};
        }
        Vec3 out = cross(d, Y);
        return Mat4::from_basis(d, Y, out, p + X * cx);
    }

    void tracks() {
        Prototype p;
        p.name = "Track shoe";
        auto& m = p.meshes.emplace_back();
        Kit k{m, track};
        constexpr int count = 54;
        float pitch = 2 * (kPi * wheelR + 2 * half) / count;
        // Single-bar forestry shoe: plate, tall grouser with cut corners, links.
        k.box({0, 0, .022f}, {pitch * .93f, shoe, .02f}, shoeSteel, .005f);
        k.section({{-shoe / 2, .03f},
                   {shoe / 2, .03f},
                   {shoe / 2 - .012f, .062f},
                   {shoe / 2 - .05f, .088f},
                   {-shoe / 2 + .05f, .088f},
                   {-shoe / 2 + .012f, .062f}},
                  -.016f, .016f, shoeSteel, .005f);
        k.box({pitch * .42f, 0, .03f}, {.016f, shoe, .028f}, shoeSteel, .004f);
        for (float s : sides) {
            k.profile(fillet({{-pitch * .56f, -.05f},
                              {pitch * .56f, -.05f},
                              {pitch * .56f, .0f},
                              {pitch * .3f, .014f},
                              {-pitch * .3f, .014f},
                              {-pitch * .56f, 0}},
                             .02f, 2),
                      s * .07f, s * .105f, steel, .004f);
            for (float x : {-.045f, .045f}) k.rod({x, s * .088f, .03f}, {x, s * .088f, .047f}, .013f, steel, 6);
        }
        k.rod({-pitch / 2, -.12f, -.022f}, {-pitch / 2, .12f, -.022f}, .02f, steel, 10);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        for (float s : sides)
            for (int i = 0; i < count; i++) {
                InstanceState st;
                Rng rng(seed.child("shoe", i + (s > 0 ? 100 : 0)));
                st.tint_scale = Vec3(rng.range(.84f, 1.12f));
                g.add(at(Y * s * gauge) * loop((i + (s > 0 ? .4f : 0)) * pitch), st);
            }
        asset.instances.push_back(std::move(g));
    }

    void undercarriage() {
        auto k = group("Undercarriage", under);
        for (float s : sides) {
            auto t = k.local(at({cx, s * gauge, 0}));
            // Track frame, its sloped debris shelf and the recoil guards.
            t.profile(fillet({{-1.5f, .3f},
                              {1.35f, .3f},
                              {1.55f, .42f},
                              {1.4f, .66f},
                              {.9f, .74f},
                              {-1.1f, .74f},
                              {-1.45f, .62f}},
                             .06f),
                      -.17f, .17f, paint, .02f);
            t.section({{s * .12f, .73f}, {s * .3f, .56f}, {s * .3f, .52f}, {s * .12f, .56f}}, -1.05f, .95f, accent,
                      .008f);
            for (int i = 0; i < 9; i++) {
                float x = lerpf(-1.42f, 1.42f, i / 8.f);
                auto w = t.local(at({x, 0, .205f}));
                w.lathe({{-.15f, 0},
                         {-.15f, .1f},
                         {-.115f, .125f},
                         {-.1f, .098f},
                         {.1f, .098f},
                         {.115f, .125f},
                         {.15f, .1f},
                         {.15f, 0}},
                        steel, 24);
            }
            for (float y : {-.16f, .16f})
                t.profile({{-1.42f, .3f}, {1.42f, .3f}, {1.34f, .19f}, {-1.34f, .19f}}, y - .012f, y + .012f,
                          accent, .004f);
            for (float x : {-.75f, .6f}) {
                t.box({x, 0, .78f}, {.09f, .1f, .12f}, accent, .01f);
                t.rod({x, -.11f, .838f}, {x, .11f, .838f}, .055f, steel, 18);
            }
            // Front idler with yoke, rear sprocket and planetary final drive.
            auto idler = t.local(at({half, 0, axleZ}));
            idler.lathe({{-.09f, 0}, {-.09f, .33f}, {-.06f, .385f}, {.06f, .385f}, {.09f, .33f}, {.09f, 0}}, steel,
                        40);
            for (float y : sides) {
                idler.rod(Y * y * .09f, Y * y * .16f, .1f, accent, 20);
                t.box({half - .24f, y * .14f, axleZ}, {.52f, .03f, .15f}, accent, .01f);
            }
            auto drive = t.local(at({-half, 0, axleZ}));
            Outline teeth;
            for (int i = 0; i < 23 * 4; i++) {
                float a = kTwoPi * i / 92, r = (i % 4 == 1 || i % 4 == 2) ? .405f : .36f;
                teeth.push_back({r * std::cos(a), r * std::sin(a)});
            }
            drive.profile(teeth, -.035f, .035f, steel, .006f);
            drive.lathe(
                {{-.24f, 0}, {-.24f, .26f}, {.12f, .27f}, {.19f, .25f}, {.225f, .2f}, {.25f, .19f}, {.26f, 0}},
                paint, 40);
            drive.bolts(Y * s * .13f, Y * s, .245f, 18, .011f, steel);
            t.profile(
                fillet({{-half - .2f, axleZ - .2f}, {-1.2f, .34f}, {-1.2f, .68f}, {-half - .2f, axleZ + .2f}},
                       .08f),
                -.14f, -.1f, accent, .01f);
            // Cross tubes hold the belly well clear of stumps.
            k.section(
                fillet(
                    {{0, .72f}, {s * .75f, .7f}, {s * 1.18f, .4f}, {s * 1.18f, .68f}, {s * .8f, 1.0f}, {0, 1.02f}},
                    .04f),
                cx - .95f, cx - .5f, paint, .03f);
            k.section(
                fillet(
                    {{0, .72f}, {s * .75f, .7f}, {s * 1.18f, .4f}, {s * 1.18f, .68f}, {s * .8f, 1.0f}, {0, 1.02f}},
                    .04f),
                cx + .45f, cx + .9f, paint, .03f);
            // Tilt cylinders of the levelling table.
            k.as(hydraulic).ram({cx - .75f, s * .78f, .92f}, {cx - .4f, s * .55f, 1.27f}, .075f, .58f, accent,
                                chrome, steel);
            k.as(hydraulic).ram({cx + .72f, s * .78f, .92f}, {cx + .4f, s * .55f, 1.27f}, .075f, .58f, accent,
                                chrome, steel);
        }
        k.box({cx, 0, .87f}, {1.9f, 1.3f, .3f}, paint, .05f);
        k.box({cx, 0, .71f}, {1.6f, 1.0f, .03f}, accent, .01f);
        k.rod({cx, 0, .98f}, {cx, 0, 1.12f}, .5f, accent, 48);
        k.rod({cx - .1f, -.45f, 1.1f}, {cx - .1f, .45f, 1.1f}, .13f, steel, 24);
    }

    void upper(Mat4 u) {
        auto k = group("Upper house", house).local(u);
        k.rod({0, 0, -.12f}, {0, 0, .02f}, .62f, steel, 56);
        k.bolts({0, 0, -.03f}, Z, .58f, 36, .013f, bright);
        Outline deck = fillet(
            {{-1.98f, -1.0f}, {-1.6f, -1.44f}, {1.7f, -1.44f}, {1.7f, 1.44f}, {-1.6f, 1.44f}, {-1.98f, 1.0f}},
            .12f);
        k.plan(deck, .02f, .2f, accent, .025f);
        // Cast counterweight closes the tail below the cooling package.
        k.plan(fillet({{-2.06f, -.95f},
                       {-1.66f, -1.46f},
                       {-1.25f, -1.46f},
                       {-1.25f, 1.46f},
                       {-1.66f, 1.46f},
                       {-2.06f, .95f}},
                      .16f),
               .2f, .78f, paint, .05f);
        // Engine enclosure with raked, chamfered shoulders.
        std::vector<Path> shell;
        for (Vec2 q : {Vec2{.78f, 0}, Vec2{1.38f, 0}, Vec2{1.58f, .16f}}) {
            float z = q.x, in = q.y;
            shell.push_back({{-2.0f + in, -.92f, z},
                             {-1.62f + in, -1.42f + in, z},
                             {.22f - in * .4f, -1.42f + in, z},
                             {.22f - in * .4f, 1.42f - in, z},
                             {-1.62f + in, 1.42f - in, z},
                             {-2.0f + in, .92f, z}});
        }
        k.loft(shell, paint, .92f);
        k.box({-.5f, 0, .5f}, {1.5f, 2.8f, .6f}, paint, .03f);
        for (float s : sides) {
            // Swing-out doors, louvre stacks, hinges and paddle latches.
            for (int d = 0; d < 2; d++) {
                float x = -1.12f + .88f * d;
                k.box({x, s * 1.43f, .82f}, {.82f, .035f, 1.02f}, paint, .014f);
                for (int i = 0; i < 8; i++)
                    k.local(at({x, s * 1.452f, .72f + .072f * i}) * Mat4::rotation_x(s * .65f))
                        .box({}, {.58f, .008f, .05f}, dark, .002f);
                k.box({x + .32f, s * 1.455f, .52f}, {.09f, .02f, .06f}, black, .006f);
                for (float z : {.45f, 1.2f})
                    k.rod({x - .41f, s * 1.45f, z - .05f}, {x - .41f, s * 1.45f, z + .05f}, .017f, steel, 10);
            }
            // Limb risers sweep branches over the roof.
            k.pipe({{.32f, s * 1.36f, .3f},
                    {.32f, s * 1.36f, 1.72f},
                    {-.1f, s * 1.28f, 1.9f},
                    {-1.55f, s * 1.1f, 1.78f},
                    {-1.92f, s * .8f, 1.38f}},
                   .032f, accent, .18f, 10);
            k.rod({-.75f, s * 1.18f, 1.55f}, {-.75f, s * 1.19f, 1.84f}, .025f, accent);
        }
        // Rear cooling screen behind a hinged slotted guard.
        k.box({-2.0f, 0, 1.08f}, {.04f, 1.66f, .52f}, dark, .004f);
        for (int i = 0; i < 24; i++)
            k.box({-2.03f, -.79f + 1.58f * i / 23, 1.08f}, {.03f, .02f, .54f}, accent, .004f);
        for (float z : {.82f, 1.08f, 1.34f}) k.box({-2.045f, 0, z}, {.03f, 1.74f, .045f}, accent, .006f);
        // Roof: fan shroud, muffler, intake bowl and grip-strip walkway.
        k.rod({-1.2f, .5f, 1.56f}, {-1.2f, .5f, 1.63f}, .46f, accent, 48);
        k.rod({-1.2f, .5f, 1.6f}, {-1.2f, .5f, 1.636f}, .42f, dark, 48);
        for (float r : {.12f, .2f, .28f, .36f, .43f})
            k.local(at({-1.2f, .5f, 1.645f}) * Mat4::rotation_x(kHalfPi))
                .lathe({{-.006f, r - .005f},
                        {-.006f, r + .005f},
                        {.006f, r + .005f},
                        {.006f, r - .005f},
                        {-.006f, r - .005f}},
                       accent, 40);
        for (int i = 0; i < 4; i++)
            k.local(at({-1.2f, .5f, 1.645f}) * Mat4::rotation_z(kPi * i / 4))
                .box({}, {.9f, .014f, .012f}, accent, 0);
        k.box({-1.15f, -.55f, 1.6f}, {1.2f, .8f, .05f}, paint, .015f);
        for (int i = 0; i < 9; i++) k.box({-1.62f + .118f * i, -.55f, 1.63f}, {.035f, .66f, .012f}, black, .003f);
        k.rod({-.18f, -1.0f, 1.5f}, {-.18f, -1.0f, 1.74f}, .1f, steel, 24);
        k.pipe({{-.18f, -1.0f, 1.7f}, {-.18f, -1.0f, 2.02f}, {-.36f, -1.0f, 2.12f}}, .062f, steel, .1f, 16);
        k.rod({-.2f, .95f, 1.55f}, {-.2f, .95f, 1.72f}, .06f, black, 18);
        k.local(at({-.2f, .95f, 1.8f}) * Mat4::rotation_x(kHalfPi))
            .lathe({{-.09f, .06f}, {-.08f, .13f}, {.05f, .13f}, {.09f, .07f}, {.1f, 0}}, black, 28);
        // Starboard fuel and hydraulic cabinet with steps cut in the skirt.
        k.profile(fillet({{.24f, .2f}, {1.68f, .2f}, {1.68f, .8f}, {1.36f, 1.18f}, {.24f, 1.18f}}, .07f), -1.42f,
                  -.78f, paint, .025f);
        k.box({.8f, -1.43f, .62f}, {.8f, .03f, .66f}, paint, .012f);
        k.rod({.55f, -1.1f, 1.17f}, {.55f, -1.1f, 1.25f}, .075f, black, 20);
        for (float z : {.42f, .68f}) k.box({1.45f, -1.44f, z}, {.24f, .05f, .05f}, black, .01f);
        k.digits("870", {-.08f, 1.449f, .38f}, -X, Z, .17f, black);
        k.digits("870", {-1.32f, -1.449f, .38f}, X, Z, .17f, black);
        // Port boarding step and grab rail.
        k.box({.95f, 1.54f, -.12f}, {.5f, .2f, .035f}, accent, .008f);
        for (float x : {.74f, 1.16f}) k.box({x, 1.52f, -.02f}, {.03f, .05f, .22f}, accent, .006f);
    }

    void cabin(Mat4 u) {
        auto k = group("Forestry cab", cab).local(u);
        auto g = k.as(glass);
        // Side elevation, front sill set back above the toe window.
        float y0 = .2f, y1 = 1.36f;
        Vec3 A{.36f, 0, .2f}, B1{1.62f, 0, .2f}, C{1.74f, 0, .78f}, D{1.52f, 0, 2.16f}, E{.36f, 0, 2.16f};
        auto on = [](Vec3 p, float y) { return Vec3{p.x, y, p.z}; };
        for (float y : {y0, y1}) {
            float in = y == y0 ? .05f : -.05f;
            Vec3 loopPts[]{A, B1, C, D, E, A};
            for (int i = 0; i < 5; i++)
                k.bar(on(loopPts[i], y + in), on(loopPts[i + 1], y + in), .1f, .1f, paint, .018f);
            k.bar({.36f, y + in, .92f}, {1.72f, y + in, .92f}, .08f, .09f, paint, .014f);
            k.bar({.92f, y + in, .92f}, {.92f, y + in, 2.12f}, .07f, .07f, paint, .012f);
            k.profile({{.38f, .22f}, {1.6f, .22f}, {1.7f, .78f}, {1.69f, .9f}, {.38f, .9f}}, y + in - .012f,
                      y + in + .012f, paint, .004f);
            float o = y == y0 ? -.012f : .012f;
            g.pane({.4f, y + in, .95f}, {1.68f, y + in, .95f}, {1.5f, y + in, 2.12f}, {.4f, y + in, 2.12f},
                   window);
            // Heavy side screen stands off the glazing.
            k.screen({.4f, y + o, .96f}, {.9f, y + o, .96f}, {.9f, y + o, 2.1f}, {.4f, y + o, 2.1f}, 9, 19, .0055f,
                     accent);
            k.screen({.96f, y + o, .96f}, {1.68f, y + o, .96f}, {1.5f, y + o, 2.1f}, {.96f, y + o, 2.1f}, 12, 19,
                     .0055f, accent);
        }
        for (Vec3 p : {B1, C, D, E}) k.bar(on(p, y0), on(p, y1), .1f, .1f, paint, .018f);
        g.pane({1.63f, y0 + .1f, .24f}, {1.63f, y1 - .1f, .24f}, {1.735f, y1 - .1f, .74f},
               {1.735f, y0 + .1f, .74f}, window);
        g.pane({1.73f, y0 + .1f, .82f}, {1.73f, y1 - .1f, .82f}, {1.525f, y1 - .1f, 2.12f},
               {1.525f, y0 + .1f, 2.12f}, window);
        g.pane({.36f, y0 + .1f, .95f}, {.36f, y1 - .1f, .95f}, {.36f, y1 - .1f, 2.1f}, {.36f, y0 + .1f, 2.1f},
               window);
        // Falling-object bars across the windscreen.
        for (int i = 0; i < 6; i++) {
            float y = lerpf(y0 + .16f, y1 - .16f, i / 5.f);
            k.bar({1.79f, y, .8f}, {1.575f, y, 2.16f}, .018f, .05f, accent, .005f);
        }
        for (float t : {.05f, .5f, .95f})
            k.bar(lerp({1.8f, y0, .8f}, {1.585f, y0, 2.16f}, t), lerp({1.8f, y1, .8f}, {1.585f, y1, 2.16f}, t),
                  .03f, .035f, accent, .005f);
        k.screen({1.665f, y0 + .08f, .24f}, {1.665f, y1 - .08f, .24f}, {1.77f, y1 - .08f, .74f},
                 {1.77f, y0 + .08f, .74f}, 12, 6, .006f, accent);
        k.screen({.33f, y1 - .08f, .96f}, {.33f, y0 + .08f, .96f}, {.33f, y0 + .08f, 2.1f},
                 {.33f, y1 - .08f, 2.1f}, 12, 13, .0055f, accent);
        // Overhanging armoured roof, brush visor and lamp bar.
        k.profile(fillet({{.22f, 2.17f}, {1.74f, 2.17f}, {1.82f, 2.21f}, {1.72f, 2.27f}, {.24f, 2.27f}}, .02f, 2),
                  y0 - .06f, y1 + .06f, paint, .02f);
        k.box({.72f, .78f, 2.285f}, {.6f, .7f, .05f}, accent, .02f);
        for (int i = 0; i < 4; i++) {
            float y = lerpf(y0 + .12f, y1 - .12f, i / 3.f);
            k.box({1.68f, y, 2.31f}, {.09f, .17f, .1f}, black, .015f);
            k.as(light).box({1.73f, y, 2.31f}, {.012f, .14f, .07f}, lamp, .004f);
        }
        // Handle, hinge knuckles and door edge on the port side.
        k.box({.55f, y1 + .02f, .72f}, {.15f, .035f, .05f}, black, .01f);
        for (float z : {.45f, 1.0f, 1.9f})
            k.rod({1.0f, y1 + .012f, z - .06f}, {1.0f, y1 + .012f, z + .06f}, .02f, steel, 10);
        k.pipe({{.3f, y1 + .02f, .5f}, {.3f, y1 + .09f, .56f}, {.3f, y1 + .09f, 1.5f}, {.3f, y1 + .02f, 1.56f}},
               .014f, black, .05f);
        // Suspension seat, armrest pods and monitor.
        k.box({.78f, .78f, .72f}, {.5f, .5f, .14f}, black, .05f);
        k.local(at({.55f, .78f, 1.08f}) * Mat4::rotation_y(-.12f)).box({}, {.13f, .48f, .7f}, black, .05f);
        k.box({.53f, .78f, 1.5f}, {.09f, .26f, .16f}, black, .035f);
        for (float s : sides) {
            k.box({.9f, .78f + s * .31f, .93f}, {.4f, .09f, .06f}, black, .02f);
            k.rod({1.08f, .78f + s * .31f, .95f}, {1.1f, .78f + s * .31f, 1.13f}, .022f, black, 12);
        }
        k.box({1.5f, .36f, 1.22f}, {.04f, .2f, .16f}, black, .012f);
        k.box({1.0f, .78f, .28f}, {1.1f, 1.0f, .06f}, black, 0);
    }

    void arms(Mat4 u) {
        // World-space pin positions of the travel pose.
        Vec3 foot = u.transform_point({.62f, -.36f, .72f}), elbow{1.62f, -.36f, 3.18f}, wrist{2.62f, -.36f, 1.52f};
        auto k = group("Boom and stick", boom);
        auto h = k.as(hydraulic);
        float y = foot.y;
        auto rib = [&](Vec3 a, Vec3 b, std::initializer_list<Vec3> stations, float width, Mat mat) {
            // Deep-web weldment: (along, below, above) at each station.
            Vec3 d = normalize(b - a), n = normalize(cross(d, Y));
            if (n.z < 0) n = -n;
            float len = length(b - a);
            Outline q;
            for (Vec3 s : stations) {
                Vec3 p = a + d * (len * s.x) + n * s.z;
                q.push_back({p.x, p.z});
            }
            for (auto it = std::rbegin(stations); it != std::rend(stations); ++it) {
                Vec3 p = a + d * (len * it->x) - n * it->y;
                q.push_back({p.x, p.z});
            }
            q = fillet(q, .05f, 3);
            k.profile(q, y - width / 2, y + width / 2, mat, .014f);
            for (float s : sides) {
                // Lapped doubler plate shows a weld step on each web.
                Outline in = q;
                Vec2 c;
                for (Vec2 p : q) c += p / float(q.size());
                for (Vec2& p : in) p = c + (p - c) * .8f;
                k.profile(in, y + s * width * .5f, y + s * (width * .5f + .012f), mat, .005f);
            }
        };
        rib(foot, elbow,
            {{-.06f, .1f, .1f}, {.06f, .15f, .15f}, {.4f, .27f, .22f}, {.75f, .2f, .22f}, {1.03f, .11f, .13f}},
            .4f, paint);
        rib(elbow, wrist,
            {{-.16f, .07f, .12f}, {.02f, .16f, .18f}, {.35f, .17f, .17f}, {.85f, .11f, .12f}, {1.05f, .09f, .09f}},
            .32f, paint);
        for (Vec3 p : {foot, elbow, wrist}) {
            k.rod(p - Y * .27f, p + Y * .27f, .115f, paint, 28);
            k.rod(p - Y * .3f, p + Y * .3f, .06f, steel, 18);
            for (float s : sides) k.bolts(p + Y * s * .27f, Y * s, .085f, 6, .01f, bright);
        }
        // Boom foot cheeks welded to the revolving frame.
        for (float s : sides) {
            auto f = group("Boom foot", house).local(u);
            f.profile(fillet({{.15f, .15f}, {1.45f, .15f}, {1.45f, .42f}, {.86f, .86f}, {.45f, .9f}}, .1f),
                      -.36f + s * .25f - .03f, -.36f + s * .25f + .03f, paint, .01f);
            h.ram(u.transform_point({1.42f, -.36f + s * .3f, .3f}),
                  lerp(foot, elbow, .5f) + Vec3{.12f, s * .3f, -.02f}, .085f, .55f, accent, chrome, steel);
        }
        Vec3 bd = normalize(elbow - foot), bn = normalize(cross(bd, Y));
        if (bn.z < 0) bn = -bn;
        h.ram(lerp(foot, elbow, .3f) + bn * .36f, elbow + Vec3{-.12f, 0, .3f}, .08f, .6f, accent, chrome, steel);
        for (float s : sides)
            k.profile({{elbow.x - .2f, elbow.z + .3f},
                       {elbow.x - .05f, elbow.z + .37f},
                       {elbow.x + .2f, elbow.z + .08f},
                       {elbow.x + .02f, elbow.z - .08f}},
                      y + s * .13f - .02f, y + s * .13f + .02f, paint, .006f);
        for (float s : sides)
            k.profile(
                {{lerp(foot, elbow, .3f).x + bn.x * .15f - .12f, lerp(foot, elbow, .3f).z + bn.z * .15f - .1f},
                 {lerp(foot, elbow, .3f).x + bn.x * .43f - .05f, lerp(foot, elbow, .3f).z + bn.z * .43f - .03f},
                 {lerp(foot, elbow, .3f).x + bn.x * .42f + .06f, lerp(foot, elbow, .3f).z + bn.z * .42f + .06f},
                 {lerp(foot, elbow, .3f).x + bn.x * .15f + .1f, lerp(foot, elbow, .3f).z + bn.z * .15f + .18f}},
                y + s * .13f - .018f, y + s * .13f + .018f, paint, .005f);
        Vec3 sd = normalize(wrist - elbow), sn = normalize(cross(sd, Y));
        if (sn.x < 0) sn = -sn;
        h.ram(elbow + sd * .38f + sn * .27f, wrist + Vec3{.12f, 0, .32f}, .07f, .62f, accent, chrome, steel);
        // Hose bundle clipped along the boom, looping at the elbow and wrist.
        for (int i = 0; i < 6; i++) {
            float dy = -.125f + .05f * i, sag = .012f * std::sin(i * 2.1f);
            Vec3 o = Y * (dy + .0f);
            Path run{foot + bn * .1f + o + Vec3{-.25f, 0, -.1f},
                     lerp(foot, elbow, .15f) + bn * .25f + o,
                     lerp(foot, elbow, .55f) + bn * (.255f + sag) + o,
                     lerp(foot, elbow, .85f) + bn * .27f + o,
                     elbow + Vec3{.1f, 0, .32f + .03f * (i % 3)} + o,
                     elbow + sd * .3f + sn * (.3f + .03f * (i % 2)) + o,
                     elbow + sd * 1.05f + sn * .21f + o,
                     wrist + sn * .28f - sd * .35f + o,
                     wrist + Vec3{.1f, 0, .5f} + o * .8f};
            h.pipe(run, .017f, hose, .2f, 7);
        }
        for (float t : {.42f, .7f}) k.box(lerp(foot, elbow, t) + bn * .25f, {.08f, .36f, .05f}, accent, .01f);
        k.as(light).box(lerp(foot, elbow, .72f) + Vec3{.1f, .26f, -.05f}, {.09f, .1f, .1f}, black, .015f);
        k.as(light).box(lerp(foot, elbow, .72f) + Vec3{.15f, .26f, -.05f}, {.012f, .08f, .08f}, lamp, .004f);
    }

    void saw() {
        constexpr float x = 3.05f, y = -.36f, z0 = .3f;
        auto k = group("Felling head", head).local(at({x, y, 0}));
        // Butt plate and disc housing: the throat opens forward.
        Outline shell;
        for (int i = 0; i <= 30; i++) {
            float a = lerpf(.72f, kTwoPi - .72f, i / 30.f);
            shell.push_back({.74f * std::cos(a), .74f * std::sin(a)});
        }
        shell.push_back({.3f, -.2f});
        shell.push_back({.1f, 0});
        shell.push_back({.3f, .2f});
        k.plan(shell, z0 + .05f, z0 + .1f, accent, .01f);
        k.plan(shell, z0 - .115f, z0 - .08f, accent, .01f);
        // Rolled skirt between the two plates.
        std::vector<Path> skirt;
        for (int i = 0; i <= 28; i++) {
            float a = lerpf(.8f, kTwoPi - .8f, i / 28.f), c = std::cos(a), s = std::sin(a);
            skirt.push_back({{.7f * c, .7f * s, z0 - .1f},
                             {.745f * c, .745f * s, z0 - .1f},
                             {.745f * c, .745f * s, z0 + .07f},
                             {.7f * c, .7f * s, z0 + .07f}});
        }
        k.loft(skirt, accent, .7f);
        for (float s : sides) {
            // Gathering horns funnel stems into the pocket.
            k.plan(fillet({{.3f, s * .5f},
                           {.62f, s * .52f},
                           {.86f, s * .42f},
                           {.8f, s * .56f},
                           {.45f, s * .76f},
                           {.1f, s * .76f}},
                          .04f),
                   z0 + .02f, z0 + .13f, accent, .015f);
        }
        k.rod({0, 0, z0 - .03f}, {0, 0, z0 - .005f}, .655f, sawSteel, 72);
        k.rod({0, 0, z0 - .06f}, {0, 0, z0 - .035f}, .2f, steel, 32);
        for (int i = 0; i < 18; i++) {
            auto t = k.local(Mat4::rotation_z(kTwoPi * i / 18 + .1f) * at({.665f, 0, z0 - .018f}));
            t.box({}, {.09f, .055f, .05f}, bright, .008f);
            t.rod({-.02f, 0, .02f}, {-.02f, 0, .033f}, .015f, steel, 6);
        }
        // Tower: folded spine with a concave pocket and stiffened flanks.
        k.plan(fillet({{-.5f, -.34f},
                       {-.18f, -.5f},
                       {.05f, -.5f},
                       {.05f, -.42f},
                       {-.12f, -.3f},
                       {-.2f, 0},
                       {-.12f, .3f},
                       {.05f, .42f},
                       {.05f, .5f},
                       {-.18f, .5f},
                       {-.5f, .34f}},
                      .05f, 3),
               z0 + .1f, 2.16f, paint, .02f);
        k.plan(fillet({{-.36f, -.3f},
                       {.02f, -.48f},
                       {.08f, -.42f},
                       {-.14f, -.28f},
                       {-.2f, 0},
                       {-.14f, .28f},
                       {.08f, .42f},
                       {.02f, .48f},
                       {-.36f, .3f}},
                      .04f, 3),
               2.16f, 2.58f, accent, .02f);
        for (float s : sides) {
            k.profile(fillet({{-.48f, z0 + .1f},
                              {.12f, z0 + .1f},
                              {.12f, .62f},
                              {-.05f, .86f},
                              {-.12f, 1.9f},
                              {-.3f, 2.3f},
                              {-.44f, 2.2f}},
                             .06f),
                      s * .5f, s * .53f, paint, .008f);
            k.profile({{.0f, 2.1f}, {.24f, 2.34f}, {.2f, 2.62f}, {.05f, 2.6f}, {-.08f, 2.3f}}, s * .41f, s * .47f,
                      accent, .01f);
            // Clamp and accumulator arms, each a pair of tapered hooks.
            for (int a = 0; a < 2; a++) {
                bool acc = a == 1;
                float z = acc ? 1.5f : .98f, open = acc ? .12f : -.1f;
                if (s > 0) z += .1f;
                Outline hook;
                constexpr int n = 14;
                for (int i = 0; i <= n; i++) {
                    float t = float(i) / n, ang = lerpf(2.35f, -.62f + open, t),
                          r = .47f + .05f * std::sin(kPi * t);
                    hook.push_back({.2f + r * std::cos(ang), s * (.12f + r * std::sin(ang))});
                }
                for (int i = n; i >= 0; i--) {
                    float t = float(i) / n, ang = lerpf(2.35f, -.62f + open, t),
                          r = .47f + .05f * std::sin(kPi * t) - lerpf(.2f, .055f, std::pow(t, .8f));
                    hook.push_back({.2f + r * std::cos(ang), s * (.12f + r * std::sin(ang))});
                }
                for (float dz : {0.f, .09f}) k.plan(hook, z + dz, z + dz + .042f, acc ? accent : paint, .007f);
                Vec3 pivot{-.12f, s * .45f, z};
                k.rod(pivot - Z * .06f, pivot + Z * .17f, .062f, steel, 20);
                k.rod(pivot - Z * .1f, pivot + Z * .21f, .035f, bright, 14);
                k.as(hydraulic).ram({-.56f, s * .2f, z + .05f}, {-.2f, s * .6f, z + .05f}, .045f, .56f, accent,
                                    chrome, steel, Z);
            }
        }
        // Renewable liner where stems slide down the pocket.
        k.plan({{-.11f, -.31f}, {-.2f, 0}, {-.11f, .31f}, {-.098f, .306f}, {-.186f, 0}, {-.098f, -.306f}},
               z0 + .12f, 1.96f, shoeSteel, .003f);
        // Saw motor, guarded hose entry and tilt bracket to the stick.
        k.rod({-.36f, 0, z0 + .1f}, {-.36f, 0, .72f}, .13f, steel, 24);
        k.section(fillet({{-.22f, 1.05f}, {.22f, 1.05f}, {.22f, 1.95f}, {-.22f, 1.95f}}, .06f), -.62f, -.42f,
                  paint, .02f);
        for (float s : sides)
            k.profile(
                fillet(
                    {{-.55f, 1.1f}, {-.55f, 1.95f}, {-.28f, 1.95f}, {-.2f, 1.72f}, {-.34f, 1.36f}, {-.5f, 1.32f}},
                    .05f),
                s * .2f, s * .25f, paint, .008f);
        for (int i = 0; i < 4; i++)
            k.as(hydraulic).pipe({{-.34f, -.09f + .06f * i, 2.0f},
                                  {-.45f, -.1f + .06f * i, 2.12f},
                                  {-.62f, -.1f + .06f * i, 1.7f},
                                  {-.56f, -.08f + .05f * i, .8f},
                                  {-.4f, -.06f + .04f * i, .72f}},
                                 .016f, hose, .12f, 7);
        // Shroud over the rear of the housing with diamond hazard flashes.
        k.section(fillet({{-.6f, z0 + .1f}, {.6f, z0 + .1f}, {.42f, .62f}, {-.42f, .62f}}, .04f), -.62f, -.36f,
                  paint, .02f);
    }

    float bare(Vec3 p) const {
        return std::max(bell((std::abs(p.y) - gauge) / .42f) * smoothstep(1.7f, .4f, p.x),
                        .7f * bell((p.x - 3.1f) / .8f) * bell((p.y + .36f) / .8f));
    }
    float surface(float x, float y) const {
        Vec3 p{x, y, 0};
        float lane = bell((std::abs(y) - gauge) / .4f) * smoothstep(1.3f, .5f, x);
        lane = smoothstep(.35f, .75f, lane);
        float pitch = 2 * (kPi * wheelR + 2 * half) / 54;
        float print = std::pow(std::abs(std::cos(kPi * x / pitch)), 7.f);
        float berm = .05f * bell((std::abs(y) - gauge - .48f) / .13f) * smoothstep(1.3f, .5f, x);
        return lerpf(.05f + .055f * fbm(p * 1.1f, 4) + .02f * gradient_noise(p * 7), .012f - .035f * print, lane) +
               berm * (.8f + gradient_noise(p * 4));
    }

    void site() {
        auto h = [&](float x, float y) { return surface(x, y); };
        ground(soilPart, {}, 4.85f, 3.0f, .068f, mat_id(B::PineDuffLitter), h);
        litter(soilPart, {}, 4.6f, 2.6f, h, [&](Vec3 p) { return bare(p); });
        auto stump = [&](const char* tag, Vec3 p, float r, float height) {
            stem(seed.child(tag), p - Z * .25f, p + Vec3{.015f, .01f, height}, r * 1.16f, r, bark, wood, timber);
        };
        stump("stump_a", {2.35f, 1.55f, 0}, .2f, .2f);
        stump("stump_b", {3.45f, 1.3f, 0}, .13f, .16f);
        stump("stump_c", {-3.0f, .15f, 0}, .15f, .15f);
        // Bright saw chips radiate from the cuts.
        auto k = group("Saw chips", timber);
        for (int i = 0; i < 1500; i++) {
            Rng rng(seed.child("chip", i));
            Vec3 c = i % 3 == 0 ? Vec3{2.35f, 1.55f, 0} : i % 3 == 1 ? Vec3{3.45f, 1.3f, 0} : Vec3{3.0f, -.4f, 0};
            float a = rng.uniform() * kTwoPi, r = .16f + .55f * std::abs(rng.normal(0, .6f));
            float x = c.x + r * std::cos(a), y = c.y + r * std::sin(a), size = rng.range(.006f, .02f),
                  t = rng.range(-.5f, .5f), yaw = rng.uniform() * kPi;
            if (std::abs(y) > 2.2f || std::abs(x) > 4) continue;
            k.local(at({x, y, surface(x, y) + .006f}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(t))
                .box({}, {size * 1.8f, size, .003f}, wood, 0);
        }
        auto stoneIds = stones("Field stone", 3, mat_id(B::SierraGranite), soilPart);
        std::vector<InstanceGroup> groups(3);
        for (int i = 0; i < 46; i++) {
            Rng rng(seed.child("stone", i));
            float x = rng.range(-4, 4), y = rng.range(-2.3f, 2.3f), size = rng.range(.015f, .07f);
            if (bare({x, y, 0}) > .3f) continue;
            groups[i % 3].prototype_index = stoneIds[i % 3];
            groups[i % 3].add(tumble(rng, {x, y, surface(x, y)}, size, .3f));
        }
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
    }

    void build() {
        Mat4 u = at({cx, 0, 1.24f}) * Mat4::rotation_y(-deg_to_rad(level));
        tracks();
        undercarriage();
        upper(u);
        cabin(u);
        arms(u);
        saw();
        for (auto& m : asset.meshes) tessellate(m, .21f);
        size_t machine = asset.meshes.size();
        site();
        bake();
        for (size_t i = 0; i < machine; i++) grime(asset.meshes[i], 1);
        grime(asset.prototypes[0].meshes[0], 1.5f, .1f);
        asset.terrain_hint.preferred_camera_dist = 0;
        asset.terrain_hint.preferred_target_z = 1.75f;
        asset.terrain_hint.grass_density = .5f;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 25800;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "feller_buncher_forestry";
    out.category = "vehicle.forestry";
    FellerBuncher machine{{out, seed, env, params, {{.098f, .067f, .041f}, .165f, .42f, .4f}}};
    machine.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "feller_buncher_forestry", "vehicle.forestry",
    "Tracked levelling feller-buncher with caged cab, articulated boom and high-speed disc-saw head",
    generate_asset)
