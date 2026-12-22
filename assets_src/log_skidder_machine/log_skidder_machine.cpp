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
};

// Loaded pneumatic tyre about local Y. Lug stations run from the crown over
// the shoulder; the contact patch is flattened at the deflected radius.
struct Tire {
    float radius, width, rim, depth;
    int lugs;
    float sweep;       // Angular advance from centre to shoulder, in lug pitches
    float lugWidth;    // Fraction of the pitch covered by rubber
    float overlap;     // Inner lug end past the centreline, fraction of width
    float deflection;  // Radial squash at the contact patch
    float crown = .012f;
    bool blocks = false;

    float top(float y) const {
        float t = std::abs(y) / (.5f * width);
        return radius * (1 - crown * t * t) - .55f * depth * std::pow(t, 9.f);
    }
    Vec3 load(Vec3 p) const {
        float r = std::hypot(p.x, p.z), floor = -(radius - deflection);
        float near = std::exp(-std::pow((p.z - floor) / (.42f * radius), 2.f)) * saturate(-p.z / radius * 2);
        float wall = saturate((r - rim) / (radius - rim));
        p.y *= 1 + 1.7f * deflection / width * near * std::sin(kPi * std::pow(wall, .8f));
        if (p.z < floor) p.z = floor + .12f * (p.z - floor);
        return p;
    }
    void build(Kit k, Mat rubber, int segments = 108) const {
        float w = .5f * width, base = radius - depth;
        Outline q{{-.68f * w, rim * .985f}, {-.79f * w, rim * 1.02f}, {-.83f * w, rim * 1.07f}};
        for (int j = 1; j <= 9; j++) {
            float t = j / 10.f;
            q.push_back({-w * (.83f + .175f * std::sin(kPi * std::pow(t, .85f) * .86f)),
                         lerpf(rim * 1.07f, base - .02f * radius, t)});
            if (j == 3 || j == 7) {
                // Moulded scuff ribs on the sidewall.
                Vec2 p = q.back();
                q.push_back({p.x - .012f * width, p.y + .004f * radius});
                q.push_back({p.x - .012f * width, p.y + .012f * radius});
                q.push_back({p.x, p.y + .017f * radius});
            }
        }
        for (int j = -6; j <= 6; j++) {
            float y = w * .93f * j / 6;
            q.push_back({y, top(y) - depth});
        }
        Outline full = q;
        for (int j = int(q.size()) - 14; j >= 0; j--) full.push_back({-q[j].x, q[j].y});
        Mesh m;
        Kit t{m, k.part};
        t.lathe(full, rubber, segments, .75f);
        float pitch = kTwoPi / lugs;
        for (float s : sides)
            for (int i = 0; i < lugs; i++) {
                float phase = pitch * (i + (s > 0 ? .5f : 0));
                Soup lug;
                constexpr int steps = 9;
                Path last;
                for (int j = 0; j <= steps; j++) {
                    float u = float(j) / steps;
                    float y = lerpf(-overlap * width, .985f * w, std::min(1.f, u * 1.12f));
                    float drop = std::max(0.f, u * 1.12f - 1) / .12f;
                    float r = top(y) - drop * depth * 1.9f,
                          low = std::min(top(y) - depth * 1.04f, r - .2f * depth);
                    float half = pitch * lugWidth * .5f * (blocks ? (u < .12f ? .72f : 1) : .84f + .3f * u);
                    float a = phase + pitch * sweep * (blocks ? smoothstep(.1f, .7f, u) : std::pow(u, 1.15f));
                    float yy = s * (y + .012f * width * drop);
                    float draft = half + .22f * depth / radius;
                    Path ring{polar(a - draft, low, yy), polar(a - half, r, yy), polar(a + half, r, yy),
                              polar(a + draft, low, yy)};
                    if (j)
                        for (int e = 0; e < 3; e++) lug.quad(last[e], last[e + 1], ring[e + 1], ring[e]);
                    if (!j || j == steps)
                        j ? lug.quad(ring[0], ring[1], ring[2], ring[3])
                          : lug.quad(ring[3], ring[2], ring[1], ring[0]);
                    last = ring;
                }
                t.add(lug.weld(rubber, k.part, .86f));
            }
        for (size_t v = 0; v < m.positions.size(); v++) {
            // Moulded tread is cylindrical, so faceted lug tops borrow the
            // radial normal and highlights stay narrow.
            Vec3 &p = m.positions[v], &n = m.normals[v], r = normalize(Vec3{p.x, 0, p.z});
            if (dot(n, r) > .88f) n = normalize(r + Y * n.y);
            p = load(p);
        }
        k.add(m);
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

// Articulated 4x4 grapple skidder, 7.2 x 2.9 x 3.1 m. +X is the decking blade;
// the waist hinge sits at the origin and the grapple trails a drag of stems.
struct LogSkidder : Machine {
    static constexpr float front = 1.62f, rear = -1.72f, axleZ = .875f, track = 1.06f;
    float steer = deg_to_rad(clampf(params.get_float("articulation_deg", 9), -40, 40));
    int logs = std::clamp(int(params.get_float("logs", 3)), 0, 4);

    PartId chassis = asset.register_part("Articulated frames", "vehicle.chassis");
    PartId hood = asset.register_part("Engine enclosure", "vehicle.body");
    PartId cab = asset.register_part("Caged ROPS cab", "vehicle.cab");
    PartId glass = asset.register_part("Cab glazing", "vehicle.glass");
    PartId blade = asset.register_part("Decking blade", "vehicle.implement");
    PartId arch = asset.register_part("Arch boom and grapple", "vehicle.boom");
    PartId hydraulic = asset.register_part("Cylinders and hoses", "vehicle.hydraulics");
    PartId tyre = asset.register_part("30.5L-32 forestry tyre", "vehicle.tire");
    PartId wheel = asset.register_part("Rim and planetary hub", "vehicle.wheel");
    PartId chain = asset.register_part("Traction chains", "vehicle.tire_chain");
    PartId light = asset.register_part("Work lamps", "vehicle.lamp");
    PartId timber = asset.register_part("Skidded stems", "cargo.timber");
    PartId soilPart = asset.register_part("Skid trail", "ground.forest_floor");

    Vec3 coat() const {
        auto name = params.get_string("color", "red");
        if (name == "yellow") return {.66f, .27f, .005f};
        if (name == "green") return {.03f, .13f, .04f};
        return {.27f, .0085f, .005f};
    }
    Mat paint = enamel("skidder_paint", coat(), .38f);
    Mat accent = enamel("charcoal_grey", {.045f, .046f, .048f}, .07f);
    Mat cream = enamel("rim_cream", {.5f, .44f, .32f}, .56f);
    Mat window = glazing("cab_glass", .55f);
    Mat scraped = scoured("moldboard", {.25f, .228f, .2f}, .29f, .6f);
    Mat links = finish("case_hardened_chain", {.2f, .185f, .165f}, .24f, .42f, .7f);
    Mat bark = logBark(), wood = mat_id(B::PonderosaSapwood);

    Mat logBark() {
        auto m = asset.custom_materials.get(mat_id(B::PonderosaBarkOuter));
        m.name = "bucked_pine_bark";
        m.micro_detail = MicroDetailType::LimeMortar;
        m.bump_scale = 34;
        m.bump_strength = .32f;
        return asset.custom_materials.register_material(m);
    }
    Mat4 stern = Mat4::rotation_z(-steer);

    // Oval link lying along X.
    uint32_t link() {
        Prototype p;
        p.name = "Chain link";
        auto& m = p.meshes.emplace_back();
        Kit k{m, chain};
        Path loop;
        for (int i = 0; i <= 14; i++) {
            float a = kTwoPi * i / 14;
            loop.push_back({.027f * std::cos(a) + std::copysign(.008f, std::cos(a)), .019f * std::sin(a), 0});
        }
        k.pipe(loop, .0068f, links, .004f, 6);
        return asset.add_prototype(std::move(p));
    }

    void wheels() {
        Tire t{.925f, .76f, .43f, .062f, 23, .95f, .3f, .035f, .05f};
        Prototype p;
        p.name = "Forestry wheel";
        auto& m = p.meshes.emplace_back();
        Kit k{m, wheel};
        t.build(k.as(tyre), rubber, 100);
        float r = t.rim, e = .5f * t.width;
        k.lathe({{-e * .78f, r * .9f},
                 {-e * .78f, r * 1.12f},
                 {-e * .7f, r * 1.1f},
                 {-e * .64f, r * .97f},
                 {e * .64f, r * .97f},
                 {e * .7f, r * 1.1f},
                 {e * .78f, r * 1.12f},
                 {e * .79f, r * 1.05f},
                 {e * .7f, r * .94f},
                 {e * .3f, r * .91f},
                 {-e * .7f, r * .9f}},
                cream, 72);
        k.lathe({{.06f, r * .92f},
                 {.075f, r * .82f},
                 {.1f, r * .72f},
                 {.1f, r * .5f},
                 {.17f, r * .47f},
                 {.2f, r * .42f},
                 {.21f, r * .2f},
                 {.21f, 0}},
                cream, 60);
        k.bolts(Y * .1f, Y, r * .6f, 12, .02f, steel);
        k.bolts(Y * .205f, Y, r * .32f, 9, .011f, steel);
        // Bolted rock guard protects the valve.
        k.box(polar(1.1f, r * .84f, .1f), {.1f, .03f, .1f}, accent, .01f);
        // The drawn studs of the inner dish give the rim its depth.
        k.lathe({{.055f, r * .86f}, {.062f, r * .86f}, {.062f, r * .8f}}, accent, 60);
        uint32_t bare = asset.add_prototype(Prototype(p));

        // Diamond-pattern chain net draped over the front tyres.
        uint32_t id = link();
        InstanceGroup net;
        net.prototype_index = id;
        auto drape = [&](float a, float v) {
            // v runs shoulder to shoulder, dropping onto the sidewall at the ends.
            float w = std::abs(v),
                  y = std::copysign(std::min(w, 1.f) * e * .97f + std::max(0.f, w - 1) * .035f, v);
            float rad =
                (w <= 1 ? t.top(std::min(w, 1.f) * e * .94f) + .014f : t.top(e * .94f) + .014f - (w - 1) * .36f);
            return t.load(polar(a, rad, y));
        };
        auto string = [&](auto path) {
            Vec3 last = path(0.f);
            float carry = 0;
            int count = 0;
            for (int i = 1; i <= 400; i++) {
                Vec3 q = path(i / 400.f);
                carry += length(q - last);
                if (carry > .052f) {
                    Vec3 d = normalize(q - last), out = normalize(Vec3{q.x, 0, q.z});
                    if (std::abs(q.y) > e * .96f) out = Y * std::copysign(1.f, q.y);
                    Vec3 side = normalize(cross(out, d));
                    if (count++ % 2) side = normalize(side + cross(d, side) * 1.2f);
                    net.add(Mat4::from_basis(d, side, cross(d, side), q));
                    carry = 0;
                }
                last = q;
            }
        };
        constexpr int cells = 11;
        for (int i = 0; i < cells; i++)
            for (float s : sides) {
                float a0 = kTwoPi * i / cells;
                string(
                    [&](float u) { return drape(a0 + s * kTwoPi / cells * (u - .5f) * 1.0f, 2.7f * (u - .5f)); });
            }
        for (float s : sides)
            for (int i = 0; i < 6; i++) string([&](float u) { return drape(kTwoPi * (i + u) / 6, s * 1.35f); });
        p.name = "Chained forestry wheel";
        p.sub_instances.push_back(std::move(net));
        uint32_t chained = asset.add_prototype(std::move(p));

        for (bool fore : {true, false}) {
            InstanceGroup g;
            g.prototype_index = fore && params.get_float("chains", 1) > 0 ? chained : bare;
            for (float s : sides) {
                Mat4 xf =
                    at({fore ? front : rear, s * track, axleZ - .012f}) * (s < 0 ? Mat4::rotation_z(kPi) : Mat4{});
                g.add(fore ? xf : stern * xf);
            }
            asset.instances.push_back(std::move(g));
        }
    }

    void frontFrame() {
        auto k = group("Front frame", chassis);
        for (float s : sides)
            k.profile(
                fillet({{.3f, .78f}, {.6f, .62f}, {2.75f, .62f}, {2.95f, .8f}, {2.95f, 1.12f}, {.3f, 1.2f}}, .06f),
                s * .3f, s * .42f, accent, .015f);
        k.box({1.6f, 0, .64f}, {2.2f, .82f, .05f}, accent, .015f);
        k.rod({front, -.95f, axleZ}, {front, .95f, axleZ}, .15f, accent, 28);
        for (float s : sides) k.cone({front, s * .55f, axleZ}, {front, s * .95f, axleZ}, .17f, .27f, accent, 32);
        k.rod({front - .24f, 0, axleZ}, {front + .22f, 0, axleZ}, .25f, accent, 28);
        // Waist hinge: twin pins between interleaved lugs, flanked by steering rams.
        for (float z : {.68f, 1.2f}) {
            k.plan(fillet({{.42f, -.36f}, {.42f, .36f}, {.05f, .17f}, {-.13f, .1f}, {-.13f, -.1f}, {.05f, -.17f}},
                          .07f),
                   z - .035f, z + .035f, accent, .01f);
            k.rod({0, 0, z - .11f}, {0, 0, z + .11f}, .095f, steel, 28);
            k.bolts({0, 0, z + .11f}, Z, .06f, 5, .01f, bright);
            auto b = k.local(stern);
            for (float d : {-.066f, .066f})
                b.plan(
                    fillet(
                        {{-.42f, -.36f}, {-.42f, .36f}, {-.05f, .17f}, {.13f, .1f}, {.13f, -.1f}, {-.05f, -.17f}},
                        .07f),
                    z + d - .026f, z + d + .026f, accent, .008f);
        }
        k.rod({0, 0, .5f}, {0, 0, 1.36f}, .05f, bright, 20);
        for (float s : sides) {
            Vec3 a{.62f, s * .36f, .95f}, b = stern.transform_point({-.42f, s * .42f, .95f});
            k.as(hydraulic).ram(a, b, .058f, .58f, accent, chrome, steel, Z);
        }
        for (int i = 0; i < 5; i++)
            k.as(hydraulic).pipe({{.5f, -.12f + .06f * i, 1.18f},
                                  {.2f, -.14f + .07f * i, 1.36f + .03f * i},
                                  {-.2f, -.12f + .06f * i, 1.36f + .02f * i},
                                  stern.transform_point({-.55f, -.12f + .06f * i, 1.14f})},
                                 .017f, hose, .18f, 8);
        // Fender decks double as boarding steps.
        for (float s : sides) {
            k.profile(fillet({{.42f, 1.5f},
                              {.72f, 1.9f},
                              {.78f, 1.9f},
                              {2.42f, 1.93f},
                              {2.42f, 1.89f},
                              {.8f, 1.86f},
                              {.46f, 1.45f}},
                             .02f, 2),
                      s * .62f, s * 1.36f, accent, .006f);
            for (int i = 0; i < 2; i++)
                k.box({.22f, s * .98f, .72f + .34f * i}, {.26f, .42f, .035f}, accent, .008f);
            for (float y : {.8f, 1.17f}) k.box({.22f, s * y, .98f}, {.05f, .03f, .62f}, accent, .006f);
        }
    }

    void engine() {
        auto k = group("Engine enclosure", hood);
        // Sloped hood for sight to the blade; shoulders are folded, not round.
        std::vector<Path> skin;
        for (Vec3 q : {Vec3{.98f, 2.12f, .58f}, Vec3{2.5f, 1.95f, .56f}, Vec3{2.78f, 1.86f, .53f}}) {
            float x = q.x, t = q.y, w = q.z;
            skin.push_back({{x, -w, 1.05f},
                            {x, -w, t - .16f},
                            {x, -w + .15f, t},
                            {x, w - .15f, t},
                            {x, w, t - .16f},
                            {x, w, 1.05f}});
        }
        k.loft(skin, paint, .95f);
        for (float s : sides) {
            for (int d = 0; d < 2; d++) {
                float x = 1.38f + .74f * d;
                k.local(at({x, s * .575f, 1.42f}) * Mat4::rotation_z(s * -.013f))
                    .box({}, {.68f, .025f, .56f}, paint, .01f);
                for (int i = 0; i < 6; i++)
                    k.local(at({x, s * .588f, 1.28f + .062f * i}) * Mat4::rotation_x(s * .6f))
                        .box({}, {.48f, .012f, .042f}, dark, .002f);
                k.box({x + .27f, s * .592f, 1.21f}, {.07f, .02f, .045f}, black, .006f);
                for (float z : {1.24f, 1.6f})
                    k.rod({x - .33f, s * .59f, z - .04f}, {x - .33f, s * .59f, z + .04f}, .013f, steel, 8);
            }
        }
        // Brush guard over the radiator.
        k.box({2.785f, 0, 1.42f}, {.03f, .9f, .66f}, dark, .004f);
        for (int i = 0; i < 17; i++) k.box({2.82f, -.44f + .055f * i, 1.42f}, {.05f, .014f, .7f}, accent, .003f);
        for (float z : {1.07f, 1.42f, 1.77f}) k.box({2.835f, 0, z}, {.05f, .98f, .05f}, accent, .008f);
        for (float s : sides) k.box({2.835f, s * .48f, 1.42f}, {.06f, .05f, .74f}, accent, .01f);
        // Exhaust, pre-cleaner, hood vents and limb rails.
        k.rod({1.2f, -.36f, 2.05f}, {1.2f, -.36f, 2.34f}, .085f, steel, 24);
        k.pipe({{1.2f, -.36f, 2.3f}, {1.2f, -.36f, 2.72f}, {1.06f, -.36f, 2.8f}}, .046f, steel, .07f, 14);
        k.rod({1.32f, .34f, 2.02f}, {1.32f, .34f, 2.26f}, .05f, black, 16);
        k.local(at({1.32f, .34f, 2.32f}) * Mat4::rotation_x(kHalfPi))
            .lathe({{-.08f, .05f}, {-.07f, .11f}, {.04f, .11f}, {.07f, .06f}, {.08f, 0}}, black, 28);
        for (int i = 0; i < 9; i++)
            k.box({1.75f + .075f * i, 0, 2.052f - .0084f * i}, {.035f, .5f, .012f}, dark, .003f);
        for (float s : sides) {
            k.pipe(
                {{2.76f, s * .5f, 1.2f}, {2.9f, s * .5f, 1.75f}, {2.72f, s * .46f, 2.06f}, {1.1f, s * .5f, 2.98f}},
                .03f, accent, .22f, 10);
            k.rod({1.9f, s * .47f, 1.95f}, {1.9f, s * .475f, 2.5f}, .02f, accent, 10);
        }
    }

    void cabin() {
        auto k = group("Operator cab", cab);
        auto g = k.as(glass);
        float x0 = -.18f, x1 = 1.0f, w = .72f, z0 = 1.18f, z1 = 3.02f, sill = 1.92f;
        k.box({(x0 + x1) / 2, 0, (z0 + sill) / 2 - .02f}, {x1 - x0 - .03f, 2 * w - .06f, sill - z0}, paint, .03f);
        auto post = [&](Vec3 a, Vec3 b, float r) { k.bar(a, b, r, r, paint, .02f); };
        for (float s : sides) {
            float y = s * w;
            post({x0, y, z0}, {x0, y, z1}, .1f);
            post({x1, y, z0}, {x1 - .1f, y, z1}, .1f);
            post({.42f, y, sill}, {.4f, y, z1}, .065f);
            post({x0, y, sill}, {x1, y, sill}, .075f);
            post({x0, y, z1 - .04f}, {x1 - .1f, y, z1 - .04f}, .1f);
            g.pane({x0 + .05f, y - s * .025f, sill + .04f}, {x1 - .05f, y - s * .025f, sill + .04f},
                   {x1 - .14f, y - s * .025f, z1 - .08f}, {x0 + .05f, y - s * .025f, z1 - .08f}, window);
            // Woven guard in a hinged frame.
            float o = y + s * .045f;
            k.screen({x0 + .05f, o, sill + .04f}, {.39f, o, sill + .04f}, {.37f, o, z1 - .08f},
                     {x0 + .05f, o, z1 - .08f}, 11, 21, .0045f, accent);
            k.screen({.45f, o, sill + .04f}, {x1 - .05f, o, sill + .04f}, {x1 - .14f, o, z1 - .08f},
                     {.43f, o, z1 - .08f}, 11, 21, .0045f, accent);
            // Door leaf with latch and grab rails.
            k.box({.42f, s * (w - .01f), 1.56f}, {.9f, .04f, .62f}, paint, .012f);
            k.box({.76f, s * (w + .02f), 1.76f}, {.13f, .03f, .045f}, black, .008f);
            k.pipe({{x0 - .02f, y + s * .05f, 1.45f},
                    {x0 - .02f, y + s * .13f, 1.5f},
                    {x0 - .02f, y + s * .13f, 2.6f},
                    {x0 - .02f, y + s * .05f, 2.65f}},
                   .014f, accent, .05f);
        }
        for (float z : {sill, z1 - .04f}) {
            post({x0, -w, z}, {x0, w, z}, .08f);
            post({z > 2.5f ? x1 - .1f : x1 - .02f, -w, z}, {z > 2.5f ? x1 - .1f : x1 - .02f, w, z}, .08f);
        }
        g.pane({x1 - .02f, -w + .05f, sill + .04f}, {x1 - .02f, w - .05f, sill + .04f},
               {x1 - .1f, w - .05f, z1 - .08f}, {x1 - .1f, -w + .05f, z1 - .08f}, window);
        g.pane({x0 + .02f, -w + .05f, sill + .04f}, {x0 + .02f, w - .05f, sill + .04f},
               {x0 + .02f, w - .05f, z1 - .08f}, {x0 + .02f, -w + .05f, z1 - .08f}, window);
        k.screen({x1 + .045f, -w + .05f, sill + .04f}, {x1 + .045f, w - .05f, sill + .04f},
                 {x1 - .04f, w - .05f, z1 - .08f}, {x1 - .04f, -w + .05f, z1 - .08f}, 22, 14, .0045f, accent);
        k.screen({x0 - .05f, w - .05f, sill + .04f}, {x0 - .05f, -w + .05f, sill + .04f},
                 {x0 - .05f, -w + .05f, z1 - .08f}, {x0 - .05f, w - .05f, z1 - .08f}, 27, 20, .0055f, accent);
        k.plan(fillet({{x0 - .13f, -w - .09f},
                       {x1 + .02f, -w - .09f},
                       {x1 + .1f, -w + .1f},
                       {x1 + .1f, w - .1f},
                       {x1 + .02f, w + .09f},
                       {x0 - .13f, w + .09f}},
                      .07f),
               z1, z1 + .07f, paint, .025f);
        k.box({.3f, 0, z1 + .08f}, {.6f, .8f, .035f}, accent, .014f);
        for (float s : sides)
            for (float x : {x0 - .1f, x1 + .04f}) {
                float f = x > 0 ? 1.f : -1.f;
                k.box({x + f * .02f, s * .54f, z1 - .1f}, {.09f, .17f, .11f}, black, .016f);
                k.as(light).box({x + f * .068f, s * .54f, z1 - .1f}, {.012f, .14f, .08f}, lamp, .004f);
            }
        k.as(light).rod({.0f, .55f, z1 + .07f}, {.0f, .55f, z1 + .2f}, .045f, amber, 16);
        // Side-facing seat, column and console.
        k.box({.24f, 0, 1.98f}, {.48f, .5f, .13f}, black, .05f);
        k.local(at({.04f, 0, 2.3f}) * Mat4::rotation_y(-.12f)).box({}, {.12f, .47f, .62f}, black, .05f);
        k.box({.84f, 0, 1.98f}, {.18f, .9f, .22f}, black, .04f);
        k.pipe({{.66f, -.16f, 2.14f},
                {.72f, -.16f, 2.28f},
                {.72f, .16f, 2.28f},
                {.66f, .16f, 2.14f},
                {.66f, -.16f, 2.14f}},
               .014f, black, .1f);
        k.rod({.8f, 0, 2.05f}, {.69f, 0, 2.21f}, .024f, black, 10);
    }

    void decking() {
        auto k = group("Decking blade", blade);
        // Curved mouldboard with a bolted cutting edge, raised clear of the duff.
        float lift = .16f;
        Outline face;
        for (int i = 0; i <= 10; i++) {
            float t = i / 10.f;
            face.push_back({3.44f - .17f * std::sin(kPi * t * .92f) + .05f * t, lift + .94f * t});
        }
        for (int i = 10; i >= 0; i--) face.push_back({face[i].x - .035f, face[i].y});
        k.profile(face, -1.4f, 1.4f, scraped, .006f);
        for (float y : {-.93f, -.31f, .31f, .93f})
            k.box({3.47f, y, lift + .035f}, {.03f, .61f, .17f}, bright, .006f);
        for (int i = 0; i < 12; i++)
            k.rod({3.48f, -1.28f + .2327f * i, lift + .06f}, {3.497f, -1.28f + .2327f * i, lift + .06f}, .016f,
                  steel, 6);
        for (float s : sides) {
            k.profile(fillet({{3.16f, lift + .02f},
                              {3.52f, lift - .02f},
                              {3.54f, lift + .2f},
                              {3.42f, lift + .5f},
                              {3.54f, lift + 1.0f},
                              {3.2f, lift + .98f}},
                             .04f, 3),
                      s * 1.39f, s * 1.43f, paint, .008f);
        }
        for (float z : {.08f, .5f, .9f})
            k.bar({3.25f - .1f * std::sin(kPi * z), -1.38f, lift + z},
                  {3.25f - .1f * std::sin(kPi * z), 1.38f, lift + z}, .09f, .1f, paint, .012f);
        for (int i = 0; i < 7; i++) {
            float y = -1.2f + .4f * i;
            k.profile({{3.25f, lift + .04f},
                       {3.36f, lift + .04f},
                       {3.25f, lift + .5f},
                       {3.4f, lift + .92f},
                       {3.22f, lift + .92f},
                       {3.12f, lift + .5f}},
                      y - .01f, y + .01f, paint, .003f);
        }
        for (float s : sides) {
            k.profile(
                fillet({{2.35f, .72f}, {2.5f, .6f}, {3.2f, .32f}, {3.24f, .5f}, {2.75f, .86f}, {2.4f, .9f}}, .05f),
                s * .5f, s * .59f, paint, .012f);
            k.rod({2.46f, s * .4f, .78f}, {2.46f, s * .64f, .78f}, .075f, steel, 20);
            k.as(hydraulic).ram({2.66f, s * .5f, 1.18f}, {3.17f, s * .5f, .66f}, .055f, .6f, accent, chrome,
                                steel);
        }
    }

    void sternFrame() {
        auto k = group("Rear frame", chassis).local(stern);
        for (float s : sides)
            k.profile(fillet({{-.36f, .74f},
                              {-.36f, 1.24f},
                              {-1.0f, 1.3f},
                              {-2.35f, 1.3f},
                              {-2.62f, 1.1f},
                              {-2.62f, .72f},
                              {-2.3f, .6f},
                              {-.8f, .6f}},
                             .06f),
                      s * .36f, s * .44f, paint, .014f);
        k.box({-1.45f, 0, .62f}, {1.9f, .74f, .05f}, accent, .014f);
        k.box({-.46f, 0, .98f}, {.12f, .8f, .5f}, paint, .02f);
        k.box({-1.62f, 0, 1.28f}, {1.7f, .74f, .05f}, paint, .014f);
        k.rod({rear, -.95f, axleZ}, {rear, .95f, axleZ}, .16f, accent, 28);
        for (float s : sides) {
            k.cone({rear, s * .52f, axleZ}, {rear, s * .95f, axleZ}, .18f, .28f, accent, 32);
            k.profile(fillet({{-.8f, 1.52f},
                              {-1.0f, 1.9f},
                              {-2.42f, 1.9f},
                              {-2.62f, 1.62f},
                              {-2.58f, 1.59f},
                              {-2.4f, 1.86f},
                              {-1.02f, 1.86f},
                              {-.84f, 1.5f}},
                             .02f, 2),
                      s * .6f, s * 1.3f, paint, .006f);
        }
        // Winch and fairlead between the arch uprights.
        k.rod({-1.0f, -.3f, 1.5f}, {-1.0f, .3f, 1.5f}, .1f, steel, 28);
        for (int i = 0; i < 26; i++) {
            float y = -.25f + .02f * i;
            k.local(at({-1.0f, y, 1.5f})).lathe({{-.01f, .15f}, {0, .162f}, {.01f, .15f}}, bright, 28);
        }
        for (float s : sides) {
            k.local(at({-1.0f, s * .3f, 1.5f}))
                .lathe({{-.02f, 0}, {-.02f, .235f}, {.02f, .235f}, {.02f, 0}}, paint, 36);
            k.box({-1.0f, s * .37f, 1.44f}, {.34f, .05f, .4f}, paint, .014f);
        }
        k.rod({-1.0f, .38f, 1.5f}, {-1.0f, .6f, 1.5f}, .13f, accent, 24);
        // Butt plate stops the drag against the frame.
        k.section(fillet({{-.62f, .56f}, {.62f, .56f}, {.72f, 1.22f}, {-.72f, 1.22f}}, .07f), -2.66f, -2.6f,
                  scraped, .012f);
        for (float y : {-.36f, 0.f, .36f}) k.box({-2.68f, y, .88f}, {.035f, .06f, .56f}, steel, .01f);
        for (float s : sides) k.as(light).box({-2.63f, s * .55f, 1.32f}, {.04f, .1f, .07f}, red, .01f);
    }

    static constexpr float grabX = -3.02f;
    void boom() {
        auto k = group("Arch and grapple", arch).local(stern);
        auto h = k.as(hydraulic);
        Vec3 foot{-1.72f, 0, 1.42f}, crown{-2.48f, 0, 2.78f}, tip{-3.02f, 0, 2.56f};
        for (float s : sides) {
            // Single-function arch: raked legs, tied across the crown.
            k.profile(fillet({{-1.52f, 1.32f},
                              {-1.9f, 1.28f},
                              {-2.34f, 2.1f},
                              {-2.62f, 2.52f},
                              {-3.06f, 2.42f},
                              {-3.12f, 2.62f},
                              {-2.56f, 2.92f},
                              {-2.3f, 2.82f},
                              {-2.06f, 2.36f}},
                             .09f),
                      s * .5f, s * .62f, paint, .016f);
            k.rod(foot + Y * s * .34f, foot + Y * s * .68f, .09f, steel, 24);
            k.as(hydraulic).ram({-.72f, s * .56f, 1.36f}, {-2.05f, s * .56f, 2.24f}, .07f, .55f, accent, chrome,
                                steel);
            k.box({-.72f, s * .5f, 1.3f}, {.2f, .1f, .16f}, paint, .014f);
        }
        k.rod(crown - Y * .56f, crown + Y * .56f, .115f, paint, 28);
        k.rod(tip - Y * .56f, tip + Y * .56f, .07f, paint, 24);
        k.rod({-2.12f, -.56f, 2.1f}, {-2.12f, .56f, 2.1f}, .06f, paint, 20);
        k.box({-2.78f, 0, 2.7f}, {.5f, .16f, .14f}, paint, .02f);
        // Swinging link, rotator and the grapple head.
        k.bar(tip, {grabX, 0, 2.18f}, .12f, .14f, paint, .02f);
        k.rod({grabX, -.14f, 2.3f}, {grabX, .14f, 2.3f}, .06f, steel, 18);
        k.rod({grabX, 0, 1.94f}, {grabX, 0, 2.2f}, .15f, accent, 32);
        k.bolts({grabX, 0, 2.2f}, Z, .12f, 10, .01f, bright);
        k.box({grabX, 0, 1.87f}, {.36f, .92f, .16f}, paint, .025f);
        for (float s : sides) {
            for (float x : {-.13f, .13f}) {
                // Box-section tong: a sickle that closes under the bundle.
                Outline claw;
                constexpr int n = 18;
                for (int i = 0; i <= n; i++) {
                    float t = float(i) / n, a = lerpf(1.02f, -1.38f, t);
                    claw.push_back(
                        {s * (.04f + .66f * std::cos(a)), 1.29f + .66f * std::sin(a) * (a < 0 ? .84f : 1)});
                }
                for (int i = n; i >= 0; i--) {
                    float t = float(i) / n, a = lerpf(1.02f, -1.38f, t),
                          r = .66f - lerpf(.17f, .04f, std::pow(t, 1.4f));
                    claw.push_back({s * (.04f + r * std::cos(a)), 1.29f + r * std::sin(a) * (a < 0 ? .84f : 1)});
                }
                k.section(claw, grabX + x - .024f, grabX + x + .024f, paint, .008f);
            }
            for (float a : {.5f, -.1f, -.7f, -1.25f}) {
                Vec3 p{grabX, s * (.04f + .6f * std::cos(a)), 1.29f + .6f * std::sin(a) * (a < 0 ? .84f : 1)};
                k.rod(p - X * .13f, p + X * .13f, .034f, a < -1 ? bright : paint, 14);
            }
            k.rod({grabX - .21f, s * .37f, 1.83f}, {grabX + .21f, s * .37f, 1.83f}, .055f, steel, 18);
            h.ram({grabX + .02f, s * -.1f, 1.98f}, {grabX + .02f, s * .59f, 1.66f}, .048f, .6f, accent, chrome,
                  steel, X);
            h.pipe({{-2.1f, s * .2f, 2.2f},
                    {-2.5f, s * .22f, 2.95f},
                    {-2.95f, s * .2f, 2.78f},
                    {grabX - .24f, s * .2f, 2.4f},
                    {grabX - .2f, s * .17f, 1.98f}},
                   .016f, hose, .16f, 8);
            h.pipe({{-2.1f, s * .27f, 2.2f},
                    {-2.48f, s * .29f, 2.97f},
                    {-2.97f, s * .27f, 2.82f},
                    {grabX - .28f, s * .26f, 2.36f},
                    {grabX - .2f, s * .25f, 1.96f}},
                   .016f, hose, .16f, 8);
        }
    }

    void drag() {
        // Butts ride in the grapple while the tops plough the trail.
        struct Stem {
            float y, z, r, length, splay;
        };
        const Stem list[]{{-.21f, 1.0f, .205f, 3.0f, -.035f},
                          {.215f, 1.02f, .19f, 2.75f, .05f},
                          {.0f, 1.345f, .165f, 3.15f, .012f},
                          {.35f, 1.36f, .1f, 2.6f, .09f}};
        for (int i = 0; i < logs; i++) {
            Rng rng(seed.child("stem", i));
            Stem s = list[i];
            float ahead = rng.range(.12f, .3f), top = s.r * rng.range(.66f, .76f);
            float tail = grabX - s.length + ahead;
            // Each stem pivots over the closed tongs until its tip lands.
            float rest = top * .72f + (i == 2 ? .16f : i == 3 ? .1f : 0);
            float slope = (s.z - rest) / (s.length - ahead);
            Vec3 a{grabX + ahead, s.y, s.z + slope * ahead}, b{tail, s.y + s.splay * s.length, rest};
            stem(seed.child("log", i), stern.transform_point(a), stern.transform_point(b), s.r, top, bark, wood,
                 timber);
        }
    }

    float bare(Vec3 p) const {
        Vec3 q = p.x < 0 ? Mat4::rotation_z(steer).transform_point(p) : p;
        float lane = bell((std::abs(q.y) - track) / .5f);
        float scar = q.x < -3.4f ? bell(q.y / .75f) : 0;
        return std::max(lane, scar);
    }
    float surface(float x, float y) const {
        Vec3 p{x, y, 0}, q = x < 0 ? Mat4::rotation_z(steer).transform_point(p) : p;
        float rut = smoothstep(.42f, .8f, bell((std::abs(q.y) - track) / .47f)) * smoothstep(2.6f, 1.9f, q.x);
        float arm = std::abs(std::abs(q.y) - track);
        float lug = .5f + .5f * std::sin(kTwoPi * (q.x + .7f * std::abs(std::abs(q.y) - track)) / .25f);
        float berm = .06f * bell((arm - .52f) / .15f) * smoothstep(2.6f, 1.9f, q.x);
        float scour = q.x < -3.6f ? .05f * bell(q.y / .6f) : 0;
        // Duff squeezed up around each contact patch hides the folded lugs.
        float seat = smoothstep(.6f, .3f, std::min(std::abs(q.x - front), std::abs(q.x - rear))) *
                     smoothstep(.62f, .44f, arm);
        rut *= 1 - seat;
        float open = .055f + .06f * fbm(p * 1.1f, 4) + .02f * gradient_noise(p * 7);
        return lerpf(lerpf(open, .05f, seat), .022f + .035f * lug, rut) +
               berm * (.8f + gradient_noise(p * 4)) * (1 - seat) - scour;
    }

    void site() {
        auto h = [&](float x, float y) { return surface(x, y); };
        ground(soilPart, {-1.15f, 0}, 5.6f, 3.0f, .068f, mat_id(B::PineDuffLitter), h);
        litter(soilPart, {-1.15f, 0}, 5.4f, 2.6f, h, [&](Vec3 p) { return bare(p); });
        auto ids = stones("Field stone", 3, mat_id(B::SierraGranite), soilPart);
        std::vector<InstanceGroup> groups(3);
        for (int i = 0; i < 80; i++) {
            Rng rng(seed.child("stone", i));
            float x = rng.range(-5.9f, 3.6f), y = rng.range(-2.2f, 2.2f), size = rng.range(.015f, .075f);
            if (bare({x, y, 0}) > .3f) continue;
            groups[i % 3].prototype_index = ids[i % 3];
            groups[i % 3].add(tumble(rng, {x, y, surface(x, y)}, size, .3f));
        }
        for (auto& g : groups)
            if (g.count()) asset.instances.push_back(std::move(g));
        // Bark slabs shed along the drag.
        auto k = group("Shed bark", timber);
        for (int i = 0; i < 170; i++) {
            Rng rng(seed.child("slab", i));
            float x = rng.range(-5.8f, -2.6f), y = rng.normal(.35f, .6f), yaw = rng.uniform() * kPi,
                  tilt = rng.range(-.25f, .25f);
            float l = rng.range(.03f, .16f), w = l * rng.range(.25f, .5f);
            if (std::abs(y) > 2) continue;
            k.local(at({x, y, surface(x, y) + .012f}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tilt))
                .box({}, {l, w, .009f}, bark, .003f);
        }
    }

    void build() {
        wheels();
        frontFrame();
        engine();
        cabin();
        decking();
        sternFrame();
        boom();
        for (auto& m : asset.meshes) tessellate(m, .15f);
        size_t machine = asset.meshes.size();
        drag();
        site();
        bake();
        for (size_t i = 0; i < machine; i++) grime(asset.meshes[i], 1);
        for (auto& p : asset.prototypes)
            if (p.name != "Field stone" && p.name != "Chain link") grime(p.meshes[0], 1.1f, .8f);
        asset.terrain_hint.preferred_camera_dist = 0;
        asset.terrain_hint.preferred_target_z = 1.4f;
        asset.terrain_hint.grass_density = .5f;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 17400 + 190 * logs;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "log_skidder_machine";
    out.category = "vehicle.forestry";
    LogSkidder machine{{out, seed, env, params, {{.098f, .067f, .041f}, .165f, .5f, .26f}}};
    machine.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "log_skidder_machine", "vehicle.forestry",
    "Articulated 4x4 grapple skidder with chained forestry tyres, decking blade, arch boom and stem drag",
    generate_asset)
