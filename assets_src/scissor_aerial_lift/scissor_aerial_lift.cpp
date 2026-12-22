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

// Electric slab/rough-terrain scissor lift, 2.8 x 1.4 m footprint. `lift_height`
// is the overall height to the top guardrail; the pantograph solves from it.
struct ScissorLift : Machine {
    static constexpr float armLength = 2.2f, pinX = -1.08f, stackZ = .97f, railH = 1.1f;
    static constexpr int stages = 4;
    static constexpr float axleX = .94f, axleZ = .315f, track = .565f;
    float overall = clampf(params.get_float("lift_height", 4.8f), 2.45f, 7.5f);
    float deckZ = overall - railH;
    float rise = (deckZ - .17f - stackZ) / stages;
    float reach = std::sqrt(armLength * armLength - rise * rise);

    PartId base = asset.register_part("Drive chassis", "vehicle.chassis");
    PartId tray = asset.register_part("Battery and hydraulic trays", "vehicle.body");
    PartId guardPart = asset.register_part("Pothole guards", "vehicle.guard");
    PartId scissor = asset.register_part("Pantograph arm stack", "vehicle.boom");
    PartId hydraulic = asset.register_part("Lift cylinder and hoses", "vehicle.hydraulics");
    PartId platform = asset.register_part("Diamond-plate platform", "vehicle.platform");
    PartId railing = asset.register_part("Guardrails and toe boards", "vehicle.access");
    PartId control = asset.register_part("Joystick and ground controls", "vehicle.controls");
    PartId tyre = asset.register_part("Rough-terrain tyre", "vehicle.tire");
    PartId wheel = asset.register_part("Drive wheel", "vehicle.wheel");
    PartId light = asset.register_part("Beacon", "vehicle.lamp");
    PartId slab = asset.register_part("Jointed concrete slab", "ground.concrete");
    PartId apron = asset.register_part("Gravel margin", "ground.gravel");

    Vec3 coat() const {
        auto name = params.get_string("color", "blue");
        if (name == "orange") return {.52f, .066f, .002f};
        if (name == "red") return {.27f, .0085f, .005f};
        return {.006f, .072f, .3f};
    }
    bool blue = params.get_string("color", "blue") == "blue";
    Mat paint = enamel("lift_primary", coat(), blue ? .22f : .5f);
    Mat second =
        enamel("lift_orange", blue ? Vec3{.52f, .066f, .002f} : Vec3{.05f, .051f, .053f}, blue ? .55f : .07f);
    Mat arms = enamel("scissor_grey", {.4f, .405f, .4f}, .44f);
    Mat rails = enamel("guardrail_grey", {.46f, .465f, .46f}, .5f);
    Mat accent = enamel("charcoal_grey", {.04f, .041f, .043f}, .065f);
    Mat plate = finish("aluminium_tread_plate", {.42f, .425f, .43f}, .46f, .4f, .75f);
    Mat label = finish("warning_label", {.68f, .4f, .01f}, .62f, .4f, 0, .3f);
    Mat paper = finish("white_label", {.6f, .6f, .58f}, .6f, .45f, 0, .2f);
    Mat stop = finish("emergency_stop_red", {.45f, .01f, .008f}, .4f, .3f, 0, .5f);
    Mat toolbox = finish("toolbox_red", {.32f, .012f, .01f}, .35f, .4f, 0, .4f);
    Mat concrete = floorFinish();

    Mat floorFinish() {
        auto m = asset.custom_materials.get(mat_id(B::CastConcrete));
        m.name = "broomed_slab";
        // The cast-concrete detail grows moss at grade, wrong for a work slab.
        m.micro_detail = MicroDetailType::StuccoTrowel;
        m.bump_scale = 85;
        m.bump_strength = .07f;
        m.reflectance = Spectrum12::from_rgb_and_nir({.25f, .238f, .213f}, .275f);
        return asset.custom_materials.register_material(m);
    }

    void wheels() {
        Tire t{.33f, .25f, .165f, .018f, 20, .75f, .42f, .05f, .012f};
        Prototype p;
        p.name = "Drive wheel";
        auto& m = p.meshes.emplace_back();
        Kit k{m, wheel};
        t.build(k.as(tyre), rubber, 84);
        float r = t.rim, e = .5f * t.width;
        k.lathe({{-e * .8f, r * .9f},
                 {-e * .8f, r * 1.07f},
                 {-e * .66f, r * .98f},
                 {e * .66f, r * .98f},
                 {e * .8f, r * 1.07f},
                 {e * .84f, r * 1.05f},
                 {e * .74f, r * .94f},
                 {-e * .7f, r * .88f}},
                rails, 56);
        k.lathe({{.03f, r * .92f},
                 {.05f, r * .82f},
                 {.066f, r * .68f},
                 {.066f, r * .52f},
                 {.052f, r * .46f},
                 {.052f, r * .32f},
                 {.075f, r * .28f},
                 {.08f, 0}},
                rails, 48);
        k.bolts(Y * .053f, Y, r * .39f, 9, .0085f, bright);
        for (int i = 0; i < 5; i++) {
            Vec3 c = polar(kTwoPi * i / 5, r * .74f);
            k.rod(c + Y * .05f, c + Y * .063f, .011f, dark, 12);
        }
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        for (float s : sides)
            for (float x : {axleX, -axleX}) {
                Mat4 turn = Mat4::rotation_z((s < 0 ? kPi : 0) + (x > 0 ? .09f : 0));
                g.add(at({x, s * track, axleZ + .001f}) * turn);
            }
        asset.instances.push_back(std::move(g));
    }

    void chevrons(Kit k, float x, float y0, float y1, float z0, float z1) const {
        float s = std::copysign(1.f, x);
        k.box({x, (y0 + y1) / 2, (z0 + z1) / 2}, {.006f, y1 - y0, z1 - z0}, label, 0);
        float h = z1 - z0;
        for (float y = y0; y + h * 1.6f <= y1; y += h * 1.35f)
            k.section({{y, z0 + .002f},
                       {y + h * .6f, z0 + .002f},
                       {y + h * 1.5f, z1 - .002f},
                       {y + h * .9f, z1 - .002f}},
                      x + s * .003f, x + s * .0045f, black, 0);
    }

    void chassis() {
        auto k = group("Chassis", base);
        // A folded tub sits between the wheels; the flanges carry the stack.
        k.profile(fillet({{-1.36f, .36f},
                          {-1.28f, .24f},
                          {1.28f, .24f},
                          {1.36f, .36f},
                          {1.36f, .8f},
                          {1.32f, .86f},
                          {-1.32f, .86f},
                          {-1.36f, .8f}},
                         .03f, 3),
                  -.42f, .42f, paint, .012f);
        for (float s : sides) {
            k.box({0, s * .4f, .9f}, {2.56f, .07f, .09f}, paint, .008f);
            k.box({.62f, s * .355f, .955f}, {1.1f, .05f, .05f}, steel, .006f);
            // Wheel boxes, king pins and drive motors.
            for (float x : {axleX, -axleX}) {
                k.box({x, s * .4f, .5f}, {.3f, .1f, .34f}, accent, .02f);
                k.rod({x, s * .4f, axleZ}, {x, s * .53f, axleZ}, .085f, accent, 28);
                k.bolts({x, s * .47f, axleZ}, Y * s, .1f, 6, .008f, steel);
                k.pipe({{x - .04f, s * .43f, .62f},
                        {x - .16f, s * .5f, .55f},
                        {x - .13f, s * .47f, .4f},
                        {x - .05f, s * .46f, axleZ + .05f}},
                       .011f, hose, .06f, 8);
            }
            k.profile(fillet({{.5f, .74f}, {1.32f, .74f}, {1.36f, .7f}, {1.36f, .84f}, {.5f, .84f}}, .015f, 2),
                      s * .42f, s * .69f, paint, .006f);
            k.profile(
                fillet({{-.5f, .74f}, {-1.32f, .74f}, {-1.36f, .7f}, {-1.36f, .84f}, {-.5f, .84f}}, .015f, 2),
                s * .42f, s * .69f, paint, .006f);
            // Forklift pockets and tie-down lugs.
            for (float x : {-1.365f, 1.365f}) {
                k.box({x, s * .2f, .37f}, {.02f, .17f, .075f}, dark, .003f);
                k.box({x, s * .34f, .33f}, {.04f, .025f, .09f}, accent, .006f);
                k.rod({x * 1.008f, s * .34f - .016f, .315f}, {x * 1.008f, s * .34f + .016f, .315f}, .017f, bright,
                      14);
            }
        }
        k.rod({axleX - .19f, -.44f, axleZ + .02f}, {axleX - .19f, .44f, axleZ + .02f}, .017f, bright, 14);
        chevrons(k, 1.363f, -.41f, .41f, .72f, .8f);
        chevrons(k, -1.363f, -.41f, .41f, .72f, .8f);
        k.box({1.363f, 0, .55f}, {.006f, .5f, .16f}, paper, 0);
        k.digits("4080", {1.367f, -.2f, .505f}, Y, Z, .1f, paint);

        // Swing-out trays between the wheels: batteries to port, pump to starboard.
        auto t = k.as(tray);
        for (float s : sides) {
            t.section(fillet({{s * .42f, .29f},
                              {s * .66f, .29f},
                              {s * .695f, .33f},
                              {s * .695f, .79f},
                              {s * .66f, .83f},
                              {s * .42f, .83f}},
                             .03f, 3),
                      -.54f, .54f, paint, .012f);
            t.box({0, s * .698f, .575f}, {1.0f, .012f, .42f}, paint, .005f);
            for (int i = 0; i < 9; i++)
                t.box({s * (-.4f + .036f * i), s * .7055f, .7f}, {.014f, .005f, .1f}, dark, .001f);
            t.box({s * .43f, s * .708f, .58f}, {.035f, .014f, .1f}, black, .005f);
            for (float z : {.4f, .75f})
                t.rod({s * -.525f, s * .702f, z - .035f}, {s * -.525f, s * .702f, z + .035f}, .011f, steel, 10);
            t.box({s * .16f, s * .7055f, .7f}, {.14f, .003f, .09f}, label, 0);
            t.box({s * .16f, s * .7075f, .725f}, {.12f, .003f, .022f}, black, 0);
            t.box({s * .16f, s * .7075f, .682f}, {.1f, .003f, .006f}, black, 0);
            t.digits("4080", {s * .3f, s * .7055f, .4f}, X * -s, Z, .16f, paper);
            // Folding pothole guards, dropped whenever the deck is raised.
            float drop = overall > 2.7f ? .055f : .17f;
            auto g = k.as(guardPart);
            g.profile(fillet({{-.56f, drop + .03f},
                              {-.52f, drop},
                              {.52f, drop},
                              {.56f, drop + .03f},
                              {.56f, drop + .15f},
                              {-.56f, drop + .15f}},
                             .012f, 2),
                      s * .6f, s * .625f, second, .004f);
            g.box({0, s * .585f, drop + .015f}, {1.04f, .05f, .02f}, second, .004f);
            for (float x : {-.36f, .36f}) {
                g.bar({x, s * .6f, drop + .12f}, {x + .05f, s * .5f, .32f}, .03f, .02f, steel, .003f);
                g.rod({x - .05f, s * .61f, drop + .15f}, {x + .05f, s * .61f, drop + .15f}, .013f, steel, 10);
            }
        }
        // Ground control station.
        auto c = k.as(control);
        c.box({-.32f, .71f, .52f}, {.2f, .025f, .17f}, black, .008f);
        c.rod({-.37f, .72f, .56f}, {-.37f, .74f, .56f}, .013f, steel, 14);
        c.rod({-.37f, .74f, .56f}, {-.37f, .752f, .56f}, .021f, stop, 20);
        for (int i = 0; i < 3; i++)
            c.rod({-.31f + .035f * i, .72f, .56f}, {-.31f + .035f * i, .737f, .56f}, .007f, bright, 10);
        c.box({-.3f, .7235f, .49f}, {.13f, .002f, .04f}, paper, 0);
        // Rear boarding ladder.
        for (float s : sides)
            k.pipe({{-1.37f, s * .17f, .3f},
                    {-1.44f, s * .17f, .3f},
                    {-1.44f, s * .17f, .92f},
                    {-1.36f, s * .17f, .92f}},
                   .014f, accent, .04f, 10);
        for (int i = 0; i < 3; i++) k.box({-1.44f, 0, .34f + .24f * i}, {.045f, .34f, .025f}, accent, .005f);
        k.as(light).rod({-1.2f, .3f, .86f}, {-1.2f, .3f, .885f}, .04f, black, 20);
        k.as(light).rod({-1.2f, .3f, .885f}, {-1.2f, .3f, .965f}, .032f, amber, 20);
    }

    Vec3 joint(int level, bool sliding) const { return {sliding ? pinX + reach : pinX, 0, stackZ + rise * level}; }
    void stack() {
        auto k = group("Scissor stack", scissor);
        constexpr float outer = .355f, inner = .295f, depth = .1f, wall = .048f;
        auto beam = [&](Vec3 a, Vec3 b, float y) {
            Vec3 d = normalize(b - a);
            for (float s : sides) {
                Vec3 o = Y * s * y;
                k.bar(a + o - d * .045f, b + o + d * .045f, wall, depth, arms, .007f);
                for (Vec3 p : {a, b, (a + b) * .5f}) {
                    // Pressed bushing bosses and snap-ring pin ends.
                    k.rod(p + o - Y * .031f, p + o + Y * .031f, .046f, arms, 22);
                }
                for (float t : {.22f, .78f}) {
                    Vec3 p = lerp(a, b, t) + o + Y * s * wall * .5f;
                    k.bar(p - d * .09f, p + d * .09f, .003f, .045f, t < .5f ? label : paper, 0);
                }
            }
        };
        for (int i = 0; i < stages; i++) {
            Vec3 a = joint(i, false), b = joint(i + 1, true), c = joint(i, true), d = joint(i + 1, false);
            beam(a, b, outer);
            beam(c, d, inner);
            Vec3 mid = (a + b) * .5f;
            for (float s : sides) {
                k.rod(mid + Y * s * .25f, mid + Y * s * .392f, .024f, bright, 18);
                k.rod(mid + Y * s * .392f, mid + Y * s * .4f, .031f, steel, 18);
            }
            // Cross tubes keep each inner frame square.
            for (float t : {.17f, .83f})
                k.rod(lerp(c, d, t) - Y * inner, lerp(c, d, t) + Y * inner, .03f, arms, 20);
        }
        for (int i = 0; i <= stages; i++)
            for (bool slide : {false, true}) {
                Vec3 p = joint(i, slide);
                k.rod(p - Y * .39f, p + Y * .39f, .022f, bright, 18);
                for (float s : sides) k.rod(p + Y * s * .385f, p + Y * s * .397f, .031f, steel, 18);
                bool end = i == 0 || i == stages;
                if (!end) continue;
                float dz = i ? .045f : -.045f;
                for (float s : sides) {
                    if (slide)
                        k.box(p + Y * s * outer, {.13f, .06f, .085f}, black, .01f);
                    else
                        k.box(p + Vec3{0, s * .405f, dz}, {.12f, .025f, .15f}, i ? rails : paint, .008f);
                }
            }
        // Lift cylinder reacts between the first and third frames.
        auto h = k.as(hydraulic);
        Vec3 lo = lerp(joint(0, true), joint(1, false), .17f), hi = lerp(joint(2, true), joint(3, false), .83f);
        lo.z += .05f;
        hi.z -= .05f;
        h.ram(lo, hi, .062f, .57f, accent, chrome, steel);
        h.pipe({lerp(lo, hi, .08f) + Vec3{0, .05f, .06f},
                lo + Vec3{.1f, .15f, .1f},
                {joint(0, true).x - .2f, .2f, stackZ + .02f},
                {.5f, .24f, .88f}},
               .012f, hose, .1f, 8);
        // Safety prop hinged on the lowest frame.
        Vec3 prop = lerp(joint(0, false), joint(1, true), .32f) + Y * .392f;
        k.bar(prop, lerp(joint(0, false), joint(1, true), .62f) + Y * .392f, .02f, .05f, second, .004f);
        // Control and power cables fold with the stack through P-clips.
        for (int c = 0; c < 3; c++) {
            float y = -.395f - .021f * c, r = c == 1 ? .0125f : .009f;
            Path run{{.5f, y + .04f, .84f}};
            for (int i = 0; i < stages; i++) {
                Vec3 a = joint(i, i % 2 == 0), b = joint(i + 1, i % 2 != 0);
                Vec3 out = X * (i % 2 == 0 ? -.03f : .03f);
                run.push_back(lerp(a, b, .16f) + Vec3{0, y, .06f + .012f * c});
                run.push_back(lerp(a, b, .5f) + Vec3{0, y, .05f - .03f * rise + .012f * c});
                run.push_back(lerp(a, b, .86f) + Vec3{0, y, .06f + .012f * c} + out);
            }
            run.push_back({.2f, y + .06f, deckZ - .1f});
            h.pipe(run, r, c == 1 ? hose : black, .13f, 8);
        }
    }

    void deck() {
        auto k = group("Work platform", platform);
        float x0 = -1.27f, x1 = 1.27f, w = .6f, z = deckZ;
        k.box({0, 0, z - .012f}, {x1 - x0, 2 * w, .012f}, plate, .002f);
        // Rolled lozenges alternate direction, as in ASTM A786 plate.
        Soup s;
        constexpr float pitch = .034f;
        for (int j = 0; j < int(2 * w / pitch); j++)
            for (int i = 0; i < int((x1 - x0) / pitch); i++) {
                Vec3 c{x0 + (i + .5f) * pitch, -w + (j + .5f) * pitch, z - .006f};
                float a = (i + j) % 2 ? kPi / 4 : -kPi / 4;
                Vec3 u{.0125f * std::cos(a), .0125f * std::sin(a), 0},
                    v{-.0042f * std::sin(a), .0042f * std::cos(a), 0};
                Vec3 top = c + Z * .003f;
                s.tri(c - u, c - v, top);
                s.tri(c - v, c + u, top);
                s.tri(c + u, c + v, top);
                s.tri(c + v, c - u, top);
            }
        k.add(s.weld(bright, platform, -1, false));
        for (float t : sides) {
            k.box({0, t * w, z - .07f}, {x1 - x0 + .06f, .05f, .13f}, paint, .008f);
            k.box({t * 1.27f, 0, z - .07f}, {.05f, 2 * w, .13f}, paint, .008f);
            k.box({.55f, t * .355f, z - .1f}, {1.25f, .07f, .06f}, steel, .008f);
        }
        for (int i = 0; i < 7; i++)
            k.box({-1.05f + .35f * i, 0, z - .045f}, {.045f, 2 * w - .04f, .05f}, accent, .005f);
        // Roll-out extension nested over the forward third.
        k.box({.83f, 0, z + .012f}, {.86f, 2 * w - .12f, .01f}, plate, .002f);
        Soup e;
        for (int j = 0; j < 31; j++)
            for (int i = 0; i < 24; i++) {
                Vec3 c{.83f - .408f + i * pitch * 1.03f, -.525f + j * pitch * 1.03f, z + .017f};
                float a = (i + j) % 2 ? kPi / 4 : -kPi / 4;
                Vec3 u{.0125f * std::cos(a), .0125f * std::sin(a), 0},
                    v{-.0042f * std::sin(a), .0042f * std::cos(a), 0};
                e.tri(c - u, c - v, c + Z * .003f);
                e.tri(c - v, c + u, c + Z * .003f);
                e.tri(c + u, c + v, c + Z * .003f);
                e.tri(c + v, c - u, c + Z * .003f);
            }
        k.add(e.weld(bright, platform, -1, false));
        k.box({.395f, 0, z + .008f}, {.02f, 2 * w - .1f, .022f}, label, .003f);

        auto g = k.as(railing);
        float r = .019f;
        auto loop = [&](float h, float a, float b, float side, Mat m) {
            g.pipe({{a, -side, z + h}, {b, -side, z + h}, {b, side, z + h}, {a, side, z + h}}, r, m, .07f, 12);
        };
        // Main rails wrap the front; the gate closes the boarding end.
        loop(railH, -1.27f, 1.27f, w, rails);
        loop(.56f, -1.27f, 1.27f, w, rails);
        for (float t : sides) {
            for (float x : {-1.27f, -.63f, .0f, .63f, 1.24f}) {
                g.rod({x, t * w, z}, {x, t * w, z + railH}, r, rails, 14);
                g.rod({x, t * w, z}, {x, t * w, z + .13f}, r * 1.45f, paint, 14);
                g.rod({x, t * (w + .03f), z + .075f}, {x, t * (w - .03f), z + .075f}, .0065f, bright, 8);
            }
            // Extension rails slide inside the fixed frame.
            g.pipe({{.42f, t * (w - .052f), z + .02f},
                    {.42f, t * (w - .052f), z + railH - .05f},
                    {1.21f, t * (w - .052f), z + railH - .05f},
                    {1.21f, t * (w - .052f), z + .02f}},
                   .016f, second, .06f, 10);
            g.rod({.42f, t * (w - .052f), z + .52f}, {1.21f, t * (w - .052f), z + .52f}, .014f, second, 10);
            g.box({0, t * (w + .005f), z + .078f}, {2.52f, .006f, .15f}, paint, .002f);
            g.box({-1.27f, t * .3f, z + .078f}, {.006f, .58f, .15f}, paint, .002f);
            g.box({1.275f, t * .3f, z + .078f}, {.006f, .6f, .15f}, paint, .002f);
            g.digits("4080", {t * .42f, t * (w + .0085f), z + .03f}, X * -t, Z, .09f, paper);
            g.rod({1.27f, t * .2f, z}, {1.27f, t * .2f, z + railH}, r * .9f, rails, 12);
        }
        // Sprung half-height saloon gate with a top bar.
        g.rod({-1.27f, -w, z + railH}, {-1.27f, w, z + railH}, r, rails, 14);
        for (float h : {.3f, .58f, .95f})
            g.rod({-1.285f, -w + .05f, z + h}, {-1.285f, w - .05f, z + h}, .014f, second, 12);
        for (float y : {-w + .06f, 0.f, w - .06f})
            g.rod({-1.285f, y, z + .2f}, {-1.285f, y, z + 1.0f}, .014f, second, 12);
        g.box({-1.297f, w - .06f, z + .78f}, {.025f, .05f, .09f}, black, .006f);

        // Joystick box hooked over the forward starboard rail.
        auto c = group("Platform controls", control)
                     .local(at({.98f, -w + .12f, z + railH - .07f}) * Mat4::rotation_z(.05f));
        c.profile(fillet({{-.14f, -.1f}, {.14f, -.1f}, {.14f, .06f}, {-.14f, .02f}}, .02f, 3), -.09f, .11f, second,
                  .01f);
        c.local(at({0, .01f, .047f}) * Mat4::rotation_y(-.142f)).box({}, {.25f, .17f, .006f}, black, .002f);
        c.cone({-.05f, .04f, .04f}, {-.05f, .04f, .072f}, .026f, .012f, black, 20);
        c.rod({-.05f, .04f, .06f}, {-.056f, .04f, .15f}, .008f, black, 12);
        c.rod({-.056f, .04f, .14f}, {-.06f, .04f, .2f}, .0165f, black, 16);
        c.rod({.07f, .05f, .05f}, {.07f, .05f, .078f}, .009f, bright, 12);
        c.rod({.07f, .05f, .078f}, {.07f, .05f, .093f}, .021f, stop, 20);
        for (int i = 0; i < 4; i++)
            c.rod({-.02f + .035f * i, -.04f, .046f}, {-.02f + .035f * i, -.04f, .07f}, .0055f, bright, 8);
        for (float x : {-.1f, .1f})
            c.pipe({{x, -.09f, .0f}, {x, -.14f, .04f}, {x, -.14f, .1f}, {x, -.105f, .1f}}, .006f, steel, .02f);
        c.pipe({{-.14f, .02f, -.06f}, {-.3f, .03f, -.12f}, {-.33f, .01f, -.7f}, {-.42f, -.02f, -1.0f}}, .011f,
               hose, .15f, 10);
        c.pipe({{.14f, .0f, -.07f}, {.2f, .0f, -.07f}}, .012f, hose, .02f);
        // Manual canister, tool bag and a coil of flex left on the deck.
        auto d = group("Deck clutter", platform);
        d.box({.2f, w - .065f, z + .42f}, {.24f, .06f, .3f}, paper, .012f);
        d.box({.2f, w - .098f, z + .47f}, {.17f, .003f, .09f}, label, 0);
        d.box({-.72f, .33f, z + .1f}, {.44f, .21f, .19f}, toolbox, .014f);
        d.box({-.72f, .33f, z + .2f}, {.45f, .22f, .025f}, toolbox, .008f);
        d.pipe(
            {{-.82f, .33f, z + .21f}, {-.82f, .33f, z + .26f}, {-.62f, .33f, z + .26f}, {-.62f, .33f, z + .21f}},
            .009f, black, .03f);
        for (int i = 0; i < 6; i++) {
            Path coil;
            float rad = .12f + .012f * (i % 3);
            for (int j = 0; j <= 30; j++)
                coil.push_back({-.35f + rad * std::cos(kTwoPi * j / 30), -.28f + rad * std::sin(kTwoPi * j / 30),
                                z + .012f + .011f * (i / 2) + .004f * std::sin(j * .9f + i)});
            d.pipe(coil, .0065f, second, .01f, 7);
        }
        d.pipe({{-.23f, -.28f, z + .015f},
                {-.1f, -.12f, z + .008f},
                {.12f, -.2f, z + .008f},
                {.3f, -.05f, z + .008f}},
               .0065f, second, .12f, 7);
        g.as(light).rod({1.22f, w, z + railH + .01f}, {1.22f, w, z + railH + .03f}, .03f, black, 18);
    }

    // Hardstanding panel with tooled joints, aggregate-coloured wear, tyre
    // scuffs and drips beneath the pump tray.
    void hardstand() {
        constexpr float hx = 2.1f, hy = 1.3f, cell = .029f;
        auto& m = asset.meshes.emplace_back();
        m.name = "Concrete slab";
        m.default_material = concrete;
        m.default_part = slab;
        m.albedo_blend = 1;
        Vec3 shift = Rng(seed.child("slab")).unit_sphere() * 21;
        int nx = int(2 * hx / cell), ny = int(2 * hy / cell);
        Vec3 dry = lib(concrete).reflectance.to_linear_srgb();
        for (int j = 0; j <= ny + 2; j++)
            for (int i = 0; i <= nx + 2; i++) {
                // The outer ring drops vertically to form the buried edge.
                float x = hx * (2.f * (std::clamp(i, 1, nx + 1) - 1) / nx - 1),
                      y = hy * (2.f * (std::clamp(j, 1, ny + 1) - 1) / ny - 1);
                bool skirt = i == 0 || j == 0 || i == nx + 2 || j == ny + 2;
                Vec3 p{x, y, 0}, q = p + shift;
                float joint = bell(x / .011f);
                float lip =
                    std::max(smoothstep(hx - .03f, hx, std::abs(x)), smoothstep(hy - .03f, hy, std::abs(y)));
                float spall = lip * smoothstep(.1f, .45f, gradient_noise(q * 9));
                p.z = -.007f * joint - .006f * lip * lip - .014f * spall + .0012f * fbm(q * 3, 3) - .0006f;
                if (skirt) p.z = -.26f;
                m.positions.push_back(p);
                float tone = 1 + .22f * fbm(q * 1.2f, 4) + .13f * gradient_noise(q * 24);
                float scuff = 0;
                for (float s : sides) {
                    float lane = std::abs(y - s * (track + .05f * std::sin(x * 1.3f)));
                    scuff = std::max(
                        scuff, bell(lane / .11f) *
                                   smoothstep(-.25f, .4f, gradient_noise(Vec3{x * 1.4f, y * 26, 3} + shift)));
                }
                float drip = 0;
                for (int d = 0; d < 9; d++) {
                    Rng rng(seed.child("drip", d));
                    float cx = rng.range(-1.6f, .8f), cy = rng.range(-1.0f, .5f), rad = rng.range(.02f, .13f);
                    drip = std::max(
                        drip, .7f * smoothstep(1.1f, .6f,
                                               std::hypot(x - cx, y - cy) / rad + .5f * gradient_noise(q * 13)));
                }
                // A single shrinkage crack wanders off the joint.
                float path = .42f + .16f * fbm(Vec3{y * 1.5f, 2, 5} + shift, 4) + .3f * y;
                float crack = bell((x - path) / .006f) * smoothstep(-.35f, -.1f, y);
                float dirt = saturate(.55f * lip + joint + .2f * worn * smoothstep(.1f, .5f, fbm(q * 2.1f, 3)));
                Vec3 rgb =
                    dry * tone * (1 - .42f * scuff * worn) * (1 - drip * (.35f + .5f * worn)) * (1 - .75f * crack);
                rgb = lerp(rgb, soil.rgb * .62f, .75f * dirt);
                rgb = lerp(rgb, {.27f, .235f, .19f}, .4f * spall);
                float damp = 1 - .42f * wet * smoothstep(-.3f, .3f, fbm(q * .9f, 3) + wet - .4f);
                rgb = rgb * damp;
                m.vertex_albedo.push_back(Vec4(clamp(rgb, .01f, .8f), luminance(rgb) * 1.13f));
                if (i == nx + 2 || j == ny + 2) continue;
                uint32_t a = j * (nx + 3) + i, b = a + 1, d = a + nx + 3, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        m.attrs.resize(m.positions.size());

        auto margin = [&](float x, float y) {
            Vec3 p{x, y, 0};
            float under = smoothstep(.1f, -.02f, std::max(std::abs(x) - hx, std::abs(y) - hy));
            return lerpf(-.03f + .03f * fbm(p * 2.2f, 4) + .008f * gradient_noise(p * 13), -.12f, under);
        };
        ground(apron, {}, 3.05f, 2.25f, .05f, mat_id(B::GravelRoad), margin);
        CurveSet green, dead;
        green.material = mat_id(B::LiveGrass);
        dead.material = mat_id(B::DryGrass);
        green.part = dead.part = apron;
        float lush = std::exp(-std::pow((env.season - .42f) / .24f, 2.f));
        for (int i = 0; i < 120; i++) {
            // Weeds find the joint between slab and gravel.
            Rng rng(seed.child("weed", i));
            bool end = rng.chance(.4f);
            float u = rng.range(-1, 1), s = rng.chance(.5f) ? 1.f : -1.f, off = std::abs(rng.normal(.015f, .07f));
            Vec3 p = end ? Vec3{s * (hx + off), u * hy, 0} : Vec3{u * hx, s * (hy + off), 0};
            if (gradient_noise(p * 1.4f + shift) < -.02f) continue;
            p.z = margin(p.x, p.y) - .01f;
            float size = rng.range(.03f, .13f) * (1 - .6f * env.snow_load);
            int blades = rng.range_int(6, 15);
            for (int j = 0; j < blades; j++) {
                Vec2 o = rng.disk();
                float h = size * rng.range(.5f, 1.2f), w = rng.range(.0009f, .002f), tint = rng.range(-.8f, .8f);
                Vec3 b0 = p + Vec3{o.x, o.y, 0} * .02f, lean{o.x * h * .7f, o.y * h * .7f, 0};
                (rng.chance(.25f + .6f * lush) ? green : dead)
                    .add_strand({b0, b0 + lean * .3f + Z * h * .6f, b0 + lean + Z * h * .9f}, {w, w * .8f, .0002f},
                                tint);
            }
        }
        for (auto* c : {&green, &dead})
            if (!c->empty()) asset.curves.push_back(std::move(*c));
    }
    const PhysicalMaterial& lib(Mat id) const { return asset.custom_materials.get(id); }

    void build() {
        wheels();
        chassis();
        stack();
        deck();
        size_t machine = asset.meshes.size();
        for (auto& m : asset.meshes) tessellate(m, .15f);
        hardstand();
        bake();
        for (size_t i = 0; i < machine; i++) grime(asset.meshes[i], .8f);
        grime(asset.prototypes[0].meshes[0], .8f, .31f);
        asset.terrain_hint.preferred_camera_dist = 0;
        asset.terrain_hint.preferred_target_z = .5f * overall;
        asset.terrain_hint.grass_density = .25f;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 3150;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "scissor_aerial_lift";
    out.category = "vehicle.construction";
    ScissorLift machine{{out, seed, env, params, {{.22f, .185f, .142f}, .26f, .2f, .16f}}};
    machine.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "scissor_aerial_lift", "vehicle.construction",
    "Electric scissor lift with solved pantograph stack, diamond-plate platform and guardrails on a slab",
    generate_asset)
