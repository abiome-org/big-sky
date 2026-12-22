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

// Rigid-frame electric/mechanical drive hauler, 14.5 x 8.5 x 7.4 m. +X is the
// radiator end; the operator sits on the +Y side of the upper deck.
struct HaulTruck : Machine {
    static constexpr float front = 3.25f, rear = -3.3f, hub = 1.845f;
    static constexpr float deckZ = 4.95f, tail = -7.2f;
    float heap = saturate(params.get_float("payload", 1));

    PartId chassis = asset.register_part("Box-section main frame", "vehicle.chassis");
    PartId body = asset.register_part("Dump body and canopy", "vehicle.cargo_body");
    PartId hood = asset.register_part("Radiator and engine enclosure", "vehicle.body");
    PartId deck = asset.register_part("Upper deck and cabinets", "vehicle.deck");
    PartId access = asset.register_part("Stairway, ladders and handrails", "vehicle.access");
    PartId cab = asset.register_part("Operator cab", "vehicle.cab");
    PartId glass = asset.register_part("Cab glazing", "vehicle.glass");
    PartId tyre = asset.register_part("59/80R63 earthmover tyre", "vehicle.tire");
    PartId wheel = asset.register_part("Rim, hub and final drive", "vehicle.wheel");
    PartId hydraulic = asset.register_part("Struts, hoists and tanks", "vehicle.hydraulics");
    PartId light = asset.register_part("Lamps and markers", "vehicle.lamp");
    PartId ore = asset.register_part("Run-of-mine ore", "cargo.rock");
    PartId road = asset.register_part("Haul road", "ground.gravel");

    Vec3 coat() const {
        auto name = params.get_string("color", "yellow");
        if (name == "white") return {.55f, .54f, .5f};
        if (name == "orange") return {.55f, .15f, .018f};
        return {.64f, .285f, .006f};
    }
    Mat paint = enamel("mining_yellow", coat(), .62f);
    Mat bodyPaint = enamel("body_yellow", coat() * .9f, .56f);
    Mat rail = enamel("safety_yellow", {.72f, .4f, .008f}, .66f);
    Mat white = enamel("cab_white", {.56f, .55f, .52f}, .6f);
    Mat grey = enamel("deck_grey", {.105f, .108f, .108f}, .14f);
    Mat extinguisher = enamel("extinguisher_red", {.42f, .018f, .014f}, .4f);
    Mat window = glazing("tinted_cab_glass", .55f);
    Mat wear = scoured("abraded_liner", {.2f, .18f, .158f}, .24f, .45f);
    Mat cone = finish("traffic_cone_pvc", {.6f, .09f, .015f}, .55f, .5f);
    Mat band = finish("retroreflective_band", {.62f, .63f, .62f}, .62f, .35f, 0, .4f);
    Mat rock = quarry();

    Mat quarry() {
        auto m = asset.custom_materials.get(mat_id(B::GravelRoad));
        m.name = "blasted_ore";
        Vec3 c{.185f, .132f, .098f};
        float nir = .235f;
        if (params.get_string("ore", "iron") == "copper") {
            c = {.2f, .195f, .175f};
            nir = .22f;
        }
        m.reflectance = Spectrum12::from_rgb_and_nir(c, nir);
        m.bump_scale = 19;
        m.bump_strength = .3f;
        return asset.custom_materials.register_material(m);
    }

    // --- running gear -----------------------------------------------------
    void wheels() {
        Tire t{1.9f, 1.36f, .82f, .088f, 38, .62f, .66f, .07f, .062f};
        t.blocks = true;
        for (bool steer : {true, false}) {
            Prototype p;
            p.name = steer ? "Steer wheel" : "Drive wheel";
            auto& m = p.meshes.emplace_back();
            m.name = p.name;
            Kit k{m, wheel};
            t.build(k.as(tyre), rubber, 96);
            // +Y is outboard. Five-piece rim: flange, bead band and gutter.
            float r = t.rim, e = .5f * t.width;
            k.lathe({{-e * .82f, r * .9f},
                     {-e * .82f, r * 1.1f},
                     {-e * .74f, r * 1.1f},
                     {-e * .7f, r * .985f},
                     {e * .7f, r * .985f},
                     {e * .74f, r * 1.1f},
                     {e * .82f, r * 1.1f},
                     {e * .83f, r * 1.05f},
                     {e * .8f, r * 1.02f},
                     {e * .8f, r * .965f},
                     {e * .7f, r * .93f},
                     {-e * .7f, r * .9f}},
                    paint, 88);
            k.lathe({{e * .815f, r * 1.0f}, {e * .845f, r * .99f}, {e * .845f, r * .965f}, {e * .8f, r * .955f}},
                    steel, 88);
            if (steer) {
                k.lathe({{.18f, r * .93f},
                         {.3f, r * .9f},
                         {.33f, r * .84f},
                         {.33f, r * .74f},
                         {.42f, r * .69f},
                         {.44f, r * .5f},
                         {.5f, r * .47f},
                         {.53f, r * .3f},
                         {.53f, 0}},
                        paint, 72);
                k.bolts(Y * .325f, Y, r * .79f, 32, .026f, steel);
                k.bolts(Y * .435f, Y, r * .595f, 24, .02f, steel);
                k.bolts(Y * .52f, Y, r * .38f, 12, .017f, steel);
                k.rod(Y * .52f, Y * .575f, r * .15f, black, 24);
            } else {
                k.lathe({{.02f, r * .93f},
                         {.05f, r * .86f},
                         {.05f, r * .75f},
                         {.2f, r * .7f},
                         {.38f, r * .68f},
                         {.42f, r * .62f},
                         {.42f, r * .46f},
                         {.5f, r * .42f},
                         {.52f, r * .2f},
                         {.52f, 0}},
                        paint, 72);
                k.bolts(Y * .045f, Y, r * .805f, 40, .026f, steel);
                k.bolts(Y * .415f, Y, r * .55f, 28, .02f, steel);
                k.bolts(Y * .505f, Y, r * .3f, 10, .017f, steel);
                for (int i = 0; i < 3; i++) {
                    Vec3 c = polar(kTwoPi * i / 3 + .5f, r * .5f);
                    k.rod(c + Y * .4f, c + Y * .47f, .035f, steel, 12);
                }
            }
            // Valve stem clipped to the rim.
            k.pipe({polar(.4f, r * .9f, .1f), polar(.4f, r * .88f, .44f), polar(.4f, r * 1.0f, .56f)}, .012f,
                   steel);
            uint32_t id = asset.add_prototype(std::move(p));
            InstanceGroup g;
            g.prototype_index = id;
            auto place = [&](float x, float y, bool flip) {
                g.add(at({x, y, hub - .008f}) * (flip ? Mat4::rotation_z(kPi) : Mat4{}));
            };
            if (steer) {
                place(front, 3.34f, false);
                place(front, -3.34f, true);
            } else {
                for (float s : sides) {
                    place(rear, s * 3.55f, s < 0);
                    place(rear, s * 2.06f, s > 0);
                }
            }
            asset.instances.push_back(std::move(g));
        }
    }

    void frame() {
        auto k = group("Frame and axles", chassis);
        for (float s : sides) {
            k.profile({{-4.7f, 2.35f},
                       {-4.3f, 1.95f},
                       {-1.6f, 1.75f},
                       {1.5f, 1.45f},
                       {5.9f, 1.4f},
                       {5.9f, 2.1f},
                       {1.6f, 2.35f},
                       {-1.5f, 2.75f},
                       {-4.4f, 2.95f},
                       {-4.75f, 2.8f}},
                      s * .82f, s * 1.18f, paint, .03f);
            // Front strut tower and rear lateral mount.
            k.profile({{2.7f, 1.6f}, {4.0f, 1.6f}, {3.9f, 3.9f}, {3.2f, 4.2f}, {2.6f, 3.4f}}, s * 1.1f, s * 1.75f,
                      paint, .04f);
            k.box({-4.45f, s * 1.0f, 2.85f}, {.5f, .5f, .55f}, paint, .04f);
            k.rod({-4.55f, s * .7f, 3.12f}, {-4.55f, s * 1.32f, 3.12f}, .15f, steel, 20);
        }
        for (float x : {-4.4f, -1.1f, 1.3f, 5.3f})
            k.rod({x, -1, x < 0 ? 2.45f : 1.85f}, {x, 1, x < 0 ? 2.45f : 1.85f}, .3f, paint, 24);
        // Rear axle: banjo, spindles and the bolted access cover.
        auto axle = k.local(at({rear, 0, hub}));
        axle.lathe({{-2.6f, .46f},
                    {-1.4f, .46f},
                    {-1.15f, .62f},
                    {-.6f, .84f},
                    {0, .95f},
                    {.6f, .84f},
                    {1.15f, .62f},
                    {1.4f, .46f},
                    {2.6f, .46f}},
                   paint, 48);
        axle.rod({-.8f, 0, 0}, {-1.04f, 0, 0}, .58f, paint, 40);
        axle.rod({-1.03f, 0, 0}, {-1.09f, 0, 0}, .5f, grey, 40);
        axle.bolts({-1.04f, 0, 0}, -X, .54f, 24, .022f, steel);
        axle.profile({{.5f, -.35f}, {3.1f, .1f}, {3.1f, .5f}, {.5f, .5f}}, -.35f, .35f, paint, .05f);
        // Steering linkage and spindles.
        k.rod({front, -2.7f, hub}, {front, 2.7f, hub}, .3f, paint, 28);
        k.rod({2.35f, -2.35f, 1.55f}, {2.35f, 2.35f, 1.55f}, .075f, steel, 16);
        for (float s : sides) {
            k.as(hydraulic).ram({1.3f, s * 1.25f, 1.5f}, {2.4f, s * 2.2f, 1.5f}, .1f, .6f, black, chrome, steel,
                                Z);
            // Suspension: front king-post struts, inclined rear struts.
            auto h = k.as(hydraulic);
            h.rod({front, s * 2.15f, 1.6f}, {front - .12f, s * 1.95f, 3.1f}, .27f, paint, 32);
            h.rod({front - .12f, s * 1.95f, 3.1f}, {front - .15f, s * 1.9f, 3.45f}, .215f, chrome, 32);
            h.rod({front - .15f, s * 1.9f, 3.4f}, {front - .25f, s * 1.78f, 4.3f}, .29f, paint, 32);
            h.ram({-3.9f, s * .95f, 1.7f}, {-4.45f, s * 1.0f, 2.9f}, .2f, .6f, paint, chrome, steel);
            // Three-stage body hoists.
            Vec3 a{-.75f, s * 1.45f, 1.55f}, b{.15f, s * 1.45f, 3.75f};
            h.rod(a, lerp(a, b, .62f), .26f, black, 32);
            h.rod(lerp(a, b, .6f), lerp(a, b, .66f), .28f, black, 32);
            h.rod(lerp(a, b, .66f), lerp(a, b, .8f), .21f, chrome, 28);
            h.rod(lerp(a, b, .8f), b, .16f, chrome, 28);
            for (Vec3 e : {a, b}) h.rod(e - Y * .3f, e + Y * .3f, .16f, steel, 20);
        }
        // Mud and grease thrown up under the engine.
        k.box({4.3f, 0, 1.62f}, {3.0f, 1.62f, .5f}, black, .08f);
        k.rod({1.2f, 0, 2.0f}, {-2.3f, 0, 1.95f}, .16f, steel, 20);
    }

    void tanks() {
        auto k = group("Side tanks and bottles", hydraulic);
        // Fuel tank to starboard, hoist/steering reservoirs to port.
        k.section(
            fillet(
                {{-1.35f, 1.15f}, {-2.75f, 1.15f}, {-2.95f, 1.5f}, {-2.95f, 2.85f}, {-2.7f, 3.1f}, {-1.35f, 3.1f}},
                .22f),
            -1.05f, 1.02f, paint, .05f);
        for (float x : {-.62f, .58f})
            k.section(fillet({{-1.32f, 1.12f},
                              {-2.77f, 1.12f},
                              {-2.98f, 1.48f},
                              {-2.98f, 2.87f},
                              {-2.72f, 3.13f},
                              {-1.32f, 3.13f}},
                             .22f),
                      x - .05f, x + .05f, black, .012f);
        k.rod({-.1f, -2.4f, 3.05f}, {-.1f, -2.4f, 3.24f}, .1f, black, 20);
        struct Drum {
            float z, y, r;
        };
        for (Drum d : {Drum{1.72f, 2.1f, .52f}, Drum{2.72f, 1.95f, .42f}}) {
            auto t = k.local(at({0, d.y, d.z}) * Mat4::rotation_z(-kHalfPi));
            float e = 1.02f;
            t.lathe({{-e, 0},
                     {-e, d.r * .72f},
                     {-e + .05f, d.r * .92f},
                     {-e + .13f, d.r},
                     {e - .13f, d.r},
                     {e - .05f, d.r * .92f},
                     {e, d.r * .72f},
                     {e, 0}},
                    paint, 56);
            for (float x : {-.6f, .6f}) {
                t.lathe({{x - .05f, d.r}, {x - .045f, d.r + .018f}, {x + .045f, d.r + .018f}, {x + .05f, d.r}},
                        black, 56);
                k.box({x, d.y - .1f, d.z - d.r - .06f}, {.16f, d.r * 1.5f, .24f}, paint, .02f);
            }
            k.rod({1.0f, d.y, d.z}, {1.07f, d.y, d.z}, d.r * .36f, steel, 24);
            k.bolts({1.03f, d.y, d.z}, X, d.r * .3f, 8, .014f, bright);
            // Sight gauge and filler.
            k.box({-.2f, d.y + d.r * .98f, d.z}, {.07f, .05f, .36f}, bright, .01f);
        }
        k.pipe({{.8f, 1.95f, 2.3f}, {1.2f, 1.7f, 2.3f}, {1.35f, 1.3f, 2.4f}, {2.2f, 1.25f, 2.5f}}, .045f, hose,
               .2f);
        k.pipe({{.6f, 2.05f, 2.24f}, {1.25f, 1.8f, 2.15f}, {1.45f, 1.35f, 2.2f}, {2.3f, 1.25f, 2.3f}}, .045f, hose,
               .2f);
        for (int i = 0; i < 4; i++)
            k.pipe({{-.95f, 1.6f + .11f * i, 2.35f},
                    {-1.3f, 1.4f + .08f * i, 2.45f},
                    {-1.5f, 1.25f, 2.7f + .05f * i},
                    {-2.8f, 1.22f, 2.8f + .06f * i}},
                   .032f, hose, .15f);
        // Nitrogen accumulators and grease canister.
        for (int i = 0; i < 3; i++) {
            float x = -.55f + .42f * i;
            k.rod({x, 1.42f, 3.12f}, {x, 1.42f, 3.62f}, .13f, black, 20);
            k.cone({x, 1.42f, 3.62f}, {x, 1.42f, 3.7f}, .13f, .05f, black, 20);
        }
    }

    // --- engine enclosure and front ---------------------------------------
    void radiator() {
        auto k = group("Radiator and engine enclosure", hood);
        k.profile({{1.9f, 2.45f}, {5.7f, 2.2f}, {5.7f, 4.86f}, {1.9f, 4.86f}}, -1.42f, 1.42f, paint, .04f);
        // Side access doors with louvres.
        for (float s : sides)
            for (int d = 0; d < 3; d++) {
                float x = 2.65f + 1.05f * d;
                k.box({x, s * 1.44f, 3.65f}, {.94f, .05f, 1.9f}, paint, .015f);
                for (int i = 0; i < 9; i++)
                    k.local(at({x, s * 1.475f, 3.15f + .12f * i}) * Mat4::rotation_x(s * .6f))
                        .box({}, {.72f, .015f, .075f}, black, .003f);
                k.box({x + .38f, s * 1.48f, 3.0f}, {.04f, .03f, .16f}, steel, .008f);
            }
        // Radiator core sits in a deep shroud behind vertical bars.
        float x = 5.7f, w = 1.62f, lo = 2.02f, hi = 4.84f;
        for (float s : sides) k.box({x + .16f, s * (w - .09f), (lo + hi) / 2}, {.42f, .18f, hi - lo}, paint, .03f);
        k.box({x + .16f, 0, hi - .1f}, {.42f, 2 * w - .3f, .2f}, paint, .03f);
        k.box({x + .16f, 0, lo + .12f}, {.42f, 2 * w - .3f, .24f}, paint, .03f);
        k.box({x + .02f, 0, (lo + hi) / 2}, {.04f, 2 * w - .3f, hi - lo - .3f}, dark, 0);
        for (int i = 0; i < 31; i++) {
            float y = lerpf(-w + .24f, w - .24f, i / 30.f);
            k.box({x + .24f, y, (lo + hi) / 2}, {.075f, .026f, hi - lo - .4f}, black, .006f);
        }
        for (int i = 0; i < 5; i++)
            k.box({x + .29f, 0, lerpf(lo + .45f, hi - .4f, i / 4.f)}, {.035f, 2 * w - .36f, .055f}, black, .008f);
        k.box({x + .33f, 0, 4.5f}, {.06f, .95f, .34f}, black, .015f);
        k.digits("407", {x + .362f, -.3f, 4.39f}, Y, Z, .22f, band);

        // Bumper / front frame horn with chevrons.
        auto c = k.as(chassis);
        c.section(fillet({{-2.55f, 1.35f}, {2.55f, 1.35f}, {2.55f, 1.98f}, {-2.55f, 1.98f}}, .1f), 5.8f, 6.62f,
                  paint, .04f);
        c.box({5.9f, 0, 1.2f}, {.6f, 2.3f, .4f}, paint, .04f);
        for (int i = 0; i < 12; i++) {
            float y = -2.46f + .42f * i;
            c.section({{y, 1.42f}, {y + .2f, 1.42f}, {y + .4f, 1.9f}, {y + .2f, 1.9f}}, 6.615f, 6.626f, black,
                      .002f);
        }
        for (float s : sides) {
            c.section({{s * .85f, .95f}, {s * 1.15f, .95f}, {s * 1.2f, 1.4f}, {s * .8f, 1.4f}}, 6.0f, 6.2f, steel,
                      .02f);
            // Air cleaners: paired canisters under the deck beside the core.
            for (float dy : {0.f, .7f}) {
                Vec3 p{5.35f, s * (2.02f + dy), 4.35f};
                auto a = k.local(at(p) * Mat4::rotation_z(-kHalfPi));
                a.lathe(
                    {{-.55f, 0}, {-.55f, .3f}, {.36f, .3f}, {.4f, .325f}, {.47f, .325f}, {.5f, .29f}, {.52f, 0}},
                    grey, 40);
                a.lathe({{.5f, .1f}, {.56f, .09f}, {.56f, 0}}, steel, 20);
                k.pipe({p + X * -.5f, p + Vec3{-.9f, 0, -.05f}, p + Vec3{-1.1f, -s * .5f, -.3f}}, .13f, black,
                       .25f, 14);
                k.cone(p + Vec3{.1f, 0, -.3f}, p + Vec3{.1f, 0, -.5f}, .09f, .04f, black, 14);
            }
        }
    }

    // --- access -----------------------------------------------------------
    void guard(Kit k, const Path& foot, float spacing = 1.15f) const {
        Path top, mid;
        for (Vec3 p : foot) {
            top.push_back(p + Z * 1.08f);
            mid.push_back(p + Z * .56f);
        }
        k.pipe(top, .029f, rail, .12f, 10);
        k.pipe(mid, .022f, rail, .1f, 8);
        for (size_t i = 1; i < foot.size(); i++) {
            float len = length(foot[i] - foot[i - 1]);
            int n = std::max(1, int(len / spacing + .5f));
            for (int j = i == 1 ? 0 : 1; j <= n; j++) {
                float t = float(j) / n;
                if (j == n && i + 1 < foot.size()) t -= .1f / len;
                Vec3 p = lerp(foot[i - 1], foot[i], t);
                k.rod(p, p + Z * 1.08f, .026f, rail, 10);
                k.box(p + Z * .012f, {.11f, .11f, .022f}, rail, .004f);
            }
        }
    }
    void grating(Kit k, Vec3 lo, Vec3 hi, float pitch) const {
        // Bearing bars run along X.
        int n = std::max(2, int((hi.y - lo.y) / pitch));
        for (int i = 0; i <= n; i++)
            k.box({(lo.x + hi.x) / 2, lerpf(lo.y, hi.y, float(i) / n), (lo.z + hi.z) / 2},
                  {hi.x - lo.x, .007f, hi.z - lo.z}, steel, 0);
        int m = std::max(2, int((hi.x - lo.x) / .1f));
        for (int i = 0; i <= m; i++)
            k.box({lerpf(lo.x, hi.x, float(i) / m), (lo.y + hi.y) / 2, hi.z - .006f}, {.008f, hi.y - lo.y, .012f},
                  steel, 0);
    }
    void stairs() {
        auto k = group("Radiator stairway", access);
        // One flight climbs from the starboard bumper landing to the port deck.
        Vec3 a{6.66f, -1.95f, 2.0f}, b{6.66f, 1.75f, deckZ - .03f};
        for (float s : sides) {
            Vec3 o = X * s * .36f;
            k.bar(a + o - Y * .1f, b + o + Y * .1f, .035f, .24f, paint, .008f);
        }
        constexpr int steps = 13;
        for (int i = 1; i <= steps; i++) {
            Vec3 p = lerp(a, b, float(i) / (steps + .4f));
            grating(k, p + Vec3{-.34f, -.13f, -.035f}, p + Vec3{.34f, .13f, 0}, .034f);
            k.box(p + Vec3{0, -.135f, -.018f}, {.68f, .02f, .045f}, rail, .003f);
        }
        for (float s : sides) {
            Path top, mid;
            Vec3 o = X * s * .38f;
            top = {a + o + Vec3{0, -.45f, 0}, a + o + Vec3{0, -.45f, 1.0f}, a + o + Z * 1.02f, b + o + Z * 1.05f};
            mid = {a + o + Vec3{0, -.45f, .52f}, a + o + Z * .54f, b + o + Z * .55f};
            k.pipe(top, .028f, rail, .14f, 10);
            k.pipe(mid, .021f, rail, .12f, 8);
            for (int i = 0; i <= 4; i++) {
                Vec3 p = lerp(a, b, i / 4.f) + o;
                k.rod(p, p + Z * 1.03f, .025f, rail, 10);
            }
        }
        // Landings on the bumper and the suspended boarding ladders.
        grating(k, {6.28f, -2.55f, 1.96f}, {7.02f, -1.9f, 2.0f}, .04f);
        grating(k, {6.28f, 1.7f, deckZ - .06f}, {7.02f, 2.5f, deckZ - .02f}, .04f);
        k.bar({6.28f, 2.1f, deckZ - .1f}, {7.02f, 2.1f, deckZ - .1f}, .06f, .1f, paint);
        for (float s : sides) {
            for (float dx : {-.27f, .27f}) {
                k.box({6.55f + dx, s * 2.66f, 1.25f}, {.05f, .07f, 1.5f}, paint, .008f);
                k.pipe({{6.55f + dx, s * 2.66f, 1.9f},
                        {6.55f + dx, s * 2.66f, 2.95f},
                        {6.55f + dx, s * 2.3f, 2.95f},
                        {6.55f + dx, s * 2.3f, 1.98f}},
                       .025f, rail, .14f, 10);
            }
            for (int i = 0; i < 5; i++)
                k.box({6.55f, s * 2.66f, .56f + .32f * i}, {.52f, .13f, .035f}, rail, .006f);
        }
    }

    void platform() {
        auto k = group("Upper deck", deck);
        // Folded decking with a raised checker pattern and a yellow edge angle.
        float x0 = 1.95f, x1 = 6.18f, w = 4.12f;
        k.plan(fillet({{x0, -w}, {x1 - .5f, -w}, {x1, -w + .5f}, {x1, w - .5f}, {x1 - .5f, w}, {x0, w}}, .12f),
               deckZ - .14f, deckZ, grey, .015f);
        Outline edge{{x0, -w}, {x1 - .5f, -w}, {x1, -w + .5f}, {x1, w - .5f}, {x1 - .5f, w}, {x0, w}};
        for (size_t i = 1; i < edge.size(); i++)
            k.bar({edge[i - 1].x, edge[i - 1].y, deckZ - .06f}, {edge[i].x, edge[i].y, deckZ - .06f}, .05f, .26f,
                  paint, .01f);
        for (float s : sides) {
            for (float x : {2.3f, 3.6f, 4.9f})
                k.box({x, s * 2.75f, deckZ - .24f}, {.14f, 2.7f, .22f}, paint, .015f);
            // Fender drops ahead of and behind the steer tyre.
            k.box({5.72f, s * 3.38f, 4.4f}, {.05f, 1.42f, .85f}, paint, .012f);
            k.bar({1.75f, s * 1.5f, 3.7f}, {2.2f, s * 3.8f, deckZ - .2f}, .16f, .2f, paint, .02f);
        }
        auto r = k.as(access);
        guard(r, {{6.12f, 1.72f - 3.5f, deckZ},
                  {6.12f, -w + .52f, deckZ},
                  {5.66f, -w + .06f, deckZ},
                  {x0 + .5f, -w + .06f, deckZ}});
        guard(r, {{6.12f, 2.55f, deckZ},
                  {6.12f, w - .52f, deckZ},
                  {5.66f, w - .06f, deckZ},
                  {x0 + .5f, w - .06f, deckZ}});
        guard(r, {{6.12f, 1.62f, deckZ}, {6.12f, -1.78f, deckZ}});

        // Dynamic-brake resistor grids and the drive-control cabinet.
        k.box({3.0f, -2.75f, deckZ + .82f}, {1.55f, 2.0f, 1.62f}, paint, .03f);
        for (int i = 0; i < 2; i++) {
            float y = -3.2f + .92f * i;
            k.box({3.785f, y, deckZ + .85f}, {.03f, .82f, 1.3f}, dark, .004f);
            for (int j = 0; j < 15; j++)
                k.local(at({3.81f, y, deckZ + .28f + .083f * j}) * Mat4::rotation_y(.6f))
                    .box({}, {.07f, .8f, .01f}, black, 0);
        }
        for (int i = 0; i < 2; i++) {
            k.box({2.62f + .76f * i, -3.765f, deckZ + .85f}, {.7f, .035f, 1.42f}, paint, .012f);
            k.box({2.9f + .76f * i, -3.79f, deckZ + .85f}, {.04f, .03f, .2f}, steel, .006f);
        }
        k.box({3.1f, -.35f, deckZ + .5f}, {1.5f, 1.9f, .98f}, paint, .03f);
        for (int i = 0; i < 8; i++)
            k.box({3.1f, -1.02f + .19f * i, deckZ + 1.0f}, {1.2f, .05f, .03f}, black, .004f);
        // Coolant shunt tank and the fire-suppression bottles.
        k.rod({5.25f, -1.25f, deckZ + .34f}, {5.25f, .25f, deckZ + .34f}, .24f, paint, 32);
        for (float y : {-.95f, -.05f}) k.box({5.25f, y, deckZ + .1f}, {.4f, .08f, .22f}, black, .01f);
        for (int i = 0; i < 3; i++) {
            Vec3 p{4.45f, -3.55f + .36f * i, deckZ};
            k.rod(p, p + Z * .72f, .13f, extinguisher, 24);
            k.cone(p + Z * .72f, p + Z * .82f, .13f, .04f, extinguisher, 24);
            k.rod(p + Z * .8f, p + Z * .92f, .03f, bright, 12);
        }
        k.pipe({{4.45f, -3.55f, deckZ + .9f}, {4.45f, -3.2f, deckZ + 1.0f}, {4.45f, -2.83f, deckZ + .9f}}, .015f,
               hose);
        for (float s : sides) {
            // West-coast mirrors on braced arms.
            Vec3 p{6.0f, s * (w - .15f), deckZ + 1.1f};
            k.pipe({p, p + Vec3{.25f, s * .2f, .1f}, p + Vec3{.25f, s * .2f, .95f}}, .022f, black);
            k.box(p + Vec3{.27f, s * .2f, .55f}, {.07f, .36f, .62f}, black, .025f);
            k.pane(p + Vec3{.23f, s * .2f - .15f, .27f}, p + Vec3{.23f, s * .2f + .15f, .27f},
                   p + Vec3{.23f, s * .2f + .15f, .83f}, p + Vec3{.23f, s * .2f - .15f, .83f}, chrome);
        }
    }

    void cabin() {
        auto k = group("Operator cab", cab);
        float x0 = 2.72f, x1 = 4.78f, y0 = 1.12f, y1 = 3.18f, z = deckZ, h = 1.86f, lean = .16f;
        auto wall = [&](float x, float t) { return x + (x > 4 ? -lean * t : 0); };
        k.box({(x0 + x1) / 2, (y0 + y1) / 2, z + .43f}, {x1 - x0, y1 - y0, .84f}, white, .05f);
        for (float x : {x0 + .06f, 3.72f, x1 - .06f})
            for (float y : {y0 + .06f, y1 - .06f}) {
                if (x == 3.72f && y < 2) continue;
                k.bar({x, y, z + .8f}, {wall(x, 1), y, z + h - .1f}, .11f, .13f, white, .02f);
            }
        k.box({(x0 + x1) / 2 - .02f, (y0 + y1) / 2, z + h - .02f}, {x1 - x0 + .32f, y1 - y0 + .26f, .15f}, white,
              .05f);
        auto g = k.as(glass);
        float lo = z + .86f, hi = z + h - .1f;
        g.pane({x1 - .05f, y0 + .11f, lo}, {x1 - .05f, y1 - .11f, lo}, {x1 - lean - .04f, y1 - .11f, hi},
               {x1 - lean - .04f, y0 + .11f, hi}, window);
        g.pane({x0 + .05f, y0 + .11f, lo}, {x0 + .05f, y1 - .11f, lo}, {x0 + .05f, y1 - .11f, hi},
               {x0 + .05f, y0 + .11f, hi}, window);
        for (float y : {y0 + .05f, y1 - .05f})
            g.pane({x0 + .11f, y, lo}, {x1 - .11f, y, lo}, {x1 - lean - .1f, y, hi}, {x0 + .11f, y, hi}, window);
        // Door leaf, seals, handle; wipers across the windscreen.
        k.box({3.25f, y1 + .012f, z + .5f}, {.94f, .035f, .72f}, white, .012f);
        k.box({3.58f, y1 + .04f, z + .72f}, {.16f, .03f, .045f}, black, .008f);
        for (float x : {2.8f, 3.7f}) k.box({x, y1 - .02f, z + 1.4f}, {.02f, .03f, 1.05f}, black, .004f);
        k.box({3.25f, y1 - .02f, lo + .01f}, {.9f, .03f, .025f}, black, .004f);
        k.pipe({{x1 + .0f, 1.75f, lo - .02f}, {x1 - .045f, 2.1f, lo + .5f}}, .012f, black);
        k.bar({x1 - .035f, 1.9f, lo + .28f}, {x1 - .09f, 2.3f, lo + .72f}, .012f, .03f, black, .002f);
        // Seat, console and column read through the glass.
        k.box({3.5f, 2.2f, z + 1.0f}, {.55f, .56f, .16f}, black, .06f);
        k.local(at({3.22f, 2.2f, z + 1.36f}) * Mat4::rotation_y(-.12f)).box({}, {.15f, .52f, .72f}, black, .06f);
        k.box({3.2f, 2.2f, z + 1.76f}, {.1f, .28f, .17f}, black, .04f);
        k.box({4.45f, 2.15f, z + .98f}, {.3f, 1.6f, .28f}, black, .06f);
        k.rod({4.35f, 2.2f, z + .9f}, {4.08f, 2.2f, z + 1.15f}, .035f, black);
        k.pipe({{4.02f, 2.0f, z + 1.12f},
                {4.12f, 2.0f, z + 1.28f},
                {4.12f, 2.4f, z + 1.28f},
                {4.02f, 2.4f, z + 1.12f},
                {4.02f, 2.0f, z + 1.12f}},
               .017f, black, .12f);
        k.box({3.6f, 2.15f, z + .87f}, {1.8f, 1.9f, .02f}, black, 0);
        // Roof beacon, antenna and flag whip.
        Vec3 m{2.95f, 3.05f, z + h + .05f};
        k.rod({4.6f, 3.0f, z + h}, {4.6f, 3.0f, z + h + .05f}, .07f, black, 16);
        k.as(light).rod({4.6f, 3.0f, z + h + .05f}, {4.6f, 3.0f, z + h + .19f}, .055f, amber, 16);
        k.rod(m, m + Vec3{-.35f * env.wind_damage, 0, .3f}, .009f, black, 6);
    }

    // --- dump body --------------------------------------------------------
    static constexpr float bodyW = 3.86f;
    float floorZ(float x) const {
        return x < -5.5f ? 4.52f + .26f * (-5.5f - x) : lerpf(4.52f, 3.72f, saturate((x + 5.5f) / 6.9f));
    }
    float topZ(float x) const {
        return x < -5.6f ? lerpf(5.02f, 6.05f, saturate((x - tail) / 1.6f))
                         : lerpf(6.05f, 7.06f, saturate((x + 5.6f) / 7.4f));
    }
    void dump() {
        auto k = group("Dump body", body);
        float nose = 1.8f;
        for (float s : sides) {
            // Side sheet follows floor and rail, with a liner on the inner face.
            Outline q{{tail, floorZ(tail)},        {-5.5f, floorZ(-5.5f)},    {1.35f, floorZ(1.35f)},
                      {1.85f, floorZ(1.4f) + .4f}, {nose + .45f, topZ(nose)}, {-5.6f, topZ(-5.6f)},
                      {tail, topZ(tail)}};
            k.profile(q, s * (bodyW - .06f), s * bodyW, bodyPaint, .012f);
            Outline inner = q;
            for (auto& p : inner) p.y -= p.y > 4.9f ? .1f : 0;
            k.profile(inner, s * (bodyW - .072f), s * (bodyW - .061f), wear, .002f);
            // Top rail box, floor sill and tapered vertical bolsters.
            k.bar({tail, s * (bodyW + .02f), topZ(tail) - .02f}, {-5.6f, s * (bodyW + .02f), topZ(-5.6f)}, .3f,
                  .26f, bodyPaint, .03f);
            k.bar({-5.62f, s * (bodyW + .02f), topZ(-5.6f)}, {nose + .5f, s * (bodyW + .02f), topZ(nose + .1f)},
                  .3f, .28f, bodyPaint, .03f);
            k.bar({-5.5f, s * (bodyW + .05f), floorZ(-5.5f) + .06f},
                  {1.4f, s * (bodyW + .05f), floorZ(1.4f) + .06f}, .24f, .3f, bodyPaint, .03f);
            k.bar({tail, s * (bodyW + .05f), floorZ(tail) + .06f},
                  {-5.48f, s * (bodyW + .05f), floorZ(-5.5f) + .06f}, .24f, .3f, bodyPaint, .03f);
            for (int i = 0; i < 9; i++) {
                float x = lerpf(-6.55f, 1.45f, i / 8.f), a = floorZ(x) + .1f, b = topZ(x) - .06f, r = .115f;
                std::vector<Path> rings;
                for (float t : {0.f, .12f, 1.f}) {
                    float d = lerpf(.3f, .17f, t), z = lerpf(a, b, t);
                    float in = s * (bodyW - .02f), out = s * (bodyW + d);
                    rings.push_back(
                        {{x - r * 1.25f, in, z}, {x - r, out, z}, {x + r, out, z}, {x + r * 1.25f, in, z}});
                }
                k.loft(rings, bodyPaint);
                // Weld-on gussets under the top rail.
                k.box({x, s * (bodyW + .1f), topZ(x) - .2f}, {.34f, .16f, .05f}, bodyPaint, .01f);
            }
        }
        // Floor plate, transverse bolsters and the two longitudinal sills.
        k.profile({{tail, floorZ(tail)},
                   {-5.5f, floorZ(-5.5f)},
                   {1.4f, floorZ(1.4f)},
                   {1.4f, floorZ(1.4f) - .07f},
                   {-5.5f, floorZ(-5.5f) - .07f},
                   {tail, floorZ(tail) - .07f}},
                  -bodyW, bodyW, bodyPaint, .01f);
        k.profile({{tail + .02f, floorZ(tail) + .025f},
                   {-5.5f, floorZ(-5.5f) + .025f},
                   {1.4f, floorZ(1.4f) + .025f},
                   {1.4f, floorZ(1.4f) + .002f},
                   {-5.5f, floorZ(-5.5f) + .002f},
                   {tail + .02f, floorZ(tail) + .002f}},
                  -bodyW + .08f, bodyW - .08f, wear, .002f);
        for (int i = 0; i < 9; i++) {
            float x = lerpf(-6.55f, 1.2f, i / 8.f);
            k.box({x, 0, floorZ(x) - .15f}, {.2f, 2 * bodyW + .1f, .19f}, bodyPaint, .02f);
        }
        for (float s : sides)
            k.profile({{-5.4f, floorZ(-5.4f) - .05f},
                       {.9f, floorZ(.9f) - .05f},
                       {.9f, floorZ(.9f) - .5f},
                       {-1.5f, floorZ(-1.5f) - .55f},
                       {-4.7f, 3.0f},
                       {-5.1f, 3.35f}},
                      s * .86f, s * 1.2f, bodyPaint, .03f);
        // Raked headboard running up into the cantilever canopy.
        float top = topZ(nose + .1f);
        k.profile({{1.35f, floorZ(1.4f) - .05f},
                   {1.9f, floorZ(1.4f) + .4f},
                   {nose + .5f, top},
                   {nose + .43f, top},
                   {1.8f, floorZ(1.4f) + .42f},
                   {1.3f, floorZ(1.4f)}},
                  -bodyW, bodyW, bodyPaint, .008f);
        for (int i = 0; i < 9; i++) {
            float y = lerpf(-bodyW + .15f, bodyW - .15f, i / 8.f);
            k.bar({1.95f, y, floorZ(1.4f) + .4f}, {nose + .56f, y, top}, .16f, .18f, bodyPaint, .02f);
        }
        float c0 = nose + .3f, c1 = 6.02f, w = bodyW + .12f;
        k.profile({{c0, top - .02f}, {c1, top + .13f}, {c1, top + .19f}, {c0, top + .05f}}, -w, w, bodyPaint,
                  .01f);
        auto canopy = [&](float x) { return lerpf(top + .05f, top + .19f, (x - c0) / (c1 - c0)); };
        for (int i = 0; i < 7; i++) {
            float y = lerpf(-w + .1f, w - .1f, i / 6.f);
            // Top stiffeners deepen toward the root like the real cantilever.
            k.profile({{c0 - .05f, canopy(c0) - .02f},
                       {c1 - .05f, canopy(c1) - .02f},
                       {c1 - .05f, canopy(c1) + .08f},
                       {c0 + .5f, canopy(c0 + .5f) + .15f},
                       {c0 - .05f, canopy(c0) + .15f}},
                      y - .08f, y + .08f, bodyPaint, .012f);
        }
        for (float x : {c0 + 1.2f, c0 + 2.4f})
            k.box({x, 0, canopy(x) + .03f}, {.14f, 2 * w - .2f, .1f}, bodyPaint, .012f);
        k.box({c1 - .02f, 0, canopy(c1) - .04f}, {.14f, 2 * w, .24f}, bodyPaint, .025f);
        for (float s : sides) {
            k.bar({c0 - .1f, s * w, canopy(c0) + .02f}, {c1, s * w, canopy(c1) + .0f}, .12f, .24f, bodyPaint,
                  .02f);
            k.profile({{nose + .2f, top - .8f},
                       {nose + .62f, top - .75f},
                       {c1 - 1.6f, canopy(c1 - 1.6f) - .05f},
                       {nose + .3f, top}},
                      s * (bodyW - .05f), s * bodyW, bodyPaint, .01f);
            // Rock ejector bars hang between the duals.
            k.bar({rear - .2f, s * 2.81f, 3.75f}, {rear - .75f, s * 2.81f, 3.1f}, .09f, .16f, steel, .02f);
        }
        // Fleet number boards bridge the bolsters.
        for (float s : sides) {
            k.box({-3.55f, s * (bodyW + .3f), 5.55f}, {2.1f, .03f, .82f}, white, .008f);
            k.digits("407", {-3.55f - s * -.72f, s * (bodyW + .316f), 5.27f}, X * -s, Z, .58f, black);
        }
    }

    float heapZ(float x, float y) const {
        // Loaded in two overlapping passes; each cone stands near repose.
        float z = 0;
        for (Vec3 c : {Vec3{-2.9f, .35f, 7.25f}, Vec3{-.1f, -.3f, 7.4f}}) {
            float d = std::hypot((x - c.x) * .82f, y - c.y);
            z = std::max(z, c.z - .13f - .44f * (std::sqrt(d * d + .5f) - .7f));
        }
        float slump = floorZ(x) + 1.0f * std::max(0.f, x + 6.35f);
        return lerpf(floorZ(x) + .02f, std::min(z, slump), heap);
    }
    void payload(const std::vector<uint32_t>& rocks) {
        if (heap <= 0) return;
        auto& m = asset.meshes.emplace_back();
        m.name = "Ore fines";
        m.default_material = rock;
        m.default_part = ore;
        constexpr int nx = 100, ny = 90;
        Vec3 shift = Rng(seed.child("heap")).unit_sphere() * 14;
        auto surface = [&](float x, float y) {
            Vec3 p{x, y, 0};
            return heapZ(x, y) + heap * (.16f * fbm(p * 1.1f + shift, 4) + .06f * gradient_noise(p * 5 + shift));
        };
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float x = lerpf(-6.5f, 2.2f, float(i) / nx), y = lerpf(-bodyW + .08f, bodyW - .08f, float(j) / ny);
                m.positions.push_back({x, y, std::max(surface(x, y), floorZ(x) - .02f)});
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        m.attrs.resize(m.positions.size());
        std::vector<InstanceGroup> groups(rocks.size());
        for (size_t i = 0; i < rocks.size(); i++) groups[i].prototype_index = rocks[i];
        for (int i = 0; i < 2300; i++) {
            Rng rng(seed.child("lump", i));
            float x = rng.range(-6.1f, 2.0f), y = rng.range(-bodyW + .25f, bodyW - .25f);
            float size = .05f + .47f * std::pow(rng.uniform(), 5.f);
            // Coarse lumps roll to the toe of the heap.
            if (std::abs(y) > bodyW - .2f - size || x < -5.95f + size) continue;
            float z = surface(x, y) - size * rng.range(-.12f, .3f);
            if (z + size * .7f > 7.42f) continue;
            InstanceState st;
            float tone = rng.range(.68f, 1.22f), warm = rng.range(-.07f, .07f);
            st.tint_scale = {tone * (1 + warm), tone, tone * (1 - warm)};
            st.nir_scale = tone;
            st.weathering = .3f * worn;
            size_t pick = rng.range_int(0, int(rocks.size()) - 1);
            groups[pick].add(tumble(rng, {x, y, z}, size), st);
        }
        for (auto& g : groups) asset.instances.push_back(std::move(g));
    }

    void lights() {
        auto k = group("Lamps", light);
        for (float s : sides) {
            for (float dy : {0.f, .3f}) {
                Vec3 p{6.6f, s * (1.55f + dy), 1.78f};
                k.box(p - X * .02f, {.12f, .26f, .2f}, black, .02f);
                k.box(p + X * .045f, {.02f, .22f, .16f}, lamp, .006f);
            }
            k.box({6.02f, s * 1.95f, 4.62f}, {.1f, .5f, .15f}, black, .02f);
            for (int i = 0; i < 3; i++)
                k.rod({6.05f, s * (1.8f + .15f * i), 4.62f}, {6.085f, s * (1.8f + .15f * i), 4.62f}, .055f, lamp,
                      16);
            k.box({6.2f, s * 3.4f, deckZ - .06f}, {.05f, .2f, .1f}, amber, .012f);
            k.box({-4.98f, s * .95f, 2.55f}, {.08f, .3f, .2f}, black, .015f);
            k.rod({-5.02f, s * .88f, 2.55f}, {-5.05f, s * .88f, 2.55f}, .055f, red, 16);
            k.rod({-5.02f, s * 1.02f, 2.55f}, {-5.05f, s * 1.02f, 2.55f}, .055f, lamp, 16);
        }
    }

    void site(const std::vector<uint32_t>& rocks) {
        auto rut = [&](Vec3 p) {
            // Trackless compaction: the tyres sit in shallow polished lanes.
            float lane = 0;
            for (float y : {3.4f, 2.1f}) lane = std::max(lane, bell((std::abs(p.y) - y) / .62f));
            return lane;
        };
        auto surface = [&](float x, float y) {
            Vec3 p{x, y, 0};
            float lane = rut(p),
                  lug = std::abs(std::sin(x * kTwoPi / .628f + 1.6f * std::abs(std::abs(y) - 3.4f)));
            return lerpf(.07f + .06f * fbm(p * .8f, 4) + .025f * gradient_noise(p * 5), .02f + .03f * lug, lane);
        };
        ground(road, {}, 8.7f, 5.7f, .125f, mat_id(B::GravelRoad), surface);
        std::vector<InstanceGroup> groups(rocks.size());
        for (size_t i = 0; i < rocks.size(); i++) groups[i].prototype_index = rocks[i];
        for (int i = 0; i < 1300; i++) {
            Rng rng(seed.child("spill", i));
            float x = rng.range(-8.2f, 8.2f), y = rng.range(-5.3f, 5.3f);
            float size = .012f + .15f * std::pow(rng.uniform(), 6.f);
            if (std::pow(std::abs(x / 8.3f), 3.f) + std::pow(std::abs(y / 5.3f), 3.f) > .72f) continue;
            if (rut({x, y, 0}) > .3f && size > .025f) continue;
            InstanceState st;
            float tone = rng.range(.75f, 1.3f);
            st.tint_scale = Vec3(tone);
            size_t pick = rng.range_int(0, int(rocks.size()) - 1);
            groups[pick].add(tumble(rng, {x, y, surface(x, y) + .15f * size}, size, .4f), st);
        }
        for (auto& g : groups) asset.instances.push_back(std::move(g));
        // Site cones give a familiar 0.75 m scale reference.
        auto k = group("Exclusion cones", light);
        for (Vec3 p : {Vec3{7.35f, 3.3f, .03f}, Vec3{5.6f, 4.85f, .03f}}) {
            k.box(p + Z * .02f, {.4f, .4f, .04f}, black, .012f);
            auto c = k.local(at(p) * Mat4::rotation_x(kHalfPi));
            c.lathe({{.04f, .15f}, {.72f, .032f}, {.74f, .025f}, {.74f, 0}}, cone, 28);
            c.lathe({{.36f, .0985f}, {.5f, .0745f}}, band, 28);
        }
    }

    void build() {
        auto rocks = stones("Angular ore", 6, rock, ore);
        wheels();
        frame();
        tanks();
        radiator();
        stairs();
        platform();
        cabin();
        dump();
        lights();
        for (auto& m : asset.meshes) tessellate(m, m.name == "Dump body" ? .613f : .457f);
        size_t machine = asset.meshes.size();
        payload(rocks);
        site(rocks);
        bake();
        for (size_t i = 0; i < asset.meshes.size(); i++)
            if (i < machine || i + 1 == asset.meshes.size()) grime(asset.meshes[i], 1);
        for (auto& p : asset.prototypes)
            if (p.name != "Angular ore") grime(p.meshes[0], .55f, .8f);
        asset.terrain_hint.preferred_camera_dist = 0;
        asset.terrain_hint.preferred_target_z = 3.4f;
        asset.terrain_hint.scatter_grass = false;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 263000 + 300000 * heap;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "ultra_class_mining_haul_truck";
    out.category = "vehicle.mining";
    HaulTruck truck{{out, seed, env, params, {{.24f, .188f, .134f}, .28f, .95f, .3f}}};
    truck.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "ultra_class_mining_haul_truck", "vehicle.mining",
    "300-ton open-pit haul truck with radiator stairway, offset cab, canopied rock body and ore payload",
    generate_asset)
