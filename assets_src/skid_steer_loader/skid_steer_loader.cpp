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

// Radial-lift skid-steer, 3.4 x 1.8 x 2.0 m, with a toothed bucket. +X is the
// bucket; the engine door and cooling package close the tail.
struct SkidSteer : Machine {
    static constexpr float front = .4f, rear = -.68f, axleZ = .395f, track = .735f;
    static constexpr float armY = .665f;
    float raise = clampf(params.get_float("arm_deg", 0), 0, 55);
    float curl = clampf(params.get_float("bucket_curl_deg", 14), -40, 45);
    float fill = saturate(params.get_float("bucket_fill", .75f));

    PartId tub = asset.register_part("Welded chassis tub", "vehicle.chassis");
    PartId shell = asset.register_part("Tailgate and body panels", "vehicle.body");
    PartId cab = asset.register_part("Side-screened ROPS cab", "vehicle.cab");
    PartId glass = asset.register_part("Cab glazing", "vehicle.glass");
    PartId arm = asset.register_part("Radial lift arms", "vehicle.boom");
    PartId hydraulic = asset.register_part("Cylinders and hoses", "vehicle.hydraulics");
    PartId bucket = asset.register_part("Toothed general-purpose bucket", "vehicle.implement");
    PartId tyre = asset.register_part("12-16.5 skid-steer tyre", "vehicle.tire");
    PartId wheel = asset.register_part("Rim and hub", "vehicle.wheel");
    PartId light = asset.register_part("Lamps", "vehicle.lamp");
    PartId load = asset.register_part("Bucket load", "cargo.soil");
    PartId yard = asset.register_part("Graded yard", "ground.gravel");

    Vec3 coat() const {
        auto name = params.get_string("color", "orange");
        if (name == "yellow") return {.66f, .27f, .005f};
        if (name == "red") return {.27f, .0085f, .005f};
        return {.52f, .066f, .002f};
    }
    Mat paint = enamel("loader_orange", coat(), .56f);
    Mat white = enamel("loader_white", {.6f, .59f, .555f}, .62f);
    Mat accent = enamel("charcoal_grey", {.04f, .041f, .043f}, .065f);
    Mat label = finish("warning_label", {.68f, .4f, .01f}, .62f, .4f, 0, .3f);
    Mat window = glazing("cab_glass", .62f);
    Mat scraped = scoured("bucket_steel", {.23f, .205f, .175f}, .27f, .55f);
    Mat fines = mat_id(B::GravelRoad);

    void wheels() {
        Tire t{.418f, .3f, .212f, .026f, 21, .8f, .4f, .06f, .022f};
        Prototype p;
        p.name = "Skid-steer wheel";
        auto& m = p.meshes.emplace_back();
        Kit k{m, wheel};
        t.build(k.as(tyre), rubber, 84);
        float r = t.rim, e = .5f * t.width;
        k.lathe({{-e * .8f, r * .9f},
                 {-e * .8f, r * 1.08f},
                 {-e * .68f, r * .98f},
                 {e * .68f, r * .98f},
                 {e * .8f, r * 1.08f},
                 {e * .84f, r * 1.06f},
                 {e * .76f, r * .95f},
                 {e * .5f, r * .9f},
                 {-e * .7f, r * .89f}},
                white, 64);
        k.lathe({{.0f, r * .91f},
                 {.02f, r * .84f},
                 {.052f, r * .7f},
                 {.06f, r * .58f},
                 {.045f, r * .48f},
                 {.045f, r * .34f},
                 {.075f, r * .3f},
                 {.082f, r * .12f},
                 {.082f, 0}},
                white, 56);
        k.bolts(Y * .047f, Y, r * .41f, 8, .0125f, bright);
        for (int i = 0; i < 8; i++) {
            // Hand holes between the disc and the drop centre.
            Vec3 c = polar(kTwoPi * i / 8 + .2f, r * .77f);
            Vec3 n = normalize(Y + normalize(c) * .4f);
            k.rod(c + Y * .032f - n * .002f, c + Y * .032f + n * .0045f, .016f, dark, 14);
        }
        k.rod(polar(.9f, r * .82f, .03f), polar(.9f, r * .86f, .085f), .006f, black, 8);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        for (float s : sides)
            for (float x : {front, rear})
                g.add(at({x, s * track, axleZ - .004f}) * (s < 0 ? Mat4::rotation_z(kPi) : Mat4{}));
        asset.instances.push_back(std::move(g));
    }

    void chassis() {
        auto k = group("Chassis tub", tub);
        k.profile(
            fillet({{-1.18f, .2f}, {.82f, .2f}, {.98f, .3f}, {.98f, .56f}, {.72f, .74f}, {-1.18f, .74f}}, .05f),
            -.5f, .5f, white, .02f);
        for (float s : sides) {
            // Chain case, axle tubes and the fender lip above the tyres.
            k.box({-.14f, s * .53f, .42f}, {1.86f, .1f, .34f}, white, .02f);
            for (float x : {front, rear}) {
                k.rod({x, s * .55f, axleZ}, {x, s * .7f, axleZ}, .07f, accent, 24);
                k.bolts({x, s * .58f, axleZ}, Y * s, .1f, 8, .009f, steel);
            }
            k.profile(fillet({{-1.18f, .74f}, {.72f, .74f}, {.8f, .84f}, {-1.12f, .9f}}, .03f), s * .48f,
                      s * .585f, white, .012f);
            k.box({-.15f, s * .59f, .865f}, {1.75f, .22f, .022f}, accent, .006f);
            for (int i = 0; i < 16; i++)
                k.box({-.93f + .104f * i, s * .62f, .879f}, {.05f, .13f, .006f}, black, .002f);
            // Tie-down eyes and quarter plates.
            k.pipe({{.9f, s * .42f, .32f}, {.99f, s * .42f, .3f}, {1.02f, s * .42f, .37f}, {.96f, s * .42f, .42f}},
                   .012f, steel, .03f);
        }
        k.box({.93f, 0, .6f}, {.12f, .82f, .05f}, accent, .01f);
        for (int i = 0; i < 6; i++) k.box({.93f, -.32f + .128f * i, .629f}, {.1f, .06f, .008f}, black, .002f);
    }

    void body() {
        auto k = group("Tail body", shell);
        // Rear uprights are the arm towers; the engine sits between them.
        for (float s : sides) {
            k.profile(fillet({{-1.42f, .34f},
                              {-.86f, .72f},
                              {-.8f, 1.0f},
                              {-.92f, 1.42f},
                              {-1.06f, 1.55f},
                              {-1.3f, 1.55f},
                              {-1.46f, 1.36f},
                              {-1.5f, .6f}},
                             .07f),
                      s * .46f, s * .585f, white, .02f);
            k.section(fillet({{s * .36f, .4f}, {s * .6f, .4f}, {s * .6f, 1.28f}, {s * .36f, 1.28f}}, .04f), -1.56f,
                      -1.45f, white, .018f);
            k.as(light).box({-1.565f, s * .52f, 1.12f}, {.025f, .07f, .16f}, red, .01f);
            k.as(light).box({-1.565f, s * .52f, .98f}, {.025f, .07f, .07f}, lamp, .01f);
        }
        k.box({-1.02f, 0, .98f}, {.74f, .94f, .72f}, white, .02f);
        // Louvred top cover with radiator screen.
        k.local(at({-1.05f, 0, 1.36f}) * Mat4::rotation_y(-.06f)).box({}, {.74f, .9f, .05f}, white, .018f);
        for (int i = 0; i < 13; i++)
            k.local(at({-1.32f + .046f * i, 0, 1.383f + .0028f * i}) * Mat4::rotation_y(.5f))
                .box({}, {.034f, .74f, .006f}, accent, .002f);
        k.rod({-.8f, -.28f, 1.38f}, {-.8f, -.28f, 1.47f}, .042f, steel, 20);
        k.pipe({{-.8f, -.28f, 1.44f}, {-.8f, -.28f, 1.53f}, {-.88f, -.28f, 1.57f}}, .03f, steel, .04f, 14);
        // Vented tailgate: pressed frame, slotted grille, latch and hinges.
        k.section(fillet({{-.37f, .42f}, {.37f, .42f}, {.37f, 1.3f}, {-.37f, 1.3f}}, .05f), -1.6f, -1.5f, paint,
                  .022f);
        k.section(fillet({{-.29f, .72f}, {.29f, .72f}, {.29f, 1.2f}, {-.29f, 1.2f}}, .03f), -1.606f, -1.6f, dark,
                  .002f);
        for (int i = 0; i < 11; i++)
            k.local(at({-1.612f, 0, .752f + .042f * i}) * Mat4::rotation_y(-.55f))
                .box({}, {.03f, .56f, .008f}, accent, .002f);
        for (float y : {-.1f, .1f}) k.box({-1.616f, y, .96f}, {.016f, .014f, .47f}, accent, .003f);
        k.box({-1.61f, .27f, .6f}, {.03f, .1f, .045f}, black, .01f);
        for (float z : {.55f, 1.15f})
            k.rod({-1.59f, -.385f, z - .05f}, {-1.59f, -.385f, z + .05f}, .016f, steel, 12);
        k.digits("320", {-1.603f, .17f, .5f}, -Y, Z, .12f, white);
        k.box({-1.52f, 0, .33f}, {.1f, .8f, .09f}, accent, .014f);
        for (float s : sides) {
            k.box({-1.562f, s * .48f, .72f}, {.004f, .09f, .06f}, label, 0);
            k.box({-1.565f, s * .48f, .735f}, {.003f, .07f, .015f}, black, 0);
            k.box({-1.26f, s * .587f, 1.12f}, {.12f, .004f, .075f}, label, 0);
            k.box({-1.26f, s * .59f, 1.138f}, {.1f, .003f, .02f}, black, 0);
        }
        k.as(light).rod({-1.18f, .34f, 1.38f}, {-1.18f, .34f, 1.47f}, .035f, amber, 16);
    }

    void cabin() {
        auto k = group("Operator cab", cab);
        auto g = k.as(glass);
        float x0 = -.62f, x1 = .66f, w = .46f, z0 = .74f, z1 = 1.94f;
        auto post = [&](Vec3 a, Vec3 b, float r, Mat m) { k.bar(a, b, r, r, m, .012f); };
        for (float s : sides) {
            float y = s * w;
            post({x0, y, z0}, {x0 + .05f, y, z1}, .06f, accent);
            post({x1, y, z0}, {x1 - .14f, y, z1}, .06f, accent);
            post({x0 + .05f, y, z1 - .02f}, {x1 - .14f, y, z1 - .02f}, .06f, accent);
            post({x0, y, z0 + .05f}, {x1, y, z0 + .05f}, .06f, accent);
            // Slotted side guard cut from one plate, glazing just inside it.
            k.screen({x0 + .06f, y, z0 + .1f}, {x1 - .03f, y, z0 + .1f}, {x1 - .17f, y, z1 - .06f},
                     {x0 + .08f, y, z1 - .06f}, 24, 13, .0045f, accent);
            g.pane({x0 + .06f, y - s * .02f, z0 + .1f}, {x1 - .03f, y - s * .02f, z0 + .1f},
                   {x1 - .17f, y - s * .02f, z1 - .06f}, {x0 + .08f, y - s * .02f, z1 - .06f}, window);
            k.box({x1 + .0f, s * (w - .02f), 1.68f}, {.07f, .07f, .11f}, black, .014f);
            k.as(light).box({x1 + .038f, s * (w - .02f), 1.68f}, {.01f, .055f, .085f}, lamp, .003f);
        }
        post({x0, -w, z0 + .4f}, {x0, w, z0 + .4f}, .05f, accent);
        post({x1 - .14f, -w, z1 - .02f}, {x1 - .14f, w, z1 - .02f}, .06f, accent);
        post({x0 + .05f, -w, z1 - .02f}, {x0 + .05f, w, z1 - .02f}, .06f, accent);
        // Front door: glass in a slim frame with wiper, handle and gas strut.
        g.pane({x1 + .005f, -w + .05f, z0 + .06f}, {x1 + .005f, w - .05f, z0 + .06f},
               {x1 - .13f, w - .05f, z1 - .06f}, {x1 - .13f, -w + .05f, z1 - .06f}, window);
        for (float s : sides)
            k.bar({x1 + .012f, s * (w - .05f), z0 + .04f}, {x1 - .12f, s * (w - .05f), z1 - .05f}, .03f, .03f,
                  black, .006f);
        k.bar({x1 + .012f, -w + .05f, z0 + .05f}, {x1 + .012f, w - .05f, z0 + .05f}, .03f, .05f, black, .006f);
        k.bar({x1 - .03f, .08f, z0 + .42f}, {x1 - .09f, -.16f, z1 - .2f}, .01f, .02f, black, .002f);
        k.box({x1 - .02f, .34f, z0 + .4f}, {.035f, .04f, .13f}, black, .008f);
        g.pane({x0 + .03f, -w + .05f, 1.18f}, {x0 + .03f, w - .05f, 1.18f}, {x0 + .05f, w - .05f, z1 - .06f},
               {x0 + .05f, -w + .05f, z1 - .06f}, window);
        k.box({x0 + .02f, 0, .94f}, {.04f, 2 * w - .04f, .4f}, accent, .01f);
        // Pressed roof with stiffening ribs and overhanging visor.
        k.plan(fillet({{x0 - .02f, -w - .03f},
                       {x1 - .1f, -w - .03f},
                       {x1 - .04f, -w + .05f},
                       {x1 - .04f, w - .05f},
                       {x1 - .1f, w + .03f},
                       {x0 - .02f, w + .03f}},
                      .05f),
               z1 - .01f, z1 + .035f, white, .016f);
        for (int i = 0; i < 4; i++)
            k.box({-.05f, -.27f + .18f * i, z1 + .038f}, {.86f, .055f, .016f}, white, .007f);
        // Operator station.
        k.box({-.2f, 0, 1.04f}, {.46f, .48f, .12f}, black, .045f);
        k.local(at({-.41f, 0, 1.34f}) * Mat4::rotation_y(-.14f)).box({}, {.1f, .46f, .56f}, black, .045f);
        k.pipe({{-.38f, -.33f, 1.42f},
                {-.02f, -.33f, 1.3f},
                {.06f, -.33f, 1.24f},
                {.06f, .33f, 1.24f},
                {-.02f, .33f, 1.3f},
                {-.38f, .33f, 1.42f}},
               .016f, paint, .08f, 10);
        for (float s : sides) {
            k.box({-.08f, s * .36f, 1.1f}, {.5f, .1f, .06f}, black, .02f);
            k.rod({.12f, s * .35f, 1.12f}, {.14f, s * .34f, 1.32f}, .013f, black, 10);
            k.cone({.14f, s * .34f, 1.3f}, {.145f, s * .34f, 1.42f}, .024f, .019f, black, 14);
        }
        k.box({.4f, -.38f, 1.72f}, {.2f, .06f, .12f}, black, .02f);
    }

    // Arm frame: pinned at the tail tower and rotated about local Y.
    void arms() {
        Vec3 pivot{-1.2f, 0, 1.42f};
        Mat4 lift = at(pivot) * Mat4::rotation_y(-deg_to_rad(raise)) * at(-pivot);
        auto k = group("Lift arms", arm).local(lift);
        auto h = k.as(hydraulic);
        Vec3 wrist{1.1f, 0, .235f};
        for (float s : sides) {
            Outline web = fillet({{-1.33f, 1.36f},
                                  {-1.22f, 1.3f},
                                  {-.2f, 1.2f},
                                  {.52f, 1.03f},
                                  {.78f, .84f},
                                  {.92f, .2f},
                                  {1.02f, .14f},
                                  {1.18f, .17f},
                                  {1.2f, .32f},
                                  {1.08f, .92f},
                                  {.86f, 1.15f},
                                  {.6f, 1.24f},
                                  {-.1f, 1.4f},
                                  {-1.16f, 1.54f},
                                  {-1.32f, 1.5f}},
                                 .1f, 5);
            k.profile(web, s * (armY - .055f), s * (armY + .055f), paint, .014f);
            // Pressed outer channel gives the arm a boxed shadow line.
            k.profile(fillet({{-1.02f, 1.34f},
                              {-.2f, 1.255f},
                              {.5f, 1.095f},
                              {.76f, .93f},
                              {.86f, .76f},
                              {.93f, .8f},
                              {.86f, 1.02f},
                              {.56f, 1.18f},
                              {-.12f, 1.345f},
                              {-1.02f, 1.455f}},
                             .05f, 4),
                      s * (armY + .054f), s * (armY + .064f), white, .004f);
            for (Vec3 p : {pivot, wrist}) {
                k.rod(p + Y * s * (armY - .1f), p + Y * s * (armY + .075f), .062f, paint, 24);
                k.rod(p + Y * s * (armY - .11f), p + Y * s * (armY + .088f), .032f, bright, 18);
            }
            // Pinch-point warning labels.
            k.box({.62f, s * (armY + .0565f), 1.145f}, {.075f, .004f, .05f}, label, 0);
            k.box({.62f, s * (armY + .059f), 1.155f}, {.06f, .003f, .014f}, black, 0);
            // Lift cylinder: chassis pin low at the tail to the arm underside.
            Vec3 a = lift.inverse_affine().transform_point({-1.08f, s * armY, .93f}), b{.02f, s * armY, 1.21f};
            h.ram(a, b, .042f, raise > 20 ? .5f : .62f, accent, chrome, steel);
            k.profile(fillet({{-.06f, 1.24f}, {.1f, 1.2f}, {.05f, 1.17f}, {-.01f, 1.17f}}, .02f, 2),
                      s * (armY - .06f), s * (armY + .06f), paint, .006f);
            // Tilt cylinder down the face of the dogleg.
            h.ram({.98f, s * (armY - .14f), .96f}, {1.17f, s * (armY - .14f), .42f}, .036f, .62f, accent, chrome,
                  steel);
            k.box({.95f, s * (armY - .09f), .97f}, {.09f, .1f, .12f}, paint, .012f);
            // Hose runs clipped inside the arm.
            for (int i = 0; i < 2; i++) {
                float y = s * (armY - .075f - .024f * i);
                h.pipe({{-1.1f, y, 1.47f}, {-.1f, y, 1.42f}, {.62f, y, 1.27f}, {.93f, y, 1.12f}, {1.03f, y, .9f}},
                       .0105f, hose, .16f, 8);
            }
        }
        // Torque tubes tie the arms at tail and dogleg.
        k.rod({-1.08f, -armY, 1.47f}, {-1.08f, armY, 1.47f}, .045f, paint, 20);
        k.box({1.05f, 0, .56f}, {.1f, 1.24f, .14f}, paint, .02f);
        for (float y : {.4f, .47f}) h.rod({1.02f, y, .66f}, {1.12f, y, .66f}, .018f, bright, 12);
        k.box({1.06f, .44f, .66f}, {.08f, .18f, .05f}, accent, .01f);

        // Coupler and bucket rotate about the wrist pin.
        auto b =
            group("Bucket", bucket).local(lift * at(wrist) * Mat4::rotation_y(-deg_to_rad(curl)) * at(-wrist));
        for (float s : sides) {
            b.profile(fillet({{1.06f, .15f}, {1.22f, .13f}, {1.29f, .5f}, {1.14f, .54f}, {1.03f, .3f}}, .03f),
                      s * .5f, s * .57f, accent, .01f);
            b.pipe({{1.13f, s * .32f, .34f}, {1.11f, s * .32f, .56f}, {1.08f, s * .4f, .6f}}, .013f, paint, .04f);
        }
        b.box({1.2f, 0, .34f}, {.05f, 1.1f, .36f}, accent, .012f);
        // Bucket shell: flat floor, rolled heel, raked back and rolled spill lip.
        Outline skin{{1.86f, .02f}, {1.4f, .018f}};
        for (int i = 0; i <= 6; i++) {
            float a = -kHalfPi - i / 6.f * 1.45f;
            skin.push_back({1.38f + .145f * std::cos(a), .163f + .145f * std::sin(a)});
        }
        for (Vec2 q : {Vec2{1.262f, .42f}, Vec2{1.29f, .53f}, Vec2{1.345f, .585f}}) skin.push_back(q);
        Outline sheet = skin;
        for (int i = int(skin.size()) - 1; i >= 0; i--) {
            Vec2 d = skin[std::min<size_t>(i + 1, skin.size() - 1)] - skin[std::max(i - 1, 0)];
            Vec2 n = Vec2{d.y, -d.x} / length(d);
            sheet.push_back(skin[i] + n * .012f);
        }
        b.profile(sheet, -.89f, .89f, scraped, .002f);
        for (float s : sides) {
            Outline cheek = skin;
            cheek.push_back({1.46f, .575f});
            cheek.push_back({1.8f, .13f});
            b.profile(cheek, s * .878f, s * .896f, paint, .004f);
            b.profile(fillet({{1.9f, .0f},
                              {1.4f, .0f},
                              {1.4f, .05f},
                              {1.72f, .1f},
                              {1.42f, .56f},
                              {1.5f, .58f},
                              {1.86f, .12f}},
                             .02f, 2),
                      s * .895f, s * .912f, steel, .004f);
        }
        b.bar({1.33f, -.89f, .585f}, {1.33f, .89f, .585f}, .07f, .035f, paint, .008f);
        for (int i = 0; i < 5; i++) {
            float y = -.7f + .35f * i;
            b.profile({{1.262f, .2f}, {1.235f, .22f}, {1.24f, .5f}, {1.31f, .57f}, {1.28f, .53f}, {1.252f, .42f}},
                      y - .02f, y + .02f, paint, .003f);
        }
        // Bolt-on edge with eight forged teeth.
        b.box({1.83f, 0, .012f}, {.16f, 1.79f, .022f}, bright, .005f);
        for (int i = 0; i < 8; i++) {
            float y = lerpf(-.81f, .81f, i / 7.f);
            b.profile(
                {{1.78f, -.004f}, {2.0f, .006f}, {2.005f, .014f}, {1.9f, .052f}, {1.8f, .056f}, {1.77f, .03f}},
                y - .034f, y + .034f, steel, .006f);
            b.rod({1.83f, y, .05f}, {1.83f, y, .064f}, .011f, bright, 6);
        }
        if (fill > 0) payload(b.frame);
    }

    void payload(Mat4 frame) {
        auto& m = asset.meshes.emplace_back();
        m.name = "Loose fill";
        m.default_material = fines;
        m.default_part = load;
        Vec3 shift = Rng(seed.child("fill")).unit_sphere() * 9;
        constexpr int nx = 34, ny = 90;
        for (int j = 0; j <= ny; j++)
            for (int i = 0; i <= nx; i++) {
                float u = float(i) / nx, v = float(j) / ny, y = lerpf(-.87f, .87f, v);
                float edge = std::pow(std::abs(2 * v - 1), 4.f);
                float x = lerpf(1.268f, 1.74f - .08f * edge, u);
                Vec3 q{x * 4, y * 4, 0};
                float heap = lerpf(.5f, .035f, std::pow(u, 1.25f)) + .16f * std::sin(kPi * u) * (1 - .75f * edge);
                float z = heap * (.35f + .65f * fill) - .06f * edge + .045f * fbm(q + shift, 4) +
                          .012f * gradient_noise(q * 5);
                m.positions.push_back(frame.transform_point({x, y, std::max(.022f, z)}));
                if (i == nx || j == ny) continue;
                uint32_t a = j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::compute_normals(m);
        m.attrs.resize(m.positions.size());
        std::vector<Vec3> top = m.positions;
        for (int i = 0; i < 230; i++) {
            Rng rng(seed.child("bucket stone", i));
            Vec3 p = top[rng.range_int(0, int(top.size()) - 1)];
            float size = rng.range(.007f, .03f);
            pebbles[i % pebbles.size()].add(tumble(rng, p, size));
        }
    }

    std::vector<InstanceGroup> pebbles{};
    float bare(float y) const { return bell((std::abs(y) - track) / .19f); }
    float surface(float x, float y) const {
        Vec3 p{x, y, 0};
        float lane = smoothstep(.35f, .8f, bare(y)) * smoothstep(.95f, .6f, x);
        float lug = .5f + .5f * std::sin(kTwoPi * (x + .55f * std::abs(std::abs(y) - track)) / .125f);
        float base = .018f + .03f * fbm(p * 1.6f, 4) + .01f * gradient_noise(p * 11);
        // The cutting edge has peeled a shallow windrow ahead of the tyres.
        float spill = .06f * bell((x - 2.12f) / .11f) * smoothstep(1.05f, .7f, std::abs(y));
        // Soil squeezed up around each contact patch hides the folded lugs.
        float seat = smoothstep(.27f, .14f, std::min(std::abs(x - front), std::abs(x - rear))) *
                     smoothstep(.3f, .19f, std::abs(std::abs(y) - track));
        base = lerpf(base, .024f, seat);
        lane *= 1 - seat;
        return lerpf(base, .013f + .016f * lug, lane) + spill * (.7f + fbm(p * 5, 3)) +
               .02f * bell((std::abs(std::abs(y) - track) - .21f) / .05f) * smoothstep(.95f, .6f, x);
    }

    void site() {
        ground(yard, {.15f, 0}, 3.0f, 1.75f, .036f, mat_id(B::GravelRoad),
               [&](float x, float y) { return surface(x, y); });
        for (int i = 0; i < 900; i++) {
            Rng rng(seed.child("gravel", i));
            float x = rng.range(-2.4f, 2.6f), y = rng.range(-1.45f, 1.45f),
                  size = .004f + .024f * std::pow(rng.uniform(), 3.f);
            if (std::pow(std::abs(x / 2.7f), 3.f) + std::pow(std::abs(y / 1.5f), 3.f) > .8f) continue;
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.7f, 1.35f));
            pebbles[i % pebbles.size()].add(tumble(rng, {x, y, surface(x, y) + size * .2f}, size, .4f), st);
        }
    }

    void build() {
        for (uint32_t id : stones("Crushed stone", 5, mat_id(B::GravelRoad), yard, 1))
            pebbles.emplace_back().prototype_index = id;
        wheels();
        chassis();
        body();
        cabin();
        arms();
        site();
        auto soilMesh = [](const Mesh& m) { return m.name == "Loose fill" || m.name == "Working surface"; };
        for (auto& m : asset.meshes)
            if (!soilMesh(m)) tessellate(m, .0857f);
        for (auto& g : pebbles) asset.instances.push_back(std::move(g));
        bake();
        for (auto& m : asset.meshes)
            if (!soilMesh(m)) grime(m, 1);
        for (auto& p : asset.prototypes)
            if (p.name == "Skid-steer wheel") grime(p.meshes[0], 1, .4f);
        asset.terrain_hint.preferred_camera_dist = 0;
        asset.terrain_hint.preferred_target_z = .95f;
        asset.terrain_hint.grass_density = .25f;
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = 3350 + 620 * fill;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "skid_steer_loader";
    out.category = "vehicle.construction";
    SkidSteer machine{{out, seed, env, params, {{.2f, .158f, .112f}, .25f, .24f, .26f}}};
    machine.build();
    return true;
}
}  // namespace

SIERRA_DEFINE_ASSET(
    "skid_steer_loader", "vehicle.construction",
    "Compact radial-lift skid-steer loader with screened ROPS cab, vented tailgate and toothed bucket",
    generate_asset)
