#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

struct Rect {
    float l, r, b, t;
    Rect inset(float m) const { return {l + m, r - m, b + m, t - m}; }
    bool contains(float u, float v) const { return u > l && u < r && v > b && v < t; }
    Vec2 mid() const { return {(l + r) * .5f, (b + t) * .5f}; }
};
struct Opening {
    Rect rect;
    float radius;
};

// Maps two coordinates in metres and an outward offset to asset space.
using Surface = std::function<Vec3(float, float, float)>;

// Perimeter samples pair up between any two rounded rectangles, so a ring can
// join a square panel cell to a radiused aperture without a T-junction.
constexpr int kArc = 5, kEdge = 7, kRing = 4 * (kArc + kEdge);
Vec2 perimeter(Rect r, float radius, int i) {
    auto arc = [&](int corner, float t) {
        corner %= 4;
        float a = kHalfPi * (corner + t);
        Vec2 o{corner == 0 || corner == 3 ? r.r - radius : r.l + radius,
               corner < 2 ? r.t - radius : r.b + radius};
        return o + Vec2{std::cos(a), std::sin(a)} * radius;
    };
    int corner = (i % kRing) / (kArc + kEdge), j = i % (kArc + kEdge);
    if (j <= kArc)
        return arc(corner, float(j) / kArc);
    Vec2 a = arc(corner, 1), b = arc(corner + 1, 0);
    return a + (b - a) * (float(j - kArc) / kEdge);
}

std::vector<float> stations(float lo, float hi, std::vector<float> marks, float step) {
    marks.push_back(lo);
    marks.push_back(hi);
    std::sort(marks.begin(), marks.end());
    std::vector<float> out{lo};
    for (float m : marks) {
        if (m <= out.back() + 1e-4f || m > hi + 1e-4f)
            continue;
        float a = out.back();
        int n = std::max(1, int(std::ceil((m - a) / step)));
        for (int i = 1; i <= n; i++)
            out.push_back(lerpf(a, m, float(i) / n));
    }
    return out;
}

// Single-stroke gothic capitals on a 4 by 6 grid. Digit pairs are x,y knots.
std::string_view glyph(char c) {
    switch (c) {
    case 'A':
        return "000516364540 0343";
    case 'B':
        return "00063645443303 3342413000";
    case 'C':
        return "4536160501103041";
    case 'D':
        return "00063645413000";
    case 'E':
        return "46060040 0333";
    case 'F':
        return "460600 0333";
    case 'G':
        return "45361605011030414323";
    case 'H':
        return "0006 4046 0343";
    case 'I':
        return "2026";
    case 'K':
        return "0006 4602 1340";
    case 'L':
        return "060040";
    case 'M':
        return "0006234640";
    case 'N':
        return "00064046";
    case 'O':
    case '0':
        return "100105163645413010";
    case 'P':
        return "00063645443303";
    case 'R':
        return "00063645443303 2340";
    case 'S':
        return "453616050413334241301001";
    case 'T':
        return "0646 2620";
    case 'U':
        return "060110304146";
    case 'V':
        return "062046";
    case 'W':
        return "0610243046";
    case 'X':
        return "0046 0640";
    case 'Y':
        return "062346 2320";
    case '1':
        return "152620";
    case '2':
        return "05163645440040";
    case '3':
        return "05163645443313 33424130 301001";
    case '4':
        return "30360242";
    case '5':
        return "46060333424130 3000";
    case '6':
        return "4536160501103041423303";
    case '7':
        return "064610";
    case '8':
        return "130405163645443313 1302011030414233";
    case '9':
        return "0110304145361605041343";
    case '.':
        return "2021";
    case '-':
        return "1333";
    }
    return {};
}

// Unit diagonals between square strokes stand for quarter turns.
std::vector<Vec2> rounded(const std::vector<Vec2> &in) {
    std::vector<Vec2> out{in.front()};
    int n = in.size();
    bool loop = length(in.front() - in.back()) < .1f;
    for (int i = 0; i + 1 < n; i++) {
        Vec2 a = in[i], e = in[i + 1] - a;
        auto straight = [&](int k) {
            if (loop)
                k = (k + n - 1) % (n - 1);
            if (k < 0 || k + 1 >= n)
                return Vec2{};
            Vec2 d = in[k + 1] - in[k];
            return std::abs(d.x * d.y) > .1f ? Vec2{} : d;
        };
        if (std::abs(e.x) == 1 && std::abs(e.y) == 1) {
            Vec2 p = straight(i - 1), q = straight(i + 1);
            bool upright = p.y != 0 || q.x != 0, level = p.x != 0 || q.y != 0;
            if (upright != level)
                for (int j = 1; j < 5; j++) {
                    float t = j * kHalfPi / 5, s = std::sin(t), c = 1 - std::cos(t);
                    out.push_back(a + (upright ? Vec2{e.x * c, e.y * s} : Vec2{e.x * s, e.y * c}));
                }
        }
        out.push_back(in[i + 1]);
    }
    return out;
}

struct Assembly {
    Mesh &mesh;
    PartId part;
    Mat4 frame{};
    Assembly local(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Assembly as(PartId id) const { return {mesh, id, frame}; }
    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 10) const {
        auto b = Basis::from_normal(q - p);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part),
                              frame * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
    }
    template <class F> void patch(int cols, int rows, Mat mat, F point, bool flip = false) const {
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        m.positions.reserve((cols + 1) * (rows + 1));
        m.indices.reserve(6 * cols * rows);
        for (int j = 0; j <= rows; j++)
            for (int i = 0; i <= cols; i++) {
                uint32_t a = m.positions.size(), b = a + 1, d = a + cols + 1, c = d + 1;
                m.positions.push_back(point(float(i) / cols, float(j) / rows));
                if (i == cols || j == rows)
                    continue;
                if (flip)
                    std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
    }
    void dome(Vec3 p, Vec3 r, Mat mat, float shape = .78f, int n = 24) const {
        auto power = [=](float k) { return std::copysign(std::pow(std::abs(k), shape), k); };
        patch(n, n / 2, mat, [&](float u, float v) {
            float a = u * kTwoPi, b = (v - .5f) * 3.1414f, c = power(std::cos(b));
            return p + r * Vec3{power(std::cos(a)) * c, power(std::sin(a)) * c, power(std::sin(b))};
        });
    }
    // Filleted tube through a knot list. The end rows close at zero radius.
    void pipe(const std::vector<Vec3> &knots, float r, Mat mat, float bend = .05f, int n = 10) const {
        std::vector<Vec3> path{knots.front(), knots.front()};
        for (size_t i = 1; i + 1 < knots.size(); i++) {
            Vec3 a = knots[i - 1], b = knots[i], c = knots[i + 1];
            float k = std::min({bend, .48f * length(a - b), .48f * length(c - b)});
            Vec3 p = b + normalize(a - b) * k, q = b + normalize(c - b) * k;
            for (int j = 0; j <= 5; j++) {
                float t = j / 5.f;
                path.push_back(lerp(lerp(p, b, t), lerp(b, q, t), t));
            }
        }
        path.push_back(knots.back());
        path.push_back(knots.back());
        int last = path.size() - 1;
        Vec3 axis{};
        patch(n, last, mat, [&](float u, float v) {
            int i = std::lround(v * last);
            Vec3 dir =
                normalize(path[std::min(last, i + 1 + (i == 0))] - path[std::max(0, i - 1 - (i == last))]);
            if (!u)
                axis = i == 0 ? Basis::from_normal(dir).tangent : normalize(axis - dir * dot(axis, dir));
            float radius = i == 0 || i == last ? 0 : r, a = u * kTwoPi;
            return path[i] + radius * (axis * std::cos(a) + cross(dir, axis) * std::sin(a));
        });
    }
    void hoop(Vec3 c, Vec3 u, Vec3 v, float r, Mat mat, int n = 40, int around = 8) const {
        Vec3 axis = normalize(cross(u, v));
        patch(around, n, mat, [&](float a, float b) {
            Vec3 arm = u * std::cos(b * kTwoPi) + v * std::sin(b * kTwoPi);
            return c + arm + r * (normalize(arm) * std::cos(a * kTwoPi) - axis * std::sin(a * kTwoPi));
        });
    }

    static bool reversed(const Surface &f, Vec2 p) {
        constexpr float e = .003f;
        Vec3 o = f(p.x, p.y, 0), u = f(p.x + e, p.y, 0) - o, v = f(p.x, p.y + e, 0) - o;
        return dot(cross(u, v), f(p.x, p.y, .01f) - o) < 0;
    }
    void sheet(const Surface &f, Rect r, Mat mat, float d = 0, float step = .12f) const {
        int nu = std::max(1, int(std::ceil((r.r - r.l) / step))),
            nv = std::max(1, int(std::ceil((r.t - r.b) / step)));
        patch(
            nu, nv, mat, [&](float u, float v) { return f(lerpf(r.l, r.r, u), lerpf(r.b, r.t, v), d); },
            reversed(f, r.mid()));
    }
    void ring(const Surface &f, Rect a, float ra, Rect b, float rb, Mat mat, float da = 0, float db = 0,
              int rows = 1) const {
        patch(
            kRing, rows, mat,
            [&](float u, float v) {
                int i = std::lround(u * kRing);
                Vec2 p = perimeter(a, ra, i), q = perimeter(b, rb, i), m = p + (q - p) * v;
                return f(m.x, m.y, lerpf(da, db, v));
            },
            reversed(f, a.mid()));
    }
    void fill(const Surface &f, Rect r, float radius, Mat mat, float d = 0, float step = .16f) const {
        std::vector<float> rows;
        for (int i = 0; i < kArc; i++)
            rows.push_back(r.b + radius * (1 - std::cos(kHalfPi * i / kArc)));
        for (float v : stations(r.b + radius, r.t - radius, {}, step))
            rows.push_back(v);
        for (int i = kArc; i-- > 0;)
            rows.push_back(r.t - radius * (1 - std::cos(kHalfPi * i / kArc)));
        patch(
            std::max(2, int((r.r - r.l) / step)), rows.size() - 1, mat,
            [&](float u, float v) {
                float z = rows[std::lround(v * (rows.size() - 1))];
                float edge = std::max({0.f, radius - (z - r.b), radius - (r.t - z)});
                float cut = radius - std::sqrt(std::max(0.f, sq(radius) - sq(edge)));
                return f(lerpf(r.l + cut, r.r - cut, u), z, d);
            },
            reversed(f, r.mid()));
    }
    // Raised (or, with negative height, recessed) panel with a chamfered edge.
    void pad(const Surface &f, Rect r, float radius, float height, Mat mat, float bevel = .006f) const {
        Rect top = r.inset(bevel);
        float rt = std::max(.0005f, radius - bevel);
        ring(f, r, radius, r, radius, mat, 0, height * .8f);
        ring(f, r, radius, top, rt, mat, height * .8f, height);
        fill(f, top, rt, mat, height);
    }
    void outline(const Surface &f, Rect r, float radius, float thick, Mat mat, float d = 0) const {
        patch(6, kRing, mat, [&](float u, float v) {
            int i = std::lround(v * kRing);
            Vec2 a = perimeter(r, radius, i), q = perimeter(r, radius, i + 1),
                 p = perimeter(r, radius, i + kRing - 1);
            Vec2 t = q - p;
            float l = std::max(1e-5f, length(t)), c = std::cos(u * kTwoPi) * thick,
                  s = std::sin(u * kTwoPi) * thick;
            return f(a.x + t.y / l * c, a.y - t.x / l * c, d - s);
        });
    }
    void trace(const Surface &f, Vec2 a, Vec2 b, float thick, Mat mat, float d = 0, float step = .15f) const {
        int n = std::max(1, int(length(b - a) / step));
        std::vector<Vec3> path;
        for (int i = 0; i <= n; i++) {
            Vec2 p = a + (b - a) * (float(i) / n);
            path.push_back(f(p.x, p.y, d));
        }
        pipe(path, thick, mat, .001f, 6);
    }
    // One continuous stamping. Rows below `split` stretch down to `base(u)`,
    // which carries wheel arches without cutting the panel into pieces. Rows
    // above it can stretch to `crest(u)` where a wing meets a bonnet.
    void wall(const Surface &f, Rect r, const std::vector<Opening> &holes, Mat mat, float step = .1f,
              const std::function<float(float)> &base = {}, float split = 0, std::vector<float> us = {},
              const std::function<float(float)> &crest = {}) const {
        std::vector<float> vs;
        if (base)
            vs.push_back(split);
        for (auto &h : holes) {
            us.insert(us.end(), {h.rect.l, h.rect.r});
            vs.insert(vs.end(), {h.rect.b, h.rect.t});
        }
        us = stations(r.l, r.r, us, step);
        vs = stations(r.b, r.t, vs, step);
        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        bool flip = reversed(f, r.mid());
        for (size_t j = 0; j < vs.size(); j++)
            for (size_t i = 0; i < us.size(); i++) {
                float u = us[i], v = vs[j];
                if (base && v < split)
                    v = lerpf(base(u), split, (v - r.b) / (split - r.b));
                if (crest && v > split)
                    v = lerpf(split, crest(u), (v - split) / (r.t - split));
                uint32_t a = m.positions.size(), b = a + 1, d = a + us.size(), c = d + 1;
                m.positions.push_back(f(u, v, 0));
                if (i + 1 == us.size() || j + 1 == vs.size())
                    continue;
                float mu = (u + us[i + 1]) * .5f, mv = (vs[j] + vs[j + 1]) * .5f;
                if (std::any_of(holes.begin(), holes.end(), [&](auto &h) { return h.rect.contains(mu, mv); }))
                    continue;
                if (flip)
                    std::swap(b, d);
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            }
        geom_ops::append_mesh(mesh, m, frame);
        for (auto &h : holes)
            ring(f, h.rect, .0002f, h.rect, h.radius, mat);
    }
    template <class Lo, class Hi> void band(const Surface &f, float u0, float u1, Lo lo, Hi hi, Mat mat,
                                            float d = .0018f, float step = .04f, int rows = 6) const {
        patch(
            std::max(1, int((u1 - u0) / step)), rows, mat,
            [&](float u, float v) {
                float s = lerpf(u0, u1, u);
                return f(s, lerpf(lo(s), hi(s), v), d);
            },
            reversed(f, {(u0 + u1) * .5f, lo((u0 + u1) * .5f)}));
    }
    void text(const Surface &f, Vec2 center, float height, std::string_view s, Mat mat, float weight = .17f,
              float d = .0022f, float squeeze = 1, bool mirror = false) const {
        float unit = squeeze * height / 6, w = weight * height * .5f * std::sqrt(squeeze),
              pitch = 6.1f * unit;
        auto advance = [&](char c) {
            return c == 'I' ? .55f * pitch : c == ' ' || c == '1' ? .72f * pitch : pitch;
        };
        float span = -2.1f * unit;
        for (char c : s)
            span += advance(c);
        float cursor = center.x - span * .5f, low = center.y - height * .5f;
        for (char c : s) {
            auto g = glyph(c);
            std::vector<Vec2> line;
            float shift = (advance(c) - pitch) * .5f;
            auto stroke = [&] {
                if (line.size() < 2)
                    return;
                std::vector<Vec2> knots;
                std::swap(knots, line);
                // Short chords let long strokes drape over a crowned panel.
                for (Vec2 k : rounded(knots)) {
                    Vec2 p{cursor + shift + k.x * unit, low + w + k.y * (height - 2 * w) / 6};
                    Vec2 a = line.empty() ? p : line.back();
                    for (int j = 1, m = std::ceil(length(p - a) / .07f); j < m; j++)
                        line.push_back(a + (p - a) * (float(j) / m));
                    line.push_back(p);
                }
                int n = line.size();
                bool loop = length(line.front() - line.back()) < 1e-5f;
                patch(
                    n - 1, weight * height > .05f ? 3 : 1, mat,
                    [&](float u, float v) {
                        int i = std::lround(u * (n - 1));
                        auto dir = [&](int k) {
                            Vec2 e = line[k + 1] - line[k];
                            return e / length(e);
                        };
                        Vec2 a = i ? dir(i - 1) : loop ? dir(n - 2) : dir(0);
                        Vec2 b = i < n - 1 ? dir(i) : loop ? dir(0) : dir(n - 2);
                        Vec2 na{-a.y, a.x}, nb{-b.y, b.x}, m = na + nb;
                        m = m * (2 / std::max(1.35f, dot(m, m)));
                        Vec2 p = line[i] + m * (w * (2 * v - 1));
                        if (!loop && i == 0)
                            p = p - a * w;
                        if (!loop && i == n - 1)
                            p = p + a * w;
                        if (mirror)
                            p.x = 2 * center.x - p.x;
                        return f(p.x, p.y, d);
                    },
                    reversed(f, center) != mirror);
                line.clear();
            };
            for (size_t i = 0; i < g.size(); i++) {
                if (g[i] == ' ') {
                    stroke();
                    continue;
                }
                line.push_back({float(g[i] - '0'), float(g[i + 1] - '0')});
                i++;
            }
            stroke();
            cursor += advance(c);
        }
    }
    // Axis along +Y. Knots are axial position and radius, ordered so that the
    // exposed face lies left of travel (outboard for a falling radius).
    void lathe(const std::vector<Vec2> &profile, Mat mat, int n = 48,
               const std::function<Vec3(Vec3)> &load = {}) const {
        patch(n, profile.size() - 1, mat, [&](float u, float v) {
            Vec2 p = profile[std::lround(v * (profile.size() - 1))];
            float a = u == 1 ? 0 : u * kTwoPi;
            Vec3 q{std::cos(a) * p.y, p.x, -std::sin(a) * p.y};
            return load ? load(q) : q;
        });
    }
};

// Coachwork on a rounded plan. `s` runs along the outline from the front
// centreline, positive down the left side, so glass can wrap a corner.
struct Shell {
    float front, rear, half;
    float noseBow, tailBow, noseRadius, tailRadius;
    float low, cant, cove, crown;
    float lean = 0, ripple = .0011f;
    std::function<float(float)> rake{};
    float rakeFrom = 1e9f; // Station where the sides begin to follow the screen
    std::function<float(float, float)> deck{};
    std::vector<Vec2> pos{}, nrm{};
    std::vector<float> dist{};
    float length = 0, sideS = 0, sideX = 0;

    void init() {
        auto end = [&](float bow, float r, float tip, float dir, bool reverse) {
            std::vector<Vec2> p, n;
            float y = half - r, a = 0;
            for (int i = 0; i < 12; i++) {
                a = std::atan(2 * bow * y / sq(half));
                y = half - r + r * std::sin(a);
            }
            for (int i = 0; i < 40; i++) {
                float t = y * i / 40, b = std::atan(2 * bow * t / sq(half));
                p.push_back({tip - dir * bow * sq(t / half), t});
                n.push_back({dir * std::cos(b), std::sin(b)});
            }
            float c = tip - dir * bow * sq(y / half) - dir * r * std::cos(a);
            for (int i = 0; i <= 24; i++) {
                float b = lerpf(a, kHalfPi, i / 24.f);
                p.push_back({c + dir * r * std::cos(b), half - r + r * std::sin(b)});
                n.push_back({dir * std::cos(b), std::sin(b)});
            }
            if (reverse) {
                std::reverse(p.begin(), p.end());
                std::reverse(n.begin(), n.end());
            }
            pos.insert(pos.end(), p.begin(), p.end());
            nrm.insert(nrm.end(), n.begin(), n.end());
        };
        end(noseBow, noseRadius, front, 1, false);
        size_t k = pos.size() - 1;
        end(tailBow, tailRadius, rear, -1, true);
        dist = {0};
        for (size_t i = 1; i < pos.size(); i++)
            dist.push_back(dist.back() + sierra::length(pos[i] - pos[i - 1]));
        length = dist.back();
        sideS = dist[k];
        sideX = pos[k].x;
    }
    float s(float x) const { return sideS + sideX - x; }
    Rect side(float sign, float x0, float x1, float z0, float z1) const {
        return sign > 0 ? Rect{s(x1), s(x0), z0, z1} : Rect{-s(x0), -s(x1), z0, z1};
    }
    void plan(float u, Vec2 &p, Vec2 &n) const {
        u = std::remainder(u, 2 * length);
        float a = std::abs(u);
        size_t i = std::clamp<size_t>(std::upper_bound(dist.begin(), dist.end(), a) - dist.begin(), 1,
                                      dist.size() - 1);
        float t = saturate((a - dist[i - 1]) / std::max(1e-6f, dist[i] - dist[i - 1]));
        p = pos[i - 1] + (pos[i] - pos[i - 1]) * t;
        n = nrm[i - 1] + (nrm[i] - nrm[i - 1]) * t;
        if (u < 0)
            p.y = -p.y, n.y = -n.y;
    }
    float eave(float u) const {
        if (!deck)
            return cant;
        Vec2 p, n;
        plan(u, p, n);
        return deck(p.x - n.x * cove, p.y - n.y * cove) - cove;
    }
    Vec3 operator()(float u, float z, float d) const {
        Vec2 p, n;
        plan(u, p, n);
        float top = eave(u), a = clampf((z - top) / cove, 0, kHalfPi);
        float in = cove * (1 - std::cos(a)) + lean * std::max(0.f, z - low - 1);
        float h = std::min(z, top) + cove * std::sin(a);
        float buckle = ripple * gradient_noise({p.x * 2.1f, p.y * 2.1f, h * 2.7f});
        float out = d * std::cos(a) - in + buckle;
        float share =
            rakeFrom < front ? saturate((p.x - rakeFrom) / (front - rakeFrom)) : sq(std::max(0.f, n.x));
        float back = rake ? rake(h) * share : 0.f;
        return {p.x + n.x * out - back, p.y + n.y * out, h + d * std::sin(a)};
    }
    Vec3 roof(float u, float t, float d) const {
        Vec3 e = (*this)(u, eave(u) + cove * kHalfPi, 0);
        Vec3 p = lerp(e, {clampf(e.x, rear + half * .8f, front - half * .8f), 0, e.z}, t);
        p.z = deck ? deck(p.x, p.y) : p.z + camber(p.x, p.y) * saturate(t / .08f);
        p.z += d;
        return p;
    }
    // Flat chart in x and y for numerals, hatches and plant on the roof.
    Surface top() const {
        return [this](float x, float y, float d) { return Vec3{x, y, cant + cove + camber(x, y) + d}; };
    }
    float camber(float x, float y) const {
        float run = saturate(std::min(front - cove - x, x - rear - cove) / (.6f * half));
        return crown * (1 - sq(y / (half - cove))) * (1 - sq(1 - run));
    }
    Surface skin() const {
        return [this](float u, float z, float d) { return (*this)(u, z, d); };
    }
    void close(Assembly a, Mat mat, int rows = 12) const {
        int n = int(2 * length / .09f);
        a.patch(n, 7, mat, [&](float u, float v) {
            float s = (2 * u - 1) * length;
            return (*this)(s, eave(s) + cove * kHalfPi * v, 0);
        });
        a.patch(n, rows, mat, [&](float u, float t) { return roof((2 * u - 1) * length, t, 0); });
    }
};

struct WheelSpec {
    float radius, half, rim, axle;
    int lugs, vents;
    float bolt; // Lug circle radius
};

struct Rig {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float wear = saturate(.7f * env.weathering + .3f * env.age * env.weathering),
          wet = saturate(env.moisture);
    float burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);
    PartId rubber = asset.register_part("Pneumatic tires", "vehicle.tire");
    PartId rolling = asset.register_part("Wheels and hubs", "vehicle.wheel");
    PartId ground = asset.register_part("Asphalt bay", "ground.asphalt");
    PartId debris = asset.register_part("Fallen leaves", "ground.litter");
    PartId cover = asset.register_part("Settled snow", "ground.snow");

    Assembly group(const char *name, PartId part) {
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part};
    }

    Mat finish(const char *name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(metal > 0 ? B::GalvanizedSteel : B::DarkInterior));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(lerp(rgb, {.018f, .015f, .013f}, .9f * burn),
                                                     lerpf(nir, .03f, .9f * burn));
        m.weathering_tint = lerp(rgb * .7f, {.12f, .1f, .078f}, .32f);
        m.roughness = lerpf(rough, .92f, burn);
        m.roughness_variation = .05f;
        m.moisture_darkening = .13f;
        m.metallic = metal * (1 - burn);
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .09f;
        return asset.custom_materials.register_material(m);
    }
    // Sun chalks the binder and dulls the clear before it bleaches pigment.
    Mat enamel(const char *name, Vec3 rgb, float nir) {
        Vec3 c = lerp(rgb, Vec3(luminance(rgb) * .7f + .04f), .09f * wear);
        auto m = asset.custom_materials.get(finish(name, c, nir, .3f + .16f * wear, 0, .86f - .4f * wear));
        m.mat_class = MaterialClass::OpaqueDielectric;
        m.weathering_tint = lerp(c, {.165f, .134f, .098f}, .62f);
        m.coat_roughness = .045f + .11f * wear;
        m.thermal_emissivity = .9f;
        m.density_kg_m3 = 7800;
        return asset.custom_materials.set_material(m);
    }
    Mat glazing(const char *name, Vec3 tint) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = name;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint * (1 - .8f * burn), luminance(tint) * .62f);
        return asset.custom_materials.register_material(m);
    }
    Mat lampGlass = glazing("lamp_cover", {.86f, .87f, .88f});
    Mat black = finish("shadow_black", {.004f, .004f, .004f}, .008f, .95f);
    Mat plastic = finish("moulded_abs", {.012f, .0125f, .0135f}, .035f, .52f);
    Mat seal = finish("epdm_seal", {.009f, .009f, .0095f}, .025f, .72f);
    Mat frit = finish("ceramic_frit", {.007f, .0075f, .009f}, .02f, .12f, 0, .7f);
    Mat chrome = finish("bright_chromium", {.6f, .62f, .645f}, .66f, .11f, .97f);
    Mat steel = finish("brushed_stainless", {.44f, .445f, .45f}, .52f, .33f, .92f);
    Mat frameBlack = finish("chassis_black", {.014f, .014f, .015f}, .03f, .6f, 0, .1f);
    Mat ruby = finish("ruby_lens", {.33f, .006f, .008f}, .34f, .13f, 0, .9f);
    Mat amber = finish("amber_lens", {.62f, .15f, .006f}, .4f, .14f, 0, .9f);
    Mat opal = finish("clear_lens", {.6f, .62f, .64f}, .62f, .16f, 0, .9f);
    Mat tyre = finish("tyre_sidewall", Vec3(.017f - .006f * wet), .045f, .8f - .3f * wet);
    Mat tread = finish("tyre_tread", Vec3(.029f - .01f * wet), .055f, .86f - .3f * wet);
    Mat snowMat = finish("settled_snow", {.81f, .85f, .89f}, .74f, .9f);

    void headlamp(Assembly a, const Surface &f, Vec2 c, float r, Mat bezel) {
        auto polar = [&](float t, float k, float d) {
            return f(c.x + r * k * std::cos(t * kTwoPi), c.y + r * k * std::sin(t * kTwoPi), d);
        };
        bool flip = Assembly::reversed(f, c);
        a.patch(
            36, 8, chrome,
            [&](float t, float v) { return polar(t, 1 - .82f * v, .008f + .034f * sq(1 - .82f * v)); }, flip);
        a.patch(
            20, 4, opal, [&](float t, float v) { return polar(t, .34f * (1 - v), .013f + .016f * v); }, flip);
        a.patch(
            36, 6, lampGlass,
            [&](float t, float v) { return polar(t, 1 - v, .044f + .014f * (1 - sq(1 - v))); }, flip);
        a.patch(
            36, 6, bezel,
            [&](float t, float v) {
                float b = v * kPi;
                return polar(t, 1.1f - .1f * std::cos(b),
                             .046f * std::pow(std::sin(b * .5f), .5f) + .01f * std::sin(b));
            },
            !flip);
    }
    void marker(Assembly a, const Surface &f, Vec2 c, float r, Mat lens, Mat bezel) {
        bool flip = Assembly::reversed(f, c);
        auto polar = [&](float t, float k, float d) {
            return f(c.x + r * k * std::cos(t * kTwoPi), c.y + r * k * std::sin(t * kTwoPi), d);
        };
        a.patch(
            28, 5, bezel,
            [&](float t, float v) {
                return polar(t, 1.18f - .2f * v, .02f * std::sin(kPi * (.05f + .75f * v)));
            },
            flip);
        a.patch(
            28, 6, lens,
            [&](float t, float v) {
                return polar(t, 1 - v,
                             .013f + .012f * (1 - sq(1 - v)) + (v < 1 ? .0012f * std::sin(t * 36 * kPi) : 0));
            },
            flip);
    }
    // Fluted rectangular lens in a black gasket.
    void lens(Assembly a, const Surface &f, Rect r, Mat mat, float height = .018f, Mat bezel = 0) {
        float w = std::min(r.r - r.l, r.t - r.b);
        a.pad(f, r.inset(-.008f), .16f * w + .004f, height * .45f, bezel ? bezel : seal, .003f);
        a.pad(f, r, .16f * w, height, mat, .15f * w);
        int n = std::clamp(int((r.r - r.l) / .03f), 0, 26);
        for (int i = 1; i < n; i++) {
            float u = lerpf(r.l + .1f * w, r.r - .1f * w, float(i) / n);
            a.trace(f, {u, r.b + .2f * w}, {u, r.t - .2f * w}, .0022f, mat, height, 1);
        }
    }
    void window(Assembly a, PartId glassPart, const Surface &f, Rect r, float radius, Mat pane,
                float seat = .024f, Mat gasket = 0) {
        Mat g = gasket ? gasket : seal;
        Rect in = r.inset(seat);
        float ri = std::max(.004f, radius - seat * .5f);
        a.ring(f, r, radius, r, radius, g, 0, .004f);
        a.ring(f, r, radius, in, ri, g, .004f, .002f, 2);
        a.ring(f, in, ri, in, ri, g, .002f, -.02f);
        a.as(glassPart).fill(f, in.inset(-.004f), ri, pane, -.009f, .25f);
    }

    uint32_t wheel(const WheelSpec &w, bool dual, Mat disc, Mat hub) {
        Prototype proto;
        proto.name = dual ? "Dual drive wheel" : "Steer wheel";
        Assembly a{proto.meshes.emplace_back(), rubber};
        float pitch = dual ? w.half * 2.24f : 0;
        auto loaded = [&](Vec3 p) {
            float bulge = 1 + .06f * bell((p.z + w.axle) / .07f);
            p.z = std::max(p.z, -w.axle);
            return Vec3{p.x, p.y * bulge, p.z};
        };
        for (int k = 0; k < (dual ? 2 : 1); k++) {
            auto t = a.local(at(Y * (-pitch * k)));
            float h = w.half, R = w.radius, m = (R + w.rim) * .5f, step = R - w.rim;
            for (float s : sides) {
                t.patch(
                    96, 11, tyre,
                    [&](float u, float v) {
                        const Vec2 pts[]{
                            {.70f, w.rim - .012f},    {.80f, w.rim + .004f},    {.86f, w.rim + .02f},
                            {.90f, w.rim + .036f},    {.965f, m - .22f * step}, {1.0f, m},
                            {.995f, m + .16f * step}, {.965f, m + .3f * step},  {.945f, m + .31f * step},
                            {.93f, R - .042f},        {.9f, R - .02f},          {.85f, R - .009f}};
                        Vec2 p = pts[std::lround(v * 11)];
                        float b = (u == 1 ? 0 : u) * kTwoPi;
                        return loaded({std::cos(b) * p.y, s * p.x * h, std::sin(b) * p.y});
                    },
                    s < 0);
                for (float r : {w.rim + .045f, m + .05f * step, m + .2f * step})
                    t.lathe(s > 0 ? std::vector<Vec2>{{.985f * h, r + .004f},
                                                      {1.006f * h, r},
                                                      {.985f * h, r - .004f}}
                                  : std::vector<Vec2>{{-.985f * h, r - .004f},
                                                      {-1.006f * h, r},
                                                      {-.985f * h, r + .004f}},
                            tyre, 96, loaded);
            }
            // Four circumferential grooves in a rib tread.
            constexpr int ribs = 5;
            float width = 1.7f * h / ribs, groove = .011f;
            for (int i = 0; i < ribs; i++) {
                float y0 = -.85f * h + i * width + (i ? groove * .5f : 0),
                      y1 = -.85f * h + (i + 1) * width - (i < ribs - 1 ? groove * .5f : 0);
                auto crown = [&](float y) { return R - .009f * sq(y / (.85f * h)); };
                t.lathe({{y0, crown(y0)}, {(y0 + y1) / 2, crown((y0 + y1) / 2)}, {y1, crown(y1)}}, tread, 96,
                        loaded);
                if (i < ribs - 1) {
                    t.lathe({{y1, crown(y1)}, {y1, crown(y1) - .013f}}, tyre, 96, loaded);
                    t.lathe({{y1, crown(y1) - .013f}, {y1 + groove, crown(y1) - .013f}}, black, 96, loaded);
                    t.lathe({{y1 + groove, crown(y1) - .013f}, {y1 + groove, crown(y1)}}, tyre, 96, loaded);
                }
            }
            // Shoulder lugs break the silhouette of the contact edge.
            for (int i = 0; i < 64; i++)
                for (float s : sides) {
                    float b = kTwoPi * i / 64;
                    t.patch(
                        2, 2, tread,
                        [&](float u, float v) {
                            float q = b + (u - .5f) * .052f, r = lerpf(R - .034f, R - .007f, v);
                            return loaded({std::cos(q) * r, s * h * lerpf(.952f, .875f, v), std::sin(q) * r});
                        },
                        s < 0);
                }
        }
        auto sidewall = [&](float u, float v, float d) {
            float r = (w.radius + w.rim) * .5f + v, b = kHalfPi - u / r;
            return Vec3{-std::cos(b) * r, w.half * 1.0f + d, std::sin(b) * r};
        };
        a.text(sidewall, {0, .035f * w.radius}, .032f, dual ? "TUBELESS" : "ALL STEEL RADIAL", tyre, .2f,
               .003f);
        a.text(sidewall, {3.05f * w.radius * .77f, .035f * w.radius}, .032f, "MUNICIPAL SERVICE", tyre, .2f,
               .003f);

        auto b = a.as(rolling);
        float h = w.half, rim = w.rim, face = dual ? -.42f * h : .66f * h,
              core = w.bolt + .055f * rim / .286f;
        b.lathe({{.80f * h, rim + .012f},
                 {.86f * h, rim + .012f},
                 {.875f * h, rim + .003f},
                 {.86f * h, rim - .009f},
                 {.74f * h, rim - .013f},
                 {.62f * h, rim - .028f},
                 {dual ? -.2f * h : .4f * h, rim - .034f}},
                disc, 72);
        // Hand holes lie on the cone joining the barrel to the bolting face.
        Vec2 outer{dual ? -.2f * h : .4f * h, rim - .034f}, inner{face, core};
        float slant = length(outer - inner), mean = (outer.y + inner.y) * .5f;
        Surface cone = [=](float u, float v, float d) {
            Vec2 p = inner + (outer - inner) * (v / slant), t = (outer - inner) / slant;
            float bow = .1f * slant * std::sin(kPi * saturate(v / slant));
            Vec2 q = p + Vec2{t.y, -t.x} * (d + bow);
            float g = u / mean;
            return Vec3{std::cos(g) * q.y, q.x, std::sin(g) * q.y};
        };
        std::vector<Opening> vents;
        float turn = kTwoPi * mean / w.vents, vent = std::min(.33f * slant, .3f * turn);
        for (int i = 0; i < w.vents; i++)
            vents.push_back({{(i + .5f) * turn - vent, (i + .5f) * turn + vent, .5f * slant - .62f * vent,
                              .5f * slant + .62f * vent},
                             .6f * vent});
        b.wall(cone, {0, kTwoPi * mean, 0, slant}, vents, disc, .03f);
        for (auto &v : vents)
            b.ring(cone, v.rect, v.radius, v.rect, v.radius, disc, 0, -.012f);
        b.lathe({{face, core + .002f}, {face + .002f, core * .5f}, {face + .002f, .02f}}, disc, 48);
        b.rod(Y * (-1.3f * h), Y * (std::min(face, outer.x) - .03f), rim - .045f, black, 40);
        float hubR = w.bolt * .68f, reach = dual ? face + .13f * rim / .286f + .02f : face + .05f;
        b.lathe({{face, hubR + .008f},
                 {face + .008f, hubR},
                 {reach - .012f, hubR * .94f},
                 {reach, hubR * .86f},
                 {reach + .004f, hubR * .4f},
                 {reach + .005f, .001f}},
                hub, 40);
        for (int i = 0; i < w.lugs; i++) {
            float g = kTwoPi * i / w.lugs;
            Vec3 p{std::cos(g) * w.bolt, face, std::sin(g) * w.bolt};
            float n = .11f * w.bolt + .001f;
            b.rod(p, p + Y * .007f, n * 1.35f, steel, 16);
            b.rod(p + Y * .007f, p + Y * .03f, n, dual ? steel : chrome, 6);
            b.rod(p + Y * .03f, p + Y * .042f, n * .55f, steel, 8);
            if (i >= 8)
                continue;
            float k = kTwoPi * (i + .5f) / 8;
            Vec3 q{std::cos(k) * hubR * .72f, reach, std::sin(k) * hubR * .72f};
            b.rod(q, q + Y * .011f, .0085f, steel, 6);
        }
        b.rod(Vec3{.62f * rim, face - .01f, .55f * rim}, Vec3{.72f * rim, face + .035f, .6f * rim}, .005f,
              steel, 6);
        return asset.add_prototype(std::move(proto));
    }
    void mount(uint32_t proto, const WheelSpec &w, float x, float track, float steer = 0) {
        InstanceGroup g;
        g.prototype_index = proto;
        Rng rng(seed.child("wheel", uint64_t((x + 20) * 100)));
        for (float s : sides) {
            // Sides are authored facing +Y. Only the disc may spin: the tire is
            // flattened in the prototype, so placements stay upright.
            float toe = steer + rng.range(-.006f, .006f);
            g.add(at({x, s * track, w.axle}) * Mat4::rotation_z(toe + (s < 0 ? kPi : 0)));
        }
        asset.instances.push_back(std::move(g));
    }
    // Lip, liner and mud flap round an aperture struck from the axle.
    void arch(Assembly a, const Surface &f, float u, float z, float r, float low, Mat lip,
              float depth = .42f) {
        auto path = [&](float t) {
            float straight = std::max(0.f, z - low), total = kPi * r + 2 * straight, k = t * total;
            if (k < straight)
                return Vec2{u - r, low + k};
            if (k > total - straight)
                return Vec2{u + r, low + total - k};
            float b = kPi - (k - straight) / r;
            return Vec2{u + r * std::cos(b), z + r * std::sin(b)};
        };
        bool flip = Assembly::reversed(f, {u, z + r});
        a.patch(
            64, 5, lip,
            [&](float t, float v) {
                Vec2 p = path(t), o = p - Vec2{u, std::min(z, p.y)};
                o = o / std::max(.01f, length(o));
                p = p + o * (.045f * (1 - v));
                return f(p.x, p.y, .003f + .016f * std::sin(kPi * (.12f + .8f * v)));
            },
            !flip);
        a.patch(
            64, 4, black,
            [&](float t, float v) {
                Vec2 p = path(t);
                Vec3 q = f(p.x, p.y, .01f);
                q.y -= std::copysign(depth * v, q.y);
                return q;
            },
            !flip);
    }
    void plate(Assembly a, const Surface &f, Vec2 c, std::string_view digits, Mat face, Mat ink) {
        a.pad(f, {c.x - .165f, c.x + .165f, c.y - .088f, c.y + .088f}, .012f, .012f, plastic, .004f);
        a.pad(f, {c.x - .152f, c.x + .152f, c.y - .076f, c.y + .076f}, .01f, .016f, face, .002f);
        a.text(f, {c.x, c.y - .006f}, .07f, digits, ink, .16f, .0168f, .72f);
        for (float s : sides)
            a.trace(f, {c.x + s * .09f, c.y + .058f}, {c.x + s * .09f + .001f, c.y + .058f}, .005f, steel,
                    .017f);
    }

    void bay(float x0, float x1, float wide, const std::vector<Vec2> &tracks, Vec2 drip, bool lines = true) {
        auto &hint = asset.terrain_hint;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.scatter_grass = false;
        hint.slope_deg = hint.relief_amplitude = hint.accent_radius = 0;
        hint.patch_radius = 28;
        hint.preferred_target_z = 1.35f;
        hint.preferred_camera_dist = 9;
        CutoutVolume pad;
        pad.half_extents = {std::max(x1, -x0) + 3, wide + 4, .1f};
        pad.target_z = -.003f;
        asset.cutouts.push_back(pad);
        auto a = group("Tire-polished asphalt", ground);
        a.patch(int((x1 - x0) / .08f), int(2 * wide / .08f), hint.ground_material,
                [&](float u, float v) { return Vec3{lerpf(x0, x1, u), (2 * v - 1) * wide, 0}; });
        if (lines) {
            auto worn = asset.custom_materials.get(hint.ground_material);
            worn.name = "worn_traffic_paint";
            worn.reflectance = Spectrum12::from_rgb_and_nir({.42f, .41f, .37f}, .41f);
            Mat line = asset.custom_materials.register_material(worn);
            for (float s : sides)
                a.patch(int((x1 - x0) * 40), 6, line, [&](float u, float v) {
                    Vec3 p{lerpf(x0 + .12f, x1 - .12f, u), s * (wide - .2f) + .1f * (v - .5f), 0};
                    p.z = .0014f + .0028f * gradient_noise(p * 41) + .0014f * gradient_noise(p * 7) -
                          .001f * wear;
                    return p;
                });
        }
        tyreTracks = tracks;
        oilSpot = drip;
        litter(x0, x1, wide);
        if (snowfall > 0) {
            auto w = group("Drifted snow on the bay", cover);
            w.patch(int((x1 - x0) / .06f), int(2 * wide / .06f), snowMat, [&](float u, float v) {
                Vec3 p{lerpf(x0, x1, u), (2 * v - 1) * wide, 0};
                float body = saturate((std::abs(p.y) - 1.0f) / .5f),
                      edge = saturate(20 * std::min({u, v, 1 - u, 1 - v}));
                float h = snowfall - .42f + .5f * fbm(p * 1.3f, 3) + .1f * gradient_noise(p * 9);
                p.z = clampf(.09f * h, -.02f, .1f) * body * edge - .004f * (1 - body * edge);
                return p;
            });
        }
    }
    std::vector<Vec2> tyreTracks{};
    Vec2 oilSpot{};

    void litter(float x0, float x1, float wide) {
        float autumn = smoothstep(.55f, .72f, env.season) * (1 - smoothstep(.88f, 1.f, env.season));
        int count = int(150 * autumn + 60 * env.wind_damage);
        if (!count)
            return;
        auto m = asset.custom_materials.get(mat_id(B::DryGrass));
        m.name = "maple_leaf_litter";
        m.mat_class = MaterialClass::ThinFoliage;
        m.reflectance = Spectrum12::from_rgb_and_nir({.17f, .075f, .022f}, .43f);
        m.transmittance = Spectrum12::from_rgb_and_nir({.08f, .025f, .006f}, .3f);
        Mat leaf = asset.custom_materials.register_material(m);
        Prototype proto;
        proto.name = "Fallen leaf";
        Assembly a{proto.meshes.emplace_back(), debris};
        a.patch(8, 4, leaf, [](float u, float v) {
            float w = .034f * std::sin(kPi * std::pow(u, .8f)) * (1 + .22f * std::cos(u * 30)),
                  y = (2 * v - 1) * w;
            return Vec3{(u - .5f) * .09f, y, .004f + .22f * std::abs(y) + .006f * std::sin(u * 5)};
        });
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("leaf", i));
            float x = rng.range(x0 + .1f, x1 - .1f), y = rng.range(-wide + .1f, wide - .1f);
            float yaw = rng.range(0, kTwoPi), size = rng.range(.6f, 1.25f), tone = rng.range(.6f, 1.5f);
            InstanceState st;
            st.tint_scale = {tone, tone * rng.range(.7f, 1.5f), tone};
            g.add(at({x, y, .002f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        asset.instances.push_back(std::move(g));
    }

    void snowOn(const Shell &shell, float depth) {
        if (snowfall <= 0)
            return;
        auto a = group("Roof snow", cover);
        a.patch(int(2 * shell.length / .1f), 16, snowMat, [&](float u, float t) {
            Vec3 p = shell.roof((2 * u - 1) * shell.length, t, 0);
            float h = depth * snowfall * (1 + .3f * gradient_noise(p * 2.2f) + .12f * gradient_noise(p * 9));
            return p + Z * lerpf(-.004f, h, std::sqrt(smoothstep(0, .2f, t)));
        });
    }

    // Rays supply occlusion and rain exposure. Tires throw the road film.
    void weather(const std::vector<float> &axles, float axle, double mass) {
        AttrBakeOptions bake;
        bake.ao_samples = 28;
        geom_ops::populate_surface_attrs(asset, bake);
        Vec3 offset = Rng(seed.child("dust")).unit_sphere() * 17;
        for (auto &m : asset.meshes) {
            bool road = m.name.starts_with("Tire-polished");
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = m.positions[i];
                auto &t = m.attrs[i];
                if (road) {
                    float oil = bell((p.x - oilSpot.x) * 1.9f) * bell((p.y - oilSpot.y) * 3.1f), lane = 0;
                    for (Vec2 k : tyreTracks)
                        lane = std::max(lane, bell((std::abs(p.y) - k.x) / k.y));
                    t.moisture = saturate(
                        .3f * oil + .1f * lane +
                        wet * (.12f + .5f * smoothstep(-.1f, .3f, gradient_noise(p * .7f + offset))));
                    t.color_jitter = .5f * gradient_noise(p * 1.7f + offset) + .4f * gradient_noise(p * 12) -
                                     .3f * lane - .7f * oil;
                    continue;
                }
                float near = 9;
                for (float x : axles)
                    near = std::min(near, std::hypot(p.x - x, p.z - axle));
                float cast = bell((near - axle - .1f) / .3f),
                      film = std::exp(-2.3f * std::max(0.f, p.z - .35f));
                float back = p.x < axles.back() ? .5f * std::exp(-1.2f * std::max(0.f, p.z - .5f)) : 0;
                float n = .9f + .75f * gradient_noise(p * 5 + offset) + .45f * gradient_noise(p * 21);
                float splash = saturate((.75f * film + .6f * cast + back) * n);
                t.wear = wear * (.05f + .7f * splash);
                t.color_jitter = wear * (.3f * splash + .12f * gradient_noise(p * 1.4f + offset));
                t.drip_factor *= wear * .8f;
                t.moisture = .25f * wet * splash;
            }
        }
        for (auto &proto : asset.prototypes) {
            bool rolls = proto.name.ends_with("wheel");
            for (auto &m : proto.meshes)
                for (size_t i = 0; i < m.positions.size(); i++) {
                    Vec3 p = m.positions[i];
                    auto &t = m.attrs[i];
                    if (!rolls) {
                        t.height_above_ground = 1;
                        t.sky_exposure = .15f;
                        t.drip_factor = 0;
                        continue;
                    }
                    t.height_above_ground = p.z + axle;
                    t.sky_exposure = .1f;
                    t.drip_factor = 0;
                    t.wear =
                        wear * saturate(.3f + .5f * gradient_noise(p * 9) + .3f * gradient_noise(p * 31));
                    t.color_jitter = wear * (.4f * gradient_noise(p * 14) + .4f * gradient_noise(p * 47));
                }
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

// Low-floor coach, front toward +X, kerb side toward -Y.
struct TransitBus : Rig {
    static constexpr float kFrontAxle = 3.72f, kRearAxle = -3.3f, kSill = 1.2f, kHead = 2.44f, kFloor = .39f;
    static constexpr WheelSpec tireSpec{.488f, .14f, .286f, .474f, 10, 10, .143f};
    PartId body = asset.register_part("Coachwork", "vehicle.body");
    PartId trim = asset.register_part("Bumpers, seals and mirrors", "vehicle.trim");
    PartId glass = asset.register_part("Bonded glazing", "vehicle.glass");
    PartId door = asset.register_part("Bi-fold passenger doors", "vehicle.door");
    PartId lamp = asset.register_part("Lamps and destination sign", "vehicle.lamp");
    PartId plant = asset.register_part("Rooftop plant", "vehicle.roof_equipment");
    PartId cabin = asset.register_part("Saloon and driver's cab", "vehicle.interior");
    PartId rack = asset.register_part("Folding bicycle rack", "vehicle.cargo");
    PartId chassis = asset.register_part("Undercarriage", "vehicle.chassis");

    Vec3 livery{params.get_float("livery_r", .003f), params.get_float("livery_g", .05f),
                params.get_float("livery_b", .22f)};
    Mat white = enamel("municipal_white", {.62f, .63f, .62f}, .66f);
    Mat blue = enamel("transit_blue", livery, .2f);
    Mat sky = enamel("transit_sky_blue", {.05f, .27f, .5f}, .36f);
    Mat roofWhite = enamel("roof_white", {.58f, .58f, .56f}, .62f);
    Mat tinted = glazing("privacy_tint", {.40f, .43f, .44f});
    Mat clearTint = glazing("laminated_windscreen", {.74f, .79f, .78f});
    Mat lining = finish("melamine_lining", {.4f, .41f, .41f}, .45f, .5f, 0, .1f);
    Mat vinyl = finish("saloon_floor", {.07f, .075f, .08f}, .1f, .6f);
    Mat fabric = finish("seat_moquette", {.02f, .055f, .16f}, .3f, .85f);
    Mat shellGrey = finish("seat_shell", {.16f, .17f, .18f}, .2f, .5f);
    Mat yellow = finish("grab_pole_yellow", {.66f, .36f, .015f}, .5f, .32f, 0, .4f);
    Mat led = finish("sign_amber_led", {.95f, .42f, .03f}, .5f, .4f);
    Mat louvre = finish("louvre_black", {.018f, .018f, .02f}, .04f, .5f, 0, .15f);

    Shell shell{6.1f, -6.1f, 1.275f, .14f, .035f, .30f, .13f, .33f, 2.66f, .2f, .045f};
    Surface skin{};
    std::string route = params.get_string("route", "12"), fleet = params.get_string("fleet_number", "4127");

    void build() {
        shell.lean = .012f;
        shell.rake = [](float z) { return .11f * sq(std::max(0.f, z - 1.05f) / 1.6f); };
        shell.init();
        skin = shell.skin();
        coachwork();
        front();
        rear();
        roof();
        saloon();
        running();
        weather({kFrontAxle, kRearAxle}, tireSpec.axle, 12900);
    }

    float skirt(float u) const {
        float lift = shell.low;
        for (float x : {kFrontAxle, kRearAxle}) {
            float dx = std::abs(shell.sideS + shell.sideX - std::abs(u) - x);
            if (dx < .6f && std::abs(u) < shell.length)
                lift = std::max(lift, tireSpec.axle + std::sqrt(.36f - dx * dx));
        }
        return lift;
    }

    void coachwork() {
        auto a = group("Coach sides and corners", body);
        std::vector<Opening> holes;
        float nose = shell.sideS - .03f;
        auto opening = [&](float side, float x0, float x1, float z0, float z1) {
            holes.push_back({shell.side(side, x0, x1, z0, z1), .07f});
            return holes.back().rect;
        };
        holes.push_back({{-1.28f, 1.28f, 1.08f, 2.66f}, .1f}); // Windscreen and header sign
        Rect driver = opening(1, 4.42f, shell.sideX - .16f, 1.1f, kHead);
        Rect left = opening(1, -4.75f, 4.3f, kSill, kHead);
        Rect doorA = opening(-1, 4.46f, 5.66f, .36f, kHead);
        Rect mid = opening(-1, -.32f, 4.32f, kSill, kHead);
        Rect doorB = opening(-1, -2.02f, -.46f, .36f, kHead);
        Rect aft = opening(-1, -4.75f, -2.16f, kSill, kHead);
        std::vector<float> cuts;
        for (float s : sides)
            for (float x : {kFrontAxle, kRearAxle})
                for (float k : {-.601f, -.599f, -.56f, -.45f, .45f, .56f, .599f, .601f})
                    cuts.push_back(s * shell.s(x + k));
        auto base = [this](float u) { return skirt(u); };
        a.wall(skin, {-shell.length, shell.length, shell.low, shell.cant}, holes, white, .085f, base, 1.09f,
               cuts);
        shell.close(a, roofWhite, 14);
        for (float s : sides)
            for (float x : {kFrontAxle, kRearAxle})
                arch(a.as(trim), skin, s * shell.s(x), tireSpec.axle, .6f, shell.low, plastic);

        // Livery follows the skirt, then sweeps up over the engine bay.
        auto sweep = [&](float u, float shift) {
            float x = shell.sideS + shell.sideX - std::abs(u);
            float rise = smoothstep(-2.9f + shift, -5.6f + shift * .4f, x);
            return .86f + 1.92f * rise * rise;
        };
        for (float s : sides) {
            std::vector<std::pair<float, float>> runs{{nose - .42f, shell.length}};
            if (s < 0)
                runs = {{nose - .42f, -doorA.r - .012f},
                        {-doorA.l + .012f, -doorB.r - .012f},
                        {-doorB.l + .012f, shell.length}};
            for (auto [u0, u1] : runs) {
                float l = s > 0 ? u0 : -u1, r = s > 0 ? u1 : -u0;
                auto clip = [&](float u, float z) {
                    float x = shell.sideS + shell.sideX - std::abs(u);
                    bool pane = x > -4.79f && x < 4.4f;
                    return pane ? std::min(z, kSill - .012f) : std::min(z, 2.66f);
                };
                a.band(
                    skin, l, r, [&](float u) { return skirt(u) + .004f; },
                    [&](float u) { return std::max(skirt(u) + .004f, clip(u, sweep(u, 0))); }, blue, .0016f,
                    .02f, 14);
                a.band(
                    skin, l, r,
                    [&](float u) { return std::max(skirt(u) + .004f, clip(u, sweep(u, 0) + .035f)); },
                    [&](float u) { return std::max(skirt(u) + .004f, clip(u, sweep(u, .5f) + .11f)); }, sky,
                    .0016f, .02f, 4);
            }
            // Panel joints, reflectors, skirts and access flaps.
            auto t = a.as(trim);
            for (float x : {5.2f, 2.9f, 1.55f, .2f, -1.2f, -2.52f, -4.1f, -5.1f}) {
                if (s < 0 && ((x > 4.4f) || (x < -.3f && x > -2.1f)))
                    continue;
                t.trace(skin, {s * shell.s(x), .345f}, {s * shell.s(x), kSill - .03f}, .0032f, black, .001f);
            }
            for (float x : {5.05f, s > 0 ? 1.0f : .1f, -5.4f}) {
                if (s < 0 && x > 4.4f)
                    continue;
                Rect r = shell.side(s, x - .055f, x + .055f, .74f, .80f);
                lens(a.as(lamp), skin, r, x < -5 ? ruby : amber, .011f);
            }
            for (float x : {5.55f, 1.2f, -1.6f, -5.75f})
                lens(a.as(lamp), skin, shell.side(s, x - .05f, x + .05f, 2.565f, 2.6f), x < -5 ? ruby : amber,
                     .012f);
            if (s > 0) {
                Rect flap = shell.side(s, 2.0f, 2.62f, .55f, .98f);
                t.outline(skin, flap, .03f, .0035f, black, .001f);
                t.pad(skin, {flap.mid().x - .05f, flap.mid().x + .05f, .9f, .94f}, .012f, .006f, plastic);
                t.outline(skin, shell.side(s, 5.2f, 5.6f, .5f, .86f), .03f, .0035f, black, .001f);
            }
            // Engine and radiator louvres.
            Rect grille = shell.side(s, -5.62f, -4.98f, 1.3f, 2.3f);
            t.pad(skin, grille, .03f, .008f, louvre, .004f);
            for (int i = 0; i < 17; i++) {
                float z = 1.36f + i * .055f;
                t.patch(
                    6, 2, louvre,
                    [&](float u, float v) {
                        return skin(lerpf(grille.l + .035f, grille.r - .035f, u), z + .036f * v,
                                    .009f + .02f * (1 - v));
                    },
                    false);
            }
            a.text(skin, {s * shell.s(s > 0 ? 4.95f : -4.55f), .58f}, .12f, fleet, white, .17f, .003f);
            if (s > 0)
                a.text(skin, {s * shell.s(-.85f), .7f}, .21f, "CITY TRANSIT", white, .16f, .003f);
            else
                a.text(skin, {s * shell.s(1.75f), .7f}, .21f, "CITY TRANSIT", white, .16f, .003f);
        }

        // Bonded panes sit on black frit with narrow silicone joints.
        auto glazeRow = [&](Rect r, int n) {
            float w = (r.r - r.l) / n;
            for (int i = 0; i < n; i++) {
                Rect cell{r.l + i * w, r.l + (i + 1) * w, r.b, r.t}, pane = cell.inset(.035f);
                a.as(trim).ring(skin, cell, .004f, pane, .045f, frit, -.002f, -.003f);
                a.as(glass).fill(skin, pane.inset(-.01f), .045f, tinted, -.0052f, .3f);
                a.as(trim).trace(skin, {cell.l, cell.b}, {cell.l, cell.t}, .004f, seal, -.002f);
                a.as(trim).trace(skin, {pane.l, r.t - .33f}, {pane.r, r.t - .33f}, .011f, frit, -.002f);
                a.as(trim).box(skin(cell.mid().x, r.t - .3f, -.03f), {.07f, .018f, .025f}, steel, .004f);
            }
            a.as(trim).ring(skin, r, .07f, r, .07f, seal, .002f, -.05f);
            a.as(trim).outline(skin, r, .07f, .005f, seal, .001f);
        };
        glazeRow(left, 6);
        glazeRow(mid, 3);
        glazeRow(aft, 2);
        window(a.as(trim), glass, skin, driver, .07f, clearTint, .03f, frit);
        a.as(trim).trace(skin, {driver.mid().x + .02f, driver.b + .03f},
                         {driver.mid().x + .02f, driver.t - .03f}, .01f, plastic, 0);

        for (Rect r : {doorA, doorB})
            bifold(r);
    }

    void bifold(Rect r) {
        auto a = group("Bi-fold door leaves", door);
        a.ring(skin, r, .07f, r, .07f, plastic, .002f, -.09f);
        a.as(trim).outline(skin, r, .07f, .006f, seal, .002f);
        float w = (r.r - r.l) / 4;
        for (int i = 0; i < 4; i++) {
            // Closed leaves keep a slight V about each hinge.
            float hinge = i % 2 ? 1.f : -1.f;
            Rect leaf{r.l + i * w + .006f, r.l + (i + 1) * w - .006f, r.b + .012f, r.t - .025f};
            Surface f = [=, this](float u, float z, float d) {
                float t = (u - leaf.l) / (leaf.r - leaf.l);
                return skin(u, z, d - .03f - .014f * (hinge < 0 ? t : 1 - t));
            };
            Rect pane = {leaf.l + .042f, leaf.r - .042f, leaf.b + .13f, leaf.t - .06f};
            a.wall(f, leaf, {{pane, .05f}}, plastic, .3f);
            window(a, glass, f, pane, .05f, tinted, .012f, frit);
            for (float s : sides)
                a.trace(f, {s < 0 ? leaf.l : leaf.r, leaf.b}, {s < 0 ? leaf.l : leaf.r, leaf.t}, .007f, seal,
                        0);
            if (i % 3)
                continue;
            float u = i ? leaf.l + .03f : leaf.r - .03f;
            a.pipe({f(u, 1.0f, -.02f), f(u, 1.03f, -.075f), f(u, 1.75f, -.075f), f(u, 1.78f, -.02f)}, .015f,
                   yellow);
        }
        lens(a.as(lamp), skin, {r.mid().x - .12f, r.mid().x + .12f, r.t + .035f, r.t + .075f}, opal, .015f);
        a.box(skin(r.mid().x, .345f, -.12f), {r.r - r.l, .3f, .05f}, steel, .008f);
        a.box(skin(r.mid().x, .374f, -.004f), {r.r - r.l - .06f, .035f, .012f}, yellow, .003f);
    }

    void front() {
        auto a = group("Front mask", trim);
        Rect opening{-1.28f, 1.28f, 1.08f, 2.66f};
        Rect screen{-1.24f, 1.24f, 1.12f, 2.34f}, sign{-1.0f, 1.0f, 2.405f, 2.625f};
        a.wall(skin, opening, {{screen, .1f}, {sign, .035f}}, frit, .06f);
        for (float s : sides) {
            Rect half{s < 0 ? screen.l : .012f, s < 0 ? -.012f : screen.r, screen.b, screen.t};
            a.as(glass).fill(skin, half.inset(-.004f), .09f, clearTint, -.006f, .07f);
        }
        a.ring(skin, screen, .1f, screen, .1f, seal, .002f, -.03f);
        a.trace(skin, {0, screen.b}, {0, screen.t}, .012f, seal, .001f, .08f);
        a.ring(skin, sign, .035f, sign, .035f, frit, 0, -.045f);
        a.fill(skin, sign, .03f, black, -.04f, .1f);
        auto dest = params.get_string("destination", "DOWNTOWN");
        auto s = a.as(lamp);
        s.text(skin, {-.74f, 2.515f}, .15f, route, led, .19f, -.034f);
        s.text(skin, {.2f, 2.515f}, .13f, dest, led, .17f, -.034f);
        a.as(glass).fill(skin, sign.inset(-.004f), .03f, clearTint, -.004f, .1f);

        auto wipers = [&](float side) {
            Vec3 pivot = skin(side * .92f, 1.07f, .03f), tip = skin(side * .3f, 1.6f, .045f);
            a.dome(pivot, {.03f, .03f, .03f}, plastic);
            a.pipe({pivot, skin(side * .8f, 1.18f, .055f), tip}, .009f, plastic);
            a.pipe({skin(side * .3f, 1.2f, .012f), skin(side * .3f, 1.6f, .018f),
                    skin(side * .3f, 2.02f, .012f)},
                   .009f, seal);
        };
        wipers(-1);
        wipers(1);

        // Blue lower mask with twin LED headlamp pods.
        auto b = a.as(body);
        b.band(
            skin, -1.33f, 1.33f, [](float) { return .74f; },
            [](float u) { return 1.0f - .1f * sq(u / 1.3f); }, blue, .0018f, .04f, 5);
        b.band(
            skin, -1.33f, 1.33f, [](float u) { return 1.015f - .1f * sq(u / 1.3f); },
            [](float u) { return 1.05f - .1f * sq(u / 1.3f); }, sky, .0018f, .04f, 1);
        b.text(skin, {-.0f, .88f}, .1f, fleet, white, .17f, .004f);
        for (float s : sides) {
            Rect pod{s < 0 ? -1.27f : .74f, s < 0 ? -.74f : 1.27f, .74f, .97f};
            a.pad(skin, pod, .06f, .016f, frit, .008f);
            Surface up = [this](float u, float v, float d) { return skin(u, v, d + .015f); };
            headlamp(a.as(lamp), up, {s * .87f, .853f}, .073f, chrome);
            headlamp(a.as(lamp), up, {s * 1.045f, .853f}, .073f, chrome);
            lens(a.as(lamp), up, {s < 0 ? -1.245f : 1.15f, s < 0 ? -1.15f : 1.245f, .79f, .92f}, amber,
                 .012f);
        }
        // Energy-absorbing bumper wraps to the first side panels.
        Rect bumper{-1.62f, 1.62f, .36f, .69f};
        a.patch(120, 14, plastic, [&](float u, float v) {
            float s = lerpf(bumper.l, bumper.r, u), taper = smoothstep(0, .1f, std::min(u, 1 - u));
            float d = .11f * std::pow(std::sin(kPi * (.02f + .96f * v)), .3f) * (.3f + .7f * taper);
            return skin(s, lerpf(bumper.b, bumper.t, v), d);
        });
        a.trace(skin, {-1.5f, .56f}, {1.5f, .56f}, .006f, seal, .107f, .05f);
        plate(
            a, [this](float u, float v, float d) { return skin(u, v, d + .1f); }, {0, .47f}, "4C127", opal,
            blue);
        for (float s : sides)
            lens(
                a.as(lamp), [this](float u, float v, float d) { return skin(u, v, d + .102f); },
                {s * .8f - .07f, s * .8f + .07f, .42f, .49f}, opal, .012f);

        for (float s : sides) {
            Vec3 root = skin(s * 1.32f, 2.5f, 0), head{root.x + .3f, s * 1.45f, 1.95f};
            a.pipe({root, root + Vec3{.2f, s * .06f, .03f}, {head.x, head.y, 2.36f}, head}, .018f, plastic,
                   .1f);
            a.dome(head, {.055f, .115f, .22f}, plastic, .4f);
            a.dome(head - X * .036f, {.024f, .1f, .2f}, chrome, .4f);
            a.dome(head + Vec3{0, 0, -.3f}, {.05f, .1f, .085f}, plastic, .45f);
            a.dome(head + Vec3{-.034f, 0, -.3f}, {.022f, .087f, .072f}, chrome, .45f);
        }
        bikeRack();
    }

    // Two trays folded upright against the bumper, wheel hoops outward.
    void bikeRack() {
        auto a = group("Folded bicycle rack", rack);
        float x = shell.front + .13f;
        a.box({x - .03f, 0, .5f}, {.1f, .62f, .07f}, frameBlack, .012f);
        for (float s : sides) {
            a.pipe({{x, s * .22f, .5f}, {x + .05f, s * .22f, .56f}, {x + .05f, s * .22f, 1.02f}}, .019f,
                   steel);
            a.rod({x + .02f, s * .31f, .5f}, {x + .02f, s * .22f, .5f}, .026f, steel, 14);
        }
        for (int i = 0; i < 2; i++) {
            float z = .66f + .27f * i, g = x + .07f;
            for (float d : {-.034f, .034f})
                a.pipe({{g, -.86f, z + d}, {g, .86f, z + d}}, .0105f, steel);
            for (float s : sides) {
                a.pipe({{g, s * .86f, z - .034f},
                        {g + .045f, s * .885f, z - .034f},
                        {g + .045f, s * .885f, z + .034f},
                        {g, s * .86f, z + .034f}},
                       .0105f, steel, .02f);
                a.box({g + .012f, s * .55f, z}, {.012f, .28f, .055f}, frameBlack, .003f);
            }
            // Spring support arm lies folded along the tray.
            float s = i ? 1.f : -1.f;
            a.pipe({{g + .035f, s * .62f, z + .03f},
                    {g + .05f, s * .28f, z + .045f},
                    {g + .05f, s * -.12f, z + .045f},
                    {g + .05f, s * -.16f, z - .02f}},
                   .012f, steel, .04f);
            a.rod({g + .05f, s * -.0f, z + .045f}, {g + .05f, s * -.12f, z + .045f}, .019f, yellow, 12);
        }
        a.pipe(
            {{x + .06f, -.3f, 1.0f}, {x + .08f, -.3f, 1.05f}, {x + .08f, .3f, 1.05f}, {x + .06f, .3f, 1.0f}},
            .014f, yellow, .04f);
    }

    void rear() {
        auto a = group("Rear closure and engine door", trim);
        auto b = [&](float y0, float y1, float z0, float z1) {
            return Rect{shell.length + y0, shell.length + y1, z0, z1};
        };
        a.outline(skin, b(-.98f, .98f, .76f, 1.92f), .05f, .005f, black, .002f);
        a.pad(skin, b(-.82f, .82f, 1.0f, 1.52f), .03f, .006f, louvre, .004f);
        for (int i = 0; i < 9; i++) {
            float z = 1.04f + i * .052f;
            a.patch(12, 2, louvre, [&](float u, float v) {
                return skin(shell.length + lerpf(-.78f, .78f, u), z + .034f * v, .008f + .022f * (1 - v));
            });
        }
        for (float s : sides) {
            a.box(skin(shell.length + s * .55f, 1.965f, .015f), {.03f, .14f, .035f}, steel, .006f);
            Rect stack = b(s * 1.075f - .095f, s * 1.075f + .095f, .92f, 1.86f);
            a.pad(skin, stack, .03f, .008f, frit, .004f);
            Surface up = [this](float u, float v, float d) { return skin(u, v, d + .008f); };
            const Mat stackLens[]{ruby, ruby, amber, opal};
            for (int i = 0; i < 4; i++)
                marker(a.as(lamp), up, {shell.length + s * 1.075f, 1.74f - .225f * i}, .073f, stackLens[i],
                       chrome);
            marker(a.as(lamp), skin, {shell.length + s * 1.03f, 2.5f}, .06f, ruby, seal);
        }
        for (float y : {-.1f, 0.f, .1f})
            lens(a.as(lamp), skin, b(y - .035f, y + .035f, 2.61f, 2.64f), ruby, .012f);
        lens(a.as(lamp), skin, b(-.17f, .17f, 1.99f, 2.03f), ruby, .014f);
        Rect sign = b(-.34f, .34f, 2.16f, 2.46f);
        a.pad(skin, sign, .03f, .01f, frit, .005f);
        a.as(lamp).text(skin, sign.mid(), .19f, route, led, .18f, .0135f);
        a.as(body).text(skin, {shell.length - .62f, 2.31f}, .12f, fleet, white, .17f, .004f);
        a.patch(90, 12, plastic, [&](float u, float v) {
            float d = .1f * std::pow(std::sin(kPi * (.02f + .96f * v)), .3f);
            return skin(shell.length + lerpf(-1.4f, 1.4f, u), lerpf(.36f, .7f, v), d);
        });
        plate(a, skin, {shell.length + .3f, .85f}, "4C127", opal, blue);
        a.as(body).text(skin, {shell.length - .35f, .85f}, .075f, "CLEAN AIR CNG", white, .17f, .004f);
    }

    void roof() {
        auto a = group("CNG fairing, HVAC pack and hatches", plant);
        Surface top = shell.top();
        // Composite dome over four longitudinal fuel cylinders.
        Shell pod{4.75f, 1.05f, .98f, .06f, .06f, .3f, .3f, 2.86f, 3.03f, .13f, .035f};
        Shell hvac{-2.55f, -5.1f, .95f, .03f, .03f, .16f, .16f, 2.86f, 3.05f, .07f, .03f};
        for (Shell *p : {&pod, &hvac}) {
            p->init();
            auto f = p->skin();
            a.wall(f, {-p->length, p->length, p->low, p->cant}, {}, roofWhite, .1f);
            p->close(a, roofWhite, 10);
            a.as(trim).trace(f, {-p->length, p->low + .03f}, {p->length, p->low + .03f}, .008f, seal, 0, .1f);
        }
        Surface dome = pod.top(), lid = hvac.top();
        for (float x : {1.7f, 2.45f, 3.2f, 3.95f}) {
            a.as(trim).trace(dome, {x, -.8f}, {x, .8f}, .005f, seal, 0);
            for (float s : sides)
                a.as(trim).box(dome(x, s * .8f, .004f), {.05f, .09f, .018f}, steel, .004f);
        }
        for (float s : sides)
            for (float x : {2.07f, 2.82f, 3.57f}) {
                a.pad(dome, {x - .24f, x + .24f, s * .5f - .1f, s * .5f + .1f}, .03f, -.012f, louvre, .01f);
                for (int i = 0; i < 7; i++)
                    a.box(dome(x - .18f + i * .06f, s * .5f, 0), {.014f, .18f, .016f}, roofWhite, .003f);
            }
        for (float x : {-3.05f, -3.72f}) {
            for (float s : {-1.f, 1.f}) {
                Vec3 c = lid(x, s * .42f, 0);
                a.patch(40, 1, black, [&](float u, float v) {
                    return c + Vec3{std::cos(u * kTwoPi), std::sin(u * kTwoPi), 0} * (.25f * v) + Z * .004f;
                });
                for (int b = 0; b < 7; b++) {
                    float g = b * kTwoPi / 7;
                    a.patch(4, 4, plastic, [&](float u, float v) {
                        float r = lerpf(.05f, .235f, u), w = g + (v - .5f) * .55f;
                        return c + Vec3{std::cos(w) * r, std::sin(w) * r, .008f + .02f * v};
                    });
                }
                for (float r : {.07f, .13f, .19f, .25f})
                    a.hoop(c + Z * .038f, X * r, Y * r, .0045f, steel, 40, 6);
                for (int b = 0; b < 4; b++) {
                    Vec3 d{std::cos(b * kPi / 4) * .25f, std::sin(b * kPi / 4) * .25f, 0};
                    a.rod(c - d + Z * .034f, c + d + Z * .034f, .004f, steel, 6);
                }
                a.hoop(c + Z * .012f, X * .262f, Y * .262f, .016f, roofWhite, 40, 8);
                a.dome(c + Z * .03f, {.05f, .05f, .02f}, plastic);
            }
        }
        a.pad(lid, {-4.9f, -4.2f, -.72f, .72f}, .02f, -.01f, louvre, .008f);
        for (int i = 0; i < 24; i++)
            a.box(lid(-4.55f, -.69f + i * .06f, 0), {.66f, .012f, .018f}, roofWhite, .002f);

        // Transparent-lid emergency hatches with raised curbs.
        for (float x : {5.2f, -1.95f}) {
            Rect r{x - .31f, x + .31f, -.33f, .33f};
            a.pad(top, r.inset(-.035f), .05f, .03f, plastic, .01f);
            a.pad(top, r, .06f, .062f, roofWhite, .03f);
            a.outline(top, r.inset(.09f), .04f, .004f, seal, .062f);
            a.box(top(x, .345f, .045f), {.16f, .04f, .02f}, steel, .004f);
            a.pad(top, {x - .05f, x + .05f, -.4f, -.36f}, .008f, .02f, ruby, .003f);
        }
        a.as(body).text(top, {-.3f, 0}, .58f, fleet, blue, .17f, .003f);
        for (float s : sides) {
            a.pipe({top(5.45f, s * .98f, .01f), top(5.2f, s * .98f, .012f), top(-5.6f, s * .98f, .012f)},
                   .012f, roofWhite, .02f, 6);
            a.box(top(-2.0f, s * .78f, .03f), {.35f, .12f, .05f}, roofWhite, .015f);
        }
        a.dome(top(5.55f, -.4f, .02f), {.09f, .06f, .05f}, plastic, .6f);
        a.pipe({top(5.4f, .4f, 0), top(5.32f, .4f, .32f)}, .005f, plastic);
        for (float y : {-.45f, -.3f})
            a.rod(top(-5.45f, y, -.02f), top(-5.45f, y, .12f), .045f, steel, 16);
        snowOn(shell, .06f);
        if (snowfall > 0) {
            snowOn(pod, .09f);
            snowOn(hvac, .05f);
        }
    }

    void saloon() {
        auto a = group("Saloon lining, poles and cab", cabin);
        // The aisle narrows between the wheelhouses.
        for (Vec3 k : {Vec3{-2.1f, 3.06f, 2.44f}, {3.0f, 4.44f, 1.3f}, {4.38f, 5.8f, 2.4f}})
            a.box({(k.x + k.y) * .5f, 0, kFloor - .02f}, {k.y - k.x, k.z, .04f}, vinyl, .01f);
        for (Vec3 k : {Vec3{-2.64f, -2.07f, 2.44f}, {-3.98f, -2.6f, 1.3f}, {-6.0f, -3.94f, 2.44f}})
            a.box({(k.x + k.y) * .5f, 0, .56f}, {k.y - k.x, k.z, .34f}, vinyl, .01f);
        a.box({-2.11f, 0, .5f}, {.3f, .8f, .2f}, yellow, .02f);
        a.box({-.05f, 0, 2.62f}, {11.4f, 2.1f, .03f}, lining, .01f);
        for (float s : sides) {
            // Low wall panels stop at the wheelhouses and doorways.
            std::vector<Vec2> low{{-5.0f, -3.95f}, {-2.65f, 3.06f}}, high{{-5.0f, 4.3f}};
            if (s < 0)
                low = {{-5.0f, -3.95f}, {-2.65f, -2.2f}, {-.35f, 3.06f}},
                high = {{-5.0f, -2.2f}, {-.35f, 4.35f}};
            for (Vec2 x : low)
                a.sheet(skin, shell.side(s, x.x, x.y, .45f, 1.12f), lining, -.07f, .5f);
            for (Vec2 x : high)
                a.sheet(skin, shell.side(s, x.x, x.y, 1.12f, kSill), lining, -.07f, .5f);
            for (int i = 0; i < 6; i++)
                a.box({-4.1f + i * 1.45f, s * 1.0f, 2.58f}, {1.3f, .2f, .05f}, opal, .02f);
            a.box({kFrontAxle, s * .94f, 1.125f}, {1.3f, .56f, .05f}, lining, .02f);
            a.box({kFrontAxle, s * .68f, .74f}, {1.3f, .03f, .76f}, lining, .01f);
            a.pipe({{-4.7f, s * .62f, 2.2f}, {3.0f, s * .62f, 2.2f}}, .016f, yellow, .1f);
        }
        a.box({-5.55f, 0, 1.5f}, {.7f, 2.3f, 2.2f}, lining, .04f);

        Prototype proto;
        proto.name = "Transit seat";
        Assembly q{proto.meshes.emplace_back(), cabin};
        auto cushion = [&](float t, float y, float d) {
            // Side profile from the front lip across the pan and up the back.
            float x = t < .42f ? lerpf(.24f, -.17f, t / .42f) : -.17f - .13f * (t - .42f) / .58f;
            float z = t < .42f ? .43f - .025f * std::sin(kPi * t / .42f) : .43f + .52f * (t - .42f) / .58f;
            float dish = .03f * sq(2 * y);
            return Vec3{x + (t > .42f ? dish + d : d * .1f), y * .43f, z + (t < .42f ? dish + d : 0)};
        };
        q.patch(18, 8, fabric, [&](float t, float y) { return cushion(t, y - .5f, .025f); }, true);
        q.patch(18, 8, shellGrey, [&](float t, float y) { return cushion(t, y - .5f, -.012f); });
        for (float s : sides)
            q.pipe({cushion(0, s * .5f, .006f), cushion(.4f, s * .5f, .006f), cushion(.55f, s * .5f, .006f),
                    cushion(1, s * .5f, .006f)},
                   .013f, shellGrey);
        q.pipe({cushion(1, -.4f, 0), cushion(1, -.4f, 0) + Z * .07f, cushion(1, .4f, 0) + Z * .07f,
                cushion(1, .4f, 0)},
               .013f, yellow);
        q.box({.0f, 0, .39f}, {.34f, .36f, .03f}, frameBlack);
        q.rod({.0f, 0, 0}, {.0f, 0, .4f}, .03f, frameBlack);
        InstanceGroup seats;
        seats.prototype_index = asset.add_prototype(std::move(proto));
        for (int i = 0; i < 12; i++) {
            float x = 2.72f - i * .68f, floor = x < -2.1f ? .73f : kFloor;
            for (float s : sides) {
                if (s < 0 && x < -.2f && x > -2.5f)
                    continue;
                for (float y : {.62f, 1.04f})
                    seats.add(at({x, s * y, floor}));
                if (i % 2)
                    continue;
                a.pipe({{x - .3f, s * .42f, floor}, {x - .3f, s * .42f, 2.6f}}, .017f, yellow);
                a.dome({x - .3f, s * .42f, 1.35f}, {.03f, .03f, .045f}, ruby);
            }
        }
        for (float y : {-.84f, -.42f, 0.f, .42f, .84f})
            seats.add(at({-4.95f, y, .73f}));
        seats.add(at({4.72f, .62f, .55f}));
        asset.instances.push_back(std::move(seats));

        // Driver's platform, binnacle and fare box.
        a.box({4.75f, .66f, .47f}, {1.3f, 1.05f, .16f}, vinyl, .02f);
        a.box({5.52f, .3f, .92f}, {.36f, 1.7f, .3f}, plastic, .06f);
        a.box({5.42f, .66f, 1.09f}, {.24f, .56f, .13f}, plastic, .04f);
        auto w = a.local(at({5.17f, .66f, 1.1f}) * Mat4::rotation_y(.5f));
        w.hoop({}, X * .215f, Y * .215f, .014f, plastic, 48);
        for (int i = 0; i < 3; i++)
            w.rod({}, {.21f * std::cos(i * 2.094f), .21f * std::sin(i * 2.094f), 0}, .012f, plastic, 8);
        w.rod({}, {.03f, 0, -.3f}, .035f, plastic);
        a.box({4.2f, .66f, 1.45f}, {.03f, 1.05f, 1.9f}, shellGrey, .01f);
        a.box({5.05f, -.12f, .9f}, {.26f, .24f, .95f}, steel, .02f);
        a.pipe({{4.4f, -.42f, kFloor}, {4.4f, -.42f, 2.6f}}, .017f, yellow);
        a.pipe({{5.35f, -.35f, 1.12f}, {5.1f, -.38f, 1.12f}, {4.75f, -.35f, 1.12f}}, .017f, yellow);
        a.box({5.62f, 0, 2.38f}, {.2f, 2.2f, .05f}, plastic, .02f);
    }

    void running() {
        auto a = group("Chassis and axles", chassis);
        a.box({.2f, 0, .36f}, {5.7f, 2.36f, .09f}, frameBlack, .02f);
        a.box({5.2f, 0, .4f}, {1.4f, 2.1f, .12f}, frameBlack, .03f);
        a.box({-4.95f, 0, .5f}, {2.0f, 2.2f, .36f}, frameBlack, .04f);
        for (float x : {kFrontAxle, kRearAxle}) {
            a.rod({x, -1.0f, tireSpec.axle}, {x, 1.0f, tireSpec.axle}, .07f, frameBlack, 14);
            for (float s : sides) {
                a.rod({x - .3f, s * .66f, .52f}, {x - .3f, s * .66f, .8f}, .1f, seal, 14);
                a.box({x - .82f, s * 1.08f, .27f}, {.012f, .3f, .32f}, seal, .003f);
            }
        }
        a.dome({kRearAxle, 0, tireSpec.axle}, {.24f, .2f, .2f}, frameBlack);
        Mat alloy = finish("polished_alloy_disc", {.5f, .51f, .52f}, .58f, .24f, .92f);
        Mat hub = finish("oil_hub_chrome", {.55f, .56f, .58f}, .6f, .18f, .95f);
        auto steer = wheel(tireSpec, false, alloy, hub), drive = wheel(tireSpec, true, alloy, frameBlack);
        mount(steer, tireSpec, kFrontAxle, 1.085f, deg_to_rad(params.get_float("wheel_turn_deg", 0)));
        mount(drive, tireSpec, kRearAxle, 1.085f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(-6.6f, 6.75f, 1.9f, {{1.07f, .2f}}, {-4.7f, .1f});
        else
            asset.terrain_hint.enabled = false;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.meshes.reserve(64); // Assemblies hold references into this list.
    asset.asset_name = "city_transit_bus";
    asset.category = "vehicle.transit";
    TransitBus bus{{asset, seed, env, params}};
    bus.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "city_transit_bus", "vehicle.transit",
    "Forty foot low-floor city bus with bonded glazing, CNG roof fairing and folded bicycle rack", generate)
