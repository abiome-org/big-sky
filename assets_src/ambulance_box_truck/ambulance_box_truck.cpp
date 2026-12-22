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
Surface plane(Vec3 origin, Vec3 u, Vec3 v) {
    Vec3 n = normalize(cross(u, v));
    return [=](float a, float b, float d) { return origin + u * a + v * b + n * d; };
}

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
    // Diagonal reflective tape trimmed to a rectangle.
    void slash(const Surface &f, Rect r, float u0, float width, float slope, Mat mat,
               float d = .0018f) const {
        float reach = std::abs(slope) * (r.t - r.b);
        if (u0 + width + reach < r.l || u0 - reach > r.r)
            return;
        patch(
            3, std::max(2, int((r.t - r.b) / .012f)), mat,
            [&](float u, float v) {
                float a = u0 + slope * v * (r.t - r.b);
                return f(lerpf(clampf(a, r.l, r.r), clampf(a + width, r.l, r.r), u), lerpf(r.b, r.t, v), d);
            },
            reversed(f, r.mid()));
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

// Type III ambulance: cutaway van cab toward +X, walk-through patient module.
struct Ambulance : Rig {
    static constexpr float kFrontAxle = 2.42f, kRearAxle = -1.62f, kSkirt = .5f;
    static constexpr WheelSpec tireSpec{.385f, .112f, .206f, .372f, 8, 8, .0825f};
    PartId body = asset.register_part("Cutaway cab", "vehicle.body");
    PartId box = asset.register_part("Aluminium patient module", "vehicle.module");
    PartId trim = asset.register_part("Bumpers, seals and mirrors", "vehicle.trim");
    PartId glass = asset.register_part("Safety glazing", "vehicle.glass");
    PartId locker = asset.register_part("Exterior equipment lockers", "vehicle.compartment");
    PartId door = asset.register_part("Patient entry doors", "vehicle.door");
    PartId marking = asset.register_part("Reflective markings", "vehicle.marking");
    PartId lamp = asset.register_part("Emergency lighting", "vehicle.lamp");
    PartId cabin = asset.register_part("Cab and patient interior", "vehicle.interior");
    PartId chassis = asset.register_part("Chassis", "vehicle.chassis");

    Mat white = enamel("ambulance_white", {.62f, .63f, .625f}, .66f);
    Mat red = finish("reflective_red_band", {.36f, .006f, .009f}, .42f, .3f, 0, .5f);
    Mat orange = finish("reflective_orange_band", {.62f, .115f, .008f}, .55f, .3f, 0, .5f);
    Mat blue = finish("legend_blue", {.006f, .03f, .19f}, .16f, .3f, 0, .5f);
    Mat lime = finish("fluorescent_lime_tape", {.42f, .5f, .03f}, .55f, .4f, 0, .25f);
    Mat extrusion = finish("anodised_extrusion", {.45f, .455f, .46f}, .52f, .34f, .85f);
    Mat checker = finish("diamond_plate", {.42f, .425f, .43f}, .5f, .33f, .88f);
    Mat led = finish("led_red_dome", {.44f, .006f, .008f}, .4f, .1f, 0, 1);
    Mat vinyl = finish("seat_vinyl", {.045f, .05f, .056f}, .1f, .6f);
    Mat lining = finish("module_lining", {.5f, .51f, .5f}, .52f, .4f, 0, .2f);
    Mat screenGlass = glazing("laminated_windscreen", {.74f, .79f, .78f});
    Mat privacy = glazing("privacy_tint", {.3f, .32f, .33f});

    Shell cab{2.42f, .78f, .985f, .09f, .01f, .17f, .05f, .42f, 1.86f, .13f, .045f};
    Shell nose{3.24f, 2.0f, .985f, .13f, .01f, .2f, .04f, .42f, 1.1f, .085f, 0};
    Shell module{.92f, -3.24f, 1.2f, .012f, .012f, .055f, .055f, kSkirt, 2.62f, .05f, .03f};
    Surface skin{}, mask{}, wall{};
    std::string unit = params.get_string("unit", "MEDIC 5"), agency = params.get_string("agency", "CITY EMS");

    void build() {
        cab.rake = [](float z) {
            return .98f * std::max(0.f, z - 1.27f) * (1 - .1f * std::max(0.f, z - 1.27f));
        };
        cab.rakeFrom = 1.3f;
        cab.lean = .14f;
        // Short bonnet: a raised centre panel over rounded wings.
        nose.deck = [](float x, float y) {
            float t = saturate((x - 2.25f) / .95f), side = std::abs(y);
            float top = 1.31f - .1f * t - .07f * t * t - .035f * sq(y / .9f);
            float panel = .028f * (1 - smoothstep(.5f + .1f * (1 - t), .6f + .1f * (1 - t), side));
            return top + panel - .1f * sq(std::max(0.f, side - .62f) / .36f);
        };
        for (Shell *p : {&cab, &nose, &module})
            p->init();
        skin = cab.skin();
        mask = nose.skin();
        wall = module.skin();
        cabin_();
        front();
        moduleBody();
        lockers();
        livery();
        tail();
        lights();
        interior();
        running();
        weather({kFrontAxle, kRearAxle}, tireSpec.axle, 4900);
    }

    static float lift(const Shell &q, float axleX, float r, float u) {
        float dx = std::abs(q.sideS + q.sideX - std::abs(u) - axleX);
        return dx < r && std::abs(u) < q.length ? std::max(q.low, tireSpec.axle + std::sqrt(r * r - dx * dx))
                                                : q.low;
    }
    static std::vector<float> archCuts(const Shell &q, float axleX, float r) {
        std::vector<float> cuts;
        for (float s : sides)
            for (float k : {-1.002f, -.998f, -.93f, -.74f, .74f, .93f, .998f, 1.002f})
                cuts.push_back(s * q.s(axleX + k * r));
        return cuts;
    }

    void cabin_() {
        auto a = group("Cutaway cab shell", body);
        Rect screen{-1.02f, 1.02f, 1.3f, 1.855f};
        std::vector<Opening> holes{{screen, .09f}};
        std::vector<Rect> doors;
        for (float s : sides) {
            doors.push_back(cab.side(s, 1.17f, 2.12f, 1.27f, 1.79f));
            holes.push_back({doors.back(), .07f});
        }
        // The nose shell carries the wheel opening, so this one stops at the shut.
        auto low = [this](float u) { return lift(cab, kFrontAxle, .485f, u); };
        a.wall(skin, {-cab.length, cab.length, cab.low, cab.cant}, holes, white, .06f, low, .9f,
               archCuts(cab, kFrontAxle, .485f));
        cab.close(a, white, 12);
        window(a.as(trim), glass, skin, screen, .09f, screenGlass, .026f, frit);
        auto t = a.as(trim);
        for (float s : sides) {
            Rect r = doors[s > 0];
            window(t, glass, skin, r, .07f, screenGlass, .02f);
            // Door shut follows the arch at its forward foot.
            float back = s * cab.s(1.09f), ahead = s * cab.s(2.14f);
            t.trace(skin, {back, .47f}, {back, 1.86f}, .0045f, black, .0005f, .06f);
            t.trace(skin, {back, 1.86f}, {s * cab.s(2.1f), 1.86f}, .0045f, black, .0005f, .06f);
            t.trace(skin, {ahead, .82f}, {ahead, 1.27f}, .0045f, black, .0005f, .06f);
            t.trace(skin, {back, .47f}, {s * cab.s(1.95f), .47f}, .0045f, black, .0005f, .06f);
            float u = s * cab.s(1.27f);
            t.pad(skin, {u - .085f, u + .085f, 1.105f, 1.165f}, .02f, -.012f, black, .008f);
            t.box(skin(u, 1.137f, .009f), {.15f, .022f, .03f}, plastic, .008f);
            t.trace(skin, {s * cab.s(1.0f), .74f}, {s * cab.s(1.92f), .74f}, .013f, plastic, .004f, .08f);
            // Trailer-tow mirror with a convex lower lens.
            Vec3 root = skin(s * cab.s(2.06f), 1.36f, 0), head = root + Vec3{.06f, s * .29f, .1f};
            for (float z : {-.03f, .17f})
                t.pipe({root + Z * z, head + Vec3{0, 0, z - .06f}}, .014f, plastic);
            t.dome(head, {.055f, .105f, .175f}, plastic, .4f);
            t.dome(head + Vec3{-.04f, 0, .045f}, {.02f, .09f, .1f}, chrome, .4f);
            t.dome(head + Vec3{-.04f, 0, -.105f}, {.02f, .085f, .042f}, chrome, .45f);
            Vec3 pivot = skin(s * .55f + .15f, 1.285f, .035f);
            t.pipe({pivot, skin(s * .4f + .05f, 1.4f, .045f), skin(s * .32f - .25f, 1.5f, .03f)}, .008f,
                   plastic);
            t.pipe({skin(s * .4f + .2f, 1.33f, .014f), skin(s * .4f - .1f, 1.46f, .016f),
                    skin(s * .4f - .32f, 1.56f, .014f)},
                   .008f, seal);
            t.box({1.45f, s * 1.0f, .38f}, {.95f, .17f, .05f}, checker, .012f);
        }
    }

    void front() {
        auto a = group("Bonnet, grille and bumper", body);
        auto low = [this](float u) { return lift(nose, kFrontAxle, .485f, u); };
        a.wall(mask, {-nose.length, nose.length, nose.low, 1.2f}, {}, white, .045f, low, .885f,
               archCuts(nose, kFrontAxle, .485f), [this](float u) { return nose.eave(u); });
        a.patch(200, 6, white, [&](float u, float v) {
            float s = (2 * u - 1) * nose.length;
            return nose(s, nose.eave(s) + nose.cove * kHalfPi * v, 0);
        });
        a.patch(40, 80, white, [&](float u, float v) {
            float y = (2 * v - 1) * (nose.half - nose.cove);
            float corner =
                saturate((std::abs(y) - (nose.half - nose.noseRadius)) / (nose.noseRadius - nose.cove));
            float limit = nose.front - nose.cove - nose.noseBow * sq(y / nose.half) -
                          (nose.noseRadius - nose.cove) * (1 - std::sqrt(1 - corner * corner));
            float x = lerpf(2.05f, limit, u);
            return Vec3{x, y, nose.deck(x, y)};
        });
        Surface deck = [this](float x, float y, float d) { return Vec3{x, y, nose.deck(x, y) + d}; };
        auto t = a.as(trim);
        for (float s : sides) {
            arch(t, mask, s * nose.s(kFrontAxle), tireSpec.axle, .485f, nose.low, plastic, .36f);
            t.trace(deck, {2.3f, s * .86f}, {3.02f, s * .8f}, .004f, black, 0, .04f);
        }
        t.patch(40, 5, plastic, [&](float u, float v) {
            float y = lerpf(-.84f, .84f, u), x = lerpf(2.3f, 2.44f, v) - .06f * sq(y);
            return Vec3{x, y, nose.deck(x, y) + .006f};
        });
        a.as(marking).text(
            [this](float u, float z, float d) { return Vec3{2.78f - z, u, nose.deck(2.78f - z, u) + d}; },
            {0, 0}, .165f, "AMBULANCE", red, .2f, .004f, .9f, true);

        Rect g{-.52f, .52f, .74f, 1.0f};
        t.pad(mask, g.inset(-.03f), .05f, .018f, chrome, .01f);
        t.pad(mask, g, .035f, .02f, black, .004f);
        for (int i = 0; i < 4; i++) {
            float z = .775f + i * .062f;
            t.patch(28, 4, plastic, [&](float u, float v) {
                return mask(lerpf(-.505f, .505f, u), z + .026f * v, .024f + .015f * std::sin(kPi * v));
            });
        }
        for (float x : {-.26f, 0.f, .26f})
            t.trace(mask, {x, .75f}, {x, .99f}, .007f, plastic, .03f, .05f);
        for (float s : sides) {
            Rect pod{s < 0 ? -.97f : .57f, s < 0 ? -.57f : .97f, .75f, .98f};
            t.pad(mask, pod, .035f, .012f, plastic, .006f);
            Surface up = [this](float u, float v, float d) { return mask(u, v, d + .012f); };
            // Rectangular sealed beam: bowl, bulb shield and clear cover.
            Rect beam{s < 0 ? -.8f : .585f, s < 0 ? -.585f : .8f, .775f, .955f};
            t.ring(up, beam, .025f, beam.inset(.05f), .03f, chrome, .03f, .004f, 6);
            t.fill(up, beam.inset(.05f), .03f, chrome, .004f, .05f);
            a.as(lamp).dome(up(beam.mid().x, beam.mid().y, .014f), {.016f, .03f, .03f}, opal);
            t.outline(up, beam, .025f, .006f, plastic, .03f);
            a.as(lamp).fill(up, beam, .025f, lampGlass, .033f, .05f);
            lens(a.as(lamp), up, {s < 0 ? -.955f : .82f, s < 0 ? -.82f : .955f, .78f, .95f}, amber, .02f);
            lens(a.as(lamp), mask, {std::min(s * .3f, s * .48f), std::max(s * .3f, s * .48f), 1.045f, 1.105f},
                 led, .026f, chrome);
            lens(a.as(lamp), mask, nose.side(s, 2.93f, 3.0f, 1.0f, 1.09f), led, .022f, chrome);
        }
        auto bar = [&](float u, float v) {
            float y = lerpf(-1.01f, 1.01f, u), k = std::abs(y) / 1.01f, p = 2 * v - 1;
            float x = 3.33f - .07f * k * k - .16f * std::pow(k, 8.f) +
                      .03f * (1 - std::pow(std::abs(p), 4.f)) - .012f * bell(p / .2f);
            return Vec3{x, y, .52f + .115f * p};
        };
        t.patch(90, 22, chrome, bar);
        for (float s : sides)
            t.patch(
                12, 12, chrome,
                [&](float u, float v) {
                    Vec3 e = bar(s < 0 ? 0 : 1, v);
                    return Vec3{lerpf(e.x, 2.92f, u), e.y, e.z};
                },
                s < 0);
        t.patch(60, 2, plastic, [&](float u, float v) {
            Vec3 e = bar(u, 1);
            return Vec3{lerpf(e.x, 3.0f, v), e.y, .637f};
        });
        t.box({3.12f, 0, .4f}, {.22f, 1.5f, .1f}, plastic, .03f);
        plate(t, plane({3.352f, 0, .52f}, Y, Z), {0, 0}, "EM 518", opal, blue);
        if (snowfall > 0)
            group("Bonnet snow", cover).patch(30, 40, snowMat, [&](float u, float v) {
                float x = lerpf(2.4f, 3.05f, u), y = (2 * v - 1) * .85f, e = std::min({u, v, 1 - u, 1 - v});
                return Vec3{x, y, nose.deck(x, y) + lerpf(-.01f, .05f * snowfall, smoothstep(0, .12f, e))};
            });
    }

    void moduleBody() {
        auto a = group("Welded aluminium module", box);
        std::vector<Opening> holes;
        Rect sideDoor = module.side(-1, -.5f, .3f, 1.5f, 2.12f);
        holes.push_back({sideDoor, .05f});
        Rect sash = module.side(1, -1.2f, -.45f, 1.86f, 2.2f);
        holes.push_back({sash, .05f});
        float edge = module.length - 1.1f;
        a.wall(
            wall, {-edge, edge, module.low, module.cant}, holes, white, .075f,
            [this](float u) { return lift(module, kRearAxle, .5f, u); }, .93f,
            archCuts(module, kRearAxle, .5f));
        module.close(a, white, 14);
        for (float s : sides)
            arch(a.as(trim), wall, s * module.s(kRearAxle), tireSpec.axle, .5f, module.low, extrusion, .52f);
        window(a.as(trim), glass, wall, sideDoor, .05f, privacy, .022f);
        window(a.as(trim), glass, wall, sash, .05f, privacy, .022f);
        a.as(trim).trace(wall, {sash.mid().x, sash.b}, {sash.mid().x, sash.t}, .01f, seal, -.004f);
        auto t = a.as(trim);
        // Corner, cantrail and skirt extrusions.
        t.trace(wall, {-module.length, 2.585f}, {module.length, 2.585f}, .009f, extrusion, .001f, .05f);
        float gap = std::sqrt(.25f - sq(.545f - tireSpec.axle)), aft = module.s(kRearAxle - gap),
              fore = module.s(kRearAxle + gap);
        t.trace(wall, {-fore, .545f}, {fore, .545f}, .009f, extrusion, .001f, .05f);
        t.trace(wall, {aft, .545f}, {2 * module.length - aft, .545f}, .009f, extrusion, .001f, .05f);
        for (float s : sides) {
            t.box({-2.68f, s * 1.205f, .6f}, {1.05f, .014f, .17f}, checker, .004f);
            t.box({-.12f, s * 1.205f, .6f}, {1.95f, .014f, .17f}, checker, .004f);
            // Front cornerstone guards.
            t.box({.925f, s * 1.12f, .92f}, {.014f, .15f, .8f}, checker, .004f);
        }
        a.box({.86f, 0, 1.95f}, {.12f, 1.5f, .5f}, seal, .04f);
        snowOn(module, .07f);
    }

    void hatch(Assembly a, Rect r, bool hingeRight) {
        // Recessed gutter, bevelled leaf, full-length hinge and paddle latch.
        a.ring(wall, r, .035f, r.inset(.012f), .03f, seal, .003f, -.008f);
        a.pad(wall, r.inset(.014f), .03f, .014f, white, .006f);
        Surface f = [this](float u, float z, float d) { return wall(u, z, d + .014f); };
        a.outline(f, r.inset(.055f), .03f, .0035f, white, 0);
        float h = hingeRight ? r.r - .006f : r.l + .006f, g = hingeRight ? r.l + .085f : r.r - .085f,
              m = r.mid().y;
        a.trace(wall, {h, r.b + .04f}, {h, r.t - .04f}, .008f, extrusion, .014f);
        a.pad(f, {g - .045f, g + .045f, m - .07f, m + .07f}, .016f, .005f, chrome, .003f);
        a.pad(f, {g - .032f, g + .032f, m - .045f, m + .055f}, .01f, .006f, black, .001f);
        a.box(f(g, m + .008f, .012f), {.045f, .014f, .07f}, chrome, .005f);
    }

    void lockers() {
        auto a = group("Compartment doors", locker);
        struct Leaf {
            float side, x0, x1, z0, z1;
            bool forward;
        };
        const Leaf leaves[]{{1, .16f, .82f, .7f, 2.36f, true},      {1, -1.0f, .06f, .7f, 1.12f, true},
                            {1, -1.02f, -.51f, 1.52f, 1.82f, true}, {1, -.44f, .06f, 1.52f, 2.36f, false},
                            {1, -3.12f, -2.24f, .7f, 2.36f, false}, {1, -2.14f, -1.12f, 1.52f, 2.36f, true},
                            {-1, .42f, .84f, .7f, 2.36f, true},     {-1, -3.12f, -2.24f, .7f, 2.36f, false},
                            {-1, -1.92f, -.74f, 1.52f, 2.36f, true}};
        for (auto &l : leaves) {
            Rect r = module.side(l.side, l.x0, l.x1, l.z0, l.z1);
            hatch(a, r, l.side > 0 ? !l.forward : l.forward);
        }
        // Kerbside patient entry with grab rail and fold-down step.
        auto d = a.as(door);
        Rect r = module.side(-1, -.6f, .36f, .6f, 2.36f), w = module.side(-1, -.5f, .3f, 1.5f, 2.12f);
        d.outline(wall, r, .05f, .008f, seal, .001f);
        d.pad(wall, {w.l, w.r, .72f, 1.1f}, .03f, .008f, white, .005f);
        for (float z : {.8f, 1.42f, 2.2f})
            d.rod(wall(r.r + .008f, z - .05f, .012f), wall(r.r + .008f, z + .05f, .012f), .012f, extrusion,
                  12);
        d.pad(wall, {r.l + .04f, r.l + .14f, 1.16f, 1.3f}, .016f, .006f, chrome, .003f);
        d.box(wall(r.l + .09f, 1.24f, .014f), {.045f, .014f, .08f}, chrome, .005f);
        d.pipe({wall(r.l - .06f, 1.35f, 0), wall(r.l - .06f, 1.35f, .06f), wall(r.l - .06f, 2.15f, .06f),
                wall(r.l - .06f, 2.15f, 0)},
               .015f, steel);
        d.box({-.12f, -1.17f, .42f}, {.92f, .24f, .035f}, checker, .008f);
        // Shore power inlet and oxygen vent.
        a.pad(wall, module.side(1, -.03f, .1f, 1.3f, 1.43f), .02f, .02f, amber, .006f);
        a.pad(wall, module.side(1, -2.2f, -1.9f, .98f, 1.1f), .02f, .008f, extrusion, .004f);
        Rect fuel = module.side(1, -2.18f, -2.0f, .72f, .9f);
        a.pad(wall, fuel, .03f, .01f, plastic, .004f);
        a.dome(wall(fuel.mid().x, fuel.mid().y, .012f), {.05f, .018f, .05f}, black, .8f, 16);
    }

    void livery() {
        auto a = group("Beltline band and legends", marking);
        // The beltline sits proud of locker leaves and steps up aft of the wheel.
        auto rise = [](float x) { return .16f * smoothstep(-2.2f, -2.75f, x); };
        for (float s : sides) {
            auto xOf = [&](float u) { return module.sideS + module.sideX - std::abs(u); };
            Rect r = module.side(s, -3.19f, .87f, 0, 1);
            Surface f = [this](float u, float z, float d) { return wall(u, z, d + .0155f); };
            auto low = [&](float base) { return [=](float u) { return base + rise(xOf(u)); }; };
            a.band(f, r.l, r.r, low(1.19f), low(1.36f), red, .001f, .05f, 3);
            a.band(f, r.l, r.r, low(1.385f), low(1.44f), orange, .001f, .05f, 2);
            for (float z : {1.19f, 1.36f, 1.385f, 1.44f})
                a.band(f, r.l, r.r, low(z - .002f), low(z + .002f), z < 1.37f ? red : orange, -.004f, .05f,
                       1);
            Rect c = cab.side(s, .82f, 2.28f, 0, 1);
            a.band(
                skin, c.l, c.r, [](float) { return .93f; }, [](float) { return 1.055f; }, red, .0022f, .05f,
                2);
            a.band(
                skin, c.l, c.r, [](float) { return 1.07f; }, [](float) { return 1.1f; }, orange, .0022f, .05f,
                1);
            a.text(wall, {s * module.s(-1.1f), 2.47f}, .165f, "AMBULANCE", red, .19f, .0025f);
            a.text(skin, {s * cab.s(1.66f), .64f}, .1f, agency, blue, .18f, .003f, .85f);
            star(a, f, {s * module.s(-2.68f), 2.0f}, .2f);
            star(a, f, {s * module.s(s > 0 ? .49f : .63f), 2.0f}, s > 0 ? .19f : .13f);
            a.text(f, {s * module.s(-2.68f), 1.02f}, .13f, unit.substr(unit.find(' ') + 1), blue, .2f, .002f);
            a.text(f, {s * module.s(-1.52f), 1.98f}, .13f, unit, blue, .19f, .002f, .8f);
        }
        auto top = module.top();
        a.text(top, {-1.42f, 0}, .6f, unit.substr(0, 1) + unit.substr(unit.find(' ') + 1), blue, .18f, .004f);
        star(a, top, {-2.45f, 0}, .42f);
    }

    // Six-barred medical cross.
    void star(Assembly a, const Surface &f, Vec2 c, float r) {
        bool flip = Assembly::reversed(f, c);
        for (float pass : {0.f, 1.f})
            for (int i = 0; i < 3; i++) {
                float g = kHalfPi + i * kPi / 3, w = r * (pass > 0 ? .19f : .235f),
                      h = r * (pass > 0 ? .955f : 1.f);
                Vec2 e{std::cos(g), std::sin(g)}, n{-e.y, e.x};
                a.patch(
                    10, 2, pass > 0 ? blue : lining,
                    [&](float u, float v) {
                        Vec2 p = c + e * (h * (2 * u - 1)) + n * (w * (2 * v - 1));
                        return f(p.x, p.y, .0018f + .0012f * pass);
                    },
                    flip);
            }
        // Staff and serpent.
        a.trace(f, {c.x, c.y - .72f * r}, {c.x, c.y + .72f * r}, .022f * r, lining, .004f, .02f);
        std::vector<Vec3> coil;
        for (int i = 0; i <= 30; i++) {
            float t = i / 30.f;
            coil.push_back(f(c.x + .15f * r * std::sin(t * 13), c.y + r * lerpf(-.55f, .55f, t), .0045f));
        }
        a.pipe(coil, .026f * r, lining, .001f, 6);
    }

    void tail() {
        auto a = group("Rear entry doors and step", door);
        float c = module.length;
        std::vector<Opening> panes{{{c - .55f, c - .1f, 1.52f, 2.12f}, .05f},
                                   {{c + .1f, c + .55f, 1.52f, 2.12f}, .05f}};
        a.as(box).wall(wall, {c - 1.1f, c + 1.1f, module.low, module.cant}, panes, white, .09f);
        for (auto &p : panes)
            window(a, glass, wall, p.rect, .05f, privacy, .022f);
        for (float s : sides) {
            Rect leaf{std::min(c + s * .008f, c + s * .66f), std::max(c + s * .008f, c + s * .66f), .62f,
                      2.32f};
            a.outline(wall, leaf, .03f, .007f, seal, .001f);
            for (float z : {.75f, 1.4f, 2.2f}) {
                a.rod(wall(c + s * .67f, z - .07f, .014f), wall(c + s * .67f, z + .07f, .014f), .014f,
                      extrusion, 12);
                a.box(wall(c + s * .62f, z, .008f), {.012f, .1f, .06f}, extrusion, .003f);
            }
            a.pipe({wall(c + s * .07f, .95f, 0), wall(c + s * .07f, .95f, .055f),
                    wall(c + s * .07f, 1.45f, .055f), wall(c + s * .07f, 1.45f, 0)},
                   .014f, steel);
            // Chevrons point up and inward on both leaves and the outer posts.
            Rect panel{std::min(c + s * .012f, c + s * 1.13f), std::max(c + s * .012f, c + s * 1.13f), .64f,
                       1.49f};
            a.as(marking).sheet(wall, panel, lime, .0018f, .2f);
            for (int i = -12; i < 12; i++)
                a.as(marking).slash(wall, panel, c + i * .29f, .145f, -s * .95f, red, .0032f);
            const Mat stack[]{ruby, amber, opal};
            for (int i = 0; i < 3; i++)
                lens(a.as(lamp), wall,
                     {c + s * .96f - .085f, c + s * .96f + .085f, .98f - .13f * i, 1.09f - .13f * i},
                     stack[i], .024f, chrome);
        }
        a.box(wall(c, 1.2f, .02f), {.03f, .1f, .16f}, chrome, .01f);
        a.as(marking).text(wall, {c, 2.45f}, .15f, "AMBULANCE", red, .19f, .003f);
        star(a.as(marking), wall, {c + .88f, 1.8f}, .17f);
        a.as(marking).text(wall, {c - .88f, 1.8f}, .14f, unit.substr(unit.find(' ') + 1), blue, .2f, .003f);

        // Flip-up diamond plate step between rubber dock bumpers.
        auto t = a.as(trim);
        t.patch(30, 90, checker, [&](float u, float v) {
            float x = lerpf(-3.6f, -3.24f, u), y = lerpf(-1.12f, 1.12f, v);
            float grip = std::abs(std::sin((x + y) * 45) * std::sin((x - y) * 45));
            return Vec3{x, y, .515f + .003f * smoothstep(.5f, .8f, grip)};
        });
        t.box({-3.42f, 0, .475f}, {.36f, 2.24f, .07f}, extrusion, .014f);
        t.box({-3.44f, 0, .521f}, {.24f, .78f, .012f}, plastic, .004f);
        for (float s : sides)
            t.box({-3.62f, s * .88f, .47f}, {.06f, .22f, .1f}, seal, .015f);
        Surface lip = [](float y, float z, float d) { return Vec3{-3.6f - d, -y, z}; };
        Rect tape{-.74f, .74f, .45f, .5f};
        a.as(marking).sheet(lip, tape, lime, .002f, .3f);
        for (int i = -7; i < 7; i++)
            a.as(marking).slash(lip, tape, i * .13f, .065f, 1, red, .0035f);
        plate(t, wall, {c + .92f, .6f}, "EM 518", opal, blue);
    }

    void beacon(Assembly a, const Surface &f, Rect r, Mat m) { lens(a, f, r, m, .034f, chrome); }

    void lights() {
        auto a = group("Perimeter lamps and light bars", lamp);
        for (float s : sides)
            for (auto [x, m] : {std::pair{.68f, led}, {-2.98f, led}}) {
                beacon(a, wall, module.side(s, x - .115f, x + .115f, 2.42f, 2.54f), m);
            }
        for (float s : sides) {
            beacon(a, wall, module.side(s, -.02f, .22f, 2.42f, 2.54f), opal);
            for (float x : {-1.9f, -1.25f})
                beacon(a, wall, module.side(s, x - .06f, x + .06f, .98f, 1.05f), x < -1.5f ? led : amber);
            for (float x : {.8f, -3.1f})
                lens(a, wall, module.side(s, x - .05f, x + .05f, 2.555f, 2.59f), x > 0 ? amber : ruby, .012f);
            float c = module.length;
            beacon(a, wall, {c + s * .97f - .12f, c + s * .97f + .12f, 2.38f, 2.5f}, led);
            beacon(a, wall, {c + s * .97f - .09f, c + s * .97f + .09f, 2.1f, 2.22f}, amber);
        }
        beacon(a, wall, {module.length - .11f, module.length + .11f, 2.56f, 2.6f}, ruby);
        // Forward face of the module above the cab roof.
        for (int i = 0; i < 7; i++) {
            float y = -.93f + i * .31f;
            beacon(a, wall, {y - .125f, y + .125f, 2.4f, 2.52f}, i % 2 ? opal : led);
        }
        for (float y : {-.5f, 0.f, .5f})
            a.dome(wall(y, 2.6f, .008f), {.016f, .04f, .018f}, amber, .7f, 12);
        // Translucent light bars on the cab and the module's trailing edge.
        auto bar = [&](Vec3 p, float half, int n) {
            a.box(p + Z * .018f, {.25f, 2 * half, .036f}, plastic, .014f);
            for (int i = 0; i < n; i++) {
                float w = 2 * half / n, y = -half + (i + .5f) * w;
                bool clearHead = i == n / 2 || (n % 2 == 0 && i == n / 2 - 1) || i % 3 == 1;
                Mat m = clearHead ? opal : led;
                a.box(p + Vec3{0, y, .078f}, {.215f, w * .94f, .082f}, m, .024f);
                for (float d : sides)
                    for (float o : {-.25f, .25f})
                        a.dome(p + Vec3{d * .106f, y + o * w, .078f}, {.01f, .1f * w + .008f, .022f}, m, .8f,
                               12);
            }
            for (float s : sides)
                a.dome(p + Vec3{0, s * half, .072f}, {.11f, .04f, .05f}, led, .5f);
        };
        bar(cab.top()(1.36f, 0, .035f), .66f, 8);
        bar(module.top()(-3.02f, 0, .0f), .62f, 8);
        auto top = module.top();
        auto t = a.as(trim);
        for (float s : sides)
            t.box(cab.top()(1.36f, s * .5f, .015f), {.12f, .05f, .05f}, plastic, .01f);
        // Roof plant: condenser, vents and antennas.
        t.pad(top, {-.72f, .22f, -.52f, .52f}, .05f, .1f, white, .03f);
        for (float s : sides) {
            Vec3 c = top(-.25f, s * .25f, .102f);
            t.patch(32, 1, black, [&](float u, float v) {
                return c + Vec3{std::cos(u * kTwoPi), std::sin(u * kTwoPi), 0} * (.19f * v);
            });
            for (int i = 0; i < 6; i++) {
                float g = i * kPi / 3;
                t.patch(4, 3, plastic, [&](float u, float v) {
                    float r = lerpf(.04f, .18f, u), k = g + (v - .5f) * .6f;
                    return c + Vec3{std::cos(k) * r, std::sin(k) * r, .004f + .012f * v};
                });
            }
            for (float r : {.05f, .1f, .15f, .19f})
                t.hoop(c + Z * .022f, X * r, Y * r, .0035f, steel, 36, 6);
            for (int i = 0; i < 3; i++) {
                Vec3 d{std::cos(i * kPi / 3) * .19f, std::sin(i * kPi / 3) * .19f, 0};
                t.rod(c - d + Z * .02f, c + d + Z * .02f, .003f, steel, 6);
            }
        }
        t.pad(top, {-1.98f, -1.72f, .62f, .88f}, .04f, .05f, lining, .02f);
        t.dome(top(-1.85f, -.8f, .02f), {.09f, .09f, .035f}, lining, .7f);
        for (float y : {-.9f, .9f})
            t.pipe({top(.55f, y, 0), top(.5f, y, .012f), top(.44f, y, .16f)}, .004f, plastic);
        t.dome(top(.62f, 0, .02f), {.07f, .05f, .03f}, plastic, .7f, 16);
    }

    void interior() {
        auto a = group("Cab trim and patient compartment", cabin);
        a.box({1.55f, 0, .62f}, {1.5f, 1.86f, .06f}, vinyl, .01f);
        a.box({2.16f, 0, 1.12f}, {.42f, 1.78f, .26f}, plastic, .09f);
        a.box({1.98f, -.05f, 1.14f}, {.1f, .36f, .24f}, plastic, .02f);
        a.box({1.75f, 0, .84f}, {.7f, .3f, .4f}, plastic, .04f);
        for (float s : sides) {
            a.box({1.6f, s * .92f, .95f}, {.95f, .07f, .6f}, plastic, .03f);
            auto q = a.local(at({1.42f, s * .5f, .66f}));
            q.box({.08f, 0, .22f}, {.5f, .5f, .15f}, vinyl, .05f);
            auto b = q.local(at({-.16f, 0, .26f}) * Mat4::rotation_y(-.16f));
            b.box({0, 0, .32f}, {.12f, .48f, .62f}, vinyl, .05f);
            b.box({0, 0, .71f}, {.09f, .25f, .16f}, vinyl, .04f);
        }
        auto w = a.local(at({1.86f, .5f, 1.18f}) * Mat4::rotation_y(-1.05f));
        w.hoop({}, X * .19f, Y * .19f, .0145f, plastic, 48);
        for (int i = 0; i < 3; i++)
            w.rod({}, {.185f * std::cos(i * 2.094f), .185f * std::sin(i * 2.094f), 0}, .012f, plastic, 8);
        w.dome({}, {.06f, .06f, .025f}, plastic);
        // Seen through the tinted module glass: cot, bench, cabinets, rails.
        a.box({-1.15f, 0, .78f}, {4.0f, 2.2f, .06f}, vinyl, .01f);
        a.box({-1.15f, 0, 2.6f}, {4.0f, 2.2f, .03f}, lining, .01f);
        a.box({-1.2f, -.78f, 1.02f}, {2.1f, .5f, .42f}, vinyl, .05f);
        a.box({-1.9f, .92f, 1.6f}, {2.4f, .42f, 1.5f}, lining, .03f);
        for (int i = 0; i < 4; i++)
            a.box({-2.8f + i * .55f, .7f, 1.95f}, {.48f, .012f, .42f}, amber, .01f);
        a.box({-1.9f, 0, 1.18f}, {1.95f, .56f, .1f}, orange, .04f);
        auto head = a.local(at({-1.05f, 0, 1.22f}) * Mat4::rotation_y(-.55f));
        head.box({.3f, 0, .03f}, {.65f, .54f, .09f}, orange, .035f);
        a.box({-.95f, 0, 1.42f}, {.3f, .42f, .1f}, lining, .045f);
        for (float s : sides)
            a.pipe({{-2.8f, s * .3f, .84f},
                    {-2.2f, s * .3f, 1.12f},
                    {-1.3f, s * .3f, 1.12f},
                    {-.9f, s * .3f, .84f}},
                   .016f, extrusion);
        a.pipe({{-2.9f, -.2f, 2.52f}, {-2.9f, -.2f, 2.45f}, {-.3f, -.2f, 2.45f}, {-.3f, -.2f, 2.52f}}, .014f,
               steel);
    }

    void running() {
        auto a = group("Frame, fuel tank and exhaust", chassis);
        for (float s : sides) {
            a.box({-.1f, s * .42f, .5f}, {6.2f, .07f, .16f}, frameBlack, .012f);
            a.box({kRearAxle, s * .52f, .48f}, {1.25f, .065f, .05f}, frameBlack, .015f);
            a.box({kRearAxle - .62f, s * 1.0f, .32f}, {.012f, .36f, .36f}, seal, .003f);
            a.box({kFrontAxle - .56f, s * .84f, .32f}, {.01f, .24f, .26f}, seal, .003f);
        }
        a.box({-1.1f, 0, .62f}, {4.1f, 2.3f, .06f}, frameBlack, .01f);
        a.box({-2.75f, 0, .44f}, {.8f, .7f, .28f}, frameBlack, .05f);
        a.box({2.3f, 0, .62f}, {1.2f, .7f, .4f}, black, .08f);
        for (float x : {kFrontAxle, kRearAxle})
            a.rod({x, -.8f, tireSpec.axle}, {x, .8f, tireSpec.axle}, .05f, frameBlack, 14);
        a.dome({kRearAxle, 0, tireSpec.axle}, {.2f, .17f, .17f}, frameBlack);
        a.pipe({{1.6f, -.3f, .4f}, {-1.0f, -.34f, .4f}, {-1.05f, -1.16f, .4f}}, .035f, steel, .1f);
        Mat disc = finish("stainless_wheel_liner", {.5f, .505f, .515f}, .57f, .2f, .94f);
        mount(wheel(tireSpec, false, disc, chrome), tireSpec, kFrontAxle, .84f,
              deg_to_rad(params.get_float("wheel_turn_deg", 0)));
        mount(wheel(tireSpec, true, disc, chrome), tireSpec, kRearAxle, 1.055f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(-3.95f, 3.75f, 1.75f, {{.9f, .18f}}, {2.3f, .1f});
        else
            asset.terrain_hint.enabled = false;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.meshes.reserve(64); // Assemblies hold references into this list.
    asset.asset_name = "ambulance_box_truck";
    asset.category = "vehicle.emergency";
    Ambulance ambulance{{asset, seed, env, params}};
    ambulance.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "ambulance_box_truck", "vehicle.emergency",
    "Type III modular ambulance on a dual-rear-wheel van cutaway with chevrons and LED perimeter lighting",
    generate)
