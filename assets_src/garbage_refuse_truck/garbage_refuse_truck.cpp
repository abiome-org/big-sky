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

// Rear-loading compactor on a low cab-over chassis, cab toward +X.
struct RefuseTruck : Rig {
    static constexpr float kFrontAxle = 3.62f, kDriveA = -1.12f, kDriveB = -2.5f;
    static constexpr float kBack = -3.05f, kFore = 2.42f, kSide = 1.235f;
    static constexpr WheelSpec tireSpec{.52f, .15f, .286f, .505f, 10, 5, .143f};
    PartId body = asset.register_part("Cab-over cab", "vehicle.body");
    PartId hopper = asset.register_part("Ribbed compactor body", "vehicle.compactor");
    PartId gate = asset.register_part("Rear loading tailgate", "vehicle.tailgate");
    PartId blade = asset.register_part("Packer blade and sweep", "vehicle.packer");
    PartId ram = asset.register_part("Hydraulic cylinders", "vehicle.hydraulics");
    PartId trim = asset.register_part("Bumpers, steps and mirrors", "vehicle.trim");
    PartId glass = asset.register_part("Cab glazing", "vehicle.glass");
    PartId lamp = asset.register_part("Lamps and beacons", "vehicle.lamp");
    PartId load = asset.register_part("Bagged refuse", "vehicle.cargo");
    PartId cabin = asset.register_part("Cab interior", "vehicle.interior");
    PartId chassis = asset.register_part("Tandem chassis", "vehicle.chassis");

    Mat white = enamel("cab_white", {.6f, .61f, .6f}, .64f);
    Mat green = enamel("municipal_green",
                       {params.get_float("paint_r", .012f), params.get_float("paint_g", .098f),
                        params.get_float("paint_b", .042f)},
                       .24f);
    Mat cream = finish("legend_white", {.6f, .61f, .59f}, .64f, .4f, 0, .3f);
    Mat worn = finish("abraded_hopper_steel", lerp(Vec3{.27f, .26f, .25f}, {.13f, .075f, .045f}, .55f * wear),
                      .3f, .46f, .72f);
    Mat rod = finish("hard_chrome_ram", {.58f, .59f, .6f}, .62f, .1f, .97f);
    Mat greased = finish("greased_steel", {.05f, .047f, .042f}, .08f, .4f, .4f);
    Mat amberDome = finish("beacon_amber_dome", {.68f, .2f, .006f}, .5f, .1f, 0, 1);
    Mat yellow = finish("handrail_safety_yellow", {.6f, .33f, .008f}, .55f, .4f, 0, .4f);
    Mat redTape = finish("reflective_red_tape", {.35f, .008f, .012f}, .42f, .38f, 0, .3f);
    Mat checker = finish("diamond_plate", {.36f, .365f, .37f}, .45f, .4f, .82f);
    Mat vinyl = finish("cab_vinyl", {.03f, .031f, .034f}, .08f, .62f);
    Mat screenGlass = glazing("laminated_windscreen", {.74f, .79f, .78f});
    Mat bagBlack = finish("bin_liner_black", {.012f, .012f, .013f}, .03f, .28f, 0, .5f);
    Mat bagWhite = finish("bin_liner_white", {.46f, .46f, .44f}, .5f, .34f, 0, .35f);
    Mat card = finish("corrugated_card", {.3f, .19f, .1f}, .5f, .85f);

    Shell cab{4.72f, 2.86f, 1.225f, .07f, .01f, .2f, .06f, .52f, 2.74f, .15f, .045f};
    Surface skin{};
    std::string agency = params.get_string("agency", "CITY SANITATION"),
                unit = params.get_string("unit", "R214");

    // Compactor cross-section: vertical flank, generous roof radius.
    static constexpr float kLow = 1.02f, kEave = 2.92f, kRoll = .38f;
    static Vec3 section(float x, float girth, float d) {
        // girth runs from the +Y sill, over the roof, to the -Y sill.
        float wall = kEave - kLow, bend = kRoll * kHalfPi, flat = kSide - kRoll,
              total = 2 * (wall + bend + flat);
        float side = 1, g = girth;
        if (g > total * .5f)
            g = total - g, side = -1;
        float y, z, ny = 0, nz = 0;
        if (g < wall)
            y = kSide, z = kLow + g, ny = 1;
        else if (g < wall + bend) {
            float a = (g - wall) / kRoll;
            ny = std::cos(a), nz = std::sin(a);
            y = kSide - kRoll + kRoll * ny, z = kEave + kRoll * nz;
        } else
            y = flat - (g - wall - bend), z = kEave + kRoll + .02f * (1 - sq(y / flat)), nz = 1;
        float dent = .0035f * gradient_noise({x * 1.9f, y * 1.7f, z * 1.9f}) +
                     .0015f * gradient_noise({x * 5, y * 5, z * 5});
        float out = d + dent;
        return {x, side * (y + ny * out), z + nz * out};
    }
    static float girth() { return 2 * (kEave - kLow + kRoll * kHalfPi + kSide - kRoll); }

    Surface flank(float side, float y) const {
        return [=](float u, float z, float d) { return Vec3{-side * u, side * (y + d), z}; };
    }

    void build() {
        cab.rake = [](float z) { return .13f * sq(std::max(0.f, z - 1.35f) / 1.4f); };
        cab.init();
        skin = cab.skin();
        cabShell();
        nose();
        compactor();
        tailgate();
        packer();
        interior();
        running();
        weather({kFrontAxle, kDriveA, kDriveB}, tireSpec.axle, 15400);
    }

    float lift(float u) const {
        float dx = std::abs(cab.sideS + cab.sideX - std::abs(u) - kFrontAxle);
        return dx < .64f && std::abs(u) < cab.length
                   ? std::max(cab.low, tireSpec.axle + std::sqrt(.4096f - dx * dx))
                   : cab.low;
    }

    void cabShell() {
        auto a = group("Cab shell and doors", body);
        Rect screen{-1.2f, 1.2f, 1.4f, 2.55f};
        std::vector<Rect> panes{screen};
        for (float s : sides) {
            panes.push_back(cab.side(s, 3.5f, 4.38f, 1.42f, 2.48f));
            panes.push_back(cab.side(s, 3.0f, 3.3f, 1.62f, 2.48f));
        }
        std::vector<Opening> holes;
        for (Rect r : panes)
            holes.push_back({r, .08f});
        std::vector<float> cuts;
        for (float s : sides)
            for (float k : {-.641f, -.639f, -.6f, -.48f, .48f, .6f, .639f, .641f})
                cuts.push_back(s * cab.s(kFrontAxle + k));
        a.wall(
            skin, {-cab.length, cab.length, cab.low, cab.cant}, holes, white, .075f,
            [this](float u) { return lift(u); }, 1.17f, cuts);
        cab.close(a, white, 12);
        for (size_t i = 0; i < panes.size(); i++)
            window(a.as(trim), glass, skin, panes[i], .08f, screenGlass, .026f, i ? 0 : frit);
        // Green lower half with a pinstripe, clear of the panes.
        for (float s : sides) {
            float l = s > 0 ? 1.26f : -cab.length, r = s > 0 ? cab.length : -1.26f;
            a.band(
                skin, l, r, [this](float u) { return lift(u) + .003f; }, [](float) { return 1.2f; }, green,
                .0018f, .03f, 5);
            a.band(
                skin, l, r, [](float) { return 1.225f; }, [](float) { return 1.255f; }, green, .0018f, .08f,
                1);
        }
        a.band(
            skin, -1.26f, 1.26f, [](float) { return .56f; }, [](float) { return 1.2f; }, green, .0018f, .04f,
            6);
        a.band(
            skin, -1.26f, 1.26f, [](float) { return 1.225f; }, [](float) { return 1.255f; }, green, .0018f,
            .04f, 1);
        auto t = a.as(trim);
        for (float s : sides) {
            arch(t, skin, s * cab.s(kFrontAxle), tireSpec.axle, .64f, cab.low, plastic, .46f);
            float back = s * cab.s(3.41f), ahead = s * cab.s(4.45f);
            t.trace(skin, {back, 1.12f}, {back, 2.56f}, .0055f, black, .0005f, .08f);
            t.trace(skin, {ahead, .6f}, {ahead, 2.56f}, .0055f, black, .0005f, .08f);
            t.trace(skin, {back, 2.56f}, {ahead, 2.56f}, .0055f, black, .0005f, .08f);
            float grip = s * cab.s(3.56f);
            t.pad(skin, {grip - .1f, grip + .1f, 1.29f, 1.36f}, .02f, -.014f, black, .008f);
            t.box(skin(grip, 1.328f, .012f), {.17f, .024f, .03f}, plastic, .008f);
            float g = s * cab.s(3.36f);
            t.pipe({skin(g, 1.35f, 0), skin(g, 1.35f, .06f), skin(g, 2.35f, .06f), skin(g, 2.35f, 0)}, .015f,
                   yellow);
            // Paired West Coast mirrors on a tubular loop.
            Vec3 hi = skin(s * 1.34f, 2.58f, 0), lo = skin(s * 1.34f, 1.5f, 0);
            float y = s * 1.52f, x = 4.82f;
            t.pipe({hi, {x, y, 2.6f}, {x, y, 1.48f}, lo}, .015f, plastic, .08f);
            t.dome({x, y, 2.2f}, {.05f, .115f, .24f}, plastic, .35f);
            t.dome({x - .034f, y, 2.2f}, {.02f, .1f, .222f}, chrome, .35f);
            t.dome({x, y, 1.76f}, {.05f, .11f, .13f}, plastic, .4f);
            t.dome({x - .034f, y, 1.76f}, {.022f, .096f, .115f}, chrome, .5f);
            lens(a.as(lamp), skin, cab.side(s, 2.94f, 3.0f, 1.3f, 1.4f), amber, .016f);
        }
        auto top = cab.top();
        auto l = a.as(lamp);
        for (float s : sides) {
            l.rod(top(3.3f, s * .72f, -.01f), top(3.3f, s * .72f, .045f), .085f, plastic, 28);
            l.dome(top(3.3f, s * .72f, .115f), {.08f, .08f, .1f}, amberDome, .72f);
        }
        for (float y : {-.75f, -.18f, 0.f, .18f, .75f})
            l.dome(skin(y, 2.78f, .01f), {.024f, .045f, .022f}, amber, .7f, 16);
        // Roof condenser, ram-air horn and radio whip.
        t.pad(top, {3.05f, 3.85f, -.48f, .48f}, .05f, .13f, white, .035f);
        t.pad([top](float u, float v, float d) { return top(u, v, d + .13f); }, {3.15f, 3.75f, -.38f, .38f},
              .03f, .006f, plastic, .003f);
        for (int i = 0; i < 14; i++)
            t.box(top(3.18f + i * .042f, 0, .145f), {.012f, .72f, .014f}, steel, .002f);
        t.rod(top(3.95f, -.72f, .05f), top(4.35f, -.72f, .05f), .017f, chrome, 14);
        t.dome(top(4.4f, -.72f, .05f), {.05f, .05f, .05f}, chrome, .8f, 18);
        t.pipe({top(3.0f, .85f, 0), top(2.95f, .85f, .42f)}, .005f, plastic);
        snowOn(cab, .06f);
    }

    void nose() {
        auto a = group("Grille, lamps and bumper", trim);
        Rect g{-.62f, .62f, .88f, 1.16f};
        a.pad(skin, g.inset(-.03f), .04f, .014f, plastic, .008f);
        a.pad(skin, g, .03f, .016f, black, .003f);
        for (int i = 0; i < 5; i++) {
            float z = .905f + i * .05f;
            a.patch(28, 4, plastic, [&](float u, float v) {
                return skin(lerpf(-.605f, .605f, u), z + .026f * v, .02f + .016f * std::sin(kPi * v));
            });
        }
        a.as(body).text(skin, {0, 1.305f}, .095f, "SANITATION", green, .18f, .003f);
        for (float s : sides) {
            Rect pod{s < 0 ? -1.2f : .68f, s < 0 ? -.68f : 1.2f, .86f, 1.12f};
            a.pad(skin, pod, .05f, .018f, plastic, .01f);
            Surface up = [this](float u, float v, float d) { return skin(u, v, d + .018f); };
            for (float x : {.785f, .965f})
                headlamp(a.as(lamp), up, {s * x, .99f}, .078f, chrome);
            lens(a.as(lamp), up,
                 {std::min(s * 1.075f, s * 1.175f), std::max(s * 1.075f, s * 1.175f), .91f, 1.07f}, amber,
                 .016f);
            Vec3 pivot = skin(s * .85f, 1.375f, .03f);
            a.dome(pivot, {.028f, .028f, .028f}, plastic);
            a.pipe({pivot, skin(s * .7f, 1.6f, .055f), skin(s * .38f, 2.0f, .035f)}, .0095f, plastic);
            a.pipe({skin(s * .52f, 1.5f, .012f), skin(s * .38f, 1.98f, .018f), skin(s * .22f, 2.42f, .012f)},
                   .009f, seal);
        }
        auto bar = [&](float u, float v) {
            float y = lerpf(-1.24f, 1.24f, u), k = std::abs(y) / 1.24f, p = 2 * v - 1;
            float x =
                4.86f - .05f * k * k - .13f * std::pow(k, 9.f) + .03f * (1 - std::pow(std::abs(p), 6.f));
            return Vec3{x, y, .62f + .18f * p};
        };
        a.patch(90, 18, white, bar);
        for (float s : sides)
            a.patch(
                12, 12, white,
                [&](float u, float v) {
                    Vec3 e = bar(s < 0 ? 0 : 1, v);
                    return Vec3{lerpf(e.x, 4.32f, u), e.y, e.z};
                },
                s < 0);
        a.patch(40, 2, checker, [&](float u, float v) {
            Vec3 e = bar(u, 1);
            return Vec3{lerpf(e.x, 4.5f, v), e.y, .802f};
        });
        Surface face = plane({4.893f, 0, .62f}, Y, Z);
        Rect tape{-.42f, .42f, -.15f, -.085f};
        a.sheet(face, tape, cream, .001f);
        for (int i = -5; i < 6; i++)
            a.slash(face, tape, i * .13f, .065f, 1, redTape, .0025f);
        plate(a, face, {0, .02f}, "MU 214", opal, green);
        for (float s : sides) {
            a.pipe({{4.86f, s * .55f, .5f},
                    {4.98f, s * .55f, .5f},
                    {4.98f, s * .55f, .6f},
                    {4.86f, s * .55f, .6f}},
                   .017f, redTape, .04f);
            lens(a.as(lamp), face, {s * .87f - .08f, s * .87f + .08f, -.05f, .05f}, opal, .016f);
        }
    }

    void compactor() {
        auto a = group("Smooth sheets and pressed ribs", hopper);
        float total = girth();
        int nx = 74, ng = 92;
        a.patch(ng, nx, green,
                [&](float u, float v) { return section(lerpf(kBack, kFore, v), u * total, 0); });
        // Hollow box ribs on a regular pitch wrap flank, radius and roof.
        std::vector<float> ribs;
        for (int i = 0; i <= 8; i++)
            ribs.push_back(lerpf(kBack + .06f, kFore - .06f, i / 8.f));
        for (float x : ribs)
            a.patch(ng, 5, green, [&](float u, float v) {
                const Vec2 cut[]{{-.062f, .0f},  {-.044f, .062f}, {-.036f, .068f},
                                 {.036f, .068f}, {.044f, .062f},  {.062f, .0f}};
                Vec2 c = cut[std::lround(v * 5)];
                return section(x + c.x, u * total, c.y);
            });
        for (float s : sides) {
            // Longitudinal stringer, sill beam and headboard returns.
            for (size_t i = 0; i + 1 < ribs.size(); i++) {
                float x0 = ribs[i] + .05f, x1 = ribs[i + 1] - .05f;
                a.box({(x0 + x1) / 2, s * (kSide + .02f), 2.16f}, {x1 - x0, .045f, .075f}, green, .012f);
            }
            a.box({(kBack + kFore) / 2, s * (kSide - .02f), kLow - .05f}, {kFore - kBack, .16f, .13f}, green,
                  .015f);
            // Bolt-on legend boards across three bays.
            Surface f = flank(s, kSide + .072f);
            float x0 = ribs[2] + .02f, x1 = ribs[6] - .02f;
            Rect board = s > 0 ? Rect{-x1, -x0, 1.3f, 1.98f} : Rect{x0, x1, 1.3f, 1.98f};
            a.pad(f, board, .03f, .012f, cream, .004f);
            a.outline(f, board.inset(.035f), .03f, .006f, green, .011f);
            Surface g = flank(s, kSide + .084f);
            a.text(g, {board.mid().x, 1.755f}, .2f, agency, green, .185f, .002f, .8f);
            a.text(g, {board.mid().x, 1.465f}, .115f, "KEEP OUR STREETS CLEAN", green, .16f, .002f, .72f);
            float n = -s * (ribs[7] + ribs[8]) * .5f;
            a.text(flank(s, kSide + .001f), {n, 2.6f}, .18f, unit, cream, .19f, .006f, .62f);
            for (float x : {ribs[0], ribs[3], ribs[6], ribs[8]})
                lens(a.as(lamp), flank(s, kSide - .02f + .08f),
                     s > 0 ? Rect{-x - .05f, -x + .05f, .945f, .995f}
                           : Rect{x - .05f, x + .05f, .945f, .995f},
                     x < -2 ? ruby : amber, .014f);
            for (float x : {ribs[0], ribs[8]})
                lens(a.as(lamp), flank(s, kSide + .066f),
                     s > 0 ? Rect{-x - .034f, -x + .034f, 2.72f, 2.82f}
                           : Rect{x - .034f, x + .034f, 2.72f, 2.82f},
                     x < 0 ? ruby : amber, .012f);
            // Conspicuity tape along the sill.
            for (int i = 0; i < 17; i++) {
                float x = kBack + .2f + i * .31f;
                Rect r = s > 0 ? Rect{-x - .13f, -x + .13f, kLow - .035f, kLow + .005f}
                               : Rect{x - .13f, x + .13f, kLow - .035f, kLow + .005f};
                a.sheet(flank(s, kSide + .06f), r, i % 2 ? cream : redTape, .0015f, .3f);
            }
        }
        // Headboard, service door and blade housing behind the cab.
        for (float s : sides)
            a.patch(
                20, 12, green,
                [&](float u, float v) {
                    Vec3 e = section(kFore, u * total * .5f, 0);
                    return Vec3{kFore, s * lerpf(e.y, 0, v), lerpf(e.z, lerpf(kLow, kEave, .5f), v)};
                },
                s < 0);
        a.box({kFore + .1f, 0, 2.1f}, {.2f, 1.5f, 1.7f}, green, .04f);
        Surface roof = [&](float x, float y, float d) {
            return Vec3{x, y, kEave + kRoll + .02f * (1 - sq(y / (kSide - kRoll))) + d};
        };
        for (int i : {1, 6}) {
            float x = (ribs[i] + ribs[i + 1]) * .5f;
            a.pad(roof, {x - .22f, x + .22f, -.42f, .42f}, .03f, .035f, green, .012f);
            for (float s : sides)
                a.box(roof(x, s * .45f, .02f), {.12f, .04f, .03f}, greased, .006f);
        }
        // One numeral per roof bay keeps clear of the ribs.
        for (size_t i = 0; i < std::min<size_t>(4, unit.size()); i++) {
            float x = (ribs[2 + i] + ribs[3 + i]) * .5f;
            a.text(roof, {x, 0}, .74f, unit.substr(i, 1), cream, .17f, .006f, .72f);
        }
        // Hydraulic hard lines follow the left cantrail.
        for (int i = 0; i < 3; i++) {
            float y = .78f - .055f * i, z = kEave + kRoll + .1f;
            a.as(ram).pipe({{kFore + .12f, y, 2.4f},
                            {kFore + .12f, y, z},
                            {kBack - .1f, y, z},
                            {kBack - .45f, y + .12f, z - .06f}},
                           .014f, greased, .1f);
        }
        for (float x : ribs)
            a.as(ram).box({x, .725f, kEave + kRoll + .1f}, {.05f, .2f, .05f}, greased, .008f);
        if (snowfall > 0)
            group("Snow on compactor roof", cover).patch(70, 40, snowMat, [&](float u, float v) {
                float x = lerpf(kBack, kFore, u), y = lerpf(-1.1f, 1.1f, v),
                      e = std::min({u, v, 1 - u, 1 - v});
                float z = std::abs(y) < kSide - kRoll
                              ? kEave + kRoll
                              : kEave + std::sqrt(std::max(0.f, sq(kRoll) - sq(std::abs(y) - kSide + kRoll)));
                float h = .13f * snowfall * (1 + .25f * gradient_noise({x * 2, y * 2, 0}));
                return Vec3{x, y, z + lerpf(-.02f, h, smoothstep(0, .14f, e))};
            });
    }

    static float table(const std::vector<Vec2> &k, float x) {
        for (size_t i = 1; i < k.size(); i++)
            if (x <= k[i].x || i + 1 == k.size())
                return lerpf(k[i - 1].y, k[i].y, saturate((x - k[i - 1].x) / (k[i].x - k[i - 1].x)));
        return k.back().y;
    }

    // Bulbous tailgate: two profile-cut cheeks joined by hood, trough and sill.
    void tailgate() {
        auto a = group("Tailgate cheeks and hopper", gate);
        const std::vector<Vec2> crown{{-4.86f, 1.2f},  {-4.78f, 1.36f}, {-4.52f, 1.6f},
                                      {-4.4f, 1.92f},  {-4.37f, 2.4f},  {-4.22f, 2.78f},
                                      {-3.95f, 3.08f}, {-3.55f, 3.27f}, {-3.1f, 3.31f}};
        const std::vector<Vec2> keel{{-4.86f, 1.05f}, {-4.72f, .8f}, {-4.45f, .62f}, {-4.05f, .56f},
                                     {-3.6f, .62f},   {-3.3f, .8f},  {-3.1f, .92f}};
        for (float s : sides)
            for (float y : {1.19f, 1.13f}) {
                Surface f = flank(s, y);
                auto lo = [&](float u) { return table(keel, -s * u); };
                auto hi = [&](float u) { return table(crown, -s * u); };
                a.band(f, s > 0 ? 3.1f : -4.86f, s > 0 ? 4.86f : -3.1f, lo, hi, y > 1.15f ? green : worn, 0,
                       .03f, 16);
            }
        // Edge bars cap each cheek along its outline.
        std::vector<Vec2> loop(crown);
        for (size_t i = keel.size(); i-- > 0;)
            loop.push_back(keel[i]);
        for (float s : sides) {
            for (size_t i = 0; i + 1 < loop.size(); i++) {
                Vec3 p{loop[i].x, s * 1.165f, loop[i].y}, q{loop[i + 1].x, s * 1.165f, loop[i + 1].y};
                float len = length(q - p), pitch = std::atan2(q.z - p.z, q.x - p.x);
                if (len < .02f)
                    continue;
                a.local(at((p + q) * .5f) * Mat4::rotation_y(-pitch))
                    .box({}, {len + .03f, .11f, .05f}, green, .01f);
            }
            // Pressed stiffeners on the cheek.
            for (auto [p, q] : {std::pair{Vec2{-3.3f, 1.0f}, Vec2{-3.3f, 3.2f}},
                                {Vec2{-3.34f, 1.42f}, Vec2{-4.5f, 1.42f}},
                                {Vec2{-3.34f, 2.3f}, Vec2{-4.3f, 2.3f}}}) {
                Vec3 m{(p.x + q.x) / 2, s * 1.215f, (p.y + q.y) / 2};
                bool upright = p.x == q.x;
                a.box(m, {upright ? .1f : p.x - q.x, .06f, upright ? q.y - p.y : .09f}, green, .014f);
            }
        }
        // Rolled hood over the packer and curved wear trough below.
        const std::vector<Vec3> hood{{-3.08f, 0, 3.31f},
                                     {-3.55f, 0, 3.27f},
                                     {-3.95f, 0, 3.08f},
                                     {-4.22f, 0, 2.78f},
                                     {-4.37f, 0, 2.42f}};
        auto along = [](const std::vector<Vec3> &k, float t) {
            float p = t * (k.size() - 1);
            int i = std::min<int>(k.size() - 2, p);
            p -= i;
            Vec3 a0 = k[std::max(0, i - 1)], b = k[i], c = k[i + 1],
                 d = k[std::min<int>(k.size() - 1, i + 2)];
            return b + (c - a0) * (p * .5f) + (a0 * 2 - b * 5 + c * 4 - d) * (p * p * .5f) +
                   (b * 3 - a0 - c * 3 + d) * (p * p * p * .5f);
        };
        a.patch(40, 34, green, [&](float u, float v) {
            Vec3 p = along(hood, v);
            float dent = .004f * gradient_noise({p.x * 2, u * 5, p.z * 2});
            return Vec3{p.x - dent, lerpf(-1.14f, 1.14f, u), p.z + dent};
        });
        for (float y : {-.72f, 0.f, .72f})
            a.patch(5, 34, green, [&](float u, float v) {
                Vec3 p = along(hood, v), q = along(hood, std::min(1.f, v + .01f)),
                     r = along(hood, std::max(0.f, v - .01f));
                Vec3 n = normalize(cross(r - q, Y));
                const Vec2 cut[]{{-.06f, 0},    {-.042f, .05f}, {-.03f, .056f},
                                 {.03f, .056f}, {.042f, .05f},  {.06f, 0}};
                Vec2 c = cut[std::lround(u * 5)];
                return p + Y * (y + c.x) + n * (n.z < 0 ? -c.y : c.y);
            });
        const std::vector<Vec3> trough{{-4.84f, 0, 1.16f}, {-4.7f, 0, .86f},  {-4.42f, 0, .69f},
                                       {-4.05f, 0, .64f},  {-3.65f, 0, .72f}, {-3.34f, 0, 1.0f},
                                       {-3.16f, 0, 1.35f}};
        for (float skinDepth : {0.f, -.04f})
            a.patch(
                30, 40, skinDepth == 0 ? worn : green,
                [&](float u, float v) {
                    Vec3 p = along(trough, v);
                    float scar = skinDepth == 0 ? .004f * gradient_noise({p.x * 3, u * 9, p.z * 3}) : 0;
                    return Vec3{p.x, lerpf(-1.13f, 1.13f, u), p.z + skinDepth + scar};
                },
                skinDepth < 0);
        // Loading sill with chevrons, container latches and a pull bar.
        a.box({-4.86f, 0, 1.1f}, {.09f, 2.44f, .17f}, green, .02f);
        a.as(trim).rod({-4.87f, -1.18f, 1.2f}, {-4.87f, 1.18f, 1.2f}, .028f, worn, 16);
        Surface rear = [](float y, float z, float d) { return Vec3{-4.905f - d, -y, z}; };
        Rect tape{-1.18f, 1.18f, 1.035f, 1.165f};
        a.sheet(rear, tape, cream, .0015f, .3f);
        for (int i = -9; i < 9; i++)
            a.slash(rear, tape, i * .26f, .13f, 1, redTape, .003f);
        Surface lower = [](float y, float z, float d) { return Vec3{-4.72f - d, -y, z}; };
        a.box({-4.66f, 0, .72f}, {.1f, 2.3f, .16f}, frameBlack, .02f);
        plate(a.as(trim), lower, {.3f, .73f}, "MU 214", opal, green);
        for (float s : sides) {
            for (int i = 0; i < 3; i++)
                lens(a.as(lamp), lower,
                     {s * (.98f - i * .17f) - .07f, s * (.98f - i * .17f) + .07f, .68f, .78f},
                     i == 0   ? ruby
                     : i == 1 ? amber
                              : opal,
                     .02f);
            // Rider step, grab loops and push-button box at each corner.
            a.as(trim).box({-4.62f, s * 1.36f, .5f}, {.42f, .32f, .035f}, checker, .008f);
            for (float x : {-4.45f, -4.78f})
                a.as(trim).box({x, s * 1.24f, .62f}, {.05f, .1f, .28f}, frameBlack, .008f);
            a.as(trim).box({-4.62f, s * 1.27f, .56f}, {.4f, .03f, .14f}, frameBlack, .008f);
            a.as(trim).pipe({{-4.42f, s * 1.2f, 1.62f},
                             {-4.52f, s * 1.33f, 1.62f},
                             {-4.52f, s * 1.33f, 2.5f},
                             {-4.3f, s * 1.2f, 2.5f}},
                            .017f, yellow, .06f);
            a.as(trim).pipe({{-4.0f, s * 1.2f, 1.72f},
                             {-4.0f, s * 1.31f, 1.72f},
                             {-3.6f, s * 1.31f, 1.72f},
                             {-3.6f, s * 1.2f, 1.72f}},
                            .015f, yellow, .05f);
            a.as(trim).box({-4.2f, s * 1.235f, 1.7f}, {.12f, .07f, .2f}, yellow, .012f);
            for (int i = 0; i < 3; i++)
                a.as(trim).rod({-4.2f, s * 1.265f, 1.64f + .06f * i}, {-4.2f, s * 1.285f, 1.64f + .06f * i},
                               .018f,
                               i == 1 ? redTape
                               : i    ? green
                                      : black,
                               14);
            // Rear work light, brake light and strobe on the shoulders.
            Surface brow = [](float y, float z, float d) {
                return Vec3{-4.24f - d - .42f * (2.78f - z), -y, z};
            };
            lens(a.as(lamp), brow, {s * .95f - .1f, s * .95f + .1f, 2.56f, 2.66f}, ruby, .035f, chrome);
            lens(a.as(lamp), brow, {s * .42f - .09f, s * .42f + .09f, 2.56f, 2.66f}, s > 0 ? opal : amber,
                 .035f, chrome);
            a.as(lamp).rod({-3.62f, s * .92f, 3.22f}, {-3.62f, s * .92f, 3.31f}, .08f, plastic, 24);
            a.as(lamp).dome({-3.62f, s * .92f, 3.375f}, {.074f, .074f, .09f}, amberDome, .72f);
        }
        for (float s : sides) {
            Surface cheek = flank(s, 1.194f);
            a.text(cheek, {s * 3.66f, 2.86f}, .2f, unit, cream, .18f, .003f, .75f);
            Rect warn = s > 0 ? Rect{3.4f, 3.84f, 2.42f, 2.62f} : Rect{-3.84f, -3.4f, 2.42f, 2.62f};
            a.pad(cheek, warn, .02f, .004f, yellow, .002f);
            a.text(cheek, {warn.mid().x, 2.56f}, .058f, "CAUTION", black, .2f, .0055f, .85f);
            a.text(cheek, {warn.mid().x, 2.472f}, .042f, "STAND CLEAR", black, .18f, .0055f, .75f);
        }
    }

    void cylinder(Assembly a, Vec3 p, Vec3 q, float r, float extension) {
        Vec3 d = normalize(q - p), m = lerp(q, p, extension);
        a.rod(p, m, r, frameBlack, 28);
        a.rod(m - d * .05f, m + d * .03f, r * 1.14f, greased, 28);
        a.rod(m, q, r * .55f, rod, 24);
        a.rod(p - d * .01f, p + d * .05f, r * 1.1f, greased, 28);
        for (Vec3 e : {p, q}) {
            a.rod(e - Y * r * 1.25f, e + Y * r * 1.25f, r * .72f, greased, 20);
            a.rod(e - Y * r * 1.6f, e + Y * r * 1.6f, r * .34f, steel, 16);
        }
        Vec3 up = normalize(cross(Y, d));
        for (float t : {.12f, .86f})
            a.rod(lerp(p, m, t), lerp(p, m, t) + up * r * 1.5f, .018f, steel, 10);
        a.pipe({lerp(p, m, .12f) + up * r * 1.45f, lerp(p, m, .3f) + up * r * 1.75f,
                lerp(p, m, .7f) + up * r * 1.75f, lerp(p, m, .86f) + up * r * 1.45f},
               .013f, seal, .08f);
    }

    void packer() {
        auto a = group("Packer blade in the hopper throat", blade);
        // Upper carriage slides down the throat, lower sweep is part way home.
        const Vec3 top{-3.62f, 0, 2.86f}, knee{-4.04f, 0, 1.86f}, tip{-3.72f, 0, 1.12f};
        auto slab = [&](Vec3 p, Vec3 q, float thick, Mat m) {
            float pitch = std::atan2(q.x - p.x, q.z - p.z);
            a.local(at((p + q) * .5f) * Mat4::rotation_y(pitch))
                .box({}, {thick, 2.2f, length(q - p)}, m, .02f);
            for (int i = 0; i < 6; i++)
                a.local(at((p + q) * .5f) * Mat4::rotation_y(pitch))
                    .box({-.5f * thick - .035f, -.95f + i * .38f, 0}, {.07f, .05f, length(q - p) * .92f}, m,
                         .01f);
        };
        slab(top, knee, .1f, green);
        slab(knee, tip, .09f, worn);
        a.rod(knee - Y * 1.08f, knee + Y * 1.08f, .075f, greased, 24);
        a.box(tip, {.05f, 2.16f, .16f}, worn, .01f);
        a.patch(
            20, 6, black,
            [&](float u, float v) { return Vec3{-3.12f, lerpf(-1.12f, 1.12f, u), lerpf(1.2f, 3.25f, v)}; },
            true);
        auto r = a.as(ram);
        for (float s : sides) {
            cylinder(r, {-3.52f, s * .86f, 3.02f}, {-4.14f, s * .86f, 1.94f}, .06f, .42f);
            // Exposed lift and sweep rams on the outer cheeks.
            cylinder(r, {-3.42f, s * 1.29f, 1.2f}, {-4.05f, s * 1.29f, 2.62f}, .058f, .38f);
            for (Vec3 e : {Vec3{-3.42f, s * 1.24f, 1.2f}, {-4.05f, s * 1.24f, 2.62f}})
                r.box(e, {.18f, .1f, .18f}, green, .025f);
            // Tailgate raise rams lie along the body cantrail.
            cylinder(r, {-1.55f, s * 1.1f, kEave + .33f}, {-3.18f, s * 1.1f, kEave + .36f}, .055f, .22f);
            r.box({-3.14f, s * 1.0f, 3.3f}, {.24f, .16f, .16f}, green, .03f);
            r.rod({-3.12f, s * .9f, 3.3f}, {-3.12f, s * 1.14f, 3.3f}, .05f, greased, 20);
            for (float z : {1.15f, 1.9f})
                r.box({-3.08f, s * 1.255f, z}, {.2f, .07f, .12f}, greased, .015f);
        }
        // Tied sacks and a flattened carton left on the trough floor.
        auto b = a.as(load);
        for (int i = 0; i < 9; i++) {
            Rng rng(seed.child("sack", i));
            float y = -.92f + i * .23f + rng.range(-.06f, .06f), x = -4.18f + rng.range(-.16f, .16f),
                  r0 = rng.range(.17f, .24f);
            float z = .7f + .5f * sq(x + 4.05f) + r0 * .84f + .15f * (i % 3 == 1),
                  lean = rng.range(-.5f, .5f), phase = rng.range(0, 40);
            b.local(at({x, y, z}) * Mat4::rotation_x(lean))
                .patch(36, 26, i % 4 == 2 ? bagWhite : bagBlack, [&](float u, float v) {
                    float g = u * kTwoPi, h = (v - .5f) * kPi, c = std::cos(h);
                    Vec3 d{std::cos(g) * c, std::sin(g) * c, std::sin(h)};
                    float neck = smoothstep(.86f, .97f, v),
                          crease = .09f * gradient_noise(d * 4 + Vec3(phase)) +
                                   .035f * std::sin(g * 11 + phase) * neck +
                                   .05f * std::abs(gradient_noise(d * 9 + Vec3(phase)));
                    float k = r0 * (1 + crease) * (1 - .1f * neck);
                    return Vec3{d.x * k * 1.15f, d.y * k, d.z * k * .82f + .16f * r0 * neck};
                });
        }
        b.local(at({-4.5f, .42f, 1.02f}) * Mat4::rotation_y(.5f) * Mat4::rotation_z(.3f))
            .box({}, {.42f, .5f, .012f}, card, .002f);
    }

    void interior() {
        auto a = group("Cab interior", cabin);
        a.box({3.75f, 0, 1.12f}, {1.7f, 1.4f, .06f}, vinyl, .01f);
        a.box({3.5f, 0, 1.22f}, {1.1f, .66f, .3f}, vinyl, .08f);
        a.box({4.4f, 0, 1.3f}, {.34f, 2.2f, .28f}, plastic, .08f);
        a.box({4.28f, .1f, 1.38f}, {.16f, .5f, .24f}, plastic, .03f);
        a.box({2.95f, 0, 1.95f}, {.05f, 2.2f, 1.5f}, vinyl, .02f);
        for (float s : sides) {
            a.box({3.85f, s * 1.1f, 1.28f}, {.9f, .08f, .32f}, plastic, .03f);
            auto q = a.local(at({3.38f, s * .74f, 1.14f}));
            q.box({.12f, 0, .24f}, {.5f, .52f, .15f}, vinyl, .05f);
            auto b = q.local(at({-.13f, 0, .28f}) * Mat4::rotation_y(-.12f));
            b.box({0, 0, .36f}, {.13f, .5f, .68f}, vinyl, .05f);
            b.box({0, 0, .78f}, {.1f, .28f, .17f}, vinyl, .04f);
            // Dual-drive controls let the crew run from the kerb.
            auto w = a.local(at({4.13f, s * .72f, 1.55f}) * Mat4::rotation_y(.5f));
            w.hoop({}, X * .22f, Y * .22f, .014f, plastic, 48);
            for (int i = 0; i < 4; i++)
                w.rod({}, {.215f * std::cos(i * kHalfPi), .215f * std::sin(i * kHalfPi), 0}, .012f, plastic,
                      8);
            w.rod({}, {0, 0, -.32f}, .035f, plastic);
        }
        a.dome({4.05f, .74f, 1.72f}, {.05f, .05f, .05f}, yellow, 1, 12);
    }

    void running() {
        auto a = group("Frame rails, tanks and exhaust", chassis);
        for (float s : sides) {
            a.box({.6f, s * .43f, .86f}, {7.4f, .09f, .27f}, frameBlack, .012f);
            a.box({(kDriveA + kDriveB) / 2, s * .55f, .66f}, {1.5f, .1f, .16f}, frameBlack, .03f);
            // Fender crowns over the tandem bogie.
            for (float x : {kDriveA, kDriveB})
                a.patch(
                    26, 2, plastic,
                    [&](float u, float v) {
                        float g = lerpf(.35f, kPi - .35f, u);
                        float r = tireSpec.radius + .075f;
                        return Vec3{x + r * std::cos(g) * 1.04f, s * lerpf(1.24f, .78f, v),
                                    std::min(.965f, tireSpec.axle + r * std::sin(g))};
                    },
                    s > 0);
            a.box({kDriveB - .68f, s * 1.0f, .42f}, {.014f, .5f, .5f}, seal, .003f);
            a.box({kFrontAxle - .78f, s * 1.03f, .4f}, {.014f, .36f, .4f}, seal, .003f);
            // Underrun guard rails.
            for (float z : {.52f, .78f})
                a.box({.12f, s * 1.17f, z}, {1.05f, .03f, .1f}, steel, .008f);
            for (float x : {-.3f, .52f})
                a.box({x, s * 1.12f, .72f}, {.05f, .06f, .46f}, frameBlack, .008f);
        }
        for (float x : {2.3f, 1.2f, 0.f, -1.8f, -2.9f})
            a.box({x, 0, .86f}, {.1f, .86f, .2f}, frameBlack, .01f);
        a.box({(kBack + kFore) / 2, 0, kLow - .02f}, {kFore - kBack, 2.36f, .05f}, frameBlack, .01f);
        // Saddle tanks: fuel on the left, hydraulic oil opposite.
        a.as(trim).box({1.55f, .95f, .67f}, {1.35f, .5f, .52f}, steel, .1f);
        for (float x : {1.15f, 1.95f})
            a.box({x, .95f, .67f}, {.06f, .52f, .54f}, seal, .1f);
        a.as(trim).rod({2.02f, 1.14f, .9f}, {2.05f, 1.19f, .97f}, .05f, steel, 20);
        a.as(hopper).box({1.6f, -.95f, .7f}, {1.0f, .5f, .5f}, green, .03f);
        a.as(trim).rod({1.6f, -1.2f, .76f}, {1.6f, -1.215f, .76f}, .06f, opal, 20);
        a.box({2.45f, .92f, .68f}, {.3f, .44f, .4f}, frameBlack, .03f);
        for (int i = 0; i < 2; i++)
            a.rod({2.28f, -.92f + i * .01f, .6f + .27f * i}, {2.72f, -.92f + i * .01f, .6f + .27f * i}, .12f,
                  frameBlack, 24);
        // Vertical stack and intake snorkel share the gap behind the cab.
        a.as(trim).pipe(
            {{2.62f, -.7f, .8f}, {2.68f, -1.0f, .95f}, {2.68f, -1.0f, 3.0f}, {2.58f, -1.0f, 3.2f}}, .06f,
            chrome, .12f, 20);
        a.as(trim).rod({2.68f, -1.0f, 1.3f}, {2.68f, -1.0f, 2.35f}, .1f, steel, 28);
        for (int i = 0; i < 12; i++)
            a.as(trim).box({2.68f, -1.105f, 1.38f + i * .08f}, {.07f, .012f, .03f}, black, .004f);
        a.as(trim).box({2.7f, .95f, 2.2f}, {.2f, .3f, 1.5f}, plastic, .05f);
        a.as(trim).box({2.7f, 1.06f, 2.86f}, {.24f, .24f, .3f}, plastic, .06f);
        a.box({3.4f, 0, .85f}, {1.9f, .84f, .4f}, black, .08f);
        a.rod({2.6f, 0, .72f}, {kDriveA, 0, tireSpec.axle + .05f}, .06f, frameBlack, 16);
        a.rod({kDriveA, 0, tireSpec.axle + .03f}, {kDriveB, 0, tireSpec.axle + .03f}, .05f, frameBlack, 16);
        for (float x : {kFrontAxle, kDriveA, kDriveB})
            a.rod({x, -.95f, tireSpec.axle}, {x, .95f, tireSpec.axle}, .075f, frameBlack, 16);
        for (float x : {kDriveA, kDriveB})
            a.dome({x, 0, tireSpec.axle}, {.27f, .22f, .22f}, frameBlack);

        Mat disc = finish("white_steel_disc", lerp(Vec3{.5f, .5f, .48f}, {.2f, .16f, .12f}, .35f * wear), .5f,
                          .42f, 0, .4f);
        Mat hub = finish("cast_hub", {.07f, .07f, .072f}, .12f, .45f, .5f);
        mount(wheel(tireSpec, false, disc, hub), tireSpec, kFrontAxle, 1.045f,
              deg_to_rad(params.get_float("wheel_turn_deg", 0)));
        auto drive = wheel(tireSpec, true, disc, hub);
        for (float x : {kDriveA, kDriveB})
            mount(drive, tireSpec, x, 1.06f);
        if (params.get_float("parking_pad", 1) > 0)
            bay(-5.3f, 5.3f, 1.9f, {{1.03f, .2f}}, {-4.3f, .2f});
        else
            asset.terrain_hint.enabled = false;
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.meshes.reserve(64); // Assemblies hold references into this list.
    asset.asset_name = "garbage_refuse_truck";
    asset.category = "vehicle.municipal";
    RefuseTruck truck{{asset, seed, env, params}};
    truck.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET(
    "garbage_refuse_truck", "vehicle.municipal",
    "Cab-over rear-loading refuse compactor with ribbed body, packer blade, hydraulics and tandem drive",
    generate)
