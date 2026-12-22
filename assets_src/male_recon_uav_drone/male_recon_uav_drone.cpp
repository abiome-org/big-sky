#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Mat = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{1, -1};
constexpr float open_end = -1e9f;
constexpr Mat hole = ~0u;

float sq(float x) { return x * x; }
float bell(float x) { return std::exp(-x * x); }
Mat4 at(Vec3 p) { return Mat4::translation(p); }

// Monotone cubic through (x, value) knots: lofts never overshoot a station.
struct Curve {
    std::vector<Vec2> k;
    std::vector<float> m;
    bool linear = false;
    Curve() = default;
    Curve(std::vector<Vec2> knots, bool straight = false) : k(std::move(knots)), m(k.size()) {
        linear = straight;
        size_t n = k.size();
        std::vector<float> d(n);
        for (size_t i = 0; i + 1 < n; i++) d[i] = (k[i + 1].y - k[i].y) / (k[i + 1].x - k[i].x);
        for (size_t i = 1; i + 1 < n; i++) {
            float h0 = k[i].x - k[i - 1].x, h1 = k[i + 1].x - k[i].x;
            float a = 2 * h1 + h0, b = h1 + 2 * h0;
            m[i] = d[i - 1] * d[i] > 0 ? (a + b) / (a / d[i - 1] + b / d[i]) : 0;
        }
        m[0] = d[0];
        m[n - 1] = d[n - 2];
    }
    float operator()(float x) const {
        if (x <= k.front().x) return k.front().y;
        if (x >= k.back().x) return k.back().y;
        size_t i = 1;
        while (k[i].x < x) i++;
        float h = k[i].x - k[i - 1].x, t = (x - k[i - 1].x) / h, s = 1 - t;
        if (linear) return lerpf(k[i - 1].y, k[i].y, t);
        return k[i - 1].y * s * s * (1 + 2 * t) + k[i].y * t * t * (3 - 2 * t) +
               h * t * s * (m[i - 1] * s - m[i] * t);
    }
};

// Signed distance to a polygon whose corners are rounded outward by `round`.
struct Outline {
    std::vector<Vec2> v;
    float round = 0;
    float operator()(float x, float y) const {
        float best = 1e9f, sign = 1;
        for (size_t i = 0, j = v.size() - 1; i < v.size(); j = i++) {
            Vec2 e = v[j] - v[i], w = Vec2{x, y} - v[i];
            Vec2 b = w - e * saturate(dot(w, e) / dot(e, e));
            best = std::min(best, dot(b, b));
            bool above = y >= v[i].y, below = y < v[j].y, turn = e.x * w.y > e.y * w.x;
            if ((above && below && turn) || (!above && !below && !turn)) sign = -sign;
        }
        return sign * std::sqrt(best) - round;
    }
};

struct Sample {
    Vec3 p, n;
    Vec2 q;      // Surface coordinates: (station, angle) on lofts, (chord fraction, span) on foils
    float s = 1; // Foils: +1 on the suction side
};
using Field = std::function<float(const Sample&)>;

// Repaints or removes the part of a skin where lo < field < hi. Triangles are
// split on the contour, so stripes, seams and window cuts stay crisp at any grid density.
struct Zone {
    Field f;
    float lo, hi;
    Mat mat;
    PartId part = 0;
    float sink = 0; // Recess below the skin, closed by a wall around the cut
    Mat wall = 0;
};

struct SkinOptions {
    bool closed = true; // Wraps in u and encloses a volume, giving the outward direction
    bool flip = false;  // Winding of open sheets
    float offset = 0;
};

struct Rig {
    Mesh& mesh;
    PartId part;
    Mat4 frame{};
    Rig local(const Mat4& xf) const { return {mesh, part, frame * xf}; }
    Rig as(PartId id) const { return {mesh, id, frame}; }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .004f) const {
        geom_ops::append_mesh(mesh, geom_ops::make_beveled_box(size * .5f, bevel, mat, part), frame * at(p));
    }
    void rod(Vec3 a, Vec3 b, float r0, float r1, Mat mat, int n = 14) const {
        auto f = Basis::from_normal(b - a);
        geom_ops::append_mesh(mesh, geom_ops::make_cylinder(r0, r1, length(b - a), n, 1, mat, part),
                              frame * Mat4::from_basis(f.tangent, f.bitangent, f.normal, a));
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 14) const { rod(a, b, r, r, mat, n); }
    // Streamlined or round member. The section's long axis follows `up`.
    void tube(std::vector<Vec3> path, float half_thick, Mat mat, float half_chord = 0, Vec3 up = Z,
              float taper = 1, int n = 16, int steps = 5) const {
        if (half_chord <= 0) half_chord = half_thick;
        std::vector<Vec2> section;
        for (int i = 0; i < n; i++) {
            float a = kTwoPi * i / n;
            section.push_back({half_thick * std::cos(a), half_chord * std::sin(a)});
        }
        std::vector<SweepKnot> knots;
        for (size_t i = 0; i < path.size(); i++)
            knots.push_back({path[i], Vec2(lerpf(1, taper, float(i) / (path.size() - 1)))});
        SweepOptions o;
        o.up = up;
        o.steps_per_span = path.size() == 2 ? 1 : steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        geom_ops::append_mesh(mesh, geom_ops::sweep_profile(section, knots, o), frame);
    }

    template <class F>
    void skin(int nu, int nv, F surface, Mat mat, const std::vector<Zone>& zones = {}, SkinOptions o = {}) const {
        const uint32_t row = nu + 1;
        std::vector<Sample> v;
        v.reserve(row * (nv + 1));
        for (int j = 0; j <= nv; j++)
            for (int i = 0; i <= nu; i++) v.push_back(surface(float(i) / nu, float(j) / nv));
        Vec3 middle{};
        for (auto& s : v) {
            middle += s.p / float(v.size());
            s.n = {};
        }
        std::vector<std::array<uint32_t, 3>> tris;
        tris.reserve(2 * nu * nv);
        float volume = 0;
        for (int j = 0; j < nv; j++)
            for (int i = 0; i < nu; i++) {
                uint32_t a = j * row + i, b = a + 1, d = a + row, c = d + 1;
                for (std::array<uint32_t, 3> t : {std::array{a, b, c}, std::array{a, c, d}}) {
                    Vec3 n = cross(v[t[1]].p - v[t[0]].p, v[t[2]].p - v[t[0]].p);
                    if (length_sq(n) < 1e-18f) continue;
                    for (auto k : t) v[k].n += n;
                    volume += dot(v[t[0]].p - middle, n);
                    tris.push_back(t);
                }
            }
        bool flip = o.closed ? volume < 0 : o.flip;
        auto merge = [&](auto index, int count) {
            Vec3 n{};
            for (int i = 0; i < count; i++) n += v[index(i)].n;
            for (int i = 0; i < count; i++) v[index(i)].n = n;
        };
        for (int j = 0; j <= nv; j++) {
            uint32_t a = j * row;
            if (length(v[a].p - v[a + nu].p) < 1e-5f && o.closed && length(v[a].p - v[a + nu / 2].p) > 1e-4f)
                merge([&](int i) { return a + i * nu; }, 2);
            if (length(v[a].p - v[a + nu / 2].p) < 1e-4f && length(v[a].p - v[a + nu / 4].p) < 1e-4f)
                merge([&](int i) { return a + i; }, row);
        }
        for (auto& s : v) {
            s.n = normalize(flip ? -s.n : s.n);
            s.p += s.n * o.offset;
        }
        if (flip)
            for (auto& t : tris) std::swap(t[1], t[2]);

        std::vector<float> value(zones.size() * v.size());
        for (size_t z = 0; z < zones.size(); z++)
            for (size_t i = 0; i < v.size(); i++) // Snap to 5 um so rounding cannot shave slivers off grid nodes
                value[z * v.size() + i] = std::round(clampf(zones[z].f(v[i]), -99, 99) * 2e5f) * 5e-6f;

        Mesh m;
        m.default_part = part;
        m.default_material = mat;
        std::vector<std::vector<uint32_t>> shared(zones.size() + 1);
        auto place = [&](const Sample& s, int tag) {
            m.positions.push_back(tag < 0 ? s.p : s.p - s.n * zones[tag].sink);
            m.normals.push_back(s.n);
            m.uvs.push_back(s.q);
            return uint32_t(m.positions.size() - 1);
        };
        auto emit = [&](uint32_t a, uint32_t b, uint32_t c, int tag) {
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(tag < 0 ? mat : zones[tag].mat);
            m.face_parts.push_back(tag < 0 || !zones[tag].part ? part : zones[tag].part);
        };
        // Weld cut vertices per material so split triangles stay watertight and compact.
        std::unordered_map<uint64_t, uint32_t> welded;
        auto weld = [&](const Sample& s, int tag) {
            uint64_t key = tag + 2;
            for (float x : {s.p.x, s.p.y, s.p.z}) key = splitmix64(key ^ uint64_t(int64_t(std::lround(x * 4e4f))));
            auto [it, fresh] = welded.try_emplace(key, 0);
            if (fresh) it->second = place(s, tag);
            return it->second;
        };
        struct Piece {
            std::vector<Vec3> b;
            int tag;
        };
        for (auto& t : tris) {
            std::vector<Piece> pieces{{{X, Y, Z}, -1}};
            auto mix = [&](Vec3 b) {
                auto &p = v[t[0]], &q = v[t[1]], &r = v[t[2]];
                Sample s;
                s.p = p.p * b.x + q.p * b.y + r.p * b.z;
                s.n = normalize(p.n * b.x + q.n * b.y + r.n * b.z);
                s.q = p.q * b.x + q.q * b.y + r.q * b.z;
                return s;
            };
            for (size_t z = 0; z < zones.size(); z++) {
                auto& zone = zones[z];
                Vec3 f{value[z * v.size() + t[0]], value[z * v.size() + t[1]], value[z * v.size() + t[2]]};
                float lo = std::min({f.x, f.y, f.z}), hi = std::max({f.x, f.y, f.z});
                if (hi <= zone.lo || lo >= zone.hi) continue;
                if (lo >= zone.lo && hi <= zone.hi) {
                    for (auto& p : pieces) p.tag = z;
                    continue;
                }
                std::vector<Piece> next;
                for (auto& piece : pieces) {
                    auto cut = [&](const std::vector<Vec3>& poly, float level, float sign) {
                        std::array<std::vector<Vec3>, 2> out;
                        std::vector<Vec3> seam;
                        for (size_t i = 0; i < poly.size(); i++) {
                            Vec3 a = poly[i], b = poly[(i + 1) % poly.size()];
                            float fa = sign * (dot(a, f) - level), fb = sign * (dot(b, f) - level);
                            out[fa >= 0].push_back(a);
                            if ((fa < 0) != (fb < 0)) {
                                Vec3 c = lerp(a, b, fa / (fa - fb));
                                out[0].push_back(c);
                                out[1].push_back(c);
                                seam.push_back(c);
                            }
                        }
                        if (seam.size() == 2 && zone.sink > 0) {
                            Sample s[]{mix(seam[0]), mix(seam[1])};
                            Vec3 n = normalize(cross(s[1].p - s[0].p, s[0].n));
                            uint32_t base = m.positions.size();
                            for (int k = 0; k < 4; k++) {
                                auto& e = s[k & 1];
                                m.positions.push_back(e.p - e.n * (k > 1 ? zone.sink : 0));
                                m.normals.push_back(n);
                                m.uvs.push_back(e.q);
                            }
                            emit(base, base + 1, base + 3, -1);
                            emit(base, base + 3, base + 2, -1);
                            for (size_t k = 1; k <= 2; k++) {
                                m.face_materials[m.face_materials.size() - k] = zone.wall;
                                if (zone.part) m.face_parts[m.face_parts.size() - k] = zone.part;
                            }
                        }
                        return out;
                    };
                    auto upper = cut(piece.b, zone.hi, 1);
                    if (upper[1].size() > 2) next.push_back({upper[1], piece.tag});
                    if (upper[0].size() < 3) continue;
                    auto lower = cut(upper[0], zone.lo, -1);
                    if (lower[1].size() > 2) next.push_back({lower[1], piece.tag});
                    if (lower[0].size() > 2) next.push_back({lower[0], int(z)});
                }
                pieces = std::move(next);
            }
            bool whole = pieces.size() == 1 && pieces[0].b.size() == 3;
            for (auto& p : pieces) {
                if (p.tag >= 0 && zones[p.tag].mat == hole) continue;
                std::vector<uint32_t> id;
                if (whole) {
                    auto& map = shared[p.tag + 1];
                    if (map.empty()) map.assign(v.size(), ~0u);
                    for (auto k : t) {
                        if (map[k] == ~0u) map[k] = place(v[k], p.tag);
                        id.push_back(map[k]);
                    }
                } else {
                    for (auto b : p.b) id.push_back(weld(mix(b), p.tag));
                }
                for (size_t k = 2; k < id.size(); k++)
                    if (id[0] != id[k - 1] && id[k - 1] != id[k] && id[0] != id[k]) emit(id[0], id[k - 1], id[k], p.tag);
            }
        }
        geom_ops::append_mesh(mesh, m, frame);
    }

    // Revolved (axial, radius) profile about local +X; increasing axial faces outward. Folds sharper than 35 degrees keep hard edges.
    // `floor` flattens the section against a plane below the axle, bulging the sidewalls.
    void lathe(const std::vector<Vec2>& profile, Mat mat, int n = 48, float floor = 1e9f) const {
        auto point = [&](Vec2 k, float u) {
            float a = u * kTwoPi;
            Vec3 p{k.x, k.y * std::sin(a), k.y * std::cos(a)};
            if (floor < 1e8f) p.x *= 1 + .09f * bell((p.z + floor) / (.3f * floor));
            p.z = std::max(p.z, -floor);
            return p;
        };
        size_t begin = 0;
        for (size_t i = 1; i < profile.size(); i++) {
            bool last = i + 1 == profile.size();
            if (!last) {
                Vec2 a = profile[i] - profile[i - 1], b = profile[i + 1] - profile[i];
                if (dot(a, b) > .82f * length(a) * length(b)) continue;
            }
            int rows = i - begin;
            Mesh m;
            m.default_part = part;
            m.default_material = mat;
            for (int j = 0; j <= rows; j++)
                for (int k = 0; k <= n; k++) {
                    size_t at_row = begin + j;
                    Vec2 e = profile[std::min(at_row + 1, i)] - profile[at_row > begin ? at_row - 1 : begin];
                    float angle = kTwoPi * k / n;
                    m.positions.push_back(point(profile[at_row], float(k) / n));
                    m.normals.push_back(
                        normalize(Vec3{-e.y, e.x * std::sin(angle), e.x * std::cos(angle)}));
                    if (j == rows || k == n) continue;
                    uint32_t a = j * (n + 1) + k, b = a + 1, f = a + n + 1, c = f + 1;
                    m.indices.insert(m.indices.end(), {a, c, b, a, f, c});
                }
            geom_ops::append_mesh(mesh, m, frame);
            begin = i;
        }
    }
};

// Fuselage, pod or nacelle: superelliptic sections along X.
struct Ring {
    float x, w, top, bottom, mid, nt, nb;
};
struct Loft {
    Curve w, top, bottom, mid, nt, nb, station;
    float length = 0;
    explicit Loft(std::vector<Ring> r) {
        std::sort(r.begin(), r.end(), [](auto& a, auto& b) { return a.x < b.x; });
        auto pick = [&](float Ring::* f) {
            std::vector<Vec2> k;
            for (auto& s : r) k.push_back({s.x, s.*f});
            return Curve(std::move(k));
        };
        w = pick(&Ring::w), top = pick(&Ring::top), bottom = pick(&Ring::bottom);
        mid = pick(&Ring::mid), nt = pick(&Ring::nt), nb = pick(&Ring::nb);
        // Rows are spaced by travel along the hull so blunt ends keep their curvature.
        std::vector<Vec2> arc{{0, r.front().x}};
        float travel = 0, x0 = r.front().x;
        for (int i = 1; i <= 2000; i++) {
            float x = lerpf(r.front().x, r.back().x, i / 2000.f);
            travel += std::hypot(x - x0, w(x) - w(x0)) + std::abs(top(x) - top(x0)) * .4f +
                      std::abs(bottom(x) - bottom(x0)) * .4f;
            arc.push_back({travel, x});
            x0 = x;
        }
        for (auto& a : arc) a.x /= travel;
        station = Curve(std::move(arc));
        length = travel;
    }
    // Angle 0 is the crown, +pi/2 the +Y flank, +-pi the keel.
    Vec3 point(float x, float a) const {
        float s = std::sin(a), c = std::cos(a), z0 = mid(x);
        float h = std::max(1e-5f, c > 0 ? top(x) - z0 : z0 - bottom(x));
        float n = lerpf(nb(x), nt(x), smoothstep(-.35f, .35f, c)), half = std::max(1e-5f, w(x));
        float r = std::pow(std::pow(std::abs(s) / half, n) + std::pow(std::abs(c) / h, n), -1 / n);
        return {x, r * s, z0 + r * c};
    }
    Sample operator()(float u, float v) const {
        float x = station(v), a = (2 * u - 1) * kPi;
        return {point(x, a), {}, {x, a}};
    }
    // Skin point on the +Y flank at a given height.
    Vec3 flank(float x, float z) const {
        float lo = 0, hi = kPi;
        for (int i = 0; i < 26; i++) {
            float a = .5f * (lo + hi);
            (point(x, a).z > z ? lo : hi) = a;
        }
        return point(x, lo);
    }
    // Flank point on either side, lifted clear of the facets for decals.
    Vec3 decal(float x, float z, float side) const {
        Vec3 p = flank(x, z), out = normalize(Vec3{0, p.y, p.z - mid(x)});
        p += out * .0035f;
        p.y *= side;
        return p;
    }
    Vec3 crown(float x, float y) const {
        float lo = 0, hi = kHalfPi;
        for (int i = 0; i < 26; i++) {
            float a = .5f * (lo + hi);
            (point(x, a).y < std::abs(y) ? lo : hi) = a;
        }
        Vec3 p = point(x, lo);
        p.y = std::copysign(p.y, y);
        return p;
    }
};

// Wing, tail or blade: NACA four digit sections stacked along local +Y, leading edge toward +X.
struct Section {
    float y, x, z, chord, thick, camber = 0, twist = 0;
};
struct Foil {
    Curve x, z, chord, thick, camber, twist;
    float root, tip, round;
    float edge = .004f; // Trailing edge thickness as a fraction of chord
    Foil(std::vector<Section> s, float round_tip, bool straight = true) : root(s.front().y), tip(s.back().y), round(round_tip) {
        auto pick = [&](float Section::* f) {
            std::vector<Vec2> k;
            for (auto& a : s) k.push_back({a.y, a.*f});
            return Curve(std::move(k), straight);
        };
        x = pick(&Section::x), z = pick(&Section::z), chord = pick(&Section::chord);
        thick = pick(&Section::thick), camber = pick(&Section::camber), twist = pick(&Section::twist);
    }
    Sample point(float c, float y, float s) const {
        float k = round > 0 ? saturate((tip - y) / round) : 1, shrink = std::sqrt(std::max(0.f, 1 - sq(1 - k)));
        float full = chord(y), t = thick(y) * (round > 0 ? std::max(.02f, shrink) : 1), m = camber(y);
        float l = full * (round > 0 ? .8f + .2f * shrink : 1);
        float yt = 5 * t *
                       (.2969f * std::sqrt(c) - .126f * c - .3516f * c * c + .2843f * c * c * c -
                        .1036f * c * c * c * c) + edge * c;
        float yc = c < .4f ? m / .16f * (.8f * c - c * c) : m / .36f * (.2f + .8f * c - c * c);
        float px = (.25f - c) * l, pz = (yc + s * yt) * l, w = twist(y);
        Vec3 p{x(y) - .25f * full + px * std::cos(w) - pz * std::sin(w), y,
               z(y) + px * std::sin(w) + pz * std::cos(w)};
        return {p, {}, {c, y}, s};
    }
    Sample operator()(float u, float v) const {
        float s = u < .5f ? 1 : -1, t = std::abs(2 * u - 1);
        float c = sq(t) * (1.6f - .6f * t); // Crowd points round the nose radius
        float y = lerpf(root, tip, v);
        if (round > 0) {
            float cap = .22f;
            y = v < 1 - cap ? lerpf(root, tip - round, v / (1 - cap))
                            : tip - round * (1 - std::sin(kHalfPi * (v - 1 + cap) / cap));
        }
        return point(c, y, s);
    }
};

// Chamfered block capitals as polylines in a .6 x 1 cell.
std::vector<std::vector<Vec2>> glyph(char c) {
    constexpr float w = .6f, k = .15f;
    std::vector<Vec2> loop{{k, 0}, {w - k, 0}, {w, k}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}};
    switch (c) {
    case '0': case 'O': return {loop};
    case '1': return {{{.12f, .82f}, {.3f, 1}, {.3f, 0}}};
    case '2': return {{{0, 1 - k}, {k, 1}, {w - k, 1}, {w, 1 - k}, {w, .62f}, {0, .1f}, {0, 0}, {w, 0}}};
    case '3': return {{{0, 1}, {w, 1}, {.28f, .58f}, {w - k, .58f}, {w, .43f}, {w, k}, {w - k, 0}, {k, 0}, {0, k}}};
    case '4': return {{{.44f, 0}, {.44f, 1}, {0, .3f}, {w, .3f}}};
    case '5': return {{{w, 1}, {0, 1}, {0, .58f}, {w - k, .58f}, {w, .43f}, {w, k}, {w - k, 0}, {0, 0}}};
    case '6': return {{{w, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, .4f}, {w - k, .55f}, {0, .55f}}};
    case '7': return {{{0, 1}, {w, 1}, {.18f, 0}}};
    case '8': return {loop, {{0, .54f}, {w, .54f}}};
    case '9': return {{{0, 0}, {w - k, 0}, {w, k}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, .6f}, {k, .45f}, {w, .45f}}};
    case 'A': return {{{0, 0}, {0, .8f}, {.18f, 1}, {.42f, 1}, {w, .8f}, {w, 0}}, {{0, .42f}, {w, .42f}}};
    case 'B': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .67f}, {w - k, .54f}, {w, .4f}, {w, k}, {w - k, 0}, {0, 0}}, {{0, .54f}, {w - k, .54f}}};
    case 'C': return {{{w, .8f}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, .2f}}};
    case 'E': return {{{w, 1}, {0, 1}, {0, 0}, {w, 0}}, {{0, .53f}, {.46f, .53f}}};
    case 'F': return {{{w, 1}, {0, 1}, {0, 0}}, {{0, .53f}, {.46f, .53f}}};
    case 'H': return {{{0, 0}, {0, 1}}, {{w, 0}, {w, 1}}, {{0, .52f}, {w, .52f}}};
    case 'I': return {{{.3f, 0}, {.3f, 1}}};
    case 'K': return {{{0, 0}, {0, 1}}, {{w, 1}, {0, .45f}}, {{.2f, .6f}, {w, 0}}};
    case 'L': return {{{0, 1}, {0, 0}, {w, 0}}};
    case 'N': return {{{0, 0}, {0, 1}, {w, 0}, {w, 1}}};
    case 'P': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .6f}, {w - k, .45f}, {0, .45f}}};
    case 'R': return {{{0, 0}, {0, 1}, {w - k, 1}, {w, 1 - k}, {w, .62f}, {w - k, .48f}, {0, .48f}}, {{.3f, .48f}, {w, 0}}};
    case 'S': return {{{w, .8f}, {w, 1 - k}, {w - k, 1}, {k, 1}, {0, 1 - k}, {0, .68f}, {k, .54f}, {w - k, .54f}, {w, .4f}, {w, k}, {w - k, 0}, {k, 0}, {0, k}, {0, .2f}}};
    case 'T': return {{{0, 1}, {w, 1}}, {{.3f, 1}, {.3f, 0}}};
    case 'U': return {{{0, 1}, {0, k}, {k, 0}, {w - k, 0}, {w, k}, {w, 1}}};
    case 'W': return {{{0, 1}, {.12f, 0}, {.3f, .6f}, {.48f, 0}, {w, 1}}};
    case 'X': return {{{0, 0}, {w, 1}}, {{0, 1}, {w, 0}}};
    default: return {};
    }
}

// Vinyl lettering draped on any surface: `drape` maps (advance, height) in metres to a skin point.
template <class F>
void lettering(const Rig& r, const std::string& text, float height, float stroke, Mat mat, F drape) {
    float advance = 0;
    for (char c : text) {
        float bearing = c == 'I' ? .22f * height : c == '1' ? .06f * height : 0;
        for (auto& line : glyph(c)) {
            bool loop = length(line.front() - line.back()) < 1e-4f;
            size_t n = line.size();
            auto mitre = [&](size_t i) {
                auto dir = [&](size_t a, size_t b) {
                    Vec2 d = line[b] - line[a];
                    return d / sierra::length(d);
                };
                Vec2 in = i ? dir(i - 1, i) : loop ? dir(n - 2, n - 1) : dir(0, 1);
                Vec2 out = i + 1 < n ? dir(i, i + 1) : loop ? dir(0, 1) : in;
                Vec2 a{-in.y, in.x}, b{-out.y, out.x}, m = a + b;
                m = m / std::max(1e-3f, sierra::length(m));
                return m * std::min(1.8f, 1 / std::max(.2f, dot(m, a)));
            };
            for (size_t i = 0; i + 1 < n; i++) {
                Vec2 m0 = mitre(i), m1 = mitre(i + 1);
                r.skin(2, 6,
                       [&](float u, float v) {
                           Vec2 k = line[i] * (1 - v) + line[i + 1] * v;
                           Vec2 m = m0 * (1 - v) + m1 * v;
                           Vec2 q = k * height + m * ((u - .5f) * stroke);
                           return Sample{drape(advance + q.x - bearing, q.y), {}, q};
                       },
                       mat, {}, {.closed = false});
            }
        }
        advance += height * (c == 'I' ? .4f : c == '1' ? .56f : .84f);
    }
}

Field band_x(Outline o) {
    return [o](const Sample& s) { return o(s.p.x, s.p.z); };
}

// Signed distance in metres to a control surface or access panel laid out in wing coordinates.
Field panel(const Foil& f, float c0, float c1, float y0, float y1, float side = 0) {
    return [=](const Sample& s) {
        float l = f.chord(s.q.y), dx = std::max(c0 - s.q.x, s.q.x - c1) * l;
        float d = std::max(dx, std::max(y0 - s.q.y, s.q.y - y1));
        return side != 0 && side != s.s ? std::max(d, .05f) : d;
    };
}

struct Airframe {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    Mat4 park; // Aircraft axes (nose +X, port +Y) to apron axes
    float wear = saturate(env.weathering), wet = saturate(env.moisture), burn = saturate(env.burn_severity);
    float age = saturate(env.age);
    PartId body = asset.register_part("Painted airframe skin", "vehicle.body");
    PartId trim = asset.register_part("Seals, seams and fittings", "vehicle.trim");
    PartId window = asset.register_part("Acrylic glazing", "vehicle.glass");
    PartId cabin = asset.register_part("Crew and cabin interior", "vehicle.interior");
    PartId lift = asset.register_part("Lifting and control surfaces", "vehicle.wing");
    PartId power = asset.register_part("Powerplant and propulsor", "vehicle.engine");
    PartId gear = asset.register_part("Landing gear", "vehicle.landing_gear");
    PartId tyre = asset.register_part("Tires", "vehicle.tire");
    PartId lamp = asset.register_part("Navigation and landing lights", "vehicle.lamp");
    PartId ground = asset.register_part("Apron pavement and markings", "ground.pavement");
    std::vector<std::pair<Vec3, Vec3>> rivets{};

    Rig group(const char* name, PartId part, bool aircraft = true) {
        if (asset.meshes.capacity() < 64) asset.meshes.reserve(64); // Rigs hold references into this array
        auto& m = asset.meshes.emplace_back();
        m.name = name;
        return {m, part, aircraft ? park : Mat4{}};
    }
    Mat finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = asset.custom_materials.get(mat_id(metal > 0 ? B::GalvanizedSteel : B::DarkInterior));
        m.name = asset.asset_name + "/" + name;
        m.micro_detail = MicroDetailType::None;
        rgb = lerp(rgb, {.021f, .018f, .016f}, .9f * burn);
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, lerpf(nir, .03f, .9f * burn));
        m.weathering_tint = lerp(rgb * .6f, {.13f, .11f, .085f}, .5f);
        m.roughness = lerpf(rough, .9f, burn);
        m.roughness_variation = .05f;
        m.moisture_darkening = .1f;
        m.metallic = metal * (1 - burn);
        m.anisotropy = 0;
        m.coat_weight = coat * (1 - burn);
        m.coat_roughness = .09f;
        m.thermal_emissivity = metal > .5f ? .3f : .91f;
        return asset.custom_materials.register_material(m);
    }
    // Two-part polyurethane topcoat: chalks and dulls with exposure.
    Mat enamel(const char* name, Vec3 rgb, float nir, float gloss = 1) {
        float chalk = .5f * wear + .3f * age;
        Vec3 faded = lerp(rgb, Vec3(luminance(rgb)) * .9f + Vec3(.02f), .16f * chalk);
        Mat id = finish(name, faded, nir, lerpf(.62f, .3f, gloss) + .1f * chalk - .05f * wet, 0,
                        gloss * (.85f - .35f * chalk));
        auto m = asset.custom_materials.get(id);
        m.coat_roughness = .06f + .12f * chalk;
        m.weathering_tint = lerp(rgb * .5f, {.12f, .095f, .066f}, .62f);
        asset.custom_materials.set_material(m);
        return id;
    }
    Mat acrylic(const char* name, Vec3 tint) {
        auto m = asset.custom_materials.get(mat_id(B::ArchitecturalGlass));
        m.name = asset.asset_name + "/" + name;
        m.ior = 1.49f;
        m.transmittance = Spectrum12::from_rgb_and_nir(tint * (1 - .8f * burn), .9f * tint.y);
        m.density_kg_m3 = 1190;
        return asset.custom_materials.register_material(m);
    }
    Mat marking(const char* name, Vec3 rgb, float nir) { // The shader scuffs these named binders
        auto m = asset.custom_materials.get(mat_id(B::AsphaltWeathered));
        m.name = name;
        m.micro_detail = MicroDetailType::None;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.weathering_tint = {.075f, .07f, .062f};
        m.roughness = .72f;
        return asset.custom_materials.register_material(m);
    }

    Mat black = finish("cavity_black", {.006f, .006f, .006f}, .012f, .93f);
    Mat seam = finish("panel_gap", {.028f, .027f, .025f}, .04f, .8f);
    Mat rubber = finish("tire_rubber", {.021f, .02f, .019f}, .036f, .82f);
    Mat seal = finish("window_seal", {.03f, .03f, .031f}, .04f, .55f);
    Mat steel = finish("zinc_steel", {.34f, .345f, .35f}, .38f, .38f, .85f);
    Mat alloy = finish("machined_aluminum", {.6f, .61f, .62f}, .66f, .24f, .95f);
    Mat chrome = finish("oleo_chrome", {.62f, .63f, .65f}, .66f, .1f, .98f);
    Mat exhaust = finish("heat_tinted_exhaust", {.12f, .09f, .068f}, .16f, .52f, .7f);
    Mat red_lens = finish("red_nav_lens", {.42f, .008f, .007f}, .34f, .12f, 0, .9f);
    Mat green_lens = finish("green_nav_lens", {.008f, .23f, .07f}, .1f, .12f, 0, .9f);
    Mat clear_lens = finish("clear_lens", {.55f, .57f, .58f}, .58f, .1f, .5f, .9f);

    std::string registration(const char* suffixes) {
        Rng rng(seed.child("registration"));
        std::string s = "N";
        s += char('1' + rng.range_int(0, 8));
        s += char('0' + rng.range_int(0, 9));
        s += char('0' + rng.range_int(0, 9));
        std::string letters = suffixes;
        s += letters[rng.range_int(0, int(letters.size()) - 1)];
        s += letters[rng.range_int(0, int(letters.size()) - 1)];
        return params.get_string("registration", s);
    }

    // Tire, split rim, disc brake. The axle is aircraft Y; `out` is the exposed hub side.
    void wheel(Rig r, Vec3 hub, float radius, float width, float rim, float out, Mat hubs) {
        auto w = r.local(at(hub) * Mat4::rotation_z(out > 0 ? kHalfPi : -kHalfPi));
        float h = width * .5f, load = hub.z;
        std::vector<Vec2> tire{{-.7f * h, rim}, {-.86f * h, rim + .1f * (radius - rim)}};
        for (int i = 0; i <= 6; i++) {
            float a = kPi * (.04f + .30f * i / 6.f);
            tire.push_back({-h * std::cos(a) * 1.02f, lerpf(rim, radius, .42f + .56f * std::sin(a))});
        }
        for (float g : {-.34f, -.12f, .12f, .34f}) { // Ribbed aviation tread
            float c = radius - .02f * radius * sq(g / .5f);
            tire.push_back({(g - .035f) * h, c});
            tire.push_back({(g - .03f) * h, c - .03f * radius});
            tire.push_back({(g + .03f) * h, c - .03f * radius});
            tire.push_back({(g + .035f) * h, c});
        }
        for (int i = 6; i >= 0; i--) {
            float a = kPi * (.04f + .30f * i / 6.f);
            tire.push_back({h * std::cos(a) * 1.02f, lerpf(rim, radius, .42f + .56f * std::sin(a))});
        }
        tire.push_back({.86f * h, rim + .1f * (radius - rim)});
        tire.push_back({.7f * h, rim});
        w.as(tyre).lathe(tire, rubber, 72, load);
        w.lathe({{-.72f * h, rim}, {.5f * h, rim * .98f}, {.74f * h, rim * 1.05f}, {.76f * h, rim * .98f},
                 {.66f * h, rim * .9f}, {.3f * h, rim * .8f}, {.36f * h, rim * .42f}, {.62f * h, rim * .36f},
                 {.7f * h, rim * .3f}, {.72f * h, 0}},
                hubs, 40);
        w.lathe({{-.75f * h, 0}, {-.74f * h, rim * .82f}, {-.62f * h, rim * .84f}, {-.6f * h, 0}}, steel, 40);
        for (int i = 0; i < 6; i++) {
            float a = kTwoPi * i / 6 + .3f;
            Vec3 p{.3f * h, rim * .6f * std::sin(a), rim * .6f * std::cos(a)};
            w.rod(p, p + X * (.12f * h), rim * .055f, steel, 6);
        }
    }

    // Blades sweep about aircraft +X. Pitch runs from coarse at the shank to fine at the tip.
    void propeller(Rig r, Vec3 hub, float radius, int blades, float phase, float chord, Mat face, Mat back, Mat tip,
                   float hand = 1) {
        float k = radius;
        Foil blade({{.07f * k, .012f * k, 0, .05f * k, .6f, 0, 1.0f},
                    {.16f * k, .015f * k, 0, .62f * chord, .3f, .02f, .88f},
                    {.34f * k, .02f * k, 0, .97f * chord, .15f, .04f, .62f},
                    {.6f * k, .02f * k, 0, chord, .1f, .045f, .42f},
                    {.85f * k, .012f * k, 0, .84f * chord, .075f, .04f, .32f},
                    {k, 0, 0, .56f * chord, .06f, .03f, .27f}},
                   .05f * k, false);
        std::vector<Zone> paint{{[](const Sample& s) { return -s.s; }, 0, 2, back}};
        paint.push_back({[=](const Sample& s) { return k - s.q.y; }, open_end, .1f * k, tip});
        paint.push_back({[=](const Sample& s) { // Abrasion-polished leading edge
                             return s.q.x - .035f - .03f * gradient_noise(s.p * 31);
                         },
                         open_end, 0, alloy});
        for (int i = 0; i < blades; i++) {
            float a = phase + kTwoPi * i / blades;
            Vec3 radial{0, std::cos(a), std::sin(a)}, tangent = cross(radial, X) * -hand;
            r.local(Mat4::from_basis(tangent, radial, X, hub)).skin(44, 52, blade, face, paint);
        }
    }

    // Pavement patch under and around the aircraft with inlaid markings.
    void apron(Mat surface, float margin, std::vector<Zone> marks, const char* name, float slab = 0,
               B shoulder = B::AsphaltWeathered) {
        AABB box;
        for (auto& m : asset.meshes) box.expand(geom_ops::compute_mesh_bounds(m));
        for (auto& g : asset.instances)
            for (auto& m : asset.prototypes[g.prototype_index].meshes)
                for (auto& xf : g.transforms) box.expand(geom_ops::compute_mesh_bounds(m).transformed(xf));
        Vec3 lo = box.min - Vec3(margin), hi = box.max + Vec3(margin);
        Mat4 inv = park.inverse_affine();
        for (auto& m : marks) {
            Field f = m.f;
            m.f = [f, inv](const Sample& s) { // Markings are laid out in aircraft axes
                Sample q = s;
                q.p = inv.transform_point(s.p);
                return f(q);
            };
        }
        if (slab > 0) { // Sawn joints divide the pour into whole panels, running under the paint
            Mat sealant = finish("joint_sealant", {.035f, .034f, .032f}, .05f, .75f);
            for (int axis : {0, 1}) {
                float span = hi[axis] - lo[axis];
                int n = std::lround(span / slab);
                for (int i = 1; i < n; i++) {
                    float at = lo[axis] + span * i / n;
                    marks.insert(marks.begin(), {[=](const Sample& s) { return s.p[axis] - at; }, -.0075f, .0075f, sealant, ground});
                }
            }
        }
        float cell = std::max(.075f, max_component(hi - lo) / 170);
        int nx = std::ceil((hi.x - lo.x) / cell), ny = std::ceil((hi.y - lo.y) / cell);
        auto a = group(name, ground, false);
        a.skin(nx, ny,
               [&](float u, float v) {
                   Vec3 p{lerpf(lo.x, hi.x, u), lerpf(lo.y, hi.y, v), 0};
                   return Sample{p, {}, {p.x, 0}};
               },
               surface, marks, {.closed = false});
        litter(lo, hi);
        CutoutVolume pad;
        pad.center = {.5f * (lo.x + hi.x), .5f * (lo.y + hi.y), 0};
        pad.half_extents = {.5f * (hi.x - lo.x) + 9, .5f * (hi.y - lo.y) + 9, .3f};
        pad.target_z = -.008f;
        pad.blend_width = 5;
        pad.surface_material = mat_id(shoulder);
        asset.cutouts.push_back(pad);
        auto& hint = asset.terrain_hint;
        hint.ground_material = mat_id(B::MossLichen);
        hint.accent_material = mat_id(shoulder);
        hint.accent_radius = 0;
        hint.slope_deg = 0;
        hint.relief_amplitude = .12f;
        hint.scatter_grass = false;
        hint.patch_radius = std::max(28.f, .5f * max_component(box.extent()) + 16);
    }

    // Windthrown and autumn leaf litter lying on the pavement.
    void litter(Vec3 lo, Vec3 hi) {
        float fall = bell((env.season - .78f) / .11f) * (1 - saturate(env.snow_load));
        int count = int((hi.x - lo.x) * (hi.y - lo.y) * (1.1f * fall + 2.4f * saturate(env.wind_damage)));
        if (count < 8) return;
        Prototype leaf;
        leaf.name = "Fallen leaf";
        Rig r{leaf.meshes.emplace_back(), ground};
        r.skin(2, 6,
               [](float u, float v) {
                   float w = .024f * std::pow(std::sin(kPi * (.04f + .93f * v)), .8f), y = 2 * u - 1;
                   return Sample{{.075f * (v - .5f), w * y, .003f + .008f * std::abs(y) + .006f * sq(2 * v - 1)}, {}, {}};
               },
               finish("dry_leaf", {.16f, .082f, .026f}, .4f, .8f), {}, {.closed = false, .flip = true});
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(leaf));
        for (int i = 0; i < count; i++) {
            Rng rng(seed.child("leaf", i));
            float x = rng.range(lo.x, hi.x), y = rng.range(lo.y, hi.y), yaw = rng.range(0, kTwoPi), size = rng.range(.6f, 1.3f);
            InstanceState st;
            st.tint_scale = Vec3(rng.range(.55f, 1.35f));
            g.add(at({x, y, .001f}) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
        }
        asset.instances.push_back(std::move(g));
    }

    void chock(Rig r, Vec3 p, float yaw, Mat paint) {
        auto c = r.local(at(p) * Mat4::rotation_z(yaw));
        for (float s : sides)
            c.tube({{s * .17f, -.14f, .045f}, {s * .17f, .14f, .045f}}, .058f, paint, .05f, Z, 1, 3);
        c.tube({{-.17f, .12f, .03f}, {0, .17f, .012f}, {.17f, .12f, .03f}}, .006f, seal);
    }

    void rivet(const std::vector<Vec3>& path, Vec3 out, float pitch) {
        for (size_t i = 1; i < path.size(); i++) {
            float l = length(path[i] - path[i - 1]);
            int n = std::max(1, int(l / pitch));
            for (int k = 0; k < n; k++) rivets.push_back({lerp(path[i - 1], path[i], float(k) / n), out});
        }
    }

    // `soil(p, n, attrs)` receives aircraft-frame positions.
    template <class F> void finalize(double mass, Mat rivet_mat, F soil) {
        if (!rivets.empty()) {
            Prototype head;
            head.name = "Brazier rivet head";
            Mesh& m = head.meshes.emplace_back();
            Rig{m, body, Mat4::rotation_y(-kHalfPi)}.lathe({{0, .0032f}, {.0006f, .0027f}, {.0011f, 0}}, rivet_mat, 7);
            InstanceGroup g;
            g.prototype_index = asset.add_prototype(std::move(head));
            for (auto& [p, n] : rivets) {
                auto b = Basis::from_normal(n);
                g.add(park * Mat4::from_basis(b.tangent, b.bitangent, b.normal, p));
            }
            asset.instances.push_back(std::move(g));
        }
        Mat4 inv = park.inverse_affine();
        geom_ops::populate_surface_attrs(asset, {.compute_curvature = false, .ao_samples = 16});
        Vec3 shift = Rng(seed.child("grime")).unit_sphere() * 23;
        for (auto& m : asset.meshes)
            for (size_t i = 0; i < m.positions.size(); i++) {
                Vec3 p = inv.transform_point(m.positions[i]), n = inv.transform_vector(m.normals[i]);
                auto& t = m.attrs[i];
                float blotch = gradient_noise(p * 1.7f + shift) + .5f * gradient_noise(p * 9 + shift);
                if (m.positions[i].z < .001f && n.z > .9f) {
                    t.color_jitter = .42f * blotch + .55f * gradient_noise(p * 23) + .35f * gradient_noise(p * 6.3f + shift);
                    t.sky_exposure = 1; // Swept pavement: no moss in the aircraft's own shade
                    t.ao = std::max(t.ao, .8f);
                    t.height_above_ground = 1; // Drained pavement stays free of the damp-soil wicking term
                } else {
                    t.color_jitter = .18f * blotch * (.4f + wear);
                    t.wear = wear * .12f * saturate(.6f + blotch);
                    t.height_above_ground = std::max(t.height_above_ground, .45f);
                }
                soil(p, n, t);
                t.wear = saturate(t.wear);
                t.color_jitter = clampf(t.color_jitter, -1, 1);
            }
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit(), m.normals.shrink_to_fit(), m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit(), m.attrs.shrink_to_fit(), m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit(), m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

// Stations in metres aft of the radome tip; the datum sits at the wing quarter chord.
constexpr float datum = 5.15f;
float fs(float station) { return datum - station; }

struct ReconDrone : Airframe {
    bool dark_scheme = params.get_string("livery", "light_grey") == "dark_grey";
    Vec3 grey_rgb = dark_scheme ? Vec3{.13f, .14f, .152f} : Vec3{.33f, .35f, .365f};
    Mat grey = enamel("aerospace_matte_grey", grey_rgb, dark_scheme ? .17f : .39f, .12f);
    Mat composite = enamel("composite_radome_grey", grey_rgb * .94f, dark_scheme ? .15f : .33f, .08f);
    Mat tone = enamel("walkway_grey", grey_rgb * .5f, .19f, .05f);
    Mat stencil = finish("stencil_grey", {.075f, .08f, .086f}, .1f, .7f);
    Mat warn = finish("warning_red", {.27f, .016f, .012f}, .33f, .6f);
    Mat boot = finish("anti_ice_edge", {.19f, .195f, .2f}, .22f, .42f, .4f);
    Mat dark = finish("graphite_equipment", {.045f, .047f, .05f}, .065f, .5f);
    Mat gear_white = enamel("gear_white", {.6f, .6f, .585f}, .63f, .6f);
    Mat optic = finish("germanium_window", {.05f, .028f, .04f}, .03f, .05f, .55f, 1);
    Mat lens = finish("coated_optic", {.009f, .012f, .03f}, .02f, .04f, .2f, 1);
    Mat blade_skin = finish("prop_composite", {.024f, .025f, .026f}, .034f, .5f, 0, .2f);
    Mat blade_tip = finish("prop_tip_yellow", {.5f, .27f, .018f}, .53f, .5f);
    Mat spinner = enamel("spinner_grey", grey_rgb * .8f, .3f, .4f);
    Mat soot = finish("sooted_exhaust", {.05f, .042f, .036f}, .08f, .6f, .6f);
    Mat hubs = finish("wheel_enamel", {.5f, .5f, .48f}, .54f, .45f, 0, .2f);

    Loft hull{{
        {fs(0), .001f, 1.665f, 1.655f, 1.66f, 2, 2},
        {fs(.025f), .115f, 1.79f, 1.55f, 1.66f, 2, 2},
        {fs(.12f), .245f, 1.94f, 1.435f, 1.66f, 2, 2},
        {fs(.4f), .41f, 2.15f, 1.315f, 1.67f, 2, 2.1f},
        {fs(.85f), .515f, 2.305f, 1.265f, 1.68f, 2, 2.3f},
        {fs(1.4f), .555f, 2.365f, 1.255f, 1.68f, 2, 2.6f},
        {fs(2.0f), .54f, 2.33f, 1.26f, 1.67f, 2, 2.8f},
        {fs(2.7f), .485f, 2.2f, 1.27f, 1.65f, 2.1f, 3},
        {fs(3.4f), .445f, 2.09f, 1.28f, 1.64f, 2.3f, 3.1f},
        {fs(4.4f), .435f, 2.05f, 1.285f, 1.64f, 2.5f, 3.2f},
        {fs(6.2f), .435f, 2.05f, 1.29f, 1.64f, 2.5f, 3.2f},
        {fs(7.6f), .425f, 2.05f, 1.32f, 1.66f, 2.4f, 2.8f},
        {fs(8.8f), .4f, 2.05f, 1.38f, 1.7f, 2.2f, 2.4f},
        {fs(9.6f), .335f, 2.0f, 1.45f, 1.71f, 2, 2.1f},
        {fs(10.15f), .235f, 1.93f, 1.51f, 1.71f, 2, 2},
        {fs(10.2f), .215f, 1.92f, 1.52f, 1.71f, 2, 2},
        {fs(10.21f), .002f, 1.72f, 1.71f, 1.715f, 2, 2},
    }};
    static constexpr float semi = 10, wing_z = 1.86f;
    Foil wing{{{0, fs(4.72f), wing_z, 1.34f, .165f, .035f, .035f},
               {1.2f, fs(4.78f), wing_z + .03f, 1.2f, .165f, .035f, .035f},
               {6.6f, fs(5.02f), wing_z + .2f, .76f, .15f, .035f, .015f},
               {semi, fs(5.22f), wing_z + .34f, .44f, .13f, .03f, -.01f}},
              .09f};

    Outline poly(std::vector<Vec2> v, float round) const {
        for (auto& p : v) p.x = fs(p.x);
        return {v, round};
    }

    void fuselage() {
        auto r = group("Composite fuselage and satcom radome", body);
        std::vector<Zone> z;
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        Field dome = [](const Sample& s) { return fs(2.62f) - s.p.x + 1.3f * std::max(0.f, 1.72f - s.p.z); };
        z.push_back({dome, open_end, 0, composite});
        line(dome, .003f);
        line([](const Sample& s) { return s.p.x < fs(2.9f) ? s.p.z - 1.63f : .1f; }, .0022f);
        for (float st : {.42f, 3.35f, 4.4f, 6.35f, 7.5f, 8.7f, 9.55f}) line([st](const Sample& s) { return s.p.x - fs(st); }, .0022f);
        // Avionics bay and engine access doors
        for (auto& o : {poly({{2.95f, 1.42f}, {2.95f, 1.58f}, {3.75f, 1.58f}, {3.75f, 1.42f}}, .03f), poly({{6.6f, 1.68f}, {6.6f, 1.92f}, {7.35f, 1.92f}, {7.35f, 1.68f}}, .03f),
                        poly({{7.7f, 1.55f}, {7.7f, 1.88f}, {8.6f, 1.88f}, {8.6f, 1.55f}}, .03f), poly({{3.6f, 1.74f}, {3.6f, 1.9f}, {4.2f, 1.9f}, {4.2f, 1.74f}}, .03f)})
            line(band_x(o), .0028f);
        for (int i = 0; i < 6; i++) // Oil cooler gills
            z.push_back({[i](const Sample& s) {
                             return std::max(std::abs(s.p.x - fs(8.85f + .07f * i)) - .018f, std::abs(s.p.z - 1.68f) - .1f);
                         }, open_end, 0, black, power, .016f, grey});
        z.push_back({[](const Sample& s) { return std::max({std::abs(s.p.y) - .13f, std::abs(s.p.x - fs(2.25f)) - .52f, s.p.z - 1.5f}); },
                     open_end, 0, black, gear, .1f, gear_white}); // Nose gear bay
        r.skin(152, 400, hull, grey, z);

        // Nose sensors: forward camera window and air-data boom
        auto t = r.as(trim);
        t.box({fs(.2f), 0, 1.4f}, {.1f, .11f, .07f}, dark, .02f);
        t.rod({fs(.17f), 0, 1.395f}, {fs(.142f), 0, 1.385f}, .03f, lens, 24);
        for (float s : sides) {
            t.tube({{fs(.5f), s * .4f, 1.52f}, {fs(.44f), s * .52f, 1.5f}, {fs(.2f), s * .53f, 1.5f}}, .009f, alloy);
            t.rod({fs(3.15f), s * .458f, 1.72f}, {fs(3.15f), s * .47f, 1.72f}, .032f, steel, 20);
        }
        // Dorsal engine inlet with a splitter lip, ventral cooling scoop
        Loft scoop({{fs(6.75f), .13f, 2.2f, 1.98f, 2.07f, 2.4f, 3}, {fs(6.85f), .165f, 2.255f, 1.97f, 2.07f, 2.5f, 3}, {fs(7.2f), .19f, 2.27f, 1.95f, 2.07f, 2.4f, 3},
                    {fs(8.2f), .2f, 2.21f, 1.93f, 2.04f, 2.2f, 3}, {fs(9.2f), .15f, 2.07f, 1.9f, 1.98f, 2, 2.4f}, {fs(9.6f), .01f, 1.98f, 1.94f, 1.96f, 2, 2}});
        auto e = r.as(power);
        e.skin(56, 90, scoop, grey);
        e.skin(56, 14, [&](float u, float v) {
            Vec3 p = scoop.point(fs(6.75f), (2 * u - 1) * kPi), c{fs(6.75f), 0, 2.09f};
            Vec3 q = lerp(p, c, .1f * v);
            q.x = fs(6.75f) - .3f * v + .012f * std::sin(kPi * v);
            return Sample{q, {}, {}};
        }, tone, {}, {.closed = false});
        e.box({fs(7.0f), 0, 2.09f}, {.01f, .28f, .2f}, black, 0);
        for (float s : sides) { // Turboprop exhaust stubs
            Vec3 a{fs(9.25f), s * .29f, 1.86f}, b{fs(9.42f), s * .4f, 1.9f}, c{fs(9.66f), s * .47f, 1.915f};
            e.tube({a, b, c}, .072f, exhaust, .058f, Z, 1, 26, 10);
            Vec3 d = normalize(c - b);
            e.rod(c, c + d * .004f, .055f, soot, 24);
        }

        // Low-visibility serial and stencils
        std::string n = params.get_string("registration", "UX 0" + std::to_string(100 + int(Rng(seed.child("serial")).range_int(0, 899))));
        for (float s : sides) {
            lettering(r, n, .17f, .026f, stencil, [&](float a, float h) {
                float x = s > 0 ? fs(6.6f) - a : fs(6.6f + n.size() * .143f) + a;
                return hull.decal(x, 1.42f + h, s);
            });
            for (float st : {3.0f, 4.05f, 6.7f, 8.2f})
                for (int i = 0; i < 3; i++) {
                    Vec3 p = hull.decal(fs(st), 1.955f - .022f * i - (st < 4 ? .3f : 0), s);
                    t.box(p, {.13f - .03f * i, .0015f, .007f}, i ? stencil : warn, 0);
                }
        }
        for (float st : {3.38f, 4.43f, 6.38f, 7.53f, 8.73f})
            for (float s : sides) {
                std::vector<Vec3> row;
                for (int i = 0; i <= 9; i++) row.push_back(hull.point(fs(st), s * (.3f + .26f * i)));
                rivet(row, Y * s, .055f);
            }
        t.tube({{fs(3.9f), 0, 2.05f}, {fs(4.05f), 0, 2.32f}}, .007f, grey, .05f, X, .6f); // Blade antennas
        t.tube({{fs(3.7f), .12f, 1.29f}, {fs(3.82f), .12f, 1.07f}}, .007f, grey, .05f, X, .6f);
        t.tube({{fs(6.9f), -.1f, 1.31f}, {fs(7.02f), -.1f, 1.09f}}, .007f, grey, .05f, X, .6f);
        t.rod({fs(5.9f), 0, 2.04f}, {fs(5.9f), 0, 2.075f}, .075f, .06f, grey, 24);
        r.as(lamp).rod({fs(6.2f), 0, 2.04f}, {fs(6.2f), 0, 2.1f}, .035f, .022f, red_lens, 16);
    }

    void turret() {
        auto r = group("Gimballed EO/IR turret", trim);
        Vec3 c{fs(1.02f), 0, 1.03f};
        const float R = .265f;
        auto mount = r.local(at({c.x, 0, 1.33f}) * Mat4::rotation_y(kHalfPi)); // Local +X points down
        mount.lathe({{-.06f, .2f}, {.0f, .27f}, {.07f, .275f}, {.1f, .25f}, {.12f, .25f}}, grey, 56);
        float yaw = deg_to_rad(params.get_float("turret_yaw_deg", 24)), pitch = deg_to_rad(14);
        auto yoke = r.local(at(c) * Mat4::rotation_z(yaw));
        for (float s : sides) { // Azimuth yoke cheeks
            yoke.skin(36, 26, [&](float u, float v) {
                float a = u * kTwoPi, q = v < .8f ? v / .8f : 1, d = v < .8f ? 0 : (v - .8f) * 5;
                Vec3 p{.2f * q * std::cos(a), 0, .16f * q * std::sin(a) + (std::sin(a) > 0 ? .1f * q * std::sin(a) : 0)};
                return Sample{{p.x, s * (R + .035f - .012f * sq(q) - .06f * d), p.z}, {}, {}};
            }, grey, {}, {.closed = false, .flip = s > 0});
        }
        auto ball = yoke.local(Mat4::rotation_y(pitch));
        auto window = [](float y, float z, float ry, float rz, bool round) {
            return Field([=](const Sample& s) {
                if (s.p.x < 0) return .2f;
                float dy = s.p.y - y, dz = s.p.z - z;
                return round ? std::hypot(dy, dz) - ry : std::max(std::abs(dy) - ry, std::abs(dz) - rz);
            });
        };
        std::vector<Zone> z;
        auto opt = [&](Field f, Mat m) {
            z.push_back({f, 0, .011f, dark});
            z.push_back({f, open_end, 0, m, lamp, .012f, dark});
        };
        opt(window(.075f, .045f, .082f, 0, true), optic);
        opt(window(-.095f, .075f, .058f, 0, true), lens);
        opt(window(-.09f, -.06f, .05f, .036f, false), lens);
        opt(window(.07f, -.115f, .04f, 0, true), optic);
        z.push_back({[](const Sample& s) { return std::abs(s.p.y) - .168f; }, -.003f, .003f, seam});
        ball.skin(110, 70, [&](float u, float v) {
            float a = u * kTwoPi, b = kPi * (v - .5f);
            return Sample{Vec3{std::cos(a) * std::cos(b), std::sin(a) * std::cos(b), std::sin(b)} * R, {}, {}};
        }, grey, z);
        for (int i = 0; i < 16; i++) {
            float a = kTwoPi * i / 16;
            r.rod({c.x + .262f * std::cos(a), .262f * std::sin(a), 1.262f}, {c.x + .262f * std::cos(a), .262f * std::sin(a), 1.256f}, .009f, steel, 8);
        }
    }

    void wings() {
        auto r = group("High aspect ratio wing", lift);
        std::vector<Zone> z;
        auto seamline = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        z.push_back({[](const Sample& s) { return s.q.y > .8f ? s.q.x - (s.s > 0 ? .035f : .05f) : .1f; }, open_end, 0, boot});
        seamline(panel(wing, .77f, 2, .62f, 3.1f), .0045f);
        seamline(panel(wing, .77f, 2, 3.13f, 5.75f), .0045f);
        seamline(panel(wing, .77f, 2, 5.78f, 9.55f), .0045f);
        seamline(panel(wing, .77f, 2, 7.6f, 7.61f), .003f);
        for (float c : {.18f, .56f}) seamline([this, c](const Sample& s) { return (s.q.x - c) * wing.chord(s.q.y); }, .0013f);
        for (float y : {1.2f, 2.4f, 3.6f, 4.9f, 6.6f, 8.2f, 9.7f}) seamline([y](const Sample& s) { return s.q.y - y; }, .0018f);
        z.push_back({[this](const Sample& s) { // No-step band ahead of the flap hinge
                         return s.s < 0 || s.q.y > 5.7f || s.q.y < .7f ? .1f : std::abs((s.q.x - .735f) * wing.chord(s.q.y)) - .007f;
                     }, open_end, 0, stencil});
        auto disc = [this](float c, float y, float radius, float side) {
            return Field([=, this](const Sample& s) {
                return s.s != side ? .1f : std::hypot((s.q.x - c) * wing.chord(s.q.y), s.q.y - y) - radius;
            });
        };
        z.push_back({disc(.36f, 1.75f, .05f, 1), open_end, 0, alloy, trim});
        z.push_back({disc(.36f, 1.75f, .066f, 1), 0, .012f, warn});
        for (float y : {2.0f, 3.0f, 4.2f, 5.6f, 7.4f}) seamline(disc(.38f, y, .062f, -1), .002f);
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            a.skin(76, 360, wing, grey, z);
            // Smooth root fillet over the wing-body joint
            a.skin(10, 50, [&](float u, float v) {
                float c = lerpf(.015f, 1, v), width = .035f + .05f * std::sin(kPi * v);
                Vec3 w = wing.point(c, .43f + width, 1).p, h = hull.flank(w.x, std::min(w.z + width, hull.top(w.x) - .03f));
                Vec3 knee{w.x, h.y, w.z};
                return Sample{h * sq(1 - u) + knee * (2 * u * (1 - u)) + w * sq(u) - Z * .002f, {}, {}};
            }, grey, {}, {.closed = false, .flip = true});
            for (float y : {1.95f, 3.3f, 5.1f}) { // Empty stores pylons
                Vec3 p = wing.point(.35f, y, -1).p;
                Foil pylon({{0, .34f, 0, .78f, .1f}, {.24f, .24f, 0, .66f, .11f}}, 0);
                a.local(at(p + Vec3{.0f, 0, .05f}) * Mat4::from_basis(X, -Z, Y, {})).skin(40, 10, pylon, grey);
                a.box({p.x - .06f, y, p.z - .19f}, {.62f, .062f, .028f}, tone, .008f);
                for (float d : sides) a.as(trim).box({p.x - .06f + d * .16f, y, p.z - .21f}, {.06f, .04f, .03f}, steel, .006f);
            }
            for (float y : {.95f, 2.75f, 3.45f, 5.4f, 6.2f, 9.1f}) { // Hinge fairings
                Vec3 p = wing.point(.76f, y, -1).p;
                a.tube({p + X * .13f + Z * .012f, p - Z * .012f, p - X * .14f + Z * .006f}, .014f, grey, .024f, Z, .5f, 12);
            }
            for (float y : {7.8f, 8.6f, 9.4f}) {
                Vec3 e = wing.point(1, y, 1).p;
                a.as(trim).rod(e, e + Vec3{-.12f, 0, -.003f}, .002f, black, 5);
            }
            Vec3 tip = wing.point(.22f, semi - .05f, 1).p;
            a.as(lamp).skin(20, 12, [&](float u, float v) {
                float t = u * kTwoPi, b = kPi * (v - .5f);
                return Sample{tip + Vec3{.075f * std::sin(b), .045f * std::cos(b) * std::cos(t), .022f * std::cos(b) * std::sin(t) - .012f}, {}, {}};
            }, s > 0 ? red_lens : green_lens);
        }
    }

    void tail() {
        auto r = group("V-tail and ventral fin", lift);
        Foil plane({{0, .15f, 0, 1.12f, .11f}, {.3f, .02f, 0, .98f, .11f}, {2.35f, -.36f, 0, .5f, .095f}}, .06f);
        std::vector<Zone> z{{[](const Sample& s) { return s.q.y > .3f ? s.q.x - .045f : .1f; }, open_end, 0, boot},
                            {panel(plane, .64f, 2, .42f, 2.22f), -.0042f, .0042f, seam, trim},
                            {[](const Sample& s) { return s.q.y; }, 1.36f, 1.364f, seam, trim},
                            {[](const Sample& s) { return s.q.y; }, 1.98f, 2.12f, tone}};
        const float cant = deg_to_rad(42);
        for (float s : sides) {
            auto a = r.local(at({fs(9.02f), s * .16f, 1.9f}) * Mat4::from_basis(X, {0, s * std::cos(cant), std::sin(cant)}, {0, -s * std::sin(cant), std::cos(cant)}, {}));
            a.skin(68, 110, plane, grey, z);
            r.skin(14, 30, [&](float u, float v) { // Root fairing cuff
                float x = lerpf(fs(8.75f), fs(10.05f), v), a = (u - .5f) * kPi, w = .075f * std::pow(std::sin(kPi * std::min(1.f, v * .86f + .07f)), .7f);
                Vec3 c = Vec3{x, s * .27f, 1.955f};
                Vec3 out{0, s * std::cos(cant), std::sin(cant)}, side{0, -s * std::sin(cant), std::cos(cant)};
                return Sample{c + out * (.14f * std::cos(a) * w / .075f - .05f) + side * (w * 1.2f * std::sin(a)), {}, {}};
            }, grey, {}, {.closed = false, .flip = s > 0});
        }
        Foil ventral({{0, .1f, 0, .92f, .11f}, {.62f, -.24f, 0, .55f, .1f}}, .05f);
        std::vector<Zone> v{{panel(ventral, .66f, 2, .1f, .55f), -.004f, .004f, seam, trim}, {[](const Sample& s) { return s.q.y; }, .47f, .55f, warn}};
        r.local(at({fs(9.02f), 0, 1.47f}) * Mat4::from_basis(X, -Z, Y, {})).skin(60, 50, ventral, grey, v);
        r.as(trim).tube({{fs(9.75f), 0, .9f}, {fs(9.95f), 0, .845f}}, .014f, steel); // Tail bumper
        r.as(lamp).rod({fs(9.99f), 0, 1.12f}, {fs(10.03f), 0, 1.12f}, .02f, .012f, clear_lens, 14);
    }

    void pusher() {
        auto r = group("Pusher turboprop propeller", power);
        Vec3 hub{fs(10.36f), 0, 1.715f};
        propeller(r, hub, 1.26f, 4, deg_to_rad(params.get_float("prop_angle_deg", 33)), .24f, blade_skin, blade_skin, blade_tip);
        std::vector<Vec2> shell;
        for (int i = 0; i <= 28; i++) {
            float t = 1 - i / 28.f;
            shell.push_back({.13f - .62f * t, .222f * std::pow(std::max(0.f, 1 - std::pow(t, 1.9f)), .62f)});
        }
        r.local(at(hub)).lathe(shell, spinner, 60);
        r.local(at(hub)).lathe({{.13f, .222f}, {.136f, .21f}, {.136f, 0}}, alloy, 60);
        r.rod({fs(10.18f), 0, 1.715f}, {fs(10.25f), 0, 1.715f}, .16f, steel, 32);
        for (int i = 0; i < 4; i++) {
            float a = deg_to_rad(params.get_float("prop_angle_deg", 33)) + kHalfPi * i;
            Vec3 d{0, std::cos(a), std::sin(a)};
            r.rod(hub + d * .17f, hub + d * .235f, .06f, .052f, alloy, 24);
        }
    }

    void undercarriage() {
        auto r = group("Slender tricycle gear", gear);
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            Vec3 hub{fs(5.95f), 1.62f, .275f};
            wheel(a, hub, .292f, .185f, .125f, 1, hubs);
            a.tube({{fs(5.55f), .3f, 1.4f}, {fs(5.72f), .85f, .98f}, {fs(5.88f), 1.32f, .55f}, {fs(5.95f), 1.47f, .33f}}, .03f, gear_white, .062f, X, .72f, 20, 8);
            a.rod({hub.x, 1.45f, hub.z}, {hub.x, 1.6f, hub.z}, .032f, steel, 20);
            a.box({hub.x, 1.475f, .33f}, {.11f, .06f, .16f}, steel, .014f);
            a.tube({{fs(5.2f), .32f, 1.38f}, {fs(5.68f), .9f, .97f}}, .016f, gear_white); // Drag brace
            a.tube({{fs(5.72f), .8f, 1.06f}, {fs(5.9f), 1.36f, .56f}, {fs(5.98f), 1.45f, .36f}}, .0055f, black);
            auto door = a.local(at({fs(5.72f), .5f, 1.13f}) * Mat4::rotation_x(-.75f));
            door.box({0, 0, 0}, {.95f, .34f, .012f}, grey, .005f);
        }
        Vec3 nose{fs(2.42f), 0, .225f};
        wheel(r, nose, .24f, .16f, .1f, 1, hubs);
        r.tube({{fs(2.2f), 0, 1.4f}, {fs(2.33f), 0, .78f}}, .042f, gear_white, 0, X, 1, 22);
        r.tube({{fs(2.33f), 0, .8f}, {fs(2.37f), 0, .6f}}, .028f, chrome, 0, X, 1, 20);
        r.tube({{fs(2.365f), 0, .63f}, {fs(2.38f), 0, .54f}}, .04f, gear_white, 0, X, 1, 20);
        for (float s : sides) {
            r.tube({{fs(2.375f), s * .02f, .57f}, {fs(2.4f), s * .115f, .47f}, {fs(2.42f), s * .118f, .225f}}, .015f, gear_white, .026f, X);
            auto door = r.local(at({fs(2.25f), s * .215f, 1.13f}) * Mat4::rotation_x(s * .17f));
            door.box({0, 0, 0}, {.98f, .011f, .3f}, grey, .005f);
        }
        r.tube({{fs(2.35f), 0, .74f}, {fs(2.5f), 0, .64f}, {fs(2.39f), 0, .55f}}, .01f, steel, .026f, Y);
        r.tube({{fs(2.3f), 0, .92f}, {fs(2.72f), 0, 1.36f}}, .016f, gear_white);
        r.as(lamp).rod({fs(2.25f), 0, .9f}, {fs(2.19f), 0, .89f}, .055f, .065f, dark, 24);
        r.as(lamp).rod({fs(2.193f), 0, .89f}, {fs(2.185f), 0, .889f}, .058f, clear_lens, 24);
    }

    void pavement() {
        Mat yellow = marking("edge_paint", {.42f, .24f, .022f}, .46f);
        Mat border = finish("marking_border", {.016f, .016f, .016f}, .025f, .7f);
        auto centre = [](const Sample& s) { return std::abs(s.p.y) + .006f * gradient_noise(s.p * 21); };
        auto stop = [](const Sample& s) { return std::max(std::abs(s.p.x - fs(2.42f)) - .08f, std::abs(s.p.y) - 1.1f); };
        std::vector<Zone> marks{{centre, open_end, .15f, border, ground}, {centre, open_end, .075f, yellow, ground}, {stop, open_end, 0, yellow, ground}};
        Mat tar = finish("crack_sealant", {.018f, .018f, .019f}, .03f, .55f);
        Vec3 o = Rng(seed.child("cracks")).unit_sphere() * 11;
        for (int i = 0; i < 4; i++)
            marks.insert(marks.begin(), {[=](const Sample& s) {
                                             float a = i % 2 ? s.p.x + .2f * s.p.y : s.p.y - .15f * s.p.x;
                                             return a + (i - 1.4f) * 3.7f + .6f * fbm(s.p * .45f + o * float(i + 1), 4);
                                         }, -.022f, .022f, tar, ground});
        apron(mat_id(B::AsphaltWeathered), .45f, marks, "Asphalt flight-line apron");
        auto r = group("Ramp equipment", trim);
        Mat chock_paint = enamel("chock_yellow", {.42f, .26f, .02f}, .47f, .3f);
        for (float s : sides) chock(r, {fs(5.95f), s * 1.62f, 0}, 0, chock_paint);
        chock(r, {fs(2.42f), 0, 0}, 0, chock_paint);
        // Static ground cable to the apron receptacle
        r.tube({{fs(5.8f), .46f, 1.3f}, {fs(5.7f), .7f, .5f}, {fs(5.6f), 1.0f, .02f}, {fs(5.0f), 1.7f, .008f}, {fs(4.7f), 2.3f, .008f}}, .0045f, dark, 0, X, 1, 6, 8);
        r.rod({fs(4.7f), 2.3f, 0}, {fs(4.7f), 2.3f, .008f}, .075f, steel, 24);
        // Remove-before-flight streamers
        for (Vec3 p : {Vec3{fs(.3f), .53f, 1.49f}, Vec3{fs(.3f), -.53f, 1.49f}, Vec3{fs(5.9f), 1.36f, .8f}})
            r.skin(3, 14, [&](float u, float v) {
                return Sample{p + Vec3{.05f * (u - .5f) + .02f * std::sin(5 * v), .018f * std::sin(7 * v + u), -.42f * v}, {}, {}};
            }, warn, {}, {.closed = false});
    }

    void build() {
        fuselage();
        turret();
        wings();
        tail();
        pusher();
        undercarriage();
        if (params.get_float("apron", 1) > 0) pavement();
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = 1.5f;
        hint.preferred_camera_dist = 20;
        finalize(2223, grey, [this](Vec3 p, Vec3 n, SurfaceAttrs& t) {
            if (p.z < .001f) {
                float drip = bell((p.x - fs(8.6f)) / .5f) * bell(p.y / .3f) * smoothstep(0, .45f, gradient_noise(p * 5));
                float scrub = bell((std::abs(p.y) - 1.62f) / .13f) * smoothstep(-.2f, .5f, gradient_noise(p * Vec3{.5f, 8, 1}));
                t.color_jitter -= .8f * drip + .4f * scrub;
                t.moisture += .3f * drip;
                return;
            }
            float soot_trail = smoothstep(fs(9.4f), fs(9.8f), p.x) * bell((std::abs(p.y) - .4f) / .16f) * bell((p.z - 1.9f) / .2f);
            float belly = saturate(-n.z) * smoothstep(1.55f, 1.25f, p.z);
            t.wear += wear * (.9f * soot_trail + .3f * belly) + .3f * wear * std::exp(-p.z * 5);
            t.drip_factor = .16f * wear * saturate(1 - std::abs(n.z));
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "male_recon_uav_drone";
    asset.category = "vehicle.aircraft";
    float scale = clampf(params.get_float("scale", 1), .5f, 2);
    ReconDrone craft{{asset, seed, env, params,
                      Mat4::rotation_z(deg_to_rad(params.get_float("heading_deg", 124))) * Mat4::scale(scale)}};
    craft.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("male_recon_uav_drone", "vehicle.aircraft",
                    "Medium-altitude long-endurance unmanned aircraft with satcom radome, V-tail and pusher turboprop", generate)
