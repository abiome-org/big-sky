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

Field ellipse_yz(float y, float z, float ry, float rz, float x_min) {
    return [=](const Sample& s) {
        float d = (std::hypot((std::abs(s.p.y) - y) / ry, (s.p.z - z) / rz) - 1) * std::min(ry, rz);
        return std::max(d, x_min - s.p.x);
    };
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

// Stations in metres aft of the radome tip; the datum sits near the main spar.
constexpr float datum = 3.3f;
float fs(float station) { return datum - station; }

struct LightTwin : Airframe {
    bool blue = params.get_string("livery", "burgundy") == "navy";
    Vec3 deep = blue ? Vec3{.013f, .027f, .082f} : Vec3{.082f, .009f, .015f};
    Mat white = enamel("snow_white", {.66f, .655f, .635f}, .69f);
    Mat colour = enamel("lower_two_tone", deep, blue ? .06f : .17f);
    Mat gold = enamel("champagne_pinstripe", {.27f, .185f, .085f}, .33f);
    Mat glass = acrylic("cabin_acrylic", {.83f, .875f, .86f});
    Mat tinted = acrylic("cabin_tinted_acrylic", {.5f, .55f, .55f});
    Mat headliner = finish("headliner_fabric", {.31f, .285f, .245f}, .38f, .85f);
    Mat leather = finish("seat_leather", {.2f, .15f, .1f}, .33f, .55f, 0, .15f);
    Mat carpet = finish("cabin_carpet", {.045f, .038f, .034f}, .14f, .95f);
    Mat panel_grey = finish("instrument_panel", {.022f, .023f, .025f}, .035f, .6f);
    Mat dial = finish("instrument_glass", {.006f, .007f, .009f}, .01f, .1f, 0, .9f);
    Mat ink = finish("dial_markings", {.62f, .62f, .58f}, .62f, .5f);
    Mat antiglare = finish("antiglare_black", {.013f, .013f, .013f}, .02f, .75f);
    Mat blade_face = finish("prop_face_paint", {.1f, .102f, .105f}, .12f, .5f);
    Mat blade_tip = finish("prop_tip_white", {.6f, .59f, .56f}, .6f, .5f);
    Mat spinner = finish("polished_spinner", {.72f, .73f, .74f}, .78f, .085f, 1);
    Mat hubs = finish("wheel_enamel", {.52f, .52f, .5f}, .56f, .4f, 0, .3f);
    Mat boot = finish("deicing_boot", {.018f, .018f, .018f}, .03f, .5f);

    Loft hull{{
        {fs(0), .001f, 1.215f, 1.205f, 1.21f, 2, 2},
        {fs(.02f), .068f, 1.285f, 1.14f, 1.21f, 2, 2},
        {fs(.12f), .16f, 1.365f, 1.03f, 1.21f, 2, 2},
        {fs(.4f), .295f, 1.462f, .91f, 1.2f, 2.1f, 2.2f},
        {fs(.95f), .44f, 1.565f, .795f, 1.18f, 2.2f, 2.5f},
        {fs(1.6f), .535f, 1.635f, .73f, 1.18f, 2.4f, 2.8f},
        {fs(2.2f), .585f, 1.69f, .7f, 1.2f, 2.6f, 3.2f},
        {fs(2.6f), .602f, 1.9f, .69f, 1.24f, 2.8f, 3.4f},
        {fs(3.05f), .612f, 2.09f, .69f, 1.28f, 3, 3.6f},
        {fs(3.5f), .614f, 2.145f, .69f, 1.3f, 3.1f, 3.6f},
        {fs(4.6f), .596f, 2.12f, .7f, 1.3f, 3.1f, 3.5f},
        {fs(5.3f), .54f, 2.01f, .74f, 1.3f, 2.9f, 3.2f},
        {fs(6.2f), .415f, 1.835f, .85f, 1.29f, 2.6f, 2.8f},
        {fs(7.2f), .275f, 1.68f, 1.0f, 1.31f, 2.4f, 2.5f},
        {fs(8.3f), .13f, 1.54f, 1.19f, 1.35f, 2.2f, 2.2f},
        {fs(8.85f), .055f, 1.46f, 1.29f, 1.37f, 2, 2},
        {fs(8.93f), .002f, 1.38f, 1.37f, 1.375f, 2, 2},
    }};
    Foil wing{{{0, fs(2.62f), .86f, 2.28f, .16f, .02f, .035f},
               {1.62f, fs(2.78f), 1.03f, 1.94f, .155f, .02f, .03f},
               {5.76f, fs(3.2f), 1.465f, .98f, .12f, .02f, -.03f}},
              .17f};
    static constexpr float engine_y = 1.68f, thrust_z = 1.24f;
    Loft nacelle{{
        {fs(1.62f), .001f, .01f, -.01f, 0, 2, 2},
        {fs(1.625f), .2f, .145f, -.18f, 0, 2.3f, 2.3f},
        {fs(1.65f), .282f, .2f, -.25f, 0, 2.5f, 2.5f},
        {fs(1.74f), .335f, .235f, -.305f, 0, 2.7f, 2.7f},
        {fs(2.1f), .372f, .262f, -.35f, -.01f, 2.9f, 3},
        {fs(2.7f), .378f, .268f, -.375f, -.02f, 2.9f, 3},
        {fs(3.3f), .35f, .235f, -.375f, -.04f, 2.7f, 2.9f},
        {fs(3.9f), .285f, .145f, -.365f, -.08f, 2.4f, 2.7f},
        {fs(4.5f), .18f, .0f, -.33f, -.15f, 2.2f, 2.4f},
        {fs(5.0f), .06f, -.12f, -.27f, -.19f, 2, 2},
        {fs(5.08f), .002f, -.2f, -.21f, -.205f, 2, 2},
    }};

    Outline poly(std::vector<Vec2> v, float round) const {
        for (auto& p : v) p.x = fs(p.x);
        return {v, round};
    }
    Outline windshield = poly({{1.8f, 1.7f}, {2.34f, 1.703f}, {2.5f, 1.745f}, {2.93f, 1.985f}, {2.98f, 2.06f}, {2.97f, 2.5f}, {1.8f, 2.5f}}, .02f);
    std::vector<Outline> panes{poly({{2.66f, 1.6f}, {2.6f, 1.68f}, {3.07f, 1.985f}, {3.3f, 1.995f}, {3.31f, 1.59f}}, .04f),
                               poly({{3.47f, 1.6f}, {3.47f, 1.99f}, {4.04f, 1.985f}, {4.05f, 1.6f}}, .05f),
                               poly({{4.22f, 1.605f}, {4.22f, 1.975f}, {4.74f, 1.945f}, {4.75f, 1.61f}}, .05f),
                               poly({{4.92f, 1.615f}, {4.91f, 1.92f}, {5.2f, 1.86f}, {5.36f, 1.68f}, {5.33f, 1.62f}}, .035f)};

    float wave(float x) const { // Two-tone break sweeps up over the tail
        static const Curve c({{fs(9), 1.52f}, {fs(8), 1.4f}, {fs(6.6f), 1.25f}, {fs(4.8f), 1.16f}, {fs(2.6f), 1.14f}, {fs(.9f), 1.17f}, {fs(0), 1.2f}});
        return c(x);
    }

    void fuselage() {
        auto r = group("Lofted fuselage", body);
        Field rise = [this](const Sample& s) { return s.p.z - wave(s.p.x); };
        std::vector<Zone> z{{rise, open_end, 0, colour}, {rise, .016f, .034f, gold}, {rise, .048f, .056f, colour}};
        auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        z.push_back({[](const Sample& s) {
                         return std::max({std::abs(s.p.y) - .3f, s.p.x - fs(.62f), fs(2.36f) - s.p.x, 1.35f - s.p.z});
                     }, open_end, 0, antiglare});
        for (float st : {.5f, 1.72f, 2.32f, 5.45f, 6.3f, 7.2f, 8.05f})
            line([st](const Sample& s) { return s.p.x - fs(st); }, .0016f);
        line(band_x(poly({{.66f, 1.12f}, {.66f, 1.42f}, {1.55f, 1.5f}, {1.55f, 1.12f}}, .03f)), .0026f); // Nose baggage door
        Outline cabin_door = poly({{4.13f, .86f}, {4.13f, 2.05f}, {5.42f, 1.96f}, {5.42f, .92f}}, .03f);
        line([cabin_door](const Sample& s) { return s.p.y < 0 ? cabin_door(s.p.x, s.p.z) : .2f; }, .003f);
        Outline crew_door = poly({{2.62f, .95f}, {2.52f, 1.7f}, {3.04f, 2.04f}, {3.38f, 2.05f}, {3.38f, .95f}}, .02f);
        line([crew_door](const Sample& s) { return s.p.y < 0 ? crew_door(s.p.x, s.p.z) : .2f; }, .003f);
        auto pane = [&](const Outline& o, Mat m) {
            z.push_back({band_x(o), -.001f, .012f, seal, trim});
            z.push_back({band_x(o), open_end, 0, m, window, .005f, seal});
        };
        pane(windshield, glass);
        for (size_t i = 0; i < panes.size(); i++) pane(panes[i], i ? tinted : glass);
        z.push_back({[](const Sample& s) { return s.p.x > fs(3) && s.p.z > 1.68f ? std::abs(s.p.y) - .017f : .1f; },
                     open_end, 0, white}); // Windshield centre post
        r.skin(136, 340, hull, white, z);

        auto liner = group("Cabin shell", cabin);
        std::vector<Zone> voids{{band_x(windshield), open_end, .004f, hole}};
        for (auto& o : panes) voids.push_back({band_x(o), open_end, .004f, hole});
        voids.push_back({[](const Sample& s) { return s.p.z - 1.54f; }, open_end, 0, leather});
        liner.skin(96, 120,
                   [&](float u, float v) {
                       float x = lerpf(fs(5.6f), fs(2.0f), v), a = (2 * u - 1) * kPi;
                       return Sample{hull.point(x, a), {}, {x, a}};
                   },
                   headliner, voids, {.offset = -.024f});
        for (float st : {2.02f, 5.58f})
            liner.skin(48, 6,
                       [&](float u, float v) {
                           Vec3 p = hull.point(fs(st), (2 * u - 1) * kPi), c{fs(st), 0, hull.mid(fs(st))};
                           return Sample{lerp(c, p, v * .96f), {}, {}};
                       },
                       st < 3 ? panel_grey : headliner, {}, {.closed = false});

        std::string n = registration("ACEFHKLNPRSTUW");
        float length = n.size() * .16f;
        for (float s : sides)
            lettering(r, n, .19f, .03f, colour, [&](float a, float h) {
                float x = s > 0 ? fs(5.85f) - a : fs(5.85f + length) + a;
                return hull.decal(x, wave(x) + .085f + h, s);
            });
    }

    void cabin_fit() {
        auto r = group("Instrument panel and club seating", cabin);
        r.box({fs(3.9f), 0, .84f}, {3.2f, 1.02f, .03f}, carpet);
        r.box({fs(2.5f), 0, 1.45f}, {.05f, 1.08f, .42f}, panel_grey, .012f);
        r.box({fs(2.38f), 0, 1.675f}, {.34f, 1.08f, .03f}, antiglare, .012f);
        for (int i = 0; i < 10; i++) {
            Vec3 p{fs(2.527f), .44f - (i % 5) * .1f - (i % 5 > 2 ? .15f : 0), 1.59f - (i / 5) * .1f};
            r.rod(p, p - X * .006f, .044f, seal, 24);
            r.rod(p - X * .006f, p - X * .008f, .038f, dial, 24);
            float a = .6f + 1.3f * i;
            r.rod(p - X * .0095f, p - X * .0095f + Vec3{0, .03f * std::cos(a), .03f * std::sin(a)}, .0016f, ink, 5);
        }
        for (int i = 0; i < 4; i++) r.box({fs(2.53f), .06f, 1.6f - i * .06f}, {.012f, .16f, .05f}, i % 2 ? dial : seal, .003f);
        r.box({fs(2.6f), 0, 1.25f}, {.2f, .2f, .16f}, panel_grey, .02f);
        for (int i = 0; i < 6; i++)
            r.rod({fs(2.6f), .07f - i * .028f, 1.32f}, {fs(2.68f), .07f - i * .028f, 1.4f}, .006f, i < 2 ? antiglare : i < 4 ? blade_face : red_lens);
        for (float s : sides) {
            Vec3 c{fs(2.72f), s * .27f, 1.42f};
            r.rod(c, {fs(2.52f), s * .1f, 1.44f}, .016f, antiglare);
            r.tube({c + Vec3{0, .15f, .1f}, c + Vec3{0, .14f, -.03f}, c + Vec3{0, 0, -.02f}, c + Vec3{0, -.14f, -.03f}, c + Vec3{0, -.15f, .1f}},
                   .014f, antiglare);
        }
        auto seat = [&](float st, float s, float facing) {
            auto a = r.local(at({fs(st), s * .29f, 0}) * Mat4::rotation_z(facing > 0 ? 0 : kPi));
            a.box({0, 0, 1.12f}, {.5f, .46f, .14f}, leather, .05f);
            a.box({0, 0, .95f}, {.36f, .34f, .2f}, black, .02f);
            auto back = a.local(at({-.24f, 0, 1.16f}) * Mat4::rotation_y(-.2f));
            back.box({0, 0, .28f}, {.12f, .46f, .56f}, leather, .05f);
            back.box({.055f, 0, .28f}, {.03f, .3f, .46f}, leather, .012f);
            back.box({0, 0, .67f}, {.075f, .27f, .17f}, leather, .034f);
            for (float d : sides) back.rod({0, d * .07f, .54f}, {0, d * .07f, .62f}, .006f, steel);
        };
        for (float s : sides) {
            seat(3.28f, s, 1);
            seat(4.0f, s, -1);
            seat(4.95f, s, 1);
        }
        r.box({fs(3.16f), .3f, 2.02f}, {.14f, .34f, .008f}, seal);
        r.box({fs(3.16f), -.3f, 2.02f}, {.14f, .34f, .008f}, seal);
        r.box({fs(2.62f), 0, 1.82f}, {.05f, .06f, .055f}, antiglare, .01f);
    }

    void wings() {
        auto r = group("Dihedral wing panels", lift);
        const float hinge = .74f;
        std::vector<Zone> z;
        auto seamline = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
        auto rough = [](const Sample& s) { return (s.q.x - .052f) + (s.s > 0 ? 0 : -.018f); };
        z.push_back({panel(wing, -.1f, 2, 5.3f, 9), open_end, 0, colour});
        z.push_back({panel(wing, -.1f, 2, 5.235f, 5.265f), open_end, 0, gold});
        z.push_back({[=](const Sample& s) { return s.q.y > 2.15f && s.q.y < 5.5f ? rough(s) : .1f; }, open_end, 0, boot});
        seamline(panel(wing, hinge, 2, .66f, 3.1f), .005f);
        seamline(panel(wing, hinge, 2, 3.12f, 5.34f), .005f);
        for (float c : {.16f, .42f, .66f}) seamline([this, c](const Sample& s) { return (s.q.x - c) * wing.chord(s.q.y); }, .0014f);
        for (float y : {.64f, 2.2f, 2.95f, 3.7f, 4.5f, 5.3f}) seamline([y](const Sample& s) { return s.q.y - y; }, .0013f);
        auto disc = [this](float c, float y, float radius, float side) {
            return Field([=, this](const Sample& s) {
                return s.s != side ? .1f : std::hypot((s.q.x - c) * wing.chord(s.q.y), s.q.y - y) - radius;
            });
        };
        for (float y : {2.65f, 4.1f}) z.push_back({disc(.24f, y, .046f, 1), open_end, 0, alloy, trim});
        for (float y : {2.6f, 3.3f, 4.1f, 4.9f}) seamline(disc(.54f, y, .075f, -1), .002f);
        // Entry walkway on the starboard root
        auto starboard = z;
        starboard.push_back({[](const Sample& s) {
                                 return s.s < 0 ? .1f : std::max({s.q.y - 1.14f, .34f - s.q.x, s.q.x - .97f}) + .004f * gradient_noise(s.p * 40);
                             }, open_end, 0, antiglare});
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            a.skin(88, 250, wing, white, s > 0 ? z : starboard);
            // Root fillet from the hull flank onto the upper surface
            a.skin(12, 70,
                   [&](float u, float v) {
                       float c = lerpf(.02f, 1.12f, v), k = std::min(c, 1.f), width = .05f + .11f * v;
                       Vec3 w = wing.point(k, .6f + width, 1).p;
                       w.x -= (c - k) * 2.1f;
                       Vec3 h = hull.flank(w.x, w.z + width * .95f);
                       Vec3 knee{w.x, h.y, w.z};
                       return Sample{h * sq(1 - u) + knee * (2 * u * (1 - u)) + w * sq(u) - Z * .002f, {}, {}};
                   },
                   colour, {}, {.closed = false, .flip = true});
            for (float y : {3.35f, 4.2f, 5.1f}) {
                Vec3 h = wing.point(hinge, y, -1).p;
                a.box({h.x, y, h.z - .006f}, {.09f, .014f, .03f}, white, .004f);
            }
            for (float y : {4.5f, 4.9f, 5.2f}) {
                Vec3 e = wing.point(1, y, 1).p;
                a.as(trim).rod(e, e + Vec3{-.13f, 0, -.004f}, .0022f, black, 5);
            }
            Vec3 tip = wing.point(.2f, 5.72f, 1).p;
            a.as(lamp).skin(20, 12, [&](float u, float v) {
                float t = u * kTwoPi, b = kPi * (v - .5f);
                return Sample{tip + Vec3{.09f * std::sin(b), .035f * std::cos(b) * std::cos(t), .028f * std::cos(b) * std::sin(t) - .02f}, {}, {}};
            }, s > 0 ? red_lens : green_lens);
            Vec3 light = wing.point(.012f, 2.42f, -1).p;
            a.as(lamp).box(light + X * .004f, {.03f, .22f, .06f}, clear_lens, .012f);
            for (float y : {.95f, 1.2f, 2.2f, 2.95f, 3.7f, 4.5f}) {
                std::vector<Vec3> row;
                for (float c = .07f; c < .72f; c += .06f) {
                    Vec3 p = wing.point(c, y + .013f, 1).p;
                    p.y *= s;
                    row.push_back(p);
                }
                rivet(row, Z, .042f);
            }
        }
        r.as(trim).tube({{fs(4.0f), 0, 2.1f}, {fs(4.18f), 0, 2.42f}}, .006f, white, .032f, X, .55f);
        r.as(trim).tube({{fs(5.0f), 0, .73f}, {fs(5.16f), 0, .5f}}, .006f, white, .032f, X, .55f);
        r.as(lamp).rod({fs(4.75f), 0, 2.1f}, {fs(4.75f), 0, 2.165f}, .038f, .024f, red_lens, 18);
        r.as(trim).tube({{fs(.55f), .16f, .9f}, {fs(.55f), .16f, .81f}, {fs(.38f), .16f, .8f}}, .009f, alloy);
    }

    void nacelles() {
        auto r = group("Engine nacelles and propellers", power);
        Rng rng(seed.child("prop"));
        for (float s : sides) {
            float phase = rng.uniform() * kTwoPi;
            auto a = r.local(at({0, s * engine_y, thrust_z}));
            std::vector<Zone> z{{[](const Sample& p) { return p.p.z + .075f + .035f * (p.p.x - fs(3)); }, open_end, 0, colour},
                                {[](const Sample& p) { return p.p.z + .075f + .035f * (p.p.x - fs(3)); }, .014f, .03f, gold}};
            auto line = [&](Field f, float half) { z.push_back({f, -half, half, seam, trim}); };
            z.push_back({[](const Sample& p) { return std::max({std::abs(p.p.y) - .2f, .1f - p.p.z, fs(3.1f) - p.p.x, p.p.x - fs(1.72f)}); },
                         open_end, 0, antiglare});
            for (float st : {1.78f, 2.95f}) line([st](const Sample& p) { return p.p.x - fs(st); }, .0018f);
            line(band_x(poly({{1.88f, .02f}, {1.88f, .4f}, {2.86f, .4f}, {2.86f, .02f}}, .02f)), .0024f);
            for (int i = 0; i < 5; i++) // Cooling louvres
                z.push_back({[i](const Sample& p) {
                                 return std::max(std::abs(p.p.x - fs(2.35f) + .07f * i) - .017f, std::abs(p.p.z + .02f) - .055f);
                             }, open_end, 0, black, power, .012f, colour});
            z.push_back({ellipse_yz(.19f, .045f, .085f, .082f, fs(1.75f)), open_end, 0, black, power, .1f, white});
            z.push_back({ellipse_yz(0, -.215f, .1f, .04f, fs(1.78f)), open_end, 0, black, power, .06f, white});
            a.skin(96, 170, nacelle, white, z);
            Vec3 hub{fs(1.555f), 0, 0};
            propeller(a, hub, .97f, 3, phase, .165f, blade_face, antiglare, blade_tip);
            std::vector<Vec2> shell;
            for (int i = 0; i <= 26; i++) {
                float t = i / 26.f;
                shell.push_back({-.05f + .32f * t, .155f * std::pow(std::max(0.f, 1 - std::pow(t, 1.8f)), .62f)});
            }
            a.local(at(hub)).lathe(shell, spinner, 64);
            a.local(at(hub)).lathe({{-.056f, 0}, {-.056f, .158f}, {-.045f, .158f}, {-.045f, .155f}}, alloy, 64);
            for (float d : sides) {
                for (int i = 0; i < 5; i++) a.box({fs(1.78f) - .013f * i, d * .19f, .045f}, {.003f, .16f, .15f}, steel, .001f);
                a.tube({{fs(2.62f), d * .25f, -.3f}, {fs(2.72f), d * .27f, -.4f}, {fs(2.9f), d * .28f, -.45f}}, .032f, exhaust, 0, X, 1, 20);
                auto flap = a.local(at({fs(2.95f), d * .17f, -.385f}) * Mat4::rotation_y(-.3f));
                flap.box({-.1f, 0, 0}, {.22f, .17f, .008f}, colour); // Cowl flaps hang open on the ground
            }
        }
    }

    void tail() {
        auto r = group("Empennage", lift);
        Foil plane({{0, .05f, 0, 1.3f, .1f}, {.1f, .02f, 0, 1.26f, .1f}, {2.42f, -.42f, 0, .72f, .085f}}, .1f);
        std::vector<Zone> z{{panel(plane, -.1f, 2, 2.12f, 9), open_end, 0, colour},
                            {panel(plane, -.1f, 2, 2.06f, 2.085f), open_end, 0, gold},
                            {[](const Sample& s) { return s.q.y > .3f && s.q.y < 2.2f ? s.q.x - .055f : .1f; }, open_end, 0, boot},
                            {panel(plane, .62f, 2, .16f, 2.3f), -.0045f, .0045f, seam, trim},
                            {panel(plane, .87f, 2, .2f, 1.2f), -.0025f, .0025f, seam, trim}};
        for (float s : sides) r.local(at({fs(7.38f), 0, 1.42f}) * Mat4::scale({1, s, 1})).skin(76, 120, plane, white, z);
        Foil fin({{0, .5f, 0, 1.95f, .085f}, {.3f, .02f, 0, 1.46f, .1f}, {1.44f, -.78f, 0, .78f, .09f}}, .08f);
        auto slant = [](const Sample& s) { return s.q.y + .5f * s.q.x; };
        std::vector<Zone> f{{slant, .62f, 9, colour}, {slant, .555f, .585f, gold}, {slant, .52f, .53f, colour},
                            {[](const Sample& s) { return s.q.y > .45f && s.q.y < 1.3f ? s.q.x - .05f : .1f; }, open_end, 0, boot},
                            {panel(fin, .63f, 2, .1f, 1.34f), -.005f, .005f, seam, trim},
                            {panel(fin, .87f, 2, .16f, .7f), -.0025f, .0025f, seam, trim}};
        r.local(at({fs(7.15f), 0, 1.53f}) * Mat4::from_basis(X, Z, -Y, {})).skin(76, 130, fin, white, f);
        r.as(lamp).rod({fs(8.55f), 0, 2.92f}, {fs(8.55f), 0, 2.99f}, .03f, .02f, red_lens, 18);
        r.as(lamp).rod({fs(8.9f), 0, 1.375f}, {fs(8.98f), 0, 1.375f}, .026f, .016f, clear_lens);
        r.as(trim).tube({{fs(8.1f), 0, 1.2f}, {fs(8.16f), 0, 1.1f}, {fs(8.24f), 0, 1.19f}}, .009f, steel);
    }

    void undercarriage() {
        auto r = group("Retractable tricycle gear", gear);
        for (float s : sides) {
            auto a = r.local(Mat4::scale({1, s, 1}));
            Vec3 hub{fs(3.85f), 1.47f, .222f};
            wheel(a, hub, .236f, .165f, .098f, 1, hubs);
            a.tube({{fs(3.8f), 1.62f, .92f}, {fs(3.82f), 1.605f, .52f}}, .038f, white, 0, X, 1, 20);
            a.tube({{fs(3.82f), 1.605f, .54f}, {fs(3.83f), 1.6f, .3f}}, .026f, chrome, 0, X, 1, 20);
            a.tube({{fs(3.83f), 1.6f, .33f}, {fs(3.84f), 1.59f, .23f}}, .036f, steel, 0, X, 1, 20);
            a.rod({hub.x, 1.6f, .222f}, {hub.x, 1.47f, .222f}, .024f, steel);
            a.tube({{fs(3.87f), 1.605f, .56f}, {fs(3.98f), 1.605f, .43f}, {fs(3.88f), 1.6f, .28f}}, .01f, steel, .024f, Y); // Torque links
            a.tube({{fs(3.8f), 1.6f, .6f}, {fs(3.78f), 1.12f, .84f}}, .014f, white, .02f, X); // Side brace
            a.tube({{fs(3.84f), 1.64f, .85f}, {fs(3.87f), 1.65f, .55f}, {fs(3.86f), 1.6f, .3f}}, .005f, black);
            auto door = a.local(at({fs(3.8f), 1.72f, .72f}) * Mat4::rotation_x(.13f));
            door.box({0, 0, 0}, {.28f, .012f, .48f}, colour, .005f);
            a.box({fs(3.85f), 1.3f, .885f}, {.62f, .52f, .008f}, black, .002f); // Open wheel well
        }
        Vec3 nose{fs(1.42f), 0, .193f};
        wheel(r, nose, .205f, .14f, .08f, 1, hubs);
        r.tube({{fs(1.3f), 0, .82f}, {fs(1.36f), 0, .5f}}, .034f, white, 0, X, 1, 20);
        r.tube({{fs(1.36f), 0, .52f}, {fs(1.385f), 0, .4f}}, .024f, chrome, 0, X, 1, 20);
        for (float s : sides) {
            r.tube({{fs(1.385f), s * .02f, .425f}, {fs(1.4f), s * .095f, .36f}, {fs(1.42f), s * .095f, .193f}}, .014f, white, .022f, X);
            r.box({fs(1.5f), s * .16f, .72f}, {.62f, .01f, .24f}, colour, .004f);
        }
        r.tube({{fs(1.42f), 0, .52f}, {fs(1.52f), 0, .45f}, {fs(1.43f), 0, .38f}}, .009f, steel, .022f, Y);
        r.tube({{fs(1.37f), 0, .56f}, {fs(1.85f), 0, .8f}}, .013f, white);
        r.as(lamp).rod({fs(1.32f), 0, .62f}, {fs(1.27f), 0, .62f}, .05f, clear_lens, 24);
        r.box({fs(1.5f), 0, .755f}, {.66f, .3f, .008f}, black, .002f);
        r.tube({{fs(5.0f), -.66f, .75f}, {fs(5.02f), -.7f, .52f}, {fs(5.02f), -.86f, .52f}, {fs(5.0f), -.86f, .56f}}, .011f, steel); // Retractable step
    }

    void pavement() {
        Mat yellow = marking("edge_paint", {.43f, .25f, .022f}, .47f);
        Mat border = finish("marking_border", {.016f, .016f, .016f}, .025f, .7f);
        auto centre = [](const Sample& s) { return std::abs(s.p.y - 0) + .007f * gradient_noise(s.p * 21); };
        std::vector<Zone> marks;
        marks.push_back({centre, open_end, .15f, border, ground});
        marks.push_back({centre, open_end, .075f, yellow, ground});
        marks.push_back({[](const Sample& s) { return std::max(std::abs(s.p.x - fs(1.42f)) - .075f, std::abs(s.p.y) - .62f); }, open_end, 0, yellow, ground});
        apron(mat_id(B::WeatheredConcrete), .45f, marks, "Jointed concrete ramp", 3.8f);
        auto r = group("Ramp equipment", trim);
        Mat chock_paint = enamel("chock_yellow", {.42f, .26f, .02f}, .47f, .3f);
        for (float s : sides) chock(r, {fs(3.85f), s * 1.47f, 0}, 0, chock_paint);
        Mat bar = enamel("tow_bar_red", {.27f, .014f, .011f}, .33f, .5f); // Hand tow bar pinned to the nose axle
        for (float s : sides) r.tube({{fs(1.42f), s * .13f, .193f}, {fs(1.2f), s * .13f, .19f}, {fs(1.02f), 0, .16f}}, .011f, bar);
        r.tube({{fs(1.04f), 0, .165f}, {fs(.35f), 0, .05f}}, .013f, bar);
        r.tube({{fs(.35f), -.16f, .05f}, {fs(.35f), .16f, .05f}}, .016f, seal);
    }

    void build() {
        fuselage();
        cabin_fit();
        wings();
        nacelles();
        tail();
        undercarriage();
        if (params.get_float("apron", 1) > 0) pavement();
        auto& hint = asset.terrain_hint;
        hint.preferred_target_z = 1.25f;
        hint.preferred_camera_dist = 12;
        finalize(1780, white, [this](Vec3 p, Vec3 n, SurfaceAttrs& t) {
            if (p.z < .001f) {
                float side = bell((std::abs(p.y) - engine_y) / .3f) * bell((p.x - fs(2.6f)) / .6f);
                float oil = side * smoothstep(0, .45f, gradient_noise(p * 4.5f));
                float scrub = bell((std::abs(p.y) - 1.47f) / .12f) * .4f;
                t.color_jitter -= .8f * oil + scrub * smoothstep(-.2f, .5f, gradient_noise(p * Vec3{.6f, 9, 1}));
                t.moisture += .3f * oil;
                return;
            }
            // Exhaust stains sweep back over the flaps from each nacelle
            float soot = bell((std::abs(p.y) - engine_y) / .24f) * smoothstep(fs(2.9f), fs(3.5f), p.x) * saturate(.35f - .9f * n.z);
            float belly = saturate(-n.z) * smoothstep(1.2f, .7f, p.z);
            t.wear += wear * (.8f * soot + .3f * belly) + .35f * wear * std::exp(-p.z * 5);
            t.drip_factor = .22f * wear * saturate(1 - std::abs(n.z));
        });
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "twin_engine_prop_aircraft";
    asset.category = "vehicle.aircraft";
    float scale = clampf(params.get_float("scale", 1), .5f, 2);
    LightTwin plane{{asset, seed, env, params,
                     Mat4::rotation_z(deg_to_rad(params.get_float("heading_deg", 124))) * Mat4::scale(scale)}};
    plane.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("twin_engine_prop_aircraft", "vehicle.aircraft",
                    "Low-wing six-seat piston twin with cowled nacelles on a jointed concrete ramp", generate)
