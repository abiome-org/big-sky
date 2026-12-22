#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <cmath>
#include <list>
#include <string>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
using Poly = std::vector<Vec2>;

constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[] = {-1, 1};

float sq(float x) {
    return x * x;
}

// Placement with +Z on the axis. Level axes snap to exactly zero slope, since
// rounding there would flip the tangent frame from one compiler to another.
Mat4 stand(Vec3 p, Vec3 axis) {
    axis = normalize(axis);
    if (std::abs(axis.z) < 1e-5f) axis.z = 0;
    auto b = Basis::from_normal(axis);
    return Mat4::from_basis(b.tangent, b.bitangent, b.normal, p);
}

Vec3 radial(float a, float r = 1) {
    return {r * std::cos(a), r * std::sin(a), 0};
}

// Radius of a brake-formed polygonal tube relative to its corner circle.
float facet(float angle, int count) {
    return std::cos(kPi / count) / std::cos(std::remainder(angle, kTwoPi / count));
}

Poly rounded_rect(float w, float h, float r, int n = 6) {
    Poly p;
    for (int k = 0; k < 4; ++k) {
        Vec2 c{(k == 0 || k == 3 ? 1 : -1) * (w * .5f - r), (k < 2 ? 1 : -1) * (h * .5f - r)};
        for (int i = 0; i <= n; ++i) {
            float a = kHalfPi * (k + float(i) / n);
            p.push_back(c + Vec2{r * std::cos(a), r * std::sin(a)});
        }
    }
    return p;
}

// Single-stroke lettering on a 4 x 6 cell. Digit pairs are x, y; a space lifts
// the pen. Round-capped strokes approximate the FHWA Series D alphabet.
const char* glyph(char c) {
    switch (c) {
    case 'A': return "002640 1232";
    case 'B': return "00063645443303 3342413000";
    case 'C': return "4536160501103041";
    case 'D': return "00062644422000";
    case 'E': return "46060040 0333";
    case 'F': return "460600 0333";
    case 'G': return "45361605011030414323";
    case 'H': return "0006 4046 0343";
    case 'I': return "2026";
    case 'J': return "4641301001";
    case 'K': return "0006 4603 1440";
    case 'L': return "060040";
    case 'M': return "0006234640";
    case 'N': return "00064046";
    case 'O':
    case '0': return "100105163645413010";
    case 'P': return "00063645443303";
    case 'Q': return "100105163645413010 2240";
    case 'R': return "00063645443303 2340";
    case 'S': return "453616050413334241301001";
    case 'T': return "0646 2026";
    case 'U': return "060110304146";
    case 'V': return "062046";
    case 'W': return "0610243046";
    case 'X': return "0046 0640";
    case 'Y': return "062346 2320";
    case 'Z': return "06460040";
    case '1': return "152620";
    case '2': return "05163645430040";
    case '3': return "05163645443323 334241301001";
    case '4': return "30360242";
    case '5': return "460603334241301001";
    case '6': return "453616050110304142331302";
    case '7': return "064610";
    case '8': return "13040516364544331302011030414233";
    case '9': return "011030414536160504133344";
    case '-': return "1333";
    default: return "";
    }
}

// Shop floor for one mesh. All dimensions are metres in the current frame.
struct Frame {
    Mesh& m;
    PartId part;
    Mat4 xf{};

    Frame as(PartId id) const { return {m, id, xf}; }
    Frame with(const Mat4& t) const { return {m, part, xf * t}; }
    Frame at(Vec3 p) const { return with(Mat4::translation(p)); }
    // Sign-shop frame: +X reads left to right, +Y up, +Z toward the viewer.
    Frame facing(Vec3 p, Vec3 n) const {
        n = normalize(n);
        Vec3 right = normalize(cross(Z, n));
        return with(Mat4::from_basis(right, cross(n, right), n, p));
    }
    Frame aimed(Vec3 p, Vec3 axis) const { return with(stand(p, axis)); }

    void add(const Mesh& piece, float tint = 0) const { geom_ops::append_mesh(m, piece, xf, tint); }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .002f, float tint = 0) const {
        at(p).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part), tint);
    }
    void rod(Vec3 a, Vec3 b, float r, Mat mat, int n = 18, float end = -1) const {
        aimed(a, b - a).add(geom_ops::make_cylinder(r, end < 0 ? r : end, length(b - a), n, 1, mat, part));
    }
    void bend(const std::vector<Vec3>& path, const std::vector<float>& r, Mat mat, int n = 16, int steps = 5) const {
        Poly section;
        for (int i = 0; i < n; ++i) {
            Vec3 d = radial(kTwoPi * i / n);
            section.push_back({d.x, d.y});
        }
        std::vector<SweepKnot> knots;
        for (size_t i = 0; i < path.size(); ++i) knots.push_back({path[i], Vec2(r[std::min(i, r.size() - 1)])});
        SweepOptions o;
        o.steps_per_span = steps;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        if (std::abs(normalize(path[1] - path[0]).z) > .9f) o.up = Y;
        add(geom_ops::sweep_profile(section, knots, o));
    }

    // Rows of a surface, split wherever the section turns sharply so machined
    // edges stay crisp while rolled edges shade continuously.
    template <class Point>
    void skin(int rows, int columns, bool wrap, Mat mat, Point point, float crease = .82f) const {
        std::vector<std::vector<Vec3>> p(rows);
        for (int j = 0; j < rows; ++j)
            for (int i = 0; i < columns; ++i) p[j].push_back(point(j, i));
        Mesh piece;
        piece.default_material = mat;
        piece.default_part = part;
        int spans = wrap ? columns : columns - 1;
        auto emit = [&](int j) {
            piece.positions.insert(piece.positions.end(), p[j].begin(), p[j].end());
        };
        auto direction = [&](int j) {
            Vec3 best;
            for (int i = 0; i < columns; i += std::max(1, columns / 8))
                if (Vec3 d = p[j + 1][i] - p[j][i]; length_sq(d) > 1.0001f * length_sq(best)) best = d;
            return normalize(best);
        };
        emit(0);
        for (int j = 0; j + 1 < rows; ++j) {
            if (j && dot(direction(j - 1), direction(j)) < crease) emit(j);
            uint32_t base = piece.positions.size() - columns;
            emit(j + 1);
            for (int i = 0; i < spans; ++i) {
                uint32_t a = base + i, b = base + (i + 1) % columns, d = a + columns, c = b + columns;
                auto face = [&](uint32_t u, uint32_t v, uint32_t w) {
                    auto& q = piece.positions;
                    if (length_sq(cross(q[v] - q[u], q[w] - q[u])) > 1e-18f)
                        piece.indices.insert(piece.indices.end(), {u, v, w});
                };
                face(a, b, c);
                face(a, c, d);
            }
        }
        geom_ops::compute_tangents(piece);
        add(piece);
    }

    // Turned section, bottom to top, as (radius, height).
    void lathe(const Poly& section, Mat mat, int n = 48) const {
        lathe(section, mat, n, [](float, int) { return 1.f; });
    }
    template <class Shape> void lathe(const Poly& section, Mat mat, int n, Shape shape) const {
        skin(section.size(), n, true, mat, [&](int j, int i) {
            float a = kTwoPi * i / n;
            return radial(a, section[j].x * shape(a, j)) + Z * section[j].y;
        });
    }

    // Flat plate from an outline that is star-shaped about `hub`, back face at z = 0.
    void plate(const Poly& edge, float gauge, Mat mat, Vec2 hub = {}) const {
        Mesh piece;
        piece.default_material = mat;
        piece.default_part = part;
        uint32_t n = edge.size();
        for (float z : {gauge, 0.f}) {
            uint32_t base = piece.positions.size();
            piece.positions.push_back({hub.x, hub.y, z});
            for (Vec2 q : edge) piece.positions.push_back({q.x, q.y, z});
            for (uint32_t i = 0; i < n; ++i) {
                uint32_t a = base + 1 + i, b = base + 1 + (i + 1) % n;
                if (z == 0) std::swap(a, b);
                piece.indices.insert(piece.indices.end(), {base, a, b});
            }
            if (gauge <= 0) break;
        }
        for (uint32_t i = 0; gauge > 0 && i < n; ++i) {
            Vec2 a = edge[i], b = edge[(i + 1) % n];
            uint32_t k = piece.positions.size();
            piece.positions.insert(piece.positions.end(),
                                   {{a.x, a.y, 0}, {b.x, b.y, 0}, {b.x, b.y, gauge}, {a.x, a.y, gauge}});
            piece.indices.insert(piece.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        geom_ops::compute_tangents(piece);
        add(piece);
    }

    // Round-capped stripe of film lying on the z = 0 plane.
    void stroke(Vec2 a, Vec2 b, float half, Mat mat) const {
        Poly p;
        float heading = std::atan2(b.y - a.y, b.x - a.x);
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i <= 6; ++i) {
                Vec3 d = radial(heading + (k ? kHalfPi : -kHalfPi) + kPi * i / 6, half);
                p.push_back((k ? a : b) + Vec2{d.x, d.y});
            }
        plate(p, 0, mat, (a + b) * .5f);
    }
    static float text_width(const std::string& s, float size) { return (s.size() * 5.7f - 1.7f) * size / 6; }
    // Hand each pen segment of a centered line of lettering to `draw`.
    template <class Draw> static void letters(const std::string& s, Vec2 center, float size, Draw draw) {
        float k = size / 6;
        Vec2 p = center - Vec2{text_width(s, size), size} * .5f;
        auto finish = [&](Poly line) {
            // Cut only the 45 degree elbows, so bowls turn round and stems stay square.
            for (int pass = 0; pass < 2 && line.size() > 2; ++pass) {
                bool loop = length(line.front() - line.back()) < 1e-6f;
                Poly next;
                if (!loop) next.push_back(line.front());
                for (size_t i = loop ? 0 : 1; i + 1 < line.size(); ++i) {
                    Vec2 a = i ? line[i - 1] : line[line.size() - 2], b = line[i], c = line[i + 1];
                    if (dot(b - a, c - b) > .65f * length(b - a) * length(c - b)) {
                        next.push_back(b + (a - b) * .27f);
                        next.push_back(b + (c - b) * .27f);
                    } else next.push_back(b);
                }
                next.push_back(loop ? next.front() : line.back());
                line.swap(next);
            }
            for (size_t i = 1; i < line.size(); ++i) draw(line[i - 1], line[i]);
        };
        for (char c : s) {
            Poly line;
            for (const char* q = glyph(c); *q;) {
                if (*q == ' ') {
                    finish(line);
                    line.clear();
                    ++q;
                    continue;
                }
                line.push_back(p + Vec2{(q[0] - '0') * k, (q[1] - '0') * k});
                q += 2;
            }
            finish(line);
            p.x += 5.7f * k;
        }
    }
    void text(const std::string& s, Vec2 center, float size, Mat mat, float weight = .085f) const {
        letters(s, center, size, [&](Vec2 a, Vec2 b) { stroke(a, b, weight * size, mat); });
    }
};

// Convex island plan with filleted corners, sampled counterclockwise by arc length.
struct Outline {
    struct Station {
        Vec2 p, inward;
        float s;
    };
    std::vector<Station> line;

    Outline(const Poly& corners, const std::vector<float>& fillet) {
        size_t n = corners.size();
        auto unit = [](Vec2 v) { return v / length(v); };
        for (size_t i = 0; i < n; ++i) {
            Vec2 c = corners[i], in = unit(c - corners[(i + n - 1) % n]), on = unit(corners[(i + 1) % n] - c);
            float turn = std::acos(clampf(dot(in, on), -1, 1)), r = fillet[i], t = r * std::tan(turn * .5f);
            Vec2 center = c - in * t + Vec2{-in.y, in.x} * r;
            int steps = std::max(2, int(turn * r / .11f));
            for (int k = 0; k <= steps; ++k) {
                float a = std::atan2(-in.x, in.y) + turn * k / steps;
                Vec2 d{std::cos(a), std::sin(a)};
                line.push_back({center + d * r, d * -1.f, 0});
            }
        }
        line.push_back(line.front());
        for (size_t i = 1; i < line.size(); ++i) line[i].s = line[i - 1].s + length(line[i].p - line[i - 1].p);
    }
    float span() const { return line.back().s; }
    Station sample(float s) const {
        auto it = std::lower_bound(line.begin() + 1, line.end() - 1, s, [](auto& a, float v) { return a.s < v; });
        auto a = it[-1], b = *it;
        float t = saturate((s - a.s) / std::max(1e-6f, b.s - a.s));
        Vec2 n = a.inward + (b.inward - a.inward) * t;
        return {a.p + (b.p - a.p) * t, n / length(n), s};
    }
    Poly inset(float d) const {
        Poly p;
        for (size_t i = 0; i + 1 < line.size(); ++i)
            if (Vec2 q = line[i].p + line[i].inward * d; p.empty() || length(q - p.back()) > 1e-4f) p.push_back(q);
        if (length(p.front() - p.back()) < 1e-4f) p.pop_back();
        return p;
    }
    // Signed distance in from the curb face.
    float depth(Vec2 q) const {
        float d = 1e9f;
        for (size_t i = 0; i + 1 < line.size(); ++i) d = std::min(d, dot(q - line[i].p, line[i].inward));
        return d;
    }
};

Poly clip(Poly in, const Poly& mask) {
    for (size_t k = 0; k < mask.size() && !in.empty(); ++k) {
        Vec2 a = mask[k], e = mask[(k + 1) % mask.size()] - a;
        auto side = [&](Vec2 p) { return e.x * (p.y - a.y) - e.y * (p.x - a.x); };
        Poly kept;
        for (size_t i = 0; i < in.size(); ++i) {
            Vec2 p = in[i], q = in[(i + 1) % in.size()];
            float u = side(p), v = side(q);
            if (u >= 0) kept.push_back(p);
            if ((u >= 0) != (v >= 0)) kept.push_back(p + (q - p) * (u / (u - v)));
        }
        in.swap(kept);
    }
    Poly clean;
    for (Vec2 p : in)
        if (clean.empty() || length(p - clean.back()) > 2e-4f) clean.push_back(p);
    while (clean.size() > 1 && length(clean.front() - clean.back()) < 2e-4f) clean.pop_back();
    return clean.size() < 3 ? Poly{} : clean;
}

// Offset a small convex polygon inward by e.
Poly shrink(const Poly& p, float e) {
    Poly q;
    size_t n = p.size();
    for (size_t i = 0; i < n; ++i) {
        Vec2 a = p[i] - p[(i + n - 1) % n], b = p[(i + 1) % n] - p[i];
        a = a / length(a);
        b = b / length(b);
        Vec2 u{-a.y, a.x}, v{-b.y, b.x};
        q.push_back(p[i] + (u + v) * (e / std::max(.4f, 1 + dot(u, v))));
    }
    return q;
}

struct Yard {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    const AssetParams& params;
    std::list<Mesh> shops;
    Vec3 grain;

    Yard(AssetGeometry& asset, Seed root, const EnvState& state, const AssetParams& p)
        : out(asset), seed(root), env(state), params(p), grain(Rng(root.child("grain")).unit_sphere() * 23) {}

    Frame shop(const char* name, PartId part) {
        auto& m = shops.emplace_back();
        m.name = name;
        m.default_part = part;
        return {m, part};
    }

    Mat finish(const char* name, B base, Vec3 rgb, float nir, float rough, float metal = 0, float coat = 0) {
        auto m = out.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.coat_weight = coat;
        m.coat_roughness = rough * .5f;
        m.weathering_tint = rgb * .45f + Vec3{.034f, .029f, .022f};
        if (metal > .3f) {
            m.mat_class = MaterialClass::Conductor;
            m.thermal_emissivity = .45f;
        } else {
            m.mat_class = MaterialClass::OpaqueDielectric;
            m.anisotropy = 0;
        }
        if (base == B::DefaultNeutral) {
            m.roughness_variation = .06f;
            m.moisture_darkening = .12f;
        }
        return out.custom_materials.register_material(m);
    }

    uint32_t stock(Prototype p) {
        uint32_t id = out.instances.size();
        out.instances.emplace_back().prototype_index = out.add_prototype(std::move(p));
        return id;
    }
    template <class Build> uint32_t stock(const char* name, PartId part, Build build) {
        Prototype p;
        p.name = name;
        Mesh m;
        m.name = name;
        m.default_part = part;
        build(Frame{m, part});
        p.meshes.push_back(std::move(m));
        return stock(std::move(p));
    }
    void place(uint32_t id, const Mat4& xf, const InstanceState& st = {}) { out.instances[id].add(xf, st); }

    // Anchor stud with leveling nut, washer and hex nut; the origin sits on the plate.
    uint32_t anchor_stud(PartId part, Mat steel, float r) {
        return stock("Anchor rod, washer and hex nut", part, [&](Frame f) {
            f.rod({}, Z * (.18f * r), 2.1f * r, steel, 28);
            f.lathe({{1.72f * r, .18f * r}, {1.72f * r, 1.75f * r}, {1.45f * r, 1.98f * r}, {0, 1.98f * r}}, steel, 6);
            Poly thread{{r, 1.9f * r}};
            for (int i = 0; i < 9; ++i) {
                thread.push_back({r, (2.f + .21f * i) * r});
                thread.push_back({.88f * r, (2.1f + .21f * i) * r});
            }
            thread.push_back({.78f * r, 4.f * r});
            thread.push_back({0, 4.f * r});
            f.lathe(thread, steel, 14);
        });
    }
    uint32_t hex_bolt(PartId part, Mat steel) {
        return stock("Hex-head bolt", part, [&](Frame f) {
            f.rod({}, Z * .15f, 1.12f, steel, 18);
            f.lathe({{.98f, .15f}, {.98f, .62f}, {.82f, .76f}, {0, .76f}}, steel, 6);
        });
    }
    void bolt(uint32_t id, const Mat4& frame, Vec3 p, Vec3 n, float r) {
        InstanceState st;
        Vec3 w = frame.transform_point(p);
        float rust = smoothstep(.35f, .85f, value_noise(w * 11 + grain) * (.45f + env.weathering));
        st.tint_scale = lerp(Vec3(1), {.72f, .40f, .22f}, rust * env.age);
        place(id, frame * stand(p, n) * Mat4::scale(r), st);
    }

    // Barrier curb with an integral gutter pan, saw-cut every ten feet.
    template <class Height> void curb(Frame f, const Outline& plan, Mat mat, float gutter, float width, Height top) {
        float span = plan.span();
        int bays = std::max(2, int(std::round(span / 3.05f)));
        std::vector<std::pair<float, float>> cuts;
        for (int k = 0; k < bays; ++k) {
            float s0 = span * k / bays, s1 = span * (k + 1) / bays;
            for (auto [d, cut] : {std::pair{.0f, 1.f}, {.003f, 1.f}, {.0055f, 0.f}}) cuts.push_back({s0 + d, cut});
            int n = std::max(2, int((s1 - s0) / .14f));
            for (int i = 1; i < n; ++i) cuts.push_back({lerpf(s0, s1, float(i) / n), 0});
            for (auto [d, cut] : {std::pair{.0055f, 0.f}, {.003f, 1.f}}) cuts.push_back({s1 - d, cut});
        }
        const Poly section{{width, -.30f},   {width, -.012f}, {width - .008f, 0},   {.052f, 0},      {.036f, -.004f},
                           {.023f, -.014f},  {.016f, -.032f}, {0, -1},              {-.012f, -2},    {-gutter, -3},
                           {-gutter - .006f, -4}, {-gutter - .006f, -.30f}};
        f.skin(section.size(), cuts.size(), true, mat, [&](int j, int i) {
            auto [s, cut] = cuts[i];
            auto st = plan.sample(s);
            Vec2 q = section[j];
            Vec2 xy = st.p + st.inward * q.x;
            float h = top(st.p + st.inward * .05f), z;
            if (q.y == -1) z = .022f;
            else if (q.y == -2) z = .010f;
            else if (q.y == -3) z = .014f;
            else if (q.y == -4) z = .008f;
            else z = q.y < -.1f ? q.y : std::max(.013f, h + q.y);
            float chip = .0022f * gradient_noise(Vec3{xy.x, xy.y, z} * 9 + grain);
            bool face = j > 1 && j < 9;
            Vec2 at = xy + st.inward * (face ? cut * .006f + chip : 0);
            return Vec3{at.x, at.y, z - (q.y > -2.5f && q.y > -.1f ? .007f * cut : q.y <= -2 && q.y >= -3 ? .006f * cut : 0)};
        }, .9f);
    }

    struct Tone {
        Vec3 rgb;
        float nir;
    };

    // One cast slab. The top follows the graded surface, with tooled arrises.
    template <class Height, class Shade>
    void slab(Mesh& m, PartId part, Mat mat, const Poly& cell, float gap, float bevel, float pitch, Height top,
              Shade shade) {
        if (cell.empty()) return;
        Poly lip = shrink(cell, gap * .5f), face = shrink(lip, bevel);
        auto push = [&](Vec2 p, float dz, Vec3 n) {
            m.positions.push_back({p.x, p.y, top(p) + dz});
            m.normals.push_back(n);
            Tone t = shade(p);
            float edge = dz < 0 ? .8f : 1.f;
            m.vertex_albedo.push_back(Vec4(t.rgb * edge, t.nir * edge));
            m.uvs.push_back(p);
            return uint32_t(m.positions.size() - 1);
        };
        auto triangle = [&](uint32_t a, uint32_t b, uint32_t c) {
            m.indices.insert(m.indices.end(), {a, b, c});
            m.face_materials.push_back(mat);
            m.face_parts.push_back(part);
        };
        auto normal = [&](Vec2 p) {
            constexpr float e = .02f;
            return normalize(Vec3{top(p - Vec2{e, 0}) - top(p + Vec2{e, 0}), top(p - Vec2{0, e}) - top(p + Vec2{0, e}), 2 * e});
        };
        Vec2 lo(1e9f), hi(-1e9f);
        for (Vec2 p : face) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
        int nx = std::max(1, int(std::ceil((hi.x - lo.x) / pitch))), ny = std::max(1, int(std::ceil((hi.y - lo.y) / pitch)));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                Vec2 a{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny)};
                Vec2 c{lerpf(lo.x, hi.x, float(i + 1) / nx), lerpf(lo.y, hi.y, float(j + 1) / ny)};
                auto piece = clip({a, {c.x, a.y}, c, {a.x, c.y}}, face);
                std::vector<uint32_t> id;
                for (Vec2 p : piece) id.push_back(push(p, 0, normal(p)));
                for (size_t k = 2; k < id.size(); ++k) triangle(id[0], id[k - 1], id[k]);
            }
        // Arris and side share the outline subdivision.
        for (size_t i = 0; i < lip.size(); ++i) {
            size_t e = (i + 1) % lip.size();
            Vec2 d = lip[e] - lip[i];
            int n = std::max(1, int(length(d) / pitch));
            Vec3 outward = normalize(Vec3{d.y, -d.x, 0});
            for (int k = 0; k < n; ++k) {
                float u = float(k) / n, v = float(k + 1) / n;
                Vec2 a = lip[i] + d * u, b = lip[i] + d * v;
                Vec2 c = face[i] + (face[e] - face[i]) * u, g = face[i] + (face[e] - face[i]) * v;
                Vec3 slope = normalize(outward + Z);
                uint32_t p0 = push(a, -bevel, slope), p1 = push(b, -bevel, slope), p2 = push(g, 0, slope),
                         p3 = push(c, 0, slope);
                triangle(p0, p1, p2);
                triangle(p0, p2, p3);
                uint32_t q0 = push(a, -.06f, outward), q1 = push(b, -.06f, outward), q2 = push(b, -bevel, outward),
                         q3 = push(a, -bevel, outward);
                triangle(q0, q1, q2);
                triangle(q0, q2, q3);
            }
        }
    }

    // Convex infill following the graded surface.
    template <class Height> void bed(Frame f, const Poly& edge, float pitch, Mat mat, Height top) {
        Vec2 lo(1e9f), hi(-1e9f);
        for (Vec2 p : edge) {
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y)};
        }
        Mesh m;
        m.default_material = mat;
        m.default_part = f.part;
        for (float y = lo.y; y < hi.y; y += pitch)
            for (float x = lo.x; x < hi.x; x += pitch) {
                auto cell = clip({{x, y}, {x + pitch, y}, {x + pitch, y + pitch}, {x, y + pitch}}, edge);
                uint32_t base = m.positions.size();
                for (Vec2 p : cell) {
                    m.positions.push_back({p.x, p.y, top(p)});
                    constexpr float e = .03f;
                    m.normals.push_back(normalize(Vec3{top(p - Vec2{e, 0}) - top(p + Vec2{e, 0}),
                                                       top(p - Vec2{0, e}) - top(p + Vec2{0, e}), 2 * e}));
                }
                for (uint32_t k = 2; k < cell.size(); ++k)
                    m.indices.insert(m.indices.end(), {base, base + k - 1, base + k});
            }
        geom_ops::compute_tangents(m);
        f.add(m);
    }

    std::vector<uint32_t> tufts;
    void turf_stock(PartId part) {
        float dormant = saturate(std::abs(env.season - .42f) * 2.3f - .25f);
        for (int k = 0; k < 5; ++k) {
            Prototype p;
            p.name = "Turf tuft";
            CurveSet live, dry;
            live.part = dry.part = part;
            live.material = mat_id(B::LiveGrass);
            dry.material = mat_id(B::DryGrass);
            for (int i = 0; i < 46; ++i) {
                Rng r(seed.child("blade", k * 100 + i));
                Vec2 d = r.disk();
                Vec3 base{d.x * .055f, d.y * .055f, -.012f};
                float h = r.range(.035f, .085f), w = r.range(.0009f, .0019f), bow = r.range(.2f, .9f), a = r.uniform() * kTwoPi;
                Vec3 lean = radial(a, h * bow);
                float tint = r.range(-.7f, .7f);
                auto& set = r.chance(.12f + .7f * dormant) ? dry : live;
                set.add_strand({base, base + lean * .3f + Z * (h * .6f), base + lean + Z * h}, {w, w * .8f, .0001f}, tint);
            }
            if (!live.empty()) p.curves.push_back(std::move(live));
            if (!dry.empty()) p.curves.push_back(std::move(dry));
            tufts.push_back(stock(std::move(p)));
        }
    }
    void tuft(Vec3 p, Rng& r, float size, float gain = 1) {
        InstanceState st;
        float patch = gradient_noise(p * .9f + grain), yaw = r.uniform() * kTwoPi;
        st.tint_scale = Vec3{1 + .28f * patch, 1 + .08f * patch, 1} * (gain * r.range(.78f, 1.2f));
        int kind = r.range_int(0, int(tufts.size()) - 1);
        place(tufts[kind], Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(size), st);
    }

    void close(double mass, float ao_radius = 1.2f) {
        for (auto& m : shops)
            if (!m.empty()) out.meshes.push_back(std::move(m));
        std::erase_if(out.curves, [](auto& c) { return c.empty(); });
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = ao_radius;
        geom_ops::populate_surface_attrs(out, bake);
        // Paving sheds water to the gutter, so rising damp does not apply to it.
        for (auto& m : out.meshes)
            for (size_t i = 0; i < m.triangle_count(); ++i)
                if (auto& kind = out.parts[m.face_parts.empty() ? m.default_part : m.face_parts[i]].semantic_class; kind == "road.curb" || kind == "road.sidewalk" || kind == "road.pavement")
                    for (int k = 0; k < 3; ++k) m.attrs[m.indices[3 * i + k]].height_above_ground = 1;
        for (auto& m : out.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = mass;
    }

    static constexpr int flats = 12;
    static constexpr float caisson = .82f, plinth = .48f, apron = 1.95f, ringR = .74f;
    float height, ringZ;
    bool corten;
    Mat steel, zinc, housing, alloy, concrete, pave, joint, glass, mirror, lampMat, dark, cable, white, red, film, snow, lichen;
    PartId pole, footing, door, crown, ring, flood, optic, electric, pad, verge, tag;
    uint32_t stud, hex;

    void palette() {
        corten = params.get_string("finish", "corten") != "galvanized";
        float w = env.weathering;
        zinc = finish("highmast_galvanized", B::GalvanizedSteel, lerp({.39f, .40f, .40f}, {.26f, .27f, .27f}, w), .26f, .5f, .58f);
        steel = corten ? finish("highmast_weathering_steel", B::GalvanizedSteel, lerp({.150f, .062f, .028f}, {.066f, .034f, .023f}, env.age), .165f, .8f) : zinc;
        housing = finish("highmast_floodlight_housing", B::DefaultNeutral, lerp({.30f, .31f, .315f}, {.25f, .25f, .245f}, w), .35f, .45f, 0, .2f);
        alloy = finish("highmast_cast_aluminum", B::GalvanizedSteel, {.38f, .385f, .39f}, .40f, .46f, .55f);
        concrete = finish("highmast_caisson_concrete", B::LimeMortar, {.246f, .234f, .208f}, .272f, .84f);
        pave = finish("highmast_broomed_apron", B::LimeMortar, {.232f, .219f, .193f}, .258f, .88f);
        joint = finish("highmast_joint_soil", B::SierraSoil, {.060f, .052f, .038f}, .11f, .95f);
        lichen = mat_id(B::GravelRoad);
        dark = mat_id(B::DarkInterior);
        cable = finish("highmast_cable_jacket", B::DefaultNeutral, {.016f, .016f, .017f}, .03f, .6f);
        white = finish("highmast_label_white", B::DefaultNeutral, {.67f, .68f, .66f}, .7f, .4f, 0, .2f);
        red = finish("highmast_danger_red", B::DefaultNeutral, lerp({.46f, .022f, .016f}, {.40f, .075f, .055f}, w), .5f, .42f, 0, .2f);
        film = finish("highmast_label_black", B::DefaultNeutral, {.013f, .013f, .013f}, .03f, .45f);
        snow = finish("highmast_settled_snow", B::DefaultNeutral, {.83f, .86f, .91f}, .75f, .86f);
        mirror = finish("highmast_specular_reflector", B::DefaultNeutral, {.78f, .79f, .79f}, .8f, .16f, .92f);
        lampMat = finish("highmast_lamp_envelope", B::DefaultNeutral, {.72f, .70f, .62f}, .7f, .2f, 0, .5f);
        glass = mat_id(B::ArchitecturalGlass);
    }

    void parts() {
        pole = out.register_part("Twelve-sided mast", "road.high_mast");
        footing = out.register_part("Drilled caisson and anchorage", "road.foundation");
        door = out.register_part("Winch access door", "road.access_door");
        crown = out.register_part("Headframe and sheaves", "road.headframe");
        // Part 5 carries special pavement shading in the renderer.
        ring = out.register_part("Lowering ring", "road.luminaire_ring");
        flood = out.register_part("Cutoff floodlights", "road.floodlight");
        optic = out.register_part("Floodlight optics", "road.luminaire_optic");
        electric = out.register_part("Electrical service", "road.electrical");
        pad = out.register_part("Maintenance apron", "road.pavement");
        verge = out.register_part("Interchange turf", "ground.grass");
        tag = out.register_part("Asset labels", "road.label");
    }

    // Corner radius of the brake-formed shaft, stepping out where each upper
    // section telescopes over the one below.
    float bore(float z) const {
        float t = saturate((z - plinth) / (height - plinth));
        float lap = z > .70f * height ? .011f : z > .36f * height ? .0055f : 0;
        return lerpf(.335f, .118f, t) + lap;
    }
    float skinAt(float z, float a) const { return bore(z) * facet(a, flats); }

    void ground() {
        auto terrain = [](Vec2) { return .0f; };
        Outline plan({{apron, -apron}, {apron, apron}, {-apron, apron}, {-apron, -apron}}, {.06f, .06f, .06f, .06f});
        bed(shop("Apron joint fill", pad), plan.inset(0), .25f, joint, [](Vec2) { return .052f; });
        auto& m = shops.emplace_back();
        m.name = "Maintenance apron panels";
        m.default_material = pave;
        m.default_part = pad;
        auto field = plan.inset(0);
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                Rng r(seed.child("panel", (j + 1) * 3 + i + 1));
                constexpr float p = 2 * apron / 3;
                float x = (i - .5f) * p, y = (j - .5f) * p, tone = r.range(.90f, 1.08f), rock = r.range(-.003f, .003f), roll = r.range(-.003f, .003f);
                slab(m, pad, pave, clip({{x, y}, {x + p, y}, {x + p, y + p}, {x, y + p}}, field), .014f, .007f, .075f,
                     [&](Vec2 q) { return .070f + rock * (q.x - x) + roll * (q.y - y); },
                     [&](Vec2 q) {
                         Vec3 v{q.x, q.y, 0};
                         float d = length(q), a = std::atan2(q.y, q.x);
                         float blot = fbm(v * 1.5f + grain, 4), speck = gradient_noise(v * 24 + grain);
                         // Iron-rich runoff leaves rays below the bare steel base plate.
                         float ray = .45f + .55f * value_noise(radial(a, 5.5f) + grain);
                         float run = corten ? env.weathering * smoothstep(1.75f, .80f, d + .55f * (1 - ray)) * ray : 0;
                         float edge = smoothstep(.16f, 0, plan.depth(q)) * .20f;
                         float g = tone * (1 + .26f * blot + .06f * speck - edge);
                         return Tone{lerp(Vec3{.232f, .219f, .193f} * g, {.150f, .072f, .034f}, .80f * run), lerpf(.258f * g, .19f, .8f * run)};
                     });
            }
        // Apron side walls below grade.
        auto side = shop("Apron edge", pad);
        for (float s : sides) {
            side.box({s * (apron - .055f), 0, -.105f}, {.10f, 2 * apron - .012f, .27f}, concrete, .004f);
            side.box({0, s * (apron - .055f), -.105f}, {2 * apron - .23f, .10f, .27f}, concrete, .004f);
        }
        // Gravel mow strip keeps string trimmers off the concrete.
        std::vector<uint32_t> stone;
        for (int k = 0; k < 5; ++k) {
            RockOptions o;
            o.subdivisions = 1;
            o.material = k % 2 ? mat_id(B::GravelRoad) : mat_id(B::SierraGranite);
            o.part = pad;
            Prototype p;
            p.name = "Mow strip stone";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("stone", k), Vec3(1), o));
            stone.push_back(stock(std::move(p)));
        }
        constexpr float strip = apron + .42f;
        Outline border({{strip, -strip}, {strip, strip}, {-strip, strip}, {-strip, -strip}}, {.2f, .2f, .2f, .2f});
        auto base = shop("Mow strip fines", pad);
        bed(base, border.inset(0), .15f, lichen, [](Vec2 p) { return .014f + .004f * std::sin(9 * p.x) * std::sin(8 * p.y); });
        auto seats = geom_ops::poisson_disk(seed.child("gravel"), {-strip, -strip}, {strip, strip}, .030f);
        for (size_t i = 0; i < seats.size(); ++i) {
            Vec2 p = seats[i];
            float out_ = std::max(std::abs(p.x), std::abs(p.y)) - apron;
            Rng r(seed.child("pebble", i));
            if (out_ < .012f || border.depth(p) < .01f || !r.chance(.94f - .5f * smoothstep(.10f, 0, border.depth(p)))) continue;
            float k = r.range(.011f, .024f), yaw = r.uniform() * kTwoPi, ky = r.range(.6f, .95f), kz = r.range(.45f, .75f);
            InstanceState st;
            st.tint_scale = Vec3(r.range(.55f, 1.15f));
            place(stone[i % stone.size()], Mat4::translation({p.x, p.y, .018f}) * Mat4::rotation_z(yaw) * Mat4::scale({k, k * ky, k * kz}), st);
        }
        // Turf feathers out into the surrounding infield.
        turf_stock(verge);
        constexpr float reach = 5.6f;
        auto sward = geom_ops::poisson_disk(seed.child("sward"), {-reach, -reach}, {reach, reach}, .088f);
        for (size_t i = 0; i < sward.size(); ++i) {
            Vec2 p = sward[i];
            float inner = -border.depth(p), outer = reach - length(p);
            Rng r(seed.child("turf", i));
            float patch = gradient_noise(Vec3{p.x, p.y, 0} * .9f + grain);
            if (inner < -.05f || !r.chance(sq(saturate(outer / 3.2f)) * (.92f + .3f * patch) * smoothstep(-.06f, .10f, inner))) continue;
            tuft({p.x, p.y, terrain(p)}, r, r.range(1.1f, 1.9f) * (1 + .4f * patch) * lerpf(.6f, 1, saturate(outer / 2.2f)), lerpf(1.75f, 1.25f, saturate(outer / 3)));
        }
    }

    void foundation() {
        auto f = shop("Drilled caisson", footing);
        f.lathe({{caisson, -1.8f}, {caisson, plinth - .11f}, {caisson - .010f, plinth - .092f}, {caisson - .048f, plinth - .054f}, {caisson - .058f, plinth - .050f}, {0, plinth - .050f}}, concrete, 72,
                [&](float a, int j) { return 1 + .0016f * gradient_noise(radial(a, 6) + Z * float(j) + grain); });
        // Tubular form seam rings.
        f.lathe({{caisson - .002f, .245f}, {caisson + .0035f, .249f}, {caisson - .002f, .254f}}, concrete, 72);
        f.lathe({{.47f, plinth - .052f}, {.44f, plinth - .003f}, {.2f, plinth - .003f}}, joint, 60);
        constexpr float t = .062f;
        f.lathe({{.545f, plinth - .002f}, {.548f, plinth}, {.548f, plinth + t - .003f}, {.545f, plinth + t}, {.20f, plinth + t}}, steel, 72);
        // Complete-penetration weld with a reinforcing fillet around the flats.
        f.lathe({{.372f, plinth + t - .001f}, {.352f, plinth + t + .016f}, {.336f, plinth + t + .040f}}, steel, flats * 8, [](float a, int) { return facet(a, flats); });
        for (int k = 0; k < 10; ++k) {
            float a = kTwoPi * (k + .5f) / 10;
            Vec3 p = radial(a, .462f) + Z * (plinth + t);
            f.rod(p - Z * .13f, p, .0215f, zinc, 14);
            f.at(p - Z * (t + .034f)).lathe({{.040f, 0}, {.040f, .033f}}, zinc, 6);
            place(stud, Mat4::translation(p) * Mat4::rotation_z(a * 3) * Mat4::scale(1.f));
        }
        // Expanded-metal rodent screen between the leveling nuts.
        f.rod(radial(.2f, .60f) + Z * (plinth - .10f), radial(.2f, .60f) + Z * (plinth - .04f), .016f, zinc, 16);
        CurveSet lead;
        lead.name = "Bonding jumper";
        lead.type = CurveSet::CurveType::RoundBSpline;
        lead.material = finish("highmast_bare_copper", B::GalvanizedSteel, {.26f, .135f, .062f}, .34f, .5f, .6f);
        lead.part = electric;
        lead.add_strand({radial(2.1f, .33f) + Z * (plinth + .16f), radial(2.1f, .44f) + Z * (plinth + .13f), radial(2.12f, .70f) + Z * (plinth + .02f), radial(2.14f, .835f) + Z * (plinth - .10f), radial(2.15f, .845f) + Z * .06f, radial(2.15f, .86f) - Z * .2f},
                        std::vector<float>(6, .0065f));
        out.curves.push_back(std::move(lead));
    }

    void mast() {
        auto f = shop("Telescoping mast", pole);
        float z0 = plinth + .06f;
        for (auto [a, b] : {std::pair{z0, .36f * height + .001f}, {.36f * height - .52f, .70f * height + .001f}, {.70f * height - .40f, height}}) {
            float shift = a > .6f * height ? .011f : a > z0 ? .0055f : 0;
            int rows = int((b - a) * 7);
            Poly wall;
            for (int i = 0; i <= rows; ++i) {
                float z = lerpf(a, b, float(i) / rows), t = saturate((z - plinth) / (height - plinth));
                wall.push_back({lerpf(.335f, .118f, t) + shift, z});
            }
            if (shift > 0) wall.insert(wall.begin(), {wall.front().x - .008f, a});
            f.lathe(wall, steel, flats * 8, [](float q, int) { return facet(q, flats); });
        }
        // Longitudinal seam welds, one per section, on alternating flats.
        for (int k = 0; k < 3; ++k) {
            float za = k == 0 ? 2.3f : k == 1 ? .36f * height : .70f * height, zb = k == 0 ? .36f * height - .55f : k == 1 ? .70f * height - .45f : height - .3f;
            float a = kTwoPi * (2 * k + 1.5f) / flats;
            f.rod(radial(a, skinAt(za + .01f, a) - .001f) + Z * za, radial(a, skinAt(zb, a) - .001f) + Z * zb, .0038f, steel, 8);
        }

        // Winch access door in a welded, heavy-walled frame.
        float a = kTwoPi * 3 / flats, z = plinth + .98f;
        auto d = f.as(door).facing(radial(a, skinAt(z, a)) + Z * z, radial(a) + Z * .0f);
        constexpr float w = .30f, h = .82f;
        d.at(Z * -.075f).plate(rounded_rect(w, h, .11f, 10), .092f, steel);
        d.at(Z * .0172f).plate(rounded_rect(w - .030f, h - .030f, .097f, 10), .0008f, dark);
        d.at(Z * .018f).plate(rounded_rect(w - .040f, h - .040f, .092f, 10), .007f, steel);
        for (float s : sides) {
            d.rod({-w * .5f + .004f, s * .25f - .045f, .024f}, {-w * .5f + .004f, s * .25f + .045f, .024f}, .012f, zinc, 16);
            d.box({-w * .5f + .036f, s * .25f, .026f}, {.062f, .070f, .006f}, zinc, .001f);
            bolt(hex, d.xf, {w * .5f - .045f, s * .27f, .025f}, Z, .010f);
        }
        d.box({w * .5f - .042f, 0, .031f}, {.034f, .11f, .012f}, zinc, .003f);
        d.box({w * .5f - .042f, -.055f, .046f}, {.044f, .040f, .020f}, alloy, .004f);
        d.bend({{w * .5f - .056f, -.036f, .046f}, {w * .5f - .056f, -.010f, .046f}, {w * .5f - .042f, .002f, .046f}, {w * .5f - .028f, -.010f, .046f}, {w * .5f - .028f, -.036f, .046f}}, {.0035f}, zinc, 10);
        auto warn = d.as(tag).at({-.015f, .20f, .0255f});
        warn.plate(rounded_rect(.165f, .118f, .006f), .0008f, white);
        warn.at({0, .036f, .001f}).plate(rounded_rect(.155f, .036f, .004f), .0006f, red);
        warn.at({0, .036f, .0022f}).text("DANGER", {}, .021f, white, .09f);
        warn.at(Z * .0016f).text("HIGH VOLTAGE", {0, .000f}, .0115f, film);
        warn.at(Z * .0016f).text("STAND CLEAR OF", {0, -.022f}, .0095f, film);
        warn.at(Z * .0016f).text("LOWERING RING", {0, -.040f}, .0095f, film);
        auto id = f.as(tag).facing(radial(a, skinAt(2.35f, a) + .002f) + Z * 2.35f, radial(a));
        id.plate(rounded_rect(.135f, .22f, .008f), .002f, white);
        id.at(Z * .0026f).text("HM", {0, .050f}, .058f, film, .09f);
        id.at(Z * .0026f).text(params.get_string("mast_id", "27"), {0, -.040f}, .070f, film, .09f);
    }

    void service() {
        // Fused disconnect and contactor on a strut frame beside the apron door.
        auto f = shop("Electrical service pedestal", electric).at({-1.28f, .92f, .070f}).with(Mat4::rotation_z(.0f));
        for (float s : sides) {
            f.box({s * .27f, 0, .78f}, {.041f, .041f, 1.72f}, zinc, .003f);
            f.box({s * .27f, 0, .006f}, {.15f, .15f, .012f}, zinc, .002f);
            for (float t : sides)
                for (float u : sides) bolt(hex, f.xf, {s * .27f + t * .052f, u * .052f, .012f}, Z, .008f);
        }
        for (float z : {.72f, 1.12f, 1.48f}) f.box({0, .030f, z}, {.66f, .022f, .041f}, zinc, .003f);
        auto box = f.facing({-.075f, .041f, 1.14f}, Y);
        box.box({0, 0, .115f}, {.44f, .62f, .23f}, alloy, .010f);
        box.box({0, 0, .2315f}, {.428f, .608f, .003f}, dark, 0);
        box.box({0, 0, .238f}, {.448f, .628f, .014f}, alloy, .005f);
        box.box({0, .325f, .130f}, {.47f, .016f, .30f}, alloy, .004f);
        for (float s : sides) {
            box.rod({-.224f, s * .21f - .04f, .236f}, {-.224f, s * .21f + .04f, .236f}, .008f, zinc, 12);
            box.box({.222f, s * .19f, .232f}, {.018f, .040f, .030f}, zinc, .003f);
        }
        box.as(tag).at({0, .12f, .2455f}).plate(rounded_rect(.17f, .095f, .006f), .0008f, white);
        box.as(tag).at({0, .144f, .2468f}).plate(rounded_rect(.16f, .034f, .004f), .0006f, red);
        box.as(tag).at({0, .144f, .2480f}).text("DANGER", {}, .021f, white, .09f);
        box.as(tag).at({0, .103f, .2468f}).text("480 VOLTS", {}, .019f, film, .09f);
        auto sw = f.facing({.225f, .041f, 1.20f}, Y);
        sw.box({0, 0, .070f}, {.145f, .31f, .14f}, alloy, .008f);
        sw.box({.082f, .02f, .078f}, {.020f, .055f, .055f}, dark, .004f);
        sw.with(Mat4::translation({.098f, .055f, .080f}) * Mat4::rotation_z(-.25f)).box({}, {.014f, .13f, .022f}, red, .004f);
        // Rigid conduits sweep into grade and across to the mast.
        for (auto [x, top, r] : {std::tuple{-.18f, .84f, .030f}, {-.02f, .84f, .030f}, {.225f, 1.06f, .021f}}) {
            f.rod({x, .13f, -.12f}, {x, .13f, top}, r, zinc, 24);
            f.rod({x, .13f, top - .035f}, {x, .13f, top}, r + .009f, zinc, 8);
            f.rod({x, .13f, .30f}, {x, .13f, .345f}, r + .006f, zinc, 28);
            f.box({x, .075f, .72f}, {2 * r + .035f, .085f, .028f}, zinc, .003f);
        }
        f.rod({.02f, .05f, 1.46f}, {.02f, .05f, 1.60f}, .014f, zinc, 14);
        f.at({.02f, .05f, 1.60f}).lathe({{.040f, 0}, {.040f, .050f}, {.032f, .060f}, {0, .062f}}, finish("highmast_photocontrol_shell", B::DefaultNeutral, {.03f, .07f, .16f}, .22f, .38f, 0, .3f), 28);
        if (env.snow_load > .05f) box.box({0, .335f + .05f * env.snow_load, .125f}, {.44f, .11f * env.snow_load, .26f}, snow, .04f * env.snow_load);
    }

    // Shoebox floodlight: +X outboard, the flat lens faces the ground.
    void floodlight(Frame g) {
        constexpr float w = .46f, l = .60f, h = .24f;
        g.rod({-.52f, 0, 0}, {-.20f, 0, 0}, .030f, steel, 22);
        g.box({-.255f, 0, 0}, {.115f, .105f, .100f}, housing, .012f);
        for (float s : sides) g.rod({-.255f, s * .032f, .05f}, {-.255f, s * .032f, .066f}, .011f, zinc, 6);
        // Drawn housing with drafted walls and generous corner radii.
        auto rect = rounded_rect(1, 1, .16f, 7);
        const Vec2 lift[] = {{.90f, h * .5f + .012f}, {.97f, h * .5f - .004f}, {1.0f, h * .5f - .040f}, {1.03f, -h * .5f + .02f}, {1.075f, -h * .5f + .016f}, {1.075f, -h * .5f - .012f}, {1.0f, -h * .5f - .012f}, {.955f, -h * .5f + .004f}};
        int n = rect.size();
        auto shell = [&](Frame f, Mat mat, const std::vector<Vec2>& rows) {
            f.skin(rows.size(), n, true, mat, [&](int j, int i) {
                Vec2 p = rect[n - 1 - i];
                return Vec3{.10f + p.x * l * rows[j].x, p.y * w * rows[j].x, rows[j].y};
            });
        };
        shell(g, housing, {lift, lift + std::size(lift)});
        g.at({.10f, 0, h * .5f + .0115f}).with(Mat4::scale({l * .901f, w * .901f, 1})).plate(rect, .0008f, housing);
        for (int i = 0; i < 9; ++i) g.box({.10f + (i - 4) * .046f, 0, h * .5f + .026f}, {.007f, w * .74f, .030f}, housing, .002f);
        g.box({.10f + l * .545f, 0, -h * .5f + .004f}, {.026f, .075f, .042f}, zinc, .004f);
        // Segmented reflector, arc tube and clear tempered lens.
        shell(g.as(optic), mirror, {{.95f, -h * .5f + .004f}, {.86f, -.02f}, {.62f, .055f}, {.28f, .082f}, {.0f, .085f}});
        g.as(optic).bend({{-.05f, 0, .000f}, {.02f, 0, -.004f}, {.10f, 0, -.008f}, {.18f, 0, -.004f}, {.22f, 0, 0}}, {.020f, .038f, .048f, .036f, .012f}, lampMat, 20);
        g.as(optic).at({.10f, 0, -h * .5f + .001f}).with(Mat4::scale({l * .955f, w * .955f, 1})).plate(rect, 0, glass);
    }

    void headgear() {
        auto f = shop("Headframe", crown);
        float r = bore(height);
        f.lathe({{r + .004f, height - .10f}, {r + .030f, height - .098f}, {r + .030f, height - .02f}, {r + .062f, height - .016f}, {r + .062f, height + .004f}, {0, height + .004f}}, steel, 48);
        // Three sheave arms carry the hoist cables outside the shaft.
        for (int k = 0; k < 3; ++k) {
            float a = kTwoPi * (k + .25f) / 3;
            auto g = f.with(Mat4::translation(Z * (height + .06f)) * Mat4::rotation_z(a));
            for (float s : sides) g.box({.24f, s * .036f, .010f}, {.52f, .010f, .125f}, zinc, .002f);
            for (float x : {.09f, .445f}) {
                g.with(Mat4::translation({x, .024f, .012f}) * Mat4::rotation_x(kHalfPi)).lathe({{.070f, 0}, {.070f, .008f}, {.058f, .017f}, {.058f, .031f}, {.070f, .040f}, {.070f, .048f}, {0, .048f}}, alloy, 36);
                g.rod({x, -.058f, .012f}, {x, .058f, .012f}, .013f, zinc, 6);
            }
            CurveSet rope;
            rope.name = "Hoist cable";
            rope.type = CurveSet::CurveType::RoundBSpline;
            rope.material = zinc;
            rope.part = crown;
            Vec3 d = radial(a);
            rope.add_strand({d * .09f + Z * (height + .131f), d * .28f + Z * (height + .131f), d * .445f + Z * (height + .131f), d * .503f + Z * (height + .10f), d * .512f + Z * (height + .02f),
                             d * .512f + Z * (.5f * (height + ringZ)), d * .512f + Z * (ringZ + .20f), d * .512f + Z * (ringZ + .06f)}, std::vector<float>(8, .0052f));
            out.curves.push_back(std::move(rope));
        }
        // Spun weather hood and air terminal.
        f.lathe({{.60f, height + .142f}, {.605f, height + .148f}, {.59f, height + .185f}, {.52f, height + .250f}, {.36f, height + .315f}, {.17f, height + .350f}, {.060f, height + .358f}, {.055f, height + .40f}, {.022f, height + .415f}}, alloy, 72);
        f.lathe({{.585f, height + .150f}, {.50f, height + .225f}, {.30f, height + .30f}, {0, height + .33f}}, alloy, 48);
        f.rod(Z * (height + .36f), Z * (height + 1.32f), .0095f, alloy, 14);
        f.rod(Z * (height + 1.32f), Z * (height + 1.42f), .0095f, alloy, 14, .0006f);
        f.rod(Z * (height + .43f), Z * (height + .47f), .018f, alloy, 6);

        auto g = shop("Luminaire lowering ring", ring).at(Z * ringZ);
        // Rolled channel ring, toe outward, with a welded wireway above it.
        g.lathe({{ringR + .052f, -.075f}, {ringR + .052f, -.067f}, {ringR + .008f, -.063f}, {ringR + .008f, .063f}, {ringR + .052f, .067f}, {ringR + .052f, .075f}, {ringR, .075f}, {ringR, -.075f}, {ringR + .052f, -.075f}}, steel, 96);
        g.lathe({{ringR - .115f, .008f}, {ringR - .115f, .062f}, {ringR - .012f, .062f}, {ringR - .012f, .008f}, {ringR - .115f, .008f}}, zinc, 96);
        float shaft_r = bore(ringZ);
        for (int k = 0; k < 3; ++k) {
            float a = kTwoPi * (k + .25f) / 3;
            auto lug = g.with(Mat4::rotation_z(a));
            lug.box({.57f, 0, .040f}, {.40f, .075f, .014f}, zinc, .002f);
            lug.rod({.512f, 0, .03f}, {.512f, 0, .11f}, .020f, zinc, 18);
            // Spring-loaded centering arms ride the shaft on rubber rollers.
            auto guide = g.with(Mat4::rotation_z(a + kPi / 3));
            for (float s : sides) guide.bend({{ringR + .01f, s * .055f, -.02f}, {.5f * (ringR + shaft_r) + .03f, s * .055f, -.13f}, {shaft_r + .052f, s * .055f, -.20f}}, {.011f}, zinc, 12);
            guide.rod({shaft_r + .046f, -.075f, -.20f}, {shaft_r + .046f, .075f, -.20f}, .040f, cable, 24);
        }
        int count = int(std::round(clampf(params.get_float("fixtures", 8), 4, 12)));
        for (int k = 0; k < count; ++k) {
            Rng r_(seed.child("aim", k));
            float a = kTwoPi * (k + .5f) / count, tilt = r_.range(-.025f, .025f), skew = r_.range(-.03f, .03f);
            skew += env.wind_damage * r_.range(-.35f, .35f);
            auto mountF = g.with(Mat4::rotation_z(a));
            mountF.box({ringR + .012f, 0, 0}, {.018f, .15f, .15f}, zinc, .002f);
            for (float s : sides)
                for (float t : sides) bolt(hex, mountF.xf, {ringR + .021f, s * .052f, t * .045f}, X, .009f);
            floodlight(mountF.as(flood).with(Mat4::translation({ringR + .52f, 0, .0f}) * Mat4::rotation_y(-.05f + tilt) * Mat4::rotation_x(skew)));
        }
        // Weatherproof distribution box and the power cord dropping into the shaft.
        auto jb = g.with(Mat4::rotation_z(kTwoPi * .5f / 3));
        jb.box({ringR - .09f, 0, .155f}, {.17f, .26f, .18f}, alloy, .010f);
        CurveSet cord;
        cord.name = "Ring power cord";
        cord.type = CurveSet::CurveType::RoundBSpline;
        cord.material = cable;
        cord.part = ring;
        auto at = [&](Vec3 p) { return jb.xf.transform_point(p); };
        cord.add_strand({at({ringR - .09f, 0, .24f}), at({ringR - .10f, 0, .34f}), at({.52f, 0, .52f}), at({.36f, 0, .60f}), at({.20f, 0, height - ringZ + .02f}), at({.10f, 0, height - ringZ + .08f})}, std::vector<float>(6, .012f));
        if (ringZ > height - 1.5f) out.curves.push_back(std::move(cord));
    }

    void build() {
        height = clampf(params.get_float("height", 28), 18, 45);
        // 0 latches the ring at the headframe, 1 brings it down to service height.
        float lowered = clampf(params.get_float("ring_lowered", 0), 0, 1);
        ringZ = lerpf(height - .72f, 2.75f, lowered);
        parts();
        palette();
        stud = anchor_stud(footing, zinc, .0215f);
        hex = hex_bolt(footing, zinc);
        ground();
        foundation();
        mast();
        service();
        headgear();

        CutoutVolume grade;
        grade.half_extents = {apron + .45f, apron + .45f, 1};
        grade.blend_width = 3;
        grade.surface_material = lichen;
        out.cutouts.push_back(grade);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 60;
        hint.slope_deg = 0;
        hint.relief_amplitude = .10f;
        hint.ground_material = hint.accent_material = mat_id(B::MossLichen);
        hint.accent_radius = 4;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 1.6f * height;
        hint.preferred_target_z = .75f * height;
        close(2400 * kPi * sq(caisson) * 6.5 + 7850 * kTwoPi * .22 * .0075 * height + 8 * 30 + 260 + 2400 * sq(2 * apron) * .15, 2);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "high_mast_interchange_light";
    out.category = "structure.road";
    Yard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("high_mast_interchange_light", "structure.road",
                    "Twelve-sided interchange high mast with lowering ring, eight cutoff floodlights, winch door and drilled caisson",
                    generate_asset)
