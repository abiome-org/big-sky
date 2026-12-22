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
    void ring(Vec3 a, Vec3 b, float inner, float outer, Mat mat, int n = 32) const {
        aimed(a, b - a).add(geom_ops::make_hollow_cylinder(inner, outer, length(b - a), n, 1, mat, part));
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

    // Thermoplastic marking. Tires expose the asphalt through the binder, so
    // the film is a reflectance blend rather than a hard-edged decal.
    void marking(Mesh& m, PartId part, Mat paint, Vec2 lo, Vec2 hi, Vec3 rgb, float nir, float z = .0045f) {
        constexpr float pitch = .022f;
        int nx = std::max(2, int((hi.x - lo.x) / pitch)), ny = std::max(2, int((hi.y - lo.y) / pitch));
        uint32_t base = m.positions.size();
        for (int j = 0; j <= ny; ++j)
            for (int i = 0; i <= nx; ++i) {
                Vec3 p{lerpf(lo.x, hi.x, float(i) / nx), lerpf(lo.y, hi.y, float(j) / ny), z};
                float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
                float patch = fbm(p * 1.7f + grain, 3), chip = gradient_noise(p * 19 + grain) + .6f * gradient_noise(p * 47);
                float loss = smoothstep(.62f, 1.05f, .55f * env.weathering + .75f * patch + .62f * chip + .24f * smoothstep(.03f, 0, edge));
                float dirt = 1 - .22f * env.weathering * (.6f + patch);
                m.positions.push_back(p + Vec3{.0025f * chip * (edge <= 1e-4f), .0025f * chip * (edge <= 1e-4f), 0});
                m.normals.push_back(Z);
                m.uvs.push_back({p.x, p.y});
                m.vertex_albedo.push_back(Vec4(lerp(rgb * dirt, Vec3(.062f), loss), lerpf(nir * dirt, .085f, loss)));
                if (i == nx || j == ny) continue;
                uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                for (int k = 0; k < 2; ++k) {
                    m.face_materials.push_back(paint);
                    m.face_parts.push_back(part);
                }
            }
    }

    // Overbanded crack sealant wandering along a thermal split.
    void sealant(Frame f, Mat tar, Vec2 a, Vec2 b, int index) {
        Rng r(seed.child("sealant", index));
        float phase = r.range(0, 40), half = r.range(.024f, .038f);
        Vec2 d = b - a, n = Vec2{-d.y, d.x} / length(d);
        int count = std::max(8, int(length(d) / .05f));
        f.skin(4, count + 1, false, tar, [&](int j, int i) {
            float t = float(i) / count, s = t * length(d);
            float wander = .16f * gradient_noise({s * .9f, phase, 0}) + .05f * gradient_noise({s * 4.1f, phase, 3});
            float w = half * (1 + .45f * gradient_noise({s * 7, phase, j * 3.f})) * smoothstep(0, .06f, std::min(t, 1 - t));
            constexpr float across[] = {1, .72f, -.72f, -1};
            Vec2 p = a + d * t + n * (wander + across[3 - j] * w);
            return Vec3{p.x, p.y, j % 3 ? .0052f : .0012f};
        }, -1);
    }

    // Trench repair compacted slightly proud, with a sealed joint.
    void trench_patch(Mesh& m, PartId part, Mat mix, Vec2 lo, Vec2 hi, float tone) {
        slab(m, part, mix, {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}}, .01f, .003f, .07f, [](Vec2) { return .0040f; }, [&](Vec2 p) {
            float edge = std::min({p.x - lo.x, hi.x - p.x, p.y - lo.y, hi.y - p.y});
            float g = tone * (1 + .35f * fbm(Vec3{p.x, p.y, 2} * 2.3f + grain, 4)) * (1 - .55f * smoothstep(.055f, .015f, edge));
            return Tone{Vec3{.050f, .049f, .048f} * g, .066f * g};
        });
    }

    void manhole(Frame f, Mat iron) {
        f.lathe({{.375f, -.02f}, {.375f, .004f}, {.368f, .007f}, {.318f, .007f}, {.316f, .001f}, {.309f, .001f}, {.307f, .006f}, {0, .006f}}, iron, 56);
        for (int i = -7; i <= 7; ++i)
            for (int j = -7; j <= 7; ++j) {
                Vec2 p{i * .038f, j * .038f};
                if (length(p) < .278f) f.box({p.x, p.y, .0075f}, {.021f, .021f, .0035f}, iron, .001f);
            }
        for (float s : sides) f.rod({s * .25f, 0, .005f}, {s * .25f, 0, .0098f}, .015f, mat_id(B::DarkInterior), 14);
    }

    std::vector<uint32_t> leaves, grit;

    void sweepings(PartId part, Mat leaf) {
        for (int i = 0; i < 3; ++i) {
            Rng r(seed.child("leaf shape", i));
            float curl = r.range(.15f, .55f), skew = r.range(-.25f, .25f);
            leaves.push_back(stock("Fallen leaf", part, [&](Frame f) {
                f.m.double_sided = true;
                f.skin(9, 7, false, leaf, [&](int j, int i) {
                    float v = j / 8.f, s = i / 3.f - 1;
                    float w = .034f * std::pow(std::max(0.f, std::sin(kPi * std::pow(v, .75f))), .8f) * (1 + .25f * std::sin(v * 17));
                    return Vec3{s * w + skew * .03f * v * v, .085f * (v - .5f), .003f + .016f * curl * (s * s + sq(2 * v - 1))};
                }, -1);
            }));
            RockOptions o;
            o.subdivisions = 1;
            o.material = mat_id(i ? B::SierraGranite : B::GravelRoad);
            o.part = part;
            Prototype p;
            p.name = "Street grit";
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("grit", i), Vec3(1), o));
            grit.push_back(stock(std::move(p)));
        }
    }

    // Wind and runoff collect debris along the gutter flow line.
    void gutter_litter(const Outline& plan, int fines, int foliage) {
        float autumn = std::exp(-sq((env.season - .8f) / .13f));
        foliage = int(foliage * (.4f + 7 * autumn));
        for (int i = 0; i < fines + foliage; ++i) {
            Rng r(seed.child("sweepings", i));
            auto st = plan.sample(r.uniform() * plan.span());
            bool blade = i >= fines;
            float drift = std::abs(r.normal(0, blade ? .13f : .10f)), yaw = r.uniform() * kTwoPi;
            float bank = smoothstep(-.35f, .4f, gradient_noise(Vec3{st.p.x, st.p.y, 0} * .9f + grain));
            if (!r.chance(.25f + .75f * bank)) continue;
            Vec2 p = st.p - st.inward * (drift + .008f);
            InstanceState state;
            if (blade) {
                float tone = r.range(.5f, 1.3f), warm = r.range(.8f, 1.3f), roll = r.range(-.4f, .4f), k = r.range(.5f, 1.05f);
                state.tint_scale = {tone, tone * warm, tone};
                place(leaves[i % leaves.size()], Mat4::translation({p.x, p.y, .017f}) * Mat4::rotation_z(yaw) *
                                                     Mat4::rotation_x(roll) * Mat4::scale(k), state);
            } else {
                float k = .0016f + .0055f * std::pow(r.uniform(), 3.f);
                state.tint_scale = Vec3(r.range(.35f, 1.1f));
                place(grit[i % grit.size()], Mat4::translation({p.x, p.y, .013f}) * Mat4::rotation_z(yaw) *
                                                 Mat4::scale({k, k * .8f, k * .6f}), state);
            }
        }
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

    // Main road traffic approaches along -Y, so faces look toward +Y and the
    // arm reaches over its lanes along +X. This is the far right-hand corner.
    static constexpr float walk = .15f, curbX = 1.45f, curbY = 1.55f, backX = -4.05f, backY = -3.55f;
    static constexpr float rampY = -1.95f, footing = .235f;
    float height, reach, armZ, swing;
    std::string street;
    int phase;

    Mat zinc, dull, cast, pave, joint, concrete, black, housing, border, film, green, white, orange, alloy, brushed, dark, clear, paint,
        dome, cable, leaf, snow, tar, iron, repair, red0, red1, amber0, amber1, go0, go1, button;
    PartId shaft, arm, base, signal, lens, plate, blade, ped, post, lamp, cabinet, sidewalk, kerb, stripe, debris;
    uint32_t stud, hex;

    void palette() {
        float fade = env.weathering * env.age;
        zinc = finish("signal_galvanized_shaft", B::GalvanizedSteel, lerp({.40f, .41f, .41f}, {.27f, .28f, .28f}, env.weathering), .27f, .47f, .62f);
        dull = finish("signal_galvanized_fittings", B::GalvanizedSteel, {.27f, .28f, .285f}, .24f, .52f, .58f);
        cast = finish("signal_cast_aluminum", B::GalvanizedSteel, {.36f, .37f, .37f}, .38f, .48f, .5f);
        brushed = finish("signal_cabinet_aluminum", B::GalvanizedSteel, {.47f, .48f, .485f}, .47f, .41f, .68f);
        alloy = finish("signal_arm_luminaire", B::DefaultNeutral, {.38f, .39f, .39f}, .42f, .45f, .12f, .15f);
        pave = finish("signal_broomed_walk", B::LimeMortar, {.235f, .222f, .195f}, .26f, .87f);
        joint = finish("signal_joint_grit", B::SierraSoil, {.062f, .054f, .043f}, .10f, .95f);
        concrete = finish("signal_formed_concrete", B::LimeMortar, {.250f, .237f, .210f}, .275f, .83f);
        tar = finish("signal_crack_sealant", B::DefaultNeutral, {.018f, .018f, .019f}, .028f, .46f);
        iron = finish("signal_cast_iron_cover", B::LimeMortar, {.072f, .060f, .052f}, .09f, .6f, .2f);
        repair = finish("signal_trench_asphalt", B::AsphaltWeathered, {.050f, .049f, .048f}, .066f, .9f);
        black = finish("signal_black_polycarbonate", B::DefaultNeutral, lerp({.011f, .011f, .012f}, {.034f, .034f, .034f}, fade), .035f, .5f, 0, .12f);
        housing = finish("signal_federal_yellow", B::DefaultNeutral, lerp({.66f, .345f, .012f}, {.55f, .325f, .055f}, fade), .62f, .46f, 0, .22f);
        border = finish("signal_retroreflective_border", B::DefaultNeutral, {.72f, .44f, .012f}, .63f, .36f, 0, .3f);
        film = finish("signal_black_film", B::DefaultNeutral, {.013f, .013f, .013f}, .03f, .42f);
        green = finish("signal_guide_green", B::DefaultNeutral, lerp({.005f, .145f, .058f}, {.018f, .165f, .080f}, fade), .19f, .33f, 0, .35f);
        white = finish("signal_legend_white", B::DefaultNeutral, {.70f, .71f, .69f}, .72f, .38f, 0, .25f);
        orange = finish("signal_portland_orange", B::DefaultNeutral, {.92f, .19f, .012f}, .8f, .4f);
        dark = mat_id(B::DarkInterior);
        paint = finish("road_paint", B::DefaultNeutral, {.62f, .62f, .59f}, .63f, .62f);
        dome = finish("signal_detectable_yellow", B::DefaultNeutral, lerp({.56f, .30f, .014f}, {.44f, .27f, .05f}, fade), .55f, .66f);
        cable = finish("signal_cable_jacket", B::DefaultNeutral, {.015f, .015f, .016f}, .03f, .6f);
        leaf = finish("signal_fallen_leaf", B::PineDuffLitter, {.17f, .088f, .032f}, .33f, .8f);
        snow = finish("signal_settled_snow", B::DefaultNeutral, {.83f, .86f, .91f}, .75f, .86f);
        button = finish("signal_button_yellow", B::DefaultNeutral, {.71f, .39f, .010f}, .66f, .4f, 0, .25f);
        clear = finish("signal_prismatic_refractor", B::DefaultNeutral, {.46f, .47f, .45f}, .5f, .16f, 0, .6f);
        auto glass = [&](const char* name, Vec3 rgb, float nir) { return finish(name, B::DefaultNeutral, rgb, nir, .13f, 0, .75f); };
        red0 = glass("signal_lens_red_idle", {.105f, .009f, .007f}, .24f);
        amber0 = glass("signal_lens_amber_idle", {.225f, .090f, .008f}, .30f);
        go0 = glass("signal_lens_green_idle", {.008f, .070f, .050f}, .12f);
        // Lit LED modules read as saturated discs in daylight, shaded by the visor.
        red1 = glass("signal_lens_red_lit", {.98f, .045f, .025f}, .8f);
        amber1 = glass("signal_lens_amber_lit", {.99f, .47f, .02f}, .8f);
        go1 = glass("signal_lens_green_lit", {.06f, .98f, .62f}, .5f);
    }

    void parts() {
        shaft = out.register_part("Tapered signal shaft", "road.signal_pole");
        arm = out.register_part("Cantilever mast arm", "road.signal_arm");
        base = out.register_part("Drilled footing and anchors", "road.foundation");
        signal = out.register_part("Signal head housings and visors", "road.traffic_signal");
        // Part 5 carries special pavement shading in the renderer.
        lens = out.register_part("Fresnel lenses", "road.signal_lens");
        plate = out.register_part("Louvered backplates", "road.signal_backplate");
        blade = out.register_part("Illuminated street-name sign", "road.sign");
        ped = out.register_part("Pedestrian signals", "road.pedestrian_signal");
        post = out.register_part("Push-button post", "road.pushbutton");
        lamp = out.register_part("Luminaire extension", "road.streetlight");
        cabinet = out.register_part("Controller cabinet", "road.signal_cabinet");
        sidewalk = out.register_part("Sidewalk and curb ramp", "road.sidewalk");
        kerb = out.register_part("Barrier curb and gutter", "road.curb");
        stripe = out.register_part("Crosswalk markings", "road.marking");
        debris = out.register_part("Gutter debris", "ground.litter");
    }

    // Parallel curb ramp descending toward the crosswalk on +X.
    static float grade(Vec2 p) {
        float side = saturate((1.42f - std::abs(p.y - rampY)) / .74f);
        float run = saturate(1 - (curbX - .15f - p.x) / 1.5f);
        return walk - (walk - .018f) * std::min(side, run);
    }

    float bore(float z) const { return lerpf(.172f, .122f, saturate((z - footing) / (height - footing))); }
    Vec3 along(float x) const {
        float t = saturate((x - .3f) / (reach - .3f));
        return {x, 0, armZ + .66f * (1 - std::pow(1 - t, 1.9f))};
    }
    float girth(float x) const { return lerpf(.122f, .056f, saturate((x - .3f) / (reach - .3f))); }

    void ground() {
        Outline plan({{curbX, backY}, {curbX, curbY}, {backX, curbY}, {backX, backY}}, {.45f, 2.6f, .45f, .45f});
        auto f = shop("Curb and gutter", kerb);
        curb(f, plan, concrete, .38f, .152f, [](Vec2 p) { return grade(p); });
        auto field = plan.inset(.156f);
        bed(f.as(sidewalk), plan.inset(.13f), .2f, joint, [](Vec2 p) { return grade(p) - .013f; });

        auto& m = shops.emplace_back();
        m.name = "Cast sidewalk panels";
        m.default_material = pave;
        m.default_part = sidewalk;
        constexpr float pitch = 1.14f;
        for (int j = -4; j < 3; ++j)
            for (int i = -5; i < 3; ++i) {
                Rng r(seed.child("panel", (j + 10) * 40 + i + 10));
                float x = i * pitch + .32f, y = j * pitch + .06f;
                float tone = r.range(.90f, 1.09f), warm = r.range(-.02f, .035f), rock = r.range(-.0022f, .0022f), roll = r.range(-.0022f, .0022f);
                auto cell = clip({{x, y}, {x + pitch, y}, {x + pitch, y + pitch}, {x, y + pitch}}, field);
                slab(m, sidewalk, pave, cell, .008f, .005f, .085f,
                     [&](Vec2 p) { return grade(p) + rock * (p.x - x) + roll * (p.y - y); },
                     [&](Vec2 p) {
                         Vec3 q{p.x, p.y, 0};
                         float blot = fbm(q * 1.6f + grain, 4), speck = gradient_noise(q * 22 + grain);
                         float drip = smoothstep(.75f, .28f, length(p)) * .55f + .5f * smoothstep(.95f, .55f, length(p - Vec2{-2.65f, -1.55f}));
                         float traffic = smoothstep(1.1f, .2f, std::abs(p.y - rampY)) * .14f;
                         float g = tone * (1 + .24f * blot + .07f * speck - .20f * drip * env.weathering - traffic);
                         return Tone{Vec3{.236f * (1 + warm), .223f, .196f * (1 - warm)} * g, .262f * g};
                     });
            }

        // Truncated domes, 60 mm on centre, in a cast-in detectable panel.
        auto pad = shop("Detectable warning", sidewalk);
        uint32_t bump = stock("Truncated dome", sidewalk, [&](Frame g) {
            g.lathe({{.0165f, 0}, {.0155f, .0026f}, {.0115f, .0048f}, {.0085f, .0053f}, {0, .0054f}}, dome, 12);
        });
        float x0 = curbX - .80f, x1 = curbX - .175f;
        pad.skin(9, 17, false, dome, [&](int j, int i) {
            Vec2 p{lerpf(x0, x1, j / 8.f), rampY - .61f + 1.22f * i / 16};
            return Vec3{p.x, p.y, grade(p) + .0035f};
        });
        for (int j = 0; j < 10; ++j)
            for (int i = 0; i < 20; ++i) {
                Vec2 p{x0 + .032f + j * .0605f, rampY - .575f + i * .0605f};
                InstanceState st;
                float scuff = value_noise(Vec3{p.x, p.y, 1} * 6 + grain) * env.weathering;
                st.tint_scale = Vec3(1.05f - .35f * scuff);
                float tilt = std::atan((grade({p.x + .02f, p.y}) - grade({p.x - .02f, p.y})) / .04f);
                place(bump, Mat4::translation({p.x, p.y, grade(p) + .0035f}) * Mat4::rotation_y(-tilt), st);
            }

        auto& film = shops.emplace_back();
        film.name = "Thermoplastic crosswalk";
        for (int i = 0; 2.35f + i * 1.25f < reach + .7f; ++i)
            marking(film, stripe, paint, {2.35f + i * 1.25f, rampY - 1.3f}, {2.96f + i * 1.25f, rampY + 1.3f}, {.60f, .60f, .57f}, .61f);

        auto road = shop("Pavement repairs", stripe);
        sealant(road, tar, {1.95f, 1.35f}, {8.9f, .55f}, 0);
        sealant(road, tar, {5.35f, -3.5f}, {5.0f, 1.0f}, 1);
        sealant(road, tar, {8.55f, -3.45f}, {8.75f, -.2f}, 2);
        manhole(road.at({7.25f, .95f, 0}), iron);
        auto& cut = shops.emplace_back();
        cut.name = "Conduit trench repair";
        cut.default_part = stripe;
        trench_patch(cut, stripe, repair, {1.86f, .12f}, {9.3f, .62f}, .8f);

        // Flush polymer-concrete splice box.
        auto vault = shop("Splice vault lid", sidewalk).at({-1.25f, .62f, walk});
        vault.box({0, 0, -.035f}, {.70f, .46f, .078f}, dull, .003f);
        vault.box({0, 0, -.018f}, {.665f, .425f, .05f}, concrete, .004f);
        auto lid = vault.at(Z * .0074f).with(Mat4::rotation_z(kPi));
        lid.text("TRAFFIC", {0, .055f}, .052f, joint, .07f);
        lid.text("SIGNAL", {0, -.045f}, .052f, joint, .07f);
        for (float s : sides) bolt(hex, vault.xf, {s * .30f, s * .18f, .0065f}, Z, .010f);
        gutter_litter(plan, 1500, 46);
    }

    void column() {
        auto f = shop("Signal shaft", shaft);
        Poly wall;
        for (int i = 0; i <= 60; ++i) {
            float z = lerpf(footing + .036f, height, i / 60.f);
            wall.push_back({bore(z), z});
        }
        f.lathe(wall, zinc, 72, [&](float a, int) { return 1 + .0035f * std::cos(2 * a + 1); });
        f.lathe({{bore(height) + .010f, height - .06f}, {bore(height) + .012f, height - .004f}, {.115f, height + .020f}, {.06f, height + .040f}, {0, height + .044f}}, cast, 40);
        // Longitudinal seam weld and a fillet at the base plate.
        f.rod(radial(-2.2f, bore(.4f) - .001f) + Z * .3f, radial(-2.2f, bore(height) - .001f) + Z * (height - .1f), .0028f, zinc, 8);
        f.lathe({{.205f, footing + .034f}, {.196f, footing + .041f}, {.181f, footing + .058f}, {.171f, footing + .078f}}, zinc, 64);
        // Access handhole reinforced with a rolled rim.
        auto hatch = f.facing(Vec3{-.42f, .9f, 0} * (bore(.62f) / length(Vec2{.42f, .9f})) + Z * .64f, {-.42f, .9f, 0});
        hatch.at(Z * -.014f).plate(rounded_rect(.150f, .262f, .055f), .022f, dull);
        hatch.at(Z * .004f).plate(rounded_rect(.118f, .230f, .045f), .009f, zinc);
        for (float s : sides) bolt(hex, hatch.xf, {0, s * .092f, .013f}, Z, .0075f);

        auto b = f.as(base);
        b.box(Z * (footing + .017f), {.52f, .52f, .034f}, zinc, .004f);
        b.lathe({{.455f, -1.1f}, {.455f, walk + .040f}, {.448f, walk + .050f}, {.432f, walk + .056f}, {0, walk + .056f}}, concrete, 56);
        b.lathe({{.236f, walk + .055f}, {.219f, footing}, {.10f, footing}}, joint, 40);
        for (int k = 0; k < 4; ++k) {
            Vec3 p = radial(kHalfPi * k + kPi / 4, .283f) + Z * footing;
            b.rod(p - Z * .05f, p, .019f, dull, 14);
            b.rod(p - Z * .024f, p, .034f, dull, 6);
            place(stud, Mat4::translation(p + Z * .034f) * Mat4::rotation_z(k * .7f) * Mat4::scale(1.f));
        }
    }

    void mast() {
        auto f = shop("Mast arm", arm);
        std::vector<Vec3> path;
        std::vector<float> r;
        for (int i = 0; i <= 14; ++i) {
            float x = lerpf(.295f, reach, i / 14.f);
            path.push_back(along(x));
            r.push_back(girth(x));
        }
        f.bend(path, r, zinc, 40, 3);
        Vec3 tip = along(reach), dir = normalize(tip - along(reach - .2f));
        f.rod(tip - dir * .03f, tip + dir * .012f, girth(reach) + .005f, cast, 36);
        // Simplex connection: gusseted box on the shaft, flange plates and four high-strength bolts.
        float w = bore(armZ);
        f.box({.262f, 0, armZ}, {.030f, .37f, .42f}, dull, .003f);
        f.box({.294f, 0, armZ}, {.030f, .37f, .42f}, dull, .003f);
        for (float s : sides) {
            f.box({.13f, s * (w - .012f), armZ}, {.25f, .014f, .33f}, dull, .002f);
            f.box({.13f, 0, armZ + s * .165f}, {.25f, 2 * w - .02f, .014f}, dull, .002f);
            f.ring({0, 0, armZ + s * .19f - .012f}, {0, 0, armZ + s * .19f + .012f}, w - .004f, w + .016f, dull, 48);
        }
        for (float s : sides)
            for (float t : sides) {
                bolt(stud, {}, {.309f, s * .148f, armZ + t * .172f}, X, .82f);
                bolt(hex, {}, {.247f, s * .148f, armZ + t * .172f}, X * -1, .026f);
            }
    }

    void visor(Frame f, float r) {
        constexpr int n = 41;
        auto sheet = [&](float radius, bool inner) {
            f.skin(9, n, false, black, [&](int j, int i) {
                float a = lerpf(-.27f * kPi, 1.27f * kPi, float(inner ? n - 1 - i : i) / (n - 1));
                float len = .125f + .13f * smoothstep(-.62f, .95f, std::sin(a));
                float t = j / 8.f;
                return radial(a, radius * (1 - .022f * t)) + Z * (len * t);
            }, -1);
        };
        sheet(r, false);
        sheet(r - .0032f, true);
        // Rolled lip closes the sheet edge.
        std::vector<Vec3> lip;
        for (int i = 0; i <= 20; ++i) {
            float a = lerpf(-.27f * kPi, 1.27f * kPi, i / 20.f);
            lip.push_back(radial(a, (r - .0016f) * .978f) + Z * (.125f + .13f * smoothstep(-.62f, .95f, std::sin(a))));
        }
        f.bend(lip, {.0028f}, black, 6, 2);
        f.ring({}, Z * .010f, r - .004f, r + .012f, black, 48);
    }

    void fresnel(Frame f, float r, Mat mat) {
        // Risers and lands of a moulded prismatic lens over a shallow dome.
        Poly section;
        constexpr int zones = 13;
        for (int k = 0; k < zones; ++k) {
            float a = r * (1 - float(k) / zones), b = r * (1 - (k + .86f) / zones);
            auto crown = [&](float q) { return .024f * (1 - sq(q / r)); };
            section.push_back({a, crown(a)});
            section.push_back({b, crown(b) + .0022f});
        }
        section.push_back({0, .025f});
        f.as(lens).lathe(section, mat, 48, [&](float a, int j) { return 1 + (j % 2 ? .0035f * std::cos(24 * a) : 0.f); });
    }

    void head(float x, int index) {
        Vec3 c = along(x);
        Rng r(seed.child("head", index));
        float yaw = r.range(-.035f, .035f), rest = r.range(-.006f, .006f), sway = rest + swing * r.range(-.3f, .3f), nod = r.range(-.01f, .012f);
        c.y = girth(x) + .225f;
        auto f = shop("Three-section signal head", signal).facing(c, Y).with(Mat4::rotation_y(yaw) * Mat4::rotation_z(sway) * Mat4::rotation_x(nod));
        constexpr float cell = .356f, half = cell / 2;
        const Mat lamps[3][2] = {{red0, red1}, {amber0, amber1}, {go0, go1}};
        for (int k = 0; k < 3; ++k) {
            auto g = f.at({0, (1 - k) * cell, 0});
            g.at(Z * -.150f).plate(rounded_rect(.336f, .340f, .042f), .132f, housing);
            g.at(Z * -.165f).plate(rounded_rect(.27f, .275f, .05f), .02f, housing);
            g.at(Z * -.0165f).plate(rounded_rect(.350f, .350f, .032f), .0225f, black);
            g.ring(Z * .004f, Z * .013f, .152f, .172f, black, 48);
            g.at(Z * .005f).plate(rounded_rect(.31f, .31f, .15f, 10), .001f, dark);
            fresnel(g.at(Z * .006f), .151f, lamps[k][k == phase]);
            visor(g.at(Z * .012f), .163f);
            for (float s : sides) {
                g.rod({-.178f, s * .11f - .028f, -.012f}, {-.178f, s * .11f + .028f, -.012f}, .0085f, black, 10);
                g.box({.178f, s * .11f, -.006f}, {.014f, .024f, .026f}, dull, .002f);
            }
            if (k) g.rod({0, half - .02f, -.085f}, {0, half + .02f, -.085f}, .062f, housing, 28);
        }
        // Backplate: four louvered margins around the housing, edged with reflective sheeting.
        auto p = f.as(plate).at(Z * -.034f);
        constexpr float w = .164f, h = 1.5f * cell, margin = .135f;
        for (float s : sides) {
            p.box({s * (w + margin * .5f), 0, 0}, {margin, 2 * (h + margin), .0032f}, black, .0008f);
            p.box({0, s * (h + margin * .5f), 0}, {2 * w, margin, .0032f}, black, .0008f);
            p.box({s * (w + margin - .026f), 0, .0023f}, {.052f, 2 * (h + margin), .0012f}, border, 0);
            p.box({0, s * (h + margin - .026f), .0023f}, {2 * (w + margin - .052f), .052f, .0012f}, border, 0);
            for (int i = 0; i < 15; ++i)
                p.with(Mat4::translation({s * (w + .042f), (i - 7) * .069f, .003f}) * Mat4::rotation_x(.5f)).box({}, {.054f, .020f, .0018f}, black, 0);
        }
        // Vertical tube bracket and stainless bands clamp the head to the arm.
        f.rod({0, -h - .055f, -.198f}, {0, h + .055f, -.198f}, .0205f, cast, 20);
        for (float s : sides) {
            f.box({0, s * (h + .012f), -.128f}, {.058f, .026f, .185f}, cast, .006f);
            f.rod({0, s * (h + .024f), -.085f}, {0, s * (h + .040f), -.085f}, .024f, cast, 6);
        }
        auto clamp = shop("Mast arm bracket", signal);
        Vec3 a = along(x), dir = normalize(along(x + .05f) - along(x - .05f));
        for (float s : sides) clamp.ring(a + dir * (s * .062f - .0095f), a + dir * (s * .062f + .0095f), girth(x) - .001f, girth(x) + .0045f, dull, 40);
        clamp.box(a + Y * (girth(x) + .016f), {.17f, .032f, .16f}, cast, .008f);
        CurveSet wire;
        wire.name = "Signal head pigtail";
        wire.type = CurveSet::CurveType::RoundBSpline;
        wire.material = cable;
        wire.part = signal;
        Vec3 end = f.xf.transform_point({0, -h - .03f, -.12f}), start = a - Z * girth(x) + X * .16f;
        wire.add_strand({start + Z * .02f, start - Z * .10f, lerp(start, end, .5f) - Z * .19f - X * .03f, end - Z * .10f, end}, std::vector<float>(5, .0085f));
        out.curves.push_back(std::move(wire));
        if (env.snow_load > .05f) f.at({0, h + .01f, -.09f}).box({0, .03f * env.snow_load, 0}, {.32f, .07f * env.snow_load, .14f}, snow, .02f * env.snow_load);
    }

    void nameplate() {
        float w = std::max(1.5f, Frame::text_width(street, .225f) + .34f), h = .46f, x = .72f + w * .5f;
        Vec3 c = along(x);
        auto f = shop("Edge-lit street name sign", blade).facing({x, girth(x) + .135f, c.z - .02f}, Y);
        f.at(Z * -.05f).plate(rounded_rect(w + .036f, h + .036f, .035f), .100f, brushed);
        f.at(Z * .051f).plate(rounded_rect(w, h, .022f), .0016f, white);
        f.at(Z * .053f).plate(rounded_rect(w - .032f, h - .032f, .016f), .0010f, green);
        f.at(Z * .0548f).text(street, {0, .012f}, .225f, white, .078f);
        for (float s : sides) {
            float at = s * w * .34f;
            Vec3 a = along(x - at);
            f.box({at, 0, -.070f}, {.045f, h * .86f, .045f}, cast, .006f);
            f.ring({at - .012f, a.z - c.z + .02f, -.135f - .0f - girth(x)}, {at + .012f, a.z - c.z + .02f, -.135f - girth(x)}, girth(x - at), girth(x - at) + .006f, dull, 40);
            for (float t : sides) bolt(hex, f.xf, {s * (w * .5f - .06f), t * (h * .5f + .017f), .02f}, Y * 1.f, .005f);
        }
    }

    void walker(Frame f, int mode) {
        // 16 x 18 inch countdown module behind an egg-crate visor.
        f.at(Z * -.11f).plate(rounded_rect(.430f, .475f, .045f), .165f, black);
        f.at(Z * .055f).plate(rounded_rect(.445f, .490f, .035f), .020f, black);
        f.at(Z * .076f).plate(rounded_rect(.392f, .436f, .012f), .0006f, film);
        auto art = f.at(Z * .0775f);
        auto hand = [&](Frame g, Mat mat) {
            for (int i = 0; i < 4; ++i) g.stroke({-.036f + i * .0225f, 0}, {-.040f + i * .0255f, .092f - .012f * sq(i - 1.4f)}, .0092f, mat);
            for (int i = 0; i < 4; ++i) g.stroke({-.035f + i * .0215f, .01f}, {-.024f + i * .014f, -.066f}, .0135f, mat);
            g.stroke({.038f, -.028f}, {.071f, .024f}, .0095f, mat);
        };
        auto man = [&](Frame g, Mat mat) {
            g.stroke({.004f, .086f}, {.005f, .087f}, .0165f, mat);
            g.stroke({.002f, .052f}, {-.004f, -.004f}, .0155f, mat);
            for (auto [a, b] : {std::pair<Vec2, Vec2>{{-.004f, -.004f}, {.022f, -.042f}}, {{.022f, -.042f}, {.030f, -.090f}}, {{-.004f, -.004f}, {-.018f, -.048f}},
                                {{-.018f, -.048f}, {-.046f, -.088f}}, {{.002f, .052f}, {.034f, .018f}}, {{.002f, .052f}, {-.034f, .030f}}, {{-.034f, .030f}, {-.044f, -.004f}}})
                g.stroke(a, b, .0085f, mat);
        };
        if (mode == 0) man(art.at({-.085f, 0, 0}), white);
        else {
            hand(art.at({-.090f, 0, 0}), orange);
            art.text("14", {.090f, 0}, .150f, orange, .075f);
        }
        for (int i = 0; i <= 9; ++i) f.box({(i - 4.5f) * .0425f, 0, .098f}, {.0018f, .430f, .036f}, black, 0);
        for (int i = 0; i <= 10; ++i) f.box({0, (i - 5) * .0425f, .098f}, {.386f, .0018f, .036f}, black, 0);
        for (float s : sides) {
            f.box({s * .205f, 0, .098f}, {.008f, .452f, .044f}, black, .001f);
            f.box({0, s * .226f, .098f}, {.418f, .008f, .044f}, black, .001f);
        }
    }

    void crossing_signals() {
        auto f = shop("Pedestrian indications", ped);
        for (int k = 0; k < 2; ++k) {
            Vec3 n = k ? X : Y;
            float z = 2.78f - .02f * k, r = bore(z);
            walker(f.facing(n * (r + .245f) + Z * z, n), k);
            for (float s : sides) {
                Vec3 a = n * (r - .01f) + Z * (z + s * .17f);
                f.rod(a, a + n * .16f, .021f, cast, 18);
                f.aimed(a, n).box({0, 0, .014f}, {.10f, .075f, .035f}, cast, .008f);
                f.ring(Z * (z + s * .17f - .009f), Z * (z + s * .17f + .009f), r - .002f, r + .004f, dull, 48);
            }
        }
        // Stub post beside the ramp keeps the button within reach of a wheelchair.
        Vec3 foot{.42f, -.62f, grade({.42f, -.62f})};
        auto p = shop("Push-button post", post).at(foot);
        p.lathe({{.13f, -.25f}, {.13f, .012f}, {.124f, .018f}, {.055f, .020f}}, concrete, 36);
        p.lathe({{.108f, .018f}, {.108f, .030f}, {.062f, .036f}, {.054f, .085f}}, cast, 36);
        for (int k = 0; k < 4; ++k) bolt(hex, p.xf, radial(kHalfPi * k + .4f, .084f) + Z * .031f, Z, .0095f);
        p.lathe({{.0445f, .03f}, {.0445f, 1.205f}, {.049f, 1.206f}, {.049f, 1.226f}, {.035f, 1.244f}, {0, 1.250f}}, zinc, 32);
        for (int k = 0; k < 2; ++k) {
            auto g = p.facing(Z * 1.03f + (k ? X : Y) * .069f, k ? X : Y);
            g.box({0, 0, -.018f}, {.062f, .20f, .032f}, cast, .004f);
            g.at(Z * -.004f).plate(rounded_rect(.128f, .335f, .018f), .010f, button);
            g.at({0, .075f, .0062f}).plate(rounded_rect(.114f, .165f, .010f), .0008f, white);
            auto art = g.at({0, .075f, .0074f});
            art.text("PUSH", {0, .060f}, .0165f, film);
            art.text("BUTTON FOR", {0, .036f}, .0115f, film);
            art.stroke({0, .012f}, {-.002f, -.012f}, .0042f, film);
            art.stroke({.001f, .022f}, {.002f, .022f}, .0045f, film);
            art.stroke({-.002f, -.012f}, {.009f, -.034f}, .0025f, film);
            art.stroke({-.002f, -.012f}, {-.010f, -.034f}, .0025f, film);
            art.stroke({.032f, -.058f}, {-.032f, -.058f}, .0035f, film);
            art.stroke({-.032f, -.058f}, {-.018f, -.049f}, .003f, film);
            art.stroke({-.032f, -.058f}, {-.018f, -.067f}, .003f, film);
            auto knob = g.at({0, -.085f, .006f});
            knob.lathe({{.054f, 0}, {.052f, .020f}, {.043f, .028f}, {.034f, .029f}, {.033f, .022f}}, button, 36);
            knob.lathe({{.032f, .018f}, {.031f, .031f}, {.022f, .036f}, {0, .038f}}, brushed, 32);
        }
    }

    void luminaire() {
        auto f = shop("Luminaire extension arm", lamp);
        float r = bore(height - .25f), out_x = 2.75f, z = height + .92f;
        std::vector<Vec3> path;
        for (int i = 0; i <= 10; ++i) {
            float t = i / 10.f;
            path.push_back({lerpf(r, out_x, t), 0, height - .24f + 1.12f * std::sin(kHalfPi * std::pow(t, .82f))});
        }
        f.bend(path, {.038f, .037f, .036f, .035f, .034f, .033f, .032f, .031f, .030f, .030f, .030f}, zinc, 24, 3);
        for (float s : sides) {
            f.ring(Z * (height - .24f + s * .11f - .02f), Z * (height - .24f + s * .11f + .02f), r - .002f, r + .012f, dull, 48);
        }
        f.box({r + .014f, 0, height - .24f}, {.030f, .12f, .30f}, cast, .006f);
        for (float s : sides)
            for (float t : sides) bolt(hex, {}, {r + .029f, s * .042f, height - .24f + t * .115f}, X, .011f);
        // Slim LED roadway fixture with cooling fins, a flush array and a photocontrol.
        auto g = f.at({out_x + .24f, 0, z - .045f});
        g.skin(13, 28, true, alloy, [&](int j, int i) {
            float t = j / 12.f, a = kTwoPi * i / 28, w = .150f * std::pow(std::sin(kPi * lerpf(.10f, .93f, std::pow(t, .8f))), .45f);
            float c = std::cos(a), s = std::sin(a);
            float y = w * std::copysign(std::pow(std::abs(c), .7f), c), h = (s > 0 ? .058f : .030f) * std::copysign(std::pow(std::abs(s), .6f), s);
            return Vec3{-.31f + .66f * t, y, h * (.55f + .45f * std::sin(kPi * std::min(1.f, .15f + t)))};
        });
        for (int i = 0; i < 9; ++i) g.box({.10f, (i - 4) * .024f, .052f}, {.26f, .004f, .024f}, alloy, .001f);
        g.box({.09f, 0, -.028f}, {.34f, .21f, .012f}, dark, .003f);
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 6; ++i) g.at({-.035f + i * .050f, (j - 1.5f) * .046f, -.034f}).with(Mat4::rotation_x(kPi)).lathe({{.018f, 0}, {.016f, .007f}, {.009f, .012f}, {0, .013f}}, clear, 12);
        g.at({-.16f, 0, .045f}).lathe({{.042f, 0}, {.042f, .012f}, {.036f, .016f}, {.036f, .062f}, {.030f, .074f}, {0, .078f}}, finish("signal_photocell_shell", B::DefaultNeutral, {.045f, .085f, .16f}, .2f, .4f, 0, .2f), 28);
        g.rod({-.40f, 0, .005f}, {-.24f, 0, .005f}, .034f, alloy, 24);
        // Video detection camera on a short riser at mid-span.
        Vec3 c = along(reach * .565f);
        auto v = shop("Video detector", signal).at(c);
        v.ring(X * -.02f, X * .02f, girth(c.x) - .002f, girth(c.x) + .008f, cast, 36);
        v.rod(Z * (girth(c.x) - .01f), Z * .62f, .021f, cast, 20);
        auto eye = v.at({0, .04f, .67f}).with(Mat4::rotation_x(-.16f));
        eye.box({}, {.105f, .33f, .10f}, white, .012f);
        eye.box({0, .03f, .062f}, {.125f, .44f, .006f}, white, .002f);
        eye.rod({0, .165f, 0}, {0, .172f, 0}, .036f, film, 28);
        eye.rod({0, .171f, 0}, {0, .173f, 0}, .026f, red0, 24);
    }

    void controller() {
        constexpr float w = 1.12f, d = .66f, h = 1.44f;
        auto slab = shop("NEMA controller cabinet", cabinet).at({-2.65f, -1.55f, walk});
        slab.as(base).box({0, 0, -.13f}, {w + .42f, d + .44f, .52f}, concrete, .016f);
        auto f = slab.at(Z * .13f);
        f.box({0, 0, .022f}, {w + .035f, d + .035f, .05f}, brushed, .003f);
        f.box({0, 0, h * .5f + .02f}, {w, d, h}, brushed, .006f);
        // Pitched rain hood with a drip edge over both doors.
        f.skin(4, 2, false, brushed, [&](int j, int i) {
            constexpr float y[] = {-.41f, -.40f, .40f, .41f}, z[] = {.0f, .045f, .068f, .0f};
            return Vec3{(i ? -1 : 1) * (w * .5f + .03f), y[3 - j], h + .012f + z[j == 0 ? 0 : j == 3 ? 3 : j]};
        });
        f.box({0, 0, h + .018f}, {w + .058f, .818f, .014f}, brushed, .002f);
        for (float s : sides) f.box({s * (w * .5f + .026f), 0, h + .042f}, {.005f, .80f, .048f}, brushed, .001f);
        for (float s : sides) {
            auto door = f.facing({0, s * (d * .5f), h * .5f + .02f}, Y * s);
            door.box({0, 0, .0045f}, {w - .055f, h - .075f, .006f}, dark, .001f);
            door.box({0, 0, .0155f}, {w - .075f, h - .095f, .020f}, brushed, .005f);
            door.rod({-w * .5f + .010f, -h * .5f + .05f, .016f}, {-w * .5f + .010f, h * .5f - .05f, .016f}, .0095f, dull, 14);
            // Louvred intake, drawn blade by blade above the filter.
            for (int k = 0; k < 9; ++k) {
                auto louvre = door.at({0, -.54f + k * .032f, .0265f});
                louvre.box({0, 0, -.0005f}, {.60f, .013f, .002f}, dark, 0);
                louvre.with(Mat4::translation({0, .009f, .004f}) * Mat4::rotation_x(-.62f)).box({}, {.62f, .020f, .002f}, brushed, 0);
            }
            if (s > 0) {
                auto police = door.at({.05f, .30f, .026f});
                police.plate(rounded_rect(.36f, .27f, .012f), .0008f, dark);
                police.at(Z * .0008f).plate(rounded_rect(.348f, .258f, .010f), .010f, brushed);
                police.rod({-.182f, -.11f, .006f}, {-.182f, .11f, .006f}, .006f, dull, 12);
                police.rod({.145f, 0, .010f}, {.145f, 0, .017f}, .014f, dull, 20);
                door.at({.05f, -.02f, .026f}).plate(rounded_rect(.215f, .088f, .008f), .0012f, white);
                door.at({.05f, -.02f, .0276f}).text("TC-1047", {}, .036f, film);
            }
            auto latch = door.at({w * .5f - .125f, -.02f, .025f});
            latch.plate(rounded_rect(.052f, .19f, .012f), .006f, dull);
            latch.rod({0, .035f, 0}, {0, .035f, .036f}, .0115f, dull, 20);
            latch.with(Mat4::translation({0, -.035f, .038f})).box({}, {.024f, .175f, .013f}, dull, .005f);
            latch.rod({0, -.085f, .006f}, {0, -.085f, .013f}, .012f, cast, 20);
        }
        for (float s : sides) {
            f.box({s * (w * .5f + .012f), .0f, h - .10f}, {.030f, .075f, .075f}, dull, .004f);
            f.box({s * (w * .5f + .02f), 0, .055f}, {.05f, .10f, .012f}, dull, .002f);
            bolt(hex, f.xf, {s * (w * .5f + .028f), 0, .061f}, Z, .013f);
        }
        f.rod({.32f, 0, h + .07f}, {.32f, 0, h + .115f}, .030f, white, 24);
        f.rod({.32f, 0, h + .115f}, {.32f, 0, h + .150f}, .055f, white, 28, .045f);
        if (env.snow_load > .05f) f.box({0, 0, h + .08f + .05f * env.snow_load}, {w, .74f, .13f * env.snow_load}, snow, .05f * env.snow_load);
    }

    void build() {
        height = clampf(params.get_float("height", 7.5f), 6.5f, 10);
        reach = clampf(params.get_float("arm_length", 9), 5, 15);
        armZ = std::min(5.95f, height - .75f);
        swing = env.wind_damage;
        street = params.get_string("street_name", "GRANITE AVE");
        auto state = params.get_string("signal_state", "green");
        phase = state == "red" ? 0 : state == "yellow" ? 1 : state == "dark" ? 3 : 2;
        parts();
        palette();
        stud = anchor_stud(base, dull, .019f);
        hex = hex_bolt(base, dull);
        sweepings(debris, leaf);
        ground();
        column();
        mast();
        nameplate();
        int heads = int(std::round(clampf(params.get_float("signal_heads", 3), 1, 5)));
        float first = std::max(3.7f, .43f * reach);
        for (int i = 0; i < heads; ++i) head(heads == 1 ? reach - .5f : lerpf(first, reach - .38f, float(i) / (heads - 1)), i);
        crossing_signals();
        luminaire();
        controller();

        CutoutVolume pad;
        pad.center = {.5f * (backX + reach), .5f * (backY + curbY), 0};
        pad.half_extents = {.5f * (reach - backX) + 1, .5f * (curbY - backY) + 1, 1};
        pad.blend_width = 2;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 40;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 8;
        hint.preferred_target_z = 5.2f;
        double plan = (curbX - backX) * (curbY - backY);
        close(2400 * (plan * .12 + kPi * sq(.455f) * 1.2 + .9) + 26 * height + 14 * reach + 3 * 24 + 165);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "cantilever_traffic_signal_mast";
    out.category = "structure.road";
    Yard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("cantilever_traffic_signal_mast", "structure.road",
                    "Galvanized cantilever signal mast with backplated heads, street-name sign, pedestrian signals and controller cabinet",
                    generate_asset)
