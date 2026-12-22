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

    // Drivers travel toward -Y with the curb on their right, so the sign faces
    // +Y, the road lies on +X and the crosswalk leaves the ramp beyond the post.
    static constexpr float walk = .15f, curbX = .74f, backX = -1.72f, frontY = 1.25f, rearY = -2.75f, rampY = -1.38f;
    static constexpr float half = .0318f; // 2 1/2 inch perforated square tube
    float height, boxZ;
    int flash;
    Mat zinc, dull, alloy, lime, film, white, yellow, black, amber0, amber1, silicon, busbar, sheet, box_, concrete, pave, joint, dome, paint, tar, repair, leaf, snow, dark, cable;
    PartId post, footing, sign, plaque, beacon, lens, panel, battery, button, sidewalk, kerb, stripe, debris;
    uint32_t hex;

    void palette() {
        float fade = env.weathering * env.age;
        zinc = finish("beacon_galvanized_tube", B::GalvanizedSteel, lerp({.42f, .43f, .43f}, {.29f, .30f, .30f}, env.weathering), .28f, .46f, .62f);
        dull = finish("beacon_galvanized_fittings", B::GalvanizedSteel, {.28f, .29f, .295f}, .24f, .5f, .6f);
        alloy = finish("beacon_mill_aluminum", B::GalvanizedSteel, {.49f, .50f, .505f}, .48f, .39f, .7f);
        // Fluorescent sheeting converts blue light, so its green band exceeds a normal pigment.
        lime = finish("beacon_fluorescent_yellow_green", B::DefaultNeutral, lerp({.46f, .82f, .018f}, {.50f, .72f, .09f}, fade), .74f, .34f, 0, .35f);
        film = finish("beacon_black_legend", B::DefaultNeutral, {.013f, .013f, .013f}, .03f, .4f, 0, .2f);
        white = finish("beacon_white_legend", B::DefaultNeutral, {.69f, .70f, .68f}, .71f, .38f, 0, .25f);
        yellow = finish("beacon_button_yellow", B::DefaultNeutral, {.71f, .39f, .010f}, .66f, .4f, 0, .25f);
        black = finish("beacon_black_housing", B::DefaultNeutral, lerp({.012f, .012f, .013f}, {.032f, .032f, .032f}, fade), .035f, .46f, 0, .15f);
        amber0 = finish("beacon_amber_optic_idle", B::DefaultNeutral, {.33f, .145f, .014f}, .4f, .15f, 0, .7f);
        amber1 = finish("beacon_amber_optic_lit", B::DefaultNeutral, {.99f, .60f, .055f}, .85f, .15f, 0, .7f);
        silicon = finish("solar_panel", B::DefaultNeutral, {.0062f, .0072f, .0115f}, .035f, .12f, 0, .3f);
        busbar = finish("beacon_cell_busbar", B::DefaultNeutral, {.20f, .205f, .21f}, .3f, .35f, .5f);
        sheet = finish("beacon_panel_backsheet", B::DefaultNeutral, {.62f, .63f, .62f}, .64f, .5f);
        box_ = finish("beacon_battery_enclosure", B::DefaultNeutral, lerp({.44f, .45f, .45f}, {.38f, .38f, .365f}, fade), .5f, .44f, 0, .2f);
        concrete = finish("beacon_formed_concrete", B::LimeMortar, {.250f, .237f, .210f}, .275f, .83f);
        pave = finish("beacon_broomed_walk", B::LimeMortar, {.236f, .223f, .196f}, .262f, .87f);
        joint = finish("beacon_joint_grit", B::SierraSoil, {.062f, .054f, .043f}, .10f, .95f);
        dome = finish("beacon_detectable_brick_red", B::DefaultNeutral, lerp({.235f, .046f, .026f}, {.215f, .075f, .052f}, fade), .30f, .66f);
        paint = finish("road_paint", B::DefaultNeutral, {.62f, .62f, .59f}, .63f, .62f);
        tar = finish("beacon_crack_sealant", B::DefaultNeutral, {.018f, .018f, .019f}, .028f, .46f);
        repair = finish("beacon_trench_asphalt", B::AsphaltWeathered, {.050f, .049f, .048f}, .066f, .9f);
        leaf = finish("beacon_fallen_leaf", B::PineDuffLitter, {.17f, .088f, .032f}, .33f, .8f);
        snow = finish("beacon_settled_snow", B::DefaultNeutral, {.83f, .86f, .91f}, .75f, .86f);
        cable = finish("beacon_cable_jacket", B::DefaultNeutral, {.015f, .015f, .016f}, .03f, .6f);
        dark = mat_id(B::DarkInterior);
    }

    void parts() {
        post = out.register_part("Perforated square tube", "road.sign_post");
        footing = out.register_part("Anchor sleeve and footing", "road.foundation");
        sign = out.register_part("Pedestrian crossing sign", "road.sign");
        plaque = out.register_part("Directional arrow plaque", "road.sign");
        // Part 5 carries special pavement shading in the renderer.
        beacon = out.register_part("Beacon housing", "road.beacon");
        lens = out.register_part("Amber LED arrays", "road.signal_lens");
        panel = out.register_part("Photovoltaic panel", "road.solar_panel");
        battery = out.register_part("Battery enclosure", "road.signal_cabinet");
        button = out.register_part("Accessible push button", "road.pushbutton");
        sidewalk = out.register_part("Sidewalk and curb ramp", "road.sidewalk");
        kerb = out.register_part("Barrier curb and gutter", "road.curb");
        stripe = out.register_part("Crosswalk markings", "road.marking");
        debris = out.register_part("Gutter debris", "ground.litter");
    }

    static float grade(Vec2 p) {
        float side = saturate((1.10f - std::abs(p.y - rampY)) / .50f);
        float run = saturate(1 - (curbX - .15f - p.x) / 1.35f);
        return walk - (walk - .018f) * std::min(side, run);
    }

    void ground() {
        Outline plan({{curbX, rearY}, {curbX, frontY}, {backX, frontY}, {backX, rearY}}, {.40f, .55f, .30f, .30f});
        curb(shop("Curb and gutter", kerb), plan, concrete, .34f, .152f, [](Vec2 p) { return grade(p); });
        auto field = plan.inset(.156f);
        bed(shop("Joint filler", sidewalk), plan.inset(.13f), .15f, joint, [](Vec2 p) { return grade(p) - .013f; });
        auto& m = shops.emplace_back();
        m.name = "Cast sidewalk panels";
        m.default_material = pave;
        m.default_part = sidewalk;
        constexpr float px = 1.08f, py = 1.00f;
        for (int j = -4; j < 3; ++j)
            for (int i = -3; i < 2; ++i) {
                Rng r(seed.child("panel", (j + 10) * 40 + i + 10));
                float x = i * px + .56f, y = j * py + .22f;
                float tone = r.range(.90f, 1.09f), warm = r.range(-.02f, .035f), rock = r.range(-.002f, .002f), roll = r.range(-.002f, .002f);
                slab(m, sidewalk, pave, clip({{x, y}, {x + px, y}, {x + px, y + py}, {x, y + py}}, field), .008f, .005f, .055f,
                     [&](Vec2 p) { return grade(p) + rock * (p.x - x) + roll * (p.y - y); },
                     [&](Vec2 p) {
                         Vec3 q{p.x, p.y, 0};
                         float blot = fbm(q * 1.6f + grain, 4), speck = gradient_noise(q * 22 + grain);
                         float drip = smoothstep(.36f, .10f, length(p)) * .7f;
                         float gum = smoothstep(.028f, .018f, .16f * worley_noise(q * 6.2f + grain).x) * .30f;
                         float traffic = smoothstep(1.0f, .2f, std::abs(p.y - rampY)) * .12f;
                         float g = tone * (1 + .24f * blot + .07f * speck - .26f * drip * env.weathering - traffic - gum * env.weathering);
                         return Tone{Vec3{.236f * (1 + warm), .223f, .196f * (1 - warm)} * g, .262f * g};
                     });
            }
        // Cast-in detectable warning tiles.
        auto pad = shop("Detectable warning", sidewalk);
        uint32_t bump = stock("Truncated dome", sidewalk, [&](Frame g) {
            g.lathe({{.0165f, 0}, {.0155f, .0026f}, {.0115f, .0048f}, {.0085f, .0053f}, {0, .0054f}}, dome, 14);
        });
        float x0 = curbX - .78f, x1 = curbX - .168f;
        pad.skin(9, 17, false, dome, [&](int j, int i) {
            Vec2 p{lerpf(x0, x1, j / 8.f), rampY - .605f + 1.21f * i / 16};
            return Vec3{p.x, p.y, grade(p) + .0035f};
        });
        for (int j = 0; j < 10; ++j)
            for (int i = 0; i < 20; ++i) {
                Vec2 p{x0 + .032f + j * .0605f, rampY - .575f + i * .0605f};
                InstanceState st;
                st.tint_scale = Vec3(1.08f + .55f * env.weathering * value_noise(Vec3{p.x, p.y, 1} * 6 + grain));
                float lean = std::atan((grade({p.x + .02f, p.y}) - grade({p.x - .02f, p.y})) / .04f);
                place(bump, Mat4::translation({p.x, p.y, grade(p) + .0035f}) * Mat4::rotation_y(-lean), st);
            }

        auto& bars = shops.emplace_back();
        bars.name = "Thermoplastic crosswalk";
        for (int i = 0; i < 3; ++i) marking(bars, stripe, paint, {1.27f + i * .92f, rampY - 1.25f}, {1.73f + i * .92f, rampY + 1.25f}, {.60f, .60f, .57f}, .61f);
        auto& cut = shops.emplace_back();
        cut.name = "Saw-cut repair";
        trench_patch(cut, stripe, repair, {1.10f, .42f}, {3.55f, .80f}, .8f);
        auto road = shop("Crack sealing", stripe);
        sealant(road, tar, {1.12f, 1.12f}, {3.5f, .18f}, 0);
        sealant(road, tar, {2.95f, -2.7f}, {2.72f, .35f}, 1);
        gutter_litter(plan, 1100, 40);
    }

    void upright() {
        auto f = shop("Perforated post", post);
        float z0 = walk - .45f, z1 = height - .24f;
        // Rolled corners on 12 gauge tube.
        auto ring = rounded_rect(2 * half, 2 * half, .0065f, 4);
        f.skin(2, ring.size(), true, zinc, [&](int j, int i) { return Vec3{ring[i].x, ring[i].y, j ? z1 : z0}; });
        f.at(Z * (z1 - .001f)).plate(rounded_rect(2 * half, 2 * half, .0065f, 4), .002f, dark);
        uint32_t hole = stock("Punched hole", post, [&](Frame g) {
            g.lathe({{.0064f, .00015f}, {.0058f, .0005f}, {.0056f, .0002f}}, dull, 18);
            g.lathe({{.0057f, .0003f}, {0, .0003f}}, dark, 18);
        });
        for (int k = 0; walk + .16f + k * .0254f < z1 - .02f; ++k)
            for (int s = 0; s < 4; ++s) place(hole, stand(radial(kHalfPi * s, half) + Z * (walk + .16f + k * .0254f), radial(kHalfPi * s)));

        // Breakaway sleeve, corner bolt and a cored footing with a grout collar.
        auto b = f.as(footing);
        auto sleeve = rounded_rect(.0765f, .0765f, .008f, 4);
        constexpr Vec2 lip[] = {{1, -.5f}, {1, .125f}, {.985f, .128f}, {.84f, .128f}};
        b.skin(std::size(lip), sleeve.size(), true, dull, [&](int j, int i) { return Vec3{sleeve[i].x * lip[j].x, sleeve[i].y * lip[j].x, walk + lip[j].y}; });
        for (Vec3 n : {X, Y}) bolt(hex, {}, n * .0382f + Z * (walk + .072f), n, .0095f);
        b.lathe({{.152f, walk - .6f}, {.152f, walk + .006f}, {.146f, walk + .011f}, {.075f, walk + .020f}, {.045f, walk + .022f}}, concrete, 44, [&](float a, int j) { return j < 3 ? 1 + .028f * gradient_noise(radial(a, 3) + grain) : 1.f; });
    }

    // Tapered limb: two discs joined by their tangents.
    static void limb(Frame f, Vec2 a, Vec2 b, float ra, float rb, Mat mat) {
        Vec2 d = b - a;
        float heading = std::atan2(d.y, d.x), slant = std::acos(clampf((ra - rb) / length(d), -1, 1));
        Poly p;
        for (int i = 0; i <= 8; ++i) {
            Vec3 q = radial(heading - slant + 2 * slant * i / 8, rb);
            p.push_back(b + Vec2{q.x, q.y});
        }
        for (int i = 0; i <= 8; ++i) {
            Vec3 q = radial(heading + slant + (kTwoPi - 2 * slant) * i / 8, ra);
            p.push_back(a + Vec2{q.x, q.y});
        }
        f.plate(p, 0, mat, (a + b) * .5f);
    }

    // Sign blank with radiused corners cut from .080 aluminum.
    static Poly filleted(const Poly& corner, float r) {
        Poly p;
        size_t n = corner.size();
        for (size_t i = 0; i < n; ++i) {
            Vec2 c = corner[i], in = c - corner[(i + n - 1) % n], on = corner[(i + 1) % n] - c;
            in = in / length(in);
            on = on / length(on);
            float turn = std::acos(clampf(dot(in, on), -1, 1)), t = r * std::tan(turn * .5f);
            Vec2 center = c - in * t + Vec2{-in.y, in.x} * r;
            float a0 = std::atan2(-in.x, in.y);
            for (int k = 0; k <= 6; ++k) {
                float a = a0 + turn * k / 6;
                p.push_back(center + Vec2{r * std::cos(a), r * std::sin(a)});
            }
        }
        return p;
    }

    void signs() {
        Rng r(seed.child("mounting"));
        float twist = r.range(-.02f, .02f), cant = r.range(-.008f, .008f);
        twist += env.wind_damage * r.range(-.5f, .5f);
        cant += env.wind_damage * r.range(-.12f, .12f);
        // Loose blanks slew about the post and ride out over its corners.
        auto hung = [&](Frame g, float slew, float z) {
            float clear = half * (std::cos(slew) + std::abs(std::sin(slew))) + .004f;
            return g.with(Mat4::rotation_z(slew)).facing({0, clear, z}, Y);
        };
        auto f = hung(shop("Pentagon sign", sign), twist, height - .86f).with(Mat4::rotation_z(cant));
        constexpr float w = .381f;
        Poly corner{{-w, -w}, {w, -w}, {w, .02f}, {0, w}, {-w, .02f}};
        auto inset = [&](float e) { return filleted(shrink(corner, e), std::max(.012f, .040f - e)); };
        f.plate(inset(0), .0021f, alloy);
        f.at(Z * .0022f).plate(inset(.0008f), .0004f, lime);
        // Legend: border line and the walking figure.
        auto art = f.at(Z * .0030f);
        auto a = inset(.014f), b = inset(.030f);
        Mesh rim;
        rim.default_material = film;
        rim.default_part = sign;
        for (size_t i = 0; i < a.size(); ++i) {
            size_t e = (i + 1) % a.size();
            uint32_t k = rim.positions.size();
            for (Vec2 q : {a[i], a[e], b[e], b[i]}) {
                rim.positions.push_back({q.x, q.y, 0});
                rim.normals.push_back(Z);
            }
            rim.indices.insert(rim.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        art.add(rim);
        auto man = art.at({.005f, -.055f, 0}).with(Mat4::scale(1.08f));
        limb(man, {-.018f, .222f}, {-.017f, .223f}, .0385f, .0385f, film);
        limb(man, {-.004f, .142f}, {.012f, .008f}, .0375f, .0300f, film);
        limb(man, {.010f, .000f}, {-.052f, -.112f}, .0290f, .0205f, film);
        limb(man, {-.052f, -.112f}, {-.066f, -.246f}, .0205f, .0135f, film);
        limb(man, {-.066f, -.246f}, {-.108f, -.250f}, .0135f, .0100f, film);
        limb(man, {.012f, .000f}, {.052f, -.118f}, .0285f, .0205f, film);
        limb(man, {.052f, -.118f}, {.128f, -.222f}, .0205f, .0130f, film);
        limb(man, {.128f, -.222f}, {.104f, -.252f}, .0130f, .0095f, film);
        limb(man, {-.012f, .150f}, {-.082f, .070f}, .0185f, .0135f, film);
        limb(man, {-.082f, .070f}, {-.142f, .030f}, .0135f, .0095f, film);
        limb(man, {.012f, .148f}, {.070f, .058f}, .0185f, .0135f, film);
        limb(man, {.070f, .058f}, {.108f, -.022f}, .0135f, .0100f, film);
        for (float y : {.26f, -.30f}) bolt(hex, f.xf, {0, y, .0030f}, Z, .0072f);
        // Extruded stiffeners behind the blank.
        for (float y : {-.22f, .14f})
            for (float t : sides) {
                float span = y > 0 ? .43f : .60f;
                f.box({0, y + t * .012f, -.010f}, {span, .003f, .020f}, alloy, 0);
                f.box({0, y, -.0015f}, {span, .036f, .003f}, alloy, .0005f);
            }

        auto g = hung(shop("Arrow plaque", plaque), twist * .6f, height - 1.665f);
        g.plate(rounded_rect(.610f, .305f, .030f), .0021f, alloy);
        g.at(Z * .0022f).plate(rounded_rect(.6085f, .3035f, .029f), .0004f, lime);
        auto o = rounded_rect(.586f, .281f, .022f), n = rounded_rect(.564f, .259f, .016f);
        Mesh edge;
        edge.default_material = film;
        edge.default_part = plaque;
        for (size_t i = 0; i < o.size(); ++i) {
            size_t e = (i + 1) % o.size();
            uint32_t k = edge.positions.size();
            for (Vec2 q : {o[i], o[e], n[e], n[i]}) {
                edge.positions.push_back({q.x, q.y, 0});
                edge.normals.push_back(Z);
            }
            edge.indices.insert(edge.indices.end(), {k, k + 1, k + 2, k, k + 2, k + 3});
        }
        g.at(Z * .0030f).add(edge);
        // Down-left arrow toward the crossing, as seen by approaching drivers.
        auto arrow = g.at(Z * .0031f).with(Mat4::rotation_z(kPi + deg_to_rad(33)));
        arrow.plate({{.165f, 0}, {.055f, .083f}, {.068f, .021f}, {-.165f, .021f}, {-.165f, -.021f}, {.068f, -.021f}, {.055f, -.083f}}, 0, film, {.072f, 0});
        for (float s : sides) bolt(hex, g.xf, {0, s * .115f, .0030f}, Z, .0072f);
    }

    void rrfb() {
        // Two 7 x 3 inch arrays flash alternately in a 24 inch extruded bar.
        auto f = shop("Rapid-flashing beacon bar", beacon).facing({0, half + .035f, height - 1.415f}, Y);
        auto section = rounded_rect(.640f, .118f, .014f);
        f.at(Z * -.030f).plate(section, .058f, black);
        f.at(Z * .028f).plate(rounded_rect(.628f, .106f, .010f), .003f, black);
        for (float s : sides) f.box({s * .322f, 0, -.001f}, {.006f, .122f, .064f}, black, .002f);
        f.box({0, .0615f, .012f}, {.640f, .004f, .080f}, black, .001f);
        f.box({0, 0, -.034f}, {.075f, .095f, .012f}, dull, .002f);
        for (float s : sides) bolt(hex, f.xf, {s * .055f, 0, .031f}, Z, .0062f);
        for (int side = 0; side < 2; ++side) {
            float x = side ? .188f : -.188f;
            Mat on = side == flash ? amber1 : amber0;
            f.at({x, 0, .031f}).plate(rounded_rect(.196f, .092f, .008f), .004f, black);
            f.as(lens).at({x, 0, .0352f}).plate(rounded_rect(.180f, .078f, .005f), .0008f, on);
            for (int j = 0; j < 4; ++j)
                for (int i = 0; i < 9; ++i)
                    f.as(lens).at({x + (i - 4) * .0194f, (j - 1.5f) * .0188f, .0358f}).lathe({{.0088f, 0}, {.0082f, .0030f}, {.0058f, .0055f}, {.0028f, .0067f}, {0, .0070f}}, on, 16);
        }
        // End-fire indicator lets pedestrians confirm the beacon is running.
        f.as(lens).aimed({.325f, 0, .0f}, X).plate(rounded_rect(.024f, .040f, .004f), .003f, amber0);
    }

    void solar() {
        float tilt_ = deg_to_rad(clampf(params.get_float("panel_tilt", 38), 0, 70));
        auto m = shop("Solar panel mount", panel);
        float z1 = height - .24f;
        m.box(Z * (z1 - .035f), {.078f, .078f, .115f}, dull, .004f);
        m.rod(Z * z1, Z * (z1 + .045f), .024f, dull, 28);
        for (float s : sides) {
            m.box({s * .034f, .000f, z1 + .062f}, {.006f, .070f, .085f}, dull, .002f);
            bolt(hex, {}, {s * .037f, 0, z1 + .070f}, X * s, .0095f);
            bolt(hex, {}, {s * .039f, 0, z1 - .035f}, X * s, .0085f);
        }
        // 72-cell half-cut laminate rolled into a clear-anodized frame, facing the equator on +Y.
        auto f = m.with(Mat4::translation(Z * (z1 + .105f)) * Mat4::rotation_x(-tilt_) * Mat4::translation(Z * .048f));
        constexpr float w = .60f, h = .54f, d = .030f;
        for (float s : sides) {
            f.box({s * (w * .5f - .006f), 0, 0}, {.012f, h, d}, alloy, .001f);
            f.box({0, s * (h * .5f - .006f), 0}, {w - .024f, .012f, d}, alloy, .001f);
            f.box({s * .10f, 0, -.026f}, {.030f, h * .86f, .022f}, dull, .002f);
        }
        f.box({0, 0, -.040f}, {.27f, .10f, .010f}, dull, .002f);
        f.box({0, 0, .0085f}, {w - .020f, h - .020f, .004f}, black, 0);
        f.box({0, 0, .0055f}, {w - .020f, h - .020f, .003f}, sheet, 0);
        f.box({0, .16f, -.004f}, {.12f, .085f, .020f}, black, .004f);
        // Pseudo-square monocrystalline wafers.
        constexpr int nx = 6, ny = 6;
        float cw = (w - .040f) / nx, ch = (h - .040f) / ny;
        Rng r(seed.child("cells"));
        for (int j = 0; j < ny; ++j)
            for (int i = 0; i < nx; ++i) {
                float a = cw * .5f - .0012f, b = ch * .5f - .0012f, c = .009f;
                auto g = f.at({(i - .5f * (nx - 1)) * cw, (j - .5f * (ny - 1)) * ch, .0108f});
                Mesh wafer;
                wafer.default_material = silicon;
                wafer.default_part = panel;
                wafer.positions = {{a, -b + c, 0}, {a, b - c, 0}, {a - c, b, 0}, {-a + c, b, 0}, {-a, b - c, 0}, {-a, -b + c, 0}, {-a + c, -b, 0}, {a - c, -b, 0}};
                wafer.indices = {0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 5, 0, 5, 6, 0, 6, 7};
                float tone = r.range(-.35f, .35f);
                g.add(wafer, tone);
                for (int k = 0; k < 4; ++k) g.box({(k - 1.5f) * a * .48f, 0, .0002f}, {.0009f, 2 * b, .0003f}, busbar, 0);
            }
        auto lead = CurveSet{};
        lead.name = "Panel lead";
        lead.type = CurveSet::CurveType::RoundBSpline;
        lead.material = cable;
        lead.part = panel;
        Vec3 from = f.xf.transform_point({0, .115f, -.012f}), into{.05f, -half - .085f, boxZ + .215f};
        Vec3 chase{.012f, -half - .0055f, height - .52f};
        lead.add_strand({from, from - Z * .06f, chase, chase - Z * .35f, {.012f, -half - .0055f, boxZ + .55f}, {.020f, -half - .012f, boxZ + .36f}, into + Z * .055f, into - Z * .02f}, std::vector<float>(8, .0042f));
        out.curves.push_back(std::move(lead));
        if (env.snow_load > .05f) f.box({0, -.03f, .016f + .035f * env.snow_load}, {w - .02f, h - .09f, .07f * env.snow_load}, snow, .03f * env.snow_load);
    }

    void enclosure() {
        // Door side faces away from traffic.
        constexpr float w = .32f, h = .42f, d = .19f;
        auto f = shop("Battery and controller box", battery).facing({0, -half - .012f, boxZ}, Y * -1);
        f.box({0, 0, d * .5f + .008f}, {w, h, d}, box_, .008f);
        f.box({0, 0, d + .0085f}, {w - .010f, h - .010f, .003f}, dark, 0);
        f.box({0, 0, d + .017f}, {w + .008f, h + .008f, .014f}, box_, .005f);
        f.box({0, h * .5f + .011f, d * .5f + .020f}, {w + .024f, .010f, d + .050f}, box_, .003f);
        for (float s : sides) {
            f.rod({-w * .5f - .004f, s * .13f - .03f, d + .012f}, {-w * .5f - .004f, s * .13f + .03f, d + .012f}, .0065f, dull, 12);
            f.box({0, s * .155f, -.002f}, {.19f, .040f, .020f}, dull, .002f);
            // U-bolts pass around the tube.
            f.box({0, s * .155f, -2 * half - .018f}, {.115f, .032f, .006f}, dull, .001f);
            for (float t : sides) {
                f.rod({t * .045f, s * .155f, -2 * half - .032f}, {t * .045f, s * .155f, .004f}, .0045f, dull, 12);
                bolt(hex, f.xf, {t * .045f, s * .155f, -2 * half - .021f}, Z * -1, .0075f);
            }
        }
        f.rod({w * .5f - .038f, 0, d + .023f}, {w * .5f - .038f, 0, d + .032f}, .014f, dull, 24);
        f.box({w * .5f - .038f, 0, d + .034f}, {.004f, .018f, .005f}, dark, 0);
        auto label = f.at({-.02f, .085f, d + .0245f});
        label.plate(rounded_rect(.150f, .082f, .005f), .0006f, white);
        label.at(Z * .0010f).text("12 VDC", {0, .015f}, .022f, film);
        label.at(Z * .0010f).text("SOLAR BEACON", {0, -.019f}, .0115f, film);
        for (int k = 0; k < 5; ++k) f.with(Mat4::translation({0, -.130f + k * .012f, d + .0245f}) * Mat4::rotation_x(-.6f)).box({}, {.10f, .009f, .0015f}, box_, 0);
        f.rod({.05f, -h * .5f - .022f, .08f}, {.05f, -h * .5f, .08f}, .014f, black, 6);
        // Weatherproof loom to the beacon bar and the button.
        CurveSet loom;
        loom.name = "Control cable";
        loom.type = CurveSet::CurveType::RoundBSpline;
        loom.material = cable;
        loom.part = battery;
        auto at = [&](Vec3 p) { return f.xf.transform_point(p); };
        loom.add_strand({at({.05f, -h * .5f - .01f, .08f}), at({.05f, -h * .5f - .07f, .075f}), at({.045f, -h * .5f - .14f, .02f}), at({.018f, -h * .5f - .20f, -.005f}), at({.015f, -.52f, -.006f}), at({.015f, -.60f, -.022f})}, std::vector<float>(6, .0042f));
        out.curves.push_back(std::move(loom));
    }

    void pushbutton() {
        float z = walk + 1.05f;
        auto f = shop("Push-button station", button).facing({0, half, z}, Y);
        f.box({0, .02f, .011f}, {.085f, .30f, .022f}, dull, .004f);
        f.at({0, .02f, .022f}).plate(rounded_rect(.132f, .365f, .018f), .014f, yellow);
        f.at({0, .098f, .0362f}).plate(rounded_rect(.118f, .180f, .010f), .0008f, white);
        auto art = f.at({0, .098f, .0374f});
        art.text("START CROSSING", {0, .073f}, .0078f, film);
        art.text("PUSH BUTTON", {0, .052f}, .0108f, film);
        art.text("TO CROSS", {0, .034f}, .0108f, film);
        limb(art, {-.001f, .013f}, {.0f, .0132f}, .0066f, .0066f, film);
        limb(art, {.001f, .000f}, {.002f, -.022f}, .0062f, .0050f, film);
        limb(art, {.002f, -.022f}, {-.010f, -.052f}, .0048f, .0026f, film);
        limb(art, {.002f, -.022f}, {.014f, -.050f}, .0048f, .0026f, film);
        limb(art, {.001f, .001f}, {-.013f, -.015f}, .0032f, .0020f, film);
        limb(art, {.001f, .001f}, {.014f, -.014f}, .0032f, .0020f, film);
        art.stroke({.032f, -.072f}, {-.030f, -.072f}, .0032f, film);
        for (float s : sides) art.stroke({-.032f, -.072f}, {-.019f, -.072f + s * .009f}, .0028f, film);
        // Two-inch vandal-resistant plunger with a raised vibrotactile arrow.
        auto k = f.at({0, -.092f, .036f});
        k.lathe({{.057f, 0}, {.056f, .016f}, {.050f, .026f}, {.038f, .028f}, {.036f, .021f}}, yellow, 44);
        k.lathe({{.0345f, .014f}, {.0340f, .030f}, {.026f, .037f}, {0, .040f}}, alloy, 36);
        k.at(Z * .0385f).plate({{-.020f, 0}, {-.006f, -.012f}, {-.007f, -.004f}, {.018f, -.004f}, {.018f, .004f}, {-.007f, .004f}, {-.006f, .012f}}, .0035f, yellow, {-.008f, 0});
        for (int i = 0; i < 5; ++i) f.with(Mat4::translation({(i - 2) * .010f, -.158f, .0362f})).box({}, {.004f, .014f, .001f}, dark, 0);
        for (float s : sides) bolt(hex, f.xf, {0, .02f + s * .170f, .036f}, Z, .0048f);
    }

    void build() {
        height = clampf(params.get_float("height", 3.8f), 3.2f, 5);
        boxZ = height - 2.08f;
        auto phase = params.get_string("beacon_state", "left");
        flash = phase == "left" ? 0 : phase == "right" ? 1 : -1;
        parts();
        palette();
        hex = hex_bolt(post, dull);
        sweepings(debris, leaf);
        ground();
        upright();
        signs();
        rrfb();
        solar();
        enclosure();
        pushbutton();

        CutoutVolume pad;
        pad.center = {.5f * (backX + 3.6f), .5f * (rearY + frontY), 0};
        pad.half_extents = {.5f * (3.6f - backX) + 1, .5f * (frontY - rearY) + 1, 1};
        pad.blend_width = 2;
        pad.surface_material = mat_id(B::AsphaltWeathered);
        out.cutouts.push_back(pad);
        auto& hint = out.terrain_hint;
        hint.patch_radius = 34;
        hint.slope_deg = 0;
        hint.relief_amplitude = .012f;
        hint.ground_material = hint.accent_material = mat_id(B::AsphaltWeathered);
        hint.accent_radius = 2;
        hint.scatter_grass = false;
        hint.preferred_camera_dist = 6;
        hint.preferred_target_z = 2.45f;
        close(2400 * (curbX - backX) * (frontY - rearY) * .13 + 6.1 * height + 38, .7f);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "solar_flashing_crosswalk_beacon";
    out.category = "structure.road";
    Yard(out, seed, env, params).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("solar_flashing_crosswalk_beacon", "structure.road",
                    "Solar rapid-flashing pedestrian beacon with pentagon crossing sign, arrow plaque, battery box, push button and curb ramp",
                    generate_asset)
