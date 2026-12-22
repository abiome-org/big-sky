#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {
using namespace sierra;
using B = BuiltinMaterial;

constexpr Vec3 up{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
float sq(float x) { return x * x; }

// One draw per array slot keeps the stream order independent of the compiler.
template <size_t N> std::array<float, N> draws(Rng& r) {
    std::array<float, N> v;
    for (float& x : v) x = r.uniform();
    return v;
}

Mat4 orient(Vec3 base, Vec3 axis, float roll, Vec3 scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale.x, cross(frame.normal, x) * scale.y, frame.normal * scale.z, base);
}

// Linear RGB plus 850 nm reflectance.
constexpr Vec4 sapwood{.430f, .285f, .150f, .58f};
constexpr Vec4 heartwood{.250f, .122f, .054f, .47f};
constexpr Vec4 latewood{.200f, .098f, .043f, .42f};
constexpr Vec4 greyed{.245f, .216f, .178f, .40f};
constexpr Vec4 check_dark{.024f, .017f, .012f, .07f};
constexpr Vec4 bark_ridge{.105f, .071f, .049f, .21f};
constexpr Vec4 bark_inner{.150f, .066f, .031f, .28f};
constexpr Vec4 bark_furrow{.026f, .017f, .012f, .08f};
constexpr Vec4 humus{.042f, .027f, .016f, .085f};
constexpr Vec4 duff_tone{.098f, .056f, .029f, .19f};
constexpr Vec4 chip_tone{.260f, .165f, .085f, .46f};
constexpr Vec4 rim_tone{.094f, .064f, .038f, .149f}; // Matches SierraSoil at the outer rim.

struct Vert {
    Vec3 p;
    Vec4 color;
    SurfaceAttrs attrs{};
    MaterialId material = 0;
};

// Append a rectangular vertex sheet. eval(s, t) runs over the unit square and
// dP/ds x dP/dt points out of the solid. A closed sheet wraps around in t.
template <class Eval> void sheet(Mesh& m, int ns, int nt, bool closed, PartId part, Eval eval) {
    const uint32_t base = m.positions.size(), cols = closed ? nt : nt + 1;
    std::vector<MaterialId> mats;
    for (int i = 0; i <= ns; ++i)
        for (uint32_t j = 0; j < cols; ++j) {
            Vert v = eval(float(i) / ns, float(j) / nt);
            m.positions.push_back(v.p);
            m.attrs.push_back(v.attrs);
            m.vertex_albedo.push_back(v.color);
            mats.push_back(v.material);
        }
    for (uint32_t i = 0; i < uint32_t(ns); ++i)
        for (uint32_t j = 0; j < uint32_t(nt); ++j) {
            uint32_t next = (j + 1) % cols, a = i * cols + j, b = a + cols, d = i * cols + next, c = d + cols;
            std::array<uint32_t, 6> quad = (i + j) % 2 ? std::array<uint32_t, 6>{a, b, c, a, c, d} : std::array<uint32_t, 6>{a, b, d, b, c, d};
            for (auto k : quad) m.indices.push_back(base + k);
            m.face_materials.insert(m.face_materials.end(), {mats[a], mats[c]});
            m.face_parts.insert(m.face_parts.end(), {part, part});
        }
}

// Convex cross-section in the x-z plane, counterclockwise about -y. Edge i joins
// corner i to i + 1 and is either a split face or the bark of the original round.
struct Section {
    std::vector<Vec2> corners;
    std::vector<bool> bark;
    Vec2 pith;
    float round = 0;
};

Vec2 turn(Vec2 p, float a, bool mirror) {
    if (mirror) p.x = -p.x;
    float c = std::cos(a), s = std::sin(a);
    return {c * p.x + s * p.y, c * p.y - s * p.x}; // Matches Mat4::rotation_y on (x, z).
}

struct Placed {
    std::vector<Vec2> corners;
    float lo = 1e9f, hi = -1e9f, bottom = 1e9f, top = -1e9f;
    explicit Placed(std::vector<Vec2> pts) : corners(std::move(pts)) {
        for (Vec2 p : corners) {
            lo = std::min(lo, p.x);
            hi = std::max(hi, p.x);
            bottom = std::min(bottom, p.y);
            top = std::max(top, p.y);
        }
    }
    void shift(Vec2 d) {
        for (Vec2& p : corners) p += d;
        lo += d.x;
        hi += d.x;
        bottom += d.y;
        top += d.y;
    }
    // Upper (sign +1) or lower (sign -1) outline height at x.
    float envelope(float x, float sign) const {
        float best = -1e9f;
        for (size_t i = 0; i < corners.size(); ++i) {
            Vec2 a = corners[i], b = corners[(i + 1) % corners.size()];
            if (x < std::min(a.x, b.x) - 1e-6f || x > std::max(a.x, b.x) + 1e-6f) continue;
            if (std::abs(b.x - a.x) < 1e-6f) best = std::max({best, sign * a.y, sign * b.y});
            else best = std::max(best, sign * lerpf(a.y, b.y, saturate((x - a.x) / (b.x - a.x))));
        }
        return sign * best;
    }
};

struct Seat {
    int kind = 0;
    float angle = 0;
    bool mirror = false;
    Vec2 at;
};

struct Cordwood {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId ends = out.register_part("Sawn billet ends", "deadwood.cut_face");
    PartId faces = out.register_part("Split faces", "deadwood.split");
    PartId rind = out.register_part("Bark", "tree.bark");
    PartId runner = out.register_part("Ground runners", "deadwood.runner");
    PartId chips = out.register_part("Bark chips and splinters", "ground.litter");
    PartId grass = out.register_part("Rank grass", "vegetation.grass");
    float rick, stack_height, billet, grey;
    float base_z = .085f;
    int ranks;
    Vec3 noise;
    std::vector<Section> sections;
    std::vector<uint32_t> ids;
    int crib_first = 0;
    MaterialId wood_mat, end_mat, bark_mat, chip_mat;

    Cordwood(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        rick = clampf(params.get_float("length", 3.5f), 1.6f, 9);
        stack_height = clampf(params.get_float("height", 1.4f), .5f, 2.4f);
        ranks = std::clamp(int(std::lround(params.get_float("depth", 1.2f) / .4f)), 1, 5);
        billet = .385f;
        grey = saturate(params.get_float("greying", .02f + .46f * env.weathering + .18f * env.age));
        noise = Rng(seed.child("habit")).unit_sphere() * 19;
        auto derive = [&](B base, const char* name, Vec4 c, float rough, float bump, float scale, Vec3 stain) {
            auto m = out.custom_materials.get(mat_id(base));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
            m.roughness = rough;
            m.bump_strength = bump;
            m.bump_scale = scale;
            m.weathering_tint = stain;
            m.coat_roughness = .72f; // Damp wood scatters; it never forms a film.
            m.density_kg_m3 = 560;
            m.combustibility = .8f;
            return out.custom_materials.register_material(m);
        };
        wood_mat = derive(B::LimeMortar, "Seasoned split wood", sapwood, .82f, .12f, 75, {.17f, .14f, .105f});
        end_mat = derive(B::LimeMortar, "Sawn end grain", heartwood, .86f, .10f, 110, {.16f, .13f, .098f});
        bark_mat = derive(B::SierraSoil, "Billet bark", bark_ridge, .94f, .45f, 70, {.040f, .033f, .024f});
        chip_mat = derive(B::LimeMortar, "Splitting debris", chip_tone, .9f, .12f, 100, {.13f, .095f, .065f});
        TerrainHint& h = out.terrain_hint;
        h.preferred_camera_dist = rick * 2.1f;
        h.preferred_target_z = stack_height * .5f;
        h.slope_deg = 2;
        h.relief_amplitude = 0; // Relief has its own seed, so only the plane can be matched exactly.
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_radius = 0;
        h.grass_density = 1.15f;
        h.patch_radius = 15;
        // Billets were stacked on a levelled strip.
        CutoutVolume pad;
        pad.half_extents = {.5f * rick + .15f, .2f * ranks + .12f, .5f};
        pad.blend_width = 1.3f;
        out.cutouts.push_back(pad);
    }

    // Quarter, eighth and half splits, heart pieces with no bark, and unsplit limb rounds.
    Section section(int k) const {
        Rng r(seed.child("section", k));
        auto d = draws<6>(r);
        Section s;
        s.round = lerpf(.115f, .172f, d[0]);
        float span = std::array<float, 8>{1.35f, .92f, 1.62f, .80f, 1.18f, 3.14f, 1.05f, 6.283f}[k % 8] * lerpf(.88f, 1.10f, d[1]);
        bool whole = k % 8 == 7, heart = k % 8 == 6 || k % 8 == 3;
        if (whole) {
            s.round = lerpf(.036f, .060f, d[0]);
            span = kTwoPi;
        }
        if (k % 8 == 5) {
            s.round *= .66f;
            span = std::min(span, 3.1f);
        }
        std::vector<Vec2> pts;
        std::vector<bool> bark;
        int arc = whole ? 14 : heart ? 1 : 3 + int(span * 3);
        float outer = heart ? s.round * lerpf(.72f, .92f, d[2]) : s.round;
        if (!whole) {
            // The wedge rarely splits exactly through the pith.
            pts.push_back({(d[3] - .5f) * .022f, (d[4] - .5f) * .022f});
            bark.push_back(false);
        }
        for (int i = 0; i <= arc - (whole ? 1 : 0); ++i) {
            float a = span * (float(i) / arc - .5f);
            float bulge = outer * (1 + .035f * std::sin(3 * a + 6 * d[5]) + (heart && i ? .13f * (d[5] - .4f) : 0));
            pts.push_back({bulge * std::cos(a), bulge * std::sin(a)});
            bark.push_back(!heart && (whole || i < arc));
        }
        Vec2 c;
        for (Vec2 p : pts) c += p * (1.f / pts.size());
        for (Vec2& p : pts) p = p - c;
        s.pith = Vec2{} - c;
        s.corners = std::move(pts);
        s.bark = std::move(bark);
        return s;
    }

    // Squared billets chosen for the interlocked end cribs, exactly one layer deep.
    Section crib_section(int k, float layer) const {
        Rng r(seed.child("crib section", k));
        auto d = draws<5>(r);
        float w = lerpf(.052f, .064f, d[0]), h = .5f * layer + .0015f, top = w * lerpf(.62f, .92f, d[1]);
        Section s;
        s.corners = {{-w, -h}, {w, -h}, {lerpf(w, top, .5f), lerpf(-h, h, .62f)}, {top * .82f, h}, {-top * .80f, h}, {-lerpf(w, top, .6f), h * .3f}};
        bool side = d[2] < .55f;
        s.bark = {false, side, side, false, !side, !side};
        s.round = .15f;
        s.pith = {side ? -lerpf(.05f, .10f, d[3]) : lerpf(.05f, .10f, d[3]), -.05f * d[4]};
        return s;
    }

    Prototype billet_mesh(int k, const Section& s) {
        Prototype p;
        p.name = "Billet " + std::to_string(k);
        Mesh m;
        m.name = "Split billet";
        m.default_material = wood_mat;
        m.default_part = faces;
        Vec3 key = noise + Vec3{3.3f * k, 1.7f * k, 0};
        size_t n = s.corners.size();
        std::vector<float> run(n + 1);
        for (size_t i = 0; i < n; ++i) run[i + 1] = run[i] + length(s.corners[(i + 1) % n] - s.corners[i]);
        struct Rim {
            Vec2 p, normal;
            float bark, corner;
        };
        auto rim = [&](float t) {
            float at = t * run[n];
            size_t i = std::min<size_t>(n - 1, std::upper_bound(run.begin(), run.end(), at) - run.begin() - 1);
            Vec2 a = s.corners[i], b = s.corners[(i + 1) % n], e = b - a;
            float len = std::max(1e-5f, length(e)), f = (at - run[i]) / len;
            Vec2 normal = Vec2{e.y, -e.x} / len;
            float edge = std::min(at - run[i], run[i + 1] - at);
            bool before = s.bark[(i + n - 1) % n], after = s.bark[(i + 1) % n];
            float corner = s.bark[i] && (f < .5f ? before : after) ? 1 : smoothstep(0, .010f, edge);
            return Rim{a + e * f, normal, s.bark[i] ? 1.f : 0.f, corner};
        };
        constexpr int around = 72, along = 20, inward = 34;
        auto skin = [&](float u, float t) {
            Rim r = rim(t);
            float y = (u - .5f) * billet;
            Vec3 q = key + Vec3{r.p.x, y, r.p.y};
            Vert v;
            float grain = gradient_noise(q * Vec3{95, 4.5f, 95}), slab = gradient_noise(q * Vec3{26, 3.4f, 26}), blotch = fbm(q * 7, 3);
            float relief;
            if (r.bark > 0) {
                float line = std::abs(gradient_noise(q * Vec3{36, 9, 36})), notch = std::abs(gradient_noise(q * Vec3{21, 34, 21}));
                float ridge = smoothstep(.03f, .20f, line) * (.55f + .45f * smoothstep(.02f, .10f, notch));
                float bared = smoothstep(.30f, .36f, blotch + .12f * k / 40); // Bark knocked loose by the maul.
                relief = lerpf(.0015f + .0085f * ridge + .002f * blotch, -.003f, bared);
                v.color = mix(bark_furrow, bark_ridge * (1 + 1.1f * blotch + .35f * grain), ridge);
                v.color = mix(v.color, bark_inner * (1 + .6f * grain), bared);
                v.material = bark_mat;
            } else {
                // Riven faces follow the fibre: long shallow steps with torn threads.
                float tear = std::max(0.f, gradient_noise(q * Vec3{48, 2.2f, 48}));
                relief = .0052f * slab + .0020f * grain + .0045f * tear - .003f;
                float depth = std::hypot(r.p.x - s.pith.x, r.p.y - s.pith.y) / s.round;
                Vec4 c = mix(heartwood, sapwood, smoothstep(.60f, .82f, depth + .12f * blotch)) * (1 + .42f * grain + .34f * slab + .3f * blotch);
                v.color = mix(c, greyed * (1 + .3f * grain + .2f * slab), saturate(.85f * grey + .5f * blotch));
                v.material = wood_mat;
            }
            relief -= .0035f * (1 - r.corner);
            Vec2 at = r.p + r.normal * relief;
            // Each saw cut runs slightly out of square.
            float skew = (u - .5f) * 2 * (.045f * r.p.x * std::sin(k * 1.9f) + .05f * r.p.y * std::cos(k * 2.3f));
            v.p = {at.x, y + skew, at.y};
            return v;
        };
        sheet(m, along, around, true, faces, [&](float u, float t) { return skin(u, t); });
        for (auto& part : m.face_parts) part = faces;
        for (size_t f = 0; f < m.face_materials.size(); ++f)
            if (m.face_materials[f] == bark_mat) m.face_parts[f] = rind;
        // Fan each end from the point nearest the pith, so mesh lines run along the
        // wood rays and a drying check stays crisp from rim to heart.
        auto inside = [&](Vec2 p) {
            float margin = 1e9f;
            for (size_t i = 0; i < n; ++i) {
                Vec2 a = s.corners[i], e = s.corners[(i + 1) % n] - a;
                margin = std::min(margin, (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / std::max(1e-5f, length(e)));
            }
            return margin;
        };
        Vec2 heart = s.pith;
        for (int i = 0; i < 40 && inside(heart) < .004f; ++i) heart = heart * .93f;
        for (int end = 0; end < 2; ++end) {
            std::array<float, around + 1> station;
            std::array<float, around + 1> open{}, inner{};
            for (int i = 0; i <= around; ++i) station[i] = float(i) / around;
            Rng r(seed.child("end checks", 2 * k + end));
            for (int c = 0; c < 9; ++c) {
                auto d = draws<3>(r);
                int at = 2 + int(d[0] * (around - 4));
                if (open[at - 1] + open[at] + open[at + 1] + open[std::max(0, at - 2)] + open[at + 2] > 0) continue;
                open[at] = c < 2 ? 1 : lerpf(.35f, .8f, d[1]);
                inner[at] = c < 2 ? .02f : lerpf(.2f, .7f, d[2]);
                station[at - 1] = station[at] - .24f / around;
                station[at + 1] = station[at] + .24f / around;
            }
            sheet(m, inward, around, true, ends, [&](float w, float t) {
                int column = int(std::lround(t * around));
                // Mirrored perimeter on the far end keeps both faces pointing out.
                float at_t = station[end ? column : (around - column) % around];
                int check = end ? column : (around - column) % around;
                Vert edge = skin(float(end), at_t);
                float rho = 1 - .995f * w, side = end ? 1 : -1;
                Vec2 at = heart + (Vec2{edge.p.x, edge.p.z} - heart) * rho;
                Vec2 d = at - s.pith;
                float dist = length(d), a = std::atan2(d.y, d.x);
                Vec3 q = key + Vec3{at.x, 7.f * end, at.y};
                float wobble = gradient_noise(q * 14), blotch = fbm(q * 11, 3), speck = gradient_noise(q * 160);
                float ring = dist * 78 + .7f * wobble, phase = ring - std::floor(ring);
                float late = smoothstep(.25f, .80f, phase) * (1 - smoothstep(.88f, 1.f, phase));
                float vigor = value_noise(key + Vec3{std::floor(ring) * .77f, 2, 1});
                Vec4 c = mix(heartwood, sapwood, smoothstep(.62f, .74f, dist / s.round + .05f * wobble));
                c = mix(c, latewood, late * (.45f + .55f * vigor));
                c = mix(c, greyed * (1 - .45f * late), saturate(.95f * grey + .7f * blotch - .06f));
                c = c * (1 + .28f * speck + .22f * gradient_noise(key + radial(a) * 14));
                float crack = open[check] * smoothstep(inner[check], inner[check] + .3f, rho) * smoothstep(1.f, .97f, rho * (open[check] < 1 ? 1 : 0));
                c = mix(c, check_dark, .95f * saturate(1.4f * crack));
                // Weather stain creeps in from the bark side.
                c = mix(c, {.060f, .048f, .036f, .15f}, .50f * grey * smoothstep(.05f, .30f, gradient_noise(q * 9 + Vec3(3))));
                bool cork = edge.material == bark_mat && w < .10f;
                Vert v;
                v.p = {at.x, lerpf(edge.p.y, side * .5f * billet, w) + side * (.0012f * gradient_noise(q * 45) - .009f * crack - .0025f * (w == 0)), at.y};
                v.color = cork ? mix(bark_inner, bark_furrow, saturate(.6f + speck)) : c;
                v.material = cork ? bark_mat : end_mat;
                return v;
            });
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        return p;
    }

    uint32_t prototype(Prototype p) {
        for (auto& c : p.curves) {
            c.vertices.shrink_to_fit();
            c.indices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        for (auto& m : p.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        return id;
    }

    // Vertical fall until the first outline contact below, on the floor or a billet.
    static float drop(const Placed& a, const std::vector<Placed>& pile, float floor, float& left, float& right) {
        float fall = a.bottom - floor, mid = .5f * (a.lo + a.hi);
        left = right = 1e9f;
        auto probe = [&](float x, float gap) {
            fall = std::min(fall, gap);
            (x < mid ? left : right) = std::min(x < mid ? left : right, gap);
        };
        for (auto& b : pile) {
            if (b.hi <= a.lo || b.lo >= a.hi) continue;
            auto test = [&](float x) {
                if (x < std::max(a.lo, b.lo) || x > std::min(a.hi, b.hi)) return;
                probe(x, a.envelope(x, -1) - b.envelope(x, 1));
            };
            for (Vec2 p : a.corners) test(p.x);
            for (Vec2 p : b.corners) test(p.x);
            test(std::max(a.lo, b.lo));
            test(std::min(a.hi, b.hi));
        }
        for (Vec2 p : a.corners) probe(p.x, p.y - floor);
        left -= fall;
        right -= fall;
        return fall;
    }

    // Stack one rank as a person would: try each split several ways round and keep
    // the seat that sits lowest and bears on both sides.
    std::vector<Seat> pack(int rank, float half_width, float ceiling) const {
        std::vector<Placed> pile;
        std::vector<Seat> seats;
        int misses = 0;
        for (int i = 0; i < 700 && misses < 26; ++i) {
            Rng r(seed.child("seat", rank * 1000 + i));
            int kind = r.range_int(0, crib_first - 1);
            // Small rounds are chinked in sparingly.
            if (kind % 8 == 7 && r.chance(.45f)) kind = r.range_int(0, 6);
            float best = 1e9f;
            Seat seat;
            std::vector<Vec2> shape;
            for (int c = 0; c < 170; ++c) {
                auto d = draws<3>(r);
                bool mirror = d[0] < .5f;
                float angle = kTwoPi * d[1];
                std::vector<Vec2> pts;
                for (Vec2 p : sections[kind].corners) pts.push_back(turn(p, angle, mirror));
                Placed a(std::move(pts));
                float room = half_width - .5f * (a.hi - a.lo);
                float x = lerpf(-room, room, d[2]) - .5f * (a.lo + a.hi);
                float lift = 4 - a.bottom;
                a.shift({x, lift});
                float left, right, fall = drop(a, pile, base_z, left, right);
                float tip = std::max(0.f, std::min(left, .05f) - .004f) + std::max(0.f, std::min(right, .05f) - .004f);
                float score = a.top - fall + .5f * (a.bottom - fall) + 1.6f * tip;
                if (score < best && a.top - fall < ceiling) {
                    best = score;
                    seat = {kind, angle, mirror, {x, lift - fall - .0015f}};
                    a.shift({0, -fall - .0015f});
                    shape = a.corners;
                }
            }
            if (best > 1e8f) {
                ++misses;
                continue;
            }
            pile.emplace_back(std::move(shape));
            seats.push_back(seat);
        }
        return seats;
    }

    InstanceState billet_state(Rng& r) const {
        auto d = draws<3>(r);
        InstanceState st;
        float gain = lerpf(.50f, 1.22f, d[0]), hue = lerpf(-.08f, .24f, d[1]);
        // A minority come from a paler, yellower log.
        if (d[2] < .22f) st.tint_scale = {gain * 1.12f, gain * 1.14f, gain * 1.02f};
        else st.tint_scale = {gain * (1 + hue), gain, gain * (1 - .9f * hue)};
        return st;
    }

    void stack() {
        constexpr int kinds = 24, crib_kinds = 6;
        int layers = std::max(3, int(std::lround((stack_height - base_z) / .094f)));
        float layer = (stack_height - base_z) / layers;
        for (int k = 0; k < kinds; ++k) sections.push_back(section(k));
        crib_first = kinds;
        for (int k = 0; k < crib_kinds; ++k) sections.push_back(crib_section(k, layer));
        for (size_t k = 0; k < sections.size(); ++k) ids.push_back(prototype(billet_mesh(k, sections[k])));

        const float crib = .42f, half = .5f * rick, inner = half - crib - .006f;
        auto rank_y = [&](int k) { return (k - .5f * (ranks - 1)) * .402f; };
        for (int rank = 0; rank < ranks; ++rank) {
            // The outer courses were topped off unevenly as wood was drawn down.
            float ceiling = stack_height + .02f - (rank == 1 ? .05f : 0) - .12f * env.wind_damage;
            for (const Seat& s : pack(rank, inner, ceiling)) {
                Rng r(seed.child("billet", rank * 1000 + int(out.instances[ids[s.kind]].count()) * 40 + s.kind));
                auto d = draws<3>(r);
                float y = rank_y(rank) + lerpf(-.020f, .020f, d[0]);
                Mat4 xf = Mat4::translation({s.at.x, y, s.at.y}) * Mat4::rotation_y(s.angle);
                if (s.mirror) xf = xf * Mat4::rotation_z(kPi);
                auto st = billet_state(r);
                out.instances[ids[s.kind]].add(xf * Mat4::scale({1, lerpf(.96f, 1.03f, d[1]), 1}), st);
            }
        }
        for (int side = -1; side <= 1; side += 2)
            for (int j = 0; j < layers; ++j) {
                float z = base_z + (j + .5f) * layer, cx = side * (half - .5f * crib);
                bool lengthwise = j % 2 == 0;
                int count = lengthwise ? 3 * ranks : std::max(3, int(std::lround(ranks * .402f / .134f)));
                for (int i = 0; i < count; ++i) {
                    Rng r(seed.child("crib", (side > 0) * 100000 + j * 100 + i));
                    auto d = draws<6>(r);
                    Vec3 at{cx, 0, z};
                    float yaw = lerpf(-.03f, .03f, d[0]) + (d[1] < .5f ? kPi : 0);
                    if (lengthwise) {
                        at.x += (i % 3 - 1) * .137f + lerpf(-.006f, .006f, d[2]);
                        at.y = rank_y(i / 3) + lerpf(-.014f, .014f, d[3]);
                    } else {
                        at.y = ((i + .5f) / count - .5f) * (ranks * .402f - .02f) + lerpf(-.006f, .006f, d[2]);
                        at.x += lerpf(-.012f, .012f, d[3]);
                        yaw += kHalfPi;
                    }
                    auto st = billet_state(r);
                    int kind = crib_first + int(d[4] * crib_kinds);
                    float stretch = lengthwise ? 1.f : crib / billet;
                    // Alternate billets sit wide face up, as they would to interlock.
                    Mat4 xf = Mat4::translation(at) * Mat4::rotation_z(yaw);
                    if (d[5] < .5f) xf = xf * Mat4::rotation_y(kPi);
                    out.instances[ids[kind]].add(xf * Mat4::scale({1, stretch, 1}), st);
                }
            }
    }

    // Peeled poles keep the first course off wet ground.
    void runners() {
        Mesh m;
        m.name = "Runner poles";
        m.default_material = bark_mat;
        m.default_part = runner;
        int count = 2 * ranks;
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("runner", i));
            auto d = draws<4>(r);
            float y = ((i / 2) - .5f * (ranks - 1)) * .402f + (i % 2 ? .105f : -.105f), rad = lerpf(.050f, .056f, d[0]);
            float half = .5f * rick + lerpf(.02f, .13f, d[1]);
            Vec3 key = noise + Vec3(5.1f * i);
            for (int end = -1; end <= 1; ++end)
                sheet(m, end ? 7 : 120, 20, true, runner, [&](float s, float t) {
                    float a = (end < 0 ? -1 : 1) * t * kTwoPi;
                    float x = end ? end * half : (2 * s - 1) * half, rho = end ? 1 - .98f * s : 1;
                    // Local frame: x along the pole, angle from +y towards +z.
                    Vec3 side{0, std::cos(a), std::sin(a)};
                    Vec3 q = key + Vec3{x, side.y * rad, side.z * rad};
                    float bump = gradient_noise(q * Vec3{4, 40, 40}), wave = .012f * gradient_noise(key + Vec3{x * 1.3f, 0, 0});
                    float ring = std::sin(rho * 40 + bump);
                    Vert v;
                    v.p = Vec3{x, y + wave, base_z - rad} + side * (rho * rad * (1 + .10f * bump));
                    v.color = end ? mix(heartwood, greyed, saturate(grey + .3f)) * (1 + .25f * ring) : mix(bark_furrow, bark_ridge, saturate(.6f + 1.6f * bump));
                    v.material = end ? end_mat : bark_mat;
                    return v;
                });
        }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    float outside(float x, float y) const {
        return std::hypot(std::max(0.f, std::abs(x) - .5f * rick), std::max(0.f, std::abs(y) - .201f * ranks));
    }
    float floor_height(float x, float y) const {
        Vec3 q = noise + Vec3{x, y, 0};
        float z = geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed.child("ground"));
        return z + .012f + .030f * std::exp(-outside(x, y) / .16f) + .018f * fbm(q * 3.1f, 4) + .007f * gradient_noise(q * 17);
    }

    void yard() {
        float rx = .5f * rick + .95f, ry = .2f * ranks + 1.15f;
        Mesh m;
        m.name = "Trampled chip yard";
        m.default_material = mat_id(B::SierraSoil);
        m.default_part = chips;
        sheet(m, 150, 120, false, chips, [&](float s, float t) {
            float u = 2 * s - 1, w = 2 * t - 1, x = u * rx, y = w * ry;
            Vec3 q = noise + Vec3{x, y, 0};
            float rim = std::pow(std::pow(std::abs(u), 4.f) + std::pow(std::abs(w), 4.f), .25f);
            float fade = 1 - smoothstep(.46f, .97f, rim + .32f * fbm(q * 1.5f, 4));
            float mottle = fbm(q * 5.5f, 4), speck = gradient_noise(q * 36);
            Vec4 c = mix(duff_tone, humus, saturate(.45f + 1.5f * mottle)) * (1 + .5f * speck);
            // Splitting sheds pale dust on the working side.
            float work = std::exp(-sq((y - .2f * ranks - .45f) / .42f)) + .4f * std::exp(-outside(x, y) / .12f);
            c = mix(c, mix(chip_tone, chip_tone * .55f, grey) * (1 + .6f * speck), .62f * smoothstep(.25f, .85f, work + 1.1f * mottle));
            Vert v;
            float ground = geom_ops::sample_terrain_height(x, y, out.terrain_hint, out.cutouts, seed.child("ground"));
            v.p = {x, y, lerpf(ground - .010f, floor_height(x, y), fade)};
            v.color = mix(rim_tone, c, fade);
            v.material = mat_id(B::SierraSoil);
            return v;
        });
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    Vec3 beside(float u, float side, float gap) const {
        float hx = .5f * rick + .1f, hy = .201f * ranks;
        Vec3 p = side < .42f ? Vec3{hx * (2 * u - 1), hy + gap, 0}
               : side < .74f ? Vec3{hx * (2 * u - 1), -hy - gap, 0}
                             : Vec3{(side < .87f ? 1.f : -1.f) * (hx - .05f + gap), (hy + .3f) * (2 * u - 1), 0};
        p.z = floor_height(p.x, p.y);
        return p;
    }

    void litter() {
        std::array<uint32_t, 5> flakes;
        for (int k = 0; k < 5; ++k) {
            bool shard = k >= 3;
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 12;
            o.fracture_strength = .5f;
            o.material = shard ? chip_mat : bark_mat;
            o.part = chips;
            Prototype p;
            p.name = shard ? "Wood shard " + std::to_string(k) : "Bark chip " + std::to_string(k);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("flake", k), shard ? Vec3{1, .16f, .07f} : Vec3{1, .52f, .15f}, o));
            p.meshes.back().uvs.clear();
            p.meshes.back().tangents.clear();
            flakes[k] = prototype(std::move(p));
        }
        for (int i = 0; i < 1900; ++i) {
            Rng r(seed.child("chip", i));
            auto d = draws<8>(r);
            float size = lerpf(.007f, .062f, std::pow(d[0], 3.2f)), yaw = d[1] * kTwoPi, gain = lerpf(.6f, 1.5f, d[2]);
            Vec3 p = beside(d[3], d[4], .85f * std::pow(d[5], 1.7f)) + up * (.09f * size);
            InstanceState st;
            st.tint_scale = {gain * (.94f + .16f * d[6]), gain, gain * (1.06f - .16f * d[6])};
            out.instances[flakes[i % 5]].add(orient(p, normalize(up + radial(yaw) * (.35f * d[7])), yaw * 3, Vec3(size)), st);
        }
        // Splits that rolled off the working face.
        for (int i = 0; i < 6; ++i) {
            Rng r(seed.child("spill", i));
            auto d = draws<5>(r);
            int kind = int(d[0] * 6) + 8 * (i % 3);
            Vec3 p = beside(.08f + .84f * d[1], i < 4 ? .2f : .6f, .30f + .38f * d[2]);
            // Rest the split on its widest face.
            const auto& pts = sections[kind].corners;
            float best = 0, angle = 0;
            for (size_t c = 0; c < pts.size(); ++c) {
                Vec2 e = pts[(c + 1) % pts.size()] - pts[c];
                if (length(e) > best) {
                    best = length(e);
                    angle = std::atan2(e.y, e.x);
                }
            }
            float bottom = 1e9f;
            for (Vec2 c : pts) bottom = std::min(bottom, turn(c, angle, false).y);
            float flip = 0;
            if (bottom > -.012f) flip = kPi;
            if (flip > 0) {
                bottom = 1e9f;
                for (Vec2 c : pts) bottom = std::min(bottom, turn(c, angle + kPi, false).y);
            }
            auto st = billet_state(r);
            Mat4 xf = Mat4::translation(p + up * (-bottom - .012f)) * Mat4::rotation_z(kTwoPi * d[3]) * Mat4::rotation_x(.08f * (d[4] - .5f)) * Mat4::rotation_y(angle + flip);
            out.instances[ids[kind]].add(xf, st);
        }
        CurveSet fibres;
        fibres.name = "Splinters and straw";
        fibres.material = mat_id(B::PonderosaNeedleDry);
        fibres.part = chips;
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("fibre", i));
            auto d = draws<6>(r);
            Vec3 a = beside(d[0], d[1], .9f * std::pow(d[2], 1.4f)) + up * .003f, dir = radial(kTwoPi * d[3]) * lerpf(.015f, .075f, sq(d[4]));
            fibres.add_strand({a, a + dir * .5f + up * .006f, a + dir}, {.0009f, .0010f, .0004f}, 1.6f * d[5] - 1);
        }
        out.curves.push_back(std::move(fibres));
    }

    // Grass left unmown against the runners.
    void rank_grass() {
        float live = (1 - smoothstep(.1f, .5f, env.burn_severity)) * smoothstep(.02f, .22f, env.season);
        std::array<CurveSet, 2> sets;
        for (int k = 0; k < 2; ++k) {
            sets[k].name = k ? "Cured blades" : "Green blades";
            sets[k].material = mat_id(k ? B::DryGrass : B::LiveGrass);
            sets[k].part = grass;
        }
        for (int i = 0; i < 230; ++i) {
            Rng r(seed.child("tuft", i));
            auto d = draws<6>(r);
            Vec3 c = beside(d[0], d[1], .035f + .55f * std::pow(d[2], 2.2f));
            if (gradient_noise(noise + c * 2.1f) < -.12f) continue;
            int blades = 9 + int(18 * d[3]);
            float tall = lerpf(.07f, .27f, d[4]) * std::exp(-1.2f * outside(c.x, c.y));
            for (int b = 0; b < blades; ++b) {
                Rng q(seed.child("blade", i * 100 + b));
                auto e = draws<6>(q);
                Vec3 lean = radial(kTwoPi * e[0]) * lerpf(.1f, .8f, e[1]);
                Vec3 foot = c + radial(kTwoPi * e[2]) * (.03f * e[3]) - up * .01f;
                float h = tall * lerpf(.5f, 1.2f, e[4]), w = lerpf(.0009f, .0022f, e[5]);
                bool green = e[3] < live * (.35f + .5f * d[5]);
                sets[green ? 0 : 1].add_strand({foot, foot + lean * (.22f * h) + up * (.6f * h), foot + lean * h + up * (h * (1 - .35f * e[1]))}, {w, w * .8f, w * .1f}, 1.6f * e[4] - .8f);
            }
        }
        for (auto& s : sets)
            if (!s.empty()) out.curves.push_back(std::move(s));
    }

    void build() {
        stack();
        runners();
        yard();
        litter();
        rank_grass();
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = .3f;
        geom_ops::populate_surface_attrs(out, bake);
        double solid = 0;
        for (size_t k = 0; k < sections.size(); ++k) {
            double area = 0;
            const auto& c = sections[k].corners;
            for (size_t i = 0; i < c.size(); ++i) area += .5 * (c[i].x * c[(i + 1) % c.size()].y - c[i].y * c[(i + 1) % c.size()].x);
            solid += std::abs(area) * billet * out.instances[ids[k]].count();
        }
        out.estimated_mass_kg = solid * 560 * (1 + .35 * env.moisture);
        std::erase_if(out.instances, [](const InstanceGroup& g) { return !g.count(); });
        for (auto& g : out.instances) {
            g.transforms.shrink_to_fit();
            g.states.shrink_to_fit();
        }
        for (auto& c : out.curves) {
            c.vertices.shrink_to_fit();
            c.indices.shrink_to_fit();
            c.vertex_tints.shrink_to_fit();
            c.vertex_v.shrink_to_fit();
        }
        out.bounds = geom_ops::compute_asset_bounds(out);
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out = {};
    out.asset_name = "stacked_cordwood_pile";
    out.category = "vegetation.deadwood";
    Cordwood(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_cordwood_pile", "vegetation.deadwood",
                    "Stacked split firewood rick between interlocked end cribs, with bark chips and trampled duff", generate)
