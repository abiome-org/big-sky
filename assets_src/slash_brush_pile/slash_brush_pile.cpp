#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using Type = CurveSet::CurveType;

constexpr Vec3 up{0, 0, 1};
constexpr float golden_angle = 2.39996323f;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }
Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }
float sq(float x) { return x * x; }

// One draw per array slot keeps the stream order independent of the compiler.
template <size_t N> std::array<float, N> draws(Rng& r) {
    std::array<float, N> v;
    for (float& x : v) x = r.uniform();
    return v;
}
Vec3 jitter(Rng& r) {
    auto d = draws<3>(r);
    return {2 * d[0] - 1, 2 * d[1] - 1, 2 * d[2] - 1};
}

Mat4 orient(Vec3 base, Vec3 axis, float roll, Vec3 scale) {
    Basis frame = Basis::from_normal(axis);
    Vec3 x = frame.to_world(radial(roll));
    return Mat4::from_basis(x * scale.x, cross(frame.normal, x) * scale.y, frame.normal * scale.z, base);
}

CurveSet strands(const char* name, MaterialId material, PartId part, Type type = Type::FlatLinear) {
    CurveSet set;
    set.name = name;
    set.type = type;
    set.material = material;
    set.part = part;
    return set;
}

// Linear RGB plus 850 nm reflectance.
constexpr Vec4 fresh_cut{.470f, .310f, .150f, .60f};
constexpr Vec4 heart_cut{.300f, .150f, .066f, .50f};
constexpr Vec4 latewood{.190f, .092f, .040f, .41f};
constexpr Vec4 greyed{.235f, .206f, .168f, .39f};
constexpr Vec4 check_dark{.024f, .017f, .012f, .07f};
constexpr Vec4 bark_grey{.066f, .050f, .037f, .16f};
constexpr Vec4 bark_brown{.076f, .038f, .021f, .17f};
constexpr Vec4 bark_furrow{.024f, .016f, .011f, .075f};
constexpr Vec4 scuffed{.300f, .165f, .080f, .47f};
constexpr Vec4 humus{.040f, .025f, .015f, .085f};
constexpr Vec4 duff_tone{.105f, .054f, .025f, .19f};
constexpr Vec4 subsoil{.080f, .052f, .030f, .13f};
constexpr Vec4 chip_tone{.300f, .190f, .095f, .50f};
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

// A crooked stem laid along +x between two saw cuts, bowed in y and z.
struct Pole {
    float length, thick, taper;
};

struct SlashPile {
    AssetGeometry& out;
    Seed seed;
    const EnvState& env;
    PartId logs = out.register_part("Sawn logs", "tree.deadwood");
    PartId cuts = out.register_part("Saw cuts", "deadwood.cut_face");
    PartId boughs = out.register_part("Limbed boughs", "tree.branch");
    PartId twigs = out.register_part("Fine dead twigs", "tree.twig");
    PartId needles = out.register_part("Dry needle clusters", "vegetation.dead_foliage");
    PartId chips = out.register_part("Woodchips", "ground.litter");
    PartId soil = out.register_part("Disturbed soil", "ground.soil");
    float radius, height, grey, cured;
    Vec3 noise;
    std::vector<Pole> poles;
    std::vector<uint32_t> pole_ids, bough_ids, tangle_ids, clump_ids;
    MaterialId bark_mat, cut_mat, twig_mat, red_mat, fading_mat, chip_mat;

    SlashPile(AssetGeometry& out, Seed seed, const AssetParams& params, const EnvState& env)
        : out(out), seed(seed), env(env) {
        radius = .5f * clampf(params.get_float("diameter", 4.5f), 1.5f, 12);
        height = clampf(params.get_float("height", 2.0f), .5f, 5) * (1 - .10f * env.age);
        grey = saturate(.02f + .45f * env.weathering + .25f * env.age);
        cured = saturate(params.get_float("curing", .45f + .50f * env.age + .25f * env.weathering)); // Green to red to bare.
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
            m.density_kg_m3 = 480;
            m.combustibility = .9f;
            return out.custom_materials.register_material(m);
        };
        bark_mat = derive(B::SierraSoil, "Slash bark", bark_grey, .93f, .42f, 75, {.050f, .042f, .032f});
        cut_mat = derive(B::LimeMortar, "Saw cut", fresh_cut, .85f, .10f, 105, {.18f, .145f, .105f});
        twig_mat = derive(B::WeatheredTimber, "Dead twig wood", {.120f, .088f, .062f, .27f}, .88f, .12f, 90, {.095f, .080f, .064f});
        chip_mat = derive(B::LimeMortar, "Woodchips", chip_tone, .9f, .12f, 100, {.15f, .11f, .072f});
        auto foliage = [&](const char* name, Vec4 c, Vec4 t) {
            auto m = out.custom_materials.get(mat_id(B::PonderosaNeedleDry));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(c.xyz(), c.w);
            m.transmittance = Spectrum12::from_rgb_and_nir(t.xyz(), t.w);
            m.combustibility = 1;
            m.coat_weight = 0;
            m.roughness = .8f;
            return out.custom_materials.register_material(m);
        };
        red_mat = foliage("Red needles", {.195f, .082f, .027f, .37f}, {.085f, .034f, .010f, .24f});
        fading_mat = foliage("Fading needles", mix({.050f, .072f, .022f, .45f}, {.185f, .110f, .038f, .39f}, cured), {.055f, .040f, .013f, .26f});

        TerrainHint& h = out.terrain_hint;
        h.preferred_camera_dist = radius * 5.2f;
        h.preferred_target_z = height * .45f;
        h.slope_deg = 2;
        h.relief_amplitude = 0; // Relief has its own seed, so only the plane can be matched exactly.
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_radius = 0;
        h.grass_density = .55f;
        h.patch_radius = 16;
    }

    float terrain(float x, float y) const {
        return std::tan(deg_to_rad(out.terrain_hint.slope_deg)) * (.8f * x + .6f * y);
    }

    // Envelope of the settled heap. Machine piling leaves lobes and a blunt crest.
    float heap(float x, float y) const {
        float a = std::atan2(y, x);
        float rim = radius * (.93f + .10f * std::sin(2 * a + noise.x) + .07f * std::sin(3 * a + noise.y) + .04f * std::sin(5 * a + noise.z));
        float t = std::hypot(x - .10f * radius, y + .05f * radius) / rim;
        if (t >= 1) return 0;
        float lump = 1 + .30f * gradient_noise(noise + Vec3{x, y, 0} * 1.05f);
        return .74f * height * std::pow(1 - t * t, .74f) * lump;
    }
    Vec3 heap_normal(float x, float y) const {
        constexpr float e = .12f;
        return normalize(Vec3{heap(x - e, y) - heap(x + e, y), heap(x, y - e) - heap(x, y + e), 2 * e});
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

    Prototype log(int k) {
        Rng r(seed.child("log", k));
        auto d = draws<8>(r);
        bool heavy = k < 6;
        Pole pole{lerpf(1.15f, heavy ? 2.1f : 2.9f, d[0]), heavy ? lerpf(.065f, .115f, d[1]) : lerpf(.024f, .055f, d[1]), lerpf(.55f, .85f, d[2])};
        poles.push_back(pole);
        Prototype p;
        p.name = "Slash log " + std::to_string(k);
        Mesh m;
        m.name = "Log";
        m.default_material = bark_mat;
        m.default_part = logs;
        Vec3 key = noise + Vec3{4.1f * k, 2.3f * k, 0};
        float crook = lerpf(.012f, .062f, d[3]) * pole.length, kink_at = lerpf(.3f, .7f, d[4]), kink = lerpf(-.12f, .12f, d[5]) * pole.length;
        auto axis = [&](float u) {
            // One bow plus a sharper crook where a leader once took over.
            float bend = crook * (std::sin(kPi * u) - .35f * std::sin(kTwoPi * u + 2 * d[6]));
            float angle = kink * std::max(0.f, u - kink_at);
            return Vec3{(u - .5f) * pole.length, bend + angle, .5f * crook * std::sin(2.6f * kPi * u + 5 * d[7])};
        };
        auto girth = [&](float u) {
            float whorl = std::exp(-sq((std::fmod(u * pole.length + d[6], .46f) - .23f) / .035f));
            return pole.thick * lerpf(1, pole.taper, u) * (1 + .10f * whorl);
        };
        const int around = heavy ? 30 : 16, along = int(pole.length * (heavy ? 46 : 32));
        bool papery = k % 3 == 1;
        auto skin = [&](float u, float t) {
            float a = t * kTwoPi, g = girth(u);
            Vec3 dir = normalize(axis(u + .01f) - axis(u - .01f));
            Vec3 side = normalize(cross(up, dir)), top = cross(dir, side);
            Vec3 out_dir = side * std::cos(a) + top * std::sin(a);
            float x = u * pole.length;
            Vec3 q = key + Vec3{x, std::cos(a) * g, std::sin(a) * g};
            float scale = .10f / std::max(.03f, g);
            float line = std::abs(gradient_noise(q * Vec3{9, 30 * scale, 30 * scale})), notch = std::abs(gradient_noise(q * Vec3{31, 13, 13}));
            float blotch = fbm(q * 6, 3), fleck = gradient_noise(q * Vec3{30, 90, 90});
            float ridge = smoothstep(.03f, .20f, line) * (.5f + .5f * smoothstep(.02f, .12f, notch));
            // The grapple and dragging stripped bark in long scuffs.
            float bare = smoothstep(.25f, .29f, gradient_noise(q * Vec3{1.7f, 7, 7} + Vec3(6)) + .12f * blotch);
            Vert v;
            float relief = g * (papery ? .07f : .19f) * (ridge - .4f) + .02f * g * fleck;
            relief = lerpf(relief, -g * .075f + .02f * g * gradient_noise(q * Vec3{4, 60, 60}), bare);
            v.p = axis(u) + out_dir * (g + relief);
            Vec4 bark = mix(bark_furrow, mix(bark_grey, bark_brown, saturate(.5f + 1.6f * blotch)) * (1 + .4f * fleck + .5f * blotch), ridge);
            Vec4 wood = mix(scuffed, greyed, grey) * (1 + .40f * gradient_noise(q * Vec3{3, 75, 75}) + .3f * blotch);
            v.color = mix(bark, wood, bare);
            v.material = bare > .5f ? cut_mat : bark_mat;
            return v;
        };
        sheet(m, along, around, true, logs, skin);
        for (int end = 0; end < 2; ++end)
            sheet(m, heavy ? 13 : 7, around, true, cuts, [&](float w, float t) {
                Vert edge = skin(float(end), end ? t : (t > 0 ? 1 - t : 0));
                Vec3 core = axis(float(end));
                float g = girth(float(end)), rho = 1 - .99f * w;
                Vec3 q = key + Vec3{9.f * end, 0, 0} + (edge.p - core) * rho;
                float dist = rho * g, wobble = gradient_noise(q * 16), speck = gradient_noise(q * 130);
                float ring = dist * 210 + 1.2f * wobble, phase = ring - std::floor(ring);
                float late = smoothstep(.35f, .85f, phase) * (1 - smoothstep(.92f, 1.f, phase));
                float angle = t * kTwoPi, check = 0;
                for (int c = 0; c < 3; ++c) {
                    float off = angle - (c * 2.2f + 1.3f * k + end);
                    off = std::abs(off - kTwoPi * std::round(off / kTwoPi)) * dist;
                    check = std::max(check, (1 - smoothstep(.0008f, .0035f, off)) * smoothstep(.15f, .5f, rho));
                }
                Vec4 c = mix(heart_cut, fresh_cut, smoothstep(.45f, .62f, rho + .08f * wobble));
                c = mix(c, latewood, .75f * late);
                c = mix(c, greyed, saturate(.85f * grey + .5f * wobble)) * (1 + .3f * speck);
                c = mix(c, check_dark, .85f * check);
                bool cork = w < .1f;
                float bias = .10f * dist * std::sin(angle + 1.3f * k); // Hurried cuts are rarely square.
                Vert v;
                v.p = core + (edge.p - core) * rho;
                v.p.x += w > 0 ? (end ? 1 : -1) * (.004f - .006f * check) + bias * smoothstep(0, .2f, w) : 0;
                v.color = cork ? mix(bark_furrow, bark_brown, .6f) : c;
                v.material = cork ? bark_mat : cut_mat;
                return v;
            });
        // Limb nubs where the saw passed along the stem.
        int nubs = heavy ? 6 : 8;
        for (int i = 0; i < nubs; ++i) {
            Rng q(seed.child("nub", k * 100 + i));
            auto e = draws<5>(q);
            float u = (i + .2f + .6f * e[0]) / nubs, a = i * golden_angle + e[1], g = girth(u);
            Vec3 dir = normalize(axis(u + .01f) - axis(u - .01f)), side = normalize(cross(up, dir)), top = cross(dir, side);
            Vec3 n = normalize(side * std::cos(a) + top * std::sin(a) + dir * lerpf(.1f, .7f, e[2]));
            Basis f = Basis::from_normal(n);
            float rad = g * lerpf(.15f, .30f, e[3]), len = g * .85f + lerpf(.012f, .11f, sq(e[4]));
            Vec3 foot = axis(u);
            sheet(m, 6, 9, true, logs, [&](float s, float t) {
                Vec3 ring = f.to_world(radial(-t * kTwoPi)); // s runs outwards, so t turns clockwise.
                float close = s > .95f ? .03f : 1;
                Vert v;
                v.p = foot + n * (len * std::min(1.f, s * 1.2f)) + ring * (rad * close * (1.25f - .3f * s));
                v.color = s > .8f ? mix(fresh_cut, greyed, grey) : bark_brown;
                v.material = s > .8f ? cut_mat : bark_mat;
                return v;
            });
        }
        geom_ops::compute_normals(m);
        p.meshes.push_back(std::move(m));
        return p;
    }

    // Needles stand in brushes near shoot tips and mat together as they cure.
    void brush(CurveSet& set, Seed key, Vec3 a, Vec3 b, int count, float len) {
        Vec3 dir = normalize(b - a);
        Basis f = Basis::from_normal(dir);
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("needle", i));
            auto d = draws<6>(r);
            Vec3 side = f.to_world(radial(kTwoPi * d[0]));
            Vec3 foot = lerp(a, b, d[1]), aim = normalize(dir * lerpf(.35f, 1.3f, d[2]) + side - up * (.25f + .5f * cured));
            float l = len * lerpf(.6f, 1.15f, d[3]), w = lerpf(.0007f, .0011f, d[4]);
            Vec3 bend = side * (.18f * l * (d[5] - .5f)) - up * (.16f * l * cured);
            set.add_strand({foot, foot + aim * (.55f * l) + bend * .3f, foot + aim * l + bend}, {w, w, w * .4f}, 1.7f * d[4] - .9f);
        }
    }

    // Flat conifer spray, butt at the origin, growing along +x.
    Prototype bough(int k) {
        Prototype p;
        p.name = "Bough " + std::to_string(k);
        auto wood = strands("Branchwood", twig_mat, boughs, Type::RoundBSpline);
        auto spray = strands("Cured needles", k % 4 == 3 ? fading_mat : red_mat, needles);
        Rng r(seed.child("bough", k));
        auto d = draws<6>(r);
        float len = lerpf(.95f, 1.85f, d[0]), thick = lerpf(.008f, .019f, d[1]);
        float bare = saturate(lerpf(-.1f, .55f, d[2]) + .45f * (cured - .6f)); // Share of twigs that already dropped their needles.
        float sweep = lerpf(-.35f, .35f, d[3]);
        auto spine = [&](float t) {
            return Vec3{len * (t - .5f), len * sweep * (t * t - t), .10f * len * std::sin(kPi * t) - .05f * len + .015f * std::sin(9 * t + 6 * d[4])};
        };
        std::vector<Vec3> line;
        std::vector<float> widths;
        for (int i = 0; i <= 8; ++i) {
            line.push_back(spine(i / 8.f));
            widths.push_back(thick * (1 - .84f * i / 8.f));
        }
        wood.add_strand(line, widths, .9f * d[5] - .5f);
        int laterals = 11 + int(len * 7);
        for (int i = 0; i < laterals; ++i) {
            Seed key = seed.child("lateral", k * 100 + i);
            Rng q(key);
            auto e = draws<7>(q);
            float t = .16f + .84f * (i + .7f * e[0]) / laterals, side = i % 2 ? 1 : -1;
            Vec3 base = spine(t), along = normalize(spine(std::min(1.f, t + .02f)) - spine(t - .02f));
            Vec3 dir = normalize(along * lerpf(.55f, 1.2f, e[1]) + Vec3{0, side, 0} + up * lerpf(-.38f, .30f, e[2]));
            float l = len * lerpf(.20f, .42f, e[3]) * (1.1f - .8f * t);
            bool snapped = e[4] < .22f;
            if (snapped) l *= .35f;
            Vec3 mid = base + dir * (.5f * l) + jitter(q) * (.05f * l), tip = base + normalize(dir + along * .3f) * l;
            float w = thick * lerpf(.22f, .36f, e[5]) * (1.1f - .7f * t);
            wood.add_strand({base, mid, tip}, {w, w * .7f, w * .3f}, 1.4f * e[6] - .8f);
            if (snapped) continue;
            int shoots = 3 + int(l * 13);
            for (int j = 0; j < shoots; ++j) {
                Seed bud = key.child("shoot", j);
                Rng s(bud);
                auto g = draws<5>(s);
                float u = .22f + .78f * (j + g[0]) / shoots;
                Vec3 at = u < .5f ? lerp(base, mid, 2 * u) : lerp(mid, tip, 2 * u - 1);
                Vec3 fork = normalize(dir * lerpf(.5f, 1.2f, g[1]) + cross(up, dir) * (j % 2 ? .8f : -.8f) + jitter(s) * .28f);
                float fl = lerpf(.05f, .15f, g[2]) * (1.15f - .4f * u);
                wood.add_strand({at, at + fork * (.5f * fl) - up * (.01f * fl), at + fork * fl}, {.0020f, .0016f, .0008f}, 1.4f * g[3] - .7f);
                if (g[4] < bare) continue;
                brush(spray, bud.child("brush"), at + fork * (.25f * fl), at + fork * fl, 26, .050f);
            }
        }
        p.curves.push_back(std::move(wood));
        if (!spray.empty()) p.curves.push_back(std::move(spray));
        return p;
    }

    // Bare interlaced twigs crushed together by the grapple.
    Prototype tangle(int k) {
        Prototype p;
        p.name = "Twig tangle " + std::to_string(k);
        auto wood = strands("Tangled twigs", twig_mat, twigs, Type::RoundBSpline);
        Rng lead(seed.child("tangle", k));
        float bias = lead.uniform() * kPi;
        for (int i = 0; i < 64; ++i) {
            Rng r(seed.child("tangled", k * 1000 + i));
            auto d = draws<7>(r);
            Vec2 disk = r.disk() * .26f;
            Vec3 c{disk.x, disk.y, .13f * (d[0] - .4f)};
            Vec3 dir = normalize(radial(bias + 2.4f * (d[1] - .5f)) + up * (.8f * (d[2] - .45f)));
            float l = lerpf(.12f, .62f, sq(d[3])), w = lerpf(.0014f, .0048f, sq(d[4]));
            Vec3 bow = jitter(r) * (.16f * l);
            Vec3 a = c - dir * (.5f * l), b = c + dir * (.5f * l);
            float tint = 1.7f * d[5] - 1;
            wood.add_strand({a, lerp(a, b, .35f) + bow, lerp(a, b, .7f) + bow * .7f, b}, {w, w * .85f, w * .6f, w * .25f}, tint);
            int forks = int(4 * d[6]);
            for (int f = 0; f < forks; ++f) {
                Rng q(seed.child("tangle fork", k * 100000 + i * 10 + f));
                auto e = draws<3>(q);
                float t = lerpf(.3f, .9f, e[0]);
                Vec3 at = lerp(a, b, t) + bow * (.9f * (1 - std::abs(2 * t - 1)));
                Vec3 spur = normalize(dir + jitter(q) * .9f);
                float fl = l * lerpf(.18f, .42f, e[1]);
                wood.add_strand({at, at + spur * (.55f * fl), at + normalize(spur + dir * .4f) * fl}, {w * .5f, w * .4f, w * .15f}, tint);
            }
        }
        p.curves.push_back(std::move(wood));
        return p;
    }

    Prototype clump(int k) {
        Prototype p;
        p.name = "Needle clump " + std::to_string(k);
        auto set = strands("Shed needle clump", k == 2 ? fading_mat : red_mat, needles);
        for (int i = 0; i < 210; ++i) {
            Rng r(seed.child("clumped", k * 1000 + i));
            auto d = draws<5>(r);
            Vec2 disk = r.disk() * .13f;
            Vec3 c{disk.x, disk.y, .035f * d[0] * (1 - length(disk) / .16f)};
            Vec3 dir = normalize(radial(kTwoPi * d[1]) + up * (.55f * (d[2] - .4f))) * lerpf(.018f, .038f, d[3]);
            set.add_strand({c - dir, c + up * .003f, c + dir}, {.0009f, .0009f, .0004f}, 1.8f * d[4] - 1);
        }
        p.curves.push_back(std::move(set));
        return p;
    }

    InstanceState tinted(Rng& r, float lo, float hi, float warm = .1f) const {
        auto d = draws<2>(r);
        float gain = lerpf(lo, hi, d[0]), hue = lerpf(-warm, warm, d[1]);
        InstanceState st;
        st.tint_scale = {gain * (1 + hue), gain, gain * (1 - hue)};
        return st;
    }

    // A stick rests on what lies below it: find the tilt set by its ends, then
    // raise it until the heap's convex middle is mostly clear.
    void lay(uint32_t id, Rng& r, Vec3 a, Vec3 b, float level, float clearance, Vec3 scale, InstanceState st) {
        auto rest = [&](Vec3 p) { return terrain(p.x, p.y) + level * heap(p.x, p.y) + clearance; };
        a.z = rest(a);
        b.z = rest(b);
        float lift = 0;
        for (int i = 1; i < 8; ++i) {
            Vec3 p = lerp(a, b, i / 8.f);
            lift = std::max(lift, rest(p) - p.z);
        }
        Vec3 x = normalize(b - a), y = normalize(cross(up, x)), c = (a + b) * .5f + up * (.62f * lift);
        float roll = r.uniform() * kTwoPi;
        out.instances[id].add(Mat4::from_basis(x, y, cross(x, y), c) * Mat4::rotation_x(roll) * Mat4::scale(scale), st);
    }

    void logs_and_limbs() {
        constexpr int kinds = 15;
        for (int k = 0; k < kinds; ++k) pole_ids.push_back(prototype(log(k)));
        int count = int(128 * sq(radius / 2.25f));
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("log site", i));
            auto d = draws<7>(r);
            float level = std::pow((i + .5f) / count, .55f);
            int kind = i % kinds;
            const Pole& pole = poles[kind];
            float stretch = lerpf(.82f, 1.12f, d[0]);
            Vec3 c = radial(kTwoPi * d[1]) * (radius * .80f * std::pow(d[2], .62f) * lerpf(1.f, .78f, level));
            // Most pieces were thrown in with their butts facing the skid trail.
            float yaw = d[3] < .6f ? .5f + 1.5f * (d[4] - .5f) : kTwoPi * d[4];
            Vec3 half = radial(yaw) * (.5f * pole.length * stretch);
            float over = length(Vec3{std::abs(c.x) + std::abs(half.x), std::abs(c.y) + std::abs(half.y), 0}) - 1.12f * radius;
            if (over > 0) c *= std::max(0.f, 1 - over / std::max(.1f, length(c)));
            if (d[5] < .5f) half = -half;
            lay(pole_ids[kind], r, c - half, c + half, level, pole.thick * lerpf(.5f, 1.4f, d[6]), {stretch, 1, 1}, tinted(r, .62f, 1.28f, .10f));
        }
    }

    void brushwood() {
        for (int k = 0; k < 10; ++k) bough_ids.push_back(prototype(bough(k)));
        for (int k = 0; k < 6; ++k) tangle_ids.push_back(prototype(tangle(k)));
        for (int k = 0; k < 3; ++k) clump_ids.push_back(prototype(clump(k)));
        float area = sq(radius / 2.25f);
        for (int i = 0; i < int(215 * area); ++i) {
            Rng r(seed.child("bough site", i));
            auto d = draws<7>(r);
            float dist = radius * .93f * std::sqrt(d[0]), a = kTwoPi * d[1];
            Vec3 p = radial(a) * dist;
            float level = lerpf(.60f, 1.03f, d[2]);
            Vec3 n = normalize(heap_normal(p.x, p.y) + jitter(r) * .38f);
            p.z = terrain(p.x, p.y) + level * heap(p.x, p.y) + .035f;
            float yaw = d[3] < .55f ? a + 1.4f * (d[4] - .5f) : kTwoPi * d[4];
            Vec3 x = normalize(radial(yaw) - n * dot(radial(yaw), n));
            float s = lerpf(.62f, 1.08f, d[5]) * (1 - .25f * smoothstep(.75f, 1.f, dist / radius));
            Mat4 xf = Mat4::from_basis(x, cross(n, x), n, p) * Mat4::rotation_x((d[6] < .5f ? kPi : 0) + .4f * d[6]) * Mat4::scale(s);
            out.instances[bough_ids[i % 10]].add(xf, tinted(r, .55f, 1.25f, .14f));
        }
        for (int i = 0; i < int(340 * area); ++i) {
            Rng r(seed.child("tangle site", i));
            auto d = draws<6>(r);
            Vec3 p = radial(kTwoPi * d[0]) * (radius * .99f * std::sqrt(d[1]));
            Vec3 n = normalize(heap_normal(p.x, p.y) + jitter(r) * .5f);
            p.z = terrain(p.x, p.y) + lerpf(.50f, 1.04f, d[2]) * heap(p.x, p.y) + .03f;
            out.instances[tangle_ids[i % 6]].add(orient(p, n, kTwoPi * d[3], Vec3(lerpf(.7f, 1.45f, d[4]))), tinted(r, .55f, 1.5f, .08f));
        }
        for (int i = 0; i < int(1500 * area); ++i) {
            Rng r(seed.child("clump site", i));
            auto d = draws<6>(r);
            bool inside = i % 5 < 2;
            float dist = radius * (inside ? .95f * std::sqrt(d[0]) : lerpf(.80f, 1.38f, std::pow(d[0], 1.3f)));
            Vec3 p = radial(kTwoPi * d[1]) * dist;
            float h = heap(p.x, p.y);
            p.z = h > .05f ? terrain(p.x, p.y) + lerpf(.55f, .92f, d[2]) * h : floor_height(p.x, p.y);
            float skirt = .88f + .34f * d[5] + .75f * gradient_noise(noise + p * .9f + Vec3(2));
            if (dist > radius * skirt && !inside) continue;
            Vec3 n = h > .05f ? heap_normal(p.x, p.y) : up;
            out.instances[clump_ids[i % 3]].add(orient(p, n, kTwoPi * d[3], Vec3(lerpf(.6f, 1.3f, d[4]))), tinted(r, .38f, 1.05f, .12f));
        }
    }

    float floor_height(float x, float y) const {
        Vec3 q = noise + Vec3{x, y, 0};
        float dist = std::hypot(x, y) / radius;
        // The dozer blade scalped a shallow ring and left a broken windrow of soil.
        float berm = .055f * std::exp(-sq((dist - 1.12f + .08f * gradient_noise(q)) / .09f)) * smoothstep(-.15f, .25f, gradient_noise(q * .8f + Vec3(5)));
        float clods = .030f * std::max(0.f, gradient_noise(q * 8)) + .012f * gradient_noise(q * 21);
        return terrain(x, y) + .012f + .030f * fbm(q * 2.1f, 4) + berm + clods;
    }

    void ground() {
        const float reach = radius * 1.62f;
        Mesh m;
        m.name = "Disturbed soil";
        m.default_material = mat_id(B::SierraSoil);
        m.default_part = soil;
        sheet(m, 190, 190, false, soil, [&](float s, float t) {
            float x = reach * (2 * s - 1), y = reach * (2 * t - 1), dist = std::hypot(x, y);
            Vec3 q = noise + Vec3{x, y, 0};
            float fade = 1 - smoothstep(.55f, .97f, dist / reach + .30f * fbm(q * 1.2f, 4));
            float mottle = fbm(q * 3.6f, 4), speck = gradient_noise(q * 33), clod = gradient_noise(q * 8);
            Vec4 c = mix(subsoil, humus, smoothstep(-.12f, .20f, mottle)) * (1 + .45f * speck + .5f * clod);
            c = mix(c, duff_tone * (1 + .6f * speck), .85f * smoothstep(1.25f, .85f, dist / radius + .7f * mottle));
            float dust = smoothstep(.16f, .36f, fbm(q * 1.6f + Vec3(8), 4) + .10f * std::exp(-sq((dist / radius - 1.05f) / .18f)));
            c = mix(c, mix(chip_tone, chip_tone * .6f, grey) * (1 + .5f * speck), .55f * dust);
            Vert v;
            v.p = {x, y, lerpf(terrain(x, y) - .012f, floor_height(x, y), fade)};
            v.color = mix(rim_tone, c, fade);
            v.material = mat_id(B::SierraSoil);
            v.attrs.moisture = .2f * env.moisture;
            return v;
        });
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));

        // Fines sifted down through the heap close off the view to bare ground.
        Mesh core;
        core.name = "Sifted fines";
        core.default_material = mat_id(B::PineDuffLitter);
        core.default_part = needles;
        sheet(core, 60, 110, true, needles, [&](float s, float t) {
            Vec3 dir = radial(kTwoPi * t);
            float r = std::max(.002f, s) * radius * .98f;
            Vec3 p = dir * r, q = noise + p;
            float h = heap(p.x, p.y), rough = fbm(q * 5.5f, 4), speck = gradient_noise(q * 27);
            p.z = terrain(p.x, p.y) - .04f + h * (.60f + .45f * rough) + .03f * speck;
            Vert v;
            v.p = p;
            v.color = mix(humus, duff_tone, saturate(.35f + 1.5f * rough)) * (.75f + .7f * speck);
            v.material = mat_id(B::PineDuffLitter);
            return v;
        });
        geom_ops::compute_normals(core);
        out.meshes.push_back(std::move(core));
    }

    void litter() {
        std::array<uint32_t, 6> bits;
        for (int k = 0; k < 6; ++k) {
            bool chip = k < 3, clod = k == 5;
            RockOptions o;
            o.subdivisions = 2;
            o.fracture_planes = 12;
            o.fracture_strength = clod ? .3f : .5f;
            o.material = chip ? chip_mat : clod ? mat_id(B::SierraSoil) : bark_mat;
            o.part = clod ? soil : chips;
            Prototype p;
            p.name = chip ? "Woodchip " + std::to_string(k) : clod ? "Soil clod" : "Bark scrap " + std::to_string(k);
            p.meshes.push_back(geom_ops::make_displaced_rock(seed.child("bit", k), chip ? Vec3{1, .55f, .14f} : clod ? Vec3{1, .85f, .65f} : Vec3{1, .45f, .13f}, o));
            p.meshes.back().uvs.clear();
            p.meshes.back().tangents.clear();
            bits[k] = prototype(std::move(p));
        }
        for (int i = 0; i < int(2600 * sq(radius / 2.25f)); ++i) {
            Rng r(seed.child("bit site", i));
            auto d = draws<6>(r);
            int kind = i % 13 == 0 ? 5 : i % 5;
            float size = lerpf(.006f, kind == 5 ? .075f : .042f, std::pow(d[0], 3.f)), yaw = kTwoPi * d[1];
            Vec3 p = radial(kTwoPi * d[2]) * (radius * lerpf(.86f, 1.5f, std::pow(d[3], 1.4f)));
            if (gradient_noise(noise + p * 1.4f) < -.22f + .5f * (d[4] - .5f)) continue;
            p.z = floor_height(p.x, p.y) + .10f * size;
            out.instances[bits[kind]].add(orient(p, normalize(up + radial(yaw) * (.5f * d[5])), 3 * yaw, Vec3(size)), tinted(r, .55f, 1.4f, .10f));
        }
        auto fallen = strands("Scattered twigs", twig_mat, twigs, Type::RoundBSpline);
        for (int i = 0; i < 330; ++i) {
            Rng r(seed.child("stray", i));
            auto d = draws<7>(r);
            Vec3 a = radial(kTwoPi * d[0]) * (radius * lerpf(.88f, 1.45f, std::pow(d[1], 1.2f))), dir = radial(kTwoPi * d[2]);
            float l = lerpf(.06f, .55f, sq(d[3])), w = lerpf(.0016f, .0075f, std::pow(d[4], 2.5f));
            auto lie = [&](Vec3 p, float lift) {
                p.z = floor_height(p.x, p.y) + lift + w;
                return p;
            };
            Vec3 b = lie(a + (dir * .5f + cross(up, dir) * (.3f * (d[5] - .5f))) * l, .010f), c = lie(a + dir * l, .002f);
            fallen.add_strand({lie(a, .002f), b, c}, {w, w * .8f, w * .35f}, 1.6f * d[6] - 1);
            if (d[6] < .5f) fallen.add_strand({b, lie(b + (dir + cross(up, dir)) * (.22f * l), .006f)}, {w * .5f, w * .2f}, 1.6f * d[6] - 1);
        }
        out.curves.push_back(std::move(fallen));
    }

    void build() {
        logs_and_limbs();
        brushwood();
        ground();
        litter();
        AttrBakeOptions bake;
        bake.ao_samples = 16;
        bake.ao_radius = .5f;
        geom_ops::populate_surface_attrs(out, bake);
        double solid = 0;
        for (size_t k = 0; k < poles.size(); ++k) {
            const Pole& p = poles[k];
            solid += kPi * sq(p.thick) * (1 + p.taper + sq(p.taper)) / 3 * p.length * out.instances[pole_ids[k]].count();
        }
        // Fine branchwood and needles add about a third to the stem mass in thinning slash.
        out.estimated_mass_kg = solid * 1.33 * 480 * (1 + .4 * env.moisture);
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
    out.asset_name = "slash_brush_pile";
    out.category = "vegetation.deadwood";
    SlashPile(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("slash_brush_pile", "vegetation.deadwood",
                    "Forestry thinning slash pile of sawn limbs, crooked logs, tangled twigs and cured needles", generate)
