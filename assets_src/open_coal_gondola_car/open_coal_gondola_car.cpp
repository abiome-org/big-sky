#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using Mat = MaterialId;
using Path = std::vector<Vec3>;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
constexpr float sides[]{-1, 1};

float bell(float x) { return std::exp(-x * x); }
Vec4 mix(Vec4 a, Vec4 b, float t) {
    t = saturate(t);
    return a * (1 - t) + b * t;
}
std::vector<float> steps(float a, float b, int n) {
    std::vector<float> v(n + 1);
    for (int i = 0; i <= n; i++)
        v[i] = lerpf(a, b, float(i) / n);
    return v;
}

// Writes parts into one mesh through a local frame.
struct Batch {
    Mesh *mesh;
    PartId part;
    Mat4 frame{};

    Batch at(Vec3 p) const { return {mesh, part, frame * Mat4::translation(p)}; }
    Batch turn(Mat4 xf) const { return {mesh, part, frame * xf}; }
    Batch as(PartId id) const { return {mesh, id, frame}; }
    void add(const Mesh &m) const { geom_ops::append_mesh(*mesh, m, frame); }

    void box(Vec3 p, Vec3 size, Mat mat, float bevel = .005f) const {
        at(p).add(geom_ops::make_beveled_box(size * .5f, bevel, mat, part));
    }
    void rod(Vec3 p, Vec3 q, float r, Mat mat, int n = 8) const {
        auto b = Basis::from_normal(q - p);
        turn(Mat4::from_basis(b.tangent, b.bitangent, b.normal, p))
            .add(geom_ops::make_cylinder(r, r, length(q - p), n, 1, mat, part));
    }
    // Round bar or hose bent through the given points.
    void pipe(const Path &path, float r, Mat mat, int n = 8, int smooth = 3) const {
        std::vector<Vec2> ring;
        for (int i = 0; i < n; i++)
            ring.push_back(Vec2{std::cos(kTwoPi * i / n), std::sin(kTwoPi * i / n)} * r);
        sweep(ring, path, mat, X, smooth);
    }
    // Rolled or cast bar. The section is width across and depth along `up`.
    void bar(const Path &path, float width, float depth, Mat mat, Vec3 up = Z, int smooth = 3) const {
        float x = width * .5f, y = depth * .5f, c = .22f * std::min(x, y);
        std::vector<Vec2> ring{{x - c, -y}, {x, c - y},  {x, y - c},  {x - c, y},
                               {c - x, y},  {-x, y - c}, {-x, c - y}, {c - x, -y}};
        sweep(ring, path, mat, up, smooth);
    }
    void sweep(const std::vector<Vec2> &ring, const Path &path, Mat mat, Vec3 up, int smooth) const {
        std::vector<SweepKnot> knots;
        for (Vec3 p : path)
            knots.push_back({p});
        SweepOptions o;
        o.up = up;
        o.steps_per_span = path.size() == 2 ? 1 : smooth;
        o.cap_ends = true;
        o.material = mat;
        o.part = part;
        add(geom_ops::sweep_profile(ring, knots, o));
    }
    // Parametric sheet on explicit stations, wound so that it faces `out`.
    template <class F>
    void sheet(const std::vector<float> &us, const std::vector<float> &vs, Mat mat, F point, Vec3 out) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        uint32_t cols = us.size();
        Vec3 facing;
        for (float v : vs)
            for (float u : us)
                m.positions.push_back(point(u, v));
        for (uint32_t j = 0; j + 1 < vs.size(); j++)
            for (uint32_t i = 0; i + 1 < cols; i++) {
                uint32_t a = j * cols + i, b = a + 1, d = a + cols, c = d + 1;
                m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                facing += cross(m.positions[c] - m.positions[a], m.positions[d] - m.positions[b]);
            }
        if (dot(facing, out) < 0)
            for (size_t i = 0; i < m.indices.size(); i += 3)
                std::swap(m.indices[i + 1], m.indices[i + 2]);
        add(m);
    }
    // Revolve (y, radius) stations about local Y. Stations run up the back,
    // across the rim and down the front.
    void lathe(const std::vector<Vec2> &stations, Mat mat, int n = 48) const {
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        uint32_t cols = n + 1;
        for (size_t j = 0; j < stations.size(); j++)
            for (int i = 0; i <= n; i++) {
                float a = kTwoPi * (i % n) / n;
                Vec2 s = stations[j];
                uint32_t v = m.positions.size();
                m.positions.push_back({s.y * std::sin(a), s.x, s.y * std::cos(a)});
                if (i && j)
                    m.indices.insert(m.indices.end(), {v - cols - 1, v - cols, v, v - cols - 1, v, v - 1});
            }
        add(m);
    }
    // Plate spanning two edges with matching stations.
    void plate(const Path &a, const Path &b, Vec3 thick, Mat mat, int rows = 1) const {
        auto stations = steps(0, float(a.size() - 1), int(a.size()) - 1);
        auto face = [&](float side) {
            return [&, side](float u, float v) { return lerp(a[size_t(u)], b[size_t(u)], v) + thick * side; };
        };
        for (float s : sides) {
            sheet(stations, steps(0, 1, rows), mat, face(s * .5f), thick * s);
            Vec3 across = b.front() - a.front(), along = a.back() - a.front();
            for (int v : {0, 1})
                if (s > 0)
                    sheet(
                        stations, {-.5f, .5f}, mat,
                        [&](float u, float t) { return (v ? b : a)[size_t(u)] + thick * t; },
                        v ? across : -across);
            Vec3 p = s < 0 ? a.front() : a.back(), q = s < 0 ? b.front() : b.back();
            sheet(
                {0, 1}, {-.5f, .5f}, mat, [&](float u, float t) { return lerp(p, q, u) + thick * t; },
                along * s);
        }
    }
};

enum class Coat { Enamel, Zinc, Stencil, Casting, Bright, Plain };
struct Finish {
    Vec4 tone;
    Coat coat = Coat::Plain;
};
// Run-off below a rust source, vent or hatch.
struct Stain {
    Vec3 from;
    float width, length;
    Vec4 tone;
    float strength;
    float wrap = 1; // Weight of the lateral offset, small on a curved shell
};

constexpr Vec4 kFreshRust{.225f, .083f, .029f, .205f}, kOldRust{.088f, .043f, .026f, .15f};
constexpr Vec4 kRoadDust{.183f, .143f, .099f, .25f}, kSoot{.032f, .029f, .026f, .042f};

// Block letters on a 4 x 6 grid. Each stroke is x0 y0 x1 y1.
std::string_view glyph(char c) {
    switch (c) {
    case 'A':
        return "000404161636364444400343";
    case 'B':
        return "0006063636454544443303333342424141303000";
    case 'C':
        return "4536361616050501011010303041";
    case 'D':
        return "000606363645454141303000";
    case 'E':
        return "0006064603330040";
    case 'F':
        return "000606460333";
    case 'G':
        return "453636161605050101101030304141434323";
    case 'H':
        return "000640460343";
    case 'I':
        return "2026";
    case 'K':
        return "000602461340";
    case 'L':
        return "06000040";
    case 'M':
        return "0006062323464640";
    case 'N':
        return "000606404046";
    case 'O':
    case '0':
        return "01050516163636454541413030101001";
    case 'P':
        return "000606363645454444333303";
    case 'R':
        return "0006063636454544443333032340";
    case 'S':
        return "45363616160505040413133333424241413030101001";
    case 'T':
        return "06462026";
    case 'U':
        return "06010110103030414146";
    case 'V':
        return "06202046";
    case 'W':
        return "0610102323303046";
    case 'X':
        return "00460640";
    case 'Y':
        return "062323462320";
    case 'Z':
        return "064646000040";
    case '1':
        return "20261526";
    case '2':
        return "051616363645454444000040";
    case '3':
        return "05161636364545444433133333424241413030101001";
    case '4':
        return "303636020242";
    case '5':
        return "46060603033333424241413030101001";
    case '6':
        return "4536361616050501011010303041414242333303";
    case '7':
        return "06464620";
    case '8':
        return "133313040405051616363645454444331302020101101030304141424233";
    case '9':
        return "0110103030414145453636161605050404131343";
    case '-':
        return "1333";
    default:
        return "";
    }
}

struct Railcar {
    AssetGeometry &asset;
    Seed seed;
    const EnvState &env;
    const AssetParams &params;
    float pull;    // Pulling face of each coupler from the car centre
    float centers; // Half the distance between truck centres
    float lift;    // Top of rail above grade
    float wear = saturate(env.weathering), age = saturate(env.age), wet = saturate(env.moisture);
    float burn = saturate(env.burn_severity), snowfall = saturate(env.snow_load);
    Vec3 grain = Rng(seed.child("grain")).unit_sphere() * 23;
    std::unordered_map<Mat, Finish> finishes{};
    std::vector<Stain> stains{};
    uint32_t grating = 0; // One past its prototype index
    float corrosion = 0;  // Shifts how readily bare metal shows through

    PartId body = asset.register_part("Car body", "vehicle.rail.body");
    PartId frame = asset.register_part("Underframe", "vehicle.rail.underframe");
    PartId running = asset.register_part("Freight trucks", "vehicle.rail.truck");
    PartId wheel = asset.register_part("Wheelsets", "vehicle.rail.wheel");
    PartId draft = asset.register_part("Couplers and air line", "vehicle.rail.coupler");
    PartId safety = asset.register_part("Safety appliances", "vehicle.rail.safety");
    PartId marking = asset.register_part("Stencils and reflectors", "vehicle.rail.marking");
    PartId railPart = asset.register_part("Running rails", "infrastructure.rail");
    PartId tie = asset.register_part("Timber sleepers", "infrastructure.sleeper");
    PartId stone = asset.register_part("Granite ballast", "ground.ballast");
    PartId weed = asset.register_part("Lineside weeds", "vegetation.grass");

    Mat material(const char *name, Vec3 rgb, float nir, Coat coat, float rough, float metal = 0,
                 D detail = D::CorrugatedMetal, float scale = 17, float bump = .05f) {
        auto m = asset.custom_materials.get(mat_id(B::RustedSteel));
        m.name = name;
        m.mat_class = metal > .3f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        m.micro_detail = detail;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough * (1 - .16f * wet);
        m.roughness_variation = .09f;
        m.metallic = metal;
        m.anisotropy = 0;
        m.coat_weight = .10f * wet;
        m.coat_roughness = .3f;
        m.bump_scale = scale;
        m.bump_strength = bump;
        m.weathering_tint = lerp(rgb, {.115f, .078f, .05f}, .45f);
        m.moisture_darkening = .16f;
        Mat id = asset.custom_materials.register_material(m);
        finishes[id] = {{rgb, nir}, coat};
        return id;
    }
    Mat iron = material("freight_truck_casting", {.074, .052, .037}, .115f, Coat::Casting, .84f, 0,
                        D::CorrugatedMetal, 25, .22f);
    Mat wheelIron = material("wrought_wheel_scale", {.092, .054, .036}, .13f, Coat::Casting, .78f, .1f,
                             D::CorrugatedMetal, 25, .16f);
    Mat tread = material("burnished_wheel_tread", {.44, .425, .40}, .46f, Coat::Bright, .27f, .88f, D::None);
    Mat black = material("underframe_black", {.031, .029, .027}, .045f, Coat::Casting, .72f);
    Mat rubber = material("air_hose_rubber", {.021, .021, .021}, .04f, Coat::Plain, .8f, 0, D::None);
    Mat grip = material("safety_appliance_steel", {.112, .10, .087}, .16f, Coat::Zinc, .66f);
    Mat zinc = material("dulled_galvanizing", {.27, .272, .262}, .285f, Coat::Zinc, .62f, .24f);
    Mat stencil = material("stencil_white", {.60, .595, .565}, .64f, Coat::Stencil, .66f, 0, D::None);
    Mat reflector = material("fra_yellow_sheeting", {.70, .43, .022}, .62f, Coat::Plain, .34f, 0, D::None);

    Batch group(const char *name, PartId part) {
        // Batches point into this array, so it must never move.
        if (asset.meshes.empty())
            asset.meshes.reserve(32);
        if (asset.meshes.size() == asset.meshes.capacity())
            throw std::length_error("Too many railcar batches");
        auto &m = asset.meshes.emplace_back();
        m.name = name;
        return {&m, part, Mat4::translation(Z * lift)};
    }
    Batch end(Batch b, int e) const { return b.turn(Mat4::rotation_z(e ? kPi : 0)); }

    // Vertex tones carry the weathering at panel scale. Micro detail adds
    // the grain below the spacing of the vertices.
    void weather(Mesh &m, float rail, bool placed) const {
        std::vector<Mat> owner(m.positions.size(), m.default_material);
        for (size_t i = 0; i < m.indices.size(); i++)
            if (!m.face_materials.empty())
                owner[m.indices[i]] = m.face_materials[i / 3];
        m.vertex_albedo.resize(m.positions.size());
        for (size_t i = 0; i < m.positions.size(); i++) {
            auto known = finishes.find(owner[i]);
            if (known == finishes.end()) {
                auto &r = asset.custom_materials.get(owner[i]).reflectance;
                m.vertex_albedo[i] = {r.to_linear_srgb(), r.nir_850nm()};
                continue;
            }
            Vec3 p = m.positions[i], n = m.normals[i], q = p + grain;
            auto &a = m.attrs[i];
            float z = p.z - rail, sky = a.sky_exposure, shade = 1 - a.ao;
            float broad = fbm(q * .55f, 3), mid = gradient_noise(q * 3.1f), grit = gradient_noise(q * 11);
            float wall = 1 - smoothstep(.4f, .85f, std::abs(n.z)), up = smoothstep(.45f, .9f, n.z);
            Coat coat = known->second.coat;
            Vec4 c = known->second.tone;
            float splash = std::exp(-std::max(0.f, z - .8f) / .46f);
            if (coat == Coat::Enamel || coat == Coat::Zinc) {
                bool bare = coat == Coat::Zinc;
                float pale = luminance(c.xyz()) * 1.12f + .03f;
                c = mix(c, Vec4(Vec3{pale * 1.04f, pale, pale * .94f}, c.w),
                        wear * sky * (.13f + .2f * broad));
                c = c * (1 + wear * (.16f * mid + .22f * broad));
                float run =
                    gradient_noise(q * Vec3{5.3f, 5.3f, .2f}) + .6f * gradient_noise(q * Vec3{15, 15, .42f});
                run = wall * smoothstep(.02f, .66f, run + .3f * broad);
                c = mix(c, kSoot, .52f * wear * run);
                float low = smoothstep(1.75f, .8f, z);
                float bloom = .85f * broad + .5f * grit + .5f * mid + .3f * low + .3f * shade * wall +
                              (bare ? .17f : 0.f) + .22f * up + .4f * (age - .65f) + corrosion;
                float flake = smoothstep(.24f, .56f, bloom);
                Vec4 oxide = mix(kFreshRust, kOldRust, .55f + 1.4f * mid);
                c = mix(c, oxide, 1.3f * wear * flake);
                c = mix(c, kRoadDust,
                        wear * (.6f * splash * (1 + 1.5f * broad + .8f * grit + .6f * mid) +
                                .3f * up * (.7f + mid)));
                c = mix(c, kSoot, .34f * wear * shade);
            } else if (coat == Coat::Stencil) {
                c = mix(c * (1 + .12f * mid), kRoadDust, wear * (.05f + .3f * splash + .14f * broad));
            } else if (coat == Coat::Casting) {
                c = c * (1 + .5f * mid + .4f * grit);
                c = mix(c, kRoadDust, wear * (.10f + .26f * up + .4f * broad));
                c = mix(c, kSoot, .4f * shade);
            } else if (coat == Coat::Plain) {
                c = mix(c, kRoadDust, .22f * wear * (splash + .5f * mid));
            }
            for (auto &s : stains) {
                if (!placed)
                    break;
                float drop = (s.from.z - z) / s.length;
                if (coat == Coat::Bright || drop < -.02f || drop > 1 || s.from.y * p.y < 0)
                    continue;
                float d = std::hypot(p.x - s.from.x, s.wrap * (p.y - s.from.y));
                if (d > 3 * s.width)
                    continue;
                float streak = .62f + 1.1f * gradient_noise(q * Vec3{19, 19 * s.wrap, .7f});
                c = mix(c, s.tone,
                        1.35f * s.strength * wear * bell(d / s.width) *
                            std::pow(1 - std::max(0.f, drop), .8f) * streak);
            }
            if (burn > 0) {
                float heat = smoothstep(.1f, .7f, burn + .35f * broad + .2f * mid);
                c = mix(c, mix(kSoot, kFreshRust, .5f + 1.8f * mid),
                        heat * (coat == Coat::Bright ? .5f : .93f));
            }
            float cover = placed * snowfall * up * smoothstep(.08f, .4f, sky) * (1.25f + .8f * mid);
            c = mix(c, {.80f, .83f, .87f, .72f}, 1.4f * cover);
            a.wear = .3f * wear;
            a.moisture = .5f * wet * (.35f + .65f * up);
            m.vertex_albedo[i] = {clamp(c.xyz(), .004f, .9f), clampf(c.w, .004f, .9f)};
        }
    }

    // Lettering follows a surface given as metres right and up from the
    // lower left of the text block. Strokes are mitred where they meet.
    template <class F> void lettering(Batch b, std::string_view text, float height, F surface, Vec3 out,
                                      Mat mat, float weight = .52f, float facet = .09f) const {
        float unit = height / 6, pen = 0;
        for (char ch : text) {
            std::vector<std::array<Vec2, 2>> strokes;
            auto code = glyph(ch);
            for (size_t i = 0; i + 3 < code.size(); i += 4)
                strokes.push_back({Vec2{float(code[i] - '0'), float(code[i + 1] - '0')},
                                   Vec2{float(code[i + 2] - '0'), float(code[i + 3] - '0')}});
            for (auto &stroke : strokes) {
                Vec2 dir = stroke[1] - stroke[0];
                dir = dir * (1 / length(dir));
                Vec2 side{-dir.y, dir.x}, ends[2];
                for (int k : {0, 1}) {
                    float reach = .5f;
                    for (auto &other : strokes)
                        for (int j : {0, 1}) {
                            if (&other == &stroke || length(other[j] - stroke[k]) > .01f)
                                continue;
                            Vec2 d = other[1 - j] - other[j];
                            float bend = std::abs(dot(side, d)) / length(d);
                            reach = bend > .97f ? 1.f : .41f;
                        }
                    ends[k] = stroke[k] + dir * ((k ? 1.f : -1.f) * weight * reach);
                }
                int cuts = std::max(1, int(length(ends[1] - ends[0]) * unit / facet));
                int across = std::max(1, int(2 * weight * unit / facet));
                b.as(marking).sheet(
                    steps(0, 1, cuts), steps(-weight, weight, across), mat,
                    [&](float u, float v) {
                        Vec2 s = ends[0] + (ends[1] - ends[0]) * u + side * v;
                        return surface(pen + s.x * unit, s.y * unit);
                    },
                    out);
            }
            pen += 5.7f * unit;
        }
    }
    // Text on an upright wall. Reading direction follows from the outward side.
    void sign(Batch b, std::string_view text, float height, Vec3 left, Vec3 out, Mat mat,
              float weight = .52f) const {
        Vec3 right = cross(Z, out);
        lettering(
            b, text, height, [&](float u, float v) { return left + right * u + Z * v + out * .0025f; }, out,
            mat, weight);
    }
    void reflect(Batch b, Vec3 p, Vec3 out, bool upright) const {
        Vec3 along = cross(Z, out);
        float w = upright ? .05f : .229f, h = upright ? .229f : .05f;
        b.as(marking).sheet(
            {-w, w}, {-h, h}, reflector,
            [&](float u, float v) { return p + along * u + Z * v + out * .003f; }, out);
    }

    // Open bar grating. Local X runs along the walkway.
    void walkway(Batch b, Vec3 center, float len, float width, Mat mat, bool across = false) {
        if (!grating) {
            Prototype p;
            p.name = "Bar grating panel";
            Batch g{&p.meshes.emplace_back(), safety};
            for (int i = 0; i <= 10; i++)
                g.box({0, -.5f + i * .1f, 0}, {1, .012f, .028f}, mat, 0);
            for (int i = 0; i <= 12; i++)
                g.box({-.5f + i / 12.f, 0, .006f}, {.010f, 1, .012f}, mat, 0);
            grating = asset.add_prototype(std::move(p)) + 1;
        }
        int nx = std::max(1, int(std::lround(len / .9f)));
        InstanceGroup g;
        g.prototype_index = grating - 1;
        for (int i = 0; i < nx; i++)
            g.add(b.frame * Mat4::translation(center) * Mat4::rotation_z(across ? kHalfPi : 0) *
                  Mat4::translation({(i + .5f - nx * .5f) * len / nx, 0, 0}) *
                  Mat4::scale({len / nx, width, 1}));
        asset.instances.push_back(std::move(g));
        auto rim = b.as(safety).at(center).turn(Mat4::rotation_z(across ? kHalfPi : 0));
        for (float s : sides) {
            rim.box({0, s * width * .5f, 0}, {len, .010f, .042f}, mat, 0);
            rim.box({s * len * .5f, 0, 0}, {.010f, width, .042f}, mat, 0);
        }
    }

    // Bent rung with both feet on the wall.
    void rung(Batch b, Vec3 center, Vec3 across, Vec3 out, float width, Mat mat) const {
        Vec3 half = across * (width * .5f);
        b.as(safety).pipe({center - half, center - half * .98f + out * .062f,
                           center + half * .98f + out * .062f, center + half},
                          .0105f, mat, 7, 2);
        for (float s : sides)
            b.as(safety).box(center + half * s + out * .006f, Vec3(.045f), mat, .012f);
    }
    void ladder(Batch b, Vec3 foot, Vec3 across, Vec3 out, int count, float pitch, float width, Mat mat,
                float gap = .05f) const {
        for (int i = 0; i < count; i++)
            rung(b, foot + Z * (pitch * i) + out * gap, across, out, width, mat);
        if (gap <= .02f)
            return;
        for (float s : sides) {
            Vec3 stile = foot + across * (s * width * .5f) + out * (gap * .5f);
            Vec3 size = abs_v(across) * .012f + abs_v(out) * (gap + .02f) + Z * (pitch * count);
            b.as(safety).box(stile + Z * (pitch * (count - 1) * .5f), size, mat, .003f);
        }
    }
    // Sill step hung below a corner.
    void stirrup(Batch b, Vec3 p, float drop, Mat mat) const {
        b.as(safety).bar({p - X * .2f, p + Vec3{-.19f, 0, .06f - drop}, p + Vec3{-.14f, 0, -drop},
                          p + Vec3{.14f, 0, -drop}, p + Vec3{.19f, 0, .06f - drop}, p + X * .2f},
                         .045f, .012f, mat, Y, 3);
    }

    void handbrake(Batch b, Vec3 hub, float radius, Mat paint) const {
        auto s = b.as(safety).at(hub);
        s.box({-.10f, 0, -.05f}, {.13f, .27f, .36f}, paint, .035f);
        s.rod({-.05f, 0, 0}, {.05f, 0, 0}, .038f, paint, 14);
        Path rim;
        for (int i = 0; i <= 28; i++)
            rim.push_back({.03f, radius * std::cos(kTwoPi * i / 28), radius * std::sin(kTwoPi * i / 28)});
        s.pipe(rim, .015f, paint, 8, 1);
        for (int i = 0; i < 5; i++) {
            float t = kTwoPi * i / 5 + .3f;
            Vec3 tip{.03f, radius * std::cos(t), radius * std::sin(t)};
            s.pipe({{.045f, 0, 0}, tip * .5f + X * .034f, tip}, .010f, paint, 6, 2);
        }
        s.rod({-.10f, 0, -.2f}, {-.10f, 0, .9f - hub.z}, .013f, iron, 6);
    }

    // Type E knuckle coupler, cut lever, angle cock and air hose at +X.
    void coupler(Batch b, float striker) const {
        auto c = b.as(draft);
        constexpr float h = .876f;
        c.box({striker - .1f, 0, h}, {.22f, .54f, .36f}, black, .03f);
        c.box({striker + .012f, 0, h}, {.03f, .40f, .27f}, iron, .012f);
        c.box({(striker + pull - .3f) * .5f, 0, h}, {pull - .22f - striker, .135f, .17f}, iron, .022f);
        auto head = c.at({pull, 0, h});
        head.bar({{-.42f, 0, 0}, {-.30f, -.01f, 0}, {-.17f, -.03f, 0}}, .30f, .235f, iron, Z, 4);
        head.bar({{-.22f, -.12f, 0}, {-.11f, -.175f, 0}, {.0f, -.185f, 0}, {.09f, -.145f, 0}}, .085f, .23f,
                 iron, Z, 4);
        head.bar(
            {{-.20f, .115f, 0}, {-.10f, .15f, 0}, {-.035f, .12f, 0}, {-.012f, .045f, 0}, {-.05f, -.015f, 0}},
            .088f, .275f, wheelIron, Z, 4);
        head.rod({-.13f, .155f, -.17f}, {-.13f, .155f, .175f}, .035f, iron, 12);
        head.box({-.21f, 0, .13f}, {.11f, .10f, .07f}, iron, .02f);
        c.as(safety).pipe({{pull - .23f, 0, h + .11f},
                           {pull - .27f, .08f, h + .20f},
                           {striker + .13f, .34f, h + .13f},
                           {striker + .07f, 1.02f, h + .10f},
                           {striker + .07f, 1.23f, h + .08f},
                           {striker + .12f, 1.27f, h - .17f}},
                          .012f, grip, 7, 4);
        for (float y : {.42f, 1.0f})
            c.box({striker + .03f, y, h + .11f}, {.09f, .035f, .07f}, black);
        c.pipe({{striker - .3f, -.28f, h - .2f}, {striker + .15f, -.31f, h - .19f}}, .024f, iron);
        c.box({striker + .16f, -.31f, h - .18f}, {.10f, .06f, .10f}, iron, .018f);
        c.pipe({{striker + .19f, -.31f, h - .19f},
                {striker + .28f, -.30f, h - .28f},
                {pull - .22f, -.25f, h - .54f},
                {pull - .06f, -.18f, h - .60f},
                {pull + .02f, -.10f, h - .53f}},
               .021f, rubber, 10, 5);
        c.box({pull + .03f, -.09f, h - .50f}, {.075f, .045f, .10f}, iron, .018f);
    }

    // Automatic air brake equipment hung beside the centre sill.
    void brakes(Batch b, float x, float sill) const {
        auto c = b.as(frame);
        auto drum = [&](Vec3 p, float len, float r) {
            auto t = c.at(p).turn(Mat4::rotation_z(kHalfPi));
            float h = len * .5f;
            t.lathe({{-h, 0},
                     {-h, r * .5f},
                     {-h * .95f, r * .86f},
                     {-h * .86f, r},
                     {h * .86f, r},
                     {h * .95f, r * .86f},
                     {h, r * .5f},
                     {h, 0}},
                    black, 24);
            for (float s : sides)
                c.box(p + X * (s * len * .3f) + Z * (r * .6f), {.05f, 2.1f * r, r}, black);
        };
        drum({x, .62f, sill - .23f}, 1.05f, .205f);
        drum({x - 1.35f, -.60f, sill - .20f}, .52f, .17f);
        c.box({x + .95f, .66f, sill - .19f}, {.36f, .24f, .30f}, iron, .04f);
        c.rod({x + .95f, .80f, sill - .15f}, {x + .95f, .90f, sill - .15f}, .10f, iron, 16);
        c.rod({x + .95f, .52f, sill - .22f}, {x + .95f, .40f, sill - .22f}, .11f, iron, 16);
        c.pipe({{-pull + .9f, -.28f, .70f},
                {-2.4f, -.30f, sill - .10f},
                {2.4f, -.30f, sill - .10f},
                {pull - .9f, -.28f, .70f}},
               .021f, iron, 7, 6);
        c.pipe(
            {{x - 1.05f, -.60f, sill - .20f}, {x - .3f, -.55f, sill - .22f}, {x + .3f, -.35f, sill - .22f}},
            .016f, iron);
        for (float s : sides)
            c.rod({x - 1.1f, -.35f, sill - .24f}, {s * (centers - .6f), -.12f, .55f}, .014f, iron, 6);
    }

    // Barber S-2 pattern three-piece truck with 36 inch wheels. The origin
    // sits at the truck centre on top of rail.
    void trucks() {
        Prototype proto;
        proto.name = "Barber stabilized freight truck";
        Batch t{&proto.meshes.emplace_back(), running};
        constexpr float R = .457f, axle = .889f, journal = 1.003f;
        for (float ex : sides) {
            auto w = t.as(wheel).at({ex * axle, 0, R});
            w.rod({0, -1.09f, 0}, {0, 1.09f, 0}, .073f, iron, 18);
            w.rod({0, -.62f, 0}, {0, .62f, 0}, .086f, wheelIron, 20);
            for (float s : sides) {
                auto side = w.turn(Mat4::rotation_z(s < 0 ? kPi : 0));
                side.lathe({{.64f, .087f},
                            {.64f, .135f},
                            {.695f, .17f},
                            {.712f, .27f},
                            {.690f, .362f},
                            {.6765f, .386f},
                            {.6765f, R + .012f}},
                           wheelIron, 64);
                side.lathe({{.6765f, R + .012f},
                            {.682f, R + .022f},
                            {.692f, R + .0255f},
                            {.702f, R + .020f},
                            {.709f, R + .008f},
                            {.720f, R},
                            {.795f, R - .0005f},
                            {.812f, R - .006f},
                            {.816f, R - .012f}},
                           tread, 64);
                side.lathe({{.816f, R - .012f},
                            {.816f, .398f},
                            {.800f, .386f},
                            {.768f, .350f},
                            {.752f, .27f},
                            {.768f, .175f},
                            {.812f, .135f},
                            {.822f, .125f},
                            {.822f, .087f}},
                           wheelIron, 64);
                auto cup = side.as(running);
                cup.lathe({{.893f, .07f},
                           {.893f, .098f},
                           {.905f, .108f},
                           {1.088f, .108f},
                           {1.10f, .098f},
                           {1.10f, .07f}},
                          iron, 28);
                cup.lathe({{1.10f, .082f}, {1.122f, .078f}, {1.126f, .03f}, {1.126f, 0}}, black, 20);
                for (int k = 0; k < 3; k++) {
                    float a = kTwoPi * k / 3 + .4f;
                    Vec3 bolt{.046f * std::sin(a), 1.122f, .046f * std::cos(a)};
                    cup.rod(bolt, bolt + Y * .020f, .014f, iron, 6);
                }
            }
        }
        for (float s : sides) {
            auto f = t.turn(Mat4::rotation_z(s < 0 ? kPi : 0)).at({0, journal, 0});
            f.bar({{-1.075f, 0, .53f},
                   {-1.03f, 0, .635f},
                   {-.86f, 0, .70f},
                   {-.58f, 0, .755f},
                   {-.28f, 0, .785f},
                   {.28f, 0, .785f},
                   {.58f, 0, .755f},
                   {.86f, 0, .70f},
                   {1.03f, 0, .635f},
                   {1.075f, 0, .53f}},
                  .165f, .085f, iron, Z, 3);
            f.bar({{-.80f, 0, .665f},
                   {-.735f, 0, .52f},
                   {-.60f, 0, .365f},
                   {-.40f, 0, .225f},
                   {-.24f, 0, .190f},
                   {.24f, 0, .190f},
                   {.40f, 0, .225f},
                   {.60f, 0, .365f},
                   {.735f, 0, .52f},
                   {.80f, 0, .665f}},
                  .17f, .082f, iron, Z, 3);
            // Recessed web that ties the two members together behind the flanges.
            for (float e : sides) {
                f.plate({{e * .74f, 0, .66f}, {e * .58f, 0, .74f}, {e * .30f, 0, .77f}},
                        {{e * .72f, 0, .51f}, {e * .58f, 0, .57f}, {e * .47f, 0, .69f}}, Y * .05f, iron);
                f.bar({{e * .285f, 0, .20f}, {e * .275f, 0, .78f}}, .155f, .066f, iron, X);
                f.bar({{e * 1.055f, 0, .60f}, {e * 1.050f, 0, .385f}}, .15f, .062f, iron, X);
                f.bar({{e * .735f, 0, .60f}, {e * .728f, 0, .395f}}, .15f, .055f, iron, X);
                f.box({e * axle, 0, .598f}, {.23f, .17f, .065f}, iron, .015f);
                f.box({e * axle, .088f, .705f}, {.11f, .02f, .035f}, iron, .008f);
                for (float x : {.12f, .0f}) {
                    if (e < 0 && x == 0)
                        continue;
                    for (float y : {-.055f, .055f}) {
                        Path coil;
                        for (int k = 0; k <= 54; k++) {
                            float a = kTwoPi * k / 12;
                            coil.push_back({e * x * 1.25f + .056f * std::cos(a),
                                            y * 1.35f + .056f * std::sin(a), .245f + .215f * k / 54});
                        }
                        f.pipe(coil, .0125f, wheelIron, 6, 1);
                    }
                }
            }
            f.box({0, 0, .234f}, {.50f, .24f, .022f}, iron);
            f.box({0, .02f, .555f}, {.40f, .20f, .17f}, iron, .03f);
            f.box({0, .124f, .555f}, {.26f, .012f, .09f}, black, .004f);
        }
        t.box({0, 0, .60f}, {.40f, 1.85f, .20f}, iron, .035f);
        t.rod({0, 0, .69f}, {0, 0, .755f}, .20f, iron, 28);
        for (float s : sides)
            t.box({0, s * .635f, .735f}, {.30f, .12f, .085f}, iron, .015f);
        for (float e : sides) {
            float x = e * (axle - R - .075f);
            t.bar({{x, -.70f, .41f},
                   {x - e * .10f, -.32f, .40f},
                   {x - e * .13f, 0, .40f},
                   {x - e * .10f, .32f, .40f},
                   {x, .70f, .41f}},
                  .05f, .045f, black, Z, 2);
            t.rod({x, -.71f, .41f}, {x, .71f, .41f}, .021f, black);
            t.bar({{x - e * .12f, .03f, .40f}, {x - e * .09f, .05f, .66f}}, .03f, .07f, black, X);
            for (float s : sides)
                t.bar({{e * (axle - R * .985f), s * .757f, .33f},
                       {e * (axle - R - .022f), s * .757f, .43f},
                       {e * (axle - R * .985f), s * .757f, .55f}},
                      .085f, .045f, black, X, 3);
        }
        t.rod({-.30f, .05f, .33f}, {.30f, .05f, .33f}, .018f, black);
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(proto));
        for (float s : sides) {
            InstanceState state;
            state.snow = .4f * snowfall;
            g.add(Mat4::translation({s * centers, 0, lift}) * Mat4::rotation_z(s < 0 ? kPi : 0), state);
        }
        asset.instances.push_back(std::move(g));
    }

    static float formation(float y) { return .395f - std::max(0.f, std::abs(y) - 1.58f) * .56f; }

    // Crusher-run fragments keep one flat normal per cleavage facet.
    static Mesh cleaved(const Mesh &rock) {
        Mesh m;
        m.default_material = rock.default_material;
        m.default_part = rock.default_part;
        for (uint32_t i : rock.indices) {
            m.indices.push_back(m.positions.size());
            m.positions.push_back(rock.positions[i]);
        }
        geom_ops::compute_normals(m);
        geom_ops::compute_tangents(m);
        return m;
    }

    void track() {
        float half = pull + clampf(params.get_float("track_overhang", 1.1f), 0, 200);
        Mat creosote = material("creosoted_oak", {.105, .086, .069}, .185f, Coat::Plain, .88f, 0,
                                D::SoilGravel, 34, .12f);
        Mat railSide = material("rail_web_oxide", {.108, .056, .034}, .15f, Coat::Casting, .82f, 0,
                                D::CorrugatedMetal, 25, .14f);
        Mat railTop =
            material("burnished_railhead", {.47, .455, .43}, .49f, Coat::Bright, .21f, .9f, D::None);
        Mat fines = material("ballast_fines", {.105, .092, .077}, .145f, Coat::Plain, .94f, 0, D::SoilGravel,
                             46, .4f);
        Mat granite = material("crushed_granite", {.225, .212, .198}, .255f, Coat::Plain, .85f, 0,
                               D::SoilGravel, 57, .14f);
        // Shoulders and tipped ends run together round the corners, and the
        // toe wanders where stone has rolled down the slope.
        auto height = [&](float x, float y) {
            float across = std::max(0.f, std::abs(y) - 1.58f),
                  along = std::max(0.f, std::abs(x) - half - .05f);
            float ragged = 1 + .42f * fbm(Vec3{x, y, 0} * .85f + grain, 3);
            return .395f - std::hypot(.56f * across, .40f * along) * ragged +
                   .022f * fbm(Vec3{x, y, 0} * 2.3f + grain, 2);
        };
        auto bed = group("Ballast formation", stone);
        bed.frame = {};
        bed.sheet(
            steps(-half - 1.5f, half + 1.5f, int(half * 14)), steps(-2.85f, 2.85f, 38), fines,
            [&](float x, float y) { return Vec3{x, y, height(x, y) - .028f}; }, Z);

        auto rails = group("136RE rail", railPart);
        rails.frame = Mat4::translation(Z * (lift - .1857f));
        auto stations = steps(-half, half, int(half * 5));
        for (float s : sides) {
            auto run = [&](std::initializer_list<Vec2> section, Mat mat, Vec3 out) {
                rails.sheet(
                    stations, steps(0, float(section.size() - 1), int(section.size()) - 1), mat,
                    [&](float x, float v) {
                        Vec2 p = section.begin()[int(v)];
                        return Vec3{x, s * .7547f + p.x, p.y};
                    },
                    out);
            };
            for (float w : sides) {
                run({{w * .0762f, 0},
                     {w * .0762f, .011f},
                     {w * .030f, .024f},
                     {w * .0125f, .040f},
                     {w * .0088f, .060f},
                     {w * .0088f, .110f},
                     {w * .013f, .133f},
                     {w * .0372f, .143f}},
                    railSide, Vec3{0, w, .4f});
                run({{w * .0372f, .143f}, {w * .0372f, .172f}, {w * .034f, .1795f}}, railSide, Y * w);
                for (float e : sides)
                    rails.plate({{e * half, w * .0762f + s * .7547f, .001f},
                                 {e * half, w * .0088f + s * .7547f, .035f},
                                 {e * half, w * .0088f + s * .7547f, .13f},
                                 {e * half, w * .036f + s * .7547f, .142f},
                                 {e * half, w * .034f + s * .7547f, .1795f},
                                 {e * half, w * .02f + s * .7547f, .185f}},
                                {{e * half, s * .7547f, .001f},
                                 {e * half, s * .7547f, .035f},
                                 {e * half, s * .7547f, .13f},
                                 {e * half, s * .7547f, .142f},
                                 {e * half, s * .7547f, .1795f},
                                 {e * half, s * .7547f, .185f}},
                                X * .002f, railSide);
            }
            run({{-.034f, .1795f},
                 {-.029f, .1835f},
                 {-.018f, .1853f},
                 {0, .1857f},
                 {.018f, .1853f},
                 {.029f, .1835f},
                 {.034f, .1795f}},
                railTop, Z);
        }

        // Three weathered sleepers and one set of rail fastenings.
        std::array<InstanceGroup, 3> sleepers;
        for (int k = 0; k < 3; k++) {
            Prototype p;
            p.name = "Creosoted sleeper";
            Batch b{&p.meshes.emplace_back(), tie};
            Vec3 key = Rng(seed.child("sleeper", k)).unit_sphere() * 40;
            auto face = [&](float a, float y) {
                // Rounded rectangular section, checked along the grain.
                float c = std::cos(a), s = std::sin(a),
                      e = std::pow(std::pow(std::abs(c), 12.f) + std::pow(std::abs(s), 12.f), -1.f / 12);
                float check =
                    std::max(0.f, gradient_noise(Vec3{c * e * 9, y * .55f, s * e * 9} + key) - .17f);
                float worn = .004f * gradient_noise(Vec3{c * 3, y * 4, s * 3} + key) - .022f * check;
                float split = 1 + .012f * smoothstep(1.0f, 1.3f, std::abs(y)) *
                                      gradient_noise(Vec3{c * 4, 0, s * 4} + key);
                return Vec3{c * e * (.1145f + worn) * split, y, s * e * (.089f + worn)};
            };
            b.sheet(steps(0, kTwoPi, 64), steps(-1.3f, 1.3f, 26), creosote, face, {});
            for (float e : sides)
                b.sheet(
                    steps(0, kTwoPi, 48), {0, .5f, 1}, creosote,
                    [&](float a, float r) {
                        Vec3 q = face(a, 1.3f * e);
                        return Vec3{q.x * r, q.y - e * .004f * (1 - r), q.z * r};
                    },
                    Y * e);
            // The closed loop has no mean facing, so orient it radially.
            auto &m = *b.mesh;
            for (size_t i = 0; i + 2 < m.indices.size(); i += 3) {
                Vec3 u = m.positions[m.indices[i]], v = m.positions[m.indices[i + 1]],
                     w = m.positions[m.indices[i + 2]];
                Vec3 mid = (u + v + w) / 3, n = cross(v - u, w - u);
                if (std::abs(mid.y) < 1.29f && dot(n, {mid.x, 0, mid.z}) < 0)
                    std::swap(m.indices[i + 1], m.indices[i + 2]);
            }
            geom_ops::compute_normals(m);
            geom_ops::compute_tangents(m);
            sleepers[k].prototype_index = asset.add_prototype(std::move(p));
        }
        Prototype chair;
        chair.name = "Tie plate, cut spikes and anchor";
        Batch c{&chair.meshes.emplace_back(), railPart};
        c.box({0, 0, .008f}, {.195f, .37f, .018f}, railSide, .004f);
        for (float s : sides) {
            c.box({0, s * .087f, .022f}, {.195f, .014f, .014f}, railSide, .003f);
            for (float x : {-.065f, .058f}) {
                c.box({x * s, s * .082f, .036f}, {.030f, .036f, .016f}, wheelIron, .006f);
                c.box({x * s, s * .150f, .024f}, {.028f, .030f, .016f}, wheelIron, .006f);
            }
            c.box({s * .135f, 0, .006f}, {.022f, .19f, .030f}, wheelIron, .006f);
        }
        InstanceGroup chairs;
        chairs.prototype_index = asset.add_prototype(std::move(chair));
        constexpr float pitch = .495f, top = .4152f;
        int count = int(half / pitch);
        std::vector<Vec2> laid;
        for (int i = -count; i <= count; i++) {
            Rng rng(seed.child("tie", i + 4000));
            float x = i * pitch + rng.range(-.018f, .018f), skew = rng.range(-.013f, .013f);
            float y = rng.range(-.035f, .035f);
            int kind = rng.range_int(0, 2);
            float flip = rng.chance(.5f) ? kPi : 0.f;
            InstanceState state;
            float shade = rng.range(.72f, 1.25f), warm = rng.range(-.05f, .07f);
            state.tint_scale = Vec3{shade * (1 + warm), shade, shade * (1 - warm)};
            state.snow = snowfall * (std::abs(x) > pull - .3f ? 1.f : .25f);
            state.moisture = .4f * wet;
            sleepers[kind].add(Mat4::translation({x, y, top - .089f}) * Mat4::rotation_z(skew + flip), state);
            for (float s : sides)
                chairs.add(Mat4::translation({x, s * .7547f, top}));
            laid.push_back({x, skew});
        }
        for (auto &g : sleepers)
            asset.instances.push_back(std::move(g));
        asset.instances.push_back(std::move(chairs));

        std::array<InstanceGroup, 6> stones;
        for (int k = 0; k < 6; k++) {
            Prototype p;
            p.name = "Crushed granite";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 8;
            o.fracture_strength = .62f;
            o.ridge_strength = .2f;
            o.flatten_bottom = 0;
            o.material = granite;
            o.part = stone;
            p.meshes.push_back(
                cleaved(geom_ops::make_displaced_rock(seed.child("stone", k), {1.15f, .86f, .72f}, o)));
            stones[k].prototype_index = asset.add_prototype(std::move(p));
        }
        Rng rng(seed.child("ballast"));
        constexpr float cell = .054f;
        int nx = int((half + 2.4f) / cell), ny = int(3.6f / cell);
        for (int i = -nx; i <= nx; i++)
            for (int j = -ny; j <= ny; j++) {
                float x = (i + rng.range(-.5f, .5f)) * cell, y = (j + rng.range(-.5f, .5f)) * cell;
                float r = .020f + .021f * rng.uniform(), yaw = rng.range(0, kTwoPi),
                      roll = rng.range(-1.2f, 1.2f);
                float tone = rng.range(.55f, 1.32f), warm = rng.uniform(), keep = rng.uniform();
                float sink = rng.range(-.35f, .35f);
                int kind = rng.range_int(0, 5);
                // Scattered strays thin out past the toe of the slope.
                float edge = -height(x, y) / .5f;
                if (edge > 0 && keep > .85f * std::exp(-edge / .15f) + .10f * std::exp(-edge / .7f))
                    continue;
                int k = std::clamp(int(std::lround(x / pitch)) + count, 0, 2 * count);
                bool under = std::abs(y) < 1.32f && std::abs(x - laid[k].x + y * laid[k].y) < .118f + r * .4f;
                if (std::abs(x) < half && (under || std::abs(std::abs(y) - .7547f) < .082f + r))
                    continue;
                float z = std::max(height(x, y), -.004f) + r * sink - .004f;
                // Brake dust and rail oxide settle in the four-foot.
                float oxide = saturate(.75f * bell((std::abs(y) - .75f) / .34f) + .25f * bell(y) +
                                       .5f * gradient_noise({x, y, 4})) *
                              wear;
                InstanceState state;
                state.tint_scale =
                    lerp(Vec3{1 + .10f * warm, 1.f, 1 - .08f * warm}, {.80f, .59f, .45f}, oxide) * tone;
                state.nir_scale = tone * (1 - .2f * oxide);
                state.moisture = .45f * wet;
                state.snow = snowfall * (std::abs(y) > 1.65f || std::abs(x) > pull ? 1.f : .2f);
                state.scorch = .55f * burn;
                stones[kind].add(Mat4::translation({x, y, z}) * Mat4::rotation_z(yaw) *
                                     Mat4::rotation_x(roll) * Mat4::scale(r),
                                 state);
            }
        for (auto &g : stones)
            asset.instances.push_back(std::move(g));
        weeds(half);
    }

    void weeds(float half) {
        if (burn > .7f)
            return;
        std::array<InstanceGroup, 3> tufts;
        float green = saturate(1.35f - 2.6f * std::abs(env.season - .4f)) * (1 - burn);
        for (int k = 0; k < 3; k++) {
            Prototype p;
            p.name = "Lineside grass tuft";
            CurveSet live, dead;
            live.material = mat_id(B::LiveGrass);
            dead.material = mat_id(B::DryGrass);
            live.part = dead.part = weed;
            for (int i = 0; i < 64; i++) {
                Rng rng(seed.child("blade", 100 * k + i));
                Vec2 d = rng.disk();
                float tall = rng.range(.12f, .42f), w = rng.range(.0012f, .0026f),
                      tint = rng.range(-.6f, .6f);
                bool alive = rng.chance(.12f + .6f * green);
                Vec3 root{d.x * .09f, d.y * .09f, -.03f};
                Vec3 lean = Vec3{d.x + .35f * env.wind_damage, d.y + .2f, 0} *
                            (tall * (.42f + .8f * env.wind_damage));
                (alive ? live : dead)
                    .add_strand({root, root + lean * .22f + Z * (tall * .55f),
                                 root + lean * .6f + Z * (tall * .9f), root + lean + Z * tall},
                                {w, w * .85f, w * .5f, .0002f}, tint);
            }
            for (auto *s : {&live, &dead})
                if (!s->empty())
                    p.curves.push_back(std::move(*s));
            tufts[k].prototype_index = asset.add_prototype(std::move(p));
        }
        Rng rng(seed.child("weeds"));
        for (int i = 0; i < 230; i++) {
            float x = rng.range(-half - 1.2f, half + 1.2f), side = rng.chance(.5f) ? 1.f : -1.f;
            float y = side * (2.08f + .62f * std::sqrt(rng.uniform())), size = rng.range(.45f, 1.25f),
                  yaw = rng.range(0, kTwoPi);
            int kind = rng.range_int(0, 2);
            if (gradient_noise(Vec3{x * .8f, y, 3} + grain) < -.05f)
                continue;
            tufts[kind].add(Mat4::translation({x, y, std::max(-.02f, formation(y))}) * Mat4::rotation_z(yaw) *
                            Mat4::scale(size));
        }
        for (auto &g : tufts)
            asset.instances.push_back(std::move(g));
    }

    // Wind-packed snow lying on a roof, deck or load.
    template <class F> void drift(Batch b, F surface, float depth) {
        if (snowfall < .08f)
            return;
        Mat snow =
            material("settled_snow", {.80, .83, .87}, .72f, Coat::Bright, .85f, 0, D::SnowSparkle, 40, .1f);
        b.sheet(
            steps(0, 1, 120), steps(0, 1, 20), snow,
            [&](float u, float v) {
                Vec3 p = surface(u, v);
                float margin = std::min({u * 8, v, (1 - u) * 8, 1 - v});
                float h = depth * snowfall * (1 + .5f * gradient_noise(p * 2 + grain));
                return p + Z * lerpf(-.03f, h, smoothstep(0, .09f, margin));
            },
            Z);
    }

    void finish(float cameraDistance, float targetHeight, double mass) {
        bool laid = params.get_float("track", 1) > 0;
        if (laid)
            track();
        trucks();
        geom_ops::populate_surface_attrs(asset);
        for (auto &m : asset.meshes)
            weather(m, lift, true);
        for (auto &p : asset.prototypes)
            for (auto &m : p.meshes)
                if (!m.empty())
                    weather(m, 0, false);
        auto &hint = asset.terrain_hint;
        hint.enabled = laid;
        hint.ground_material = mat_id(B::SierraSoil);
        hint.accent_material = mat_id(B::SierraSoil);
        hint.accent_radius = 10;
        hint.patch_radius = 30;
        hint.slope_deg = .8f;
        hint.relief_amplitude = .24f;
        hint.scatter_grass = true;
        hint.grass_density = 2.4f;
        hint.preferred_camera_dist = cameraDistance;
        hint.preferred_target_z = lift + targetHeight;
        if (laid) {
            CutoutVolume grade;
            grade.half_extents = {pull + 2.6f, 2.75f, .3f};
            grade.target_z = -.01f;
            grade.blend_width = 3.5f;
            asset.cutouts.push_back(grade);
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
        asset.estimated_mass_kg = mass;
    }
};

// Rotary-dump bathtub gondola with a flood-loaded coal heap. Heights are
// above top of rail, +X is the rotary coupler (B) end.
struct CoalGondola : Railcar {
    static constexpr float half = 7.12f, wall = 1.46f, inner = 1.42f, sill = 1.06f, top = 3.74f, post = .085f;
    static constexpr float tub = 4.45f;
    float load = saturate(params.get_float("load", 1));
    Mat aluminum = material("mill_finish_aluminum", {.36, .362, .358}, .37f, Coat::Enamel, .55f, .34f);
    Mat stripe = material("rotary_end_paint", rotaryColor(), .60f, Coat::Enamel, .55f);
    Mat ink = material("stencil_black", {.009, .009, .010}, .018f, Coat::Stencil, .84f, 0, D::None);
    Mat coal = material("bituminous_coal", {.0135, .0130, .0135}, .021f, Coat::Bright, .80f, 0, D::SoilGravel,
                        38, .45f);
    Mat lump = material("coal_cleat_face", {.0140, .0140, .0150}, .022f, Coat::Bright, .47f, 0, D::None);
    PartId cargo = asset.register_part("Crushed coal load", "cargo.coal");
    PartId tubs = asset.register_part("Bathtub floors", "vehicle.rail.floor");
    int serial = 0;

    Vec3 rotaryColor() const {
        auto name = params.get_string("stripe", "yellow");
        if (name == "red")
            return {.38f, .035f, .022f};
        if (name == "white")
            return {.60f, .59f, .56f};
        if (name == "green")
            return {.04f, .24f, .08f};
        return {.60f, .335f, .018f};
    }
    static float station(int i) { return (i - 7) * 1.0f; }

    float heap(float x, float y) const {
        // Loadout chutes leave a crowned ridge that sags between surges.
        float t = std::abs(y) / inner, tail = smoothstep(half - .1f, half - 2.0f, std::abs(x));
        float surge =
            .5f - .5f * std::cos(kTwoPi * x / 3.55f + .9f * gradient_noise(Vec3{x * .4f, 1, 1} + grain));
        float crown =
            top + .22f + .15f * surge * tail + .22f * gradient_noise(Vec3{x * .55f, y * .3f, 3} + grain);
        float shoulder = top - .30f + .05f * gradient_noise(Vec3{x * 1.1f, y, 5} + grain);
        float z = lerpf(crown, shoulder, std::pow(t, 1.9f)) - .40f * (1 - tail);
        float rubble =
            .050f * fbm(Vec3{x, y, 0} * 4.1f + grain, 3) + .024f * gradient_noise(Vec3{x, y, 0} * 17);
        return lerpf(1.0f, z, load) + rubble;
    }

    void walls(Batch b) {
        // One bay at the rotary end carries the high-visibility stripe.
        for (float s : sides) {
            auto w = b.turn(Mat4::scale({1, s, 1}));
            auto skin = [&](float x, float z) {
                float t = x - std::floor(x), slack = std::sin(kPi * t);
                return Vec3{x,
                            wall - .006f * slack +
                                .012f * slack * gradient_noise(Vec3{std::floor(x) * 2.3f, s * 4, z} + grain),
                            z};
            };
            w.sheet(steps(-half, 6, 196), steps(sill, top, 34), aluminum, skin, Y);
            w.sheet(steps(6, half, 18), steps(sill, top, 34), stripe, skin, Y);
            w.sheet(
                steps(-half, half, 60), steps(sill, top, 14), aluminum,
                [&](float x, float z) { return Vec3{x, inner, z}; }, -Y);
            for (int i = 0; i < 15; i++) {
                float x = i == 0 ? -half + .06f : i == 14 ? half - .06f : station(i);
                Mat m = i >= 13 ? stripe : aluminum;
                w.sheet(
                    {-.082f, -.060f, -.055f, -.043f, -.038f, .038f, .043f, .055f, .060f, .082f},
                    steps(sill + .02f, top - .10f, 26), m,
                    [&](float u, float z) {
                        float cope = std::max(.06f, std::min(smoothstep(0, .16f, z - sill - .02f),
                                                             smoothstep(0, .22f, top - .08f - z)));
                        float d = std::abs(u) > .07f    ? .004f
                                  : std::abs(u) > .058f ? .009f
                                  : std::abs(u) > .05f  ? .045f
                                                        : post;
                        return Vec3{x + u, wall + .003f + d * cope, z};
                    },
                    Y);
                // Huck bolts at the post feet.
                for (int k = 0; k < 4; k++)
                    for (float d : sides)
                        w.rod({x + d * .07f, wall + .005f, sill + .09f + k * .10f},
                              {x + d * .07f, wall + .020f, sill + .09f + k * .10f}, .012f, m, 6);
            }
            w.box({-.5f, wall + .01f, top - .015f}, {13, .15f, .14f}, aluminum, .028f);
            w.box({6.56f, wall + .01f, top - .015f}, {1.12f, .15f, .14f}, stripe, .028f);
            w.box({0, wall + .03f, sill - .03f}, {2 * half, .12f, .20f}, aluminum, .018f);
        }
    }

    void endWall(Batch b, Mat paint) {
        b.sheet(
            steps(-wall, wall, 40), steps(sill - .05f, top, 34), paint,
            [&](float y, float z) {
                return Vec3{half + .010f * gradient_noise(Vec3{y, z, 7} + grain), y, z};
            },
            X);
        b.sheet(
            steps(-inner, inner, 20), steps(sill, top, 14), aluminum,
            [&](float y, float z) { return Vec3{half - .05f, y, z}; }, -X);
        for (float z : {1.62f, 2.20f, 2.78f, 3.32f})
            b.box({half + .045f, 0, z}, {.09f, 2 * wall - .06f, .13f}, paint, .022f);
        for (float y : {-.52f, .52f})
            b.box({half + .062f, y, (sill + top) * .5f}, {.12f, .13f, top - sill}, paint, .02f);
        for (float s : sides)
            b.box({half - .01f, s * (wall + .01f), (sill + top) * .5f}, {.13f, .12f, top - sill}, paint,
                  .02f);
        b.box({half - .01f, 0, top - .015f}, {.16f, 2 * wall + .1f, .14f}, paint, .028f);
        b.box({half + .10f, 0, sill - .04f}, {.24f, 2 * wall + .08f, .24f}, aluminum, .016f);
        walkway(b, {half + .24f, 0, sill + .10f}, 2 * wall - .2f, .28f, zinc, true);
        for (float s : sides) {
            stirrup(b, {half - .34f, s * (wall + .07f), sill - .10f}, .50f, grip);
            b.plate({{half + .12f, s * 1.0f, sill + .06f}, {half + .36f, s * 1.0f, sill + .07f}},
                    {{half + .12f, s * 1.0f, sill - .14f}, {half + .36f, s * 1.0f, sill + .04f}}, Y * .012f,
                    aluminum);
        }
        ladder(b, {half + .12f, 1.12f, sill + .38f}, Y, X, 6, .40f, .42f, grip, .07f);
        for (float z : {1.55f, 1.95f})
            rung(b, {half + .10f, -1.1f, z}, Y, X, .46f, grip);
        coupler(b, half + .24f);
    }

    void bathtub(Batch b) {
        // Twin rolled troughs hang between the trucks on either side of the
        // centre sill. Their ends slope back up to the floor.
        auto section = [&](float t) {
            float a = lerpf(-.05f, kPi + .05f, t);
            float y = .825f + .635f * std::copysign(std::pow(std::abs(std::cos(a)), .72f), std::cos(a));
            return Vec2{y, sill - .02f - .70f * std::pow(std::max(0.f, std::sin(a)), .62f)};
        };
        for (float s : sides) {
            auto t = b.as(tubs).turn(Mat4::scale({1, s, 1}));
            t.sheet(steps(-tub, tub, 140), steps(0, 1, 34), aluminum,
                    [&](float x, float v) {
                        Vec2 q = section(v);
                        float rise = smoothstep(tub - .62f, tub, std::abs(x));
                        return Vec3{x, q.x, lerpf(q.y, sill, rise)};
                    },
                    {0, .4f, -1});
            for (float x = -3.5f; x < 3.6f; x += 1) {
                Path hoop;
                for (float v : steps(0, 1, 18))
                    hoop.push_back(
                        {x, section(v).x + .02f * (section(v).x > .825f ? 1 : -1), section(v).y - .018f});
                t.bar(hoop, .07f, .035f, aluminum, X, 2);
            }
            for (float e : sides)
                t.box({e * (tub + half) * .5f, .8f, sill - .01f}, {half - tub, 1.36f, .025f}, aluminum);
        }
        for (float s : sides)
            b.box({0, s * .165f, .92f}, {2 * half + .4f, .024f, .34f}, black);
        b.box({0, 0, 1.09f}, {2 * half + .4f, .42f, .022f}, black);
        for (float s : sides) {
            b.box({s * centers, 0, .92f}, {.44f, 1.75f, .29f}, black, .025f);
            for (float y : sides)
                b.plate({{s * centers, y * .82f, 1.05f}, {s * centers, y * 1.44f, 1.05f}},
                        {{s * centers, y * .82f, .79f}, {s * centers, y * 1.44f, .93f}}, X * .38f, black);
        }
        brakes(end(b, 1), 5.4f, .98f);
    }

    void coalLoad() {
        auto b = group("Flood-loaded coal", cargo);
        // Powdered faces scatter most of the glint a bulk coal surface would give.
        for (Mat id : {coal, lump}) {
            auto m = asset.custom_materials.get(id);
            m.ior = id == lump ? 1.36f : 1.18f;
            m.coat_weight = 0;
            m.roughness_variation = .05f;
            asset.custom_materials.set_material(m);
        }
        b.sheet(
            steps(-half + .055f, half - .055f, 330), steps(-inner + .003f, inner - .003f, 70), coal,
            [&](float x, float y) { return Vec3{x, y, heap(x, y)}; }, Z);
        std::array<InstanceGroup, 5> lumps;
        for (int k = 0; k < 5; k++) {
            Prototype p;
            p.name = "Bituminous lump";
            RockOptions o;
            o.subdivisions = 1;
            o.fracture_planes = 7;
            o.fracture_strength = .68f;
            o.ridge_strength = .12f;
            o.flatten_bottom = 0;
            o.material = lump;
            o.part = cargo;
            p.meshes.push_back(
                cleaved(geom_ops::make_displaced_rock(seed.child("lump", k), {1.1f, .86f, .7f}, o)));
            lumps[k].prototype_index = asset.add_prototype(std::move(p));
        }
        Rng rng(seed.child("coal"));
        for (int i = 0; i < 26000; i++) {
            float x = rng.range(-half + .14f, half - .14f), y = rng.range(-inner + .07f, inner - .07f);
            float r = .014f + .060f * std::pow(rng.uniform(), 4.f), yaw = rng.range(0, kTwoPi),
                  roll = rng.range(-1.4f, 1.4f);
            float tone = rng.range(.55f, 1.6f), sink = rng.range(-.25f, .45f);
            int kind = rng.range_int(0, 4);
            // Coarse pieces roll to the foot of each surge.
            if (gradient_noise(Vec3{x * 1.4f, y * 1.4f, 2} + grain) < -.38f + 5 * (r - .014f))
                continue;
            InstanceState state;
            state.tint_scale = Vec3(tone);
            state.nir_scale = tone;
            state.moisture = .1f * wet;
            state.snow = snowfall;
            state.scorch = burn;
            lumps[kind].add(b.frame * Mat4::translation({x, y, heap(x, y) + r * sink}) *
                                Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) * Mat4::scale(r),
                            state);
        }
        // A little spillage lodges on the top chords and end platform.
        for (int i = 0; i < 260; i++) {
            float x = rng.range(-half, half), s = rng.chance(.5f) ? 1.f : -1.f, off = rng.range(-.05f, .06f),
                  r = rng.range(.008f, .021f);
            float yaw = rng.range(0, kTwoPi);
            int kind = rng.range_int(0, 4);
            if (load < .1f)
                break;
            lumps[kind].add(b.frame * Mat4::translation({x, s * (wall + off), top + .055f + r * .4f}) *
                            Mat4::rotation_z(yaw) * Mat4::scale(r));
        }
        for (auto &g : lumps)
            asset.instances.push_back(std::move(g));
        drift(
            b,
            [&](float u, float v) {
                float x = lerpf(-half + .1f, half - .1f, u), y = lerpf(-inner, inner, v);
                return Vec3{x, y, heap(x, y)};
            },
            .10f);
    }

    void markings(Batch b, float side) {
        // Reading direction is -X on the authored wall, so the stripe falls on
        // the left of one side and the right of the other.
        float y = wall + .006f;
        std::string number = std::to_string(serial);
        auto left = [&](int slot) { return station(slot) + 1 - .13f; };
        int mark = side > 0 ? 11 : 12;
        sign(b, "BSKX", .20f, {left(mark), y, 2.86f}, Y, ink, .62f);
        sign(b, number, .132f, {left(mark), y, 2.62f}, Y, ink, .62f);
        float z = 2.30f;
        for (std::string_view s : {"CAPY 244000", "LD LMT 244200", "LT WT 041800"}) {
            sign(b, s, .058f, {left(mark), y, z}, Y, ink, .55f);
            z -= .10f;
        }
        std::string_view herald = "BIGSKY";
        for (int i = 0; i < 6; i++)
            sign(b, herald.substr(i, 1), .66f, {left(9 - i) - .055f, y, 2.36f}, Y, ink, .66f);
        z = 2.70f;
        for (std::string_view s : {"ROTARY", "COUPLER", side > 0 ? "OTHER END" : "THIS END"}) {
            if (side > 0)
                break;
            sign(b, s, .085f, {left(2), y, z}, Y, ink, .58f);
            z -= .14f;
        }
        for (int i = 1; i < 14; i += 2)
            reflect(b, {station(i) + .5f, wall + .091f, sill - .02f}, Y, false);
    }

    void build() {
        corrosion = -.34f; // Aluminium sheet dulls and soils but does not rust
        Rng rng(seed.child("serial"));
        serial = rng.range_int(860100, 860899);
        auto shell = group("Ribbed side walls", body);
        walls(shell);
        for (float s : sides) {
            auto b = shell.turn(Mat4::rotation_z(s < 0 ? kPi : 0));
            ladder(b, {-half + .42f, wall + .03f, sill + .26f}, X, Y, 6, .42f, .40f, grip, .11f);
            for (float z : {1.40f, 1.80f})
                rung(b, {half - .5f, wall + .005f, z}, X, Y, .44f, grip);
        }
        auto ends = group("End bulkheads", body);
        for (int e : {0, 1}) {
            auto b = end(ends, e);
            endWall(b, e ? aluminum : stripe);
            sign(b, "BSKX", .15f, {half + .012f, -.36f, 2.96f}, X, ink);
            sign(b, std::to_string(serial), .14f, {half + .012f, -.40f, 2.42f}, X, ink);
        }
        handbrake(ends, {half + .30f, -.86f, 2.62f}, .28f, grip);
        // Tubular cross braces hold the top chords in gauge.
        for (float x : {-3.55f, 0.f, 3.55f}) {
            shell.rod({x, -inner - .02f, top - .06f}, {x, inner + .02f, top - .06f}, .048f, aluminum, 14);
            for (float s : sides) {
                shell.box({x, s * (inner - .02f), top - .08f}, {.26f, .035f, .20f}, aluminum, .012f);
                shell.bar({{x, s * (inner - .03f), top - .95f}, {x, s * .55f, top - .08f}}, .06f, .06f,
                          aluminum, X);
            }
        }
        bathtub(group("Bathtubs and centre sill", frame));
        coalLoad();
        auto signs = group("Stencils", marking);
        for (float s : sides)
            markings(signs.turn(Mat4::rotation_z(s < 0 ? kPi : 0)), s);
        // Coal fines wash down from the top chord.
        for (int i = 0; i < 190; i++) {
            Rng r(seed.child("fines", i));
            float x = r.range(-half, half), s = r.chance(.5f) ? 1.f : -1.f, reach = r.range(.4f, 2.5f);
            float width = r.range(.03f, .14f), amount = r.range(.35f, 1.1f);
            stains.push_back({{x, s * wall, top}, width, reach, {.028f, .026f, .025f, .035f}, amount});
        }
        for (float s : sides)
            for (int i = 0; i < 15; i++)
                stains.push_back({{station(i), s * wall, 1.7f}, .10f, .75f, kOldRust, .55f});
        finish(17.5f, 2.1f, 19000 + 110500 * load);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "open_coal_gondola_car";
    asset.category = "vehicle.rail";
    // Without the track section, z = 0 is the top of the existing railhead.
    float lift = params.get_float("track", 1) > 0 ? .6187f : 0;
    CoalGondola car{{asset, seed, env, params, 8.05f, 5.85f, lift}};
    car.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("open_coal_gondola_car", "vehicle.rail",
                    "Rotary-dump aluminium bathtub gondola heaped with crushed bituminous coal", generate)
