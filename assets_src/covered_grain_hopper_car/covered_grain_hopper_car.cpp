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

float sq(float x) { return x * x; }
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

// Three-bay covered hopper. The body hangs over the trucks on sloped end
// sheets. Heights are above top of rail, +X is the brake end.
struct GrainHopper : Railcar {
    static constexpr float half = 7.68f, wall = 1.50f, sill = 1.42f, knee = 3.30f, eave = 4.28f, rise = .20f;
    static constexpr float foot = 5.52f, bay = 3.55f, platform = 7.95f;
    bool ribbed = params.get_string("style", "ribbed") != "curved";
    bool round = params.get_string("hatches", "trough") == "round";
    Vec3 livery =
        params.get_string("color", "grey") == "tan" ? Vec3{.36f, .30f, .215f} : Vec3{.335f, .33f, .305f};
    Mat paint = material("grain_hopper_grey", livery, .36f, Coat::Enamel, .62f);
    Mat gate = material("outlet_gate_steel", {.13, .115, .10}, .16f, Coat::Zinc, .63f, .15f);
    Mat cover = material("hatch_cover_laminate", {.43, .42, .385}, .46f, Coat::Enamel, .55f);
    Mat green = material("herald_green", {.010, .062, .030}, .07f, Coat::Stencil, .78f, 0, D::None);
    Mat ink = material("stencil_black", {.009, .009, .010}, .018f, Coat::Stencil, .84f, 0, D::None);
    PartId bottoms = asset.register_part("Discharge hoppers and gates", "vehicle.rail.hopper");
    PartId roofPart = asset.register_part("Roof and loading hatches", "vehicle.rail.roof");
    int serial = 0;

    // Half length of the side sheet follows the end slope sheet.
    static float reach(float z) { return lerpf(foot, half, saturate((z - sill) / (knee - sill))); }
    static float underside(float x) {
        return sill + (knee - sill) * saturate((std::abs(x) - foot) / (half - foot));
    }
    float bulge(float z) const {
        float t = 2 * saturate((z - sill) / (eave - sill)) - 1;
        return wall - (ribbed ? .045f : .16f) * std::pow(std::abs(t), 2.6f);
    }
    float roofZ(float x, float y) const {
        float v = std::abs(y) / wall;
        float lap = std::abs(x / 1.28f - std::round(x / 1.28f)) * 1.28f;
        return eave + rise * (1 - v * v) + .020f * (1 - smoothstep(.018f, .035f, lap)) +
               .007f * gradient_noise(Vec3{x * 1.4f, y * 1.5f, 6} + grain);
    }
    static float station(int i) { return (i - 7) * 1.04f; }

    void walls(Batch b) {
        b.sheet(
            steps(-1, 1, 230), steps(sill, eave, 36), paint,
            [&](float u, float z) {
                float x = u * reach(z), t = x / 1.04f - std::floor(x / 1.04f);
                float slack = ribbed ? .008f * std::sin(kPi * t) : .003f;
                return Vec3{x, bulge(z) - slack + .009f * gradient_noise(Vec3{x * .9f, 0, z * .9f} + grain),
                            z};
            },
            Y);
        for (int i = 0; ribbed && i < 15; i++) {
            float x = station(i), low = underside(x) + .02f;
            b.sheet(
                {-.066f, -.046f, -.042f, -.030f, -.026f, .026f, .030f, .042f, .046f, .066f},
                steps(low, eave - .02f, 24), paint,
                [&](float u, float z) {
                    float cope = std::max(
                        .05f, std::min(smoothstep(0, .12f, z - low), smoothstep(0, .12f, eave - .02f - z)));
                    float d = std::abs(u) > .05f    ? .004f
                              : std::abs(u) > .044f ? .008f
                              : std::abs(u) > .035f ? .035f
                                                    : .066f;
                    return Vec3{x + u, bulge(z) + .003f + d * cope, z};
                },
                Y);
        }
        // Top chord, side sill and the angle that closes the sloped corner.
        b.box({0, wall - .02f, eave - .01f}, {2 * half, .09f, .12f}, paint, .014f);
        b.box({0, 1.43f, sill - .10f}, {2 * platform - .1f, .10f, .24f}, paint, .014f);
        for (float e : sides) {
            b.bar({{e * (foot + .02f), bulge(sill), sill + .02f},
                   {e * (half - .02f), bulge(knee), knee + .02f}},
                  .07f, .07f, paint, X);
            b.bar({{e * (half - .02f), bulge(knee), knee}, {e * (half - .02f), wall - .03f, eave}}, .07f,
                  .07f, paint, X);
            // End post and diagonal down to the platform sill.
            b.bar({{e * 7.62f, 1.42f, sill - .1f}, {e * 7.62f, 1.44f, knee + .05f}}, .10f, .09f, paint, X);
            b.bar({{e * 6.62f, 1.42f, sill}, {e * 6.62f, 1.44f, underside(6.62f) + .04f}}, .08f, .07f, paint,
                  X);
        }
    }

    void ends(Batch b) {
        // End slope sheet with rolled stiffeners, then the plumb upper end.
        auto slope = [&](float y, float t) {
            float x = lerpf(foot, half, t);
            return Vec3{x, y * .985f, underside(x) + .012f * gradient_noise(Vec3{y, t * 3, 2} + grain)};
        };
        b.sheet(steps(-wall + .03f, wall - .03f, 36), steps(0, 1, 34), paint, slope, {.6f, 0, -1});
        b.sheet(
            steps(-wall + .03f, wall - .03f, 36), steps(0, 1, 16), paint,
            [&](float y, float t) {
                return Vec3{half + .006f * gradient_noise(Vec3{y, t, 9} + grain), y,
                            lerpf(knee, eave + rise * (1 - sq(y / wall)), t)};
            },
            X);
        for (float t : {.22f, .47f, .72f, .97f}) {
            Vec3 p = slope(0, t);
            b.turn(Mat4::translation(p) * Mat4::rotation_y(-.72f))
                .box({.0f, 0, -.05f}, {.085f, 2 * wall - .16f, .09f}, paint, .012f);
        }
        b.box({half + .03f, 0, knee + .52f}, {.06f, 2 * wall - .1f, .08f}, paint, .012f);
        // Shear plate deck over the truck and the gusset webs below the slope.
        b.box({(foot + platform) * .5f - .1f, 0, sill - .03f}, {platform - foot, 2.84f, .018f}, paint);
        for (float y : {-.72f, 0.f, .72f}) {
            Path hi, lo;
            for (float x : steps(5.75f, 7.45f, 10)) {
                hi.push_back({x, y, underside(x) - .02f});
                lo.push_back({x, y, sill - .02f});
            }
            b.plate(hi, lo, Y * .014f, paint, 5);
        }
        b.box({platform + .02f, 0, sill - .12f}, {.12f, 2.94f, .27f}, paint, .016f);
        walkway(b, {platform - .19f, 0, sill + .03f}, 2.7f, .30f, zinc, true);
        for (float s : sides) {
            stirrup(b, {7.62f, s * 1.49f, sill - .2f}, .62f, grip);
            b.as(safety).pipe({{platform, s * .42f, sill},
                               {platform, s * .42f, sill + 1.0f},
                               {platform, s * .47f, sill + 1.06f},
                               {platform, s * 1.22f, sill + 1.06f},
                               {platform, s * 1.28f, sill + 1.0f},
                               {platform, s * 1.28f, sill}},
                              .016f, grip, 8, 2);
        }
        ladder(b, {half + .05f, -1.12f, sill + .36f}, Y, X, 8, .385f, .42f, grip, .08f);
        // Safety cage hoops at the head of the end ladder.
        for (float z : {eave - .55f, eave - .1f, eave + .33f})
            b.as(safety).pipe({{half, -1.42f, z},
                               {half + .34f, -1.42f, z},
                               {half + .52f, -1.27f, z},
                               {half + .52f, -.97f, z},
                               {half + .34f, -.82f, z},
                               {half, -.82f, z}},
                              .013f, grip, 7, 3);
        for (float y : {-1.42f, -.82f})
            b.as(safety).rod({half + .34f, y, eave - .55f}, {half + .34f, y, eave + .33f}, .012f, grip);
        coupler(b, platform + .1f);
    }

    void hoppers(Batch b) {
        for (int k = -1; k <= 1; k++) {
            auto h = b.as(bottoms).at({k * bay, 0, 0});
            constexpr float lx = .54f, ly = .56f, low = .56f, w = bay * .5f;
            float over = k == 0 ? w : 0;
            for (float e : sides) {
                // The outer face continues the end slope sheet.
                float wide = k * e > 0 ? foot - bay : std::max(over, w);
                h.sheet(steps(-1, 1, 18), steps(0, 1, 14), paint,
                        [&](float u, float t) {
                            return Vec3{e * lerpf(lx, wide, t), u * lerpf(ly, 1.40f, t), lerpf(low, sill, t)};
                        },
                        {e, 0, -.7f});
                h.sheet(steps(-1, 1, 18), steps(0, 1, 14), paint,
                        [&](float u, float t) {
                            float left = k < 0 ? foot - bay : w, right = k > 0 ? foot - bay : w;
                            float x = u < 0 ? u * lerpf(lx, left, t) : u * lerpf(lx, right, t);
                            return Vec3{x, e * lerpf(ly, 1.40f, t), lerpf(low, sill, t)};
                        },
                        {0, e, -.7f});
                h.box({0, e * .60f, .56f}, {1.30f, .10f, .17f}, gate, .016f);
                h.box({e * .60f, 0, .56f}, {.10f, 1.22f, .17f}, gate, .016f);
                // Vertical stiffeners and the hopper joint angle.
                h.bar({{0, e * (ly + .02f), low}, {0, e * 1.41f, sill}}, .07f, .05f, paint, Y);
                h.box({e * .40f, e * .74f, .50f}, {.07f, .22f, .13f}, gate, .012f);
                h.rod({e * .40f, e * .80f, .50f}, {e * .40f, e * .93f, .50f}, .052f, gate, 8);
            }
            // Sliding gate on its rack, and the operating shaft.
            h.box({.12f, 0, .475f}, {1.42f, 1.02f, .022f}, gate);
            for (float s : sides)
                h.box({.62f, s * .34f, .458f}, {.72f, .05f, .02f}, gate);
            h.rod({.74f, -.98f, .50f}, {.74f, .98f, .50f}, .026f, gate, 10);
            for (float s : sides)
                h.rod({.74f, s * .82f, .50f}, {.74f, s * .98f, .50f}, .058f, gate, 6);
        }
        for (float s : sides)
            b.box({0, s * .165f, .93f}, {2 * platform, .022f, .32f}, black);
        b.box({0, 0, 1.09f}, {2 * platform, .42f, .02f}, black);
        for (float s : sides) {
            b.box({s * centers, 0, .93f}, {.46f, 2.5f, .30f}, black, .03f);
            b.box({s * centers, 0, 1.25f}, {.34f, 2.8f, .34f}, paint, .02f);
        }
        brakes(end(b, 1), 5.0f - 1.6f, 1.36f);
    }

    void roofSheets(Batch b) {
        auto r = b.as(roofPart);
        r.sheet(
            steps(-half - .02f, half + .02f, 300), steps(-wall - .02f, wall + .02f, 28), paint,
            [&](float x, float y) { return Vec3{x, y, roofZ(x, y)}; }, Z);
        float ridge = eave + rise;
        if (round) {
            for (int i = 0; i < 4; i++) {
                auto c = r.at({(i - 1.5f) * 3.62f, 0, ridge - .02f}).turn(Mat4::rotation_x(kHalfPi));
                c.lathe({{0, .40f},
                         {.10f, .40f},
                         {.105f, .44f},
                         {.14f, .445f},
                         {.165f, .40f},
                         {.20f, .22f},
                         {.21f, 0}},
                        cover, 40);
                for (int j = 0; j < 4; j++)
                    c.turn(Mat4::rotation_y(kHalfPi * j + .7f))
                        .box({.44f, .12f, 0}, {.12f, .05f, .05f}, grip, .01f);
            }
        } else {
            // Continuous trough coaming closed by four ribbed covers.
            for (float s : sides)
                r.box({0, s * .285f, ridge + .05f}, {14.3f, .014f, .16f}, paint);
            for (int i = 0; i < 4; i++) {
                float c = (i - 1.5f) * 3.58f,
                      open = i == 2 && env.wind_damage > .5f ? env.wind_damage * 1.1f : 0;
                auto lid = r.at({c, -.31f, ridge + .10f}).turn(Mat4::rotation_x(open)).at({0, .31f, 0});
                std::vector<float> xs;
                for (int k = 0; k <= 12; k++)
                    for (float d : {-.055f, -.03f, .03f, .055f})
                        xs.push_back(k * .27f - 1.62f + d);
                auto dome = [&](float x, float a) {
                    float k = (x + 1.62f) / .27f, rib = std::abs(k - std::round(k)) * .27f < .04f ? .020f : 0;
                    float e = 1 - smoothstep(1.60f, 1.68f, std::abs(x));
                    return Vec3{x, .335f * std::cos(a),
                                (.105f * e + rib * e) * std::pow(std::max(0.f, std::sin(a)), .7f) + .01f};
                };
                lid.sheet(xs, steps(0, kPi, 14), cover, dome, Z);
                for (float s : sides) {
                    lid.box({0, s * .335f, -.015f}, {3.34f, .012f, .06f}, cover, .003f);
                    lid.box({s * 1.67f, 0, .015f}, {.014f, .66f, .10f}, cover, .003f);
                }
                // Batten bars dog the covers down.
                for (float x : {-1.35f, -.45f, .45f, 1.35f}) {
                    lid.pipe({{x + .13f, -.37f, -.02f},
                              {x + .13f, -.33f, .11f},
                              {x + .13f, 0, .165f},
                              {x + .13f, .33f, .11f},
                              {x + .13f, .39f, -.03f}},
                             .013f, grip, 7, 3);
                    r.box({c + x + .13f, .40f, ridge + .06f}, {.05f, .06f, .13f}, grip, .01f);
                }
            }
        }
        // Perforated running boards on saddles, joined over both ends.
        float level = ridge + .13f;
        for (float s : sides) {
            walkway(b, {0, s * .72f, level}, 2 * half + .5f, .52f, zinc);
            for (float x = -7.4f; x < 7.5f; x += .925f)
                b.as(safety).box({x, s * .72f, level - .07f}, {.045f, .56f, .11f}, zinc, .006f);
            for (float e : sides) {
                walkway(b, {e * (half - .28f), s * 1.22f, level}, .62f, .48f, zinc);
                b.as(safety).box({e * (half - .28f), s * 1.22f, level - .10f}, {.5f, .04f, .16f}, zinc);
                rung(b, {e * (half - .28f), s * 1.36f, level + .01f}, X, Z, .42f, grip);
            }
        }
        for (float e : sides)
            walkway(b, {e * (half + .02f), 0, level}, .92f, .44f, zinc, true);
        drift(
            b,
            [&](float u, float v) {
                float x = lerpf(-half, half, u), y = lerpf(-wall, wall, v);
                return Vec3{x, y, roofZ(x, y) + .02f};
            },
            .15f);
    }

    void markings(Batch b) {
        auto place = [&](std::string_view s, float h, float left, float z, Mat m, float weight) {
            lettering(
                b, s, h, [&](float u, float v) { return Vec3{left - u, bulge(z + v) + .006f, z + v}; }, Y, m,
                weight, .08f);
        };
        // The herald takes one bay per letter, reading toward -X.
        std::string_view herald = "BIGSKYGRAIN";
        for (int i = 0; i < 11; i++) {
            int slot = 11 - i - (i > 5 ? 1 : 0);
            place(herald.substr(i, 1), .74f, station(slot) + .52f + .29f, 2.98f, green, .66f);
        }
        std::string number = std::to_string(serial);
        place("BSKX", .20f, station(12) + .52f + .36f, 2.44f, ink, .62f);
        place(number, .135f, station(12) + .52f + .38f, 2.22f, ink, .62f);
        float z = 2.02f;
        for (std::string_view s : {"CAPY 5161 CU FT", "LD LMT 223000", "LT WT 063000"}) {
            place(s, .055f, station(11) + .52f + .37f, z, ink, .55f);
            z -= .095f;
        }
        z = 2.50f;
        for (std::string_view s : {"GRAIN", "LOADING", "ONLY"}) {
            place(s, .10f, station(3) + .52f + .34f, z, ink, .6f);
            z -= .16f;
        }
        for (float x = -7.2f; x < 7.3f; x += 1.8f)
            reflect(b, {x, 1.482f, sill - .10f}, Y, false);
    }

    void build() {
        Rng rng(seed.child("serial"));
        serial = rng.range_int(473100, 473899);
        auto shell = group(ribbed ? "Rib-stiffened body" : "Curved-side body", body);
        for (float s : sides) {
            auto b = shell.turn(Mat4::rotation_z(s < 0 ? kPi : 0));
            walls(b);
            ladder(b, {-7.40f, 1.47f, sill + .24f}, X, Y, 8, .385f, .40f, grip, .07f);
            for (float z : {sill + .28f, sill + .68f})
                rung(b, {7.12f, 1.48f, z}, X, Y, .40f, grip);
            b.as(safety).box({7.35f, 1.46f, sill + .5f}, {.06f, .05f, .9f}, paint);
            b.as(safety).box({6.89f, 1.46f, sill + .5f}, {.06f, .05f, .9f}, paint);
        }
        auto tail = group("Slope sheets and end platforms", body);
        for (int e : {0, 1})
            ends(end(tail, e));
        handbrake(tail, {platform + .06f, .80f, 2.35f}, .28f, grip);
        tail.as(safety).box({platform - .06f, .80f, 1.95f}, {.09f, .16f, 1.1f}, paint, .012f);
        hoppers(group("Discharge bays and underframe", frame));
        roofSheets(group("Roof, hatches and running boards", roofPart));
        auto signs = group("Herald and stencils", marking);
        for (float s : sides)
            markings(signs.turn(Mat4::rotation_z(s < 0 ? kPi : 0)));
        for (int e : {0, 1}) {
            sign(end(signs, e), "BSKX", .15f, {half + .012f, .10f, 3.56f}, X, ink);
            sign(end(signs, e), std::to_string(serial), .15f, {half + .012f, .10f, 3.36f}, X, ink);
        }
        // Spilled grain washes off the running boards and rust follows it.
        for (int i = 0; i < 120; i++) {
            Rng r(seed.child("wash", i));
            float x = r.range(-half, half), s = r.chance(.5f) ? 1.f : -1.f, reach = r.range(.4f, 2.6f);
            float width = r.range(.025f, .12f), amount = r.range(.3f, 1.0f);
            Vec4 tone = r.chance(.5f) ? Vec4{.30f, .225f, .125f, .36f} : r.chance(.6f) ? kFreshRust : kSoot;
            stains.push_back({{x, s * wall, eave}, width, reach, tone, amount});
        }
        for (float s : sides)
            for (int i = 0; i < 15; i++) {
                Rng r(seed.child("post", i + (s > 0 ? 50 : 0)));
                float drop = r.range(.3f, 1.1f), amount = r.range(.2f, .9f);
                stains.push_back(
                    {{station(i), s * wall, underside(station(i)) + drop}, .09f, drop, kOldRust, amount});
            }
        finish(18.5f, 2.4f, 28600);
    }
};

bool generate(Seed seed, const AssetParams &params, const EnvState &env, AssetGeometry &asset) {
    asset = {};
    asset.asset_name = "covered_grain_hopper_car";
    asset.category = "vehicle.rail";
    // Without the track section, z = 0 is the top of the existing railhead.
    float lift = params.get_float("track", 1) > 0 ? .6187f : 0;
    GrainHopper car{{asset, seed, env, params, 8.68f, 6.74f, lift}};
    car.build();
    return true;
}
} // namespace
SIERRA_DEFINE_ASSET("covered_grain_hopper_car", "vehicle.rail",
                    "Three-bay covered grain hopper with ribbed sides, sloped ends, trough hatches and "
                    "grating running boards",
                    generate)
