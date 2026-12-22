#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
using D = MicroDetailType;
using M = MaterialId;
constexpr Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

M finish(MaterialLibrary& lib, B base, const char* name, Vec3 rgb, float nir, float rough, D detail) {
    auto m = lib.get(mat_id(base));
    m.name = name;
    m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
    m.roughness = rough;
    m.micro_detail = detail;
    // Loose or fibrous surfaces trap light and lack a coherent air-solid interface.
    if (detail == D::SoilGravel) m.ior = 1.17f;
    if (base == B::WeatheredTimber) m.ior = 1.3f;
    m.weathering_tint = rgb * .45f + Vec3{.045f, .034f, .022f};
    if (m.mat_class == MaterialClass::ThinFoliage) {
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .55f, nir * .6f);
        m.coat_weight = .04f;
        m.coat_roughness = .5f;
    }
    return lib.register_material(m);
}

// Regular grid with its own normals, so adjoining patches keep a hard arris.
template <class F> void patch(Mesh& m, int nx, int ny, F point, bool flip = false) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
            if (flip) std::swap(b, d);
            m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
        }
}

void trim(Mesh& m) {
    // Nothing here is UV mapped, and shading derives its tangent from the normal.
    m.uvs.clear();
    m.tangents.clear();
    m.uvs.shrink_to_fit();
    m.tangents.shrink_to_fit();
    m.positions.shrink_to_fit();
    m.normals.shrink_to_fit();
    m.attrs.shrink_to_fit();
    m.indices.shrink_to_fit();
    m.vertex_albedo.shrink_to_fit();
    m.face_materials.shrink_to_fit();
    m.face_parts.shrink_to_fit();
}

// Welded tube and sheet of one finish. Rust starts at grade, at welds and
// wherever cattle have rubbed the coating thin.
struct Steel {
    Mesh mesh;
    Vec3 coat;
    float nir, wear;
    Vec3 off;
    PartId part = 0;

    Steel(const char* name, M mat, Vec3 rgb, float ir, float w, Seed key) : coat(rgb), nir(ir), wear(w) {
        mesh.name = name;
        mesh.default_material = mat;
        off = Rng(key).unit_sphere() * 40;
    }

    void add(Mesh& m, float joint = 0) {
        if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
        for (Vec3 p : m.positions) {
            float n = fbm(off + p * Vec3{11, 11, 6}, 3), fine = gradient_noise(off + p * 62), broad = gradient_noise(off + p * 1.3f);
            float low = smoothstep(.42f, .02f, p.z), rub = smoothstep(.35f, 0, std::abs(p.z - .95f)) * .13f;
            float rust = smoothstep(.55f, .8f, .1f + .42f * wear + .62f * n + .2f * fine + .16f * broad + .34f * low + rub + joint);
            Vec3 c = coat * (1 + .16f * n + .1f * fine + .14f * broad);
            Vec3 ox = lerp({.168f, .068f, .028f}, {.078f, .034f, .019f}, saturate(.5f + n + fine));
            c = lerp(c, ox, .92f * rust);
            // Kicked-up dust films the lower rails.
            float dust = saturate(.62f * smoothstep(.75f, .0f, p.z + .22f * n) + .1f);
            m.vertex_albedo.emplace_back(lerp(c, {.19f, .146f, .1f}, dust), lerpf(lerpf(nir, .185f, rust), .25f, dust));
        }
        m.default_material = mesh.default_material;
        m.default_part = part;
        geom_ops::append_mesh(mesh, m);
        m = {};
    }

    void pipe(const std::vector<Vec3>& path, float r, int n = 14, bool dome = false) {
        Mesh m;
        for (size_t k = 0; k < path.size(); ++k) {
            Vec3 t = normalize(path[std::min(k + 1, path.size() - 1)] - path[k ? k - 1 : 0]);
            Vec3 u = normalize(cross(std::abs(t.z) > .95f ? X : Z, t)), v = cross(t, u);
            for (int i = 0; i < n; ++i) {
                float a = kTwoPi * i / n;
                m.positions.push_back(path[k] + (u * std::cos(a) + v * std::sin(a)) * r);
                if (!k) continue;
                uint32_t p = k * n + i, q = k * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {p - n, q - n, q, p - n, q, p});
            }
        }
        Vec3 axis = normalize(path.back() - path[path.size() - 2]);
        uint32_t rim = m.positions.size() - n;
        int rings = dome ? 4 : 1;
        for (int k = 1; k <= rings; ++k)
            for (int i = 0; i < n; ++i) {
                float a = kHalfPi * k / rings, s = std::max(.02f, std::cos(a));
                m.positions.push_back(path.back() + (m.positions[rim + i] - path.back()) * s + axis * (dome ? r * .7f * std::sin(a) : 0));
                uint32_t p = rim + k * n + i, q = rim + k * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {p - n, q - n, q, p - n, q, p});
            }
        add(m);
    }
    void rod(Vec3 a, Vec3 b, float r, int n = 14, bool dome = false) {
        int steps = std::max(1, int(length(b - a) / .11f));
        std::vector<Vec3> path;
        for (int i = 0; i <= steps; ++i) path.push_back(lerp(a, b, float(i) / steps));
        pipe(path, r, n, dome);
    }
    void box(const Mat4& xf, Vec3 half, float bevel = .003f) {
        Mesh m;
        geom_ops::append_mesh(m, geom_ops::make_beveled_box(half, bevel, mesh.default_material, part), xf);
        add(m);
    }
    // Sheet following a plan curve, oil-canned between its fixings and folded at the edges.
    void sheet(const std::vector<Vec3>& path, float z0, float z1, float thick = .003f) {
        for (float s : {-1.f, 1.f}) {
            Mesh m;
            int nx = path.size() - 1, ny = 16;
            patch(m, nx, ny, [&](float u, float v) {
                int k = int(u * nx + .5f);
                Vec3 t = normalize(path[std::min(k + 1, nx)] - path[k ? k - 1 : 0]), side = cross(Z, t);
                float z = lerpf(z0, z1, v), can = .006f * gradient_noise(off + (path[k] + Z * z) * 2.2f);
                return path[k] + Z * z + side * (can + s * thick * .5f);
            }, s > 0);
            add(m, -.03f);
        }
        rodPath(path, z0, .009f);
        rodPath(path, z1, .009f);
    }
    void rodPath(const std::vector<Vec3>& path, float z, float r) {
        auto p = path;
        for (auto& q : p) q.z += z;
        pipe(p, r, r > .015f ? 14 : 8);
    }
};

// Sawn stock with baked lengthwise figure. The shader's wood grain follows world Z only.
struct Timber {
    Mesh& mesh;
    M mat;
    PartId part;
    float grey;

    // Local X follows the grain, Y the width and Z the thickness.
    void plank(const Mat4& xf, Vec3 size, Seed key, float soil = 0, float bevel = .004f) const {
        Mesh m;
        Rng r(key);
        Vec3 off = r.unit_sphere() * 40, h = size * .5f, in{h.x, h.y - bevel, h.z - bevel};
        float tone = r.normal(0, .14f), drift = r.normal(0, .12f), ring = r.range(22, 48);
        float cup = r.normal(0, .0025f), warp = r.normal(0, .004f);
        int nl = std::clamp(int(size.x / .045f), 3, 110), nw = std::clamp(int(size.y / .017f), 2, 12), nt = std::clamp(int(size.z / .02f), 1, 7);
        std::vector<std::pair<Vec3, bool>> raw;
        auto grid = [&](int nu, int nv, auto point, bool flip, bool end = false) {
            patch(m, nu, nv, [&](float u, float v) {
                Vec3 p = point(u, v);
                raw.push_back({p, end});
                float t = p.x / h.x, y = p.y / h.y;
                p.z += cup * y * y + warp * t * t;
                return p;
            }, flip);
        };
        for (float s : {-1.f, 1.f}) {
            grid(nl, nw, [&](float u, float v) { return Vec3{lerpf(-h.x, h.x, u), lerpf(-in.y, in.y, v), s * h.z}; }, s < 0);
            grid(nl, nt, [&](float u, float v) { return Vec3{lerpf(-h.x, h.x, u), s * h.y, lerpf(-in.z, in.z, v)}; }, s > 0);
            for (float t : {-1.f, 1.f})
                grid(nl, 1, [&](float u, float v) {
                    return Vec3{lerpf(-h.x, h.x, u), s * lerpf(h.y, in.y, v), t * lerpf(in.z, h.z, v)}; }, s * t > 0);
            grid(nw + 2, nt + 1, [&](float u, float v) { return Vec3{s * h.x, lerpf(-h.y, h.y, u), lerpf(-h.z, h.z, v)}; }, s < 0, true);
        }
        geom_ops::compute_normals(m);
        for (size_t i = 0; i < raw.size(); ++i) {
            auto [p, end] = raw[i];
            Vec3 q = p + off, w = xf.transform_point(p);
            float fine = fbm({q.x * 2.1f, q.y * 66, q.z * 66}, 3), cloud = fbm({q.x * 1.6f, q.y * 8, q.z * 8}, 3);
            float figure = std::sin(ring * kTwoPi * (q.y + .025f * gradient_noise(q * Vec3{1.8f, 5, 5}) + .6f * q.z));
            float split = smoothstep(.12f, .02f, std::abs(gradient_noise({q.x * 1.1f, q.y * 38, q.z * 38}))) *
                          smoothstep(.25f, .5f, gradient_noise(q * Vec3{1.5f, 9, 9}));
            float silver = saturate(grey + drift + .5f * cloud + .18f * fine);
            float gain = 1 + tone + .46f * fine + .08f * figure + .24f * cloud - .55f * split - (end ? .3f : 0);
            float nail = smoothstep(.09f, .05f, h.x - std::abs(p.x)) * smoothstep(.02f, .004f, std::abs(std::abs(p.y) - h.y * .5f));
            Vec3 c = lerp({.158f, .094f, .053f}, {.186f, .174f, .154f}, silver) * std::max(.2f, gain);
            c = lerp(c, {.075f, .042f, .026f}, .5f * nail);
            float dirt = saturate(soil * (.7f + .8f * cloud + .4f * fine) + .6f * smoothstep(.4f, 0, w.z));
            m.vertex_albedo.emplace_back(lerp(c, {.128f, .094f, .062f}, dirt), lerpf(.33f * lerpf(1, gain, .6f), .2f, dirt));
        }
        m.default_material = mat;
        m.default_part = part;
        geom_ops::append_mesh(mesh, m, xf);
    }

    void beam(Vec3 a, Vec3 b, float wide, float thick, Vec3 face, Seed key, float soil = 0) const {
        Vec3 d = normalize(b - a), z = normalize(face - d * dot(face, d)), y = cross(z, d);
        plank(Mat4::from_basis(d, y, z, (a + b) * .5f), {length(b - a), wide, thick}, key, soil);
    }
};

struct Corral {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    PartId pipePart, gatePart, chutePart, sheetPart, rampPart, padPart, tankPart, waterPart, feedPart, footPart, grassPart, tirePart;
    M zinc, enamel, timber, dirt, concrete, rubber, hayMat, cured, green, dung;
    Steel pen, paint;
    float tall;
    static constexpr float x0 = .3f, x1 = 6.75f, yb = -4.7f, yf = 4.7f, yOpen = -1.9f, halfAlley = .39f, rampX = -5.0f, rampY = .75f;
    std::vector<Vec3> feet;

    static Vec3 colour(const AssetParams& p) {
        auto c = p.get_string("gate_color", "green");
        if (c == "red") return {.17f, .03f, .02f};
        if (c == "tan") return {.27f, .205f, .13f};
        if (c == "blue") return {.03f, .065f, .16f};
        return {.034f, .088f, .05f};
    }

    Corral(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState e)
        : out(asset), seed(root), env(e),
          zinc(finish(asset.custom_materials, B::GalvanizedSteel, "corral_galvanized_pipe", {.33f, .335f, .33f}, .29f, .5f, D::CorrugatedMetal)),
          enamel(finish(asset.custom_materials, B::DefaultNeutral, "corral_gate_enamel", {.05f, .09f, .06f}, .2f, .46f, D::None)),
          pen("Galvanized pipe", zinc, {.215f, .218f, .211f}, .22f, .25f + e.weathering, root.child("zinc")),
          paint("Painted gates and chute", enamel, lerp(colour(params), Vec3{.13f, .145f, .12f}, .32f * e.weathering), .21f, e.weathering, root.child("enamel")) {
        tall = clampf(params.get_float("height", 1.65f), 1.4f, 2.1f);
        pipePart = out.register_part("Pipe pen", "corral.pen");
        gatePart = out.register_part("Swing gates", "corral.gate");
        chutePart = out.register_part("Curved working alley", "corral.chute");
        sheetPart = out.register_part("Alley sheeting", "corral.sheeting");
        rampPart = out.register_part("Loading ramp", "corral.ramp");
        padPart = out.register_part("Trampled earth", "ground.soil");
        tankPart = out.register_part("Stock tank", "corral.trough");
        waterPart = out.register_part("Trough water", "water");
        feedPart = out.register_part("Ring feeder hay", "corral.feed");
        footPart = out.register_part("Concrete footings", "corral.footing");
        grassPart = out.register_part("Range grass", "vegetation.grass");
        tirePart = out.register_part("Dock bumpers", "corral.bumper");
        auto& lib = out.custom_materials;
        auto z = lib.get(zinc);
        z.metallic = .5f; // zinc carbonate patina scatters most of the reflection
        z.anisotropy = 0;
        z.weathering_tint = {.17f, .105f, .062f};
        lib.set_material(z);
        auto g = lib.get(enamel);
        g.coat_weight = .12f;
        g.coat_roughness = .4f;
        lib.set_material(g);
        timber = finish(lib, B::WeatheredTimber, "corral_rough_sawn", {.22f, .19f, .15f}, .32f, .9f, D::None);
        dirt = finish(lib, B::SierraSoil, "corral_powder_dust", {.16f, .118f, .077f}, .22f, .96f, D::SoilGravel);
        concrete = finish(lib, B::WeatheredConcrete, "corral_footing", {.215f, .195f, .16f}, .23f, .9f, D::SoilGravel);
        rubber = finish(lib, B::DefaultNeutral, "bumper_tire", {.032f, .031f, .03f}, .045f, .97f, D::None);
        hayMat = finish(lib, B::DryGrass, "feeder_hay", {.27f, .222f, .09f}, .42f, .75f, D::FoliageNeedle);
        cured = finish(lib, B::DryGrass, "corral_grass_cured", {.258f, .194f, .096f}, .39f, .68f, D::FoliageNeedle);
        green = finish(lib, B::LiveGrass, "corral_grass_green", {.075f, .1f, .036f}, .45f, .52f, D::FoliageNeedle);
        dung = finish(lib, B::DampSoil, "cattle_dung", {.052f, .038f, .021f}, .12f, .93f, D::SoilGravel);
    }

    InstanceState state(float snow = 1) const {
        InstanceState s;
        s.weathering = .25f * env.weathering;
        s.moisture = smoothstep(.35f, 1, env.moisture);
        s.scorch = .8f * env.burn_severity;
        s.snow = snow * env.snow_load;
        return s;
    }

    void commit(Prototype p) {
        for (auto& m : p.meshes) {
            if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
            geom_ops::ensure_attrs(m);
            trim(m);
        }
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        g.add({}, state());
        out.instances.push_back(std::move(g));
    }

    void post(Steel& s, Vec3 p, float h, float r = .0365f) {
        Rng q(seed.child("plumb", feet.size()));
        float slack = .006f + .05f * env.wind_damage;
        float a = q.normal(0, slack), b = q.normal(0, slack);
        s.rod(p - Z * .5f, p + Vec3{a, b, h}, r, 16, true);
        feet.push_back(p);
    }

    static std::vector<float> levels(float top) {
        std::vector<float> z;
        for (int i = 0; i < 6; ++i) z.push_back(.30f + (top - .30f) * (i == 5 ? 1.f : i * .185f));
        return z;
    }

    // Continuous rails through set posts, sagging a little where stock lean on them.
    void run(Vec3 a, Vec3 b, bool first = true, bool last = true) {
        pen.part = pipePart;
        int n = std::max(1, int(std::ceil(length(b - a) / 2.45f)));
        for (int i = first ? 0 : 1; i <= (last ? n : n - 1); ++i) post(pen, lerp(a, b, float(i) / n), tall + .05f);
        Vec3 d = normalize(b - a), side = cross(Z, d);
        Rng r(seed.child("rail", int(a.x * 91 + a.y * 17 + b.y * 5) + 4096));
        auto zs = levels(tall);
        for (size_t k = 0; k < zs.size(); ++k) {
            std::vector<Vec3> path;
            float bow[8];
            for (float& v : bow) v = r.normal(0, .011f + .012f * env.age);
            int steps = n * 14;
            for (int i = 0; i <= steps; ++i) {
                float t = float(i) / steps * n, f = t - std::floor(t), arch = 4 * f * (1 - f);
                path.push_back(lerp(a, b, float(i) / steps) + Z * (zs[k] - .006f * arch) + side * (arch * bow[std::min(7, int(t))]));
            }
            pen.pipe(path, k + 1 == zs.size() ? .030f : .0238f);
        }
    }

    // Round-cornered tubular leaf hung on strap hinges. `plate` sheets the lower part.
    void gate(Vec3 hinge, float bearing, float len, float plate) {
        paint.part = gatePart;
        Vec3 d = radial(bearing), side = cross(Z, d);
        float lo = .24f, hi = tall - .06f, c = .11f;
        Vec3 o = hinge + d * .075f;
        auto at = [&](float u, float z) { return o + d * u + Z * (z - .014f * u); };
        std::vector<Vec3> ring;
        auto bend = [&](float u, float z, float from) {
            for (int i = 0; i <= 6; ++i) {
                float a = from + kHalfPi * i / 6;
                ring.push_back(at(u + c * std::cos(a), z + c * std::sin(a)));
            }
        };
        auto line = [&](Vec3 b) {
            Vec3 a = ring.back();
            int n = std::max(1, int(length(b - a) / .12f));
            for (int i = 1; i < n; ++i) ring.push_back(lerp(a, b, float(i) / n));
        };
        ring.push_back(at(len * .5f, lo));
        line(at(len - c, lo));
        bend(len - c, lo + c, -kHalfPi);
        line(at(len, hi - c));
        bend(len - c, hi - c, 0);
        line(at(c, hi));
        bend(c, hi - c, kHalfPi);
        line(at(0, lo + c));
        bend(c, lo + c, kPi);
        line(at(len * .5f, lo));
        ring.push_back(at(len * .5f + .01f, lo));
        paint.pipe(ring, .0238f);
        for (int i = 1; i < 5; ++i) {
            float z = lerpf(lo, hi, i * .2f - .012f * (4 - i));
            paint.rod(at(.01f, z), at(len - .01f, z), .019f, 12);
        }
        int stiles = std::max(1, int(len / 1.15f));
        for (int i = 1; i <= stiles; ++i) {
            float u = len * i / (stiles + 1);
            paint.box(Mat4::from_basis(d, side, Z, at(u, (lo + hi) / 2) - side * .024f), {.022f, .004f, (hi - lo) / 2});
        }
        if (plate > 0) {
            std::vector<Vec3> path;
            for (int i = 0; i <= 26; ++i) path.push_back(at(.02f + (len - .04f) * i / 26, 0) + side * .024f);
            paint.part = sheetPart;
            paint.sheet(path, lo + .02f, plate);
            paint.part = gatePart;
        }
        for (float z : {lo + .16f, hi - .16f}) {
            paint.box(Mat4::from_basis(d, side, Z, hinge + d * .05f + Z * z), {.058f, .026f, .021f});
            paint.rod(hinge + d * .045f + Z * (z - .05f), hinge + d * .045f + Z * (z + .06f), .011f, 10);
        }
        // Slide-bolt latch on the free end.
        Vec3 l = at(len, lerpf(lo, hi, .62f));
        paint.rod(l - d * .22f + side * .034f, l + d * .09f + side * .034f, .010f, 10);
        paint.rod(l - d * .15f + side * .034f, l - d * .15f + side * .11f, .008f, 8);
        for (float u : {-.18f, -.04f}) paint.box(Mat4::from_basis(d, side, Z, l + d * u + side * .03f), {.012f, .016f, .02f});
    }

    std::vector<Vec3> alley(float shift) const {
        std::vector<Vec3> path;
        constexpr Vec3 c{-2.6f, -1.1f, 0};
        constexpr float r = 2.4f;
        for (int i = 0; i < 15; ++i) path.push_back({-.9f - 1.7f * i / 15, c.y - r - shift, 0});
        for (int i = 0; i <= 34; ++i) path.push_back(c + radial(-kHalfPi - kHalfPi * i / 34) * (r + shift));
        for (int i = 1; i <= 17; ++i) path.push_back({c.x - r - shift, lerpf(c.y, rampY - .02f, i / 17.f), 0});
        return path;
    }

    void chute() {
        auto outer = alley(halfAlley), inner = alley(-halfAlley);
        int last = outer.size() - 1;
        for (int side = 0; side < 2; ++side) {
            auto& path = side ? inner : outer;
            paint.part = sheetPart;
            // The skin is fixed on the cattle side, so nothing protrudes into the race.
            auto skin = path;
            for (int i = 0; i <= last; ++i) skin[i] = lerp(path[i], (side ? outer : inner)[i], .06f);
            paint.sheet(skin, .13f, 1.18f);
            paint.part = chutePart;
            for (float z : {.16f, .66f, 1.18f, 1.42f, tall}) paint.rodPath(path, z, z == tall ? .030f : .0238f);
        }
        // Bow frames tie the two sides together above the animals' backs.
        for (int k : {0, 8, 15, 24, 33, 42, 49, 57, last}) {
            Vec3 a = outer[k], b = inner[k];
            for (Vec3 p : {a, b}) {
                paint.rod(p - Z * .45f, p + Z * (tall + .04f), .034f, 16, true);
                feet.push_back(p);
            }
            if (k % 2 && k != 57) continue;
            std::vector<Vec3> bow{a + Z * tall};
            for (int i = 0; i <= 16; ++i) {
                float t = kPi * i / 16;
                bow.push_back((a + b) * .5f + (a - b) * (.5f * std::cos(t)) + Z * (tall + .07f + .44f * std::sin(t)));
            }
            bow.push_back(b + Z * tall);
            paint.pipe(bow, .0238f);
        }
        // Guillotine gate at the foot of the ramp, hung on a rope over a sheave.
        paint.part = gatePart;
        float y = rampY - .06f, top = 2.62f, lift = .92f;
        for (float s : {-1.f, 1.f}) {
            Vec3 p{rampX + s * (halfAlley + .075f), y, 0};
            paint.box(Mat4::translation(p + Z * (top * .5f - .2f)), {.03f, .045f, top * .5f + .2f});
            feet.push_back(p);
        }
        paint.box(Mat4::translation({rampX, y, top}), {halfAlley + .13f, .045f, .038f});
        std::vector<Vec3> leaf;
        for (int i = 0; i <= 8; ++i) leaf.push_back({rampX + lerpf(-halfAlley - .03f, halfAlley + .03f, i / 8.f), y, 0});
        paint.part = sheetPart;
        paint.sheet(leaf, lift, lift + 1.35f);
        paint.part = gatePart;
        for (float z : {lift, lift + .67f, lift + 1.35f}) paint.box(Mat4::translation({rampX, y - .018f, z}), {halfAlley + .03f, .014f, .02f});
        pen.part = gatePart;
        pen.rod({rampX, y, lift + 1.35f}, {rampX, y, top - .02f}, .006f, 8);
        pen.rod({rampX, y, top + .05f}, {rampX - .66f, y, top - .1f}, .006f, 8);
        pen.rod({rampX - .66f, y, top - .1f}, {rampX - .62f, y - .02f, 1.2f}, .006f, 8);
        pen.rod({rampX - .02f, y - .03f, top + .06f}, {rampX - .02f, y + .03f, top + .06f}, .045f, 18);
    }

    void ramp() {
        Prototype p;
        p.name = "Cleated loading ramp";
        p.meshes.resize(1);
        auto& mesh = p.meshes[0];
        mesh.default_material = timber;
        mesh.default_part = rampPart;
        Timber t{mesh, timber, rampPart, .3f + .6f * env.weathering};
        Rng r(seed.child("ramp"));
        int id = 0;
        auto key = [&] { return seed.child("board", id++); };
        constexpr float rise = 1.12f, y0 = rampY, y1 = 4.1f, y2 = 4.86f, half = .56f;
        auto deck = [&](float y) { return y < y1 ? .05f + rise * (y - y0) / (y1 - y0) : .05f + rise; };
        Vec3 slope = normalize(Vec3{0, y1 - y0, rise}), normal = cross(X, slope);
        for (float s : {-1.f, 0.f, 1.f}) {
            Vec3 a{rampX + s * (half - .06f), y0 - .02f, deck(y0) - .16f}, b{a.x, y1 + .02f, deck(y1) - .14f};
            t.beam(a, b, .225f, .062f, X, key(), .15f);
            t.beam({a.x, y1 - .02f, deck(y1) - .14f}, {a.x, y2, deck(y1) - .14f}, .225f, .062f, X, key());
        }
        float run = length(Vec3{0, y1 - y0, rise});
        int boards = int(run / .196f);
        for (int i = 0; i < boards; ++i) {
            float s = run * (i + .5f) / boards, a = r.normal(0, .007f), b = r.range(-.018f, .018f);
            Vec3 c = Vec3{rampX + b, y0, deck(y0)} + slope * s - normal * .019f;
            t.plank(Mat4::from_basis(X, slope, normal, c) * Mat4::rotation_z(a), {2 * half + .05f, run / boards - .009f, .04f}, key(), .52f);
            // Two-by-two cleats give cattle footing. Hooves scour the middle.
            if (i % 2) continue;
            t.plank(Mat4::from_basis(X, slope, normal, c + normal * .037f), {2 * half - .1f, .046f, .036f}, key(), .38f, .007f);
        }
        for (int i = 0; i < 4; ++i) {
            float b = r.range(-.015f, .015f);
            t.plank(Mat4::translation({rampX + b, lerpf(y1, y2, (i + .5f) / 4), deck(y2) - .019f}), {2 * half + .05f, (y2 - y1) / 4 - .008f, .04f}, key(), .45f);
        }
        // Braced bents of rough six-by-six. The posts carry on up as wall studs.
        for (float y : {y0 + .16f, 1.95f, 3.05f, y1 + .02f, y2 - .08f}) {
            float d = deck(y), lean = r.normal(0, .009f), head = d + 1.52f + r.range(-.05f, .06f);
            for (float s : {-1.f, 1.f}) {
                Vec3 foot{rampX + s * (half + .105f), y, 0};
                t.beam(foot - Z * .6f, foot + Vec3{lean, 0, head}, .145f, .145f, Y, key(), .1f);
                feet.push_back(foot);
            }
            if (d < .42f) continue;
            float cap = d - .34f;
            t.beam({rampX - half - .24f, y + .097f, cap}, {rampX + half + .24f, y + .097f, cap}, .19f, .045f, Y, key());
            if (d < .7f) continue;
            for (float s : {-1.f, 1.f})
                t.beam({rampX - s * (half + .15f), y + s * .095f + (s > 0 ? .045f : 0), .13f}, {rampX + s * (half + .15f), y + s * .095f + (s > 0 ? .045f : 0), cap - .05f},
                       .14f, .04f, Y, key());
        }
        for (float s : {-1.f, 1.f}) {
            float x = rampX + s * (half + .165f + .045f);
            t.beam({x, 2.0f, .12f}, {x, 3.95f, deck(3.95f) - .3f}, .14f, .04f, X, key());
            // Close-boarded side walls, nailed to the inside of the studs.
            for (int k = 0; k < 6; ++k) {
                float z = .16f + k * .232f, w = .188f + r.range(-.012f, .008f), xx = rampX + s * (half + .008f);
                float ragged = r.range(-.05f, .09f);
                t.beam({xx, y0 + .03f, deck(y0) + z}, {xx, y1 + .05f, deck(y1) + z}, w, .038f, X, key(), k < 2 ? .3f : .08f);
                t.beam({xx, y1 + .055f, deck(y1) + z}, {xx, y2 + ragged * .5f, deck(y1) + z}, w, .038f, X, key(), k < 2 ? .3f : .08f);
            }
        }
        commit(std::move(p));
        // Old tires cushion the trailer against the dock.
        Mesh tire;
        tire.default_material = rubber;
        tire.default_part = tirePart;
        patch(tire, 72, 22, [&](float u, float v) {
            float a = v * kTwoPi, b = u * kTwoPi, q = std::cos(a), h = std::sin(a);
            float lug = q > .6f ? .011f * (std::sin(b * 38 + (h > 0 ? 1.5f : 0)) > 0) : 0;
            float tube = .23f + (std::copysign(std::pow(std::abs(q), .45f), q)) * .072f + lug;
            return radial(b) * tube + Z * (std::copysign(std::pow(std::abs(h), .45f), h) * .088f);
        }, true);
        Prototype bumper;
        bumper.name = "Bumper tire";
        geom_ops::compute_normals(tire);
        geom_ops::ensure_attrs(tire);
        trim(tire);
        bumper.meshes.push_back(std::move(tire));
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(bumper));
        for (float s : {-1.f, 1.f})
            g.add(Mat4::translation({rampX + s * .31f, y2 + .115f, deck(y2) - .33f + .02f * s}) * Mat4::rotation_x(-kHalfPi + .06f) * Mat4::rotation_z(s), state(.6f));
        out.instances.push_back(std::move(g));
    }

    static constexpr Vec3 tankAt{5.55f, -3.45f, 0}, feedAt{3.7f, .55f, 0};

    void tank() {
        Prototype p;
        p.name = "Galvanized stock tank";
        pen.part = tankPart;
        constexpr float r = .91f, h = .62f;
        Mesh wall;
        // Rolled ribs, a beaded rim and the dished inner face.
        patch(wall, 96, 44, [&](float u, float v) {
            bool in = v > .5f;
            float t = in ? 2 - 2 * v : 2 * v, z = lerpf(in ? .03f : -.04f, h, t);
            float rib = .009f * (std::exp(-std::pow((t - .36f) / .035f, 2.f)) + std::exp(-std::pow((t - .7f) / .035f, 2.f)));
            float bead = .016f * smoothstep(.93f, 1, t);
            float dent = .012f * gradient_noise({std::cos(u * kTwoPi) * 2, std::sin(u * kTwoPi) * 2, z * 2.4f + 5});
            return tankAt + radial(u * kTwoPi) * (r + rib + (in ? -.004f - bead : bead) + dent * (1 - t)) + Z * z;
        });
        pen.add(wall, -.12f);
        Mesh water;
        water.default_material = mat_id(B::ShallowWater);
        water.default_part = waterPart;
        patch(water, 72, 6, [&](float u, float v) { return tankAt + radial(u * kTwoPi) * (v * (r - .008f)) + Z * .5f; });
        Mesh bed;
        bed.default_material = dung;
        bed.default_part = tankPart;
        patch(bed, 40, 5, [&](float u, float v) { return tankAt + radial(u * kTwoPi) * (v * (r - .006f)) + Z * .06f; });
        p.meshes.push_back(std::move(water));
        p.meshes.push_back(std::move(bed));
        commit(std::move(p));
        // Float valve guard and the supply riser beside the fence.
        Vec3 s = tankAt + radial(-.6f) * (r + .07f);
        pen.rod(s - Z * .3f, s + Z * .74f, .017f, 12);
        pen.rod(s + Z * .72f, s + Z * .70f - radial(-.6f) * .34f, .015f, 12);
        paint.part = tankPart;
        paint.box(Mat4::translation(s + Z * .66f - radial(-.6f) * .24f) * Mat4::rotation_z(-.6f), {.12f, .085f, .012f});
    }

    void feeder() {
        paint.part = feedPart;
        constexpr float r = 1.14f;
        auto hoop = [&](float z, float tube) {
            std::vector<Vec3> ring;
            for (int i = 0; i <= 72; ++i) ring.push_back(feedAt + radial(i * kTwoPi / 72) * r + Z * z);
            paint.pipe(ring, tube, 12);
        };
        for (float z : {.05f, .52f, 1.12f}) hoop(z, .0225f);
        for (int i = 0; i < 15; ++i) {
            Vec3 a = feedAt + radial(i * kTwoPi / 15) * r, b = feedAt + radial((i + .55f) * kTwoPi / 15) * r;
            paint.rod(a + Z * .52f, lerp(a, b, i % 2 ? .3f : .0f) + Z * 1.12f, .017f, 10);
            paint.rod(a + Z * .05f, a + Z * .52f, .017f, 10);
        }
        std::vector<Vec3> skirt;
        for (int i = 0; i <= 60; ++i) skirt.push_back(feedAt + radial(i * kTwoPi / 60) * (r - .02f));
        paint.sheet(skirt, .07f, .5f);
        // What remains of a round bale, pulled apart and trodden around the ring.
        Prototype hay;
        hay.name = "Feeder hay";
        hay.meshes.resize(1);
        hay.curves.resize(1);
        auto& core = hay.meshes[0];
        core.default_part = feedPart;
        auto bulk = out.custom_materials.get(hayMat);
        bulk.name = "feeder_hay_mat";
        bulk.mat_class = MaterialClass::OpaqueDielectric;
        bulk.transmittance = Spectrum12(0.f);
        bulk.micro_detail = D::ForestDuff;
        bulk.reflectance = Spectrum12::from_rgb_and_nir({.17f, .134f, .058f}, .33f);
        core.default_material = out.custom_materials.register_material(bulk);
        Vec3 off = Rng(seed.child("hay")).unit_sphere() * 30;
        auto height = [&](Vec3 q) {
            float d = length(q);
            return .78f * smoothstep(1.12f, .1f, d + .36f * fbm(off + q * 1.7f, 3)) + .09f * fbm(off + q * 7, 3) + .12f;
        };
        patch(core, 80, 30, [&](float u, float v) {
            Vec3 q = radial(u * kTwoPi) * (v * 1.09f);
            return feedAt + q + Z * height(q);
        });
        auto& c = hay.curves[0];
        c.material = hayMat;
        c.part = feedPart;
        for (int i = 0; i < 6800; ++i) {
            Rng q(seed.child("straw", i));
            float a = q.uniform() * kTwoPi, u = q.uniform();
            bool spilt = i % 4 == 0;
            float d = spilt ? 1.2f + .85f * u * u : 1.08f * std::sqrt(u), yaw = q.uniform() * kTwoPi, l = q.range(.05f, .17f);
            Vec3 at = radial(a) * d, dir = radial(yaw) * l + Z * (q.range(-.35f, .55f) * l * (spilt ? .25f : 1));
            Vec3 o = feedAt + at + Z * (spilt ? .022f : height(at) + .004f);
            float w = q.range(.0009f, .0021f);
            c.add_strand({o - dir * .5f, o + Z * (.12f * l), o + dir * .5f}, {w, w, w * .4f}, q.range(-.9f, .8f));
        }
        commit(std::move(hay));
    }

    // Powder-dry, hoof-pocked ground. It dives below grade along a ragged margin.
    void pad() {
        Prototype p;
        p.name = "Trampled earth";
        p.meshes.resize(1);
        auto& m = p.meshes[0];
        m.default_material = dirt;
        m.default_part = padPart;
        Vec3 off = Rng(seed.child("dust")).unit_sphere() * 40;
        auto race = alley(0);
        constexpr float hx = 7.7f, hy = 5.75f;
        patch(m, 250, 190, [&](float u, float v) {
            Vec3 q{lerpf(-hx, hx, u), lerpf(-hy, hy, v), 0};
            float px = std::abs(q.x + .1f) / 7.1f, py = std::abs(q.y) / 5.15f;
            float rim = std::pow(std::pow(px, 7.f) + std::pow(py, 7.f), 1 / 7.f) + .06f * fbm(off + q * .55f, 4) + .02f * gradient_noise(off + q * 3.1f);
            float inside = smoothstep(1.02f, .93f, rim);
            Vec2 hoof = worley_noise(off + q * 6.2f), old = worley_noise(off * 2 + q * 3.7f);
            float pocks = smoothstep(.34f, .12f, hoof.x) + .8f * smoothstep(.36f, .1f, old.x), broad = fbm(off + q * .5f, 3);
            float grit = fbm(off + q * 5, 3);
            float z = lerpf(-.09f, .016f + .02f * broad - .017f * pocks + .012f * grit, inside);
            m.vertex_albedo.emplace_back();
            // Cattle pack the race and the ground around water and feed darker.
            float path = 9;
            for (Vec3 s : race) path = std::min(path, length(s - q));
            float wet = smoothstep(2.3f, 1.05f, length(q - tankAt) + .9f * broad), fed = smoothstep(3.3f, 1.5f, length(q - feedAt) + 1.1f * broad);
            float worn = smoothstep(.55f, .15f, path), swept = smoothstep(.2f, 0, std::abs(length(q - Vec3{x0, yOpen, 0}) - 2.6f)) * (q.x > x0 && q.y < yOpen + .4f);
            Vec3 c = Vec3{.215f, .164f, .112f} * (1 + .3f * broad + .35f * grit - .3f * pocks + .12f * swept);
            float tone = saturate(.9f * fed + .55f * worn + wet + .25f * pocks + .8f * smoothstep(.12f, .42f, fbm(off * 3 + q * .9f, 3)));
            c = lerp(c, Vec3{.05f, .036f, .023f} * (1 + .3f * grit), tone);
            c = lerp(Vec3{.094f, .064f, .038f}, c, smoothstep(1.0f, .86f, rim));
            m.vertex_albedo.back() = {c, .06f + luminance(c) * 1.25f};
            return q + Z * z;
        });
        for (auto& f : feet) {
            float key = value_noise(f * 5 + off);
            Mesh collar;
            collar.default_material = concrete;
            collar.default_part = footPart;
            patch(collar, 26, 8, [&](float u, float v) {
                float rr = .055f + .078f * std::min(1.f, v * 1.35f) * (1 + .13f * gradient_noise(off + radial(u * kTwoPi) * 1.4f + f));
                return f + radial(u * kTwoPi) * rr + Z * (v < .75f ? .026f + .018f * key - .010f * v : .02f - .5f * (v - .75f));
            }, true);
            geom_ops::compute_normals(collar);
            for (Vec3 q : collar.positions) collar.vertex_albedo.emplace_back(Vec3{.2f, .178f, .144f} * (1 + .3f * gradient_noise(q * 30)), .23f);
            if (key > .3f && f.x > -4.2f) geom_ops::append_mesh(m, collar);
        }
        commit(std::move(p));

        Prototype pat;
        pat.name = "Dung pat";
        pat.meshes.resize(1);
        auto& d = pat.meshes[0];
        d.default_material = dung;
        d.default_part = padPart;
        patch(d, 40, 12, [&](float u, float v) {
            float a = u * kTwoPi, r = .13f * v * (1 + .16f * std::sin(3 * a + 1) + .07f * std::sin(7 * a));
            float fold = .006f * std::sin(v * 17 + .8f * std::sin(a * 2));
            return radial(a) * r + Z * (.034f * (1 - v * v * v) + fold * (1 - v) - .006f);
        });
        geom_ops::compute_normals(d);
        geom_ops::ensure_attrs(d);
        trim(d);
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(pat));
        for (int i = 0; i < 38; ++i) {
            Rng r(seed.child("pat", i));
            float x = r.range(x0 + .35f, x1 - .35f), y = r.range(yb + .35f, yf - .35f), yaw = r.uniform() * kTwoPi, s = r.range(.55f, 1.2f);
            Vec3 at{x, y, .012f};
            if (length(at - tankAt) < 1.15f || length(at - feedAt) < 1.35f) continue;
            auto st = state();
            st.tint_scale = Vec3(r.range(.75f, 2.1f)); // fresh through sun-bleached
            g.add(Mat4::translation(at) * Mat4::rotation_z(yaw) * Mat4::scale({s, s * .87f, s}), st);
        }
        out.instances.push_back(std::move(g));
    }

    uint32_t bunch(Seed key, int blades, float radius, float tall_, float splay, float live, int culms) {
        Prototype p;
        p.name = "Grass crown";
        p.curves.resize(2);
        for (int j = 0; j < 2; ++j) {
            p.curves[j].material = j ? green : cured;
            p.curves[j].part = grassPart;
        }
        for (int i = 0; i < blades + culms; ++i) {
            Rng r(key.child("blade", i));
            bool culm = i >= blades;
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * radius, away = Vec3{d.x, d.y, 0} * .8f + radial(r.uniform() * kTwoPi) * .5f;
            float h = tall_ * r.range(.42f, 1.f) * (culm ? 1.5f : 1.f), arc = splay * r.range(.35f, 1.2f) * (culm ? .5f : 1.f);
            float w = culm ? .0008f : r.range(.0009f, .002f), tint = r.range(-.9f, .75f);
            auto& set = p.curves[!culm && r.chance(live)];
            Vec3 a = root + away * (h * arc * .18f) + Z * (h * .5f), b = root + away * (h * arc * .55f) + Z * (h * (.86f - .12f * arc));
            Vec3 c = root + away * (h * arc) + Z * (h * (1 - .42f * arc));
            set.add_strand({root - Z * .02f, a, b, c}, {w, w, w * .75f, .0001f}, tint);
            for (int k = 0; culm && k < 10; ++k) {
                Vec3 q = lerp(b, c, .15f + .085f * k), o = radial(k * 2.4f) * .012f + normalize(c - b) * .022f;
                set.add_strand({q, q + o * .6f, q + o}, {.0004f, .0018f, .0003f}, tint);
            }
        }
        return out.add_prototype(std::move(p));
    }

    void vegetation() {
        float spring = smoothstep(.12f, .27f, env.season) * smoothstep(.6f, .38f, env.season);
        float live = saturate(.2f + .65f * spring + .3f * smoothstep(.3f, .8f, env.moisture)), burn = smoothstep(.45f, .8f, env.burn_severity);
        std::array<InstanceGroup, 6> sets;
        for (int i = 0; i < 6; ++i) {
            bool sod = i > 2;
            sets[i].prototype_index = bunch(seed.child("bunch", i), sod ? 150 : 180 + 30 * i, sod ? .17f : .06f + .012f * i,
                                            sod ? .08f + .02f * (i - 3) : .24f + .06f * i, sod ? .9f : .64f, live, sod ? 0 : 6);
        }
        Vec3 off = Rng(seed.child("cover")).unit_sphere() * 25;
        auto sow = [&](int kind, Vec3 p, Rng& r, float size) {
            float yaw = r.uniform() * kTwoPi, grow = size * r.range(.7f, 1.2f), tone = r.range(.74f, 1.14f);
            auto s = state(.7f);
            s.weathering = 0;
            s.tint_scale = {tone, tone * r.range(.95f, 1.03f), tone * r.range(.85f, 1.05f)};
            sets[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::scale(grow * (1 - .6f * burn)), s);
        };
        // Growth survives only outside the rails and in the lee of the chute.
        for (int i = 0; i < 2600; ++i) {
            Rng r(seed.child("fringe", i));
            float x = r.range(-7.4f, 7.4f), y = r.range(-5.5f, 5.5f), pick = r.uniform();
            Vec3 q{x, y, -.004f};
            float rim = std::max(std::abs(x) / 7.0f, std::abs(y) / 5.05f) + .07f * gradient_noise(off + q * .6f);
            float gate = smoothstep(2.4f, 1.2f, length(q - Vec3{3.1f, 5.3f, 0})) + smoothstep(1.6f, .8f, length(q - Vec3{rampX, 5.4f, 0}));
            if (pick > smoothstep(.93f, 1.04f, rim) * (.62f + 1.1f * gradient_noise(off + q * .9f)) - gate) continue;
            sow(pick < .1f ? r.range_int(0, 2) : r.range_int(3, 5), q, r, 1);
        }
        for (size_t i = 0; i < feet.size() * 3; ++i) {
            Rng r(seed.child("foot", i));
            Vec3 f = feet[i / 3], away = normalize(Vec3{f.x > 0 ? 1.f : -.6f, f.y * .4f, 0});
            bool boundary = f.x > 6.5f || std::abs(f.y) > 4.4f || f.x < -4.5f;
            float a = r.range(-1.3f, 1.3f), d = r.range(.1f, .24f);
            if (!boundary || r.chance(.25f)) continue;
            if (std::abs(f.y) > 4.4f && f.x > x0) away = {0, std::copysign(1.f, f.y), 0};
            Vec3 side = cross(Z, away);
            sow(r.range_int(0, 2), f + (away * std::cos(a) + side * std::sin(a)) * d, r, .8f);
        }
        // Weeds colonize the untrodden pocket inside the curve of the race.
        for (int i = 0; i < 190; ++i) {
            Rng r(seed.child("pocket", i));
            float x = r.range(-4.4f, -.1f), y = r.range(-2.6f, 4.3f), pick = r.uniform();
            Vec3 q{x, y, -.002f};
            if (x < -2.6f && y < -1.1f && length(q - Vec3{-2.6f, -1.1f, 0}) > 1.85f) continue;
            if (y < -2.2f + .3f * (x + 2) || pick > .55f + .9f * gradient_noise(off + q * .8f)) continue;
            sow(r.chance(.3f) ? r.range_int(0, 2) : r.range_int(3, 5), q, r, .95f);
        }
        for (auto& g : sets)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        Vec3 a{x0, yf, 0}, b{x1, yf, 0}, c{x1, yb, 0}, d{x0, yb, 0}, e{x0, yOpen, 0}, g0{1.35f, yf, 0}, g1{5.0f, yf, 0};
        run(a, g0);
        run(g1, b, true, false);
        run(b, c, true, false);
        run(c, d);
        run(a, e, false, true);
        run(d, {-.9f, -3.5f - halfAlley, 0}, false, false);
        run(e, {-.9f, -3.5f + halfAlley, 0}, false, false);
        gate(g0, -.42f, 3.45f, 0);
        gate(e, -kHalfPi + .78f, 2.55f, .98f);
        chute();
        ramp();
        tank();
        feeder();
        Prototype steel;
        steel.name = "Pipe pen, gates and race";
        steel.meshes.push_back(std::move(pen.mesh));
        steel.meshes.push_back(std::move(paint.mesh));
        commit(std::move(steel));
        pad();
        vegetation();

        CutoutVolume grade;
        grade.half_extents = {7.1f, 5.1f, 1};
        grade.blend_width = 4;
        out.cutouts.push_back(grade);
        auto& h = out.terrain_hint;
        h.patch_radius = 32;
        h.slope_deg = .8f;
        h.relief_amplitude = .3f;
        h.ground_material = h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 11;
        h.grass_density = 3;
        h.preferred_camera_dist = 23;
        h.preferred_target_z = 1.1f;
        geom_ops::populate_surface_attrs(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 1650 + 1180 + 640; // pipework, ramp timber, filled tank less overburden
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "livestock_corral_chute";
    out.category = "structure.agricultural";
    Corral(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("livestock_corral_chute", "structure.agricultural",
                    "Tubular steel cattle pen with crowd gate, curved squeeze alley and cleated timber loading ramp",
                    generate_asset)
