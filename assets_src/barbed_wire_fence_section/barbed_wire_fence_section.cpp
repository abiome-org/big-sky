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
    m.weathering_tint = rgb * .5f + Vec3{.03f, .024f, .016f};
    if (m.mat_class == MaterialClass::ThinFoliage) {
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .55f, nir * .62f);
        m.coat_weight = .03f; // cured range forage has lost its waxy cuticle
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

CurveSet wireSet(const char* name, M mat, PartId part) {
    CurveSet c;
    c.name = name;
    c.type = CurveSet::CurveType::RoundBSpline;
    c.material = mat;
    c.part = part;
    return c;
}

// Peeled cedar pole. Silvered fibre, drying checks and limb knots are baked per
// vertex because the shader's wood figure always runs along world Z.
struct Cedar {
    Mesh& mesh;
    PartId part;
    M mat;
    float grey;

    void pole(Vec3 a, Vec3 b, float ra, float rb, float crook, Seed key, int around = 88, float pitch = .013f) const {
        constexpr Vec3 heart{.205f, .122f, .068f}, silver{.236f, .213f, .18f};
        Rng r(key);
        Vec3 off = r.unit_sphere() * 40;
        float tone = r.normal(0, .09f), twist = r.range(-.22f, .22f), phase = r.uniform() * kTwoPi;
        float bend = r.uniform() * kTwoPi, len = length(b - a);
        auto f = Basis::from_normal(b - a);
        struct Knot {
            float z, angle, size;
        };
        struct Check {
            float angle, from, to, depth;
        };
        std::vector<Knot> knots;
        for (float z = r.range(.05f, .25f); z < len; z += r.range(.10f, .34f)) {
            float angle = r.uniform() * kTwoPi, size = r.range(.008f, .019f);
            knots.push_back({z, angle, size});
        }
        std::vector<Check> checks;
        for (int i = 0; i < 6; ++i) {
            float angle = i * 1.047f + r.range(-.35f, .35f), mid = r.range(.2f, 1.05f) * len;
            float half = r.range(.16f, .52f) * len, depth = r.range(.007f, .017f);
            checks.push_back({angle, mid - half, mid + half, depth});
        }
        auto centre = [&](float z) {
            float t = z / len;
            float u = crook * std::sin(kPi * t), v = .45f * crook * std::sin(2.6f * kPi * t + phase) * std::sin(kPi * t);
            Vec3 side = radial(bend) * u + radial(bend + 1.4f) * v;
            return a + f.to_world(side + Z * z);
        };
        auto crack = [&](float angle, float z, float rad) {
            float cut = 0;
            for (auto& c : checks) {
                float open = smoothstep(c.from, c.from + .14f, z) * smoothstep(c.to, c.to - .14f, z);
                if (open <= 0) continue;
                float line = c.angle + twist * z + .05f * gradient_noise(off + Z * (z * 7 + c.angle * 9));
                float d = std::abs(std::remainder(angle - line, kTwoPi)) * rad;
                cut = std::max(cut, open * c.depth * smoothstep(.0085f, .001f, d));
            }
            return cut;
        };
        Mesh m;
        m.default_material = mat;
        m.default_part = part;
        int rows = std::max(8, int(len / pitch));
        std::vector<Vec4> paint;
        auto shade = [&](Vec3 p, float gain, float mix, float cut) {
            // Soil water wicks up the lower quarter metre and stains it.
            float damp = smoothstep(.34f, .02f, p.z + .1f * gradient_noise(p * 9 + off));
            mix = saturate(mix - .35f * damp);
            gain *= (1 - .42f * damp) * (1 - .78f * saturate(cut / .009f));
            paint.emplace_back(lerp(heart, silver, mix) * std::max(.1f, gain + tone),
                               lerpf(.36f, .33f, mix) * std::max(.16f, gain));
        };
        for (int j = 0; j <= rows; ++j) {
            float z = len * j / rows, rad = lerpf(ra, rb, z / len);
            Vec3 c = centre(z);
            float swell = .05f * gradient_noise(off + Z * z * 2.3f);
            for (int i = 0; i < around; ++i) {
                float angle = kTwoPi * i / around;
                Vec3 ring = radial(angle + twist * z);
                float lobe = .055f * gradient_noise(off + ring * 1.3f + Z * z * .8f);
                float fibre = gradient_noise(off + ring * 9 + Z * z * 2.1f);
                float thread = gradient_noise(off * 2 + ring * 19 + Z * z * 5);
                float cloud = fbm(off + ring * 1.6f + Z * z * 2.6f, 3);
                float cut = crack(angle, z, rad), knob = 0, eye = 0;
                for (auto& k : knots) {
                    float dz = (z - k.z) / k.size;
                    if (std::abs(dz) > 3.4f) continue;
                    float da = std::remainder(angle - k.angle, kTwoPi) * rad / k.size;
                    float d = std::hypot(da, .62f * dz);
                    knob = std::max(knob, smoothstep(2.1f, .6f, d));
                    eye = std::max(eye, smoothstep(.95f, .55f, d));
                }
                float radius = rad * (1 + swell + lobe) + .0022f * fibre + .0011f * thread + .0065f * knob -
                               .003f * eye - cut;
                Vec3 p = c + f.to_world(radial(angle) * radius);
                m.positions.push_back(p);
                shade(p, 1 + .34f * fibre + .3f * thread + .3f * cloud - .52f * eye,
                      grey + .5f * cloud + .25f * fibre - .3f * eye, cut);
                if (!j) continue;
                uint32_t v = j * around + i, w = j * around + (i + 1) % around;
                m.indices.insert(m.indices.end(), {v - around, w - around, w, v - around, w, v});
            }
        }
        // Weathered saw cuts with proud latewood rings and radial splits.
        for (bool top : {false, true}) {
            constexpr int rings = 9;
            uint32_t base = m.positions.size(), rim = top ? rows * around : 0;
            Vec3 c = centre(top ? len : 0);
            float rad = top ? rb : ra;
            for (int k = 0; k <= rings; ++k)
                for (int i = 0; i < around; ++i) {
                    float s = 1 - float(k) / rings * .995f;
                    Vec3 e = m.positions[rim + i] - c;
                    float grit = gradient_noise(off + e * 130);
                    float ring = std::sin(s * rad * 1150 + 2 * gradient_noise(off + e * 22));
                    float cut = crack(kTwoPi * i / around, top ? len - .15f : .15f, rad * s) * smoothstep(0, .3f, s);
                    Vec3 p = c + e * s + f.normal * ((top ? 1.f : -1.f) * (.004f * (1 - s) + .0009f * ring * (k > 0)
                                                                         - 1.2f * cut * (k > 0)));
                    m.positions.push_back(p);
                    shade(p, .86f + .16f * ring + .3f * grit, grey + .2f * grit + .1f, cut);
                    if (!k) continue;
                    uint32_t v = base + k * around + i, w = base + k * around + (i + 1) % around;
                    if (top) m.indices.insert(m.indices.end(), {v - around, w - around, w, v - around, w, v});
                    else m.indices.insert(m.indices.end(), {v - around, w, w - around, v - around, v, w});
                }
        }
        geom_ops::compute_normals(m);
        m.vertex_albedo = std::move(paint);
        geom_ops::append_mesh(mesh, m);
    }
};

struct Support {
    Vec3 foot, lean;
    float r;
    bool wood;
    Vec3 at(float z) const { return foot + lean * z + Z * z; }
};

struct Fence {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float x0, x1, height;
    int strands;
    std::string scheme;
    PartId cedarPart, steelPart, wirePart, hardwarePart, soilPart, grassPart, weedPart;
    M cedar, enamel, wire, bright, soil, cured, green, forb, thistle, snow;
    std::vector<Support> posts;
    Support back;

    Fence(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : out(asset), seed(root), env(state) {
        float len = clampf(params.get_float("length", 16), 9, 48);
        height = clampf(params.get_float("height", 1.18f), .9f, 1.5f);
        strands = int(std::round(clampf(params.get_float("strands", 4), 2, 6)));
        scheme = params.get_string("post_color", "green");
        x0 = -len / 2;
        x1 = len / 2;
        cedarPart = out.register_part("Cedar brace assembly", "fence.post_wood");
        steelPart = out.register_part("Studded T-posts", "fence.post_steel");
        wirePart = out.register_part("Barbed wire", "fence.wire");
        hardwarePart = out.register_part("Clips, staples and stays", "fence.hardware");
        soilPart = out.register_part("Tamped earth and stock trail", "ground.soil");
        grassPart = out.register_part("Range bunchgrass", "vegetation.grass");
        weedPart = out.register_part("Fence-line weeds", "vegetation.forb");
        auto& lib = out.custom_materials;
        cedar = finish(lib, B::WeatheredTimber, "peeled_cedar", {.25f, .21f, .165f}, .33f, .88f, D::None);
        enamel = finish(lib, B::DefaultNeutral, "tpost_enamel", {.04f, .08f, .05f}, .14f, .58f, D::None);
        wire = finish(lib, B::RustedSteel, "aged_fence_wire",
                      lerp({.34f, .345f, .34f}, {.112f, .072f, .047f}, saturate(env.age * .55f + env.weathering * .35f)),
                      .21f, .72f, D::None);
        bright = finish(lib, B::GalvanizedSteel, "fence_clip_zinc", {.36f, .365f, .36f}, .27f, .46f, D::None);
        soil = finish(lib, B::SierraSoil, "stock_trail_dust", {.118f, .083f, .052f}, .178f, .94f, D::SoilGravel);
        cured = finish(lib, B::DryGrass, "cured_bunchgrass", {.262f, .196f, .098f}, .39f, .68f, D::FoliageNeedle);
        green = finish(lib, B::LiveGrass, "range_grass_green", {.088f, .112f, .042f}, .44f, .5f, D::FoliageNeedle);
        forb = finish(lib, B::LiveGrass, "fenceline_forb", {.096f, .108f, .062f}, .42f, .6f, D::FoliageNeedle);
        thistle = finish(lib, B::DryGrass, "tumbleweed_stem", {.205f, .142f, .078f}, .31f, .8f, D::None);
    }

    // One instance carries wetness, scorch and snow for everything it holds.
    void commit(Prototype p, const Mat4& xf = {}) {
        for (auto& m : p.meshes) {
            if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
            geom_ops::ensure_attrs(m);
            trim(m);
        }
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        InstanceState s;
        s.weathering = .3f * env.weathering;
        s.moisture = smoothstep(.35f, 1, env.moisture);
        s.scorch = env.burn_severity;
        s.snow = env.snow_load;
        g.add(xf, s);
        out.instances.push_back(std::move(g));
    }

    void layout() {
        Rng r(seed.child("layout"));
        float corner = x0 + .22f, lean = .012f + .12f * env.wind_damage;
        auto wood = [&](float x, float y, float rad) {
            float a = r.normal(0, lean * .7f), b = r.normal(0, lean * .7f);
            return Support{{x, y, 0}, {a, b, 0}, rad, true};
        };
        posts.push_back(wood(corner, -.104f, .102f));
        posts.push_back(wood(corner + 2.42f, -.086f, .083f));
        posts.push_back(wood(corner + 4.80f, -.084f, .081f));
        float start = corner + 4.8f;
        int n = std::max(2, int(std::ceil((x1 - .1f - start) / 2.85f)));
        for (int i = 1; i <= n; ++i) {
            float x = lerpf(start, x1 - .1f, float(i) / n) + (i < n ? r.range(-.1f, .1f) : 0.f);
            float a = r.normal(0, lean * 1.5f), b = r.normal(0, lean * 1.7f);
            posts.push_back({{x, -.0045f, 0}, {a, b, 0}, .018f, false});
        }
        back = {{corner - .015f, -2.5f, 0}, {r.normal(0, lean), 0, 0}, .085f, true};
    }

    float level(int k) const { return height * (.335f + .665f * (strands == 1 ? 1.f : float(k) / (strands - 1))); }

    void braces() {
        Prototype p;
        p.name = "Cedar corner H-brace";
        p.meshes.resize(1);
        auto& m = p.meshes[0];
        m.default_part = cedarPart;
        m.default_material = cedar;
        Cedar c{m, cedarPart, cedar, .34f + .55f * env.weathering};
        Rng r(seed.child("cedar"));
        float tops[3];
        for (int i = 0; i < 3; ++i) {
            tops[i] = height + r.range(.22f, .36f) + (i == 0 ? .07f : 0);
            auto& s = posts[i];
            c.pole(s.at(-.55f), s.at(tops[i]), s.r * 1.07f, s.r * .95f, .011f, seed.child("post", i));
        }
        c.pole(back.at(-.55f), back.at(height + .27f), back.r * 1.07f, back.r * .94f, .012f, seed.child("post", 9));
        auto twine = wireSet("Twitched brace wire", wire, wirePart);
        auto strut = [&](const Support& a, const Support& b, int id) {
            float z = height * .84f;
            Vec3 pa = a.at(z), pb = b.at(z + r.range(-.035f, .035f)), d = normalize(pb - pa);
            // The strut is let into a shallow notch in each post.
            c.pole(pa + d * (a.r * .78f), pb - d * (b.r * .78f), .058f, .049f, .016f, seed.child("strut", id), 68, .02f);
            // The diagonal runs from the foot of the anchor to the head of the brace post.
            Vec3 side = normalize(cross(Z, d));
            Vec3 lo = a.at(.13f), hi = b.at(z + .09f), axis = normalize(hi - lo);
            Vec3 u = normalize(cross(axis, side));
            int n = 210;
            for (int w = 0; w < 2; ++w) {
                std::vector<Vec3> path;
                for (int i = 0; i <= n; ++i) {
                    float t = float(i) / n;
                    // Two loops hug the posts and are wrung tight around the twitch stick.
                    float edge = std::min(t, 1 - t);
                    float spread = lerpf(.0035f, t < .5f ? a.r + .003f : b.r + .003f, smoothstep(.2f, 0, edge));
                    float turn = kPi * w + 21 * kPi * smoothstep(.14f, .86f, t);
                    float in = smoothstep(.2f, .1f, edge);
                    Vec3 o = lerp(side * std::cos(turn) + u * std::sin(turn), side * (w ? -1.f : 1.f), in);
                    path.push_back(lerp(lo, hi, t) + o * spread);
                }
                twine.add_strand(path, std::vector<float>(path.size(), .0019f));
            }
            for (auto [s, q, dir] : {std::tuple{&a, lo, -1.f}, std::tuple{&b, hi, 1.f}})
                for (int w = 0; w < 2; ++w) {
                    std::vector<Vec3> loop;
                    for (int i = 0; i <= 14; ++i) {
                        float t = kPi * (i / 14.f - .5f);
                        loop.push_back(q + (d * (dir * std::cos(t)) + side * std::sin(t)) * (s->r + .004f) + Z * (.007f * w));
                    }
                    twine.add_strand(loop, std::vector<float>(loop.size(), .0019f));
                }
            Vec3 mid = lerp(lo, hi, .49f);
            c.pole(mid - side * .05f - u * .19f, mid + side * .03f + u * .2f, .012f, .010f, .004f,
                   seed.child("twitch", id), 26, .012f);
        };
        strut(posts[0], posts[1], 0);
        strut(posts[1], posts[2], 1);
        strut(posts[0], back, 2);
        p.curves.push_back(std::move(twine));
        commit(std::move(p));
    }

    // Hot-rolled tee section with a row of studs, painted, scratched and rusting.
    void teePost(Mesh& dst, const Support& s, int id) {
        Rng r(seed.child("tee", id));
        Vec3 off = r.unit_sphere() * 50;
        float rusty = saturate(.18f + .55f * env.weathering * (scheme == "rust" ? 2.2f : r.range(.35f, 1.25f)));
        float top = height + r.range(.13f, .2f), yaw = r.normal(0, .05f);
        constexpr float w = .0178f, t = .0042f, web = .0024f, deep = .036f, e = .0012f;
        const std::array<Vec2, 12> section{{{w, -t + e}, {w, -e}, {w - e, 0}, {-w + e, 0}, {-w, -e}, {-w, -t + e},
                                            {-w + e, -t}, {-web, -t - e}, {-web, -deep}, {web, -deep}, {web, -t - e},
                                            {w - e, -t}}};
        Mat4 turn = Mat4::rotation_z(yaw);
        Mesh m;
        auto place = [&](Vec3 q) { return s.at(q.z) + turn.transform_vector({q.x, q.y, 0}); };
        int rows = 74;
        for (size_t i = 0; i < section.size(); ++i) {
            Vec2 a = section[i], b = section[(i + 1) % section.size()];
            patch(m, 2, rows, [&](float u, float v) {
                Vec2 q = a + (b - a) * u;
                return place({q.x, q.y, lerpf(-.45f, top, v)});
            });
        }
        for (float q : {-1.f, 1.f})
            patch(m, 2, 1, [&](float u, float v) {
                return place({q * lerpf(web, w, u), -t * v, top}); }, q > 0);
        patch(m, 1, 1, [&](float u, float v) { return place({lerpf(-web, web, u), lerpf(-deep, 0, v), top}); });
        Mesh studs;
        for (float z = .05f; z < top - .03f; z += .054f) {
            auto stud = geom_ops::make_beveled_box({.0068f, .0036f, .0048f}, .0022f, enamel, steelPart);
            geom_ops::append_mesh(studs, stud, Mat4::translation(s.at(z)) * turn * Mat4::translation({0, .003f, 0}));
        }
        geom_ops::compute_normals(m);
        m.default_material = enamel;
        m.default_part = steelPart;
        geom_ops::append_mesh(m, studs);
        Vec3 paint = scheme == "red" ? Vec3{.15f, .032f, .022f} : Vec3{.036f, .079f, .046f};
        paint = lerp(paint, Vec3{.082f, .104f, .08f}, .5f * env.weathering); // chalked by sun
        for (Vec3 p : m.positions) {
            float z = p.z, noise = fbm(off + p * Vec3{60, 60, 13}, 3), fine = gradient_noise(off + p * 160);
            float edge = smoothstep(.45f, 0, z) * .5f + .35f * smoothstep(.012f, .018f, std::abs(p.x - s.at(z).x));
            float rust = smoothstep(.5f, .74f, rusty + .75f * noise + .16f * fine + edge * (.35f + env.weathering));
            float cap = smoothstep(top - .125f, top - .121f, z + .004f * fine);
            Vec3 c = lerp(paint * (1 + .25f * fine + .3f * noise), Vec3{.6f, .595f, .55f} * (1 + .12f * noise), cap);
            Vec3 ox = lerp({.155f, .058f, .023f}, {.082f, .034f, .018f}, saturate(.5f + noise + fine));
            c = lerp(c, ox, rust * (1 - .55f * cap));
            c = lerp(c, {.13f, .098f, .066f}, .7f * smoothstep(.12f, .0f, z + .05f * noise));
            m.vertex_albedo.emplace_back(c, lerpf(lerpf(.16f, .56f, cap), .18f, rust));
        }
        geom_ops::append_mesh(dst, m);
    }

    void steel() {
        Prototype p;
        p.name = "Studded T-posts";
        p.meshes.resize(1);
        p.meshes[0].default_material = enamel;
        p.meshes[0].default_part = steelPart;
        for (size_t i = 3; i < posts.size(); ++i) teePost(p.meshes[0], posts[i], i);
        commit(std::move(p));
    }

    // Reverse-twist double strand, with the four-point barbs instanced along it.
    void wires() {
        Prototype barb;
        barb.name = "Four-point barb";
        auto spikes = wireSet("Barb", wire, wirePart);
        for (int k = 0; k < 2; ++k) {
            std::vector<Vec3> path;
            float side = k ? -1.f : 1.f;
            auto point = [&](float a, float rad, float z) { return radial(a) * rad + Z * z; };
            float first = k * 1.9f;
            path.push_back(point(first - .4f, .0155f, side * .004f));
            path.push_back(point(first - .15f, .008f, side * .0035f));
            for (int i = 0; i <= 9; ++i) path.push_back(point(first + i * .82f, .0037f, side * (.003f - .0009f * i * .6f)));
            path.push_back(point(first + 7.8f, .008f, -side * .003f));
            path.push_back(point(first + 8.1f, .0155f, -side * .004f));
            std::vector<float> rad(path.size(), .00105f);
            rad.front() = rad.back() = .0003f;
            spikes.add_strand(path, rad);
        }
        barb.curves.push_back(std::move(spikes));
        InstanceGroup barbs;
        barbs.prototype_index = out.add_prototype(std::move(barb));

        Prototype p;
        p.name = "Taut barbed wire and hardware";
        auto cable = wireSet("Double-twist strands", wire, wirePart);
        auto hard = wireSet("Staples, clips and stays", bright, hardwarePart);
        Rng r(seed.child("wire"));
        const auto& corner = posts[0];
        std::vector<std::vector<Vec3>> runs(strands);
        for (int k = 0; k < strands; ++k) {
            float h = level(k);
            std::vector<Vec3> path;
            auto wrap = [&](const Support& s, float from, float to, float gap, float climb) {
                int n = std::max(3, int(std::abs(to - from) * 7));
                for (int i = 0; i <= n; ++i) {
                    float t = float(i) / n;
                    path.push_back(s.at(h + climb * t) + radial(lerpf(from, to, t)) * (s.r * 1.03f + gap));
                }
            };
            auto span = [&](Vec3 a, Vec3 b, float sag) {
                int n = std::max(8, int(length(b - a) / .05f));
                for (int i = 1; i < n; ++i) {
                    float t = float(i) / n;
                    path.push_back(lerp(a, b, t) - Z * (4 * sag * t * (1 - t)));
                }
            };
            auto slack = [&](float len) {
                return len * len * (.0011f + .0035f * env.weathering * r.uniform() + .012f * env.wind_damage);
            };
            // Tied off on the return post, then around the outside of the corner.
            wrap(back, -4.6f, kPi, .004f, .018f);
            Vec3 a = path.back(), b = corner.at(h) - X * (corner.r * 1.03f + .004f);
            span(a, b, slack(1.2f));
            wrap(corner, kPi, kHalfPi, .004f, 0);
            for (size_t i = 1; i < posts.size(); ++i) {
                auto& s = posts[i];
                Vec3 q = s.at(h) + Y * (s.wood ? s.r * 1.03f + .004f : .0075f);
                float jog = s.wood ? 0 : r.range(-.012f, .012f);
                a = path.back();
                q.z += jog;
                span(a, q, slack(length(q - a)));
                path.push_back(q);
                // Fence staples on timber, wrapped wire clips on steel.
                std::vector<Vec3> clip;
                if (s.wood) {
                    Vec3 u = normalize(X * .35f + Z);
                    clip = {q - u * .009f - Y * .02f, q - u * .009f, q - u * .005f + Y * .004f, q + u * .005f + Y * .004f,
                            q + u * .009f, q + u * .009f - Y * .02f};
                } else {
                    clip = {q + Vec3{-.034f, .004f, .006f}, q + Vec3{-.028f, -.004f, -.005f}, q + Vec3{-.021f, -.014f, 0},
                            q + Vec3{-.009f, -.036f, .002f}, q + Vec3{.006f, -.043f, .003f}, q + Vec3{.02f, -.017f, 0},
                            q + Vec3{.027f, -.004f, .006f}, q + Vec3{.035f, .004f, -.005f}, q + Vec3{.041f, -.002f, .003f}};
                }
                hard.add_strand(clip, std::vector<float>(clip.size(), .0018f), r.range(-.4f, .4f));
            }
            path.push_back(path.back() + X * .1f);
            runs[k] = path;
            // Resample at one eighth of the lay and wind both strands about the path.
            std::vector<float> arc{0};
            for (size_t i = 1; i < path.size(); ++i) arc.push_back(arc.back() + length(path[i] - path[i - 1]));
            std::array<std::vector<Vec3>, 2> strand;
            size_t seg = 0;
            float next = r.range(.03f, .1f);
            for (float d = 0; d < arc.back(); d += .0105f) {
                while (seg + 2 < arc.size() && arc[seg + 1] < d) ++seg;
                Vec3 t = path[seg + 1] - path[seg];
                Vec3 c = path[seg] + t * ((d - arc[seg]) / std::max(1e-6f, arc[seg + 1] - arc[seg]));
                auto f = Basis::from_normal(t);
                float turn = d * kTwoPi / .084f;
                for (int w = 0; w < 2; ++w) {
                    float o = turn + kPi * w;
                    strand[w].push_back(c + (f.tangent * std::cos(o) + f.bitangent * std::sin(o)) * .00145f);
                }
                if (d < next) continue;
                next += .125f + r.range(-.006f, .006f);
                float roll = r.uniform() * kTwoPi, grow = r.range(.92f, 1.12f);
                InstanceState state;
                state.tint_scale = Vec3(r.range(.7f, 1.25f));
                barbs.add(Mat4::from_basis(f.tangent, f.bitangent, f.normal, c) * Mat4::rotation_z(roll) *
                              Mat4::scale(grow), state);
            }
            for (auto& s : strand) cable.add_strand(s, std::vector<float>(s.size(), .00142f), r.range(-.5f, .3f));
        }
        // Twisted droppers hold the wire spacing between steel posts.
        for (size_t i = 3; i < posts.size(); ++i) {
            float x = lerpf(posts[i - 1].foot.x, posts[i].foot.x, .5f) + r.range(-.12f, .12f), tip = r.range(-.02f, .02f);
            auto on = [&](int k) {
                auto& path = runs[k];
                auto it = std::find_if(path.begin(), path.end(), [&](Vec3 q) { return q.x > x && q.y > -.05f; });
                return it == path.end() ? path.back() : *it;
            };
            Vec3 lo = on(0) - Z * .09f, hi = on(strands - 1) + Z * .08f + X * tip;
            for (int w = 0; w < 2; ++w) {
                std::vector<Vec3> path;
                for (int j = 0; j <= 110; ++j) {
                    float t = j / 110.f;
                    int k = std::clamp(int((lerpf(lo.z, hi.z, t) - level(0)) / (level(1) - level(0)) + .5f), 0, strands - 1);
                    Vec3 c = lerp(lo, hi, t);
                    c.y = on(k).y;
                    path.push_back(c + radial(t * 46 + kPi * w) * .0042f);
                }
                hard.add_strand(path, std::vector<float>(path.size(), .0017f));
            }
        }
        p.curves.push_back(std::move(cable));
        p.curves.push_back(std::move(hard));
        commit(std::move(p));
        out.instances.push_back(std::move(barbs));
    }

    // Tamped soil around each post, and the bare trail cattle wear along a fence.
    void ground() {
        Prototype p;
        p.name = "Tamped earth";
        p.meshes.resize(1);
        auto& m = p.meshes[0];
        m.default_material = soil;
        m.default_part = soilPart;
        Vec3 off = Rng(seed.child("soil")).unit_sphere() * 30;
        float half = (x1 - x0) / 2;
        patch(m, int(half * 26), 30, [&](float u, float v) {
            float x = lerpf(x0, x1, u), y = lerpf(.45f, 1.5f, v);
            float line = .98f + .16f * gradient_noise({x * .33f + off.x, off.y, 0});
            float d = std::abs(y - line) / (.24f + .1f * gradient_noise({x * .9f, off.z, 2}));
            float grit = fbm(off + Vec3{x, y, 0} * 6, 4);
            float end = smoothstep(half, half - .7f, std::abs(x));
            float z = .024f * end * (1.05f - d * d) + .03f * grit - .011f;
            return Vec3{x, y, std::max(-.05f, z)};
        });
        auto mound = [&](const Support& s) {
            float rad = s.r + (s.wood ? .24f : .13f), rise = s.wood ? .046f : .024f;
            patch(m, 44, 14, [&](float u, float v) {
                Vec3 q = radial(u * kTwoPi) * (rad * v);
                float grit = fbm(off + (s.foot + q) * 9, 4);
                return s.foot + q + Z * (rise * (1 - v * v * 1.25f) + .035f * grit * (1 - .4f * v) * smoothstep(0, .25f, v));
            });
        };
        for (auto& s : posts) mound(s);
        mound(back);
        commit(std::move(p));
    }

    uint32_t bunch(Seed key, int blades, float radius, float tall, float splay, float live, int culms) {
        Prototype p;
        p.name = "Bunchgrass crown";
        p.curves.resize(2);
        for (int j = 0; j < 2; ++j) {
            p.curves[j].material = j ? green : cured;
            p.curves[j].part = grassPart;
        }
        for (int i = 0; i < blades + culms; ++i) {
            Rng r(key.child("blade", i));
            bool culm = i >= blades;
            Vec2 d = r.disk();
            Vec3 root = Vec3{d.x, d.y, 0} * radius, away = Vec3{d.x, d.y, 0} * .8f + radial(r.uniform() * kTwoPi) * .45f;
            float h = tall * r.range(.42f, 1.f) * (culm ? 1.45f : 1.f), arc = splay * r.range(.35f, 1.15f) * (culm ? .5f : 1.f);
            float w = culm ? .0008f : r.range(.0008f, .0018f), tint = r.range(-.9f, .75f);
            away += X * .1f;
            auto& set = p.curves[!culm && r.chance(live)];
            Vec3 a = root + away * (h * arc * .18f) + Z * (h * .5f);
            Vec3 b = root + away * (h * arc * .55f) + Z * (h * (.86f - .12f * arc));
            Vec3 c = root + away * (h * arc) + Z * (h * (1 - .42f * arc));
            set.add_strand({root - Z * .02f, a, b, c}, {w, w, w * .75f, .0001f}, tint);
            if (!culm) continue;
            for (int k = 0; k < 11; ++k) {
                Vec3 q = lerp(b, c, .2f + .075f * k);
                Vec3 o = radial(k * 2.4f) * .014f + normalize(c - b) * .024f;
                set.add_strand({q, q + o * .6f, q + o}, {.0004f, .0019f, .0003f}, tint);
            }
        }
        return out.add_prototype(std::move(p));
    }

    // Upright mustard or kochia stalk: ribbed stem, ascending branches, small leaves.
    uint32_t weed(Seed key, float tall, float live) {
        Prototype p;
        p.name = "Fence-line forb";
        p.curves.resize(2);
        p.curves[0].type = CurveSet::CurveType::RoundBSpline;
        p.curves[0].material = thistle;
        p.curves[1].material = live > .5f ? forb : cured;
        for (auto& c : p.curves) c.part = weedPart;
        Rng r(key);
        for (int s = 0; s < 3; ++s) {
            float h = tall * r.range(.62f, 1.f), a = r.uniform() * kTwoPi, tip = r.range(.08f, .22f);
            Vec3 dir = radial(a) * tip;
            auto stem = [&](float t) { return radial(a) * .02f + dir * (h * t * t) + Z * (h * t - .02f); };
            p.curves[0].add_strand({stem(0), stem(.35f), stem(.7f), stem(1)}, {.0034f, .0028f, .0018f, .0007f});
            for (int i = 0; i < 17; ++i) {
                float t = .14f + .05f * i, len = h * (.36f * (1.1f - t)) * r.range(.7f, 1.2f), b = i * 2.4f + a;
                Vec3 q = stem(t), e = q + (radial(b) * .75f + Z * .7f) * len;
                p.curves[0].add_strand({q, lerp(q, e, .5f) + radial(b) * (len * .08f), e}, {.0014f, .001f, .0004f});
                for (int k = 0; k < 8; ++k) {
                    Vec3 o = lerp(q, e, .15f + .11f * k);
                    float bearing = b + (k % 2 ? 1.1f : -1.1f) + r.range(-.4f, .4f), l = r.range(.014f, .034f);
                    Vec3 v = radial(bearing) * l + Z * (l * .35f);
                    p.curves[1].add_strand({o, o + v * .5f + Z * .002f, o + v}, {.0009f, .0032f, .0004f}, r.range(-.8f, .8f));
                }
            }
        }
        return out.add_prototype(std::move(p));
    }

    uint32_t tumbleweed(Seed key) {
        Prototype p;
        p.name = "Tumbleweed";
        p.curves.push_back(wireSet("Russian thistle skeleton", thistle, weedPart));
        auto& c = p.curves[0];
        for (int i = 0; i < 34; ++i) {
            Rng r(key.child("rib", i));
            float y = 1 - (i + .5f) / 17, a = i * 2.39996f, s = std::sqrt(std::max(0.f, 1 - y * y));
            Vec3 d = normalize(Vec3{s * std::cos(a), s * std::sin(a), y + .1f}), swirl = normalize(cross(d, Z + X * .2f));
            auto rib = [&](float t) { return d * (t * r.range(.97f, 1.03f)) + swirl * (.34f * t * t); };
            Vec3 k[5];
            for (int j = 0; j < 5; ++j) k[j] = rib(j * .24f + .02f);
            c.add_strand({k[0], k[1], k[2], k[3], k[4]}, {.010f, .008f, .006f, .004f, .0015f}, r.range(-.6f, .6f));
            for (int j = 0; j < 12; ++j) {
                float t = .8f + .26f * j;
                int n = std::min(3, int(t));
                Vec3 q = lerp(k[n], k[n + 1], t - n), o = r.unit_sphere() * .55f + d * .45f + swirl * .2f;
                float len = r.range(.16f, .32f);
                Vec3 e = q + o * len, kink = r.unit_sphere() * .02f;
                float tint = r.range(-.7f, .7f);
                c.add_strand({q, lerp(q, e, .5f) + kink, e}, {.0035f, .0026f, .001f}, tint);
                for (int h = 0; h < 3; ++h) {
                    Vec3 v = lerp(q, e, .35f + .25f * h), g = v + (r.unit_sphere() + o * .5f) * .085f;
                    c.add_strand({v, lerp(v, g, .5f), g}, {.0019f, .0014f, .0007f}, r.range(-.7f, .7f));
                }
            }
        }
        return out.add_prototype(std::move(p));
    }

    void vegetation() {
        float spring = smoothstep(.12f, .27f, env.season) * smoothstep(.56f, .38f, env.season);
        float live = saturate(.13f + .7f * spring + .3f * smoothstep(.3f, .8f, env.moisture));
        float burn = smoothstep(.45f, .8f, env.burn_severity);
        std::array<InstanceGroup, 9> sets;
        for (int i = 0; i < 4; ++i)
            sets[i].prototype_index = bunch(seed.child("bunch", i), 170 + 25 * i, .05f + .012f * i, .27f + .06f * i,
                                            .62f, live, 5 + 3 * i);
        for (int i = 4; i < 7; ++i)
            sets[i].prototype_index = bunch(seed.child("turf", i), 130, .17f, .085f + .02f * (i - 4), .85f, live + .12f, 0);
        sets[7].prototype_index = weed(seed.child("weed", 0), .62f, live + .45f);
        sets[8].prototype_index = weed(seed.child("weed", 1), .5f, live + .2f);
        Vec3 off = Rng(seed.child("cover")).unit_sphere() * 25;
        auto sow = [&](int kind, Vec3 p, Rng& r, float size) {
            float yaw = r.uniform() * kTwoPi, grow = size * r.range(.72f, 1.22f), lean = r.range(-.09f, .09f);
            InstanceState s;
            float tone = r.range(.72f, 1.16f);
            s.tint_scale = {tone, tone * r.range(.94f, 1.03f), tone * r.range(.84f, 1.05f)};
            s.moisture = .5f * smoothstep(.4f, 1, env.moisture);
            s.scorch = env.burn_severity;
            s.snow = .7f * env.snow_load;
            sets[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean) *
                               Mat4::scale(grow * (1 - .65f * burn)), s);
        };
        float len = x1 - x0;
        // Grazing stops at the lowest wire, so the tallest growth hugs the line.
        for (int i = 0; i < int(len * 13); ++i) {
            Rng r(seed.child("clump", i));
            float x = r.range(x0 + .1f, x1 - .1f), y = r.normal(-.05f, .19f), pick = r.uniform();
            int kind = r.range_int(0, 3);
            if (pick > .58f + 1.1f * gradient_noise(off + X * x * .9f)) continue;
            if (pick > .5f && r.chance(.22f)) kind = r.range_int(7, 8);
            sow(kind, {x, clampf(y, -.62f, .55f), 0}, r, 1);
        }
        for (size_t i = 0; i < posts.size() * 6; ++i) {
            Rng r(seed.child("foot", i));
            auto& s = posts[i / 6];
            float a = r.uniform() * kTwoPi, gap = r.range(.05f, .15f);
            int kind = r.range_int(0, 3);
            sow(kind, s.foot + radial(a) * (s.r + gap), r, .95f);
        }
        for (int i = 0; i < int(len * 150); ++i) {
            Rng r(seed.child("sod", i));
            float x = r.range(x0, x1), y = r.range(-2.5f, 2.5f), pick = r.uniform();
            float trail = smoothstep(.34f, .14f, std::abs(y - .98f - .16f * gradient_noise({x * .33f, 1, 0})));
            float fade = smoothstep(2.2f, .3f, std::abs(y) + .5f * gradient_noise(off + X * x * .6f)) * smoothstep(0, .8f, std::min(x - x0, x1 - x) + .3f);
            if (pick > fade * (.84f - .8f * trail + 1.4f * gradient_noise(off + Vec3{x, y, 0} * .8f))) continue;
            sow(r.range_int(4, 6), {x, y, 0}, r, 1);
        }
        for (int i = 0; i < 9; ++i) {
            Rng r(seed.child("return", i));
            float y = r.range(-2.6f, -.4f), o = r.normal(0, .12f);
            sow(r.range_int(0, 3), {back.foot.x + o, y, 0}, r, 1);
        }
        for (auto& g : sets)
            if (g.count()) out.instances.push_back(std::move(g));
        // Tumbleweeds blow in and lodge against the wire.
        InstanceGroup blown;
        blown.prototype_index = tumbleweed(seed.child("thistle"));
        Rng r(seed.child("blown"));
        for (Vec2 q : {Vec2{posts[2].foot.x + .55f, .3f}, Vec2{posts[4].foot.x - .7f, .27f}, Vec2{posts[0].foot.x + .8f, -.42f}}) {
            float size = r.range(.2f, .3f), yaw = r.uniform() * kTwoPi, roll = r.range(-.8f, .8f);
            InstanceState s;
            s.scorch = env.burn_severity;
            s.snow = env.snow_load;
            if (burn < .5f)
                blown.add(Mat4::translation({q.x, q.y, size * .93f}) * Mat4::rotation_z(yaw) * Mat4::rotation_x(roll) *
                              Mat4::scale(size), s);
        }
        if (blown.count()) out.instances.push_back(std::move(blown));
    }

    void build() {
        layout();
        braces();
        steel();
        wires();
        ground();
        vegetation();

        CutoutVolume line;
        line.center = {0, 0, 0};
        line.half_extents = {(x1 - x0) / 2, 1.25f, 1};
        line.blend_width = 3;
        out.cutouts.push_back(line);
        CutoutVolume leg = line;
        leg.center = {back.foot.x, -1.6f, 0};
        leg.half_extents = {.45f, 1.45f, 1};
        leg.blend_width = 1.8f;
        out.cutouts.push_back(leg);
        auto& h = out.terrain_hint;
        h.patch_radius = 26;
        h.slope_deg = 1;
        h.relief_amplitude = .3f;
        h.ground_material = mat_id(B::SierraSoil);
        h.accent_material = mat_id(B::SierraSoil);
        h.accent_radius = 11;
        h.grass_density = 3.2f;
        h.preferred_camera_dist = 24;
        h.preferred_target_z = .7f;
        geom_ops::populate_surface_attrs(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 4 * 38 + 3 * 12 + 5.2 * double(posts.size() - 3) + .2 * double(strands) * (x1 - x0 + 3);
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "barbed_wire_fence_section";
    out.category = "structure.agricultural";
    Fence(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("barbed_wire_fence_section", "structure.agricultural",
                    "Western ranch line: cedar corner H-brace, studded T-posts and barbed wire over bunchgrass",
                    generate_asset)
