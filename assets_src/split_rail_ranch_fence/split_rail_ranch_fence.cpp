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
constexpr Vec3 X{1, 0, 0}, Z{0, 0, 1};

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
    m.weathering_tint = rgb * .5f + Vec3{.03f, .028f, .02f};
    if (m.mat_class == MaterialClass::ThinFoliage) {
        m.transmittance = Spectrum12::from_rgb_and_nir(rgb * .6f, nir * .64f);
        m.coat_weight = .06f;
        m.coat_roughness = .45f;
    }
    return lib.register_material(m);
}

template <class F> void patch(Mesh& m, int nx, int ny, F point) {
    uint32_t base = m.positions.size();
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            m.positions.push_back(point(float(i) / nx, float(j) / ny));
            if (i == nx || j == ny) continue;
            uint32_t a = base + j * (nx + 1) + i, b = a + 1, d = a + nx + 1, c = d + 1;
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

// Cleft cross-section: a few flat splitting planes around the pith, some of them
// curved sapwood from the outside of the log. Support radius in units of size.
struct Cleft {
    struct Plane {
        float angle, dist;
    };
    std::vector<Plane> planes;
    float bark, twist;

    Cleft(Rng& r, int count, float squash) {
        float spin = r.uniform() * kTwoPi;
        for (int i = 0; i < count; ++i) {
            float a = spin + kTwoPi * (i + r.range(-.24f, .24f)) / count;
            float d = r.range(.74f, 1.02f) * (1 - squash * std::abs(std::sin(a)));
            planes.push_back({a, d});
        }
        bark = r.range(1.02f, 1.2f);
        twist = r.range(-.12f, .12f);
    }
    float radius(float angle, float z) const {
        float r = bark;
        for (size_t i = 0; i < planes.size(); ++i) {
            // Each split wanders on its own, so the arrises are never parallel.
            float wander = .09f * gradient_noise({z * .9f, i * 7.3f, planes[i].dist * 31});
            float c = std::cos(angle - planes[i].angle - twist * z - wander);
            if (c > .12f) r = std::min(r, (planes[i].dist + wander) / c);
        }
        return r;
    }
};

struct Wood {
    M mat;
    float silver, lichen, wind;
};

// A riven timber with torn fibre, drying checks and lichen baked per vertex.
struct Riven {
    Mesh& mesh;
    PartId part;
    const Wood& wood;
    Seed key;
    Vec3 off;
    float tone;

    struct Check {
        float angle, from, to, depth;
    };
    std::vector<Check> checks;

    Riven(Mesh& m, PartId p, const Wood& w, Seed k, float len) : mesh(m), part(p), wood(w), key(k) {
        Rng r(k);
        off = r.unit_sphere() * 45;
        tone = r.normal(-.09f, .15f);
        int n = r.range_int(4, 7);
        for (int i = 0; i < n; ++i) {
            float a = r.uniform() * kTwoPi, mid = r.uniform() * len, half = r.range(.15f, .5f) * len;
            float d = r.range(.006f, .016f);
            checks.push_back({a, mid - half, mid + half, d});
        }
    }

    float crack(float angle, float z, float rad) const {
        float cut = 0;
        for (auto& c : checks) {
            float open = smoothstep(c.from, c.from + .2f, z) * smoothstep(c.to, c.to - .2f, z);
            if (open <= 0) continue;
            float line = c.angle + .07f * gradient_noise(off + Z * (z * 4 + c.angle * 9));
            float d = std::abs(std::remainder(angle - line, kTwoPi)) * rad;
            cut = std::max(cut, open * c.depth * smoothstep(.0085f, .001f, d));
        }
        return cut;
    }

    // Torn fibre height, in metres.
    float fibre(Vec3 ring, float z) const {
        return .0034f * gradient_noise(off + ring * 7 + Z * z * 1.1f) + .0022f * gradient_noise(off * 2 + ring * 16 + Z * z * 2.6f);
    }

    Vec4 colour(Vec3 p, Vec3 n, Vec3 ring, float z, float cut, bool end = false) const {
        float streak = gradient_noise(off + ring * 11 + Z * z * 1.4f), thread = gradient_noise(off * 2 + ring * 21 + Z * z * 3.2f);
        float cloud = fbm(off + p * Vec3{2, 5, 5}, 3);
        float damp = smoothstep(.32f, .02f, p.z + .1f * gradient_noise(p * 8 + off));
        float silver = saturate(wood.silver + .3f * cloud + .22f * streak + .12f * n.z - .3f * damp - .25f * smoothstep(-.2f, -.8f, n.z));
        Vec3 rgb = lerp({.185f, .108f, .062f}, {.242f, .229f, .207f}, silver);
        float gain = 1 + tone + .3f * streak + .34f * thread + .26f * cloud;
        gain *= (1 - .4f * damp) * (1 - .8f * saturate(cut / .008f));
        if (end) gain *= .82f;
        float nir = lerpf(.35f, .32f, silver) * std::max(.2f, gain);
        rgb = rgb * std::max(.12f, gain);
        // Crustose lichen settles on upper, weather-side faces in rounded thalli.
        Vec2 cell = worley_noise(p * 34 + off);
        float colony = fbm(p * 3.1f + off * 3, 3) + .22f * n.z + .08f * n.y;
        float grown = smoothstep(.52f, .3f, cell.x + .14f * thread) * smoothstep(.36f - .8f * wood.lichen, .5f - .8f * wood.lichen, colony);
        float hue = value_noise(p * 9 + off);
        Vec3 thallus = hue > .74f ? Vec3{.36f, .19f, .035f} : lerp(Vec3{.225f, .262f, .178f}, Vec3{.36f, .375f, .315f}, hue);
        grown *= (1 - damp) * (end ? .5f : .88f);
        rgb = lerp(rgb, thallus * (1 + .3f * thread), grown);
        return {rgb, lerpf(nir, .40f, grown)};
    }

    void cap(Mesh& m, std::vector<Vec4>& paint, uint32_t rim, int n, Vec3 centre, Vec3 axis, float z, bool top) const {
        constexpr int rings = 8;
        uint32_t base = m.positions.size();
        for (int k = 0; k <= rings; ++k)
            for (int i = 0; i < n; ++i) {
                float s = 1 - .995f * k / rings;
                Vec3 e = m.positions[rim + i] - centre;
                float torn = gradient_noise(off + e * 70) + .6f * gradient_noise(off + e * 190);
                float cut = crack(kTwoPi * i / n, z, .1f * s) * smoothstep(.05f, .4f, s);
                Vec3 p = centre + e * s + axis * (k ? .0045f * torn + .008f * (1 - s) - cut : 0.f);
                float ring = std::sin(length(e) * s * 900 + 2 * gradient_noise(off + e * 20));
                Vec4 c = colour(p, axis, normalize(e) * (.4f + s), z, cut, true);
                m.positions.push_back(p);
                paint.push_back(c * (1 + .16f * ring + .2f * torn));
                if (!k) continue;
                uint32_t v = base + k * n + i, w = base + k * n + (i + 1) % n;
                if (top) m.indices.insert(m.indices.end(), {v - n, w - n, w, v - n, w, v});
                else m.indices.insert(m.indices.end(), {v - n, w, w - n, v - n, v, w});
            }
    }

    void rail(Vec3 a, Vec3 b, float size, float sag, float tipA, float tipB) const {
        Rng r(key.child("section"));
        Cleft section(r, r.range_int(3, 5), .16f);
        float len = length(b - a), bowSide = r.normal(0, .022f), phase = r.uniform() * kTwoPi;
        // X is horizontal across the rail, so the tenon can be hewn thin sideways.
        Vec3 axis = normalize(b - a), side = normalize(cross(Z, axis)), up = cross(axis, side);
        constexpr int n = 76;
        int rows = int(len / .021f);
        Mesh m;
        m.default_material = wood.mat;
        m.default_part = part;
        std::vector<Vec4> paint;
        auto centre = [&](float z) {
            float t = z / len, arch = 4 * t * (1 - t);
            return a + axis * z - up * (sag * arch) + side * ((bowSide + .012f * std::sin(7 * t + phase)) * arch);
        };
        for (int j = 0; j <= rows; ++j) {
            float z = len * j / rows;
            Vec3 c = centre(z);
            // Axed tenons taper over the last quarter metre.
            float ta = smoothstep(.02f, .34f, z), tb = smoothstep(.02f, .34f, len - z);
            float wide = lerpf(tipA, 1, ta) * lerpf(tipB, 1, tb), high = lerpf(tipA * 1.12f, 1, ta) * lerpf(tipB * 1.12f, 1, tb);
            float swell = 1 + .085f * gradient_noise(off + Z * z * 1.1f);
            for (int i = 0; i < n; ++i) {
                float angle = kTwoPi * i / n;
                Vec3 ring = radial(angle);
                float rad = size * section.radius(angle, z) * swell, cut = crack(angle, z, rad);
                rad += fibre(ring, z) - cut;
                Vec3 o = side * (ring.x * rad * std::min(1.f, wide)) + up * (ring.y * rad * std::min(1.f, high));
                Vec3 p = c + o;
                m.positions.push_back(p);
                paint.push_back(colour(p, normalize(o), ring, z, cut));
                if (!j) continue;
                uint32_t v = j * n + i, w = j * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {v - n, w - n, w, v - n, w, v});
            }
        }
        cap(m, paint, 0, n, centre(0), -axis, 0, false);
        cap(m, paint, rows * n, n, centre(len), axis, len, true);
        geom_ops::compute_normals(m);
        m.vertex_albedo = std::move(paint);
        geom_ops::append_mesh(mesh, m);
    }

    // The mortises run right through along local X. Grid rows and columns are
    // snapped to the slot, its quads dropped and the cheeks bridged across.
    void post(const Mat4& xf, float size, float top, const std::vector<Vec2>& slots, float slotHalf, bool blindA, bool blindB) const {
        Rng r(key.child("section"));
        Cleft section(r, r.range_int(5, 7), .04f);
        constexpr int quarter = 24, n = 4 * quarter, gate = 4;
        constexpr float bottom = -.62f;
        float edge = std::asin(slotHalf / size);
        auto bearing = [&](int i) {
            int k = (i + quarter) % (2 * quarter) - quarter; // offset from the nearest slot axis
            float mag = std::abs(k) <= gate ? edge * std::abs(k) / gate
                                           : lerpf(edge, kHalfPi, float(std::abs(k) - gate) / (quarter - gate));
            return ((i + quarter) / (2 * quarter) % 2 ? kPi : 0) + std::copysign(mag, float(k));
        };
        std::vector<float> zs;
        std::vector<int> open;
        float z = bottom;
        auto run = [&](float to, int slot) {
            int steps = std::max(2, int((to - z) / .0155f));
            for (int i = 0; i < steps; ++i) {
                zs.push_back(lerpf(z, to, float(i) / steps));
                open.push_back(slot);
            }
            z = to;
        };
        for (size_t s = 0; s < slots.size(); ++s) {
            run(slots[s].x, -1);
            run(slots[s].y, int(s));
        }
        run(top, -1);
        zs.push_back(top);
        open.push_back(-1);
        Mesh m;
        m.default_material = wood.mat;
        m.default_part = part;
        std::vector<Vec4> paint;
        float bend = r.normal(0, .012f), lean = r.normal(0, .01f);
        auto centre = [&](float h) {
            float t = (h - bottom) / (top - bottom);
            return Vec3{lean * std::sin(kPi * t), bend * std::sin(kPi * t), h};
        };
        int rows = zs.size();
        for (int j = 0; j < rows; ++j) {
            float h = zs[j], taper = 1.06f - .1f * (h - bottom) / (top - bottom);
            for (int i = 0; i < n; ++i) {
                float angle = bearing(i);
                Vec3 ring = radial(angle);
                float rad = size * taper * section.radius(angle, h) * (1 + .05f * gradient_noise(off + Z * h * 1.7f));
                float cut = crack(angle, h, rad);
                rad += fibre(ring, h) - cut;
                // Chamfer where rain and axe have rounded the head.
                rad *= 1 - .07f * smoothstep(top - .05f, top, h);
                Vec3 p = centre(h) + ring * rad;
                float inward = 0;
                for (auto& s : slots) {
                    float dz = std::max(s.x - h, h - s.y), dy = std::abs(p.y) - slotHalf;
                    if (std::abs(ring.x) > .5f) inward = std::max(inward, smoothstep(.02f, 0, std::max(dz, dy)));
                }
                p.x -= std::copysign(.007f * inward, ring.x);
                m.positions.push_back(p);
                Vec3 world = xf.transform_point(p);
                paint.push_back(colour(world, ring, ring, h, cut) * (1 - .25f * inward));
                if (!j) continue;
                int k = (i + quarter) % (2 * quarter) - quarter;
                bool back = (i + quarter) / (2 * quarter) % 2;
                bool hole = open[j - 1] >= 0 && k >= -gate && k < gate && !(back ? blindA : blindB);
                if (hole) continue;
                uint32_t v = j * n + i, w = j * n + (i + 1) % n;
                m.indices.insert(m.indices.end(), {v - n, w - n, w, v - n, w, v});
            }
        }
        cap(m, paint, (rows - 1) * n, n, centre(top), Z, top, true);
        // Cheeks, sill and head of every mortise.
        auto wall = [&](Vec3 a0, Vec3 a1, Vec3 b0, Vec3 b1) {
            uint32_t base = m.positions.size();
            constexpr int nx = 9, ny = 5;
            for (int j = 0; j <= ny; ++j)
                for (int i = 0; i <= nx; ++i) {
                    Vec3 p = lerp(lerp(a0, a1, float(i) / nx), lerp(b0, b1, float(i) / nx), float(j) / ny);
                    float deep = 1 - std::abs(2.f * i / nx - 1), torn = gradient_noise(off + p * 90);
                    m.positions.push_back(p);
                    paint.emplace_back(Vec3{.115f, .078f, .05f} * (1.1f - .62f * deep + .35f * torn), .2f);
                    if (i == nx || j == ny) continue;
                    uint32_t v = base + j * (nx + 1) + i;
                    m.indices.insert(m.indices.end(), {v, v + 1, v + nx + 2, v, v + nx + 2, v + nx + 1});
                }
        };
        for (auto& s : slots) {
            float reachB = blindB ? 0 : size * .93f, reachA = blindA ? 0 : -size * .93f;
            auto at = [&](float x, float y, float h) { return Vec3{x, y * slotHalf, h}; };
            wall(at(reachB, -1, s.x), at(reachA, -1, s.x), at(reachB, -1, s.y), at(reachA, -1, s.y));
            wall(at(reachA, 1, s.x), at(reachB, 1, s.x), at(reachA, 1, s.y), at(reachB, 1, s.y));
            wall(at(reachA, -1, s.x), at(reachB, -1, s.x), at(reachA, 1, s.x), at(reachB, 1, s.x));
            wall(at(reachB, -1, s.y), at(reachA, -1, s.y), at(reachB, 1, s.y), at(reachA, 1, s.y));
            if (blindA) wall(at(0, -1, s.x), at(0, 1, s.x), at(0, -1, s.y), at(0, 1, s.y));
            if (blindB) wall(at(0, 1, s.x), at(0, -1, s.x), at(0, 1, s.y), at(0, -1, s.y));
        }
        geom_ops::compute_normals(m);
        m.vertex_albedo = std::move(paint);
        geom_ops::append_mesh(mesh, m, xf);
    }
};

struct RailFence {
    AssetGeometry& out;
    Seed seed;
    EnvState env;
    float len, height, stagger;
    int bays, rails;
    PartId postPart, railPart, soilPart, grassPart, flowerPart, stonePart;
    M cedar, soil, cured, green, leaf, petal, yellow;
    std::vector<Mat4> frames;
    std::vector<float> tops;

    RailFence(AssetGeometry& asset, Seed root, const AssetParams& params, EnvState state)
        : out(asset), seed(root), env(state) {
        len = clampf(params.get_float("length", 15), 5, 45);
        height = clampf(params.get_float("height", 1.22f), .8f, 1.6f);
        stagger = clampf(params.get_float("zigzag", .16f), 0, .8f);
        rails = int(std::round(clampf(params.get_float("rails", 3), 2, 4)));
        bays = std::max(1, int(std::round(len / 3)));
        postPart = out.register_part("Mortised cedar posts", "fence.post_wood");
        railPart = out.register_part("Split cedar rails", "fence.rail");
        soilPart = out.register_part("Tamped earth", "ground.soil");
        grassPart = out.register_part("Meadow bunchgrass", "vegetation.grass");
        flowerPart = out.register_part("Meadow yarrow", "vegetation.forb");
        stonePart = out.register_part("Packing stones", "ground.rock");
        auto& lib = out.custom_materials;
        cedar = finish(lib, B::WeatheredTimber, "silver_split_cedar", {.262f, .243f, .212f}, .33f, .9f, D::None);
        soil = finish(lib, B::SierraSoil, "fence_post_soil", {.098f, .068f, .042f}, .155f, .94f, D::SoilGravel);
        cured = finish(lib, B::DryGrass, "meadow_grass_cured", {.262f, .198f, .096f}, .40f, .66f, D::FoliageNeedle);
        green = finish(lib, B::LiveGrass, "meadow_grass_green", {.066f, .098f, .03f}, .48f, .5f, D::FoliageNeedle);
        leaf = finish(lib, B::LiveGrass, "yarrow_leaf", {.075f, .1f, .048f}, .46f, .55f, D::FoliageNeedle);
        petal = finish(lib, B::DryGrass, "yarrow_floret", {.56f, .545f, .47f}, .62f, .7f, D::None);
        yellow = finish(lib, B::DryGrass, "goldenrod_floret", {.48f, .30f, .028f}, .56f, .7f, D::None);
    }

    void commit(Prototype p) {
        for (auto& m : p.meshes) {
            if (m.normals.size() != m.positions.size()) geom_ops::compute_normals(m);
            geom_ops::ensure_attrs(m);
            trim(m);
        }
        InstanceGroup g;
        g.prototype_index = out.add_prototype(std::move(p));
        InstanceState s;
        s.weathering = .22f * env.weathering;
        s.moisture = smoothstep(.35f, 1, env.moisture);
        s.scorch = env.burn_severity;
        s.snow = env.snow_load;
        g.add({}, s);
        out.instances.push_back(std::move(g));
    }

    void timber() {
        Wood wood{cedar, .5f + .45f * env.weathering, saturate(.15f + .55f * env.age * env.weathering + .3f * env.moisture), env.wind_damage};
        Rng r(seed.child("layout"));
        float loose = .016f + .012f * env.age + .13f * env.wind_damage;
        constexpr float size = .098f, slotHalf = .041f, slotTall = .158f;
        auto railZ = [&](int k) { return lerpf(.29f, height - .17f, float(k) / (rails - 1)); };
        for (int i = 0; i <= bays; ++i) {
            float x = len * (float(i) / bays - .5f) * (1 - .013f), y = (i % 2 ? .5f : -.5f) * stagger + r.normal(0, .015f);
            float tilt = r.normal(0, loose), roll = r.normal(0, loose * 1.15f), yaw = r.normal(0, .05f);
            frames.push_back(Mat4::translation({x, y, 0}) * Mat4::rotation_z(yaw) * Mat4::rotation_y(tilt) * Mat4::rotation_x(roll));
            tops.push_back(height + r.range(.06f, .19f));
        }
        Prototype posts, bars;
        posts.name = "Mortised posts";
        bars.name = "Cleft rails";
        for (auto* p : {&posts, &bars}) p->meshes.resize(1);
        posts.meshes[0].default_material = bars.meshes[0].default_material = cedar;
        posts.meshes[0].default_part = postPart;
        bars.meshes[0].default_part = railPart;
        for (int i = 0; i <= bays; ++i) {
            std::vector<Vec2> slots;
            for (int k = 0; k < rails; ++k) slots.push_back({railZ(k) - slotTall / 2, railZ(k) + slotTall / 2});
            Riven(posts.meshes[0], postPart, wood, seed.child("post", i), height + .7f)
                .post(frames[i], size, tops[i], slots, slotHalf, i == 0, i == bays);
        }
        // An old line usually has one lower rail that has worked out of its mortise.
        int slipped = env.age * env.weathering > .3f && bays > 2 ? r.range_int(1, bays - 2) : -1;
        for (int i = 0; i < bays; ++i)
            for (int k = 0; k < rails; ++k) {
                Seed key = seed.child("rail", i * 8 + k);
                Rng q(key.child("fit"));
                bool over = (i + k) % 2; // neighbouring tenons share a slot, one above the other
                float shift = over ? .037f : -.037f, sizeR = q.range(.066f, .086f);
                float outA = q.range(.045f, .11f), outB = q.range(.045f, .11f), sag = q.range(.008f, .03f) * (1 + env.age);
                bool endA = i == 0, endB = i == bays - 1;
                Vec3 a = frames[i].transform_point({endA ? .02f : -size - outA, 0, railZ(k) + (endA ? -.02f : shift)});
                Vec3 b = frames[i + 1].transform_point({endB ? -.02f : size + outB, 0, railZ(k) + (endB ? -.02f : shift)});
                if (i == slipped && k == 0) {
                    // Fallen end: resting on the grass just short of the next post.
                    b = frames[i + 1].transform_point({-.24f, .19f, 0});
                    b.z = .058f;
                    sag = .004f;
                }
                float tip = .036f / sizeR, hewnA = tip * q.range(.86f, 1), hewnB = tip * q.range(.86f, 1);
                Riven(bars.meshes[0], railPart, wood, key, length(b - a)).rail(a, b, sizeR, sag, hewnA, hewnB);
            }
        commit(std::move(posts));
        commit(std::move(bars));
    }

    void ground() {
        Prototype p;
        p.name = "Tamped post footings";
        p.meshes.resize(1);
        auto& m = p.meshes[0];
        m.default_material = soil;
        m.default_part = soilPart;
        Vec3 off = Rng(seed.child("soil")).unit_sphere() * 30;
        std::array<InstanceGroup, 3> stones;
        for (int i = 0; i < 3; ++i) {
            Prototype rock;
            rock.name = "Packing stone";
            RockOptions o;
            o.subdivisions = 3;
            o.material = mat_id(i ? B::SierraGranite : B::SierraGraniteMossy);
            o.part = stonePart;
            rock.meshes.push_back(geom_ops::make_displaced_rock(seed.child("rock", i), {1, .8f, .62f}, o));
            stones[i].prototype_index = out.add_prototype(std::move(rock));
        }
        for (size_t i = 0; i < frames.size(); ++i) {
            Vec3 foot = frames[i].transform_point({});
            patch(m, 52, 16, [&](float u, float v) {
                Vec3 q = radial(u * kTwoPi) * (.36f * v);
                float grit = fbm(off + (foot + q) * 8, 4);
                return foot + q + Z * (.05f * (1 - 1.3f * v * v) + .045f * grit * (1 - .4f * v));
            });
            Rng r(seed.child("packing", i));
            int n = r.range_int(2, 5);
            for (int k = 0; k < n; ++k) {
                float a = r.uniform() * kTwoPi, d = r.range(.14f, .24f), s = r.range(.035f, .085f), yaw = r.uniform() * kTwoPi;
                InstanceState state;
                state.tint_scale = Vec3(r.range(.6f, .95f));
                state.weathering = env.weathering * .5f;
                state.snow = env.snow_load;
                stones[r.range_int(0, 2)].add(Mat4::translation(foot + radial(a) * d + Z * (s * .22f)) * Mat4::rotation_z(yaw) *
                                                  Mat4::scale(s), state);
            }
        }
        commit(std::move(p));
        for (auto& g : stones)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    uint32_t bunch(Seed key, int blades, float radius, float tall, float splay, float live, int culms) {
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
            float h = tall * r.range(.42f, 1.f) * (culm ? 1.5f : 1.f), arc = splay * r.range(.35f, 1.2f) * (culm ? .5f : 1.f);
            float w = culm ? .0008f : r.range(.0009f, .0021f), tint = r.range(-.9f, .75f);
            away += X * .1f;
            auto& set = p.curves[!culm && r.chance(live)];
            Vec3 a = root + away * (h * arc * .18f) + Z * (h * .5f);
            Vec3 b = root + away * (h * arc * .55f) + Z * (h * (.86f - .12f * arc));
            Vec3 c = root + away * (h * arc) + Z * (h * (1 - .42f * arc));
            set.add_strand({root - Z * .02f, a, b, c}, {w, w, w * .75f, .0001f}, tint);
            if (!culm) continue;
            for (int k = 0; k < 13; ++k) {
                Vec3 q = lerp(b, c, .1f + .07f * k);
                Vec3 o = radial(k * 2.4f) * .011f + normalize(c - b) * .02f;
                set.add_strand({q, q + o * .6f, q + o}, {.0004f, .0018f, .0003f}, tint);
            }
        }
        return out.add_prototype(std::move(p));
    }

    // Flat-topped yarrow or a goldenrod plume over feathery stem leaves.
    uint32_t forb(Seed key, bool gold) {
        Prototype p;
        p.name = gold ? "Goldenrod" : "Yarrow";
        p.curves.resize(2);
        p.curves[0].material = leaf;
        p.curves[1].material = gold ? yellow : petal;
        for (auto& c : p.curves) c.part = flowerPart;
        Rng r(key);
        for (int s = 0; s < 5; ++s) {
            float h = r.range(.3f, .52f), a = r.uniform() * kTwoPi, lean = r.range(.05f, .16f);
            auto stem = [&](float t) { return radial(a) * (.03f + lean * h * t * t) + Z * (h * t - .015f); };
            p.curves[0].add_strand({stem(0), stem(.35f), stem(.7f), stem(1)}, {.0022f, .0019f, .0016f, .001f});
            for (int i = 0; i < 15; ++i) {
                float t = .06f + .055f * i, l = .085f * (1.15f - t);
                Vec3 q = stem(t), v = radial(i * 2.4f) * l + Z * (l * .5f);
                p.curves[0].add_strand({q, q + v * .5f + Z * .006f, q + v}, {.0012f, .0036f, .0004f}, r.range(-.7f, .7f));
            }
            int n = gold ? 90 : 75;
            for (int i = 0; i < n; ++i) {
                Vec2 d = r.disk();
                float t = r.uniform();
                Vec3 q = gold ? stem(.68f + .36f * t) + Vec3{d.x, d.y, 0} * (.042f * (1.15f - t))
                              : stem(1) + Vec3{d.x * .034f, d.y * .034f, .010f - .012f * dot(d, d)};
                Vec3 v = Vec3{d.x, d.y, gold ? .8f : .35f} * .0045f;
                p.curves[1].add_strand({q - v, q, q + v}, {.0014f, .0028f, .0011f}, r.range(-.6f, .5f));
                if (!gold && i % 5 == 0) p.curves[0].add_strand({stem(.9f), q - Z * .003f}, {.0007f, .0005f});
            }
        }
        return out.add_prototype(std::move(p));
    }

    void vegetation() {
        float dormant = std::max(smoothstep(.16f, .04f, env.season), smoothstep(.74f, .92f, env.season));
        float live = saturate(.5f + .35f * smoothstep(.55f, .3f, env.season) + .3f * (env.moisture - .25f)) * (1 - .9f * dormant);
        float burn = smoothstep(.45f, .8f, env.burn_severity);
        std::array<InstanceGroup, 10> sets;
        for (int i = 0; i < 4; ++i)
            sets[i].prototype_index = bunch(seed.child("bunch", i), 170 + 25 * i, .05f + .012f * i, .26f + .055f * i, .66f, live * .8f, 4 + 3 * i);
        for (int i = 4; i < 8; ++i)
            sets[i].prototype_index = bunch(seed.child("turf", i), 210, .19f, .08f + .022f * (i - 4), .9f, live, 0);
        sets[8].prototype_index = forb(seed.child("forb", 0), false);
        sets[9].prototype_index = forb(seed.child("forb", 1), true);
        Vec3 off = Rng(seed.child("cover")).unit_sphere() * 25;
        auto sow = [&](int kind, Vec3 p, Rng& r, float size) {
            float yaw = r.uniform() * kTwoPi, grow = size * r.range(.72f, 1.22f), lean = r.range(-.09f, .09f);
            InstanceState s;
            float tone = r.range(.74f, 1.15f);
            s.tint_scale = {tone, tone * r.range(.95f, 1.04f), tone * r.range(.86f, 1.05f)};
            s.moisture = .5f * smoothstep(.4f, 1, env.moisture);
            s.scorch = env.burn_severity;
            s.snow = .7f * env.snow_load;
            sets[kind].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(lean) *
                               Mat4::scale(grow * (1 - .65f * burn)), s);
        };
        auto line = [&](float x) {
            float t = clampf((x / (len * .987f) + .5f) * bays, 0, bays - .001f);
            int i = int(t);
            return lerpf(frames[i].m[7], frames[i + 1].m[7], t - i);
        };
        // Mowers and stock cannot reach under the bottom rail, so growth stands there.
        for (int i = 0; i < int(len * 15); ++i) {
            Rng r(seed.child("clump", i));
            float x = r.range(-len / 2 - .1f, len / 2 + .1f), y = r.normal(0, .17f), pick = r.uniform();
            int kind = r.range_int(0, 3);
            if (pick > .62f + 1.1f * gradient_noise(off + X * x * .9f)) continue;
            if (dormant < .5f && r.chance(.075f)) kind = r.range_int(8, 9);
            sow(kind, {x, line(x) + y, 0}, r, 1);
        }
        for (size_t i = 0; i < frames.size() * 8; ++i) {
            Rng r(seed.child("foot", i));
            float a = r.uniform() * kTwoPi, d = r.range(.14f, .3f);
            Vec3 foot = frames[i / 8].transform_point({});
            sow(r.range_int(0, 3), foot + radial(a) * d, r, .92f);
        }
        for (int i = 0; i < int(len * 200); ++i) {
            Rng r(seed.child("sod", i));
            float x = r.range(-len / 2 - .5f, len / 2 + .5f), y = r.range(-2.2f, 2.2f), pick = r.uniform();
            float fade = smoothstep(1.9f, .2f, std::abs(y) + .5f * gradient_noise(off + X * x * .6f)) * smoothstep(-.5f, .3f, len / 2 - std::abs(x));
            if (pick > fade * (.8f + 1.5f * gradient_noise(off + Vec3{x, y, 0} * .8f))) continue;
            sow(r.range_int(4, 7), {x, y, -.004f}, r, 1);
        }
        for (auto& g : sets)
            if (g.count()) out.instances.push_back(std::move(g));
    }

    void build() {
        timber();
        ground();
        vegetation();
        CutoutVolume line;
        line.half_extents = {len / 2 + .3f, .9f, 1};
        line.blend_width = 3;
        out.cutouts.push_back(line);
        auto& h = out.terrain_hint;
        h.patch_radius = 26;
        h.slope_deg = 1;
        h.relief_amplitude = .3f;
        h.ground_material = h.accent_material = mat_id(B::MossLichen);
        h.accent_radius = 11;
        h.grass_density = 3.4f;
        h.preferred_camera_dist = 23;
        h.preferred_target_z = .7f;
        geom_ops::populate_surface_attrs(out);
        out.bounds = geom_ops::compute_asset_bounds(out);
        out.estimated_mass_kg = 21.0 * (bays + 1) + 14.0 * bays * rails;
    }
};

bool generate_asset(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& out) {
    out.asset_name = "split_rail_ranch_fence";
    out.category = "structure.agricultural";
    RailFence(out, seed, params, env).build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("split_rail_ranch_fence", "structure.agricultural",
                    "Weathered three-rail split-cedar ranch fence with mortised posts, lichen and meadow grass",
                    generate_asset)
