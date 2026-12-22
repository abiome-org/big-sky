#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 up{0, 0, 1};
constexpr float divergence = 2.39996323f;
constexpr int pinna_variants = 10;
constexpr int dead_variants = 4;
constexpr int moss_variants = 6;
constexpr int litter_variants = 6;
constexpr int sorrel_variants = 4;

Vec3 radial(float a) { return {std::cos(a), std::sin(a), 0}; }

Mat4 frame_at(Vec3 base, Vec3 axis, Vec3 face, Vec3 scale) {
    // Local +X follows the rib and local +Z is the upper leaf surface.
    Vec3 y = normalize(cross(face, axis));
    Vec3 z = cross(axis, y);
    return Mat4::from_basis(axis * scale.x, y * scale.y, z * scale.z, base);
}

CurveSet strands(const char* name, MaterialId mat, PartId part, bool flat) {
    CurveSet c;
    c.name = name;
    c.material = mat;
    c.part = part;
    c.type = flat ? CurveSet::CurveType::FlatLinear : CurveSet::CurveType::RoundBSpline;
    return c;
}

struct Fern {
    AssetGeometry& out;
    const EnvState& env;
    Seed seed;
    PartId pinnae = out.register_part("Living pinnae", "understory.foliage");
    PartId stipes = out.register_part("Stipes and rachises", "understory.stem");
    PartId scales = out.register_part("Papery basal scales", "understory.scale");
    PartId crozier = out.register_part("Unfurling croziers", "understory.foliage");
    PartId marcescent = out.register_part("Collapsed old fronds", "understory.deadwood");
    PartId moss = out.register_part("Feather moss", "ground.moss");
    PartId duff = out.register_part("Forest duff mound", "ground.litter");
    PartId windfall = out.register_part("Twigs and needles", "ground.litter");
    PartId sorrel = out.register_part("Redwood sorrel", "understory.foliage");
    std::array<MaterialId, 4> greens;
    MaterialId bright, rib, stipe, papery, rust, mould, cushion, needle, wood, clover;
    float radius, density, vigor;
    int fronds, leaf0 = 0, dead0 = 0, moss0 = 0, litter0 = 0, sorrel0 = 0;

    Fern(AssetGeometry& out, const EnvState& env, Seed seed, const AssetParams& params)
        : out(out), env(env), seed(seed) {
        vigor = .66f + .52f * env.age;
        radius = .5f * clampf(params.get_float("diameter", 1.8f * vigor), .5f, 3.4f);
        fronds = int(clampf(params.get_float("fronds", 28 + 32 * env.age), 8, 80));
        density = clampf(params.get_float("density", 1), .2f, 1.8f);
        materials();
    }

    void materials() {
        auto& lib = out.custom_materials;
        for (int i = 0; i < int(greens.size()); ++i) {
            auto leaf = lib.get(mat_id(B::PonderosaNeedleLive));
            leaf.name = "Polystichum lamina " + std::to_string(i);
            float tone = .80f + .15f * i;
            leaf.reflectance = Spectrum12::from_rgb_and_nir(Vec3{.036f + .004f * i, .079f, .019f} * tone, .46f);
            leaf.transmittance = Spectrum12::from_rgb_and_nir(Vec3{.036f, .102f, .008f} * tone, .37f);
            leaf.weathering_tint = {.058f, .078f, .025f};
            leaf.roughness = .56f;
            leaf.coat_weight = .1f;
            leaf.coat_roughness = .36f;
            leaf.bump_scale = 260;
            leaf.bump_strength = .04f;
            greens[i] = lib.register_material(leaf);
        }
        auto soft = lib.get(greens[3]);
        soft.name = "Unfurling lamina";
        soft.reflectance = Spectrum12::from_rgb_and_nir({.11f, .20f, .035f}, .5f);
        soft.transmittance = Spectrum12::from_rgb_and_nir({.10f, .22f, .02f}, .4f);
        bright = lib.register_material(soft);
        soft.name = "Sorrel leaflets";
        soft.reflectance = Spectrum12::from_rgb_and_nir({.062f, .142f, .028f}, .5f);
        soft.transmittance = Spectrum12::from_rgb_and_nir({.06f, .17f, .015f}, .42f);
        soft.weathering_tint = {.07f, .12f, .03f};
        soft.coat_weight = .1f;
        soft.roughness = .6f;
        clover = lib.register_material(soft);
        auto dry = lib.get(mat_id(B::PonderosaNeedleDry));
        dry.name = "Collapsed frond tissue";
        dry.reflectance = Spectrum12::from_rgb_and_nir({.118f, .066f, .033f}, .31f);
        dry.transmittance = Spectrum12::from_rgb_and_nir({.06f, .028f, .009f}, .22f);
        dry.weathering_tint = {.10f, .068f, .04f};
        rust = lib.register_material(dry);
        dry.name = "Conifer needle fall";
        dry.reflectance = Spectrum12::from_rgb_and_nir({.158f, .082f, .034f}, .31f);
        needle = lib.register_material(dry);
        dry.name = "Lanceolate chaff scales";
        dry.reflectance = Spectrum12::from_rgb_and_nir({.255f, .118f, .042f}, .41f);
        dry.transmittance = Spectrum12::from_rgb_and_nir({.12f, .045f, .01f}, .25f);
        papery = lib.register_material(dry);

        auto solid = [&](const char* name, Vec3 rgb, float nir, float rough, float scale, float bump, MicroDetailType d) {
            auto m = lib.get(mat_id(B::WeatheredTimber));
            m.name = name;
            m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
            m.weathering_tint = rgb * .7f;
            m.roughness = rough;
            m.bump_scale = scale;
            m.bump_strength = bump;
            m.micro_detail = d;
            return lib.register_material(m);
        };
        rib = solid("Grooved rachis", {.135f, .15f, .045f}, .45f, .5f, 90, .1f, MicroDetailType::WoodGrain);
        stipe = solid("Straw brown stipe", {.17f, .102f, .042f}, .38f, .6f, 90, .15f, MicroDetailType::WoodGrain);
        wood = solid("Decaying twigs", {.105f, .076f, .05f}, .26f, .9f, 70, .4f, MicroDetailType::BarkFissure);
        auto humus = lib.get(mat_id(B::PineDuffLitter));
        humus.name = "Needle mould";
        humus.reflectance = Spectrum12::from_rgb_and_nir({.098f, .053f, .025f}, .18f);
        humus.weathering_tint = {.04f, .028f, .017f};
        humus.bump_scale = 58;
        mould = lib.register_material(humus);
        auto pile = lib.get(mat_id(B::LiveGrass));
        pile.name = "Feather moss shoots";
        pile.reflectance = Spectrum12::from_rgb_and_nir(lerp({.105f, .115f, .024f}, {.075f, .125f, .02f}, env.moisture), .44f);
        pile.transmittance = Spectrum12::from_rgb_and_nir({.045f, .07f, .008f}, .3f);
        pile.weathering_tint = {.09f, .095f, .03f};
        pile.coat_weight = .05f;
        cushion = lib.register_material(pile);
    }

    int prototype(Prototype p, int variant, int& first) {
        uint32_t id = out.add_prototype(std::move(p));
        out.instances.push_back({id, {}, {}});
        if (!variant) first = int(id);
        return int(id);
    }

    // Sword-fern pinnae: unit length, a thumb-like auricle on the upper base,
    // and incurved bristle-tipped teeth. +Y points toward the frond tip.
    void pinna(Mesh& m, CurveSet& veins, Seed key, MaterialId mat, bool withered) {
        Rng r(key);
        constexpr int rows = 26, cols = 6;
        float width = r.range(.088f, .108f), sickle = r.range(.03f, .1f);
        float fold = withered ? r.range(.8f, 1.6f) : r.range(.3f, .8f);
        float droop = withered ? r.range(.1f, .45f) : r.range(.02f, .16f);
        float curl = withered ? r.range(-.4f, .4f) : r.range(-.07f, .07f);
        float tint = r.range(-.35f, .35f), wave = r.uniform() * kTwoPi;
        uint32_t start = uint32_t(m.positions.size());
        for (int i = 0; i <= rows; ++i) {
            float t = float(i) / rows;
            float body = std::pow(std::max(0.f, 1 - std::pow(t, 1.75f)), .8f) * smoothstep(-.045f, .035f, t);
            float thumb = std::exp(-std::pow((t - .055f) / .05f, 2.f));
            for (int j = 0; j <= cols; ++j) {
                float u = 2.f * j / cols - 1, v = std::abs(u);
                float serration = v > .9f ? (i % 2 ? .13f : -.09f) * (1 - .5f * t) : 0;
                float w = width * body * (1 + serration) + .0018f;
                // Oblique bases are cut away on the side nearest the stipe.
                w *= u > 0 ? 1 + .85f * thumb * v : 1 - .42f * (1 - smoothstep(0, .13f, t));
                float x = t + v * .018f + (v > .9f && i % 2 ? .016f : 0) + (u > 0 ? .024f * thumb * v : 0);
                float y = u * w + sickle * t * t;
                float z = -fold * w * v * v * .55f - droop * t * t + curl * u * w * t * 2 + .006f * std::sin(12 * t + wave) * v
                        + .0035f * std::cos(rows * kPi * .5f * (t - .1f * v)) * v;
                m.positions.push_back({x, y, z});
                m.uvs.push_back({.5f + .5f * u, .25f + .5f * t});
                SurfaceAttrs a;
                a.sky_exposure = .6f;
                a.color_jitter = clampf(tint + (j == cols / 2 ? .7f : 0) - .2f * v + .2f * t, -1, 1);
                m.attrs.push_back(a);
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, n = cols + 1;
                    m.indices.insert(m.indices.end(), {k - n - 1, k, k - n, k - n - 1, k - 1, k});
                    m.face_materials.insert(m.face_materials.end(), {mat, mat});
                }
            }
        }
        auto at = [&](int i, int j) { return m.positions[start + uint32_t(i) * (cols + 1) + uint32_t(j)]; };
        Vec3 root{-.03f, 0, .002f};
        veins.add_strand({root, at(3, 3), at(10, 3), at(18, 3), at(rows, 3)}, {.0085f, .0075f, .0058f, .0036f, .001f}, .4f);
    }

    void leaves() {
        for (int i = 0; i < pinna_variants + dead_variants; ++i) {
            bool withered = i >= pinna_variants;
            Seed key = seed.child("pinna", i);
            Mesh m;
            m.name = "Serrate pinna";
            m.default_part = withered ? marcescent : pinnae;
            m.double_sided = true;
            auto veins = strands("Costa", withered ? stipe : rib, m.default_part, true);
            pinna(m, veins, key, withered ? rust : greens[i % 4], withered);
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = (withered ? "Withered pinna " : "Sword fern pinna ") + std::to_string(i);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(veins));
            prototype(std::move(p), withered ? i - pinna_variants : i, withered ? dead0 : leaf0);
        }
    }

    // Conifer duff builds a low cone around the persistent rootstock.
    float ground(Vec3 p) const {
        float r = length(Vec2{p.x, p.y}) / radius;
        float ragged = r + .42f * gradient_noise(p * 2.1f) + .07f * gradient_noise(p * 6.5f);
        float crown = .085f * std::exp(-9 * r * r);
        float swell = .036f * (1 - smoothstep(.3f, .95f, ragged));
        float relief = 1 - .75f * smoothstep(.55f, 1.f, ragged);
        float lumps = .021f * gradient_noise(p * 4.7f) + .009f * gradient_noise(p * 13) + .004f * gradient_noise(p * 38);
        // Feather out below grade so the duff thins into the forest floor.
        return crown + swell + lumps * relief + .009f - .07f * smoothstep(.88f, 1.3f, ragged);
    }

    struct Spine { std::vector<Vec3> p, t, n; };

    Spine arch(Rng& r, Vec3 base, float heading, float len, float lift, float sag, float roll) const {
        constexpr int steps = 48;
        Spine s;
        Vec3 dir = radial(heading), across{-dir.y, dir.x, 0};
        float sweep = r.range(-.32f, .32f), wobble = r.range(-.05f, .05f), phase = r.uniform() * kTwoPi;
        Vec3 pos = base;
        for (int i = 0; i <= steps; ++i) {
            float t = float(i) / steps;
            // Self-weight bends the soft outer third more than the stipe.
            float angle = lift - sag * (.35f * t + .65f * t * t);
            Vec3 lateral = normalize(dir + across * (sweep * t * t + wobble * std::sin(6 * t + phase)));
            Vec3 tangent = lateral * std::cos(angle) + up * std::sin(angle);
            if (i) pos += tangent * (len / steps);
            float floor = ground(pos) + .018f;
            if (pos.z < floor) pos.z = floor;
            Vec3 side = normalize(cross(tangent, cross(up * 1.f + lateral * 1e-3f, tangent)));
            Vec3 normal = side * std::cos(roll * t) + cross(tangent, side) * std::sin(roll * t);
            s.p.push_back(pos);
            s.t.push_back(tangent);
            s.n.push_back(normal);
        }
        for (int i = 0; i <= steps; ++i) {
            Vec3 a = s.p[size_t(std::max(0, i - 1))], b = s.p[size_t(std::min(steps, i + 1))];
            s.t[size_t(i)] = normalize(b - a);
        }
        return s;
    }

    Vec3 along(const std::vector<Vec3>& v, float t) const {
        float x = saturate(t) * float(v.size() - 1);
        size_t i = std::min(size_t(x), v.size() - 2);
        return lerp(v[i], v[i + 1], x - float(i));
    }

    // Overlapping lanceolate chaff hides the stipe near the crown and thins
    // to scattered hair scales along the rachis.
    void chaff(CurveSet& set, Seed key, const Spine& s, float len, float width, int count) {
        for (int i = 0; i < count; ++i) {
            Rng r(key.child("scale", i));
            float t = .34f * std::pow(r.uniform(), 1.9f);
            Vec3 p = along(s.p, t), d = normalize(along(s.t, t)), n = normalize(along(s.n, t));
            float a = r.uniform() * kTwoPi, size = r.range(.006f, .0145f) * (1 - 1.4f * t) * std::min(1.f, len);
            Vec3 e = n * std::cos(a) + cross(d, n) * std::sin(a);
            float flare = r.range(.25f, 1.0f), w = size * r.range(.09f, .16f), tint = r.range(-1, 1);
            Vec3 q = p + e * (width * .8f);
            set.add_strand({q, q + d * (size * .45f) + e * (size * .3f * flare), q + d * size + e * (size * .55f * flare)},
                           {w * .7f, w, w * .06f}, tint);
        }
    }

    void frond(CurveSet& stems, CurveSet& hairs, Seed key, float rank, int order, bool old, Vec3 heart = {}, float size_scale = 1) {
        Rng r(key);
        float heading = order * divergence + r.range(-.42f, .42f);
        float len = size_scale * radius * r.range(.92f, 1.3f) * (old ? .88f : 1 - .1f * (1 - rank));
        // Younger inner fronds stand upright; older whorls recline outward.
        float lift = old ? r.range(-.35f, .16f) : lerpf(1.42f, .78f, rank) + r.range(-.17f, .17f);
        float sag = old ? r.range(.6f, 1.3f) : lerpf(1.3f, 1.62f, rank) + r.range(-.3f, .4f);
        sag += .5f * env.snow_load + .22f * (.3f - std::min(.3f, env.moisture));
        lift -= .25f * env.snow_load;
        float roll = r.range(-.5f, .5f) * (old ? 1.8f : 1);
        Vec3 base = heart + radial(heading) * (size_scale * (.012f + .046f * rank));
        base.z = ground(base) - .012f;
        Spine s = arch(r, base, heading, len, lift, sag, roll);
        float width = r.range(.0021f, .0028f) * std::sqrt(vigor * size_scale);
        std::vector<Vec3> path;
        std::vector<float> widths;
        for (size_t i = 0; i < s.p.size(); i += 3) {
            float t = float(i) / float(s.p.size() - 1);
            path.push_back(s.p[i]);
            widths.push_back(width * (1.25f - .4f * smoothstep(0, .2f, t)) * std::pow(1.04f - t, .62f));
        }
        stems.add_strand(path, widths, r.range(-.5f, .5f));
        chaff(hairs, key, s, len, width, old ? 45 : 150);

        float bare = old ? r.range(.1f, .2f) : r.range(.13f, .19f);
        // Pinna spacing scales with frond length, so count stays near constant.
        int pairs = r.range_int(41, 52);
        float reach = len * r.range(.092f, .112f);
        float shade = r.range(-1, 1), curl = r.range(-.25f, .25f);
        float torn = r.chance(.12f + .7f * env.wind_damage) ? r.range(.5f, .92f) : 2;
        for (int i = 0; i < pairs * 2; ++i) {
            Rng q(key.child("pinna", i));
            float hand = i % 2 ? 1.f : -1.f;
            float u = (i / 2 + .5f * (i % 2) + q.range(-.12f, .12f)) / pairs;
            if (u > torn || q.chance(old ? .34f : .012f + .07f * env.weathering * rank)) continue;
            float t = bare + (1 - bare) * std::pow(std::max(0.f, u), .93f);
            // Broad through the middle with slightly reduced basal pairs and a
            // long, evenly tapered tip.
            float outline = lerpf(.62f, 1, smoothstep(0, .22f, u)) * std::pow(std::max(0.f, 1 - std::pow(u, 2.5f)), .82f);
            float size = reach * outline * q.range(.93f, 1.07f);
            if (size < .0035f) continue;
            Vec3 p = along(s.p, t), d = normalize(along(s.t, t)), n = normalize(along(s.n, t));
            Vec3 side = normalize(cross(n, d)) * hand;
            float sweep = .13f + .5f * u * u + q.range(-.09f, .09f) * (old ? 4 : 1);
            float vee = (old ? -.75f : .2f) + curl * (u - .4f) + q.range(-.2f, .2f) * (old ? 4 : 1);
            Vec3 axis = normalize(side + d * sweep + n * vee);
            // Leaflets twist to overlap like shingles, upper edge outermost.
            Vec3 face = normalize(n + d * (.24f + q.range(-.14f, .14f)) - side * vee);
            InstanceState st;
            st.instance_id = uint32_t(order + 1);
            float tone = clampf(1 + .16f * shade + q.range(-.09f, .09f), .6f, 1.4f) * (.92f + .16f * u);
            bool scorched = !old && rank > .7f && q.chance(.05f + .1f * env.weathering);
            st.tint_scale = scorched ? Vec3{tone * 2.7f, tone * 1.25f, tone * .9f} : Vec3{tone * (1 + .1f * shade), tone, tone * .92f};
            // The waxy cuticle sheds most of the film that wets the ground.
            st.moisture = -.6f * env.moisture;
            float stretch = q.range(.94f, 1.1f);
            // Mirroring keeps every auricle on the tipward margin.
            Mat4 xf = frame_at(p + axis * (width * .4f), axis, face, {size, size * stretch, size});
            Vec3 y{xf.m[1], xf.m[5], xf.m[9]};
            if (dot(y, d) < 0) {
                xf.m[1] = -y.x;
                xf.m[5] = -y.y;
                xf.m[9] = -y.z;
            }
            int id = old ? dead0 + q.range_int(0, dead_variants - 1)
                         : leaf0 + (int(4 + 1.5f * shade) + 4 * q.range_int(0, 2)) % pinna_variants;
            out.instances[size_t(id)].add(xf, st);
        }
    }

    void croziers(CurveSet& hairs) {
        float spring = std::exp(-60 * (env.season - .3f) * (env.season - .3f));
        int count = 2 + int(7 * spring);
        auto coil = strands("Crozier stalks", bright, crozier, false);
        for (int i = 0; i < count; ++i) {
            Seed key = seed.child("crozier", i);
            Rng r(key);
            float heading = i * divergence + 1, height = r.range(.09f, .26f) * vigor, lean = r.range(.05f, .25f);
            Vec3 dir = radial(heading), base = dir * r.range(.01f, .04f);
            base.z = ground(base) - .01f;
            std::vector<Vec3> path;
            std::vector<float> widths;
            Vec3 pos = base;
            for (int k = 0; k <= 8; ++k) {
                float t = k / 8.f;
                pos = base + up * (height * t) + dir * (lean * height * t * t);
                path.push_back(pos);
                widths.push_back(.0036f - .0008f * t);
            }
            float turn = r.range(.012f, .019f);
            for (int k = 1; k <= 26; ++k) {
                float a = k * .42f, rad = turn * std::exp(-.105f * a);
                Vec3 center = pos + dir * turn;
                Vec3 q = center - dir * (rad * std::cos(a)) + up * (rad * std::sin(a));
                path.push_back(q);
                widths.push_back(.0029f * std::exp(-.04f * a));
            }
            coil.add_strand(path, widths);
            for (int k = 0; k < 260; ++k) {
                Rng q(key.child("fuzz", k));
                size_t at = size_t(q.range_int(1, int(path.size()) - 2));
                Vec3 e = q.unit_sphere(), p = path[at] + e * widths[at];
                float size = q.range(.003f, .009f);
                Vec3 drift = q.unit_sphere() * .4f;
                hairs.add_strand({p, p + (e + drift) * size}, {.0006f, .0001f}, q.range(-1, 1));
            }
        }
        out.curves.push_back(std::move(coil));
    }

    void rosette() {
        auto stems = strands("Rachises", rib, stipes, false);
        auto dead = strands("Old rachises", stipe, marcescent, false);
        auto hairs = strands("Basal chaff", papery, scales, true);
        for (int i = 0; i < fronds; ++i) {
            float rank = 1 - (i + .5f) / fronds;
            Seed key = seed.child("frond", i);
            if (Rng(key.child("fate")).chance(.8f * env.burn_severity)) continue;
            frond(stems, hairs, key, std::pow(rank, .8f), i, false);
        }
        // Short offsets divide from the rootstock and break its symmetry.
        for (int k = 0; k < 3; ++k) {
            Seed offset = seed.child("offset", k);
            Rng r(offset);
            float a = k * 2.2f + r.range(-.5f, .5f), d = radius * r.range(.26f, .46f), scale = r.range(.38f, .6f) * (.6f + .6f * env.age);
            int n = r.range_int(7, 13);
            for (int i = 0; i < n; ++i) {
                Seed key = offset.child("frond", i);
                if (Rng(key.child("fate")).chance(.8f * env.burn_severity)) continue;
                frond(stems, hairs, key, 1 - (i + .5f) / n, 200 + k * 40 + i, false, radial(a) * d, scale);
            }
        }
        int old = int(5 + 9 * env.age);
        for (int i = 0; i < old; ++i) frond(dead, hairs, seed.child("old", i), 1, i * 3 + 1, true);
        croziers(hairs);
        // Persistent stipe bases of former years armour the rootstock.
        for (int i = 0; i < 46; ++i) {
            Rng r(seed.child("stub", i));
            Vec3 dir = radial(i * divergence);
            Vec3 a = dir * (.02f + .055f * std::sqrt(i / 46.f));
            a.z = ground(a) - .015f;
            float len = r.range(.025f, .08f), lean = r.range(.4f, 1.4f), w = r.range(.0018f, .0032f);
            Vec3 b = a + normalize(up + dir * lean) * len;
            dead.add_strand({a, a, lerp(a, b, .5f), b, b}, {w, w, w, w * .8f, w * .8f}, r.range(-1, .3f));
            for (int k = 0; k < 34; ++k) {
                Vec3 e = r.unit_sphere(), p = lerp(a, b, r.uniform()) + e * w;
                float size = r.range(.005f, .013f);
                hairs.add_strand({p, p + e * (size * .5f) + up * (size * .3f), p + e * (size * .6f) + up * (size * .9f)}, {.0009f, .0013f, .0001f}, r.range(-1, 1));
            }
        }
        out.curves.push_back(std::move(stems));
        out.curves.push_back(std::move(dead));
        out.curves.push_back(std::move(hairs));
    }

    void mound() {
        Mesh m;
        m.name = "Duff mound";
        m.default_material = mould;
        m.default_part = duff;
        float span = radius * 1.32f;
        int n = int(2 * span / .0155f);
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{span * (2.f * i / n - 1), span * (2.f * j / n - 1), 0};
                p.z = ground(p);
                m.positions.push_back(p);
                m.attrs.push_back({.sky_exposure = .5f, .color_jitter = clampf(1.7f * gradient_noise(p * 12), -1, 1)});
                if (i && j) {
                    uint32_t k = uint32_t(m.positions.size()) - 1, w = uint32_t(n) + 1;
                    m.indices.insert(m.indices.end(), {k - w - 1, k - w, k, k - w - 1, k, k - 1});
                }
            }
        geom_ops::compute_normals(m);
        out.meshes.push_back(std::move(m));
    }

    Vec3 normal(Vec3 p) const {
        constexpr float e = .012f;
        float dx = ground(p + Vec3{e, 0, 0}) - ground(p - Vec3{e, 0, 0});
        float dy = ground(p + Vec3{0, e, 0}) - ground(p - Vec3{0, e, 0});
        return normalize(Vec3{-dx, -dy, 2 * e});
    }

    void carpet() {
        // Feather moss: short fronds with tiny leaves in overlapping tufts.
        for (int i = 0; i < moss_variants; ++i) {
            auto pile = strands("Moss shoots", cushion, moss, true);
            Seed key = seed.child("moss", i);
            for (int j = 0; j < 62; ++j) {
                Rng r(key.child("shoot", j));
                Vec2 d = r.disk();
                Vec3 a{d.x * .026f, d.y * .026f, -.004f}, dir = radial(r.uniform() * kTwoPi);
                float len = r.range(.009f, .022f), splay = r.range(.2f, 1.1f), tint = r.range(-.8f, .8f);
                Vec3 b = a + (up + dir * splay) * len;
                pile.add_strand({a, lerp(a, b, .6f) + up * .001f, b}, {.0006f, .0005f, .0002f}, tint);
                Vec3 side = normalize(cross(b - a, up + dir * .1f));
                for (int k = 0; k < 8; ++k) {
                    float t = .25f + .72f * k / 8.f, w = .0046f * (1.15f - t);
                    Vec3 q = lerp(a, b, t), e = side * (k % 2 ? w : -w) + (b - a) * .16f;
                    pile.add_strand({q, q + e}, {.00062f, .00012f}, tint + .2f);
                }
            }
            Prototype p;
            p.name = "Moss tuft " + std::to_string(i);
            p.curves.push_back(std::move(pile));
            prototype(std::move(p), i, moss0);
        }
        float span = radius * 1.12f;
        auto points = geom_ops::poisson_disk(seed.child("carpet"), {-span, -span}, {span, span}, .0225f);
        for (size_t i = 0; i < points.size(); ++i) {
            Rng r(seed.child("tuft", i));
            Vec3 p{points[i].x, points[i].y, 0};
            p.z = ground(p);
            float patch = gradient_noise(p * 3.1f + Vec3{4, 1, 7}) + .4f * gradient_noise(p * 9.f);
            float cover = smoothstep(-.34f, .1f, patch + .3f * (env.moisture - .25f)) * density;
            float fringe = 1 - smoothstep(.66f, 1.1f, length(Vec2{p.x, p.y}) / radius + .45f * patch);
            if (p.z < .002f || !r.chance(.94f * cover * fringe)) continue;
            Vec3 n = normal(p);
            Vec3 axis = radial(r.uniform() * kTwoPi);
            axis = normalize(axis - n * dot(axis, n));
            float size = r.range(.75f, 1.5f), tone = r.range(.72f, 1.2f) * (1 + .3f * patch);
            InstanceState s;
            s.tint_scale = Vec3{tone, tone, tone * .85f};
            out.instances[size_t(moss0 + r.range_int(0, moss_variants - 1))].add(frame_at(p, axis, n, Vec3(size)), s);
        }
    }

    void debris() {
        for (int i = 0; i < litter_variants; ++i) {
            auto fall = strands("Needle fall", needle, windfall, true);
            Seed key = seed.child("needles", i);
            for (int j = 0; j < 34; ++j) {
                Rng r(key.child(j));
                Vec2 d = r.disk();
                Vec3 a{d.x * .05f, d.y * .05f, r.range(.001f, .006f)}, dir = radial(r.uniform() * kTwoPi);
                float len = r.range(.014f, .026f), tilt = r.range(-.12f, .22f);
                Vec3 b = a + (dir + up * tilt) * len;
                fall.add_strand({a, lerp(a, b, .5f) + up * .0007f, b}, {.0006f, .0007f, .0002f}, r.range(-1, 1));
            }
            Prototype p;
            p.name = "Needle litter " + std::to_string(i);
            p.curves.push_back(std::move(fall));
            prototype(std::move(p), i, litter0);
        }
        int count = int(radius * radius * 2300);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("fall", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * radius * 1.25f, d.y * radius * 1.25f, 0};
            if (r.chance(smoothstep(.55f, 1.22f, 1.25f * length(d)))) continue;
            p.z = std::max(0.f, ground(p));
            Vec3 n = normal(p), axis = radial(r.uniform() * kTwoPi);
            axis = normalize(axis - n * dot(axis, n));
            float tone = r.range(.4f, 1.25f), size = r.range(.8f, 1.25f);
            InstanceState s;
            s.tint_scale = Vec3{tone, tone * .95f, tone * .9f};
            float loft = r.chance(.3f) ? .012f : .001f;
            out.instances[size_t(litter0 + r.range_int(0, litter_variants - 1))].add(frame_at(p + n * loft, axis, n, Vec3(size)), s);
        }
        auto sticks = strands("Fallen twigs", wood, windfall, false);
        for (int i = 0; i < 44; ++i) {
            Rng r(seed.child("stick", i));
            float a = r.uniform() * kTwoPi, dist = radius * r.range(.3f, 1.02f), yaw = r.uniform() * kTwoPi;
            float len = r.range(.05f, .3f), w = r.range(.0011f, .0052f), tint = r.range(-.8f, .6f);
            std::vector<Vec3> path;
            std::vector<float> widths;
            Vec3 center = radial(a) * dist, dir = radial(yaw), across{-dir.y, dir.x, 0};
            float bow = r.range(-.12f, .12f);
            for (int k = 0; k <= 5; ++k) {
                float t = k / 5.f;
                Vec3 p = center + dir * (len * (t - .5f)) + across * (bow * len * std::sin(kPi * t));
                if (length(Vec2{p.x, p.y}) > radius * 1.12f) continue;
                p.z = ground(p) + w * .6f + .004f;
                path.push_back(p);
                widths.push_back(w * (1 - .5f * t));
            }
            sticks.add_strand(path, widths, tint);
        }
        out.curves.push_back(std::move(sticks));
    }

    // Trefoil sorrel is the constant companion of sword fern in wet forest.
    void companions() {
        for (int i = 0; i < sorrel_variants; ++i) {
            Mesh m;
            m.name = "Sorrel trefoil";
            m.default_material = clover;
            m.default_part = sorrel;
            m.double_sided = true;
            auto stem = strands("Sorrel petiole", clover, sorrel, true);
            Seed key = seed.child("sorrel", i);
            Rng r(key);
            float height = r.range(.045f, .085f), lean = r.range(-.02f, .02f), fold = r.range(.1f, .6f);
            Vec3 top{lean, .3f * lean, height};
            stem.add_strand({{0, 0, -.01f}, {lean * .3f, 0, height * .55f}, top}, {.0007f, .0006f, .0005f});
            float size = r.range(.014f, .02f);
            for (int j = 0; j < 3; ++j) {
                Vec3 d = radial(j * kTwoPi / 3 + .3f * i), side{-d.y, d.x, 0};
                float tint = r.range(-.6f, .6f);
                for (int k = 0; k <= 7; ++k)
                    for (int l = -3; l <= 3; ++l) {
                        float t = k / 7.f, u = l / 3.f, v = std::abs(u);
                        // Obcordate outline: widest near the notched apex.
                        float w = .62f * std::pow(t, .75f) * std::sqrt(std::max(0.f, 1.06f - std::pow(t, 6.f)));
                        float x = t * (1 + .16f * std::sin(kPi * std::min(1.f, v * 1.15f)) * t * t - .05f * v);
                        float z = -fold * v * w * .8f - .1f * t * t;
                        m.positions.push_back(top + (d * x + side * (u * w) + up * z) * size);
                        m.uvs.push_back({.5f + .5f * u, .3f + .4f * t});
                        m.attrs.push_back({.sky_exposure = .6f, .color_jitter = clampf(tint + (l ? 0 : .4f), -1, 1)});
                        if (k && l > -3) {
                            uint32_t n = uint32_t(m.positions.size()) - 1;
                            m.indices.insert(m.indices.end(), {n - 8, n - 1, n, n - 8, n, n - 7});
                        }
                    }
            }
            geom_ops::compute_normals(m);
            Prototype p;
            p.name = "Oxalis leaf " + std::to_string(i);
            p.meshes.push_back(std::move(m));
            p.curves.push_back(std::move(stem));
            prototype(std::move(p), i, sorrel0);
        }
        int count = int(radius * radius * 900 * (.35f + env.moisture) * density);
        for (int i = 0; i < count; ++i) {
            Rng r(seed.child("trefoil", i));
            Vec2 d = r.disk();
            Vec3 p{d.x * radius * 1.06f, d.y * radius * 1.06f, 0};
            float patch = gradient_noise(p * 2.3f + Vec3{9, 2, 5});
            p.z = ground(p);
            if (p.z < .002f || length(d) < .3f || !r.chance(smoothstep(.0f, .3f, patch))) continue;
            float yaw = r.uniform() * kTwoPi, size = r.range(.6f, 1.2f), tone = r.range(.75f, 1.2f);
            Vec3 n = normalize(up + r.unit_sphere() * .2f), axis = radial(yaw);
            axis = normalize(axis - n * dot(axis, n));
            InstanceState s;
            s.tint_scale = Vec3{tone, tone, tone};
            out.instances[size_t(sorrel0 + r.range_int(0, sorrel_variants - 1))].add(frame_at(p, axis, n, Vec3(size)), s);
        }
    }

    void grow() {
        auto& h = out.terrain_hint;
        h.preferred_target_z = radius * .3f;
        h.preferred_camera_dist = 2.9f;
        h.slope_deg = 0;
        h.relief_amplitude = 0;
        h.ground_material = mat_id(B::PineDuffLitter);
        h.accent_material = mat_id(B::PineDuffLitter);
        h.accent_radius = 0;
        h.grass_density = .8f;
        CutoutVolume pad;
        pad.half_extents = {radius * .5f, radius * .5f, 1};
        pad.blend_width = .8f;
        pad.surface_material = mat_id(B::PineDuffLitter);
        out.cutouts.push_back(pad);
        leaves();
        rosette();
        mound();
        carpet();
        debris();
        companions();
        out.estimated_mass_kg = 7.5 * vigor * vigor;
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
    out.asset_name = "fern_cluster";
    out.category = "vegetation.understory";
    Fern(out, env, seed, params).grow();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("fern_cluster", "vegetation.understory", "Western sword fern rosette on a mossy duff mound (Polystichum munitum)", generate)
