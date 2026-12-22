#include "sierra/geom_ops.hpp"
#include "sierra/plugin.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace sierra;
using B = BuiltinMaterial;
constexpr Vec3 X{1, 0, 0};

struct Yard {
    AssetGeometry& asset;
    Seed seed;
    const EnvState& env;
    const AssetParams& params;
    std::deque<Mesh> shop{}; // Stable addresses while several parts are open
    float wear = saturate(.2f * env.age + .85f * env.weathering);

    MaterialId finish(const char* name, Vec3 rgb, float nir, float rough, float metal = 0,
                      B base = B::StandingSeamSteel) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.roughness = rough;
        m.metallic = metal;
        m.mat_class = metal > .5f ? MaterialClass::Conductor : MaterialClass::OpaqueDielectric;
        if (metal < .3f) {
            m.anisotropy = 0;
            m.weathering_tint = rgb * .45f + Vec3{.034f, .026f, .018f};
        }
        return asset.custom_materials.register_material(m);
    }
    Mesh& group(const char* name, PartId part) {
        auto& m = shop.emplace_back();
        m.name = name;
        m.default_part = part;
        return m;
    }
    InstanceGroup stock(Prototype p) {
        InstanceGroup g;
        g.prototype_index = asset.add_prototype(std::move(p));
        return g;
    }
    void place(InstanceGroup& g) {
        if (g.count()) asset.instances.push_back(std::move(g));
    }

    // Crushed rock with flat cleavage faces.
    Mesh chip(Seed key, float size, int detail, MaterialId mat, PartId part) const {
        Rng r(key.child("shape"));
        RockOptions o;
        o.subdivisions = detail;
        o.fracture_planes = 9;
        o.fracture_strength = .56f;
        o.ridge_strength = .24f;
        o.micro_roughness = .05f;
        o.flatten_bottom = .06f;
        o.material = mat;
        o.part = part;
        float b = r.range(.62f, .98f), c = r.range(.46f, .8f);
        Mesh rock = geom_ops::make_displaced_rock(key, Vec3{1, b, c} * (.5f * size), o), m;
        m.default_material = mat;
        m.default_part = part;
        for (auto i : rock.indices) {
            m.indices.push_back(m.positions.size());
            m.positions.push_back(rock.positions[i]);
        }
        geom_ops::compute_normals(m);
        return m;
    }
    // A raft of loose stone about one size class wide, laid tangent to the
    // slope. Overlapping rafts hide their own outlines.
    Prototype raft(Seed key, float radius, int count, float lo, float hi, MaterialId mat, PartId part) const {
        Prototype p;
        p.name = "Loose aggregate";
        Mesh& m = p.meshes.emplace_back();
        for (int i = 0; i < count; ++i) {
            Seed k = key.child("stone", i);
            Rng r(k);
            Vec2 d = r.disk() * radius;
            float s = lo * std::pow(hi / lo, std::pow(r.uniform(), 1.9f));
            float yaw = r.uniform() * kTwoPi, tilt = r.range(-.7f, .7f), tone = r.range(-.95f, .8f);
            geom_ops::append_mesh(m, chip(k, s, s > .55f * hi ? 1 : 0, mat, part),
                                  Mat4::translation({d.x, d.y, .14f * s}) * Mat4::rotation_z(yaw) *
                                      Mat4::rotation_x(tilt),
                                  tone);
        }
        return p;
    }
    void assemble() {
        for (auto& m : shop)
            if (!m.empty()) asset.meshes.push_back(std::move(m));
        shop.clear();
    }
    void seal() {
        for (auto& m : asset.meshes) {
            m.positions.shrink_to_fit();
            m.normals.shrink_to_fit();
            m.tangents.shrink_to_fit();
            m.uvs.shrink_to_fit();
            m.attrs.shrink_to_fit();
            m.indices.shrink_to_fit();
            m.vertex_albedo.shrink_to_fit();
            m.face_materials.shrink_to_fit();
            m.face_parts.shrink_to_fit();
        }
        asset.bounds = geom_ops::compute_asset_bounds(asset);
    }
};

struct Stockpile : Yard {
    float radius = clampf(params.get_float("diameter", 14) * .5f, 3, 24);
    float height = clampf(params.get_float("height", 5.2f), 1, .8f * radius);
    float ridge = clampf(params.get_float("ridge", .95f), 0, radius * .6f);
    bool bitten = params.get_float("loader_bite", 1) > .5f;
    // The angle of repose fixes the flank, the ridge lies along +X.
    float repose = height / (radius - .5f);
    float gate = .42f; // Loader heading off +Y
    Vec3 shift = Rng(seed.child("grain")).unit_sphere() * 37;

    PartId pile = asset.register_part("Crushed stone stockpile", "structure.stockpile");
    PartId clast = asset.register_part("Segregated coarse aggregate", "geology.talus");
    PartId floor = asset.register_part("Compacted quarry floor", "ground.gravel");
    PartId ruts = asset.register_part("Loader tire tracks", "ground.track");
    Vec3 tone = clamp(Vec3{params.get_float("stone_r", .104f), params.get_float("stone_g", .105f),
                           params.get_float("stone_b", .106f)},
                      .02f, .7f);
    MaterialId stone = mineral("crushed_quarry_stone", tone, 1.17f * tone.x, 46);
    MaterialId fines = mineral("stone_screenings", tone * .92f, 1.1f * tone.x, 34, B::GravelRoad);

    MaterialId mineral(const char* name, Vec3 rgb, float nir, float scale, B base = B::SierraGranite) {
        auto m = asset.custom_materials.get(mat_id(base));
        m.name = name;
        m.reflectance = Spectrum12::from_rgb_and_nir(rgb, nir);
        m.bump_scale = scale;
        // Washed quarry stone carries no lichen, so use sandy grain here.
        m.micro_detail = base == B::GravelRoad ? MicroDetailType::SoilGravel : MicroDetailType::LimeMortar;
        m.roughness = .92f;
        m.weathering_tint = rgb * Vec3{.62f, .56f, .47f};
        m.density_kg_m3 = 1650;
        return asset.custom_materials.register_material(m);
    }

    // Loader frame: s runs into the pile from the toe, t across the bucket.
    Vec2 bite_frame(float x, float y) const {
        Vec3 in{-std::sin(gate), -std::cos(gate), 0};
        Vec3 toe = -in * (radius + .1f);
        Vec3 d = Vec3{x, y, 0} - toe;
        return {dot(d, in), dot(d, Vec3{-in.y, in.x, 0})};
    }
    float cone(Vec3 p) const {
        Vec3 q = p + Vec3{gradient_noise(p * .31f + shift), gradient_noise(p * .31f - shift), 0} * (.052f * radius);
        float dx = std::max(0.f, std::abs(q.x) - ridge);
        // A truck-dumped second cone leaves the crest saddled and lopsided.
        float crest = height * (1 - .105f * smoothstep(-.2f, 1, q.x / std::max(ridge, .1f)) +
                                .045f * gradient_noise(q * .9f + shift));
        float d = std::hypot(dx, q.y);
        float h = crest - repose * (std::hypot(d, .55f) - .33f);
        // Grains avalanche in tongues that widen and slow toward the toe.
        float bearing = std::atan2(q.y, q.x);
        Vec3 lane{std::cos(bearing) * 5.2f, std::sin(bearing) * 5.2f, .22f * d};
        float run = smoothstep(.7f, 4.6f, d);
        h += run * (.085f * gradient_noise(lane + shift) + .036f * gradient_noise(lane * 2.7f + shift));
        // Runout flattens the last decimetres.
        float k = .42f;
        float t = saturate(.5f + .5f * h / k);
        return h * t + k * t * (1 - t) - .012f;
    }
    float ground(Vec3 p) const {
        return .028f + .024f * fbm(p * .5f + shift, 3) + .011f * gradient_noise(p * 3.1f + shift);
    }
    struct Sample {
        float z, bite, pile;
    };
    Sample surface(float x, float y) const {
        Vec3 p{x, y, 0};
        float base = ground(p), top = base + std::max(0.f, cone(p));
        if (!bitten) return {top, 0, top - base};
        Vec2 b = bite_frame(x, y);
        float ragged = .13f * gradient_noise(p * 1.4f + shift) + .06f * gradient_noise(p * 4.3f);
        float side = std::max(0.f, std::abs(b.y) - 1.72f - ragged);
        float in = std::max(0.f, b.x - .36f * radius - ragged + .16f * b.y * b.y);
        float d = std::hypot(side, in);
        // The undercut face stands steeper than repose until it ravels.
        float lip = 1.72f * d - .34f * (1 - std::exp(-1.8f * d));
        float cut = base - .012f + std::max(0.f, lip) + .03f * gradient_noise(p * 5) * saturate(d * 2);
        float carved = std::min(top, cut);
        // Bucket teeth score the swept floor.
        if (d < .05f && b.x > .4f)
            carved += .008f * std::sin(kTwoPi * b.y / .29f) * smoothstep(.4f, 1.2f, b.x);
        return {carved, smoothstep(.01f, .16f, top - carved) * smoothstep(-.4f, .5f, b.x), top - base};
    }
    float edge(Vec3 p) const {
        float r = length(Vec2{p.x, p.y});
        float a = std::atan2(p.y, p.x);
        Vec3 ring{std::cos(a) * 2.1f, std::sin(a) * 2.1f, 0};
        float lane = std::exp(-std::pow((a - kHalfPi + gate) / .5f, 2.f));
        float reach = radius + 1.7f + (bitten ? 2.1f * lane : 0.f) + 1.05f * fbm(ring + shift, 3) + .26f * gradient_noise(p * 1.9f);
        return reach - r;
    }

    void mound() {
        Mesh& g = group("Stockpile and swept pad", pile);
        Mesh& m = g;
        m.default_material = fines;
        float half = radius + 4.6f;
        int n = std::clamp(int(2 * half / .072f), 120, 360);
        std::vector<float> trim;
        std::vector<uint32_t> slot;
        for (int j = 0; j <= n; ++j)
            for (int i = 0; i <= n; ++i) {
                Vec3 p{(2.f * i / n - 1) * half, (2.f * j / n - 1) * half, 0};
                auto s = surface(p.x, p.y);
                float rim = edge(p);
                trim.push_back(rim);
                slot.push_back(m.positions.size());
                if (rim < -.34f) continue;
                p.z = s.z - .075f * smoothstep(1.5f, -.25f, rim);
                float d = std::hypot(std::max(0.f, std::abs(p.x) - ridge), p.y);
                float bearing = std::atan2(p.y, p.x);
                Vec3 lane{std::cos(bearing) * 8, std::sin(bearing) * 8, .13f * d};
                float flank = smoothstep(.08f, .5f, s.pile);
                float streak = gradient_noise(lane + shift) + .55f * gradient_noise(lane * 2.4f + shift);
                float patch = fbm(p * .6f + shift, 3);
                float shade = 1 + flank * (.3f * streak + .12f * patch) - .2f * s.bite;
                Vec3 rgb = tone * shade;
                // Traffic pulverizes the floor to pale flour, damp in the ruts.
                Vec3 flour = Vec3{.172f, .15f, .12f} * (1 + .34f * patch + .16f * gradient_noise(p * 2.6f));
                rgb = lerp(flour, rgb, flank);
                rgb = lerp(Vec3{.185f, .162f, .134f}, rgb, smoothstep(.1f, 1.9f, rim));
                SurfaceAttrs a;
                a.moisture = saturate(env.moisture * (.2f + .45f * s.bite + .3f * streak * flank));
                m.positions.push_back(p);
                m.uvs.push_back({p.x, p.y});
                m.attrs.push_back(a);
                m.vertex_albedo.emplace_back(rgb, 1.16f * rgb.x);
            }
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                uint32_t a = j * (n + 1) + i, b = a + 1, d = a + n + 1, c = d + 1;
                if (std::max({trim[a], trim[b], trim[c], trim[d]}) < -.12f || std::min({trim[a], trim[b], trim[c], trim[d]}) < -.33f) continue;
                a = slot[a], b = slot[b], c = slot[c], d = slot[d];
                PartId part = m.positions[a].z > .16f ? pile : floor;
                if ((i + j) % 2) m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
                else m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
                m.face_parts.insert(m.face_parts.end(), {part, part});
            }
        geom_ops::compute_tangents(m);
    }

    // Twin L-3 tires print staggered lugs with squeezed shoulders.
    void track(Vec3 from, Vec3 mid, Vec3 to, float offset) {
        Mesh& m = group("Tire track", ruts);
        m.default_material = fines;
        float len = length(mid - from) + length(to - mid);
        int ny = std::max(8, int(len / .032f));
        constexpr int nx = 28;
        constexpr float half = .47f;
        float run = 0;
        Vec3 last = from;
        for (int j = 0; j <= ny; ++j) {
            float v = float(j) / ny;
            Vec3 c = lerp(lerp(from, mid, v), lerp(mid, to, v), v);
            Vec3 dir = normalize(lerp(mid - from, to - mid, v)), side{-dir.y, dir.x, 0};
            run += length(c - last);
            last = c;
            float fade = smoothstep(0, .1f, v) * smoothstep(1, .58f, v);
            for (int i = 0; i <= nx; ++i) {
                float u = 2.f * i / nx - 1;
                Vec3 p = c + side * (offset + u * half);
                float worn = saturate(.75f + .8f * gradient_noise(p * 1.1f + shift));
                float inside = smoothstep(.72f, .64f, std::abs(u));
                float phase = run / .235f + .62f * std::abs(u) + (u > 0 ? .5f : 0);
                float lug = smoothstep(-.25f, .3f, std::sin(kTwoPi * phase)) * inside;
                float shoulder = std::exp(-std::pow((std::abs(u) - .79f) / .085f, 2.f));
                float press = fade * worn * (.004f * shoulder - .013f * inside + .017f * lug);
                float skirt = smoothstep(.8f, 1, std::abs(u)) + smoothstep(.03f, 0, std::min(v, 1 - v));
                p.z = surface(p.x, p.y).z - .075f * smoothstep(1.5f, -.25f, edge(p)) + .024f * (.45f + .55f * fade) + press - .05f * skirt;
                float tint = 1 + fade * worn * (.2f * lug * inside - .72f * inside - .1f * shoulder) +
                             .18f * gradient_noise(p * 2.6f);
                Vec3 rgb = Vec3{.165f, .143f, .114f} * tint;
                SurfaceAttrs a;
                a.moisture = env.moisture * .5f * inside * (1 - lug);
                m.positions.push_back(p);
                m.uvs.push_back({u * half, run});
                m.attrs.push_back(a);
                m.vertex_albedo.emplace_back(rgb, 1.16f * rgb.x);
                if (i == nx || j == ny) continue;
                uint32_t a0 = j * (nx + 1) + i, b0 = a0 + 1, d0 = a0 + nx + 1, c0 = d0 + 1;
                m.indices.insert(m.indices.end(), {a0, d0, c0, a0, c0, b0});
            }
        }
        geom_ops::compute_tangents(m);
    }
    void traffic() {
        if (!bitten) return;
        Vec3 in{-std::sin(gate), -std::cos(gate), 0}, across{in.y, -in.x, 0};
        Vec3 face = -in * (radius * .78f);
        Vec3 out = -in * (radius + 3.6f);
        for (float s : {-1.08f, 1.08f}) {
            track(face, lerp(face, out, .5f), out, s);
            track(face - in * 1.4f, out + in * 1.5f, out * .84f + across * 4.4f, s * .97f);
        }
    }

    Mat4 lay(Vec3 p, float yaw, Vec3 scale) const {
        constexpr float e = .09f;
        p.z = surface(p.x, p.y).z;
        float dx = surface(p.x + e, p.y).z - surface(p.x - e, p.y).z;
        float dy = surface(p.x, p.y + e).z - surface(p.x, p.y - e).z;
        Vec3 n = normalize(Vec3{-dx, -dy, 2 * e});
        auto f = Basis::from_normal(n);
        return Mat4::from_basis(f.tangent, f.bitangent, f.normal, p) * Mat4::rotation_z(yaw) * Mat4::scale(scale);
    }
    void scatter() {
        std::array<InstanceGroup, 5> fine, coarse;
        std::array<InstanceGroup, 7> cobble;
        for (int i = 0; i < 5; ++i) {
            fine[i] = stock(raft(seed.child("fine", i), .23f, 46, .012f, .045f, stone, pile));
            coarse[i] = stock(raft(seed.child("coarse", i), .27f, 26, .034f, .13f, stone, pile));
        }
        for (int i = 0; i < 7; ++i) {
            Prototype p;
            p.name = "Oversize clast";
            p.meshes.push_back(chip(seed.child("cobble", i), 1, 2, stone, clast));
            cobble[i] = stock(std::move(p));
        }
        float reach = radius + 3.9f;
        auto sites = geom_ops::poisson_disk(seed.child("rafts"), Vec2(-reach), Vec2(reach), .15f);
        for (size_t i = 0; i < sites.size(); ++i) {
            Rng r(seed.child("raft", i));
            Vec3 p{sites[i].x, sites[i].y, 0};
            auto s = surface(p.x, p.y);
            if (edge(p) < .25f) continue;
            float bearing = std::atan2(p.y, p.x);
            float d = std::hypot(std::max(0.f, std::abs(p.x) - ridge), p.y);
            Vec3 lane{std::cos(bearing) * 7, std::sin(bearing) * 7, .16f * d};
            float streak = gradient_noise(lane + shift);
            float up = saturate(s.z / height);
            float loose = smoothstep(.02f, .3f, s.pile);
            float swept = smoothstep(.1f, .7f, s.bite) * smoothstep(.3f, .05f, s.z);
            float keep = lerpf(.13f + .22f * smoothstep(2, 0, std::hypot(p.x, p.y) - radius), .96f, loose);
            float yaw = r.uniform() * kTwoPi, pick = r.uniform(), size = r.range(.8f, 1.2f);
            float gray = r.range(.84f, 1.13f);
            if (r.uniform() > keep * (1 - .8f * swept)) continue;
            // Large stones outrun the fines, so the lower third is openwork.
            bool big = pick < smoothstep(.62f, .04f, up + .34f * streak) * loose + .12f;
            float shade = gray * (1 + .26f * streak) * (1 - .22f * s.bite);
            InstanceState st;
            st.tint_scale = Vec3{shade, shade * (1 - .012f * pick), shade * (1 - .04f * pick)};
            st.nir_scale = shade;
            st.moisture = .3f * env.moisture * s.bite;
            (big ? coarse : fine)[r.range_int(0, 4)].add(lay(p, yaw, Vec3(size)), st);
        }
        auto boulder = [&](Seed key, Vec3 p, float size) {
            Rng r(key);
            float yaw = r.uniform() * kTwoPi, tip = r.range(-.5f, .5f), flat = r.range(.7f, 1.f);
            float shade = r.range(.7f, 1.16f);
            InstanceState st;
            st.tint_scale = Vec3{shade, shade * .985f, shade * .955f};
            st.nir_scale = shade;
            p.z = surface(p.x, p.y).z + .19f * size;
            cobble[r.range_int(0, 6)].add(Mat4::translation(p) * Mat4::rotation_z(yaw) * Mat4::rotation_x(tip) *
                                              Mat4::scale({size, size, size * flat}),
                                          st);
        };
        for (int i = 0; i < 1500; ++i) {
            Seed key = seed.child("toe", i);
            Rng r(key);
            float a = r.uniform() * kTwoPi, u = r.uniform(), out = r.normal(0, .5f);
            float size = .07f + .25f * std::pow(u, 5.f);
            Vec3 dir{std::cos(a), std::sin(a), 0};
            Vec3 p = dir * (radius - .55f + out + .9f * (size - .07f)) + X * (dir.x > 0 ? ridge : -ridge) * .7f;
            if (surface(p.x, p.y).bite > .3f || edge(p) < .2f) continue;
            if (gradient_noise(dir * 3.4f + shift) + .35f < r.uniform() * .7f) continue;
            boulder(key.child("body"), p, size);
        }
        // Stones shed from the undercut face onto the bucket floor.
        for (int i = 0; bitten && i < 150; ++i) {
            Seed key = seed.child("ravel", i);
            Rng r(key);
            float t = r.normal(0, .85f), s = .35f * radius - std::abs(r.normal(0, .34f));
            float size = .05f + .16f * std::pow(r.uniform(), 3.f);
            Vec3 in{-std::sin(gate), -std::cos(gate), 0};
            boulder(key.child("body"), -in * (radius + .1f) + in * s + Vec3{-in.y, in.x, 0} * t, size);
        }
        for (auto& g : fine) place(g);
        for (auto& g : coarse) place(g);
        for (auto& g : cobble) place(g);
    }

    void build() {
        CutoutVolume pad;
        pad.half_extents = {radius + ridge * .5f + 1.4f, radius + 1.4f, 1};
        pad.blend_width = 3.5f;
        pad.surface_material = mat_id(B::GravelRoad);
        asset.cutouts.push_back(pad);
        auto& t = asset.terrain_hint;
        t.patch_radius = radius * 3.4f;
        t.ground_material = t.accent_material = mat_id(B::GravelRoad);
        t.accent_radius = radius * 1.3f;
        t.relief_amplitude = .34f;
        t.slope_deg = 1.1f;
        t.grass_density = .12f * (1 - env.burn_severity);
        t.preferred_camera_dist = 25.f * radius / 7;
        t.preferred_target_z = .36f * height;
        mound();
        traffic();
        scatter();
        assemble();
        AttrBakeOptions bake;
        bake.ao_radius = .6f;
        geom_ops::populate_surface_attrs(asset, bake);
        for (auto& p : asset.prototypes)
            for (auto& m : p.meshes)
                for (auto& a : m.attrs) a.height_above_ground = 1;
        asset.estimated_mass_kg = 1650. * kPi / 3 * radius * radius * height * (bitten ? .96 : 1);
        seal();
    }
};

bool generate(Seed seed, const AssetParams& params, const EnvState& env, AssetGeometry& asset) {
    asset = {};
    asset.asset_name = "gravel_stockpile_mound";
    asset.category = "structure.mining";
    Stockpile{{asset, seed, env, params}}.build();
    return true;
}
} // namespace

SIERRA_DEFINE_ASSET("gravel_stockpile_mound", "structure.mining",
                    "Angle-of-repose crushed stone stockpile with a loader bite, tire tracks and segregated toe",
                    generate)
