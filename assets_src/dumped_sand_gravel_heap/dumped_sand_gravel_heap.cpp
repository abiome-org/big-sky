#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Tipped load of sand or gravel. The skirt sinks below grade, so the heap meets sloping ground without a rim.
// Parameters: kind (sand or gravel), volume in cubic metres (0.8 to 8), shovel (0 omits it).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "dumped_sand_gravel_heap", "object.industrial", seed, env);
    auto part = kit.part("Heap", "object.industrial"), tool = kit.part("Shovel", "object.industrial");
    Rng r(seed.child("heap"));
    bool gravel = in.get_string("kind", r.chance(.45f) ? "gravel" : "sand") == "gravel";
    float volume = clampf(in.get_float("volume", 2.6f), .8f, 8), repose = gravel ? .7f : .6f, damp = saturate(env.moisture);
    float R = std::cbrt(3 * volume / (kPi * repose * .8f));
    Vec3 n = r.unit_sphere() * 11;
    float bite = r.range(.6f, 2.4f), ridge = r.range(-.4f, .4f);
    // Tipping leaves a short ridge, slumps and a scoop where people dig.
    auto height = [&](Vec2 p) {
        Vec2 q{p.x * std::cos(ridge) + p.y * std::sin(ridge), p.y * std::cos(ridge) - p.x * std::sin(ridge)};
        q.x = std::copysign(std::max(0.f, std::abs(q.x) - .22f * R), q.x);
        float a = std::atan2(q.y, q.x), rim = R * (.9f + .13f * gradient_noise({1.3f * std::cos(a), 1.3f * std::sin(a), n.x}) + .05f * gradient_noise({4 * std::cos(a), 4 * std::sin(a), n.y}));
        float d = length(q), h = repose * (rim - d);
        float peak = repose * R * .74f;
        h = peak - std::log1p(std::exp((peak - h) / (.09f * R))) * .09f * R; // rounded crown
        float foot = .1f * R * repose;
        if (h < foot) h = lerpf(h, foot * .5f * (h / foot + 1) * .5f, .5f); // run-out at the toe
        Vec2 dig{.72f * R * std::cos(bite), .72f * R * std::sin(bite)};
        h -= .62f * std::max(0.f, h) * (1 - smoothstep(0, .55f * R, length(p - dig)));
        h += .035f * fbm({p.x * 2.6f, p.y * 2.6f, n.z}, 4) * R * .5f + (gravel ? .014f : .004f) * gradient_noise({p.x * 19, p.y * 19, n.x});
        return h;
    };
    float s = kit.salt("aggregate");
    M mat = kit.skin(gravel ? "loose_gravel" : "loose_sand", B::SierraSoil, gravel ? Vec3{.2f, .185f, .16f} : Vec3{.235f, .162f, .09f}, .4f, .95f, [=](Vec2 p) {
        float broad = cloud(p, 1.4f, s), run = noise(p, 5, 5, s + 1);
        float wet = saturate(damp * .7f + .5f * broad);
        if (!gravel) {
            float grain = noise(p, 460, 460, s + 2), ripple = cloud(p, 26, s + 3), stone = smoothstep(.55f, .62f, noise(p, 48, 48, s + 4));
            Vec3 c = Vec3{.235f, .162f, .09f} * (1 + .22f * broad + .14f * run + .14f * grain + .2f * ripple);
            c = lerp(c, {.2f, .17f, .135f}, stone);
            return Skin{c * (1 - .42f * wet), .42f * (1 - .4f * wet), .95f - .25f * wet, 0, {.18f * grain + .35f * ripple + .4f * stone, .18f * noise(p, 430, 430, s + 6) + .3f * cloud(p, 24, s + 7)}};
        }
        // Stones as Voronoi cells of two sizes, each with its own rock colour and tilt.
        Skin out;
        float best = -1;
        for (float f : {34.f, 62.f}) {
            Vec2 w = worley_noise({p.x * f, p.y * f, s + f});
            float edge = saturate((w.y - w.x) * 2.4f), h = edge * (f < 50 ? 1.f : .72f);
            if (h < best) continue;
            best = h;
            float tone = noise(p, f * .5f, f * .5f, s + 9), hue = noise(p, f * .33f, f * .33f, s + 12);
            Vec3 c = lerp(Vec3{.2f, .185f, .165f}, hue > 0 ? Vec3{.25f, .18f, .12f} : Vec3{.13f, .135f, .14f}, saturate(1.6f * std::abs(hue))) * (1 + .7f * tone);
            out = {c * lerpf(.22f, 1, smoothstep(0, .35f, edge)) * (1 - .35f * wet), .25f, .85f - .3f * wet, 0, Vec2{noise(p, f, f, s + 20), noise(p, f, f, s + 21)} * .9f};
        }
        return out;
    });
    float reach = 1.5f * R;
    constexpr int N = 84;
    std::vector<float> zs((N + 1) * (N + 1));
    Mesh m = sheet(N, N, mat, part, {2 * reach, 2 * reach}, {}, [&](float u, float v) {
        // Finer towards the middle.
        Vec2 e{2 * u - 1, 2 * v - 1}, p = Vec2{e.x * (.7f + .3f * e.x * e.x), e.y * (.7f + .3f * e.y * e.y)} * reach;
        float h = height(p);
        return Vec3{p.x, p.y, std::max(h, -.3f)};
    });
    for (size_t i = 0; i < m.positions.size(); ++i) m.uvs[i] = {m.positions[i].x, m.positions[i].y};
    // Keep what rises above a shallow skirt.
    std::vector<uint32_t> kept;
    for (size_t i = 0; i < m.indices.size(); i += 3) {
        float top = std::max({m.positions[m.indices[i]].z, m.positions[m.indices[i + 1]].z, m.positions[m.indices[i + 2]].z});
        if (top > -.09f) kept.insert(kept.end(), m.indices.begin() + i, m.indices.begin() + i + 3);
    }
    std::vector<int> remap(m.positions.size(), -1);
    Mesh heap;
    heap.default_material = mat;
    heap.default_part = part;
    for (uint32_t i : kept) {
        if (remap[i] < 0) {
            remap[i] = int(heap.positions.size());
            heap.positions.push_back(m.positions[i]);
            heap.normals.push_back(m.normals[i]);
            heap.uvs.push_back(m.uvs[i]);
        }
        heap.indices.push_back(uint32_t(remap[i]));
    }
    geom_ops::compute_tangents(heap);
    geom_ops::ensure_attrs(heap);
    kit.group("Heap", part).add(heap);

    // Coarser stones roll to the toe.
    M rock = kit.skin("stone", B::SierraGranite, {.2f, .185f, .16f}, .28f, .88f, [s](Vec2 p) { return Skin{Vec3{.2f, .185f, .16f} * (1 + .5f * cloud(p, 30, s + 30)), .28f, .88f, 0, {.3f * noise(p, 120, 120, s + 31), .3f * noise(p, 120, 120, s + 32)}}; });
    size_t stones[3];
    for (int k = 0; k < 3; ++k)
        stones[k] = kit.model("Stone", part, [&](Frame f) {
            Vec3 o = Rng(seed.child("stone", k)).unit_sphere() * 9;
            std::vector<Ring> rings;
            for (int i = 0; i <= 5; ++i) {
                float a = kPi * i / 5 - kHalfPi;
                rings.push_back({std::cos(a), .8f * std::cos(a), .6f * std::sin(a)});
            }
            loft(f, rings, rock, {.sides = 8, .crease = 3, .warp = [&](Vec3 p) { return p * (1 + .5f * gradient_noise(p * 1.1f + o)); }});
        });
    for (int k = 0; k < (gravel ? 200 : 60); ++k) {
        float a = r.range(0, kTwoPi), d = R * (gravel ? r.range(.2f, 1.3f) : r.range(.85f, 1.35f)), size = lerpf(.007f, gravel ? .034f : .02f, safe_pow(r.uniform(), 2.5f)), spin = r.range(0, 6), shade = r.range(.6f, 1.3f);
        Vec2 p{d * std::cos(a), d * std::sin(a)};
        kit.put(stones[k % 3], at(p.x, p.y, std::max(0.f, height(p)) + .2f * size) * rz(spin) * Mat4::scale(Vec3(size)), Vec3(shade));
    }
    if (in.get_float("shovel", 1) > .5f) {
        // Stuck in the flank and leaning uphill.
        float a = bite + 1.9f;
        Vec3 foot{.5f * R * std::cos(a), .5f * R * std::sin(a), 0};
        foot.z = height({foot.x, foot.y});
        Vec3 dir = normalize(Vec3{-.28f * std::cos(a), -.28f * std::sin(a), 1});
        Frame f = kit.group("Shovel", tool).local(along(foot - dir * .16f, foot + dir));
        M steel = kit.steel("blade", .35f), wood = kit.timber("handle", {.3f, .2f, .11f});
        f.add(sheet(8, 8, steel, tool, {.24f, .3f}, {0, kRaised}, [](float u, float v) {
            float x = 2 * u - 1, w = .12f * (v < .4f ? safe_pow(1 - sqr(1 - v / .4f), .5f) : 1);
            return Vec3{x * w, .035f * x * x + .02f * v, .3f * v};
        }));
        bar(f, {0, .02f, .26f}, {0, .012f, .5f}, .019f, steel, 10);
        bar(f, {0, .012f, .45f}, {0, 0, 1.32f}, .0165f, wood, 10);
        bar(f, {-.06f, 0, 1.33f}, {.06f, 0, 1.33f}, .015f, wood, 9);
    }
    return kit.finish(1600 * volume, 4.5f);
}
} // namespace

SIERRA_DEFINE_ASSET("dumped_sand_gravel_heap", "object.industrial", "Tipped heap of building sand or gravel with a shovel", generate)
