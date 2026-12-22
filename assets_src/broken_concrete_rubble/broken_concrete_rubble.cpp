#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Demolition rubble: angular concrete, bent bars, broken brick and dust. Parameter: radius in metres (0.6 to 2.2).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "broken_concrete_rubble", "object.debris", seed, env);
    auto part = kit.part("Rubble", "object.debris");
    Rng r(seed.child("rubble"));
    float R = clampf(in.get_float("radius", 1.15f), .6f, 2.2f), s = kit.salt("break");
    // Broken faces show aggregate. The skin is evaluated in plan and elevation coordinates of the chunk.
    M broken = kit.skin("broken_concrete", B::WeatheredConcrete, {.23f, .215f, .19f}, .3f, .95f, [s](Vec2 p) {
        Vec2 w = worley_noise({p.x * 46, p.y * 46, s});
        float edge = saturate((w.y - w.x) * 2.2f), stone = smoothstep(.45f, .2f, w.x) * float(noise(p, 23, 23, s + 1) > -.06f), hue = noise(p, 17, 17, s + 2), broad = cloud(p, 5, s + 3), fine = noise(p, 260, 260, s + 4);
        Vec3 c = Vec3{.175f, .162f, .138f} * (1 + .3f * broad + .22f * fine);
        c = lerp(c, lerp(Vec3{.15f, .145f, .14f}, Vec3{.24f, .17f, .115f}, saturate(.5f + 2 * hue)), .75f * stone * edge);
        return Skin{c, .3f, .95f, 0, {.35f * fine + .4f * noise(p, 60, 60, s + 5), .35f * noise(p, 240, 240, s + 6) + .4f * noise(p, 60, 60, s + 7)}};
    });
    M clay = kit.skin("broken_brick", B::DarkInterior, {.185f, .053f, .026f}, .3f, .95f, [s](Vec2 p) { return Skin{Vec3{.185f, .053f, .026f} * (1 + .5f * cloud(p, 14, s + 8)), .3f, .95f, 0, {.3f * noise(p, 200, 200, s + 9), .3f * noise(p, 200, 200, s + 10)}}; });
    M rust = kit.steel("bent_bar", .85f);
    // A chunk is a box cut by random planes, so its faces are flat and its edges sharp.
    auto chunk = [&](Frame f, Seed key, Vec3 half, M mat, int cuts) {
        Rng q(key);
        struct Plane {
            Vec3 n;
            float d;
        };
        std::vector<Plane> planes{{X, half.x}, {-X, half.x}, {Y, half.y}, {-Y, half.y}, {Z, half.z}, {-Z, half.z}};
        for (int k = 0; k < cuts; ++k) {
            Vec3 d = q.unit_sphere();
            d.z *= .45f;
            d = normalize(d);
            float reach = std::abs(d.x) * half.x + std::abs(d.y) * half.y + std::abs(d.z) * half.z;
            planes.push_back({d, reach * q.range(.5f, .78f)});
        }
        for (size_t a = 0; a < planes.size(); ++a) {
            // Clip a large square on each plane by all the others.
            Basis b = Basis::from_normal(planes[a].n);
            std::vector<Vec3> face;
            for (Vec2 c : {Vec2{-1, -1}, Vec2{1, -1}, Vec2{1, 1}, Vec2{-1, 1}}) face.push_back(planes[a].n * planes[a].d + (b.tangent * c.x + b.bitangent * c.y) * 4);
            for (size_t o = 0; o < planes.size() && !face.empty(); ++o) {
                if (o == a) continue;
                std::vector<Vec3> kept;
                for (size_t i = 0; i < face.size(); ++i) {
                    Vec3 p = face[i], n = face[(i + 1) % face.size()];
                    float dp = dot(p, planes[o].n) - planes[o].d, dn = dot(n, planes[o].n) - planes[o].d;
                    if (dp <= 0) kept.push_back(p);
                    if ((dp < 0) != (dn < 0) && std::abs(dp - dn) > 1e-9f) kept.push_back(lerp(p, n, dp / (dp - dn)));
                }
                face = std::move(kept);
            }
            if (face.size() < 3) continue;
            Mesh m;
            m.default_material = mat;
            m.default_part = part;
            Vec3 mid{};
            for (Vec3 p : face) mid += p / float(face.size());
            // A raised centre and a chamfered rim keep large faces from reading as cut stone.
            auto push = [&](Vec3 p, Vec3 n) {
                m.positions.push_back(p);
                m.normals.push_back(normalize(n));
                m.uvs.push_back(Vec2{dot(p, b.tangent), dot(p, b.bitangent)} + Vec2{1.7f * a, .9f * a});
            };
            uint32_t N = uint32_t(face.size());
            push(mid + planes[a].n * .006f, planes[a].n);
            for (Vec3 p : face) push(lerp(p, mid, .16f) + planes[a].n * (.012f * gradient_noise(p * 11)), planes[a].n + normalize(p) * .12f);
            for (Vec3 p : face) push(p * .985f, planes[a].n * .55f + normalize(p));
            for (uint32_t i = 0; i < N; ++i) {
                uint32_t j = (i + 1) % N;
                m.indices.insert(m.indices.end(), {0, 1 + i, 1 + j, 1 + i, 1 + N + i, 1 + N + j, 1 + i, 1 + N + j, 1 + j});
            }
            geom_ops::compute_tangents(m);
            geom_ops::ensure_attrs(m);
            f.add(m);
        }
    };
    size_t slabs[3], lumps[4], bricks[2];
    for (int k = 0; k < 3; ++k)
        slabs[k] = kit.model("Slab piece", part, [&](Frame f) {
            Vec3 half{.32f - .05f * k, .24f - .03f * k, .055f};
            chunk(f, seed.child("slab", k), half, broken, 5);
            Rng q(seed.child("bars", k));
            for (int i = 0; i < 3; ++i) { // reinforcement torn out of the edge
                float y = (i - 1) * .12f, up = q.range(-.12f, .2f), side = q.range(-.12f, .12f), len = q.range(.1f, .26f);
                tube(f, {{.12f, y, -.01f}, {half.x * .8f, y, -.01f}, {half.x + .4f * len, y + .3f * side, .3f * up}, {half.x + len, y + side, up}}, .006f, rust, 6, 3);
            }
        });
    for (int k = 0; k < 4; ++k) lumps[k] = kit.model("Lump", part, [&](Frame f) { chunk(f, seed.child("lump", k), Vec3{.11f, .085f, .07f} * (1 + .2f * k), broken, 7); });
    for (int k = 0; k < 2; ++k) bricks[k] = kit.model("Broken brick", part, [&](Frame f) { chunk(f, seed.child("brick", k), {.07f + .03f * k, .051f, .032f}, clay, 3); });
    // Fine rubble fills a low mound under the pieces.
    Vec3 n = r.unit_sphere() * 8;
    auto height = [&](Vec2 p) {
        float d = length(p) / (R * (.85f + .3f * gradient_noise({1.6f * p.x / R, 1.6f * p.y / R, n.x})));
        return .24f * R * safe_pow(std::max(0.f, 1 - d), .9f) + .05f * gradient_noise({p.x * 6, p.y * 6, n.y}) * (1 - smoothstep(.7f, 1, d)) - .06f * smoothstep(.75f, 1.15f, d);
    };
    Mesh mound = sheet(40, 20, broken, part, {1, 1}, {}, [&](float u, float v) {
        float a = kTwoPi * u, d = 1.35f * R * (1 - v);
        Vec2 p{d * std::cos(a), d * std::sin(a)};
        return Vec3{p.x, p.y, height(p) + .012f * gradient_noise({p.x * 24, p.y * 24, n.z})};
    }, true);
    for (size_t i = 0; i < mound.positions.size(); ++i) mound.uvs[i] = {mound.positions[i].x, mound.positions[i].y};
    geom_ops::compute_tangents(mound);
    kit.group("Fines", part).add(mound, -.4f);
    auto lay = [&](size_t model, Vec2 reach, Vec2 sizes, float sink, float steep) {
        float d = R * r.range(reach.x, reach.y), size = r.range(sizes.x, sizes.y), a = r.range(0, kTwoPi), yaw = r.range(0, 6), tx = r.range(-steep, steep), ty = r.range(-steep, steep), shade = r.range(.72f, 1.2f);
        Vec2 p{d * std::cos(a), d * std::sin(a)};
        kit.put(model, at(p.x, p.y, std::max(0.f, height(p)) + sink * size) * rz(yaw) * rx(tx) * ry(ty) * Mat4::scale(Vec3(size)), Vec3(shade));
    };
    for (int k = 0; k < int(6 * R + 2); ++k) lay(slabs[k % 3], {.1f, .8f}, {.75f, 1.2f}, .07f, .55f);
    for (int k = 0; k < int(42 * R * R); ++k) lay(lumps[k % 4], {.05f, 1.1f}, {.4f, 1.15f}, .035f, 1.2f);
    for (int k = 0; k < int(12 * R); ++k) lay(bricks[k % 2], {.2f, 1.15f}, {.7f, 1.05f}, .025f, .8f);
    for (int k = 0; k < int(130 * R); ++k) lay(k % 5 ? lumps[k % 4] : bricks[0], {.3f, 1.4f}, {.08f, .28f}, .04f, 2);
    return kit.finish(900 * R * R, 3.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("broken_concrete_rubble", "object.debris", "Heap of broken concrete with torn reinforcement and brick", generate)
