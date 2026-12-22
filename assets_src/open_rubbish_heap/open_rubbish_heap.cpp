#include "../jerrycan_water_cluster/litter.hpp"

namespace {
using namespace goods;

// Mixed household rubbish tipped in a mound. Parameters: radius in metres (0.8 to 2.4), burnt (0 to 1 blackens the core).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "open_rubbish_heap", "object.debris", seed, env);
    auto part = kit.part("Rubbish", "object.debris");
    Rng r(seed.child("heap"));
    float R = clampf(in.get_float("radius", 1.35f), .8f, 2.4f), burnt = clampf(in.get_float("burnt", 0), 0, 1);
    Vec3 n = r.unit_sphere() * 13;
    auto height = [&](Vec2 p) {
        p.x *= .82f;
        float d = length(p) / (R * (1 + .24f * gradient_noise({p.x / R * 1.3f, p.y / R * 1.3f, n.x})));
        return .36f * R * safe_pow(std::max(0.f, 1 - d * d), 1.25f) * (1 + .6f * gradient_noise({p.x * 3, p.y * 3, n.y})) - .05f * smoothstep(.75f, 1.1f, d) + .03f * gradient_noise({p.x * 9, p.y * 9, n.z}) * (1 - smoothstep(.7f, 1, d));
    };
    float s = kit.salt("matrix");
    // Peelings, ash and earth bind the heap together.
    M matrix = kit.skin("rubbish_matrix", B::DampSoil, {.1f, .08f, .058f}, .2f, .92f, [=](Vec2 p) {
        float broad = cloud(p, 4, s), chip = noise(p, 62, 38, s + 1), fleck = noise(p, 95, 130, s + 2), hue = noise(p, 31, 31, s + 3);
        Vec3 c = Vec3{.062f, .046f, .031f} * (1 + .7f * broad + .4f * chip);
        c = lerp(c, hue > .15f ? Vec3{.15f, .115f, .078f} : hue < -.2f ? Vec3{.06f, .08f, .035f} : Vec3{.1f, .055f, .028f}, smoothstep(.12f, .3f, chip));
        c = lerp(c, hue > 0 ? Vec3{.4f, .39f, .36f} : Vec3{.05f, .12f, .25f}, smoothstep(.36f, .42f, fleck));
        float char_ = burnt * smoothstep(1.1f * R, .3f * R, length(p) * (1 + .4f * broad));
        return Skin{lerp(c, lerp(Vec3{.014f, .013f, .012f}, Vec3{.2f, .19f, .18f}, smoothstep(.15f, .5f, chip)), char_), .2f * (1 - .8f * char_), .92f, 0, {.7f * chip + .5f * fleck, .7f * noise(p, 52, 64, s + 5)}};
    });
    Mesh m = sheet(44, 24, matrix, part, {1, 1}, {}, [&](float u, float v) {
        float a = kTwoPi * u, d = 1.45f * R * (1 - v);
        Vec2 p{d * std::cos(a), d * std::sin(a)};
        return Vec3{p.x, p.y, height(p)};
    }, true);
    for (size_t i = 0; i < m.positions.size(); ++i) m.uvs[i] = {m.positions[i].x, m.positions[i].y};
    geom_ops::compute_tangents(m);
    kit.group("Matrix", part).add(m);
    auto on = [&](Vec2 p, float sink, float yaw, float tip) {
        float e = .06f, h = height(p);
        Vec3 up = normalize(Vec3{height(p - Vec2{e, 0}) - height(p + Vec2{e, 0}), height(p - Vec2{0, e}) - height(p + Vec2{0, e}), 2 * e});
        Basis b = Basis::from_normal(up);
        return Mat4::from_basis(b.tangent, b.bitangent, b.normal, {p.x, p.y, std::max(h, 0.f) - sink}) * rz(yaw) * ry(tip);
    };
    Litter kinds = litter(kit, part, true);
    int sacks = int(9 * R), bits = int(150 * R);
    for (int k = 0; k < sacks; ++k) {
        float a = 2.4f * k + r.range(-.5f, .5f), d = R * (.25f + .75f * std::sqrt((k + .5f) / sacks)), yaw = r.range(0, 6), tip = r.range(-.7f, .7f), size = r.range(.7f, 1.12f), shade = r.range(.8f, 1.15f);
        int pick = r.range_int(0, 3) % 3;
        kit.put(kinds.sacks[pick], on({1.1f * d * std::cos(a), d * std::sin(a)}, .05f, yaw, tip) * Mat4::scale(Vec3(size)), Vec3(shade));
    }
    for (int k = 0; k < bits; ++k) {
        float a = r.range(0, kTwoPi), d = 1.4f * R * std::sqrt(r.uniform()), yaw = r.range(0, 6), tip = r.range(-.45f, .45f), size = r.range(.8f, 1.5f), shade = r.range(.6f, 1.1f);
        bool flat = r.chance(.68f);
        auto& pool = flat ? kinds.flat : kinds.small;
        int pick = r.range_int(0, int(pool.size()) - 1);
        float dark = burnt * smoothstep(R, .3f * R, d);
        kit.put(pool[pick], on({1.15f * d * std::cos(a), d * std::sin(a)}, .008f, yaw, tip * (1 - d / (1.5f * R))) * Mat4::scale(Vec3(flat ? size : 1.05f)), Vec3(shade * (1 - .85f * dark)));
    }
    // Bulky things: a tyre, a burst basin, planks and a trailing cloth.
    float a = r.range(0, 6);
    Frame f = kit.group("Bulky waste", part);
    tyre(f.local(on(Vec2{std::cos(a), std::sin(a)} * (.62f * R), .07f, 0, .2f)), .31f, .19f, kit.rubber("dumped_tyre", .31f, .19f, .55f), 36);
    basin(f.local(on(Vec2{std::cos(a + 2), std::sin(a + 2)} * (.72f * R), .05f, 0, .9f)), .23f, .15f, kit.plastic("burst_basin", household_colour(r.range_int(0, 6)), .5f));
    M wood = kit.timber("scrap_wood", {.2f, .135f, .08f}), rag = kit.cloth("rag", {.12f, .05f, .08f}, {.26f, .22f, .18f}, .05f);
    for (int k = 0; k < 4; ++k) {
        float b = a + 3 + 1.2f * k, d = r.range(.3f, .85f) * R, yaw = r.range(0, 6), rise = r.range(.0f, .5f), len = r.range(.5f, 1.05f);
        Mat4 pose = on(Vec2{std::cos(b), std::sin(b)} * d, -.02f, yaw, -rise);
        board(f, seed.child("plank", k), pose.transform_point({-.2f, 0, 0}), pose.transform_point({len - .2f, 0, 0}), r.range(.05f, .11f), .02f, wood);
    }
    Vec2 c = Vec2{std::cos(a + 4), std::sin(a + 4)} * (.7f * R);
    auto cloth_ = sheet(18, 12, rag, part, {.8f, .55f}, {}, [&](float u, float v) {
        Vec2 p = c + Vec2{.8f * (u - .5f), .55f * (v - .5f)} * (1 + .5f * gradient_noise({2 * u, 2 * v, n.x}));
        return Vec3{p.x, p.y, std::max(0.f, height(p)) + .012f + .07f * std::max(0.f, gradient_noise({4 * u, 6 * v, n.y}) + .15f)};
    });
    cloth_.double_sided = true;
    f.add(cloth_);
    return kit.finish(180 * R * R, 3.6f);
}
} // namespace

SIERRA_DEFINE_ASSET("open_rubbish_heap", "object.debris", "Open mound of household rubbish, bags and bulky waste", generate)
