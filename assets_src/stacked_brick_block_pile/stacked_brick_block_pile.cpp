#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Bricks stacked for building, half used, or hollow concrete blocks. Parameters: kind (brick or block),
// left (fraction of the stack that remains).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "stacked_brick_block_pile", "object.industrial", seed, env);
    auto part = kit.part("Masonry", "object.industrial");
    Rng r(seed.child("stack"));
    bool block_kind = in.get_string("kind", r.chance(.4f) ? "block" : "brick") == "block";
    float left = clampf(in.get_float("left", .82f), .2f, 1);
    float s = kit.salt("masonry");
    M clay = kit.skin("fired_clay", B::DarkInterior, {.24f, .085f, .045f}, .3f, .93f, [=](Vec2 p) {
        float broad = cloud(p, 9, s), fine = noise(p, 240, 240, s + 1), pit = smoothstep(.3f, .5f, noise(p, 120, 120, s + 2));
        Vec3 c = Vec3{.185f, .053f, .026f} * (1 + .45f * broad + .3f * fine - .45f * pit);
        return Skin{lerp(c, {.2f, .155f, .11f}, saturate(.08f + .7f * broad)), .3f, .93f, 0, {.3f * fine, .3f * noise(p, 200, 200, s + 3)}};
    });
    M cement = kit.concrete("block_concrete", {.26f, .248f, .22f});
    Vec3 unit = block_kind ? Vec3{.39f, .19f, .19f} : Vec3{.215f, .1025f, .065f};
    size_t models[3];
    for (int k = 0; k < 3; ++k)
        models[k] = kit.model(block_kind ? "Hollow block" : "Brick", part, [&](Frame f) {
            Vec3 n = Rng(seed.child("unit", k)).unit_sphere() * 19;
            if (!block_kind) {
                block(f, unit, .0045f, clay, {.sides = 8, .uv = {float(k), kRaised}, .warp = [&](Vec3 p) {
                    // Knocked corners.
                    float corner = std::abs(p.x) / unit.x + std::abs(p.y) / unit.y + std::abs(p.z / unit.z - .5f);
                    return p * (1 - .13f * smoothstep(1.2f, 1.45f, corner) * smoothstep(-.1f, .4f, gradient_noise(p * 28 + n)));
                }});
                return;
            }
            constexpr float web = .034f;
            for (float y : {-1.f, 1.f}) block(f.offset(0, y * (unit.y - web) / 2, 0), {unit.x, web, unit.z}, .005f, cement, {.sides = 8, .uv = {k + y, kRaised}});
            for (float x : {-1.f, 0.f, 1.f}) block(f.offset(x * (unit.x - web) / 2, 0, .001f), {web, unit.y - 1.6f * web, unit.z - .003f}, .003f, cement, {.sides = 8, .uv = {k + x, kRaised}});
        });
    auto put = [&](const Mat4& xf) {
        int k = r.range_int(0, 2);
        float shade = r.range(.72f, 1.18f), warm = r.range(.92f, 1.06f);
        kit.put(models[k], xf, Vec3{shade * warm, shade, shade / warm});
    };
    int nx = block_kind ? 4 : 5, ny = block_kind ? 4 : 5, layers = block_kind ? 6 : 13;
    Vec3 pitch = unit + Vec3{.006f, .006f, block_kind ? .001f : .0015f};
    // Layers alternate direction to bind the stack. Units are taken from the +X end of the top first.
    int full = int(std::ceil(layers * lerpf(left, 1, .35f)));
    Vec2 plan{nx * pitch.x, ny * 2 * pitch.y};
    if (!block_kind) plan.y = plan.x;
    for (int l = 0; l < full; ++l) {
        bool cross_ = l % 2;
        int a = int(std::round((cross_ ? plan.y : plan.x) / pitch.x)), b = int(std::round((cross_ ? plan.x : plan.y) / pitch.y));
        for (int j = 0; j < b; ++j)
            for (int i = 0; i < a; ++i) {
                Vec2 p{(i + .5f) * pitch.x - .5f * a * pitch.x, (j + .5f) * pitch.y - .5f * b * pitch.y};
                float jx = r.range(-.006f, .006f), jy = r.range(-.003f, .003f), yaw = r.range(-.02f, .02f), keep = r.range(-.12f, .12f);
                if (cross_) p = {-p.y, p.x};
                float taken = (p.x / plan.x + .5f) * .55f + float(l + 1) / layers * .75f;
                if (taken > .42f + left * .95f + keep) continue;
                // Hidden units in the core are left out.
                bool core = std::abs(p.x) < plan.x / 2 - 1.2f * unit.x && std::abs(p.y) < plan.y / 2 - 1.2f * unit.x && taken < .1f + left * .7f;
                if (core) continue;
                put(at(p.x + jx, p.y + jy, l * pitch.z - .012f) * rz(yaw + (cross_ ? kHalfPi : 0)));
            }
    }
    for (int k = 0; k < (block_kind ? 5 : 16); ++k) { // strays and halves at the working end
        float x = plan.x / 2 + r.range(.12f, .75f), y = r.range(-.6f, .7f), yaw = r.range(0, 3), roll = r.chance(.35f) ? kHalfPi : 0;
        float size = !block_kind && r.chance(.3f) ? .55f : 1;
        float lift = roll > 0 ? unit.y / 2 : 0, tip = r.range(-.06f, .06f);
        put(at(x, y, lift - .008f) * rz(yaw) * rx(roll + tip) * Mat4::scale({size, 1, 1}));
    }
    return kit.finish(1800 * left, 3.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("stacked_brick_block_pile", "object.industrial", "Part-used stack of bricks or hollow blocks", generate)
