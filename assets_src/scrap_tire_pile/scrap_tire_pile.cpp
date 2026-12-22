#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Worn-out tyres thrown in a heap, with a tidy stack behind. Parameter: tyres (8 to 40).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "scrap_tire_pile", "object.industrial", seed, env);
    auto part = kit.part("Tyres", "object.industrial");
    Rng r(seed.child("pile"));
    int count = int(clampf(in.get_float("tyres", 24), 8, 40));
    struct Kind {
        const char* name;
        float radius, width;
        size_t model;
    } kinds[]{{"car_tyre", .31f, .19f, 0}, {"van_tyre", .35f, .21f, 0}, {"truck_tyre", .5f, .26f, 0}};
    for (auto& k : kinds) {
        M mat = kit.rubber(k.name, k.radius, k.width, .55f);
        k.model = kit.model("Tyre", part, [&](Frame f) { tyre(f, k.radius, k.width, mat, k.radius > .4f ? 48 : 38); });
    }
    auto place = [&](const Kind& k, const Mat4& xf, float spin) {
        float shade = r.range(.8f, 1.5f);
        kit.put(k.model, xf * rz(spin), Vec3(shade));
    };
    // Stacks at the back.
    int stacked = count / 3, k = 0;
    for (int column = 0; k < stacked; ++column) {
        float x = -.45f + .72f * column, y = -.62f + r.range(-.05f, .05f), z = -.02f;
        int tall = r.range_int(4, 6);
        for (int i = 0; i < tall && k < stacked; ++i, ++k) {
            const Kind& t = kinds[i == 0 ? 1 : 0];
            float dx = r.range(-.05f, .05f), dy = r.range(-.05f, .05f), spin = r.range(0, 6);
            place(t, at(x + dx, y + dy, z), spin);
            z += t.width - .012f;
        }
    }
    // The heap: each tyre settles on the highest neighbour below it, tilted outwards from the middle.
    struct Rest {
        Vec2 p;
        float radius, top;
    };
    std::vector<Rest> laid;
    for (int i = 0; i < count - stacked; ++i) {
        const Kind& t = kinds[i == 1 || i == 9 ? 2 : i % 4 == 0 ? 1 : 0];
        float a = 2.39996f * i, d = i < 7 ? .34f * std::sqrt(float(i)) * 1.05f : .3f * std::sqrt(float(i - 6)), spin = r.range(0, 6);
        a += r.range(-.25f, .25f);
        Vec2 p{d * std::cos(a) * 1.25f, .42f + d * std::sin(a) * .85f};
        float z = -.025f, lift = 0;
        Vec2 lean{};
        for (auto& o : laid) {
            float reach = .82f * (o.radius + t.radius), gap = length(p - o.p);
            if (gap >= reach) continue;
            z = std::max(z, o.top - .14f * gap / reach);
            Vec2 away = gap > 1e-3f ? (p - o.p) / gap : Vec2{1, 0};
            lean += away * (gap / reach);
            lift += 1;
        }
        float tilt = lift > 0 ? std::min(.38f, .34f * length(lean) / lift + .08f) : r.range(0, .05f), way = lift > 0 ? std::atan2(lean.y, lean.x) : r.range(0, 6);
        // Tilting lowers the outer edge, which stays above grade.
        z = std::max(z, t.radius * std::sin(tilt) - .04f);
        laid.push_back({p, t.radius, z + t.width * .92f});
        place(t, at(p.x, p.y, z) * rz(way) * ry(tilt) * rz(-way), spin);
    }
    for (int i = 0; i < 2; ++i) { // rolled clear of the heap, one flat and one leaning
        float yaw = r.range(-.4f, .4f), spin = r.range(0, 6);
        if (i) place(kinds[0], at(1.5f, .15f, -.02f), spin);
        else place(kinds[1], at(-1.28f, .2f, .325f) * rz(yaw) * ry(kHalfPi - .3f), spin);
    }
    return kit.finish(9.f * count, 4);
}
} // namespace

SIERRA_DEFINE_ASSET("scrap_tire_pile", "object.industrial", "Heap and stacks of worn-out tyres", generate)
