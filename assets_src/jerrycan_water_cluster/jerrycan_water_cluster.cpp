#include "models.hpp"

namespace {
using namespace goods;

// Each household leaves a small group at the tap. The queue follows X,
// while containers stored at a doorstep gather around a common centre.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "jerrycan_water_cluster", "object.household", seed, env);
    auto part = kit.part("Water containers", "object.household");
    Rng layout(seed.child("layout"));
    bool queue = in.get_float("queue", 0) > .5f;
    int count = int(in.get_float("count", layout.range_int(3, 7)));
    count = count > 7 ? layout.range_int(4, 7) : std::max(3, count);
    std::string color = in.get_string("color", "mixed");
    const M skins[]{kit.plastic("can_yellow", {.42f, .255f, .036f}, .53f, .54f, 1.28f),
                    kit.plastic("can_blue", {.042f, .108f, .232f}, .41f, .56f, 1.18f),
                    kit.plastic("can_white", {.495f, .466f, .389f}, .59f, .52f, 1.31f),
                    kit.plastic("can_red", {.29f, .048f, .026f}, .39f, .55f, 1.3f)};
    M cap = kit.plastic("cap_black", {.021f, .018f, .016f}, .055f);
    M wire = kit.steel("bail", .35f, {.21f, .22f, .20f});

    struct Container {
        Vec2 centre;
        int hue;
    };
    std::vector<Container> spots;
    float x = 0;
    int left = 0, owner = 0;
    float row = 0;
    for (int i = 0; i < count; ++i) {
        if (!left) {
            left = layout.range_int(2, 3);
            owner = layout.range_int(0, 3);
            row = layout.range(-.12f, .12f);
            if (i) x += layout.range(.13f, .28f);
        }
        int hue = layout.chance(.55f) ? owner : layout.range_int(0, 3);
        if (color == "yellow") hue = 0;
        else if (color == "blue") hue = 1;
        else if (color == "white") hue = 2;
        else if (color == "red") hue = 3;
        Vec2 centre;
        if (queue) {
            float y = row + layout.range(-.13f, .13f);
            if (i) {
                float dy = y - spots.back().centre.y;
                x += std::sqrt(std::max(.055f, .37f * .37f - dy * dy)) + layout.range(.005f, .04f);
            }
            centre = {x, y};
        } else if (i) {
            // Sample around existing vessels and keep the closest free spot.
            float best = 1e9f;
            for (int k = 0; k < 48; ++k) {
                float a = layout.range(0, kTwoPi);
                float d = layout.range(.38f, .54f);
                Vec2 q = spots[layout.range_int(0, i - 1)].centre + Vec2{std::cos(a), std::sin(a)} * d;
                if (length(q) >= best) continue;
                if (std::any_of(spots.begin(), spots.end(), [&](auto& other) { return length(q - other.centre) < .375f; })) continue;
                centre = q;
                best = length(q);
            }
            if (best == 1e9f) {
                centre = std::max_element(spots.begin(), spots.end(), [](auto& a, auto& b) { return a.centre.x < b.centre.x; })->centre;
                centre.x += .42f;
            }
        }
        spots.push_back({centre, hue});
        --left;
    }

    int pail = layout.range_int(1, count - 1);
    int barrel = count > 3 ? 1 + pail % (count - 1) : -1;
    for (int i = 0; i < count; ++i) {
        Seed key = seed.child("vessel", i);
        Rng r(key);
        Vec2 centre = spots[i].centre;
        centre.x -= x * .5f;
        M body = skins[spots[i].hue];
        float yaw = r.range(-kPi, kPi);
        float tilt = r.range(-.048f, .048f);
        Mat4 pose = at(centre.x, centre.y, -.004f) * rz(yaw) * rx(tilt);
        if (i == pail) {
            auto f = kit.group("Open 15 litre pail", part).local(pose);
            bucket(f, .15f, .295f, body, wire, r.range(-1.48f, -.46f));
        } else if (i == barrel) {
            auto f = kit.group("25 litre drum", part).local(pose);
            drum(f.local(Mat4::scale({.465f, .465f, .56f})), key, body, body);
        } else {
            // A toppled can lies on its broad panel. Reserve its longer
            // footprint before accepting the rotation at the edge of a group.
            if (i == 0 && r.chance(.36f) &&
                std::all_of(spots.begin() + 1, spots.end(), [&](auto& other) {
                    return length(other.centre - spots.front().centre) > .43f;
                })) {
                pose = at(centre.x, centre.y, .092f) * rz(yaw) * rx(kHalfPi) * at(0, 0, -.19f);
            }
            auto f = kit.group("20 litre jerrycan", part).local(pose);
            jerrycan(f, key, body, r.range(.22f, .92f));
            if (r.chance(.72f)) jerrycan_cap(f, cap, body);
            else turn(f.offset(.094f, 0, .356f), {{.0235f, -.01f}, {.0235f, .026f}, {.026f, .026f},
                                                  {.026f, .029f}, {.02f, .029f}, {.02f, .002f}, {0, .002f}}, body, {.sides = 16});
        }
    }
    return kit.finish(9.f * count, queue ? 3.5f : 2.35f);
}
} // namespace

SIERRA_DEFINE_ASSET("jerrycan_water_cluster", "object.household", "Water cans, pails and drums grouped by household", generate)
