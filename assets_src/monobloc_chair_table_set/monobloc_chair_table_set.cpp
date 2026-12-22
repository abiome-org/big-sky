#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// One-piece injection-moulded chair, facing +Y, 0.56 x 0.55 x 0.82 m.
void chair(Frame f, M resin) {
    auto dish = [](float x, float y) { return .425f - .018f * (1 - x * x / .05f) * (1 - sqr((y - .02f) / .24f)) - .03f * smoothstep(-.02f, -.24f, y); };
    // Seat with a rolled front edge. Two sheets give it a real 5 mm of thickness.
    for (bool under : {false, true}) {
        f.add(sheet(14, 14, resin, f.part, {.44f, .5f}, {0, kRaised}, [&](float u, float v) {
            float s = under ? .5f - u : u - .5f, y = lerpf(-.21f, .235f, v), x = s * lerpf(.37f, .45f, smoothstep(0, .8f, v));
            float edge = smoothstep(.8f, 1, v), side = smoothstep(.41f, .5f, std::abs(s));
            return Vec3{x, y, dish(x, y) - .032f * edge * edge - .022f * side * side - (under ? .005f : 0)};
        }));
    }
    // Back: hoop, top rail and fanned slats with daylight between them.
    auto lean = [](float z) { return -.215f - .2f * (z - .4f) - .16f * sqr(std::max(0.f, z - .4f)); };
    std::vector<Vec3> hoop;
    for (Vec2 p : {Vec2{-.185f, .4f}, Vec2{-.205f, .55f}, Vec2{-.215f, .69f}, Vec2{-.17f, .79f}, Vec2{0, .825f}, Vec2{.17f, .79f}, Vec2{.215f, .69f}, Vec2{.205f, .55f}, Vec2{.185f, .4f}})
        hoop.push_back({p.x, lean(p.y) + .06f * sqr(p.x / .2f) * smoothstep(.4f, .7f, p.y), p.y});
    std::vector<SweepKnot> knots;
    for (Vec3 p : hoop) knots.push_back({p});
    const Vec2 rail[]{{.021f, -.006f}, {.021f, .004f}, {.014f, .009f}, {-.014f, .009f}, {-.021f, .004f}, {-.021f, -.006f}};
    f.add(geom_ops::sweep_profile(rail, knots, {.up = Y, .steps_per_span = 4, .cap_ends = true, .material = resin, .part = f.part}));
    for (int k = 0; k < 6; ++k) {
        float x = -.135f + .054f * k, top = .805f - .75f * sqr(x * 1.2f);
        for (bool rear : {false, true})
            f.add(sheet(1, 8, resin, f.part, {.034f, .4f}, {0, kRaised}, [&](float u, float v) {
                float z = lerpf(.405f, top, v), s = rear ? u - .5f : .5f - u, w = .036f + .012f * std::sin(kPi * v);
                return Vec3{x * lerpf(.93f, 1.2f, v) + s * w, lean(z) + .012f * std::sin(kPi * v) + .06f * sqr(x / .2f) * smoothstep(.4f, .7f, z) + (rear ? -.0025f : .0025f), z};
            }));
    }
    // Channel legs splay outward and thin towards the foot. Arms run from the back into the front pair.
    for (float s : {-1.f, 1.f}) {
        auto leg = [&](std::initializer_list<Vec3> path, float w) {
            std::vector<SweepKnot> k;
            float t = 0;
            for (Vec3 p : path) k.push_back({{s * p.x, p.y, p.z}, Vec2(lerpf(1, .62f, t))}), t += 1.f / (path.size() - 1);
            const Vec2 channel[]{{w, -.012f}, {w, .012f}, {w - .008f, .018f}, {-w + .008f, .018f}, {-w, .012f}, {-w, -.012f}, {-w + .005f, -.012f}, {-w + .007f, .006f}, {w - .007f, .006f}, {w - .005f, -.012f}};
            Mesh m = geom_ops::sweep_profile(channel, k, {.up = {s, .3f, 0}, .steps_per_span = 3, .cap_ends = false, .material = resin, .part = f.part});
            for (auto& uv : m.uvs) uv.y = std::max(0.f, m.positions[&uv - m.uvs.data()].z);
            f.add(m);
        };
        leg({{.195f, .2f, .412f}, {.225f, .235f, .2f}, {.245f, .262f, -.004f}}, .03f);
        leg({{.18f, -.2f, .41f}, {.205f, -.235f, .2f}, {.228f, -.272f, -.004f}}, .03f);
        std::vector<SweepKnot> arm;
        for (Vec3 p : {Vec3{.212f, lean(.62f) + .055f, .63f}, Vec3{.258f, -.18f, .648f}, Vec3{.275f, 0, .642f}, Vec3{.268f, .16f, .622f}, Vec3{.243f, .225f, .56f}, Vec3{.212f, .222f, .415f}})
            arm.push_back({{s * p.x, p.y, p.z}});
        const Vec2 flat[]{{.024f, -.005f}, {.024f, .003f}, {.017f, .008f}, {-.017f, .008f}, {-.024f, .003f}, {-.024f, -.005f}};
        f.add(geom_ops::sweep_profile(flat, arm, {.up = Z, .steps_per_span = 4, .cap_ends = true, .material = resin, .part = f.part}));
    }
}

// Chairs pulled up to a low table. Parameters: chairs (1 to 6), table (0 omits it).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "monobloc_chair_table_set", "object.household", seed, env);
    auto part = kit.part("Plastic furniture", "object.household"), ware = kit.part("Tableware", "object.household");
    int chairs = std::clamp(int(in.get_float("chairs", 3)), 1, 6);
    bool table = in.get_float("table", 1) > .5f;
    Rng r(seed.child("set"));
    constexpr Vec3 resins[]{{.6f, .59f, .55f}, {.05f, .14f, .38f}, {.33f, .035f, .03f}, {.045f, .2f, .1f}, {.38f, .24f, .14f}};
    int hue = r.range_int(0, 6), odd = r.range_int(0, 4);
    M main = kit.plastic("resin", resins[hue > 4 ? 0 : hue], .6f, .4f), other = kit.plastic("odd_resin", resins[odd], .55f, .4f);
    size_t seat = kit.model("Chair", part, [&](Frame f) { chair(f, main); });
    if (table) {
        Frame f = kit.group("Table", part);
        float top = .7f;
        loft(f, {{0, 0, top - .006f, 0}, {.35f, .35f, top - .006f, .07f}, {.372f, .372f, top - .05f, .08f}, {.385f, .385f, top - .048f, .085f}, {.39f, .39f, top - .02f, .09f},
                 {.383f, .383f, top - .003f, .085f}, {.36f, .36f, top, .07f}, {0, 0, top, 0}}, main, {.sides = 24, .uv = {0, kRaised}, .crease = .8f});
        for (float x : {-1.f, 1.f})
            for (float y : {-1.f, 1.f})
                loft(f, {{.017f, .017f, -.004f, .006f, .335f * x, .335f * y}, {.02f, .02f, .01f, .007f, .334f * x, .334f * y}, {.03f, .03f, top - .03f, .01f, .31f * x, .31f * y}}, main, {.sides = 8});
        M glass = kit.clear("tumbler", {.82f, .85f, .82f}), steel = kit.cookware("tray", 0), thermos = kit.enamel("thermos", household_colour(hue), .4f, .1f);
        Frame g = kit.group("Tableware", ware).offset(0, 0, top);
        turn(g.offset(.05f, .04f, 0), {{0, .002f}, {.15f, .001f}, {.165f, .015f}, {.168f, .015f}, {.153f, 0}, {.15f, -.0005f}}, steel, {.sides = 30, .uv = {0, kRaised}});
        for (int k = 0; k < 4; ++k) {
            float a = r.range(-.25f, .25f) + kHalfPi * k, d = r.range(.075f, .11f);
            turn(g.offset(.05f + d * std::cos(a), .04f + d * std::sin(a), .003f), {{0, .006f}, {.024f, 0}, {.027f, .003f}, {.032f, .088f}, {.0305f, .088f}, {.025f, .009f}, {0, .009f}}, glass, {.sides = 14});
        }
        turn(g.offset(-.2f, -.12f, 0), {{0, .001f}, {.055f, 0}, {.058f, .006f}, {.056f, .2f}, {.045f, .235f}, {.03f, .25f}, {.03f, .262f}, {.036f, .264f}, {.034f, .3f}, {0, .302f}}, thermos, {.sides = 20, .uv = {0, kRaised}});
        tube(g, {{-.145f, -.12f, .2f}, {-.105f, -.12f, .19f}, {-.105f, -.12f, .08f}, {-.143f, -.12f, .06f}}, .007f, thermos, 7);
    }
    float start = r.range(0, kTwoPi);
    for (int k = 0; k < chairs; ++k) {
        // People push back at odd angles, and nobody lines a chair up with the table.
        float a = start + kTwoPi * k / std::max(chairs, 3) + r.range(-.28f, .28f), d = (table ? .74f : .72f) + r.range(-.03f, .2f), yaw = a + kHalfPi + r.range(-.4f, .4f);
        bool stacked = k == chairs - 1 && chairs > 3, swap = r.chance(.25f);
        Mat4 pose = at(d * std::cos(a), d * std::sin(a), 0) * rz(yaw);
        kit.put(seat, pose, Vec3(1), swap ? other : 0);
        if (stacked) kit.put(seat, pose * at(0, .012f, .075f), Vec3(1), other);
    }
    return kit.finish(2.6f * chairs + 5, 3.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("monobloc_chair_table_set", "object.household", "White resin chairs around a low table with tea things", generate)
