#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Kiosk shelving 1.5 m wide with its back at -Y: tins, packets, bottles, soap and strings of sachets.
// Parameters: stock (0 to 1), soda (0 omits the crate of bottles on the ground).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "street_shop_goods_rack", "object.commercial", seed, env);
    auto part = kit.part("Rack", "object.commercial"), wares = kit.part("Goods", "object.commercial");
    float stock = clampf(in.get_float("stock", .85f), 0, 1);
    Rng r(seed.child("rack"));
    M frame = kit.enamel("rack_enamel", r.chance(.5f) ? Vec3{.02f, .08f, .2f} : Vec3{.03f, .15f, .08f}, .3f, .32f), wood = kit.timber("shelf_wood", {.25f, .165f, .09f}), steel = kit.steel("wire", .3f);
    Frame f = kit.group("Rack", part);
    constexpr float w = .75f, top = 1.62f;
    const float shelf[]{.14f, .52f, .88f, 1.22f};
    auto back = [](float z) { return -.2f - .02f * z; };
    auto front = [](float z) { return .2f - .13f * z; };
    for (float s : {-1.f, 1.f}) {
        bar(f, {s * w, back(0), -.02f}, {s * w, back(top), top}, .016f, frame);
        bar(f, {s * w, front(0), -.02f}, {s * w, front(1.24f), 1.24f}, .016f, frame);
        for (float z : shelf) bar(f, {s * w, back(z), z}, {s * w, front(z), z}, .011f, frame, 8);
    }
    for (float z : shelf) {
        for (int k = 0; k < 3; ++k) {
            float y = lerpf(back(z), front(z), (k + .5f) / 3), d = (front(z) - back(z)) / 3 - .008f;
            board(f, seed.child("shelf", int(100 * z) + k), {-w - .03f, y, z + .02f}, {w + .03f, y, z + .02f}, d, .018f, wood);
        }
        bar(f, {-w, front(z), z + .06f}, {w, front(z), z + .06f}, .004f, steel, 6);
    }
    bar(f, {-w, back(top), top}, {w, back(top), top}, .013f, frame);

    M lid = kit.steel("tin_lid", .05f, {.5f, .5f, .49f}), cap = kit.plastic("caps", {.4f, .02f, .015f}, .5f, .3f, .3f), pet = kit.clear("pet", {.72f, .8f, .82f});
    M cola = kit.plain("cola", B::DarkInterior, {.03f, .01f, .006f}, .05f, .08f), fanta = kit.plain("orange_soda", B::DarkInterior, {.5f, .13f, .01f}, .4f, .08f);
    // Goods carry a coloured band and a lighter panel instead of a brand.
    auto label = [&](const char* name, Vec3 a, Vec3 b, float gloss) {
        float s = kit.salt(name);
        return kit.skin(name, B::DarkInterior, a, .4f, gloss, [=](Vec2 p) {
            float v = p.y > kCap / 2 ? 1.f : p.y, band = bump(v, .05f, .022f), text = float(noise(p, 260, 0, s) > 0) * bump(std::remainder(p.y, .011f), 0, .0028f) * bump(v, .05f, .018f);
            return Skin{lerp(lerp(a, b, band), a * .3f, .8f * text), .4f, gloss, 0, {.03f * noise(p, 60, 60, s), 0}};
        });
    };
    struct Item {
        size_t model;
        float wide, deep, high;
        int stack;
    };
    std::vector<Item> items;
    constexpr Vec3 inks[]{{.3f, .015f, .012f}, {.02f, .07f, .27f}, {.025f, .17f, .05f}, {.5f, .28f, .02f}, {.35f, .05f, .16f}, {.5f, .49f, .45f}};
    constexpr const char* names[]{"label_a", "label_b", "label_c", "label_d", "label_e", "label_f"};
    M labels[6];
    for (int k = 0; k < 6; ++k) labels[k] = label(names[k], inks[k], k == 5 ? inks[1] : k % 2 ? Vec3{.55f, .53f, .47f} : Vec3{.52f, .35f, .05f}, k % 2 ? .25f : .4f);
    for (int k = 0; k < 3; ++k)
        items.push_back({kit.model("Tin", wares, [&](Frame q) {
            turn(q, {{.034f, .004f}, {.037f, .001f}, {.037f, .005f}, {.0355f, .008f}, {.0355f, .1f}, {.037f, .103f}, {.037f, .107f}, {.034f, .105f}}, labels[k], {.sides = 16});
            turn(q, {{.035f, .104f}, {.033f, .1035f}, {0, .1035f}}, lid, {.sides = 16});
        }), .078f, .078f, .108f, 2});
    for (int k = 0; k < 3; ++k)
        items.push_back({kit.model("Packet", wares, [&](Frame q) { block(q, {.1f, .055f, .15f}, .006f, labels[(k + 3) % 6], {.sides = 8}); }), .106f, .06f, .152f, 1});
    for (int k = 0; k < 2; ++k)
        items.push_back({kit.model("Soap", wares, [&](Frame q) { block(q, {.085f, .055f, .032f}, .005f, labels[(4 + k) % 6], {.sides = 8, .uv = {0, .035f}}); }), .09f, .06f, .033f, 5});
    size_t water = kit.model("Water bottle", wares, [&](Frame q) { bottle(q, .036f, .26f, pet, kit.plastic("blue_caps", {.02f, .08f, .35f}, .5f)); });
    size_t soda[]{kit.model("Cola bottle", wares, [&](Frame q) { bottle(q, .031f, .23f, cola, cap, .12f, 12); }), kit.model("Orange bottle", wares, [&](Frame q) { bottle(q, .031f, .23f, fanta, cap, .12f, 12); })};
    items.push_back({water, .078f, .078f, .262f, 1});
    items.push_back({soda[0], .068f, .068f, .232f, 1});
    items.push_back({soda[1], .068f, .068f, .232f, 1});
    int last = -1;
    for (int s = 0; s < 4; ++s) {
        float z = shelf[s] + .029f, x = -w + .04f, room = (s < 3 ? shelf[s + 1] : 1.62f) - z - .05f;
        while (x < w - .08f) {
            int pick = r.range_int(0, int(items.size()) - 1), facings = r.range_int(2, 4);
            if (pick == last) pick = (pick + 3) % int(items.size());
            last = pick;
            const Item& it = items[pick];
            int up = std::clamp(int(room / it.high), 1, it.stack);
            for (int i = 0; i < facings && x + it.wide < w - .01f; ++i, x += it.wide) {
                int rows = std::max(1, int((front(z) - back(z) - .05f) / it.deep));
                int kept = r.range_int(1, up);
                for (int d = 0; d < std::min(rows, 3); ++d) {
                    bool there = r.uniform() < stock;
                    float yaw = r.range(-.12f, .12f), dx = r.range(-.003f, .003f);
                    if (there)
                        for (int u = 0; u < (d ? up : kept); ++u) kit.put(it.model, at(x + it.wide / 2 + dx, front(z) - .035f - it.deep * (d + .5f), z + u * it.high) * rz(kPi + yaw));
                }
            }
            x += r.range(.01f, .05f);
        }
    }
    // Strips of sachets hang from the top rail.
    size_t strip_model[3];
    for (int k = 0; k < 3; ++k)
        strip_model[k] = kit.model("Sachets", wares, [&](Frame q) {
            for (int i = 0; i < 6; ++i) {
                Mesh m = sheet(3, 4, labels[(2 * k + 1) % 6], q.part, {.07f, .085f}, {k * 1.f, .008f}, [&](float u, float v) {
                    float puff = std::sin(kPi * u) * std::sin(kPi * v);
                    return Vec3{.07f * (u - .5f), .009f * puff, -.09f * (i + 1) + .086f * v};
                });
                for (auto& t : m.tangents) t = -t;
                m.double_sided = true;
                q.add(m);
            }
        });
    for (int k = 0; k < 7; ++k) {
        float sway = r.range(-.05f, .05f), turn_ = r.range(-.35f, .35f);
        kit.put(strip_model[k % 3], at(-.62f + .205f * k, .02f, top - .01f) * ry(sway) * rz(kPi + turn_));
    }
    bar(f, {-w, .02f, top - .005f}, {w, .02f, top - .005f}, .003f, steel, 6);
    for (float s : {-1.f, 1.f}) bar(f, {s * w, back(top), top}, {s * w, .02f, top - .005f}, .006f, steel, 6);

    if (in.get_float("soda", 1) > .5f) {
        M shell = kit.plastic("bottle_crate", {.32f, .016f, .012f}, .5f);
        Frame q = kit.group("Bottle crate", wares).offset(w - .1f, .52f, -.004f).local(rz(.18f));
        constexpr Vec3 box{.42f, .28f, .24f};
        q.box({0, 0, .012f}, {box.x, box.y, .016f}, shell, .004f);
        for (float s : {-1.f, 1.f})
            for (float z : {.05f, .125f, .215f}) {
                q.box({0, s * box.y / 2, z}, {box.x + .012f, .012f, .05f}, shell, .004f);
                q.box({s * box.x / 2, 0, z}, {.012f, box.y, .05f}, shell, .004f);
            }
        for (float sx : {-1.f, 1.f})
            for (float sy : {-1.f, 1.f}) q.box({sx * box.x / 2, sy * box.y / 2, .122f}, {.03f, .03f, .236f}, shell, .006f);
        for (int i = 0; i < 6; ++i)
            for (int j = 0; j < 4; ++j) {
                float yaw = r.range(0, 6);
                bool there = r.uniform() < stock;
                int kind = i < 3 ? 0 : 1;
                if (there) kit.put(soda[kind], q.xf * at((i - 2.5f) * .068f, (j - 1.5f) * .066f, .022f) * rz(yaw));
            }
    }
    return kit.finish(70, 3.2f);
}
} // namespace

SIERRA_DEFINE_ASSET("street_shop_goods_rack", "object.commercial", "Kiosk shelving stocked with tins, packets and bottles", generate)
