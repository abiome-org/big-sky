#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Hand-lettered board facing +Y. Parameters: style ("easel" folding board or "post" on two poles), text and
// second for the two lines of capitals.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "hand_painted_shop_sign", "object.commercial", seed, env);
    auto part = kit.part("Sign", "object.commercial");
    Rng r(seed.child("sign"));
    constexpr std::pair<const char*, const char*> trades[]{{"SHOP", "OPEN DAILY"}, {"TEA", "HOT FOOD"}, {"REPAIRS", "BIKE - MOTO"}, {"BARBER", "CLEAN CUTS"}, {"FRESH FISH", "MARKET PRICE"}, {"PHONE", "CHARGE HERE"}};
    int trade = r.range_int(0, 5), scheme = r.range_int(0, 4);
    std::string text = in.get_string("text", trades[trade].first), second = in.get_string("second", in.get_string("text", "").empty() ? trades[trade].second : "");
    bool post = in.get_string("style", r.chance(.5f) ? "post" : "easel") == "post";
    struct Scheme {
        Vec3 ground, letters, shade, band;
    };
    constexpr Scheme schemes[]{{{.5f, .47f, .38f}, {.3f, .016f, .012f}, {.02f, .025f, .05f}, {.02f, .07f, .24f}}, {{.02f, .09f, .27f}, {.55f, .53f, .46f}, {.01f, .015f, .03f}, {.5f, .3f, .03f}},
                               {{.5f, .31f, .035f}, {.02f, .025f, .035f}, {.32f, .02f, .014f}, {.28f, .02f, .014f}}, {{.028f, .15f, .07f}, {.55f, .5f, .38f}, {.01f, .03f, .015f}, {.5f, .3f, .03f}},
                               {{.27f, .018f, .014f}, {.56f, .52f, .42f}, {.03f, .01f, .01f}, {.52f, .5f, .43f}}};
    const Scheme c = schemes[scheme];
    Vec2 size = post ? Vec2{1.3f, .72f} : Vec2{.62f, .92f};
    float s = kit.salt("board"), wear = kit.wear;
    // A narrow board breaks its first line between words.
    std::string lower;
    if (size_t gap = text.find(' '); !post && gap != text.npos) {
        lower = text.substr(gap + 1);
        text.resize(gap);
    }
    float longest = std::max(text_width(text, 1), text_width(lower, 1));
    float big = std::min((lower.empty() ? .36f : .23f) * size.y, .82f * size.x / longest), small = second.empty() ? 0 : std::min(.15f * size.y, .74f * size.x / text_width(second, 1));
    // u and v are metres from the lower left corner of the board.
    M face = kit.skin("lettered_board", B::DarkPaintedWood, c.ground, .4f, .45f, [=](Vec2 p) {
        // The brush wavers, and strokes thin out towards their ends.
        Vec2 q = p + Vec2{noise(p, 9, 9, s), noise(p, 9, 9, s + 1)} * .01f;
        Vec2 mid{size.x / 2, second.empty() ? size.y * .52f : size.y * .6f};
        float brush = noise(p, 45, 260, s + 2), broad = cloud(p, 3, s + 3);
        Vec3 col = c.ground * (1 + .12f * brush + .16f * broad);
        float edge = std::min({p.x, p.y, size.x - p.x, size.y - p.y});
        float line = bump(edge + .004f * noise(p, 7, 7, s + 4), .035f, .008f);
        col = lerp(col, c.band, .9f * line);
        auto title = [&](Vec2 shift) {
            if (lower.empty()) return lettering_centred(text, q, mid + shift, big, 1.15f, .1f);
            Vec2 step{0, .75f * big};
            return std::max(lettering_centred(text, q, mid + step + shift, big, 1.15f, .1f), lettering_centred(lower, q, mid - step + shift, big, 1.15f, .1f));
        };
        float drop = title(Vec2{.05f, -.06f} * big), ink = title({});
        col = lerp(lerp(col, c.shade, .85f * drop), c.letters * (1 + .14f * brush), .96f * ink);
        if (!second.empty()) col = lerp(col, c.band, .93f * lettering_centred(second, q, {size.x / 2, size.y * .23f}, small, 1, .16f));
        // Flaking shows primed steel and rust near the edges.
        float flake = smoothstep(.5f, .58f, .62f * cloud(p, 11, s + 5) + .42f * wear + .22f * (1 - smoothstep(0, .1f, edge)) + .2f * broad);
        col = lerp(col, lerp(Vec3{.17f, .085f, .042f}, Vec3{.24f, .23f, .2f}, saturate(.5f + noise(p, 30, 30, s + 6))), flake);
        float splash = .55f * std::exp(-p.y / .12f) + .2f * wear * saturate(.5f + broad);
        return Skin{lerp(col, {.16f, .12f, .078f}, saturate(splash)), .38f, .42f + .4f * std::max(flake, splash), 0, {.06f * brush, .1f * flake * noise(p, 90, 90, s + 7)}};
    });
    M back = kit.enamel("board_back", {.2f, .2f, .19f}, .3f, .5f), wood = kit.timber("sign_wood", {.24f, .16f, .09f}), steel = kit.steel("nails", .6f);
    auto panel = [&](Frame f) { // the panel's lower edge at z = 0, facing +Y
        f.add(sheet(6, 4, face, f.part, size, {0, 0}, [&](float u, float v) { return Vec3{size.x * (.5f - u), .006f + .004f * std::sin(9 * u + 4 * v), size.y * v}; }));
        f.add(sheet(6, 4, back, f.part, size, {0, kRaised}, [&](float u, float v) { return Vec3{size.x * (u - .5f), .002f + .004f * std::sin(9 * (1 - u) + 4 * v), size.y * v}; }));
        for (float x : {-1.f, 1.f}) f.box({x * (size.x / 2), .002f, size.y / 2}, {.018f, .024f, size.y + .02f}, wood, .003f);
        for (float z : {0.f, 1.f}) f.box({0, .002f, z * size.y}, {size.x + .02f, .024f, .018f}, wood, .003f);
    };
    Frame f = kit.group("Sign", part);
    if (post) {
        float low = 1.25f, lean = r.range(-.03f, .03f);
        Frame g = f.local(ry(lean));
        for (float x : {-.48f, .48f}) {
            float tall = r.range(.03f, .1f);
            g.weathered_timber(seed.child("post", x > 0), {x, -.03f, -.05f}, {x + .01f, -.03f, low + size.y + tall}, {.036f, .036f}, wood, false, .01f);
        }
        panel(g.offset(0, .014f, low));
        for (float x : {-.48f, .48f})
            for (float z : {.12f, .6f}) turn(g.local(at(x, .022f, low + z) * rx(-kHalfPi)), {{.009f, 0}, {.007f, .003f}, {0, .004f}}, steel, {.sides = 8, .uv = {0, kRaised}});
    } else {
        constexpr float tilt = .2f;
        for (float way : {1.f, -1.f}) {
            Frame g = f.local(at(0, way * .23f, -.01f) * rz(way > 0 ? 0 : kPi) * rx(tilt));
            for (float x : {-.3f, .3f}) g.box({x, -.018f, .55f}, {.036f, .022f, 1.12f}, wood, .003f, x);
            panel(g.offset(0, 0, .16f));
        }
        for (float x : {-.31f, .31f}) bar(f, {x, .16f, .33f}, {x, -.16f, .33f}, .003f, steel, 6);
    }
    return kit.finish(post ? 24 : 11, 2.8f);
}
} // namespace

SIERRA_DEFINE_ASSET("hand_painted_shop_sign", "object.commercial", "Hand-lettered shop sign on posts or a folding easel", generate)
