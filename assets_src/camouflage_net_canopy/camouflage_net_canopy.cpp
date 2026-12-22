#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Garnished net held up by poles with spreaders and pegged at its edge. Parameters: width along X and depth along Y in
// metres (4 to 12), height at the poles (1.8 to 4), scheme (woodland or desert). The +Y edge is propped open.
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "camouflage_net_canopy", "object.military", seed, env);
    auto part = kit.part("Net", "object.military"), poles = kit.part("Poles", "object.military");
    Rng r(seed.child("net"));
    float W = clampf(in.get_float("width", 7.5f), 4, 12), H = clampf(in.get_float("depth", 6), 4, 12), top = clampf(in.get_float("height", 2.6f), 1.8f, 4);
    bool desert = in.get_string("scheme", "desert") != "woodland";
    Vec3 n = r.unit_sphere() * 9;
    std::vector<Vec2> peaks{{-.26f * W, .02f * H}, {.26f * W, -.04f * H}, {.02f * W, .27f * H}, {-.02f * W, -.27f * H}};
    for (auto& p : peaks) {
        float jx = r.range(-.03f, .03f), jy = r.range(-.03f, .03f);
        p += Vec2{jx * W, jy * H};
    }
    // Between its poles the net sags, and it runs down to the pegs at the edge.
    auto shape = [&](float u, float v) {
        Vec2 e{2 * u - 1, 2 * v - 1};
        float edge = std::max(std::abs(e.x), std::abs(e.y));
        float scallop = 1 - .045f * (1 - std::cos(kTwoPi * 3 * (std::abs(e.x) > std::abs(e.y) ? v : u))) * smoothstep(.75f, 1, edge);
        Vec2 p{.5f * W * e.x * scallop, .5f * H * e.y * scallop};
        float lift = 0;
        for (Vec2 q : peaks) lift = std::max(lift, std::exp(-length(p - q) / 1.5f));
        float skirt = safe_pow(std::max(0.f, 1 - safe_pow(edge, 3.5f)), .75f);
        skirt = std::max(skirt, .66f * smoothstep(.62f, .36f, std::abs(e.x)) * smoothstep(0, .6f, e.y));
        float z = top * skirt * (.7f + .3f * lift) + .09f * gradient_noise({p.x * .9f, p.y * .9f, n.x}) * skirt + .015f;
        return Vec3{p.x, p.y, z};
    };
    constexpr Vec3 desert_[]{{.15f, .105f, .055f}, {.075f, .05f, .028f}, {.1f, .1f, .048f}}, wood_[]{{.026f, .043f, .013f}, {.045f, .03f, .015f}, {.055f, .08f, .025f}};
    M leaf[3];
    for (int k = 0; k < 3; ++k) leaf[k] = kit.cloth("garnish_" + std::to_string(k), desert ? desert_[k] : wood_[k], Vec3(-1), .04f, .42f);
    M cord = kit.plastic("net_cord", desert ? Vec3{.13f, .1f, .06f} : Vec3{.03f, .04f, .02f}, .3f, .8f), pole = kit.enamel("pole_enamel", {.05f, .06f, .03f}, .15f, .25f, .5f), rope = kit.plastic("guy_rope", {.2f, .17f, .11f}, .4f, .8f), steel = kit.steel("peg", .6f);
    // Knotted mesh on the diagonal.
    CurveSet& net = kit.strands("Net", part, cord);
    int lines = int((W + H) / .42f);
    auto inside = [&](Vec2 p) { return p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1; };
    for (int way = 0; way < 2; ++way)
        for (int k = 1; k < lines; ++k) {
            float c = float(k) / lines * 2;
            std::vector<Vec3> path;
            for (int i = 0; i <= 22; ++i) {
                float u = i / 22.f, v = way ? c - u : u + c - 1;
                if (inside({u, v})) path.push_back(shape(u, v));
            }
            if (path.size() > 1) net.add_strand(path, std::vector<float>(path.size(), .0028f));
        }
    std::vector<Vec3> rim;
    for (int i = 0; i <= 96; ++i) {
        float t = i / 24.f, a = t - std::floor(t);
        int side = int(t) % 4;
        rim.push_back(side == 0 ? shape(a, 0) : side == 1 ? shape(1, a) : side == 2 ? shape(1 - a, 1) : shape(0, 1 - a));
    }
    net.add_strand(rim, std::vector<float>(rim.size(), .006f));
    // Garnish is cut into lobed strips. Patches of one colour span several strips.
    size_t strips[3][2];
    for (int c = 0; c < 3; ++c)
        for (int k = 0; k < 2; ++k)
            strips[c][k] = kit.model("Garnish", part, [&](Frame f) {
                Rng q(seed.child("garnish", 2 * c + k));
                Mesh m;
                m.default_material = leaf[c];
                m.default_part = part;
                m.double_sided = true;
                for (int i = 0; i < 9; ++i) { // lobes along a ragged ribbon
                    float x = (i - 4) * .062f, side = i % 2 ? 1 : -1, len = q.range(.09f, .19f), wide = q.range(.05f, .085f), droop = q.range(-.1f, .01f), curl = q.range(-.05f, .05f), slew = q.range(-.05f, .05f);
                    uint32_t b = uint32_t(m.positions.size());
                    for (int j = 0; j <= 4; ++j) {
                        float t = j / 4.f, half = .5f * wide * (1 - .75f * t * t) * (j == 1 ? 1.15f : 1);
                        for (float e : {-1.f, 1.f}) {
                            m.positions.push_back({x + e * half + slew * t, side * len * t, droop * t * t + curl * e * t});
                            m.normals.push_back({0, 0, 1});
                            m.uvs.push_back({x + e * half, len * t});
                        }
                    }
                    for (uint32_t j = 0; j < 4; ++j) {
                        uint32_t p = b + 2 * j;
                        if (side > 0) m.indices.insert(m.indices.end(), {p, p + 1, p + 3, p, p + 3, p + 2});
                        else m.indices.insert(m.indices.end(), {p, p + 3, p + 1, p, p + 2, p + 3});
                    }
                }
                geom_ops::compute_normals(m);
                geom_ops::compute_tangents(m);
                geom_ops::ensure_attrs(m);
                f.add(m);
            });
    int nx = int(W / .27f), ny = int(H / .21f);
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            float ju = r.range(-.4f, .4f), jv = r.range(-.4f, .4f), yaw = r.range(-.7f, .7f), size = r.range(.85f, 1.35f), shade = r.range(.75f, 1.15f), tip = r.range(-.25f, .25f), keep = r.uniform();
            float u = clampf((i + .5f * (j % 2) + ju) / nx, 0, 1), v = clampf((j + jv) / ny, 0, 1);
            float patch = gradient_noise({u * W * .75f, v * H * .75f, n.y}) + .35f * gradient_noise({u * W * 2.1f, v * H * 2.1f, n.z});
            if (keep < .1f) continue;
            Vec3 p = shape(u, v), du = shape(std::min(1.f, u + .01f), v) - shape(std::max(0.f, u - .01f), v), dv = shape(u, std::min(1.f, v + .01f)) - shape(u, std::max(0.f, v - .01f));
            Vec3 nrm = normalize(cross(du, dv)), tan = normalize(du);
            int c = patch > .12f ? 1 : patch < -.16f ? 2 : 0;
            kit.put(strips[c][(i + j) % 2], Mat4::from_basis(tan, cross(nrm, tan), nrm, p) * rz(yaw) * rx(tip) * Mat4::scale(Vec3(size)), Vec3(shade));
        }
    // Poles with batwing spreaders, then pegs and guys around the edge.
    Frame f = kit.group("Poles", poles);
    for (Vec2 p : peaks) {
        Vec3 head = shape(p.x / W + .5f, p.y / H + .5f);
        float lx = r.range(-.06f, .06f), ly = r.range(-.06f, .06f);
        bar(f, {p.x + lx, p.y + ly, -.05f}, {p.x, p.y, head.z - .03f}, .021f, pole, 10);
        turn(f.offset(p.x + .5f * lx, p.y + .5f * ly, .5f * head.z), {{.026f, -.05f}, {.026f, .05f}, {.021f, .055f}}, steel, {.sides = 12, .uv = {0, kRaised}});
        for (int k = 0; k < 4; ++k) {
            float a = kHalfPi * k + .4f;
            tube(f, {{p.x, p.y, head.z - .05f}, {p.x + .18f * std::cos(a), p.y + .18f * std::sin(a), head.z - .015f}, {p.x + .36f * std::cos(a), p.y + .36f * std::sin(a), head.z - .05f}}, .009f, pole, 6, 2);
        }
    }
    for (float x : {-.17f, .17f}) {
        Vec3 head = shape(x + .5f, .985f);
        bar(f, {head.x, head.y + .05f, -.05f}, head, .021f, pole, 10);
    }
    CurveSet& guys = kit.strands("Guys", poles, rope, CurveSet::CurveType::RoundBSpline);
    for (int side = 0; side < 4; ++side)
        for (int k = 0; k < 4; ++k) {
            float t = k / 3.f;
            Vec3 p = side == 0 ? shape(t, 0) : side == 1 ? shape(1, t) : side == 2 ? shape(1 - t, 1) : shape(0, 1 - t);
            if (k == 3) continue;
            Vec2 away = Vec2{p.x, p.y} / length(Vec2{p.x, p.y});
            float reach = r.range(.25f, .5f) + .5f * p.z;
            Vec3 q{p.x + reach * away.x, p.y + reach * away.y, .06f};
            guys.add_strand({p, lerp(p, q, .5f) - Vec3{0, 0, .01f}, q}, {.004f, .004f, .004f});
            bar(f, {q.x + .03f * away.x, q.y + .03f * away.y, .1f}, {q.x - .07f * away.x, q.y - .07f * away.y, -.14f}, .008f, steel, 6);
        }
    return kit.finish(45, 8);
}
} // namespace

SIERRA_DEFINE_ASSET("camouflage_net_canopy", "object.military", "Garnished camouflage net on poles", generate)
