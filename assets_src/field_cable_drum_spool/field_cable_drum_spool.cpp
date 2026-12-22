#include "../jerrycan_water_cluster/models.hpp"

namespace {
using namespace goods;

// Timber cable drum standing on its flanges with a loose tail. Parameters: diameter in metres (0.6 to 1.6),
// fill (0 to 1), lying (1 lays it flat as a table).
bool generate(Seed seed, const AssetParams& in, const EnvState& env, AssetGeometry& out) {
    Kit kit(out, "field_cable_drum_spool", "object.industrial", seed, env);
    auto part = kit.part("Drum", "object.industrial"), wire = kit.part("Cable", "object.industrial");
    Rng r(seed.child("drum"));
    float R = .5f * clampf(in.get_float("diameter", 1.1f), .6f, 1.6f), fill = clampf(in.get_float("fill", .65f), 0, 1), wide = .82f * R;
    bool lying = in.get_float("lying", 0) > .5f;
    M wood = kit.timber("drum_wood", {.24f, .165f, .095f}), steel = kit.steel("bolts", .6f), cable = kit.plastic("cable_sheath", {.016f, .016f, .017f}, .035f, .42f, .7f);
    // The axle runs along the local Z axis.
    Mat4 pose = lying ? at(0, 0, -.01f) : at(0, 0, R - .012f) * rx(kHalfPi) * rz(r.range(0, 6)) * at(0, 0, -wide / 2 - .04f);
    Frame f = kit.group("Drum", part).local(pose);
    float s = kit.salt("stencil");
    for (int side = 0; side < 2; ++side) {
        float z0 = side ? wide + .04f : 0;
        // Boards clipped by the circle, in two crossed layers.
        for (int layer = 0; layer < 2; ++layer) {
            int n = std::max(5, int(2 * R / .14f));
            for (int k = 0; k < n; ++k) {
                float a = lerpf(-R, R, float(k) / n) + .003f, b = lerpf(-R, R, float(k + 1) / n) - .003f, z = z0 + .02f * layer, tint = r.range(-.5f, .5f), u0 = r.range(0, 9);
                std::vector<Vec2> outline;
                for (int i = 0; i <= 6; ++i) {
                    float y = lerpf(a, b, i / 6.f);
                    outline.push_back({std::sqrt(std::max(0.f, R * R - y * y)), y});
                }
                for (int i = 6; i >= 0; --i) outline.push_back({-outline[i].x, outline[i].y});
                Mesh m;
                m.default_material = wood;
                m.default_part = part;
                int N = int(outline.size());
                auto spin = [&](Vec2 p) { return layer ? Vec2{-p.y, p.x} : p; };
                for (float h : {.0f, .0195f}) {
                    uint32_t base_ = uint32_t(m.positions.size());
                    for (Vec2 p : outline) {
                        Vec2 q = spin(p);
                        m.positions.push_back({q.x, q.y, z + h});
                        m.normals.push_back({0, 0, h > 0 ? 1.f : -1.f});
                        m.uvs.push_back({p.y + u0, p.x + 4});
                    }
                    for (int i = 1; i + 1 < N; ++i) {
                        uint32_t p = base_ + i, q = base_ + i + 1;
                        if (h > 0) m.indices.insert(m.indices.end(), {base_, p, q});
                        else m.indices.insert(m.indices.end(), {base_, q, p});
                    }
                }
                for (int i = 0; i < N; ++i) { // rim
                    Vec2 p = spin(outline[i]), q = spin(outline[(i + 1) % N]), d = q - p;
                    if (length(d) < 1e-5f) continue;
                    Vec3 nrm = normalize(Vec3{d.y, -d.x, 0});
                    uint32_t base_ = uint32_t(m.positions.size());
                    for (Vec3 v : {Vec3{p.x, p.y, z}, Vec3{q.x, q.y, z}, Vec3{q.x, q.y, z + .0195f}, Vec3{p.x, p.y, z + .0195f}}) {
                        m.positions.push_back(v);
                        m.normals.push_back(nrm);
                        m.uvs.push_back({u0 + v.z, 4 + dot(Vec2{v.x, v.y}, d / length(d))});
                    }
                    m.indices.insert(m.indices.end(), {base_, base_ + 1, base_ + 2, base_, base_ + 2, base_ + 3});
                }
                geom_ops::compute_tangents(m);
                geom_ops::ensure_attrs(m);
                f.add(m, tint);
            }
        }
        float out_ = side ? z0 + .0395f : 0, dir = side ? 1 : -1;
        for (int k = 0; k < 6; ++k) {
            float a = kTwoPi * k / 6 + .3f;
            turn(f.local(at(.42f * R * std::cos(a), .42f * R * std::sin(a), out_) * rx(side ? 0 : kPi)), {{.026f, 0}, {.026f, .003f}, {.013f, .004f}, {.012f, .014f}, {0, .015f}}, steel, {.sides = 12, .uv = {float(k), kRaised}});
        }
        turn(f.local(at(0, 0, out_) * rx(side ? 0 : kPi)), {{.1f * R + .03f, 0}, {.1f * R + .03f, .005f}, {.055f, .006f}, {.05f, -.03f}, {0, -.03f}}, steel, {.sides = 22, .uv = {dir, kRaised}});
    }
    // Barrel and wound cable: the skin of turns is real relief in profile.
    float core = .42f * R, d = .026f, outer = lerpf(core, .9f * R, fill);
    loft(f, {disc(core, .035f), disc(core, wide + .045f)}, wood, {.sides = 30, .uv = {0, kRaised}});
    if (fill > .02f) {
        int turns = int(wide / d);
        std::vector<Ring> coil;
        for (int k = 0; k <= 3 * turns; ++k) {
            float t = k / 3.f, z = .045f + (wide - .01f) * t / turns, lump = .3f * d * float(gradient_noise({std::floor(t) * .37f, s, 0}) > .1f);
            coil.push_back(disc(outer - .5f * d * (1 - std::sqrt(std::max(0.f, 1 - sqr(2 * (t - std::floor(t)) - 1)))) + lump, z));
        }
        loft(kit.group("Cable", wire).local(pose), coil, cable, {.sides = 40, .uv = {0, kRaised}, .crease = 3});
        if (!lying) {
            // The tail drops to the ground and lies in a loose bight.
            Frame g = kit.group("Cable tail", wire);
            float y = r.range(-.25f, .25f) * wide, h = R - .012f;
            std::vector<Vec3> path;
            for (int k = 0; k <= 5; ++k) {
                float a = kHalfPi - k * .3f;
                path.push_back({(outer + .012f) * std::cos(a), y, h + (outer + .012f) * std::sin(a)});
            }
            Vec3 last = path.back();
            for (Vec3 p : {Vec3{.12f, .01f, 0}, Vec3{.3f, .06f, 0}, Vec3{.55f, .2f, 0}, Vec3{.72f, .42f, 0}, Vec3{.55f, .62f, 0}, Vec3{.36f, .5f, 0}, Vec3{.42f, .28f, .02f}, Vec3{.68f, .2f, .022f}, Vec3{.95f, .34f, 0}})
                path.push_back({last.x + p.x * .9f, y + p.y, p.x < .2f ? .35f * last.z : .011f + p.z});
            tube(g, path, .0125f, cable, 9, 4);
        }
    }
    return kit.finish(160 * R + 300 * fill * R, 3.4f);
}
} // namespace

SIERRA_DEFINE_ASSET("field_cable_drum_spool", "object.industrial", "Timber cable drum with wound cable and a loose tail", generate)
