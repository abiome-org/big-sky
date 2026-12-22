#pragma once

// The weathered skin of dead stems, shared by the standing snag and the uprooted log.

#include "../broadleaf_sapling_juvenile/plant_kit.hpp"

namespace sierra::plantkit {

inline Vec4 mix(Vec4 a, Vec4 b, float t) { return a * (1 - t) + b * t; }

struct SkinVertex {
    Vec3 p;
    Vec4 color; // linear RGB and 850 nm reflectance
    MaterialId material = 0;
    PartId part = 0;
    float moisture = 0;
};

// Rectangular vertex sheet. eval(s, t) runs over the unit square and dP/ds x dP/dt points out of the solid.
template <class Eval> Mesh skin_sheet(const char* name, int ns, int nt, Eval eval) {
    Mesh m;
    m.name = name;
    std::vector<std::pair<MaterialId, PartId>> kinds;
    size_t count = size_t(ns + 1) * size_t(nt + 1);
    m.positions.reserve(count);
    m.attrs.reserve(count);
    m.vertex_albedo.reserve(count);
    kinds.reserve(count);
    for (int i = 0; i <= ns; ++i)
        for (int j = 0; j <= nt; ++j) {
            SkinVertex v = eval(float(i) / float(ns), float(j) / float(nt));
            m.positions.push_back(v.p);
            m.vertex_albedo.push_back({clampf(v.color.x, .008f, .8f), clampf(v.color.y, .008f, .8f), clampf(v.color.z, .006f, .8f),
                                       clampf(v.color.w, .03f, .8f)});
            SurfaceAttrs a;
            a.height_above_ground = std::max(0.f, v.p.z);
            a.moisture = v.moisture;
            m.attrs.push_back(a);
            kinds.push_back({v.material, v.part});
        }
    m.indices.reserve(size_t(ns) * size_t(nt) * 6);
    for (uint32_t i = 0; i < uint32_t(ns); ++i)
        for (uint32_t j = 0; j < uint32_t(nt); ++j) {
            uint32_t a = i * uint32_t(nt + 1) + j, b = a + uint32_t(nt) + 1, c = b + 1, d = a + 1;
            if ((i + j) % 2) m.indices.insert(m.indices.end(), {a, b, c, a, c, d});
            else m.indices.insert(m.indices.end(), {a, b, d, b, c, d});
            for (uint32_t k : {a, c}) {
                m.face_materials.push_back(kinds[k].first);
                m.face_parts.push_back(kinds[k].second);
            }
        }
    m.default_material = kinds.front().first;
    m.default_part = kinds.front().second;
    geom_ops::compute_normals(m);
    return m;
}

struct DeadWood {
    Vec3 noise;
    float bark_cover = .5f, moss_cover = .3f, weathering = .6f, char_level = 0;
    MaterialId wood = 0, bark = 0, moss = 0;
    PartId wood_part = 0, bark_part = 0, moss_part = 0;

    static constexpr Vec4 silver{.262f, .244f, .214f, .39f}, sapwood{.205f, .142f, .086f, .37f}, check{.034f, .026f, .020f, .09f};
    static constexpr Vec4 ridge{.112f, .084f, .062f, .23f}, furrow{.030f, .021f, .015f, .085f}, inner{.135f, .062f, .032f, .25f};
    static constexpr Vec4 lichen{.235f, .262f, .205f, .43f}, moss_deep{.019f, .031f, .007f, .24f}, moss_bright{.054f, .082f, .014f, .43f};

    void materials(MaterialLibrary& lib) {
        auto make = [&](B base, const char* name, Vec4 c, float rough, float bump, float scale) {
            MaterialId id = wood_material(lib, base, name, c.xyz(), c.w, rough, bump, scale);
            auto m = lib.get(id);
            m.density_kg_m3 = 330;
            m.combustibility = .75f;
            return lib.set_material(m);
        };
        wood = make(B::PineDuffLitter, "Silvered snag wood", silver, .86f, .26f, 48);
        bark = make(B::PineDuffLitter, "Loose dead bark", ridge, .94f, .44f, 60);
        moss = make(B::MossLichen, "Log moss", moss_bright, .97f, .5f, 150);
    }

    struct Skin {
        Vec4 color;
        float relief = 0, bark = 0, moss = 0;
        MaterialId material = 0;
        PartId part = 0;
    };

    // `along` runs up the stem in metres, `angle` round it, `wet` from 0 to 1 is where moss finds water.
    Skin at(float along, float angle, float radius, float wet, float cling) const {
        Skin s;
        // Conifer grain spirals, so checks and bark strips wind slowly round the stem.
        float turn = angle + .055f * along;
        Vec3 rim = radial(turn) * radius;
        Vec3 q = noise + Vec3{rim.x, rim.y, along};
        float broad = fbm(q * 1.2f, 3), mid = fbm(q * 5.f, 3), fine = gradient_noise(q * 21);

        auto split = [&](float across, float lengthwise, float width) {
            float line = std::abs(gradient_noise(q * Vec3{across, across, lengthwise} + Vec3(3.1f)));
            float open = smoothstep(-.25f, .25f, gradient_noise(q * Vec3{.3f * across, .3f * across, 2 * lengthwise}));
            return open * (1 - smoothstep(0, width, line));
        };
        float crack = split(8.5f, .38f, .085f), hair = split(26, .9f, .16f);
        float rib = gradient_noise(q * Vec3{17, 17, .7f}), grain = gradient_noise(q * Vec3{62, 62, 2.2f});
        s.relief = radius * (.030f * rib + .045f * broad) + .0025f * grain - (.010f + .075f * radius) * crack - .004f * hair;
        s.color = mix(sapwood, silver, saturate(.30f + .75f * weathering + .45f * broad));
        s.color = s.color * (1 + .28f * rib + .38f * grain);
        s.color = mix(s.color, check, saturate(.92f * crack + .5f * hair));

        // Bark lets go in long strips and hangs on longest at the foot.
        float hold = bark_cover + cling - .55f + .62f * gradient_noise(q * Vec3{3.1f, 3.1f, .55f}) + .24f * mid;
        s.bark = smoothstep(0, .035f, hold);
        if (s.bark > 0) {
            float line = std::abs(gradient_noise(q * Vec3{12, 12, 1.5f} + Vec3(7)) + .3f * gradient_noise(q * Vec3{25, 25, 4}));
            float broken = std::abs(gradient_noise(q * Vec3{4.5f, 4.5f, 7.5f}));
            float plate = smoothstep(.03f, .16f, line) * (.5f + .6f * smoothstep(.015f, .07f, broken));
            float edge = 1 - smoothstep(0, .16f, hold), scale = clampf(radius / .28f, .3f, 1.3f);
            float relief = scale * (.010f + .023f * plate + .008f * mid + .004f * fine) + .012f * edge * scale;
            s.relief = lerpf(s.relief, relief, s.bark);
            Vec4 c = mix(furrow, ridge * (1 + .55f * mid + .6f * fine + .3f * broad), plate);
            c = mix(c, lichen, .55f * smoothstep(.10f, .36f, fbm(q * 6 + Vec3(3), 3)) * plate);
            s.color = mix(s.color, mix(inner, c, smoothstep(.015f, .10f, hold)), s.bark);
        } else {
            s.color = mix(s.color, lichen, .30f * smoothstep(.16f, .4f, fbm(q * 4 + Vec3(11), 3)));
        }
        s.moss = smoothstep(0, .20f, moss_cover + wet - .92f + .9f * broad + .35f * mid);
        if (s.moss > 0) {
            float cushion = .5f + .5f * gradient_noise(q * 14), tuft = gradient_noise(q * 46);
            s.relief += s.moss * (.007f + .020f * cushion + .005f * tuft);
            s.color = mix(s.color, mix(moss_deep, moss_bright, saturate(.05f + .8f * cushion + .5f * tuft)), smoothstep(.1f, .55f, s.moss));
        }
        if (char_level > 0) s.color = mix(s.color, Vec4{.020f, .019f, .018f, .035f}, saturate(1.3f * char_level + .5f * mid));
        s.material = s.moss > .4f ? moss : s.bark > .5f ? bark : wood;
        s.part = s.moss > .4f ? moss_part : s.bark > .5f ? bark_part : wood_part;
        return s;
    }
};

} // namespace sierra::plantkit
