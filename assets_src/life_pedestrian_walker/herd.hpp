#pragma once

#include "life_common.hpp"

namespace life {
enum class Species { Goat, Cow, Dog };

// Locations are given in wither heights. Stifle forward, hock back, then
// the short pastern just above the hoof. The folded leg bears weight at the carpus.
inline void legs(Body f, M coat, M hoof, M sock, bool dog, bool down, float stride, float breadth) {
    for (float s : sides)
        for (float end : sides) {
            bool front = end > 0;
            Vec3 root{end * .445f, s * breadth, .732f};
            float x = root.x + s * end * stride;
            Vec3 toe{x + (front ? .031f : -.033f), root.y, -.005f};
            Vec3 knee{root.x + (front ? -.035f : .118f), root.y, .485f};
            Vec3 hock{x * .68f + root.x * .32f + (front ? .023f : -.079f), root.y, .294f};
            if (down) {
                root.z = .255f;
                knee = {root.x + (front ? .054f : .214f), root.y * 1.3f, .118f};
                hock = {root.x + (front ? .33f : -.078f), root.y * 1.49f, .067f};
                toe = {hock.x + (front ? (dog ? .291f : -.215f) : .211f), hock.y + .032f * s, -.004f};
            }
            Vec3 ankle = toe + Vec3{-.025f, 0, .093f};
            f.sweep(coat,
                    {{root + Z * .11f - Y * (s * .047f), .055f, .087f},
                     {root, .087f, front ? .121f : .154f},
                     {knee, .077f, front ? .09f : .131f},
                     {(knee + hock) * .5f, .052f, .069f},
                     {hock, .046f, .054f},
                     {(hock + ankle) * .5f, .031f, .035f},
                     {ankle, .038f, .04f},
                     {toe + Z * .047f, .028f}},
                    12, .028f);
            if (!down && sock != coat && (front || s > 0))
                f.sweep(sock, {{{hock * .62f + ankle * .38f}, .036f, .042f}, {ankle, .041f, .044f}, {toe + Z * .042f, .03f}}, 10);
            if (dog)
                f.oval(coat, toe + Vec3{.031f, 0, .047f}, {.089f, .057f, .047f});
            else
                for (float cleft : sides) {
                    Vec3 p = toe + Y * (cleft * .021f);
                    f.sweep(hoof, {{p, .02f, .061f}, {p + Z * .021f, .022f, .06f}, {p + Vec3{-.015f, 0, .069f}, .018f, .039f}}, 8);
                }
        }
}

inline void quadruped(Scene& sc, Seed seed, Species kind, Vec3 origin, float yaw, bool grazing, bool down) {
    bool cow = kind == Species::Cow, dog = kind == Species::Dog, goat = kind == Species::Goat;
    Rng r(seed.child("breed"));
    float size = r.range(.84f, 1.06f) * (cow ? 1.375f : dog ? .542f : .721f);
    Body f(sc, cow ? "Cattle" : dog ? "Dog" : "Goat", origin, yaw, size, (cow ? 225.f : dog ? 119.f : 124.f));
    constexpr Vec3 colors[] = {
        {.021f, .016f, .014f}, {.147f, .052f, .022f}, {.391f, .21f, .086f}, {.53f, .471f, .37f}, {.065f, .035f, .021f}};
    int hue = r.range_int(0, 4);
    M coat = sc.dye("coat", colors[hue], .94f, .17f + .082f * hue);
    M hoof = sc.dye("horn", {.046f, .036f, .03f}, .77f, .16f);
    M black = sc.dye("nose", {.012f, .009f, .008f}, .61f, .09f);
    M light = sc.dye("cream", {.63f, .582f, .465f}, .93f, .61f);
    M mark = hue == 3 ? hoof : light;
    bool pied = r.chance(cow ? .7f : .44f);
    M face = cow && hue == 1 ? light : dog && hue == 2 ? hoof : coat;
    M sock = pied && hue < 3 ? light : coat;
    float b = cow ? .237f : dog ? .153f : .185f, h = cow ? .297f : dog ? .25f : .258f;
    float z = down ? h + .015f : 1 - h;
    // The back stays level as the underline tucks up behind the ribcage.
    f.sweep(coat,
            {{{-.627f, 0, z + .058f}, b * .31f, h * .38f},
             {{-.546f, 0, z + .02f}, b * .84f, h * .89f},
             {{-.401f, 0, z + .008f}, b, h},
             {{-.206f, 0, z + (dog ? .074f : .011f)}, b * .92f, h * (dog ? .69f : .94f)},
             {{.07f, 0, z - .023f}, b * 1.056f, h * 1.025f},
             {{.294f, 0, z - .017f}, b, h * 1.065f},
             {{.461f, 0, z + .004f}, b * .916f, h},
             {{.551f, 0, z + .012f}, b * .641f, h * .761f},
             {{.588f, 0, z + .019f}, b * .24f, h * .354f}},
            24, .022f);
    size_t barrel = f.mesh.positions.size();
    float salt = pied ? r.range(0, 18) : 0;
    float stride = dog ? .169f : r.range(.024f, .106f);
    legs(f, coat, hoof, sock, dog, down, stride, b * .617f);
    Vec3 base{-.576f, 0, z + h * .68f};
    if (goat || dog) {
        Vec3 tip = goat ? Vec3{-.776f, 0, z + .302f} : down ? Vec3{-.34f, -.295f, .061f} : Vec3{-1.176f, .057f, z + .218f};
        f.sweep(coat,
                {{base, .051f},
                 {{-.698f, -.034f, z + .167f}, .065f},
                 {(base + tip) * .5f + Vec3{-.121f, -.068f, down && dog ? -.135f : -.075f}, .041f},
                 {tip, .008f}},
                10, .082f);
    } else {
        Vec3 tip = down ? Vec3{-.473f, -.278f, .087f} : Vec3{-.624f, -.078f, .22f};
        f.sweep(coat, {{base, .029f}, {{-.663f, -.027f, z + .017f}, .021f}, {tip, .016f}}, 8);
        f.sweep(hoof, {{tip + Z * .061f, .021f}, {tip, .041f}, {tip - Z * (down ? .078f : .163f), .006f}}, 8, .093f);
    }
    float turn = r.range(-.41f, .41f);
    float pitch = (grazing ? 1.08f : cow ? .85f : dog ? .209f : .505f) + r.range(-.075f, .075f);
    float muzzle = cow ? .357f : dog ? .321f : .295f;
    Vec3 poll{grazing ? .874f : .692f, turn * .31f, grazing ? muzzle * std::sin(pitch) + .064f : z + (cow ? .264f : .402f)};
    float neck = cow ? .17f : .113f;
    f.sweep(coat,
            {{{.293f, 0, z + .035f}, b * .921f, h * .85f},
             {{.455f, 0, z + .088f}, neck * 1.19f, neck * 1.42f},
             {(poll + Vec3{.467f, 0, z + .152f}) * .5f, neck, neck * 1.225f},
             {poll, neck * .668f, neck * .87f}},
            16, .045f);
    auto head = f.at(poll, turn, pitch);
    float w = cow ? .137f : .115f;
    M nose = cow && face == light ? sc.dye("muzzle", {.325f, .155f, .118f}) : hoof;
    head.sweep(face,
               {{{-.102f, 0, .015f}, w * .51f, .082f},
                {{.011f, 0, 0}, w, .154f},
                {{.116f, 0, -.016f}, w * .984f, .129f},
                {{muzzle * .611f, 0, -.026f}, w * .708f, dog ? .071f : .095f},
                {{muzzle - .021f, 0, -.032f}, w * .641f, .067f},
                {{muzzle, 0, -.024f}, w * .47f, .05f}},
               16, .019f);
    head.oval(dog ? black : nose, {muzzle - .022f, 0, -.007f}, {.054f, w * .659f, dog ? .038f : .063f}, 12);
    head.line(hoof, {muzzle - .032f, -.06f, -.065f}, {muzzle - .032f, .06f, -.065f}, .006f);
    if (goat) head.sweep(face, {{{.174f, 0, -.081f}, .036f}, {{.211f, 0, -.147f}, .034f}, {{.223f, 0, -.241f}, .009f}}, 8, .111f);
    for (float s : sides) {
        head.oval(black, {.127f, w * .883f * s, .025f}, {.019f, .013f, .016f});
        head.oval(black, {muzzle + .016f, w * .38f * s, .008f}, {.014f, .012f, .013f}, 8);
        Vec3 ear{-.023f, w * .652f * s, .081f};
        Vec3 tip = dog ? Vec3{-.045f, s * .134f, .268f} : Vec3{-.087f, s * (cow ? .322f : .257f), goat ? -.034f : .069f};
        head.sweep(face, {{ear, .028f, .031f}, {(ear + tip) * .5f, .034f, .065f}, {tip, .007f, .011f}}, 10, 0, X);
        if (goat)
            head.sweep(hoof,
                       {{{.007f, s * .051f, .117f}, .031f},
                        {{-.041f, s * .068f, .217f}, .024f},
                        {{-.126f, s * .087f, .309f}, .015f},
                        {{-.232f, s * .134f, .358f}, .002f}},
                       9);
    }
    if (pied) {
        // Sample both sides of the saddle at vertices. A material switch per
        // triangle produces a sawtooth edge, particularly on the long ribs.
        auto& mesh = f.mesh;
        mesh.vertex_albedo.resize(mesh.positions.size());
        std::vector<Vec4> palette;
        for (M i = 0; i < sc.out.custom_materials.size(); i++) {
            const auto& spectrum = sc.out.custom_materials.get(i).reflectance;
            palette.emplace_back(spectrum.to_linear_srgb(), spectrum.nir_850nm());
        }
        for (size_t i = 0; i < mesh.indices.size(); i++) mesh.vertex_albedo[mesh.indices[i]] = palette[mesh.face_materials[i / 3]];
        for (size_t i = 0; i < barrel; i++) {
            Vec3 p = (mesh.positions[i] - origin) / size;
            float t = smoothstep(-.031f, .066f, fbm(p * 2.63f + Z * salt, 3));
            mesh.vertex_albedo[i] = palette[coat] * (1 - t) + palette[mark] * t;
        }
    }
}

inline void herd(Scene& sc, Seed seed, const AssetParams& in, Species kind) {
    bool cow = kind == Species::Cow, dog = kind == Species::Dog;
    Rng r(seed.child("herd"));
    int lo = cow ? 1 : 2, count = dog ? 1 : std::clamp(int(in.get_float("count", r.range_int(lo, lo + 2))), lo, lo + 2);
    for (int i = 0; i < count; i++) {
        auto mode = in.get_string("mode");
        bool down = mode == "lying" || (mode.empty() && (dog ? r.chance(.47f) : i > 0 && r.chance(.29f)));
        bool grazing = !dog && !down && (mode == "grazing" || (mode.empty() && (i == 0 || r.chance(.4f))));
        float yaw = dog ? 0 : r.range(-.38f, .38f) + (i == 2 ? kPi : 0);
        float x = count == 1 ? 0 : (i % 2 ? .38f : -.38f) + r.range(-.1f, .1f);
        float y = (i - .5f * (count - 1)) * (cow ? 1.72f : .98f);
        quadruped(sc, seed.child("animal", i), kind, {x, y, 0}, yaw, grazing, down);
    }
}
} // namespace life
