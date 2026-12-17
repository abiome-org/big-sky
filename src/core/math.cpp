#include "sierra/math.hpp"

#include <stdexcept>

namespace sierra {

Mat4 Mat4::inverse_affine() const {
    const Vec3d a{m[0], m[4], m[8]}, b{m[1], m[5], m[9]}, c{m[2], m[6], m[10]};
    const Vec3d cofactors[] = {cross(b, c), cross(c, a), cross(a, b)};
    double det = dot(a, cofactors[0]);
    if (det == 0) throw std::domain_error("Singular affine transform");
    Mat4 inverse;
    for (int i = 0; i < 3; ++i) {
        Vec3d row = cofactors[i] * (1.0 / det);
        inverse.m[4 * i] = row.x;
        inverse.m[4 * i + 1] = row.y;
        inverse.m[4 * i + 2] = row.z;
        inverse.m[4 * i + 3] = -dot(row, Vec3d{m[3], m[7], m[11]});
    }
    return inverse;
}

namespace {
uint32_t mix(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

uint32_t lattice(uint32_t x, uint32_t y, uint32_t z) {
    return mix(x * 0x8da6b343u + y * 0xd8163841u + z * 0xcb1ab31fu + 0x976ab375u);
}

float fade(float t) {
    return t * t * t * (t * (6 * t - 15) + 10);
}

struct Cell {
    uint32_t x, y, z;
    Vec3 f;
    explicit Cell(Vec3 p) {
        Vec3 base{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
        x = static_cast<int64_t>(base.x);
        y = static_cast<int64_t>(base.y);
        z = static_cast<int64_t>(base.z);
        f = p - base;
    }
};

template <bool gradient> float noise(Vec3 p) {
    Cell c(p);
    Vec3 f = c.f;
    float u = fade(f.x), v = fade(f.y);
    auto sample = [&](int x, int y, int z) {
        uint32_t h = lattice(c.x + x, c.y + y, c.z + z);
        if constexpr (!gradient) return (h >> 8) * 0x1p-24f;
        constexpr Vec3 dirs[] = {{1, 1, 0},  {1, -1, 0},  {-1, 1, 0}, {-1, -1, 0}, {1, 0, 1},  {1, 0, -1},
                                 {-1, 0, 1}, {-1, 0, -1}, {0, 1, 1},  {0, 1, -1},  {0, -1, 1}, {0, -1, -1}};
        return dot(dirs[h % 12], {f.x - x, f.y - y, f.z - z});
    };
    auto plane = [&](int z) {
        return lerpf(lerpf(sample(0, 0, z), sample(1, 0, z), u), lerpf(sample(0, 1, z), sample(1, 1, z), u), v);
    };
    return lerpf(plane(0), plane(1), fade(f.z));
}

template <bool ridged> float fractal(Vec3 p, int octaves, float lacunarity, float gain) {
    float sum = 0, weight = 1, total = 0;
    for (int i = 0; i < octaves; ++i) {
        float n = noise<true>(p);
        if constexpr (ridged) {
            n = saturate(1 - std::abs(n));
            n *= n;
        }
        sum += weight * n;
        total += std::abs(weight);
        weight *= gain;
        // Rotate each octave to decorrelate lattice axes.
        p = Vec3{0.8f * p.y - 0.6f * p.z, 0.6f * p.y + 0.8f * p.z, p.x} * lacunarity + Vec3{13.7f, 5.3f, 9.2f};
    }
    return total > 0 ? sum / total : 0;
}
} // namespace

float hash_float(uint32_t x) {
    return (mix(x) >> 8) * 0x1p-24f;
}
float value_noise(const Vec3& p) {
    return noise<false>(p);
}
float gradient_noise(const Vec3& p) {
    return noise<true>(p);
}
float fbm(const Vec3& p, int octaves, float lacunarity, float gain) {
    return fractal<false>(p, octaves, lacunarity, gain);
}
float ridged_fbm(const Vec3& p, int octaves, float lacunarity, float gain) {
    return fractal<true>(p, octaves, lacunarity, gain);
}

Vec2 worley_noise(const Vec3& p) {
    Cell c(p);
    float first = 4, second = 4;
    auto visit = [&](int x, int y, int z) {
        uint32_t h = lattice(c.x + x, c.y + y, c.z + z);
        constexpr float scale = 1.f / 1024;
        Vec3 site{x + ((h & 1023) + .5f) * scale, y + (((h >> 10) & 1023) + .5f) * scale,
                  z + ((h >> 22) + .5f) * scale};
        float d = length_sq(site - c.f);
        second = std::min(second, std::max(first, d));
        first = std::min(first, d);
    };
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) visit(x, y, z);
    // F2 can lie beyond the 27 adjacent cells. The home cell and the
    // neighbor across its closest face each guarantee a site within sqrt(3).
    if (second > 1) {
        for (int z = -2; z <= 2; ++z)
            for (int y = -2; y <= 2; ++y)
                for (int x = -2; x <= 2; ++x) {
                    if (std::max({std::abs(x), std::abs(y), std::abs(z)}) != 2) continue;
                    Vec3 d = abs_v(Vec3{x + .5f, y + .5f, z + .5f} - c.f) - Vec3(.5f);
                    if (length_sq(vmax(d, Vec3{})) < second) visit(x, y, z);
                }
    }
    return {std::sqrt(first), std::sqrt(second)};
}

Vec3 curl_noise(const Vec3& p, float eps) {
    auto potential = [](Vec3 q) {
        return Vec3{gradient_noise(q), gradient_noise(q + Vec3{29, 17, 7}), gradient_noise(q + Vec3{5, 31, 13})};
    };
    eps = std::max(std::abs(eps), 1e-5f);
    auto diff = [&](Vec3 d) { return potential(p + d) - potential(p - d); };
    Vec3 x = diff({eps, 0, 0}), y = diff({0, eps, 0}), z = diff({0, 0, eps});
    return Vec3{y.z - z.y, z.x - x.z, x.y - y.x} / (2 * eps);
}

} // namespace sierra
