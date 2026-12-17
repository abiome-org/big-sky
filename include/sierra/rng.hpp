#pragma once

#include "sierra/math.hpp"

#include <cmath>
#include <cstdint>
#include <string_view>

namespace sierra {

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t fnv1a_64(std::string_view s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

// Hierarchical hash-based seed: child subtrees derive independent deterministic
// seeds so parallel evaluation and local edits never perturb sibling streams.
struct Seed {
    uint64_t value = 0x51e44ada7a000001ULL;

    constexpr Seed() = default;
    constexpr explicit Seed(uint64_t v) : value(v) {}

    static Seed from_u64(uint64_t v) { return Seed{splitmix64(v ^ 0x243f6a8885a308d3ULL)}; }
    static Seed from_string(std::string_view tag) { return Seed{splitmix64(fnv1a_64(tag))}; }

    Seed child(uint64_t index) const {
        return Seed{splitmix64(value ^ splitmix64(index + 0x9e3779b97f4a7c15ULL))};
    }

    Seed child(std::string_view tag, uint64_t index = 0) const {
        uint64_t h = fnv1a_64(tag);
        return Seed{splitmix64(value ^ splitmix64(h) ^ splitmix64(index * 0xd6e8feb86659fd93ULL))};
    }
};

class Rng {
public:
    explicit Rng(Seed seed) : state_(seed.value ? seed.value : 0x853c49e6748fea9bULL) {}
    explicit Rng(uint64_t seed) : Rng(Seed::from_u64(seed)) {}

    uint64_t next_u64() {
        state_ += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Uniform float in [0, 1).
    float uniform() {
        return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }

    float range(float lo, float hi) { return lo + (hi - lo) * uniform(); }

    int range_int(int lo, int hi) {
        if (hi <= lo) return lo;
        uint64_t span = static_cast<uint64_t>(hi - lo + 1);
        return lo + static_cast<int>(next_u64() % span);
    }

    bool chance(float probability) { return uniform() < probability; }

    // Box-Muller normal sample.
    float normal(float mean = 0.0f, float stddev = 1.0f) {
        float u1 = std::max(uniform(), 1e-7f);
        float u2 = uniform();
        float z = std::sqrt(-2.0f * std::log(u1)) * std::cos(kTwoPi * u2);
        return mean + stddev * z;
    }

    Vec2 disk() {
        float r = std::sqrt(uniform());
        float a = kTwoPi * uniform();
        return {r * std::cos(a), r * std::sin(a)};
    }

    Vec3 unit_sphere() {
        float z = 1.0f - 2.0f * uniform();
        float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        float phi = kTwoPi * uniform();
        return {r * std::cos(phi), r * std::sin(phi), z};
    }

    Vec3 cosine_hemisphere() {
        Vec2 d = disk();
        float z = std::sqrt(std::max(0.0f, 1.0f - d.x * d.x - d.y * d.y));
        return {d.x, d.y, z};
    }

private:
    uint64_t state_;
};

} // namespace sierra
