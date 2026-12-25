#pragma once

/* ============================================================================
 * BigSky 1:1 CUDA Port of src/core/math.cpp, src/core/events_common.cpp,
 * and src/core/material.cpp (ALL 1,296 LOC + ALL 24 MicroDetailType Shaders)
 *
 * Uses BigskySierraMaterial (192 B) and BigskySierraInstanceState (48 B)
 * matching c_bridge/sierra_scene_bridge.h byte-for-byte.
 * ============================================================================ */

#include "bigsky_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace sierra_cuda {

static constexpr float kPi     = 3.14159265358979323846f;
static constexpr float kTwoPi  = 6.28318530717958647692f;
static constexpr float kInvPi  = 0.31830988618379067154f;
static constexpr float kHalfPi = 1.57079632679489661923f;

__host__ __device__ __forceinline__ float deg_to_rad(float d) { return d * (kPi / 180.0f); }
__host__ __device__ __forceinline__ float rad_to_deg(float r) { return r * (180.0f / kPi); }
__host__ __device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
__host__ __device__ __forceinline__ float saturate(float x) { return clampf(x, 0.0f, 1.0f); }
__host__ __device__ __forceinline__ float lerpf(float a, float b, float t) { return a + (b - a) * t; }
__host__ __device__ __forceinline__ float sqr(float x) { return x * x; }
__host__ __device__ __forceinline__ float smoothstep(float edge0, float edge1, float x) {
    float t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}
__host__ __device__ __forceinline__ float remap(float v, float in0, float in1, float out0, float out1) {
    float t = (in1 != in0) ? (v - in0) / (in1 - in0) : 0.0f;
    return out0 + (out1 - out0) * t;
}

/* ============================================================================
 * Core Vector, Matrix, Basis, Light, & Spectrum Types
 * ============================================================================ */

struct SVec2 {
    float x, y;
    __host__ __device__ __forceinline__ SVec2() : x(0.0f), y(0.0f) {}
    __host__ __device__ __forceinline__ SVec2(float x_, float y_) : x(x_), y(y_) {}
    __host__ __device__ __forceinline__ explicit SVec2(float v) : x(v), y(v) {}

    __host__ __device__ __forceinline__ SVec2 operator+(const SVec2& o) const { return {x + o.x, y + o.y}; }
    __host__ __device__ __forceinline__ SVec2 operator-(const SVec2& o) const { return {x - o.x, y - o.y}; }
    __host__ __device__ __forceinline__ SVec2 operator*(float s) const { return {x * s, y * s}; }
    __host__ __device__ __forceinline__ SVec2 operator/(float s) const { return {x / s, y / s}; }
    __host__ __device__ __forceinline__ SVec2 operator*(const SVec2& o) const { return {x * o.x, y * o.y}; }
    __host__ __device__ __forceinline__ SVec2& operator+=(const SVec2& o) { x += o.x; y += o.y; return *this; }
    __host__ __device__ __forceinline__ SVec2& operator*=(float s) { x *= s; y *= s; return *this; }
};

__host__ __device__ __forceinline__ SVec2 operator*(float s, const SVec2& v) { return {v.x * s, v.y * s}; }

struct SVec3 {
    float x, y, z;
    __host__ __device__ __forceinline__ SVec3() : x(0.0f), y(0.0f), z(0.0f) {}
    __host__ __device__ __forceinline__ SVec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    __host__ __device__ __forceinline__ explicit SVec3(float v) : x(v), y(v), z(v) {}

    __host__ __device__ __forceinline__ float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    __host__ __device__ __forceinline__ float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    __host__ __device__ __forceinline__ SVec3 operator-() const { return {-x, -y, -z}; }
    __host__ __device__ __forceinline__ SVec3 operator+(const SVec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ __forceinline__ SVec3 operator-(const SVec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __host__ __device__ __forceinline__ SVec3 operator*(const SVec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    __host__ __device__ __forceinline__ SVec3 operator/(const SVec3& o) const { return {x / o.x, y / o.y, z / o.z}; }
    __host__ __device__ __forceinline__ SVec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    __host__ __device__ __forceinline__ SVec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    __host__ __device__ __forceinline__ SVec3& operator+=(const SVec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    __host__ __device__ __forceinline__ SVec3& operator-=(const SVec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    __host__ __device__ __forceinline__ SVec3& operator*=(const SVec3& o) { x *= o.x; y *= o.y; z *= o.z; return *this; }
    __host__ __device__ __forceinline__ SVec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

__host__ __device__ __forceinline__ SVec3 operator*(float s, const SVec3& v) { return {v.x * s, v.y * s, v.z * s}; }

struct SVec4 {
    float x, y, z, w;
    __host__ __device__ __forceinline__ SVec4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    __host__ __device__ __forceinline__ SVec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    __host__ __device__ __forceinline__ SVec4(const SVec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    __host__ __device__ __forceinline__ SVec3 xyz() const { return {x, y, z}; }
};

struct SVec3d {
    double x, y, z;
    __host__ __device__ __forceinline__ SVec3d() : x(0.0), y(0.0), z(0.0) {}
    __host__ __device__ __forceinline__ SVec3d(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    __host__ __device__ __forceinline__ explicit SVec3d(const SVec3& v) : x(v.x), y(v.y), z(v.z) {}
    __host__ __device__ __forceinline__ SVec3 to_float() const { return {(float)x, (float)y, (float)z}; }
    __host__ __device__ __forceinline__ SVec3d operator+(const SVec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    __host__ __device__ __forceinline__ SVec3d operator-(const SVec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    __host__ __device__ __forceinline__ SVec3d operator*(double s) const { return {x * s, y * s, z * s}; }
};

__host__ __device__ __forceinline__ float dot(const SVec2& a, const SVec2& b) { return a.x * b.x + a.y * b.y; }
__host__ __device__ __forceinline__ float length(const SVec2& v) { return sqrtf(dot(v, v)); }

__host__ __device__ __forceinline__ float dot(const SVec3& a, const SVec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ __forceinline__ SVec3 cross(const SVec3& a, const SVec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ __forceinline__ float length_sq(const SVec3& v) { return dot(v, v); }
__host__ __device__ __forceinline__ float length(const SVec3& v) { return sqrtf(length_sq(v)); }
__host__ __device__ __forceinline__ SVec3 normalize(const SVec3& v) {
    float l = length(v);
    return l > 1e-12f ? v * (1.0f / l) : SVec3{0.0f, 0.0f, 1.0f};
}
__host__ __device__ __forceinline__ SVec3 lerp(const SVec3& a, const SVec3& b, float t) {
    return a + (b - a) * t;
}
__host__ __device__ __forceinline__ SVec3 vmin(const SVec3& a, const SVec3& b) {
    return {fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)};
}
__host__ __device__ __forceinline__ SVec3 vmax(const SVec3& a, const SVec3& b) {
    return {fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)};
}
__host__ __device__ __forceinline__ SVec3 clamp(const SVec3& v, float lo, float hi) {
    return {clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}
__host__ __device__ __forceinline__ SVec3 abs_v(const SVec3& v) {
    return {fabsf(v.x), fabsf(v.y), fabsf(v.z)};
}
__host__ __device__ __forceinline__ SVec3 pow_v(const SVec3& v, float p) {
    auto spow = [](float x, float e) -> float {
        return x > 0.0f ? powf(x, e) : (e == 0.0f ? 1.0f : 0.0f);
    };
    return {spow(v.x, p), spow(v.y, p), spow(v.z, p)};
}
__host__ __device__ __forceinline__ SVec3 exp_v(const SVec3& v) {
    return {expf(v.x), expf(v.y), expf(v.z)};
}
__host__ __device__ __forceinline__ float max_component(const SVec3& v) {
    return fmaxf(v.x, fmaxf(v.y, v.z));
}
__host__ __device__ __forceinline__ float luminance(const SVec3& rgb) {
    return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z;
}

__host__ __device__ __forceinline__ double dot(const SVec3d& a, const SVec3d& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__host__ __device__ __forceinline__ double length(const SVec3d& v) { return sqrt(dot(v, v)); }
__host__ __device__ __forceinline__ SVec3d normalize(const SVec3d& v) {
    double l = length(v);
    return l > 1e-15 ? v * (1.0 / l) : SVec3d{0.0, 0.0, 1.0};
}

struct SBasis {
    SVec3 tangent;
    SVec3 bitangent;
    SVec3 normal;

    __host__ __device__ __forceinline__ SBasis()
        : tangent(1.0f, 0.0f, 0.0f), bitangent(0.0f, 1.0f, 0.0f), normal(0.0f, 0.0f, 1.0f) {}

    __host__ __device__ __forceinline__ static SBasis from_normal(const SVec3& n) {
        SBasis b;
        b.normal = normalize(n);
        float sign = copysignf(1.0f, b.normal.z);
        float a = -1.0f / (sign + b.normal.z);
        float bb = b.normal.x * b.normal.y * a;
        b.tangent = {1.0f + sign * b.normal.x * b.normal.x * a, sign * bb, -sign * b.normal.x};
        b.bitangent = {bb, sign + b.normal.y * b.normal.y * a, -b.normal.y};
        return b;
    }

    __host__ __device__ __forceinline__ SVec3 to_world(const SVec3& local) const {
        return tangent * local.x + bitangent * local.y + normal * local.z;
    }
    __host__ __device__ __forceinline__ SVec3 to_local(const SVec3& world) const {
        return {dot(world, tangent), dot(world, bitangent), dot(world, normal)};
    }
};

struct SLight {
    SVec3 rgb;
    float nir;
    __host__ __device__ __forceinline__ SLight() : rgb(0.0f, 0.0f, 0.0f), nir(0.0f) {}
    __host__ __device__ __forceinline__ SLight(SVec3 r, float n) : rgb(r), nir(n) {}
    __host__ __device__ __forceinline__ explicit SLight(float v) : rgb(v, v, v), nir(v) {}
    __host__ __device__ __forceinline__ SLight operator+(const SLight& b) const { return {rgb + b.rgb, nir + b.nir}; }
    __host__ __device__ __forceinline__ SLight operator-(const SLight& b) const { return {rgb - b.rgb, nir - b.nir}; }
    __host__ __device__ __forceinline__ SLight operator*(const SLight& b) const { return {rgb * b.rgb, nir * b.nir}; }
    __host__ __device__ __forceinline__ SLight operator/(const SLight& b) const { return {rgb / b.rgb, nir / b.nir}; }
    __host__ __device__ __forceinline__ SLight operator*(float s) const { return {rgb * s, nir * s}; }
    __host__ __device__ __forceinline__ SLight& operator+=(const SLight& b) { rgb += b.rgb; nir += b.nir; return *this; }
    __host__ __device__ __forceinline__ SLight& operator*=(const SLight& b) { rgb *= b.rgb; nir *= b.nir; return *this; }
    __host__ __device__ __forceinline__ float peak() const { return fmaxf(max_component(rgb), nir); }
};

__host__ __device__ __forceinline__ SLight attenuation(const SLight& depth) {
    return {exp_v(-depth.rgb), expf(-depth.nir)};
}

struct SSpectrum12 {
    static constexpr int kBands = 12;
    float v[12];

    __host__ __device__ __forceinline__ SSpectrum12() {
        for (int i = 0; i < 12; ++i) v[i] = 0.5f;
    }
    __host__ __device__ __forceinline__ explicit SSpectrum12(float c) {
        for (int i = 0; i < 12; ++i) v[i] = c;
    }

    __host__ __device__ __forceinline__ static float wavelength_nm(int i) {
        constexpr float kWl[12] = {
            400.0f, 440.0f, 480.0f, 520.0f, 560.0f, 600.0f,
            640.0f, 680.0f, 720.0f, 780.0f, 850.0f, 950.0f
        };
        return kWl[i];
    }

    __host__ __device__ __forceinline__ SVec3 to_linear_srgb() const {
        constexpr float w[9][3] = {
            { 0.012472708f, -0.011259867f,  0.083036423f},
            { 0.048370738f, -0.057334767f,  0.599642301f},
            {-0.128685397f,  0.100532764f,  0.402114240f},
            {-0.286279231f,  0.458833811f,  0.002912323f},
            { 0.170124721f,  0.452236842f, -0.056764304f},
            { 0.719679735f,  0.090383275f, -0.025718451f},
            { 0.401119378f, -0.026883815f, -0.004756043f},
            { 0.059897253f, -0.006151320f, -0.000444277f},
            { 0.003300092f, -0.000356922f, -0.000022213f}
        };
        float r = 0.0f, g = 0.0f, b = 0.0f;
        for (int i = 0; i < 9; ++i) {
            float val = v[i];
            r += w[i][0] * val;
            g += w[i][1] * val;
            b += w[i][2] * val;
        }
        return {r, g, b};
    }

    __host__ __device__ __forceinline__ float nir_850nm() const { return v[10]; }
};

__host__ __device__ __forceinline__ SVec3 spectrum12_to_linear_srgb(const float v[12]) {
    constexpr float w[9][3] = {
        { 0.012472708f, -0.011259867f,  0.083036423f},
        { 0.048370738f, -0.057334767f,  0.599642301f},
        {-0.128685397f,  0.100532764f,  0.402114240f},
        {-0.286279231f,  0.458833811f,  0.002912323f},
        { 0.170124721f,  0.452236842f, -0.056764304f},
        { 0.719679735f,  0.090383275f, -0.025718451f},
        { 0.401119378f, -0.026883815f, -0.004756043f},
        { 0.059897253f, -0.006151320f, -0.000444277f},
        { 0.003300092f, -0.000356922f, -0.000022213f}
    };
    float r = 0.0f, g = 0.0f, b = 0.0f;
    for (int i = 0; i < 9; ++i) {
        float val = v[i];
        r += w[i][0] * val;
        g += w[i][1] * val;
        b += w[i][2] * val;
    }
    return {r, g, b};
}

/* ============================================================================
 * Deterministic Seed & RNG (Bit-for-Bit Match to include/sierra/rng.hpp)
 * ============================================================================ */

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__host__ __device__ __forceinline__ uint64_t fnv1a_64_cstr(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint64_t)(unsigned char)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

struct SSeed {
    uint64_t value;
    __host__ __device__ __forceinline__ SSeed() : value(0x51e44ada7a000001ULL) {}
    __host__ __device__ __forceinline__ explicit SSeed(uint64_t v) : value(v) {}

    __host__ __device__ __forceinline__ static SSeed from_u64(uint64_t v) {
        return SSeed{splitmix64(v ^ 0x243f6a8885a308d3ULL)};
    }
    __host__ __device__ __forceinline__ SSeed child(uint64_t index) const {
        return SSeed{splitmix64(value ^ splitmix64(index + 0x9e3779b97f4a7c15ULL))};
    }
    __host__ __device__ __forceinline__ SSeed child_hash(uint64_t tag_hash, uint64_t index = 0ULL) const {
        return SSeed{splitmix64(value ^ splitmix64(tag_hash) ^ splitmix64(index * 0xd6e8feb86659fd93ULL))};
    }
    __host__ __device__ __forceinline__ SSeed child(const char* tag, uint64_t index = 0ULL) const {
        return child_hash(fnv1a_64_cstr(tag), index);
    }
};

struct SRng {
    uint64_t state;
    __host__ __device__ __forceinline__ explicit SRng(SSeed seed)
        : state(seed.value ? seed.value : 0x853c49e6748fea9bULL) {}
    __host__ __device__ __forceinline__ explicit SRng(uint64_t seed) : SRng(SSeed::from_u64(seed)) {}

    __host__ __device__ __forceinline__ uint64_t next_u64() {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    __host__ __device__ __forceinline__ float uniform() {
        return (float)(uint32_t)(next_u64() >> 40) * (1.0f / 16777216.0f);
    }
    __host__ __device__ __forceinline__ float range(float lo, float hi) {
        return lo + (hi - lo) * uniform();
    }
    __host__ __device__ __forceinline__ bool chance(float p) { return uniform() < p; }
    __host__ __device__ __forceinline__ SVec2 disk() {
        float r = sqrtf(uniform());
        float a = kTwoPi * uniform();
        return {r * cosf(a), r * sinf(a)};
    }
    __host__ __device__ __forceinline__ SVec3 cosine_hemisphere() {
        SVec2 d = disk();
        float z = sqrtf(fmaxf(0.0f, 1.0f - d.x * d.x - d.y * d.y));
        return {d.x, d.y, z};
    }
};

/* ============================================================================
 * Deterministic Procedural Noise (Exact 1:1 Port of src/core/math.cpp)
 * ============================================================================ */

__host__ __device__ __forceinline__ uint32_t mix_u32(uint32_t x) {
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    x = ((x >> 16) ^ x) * 0x45d9f3bu;
    return (x >> 16) ^ x;
}

__host__ __device__ __forceinline__ uint32_t lattice_u32(uint32_t x, uint32_t y, uint32_t z) {
    return mix_u32(x * 0x8da6b343u + y * 0xd8163841u + z * 0xcb1ab31fu + 0x976ab375u);
}

__host__ __device__ __forceinline__ float fade5(float t) {
    return t * t * t * (t * (6.0f * t - 15.0f) + 10.0f);
}

__host__ __device__ __forceinline__ float hash_float(uint32_t x) {
    return (float)(mix_u32(x) >> 8) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ float grad_dot12(uint32_t h, float dx, float dy, float dz) {
    uint32_t idx = h % 12u;
    float u = (idx < 8u) ? dx : dy;
    float v = (idx < 4u) ? dy : dz;
    return ((idx & 2u) ? -u : u) + ((idx & 1u) ? -v : v);
}

__host__ __device__ __forceinline__ float value_noise(const SVec3& p) {
    float bx = floorf(p.x), by = floorf(p.y), bz = floorf(p.z);
    uint32_t cx = (uint32_t)(int32_t)bx;
    uint32_t cy = (uint32_t)(int32_t)by;
    uint32_t cz = (uint32_t)(int32_t)bz;
    float fx = p.x - bx, fy = p.y - by, fz = p.z - bz;
    float u = fade5(fx), v = fade5(fy), w = fade5(fz);
    auto s = [&](uint32_t dx, uint32_t dy, uint32_t dz) -> float {
        return (float)(lattice_u32(cx + dx, cy + dy, cz + dz) >> 8) * (1.0f / 16777216.0f);
    };
    float p0 = lerpf(lerpf(s(0, 0, 0), s(1, 0, 0), u), lerpf(s(0, 1, 0), s(1, 1, 0), u), v);
    float p1 = lerpf(lerpf(s(0, 0, 1), s(1, 0, 1), u), lerpf(s(0, 1, 1), s(1, 1, 1), u), v);
    return lerpf(p0, p1, w);
}

__host__ __device__ __forceinline__ float gradient_noise(const SVec3& p) {
    float bx = floorf(p.x), by = floorf(p.y), bz = floorf(p.z);
    uint32_t cx = (uint32_t)(int32_t)bx;
    uint32_t cy = (uint32_t)(int32_t)by;
    uint32_t cz = (uint32_t)(int32_t)bz;
    float fx = p.x - bx, fy = p.y - by, fz = p.z - bz;
    float u = fade5(fx), v = fade5(fy), w = fade5(fz);
    auto s = [&](int dx, int dy, int dz) -> float {
        return grad_dot12(lattice_u32(cx + (uint32_t)dx, cy + (uint32_t)dy, cz + (uint32_t)dz),
                          fx - (float)dx, fy - (float)dy, fz - (float)dz);
    };
    float p0 = lerpf(lerpf(s(0, 0, 0), s(1, 0, 0), u), lerpf(s(0, 1, 0), s(1, 1, 0), u), v);
    float p1 = lerpf(lerpf(s(0, 0, 1), s(1, 0, 1), u), lerpf(s(0, 1, 1), s(1, 1, 1), u), v);
    return lerpf(p0, p1, w);
}

__host__ __device__ inline float fbm(SVec3 p, int octaves = 4, float lacunarity = 2.02f, float gain = 0.5f) {
    float sum = 0.0f, weight = 1.0f, total = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += weight * gradient_noise(p);
        total += fabsf(weight);
        weight *= gain;
        p = SVec3{0.8f * p.y - 0.6f * p.z, 0.6f * p.y + 0.8f * p.z, p.x} * lacunarity + SVec3{13.7f, 5.3f, 9.2f};
    }
    return total > 0.0f ? sum / total : 0.0f;
}

__host__ __device__ inline float ridged_fbm(SVec3 p, int octaves = 4, float lacunarity = 2.05f, float gain = 0.5f) {
    float sum = 0.0f, weight = 1.0f, total = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        float n = saturate(1.0f - fabsf(gradient_noise(p)));
        n *= n;
        sum += weight * n;
        total += fabsf(weight);
        weight *= gain;
        p = SVec3{0.8f * p.y - 0.6f * p.z, 0.6f * p.y + 0.8f * p.z, p.x} * lacunarity + SVec3{13.7f, 5.3f, 9.2f};
    }
    return total > 0.0f ? sum / total : 0.0f;
}

__host__ __device__ inline SVec2 worley_noise(const SVec3& p) {
    float bx = floorf(p.x), by = floorf(p.y), bz = floorf(p.z);
    uint32_t cx = (uint32_t)(int32_t)bx;
    uint32_t cy = (uint32_t)(int32_t)by;
    uint32_t cz = (uint32_t)(int32_t)bz;
    SVec3 cf{p.x - bx, p.y - by, p.z - bz};
    float first = 4.0f, second = 4.0f;
    auto visit = [&](int x, int y, int z) {
        uint32_t h = lattice_u32(cx + (uint32_t)x, cy + (uint32_t)y, cz + (uint32_t)z);
        constexpr float scale = 1.0f / 1024.0f;
        SVec3 site{
            (float)x + ((float)(h & 1023u) + 0.5f) * scale,
            (float)y + ((float)((h >> 10) & 1023u) + 0.5f) * scale,
            (float)z + ((float)(h >> 22) + 0.5f) * scale
        };
        float d = length_sq(site - cf);
        second = fminf(second, fmaxf(first, d));
        first = fminf(first, d);
    };
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) visit(x, y, z);
    if (second > 1.0f) {
        for (int z = -2; z <= 2; ++z)
            for (int y = -2; y <= 2; ++y)
                for (int x = -2; x <= 2; ++x) {
                    int ax = x < 0 ? -x : x;
                    int ay = y < 0 ? -y : y;
                    int az = z < 0 ? -z : z;
                    int m = ax > ay ? (ax > az ? ax : az) : (ay > az ? ay : az);
                    if (m != 2) continue;
                    SVec3 d = abs_v(SVec3{(float)x + 0.5f, (float)y + 0.5f, (float)z + 0.5f} - cf) - SVec3(0.5f);
                    if (length_sq(vmax(d, SVec3(0.0f))) < second) visit(x, y, z);
                }
    }
    return {sqrtf(first), sqrtf(second)};
}

/* ============================================================================
 * Blackbody Spectral Radiance (Exact 1:1 Port of src/core/events_common.cpp)
 * ============================================================================ */

__host__ __device__ inline SSpectrum12 blackbody_radiance_12(float temperature_k) {
    SSpectrum12 out(0.0f);
    if (!(temperature_k > 420.0f) || !isfinite(temperature_k)) return out;
    constexpr double daylight[12] = {
        0.919, 1.165, 1.288, 1.164, 1.111, 1.0,
        0.930, 0.870, 0.684, 0.704, 0.57,  0.47
    };
    constexpr double c2_nm_k = 1.438776877e7;
    auto planck_raw = [](double nm, double T) -> double {
        double x = c2_nm_k / (nm * T);
        if (x > 700.0) return 0.0;
        double l_um = nm * 1e-3;
        double l5 = l_um * l_um * l_um * l_um * l_um;
        return 1.0 / (l5 * expm1(x));
    };
    const double ref_600 = planck_raw(600.0, 1500.0);
    const double scale = 12.0 / (ref_600 > 1e-30 ? ref_600 : 1e-30);
    double T = (double)temperature_k;
    if (T < 420.0) T = 420.0;
    if (T > 25000.0) T = 25000.0;
    for (int i = 0; i < 12; ++i) {
        double b = planck_raw((double)SSpectrum12::wavelength_nm(i), T) * scale / daylight[i];
        out.v[i] = (float)(b < 1e5 ? b : 1e5);
    }
    return out;
}

/* ============================================================================
 * Surface Attributes & Evaluated Surface Structs
 * ============================================================================ */

struct SSurfaceAttrs {
    float curvature;
    float ao;
    float height_above_ground;
    float sky_exposure;
    float drip_factor;
    float moisture;
    float color_jitter;
    float wear;

    __host__ __device__ __forceinline__ static SSurfaceAttrs defaults() {
        return {0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
};

struct SEvaluatedSurface {
    SVec3    albedo;
    SVec3    transmittance;
    float    nir_reflectance;
    float    nir_transmittance;
    float    roughness;
    float    metallic;
    float    ior;
    float    coat_weight;
    float    coat_roughness;
    SVec3    bump_normal;
    SVec3    emission;
    float    nir_emission;
    float    thermal_k;
    uint32_t mat_class;
    SVec3    tangent;
    float    anisotropy;
    float    subsurface;
};

/* ============================================================================
 * Procedural Material Helpers (Exact 1:1 Port of src/core/material.cpp)
 * ============================================================================ */

struct SDetail {
    float height;
    float gain;
    float roughness;
    SVec3 tint;
    float soil;

    __host__ __device__ __forceinline__ SDetail()
        : height(0.0f), gain(1.0f), roughness(0.0f), tint(1.0f, 1.0f, 1.0f), soil(0.0f) {}
};

struct SGrain {
    float edge;
    SVec3 offset;
    uint32_t id;
    __host__ __device__ __forceinline__ float random(uint32_t k) const {
        return hash_float(id + k * 0x9e3779b9u);
    }
};

__host__ __device__ __forceinline__ uint32_t cell_id(float x, float y, float z) {
    return (uint32_t)(int64_t)x * 0x8da6b343u +
           (uint32_t)(int64_t)y * 0xd8163841u +
           (uint32_t)(int64_t)z * 0xcb1ab31fu;
}

__host__ __device__ inline SGrain grain_at(SVec3 p) {
    SVec3 base{floorf(p.x), floorf(p.y), floorf(p.z)};
    SVec3 f = p - base;
    uint32_t home = cell_id(base.x, base.y, base.z);
    float first = 16.0f, second = 16.0f;
    SGrain g{};
    for (int z = -1; z <= 1; ++z)
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                uint32_t id = home + cell_id((float)x, (float)y, (float)z);
                uint32_t bits = (uint32_t)(hash_float(id) * 16777216.0f);
                constexpr float scale = 0.8f / 255.0f;
                SVec3 offset{
                    f.x - (float)x - 0.1f - scale * (float)(bits & 255u),
                    f.y - (float)y - 0.1f - scale * (float)((bits >> 8) & 255u),
                    f.z - (float)z - 0.1f - scale * (float)(bits >> 16)
                };
                float d = length_sq(offset);
                if (d < first) {
                    second = first;
                    first = d;
                    g.offset = offset;
                    g.id = id;
                } else {
                    second = fminf(second, d);
                }
            }
    g.edge = sqrtf(second) - sqrtf(first);
    return g;
}

struct SStone {
    float cover;
    float height;
    float contact;
};

__host__ __device__ __forceinline__ SStone crushed(const SGrain& g, float density) {
    if (g.random(1u) >= density) return {0.0f, 0.0f, 0.0f};
    float rim = 0.03f + 0.22f * g.random(2u);
    auto plane = [&](uint32_t k) -> float {
        SVec3 tilt = SVec3{g.random(k), g.random(k + 1u), g.random(k + 2u)} * 2.0f - SVec3(1.0f);
        return 0.3f + 0.16f * g.random(k + 3u) + 0.62f * dot(tilt, g.offset);
    };
    float rise = g.edge - rim;
    float p0 = fmaxf(0.04f, plane(3u));
    float p1 = fmaxf(0.04f, plane(7u));
    float h = fminf(1.7f * fmaxf(0.0f, rise), fminf(p0, p1));
    return {
        smoothstep(0.0f, 0.045f, rise),
        h,
        1.0f - smoothstep(0.0f, 0.13f, fabsf(rise))
    };
}

struct SStrand {
    float cover;
    float height;
    float shade;
    uint32_t id;
    __host__ __device__ __forceinline__ SStrand() : cover(0.0f), height(0.0f), shade(0.0f), id(0u) {}
    __host__ __device__ __forceinline__ float random(uint32_t k) const {
        return hash_float(id + k * 0x9e3779b9u);
    }
};

__host__ __device__ inline SStrand strands(SVec2 p, float radius, int layers) {
    constexpr float len = 4.4f, row = 0.22f;
    constexpr float degrees[6] = {0.0f, 55.0f, 115.0f, 24.0f, 87.0f, 146.0f};
    p += SVec2{gradient_noise({0.17f * p.x, 0.17f * p.y, 3.0f}),
               gradient_noise({0.17f * p.x, 0.17f * p.y, 11.0f})} * 0.85f;
    SStrand top;
    for (int layer = 0; layer < layers; ++layer) {
        float a = deg_to_rad(degrees[layer]);
        float c = cosf(a), s = sinf(a);
        SVec2 q{c * p.x + s * p.y, c * p.y - s * p.x};
        float home = floorf(q.y / row);
        for (int j = -1; j <= 1; ++j) {
            float r = home + (float)j;
            float u = q.x / len + hash_float(cell_id(r, (float)layer, 71.0f));
            float fu = floorf(u);
            uint32_t id = cell_id(fu, r, (float)layer);
            auto rnd = [&](uint32_t k) -> float { return hash_float(id + k * 0x9e3779b9u); };
            float along = 2.0f * (u - fu) - 1.0f;
            float reach = 0.62f + 0.36f * rnd(1u);
            if (fabsf(along) > reach) continue;
            float curve = (rnd(2u) - 0.5f) * 1.7f * along + (rnd(3u) - 0.5f) * 0.6f * along * along;
            float across = fabsf(q.y / row - r - 0.2f - 0.6f * rnd(4u) - curve) * row;
            float width = radius * sqrtf(fmaxf(0.0f, 1.0f - sqr(along / reach)));
            top.shade = fmaxf(top.shade, 1.0f - smoothstep(width, width + 2.6f * radius, across));
            if (across >= width) continue;
            float height = 1.0f - 0.05f * (float)layer + 0.3f * rnd(5u);
            if (height <= top.height) continue;
            top.cover = sqrtf(fmaxf(0.0f, 1.0f - sqr(across / width)));
            top.height = height;
            top.id = id;
        }
    }
    return top;
}

struct SGround {
    enum Kind { None = 0, Earth = 1, Gravel = 2, Duff = 3, Turf = 4 };
    int   kind;
    float scale;
    float stones;
    float fissures;
    float compact;
    float moss;
    float bare;
    int   plane;

    __host__ __device__ __forceinline__ SGround()
        : kind(None), scale(1.0f), stones(0.0f), fissures(0.0f),
          compact(0.0f), moss(0.0f), bare(0.0f), plane(2) {}
};

__host__ __device__ inline SDetail sample_earth(const SGround& g, SVec3 p) {
    SVec3 m = p / g.scale;
    bool gravel = (g.kind == SGround::Gravel);
    float crumb = gradient_noise(p * 0.61f);
    float grit = gradient_noise(p * 2.5f);
    float bend = gradient_noise(m * 6.1f);
    float loose = 1.0f - g.compact;
    SDetail d;
    float lump = gravel ? 0.0f : smoothstep(-0.12f, 0.3f, gradient_noise(m * 21.0f + SVec3(0.4f * crumb)) + 0.3f * bend);
    float matrix = 1.0f + (0.46f * crumb + 0.6f * grit) * (0.45f + 0.55f * loose) + 0.22f * loose * (lump - 0.5f);
    float rise = (0.0042f * crumb + 0.0015f * grit + 0.0065f * lump) * (0.35f + 0.65f * loose);
    if (gravel) {
        SGrain chip = grain_at(m * 43.0f + SVec3(0.2f * bend));
        SStone stone = crushed(chip, 0.35f + 0.6f * g.stones);
        float tone = 0.66f + 0.72f * chip.random(12u);
        matrix = lerpf(matrix * (1.0f - 0.5f * stone.contact), tone * (1.0f + 0.2f * grit), stone.cover);
        rise += 0.011f * stone.height;
    } else {
        SGrain clod = grain_at(m * 3.9f + SVec3{0.34f, -0.27f, 0.21f} * bend + SVec3(0.05f * crumb));
        float gap = (1.0f - smoothstep(0.01f, 0.2f, clod.edge)) * g.fissures;
        float crack = (1.0f - smoothstep(0.006f, 0.034f, clod.edge + 0.02f * grit)) * g.fissures;
        SVec3 tilt{clod.random(3u) - 0.5f, clod.random(4u) - 0.5f, clod.random(5u) - 0.5f};
        rise += loose * (0.03f * dot(tilt, clod.offset) * smoothstep(0.0f, 0.2f, clod.edge) - 0.006f * gap - 0.0045f * crack);
        matrix *= (1.0f + 0.26f * loose * (clod.random(2u) - 0.5f)) * (1.0f - 0.24f * gap) * (1.0f - 0.5f * crack);
    }
    SGrain pebble = grain_at(m * 18.5f + SVec3{0.17f, 0.13f, -0.16f} * bend + SVec3(0.07f * crumb));
    SStone stone = crushed(pebble, g.stones);
    float tone = pebble.random(12u), hue = pebble.random(13u);
    float value = gravel ? 0.55f + 1.0f * tone : 0.72f + 1.5f * tone * tone;
    SVec3 mineral = hue < 0.3f ? SVec3{1.13f, 0.97f, 0.8f}
                  : (hue < 0.72f ? SVec3{1.0f, 1.01f, 1.02f} : SVec3{0.94f, 1.0f, 1.09f});
    if (!gravel) mineral *= SVec3{0.93f, 1.05f, 1.24f};
    d.gain = lerpf(matrix * (1.0f - 0.4f * stone.contact), value * (1.0f + 0.3f * grit + 0.18f * crumb), stone.cover);
    d.tint = lerp(SVec3{1.0f, 1.0f - 0.05f * crumb, 1.0f - 0.12f * crumb}, mineral, stone.cover);
    d.height = 2.1f * g.scale * (rise + (0.8f - 0.35f * g.compact) * 0.027f * stone.height);
    d.roughness = 0.35f - 0.6f * stone.cover - 0.5f * g.compact + 0.4f * grit;
    return d;
}

__host__ __device__ __forceinline__ SVec2 litter_plane(SVec3 p, int axis) {
    return axis == 2 ? SVec2{p.x, p.y} : (axis == 1 ? SVec2{p.x, p.z} : SVec2{p.y, p.z});
}

__host__ __device__ inline SDetail sample_duff(const SGround& g, SVec3 p) {
    float humus = gradient_noise(p * 0.8f);
    float crumb = gradient_noise(p * 3.1f);
    SGrain flake = grain_at(p * 0.74f + SVec3(0.16f * humus));
    SStone chip = crushed(flake, 0.42f);
    SStrand needle = strands(litter_plane(p, g.plane), 0.031f, 6);
    SDetail d;
    d.gain = (0.5f + 0.3f * humus + 0.4f * crumb) * (1.0f - 0.5f * needle.shade);
    d.tint = lerp(SVec3{0.96f, 1.0f, 1.1f}, SVec3{0.74f, 1.5f, 0.9f}, g.moss * smoothstep(-0.25f, 0.25f, humus));
    d.height = 0.10f * humus + 0.045f * crumb;
    d.roughness = 0.4f;
    if (chip.cover > 0.0f) {
        float kind = flake.random(13u), tone = 0.72f + 0.85f * flake.random(12u);
        SVec3 color = kind < 0.4f ? SVec3{1.12f, 0.92f, 0.82f}
                    : (kind < 0.75f ? SVec3{1.05f, 1.06f, 0.95f} : SVec3{0.87f, 1.02f, 1.35f});
        d.gain = lerpf(d.gain, tone * (1.0f + 0.3f * crumb) * (1.0f - 0.3f * needle.shade), chip.cover);
        d.tint = lerp(d.tint, color, chip.cover);
        d.height += 0.16f * chip.height;
        d.roughness -= 0.4f * chip.cover;
    }
    if (needle.cover > 0.0f) {
        float age = needle.random(7u), tone = needle.random(8u);
        SVec3 color = age < 0.45f ? SVec3{1.08f, 0.95f, 0.88f}
                    : (age < 0.7f ? SVec3{1.02f, 1.1f, 1.12f} : SVec3{0.86f, 1.05f, 1.5f});
        d.gain = (0.62f + 1.9f * tone * tone) * (0.72f + 0.5f * needle.cover) * (0.6f + 0.4f * needle.height);
        d.tint = color;
        d.height += 0.05f * needle.height + 0.042f * needle.cover;
        d.roughness = -0.3f;
    }
    return d;
}

__host__ __device__ inline SDetail sample_turf(const SGround& g, SVec3 p) {
    SVec3 m = p / g.scale;
    float fine = gradient_noise(p * 0.9f);
    float sward = gradient_noise(m * 4.1f);
    float tuft = gradient_noise(m * 23.0f + SVec3(0.9f * sward)) + 0.7f * gradient_noise(m * 51.0f) + 0.35f * sward;
    SStrand blade = strands(litter_plane(p, g.plane), 0.075f, 6);
    float crown = smoothstep(-0.75f, 0.7f, tuft + 0.2f * fine);
    float cured = smoothstep(0.62f, 0.9f, blade.random(9u) + 0.5f * g.compact);
    SDetail d;
    d.soil = g.bare * (1.0f - 0.8f * crown) * (1.0f - blade.cover);
    d.gain = (0.62f + 0.22f * fine) * (1.0f - 0.3f * blade.shade);
    d.tint = {1.0f, 0.98f, 1.0f};
    d.height = 0.16f * crown + 0.07f * fine;
    if (blade.cover > 0.0f) {
        d.gain = (0.55f + 0.95f * blade.random(8u)) * (0.62f + 0.5f * blade.cover) * (0.55f + 0.4f * blade.height);
        d.tint = lerp(SVec3{0.93f, 1.04f, 0.87f}, SVec3{1.42f, 1.08f, 1.05f}, cured);
        d.height += 0.07f * blade.height + 0.07f * blade.cover;
    }
    d.gain *= (0.52f + 0.72f * crown) * (1.0f + 0.16f * sward);
    d.roughness = 0.2f;
    return d;
}

__host__ __device__ __noinline__ inline SDetail sample_ground(const SGround& g, SVec3 p) {
    SDetail d = g.kind == SGround::Turf ? sample_turf(g, p)
              : (g.kind == SGround::Duff ? sample_duff(g, p) : sample_earth(g, p));
    d.gain *= g.kind == SGround::Turf ? 1.147f
            : (g.kind == SGround::Duff ? 0.895f
            : (g.kind == SGround::Gravel ? 1.176f : 1.065f));
    d.tint *= g.kind == SGround::Turf ? SVec3{0.842f, 0.917f, 1.042f}
            : (g.kind == SGround::Duff ? SVec3{1.008f, 0.987f, 0.903f}
            : (g.kind == SGround::Gravel ? SVec3{0.986f, 1.003f, 1.02f} : SVec3{1.0f, 0.995f, 0.989f}));
    return d;
}

__host__ __device__ __forceinline__ float raveling(SVec2 uv, SVec3 world) {
    float u = fabsf(uv.x) + 0.075f * gradient_noise(world * 1.3f) + 0.05f * gradient_noise(world * 7.3f)
              + 0.035f * gradient_noise(world * 38.0f);
    return smoothstep(0.87f, 0.97f, u);
}

__host__ __device__ __noinline__ inline SDetail sample_detail(uint32_t type, SVec3 p) {
    SDetail d;
    switch (type) {
    case BIGSKY_SIERRA_MICRO_BARK_FISSURE: {
        p.z *= 0.23f;
        float warp = gradient_noise(p * 0.68f);
        p += SVec3{0.58f, -0.37f, 0.19f} * warp;
        float ridge = 1.0f - 2.6f * fabsf(gradient_noise(p * SVec3{1.9f, 1.9f, 0.55f}));
        float fiber = gradient_noise(p * SVec3{4.0f, 4.0f, 1.6f});
        float thread = gradient_noise(p * SVec3{11.0f, 11.0f, 1.3f} + SVec3(0.5f * fiber));
        SVec2 cell = worley_noise(p + SVec3(0.12f * fiber));
        float groove = (1.0f - smoothstep(0.006f, 0.135f, cell.y - cell.x)) * (0.7f + 0.5f * warp);
        float split = smoothstep(0.72f, 0.97f, ridge) * (0.6f + 0.8f * fmaxf(0.0f, fiber));
        float fleck = gradient_noise(p * SVec3{10.0f, 10.0f, 6.0f});
        float rope = gradient_noise(p * SVec3{0.31f, 0.31f, 0.09f} + SVec3(0.35f * warp))
                   + 0.6f * gradient_noise(p * SVec3{0.11f, 0.11f, 0.035f});
        float furrow = smoothstep(0.10f, 0.55f, -rope);
        d.height = 0.098f * fiber + 0.034f * thread + 0.027f * fleck - 0.20f * groove - 0.11f * split + 0.30f * rope;
        d.gain = fmaxf(0.12f, (1.0f + 0.41f * fiber + 0.30f * thread + 0.22f * fleck + 0.3f * warp - 0.71f * groove - 0.42f * split) *
                              (1.0f + 0.22f * rope - 0.38f * furrow));
        d.tint = {1.0f, 0.95f - 0.06f * groove, 0.86f - 0.14f * groove};
        break;
    }
    case BIGSKY_SIERRA_MICRO_CLAPBOARD_SIDING:
    case BIGSKY_SIERRA_MICRO_CEDAR_SHAKE:
    case BIGSKY_SIERRA_MICRO_BOARD_AND_BATTEN:
    case BIGSKY_SIERRA_MICRO_STONE_VENEER:
    case BIGSKY_SIERRA_MICRO_RUNNING_BOND_BRICK: {
        bool brick = (type == BIGSKY_SIERRA_MICRO_RUNNING_BOND_BRICK);
        bool stone = (type == BIGSKY_SIERRA_MICRO_STONE_VENEER);
        bool lap = (type == BIGSKY_SIERRA_MICRO_CLAPBOARD_SIDING);
        bool vertical = (type == BIGSKY_SIERRA_MICRO_BOARD_AND_BATTEN);
        float pitch = brick ? 0.075f : (stone ? 0.165f : (lap ? 0.147f : 0.196f));
        float row = vertical ? 0.0f : floorf(p.z / pitch);
        float width = brick ? 0.225f : (stone ? 0.402f : (vertical ? 0.31f : 0.135f));
        float offset = brick ? row * 0.5f : value_noise({row, 17.0f, 3.0f});
        float grain = gradient_noise(p * (lap ? SVec3{6.0f, 5.0f, 287.0f} : SVec3{212.0f, 4.0f, 8.0f}));
        float u = p.x / width + offset;
        float v = p.z / pitch;
        if (stone) {
            u += 0.04f * gradient_noise(p * 17.0f);
            v += 0.054f * gradient_noise(p * 14.0f);
        }
        float tone = value_noise({lap ? 0.0f : floorf(u), row, 12.0f}) - 0.5f;
        float dx = width * fabsf(u - roundf(u));
        float dz = pitch * fabsf(v - roundf(v));
        float gap = lap ? dz : (vertical ? dx : fminf(dx, dz));
        if (stone || brick) {
            float joint = 1.0f - smoothstep(0.002f, stone ? 0.012f : 0.006f, gap);
            float coarse = gradient_noise(p * 39.0f);
            d.height = 0.082f * coarse + 0.044f * grain - 0.32f * joint;
            d.gain = 1.0f + 0.39f * tone + 0.22f * grain + 0.25f * coarse;
            d.tint = lerp(SVec3{1.0f, 1.0f + 0.27f * tone, 1.0f + 0.45f * tone}, SVec3{1.18f, 1.7f, 1.9f}, joint);
        } else {
            float seam = 1.0f - smoothstep(0.0004f, 0.004f, gap);
            float batten = vertical ? 1.0f - smoothstep(0.018f, 0.024f, dx) : 0.0f;
            d.height = 0.043f * grain + 0.24f * batten - 0.19f * seam;
            d.gain = 1.0f + (lap ? 0.09f : 0.27f) * tone + 0.15f * grain - 0.41f * seam + 0.06f * batten;
            if (!vertical) d.gain *= 1.0f - 0.11f * smoothstep(0.85f, 1.0f, v - floorf(v));
        }
        d.roughness = tone - grain;
        break;
    }
    case BIGSKY_SIERRA_MICRO_STUCCO_TROWEL: {
        float swirl = gradient_noise(p * SVec3{0.18f, 0.18f, 0.33f});
        float tooth = gradient_noise(p * 1.85f + SVec3(swirl));
        float ridges = smoothstep(-0.18f, 0.25f, tooth + swirl * 0.38f);
        d.height = 0.099f * ridges + 0.068f * tooth + 0.12f * swirl;
        d.gain = 0.94f + 0.12f * ridges + 0.18f * tooth + 0.12f * swirl;
        d.roughness = 0.5f - ridges;
        break;
    }
    case BIGSKY_SIERRA_MICRO_SNOW_SPARKLE: {
        float ice = gradient_noise(p);
        d.height = 0.12f * ice;
        d.gain = 1.0f + 0.055f * ice;
        d.roughness = -ice;
        break;
    }
    case BIGSKY_SIERRA_MICRO_WOOD_GRAIN: {
        p.z *= 0.085f;
        float curl = gradient_noise(p * 0.38f);
        float rings = sinf(6.0f * (length(SVec2{p.x, p.y}) + curl));
        float grain = gradient_noise(p * 4.0f);
        d.height = 0.1f * rings + 0.046f * grain;
        d.gain = 1.0f + 0.16f * rings + 0.18f * grain + 0.17f * curl;
        break;
    }
    case BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE: {
        float wax = gradient_noise(p);
        d.height = 0.22f * wax;
        d.gain = 1.0f + 0.1f * wax;
        d.roughness = -wax;
        break;
    }
    case BIGSKY_SIERRA_MICRO_BRICK_MASONRY:
    case BIGSKY_SIERRA_MICRO_LIME_MORTAR: {
        bool brick = (type == BIGSKY_SIERRA_MICRO_BRICK_MASONRY);
        float sand = gradient_noise(p * 4.0f);
        float clay = gradient_noise(p * SVec3{0.65f, 0.65f, 1.7f});
        float pits = smoothstep(0.34f, 0.65f, sand);
        d.height = 0.048f * sand + 0.106f * clay - 0.065f * pits;
        d.gain = 1.0f + (brick ? 0.33f : 0.19f) * clay + 0.26f * sand - 0.43f * pits;
        if (brick) d.tint = {1.0f, 1.0f + 0.24f * clay, 1.0f + 0.35f * clay};
        d.roughness = clay - sand;
        break;
    }
    case BIGSKY_SIERRA_MICRO_CONCRETE_CAST: {
        float aggregate = gradient_noise(p * 2.3f);
        float pores = smoothstep(0.36f, 0.63f, gradient_noise(p * 6.0f));
        float board = gradient_noise(p * SVec3{0.07f, 0.07f, 1.2f});
        d.height = 0.091f * aggregate - 0.04f * pores + 0.073f * board;
        d.gain = 1.0f + 0.27f * aggregate + 0.13f * board - 0.49f * pores;
        d.roughness = pores - aggregate;
        break;
    }
    case BIGSKY_SIERRA_MICRO_GRANITE_MINERAL: {
        SVec3 mp = p * 0.08f;
        float broad = fbm(mp, 3);
        float medium = fbm(p * 0.35f, 3);
        SVec3 wp = p * 0.16f + SVec3{broad * 1.6f, medium * 1.6f, broad * 1.2f};
        SVec2 macro_cell = worley_noise(wp);
        float seam = (1.0f - smoothstep(0.0f, 0.035f, macro_cell.y - macro_cell.x)) * smoothstep(0.15f, 0.65f, -broad);
        SVec2 cell = worley_noise(p * 0.85f);
        float grain = gradient_noise(p * 2.4f);
        float mica = 1.0f - smoothstep(0.14f, 0.32f, cell.x + 0.09f * grain);
        float quartz = smoothstep(0.24f, 0.48f, cell.y - cell.x);
        d.tint = lerp(SVec3{1.08f, 1.01f, 0.94f}, SVec3{1.15f, 1.19f, 1.24f}, quartz);
        d.gain = (1.0f - 0.78f * mica) * (1.0f + 0.28f * grain + 0.24f * broad + 0.14f * medium) * (1.0f - 0.42f * seam);
        d.height = 0.16f * broad + 0.09f * medium - 0.18f * seam + 0.045f * grain + 0.055f * quartz - 0.055f * mica;
        d.roughness = 0.22f * seam - 0.55f * quartz - 0.45f * mica;
        break;
    }
    case BIGSKY_SIERRA_MICRO_CORRUGATED_METAL:
    case BIGSKY_SIERRA_MICRO_RUSTED_METAL: {
        float spangle = value_noise(p * 3.0f) - 0.5f;
        float streak = gradient_noise(p * SVec3{1.0f, 1.0f, 0.15f});
        float rust = (type == BIGSKY_SIERRA_MICRO_RUSTED_METAL) ? smoothstep(-0.23f, 0.3f, streak + 0.6f * spangle) : 0.0f;
        d.height = 0.044f * spangle + 0.052f * streak + 0.12f * rust;
        d.gain = 1.0f + 0.28f * spangle + 0.2f * streak;
        d.tint = {1.0f + 0.36f * rust, 1.0f - 0.28f * rust, 1.0f - 0.55f * rust};
        d.roughness = rust + spangle;
        break;
    }
    case BIGSKY_SIERRA_MICRO_WATER_FLOW:
    case BIGSKY_SIERRA_MICRO_WATER_RIPPLE: {
        float swell = gradient_noise(p * SVec3{0.5f, 1.7f, 1.0f});
        d.height = 0.43f * swell + 0.11f * gradient_noise(p * 3.8f);
        break;
    }
    case BIGSKY_SIERRA_MICRO_SHINGLE_ROOF: {
        float row = floorf(p.y / 0.14f);
        float tab_x = p.x / 0.32f + 0.5f * row;
        float lip = 1.0f - smoothstep(0.0f, 0.022f, p.y - 0.14f * row);
        float joint = 1.0f - smoothstep(0.0f, 0.008f, 0.32f * fabsf(tab_x - roundf(tab_x)));
        float tab = value_noise({floorf(tab_x), row, 0.0f}) - 0.5f;
        float grit = gradient_noise(p * 48.0f);
        d.height = 0.075f * grit + 0.055f * tab - 0.16f * lip - 0.09f * joint;
        d.gain = (0.93f + 0.34f * grit + 0.28f * tab) * (1.0f - 0.49f * lip) * (1.0f - 0.4f * joint);
        d.tint = {1.0f + 0.04f * tab, 1.0f + 0.01f * tab, 1.0f - 0.04f * tab};
        d.roughness = 0.25f * grit - 0.18f * tab;
        break;
    }
    case BIGSKY_SIERRA_MICRO_ASPHALT_PAVING: {
        float agg = gradient_noise(p * 2.4f);
        float grit = gradient_noise(p * 8.1f);
        SGrain chip = grain_at(p * 3.4f);
        SStone stone = crushed(chip, 0.72f);
        float tone = chip.random(12u);
        d.height = 0.07f * agg + 0.028f * grit + 0.12f * stone.height;
        d.gain = lerpf(0.91f + 0.27f * grit - 0.18f * stone.contact,
                       0.82f + 1.18f * tone * tone + 0.23f * grit, stone.cover) * (1.0f + 0.22f * agg);
        d.tint = {1.0f + 0.07f * stone.cover * (chip.random(13u) - 0.3f), 1.0f, 1.0f - 0.07f * agg};
        d.roughness = 0.22f * agg - 0.14f * stone.cover;
        break;
    }
    case BIGSKY_SIERRA_MICRO_MEMBRANE_ROOF: {
        float grain = gradient_noise(p * 1.4f);
        float seam_x = fabsf(sinf(p.x * 0.145f));
        float seam = 1.0f - smoothstep(0.0f, 0.045f, seam_x);
        float dust = fbm(p * 0.055f, 3);
        d.height = 0.03f * grain + 0.06f * seam;
        d.gain = (1.0f + 0.10f * grain + 0.16f * dust) * (1.0f - 0.14f * seam);
        d.tint = {1.0f + 0.03f * dust, 1.0f + 0.01f * dust, 1.0f - 0.04f * dust};
        d.roughness = 0.24f * dust + 0.15f * seam;
        break;
    }
    default:
        break;
    }
    return d;
}

__host__ __device__ __noinline__ inline void burn_surface(
    SEvaluatedSurface& s, SVec3 pos, SVec3 geom, SVec2 uv,
    float crevice, float severity, float temperature, bool bark)
{
    bool foliage = (s.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE);
    float patch = fbm(pos * 0.83f, 4);
    float grain = fbm(pos * 28.0f, 3);
    float seam = 0.0f;
    float charred = smoothstep(0.12f, 0.64f, severity);
    if (foliage) {
        float wilt = smoothstep(0.06f, 0.34f, severity);
        float roast = smoothstep(0.34f, 0.56f, severity);
        float mottle = 1.0f + 0.48f * patch + 0.25f * grain;
        SVec3 dry = lerp(SVec3{0.125f, 0.108f, 0.058f}, SVec3{0.062f, 0.040f, 0.024f}, roast);
        s.albedo = lerp(s.albedo, dry * mottle, wilt);
        s.nir_reflectance = lerpf(s.nir_reflectance, lerpf(0.22f, 0.055f, roast), wilt);
        float margin = smoothstep(0.72f, 0.99f, fmaxf(fabsf(2.0f * uv.x - 1.0f), uv.y));
        charred = smoothstep(0.50f, 0.64f, severity + roast * margin * (0.15f + 0.06f * grain));
        s.bump_normal = normalize(s.bump_normal + SBasis::from_normal(geom).tangent *
                                  ((2.0f * uv.x - 1.0f) * margin * roast * 0.28f));
    }
    if (!foliage || temperature > 480.0f) {
        SVec3 q = pos * (bark ? SVec3{22.0f, 22.0f, 9.0f} : SVec3{12.0f, 12.0f, 8.0f}) + SVec3(0.38f * grain);
        auto crack = [](SVec3 cp) -> float {
            SVec2 cell = worley_noise(cp);
            return 1.0f - smoothstep(0.008f, 0.085f, cell.y - cell.x);
        };
        seam = crack(q);
        if (!foliage) {
            SBasis frame = SBasis::from_normal(geom);
            SVec3 gt = frame.tangent * (crack(q + frame.tangent * 0.055f) - crack(q - frame.tangent * 0.055f));
            SVec3 gb = frame.bitangent * (crack(q + frame.bitangent * 0.055f) - crack(q - frame.bitangent * 0.055f));
            s.bump_normal = normalize(s.bump_normal + (gt + gb) * ((bark ? 0.96f : 0.35f) * charred));
        }
        if (temperature > 480.0f) {
            float oxygen = smoothstep(-0.25f, 0.25f, patch + grain);
            float pockets = smoothstep(0.32f, 0.56f, grain + 0.4f * patch);
            float glow = fmaxf(seam * oxygen, pockets);
            if (bark) glow = fmaxf(glow, seam * smoothstep(-0.4f, 0.14f, patch + 0.52f * grain));
            s.thermal_k = lerpf(480.0f, temperature, glow);
            if (glow > 0.0f) {
                SSpectrum12 spec = blackbody_radiance_12(s.thermal_k);
                s.emission = vmax(SVec3(0.0f), spec.to_linear_srgb()) * glow;
                s.nir_emission = spec.nir_850nm() * glow;
            }
        }
    }
    float carbon = 1.0f + 0.48f * patch - 0.52f * seam;
    if (bark) carbon *= clampf(1.42f + 0.95f * grain + 0.83f * gradient_noise(pos * 9.0f), 0.4f, 2.8f);
    s.albedo = lerp(s.albedo, SVec3{0.016f, 0.015f, 0.014f} * carbon, charred);
    s.nir_reflectance = lerpf(s.nir_reflectance, 0.02f * carbon, charred);
    s.roughness = lerpf(s.roughness, 0.95f, charred);
    if (!foliage && geom.z > 0.55f && severity > 0.64f) {
        float ash = smoothstep(0.64f, 0.9f, severity) * smoothstep(0.55f, 0.94f, geom.z)
                  * smoothstep(0.26f, 0.55f, patch + 0.4f * grain + crevice + 0.21f * seam);
        s.albedo = lerp(s.albedo, SVec3{0.46f, 0.44f, 0.41f}, ash);
        s.nir_reflectance = lerpf(s.nir_reflectance, 0.43f, ash);
        s.emission *= (1.0f - ash);
        s.nir_emission *= (1.0f - ash);
    }
}

struct SWave {
    SVec2 slope;
    float height;
    __host__ __device__ __forceinline__ SWave() : slope(0.0f, 0.0f), height(0.0f) {}
};

__host__ __device__ inline SWave wave2d(SVec2 p, uint32_t channel) {
    SVec2 base{floorf(p.x), floorf(p.y)};
    SVec2 f = p - base;
    auto rate = [](float t) -> float { return 30.0f * t * t * (t * (t - 2.0f) + 1.0f); };
    SVec2 g[4];
    float v[4];
    for (int k = 0; k < 4; ++k) {
        float x = (float)(k & 1), y = (float)(k >> 1);
        float a = kTwoPi * hash_float(cell_id(base.x + x, base.y + y, (float)channel));
        g[k] = {cosf(a), sinf(a)};
        v[k] = dot(g[k], f - SVec2{x, y});
    }
    float u = fade5(f.x), w = fade5(f.y);
    float cr = v[0] - v[1] - v[2] + v[3];
    SWave out;
    out.height = v[0] + u * (v[1] - v[0]) + w * (v[2] - v[0]) + u * w * cr;
    out.slope = g[0] + (g[1] - g[0]) * u + (g[2] - g[0]) * w + (g[0] - g[1] - g[2] + g[3]) * (u * w) +
                SVec2{rate(f.x) * (v[1] - v[0] + w * cr), rate(f.y) * (v[2] - v[0] + u * cr)};
    return out;
}

__host__ __device__ inline SWave drawn_wave(SVec2 p, SVec2 axis, float len, float run, uint32_t channel) {
    SWave sum;
    for (int k = -2; k <= 2; ++k) {
        int ak = k < 0 ? -k : k;
        float weight = (float)(3 - ak) / 9.0f;
        SWave w = wave2d((p + axis * (0.5f * (float)k * run)) / len, channel);
        sum.slope += w.slope * weight;
        sum.height += w.height * weight;
    }
    return sum;
}

__host__ __device__ inline SVec2 breeze(SVec2 p, float scale) {
    SVec2 q = p * scale;
    SVec2 r{0.8f * q.x - 0.6f * q.y, 0.6f * q.x + 0.8f * q.y};
    SWave w3 = wave2d(r * 3.1f, 3u);
    return wave2d(q * 0.37f, 1u).slope * 0.42f + wave2d(q * 1.13f, 2u).slope * 0.40f +
           SVec2{0.8f, -0.6f} * (0.24f * w3.slope.x) + SVec2{0.6f, 0.8f} * (0.24f * w3.slope.y);
}

__host__ __device__ inline SVec2 water_current(SVec2 p, SVec2 flow, float depth) {
    float speed = length(flow);
    if (speed < 0.02f) return {0.0f, 0.0f};
    SVec2 down = flow / speed;
    SVec2 across{-down.y, down.x};
    float froude = speed / sqrtf(9.81f * fmaxf(0.03f, depth));
    float energy = smoothstep(0.10f, 0.95f, froude);
    float octave = clampf(log2f(fmaxf(0.06f, 0.64f * speed * speed) / 0.06f), 0.0f, 3.99f);
    int band = (int)octave;
    float mix_w = octave - (float)band;
    auto standing = [&](int k) -> SVec2 {
        float len = 0.06f * (float)(1 << k) * 1.3f;
        return drawn_wave(p, across, len, 1.5f * len, (uint32_t)(10 + k)).slope;
    };
    SVec2 slope = (standing(band) * (1.0f - mix_w) + standing(band + 1) * mix_w) * (0.42f * energy);
    float sp = smoothstep(0.05f, 0.8f, speed);
    slope += drawn_wave(p, down, 0.075f, 0.20f, 20u).slope * (0.13f * sp);
    slope += drawn_wave(p, down, 0.26f, 0.55f, 21u).slope * (0.07f * sp);
    slope += wave2d(p / 0.034f, 22u).slope * (0.14f * energy);
    return slope;
}

__host__ __device__ inline float foam_cover(SVec2 p, SVec2 flow, float amount) {
    if (amount <= 0.0f) return 0.0f;
    float speed = length(flow);
    float onset = smoothstep(0.0f, 0.12f, amount);
    SVec2 down = speed > 0.02f ? flow / speed : SVec2{1.0f, 0.0f};
    SVec2 across{-down.y, down.x};
    float raft = 0.6f * drawn_wave(p, across, 0.50f, 0.5f, 30u).height
               + 1.9f * drawn_wave(p, down, 0.19f, 1.1f, 31u).height
               + 1.1f * drawn_wave(p, down, 0.05f, 0.35f, 34u).height
               + 0.25f * wave2d(p / 0.037f, 35u).height;
    float density = onset * (0.45f * amount - 0.36f + 1.35f * raft);
    float veil = 0.10f * onset * smoothstep(-0.15f, 0.7f, density);
    if (density <= 0.0f) return veil;
    SVec2 warp = wave2d(p / 0.16f, 32u).slope * 0.016f + wave2d(p / 0.05f, 33u).slope * 0.006f;
    auto net = [&](float scale) -> float {
        SVec2 cell = worley_noise(SVec3{(p.x + warp.x) * scale, (p.y + warp.y) * scale, 3.7f});
        return 1.0f - smoothstep(0.0f, 0.08f + 0.40f * density, cell.y - cell.x);
    };
    float lace = fmaxf(0.9f * net(13.0f), fmaxf(0.75f * net(34.0f), 0.55f * net(90.0f)));
    float crest = smoothstep(0.45f, 1.0f, density);
    return fminf(0.80f, veil + 0.60f * lace * smoothstep(0.0f, 0.55f, density) + 0.30f * crest);
}

__host__ __device__ inline SVec3 rain_ripples(SVec3 pos) {
    SVec2 p{pos.x * 5.0f, pos.y * 5.0f};
    SVec2 base{floorf(p.x), floorf(p.y)};
    SVec3 slope{0.0f, 0.0f, 0.0f};
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            SVec2 cell = base + SVec2{(float)i, (float)j};
            uint32_t h = (uint32_t)(int64_t)cell.x * 0x8da6b343u + (uint32_t)(int64_t)cell.y * 0xd8163841u;
            SVec2 d = p - cell - SVec2{hash_float(h), hash_float(h + 1u)};
            float r = length(d);
            float age = hash_float(h + 2u);
            float front = r - (0.14f + 0.64f * age);
            if (fabsf(front) >= 0.22f) continue;
            float envelope = (1.0f - smoothstep(0.04f, 0.22f, fabsf(front))) * (1.0f - 0.72f * age);
            slope += SVec3{d.x, d.y, 0.0f} * (0.042f * envelope * sinf(55.0f * front) / fmaxf(0.08f, r));
        }
    return slope;
}

__host__ __device__ inline void snow_relief(SEvaluatedSurface& s, SVec3 pos, SVec3 n, float snow) {
    float drift = fbm(pos * SVec3{0.57f, 2.1f, 0.8f}, 3);
    float phase = 17.0f * (pos.y - 0.32f * pos.x) + 9.0f * drift + 3.0f * gradient_noise(pos * 0.65f);
    float ripple = gradient_noise(pos * SVec3{2.3f, 7.0f, 1.0f});
    float ridge = (0.034f + 0.026f * drift) * cosf(phase) + 0.024f * ripple;
    SVec3 slope{0.029f * drift - 0.32f * ridge, ridge, 0.0f};
    s.bump_normal = normalize(lerp(s.bump_normal, normalize(n + slope), snow));
    float ice = smoothstep(0.76f, 0.95f, value_noise(pos * 310.0f));
    s.coat_weight = saturate(s.coat_weight + 0.65f * ice * snow);
    s.coat_roughness = lerpf(s.coat_roughness, 0.105f, snow);
}

__host__ __device__ inline SGround ground_conditions(
    const BigskySierraMaterial& mat, SVec3 base_rgb, float base_nir,
    SVec3 world, SVec3 geom, SVec2 uv, bool lawn, bool lane)
{
    SGround g;
    bool living = base_nir > 2.5f * base_rgb.x;
    if (lawn && (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE ||
                 (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOREST_DUFF && living))) {
        g.kind = SGround::Turf;
    } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOREST_DUFF) {
        g.kind = SGround::Duff;
    } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_SOIL_GRAVEL) {
        g.kind = (mat.flags & BIGSKY_SIERRA_MAT_FLAG_GRAVEL) ? SGround::Gravel : SGround::Earth;
    } else {
        return g;
    }
    g.scale = (g.kind == SGround::Turf) ? 88.0f : mat.bump_scale;
    SVec3 axis = abs_v(geom);
    g.plane = axis.z > 0.5f ? 2 : (axis.y > axis.x ? 1 : 0);
    float broad = gradient_noise(world * 0.19f + SVec3(6.2f));
    float meso = 1.5f * fbm(world * 0.83f + SVec3(2.7f), 3);
    float patch = broad + 0.7f * meso;
    if (g.kind == SGround::Earth) {
        g.stones = 0.10f + 0.42f * smoothstep(-0.05f, 0.5f, patch);
        g.fissures = smoothstep(0.0f, 0.42f, 0.6f * broad - meso + 0.8f * gradient_noise(world * 2.9f));
    } else if (g.kind == SGround::Gravel) {
        g.stones = 0.62f + 0.3f * smoothstep(-0.4f, 0.4f, patch);
    } else if (g.kind == SGround::Duff) {
        g.moss = 0.75f * smoothstep(0.12f, 0.5f, patch);
    } else {
        g.bare = smoothstep(0.02f, 0.5f, patch) * smoothstep(0.4f, 0.8f, geom.z);
        g.compact = smoothstep(0.0f, 0.55f, 0.7f * broad - 0.8f * meso);
    }
    if (lane && (g.kind == SGround::Earth || g.kind == SGround::Gravel)) {
        float u = fabsf(uv.x) + 0.035f * gradient_noise(world * 0.36f) + 0.03f * gradient_noise(world * 3.7f);
        g.compact = expf(-sqr((u - 0.5f) / 0.17f));
        g.stones = saturate(g.stones * (1.15f - 0.85f * g.compact));
        g.fissures *= 1.0f - 0.8f * g.compact;
    }
    return g;
}

__host__ __device__ inline void weather_ground(
    SDetail& d, const SGround& g, SVec3 world, SVec3 n, float blend, bool lane, float moisture)
{
    float strength = 1.0f - 0.5f * blend;
    float field = gradient_noise(world * 0.11f);
    float patch = 1.6f * fbm(world * 0.5f + SVec3(3.1f), 4);
    if (g.kind == SGround::Turf) {
        float cured = smoothstep(0.05f, 0.55f, field + 0.7f * patch) * strength;
        d.gain *= 1.0f + strength * (0.18f * patch + 0.12f * field);
        d.tint *= lerp(SVec3(1.0f), SVec3{1.16f, 1.02f, 0.9f}, cured);
        return;
    }
    if (g.kind == SGround::Duff) {
        d.gain *= (1.0f + strength * (0.24f * patch + 0.16f * field)) * (1.0f + 0.5f * fbm(world * 2.6f, 3));
        return;
    }
    if (g.kind == SGround::Gravel) strength *= 0.5f;
    float damp = smoothstep(0.02f, 0.6f, field + 0.65f * patch);
    float dry = smoothstep(0.02f, 0.6f, -field - 0.65f * patch);
    d.gain *= 1.0f + strength * (0.17f * dry - 0.25f * damp);
    d.tint *= lerp(SVec3(1.0f), SVec3{1.05f, 0.98f, 0.88f}, strength * damp)
            * lerp(SVec3(1.0f), SVec3{0.99f, 1.01f, 1.04f}, strength * dry);
    float slope = smoothstep(0.003f, 0.06f, 1.0f - n.z);
    if (slope > 0.0f) {
        SVec3 q = world * 0.74f;
        q += SVec3{gradient_noise(q * 0.9f + SVec3(11.3f)), gradient_noise(q * 0.9f + SVec3(27.1f)), 0.0f} * 0.8f;
        float creep = 1.5f * fbm(q + SVec3(5.9f), 4);
        float lag = creep * slope * strength * (1.0f - 0.6f * moisture);
        d.gain *= clampf(1.0f + 0.22f * lag, 0.8f, 1.2f);
        d.tint *= SVec3{1.0f + 0.03f * lag, 1.0f, 1.0f - 0.05f * lag};
        d.roughness += 0.12f * lag;
    }
    if (lane) d.gain *= 1.0f + 0.13f * g.compact;
}

/* ============================================================================
 * Main 1:1 Material Evaluator (Exact Port of evaluate_surface_material)
 * ============================================================================ */

__host__ __device__ __noinline__ inline SEvaluatedSurface evaluate_surface_material(
    const BigskySierraMaterial& mat,
    const SVec3& world,
    const SVec3& local,
    const SVec3& geom,
    const SVec3& normal,
    const SVec3& tangent,
    const SVec2& uv,
    const SSurfaceAttrs& a,
    const BigskySierraInstanceState& state,
    const SVec4& measured,
    float blend)
{
    SEvaluatedSurface s{};
    s.mat_class = mat.mat_class;
    s.tangent = tangent;
    s.anisotropy = mat.anisotropy;
    s.subsurface = mat.subsurface;
    s.ior = mat.ior;
    s.metallic = mat.metallic;
    s.coat_roughness = mat.coat_roughness;
    s.thermal_k = 295.0f;

    SVec3 n = normalize(normal);
    s.bump_normal = n;

    SVec3 base_rgb = spectrum12_to_linear_srgb(mat.reflectance);
    float base_nir = mat.reflectance[10];
    SVec3 state_tint{state.tint_scale[0], state.tint_scale[1], state.tint_scale[2]};
    SVec3 weather_tint{mat.weathering_tint[0], mat.weathering_tint[1], mat.weathering_tint[2]};

    SVec3 detail_pos = max_component(abs_v(world)) * mat.bump_scale > 32768.0f ? local : world;
    SVec3 p = detail_pos * mat.bump_scale;

    bool lawn = (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_OPAQUE_DIELECTRIC) &&
                (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE ||
                 (mat.flags & BIGSKY_SIERRA_MAT_FLAG_GROUND_SUFFIX) != 0u);
    bool lane = fabsf(uv.y - 1.0f) < 1e-4f;
    SGround ground = ground_conditions(mat, base_rgb, base_nir, world, geom, uv, lawn, lane);
    bool bed = (ground.kind != SGround::None);
    if (bed) {
        detail_pos.z -= 128.0f * floorf(detail_pos.z / 128.0f);
        p = detail_pos * ground.scale;
    }

    bool coursed = (mat.micro_detail == BIGSKY_SIERRA_MICRO_CLAPBOARD_SIDING ||
                    mat.micro_detail == BIGSKY_SIERRA_MICRO_CEDAR_SHAKE ||
                    mat.micro_detail == BIGSKY_SIERRA_MICRO_BOARD_AND_BATTEN ||
                    mat.micro_detail == BIGSKY_SIERRA_MICRO_RUNNING_BOND_BRICK ||
                    mat.micro_detail == BIGSKY_SIERRA_MICRO_STONE_VENEER);
    SVec3 along{1.0f, 0.0f, 0.0f};
    if (coursed) {
        along = fabsf(geom.z) < 0.99f ? normalize(cross(SVec3{0.0f, 0.0f, 1.0f}, geom)) : SVec3{1.0f, 0.0f, 0.0f};
        s.tangent = along;
        p = {dot(local, along), 0.0f, local.z};
    }

    bool standing = (mat.micro_detail == BIGSKY_SIERRA_MICRO_CORRUGATED_METAL) &&
                    ((mat.flags & BIGSKY_SIERRA_MAT_FLAG_STANDING_SEAM) != 0u);
    bool roof = (mat.micro_detail == BIGSKY_SIERRA_MICRO_SHINGLE_ROOF) || standing;
    SVec3 upslope{0.0f, 1.0f, 0.0f};
    if (roof) {
        along = fabsf(geom.z) < 0.99999f ? normalize(cross(SVec3{0.0f, 0.0f, 1.0f}, geom)) : SVec3{1.0f, 0.0f, 0.0f};
        upslope = cross(geom, along);
        p = {dot(local, along), dot(local, upslope), 0.0f};
        s.tangent = standing ? upslope : along;
    }

    auto eval_detail = [&](SVec3 q) -> SDetail {
        if (bed) return sample_ground(ground, q);
        if (!standing) return sample_detail(mat.micro_detail, q);
        SDetail sheet = sample_detail(mat.micro_detail, q * mat.bump_scale);
        float rib = 1.0f - smoothstep(0.006f, 0.016f, fabsf(q.x - 0.46f * roundf(q.x / 0.46f)));
        sheet.height += 0.94f * rib;
        sheet.gain *= 1.0f - 0.24f * rib;
        return sheet;
    };

    bool water = (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) &&
                 (mat.micro_detail == BIGSKY_SIERRA_MICRO_WATER_RIPPLE ||
                  mat.micro_detail == BIGSKY_SIERRA_MICRO_WATER_FLOW);
    SDetail d = water ? SDetail{} : eval_detail(p);

    if (mat.micro_detail == BIGSKY_SIERRA_MICRO_NONE &&
        (mat.flags & BIGSKY_SIERRA_MAT_FLAG_ROAD_PAINT) != 0u) {
        float wear_p = smoothstep(0.08f, 0.54f, gradient_noise(world * 3.0f) + 0.6f * gradient_noise(world * 81.0f));
        d.gain = 0.96f - 0.32f * wear_p;
        d.roughness = 0.32f * wear_p;
    }

    if (water) {
        float open = 1.0f;
        SVec2 at{detail_pos.x, detail_pos.y};
        SVec2 slope{0.0f, 0.0f};
        if (mat.micro_detail == BIGSKY_SIERRA_MICRO_WATER_FLOW) {
            open = smoothstep(0.0f, 0.05f, a.height_above_ground);
            slope = water_current({world.x, world.y}, uv, a.height_above_ground);
        }
        slope = (slope + breeze(at, mat.bump_scale) * mat.bump_strength) * open;
        slope = slope / sqrtf(1.0f + 2.5f * dot(slope, slope));
        SVec3 perturbed = normalize(n - SVec3{slope.x, slope.y, 0.0f});
        if (dot(perturbed, geom) * dot(n, geom) > 0.0f) s.bump_normal = perturbed;
    } else if (mat.bump_strength > 0.0f && mat.micro_detail != BIGSKY_SIERRA_MICRO_NONE && mat.bump_scale > 0.0f) {
        SVec3 t = tangent - n * dot(n, tangent);
        t = length_sq(t) > 1e-8f ? normalize(t) : SBasis::from_normal(n).tangent;
        SVec3 b = cross(n, t);
        constexpr float step = 0.014f;
        auto slope_dir = [&](SVec3 dir) -> float {
            SVec3 delta = coursed ? SVec3{dot(dir, along), 0.0f, dir.z} * 0.0007f : dir * step;
            if (roof) delta = SVec3{dot(dir, along), dot(dir, upslope), 0.0f} * 0.001f;
            return (eval_detail(p + delta).height - d.height) / step;
        };
        float strength = (ground.kind == SGround::Turf) ? 0.62f : mat.bump_strength;
        SVec3 gradient = (t * slope_dir(t) + b * slope_dir(b)) * strength;
        SVec3 perturbed = normalize(n - gradient);
        if (dot(perturbed, geom) * dot(n, geom) > 0.0f) s.bump_normal = perturbed;
    }

    float variation = 0.0f;
    if (mat.micro_detail != BIGSKY_SIERRA_MICRO_NONE &&
        mat.micro_detail != BIGSKY_SIERRA_MICRO_WATER_RIPPLE && !water) {
        bool is_foliage = (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) ||
                          (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE);
        SVec3 mp = world;
        float fine = gradient_noise(local * 2.7f) + 0.45f * gradient_noise(local * 18.0f);
        float macro = 0.65f * gradient_noise(mp * 0.55f) + 0.45f * gradient_noise(mp * 0.17f);
        variation = 0.65f * fine + 0.85f * macro;
        if (is_foliage) {
            float crown_mottle = 0.60f * gradient_noise(mp * 0.85f) + 0.40f * gradient_noise(mp * 0.24f);
            d.gain *= 1.0f + 0.11f * fine + 0.16f * crown_mottle;
            d.tint *= SVec3{1.0f + 0.07f * crown_mottle, 1.0f + 0.04f * crown_mottle, 1.0f - 0.08f * crown_mottle};
        } else {
            d.gain *= 1.0f + 0.16f * fine + 0.15f * macro;
            d.tint *= SVec3{1.0f + 0.045f * macro, 1.0f + 0.015f * macro, 1.0f - 0.05f * macro};
        }
        if (mat.micro_detail == BIGSKY_SIERRA_MICRO_CONCRETE_CAST) {
            if (blend > 0.0f && geom.z > 0.9f) s.bump_normal = normalize(lerp(s.bump_normal, n, 0.66f * blend));
            SVec2 slab_cell{floorf(world.x * 0.45f), floorf(world.y * 0.45f)};
            float slab_tone = value_noise(SVec3{slab_cell.x, slab_cell.y, 1.3f}) - 0.5f;
            float jx = fabsf(world.x * 0.45f - roundf(world.x * 0.45f));
            float jy = fabsf(world.y * 0.45f - roundf(world.y * 0.45f));
            float joint = 1.0f - smoothstep(0.0f, 0.022f, fminf(jx, jy));
            d.gain *= (1.0f + 0.13f * slab_tone) * (1.0f - 0.22f * joint);
        } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_SHINGLE_ROOF) {
            float blotch = fbm(world * SVec3{0.42f, 0.42f, 0.65f}, 3);
            float tab_var = gradient_noise(world * 1.9f);
            float streak_z = fbm(world * SVec3{1.15f, 1.15f, 0.28f}, 2);
            d.gain *= 1.0f + 0.20f * blotch + 0.11f * tab_var + 0.09f * streak_z;
            d.tint *= SVec3{1.0f + 0.05f * blotch, 1.0f + 0.02f * tab_var, 1.0f - 0.05f * blotch};
            float moss_patch = smoothstep(0.24f, 0.70f, blotch + 0.35f * (1.0f - saturate(a.sky_exposure)));
            d.tint = lerp(d.tint, SVec3{0.86f, 0.95f, 0.80f}, 0.26f * moss_patch);
            d.roughness += 0.16f * blotch;
        } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING) {
            float patch = fbm(world * 0.22f, 3);
            float repair = smoothstep(0.32f, 0.62f, fbm(world * 0.11f + SVec3{7.3f, -4.1f, 0.0f}, 2));
            d.gain *= (1.0f + 0.13f * patch) * (1.0f - 0.14f * repair);
            float along_a = 0.81f * world.x + 0.586f * world.y;
            float across_a = 0.81f * world.y - 0.586f * world.x;
            float band = roundf(across_a / 2.7f);
            float seed = hash_float((uint32_t)(int)band);
            SVec3 q{along_a, band, seed};
            float lateral = across_a - 2.7f * band + 1.6f * (seed - 0.5f) +
                            0.39f * fbm(q * 1.4f, 5) + 0.022f * gradient_noise(world * 41.0f);
            float branch = along_a * 0.83f + seed;
            float t = branch - floorf(branch);
            float fork = lateral - (seed < 0.5f ? -1.0f : 1.0f) * t * (0.54f + 0.2f * gradient_noise(q * 13.0f));
            float crack = fmaxf(1.0f - smoothstep(0.001f, 0.007f, fabsf(lateral)),
                                (1.0f - smoothstep(0.001f, 0.004f, fabsf(fork))) * (1.0f - smoothstep(0.0f, 0.55f, t)));
            crack *= smoothstep(-0.1f, 0.24f, gradient_noise(q * 0.67f + SVec3(4.5f)));
            d.gain *= 1.0f - 0.74f * crack;
            float sealed = hash_float((uint32_t)(int)band + 0x51edu) < 0.3f
                               ? smoothstep(0.05f, 0.3f, gradient_noise(q * 0.31f + SVec3(8.1f))) : 0.0f;
            float tar = sealed * (1.0f - smoothstep(0.022f, 0.034f, fabsf(lateral) + 0.008f * gradient_noise(world * 23.0f)));
            if (uv.y > 0.5f) {
                float u = saturate(fabsf(uv.x) + 0.029f * gradient_noise(world * 0.36f));
                float worn = 1.0f + 0.9f * gradient_noise(world * 0.13f + SVec3(3.3f));
                float track = worn * (expf(-sqr((u - 0.46f) / 0.11f)) + 0.65f * expf(-sqr((u - 0.74f) / 0.10f)));
                float oil = expf(-sqr((u - 0.58f) / 0.09f));
                float gutter = smoothstep(0.80f, 0.99f, u);
                d.gain *= 1.0f + 0.12f * track - 0.13f * oil - 0.11f * gutter;
                d.roughness += -0.55f * track + 0.14f * gutter;
                float seam = fabsf(uv.x) - 0.62f - 0.05f * gradient_noise(world * 0.27f) - 0.008f * gradient_noise(world * 3.1f);
                float open = smoothstep(0.02f, 0.28f, gradient_noise(world * 0.09f + SVec3(uv.x > 0.0f ? 17.0f : 31.0f)));
                tar = fmaxf(tar, open * (1.0f - smoothstep(0.006f, 0.010f, fabsf(seam))));
            }
            d.gain *= 1.0f - 0.55f * tar;
            d.roughness -= 2.2f * tar;
        } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_MEMBRANE_ROOF) {
            float pond = fbm(world * 0.21f + SVec3{3.1f, -1.7f, 0.0f}, 3);
            float ring = smoothstep(0.15f, 0.60f, fabsf(pond));
            float roll = 1.0f - smoothstep(0.0f, 0.05f, fabsf(sinf(world.x * 1.05f)));
            d.gain *= (0.91f - 0.17f * ring + 0.12f * pond) * (1.0f - 0.15f * roll);
            d.tint = lerp(d.tint, SVec3{0.92f, 0.90f, 0.84f}, 0.32f * ring);
            d.roughness += 0.16f * ring;
        }
    }

    if (bed) weather_ground(d, ground, world, n, blend, lane, saturate(a.moisture));

    if (lawn && !bed && mat.micro_detail != BIGSKY_SIERRA_MICRO_NONE) {
        SVec3 blade{0.83f * world.x + 0.56f * world.y, 0.83f * world.y - 0.56f * world.x, world.z};
        float tips = gradient_noise(blade * SVec3{47.0f, 245.0f, 23.0f});
        float thatch = gradient_noise(blade * SVec3{198.0f, 38.0f, 31.0f});
        float dry = smoothstep(0.22f, 0.64f, thatch + 0.35f * variation);
        d.gain *= 1.0f + 0.5f * tips + 0.3f * thatch;
        d.tint *= SVec3{1.0f + 0.45f * dry, 1.0f - 0.11f * dry, 1.0f - 0.22f * dry};
        s.bump_normal = normalize(n + SVec3{tips, thatch, 0.0f} * 0.82f);
    }

    if (mat.micro_detail == BIGSKY_SIERRA_MICRO_FOLIAGE_NEEDLE &&
        mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
        float tip = saturate(uv.y);
        d.tint *= SVec3{0.83f + 0.44f * tip, 0.93f + 0.16f * tip, 1.0f - 0.09f * tip};
    }

    SVec3 rgb = lerp(base_rgb, measured.xyz(), blend);
    float nir = lerpf(base_nir, measured.w, blend);
    if (d.soil > 0.0f) {
        rgb = lerp(rgb, SVec3{0.094f, 0.064f, 0.038f}, d.soil);
        nir = lerpf(nir, 0.149f, d.soil);
    }

    if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER ||
        mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_GLASS) {
        s.albedo = clamp(rgb * state_tint, 0.0f, 1.0f);
        s.nir_reflectance = saturate(nir * state.nir_scale);
        s.roughness = clampf(mat.roughness, 0.012f, 1.0f);
        s.coat_weight = 0.0f;
        if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_WATER) s.thermal_k = 288.0f;
        s.transmittance = clamp(spectrum12_to_linear_srgb(mat.transmittance) * state_tint, 0.0f, 1.0f);
        s.nir_transmittance = saturate(mat.transmittance[10]);
        if (mat.micro_detail == BIGSKY_SIERRA_MICRO_WATER_FLOW) {
            SVec2 at{world.x, world.y};
            s.coat_weight = foam_cover(at, uv, a.wear);
            if (s.coat_weight > 0.0f) {
                s.coat_roughness = clampf(0.56f + 0.16f * s.coat_weight + 0.09f * wave2d(at / 0.021f, 40u).height +
                                          0.06f * wave2d(at / 0.0075f, 41u).height, 0.45f, 0.74f);
            }
        }
        return s;
    }

    float jitter = clampf(a.color_jitter, -1.0f, 1.0f);
    float exposure = saturate(a.sky_exposure);
    float base_ao = a.ao;
    float crevice = saturate(0.67f * (1.0f - base_ao) - 0.55f * a.curvature);
    float wear = saturate(a.wear + state.weathering * (0.45f + 0.4f * exposure + 0.3f * saturate(a.curvature)));
    float streak = a.drip_factor * value_noise(world * SVec3{16.0f, 16.0f, 0.65f});
    float damp = saturate(1.0f - smoothstep(0.025f, 0.63f, a.height_above_ground + 0.18f * variation));
    bool porous = bed || (mat.micro_detail == BIGSKY_SIERRA_MICRO_GRANITE_MINERAL);
    float soak = porous ? saturate(a.moisture) : 0.0f;
    if (soak > 0.0f && soak < 1.0f) {
        soak = saturate(soak + 4.0f * soak * (1.0f - soak) *
                        (0.30f * gradient_noise(world * 1.9f) +
                         0.20f * gradient_noise(world * 7.1f) +
                         0.08f * gradient_noise(world * 41.0f)));
    }
    float pores = smoothstep(0.06f, 0.58f, soak);
    float glaze = smoothstep(0.68f, 0.98f, soak);
    float wet = saturate(state.moisture + (porous ? 0.0f : a.moisture) + 0.37f * streak + 0.16f * damp * (1.0f - exposure));
    float stain = saturate(wear * (0.22f + 0.33f * crevice + 0.24f * streak + 0.19f * variation) + 0.13f * streak);
    float gain = d.gain * (1.0f + 0.23f * jitter) * (1.0f - 0.27f * crevice) * (1.0f - wet * mat.moisture_darkening) *
                 (1.0f - fminf(0.6f, 1.25f * mat.moisture_darkening) * pores);
    SVec3 color = rgb * d.tint * state_tint;
    color *= SVec3{1.0f + 0.09f * jitter, 1.0f, 1.0f - 0.12f * jitter};
    s.albedo = lerp(color * gain, weather_tint, stain);
    s.nir_reflectance = lerpf(nir * gain * state.nir_scale, 0.139f, stain);
    s.roughness = mat.roughness + mat.roughness_variation * (d.roughness + 0.44f * variation + 0.37f * wear);
    s.roughness *= 1.0f - 0.42f * wet;
    float coat = mat.coat_weight;
    if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
        coat *= 0.35f;
        s.coat_roughness = fmaxf(s.coat_roughness, 0.42f);
        s.ior = fminf(s.ior, 1.3f);
    }
    s.coat_weight = saturate(coat + 0.48f * wet);
    if (porous && pores > 0.0f) {
        s.albedo *= lerp(SVec3(1.0f), SVec3{1.05f, 1.0f, 0.92f}, pores);
        glaze *= 0.2f + 0.8f * smoothstep(-0.12f, 0.3f, gradient_noise(world * 8.7f) + 0.7f * gradient_noise(world * 31.0f));
        float sheen = clampf(0.27f + 0.16f * gradient_noise(world * 23.0f), 0.18f, 0.32f);
        s.roughness = lerpf(s.roughness * (1.0f - 0.15f * pores), sheen, glaze);
        s.bump_normal = normalize(lerp(s.bump_normal, n, 0.2f * glaze));
    }
    if (bed && mat.roughness >= 0.8f) {
        float dry_b = 1.0f - smoothstep(0.08f, 0.5f, fmaxf(wet, glaze));
        s.roughness = lerpf(s.roughness, clampf(s.roughness, 0.84f, 0.96f), dry_b);
        s.ior = lerpf(lerpf(s.ior, 1.33f, glaze), 1.18f, dry_b);
    }
    if (mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING && lane) {
        float dust = raveling(uv, world);
        s.albedo = lerp(s.albedo, SVec3{0.155f, 0.132f, 0.102f} * gain, 0.78f * dust);
        s.nir_reflectance = lerpf(s.nir_reflectance, 0.19f * gain, 0.78f * dust);
        s.roughness = lerpf(s.roughness, 0.94f, dust * (1.0f - wet));
    }
    if ((mat.flags & BIGSKY_SIERRA_MAT_FLAG_SOLAR_PANEL) != 0u) {
        s.ior = sqrtf(mat.ior);
        s.roughness = hypotf(s.roughness, 0.35f);
        s.coat_weight = 0.48f * wet;
    }
    if (mat.micro_detail == BIGSKY_SIERRA_MICRO_CONCRETE_CAST ||
        mat.micro_detail == BIGSKY_SIERRA_MICRO_GRANITE_MINERAL) {
        float sheltered = 0.44f * (1.0f - exposure) + 0.65f * crevice;
        float growth = saturate(0.61f * damp + 0.51f * wet + sheltered + 0.28f * wear);
        float patch_m = gradient_noise(world * 7.0f) + 0.49f * gradient_noise(world * 33.0f);
        float moss = 0.76f * smoothstep(0.52f, 1.21f, growth + 0.52f * patch_m);
        s.albedo = lerp(s.albedo, SVec3{0.064f, 0.083f, 0.029f}, moss);
        s.nir_reflectance = lerpf(s.nir_reflectance, 0.355f, moss);
        s.roughness += 0.116f * moss;
    }
    float scorch = saturate(state.scorch);
    float snow = saturate(state.snow * exposure * smoothstep(0.08f, 0.75f, geom.z));
    if (mat.mat_class == BIGSKY_SIERRA_MAT_CLASS_THIN_FOLIAGE) {
        s.thermal_k = 288.0f + 7.0f * exposure;
    } else if (mat.micro_detail == BIGSKY_SIERRA_MICRO_ASPHALT_PAVING ||
               mat.micro_detail == BIGSKY_SIERRA_MICRO_MEMBRANE_ROOF ||
               mat.micro_detail == BIGSKY_SIERRA_MICRO_SHINGLE_ROOF ||
               mat.micro_detail == BIGSKY_SIERRA_MICRO_CORRUGATED_METAL) {
        s.thermal_k += 13.0f * exposure * (1.0f - wet) * saturate(1.35f - 3.0f * luminance(s.albedo));
    }
    s.thermal_k = fmaxf(s.thermal_k, state.char_temp_k);
    if (scorch > 0.0f || state.char_temp_k > 480.0f) {
        burn_surface(s, detail_pos, geom, uv, crevice, scorch, state.char_temp_k,
                     mat.micro_detail == BIGSKY_SIERRA_MICRO_BARK_FISSURE ||
                     mat.micro_detail == BIGSKY_SIERRA_MICRO_WOOD_GRAIN);
        scorch = fmaxf(scorch, smoothstep(0.34f, 0.64f, scorch));
    }
    s.coat_weight *= (1.0f - scorch);
    if (state.moisture > 0.0f) {
        float horiz = smoothstep(0.18f, 0.78f, geom.z);
        float wall_base = (1.0f - horiz) * (0.20f + 0.35f * (1.0f - smoothstep(0.1f, 1.3f, a.height_above_ground)));
        float film = smoothstep(0.0f, 0.72f, state.moisture) * saturate(horiz + wall_base);
        s.coat_weight = lerpf(s.coat_weight, 0.85f, film);
        s.coat_roughness = lerpf(s.coat_roughness, 0.08f - 0.05f * wet, film);
    }
    s.albedo = lerp(s.albedo, SVec3{0.88f, 0.91f, 0.95f}, snow);
    s.nir_reflectance = lerpf(s.nir_reflectance, 0.74f, snow);
    s.roughness = clampf(lerpf(s.roughness, 0.84f, snow), 0.012f, 1.0f);
    s.thermal_k = lerpf(s.thermal_k, 271.0f, snow);
    s.emission *= (1.0f - snow);
    s.nir_emission *= (1.0f - snow);
    float clear = (1.0f - scorch) * (1.0f - snow);
    s.metallic *= clear;
    s.coat_weight *= (1.0f - snow);
    s.albedo = clamp(s.albedo, 0.0f, 1.0f);
    s.nir_reflectance = saturate(s.nir_reflectance);
    s.transmittance = vmin(SVec3(1.0f) - s.albedo,
                           clamp(spectrum12_to_linear_srgb(mat.transmittance) * state_tint * clear, 0.0f, 1.0f));
    s.nir_transmittance = fminf(1.0f - s.nir_reflectance, saturate(mat.transmittance[10] * clear));
    s.subsurface = lerpf(s.subsurface * (1.0f - scorch), 0.72f, snow);
    s.anisotropy *= clear;
    if (mat.micro_detail == BIGSKY_SIERRA_MICRO_SNOW_SPARKLE) {
        snow_relief(s, detail_pos, n, 1.0f);
        s.thermal_k = 271.0f;
    }
    if (state.moisture > 0.25f || snow > 0.0f) {
        if (geom.z < 0.78f) {
            float runoff = (1.0f - smoothstep(0.18f, 0.78f, geom.z)) * smoothstep(0.25f, 0.7f, state.moisture);
            float base_h = 1.0f - smoothstep(0.1f, 1.3f, a.height_above_ground);
            s.coat_weight = lerpf(s.coat_weight, (0.05f + 0.06f * base_h) * (1.0f - snow), runoff);
            s.coat_roughness = lerpf(s.coat_roughness, 0.46f, runoff);
            s.roughness = lerpf(s.roughness, fmaxf(0.58f, mat.roughness * 0.91f), runoff * (1.0f - snow));
        }
        if (!lawn && geom.z > 0.88f && state.moisture > 0.82f) {
            float pool = smoothstep(0.82f, 0.97f, state.moisture);
            s.coat_weight = 0.88f * (1.0f - snow);
            s.coat_roughness = lerpf(0.04f, 0.018f, pool);
            s.bump_normal = normalize(lerp(s.bump_normal, geom, pool) + rain_ripples(detail_pos));
        }
        if (snow > 0.0f) snow_relief(s, detail_pos, n, snow);
    }
    if (lawn && snow == 0.0f) {
        s.roughness = clampf(0.95f + 0.045f * variation, 0.92f, 0.97f);
        s.coat_weight = 0.0f;
        s.ior = 1.14f;
    }
    return s;
}

} // namespace sierra_cuda
