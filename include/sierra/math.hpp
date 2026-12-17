#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace sierra {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kInvPi = 0.31830988618379067154f;
inline constexpr float kHalfPi = 1.57079632679489661923f;

inline float deg_to_rad(float d) { return d * (kPi / 180.0f); }
inline float rad_to_deg(float r) { return r * (180.0f / kPi); }
inline float clampf(float x, float lo, float hi) { return std::clamp(x, lo, hi); }
inline float saturate(float x) { return std::clamp(x, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstep(float edge0, float edge1, float x) {
    float t = saturate((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}
inline float remap(float v, float in0, float in1, float out0, float out1) {
    float t = (in1 != in0) ? (v - in0) / (in1 - in0) : 0.0f;
    return out0 + (out1 - out0) * t;
}

struct Vec2 {
    float x = 0.0f, y = 0.0f;
    constexpr Vec2() = default;
    constexpr Vec2(float x_, float y_) : x(x_), y(y_) {}
    constexpr explicit Vec2(float v) : x(v), y(v) {}

    constexpr Vec2 operator+(const Vec2& o) const { return {x + o.x, y + o.y}; }
    constexpr Vec2 operator-(const Vec2& o) const { return {x - o.x, y - o.y}; }
    constexpr Vec2 operator*(float s) const { return {x * s, y * s}; }
    constexpr Vec2 operator/(float s) const { return {x / s, y / s}; }
    constexpr Vec2 operator*(const Vec2& o) const { return {x * o.x, y * o.y}; }
    Vec2& operator+=(const Vec2& o) { x += o.x; y += o.y; return *this; }
    Vec2& operator*=(float s) { x *= s; y *= s; return *this; }
};

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    constexpr Vec3() = default;
    constexpr Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
    constexpr explicit Vec3(float v) : x(v), y(v), z(v) {}

    constexpr float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }

    constexpr Vec3 operator-() const { return {-x, -y, -z}; }
    constexpr Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator*(const Vec3& o) const { return {x * o.x, y * o.y, z * o.z}; }
    constexpr Vec3 operator/(const Vec3& o) const { return {x / o.x, y / o.y, z / o.z}; }
    constexpr Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const { return {x / s, y / s, z / s}; }
    Vec3& operator+=(const Vec3& o) { x += o.x; y += o.y; z += o.z; return *this; }
    Vec3& operator-=(const Vec3& o) { x -= o.x; y -= o.y; z -= o.z; return *this; }
    Vec3& operator*=(const Vec3& o) { x *= o.x; y *= o.y; z *= o.z; return *this; }
    Vec3& operator*=(float s) { x *= s; y *= s; z *= s; return *this; }
};

constexpr Vec3 operator*(float s, const Vec3& v) { return {v.x * s, v.y * s, v.z * s}; }
constexpr Vec2 operator*(float s, const Vec2& v) { return {v.x * s, v.y * s}; }

struct Vec4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    constexpr Vec4() = default;
    constexpr Vec4(float x_, float y_, float z_, float w_) : x(x_), y(y_), z(z_), w(w_) {}
    constexpr Vec4(const Vec3& v, float w_) : x(v.x), y(v.y), z(v.z), w(w_) {}
    constexpr Vec3 xyz() const { return {x, y, z}; }
    constexpr Vec4 operator+(const Vec4& o) const { return {x + o.x, y + o.y, z + o.z, w + o.w}; }
    constexpr Vec4 operator*(float s) const { return {x * s, y * s, z * s, w * s}; }
};

struct Vec3d {
    double x = 0.0, y = 0.0, z = 0.0;
    constexpr Vec3d() = default;
    constexpr Vec3d(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}
    constexpr explicit Vec3d(const Vec3& v) : x(v.x), y(v.y), z(v.z) {}
    constexpr Vec3 to_float() const { return {static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)}; }

    constexpr Vec3d operator+(const Vec3d& o) const { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3d operator-(const Vec3d& o) const { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3d operator*(double s) const { return {x * s, y * s, z * s}; }
};

inline float dot(const Vec2& a, const Vec2& b) { return a.x * b.x + a.y * b.y; }
inline float length(const Vec2& v) { return std::sqrt(dot(v, v)); }

inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length_sq(const Vec3& v) { return dot(v, v); }
inline float length(const Vec3& v) { return std::sqrt(length_sq(v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-12f ? v / l : Vec3{0.0f, 0.0f, 1.0f};
}
inline Vec3 lerp(const Vec3& a, const Vec3& b, float t) { return a + (b - a) * t; }
inline Vec3 vmin(const Vec3& a, const Vec3& b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(const Vec3& a, const Vec3& b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }
inline Vec3 clamp(const Vec3& v, float lo, float hi) {
    return {clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi)};
}
inline Vec3 abs_v(const Vec3& v) { return {std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)}; }
inline Vec3 pow_v(const Vec3& v, float p) { return {std::pow(std::max(v.x, 0.0f), p), std::pow(std::max(v.y, 0.0f), p), std::pow(std::max(v.z, 0.0f), p)}; }
inline Vec3 exp_v(const Vec3& v) { return {std::exp(v.x), std::exp(v.y), std::exp(v.z)}; }
inline float max_component(const Vec3& v) { return std::max({v.x, v.y, v.z}); }
inline float luminance(const Vec3& rgb) { return 0.2126f * rgb.x + 0.7152f * rgb.y + 0.0722f * rgb.z; }

inline double dot(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3d cross(const Vec3d& a, const Vec3d& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double length(const Vec3d& v) { return std::sqrt(dot(v, v)); }
inline Vec3d normalize(const Vec3d& v) {
    double l = length(v);
    return l > 1e-15 ? v * (1.0 / l) : Vec3d{0.0, 0.0, 1.0};
}

// Row-major 4x4 affine/homogeneous transform matrix.
struct Mat4 {
    float m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    static Mat4 identity() { return Mat4{}; }

    static Mat4 translation(const Vec3& t) {
        Mat4 r;
        r.m[3] = t.x; r.m[7] = t.y; r.m[11] = t.z;
        return r;
    }

    static Mat4 scale(const Vec3& s) {
        Mat4 r;
        r.m[0] = s.x; r.m[5] = s.y; r.m[10] = s.z;
        return r;
    }
    static Mat4 scale(float s) { return scale({s, s, s}); }

    static Mat4 rotation_x(float rad) {
        Mat4 r; float c = std::cos(rad), s = std::sin(rad);
        r.m[5] = c; r.m[6] = -s; r.m[9] = s; r.m[10] = c;
        return r;
    }
    static Mat4 rotation_y(float rad) {
        Mat4 r; float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c; r.m[2] = s; r.m[8] = -s; r.m[10] = c;
        return r;
    }
    static Mat4 rotation_z(float rad) {
        Mat4 r; float c = std::cos(rad), s = std::sin(rad);
        r.m[0] = c; r.m[1] = -s; r.m[4] = s; r.m[5] = c;
        return r;
    }

    static Mat4 rotation_axis(const Vec3& axis, float rad) {
        Vec3 a = normalize(axis);
        float c = std::cos(rad), s = std::sin(rad), t = 1.0f - c;
        Mat4 r;
        r.m[0] = t*a.x*a.x + c;     r.m[1] = t*a.x*a.y - s*a.z; r.m[2]  = t*a.x*a.z + s*a.y;
        r.m[4] = t*a.x*a.y + s*a.z; r.m[5] = t*a.y*a.y + c;     r.m[6]  = t*a.y*a.z - s*a.x;
        r.m[8] = t*a.x*a.z - s*a.y; r.m[9] = t*a.y*a.z + s*a.x; r.m[10] = t*a.z*a.z + c;
        return r;
    }

    static Mat4 from_basis(const Vec3& x_axis, const Vec3& y_axis, const Vec3& z_axis, const Vec3& origin) {
        Mat4 r;
        r.m[0] = x_axis.x; r.m[1] = y_axis.x; r.m[2]  = z_axis.x; r.m[3]  = origin.x;
        r.m[4] = x_axis.y; r.m[5] = y_axis.y; r.m[6]  = z_axis.y; r.m[7]  = origin.y;
        r.m[8] = x_axis.z; r.m[9] = y_axis.z; r.m[10] = z_axis.z; r.m[11] = origin.z;
        return r;
    }

    Mat4 operator*(const Mat4& b) const {
        Mat4 out;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                float sum = 0.0f;
                for (int k = 0; k < 4; ++k) sum += m[r * 4 + k] * b.m[k * 4 + c];
                out.m[r * 4 + c] = sum;
            }
        }
        return out;
    }

    Vec3 transform_point(const Vec3& p) const {
        return {
            m[0]*p.x + m[1]*p.y + m[2]*p.z + m[3],
            m[4]*p.x + m[5]*p.y + m[6]*p.z + m[7],
            m[8]*p.x + m[9]*p.y + m[10]*p.z + m[11]
        };
    }

    Vec3 transform_vector(const Vec3& v) const {
        return {
            m[0]*v.x + m[1]*v.y + m[2]*v.z,
            m[4]*v.x + m[5]*v.y + m[6]*v.z,
            m[8]*v.x + m[9]*v.y + m[10]*v.z
        };
    }

    // Export 3x4 column-major (12 floats) for Embree RTC_FORMAT_FLOAT3X4_COLUMN_MAJOR.
    void to_embree_3x4_col_major(float out[12]) const {
        out[0] = m[0]; out[1] = m[4]; out[2]  = m[8];
        out[3] = m[1]; out[4] = m[5]; out[5]  = m[9];
        out[6] = m[2]; out[7] = m[6]; out[8]  = m[10];
        out[9] = m[3]; out[10]= m[7]; out[11] = m[11];
    }

    // Export 3x4 row-major (12 floats) for Embree RTC_FORMAT_FLOAT3X4_ROW_MAJOR.
    void to_embree_3x4_row_major(float out[12]) const {
        for (int i = 0; i < 12; ++i) out[i] = m[i];
    }

    Mat4 inverse_affine() const;
};

struct Mat4d {
    double m[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    static Mat4d identity() { return Mat4d{}; }
    static Mat4d translation(const Vec3d& t) {
        Mat4d r;
        r.m[3] = t.x; r.m[7] = t.y; r.m[11] = t.z;
        return r;
    }
    static Mat4d from_mat4(const Mat4& f) {
        Mat4d r;
        for (int i = 0; i < 16; ++i) r.m[i] = static_cast<double>(f.m[i]);
        return r;
    }
    // Rebase world-space affine transform to camera-local float precision.
    Mat4 relative_to(const Vec3d& origin) const {
        Mat4 r;
        for (int i = 0; i < 16; ++i) r.m[i] = static_cast<float>(m[i]);
        r.m[3]  = static_cast<float>(m[3]  - origin.x);
        r.m[7]  = static_cast<float>(m[7]  - origin.y);
        r.m[11] = static_cast<float>(m[11] - origin.z);
        return r;
    }
};

struct Basis {
    Vec3 tangent{1, 0, 0};
    Vec3 bitangent{0, 1, 0};
    Vec3 normal{0, 0, 1};

    // Duff et al. 2017 branchless ONB from unit normal.
    static Basis from_normal(const Vec3& n) {
        Basis b;
        b.normal = normalize(n);
        float sign = std::copysign(1.0f, b.normal.z);
        float a = -1.0f / (sign + b.normal.z);
        float bb = b.normal.x * b.normal.y * a;
        b.tangent = {1.0f + sign * b.normal.x * b.normal.x * a, sign * bb, -sign * b.normal.x};
        b.bitangent = {bb, sign + b.normal.y * b.normal.y * a, -b.normal.y};
        return b;
    }

    Vec3 to_world(const Vec3& local) const {
        return tangent * local.x + bitangent * local.y + normal * local.z;
    }
    Vec3 to_local(const Vec3& world) const {
        return {dot(world, tangent), dot(world, bitangent), dot(world, normal)};
    }
};

struct AABB {
    Vec3 min{ std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity() };
    Vec3 max{-std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity(),
             -std::numeric_limits<float>::infinity() };

    bool valid() const { return min.x <= max.x && min.y <= max.y && min.z <= max.z; }
    void expand(const Vec3& p) { min = vmin(min, p); max = vmax(max, p); }
    void expand(const AABB& b) {
        if (!b.valid()) return;
        min = vmin(min, b.min);
        max = vmax(max, b.max);
    }
    Vec3 center() const { return (min + max) * 0.5f; }
    Vec3 extent() const { return max - min; }
    AABB transformed(const Mat4& xf) const {
        if (!valid()) return *this;
        AABB out;
        for (int i = 0; i < 8; ++i) {
            Vec3 p{
                (i & 1) ? max.x : min.x,
                (i & 2) ? max.y : min.y,
                (i & 4) ? max.z : min.z
            };
            out.expand(xf.transform_point(p));
        }
        return out;
    }
};

// Deterministic procedural noise primitives (implemented in src/core/math.cpp).
float hash_float(uint32_t x);
float value_noise(const Vec3& p);
float gradient_noise(const Vec3& p);
float fbm(const Vec3& p, int octaves = 4, float lacunarity = 2.02f, float gain = 0.5f);
float ridged_fbm(const Vec3& p, int octaves = 4, float lacunarity = 2.05f, float gain = 0.5f);
// Returns {F1, F2} distances to nearest Voronoi cell centers in 3D.
Vec2 worley_noise(const Vec3& p);
Vec3 curl_noise(const Vec3& p, float eps = 0.01f);

} // namespace sierra
