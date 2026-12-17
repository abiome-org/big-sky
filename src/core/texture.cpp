#include "sierra/texture.hpp"

#include <fstream>
#include <stdexcept>

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include <stb_image_write.h>

namespace sierra {
namespace {
size_t pixel_count(int w, int h) {
    if (w < 1 || h < 1 || size_t(w) * h > INT32_MAX / sizeof(Vec4))
        throw std::invalid_argument("Invalid or oversized image");
    return size_t(w) * h;
}
float linear(float c) {
    return c <= .04045f ? c / 12.92f : std::pow((c + .055f) / 1.055f, 2.4f);
}
float srgb(float c) {
    return c <= .0031308f ? c * 12.92f : 1.055f * std::pow(c, 1 / 2.4f) - .055f;
}
Vec4 mix(Vec4 a, Vec4 b, float t) {
    return {lerp(a.xyz(), b.xyz(), t), lerpf(a.w, b.w, t)};
}
struct Span {
    int a, b;
    float t;
};
Span span(float x, int size, Wrap mode) {
    if (!std::isfinite(x)) return {0, 0, 0};
    switch (mode) {
    case Wrap::Clamp:
        x = saturate(x);
        break;
    case Wrap::Repeat:
        x -= std::floor(x);
        break;
    case Wrap::Mirror:
        x = 1 - std::abs(std::abs(std::fmod(x, 2.f)) - 1);
        break;
    }
    x = x * size - .5f;
    int i = int(std::floor(x));
    auto address = [&](int k) {
        if (mode == Wrap::Repeat) return k < 0 ? size - 1 : k >= size ? 0 : k;
        return std::clamp(k, 0, size - 1);
    };
    return {address(i), address(i + 1), x - i};
}
} // namespace

ImageTexture::ImageTexture(int w, int h, std::vector<Vec4> pixels)
    : width_(w), height_(h), pixels_(std::move(pixels)) {
    if (pixel_count(w, h) != pixels_.size()) throw std::invalid_argument("Image size mismatch");
}
ImageTexture ImageTexture::generate(int w, int h, const std::function<Vec4(Vec2)>& fn) {
    std::vector<Vec4> pixels(pixel_count(w, h));
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            pixels[size_t(y) * w + x] = fn({(x + .5f) / w, (y + .5f) / h});
    return {w, h, std::move(pixels)};
}
ImageTexture ImageTexture::load(const std::filesystem::path& path, ColorSpace space) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    auto n = f.tellg();
    if (n <= 0 || n > INT32_MAX) throw std::runtime_error("Cannot read image " + path.string());
    std::vector<uint8_t> bytes(static_cast<size_t>(n));
    if (!f.seekg(0).read(reinterpret_cast<char*>(bytes.data()), n))
        throw std::runtime_error("Truncated image " + path.string());
    return decode(bytes, space);
}
ImageTexture ImageTexture::decode(std::span<const uint8_t> bytes, ColorSpace space) {
    int w = 0, h = 0, c = 0;
    if (bytes.empty() || bytes.size() > INT32_MAX || !stbi_info_from_memory(bytes.data(), bytes.size(), &w, &h, &c))
        throw std::runtime_error("Invalid image header");
    auto count = pixel_count(w, h);
    auto read = [&](auto loader, float divisor) {
        auto raw = loader(bytes.data(), int(bytes.size()), &w, &h, &c, 4);
        std::unique_ptr<void, decltype(&stbi_image_free)> cleanup(raw, stbi_image_free);
        if (!raw || pixel_count(w, h) != count) throw std::runtime_error("Cannot decode image");
        std::vector<Vec4> pixels(count);
        for (size_t i = 0; i < count; ++i) {
            auto p = raw + i * 4;
            auto rgb = [&](float v) { return space == ColorSpace::SRGB ? linear(v / divisor) : v / divisor; };
            pixels[i] = {rgb(p[0]), rgb(p[1]), rgb(p[2]), p[3] / divisor};
        }
        return ImageTexture(w, h, std::move(pixels));
    };
    if (stbi_is_hdr_from_memory(bytes.data(), bytes.size())) {
        space = ColorSpace::Linear;
        return read(stbi_loadf_from_memory, 1);
    }
    if (stbi_is_16_bit_from_memory(bytes.data(), bytes.size())) return read(stbi_load_16_from_memory, 65535);
    return read(stbi_load_from_memory, 255);
}
std::vector<uint8_t> ImageTexture::png(ColorSpace space) const {
    std::vector<uint8_t> bytes, out;
    bytes.reserve(pixels_.size() * 4);
    auto emit = [&](float x) { bytes.push_back(uint8_t(std::round(255 * saturate(x)))); };
    for (auto p : pixels_) {
        for (float x : {p.x, p.y, p.z})
            emit(space == ColorSpace::SRGB ? srgb(x) : x);
        emit(p.w);
    }
    auto write = [](void* context, void* data, int n) {
        auto& dst = *static_cast<std::vector<uint8_t>*>(context);
        auto begin = static_cast<uint8_t*>(data);
        dst.insert(dst.end(), begin, begin + n);
    };
    if (!stbi_write_png_to_func(write, &out, width_, height_, 4, bytes.data(), width_ * 4))
        throw std::runtime_error("Cannot encode PNG");
    return out;
}
void ImageTexture::write_png(const std::filesystem::path& path, ColorSpace space) const {
    auto bytes = png(space);
    std::ofstream out(path, std::ios::binary);
    if (!out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()).flush())
        throw std::runtime_error("Cannot write " + path.string());
}
Vec4 ImageTexture::sample(Vec2 uv, Wrap u, Wrap v) const {
    auto x = span(uv.x, width_, u), y = span(uv.y, height_, v);
    auto row = [&](int j) {
        auto p = pixels_.data() + size_t(j) * width_;
        return mix(p[x.a], p[x.b], x.t);
    };
    return mix(row(y.a), row(y.b), y.t);
}
Vec4 TextureMap::sample(Vec2 uv) const {
    uv = uv * scale;
    if (rotation != 0) {
        float c = std::cos(rotation), s = std::sin(rotation);
        uv = {c * uv.x - s * uv.y, s * uv.x + c * uv.y};
    }
    return image->sample(uv + offset, u, v);
}
float TextureMap::scalar(Vec2 uv) const {
    auto p = sample(uv);
    return channel == 3 ? p.w : p.xyz()[channel];
}
TextureSample PbrMaterialTextures::sample(const Vec2& uv) const {
    TextureSample t;
    auto color = albedo ? albedo.sample(uv) : Vec4(1, 1, 1, 1);
    t.has_albedo = albedo || nir || length_sq(base_factor.xyz() - Vec3(1)) > 0;
    t.albedo = color.xyz() * base_factor.xyz();
    t.opacity = saturate(color.w * base_factor.w * (opacity ? opacity.scalar(uv) : 1));
    if (normal) {
        Vec3 n = normal.sample(uv).xyz() * 2 - Vec3(1);
        t.tangent_normal = normalize(n * Vec3{normal_scale, normal_scale * bitangent_sign, 1});
        t.has_normal = true;
    }
    if (roughness) {
        t.has_roughness = true;
        t.roughness = roughness.scalar(uv) * roughness_factor;
    }
    if (metallic) {
        t.has_metallic = true;
        t.metallic = metallic.scalar(uv) * metallic_factor;
    }
    if (ao) {
        t.has_ao = true;
        t.ao = lerpf(1, ao.scalar(uv), ao_strength);
    }
    if (nir) {
        t.has_nir = true;
        t.nir = nir.scalar(uv);
    }
    if (emission || max_component(emission_factor) > 0) {
        t.has_emission = true;
        t.emission = emission_factor * (emission ? emission.sample(uv).xyz() : Vec3(1));
    }
    return t;
}
} // namespace sierra
