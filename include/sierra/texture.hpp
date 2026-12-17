#pragma once

#include "sierra/material.hpp"

#include <filesystem>
#include <functional>
#include <span>

namespace sierra {

enum class ColorSpace { Linear, SRGB };
enum class Wrap { Repeat, Clamp, Mirror };

// Linear RGBA texels, row zero at the top. UVs address texel centres at
// (x + .5, y + .5) / size. Alpha, data maps and HDR are always linear.
class ImageTexture {
  public:
    ImageTexture(int width, int height, std::vector<Vec4> pixels);
    static ImageTexture generate(int width, int height, const std::function<Vec4(Vec2)>& sample);
    static ImageTexture load(const std::filesystem::path&, ColorSpace = ColorSpace::Linear);
    static ImageTexture decode(std::span<const uint8_t>, ColorSpace = ColorSpace::Linear);
    std::vector<uint8_t> png(ColorSpace = ColorSpace::Linear) const;
    void write_png(const std::filesystem::path&, ColorSpace = ColorSpace::Linear) const;

    int width() const { return width_; }
    int height() const { return height_; }
    Vec4 sample(Vec2 uv, Wrap u, Wrap v) const;
    Vec4 sample(Vec2 uv, Wrap wrap = Wrap::Repeat) const { return sample(uv, wrap, wrap); }

  private:
    int width_, height_;
    std::vector<Vec4> pixels_;
};

struct TextureMap {
    std::shared_ptr<const ImageTexture> image;
    Wrap u = Wrap::Repeat, v = Wrap::Repeat;
    Vec2 offset{}, scale{1, 1};
    float rotation = 0;
    int channel = 0; // RGBA = 0..3, e.g. G for roughness, B for metallic.
    explicit operator bool() const { return bool(image); }
    Vec4 sample(Vec2 uv) const;
    float scalar(Vec2 uv) const;
};

struct PbrMaterialTextures final : MaterialTextures {
    TextureMap albedo, normal, roughness, metallic, ao, opacity, nir, emission;
    Vec4 base_factor{1, 1, 1, 1};
    Vec3 emission_factor{};
    float roughness_factor = 1, metallic_factor = 1, normal_scale = 1, ao_strength = 1;
    float bitangent_sign = 1; // Big Sky stores a three-component tangent.
    TextureSample sample(const Vec2& uv) const override;
};

} // namespace sierra
