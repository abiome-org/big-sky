#pragma once

#include "sierra/renderer.hpp"

namespace sierra::render {
bool save_albedo_png(const std::string& path, const RenderResult& image);
}
