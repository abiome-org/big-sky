#pragma once

#include "sierra/renderer.hpp"

#include <functional>

namespace sierra::render {
bool save_albedo_png(const std::string& path, const RenderResult& image);

// parallel_for without the template. renderer.cpp is at the limit GCC sets on growth by inlining, so every copy of the
// loop in it would leave less of the tracer inlined.
void parallel_rows(int height, const std::function<void(int)>& row);

// Compresses PNGs for stb on all cores.
unsigned char* deflate_blocks(unsigned char* data, int size, int* compressed, int quality);
}
