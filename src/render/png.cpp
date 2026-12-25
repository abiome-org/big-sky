#include "output.hpp"
#include "parallel.hpp"

#define MINIZ_NO_ARCHIVE_APIS
#define MINIZ_NO_ZLIB_COMPATIBLE_NAMES
#include <miniz.c>

#include <memory>

namespace sierra {

void render::parallel_rows(int height, const std::function<void(int)>& row) {
    parallel_for(height,0,row);
}

// Blocks of the image are deflated side by side. All but the last end in a flush, which fills their last byte, so that
// joined they are one zlib stream.
unsigned char* render::deflate_blocks(unsigned char* data, int size, int* compressed, int) {
    constexpr int block = 512<<10, level = 1;
    std::vector<std::vector<uint8_t>> parts((size-1)/block+1);
    parallel_for(int(parts.size()),0,[&](int i) {
        bool last = i+1==int(parts.size());
        size_t in = last ? size-i*block : block, out = mz_deflateBound(nullptr,in);
        std::vector<uint8_t> bytes(out);
        auto deflator = std::make_unique<tdefl_compressor>();
        tdefl_init(deflator.get(),nullptr,nullptr,
                   tdefl_create_comp_flags_from_zip_params(level,-MZ_DEFAULT_WINDOW_BITS,MZ_DEFAULT_STRATEGY));
        tdefl_compress(deflator.get(),data+i*block,&in,bytes.data(),&out,last ? TDEFL_FINISH : TDEFL_SYNC_FLUSH);
        parts[i].assign(bytes.begin(),bytes.begin()+out);
    });
    size_t total = 6; // Two bytes of header and a checksum
    for (auto& part : parts) total += part.size();
    auto stream = static_cast<unsigned char*>(std::malloc(total)), end = stream;
    if (!stream) return nullptr;
    *end++ = 0x78;
    *end++ = 0x01;
    for (auto& part : parts) end = std::copy(part.begin(),part.end(),end);
    auto sum = mz_adler32(MZ_ADLER32_INIT,data,size);
    for (int shift=24; shift>=0; shift-=8) *end++ = uint8_t(sum>>shift);
    *compressed = int(total);
    return stream;
}

} // namespace sierra
