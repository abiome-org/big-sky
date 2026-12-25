# GPU smoke. Vulkan is loaded at run time, so building needs no SDK: the
# headers, the loader stub and the shader compiler are pinned sources.
include(FetchContent)
function(smoke_source name url hash)
    # The subdirectory does not exist, which keeps CMake from adding the
    # project with its install rules and tests.
    FetchContent_Declare(${name} URL "https://github.com/${url}.tar.gz" URL_HASH "SHA256=${hash}"
                         DOWNLOAD_EXTRACT_TIMESTAMP ON SOURCE_SUBDIR unused)
    FetchContent_MakeAvailable(${name})
    set(${name}_SOURCE_DIR "${${name}_SOURCE_DIR}" PARENT_SCOPE)
    set(${name}_BINARY_DIR "${${name}_BINARY_DIR}" PARENT_SCOPE)
endfunction()
smoke_source(vulkan_headers KhronosGroup/Vulkan-Headers/archive/refs/tags/vulkan-sdk-1.4.350.1
    6d1bb65e49520344cc0a48af3dc02e993781efff14c7ebdcb8ae9fa23ddf7e83)
smoke_source(volk zeux/volk/archive/refs/tags/vulkan-sdk-1.4.350.1
    078a9411298e4e0f60f5f5398c890783427c25a414619294ca8e69587bbd5eae)
smoke_source(glslang KhronosGroup/glslang/archive/refs/tags/16.7.0
    68b6beb0d4575fdac61b0530a46a427993543124f751fd08954048b4bf6ec04e)
set(ENABLE_OPT OFF CACHE BOOL "" FORCE)
set(ENABLE_HLSL OFF CACHE BOOL "" FORCE)
set(ENABLE_PCH OFF CACHE BOOL "" FORCE)  # ccache cannot reuse objects compiled against a precompiled header.
set(GLSLANG_TESTS OFF CACHE BOOL "" FORCE)
set(GLSLANG_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${glslang_SOURCE_DIR}" "${glslang_BINARY_DIR}" EXCLUDE_FROM_ALL)

set(smoke_dir "${CMAKE_CURRENT_SOURCE_DIR}/plugins/science/smoke")
set(spirv_dir "${CMAKE_CURRENT_BINARY_DIR}/smoke_spirv")
file(GLOB smoke_shaders CONFIGURE_DEPENDS "${smoke_dir}/shaders/*.comp")
file(GLOB smoke_includes CONFIGURE_DEPENDS "${smoke_dir}/shaders/*.glsl")
set(spirv_index "#pragma once\n#include <cstdint>\nnamespace sierra::smoke::spirv {\n")
foreach(shader IN LISTS smoke_shaders)
    get_filename_component(name "${shader}" NAME_WE)
    add_custom_command(OUTPUT "${spirv_dir}/${name}.h"
        COMMAND glslang-standalone --quiet --target-env vulkan1.3 "-I${smoke_dir}/shaders" --vn ${name}
                -o "${spirv_dir}/${name}.h" "${shader}"
        DEPENDS "${shader}" ${smoke_includes} glslang-standalone VERBATIM)
    list(APPEND spirv_headers "${spirv_dir}/${name}.h")
    string(APPEND spirv_index "#include \"${name}.h\"\n")
endforeach()
string(APPEND spirv_index "}\n")
file(CONFIGURE OUTPUT "${spirv_dir}/spirv.hpp" CONTENT "${spirv_index}" @ONLY)

target_sources(science PRIVATE "${smoke_dir}/gpu.cpp" "${smoke_dir}/plume.cpp" "${smoke_dir}/light.cpp" ${spirv_headers})
target_include_directories(science PRIVATE "${spirv_dir}" "${smoke_dir}")
target_include_directories(science SYSTEM PRIVATE "${vulkan_headers_SOURCE_DIR}/include" "${volk_SOURCE_DIR}")
install(FILES "${vulkan_headers_SOURCE_DIR}/LICENSE.md" DESTINATION share/licenses/bigsky/vulkan-headers)
install(FILES "${volk_SOURCE_DIR}/LICENSE.md" DESTINATION share/licenses/bigsky/volk)
