# Header-only codecs stay private to the implementation. Pin the bytes as
# well as the release so a configured build can be rebuilt entirely offline.
set(sculpt_headers "${CMAKE_CURRENT_BINARY_DIR}/sculpt_headers")
function(sculpt_header name source hash)
    file(DOWNLOAD "https://raw.githubusercontent.com/${source}" "${sculpt_headers}/${name}"
         EXPECTED_HASH "SHA256=${hash}" TLS_VERIFY ON TIMEOUT 90)
endfunction()
sculpt_header(cgltf.h jkuhlmann/cgltf/v1.15/cgltf.h
    e378a21c084bf1f288bb799de827bb26906efb024255f1ecf1705ea13f11c6ec)
sculpt_header(tiny_obj_loader.h tinyobjloader/tinyobjloader/v2.0.0rc13/tiny_obj_loader.h
    a55a0933a29caa0e9e84ef62a45cbe8cb25dd0e17bc2850c591c6b06f95d5ebe)
sculpt_header(happly.h nmwsharp/happly/ed5480454d15e5287370eadc3682e9d40ba395e1/happly.h
    05a2bc71e9f3a48b2b996d06c5516254132d0f26f52b3fd845aff2492bf51f82)
sculpt_header(nlohmann/json.hpp nlohmann/json/v3.12.0/single_include/nlohmann/json.hpp
    aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63)

add_library(sierra_sculpt_lib STATIC src/core/texture.cpp src/core/mesh_io.cpp src/core/sculpt.cpp)
target_include_directories(sierra_sculpt_lib SYSTEM PRIVATE "${STB_DIR}" "${sculpt_headers}")
target_link_libraries(sierra_sculpt_lib PUBLIC sierra_core)
if(TARGET sierra_tile)
    target_link_libraries(sierra_tile PRIVATE sierra_sculpt_lib)
    target_compile_definitions(sierra_tile PRIVATE SIERRA_HAS_SCULPT=1)
endif()
if(TARGET sierra_sim)
    target_link_libraries(sierra_sim PRIVATE sierra_sculpt_lib)
    target_compile_definitions(sierra_sim PRIVATE SIERRA_HAS_SCULPT=1)
endif()
add_executable(sierra_sculpt src/cli/sierra_sculpt.cpp)
target_link_libraries(sierra_sculpt PRIVATE sierra_sculpt_lib sierra_render)
set_target_properties(sierra_sculpt PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
install(TARGETS sierra_sculpt RUNTIME DESTINATION bin)
install(TARGETS sierra_sculpt_lib EXPORT BigSkyTargets ARCHIVE DESTINATION lib)
install(FILES "${sculpt_headers}/happly.h" "${sculpt_headers}/cgltf.h" "${sculpt_headers}/tiny_obj_loader.h"
    "${sculpt_headers}/nlohmann/json.hpp" "${STB_DIR}/stb_image.h" "${STB_DIR}/stb_image_write.h"
    DESTINATION share/licenses/bigsky/sculpt)

if(BUILD_TESTING)
    add_executable(test_sculpt_io tests/test_sculpt_io.cpp)
    target_link_libraries(test_sculpt_io PRIVATE sierra_sculpt_lib)
    if(TARGET granite_outcrop)
        add_dependencies(test_sculpt_io granite_outcrop)
    endif()
    add_test(NAME test_sculpt_io COMMAND test_sculpt_io "${CMAKE_CURRENT_BINARY_DIR}/assets/granite_outcrop.so")
endif()
