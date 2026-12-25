cmake_minimum_required(VERSION 3.20)
project(BigSky LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Locate third_party directory (works from both main repo and git worktrees).
option(SIERRA_FETCH_DEPS "Automatically download Embree, OIDN, and stb if missing" ON)
set(SIERRA_THIRD_PARTY_DIR "" CACHE PATH "Path to third_party directory containing Embree/OIDN/stb")
if(NOT SIERRA_THIRD_PARTY_DIR)
    set(SIERRA_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
    if(NOT EXISTS "${SIERRA_THIRD_PARTY_DIR}/embree-4.4.0/include/embree4/rtcore.h"
       OR NOT EXISTS "${SIERRA_THIRD_PARTY_DIR}/oidn-2.3.3/include/OpenImageDenoise/oidn.h"
       OR NOT EXISTS "${SIERRA_THIRD_PARTY_DIR}/stb/stb_image.h"
       OR NOT EXISTS "${SIERRA_THIRD_PARTY_DIR}/stb/stb_image_write.h")
        execute_process(COMMAND git rev-parse --path-format=absolute --git-common-dir
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE git_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        get_filename_component(main_tree "${git_dir}" DIRECTORY)
        if(EXISTS "${main_tree}/third_party/embree-4.4.0/include/embree4/rtcore.h"
           AND EXISTS "${main_tree}/third_party/oidn-2.3.3/include/OpenImageDenoise/oidn.h"
           AND EXISTS "${main_tree}/third_party/stb/stb_image.h"
           AND EXISTS "${main_tree}/third_party/stb/stb_image_write.h")
            set(SIERRA_THIRD_PARTY_DIR "${main_tree}/third_party")
        elseif(SIERRA_FETCH_DEPS)
            message(STATUS "Big Sky: fetching Embree, OIDN, and stb via scripts/fetch_deps.sh...")
            execute_process(COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/fetch_deps.sh"
                RESULT_VARIABLE fetch_result)
            if(NOT fetch_result EQUAL 0)
                message(FATAL_ERROR "scripts/fetch_deps.sh failed (exit ${fetch_result}). Run ./scripts/fetch_deps.sh manually or set -DSIERRA_THIRD_PARTY_DIR=...")
            endif()
        else()
            message(FATAL_ERROR "third_party dependencies missing. Run ./scripts/fetch_deps.sh first or configure with -DSIERRA_FETCH_DEPS=ON.")
        endif()
    endif()
endif()

set(EMBREE_ROOT "${SIERRA_THIRD_PARTY_DIR}/embree-4.4.0")
set(OIDN_ROOT   "${SIERRA_THIRD_PARTY_DIR}/oidn-2.3.3")
set(STB_DIR     "${SIERRA_THIRD_PARTY_DIR}/stb")

message(STATUS "Big Sky third_party: ${SIERRA_THIRD_PARTY_DIR}")

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ccache.cmake")

find_package(Threads REQUIRED)

add_compile_options(
    -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
    "$<$<CONFIG:Release>:-O3;-march=native;-fno-math-errno;-fno-trapping-math>"
    "$<$<CONFIG:RelWithDebInfo>:-O2;-g;-march=native>"
    "$<$<CONFIG:Debug>:-O0;-g>"
)

add_library(BigSky::embree4 SHARED IMPORTED)
set_target_properties(BigSky::embree4 PROPERTIES
    IMPORTED_LOCATION "${EMBREE_ROOT}/lib/libembree4.so"
    INTERFACE_INCLUDE_DIRECTORIES "${EMBREE_ROOT}/include"
)

add_library(BigSky::oidn SHARED IMPORTED)
set_target_properties(BigSky::oidn PROPERTIES
    IMPORTED_LOCATION "${OIDN_ROOT}/lib/libOpenImageDenoise.so"
    INTERFACE_INCLUDE_DIRECTORIES "${OIDN_ROOT}/include"
)

add_library(sierra_core SHARED
    src/core/math.cpp
    src/core/material.cpp
    src/core/geom_ops.cpp
    src/core/ground_gen.cpp
    src/core/plugin.cpp
    src/core/atmosphere.cpp
    src/core/knowledge.cpp
    src/core/world.cpp
    src/core/tile_terrain.cpp
    src/core/tile_props.cpp
    src/core/tile_roads.cpp
    src/core/tile_water.cpp
    src/core/tile_ground.cpp
    src/core/tile_region.cpp
    src/core/tile_linears.cpp
    src/core/buildings.cpp
    src/core/utilities.cpp
    src/core/vegetation.cpp
    src/core/structure_gen.cpp
    src/core/events_common.cpp
    src/core/smoke.cpp
)
target_include_directories(sierra_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:include>")
target_include_directories(sierra_core PRIVATE "${STB_DIR}")
target_compile_features(sierra_core PUBLIC cxx_std_20)
target_link_libraries(sierra_core PRIVATE BigSky::embree4 Threads::Threads ${CMAKE_DL_LIBS})
set_target_properties(sierra_core PROPERTIES INSTALL_RPATH "$ORIGIN")

add_library(sierra_physics SHARED
    src/physics/physics_world.cpp
    src/physics/fluid3d.cpp
    src/physics/structural.cpp
    src/physics/rigid_body.cpp
    src/physics/hydro_erosion.cpp
    src/physics/thermal_fire.cpp
)
target_link_libraries(sierra_physics PUBLIC sierra_core PRIVATE BigSky::embree4 Threads::Threads)
set_target_properties(sierra_physics PROPERTIES INSTALL_RPATH "$ORIGIN")

# Deflates PNGs. stb's own compressor cannot end a block on a byte boundary, which joining blocks requires.
include(FetchContent)
FetchContent_Declare(miniz URL "https://github.com/richgel999/miniz/releases/download/3.1.2/miniz-3.1.2.zip"
    URL_HASH "SHA256=f0446d863f9c19926ad9483c523fdc42e42b8d4a6a431d27e09d49c79a140d9a" DOWNLOAD_EXTRACT_TIMESTAMP ON)
FetchContent_MakeAvailable(miniz)

add_library(sierra_render STATIC
    src/render/atmosphere.cpp
    src/render/png.cpp
    src/render/renderer.cpp
    src/render/sensor.cpp
    src/render/dataset.cpp
)
target_include_directories(sierra_render PRIVATE "${STB_DIR}")
target_include_directories(sierra_render SYSTEM PRIVATE "${miniz_SOURCE_DIR}")
target_link_libraries(sierra_render PUBLIC sierra_core PRIVATE BigSky::embree4 BigSky::oidn Threads::Threads)

add_executable(sierra_sim src/cli/sierra_sim.cpp)
target_link_libraries(sierra_sim PRIVATE sierra_physics sierra_render)
set_target_properties(sierra_sim PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")

add_executable(sierra_render_cli src/cli/main.cpp)
set_target_properties(sierra_render_cli PROPERTIES OUTPUT_NAME sierra_render)
add_executable(sierra_sat src/cli/sierra_sat.cpp)
add_executable(sierra_tile src/cli/sierra_tile.cpp)
foreach(cli IN ITEMS sierra_render_cli sierra_sat sierra_tile)
    target_link_libraries(${cli} PRIVATE sierra_render)
    set_target_properties(${cli} PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
endforeach()

# Unified runtime science plugin (multi-scatter clouds, GPU smoke/flames, physics-driven tile hazards).
add_library(science MODULE plugins/science/science_plugin.cpp)
target_link_libraries(science PRIVATE sierra_core sierra_physics)
set_target_properties(science PROPERTIES PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins"
    INSTALL_RPATH "$ORIGIN/../..")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/smoke.cmake")
install(TARGETS science LIBRARY DESTINATION lib/sierra/plugins)

# Procedural 3D asset plugins.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/assets.cmake")

install(TARGETS sierra_sim sierra_render_cli sierra_sat sierra_tile RUNTIME DESTINATION bin)
install(TARGETS sierra_core sierra_physics sierra_render EXPORT BigSkyTargets LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
install(DIRECTORY include/sierra DESTINATION include)
install(DIRECTORY knowledge/ DESTINATION share/bigsky/knowledge OPTIONAL)
install(FILES LICENSE DESTINATION share/licenses/bigsky)
install(FILES "${miniz_SOURCE_DIR}/LICENSE" DESTINATION share/licenses/bigsky/miniz)

install(DIRECTORY "${EMBREE_ROOT}/lib/" DESTINATION lib USE_SOURCE_PERMISSIONS FILES_MATCHING
    PATTERN "libembree4.so*" PATTERN "libtbb*.so*" PATTERN "cmake" EXCLUDE)
install(DIRECTORY "${OIDN_ROOT}/lib/" DESTINATION lib USE_SOURCE_PERMISSIONS FILES_MATCHING
    PATTERN "libOpenImageDenoise.so*" PATTERN "libOpenImageDenoise_core.so*"
    PATTERN "libOpenImageDenoise_device_cpu.so*" PATTERN "libOpenImageDenoise_device_cuda.so*"
    PATTERN "libtbbbind*.so*" PATTERN "cmake" EXCLUDE)

foreach(dep IN ITEMS EMBREE OIDN)
    install(DIRECTORY "${${dep}_ROOT}/doc/" DESTINATION "share/licenses/bigsky/${dep}"
        FILES_MATCHING PATTERN "LICENSE.txt" PATTERN "third-party-programs*.txt")
endforeach()

include(CMakePackageConfigHelpers)
set(config_dir lib/cmake/BigSky)
configure_package_config_file(cmake/BigSkyConfig.cmake.in BigSkyConfig.cmake
    INSTALL_DESTINATION "${config_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/BigSkyConfig.cmake" DESTINATION "${config_dir}")
install(EXPORT BigSkyTargets NAMESPACE BigSky:: DESTINATION "${config_dir}")

include(CTest)
if(BUILD_TESTING)
    foreach(test IN ITEMS test_core test_render test_world_dataset test_events_cpp test_physics)
        add_executable(${test} tests/${test}.cpp)
        add_test(NAME ${test} COMMAND ${test})
    endforeach()
    target_link_libraries(test_core PRIVATE sierra_core)
    target_link_libraries(test_render PRIVATE sierra_render)
    target_link_libraries(test_world_dataset PRIVATE sierra_render)
    target_compile_definitions(test_world_dataset PRIVATE
        SIERRA_KNOWLEDGE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/knowledge")
    target_link_libraries(test_events_cpp PRIVATE sierra_render)
    target_link_libraries(test_physics PRIVATE sierra_physics)
    add_dependencies(test_render science)
    add_dependencies(test_events_cpp science)
    add_dependencies(test_physics science)
endif()

# Optional modular extension tracks. (sierra_physics and sierra_sim are core targets.)
set(SIERRA_TRACK "all" CACHE STRING "Optional build track filter: all, sculpt")
if((SIERRA_TRACK STREQUAL "all" OR SIERRA_TRACK STREQUAL "sculpt") AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/sculpt.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/sculpt.cmake")
endif()
