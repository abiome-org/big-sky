# Procedural 3D asset plugins. Each assets_src/<name>/<name>.cpp becomes the module assets/<name>.so, so a new folder
# needs no edit here. Helpers shared by one asset go in headers beside it.
option(SIERRA_BUILD_ASSETS "Build all procedural asset plugins" ON)
set(SIERRA_ASSET_FILTER "" CACHE STRING
    "Optional semicolon-separated list of asset names to build when SIERRA_BUILD_ASSETS is OFF")

file(GLOB SIERRA_ASSET_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/assets_src/*/*.cpp")
set(SIERRA_ASSET_PLUGINS "")
foreach(source IN LISTS SIERRA_ASSET_SOURCES)
    get_filename_component(asset "${source}" NAME_WE)
    list(APPEND SIERRA_ASSET_PLUGINS "${asset}")
    set(source_of_${asset} "${source}")
endforeach()
list(LENGTH SIERRA_ASSET_PLUGINS available)

if(NOT SIERRA_BUILD_ASSETS)
    foreach(asset IN LISTS SIERRA_ASSET_FILTER)
        if(NOT asset IN_LIST SIERRA_ASSET_PLUGINS)
            message(FATAL_ERROR "SIERRA_ASSET_FILTER names ${asset}, which is not in assets_src")
        endif()
    endforeach()
    set(SIERRA_ASSET_PLUGINS ${SIERRA_ASSET_FILTER})
endif()
list(LENGTH SIERRA_ASSET_PLUGINS selected)
message(STATUS "Big Sky asset plugins: ${selected} of ${available}")

foreach(asset IN LISTS SIERRA_ASSET_PLUGINS)
    add_library(${asset} MODULE "${source_of_${asset}}")
    target_link_libraries(${asset} PRIVATE sierra_core)
    set_target_properties(${asset} PROPERTIES PREFIX ""
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/assets"
        INSTALL_RPATH "$ORIGIN/../..")
    install(TARGETS ${asset} LIBRARY DESTINATION lib/sierra/assets)
endforeach()
