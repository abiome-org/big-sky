# Compile through a cache shared by every checkout and worktree on the machine, so a fresh build directory reuses the
# objects another one already compiled.
option(SIERRA_CCACHE "Compile through ccache, fetching a pinned one if it is not installed" ON)
if(SIERRA_CCACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    execute_process(COMMAND bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/ccache_path.sh"
        OUTPUT_VARIABLE ccache OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(ccache)
        # base_dir makes paths under this checkout relative, so two worktrees produce the same key.
        set(launcher "${CMAKE_COMMAND}" -E env "CCACHE_BASEDIR=${CMAKE_CURRENT_SOURCE_DIR}" "${ccache}")
        set(CMAKE_C_COMPILER_LAUNCHER ${launcher})
        set(CMAKE_CXX_COMPILER_LAUNCHER ${launcher})
        message(STATUS "Big Sky compile cache: ${ccache}")
    else()
        message(STATUS "Big Sky compile cache: none")
    endif()
endif()
