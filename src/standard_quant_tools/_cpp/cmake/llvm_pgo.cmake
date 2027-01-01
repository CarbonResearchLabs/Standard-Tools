# LLVM instruments the extension at IR level, then llvm-profdata merges
# counts from training runs. Keep these files local to a single build.
# This function runs after the source list, OpenMP and LTO are known.
function(sqt_llvm_profile target)
    if(NOT CMAKE_BUILD_TYPE STREQUAL "Release" OR CMAKE_CONFIGURATION_TYPES)
        message(FATAL_ERROR "LLVM PGO needs a single-configuration Release build (use Ninja).")
    endif()
    get_filename_component(bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
    string(REGEX MATCH "^[0-9]+" major "${CMAKE_CXX_COMPILER_VERSION}")
    find_program(SQT_LLVM_PROFDATA NAMES llvm-profdata llvm-profdata-${major}
                 HINTS "${bin}")
    if(NOT SQT_LLVM_PROFDATA)
        message(FATAL_ERROR "LLVM PGO needs llvm-profdata from your Clang installation.")
    endif()
    # A profile belongs to this ABI, compiler, code generation mode and
    # source tree. Reconfigure on source edits, even for incremental builds.
    set(identity "${CMAKE_CXX_COMPILER}|${CMAKE_CXX_COMPILER_VERSION}|${CMAKE_CXX_FLAGS}|${CMAKE_CXX_FLAGS_RELEASE}|${Python3_SOABI}|${SQT_NATIVE_ARCH}|${SQT_LTO_RELEASE}|${OpenMP_CXX_FLAGS}|${_sqt_openmp_runtime}")
    foreach(source IN LISTS _sqt_stamp_inputs)
        file(SHA256 "${source}" digest)
        string(APPEND identity "|${source}=${digest}")
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_sqt_stamp_inputs})
    string(SHA256 key "${identity}")
    string(SUBSTRING "${key}" 0 20 key)
    set(dir "${CMAKE_CURRENT_BINARY_DIR}/pgo/${key}")
    set(profile "${dir}/trained.profdata")
    set(prefix "")
    if(SQT_CLANG_CL)
        set(prefix "/clang:")
    endif()
    if(SQT_PGO_GENERATE)
        file(MAKE_DIRECTORY "${dir}")
        target_compile_options(${target} PRIVATE "${prefix}-fprofile-generate=${dir}"
                               "${prefix}-fprofile-update=atomic")
        if(SQT_CLANG_CL)
            if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|x64)$")
                message(FATAL_ERROR "clang-cl PGO currently supports x64 Windows.")
            endif()
            execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
                            OUTPUT_VARIABLE resource OUTPUT_STRIP_TRAILING_WHITESPACE
                            COMMAND_ERROR_IS_FATAL ANY)
            file(TO_CMAKE_PATH "${resource}" resource)
            set(runtime "${resource}/lib/windows/clang_rt.profile-x86_64.lib")
            if(NOT EXISTS "${runtime}")
                message(FATAL_ERROR "Missing Clang profile runtime at ${runtime}")
            endif()
            # CMake drives the linker directly on Windows. Retain compiler-rt
            # initialization even when all other references are optimized out.
            target_link_libraries(${target} PRIVATE "${runtime}")
            target_link_options(${target} PRIVATE /include:__llvm_profile_runtime)
        else()
            target_link_options(${target} PRIVATE "-fprofile-generate=${dir}")
        endif()
        message(STATUS "LLVM training directory: ${dir}")
        return()
    endif()

    file(GLOB counts CONFIGURE_DEPENDS "${dir}/*.profraw")
    if(NOT counts)
        message(FATAL_ERROR "No matching LLVM training counts under ${dir}. Build with SQT_PGO_GENERATE=ON and run tests/bench/pgo_training.py first.")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${counts})
    execute_process(COMMAND "${SQT_LLVM_PROFDATA}" merge -o "${profile}" ${counts}
                    COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND "${SQT_LLVM_PROFDATA}" show "${profile}"
                    OUTPUT_VARIABLE summary COMMAND_ERROR_IS_FATAL ANY)
    if(NOT summary MATCHES "Maximum function count: [1-9]")
        message(FATAL_ERROR "The LLVM training profile has no executed functions.")
    endif()
    # Include the content hash in the compile command. A retrained profile
    # triggers recompilation even when its path and all sources are unchanged.
    file(SHA256 "${profile}" profile_hash)
    target_compile_definitions(${target} PRIVATE "SQT_PROFILE_ID=p${profile_hash}")
    target_compile_options(${target} PRIVATE "${prefix}-fprofile-use=${profile}"
                           "${prefix}-Werror=profile-instr-out-of-date")
    message(STATUS "LLVM PGO profile: ${profile}")
endfunction()
