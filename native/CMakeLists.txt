cmake_minimum_required(VERSION 3.20)
project(rinexpy_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Optimisation flags. Match what numba/llvm would generate.
if(MSVC)
    add_compile_options(/O2 /DNDEBUG)
else()
    add_compile_options(-O3 -DNDEBUG -Wall -Wextra -Wpedantic)
endif()

# scikit-build-core supplies Development.SABIModule only when the wheel
# targets the stable ABI. Without that target nanobind silently builds a
# version-specific extension even inside a cp312-abi3 wheel.
find_package(Python 3.11 REQUIRED COMPONENTS
    Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
if(SKBUILD_SABI_VERSION AND SKBUILD_SOABI AND Python_SOSABI)
    # Newer interpreters can report a platform-specific suffix that older
    # CPython versions do not recognize. Use the wheel's ABI suffix.
    set(Python_SOSABI "${SKBUILD_SOABI}")
endif()

# nanobind ships its own CMake config; ask Python where it is.
execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import nanobind; print(nanobind.cmake_dir())"
    OUTPUT_VARIABLE NANOBIND_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
list(APPEND CMAKE_PREFIX_PATH "${NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(
    _ext
    NOMINSIZE                         # Keep the release optimizer for the numerical kernels
    STABLE_ABI                        # build against Python 3.12 stable ABI
    src/decode_clk.cpp
    src/decode_obs_batch.cpp
    src/decode_sp3.cpp
    src/crc24q.cpp
    src/crinex_diff.cpp
    src/crinex_sv_decoder.cpp
    src/dop.cpp
    src/klobuchar.cpp
    src/format_obs_rows.cpp
    src/pack_obs3.cpp
    src/gpt2w_eval.cpp
    src/hatch_filter.cpp
    src/ionex_interpolation.cpp
    src/lagrange_sp3.cpp
    src/kalman_update.cpp
    src/lambda_ils.cpp
    src/msm_decode.cpp
    src/nav_subframes.cpp
    src/ppp_antenna.cpp
    src/ppp_geometry.cpp
    src/spp_solve.cpp
    src/ssr_apply.cpp
    src/text_diff.cpp
    src/troposphere.cpp
    src/bindings.cpp
)

target_compile_definitions(_ext PRIVATE
    NB_DOMAIN=rinexpy_native
)

# Install the compiled extension inside the rinexpy_native package dir.
install(TARGETS _ext LIBRARY DESTINATION rinexpy_native)
