# MareX nightly CDash dashboard: configure, build, test and submit.
#
#   ctest -S dashboard.cmake -V -DBUILD_DIR=<dir> -DSITE=<machine>
#         -DBUILD_NAME=<compiler and build type> -DCONFIG_FILE=<file>
#         [-DJOBS=<n>] [-DSUBMIT=OFF]
#
# CONFIG_FILE is the machine's configure script (Trilinos and yaml-cpp
# locations, CMake options), a copy of build/do-configMare_nightly_release. It
# runs in BUILD_DIR, which must be directly inside the repository.
#
# Submitting needs a CDash access token in ~/.cdash_token on each machine; never
# put it in the repository.

cmake_minimum_required(VERSION 3.20)

foreach(var BUILD_DIR SITE BUILD_NAME CONFIG_FILE)
    if("${${var}}" STREQUAL "")
        message(FATAL_ERROR "${var} must be specified")
    endif()
endforeach()

if(NOT EXISTS "${CONFIG_FILE}")
    message(FATAL_ERROR "CONFIG_FILE not found: ${CONFIG_FILE}")
endif()

if(NOT DEFINED JOBS)
    set(JOBS 8)
endif()

if(NOT DEFINED SUBMIT)
    set(SUBMIT ON)
endif()

# The source is the repository containing this script.
set(CTEST_SOURCE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")
get_filename_component(CTEST_BINARY_DIRECTORY "${BUILD_DIR}" ABSOLUTE)

set(CTEST_SITE "${SITE}")
set(CTEST_BUILD_NAME "${BUILD_NAME}")
set(CTEST_CMAKE_GENERATOR "Unix Makefiles")
set(CTEST_CONFIGURE_COMMAND "/bin/sh \"${CONFIG_FILE}\"")
set(CTEST_BUILD_FLAGS "-j${JOBS}")

# Record the git revision only; the caller pulls.
find_program(CTEST_GIT_COMMAND NAMES git REQUIRED)
set(CTEST_UPDATE_VERSION_ONLY ON)

ctest_start(Nightly)

ctest_update(RETURN_VALUE update_result)

ctest_configure(RETURN_VALUE configure_result)

# A failed configure is still submitted.
if(configure_result EQUAL 0)
    ctest_build(RETURN_VALUE build_result)
    ctest_test(PARALLEL_LEVEL ${JOBS} RETURN_VALUE test_result)
endif()

if(SUBMIT)
    file(READ "$ENV{HOME}/.cdash_token" token)
    string(STRIP "${token}" token)
    ctest_submit(
        HTTPHEADER "Authorization: Bearer ${token}"
        RETURN_VALUE submit_result
    )
endif()

message(STATUS "Update result: ${update_result}")
message(STATUS "Configure result: ${configure_result}")
message(STATUS "Build result: ${build_result}")
message(STATUS "Test result: ${test_result}")
message(STATUS "CDash submission result: ${submit_result}")
