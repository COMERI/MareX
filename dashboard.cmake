# MareX nightly CDash dashboard

if(NOT DEFINED BUILD_DIR OR BUILD_DIR STREQUAL "")
    message(FATAL_ERROR "BUILD_DIR must be specified")
endif()

# Source is the repository containing this script.
set(CTEST_SOURCE_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}")

# Build is the machine-specific nightly build directory.
get_filename_component(
    CTEST_BINARY_DIRECTORY "${BUILD_DIR}" ABSOLUTE
)

# Verify that we are using an existing configured build.
if(NOT EXISTS "${CTEST_BINARY_DIRECTORY}/CMakeCache.txt")
    message(FATAL_ERROR
        "No CMakeCache.txt found in ${CTEST_BINARY_DIRECTORY}")
endif()

if(NOT EXISTS "${CTEST_BINARY_DIRECTORY}/CTestTestfile.cmake")
    message(FATAL_ERROR
        "No CTestTestfile.cmake found in ${CTEST_BINARY_DIRECTORY}")
endif()

ctest_start(Nightly)

ctest_build(RETURN_VALUE build_result)

ctest_test(RETURN_VALUE test_result)

ctest_submit(PARTS Build Test RETURN_VALUE submit_result)

message(STATUS "Build result: ${build_result}")
message(STATUS "Test result: ${test_result}")
message(STATUS "CDash submission result: ${submit_result}")