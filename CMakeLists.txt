
cmake_minimum_required(VERSION 3.20)

project(mare LANGUAGES CXX)

# Optimized unless a build type is given (e.g. Debug for the checks).
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
message(STATUS "CMAKE_BUILD_TYPE = ${CMAKE_BUILD_TYPE}")

add_compile_options(
    -Wall
    -Wextra
    -Werror
)

enable_testing()

#
# Dependencies
#

# Trilinos provides STK, Kokkos, and the other required libraries.
find_package(Trilinos REQUIRED)

# MPI is required by the STK/Trilinos configuration.
find_package(MPI REQUIRED)

message(STATUS "Trilinos_DIR = ${Trilinos_DIR}")
message(STATUS "Trilinos_VERSION = ${Trilinos_VERSION}")

# yaml-cpp reads the input file; pass its install with -DYAML_DIR, as for
# Mare-Nalu.
find_path(YAML_CPP_INCLUDE_DIR yaml-cpp/yaml.h PATHS ${YAML_DIR}/include REQUIRED)
find_library(YAML_CPP_LIBRARY NAMES yaml-cpp PATHS ${YAML_DIR}/lib REQUIRED)

message(STATUS "YAML_CPP_LIBRARY = ${YAML_CPP_LIBRARY}")


#
# Common include directories
#
# These directories are shared by the application and all unit tests.
#
set(MARE_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${Trilinos_DIR}/../../../include
)


#
# Common libraries
#
# All Mare executables link against Trilinos and MPI.
#
set(MARE_LIBRARIES
    ${Trilinos_LIBRARIES}
    ${YAML_CPP_LIBRARY}
    MPI::MPI_CXX
)


#
# Main application
#
# The application: main.cpp reads an input file and runs a Simulation.
#
set(APP_SOURCES
    src/env/MareXEnv.cpp
    src/input/InputOptions.cpp
    src/initial_condition/ConstantInitialCondition.cpp
    src/initial_condition/UserFunctionInitialCondition.cpp
    src/boundary_data/ConstantBoundaryData.cpp
    src/boundary_data/UserFunctionBoundaryData.cpp
    src/property/ConstantMaterialProperty.cpp
    src/simulation/Mesh.cpp
    src/simulation/Realm.cpp
    src/simulation/Simulation.cpp
    src/simulation/TimeIntegrator.cpp
    src/equation_system/EquationSystem.cpp
    src/equation_system/ContinuityEquationSystem.cpp
    src/equation_system/HeatCondEquationSystem.cpp
    src/equation_system/LowMachEquationSystem.cpp
    src/equation_system/MomentumEquationSystem.cpp
    src/equation_system/ProjectedNodalGradientEquationSystem.cpp
    src/linear_system/LinearSolver.cpp
    src/linear_system/LinearSystem.cpp
    src/algorithm/AlgorithmDriver.cpp
    src/algorithm/SolverAlgDriver.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsBoundaryAlg.cpp
    src/gradient/ComputeNodalGradPressureScsOpenAlg.cpp
    src/gradient/AssembleProjectedNodalGradElemSolverAlg.cpp
    src/diffusion/AssembleDiffusionScsElemAlg.cpp
    src/diffusion/AssembleMomentumDiffusionScsElemAlg.cpp
    src/penalty/AssembleDiffusionScsPenaltyWallAlg.cpp
    src/nso/AssembleMomentumNsoElemSolverAlg.cpp
    src/penalty/AssembleMomentumPenaltyVelocityScsAlg.cpp
    src/diffusion/AssembleMomentumDiffusionScsOpenAlg.cpp
    src/diffusion/AssembleMomentumScsSymmetryAlg.cpp
    src/diffusion/AssembleConvectionScsWallAlg.cpp
    src/time/AssembleHeatCondTimeScvElemAlg.cpp
    src/time/AssembleMomentumTimeScvElemAlg.cpp
    src/continuity/AssembleContinuityScsElemAlg.cpp
    src/penalty/AssembleContinuityScsOpenAlg.cpp
    src/continuity/AssembleContinuityScsInflowAlg.cpp
    src/advection/AssembleMomentumAdvectionScsElemAlg.cpp
    src/advection/AssembleMomentumAdvectionScsOpenAlg.cpp
    src/pressure/AssembleMomentumPressureScsElemAlg.cpp
    src/pressure/AssembleMomentumPressureScsBoundaryAlg.cpp
    src/pressure/AssembleMomentumPressureScsOpenAlg.cpp
    src/fused/AssembleHeatCondTimeDiffElemAlg.cpp
    src/fused/AssembleMomentumTimeAdvDiffElemAlg.cpp
    src/source/AssembleSteadyThermal3dSrcScvElemAlg.cpp
    src/source/AssembleMomentumBodyForceScvElemAlg.cpp
    src/diffusion/AssembleDiffusionFemElemAlg.cpp
    src/source/AssembleSteadyThermal3dSrcFemElemAlg.cpp
    src/penalty/AssembleDiffusionFemPenaltyWallAlg.cpp
    src/fused/AssembleMomentumTimeAdvDiffFemElemAlg.cpp
    src/pressure/AssembleMomentumPressureFemElemAlg.cpp
    src/continuity/AssembleContinuityFemElemAlg.cpp
    src/gradient/AssembleProjectedNodalGradFemElemAlg.cpp
    src/pressure/AssembleMomentumPressureFemBoundaryAlg.cpp
    src/pressure/AssembleMomentumPressureFemOpenAlg.cpp
    src/continuity/AssembleContinuityFemInflowAlg.cpp
    src/penalty/AssembleMomentumPenaltyVelocityFemAlg.cpp
    src/diffusion/AssembleMomentumFemSymmetryAlg.cpp
    src/diffusion/AssembleMomentumDiffusionFemOpenAlg.cpp
    src/advection/AssembleMomentumAdvectionFemOpenAlg.cpp
    src/advection/AssembleMomentumPstabFemElemAlg.cpp
    src/nso/AssembleMomentumNsoFemElemAlg.cpp
    src/penalty/AssembleContinuityFemOpenAlg.cpp
    src/user_function/NodalUserFunction.cpp
    src/post_processing/ComputeCourantReynoldsScsElemAlg.cpp
    src/post_processing/SolutionNormPostProcessing.cpp
)

add_executable(mare
    main.cpp
    ${APP_SOURCES}
)

target_include_directories(mare
    PRIVATE
        ${MARE_INCLUDE_DIRS}
)

# System include: yaml-cpp's own headers would fail -Werror.
target_include_directories(mare SYSTEM PRIVATE ${YAML_CPP_INCLUDE_DIR})

target_link_libraries(mare
    PRIVATE
        ${MARE_LIBRARIES}
)


# Unit-cube Tet4/Tet10 mesh generator (tools/mesh); the test meshes are in mesh/, so it is off by default
option(MARE_BUILD_MESH_TOOLS "Build the mesh generator gen_cube" OFF)
message(STATUS "MARE_BUILD_MESH_TOOLS = ${MARE_BUILD_MESH_TOOLS}")

if(MARE_BUILD_MESH_TOOLS)

    add_executable(gen_cube
        tools/mesh/gen_cube.cpp
    )

    target_include_directories(gen_cube
        PRIVATE
            ${MARE_INCLUDE_DIRS}
    )

    target_link_libraries(gen_cube
        PRIVATE
            ${MARE_LIBRARIES}
    )

endif()

#
# Unit-test helper function
#
# Defines a standalone unit-test executable.
#
# Arguments:
#   test_name  - Name of the executable
#   ARGN       - Source files required by that test
#
# Each test receives the common include directories and libraries.
# This avoids duplicating configuration as the test suite grows.
#
function(add_cvfem_unit_test test_name)

    add_executable(${test_name}
        ${ARGN}
    )

    target_include_directories(${test_name}
        PRIVATE
            ${MARE_INCLUDE_DIRS}
    )

    target_include_directories(${test_name} SYSTEM PRIVATE ${YAML_CPP_INCLUDE_DIR})

    target_compile_definitions(${test_name}
        PRIVATE
        MARE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(${test_name}
        PRIVATE
            ${MARE_LIBRARIES}
    )

endfunction()


#
# Unit tests
#
# Each test is registered by calling add_cvfem_unit_test().
# Only provide the test source and the algorithm source files it needs.
#

# nodal volume
add_cvfem_unit_test(cvfem_nodal_volume_unit_test
    tests/unit/ComputeNodalVolumeElemTest.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_nodal_volume
    COMMAND cvfem_nodal_volume_unit_test
)

# nodal SCV gradTemp
add_cvfem_unit_test(cvfem_grad_temperature_unit_test
    tests/unit/ComputeGradTemperatureElemTest.cpp
    src/gradient/ComputeNodalGradScalarScvElemAlg.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_grad_temperature
    COMMAND cvfem_grad_temperature_unit_test
)

# nodal SCS gradTemp
add_cvfem_unit_test(cvfem_grad_temperature_scs_unit_test
    tests/unit/ComputeGradTemperatureScsElemTest.cpp
    src/gradient/ComputeNodalGradScalarScsElemAlg.cpp
    src/gradient/ComputeNodalGradScalarScsBoundaryAlg.cpp
    src/gradient/ComputeNodalVolumeScvElemAlg.cpp
    src/algorithm/AlgorithmDriver.cpp
)

add_test(
    NAME cvfem_grad_temperature_scs
    COMMAND cvfem_grad_temperature_scs_unit_test
)

# heat conduction solve
add_cvfem_unit_test(cvfem_heat_conduction_solve_unit_test
    tests/unit/HeatConductionSolveTest.cpp
    src/linear_system/LinearSolver.cpp
    src/linear_system/LinearSystem.cpp
    src/algorithm/SolverAlgDriver.cpp
    src/diffusion/AssembleDiffusionScsElemAlg.cpp
    src/penalty/AssembleDiffusionScsPenaltyWallAlg.cpp
    src/diffusion/AssembleConvectionScsWallAlg.cpp
    src/time/AssembleHeatCondTimeScvElemAlg.cpp
)

add_test(
    NAME cvfem_heat_conduction_solve
    COMMAND cvfem_heat_conduction_solve_unit_test
)

# The same test on two ranks.
add_test(
    NAME cvfem_heat_conduction_solve_np2
    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
            $<TARGET_FILE:cvfem_heat_conduction_solve_unit_test>
)

set_tests_properties(cvfem_heat_conduction_solve_np2 PROPERTIES PROCESSORS 2)

# element geometry (single elements)
add_cvfem_unit_test(cvfem_element_geometry_unit_test
    tests/unit/ElementGeometryTest.cpp
)

add_test(
    NAME cvfem_element_geometry
    COMMAND cvfem_element_geometry_unit_test
)

# input file parsing
add_cvfem_unit_test(cvfem_input_options_unit_test
    tests/unit/InputOptionsTest.cpp
    src/input/InputOptions.cpp
)

add_test(
    NAME cvfem_input_options
    COMMAND cvfem_input_options_unit_test
)

#
# Integrated (regression) tests
#
# Each runs mare on tests/integrated/<name>/<name>.i in its own build
# directory, which links the mesh and tests/xml directories (paths in an input
# file are relative to the working directory), and compares the per-step Mean System
# Norm with <name>.norm.gold to an absolute tolerance
# (tests/integrated/pass_fail.sh).
function(add_mare_regression_test name np tolerance)

    set(test_dir ${CMAKE_CURRENT_BINARY_DIR}/tests/integrated/${name}/np${np})
    file(MAKE_DIRECTORY ${test_dir})
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/mesh ${test_dir}/mesh SYMBOLIC)
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/tests/xml ${test_dir}/xml SYMBOLIC)

    set(source_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/${name})

    add_test(
        NAME ${name}_np${np}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/pass_fail.sh
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                $<TARGET_FILE:mare> ${source_dir}/${name}.i ${name}_np${np}
                ${source_dir}/${name}.norm.gold ${tolerance}
        WORKING_DIRECTORY ${test_dir}
    )

    # The log and norms are submitted to CDash.
    set_tests_properties(${name}_np${np} PROPERTIES PROCESSORS ${np}
        ATTACHED_FILES "${test_dir}/${name}_np${np}.log;${test_dir}/${name}_np${np}.norm")

endfunction()

# transient heat conduction: weak wall temperature and convection
add_mare_regression_test(cvfemHC 1 1.0e-10)
add_mare_regression_test(cvfemHC 2 1.0e-10)

# the same, with a lumped mass
add_mare_regression_test(cvfemHCLumped 1 1.0e-10)
add_mare_regression_test(cvfemHCLumped 2 1.0e-10)

# Runs mare on tests/integrated/<template>/<template>.i over a mesh series
# (each refining the previous by 2), compares the final Loo, L1 and L2 with
# <name>.norms.gold to a relative tolerance and requires the finest-pair
# orders to reach a minimum (tests/integrated/convergence.sh).
function(add_mare_convergence_test name template np tolerance min_order)

    set(test_dir ${CMAKE_CURRENT_BINARY_DIR}/tests/integrated/${template}/${name}_np${np})
    file(MAKE_DIRECTORY ${test_dir})
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/mesh ${test_dir}/mesh SYMBOLIC)
    file(CREATE_LINK ${CMAKE_CURRENT_SOURCE_DIR}/tests/xml ${test_dir}/xml SYMBOLIC)

    set(source_dir ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/${template})

    add_test(
        NAME ${name}_np${np}
        COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/integrated/convergence.sh
                ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                $<TARGET_FILE:mare> ${source_dir}/${template}.i ${name}
                ${source_dir}/${name}.norms.gold ${tolerance} ${min_order}
                ${ARGN}
        WORKING_DIRECTORY ${test_dir}
    )

    # The logs, one per mesh, and norms are submitted to CDash.
    list(LENGTH ARGN num_meshes)
    if(num_meshes EQUAL 1)
        set(logs ${test_dir}/${name}.log)
    else()
        foreach(k RANGE 1 ${num_meshes})
            list(APPEND logs ${test_dir}/${name}_${k}.log)
        endforeach()
    endif()
    set_tests_properties(${name}_np${np} PROPERTIES PROCESSORS ${np}
        ATTACHED_FILES "${logs};${test_dir}/${name}.norms")

endfunction()

# order of convergence of the steady manufactured solution on a perturbed unit cube (vertices moved by
# up to 0.2 h at N = 8) and its uniform refinements (gen_cube <N> <tet4|tet10> <file> 0.2 1 8)
add_mare_convergence_test(cvfemHCMMSConvTet4 cvfemHCMMSConvergence 4 1.0e-8 1.8
    cube_tet4_8_perturbed cube_tet4_16_perturbed cube_tet4_32_perturbed)
add_mare_convergence_test(cvfemHCMMSConvTet10 cvfemHCMMSConvergence 4 1.0e-8 2.8
    cube_tet10_8_perturbed cube_tet10_16_perturbed cube_tet10_32_perturbed)

# the same with the Galerkin FEM algorithms
add_mare_convergence_test(femHCMMSConvTet4 femHCMMSConvergence 4 1.0e-8 1.8
    cube_tet4_8_perturbed cube_tet4_16_perturbed cube_tet4_32_perturbed)
add_mare_convergence_test(femHCMMSConvTet10 femHCMMSConvergence 4 1.0e-8 2.8
    cube_tet10_8_perturbed cube_tet10_16_perturbed cube_tet10_32_perturbed)

# low-Mach duct, 1x2x10: uniform inflow, open, walls and symmetry planes, 30
# steps; Tet10 with the consistent mass matrix pressure gradient
add_mare_regression_test(cvfemDuctInflowTet4 4 1.0e-10)
add_mare_regression_test(cvfemDuctInflowTet10 4 1.0e-10)

# the same at 100 times the Reynolds number, with the nonlinear stabilization
# operator, 15 steps
add_mare_regression_test(cvfemDuctInflowHighReTet10 4 1.0e-10)

# the duct with the Galerkin FEM algorithms at 10 times the Reynolds number, 30
# steps; Tet4 with lumped mass matrices
add_mare_regression_test(femDuctInflowTet4 4 1.0e-10)
add_mare_regression_test(femDuctInflowTet10 4 1.0e-10)

# the same at 100 times the Reynolds number, with the nonlinear stabilization
# operator, 15 steps
add_mare_regression_test(femDuctInflowHighReTet10 4 1.0e-10)

# low-Mach pipe, uniform inflow to an open boundary, to steady state (100
# steps): error of the developed profile at the outlet
add_mare_convergence_test(cvfemPipeInflowTet4 cvfemPipeInflow 1 1.0e-8 0 3d_tet4_pipe_snapped)
add_mare_convergence_test(cvfemPipeInflowTet4 cvfemPipeInflow 2 1.0e-8 0 3d_tet4_pipe_snapped)

# low-Mach pipe driven by the open pressures, start-up from rest (20 steps),
# against the Poiseuille profile on one mesh: regression only, no order check
add_mare_convergence_test(cvfemPipePressureDropTet4 cvfemPipePressureDrop 1 1.0e-8 0 3d_tet4_pipe_snapped)
add_mare_convergence_test(cvfemPipePressureDropTet4 cvfemPipePressureDrop 2 1.0e-8 0 3d_tet4_pipe_snapped)

# Stokes pipe driven by the open pressures, to steady state (60 steps),
# against the Poiseuille profile on one mesh: no order check
add_mare_convergence_test(cvfemPipePressureDropStokesTet4 cvfemPipePressureDropStokes 1 1.0e-8 0 3d_tet4_pipe_snapped)
add_mare_convergence_test(cvfemPipePressureDropStokesTet4 cvfemPipePressureDropStokes 2 1.0e-8 0 3d_tet4_pipe_snapped)

# Stokes pipe with the exact pressure prescribed and no continuity solve: one
# linear momentum solve against the Poiseuille profile, no order check
add_mare_convergence_test(cvfemPipePrescribedPressureTet4 cvfemPipePrescribedPressure 1 1.0e-8 0 3d_tet4_pipe_snapped)
add_mare_convergence_test(cvfemPipePrescribedPressureTet4 cvfemPipePrescribedPressure 2 1.0e-8 0 3d_tet4_pipe_snapped)
add_mare_convergence_test(cvfemPipePrescribedPressureTet10 cvfemPipePrescribedPressure 1 1.0e-8 0 3d_tet10_pipe_snapped)
add_mare_convergence_test(cvfemPipePrescribedPressureTet10 cvfemPipePrescribedPressure 2 1.0e-8 0 3d_tet10_pipe_snapped)
