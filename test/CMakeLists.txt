find_package(GTest CONFIG QUIET)
if(NOT GTest_FOUND)
    include(FetchContent)
    set(INSTALL_GTEST OFF CACHE BOOL "Install GoogleTest" FORCE)
    set(gtest_force_shared_crt ON CACHE BOOL "Use shared CRT" FORCE)
    FetchContent_Declare(googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.17.0
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(googletest)
endif()

add_executable(emberfield_tests version_test.cpp Core/DataStructure/Storage/data_structure_test.cpp Backend/Solver/LinearAlgebra/linear_algebra_test.cpp Backend/Solver/Iterative/solver_test.cpp Backend/Solver/Iterative/cg_test.cpp Frontend/IO/Matrix/matrix_market_test.cpp Core/DataStructure/Mesh/mesh_test.cpp Frontend/IO/Mesh/msh_test.cpp Backend/Case/case_test.cpp Frontend/IO/Case/case_io_test.cpp)
target_link_libraries(emberfield_tests PRIVATE EmberField::frontend GTest::gtest_main)
target_sources(emberfield_tests PRIVATE nvtx_profiler_test.cpp)
target_sources(emberfield_tests PRIVATE Backend/Case/temporal_test.cpp)
target_sources(emberfield_tests PRIVATE Frontend/IO/Result/result_test.cpp)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    if(Python3_VERSION VERSION_GREATER_EQUAL "3.10")
        add_test(NAME case-conversion-unit COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/Frontend/IO/Case/test_conversion.py")
        add_test(NAME case-conversion-integration COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/Frontend/IO/Case/test_conversion.py" --executable "$<TARGET_FILE:emberfield_cli>")
    endif()
    if(EMBERFIELD_BUILD_TUI AND UNIX)
        add_test(NAME cli-tui-contract COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/Frontend/IO/Case/test_tui.py" "$<TARGET_FILE:emberfield_cli>"
            "${PROJECT_SOURCE_DIR}/example/cases")
        set_tests_properties(cli-tui-contract PROPERTIES TIMEOUT 120)
    endif()
    add_test(NAME cli-result-contract COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Frontend/IO/Result/validate_cli.py"
        "$<TARGET_FILE:emberfield_cli>" "${PROJECT_SOURCE_DIR}/example/cases")
endif()
target_include_directories(emberfield_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_sources(emberfield_tests PRIVATE Backend/FEM/Element/reference_element_test.cpp Backend/FEM/Space/finite_element_space_test.cpp Backend/Case/temperature_space_test.cpp Backend/FEM/Element/geometry_integration_test.cpp Backend/Thermal/thermal_element_test.cpp Backend/Case/condition_preparation_test.cpp Backend/Thermal/gpu_thermal_test.cpp Backend/Case/gpu_preparation_test.cpp)
target_sources(emberfield_tests PRIVATE Frontend/IO/Case/tui_progress_test.cpp)
target_compile_definitions(emberfield_tests PRIVATE EMBERFIELD_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
include(GoogleTest)
target_sources(emberfield_tests PRIVATE Backend/FEM/Assembly/assembly_test.cpp Backend/Thermal/LinearSystem/system_test.cpp Backend/Case/thermal_assembly_test.cpp)
target_sources(emberfield_tests PRIVATE Backend/Thermal/LinearSystem/candidate_assembly_test.cpp)
target_sources(emberfield_tests PRIVATE Backend/Thermal/LinearSystem/candidate_evaluation_test.cpp)
target_sources(emberfield_tests PRIVATE Backend/Case/picard_test.cpp)
gtest_discover_tests(emberfield_tests NO_PRETTY_VALUES)

add_executable(emberfield_amg_tests Backend/Solver/Preconditioner/amg_native_test.cpp
    Backend/Solver/Preconditioner/multigrid_operations_test.cpp
    Backend/Solver/Preconditioner/amg_move_test.cpp
    Backend/Solver/Preconditioner/NativeAggregationOracle.cu)
target_link_libraries(emberfield_amg_tests PRIVATE EmberField::emberfield GTest::gtest_main)
foreach(cudaInclude IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${cudaInclude}/cccl/cub/cub.cuh")
        target_include_directories(emberfield_amg_tests PRIVATE "${cudaInclude}/cccl")
    endif()
endforeach()
gtest_discover_tests(emberfield_amg_tests NO_PRETTY_VALUES)

target_sources(emberfield_tests PRIVATE Backend/Solver/LinearAlgebra/optimization_test.cpp)
target_sources(emberfield_tests PRIVATE Core/Algorithms/Thermal/enthalpy_test.cpp)
target_sources(emberfield_tests PRIVATE Core/Algorithms/Thermal/material_sampling_test.cpp)
target_sources(emberfield_tests PRIVATE Core/Algorithms/Thermal/material_element_test.cpp)

target_sources(emberfield_tests PRIVATE Backend/Solver/Preconditioner/local_preconditioner_test.cpp)

# This target intentionally has no Frontend dependency.
add_executable(emberfield_backend_tests Backend/Case/session_test.cpp Backend/Expression/scalar_function_test.cpp)
target_link_libraries(emberfield_backend_tests PRIVATE EmberField::emberfield GTest::gtest_main)
target_include_directories(emberfield_backend_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
gtest_discover_tests(emberfield_backend_tests NO_PRETTY_VALUES)
if(Python3_Interpreter_FOUND)
    add_test(NAME architecture-boundaries COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/check_architecture.py")
endif()
