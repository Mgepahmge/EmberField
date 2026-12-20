cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75 CACHE STRING "CUDA architectures to build")
endif()

project(EmberField VERSION 0.1.0 DESCRIPTION "CUDA finite element heat conduction solver" LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(MSVC)
    # Keep Ninja dependency parsing independent of the Windows display language/codepage.
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "Note: including file: ")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CMAKE_COMMAND};-P;${CMAKE_CURRENT_SOURCE_DIR}/cmake/RunMsvc.cmake;--")
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--no_multibyte_chars>")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
find_package(CUDAToolkit 12.0 REQUIRED)
option(EMBERFIELD_BUILD_EXAMPLES "Build EmberField examples" ON)
option(EMBERFIELD_ENABLE_NVTX "Enable NVTX profiling ranges" OFF)

add_library(emberfield_core STATIC
    src/Core/DataStructure/Storage/Memory.cu
    src/Core/DataStructure/Mesh/Mesh.cu
    src/Core/DataStructure/Case/Diagnostics.cu
    src/Core/Algorithms/Mesh/Region.cu
    src/Core/Algorithms/Mesh/FacetTopology.cu
    src/Core/Algorithms/FEM/ReferenceElement.cu
    src/Core/DataStructure/FEM/EvaluationError.cu
    src/Core/DataStructure/FEM/Quadrature.cu
    src/Core/Operators/Vector/Iteration.cu
    src/Core/Algorithms/Thermal/ScalarField.cu
    src/Core/Algorithms/Thermal/Enthalpy.cu
    src/Core/Operators/Thermal/Enthalpy.cu
    src/Core/Algorithms/Thermal/MaterialSampling.cu
    src/Core/Operators/Thermal/MaterialSampling.cu
    src/Core/Algorithms/Expression/Compile.cu
    src/Core/Operators/Expression/Evaluate.cu
    src/Core/DataStructure/Field/Snapshot.cu
    src/Core/DataStructure/Case/Definition.cu
    src/Core/DataStructure/Case/OutputOptions.cu
    src/Core/Operators/Assembly/Scatter.cu
    src/Core/Operators/Sparse/System.cu
    src/Core/Operators/Sparse/Checks.cu
    src/Core/Operators/Sparse/LocalBlock.cu
    src/Core/Operators/Sparse/Fsai.cu
    src/Core/Operators/Sparse/Chebyshev.cu
    src/Core/Operators/Assembly/ThermalElement.cu
    src/Core/Operators/Reduction/ThermalFields.cu
    src/Core/Operators/Sparse/Aggregation.cu
    src/Core/Operators/Reduction/Primitives.cu
    src/Core/Algorithms/Thermal/ElementIntegration.cu
    src/Core/Algorithms/Thermal/BatchIntegration.cu
    src/Core/Operators/Sparse/StorageValidation.cu
    src/Core/Operators/Sparse/CsrFactory.cu
    src/Core/Algorithms/FEM/SymbolicAssembly.cu
    src/Core/Algorithms/FEM/Scatter.cu
    src/Core/Algorithms/FEM/Integration.cu
    src/Core/Algorithms/FEM/Geometry.cu
    src/Core/Algorithms/FEM/SimplexLocation.cu
    src/Core/Algorithms/Solver/Aggregation.cu
    src/Core/Algorithms/Solver/AmgHierarchy.cu
    src/Core/Algorithms/Thermal/TimeAdvance.cu
    src/Core/Algorithms/Thermal/SystemAssembly.cu
    src/Core/Algorithms/Thermal/CandidateResidual.cu
    src/Core/Algorithms/Thermal/CandidateEvaluation.cu
    src/Core/Algorithms/Thermal/Picard.cu
    src/Core/Algorithms/Thermal/Postprocess.cu
    src/Core/Algorithms/Thermal/Balances.cu
    src/Core/DataStructure/FEM/ReferenceElement.cu
)
add_library(emberfield STATIC
    src/Backend/version.cu
    src/Backend/Expression/ScalarFunction.cu
    src/Backend/Case/Validation.cu
    src/Backend/Case/Region.cu
    src/Backend/Case/Binding.cu
    src/Backend/FEM/Space/Space.cu
    src/Backend/Case/TemperatureSpace.cu
    src/Backend/FEM/Element/Geometry.cu
    src/Backend/FEM/Element/Integration.cu
    src/Backend/Thermal/ElementOperations.cu
    src/Backend/Case/Conditions.cu
    src/Backend/Case/Preparation.cu
    src/Backend/Thermal/GpuElementOperations.cu
    src/Backend/Case/GpuPreparation.cu
    src/Backend/Case/Temporal.cu
    src/Backend/Thermal/PostprocessOperations.cu
    src/Backend/Case/Postprocess.cu
    src/Backend/FEM/Assembly/Plan.cu
    src/Backend/FEM/Assembly/Operations.cu
    src/Backend/Thermal/LinearSystem/Operations.cu
    src/Backend/Thermal/LinearSystem/CandidateAssembly.cu
    src/Backend/Thermal/LinearSystem/CandidateEvaluation.cu
    src/Backend/Case/Picard.cu
    src/Backend/Case/Assembly.cu
    src/Backend/Case/System.cu
    src/Backend/Case/SolveSession.cu
    src/Backend/Case/Session.cu
    src/Backend/Mesh/FacetTopology.cu
    src/Backend/FEM/Element/ReferenceElement.cu
)
add_library(emberfield_frontend STATIC
    src/Frontend/IO/Matrix/MatrixMarket.cu
    src/Frontend/IO/Mesh/Msh.cu
    src/Frontend/IO/Case/Case.cu
    src/Frontend/IO/Result/Vtu.cu
    src/Frontend/IO/Result/Pvd.cu
    src/Frontend/CLI/Console.cu
    src/Frontend/IO/Case/Write.cu
    src/Frontend/CLI/CommandLine.cu
    src/Frontend/IO/Result/Archive.cu
    src/Frontend/Run.cu
    src/Frontend/IO/Case/Document.cu
    src/Frontend/IO/Result/Metadata.cu
)
add_library(EmberField::core ALIAS emberfield_core)
add_library(EmberField::frontend ALIAS emberfield_frontend)
set_target_properties(emberfield_core PROPERTIES EXPORT_NAME core)
set_target_properties(emberfield_frontend PROPERTIES EXPORT_NAME frontend)
target_link_libraries(emberfield PUBLIC EmberField::core)
target_link_libraries(emberfield_frontend PUBLIC EmberField::emberfield)

add_library(EmberField::emberfield ALIAS emberfield)
target_include_directories(emberfield_frontend SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third-party/picojson")
target_include_directories(emberfield_core SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third-party/PEGTL/include")
target_include_directories(emberfield_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(emberfield_core PUBLIC cxx_std_20 cuda_std_20)
# Public headers contain UTF-8 documentation and CUDA templates. Installed consumers
# need the same parser settings on Windows, independently of their local codepage.
if(MSVC)
    target_compile_definitions(emberfield_core INTERFACE
        $<INSTALL_INTERFACE:NOMINMAX> $<INSTALL_INTERFACE:WIN32_LEAN_AND_MEAN>)
    target_compile_options(emberfield_core INTERFACE
        "$<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:/utf-8>>"
        "$<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>>"
        "$<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--no_multibyte_chars>>")
endif()

target_link_libraries(emberfield_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cusparse)
if(EMBERFIELD_ENABLE_NVTX)
    set(emberfieldHasNvtx FALSE)
    foreach(cudaInclude IN LISTS CUDAToolkit_INCLUDE_DIRS)
        if(EXISTS "${cudaInclude}/nvtx3/nvToolsExt.h")
            set(emberfieldHasNvtx TRUE)
        endif()
    endforeach()
    if(NOT emberfieldHasNvtx)
        message(FATAL_ERROR "EMBERFIELD_ENABLE_NVTX requires nvtx3/nvToolsExt.h in the CUDA Toolkit include directory")
    endif()
    target_compile_definitions(emberfield_core PUBLIC EMBERFIELD_ENABLE_NVTX)
    if(CMAKE_DL_LIBS)
        target_link_libraries(emberfield_core PUBLIC ${CMAKE_DL_LIBS})
    endif()
endif()
foreach(cudaInclude IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${cudaInclude}/cccl/cub/cub.cuh")
        target_include_directories(emberfield_core PRIVATE "${cudaInclude}/cccl")
    endif()
endforeach()
set_target_properties(emberfield_core emberfield emberfield_frontend PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(WIN32)
    set(emberfieldTuiDefault OFF)
else()
    set(emberfieldTuiDefault ON)
endif()
option(EMBERFIELD_BUILD_TUI "Build interactive terminal UI" ${emberfieldTuiDefault})
if(WIN32 AND EMBERFIELD_BUILD_TUI)
    message(FATAL_ERROR "The terminal backend currently requires POSIX. Configure Windows with EMBERFIELD_BUILD_TUI=OFF.")
endif()
add_executable(emberfield_cli src/Frontend/CLI/Main.cu src/Frontend/TUI/Tui.cu)
if(EMBERFIELD_BUILD_TUI)
    set(FTXUI_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(FTXUI_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(FTXUI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(FTXUI_BUILD_TESTS_FUZZER OFF CACHE BOOL "" FORCE)
    set(FTXUI_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(third-party/ftxui EXCLUDE_FROM_ALL)
    target_link_libraries(emberfield_cli PRIVATE ftxui::component)
    target_compile_definitions(emberfield_cli PRIVATE EMBERFIELD_BUILD_TUI)
    install(FILES third-party/ftxui/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField/ftxui)
endif()
target_include_directories(emberfield_cli SYSTEM PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third-party/CLI11")
target_link_libraries(emberfield_cli PRIVATE EmberField::frontend)
set_target_properties(emberfield_cli PROPERTIES OUTPUT_NAME emberfield)

if(EMBERFIELD_BUILD_EXAMPLES)
    add_subdirectory(example)
endif()
if(BUILD_TESTING)
    add_subdirectory(test)
endif()

find_package(Doxygen QUIET)
find_program(EMBERFIELD_CLANG_FORMAT NAMES clang-format clang-format-23 clang-format-22 clang-format-21 clang-format-20 clang-format-19 clang-format-18 clang-format-17 clang-format-16 clang-format-15)
if(EMBERFIELD_CLANG_FORMAT)
    add_custom_target(format
        COMMAND ${CMAKE_COMMAND} -E env "CLANG_FORMAT=${EMBERFIELD_CLANG_FORMAT}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/format.sh" --write
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Formatting EmberField sources" VERBATIM)
    add_custom_target(format-check
        COMMAND ${CMAKE_COMMAND} -E env "CLANG_FORMAT=${EMBERFIELD_CLANG_FORMAT}"
            bash "${CMAKE_CURRENT_SOURCE_DIR}/scripts/format.sh" --check
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Checking EmberField source formatting" VERBATIM)
endif()
if(DOXYGEN_FOUND)
    add_custom_target(docs
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/build/docs"
        COMMAND Doxygen::doxygen "${CMAKE_CURRENT_SOURCE_DIR}/docs/Doxyfile"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        COMMENT "Building EmberField documentation" VERBATIM)
endif()

install(TARGETS emberfield_core emberfield emberfield_frontend emberfield_cli EXPORT EmberFieldTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.cuh")
install(DIRECTORY example/cases/ DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/examples/cases)
install(FILES LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField)
install(FILES limits.json DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField)
install(PROGRAMS scripts/convert_case.py DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/scripts)
install(DIRECTORY scripts/caseconvert DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/scripts
    FILES_MATCHING PATTERN "*.py" PATTERN "__pycache__" EXCLUDE)
install(FILES third-party/picojson/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField/picojson)
install(FILES third-party/PEGTL/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField/PEGTL)
install(FILES third-party/CLI11/LICENSE DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField/CLI11)
install(FILES third-party/CLI11/CLI11.hpp DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/third-party/CLI11)
install(FILES third-party/picojson/picojson.h DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/third-party/picojson)
install(FILES third-party/README.md DESTINATION ${CMAKE_INSTALL_DATADIR}/EmberField/third-party)
install(FILES third-party/NVTXProfiler/LICENSE third-party/NVTXProfiler/NOTICE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/EmberField/NVTXProfiler)
install(EXPORT EmberFieldTargets NAMESPACE EmberField:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EmberField)
configure_package_config_file(cmake/EmberFieldConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/EmberFieldConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EmberField)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/EmberFieldConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/EmberFieldConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/EmberFieldConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/EmberField)
