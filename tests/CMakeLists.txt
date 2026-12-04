cmake_minimum_required(VERSION 3.25)
project(ac_portable_tests LANGUAGES CXX)

enable_testing()
find_package(nlohmann_json REQUIRED)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(BRIDGE ${REPO_ROOT}/bridge)

add_executable(test_core
  test_core.cpp
  ${BRIDGE}/core/track_loader.cpp
  ${BRIDGE}/core/sensor_synthesizer.cpp
  ${BRIDGE}/core/depth_lidar.cpp
)
target_compile_features(test_core PRIVATE cxx_std_20)
# bridge/windows: sim_cmd_shm.hpp (the sim-command seqlock helpers; header-only, no Windows API)
target_include_directories(test_core PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
target_compile_definitions(test_core PRIVATE AC_LAB_ROOT="${REPO_ROOT}")
target_compile_options(test_core PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)
target_link_libraries(test_core PRIVATE nlohmann_json::nlohmann_json)

add_test(NAME core_unit_tests COMMAND test_core)

add_executable(test_experiments
  test_experiments.cpp
  ${BRIDGE}/core/experiment_plan.cpp
  ${BRIDGE}/core/maneuvers.cpp
  ${BRIDGE}/core/experiment_engine.cpp
  ${BRIDGE}/core/track_loader.cpp
)
target_compile_features(test_experiments PRIVATE cxx_std_20)
target_include_directories(test_experiments PRIVATE ${BRIDGE}/common ${BRIDGE}/core)
target_compile_definitions(test_experiments PRIVATE AC_LAB_ROOT="${REPO_ROOT}")
target_compile_options(test_experiments PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)
target_link_libraries(test_experiments PRIVATE nlohmann_json::nlohmann_json)

add_test(NAME experiment_core_tests COMMAND test_experiments)
