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
target_include_directories(test_core PRIVATE ${BRIDGE}/common ${BRIDGE}/core)
target_compile_definitions(test_core PRIVATE AC_LAB_ROOT="${REPO_ROOT}")
target_compile_options(test_core PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)
target_link_libraries(test_core PRIVATE nlohmann_json::nlohmann_json)

add_test(NAME core_unit_tests COMMAND test_core)
