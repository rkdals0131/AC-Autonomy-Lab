cmake_minimum_required(VERSION 3.25)
project(ac_autonomy LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ac_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(BRIDGE ${REPO_ROOT}/bridge)

add_executable(baseline_driver_node src/baseline_driver_node.cpp)
target_compile_features(baseline_driver_node PRIVATE cxx_std_20)
target_include_directories(baseline_driver_node PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
target_compile_definitions(baseline_driver_node PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS)
target_compile_options(baseline_driver_node PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)
target_link_libraries(baseline_driver_node PRIVATE
  rclcpp::rclcpp
  ${ac_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  nlohmann_json::nlohmann_json
)

install(TARGETS baseline_driver_node DESTINATION lib/${PROJECT_NAME})
ament_package()
