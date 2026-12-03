cmake_minimum_required(VERSION 3.25)
project(ac_relay LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ac_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(rosgraph_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(BRIDGE ${REPO_ROOT}/bridge)

add_library(ac_core_lib STATIC
  ${BRIDGE}/core/track_loader.cpp
  ${BRIDGE}/core/sensor_synthesizer.cpp
  ${BRIDGE}/core/depth_lidar.cpp
)
target_compile_features(ac_core_lib PUBLIC cxx_std_20)
target_include_directories(ac_core_lib PUBLIC ${BRIDGE}/common ${BRIDGE}/core)
target_link_libraries(ac_core_lib PUBLIC nlohmann_json::nlohmann_json)
target_compile_options(ac_core_lib PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)

add_executable(ac_relay
  ${BRIDGE}/windows/ac_relay_node.cpp
  ${BRIDGE}/windows/gpu_texture_reader.cpp
)
target_compile_features(ac_relay PRIVATE cxx_std_20)
target_include_directories(ac_relay PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
target_compile_definitions(ac_relay PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS)
target_compile_options(ac_relay PRIVATE /W4 /EHsc /utf-8 /permissive- /bigobj /external:anglebrackets /external:W0)
target_link_libraries(ac_relay PRIVATE
  ac_core_lib
  rclcpp::rclcpp
  ${ac_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${nav_msgs_TARGETS}
  ${tf2_msgs_TARGETS}
  ${rosgraph_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  ${visualization_msgs_TARGETS}
  nlohmann_json::nlohmann_json
  d3d11 dxgi windowscodecs ole32 winmm
)

add_executable(mock_ac
  ${REPO_ROOT}/apps/mock_ac/mock_ac.cpp
)
target_compile_features(mock_ac PRIVATE cxx_std_20)
target_include_directories(mock_ac PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
target_compile_definitions(mock_ac PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS)
target_compile_options(mock_ac PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)
target_link_libraries(mock_ac PRIVATE ac_core_lib)

install(TARGETS ac_relay mock_ac DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(ros_relay_e2e_test test/ros_relay_e2e_test.cpp
    TIMEOUT 120
    ENV ROS_DOMAIN_ID=72 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST AC_AUTONOMY_SHM_NAMESPACE=e2e72)
  target_compile_features(ros_relay_e2e_test PRIVATE cxx_std_20)
  target_include_directories(ros_relay_e2e_test PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
  target_compile_definitions(ros_relay_e2e_test PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS
    AC_LAB_ROOT="${REPO_ROOT}"
    AC_INSTALL_LIB="${CMAKE_INSTALL_PREFIX}/lib")
  target_compile_options(ros_relay_e2e_test PRIVATE /W4 /EHsc /utf-8 /permissive- /bigobj /external:anglebrackets /external:W0)
  target_link_libraries(ros_relay_e2e_test
    ac_core_lib
    rclcpp::rclcpp
    ${ac_msgs_TARGETS}
    ${std_msgs_TARGETS}
    ${sensor_msgs_TARGETS}
    ${geometry_msgs_TARGETS}
    ${nav_msgs_TARGETS}
    ${tf2_msgs_TARGETS}
    ${rosgraph_msgs_TARGETS}
    nlohmann_json::nlohmann_json
  )
endif()

ament_package()
