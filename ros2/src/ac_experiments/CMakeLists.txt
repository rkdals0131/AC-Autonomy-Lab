cmake_minimum_required(VERSION 3.25)
project(ac_experiments LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(ac_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nlohmann_json REQUIRED)

set(REPO_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(BRIDGE ${REPO_ROOT}/bridge)

# rclcpp-free experiment core (also built by tests/CMakeLists.txt for the portable tests)
add_library(ac_experiment_core STATIC
  ${BRIDGE}/core/experiment_plan.cpp
  ${BRIDGE}/core/maneuvers.cpp
  ${BRIDGE}/core/experiment_engine.cpp
)
target_compile_features(ac_experiment_core PUBLIC cxx_std_20)
target_include_directories(ac_experiment_core PUBLIC ${BRIDGE}/common ${BRIDGE}/core)
target_link_libraries(ac_experiment_core PUBLIC nlohmann_json::nlohmann_json)
target_compile_options(ac_experiment_core PRIVATE /W4 /EHsc /utf-8 /permissive- /external:anglebrackets /external:W0)

add_executable(experiment_runner src/experiment_runner_node.cpp)
target_compile_features(experiment_runner PRIVATE cxx_std_20)
target_include_directories(experiment_runner PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
target_compile_definitions(experiment_runner PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS)
target_compile_options(experiment_runner PRIVATE /W4 /EHsc /utf-8 /permissive- /bigobj /external:anglebrackets /external:W0)
target_link_libraries(experiment_runner PRIVATE
  ac_experiment_core
  rclcpp::rclcpp
  ${ac_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${std_srvs_TARGETS}
  ${nav_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  nlohmann_json::nlohmann_json
)

install(TARGETS experiment_runner DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  # mock_ac + ac_relay + experiment_runner on an isolated ROS domain AND an isolated shared-memory
  # namespace, so the test can never touch a running game.
  ament_add_gtest(experiment_runner_e2e_test test/experiment_runner_e2e_test.cpp
    TIMEOUT 300
    ENV ROS_DOMAIN_ID=73 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST AC_AUTONOMY_SHM_NAMESPACE=e2e73)
  target_compile_features(experiment_runner_e2e_test PRIVATE cxx_std_20)
  target_include_directories(experiment_runner_e2e_test PRIVATE ${BRIDGE}/common ${BRIDGE}/core ${BRIDGE}/windows)
  target_compile_definitions(experiment_runner_e2e_test PRIVATE
    WIN32_LEAN_AND_MEAN NOMINMAX _WIN32_WINNT=0x0A00 _CRT_SECURE_NO_WARNINGS
    AC_LAB_ROOT="${REPO_ROOT}"
    AC_INSTALL_LIB="${CMAKE_INSTALL_PREFIX}/lib")
  target_compile_options(experiment_runner_e2e_test PRIVATE /W4 /EHsc /utf-8 /permissive- /bigobj /external:anglebrackets /external:W0)
  target_link_libraries(experiment_runner_e2e_test
    rclcpp::rclcpp
    ${ac_msgs_TARGETS}
    ${std_msgs_TARGETS}
    ${std_srvs_TARGETS}
    nlohmann_json::nlohmann_json
  )

  # Supervisor smoke test in mock mode (mock_ac + relay + runner + recorder under the supervisor).
  find_package(ament_cmake_test REQUIRED)
  ament_add_test(supervisor_mock_smoke_test
    COMMAND python ${REPO_ROOT}/apps/supervisor/supervisor.py --mock --smoke-test
            --plan ${CMAKE_CURRENT_SOURCE_DIR}/test/e2e_tiny_plan.json
            --output-root ${CMAKE_CURRENT_BINARY_DIR}/supervisor_smoke
    TIMEOUT 300
    GENERATE_RESULT_FOR_RETURN_CODE_ZERO
    SKIP_RETURN_CODE 77  # the supervisor exits 77 when the (not redistributed) track data is missing
    WORKING_DIRECTORY ${REPO_ROOT}
    ENV ROS_DOMAIN_ID=74 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST AC_AUTONOMY_SHM_NAMESPACE=e2e74)
endif()

ament_package()
