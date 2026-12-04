cmake_minimum_required(VERSION 3.16)
project(ac_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/VehicleState.msg"
  "msg/WheelState.msg"
  "msg/DriveCommand.msg"
  "msg/DriveState.msg"
  "msg/Cone.msg"
  "msg/ConeArray.msg"
  "msg/SimCommandResult.msg"
  "msg/ExperimentEvent.msg"
  "msg/SkidpadGeometry.msg"
  "msg/AccelGeometry.msg"
  "msg/CourseEstimate.msg"
  "msg/CourseCommand.msg"
  "msg/AsState.msg"
  "msg/AsCarSignals.msg"
  "msg/DriveDebug.msg"
  "srv/DriveControl.srv"
  "srv/SimCommand.srv"
  "srv/SelectMission.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
