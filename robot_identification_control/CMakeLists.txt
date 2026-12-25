cmake_minimum_required(VERSION 3.15)
project(robot_identification_control VERSION 0.1.0 LANGUAGES CXX)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(robot_identification_pinocchio 0.3.0 REQUIRED)

add_executable(gravity_observer src/gravity_observer.cpp)
target_compile_features(gravity_observer PRIVATE cxx_std_17)
ament_target_dependencies(gravity_observer rclcpp sensor_msgs std_msgs)
target_link_libraries(gravity_observer robot_identification::pinocchio)
install(TARGETS gravity_observer DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  enable_testing()
  add_test(NAME gravity_observer_smoke
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/observer_smoke.py"
      "$<TARGET_FILE:gravity_observer>")
  set_tests_properties(gravity_observer_smoke PROPERTIES TIMEOUT 40)
endif()
install(FILES README.md ../LICENSE DESTINATION share/${PROJECT_NAME})
ament_package()
