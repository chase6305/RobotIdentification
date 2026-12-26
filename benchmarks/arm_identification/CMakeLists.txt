cmake_minimum_required(VERSION 3.15)
project(arm_identification LANGUAGES CXX)

find_package(Threads REQUIRED)
find_package(robot_identification 0.2.0 REQUIRED)
find_package(robot_identification_pinocchio 0.2.0 REQUIRED)

add_executable(arm_identification fit_arm.cpp forward_validation.cpp observable_parameters.cpp
  payload_fit.cpp physical_arm_fit.cpp raw_preprocessing.cpp)
target_link_libraries(arm_identification PRIVATE robot_identification::pinocchio Threads::Threads)

add_executable(delay_acceptance_test EXCLUDE_FROM_ALL delay_acceptance_test.cpp)
target_link_libraries(delay_acceptance_test PRIVATE robot_identification::robot_identification)

if(robot_identification_pinocchio_VERSION VERSION_GREATER_EQUAL "0.3.0")
  add_executable(arm_feedforward EXCLUDE_FROM_ALL arm_feedforward.cpp)
  target_link_libraries(arm_feedforward PRIVATE robot_identification::pinocchio)
endif()
