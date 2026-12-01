cmake_minimum_required(VERSION 3.22)
project(moveit_check CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(moveit_core REQUIRED)
find_package(srdfdom REQUIRED)
find_package(urdfdom REQUIRED)

add_executable(moveit_check main.cpp)
target_link_libraries(moveit_check PRIVATE
  moveit_core::moveit_planning_scene
  moveit_core::moveit_robot_model
  moveit_core::moveit_collision_detection
  srdfdom::srdfdom
  urdfdom::urdfdom_model
)
