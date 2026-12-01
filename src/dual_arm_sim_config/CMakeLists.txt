cmake_minimum_required(VERSION 3.22)
project(dual_arm_sim_config)

find_package(ament_cmake REQUIRED)

install(DIRECTORY config description launch DESTINATION share/${PROJECT_NAME}/)
install(PROGRAMS scripts/free_joint_view.py DESTINATION lib/${PROJECT_NAME})

ament_package()
