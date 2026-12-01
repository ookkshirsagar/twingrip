cmake_minimum_required(VERSION 3.22)
project(dual_arm_base_config)

find_package(ament_cmake REQUIRED)

# Install configuration files
install(DIRECTORY config launch objectives waypoints DESTINATION share/${PROJECT_NAME}/)

ament_package()
