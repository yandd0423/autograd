cmake_minimum_required(VERSION 3.28)
project(autograd)

set(CMAKE_CXX_STANDARD 23)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/v1)

add_subdirectory(v0)
add_subdirectory(v1)

add_subdirectory(example)