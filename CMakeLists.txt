cmake_minimum_required(VERSION 3.28)
project(autograd)

set(CMAKE_CXX_STANDARD 23)

add_subdirectory(v0)
add_subdirectory(v1)

include_directories(v1)
add_subdirectory(example)