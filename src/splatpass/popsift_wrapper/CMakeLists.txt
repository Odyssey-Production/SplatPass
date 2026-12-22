cmake_minimum_required(VERSION 3.24)
project(popsiftwrap LANGUAGES CXX CUDA)

# Everything goes into one library, so that only one file has to be found and loaded.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(PopSift_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
add_subdirectory("${POPSIFT_SOURCE}" popsift)

add_library(popsiftwrap SHARED wrap.cpp)
target_link_libraries(popsiftwrap PRIVATE popsift)
