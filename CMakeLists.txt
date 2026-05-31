cmake_minimum_required(VERSION 3.18)

project(transnet_projects)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(BUILD_SHARED_LIBS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(TORCH_DIR "${CMAKE_SOURCE_DIR}/libtorch")
set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/opencv4120/x64/vc16/lib")
set(CMAKE_PREFIX_PATH "${TORCH_DIR};${OpenCV_DIR}")

find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)

add_subdirectory(src/TransNet)
add_subdirectory(src/TransNet-embedding)
add_subdirectory(src/TransNetDLL)
add_subdirectory(src/TransNetDLL-embedding)
add_subdirectory(src/video_splitter)

# Test program for DLL
add_executable(test_dll test/test_dll.cpp)
target_link_libraries(test_dll)
