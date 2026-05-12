cmake_minimum_required(VERSION 3.18)

project(transnet)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(BUILD_SHARED_LIBS OFF)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(TORCH_DIR "${CMAKE_SOURCE_DIR}/libtorch")
set(OpenCV_DIR "${CMAKE_SOURCE_DIR}/opencv4120/x64/vc16/lib")
set(CMAKE_PREFIX_PATH "${TORCH_DIR};${OpenCV_DIR}")

find_package(Torch REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(transnet
    src/transnet.cpp
    src/model_data.cpp
)

target_include_directories(transnet PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src)

target_link_libraries(transnet
    ${TORCH_LIBRARIES}
    ${TORCH_DIR}/lib/torch.lib
    ${TORCH_DIR}/lib/torch_cpu.lib
    ${TORCH_DIR}/lib/c10.lib
    ${TORCH_DIR}/lib/XNNPACK.lib
    ${TORCH_DIR}/lib/cpuinfo.lib
    ${TORCH_DIR}/lib/dnnl.lib
    ${TORCH_DIR}/lib/fmt.lib
    ${TORCH_DIR}/lib/kineto.lib
    ${TORCH_DIR}/lib/libittnotify.lib
    ${TORCH_DIR}/lib/libprotobuf-lite.lib
    ${TORCH_DIR}/lib/libprotobuf.lib
    ${TORCH_DIR}/lib/libprotoc.lib
    ${TORCH_DIR}/lib/microkernels-prod.lib
    ${TORCH_DIR}/lib/pthreadpool.lib
    ${TORCH_DIR}/lib/sleef.lib
    ${OpenCV_LIBS}
)

add_library(transnet_dll SHARED)
target_sources(transnet_dll PRIVATE src/transnet_dll.cpp src/model_data.cpp)
target_include_directories(transnet_dll PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src)
target_compile_definitions(transnet_dll PRIVATE TRANSNETDLL_EXPORTS)
target_link_libraries(transnet_dll
    ${TORCH_LIBRARIES}
    ${TORCH_DIR}/lib/torch.lib
    ${TORCH_DIR}/lib/torch_cpu.lib
    ${TORCH_DIR}/lib/c10.lib
    ${TORCH_DIR}/lib/XNNPACK.lib
    ${TORCH_DIR}/lib/cpuinfo.lib
    ${TORCH_DIR}/lib/dnnl.lib
    ${TORCH_DIR}/lib/fmt.lib
    ${TORCH_DIR}/lib/kineto.lib
    ${TORCH_DIR}/lib/libittnotify.lib
    ${TORCH_DIR}/lib/libprotobuf-lite.lib
    ${TORCH_DIR}/lib/libprotobuf.lib
    ${TORCH_DIR}/lib/libprotoc.lib
    ${TORCH_DIR}/lib/microkernels-prod.lib
    ${TORCH_DIR}/lib/pthreadpool.lib
    ${TORCH_DIR}/lib/sleef.lib
    ${OpenCV_LIBS}
)

add_executable(video_splitter src/video_splitter.cpp)
target_include_directories(video_splitter PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(video_splitter ${OpenCV_LIBS})

set_property(TARGET transnet PROPERTY VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")