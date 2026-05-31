add_library(TransNetDLL SHARED
    transnet_dll.cpp
)

target_include_directories(TransNetDLL PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(TransNetDLL PRIVATE TRANSNETDLL_EXPORTS)

target_link_libraries(TransNetDLL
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