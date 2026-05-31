add_library(TransNetDLL-embedding SHARED
    transnet_dll.cpp
    model_data.cpp
)

target_include_directories(TransNetDLL-embedding PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_compile_definitions(TransNetDLL-embedding PRIVATE TRANSNETDLL_EXPORTS)

target_link_libraries(TransNetDLL-embedding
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