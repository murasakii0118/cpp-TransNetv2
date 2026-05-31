add_executable(video_splitter
    main.cpp
)

target_include_directories(video_splitter PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(video_splitter
    ${OpenCV_LIBS}
)