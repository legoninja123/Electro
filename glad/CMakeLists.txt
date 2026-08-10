add_library(glad STATIC
    src/gl.c
        include/glad/gl.h
)

target_include_directories(glad PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(glad PUBLIC OpenGL::GL)
