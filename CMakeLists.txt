cmake_minimum_required(VERSION 3.20)
project(Electro VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# --- GLFW -------------------------------------------------------------------
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
# Wayland needs wayland-scanner and protocol headers at build time; X11 works
# everywhere through XWayland, so it is the default backend on Linux.
option(ELECTRO_GLFW_WAYLAND "Build GLFW with the Wayland backend" OFF)
if(UNIX AND NOT APPLE)
    set(GLFW_BUILD_WAYLAND ${ELECTRO_GLFW_WAYLAND} CACHE BOOL "" FORCE)
    set(GLFW_BUILD_X11 ON CACHE BOOL "" FORCE)
endif()
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW ON)

# --- Dear ImGui (docking branch, for dockspaces) ----------------------------
FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.5-docking
    GIT_SHALLOW ON)

# --- imgui-node-editor ------------------------------------------------------
FetchContent_Declare(imgui_node_editor
    GIT_REPOSITORY https://github.com/thedmd/imgui-node-editor.git
    # Pinned past the 0.9.3 release: that tag does not build against Dear ImGui 1.9x.
    GIT_TAG 021aa0ea4da13fed864bafb2a92d4c5205076866)

# --- nlohmann/json ----------------------------------------------------------
set(JSON_BuildTests OFF CACHE INTERNAL "")
FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW ON)

FetchContent_MakeAvailable(glfw nlohmann_json)
FetchContent_MakeAvailable(imgui imgui_node_editor)

find_package(OpenGL REQUIRED)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/misc/cpp/imgui_stdlib.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp)
target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    ${imgui_SOURCE_DIR}/misc/cpp)
target_link_libraries(imgui PUBLIC glfw OpenGL::GL)

add_library(imgui_node_editor STATIC
    ${imgui_node_editor_SOURCE_DIR}/imgui_node_editor.cpp
    ${imgui_node_editor_SOURCE_DIR}/imgui_node_editor_api.cpp
    ${imgui_node_editor_SOURCE_DIR}/imgui_canvas.cpp
    ${imgui_node_editor_SOURCE_DIR}/crude_json.cpp)
target_include_directories(imgui_node_editor PUBLIC ${imgui_node_editor_SOURCE_DIR})
target_link_libraries(imgui_node_editor PUBLIC imgui)

add_executable(Electro
    src/main.cpp
    src/app/Application.cpp
    src/core/Boards.cpp
    src/core/Graph.cpp
    src/core/NodeCatalog.cpp
    src/core/CodeGen.cpp
    src/platform/Process.cpp
    src/platform/Serial.cpp
    src/services/BoardDetector.cpp
    src/services/SerialMonitor.cpp
    src/services/Toolchain.cpp
    src/ui/Theme.cpp
    src/ui/NodeEditorPanel.cpp
    src/ui/InspectorPanel.cpp
    src/ui/BoardPanel.cpp
    src/ui/SerialMonitorPanel.cpp
    src/ui/CodePanel.cpp)

target_include_directories(Electro PRIVATE src)
target_link_libraries(Electro PRIVATE imgui imgui_node_editor nlohmann_json::nlohmann_json)

if(WIN32)
    target_link_libraries(Electro PRIVATE setupapi)
    target_compile_definitions(Electro PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    set_target_properties(Electro PROPERTIES WIN32_EXECUTABLE $<CONFIG:Release>)
else()
    find_package(Threads REQUIRED)
    target_link_libraries(Electro PRIVATE Threads::Threads)
endif()

if(MSVC)
    target_compile_options(Electro PRIVATE /W4 /utf-8)
else()
    target_compile_options(Electro PRIVATE -Wall -Wextra)
endif()
