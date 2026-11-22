cmake_minimum_required(VERSION 3.25)
project(blender_rt LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

find_package(Vulkan REQUIRED COMPONENTS glslangValidator)

# ---------------------------------------------------------------- dependencies
include(FetchContent)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)

FetchContent_Declare(glfw
  URL https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_Declare(meshoptimizer
  URL https://github.com/zeux/meshoptimizer/archive/refs/tags/v0.22.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
# Header-only libraries: SOURCE_SUBDIR points at a folder without CMakeLists so
# nothing is added as a subproject, we only use the include directories.
FetchContent_Declare(vma
  URL https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/v3.1.0.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_Declare(glm
  URL https://github.com/g-truc/glm/archive/refs/tags/1.0.1.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_MakeAvailable(glfw meshoptimizer vma glm)

# ---------------------------------------------------------------- shaders
set(SHADER_SRC ${CMAKE_SOURCE_DIR}/shaders)
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
set(SHADERS meshlet.task meshlet.mesh shade.frag taa.comp fullscreen.vert tonemap.frag)
set(SPV_FILES "")
foreach(s ${SHADERS})
  add_custom_command(
    OUTPUT ${SHADER_OUT}/${s}.spv
    COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 -I${SHADER_SRC}
            ${SHADER_SRC}/${s} -o ${SHADER_OUT}/${s}.spv
    DEPENDS ${SHADER_SRC}/${s} ${SHADER_SRC}/common.glsl
    COMMENT "Compiling shader ${s}"
    VERBATIM)
  list(APPEND SPV_FILES ${SHADER_OUT}/${s}.spv)
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

# ---------------------------------------------------------------- executable
add_executable(blender_rt
  src/main.cpp
  src/vk_context.cpp
  src/renderer.cpp
  src/scene.cpp
  src/test_scene.cpp
  src/bridge.cpp
  src/vma_impl.cpp)
target_include_directories(blender_rt PRIVATE src ${vma_SOURCE_DIR}/include ${glm_SOURCE_DIR})
target_link_libraries(blender_rt PRIVATE Vulkan::Vulkan glfw meshoptimizer ws2_32)
target_compile_definitions(blender_rt PRIVATE
  GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS GLM_ENABLE_EXPERIMENTAL
  NOMINMAX WIN32_LEAN_AND_MEAN)
if(MINGW)
  target_link_options(blender_rt PRIVATE -static)
endif()
add_dependencies(blender_rt shaders)
