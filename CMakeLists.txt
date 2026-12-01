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
  URL https://github.com/zeux/meshoptimizer/archive/refs/tags/v1.3.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
# Header-only libraries: SOURCE_SUBDIR points at a folder without CMakeLists so
# nothing is added as a subproject, we only use the include directories.
FetchContent_Declare(vma
  URL https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator/archive/refs/tags/v3.1.0.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_Declare(glm
  URL https://github.com/g-truc/glm/archive/refs/tags/1.0.1.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_Declare(imgui
  URL https://github.com/ocornut/imgui/archive/refs/tags/v1.92.8-docking.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_Declare(nlohmann_json
  URL https://github.com/nlohmann/json/archive/refs/tags/v3.11.3.tar.gz
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE SOURCE_SUBDIR _header_only)
FetchContent_MakeAvailable(glfw meshoptimizer vma glm imgui nlohmann_json)

add_library(imgui STATIC
  ${imgui_SOURCE_DIR}/imgui.cpp
  ${imgui_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_SOURCE_DIR}/imgui_widgets.cpp
  ${imgui_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
  ${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp)
target_include_directories(imgui PUBLIC ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw Vulkan::Vulkan)

# ---------------------------------------------------------------- shaders
set(SHADER_SRC ${CMAKE_SOURCE_DIR}/shaders)
set(SHADER_OUT ${CMAKE_BINARY_DIR}/shaders)
file(MAKE_DIRECTORY ${SHADER_OUT})
# "source|output|extra defines"
set(SHADERS
  "meshlet.task|meshlet.task.spv|"
  "meshlet.mesh|meshlet.mesh.spv|"
  "meshlet.mesh|meshlet_shadow.mesh.spv|-DSHADOW_PASS"
  "meshlet.mesh|meshlet_shadowmask.mesh.spv|-DSHADOW_MASK"
  "shadow_mask.frag|shadow_mask.frag.spv|"
  "gbuffer.frag|gbuffer.frag.spv|"
  "lighting.comp|lighting.comp.spv|"
    "gi_diffuse.comp|gi_diffuse.comp.spv|"
    "scene_pyramid.comp|scene_pyramid.comp.spv|"
    "trans_back.frag|trans_back.frag.spv|"
    "glass.frag|glass.frag.spv|"
  "ao.comp|ao.comp.spv|"
  "ao_blur.comp|ao_blur.comp.spv|"
  "sky.comp|sky.comp.spv|"
  "prefilter.comp|prefilter.comp.spv|"
  "irradiance.comp|irradiance.comp.spv|"
  "taa.comp|taa.comp.spv|"
  "bloom_down.comp|bloom_down.comp.spv|"
  "bloom_up.comp|bloom_up.comp.spv|"
  "fullscreen.vert|fullscreen.vert.spv|"
  "tonemap.frag|tonemap.frag.spv|"
  "hzb.comp|hzb.comp.spv|"
  "voxelize.frag|voxelize.frag.spv|"
  "voxel_inject.comp|voxel_inject.comp.spv|"
  "voxel_mip.comp|voxel_mip.comp.spv|"
  "refl_trace.comp|refl_trace.comp.spv|"
  "sgi_trace.comp|sgi_trace.comp.spv|"
  "sgi_filter.comp|sgi_filter.comp.spv|"
  "refl_resolve.comp|refl_resolve.comp.spv|"
  "brdf_lut.comp|brdf_lut.comp.spv|"
  "fog_inject.comp|fog_inject.comp.spv|"
  "fog_integrate.comp|fog_integrate.comp.spv|"
  "exposure_histogram.comp|exposure_histogram.comp.spv|"
  "exposure_adapt.comp|exposure_adapt.comp.spv|"
  "dof.comp|dof.comp.spv|"
  "motion_blur.comp|motion_blur.comp.spv|")
set(SPV_FILES "")
foreach(entry ${SHADERS})
  string(REPLACE "|" ";" parts "${entry}")
  list(GET parts 0 src)
  list(GET parts 1 out)
  list(LENGTH parts n)
  set(defs "")
  if(n GREATER 2)
    list(GET parts 2 defs)
  endif()
  add_custom_command(
    OUTPUT ${SHADER_OUT}/${out}
    COMMAND Vulkan::glslangValidator -V --target-env vulkan1.3 -I${SHADER_SRC} ${defs}
            ${SHADER_SRC}/${src} -o ${SHADER_OUT}/${out}
    DEPENDS ${SHADER_SRC}/${src} ${SHADER_SRC}/common.glsl ${SHADER_SRC}/sky.glsl ${SHADER_SRC}/lights.glsl ${SHADER_SRC}/post.glsl ${SHADER_SRC}/voxel.glsl ${SHADER_SRC}/gi_common.glsl ${SHADER_SRC}/refl_common.glsl ${SHADER_SRC}/ltc.glsl
    COMMENT "Compiling shader ${out}"
    VERBATIM)
  list(APPEND SPV_FILES ${SHADER_OUT}/${out})
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

# MuJoCo (physics): prebuilt release, fetched by tools/get_mujoco.ps1 (not in git).
if(NOT EXISTS ${CMAKE_SOURCE_DIR}/third_party/mujoco/include/mujoco/mujoco.h)
  message(FATAL_ERROR "MuJoCo is missing: run  powershell -ExecutionPolicy Bypass -File tools/get_mujoco.ps1")
endif()

# ---------------------------------------------------------------- executable
# The app is Electro (Electro.exe); the CMake target and the code keep their old internal name.
if(WIN32)
  enable_language(RC)
  set(ELECTRO_ICON "${CMAKE_SOURCE_DIR}/assets/icons/electro.ico")
  configure_file(${CMAKE_SOURCE_DIR}/src/electro.rc.in ${CMAKE_BINARY_DIR}/electro.rc @ONLY)
  set(ELECTRO_RC ${CMAKE_BINARY_DIR}/electro.rc)
endif()
add_executable(blender_rt WIN32 ${ELECTRO_RC}
  src/main.cpp
  src/vk_context.cpp
  src/renderer.cpp
  src/scene.cpp
  src/test_scene.cpp
  src/bridge.cpp
  src/camera.cpp
  src/textures.cpp
  src/settings.cpp
  src/clusterlod_impl.cpp
  src/gui.cpp
  src/physics.cpp
  src/physics_mesh.cpp
  src/physics_app.cpp
  src/physics_io.cpp
  src/transform_gizmo.cpp
  src/training.cpp
  src/robot_profile.cpp
  src/policy.cpp
  src/urdf_fix.cpp
  src/hardware.cpp
  src/demo.cpp
  src/editor.cpp
  src/convex_decomp.cpp
  src/servo_library.cpp
  src/paths.cpp
  src/vma_impl.cpp)
target_include_directories(blender_rt PRIVATE src ${vma_SOURCE_DIR}/include ${glm_SOURCE_DIR} ${meshoptimizer_SOURCE_DIR}/demo
  ${nlohmann_json_SOURCE_DIR}/single_include)
target_link_libraries(blender_rt PRIVATE Vulkan::Vulkan glfw meshoptimizer imgui ws2_32 comdlg32
  ${CMAKE_SOURCE_DIR}/third_party/mujoco/lib/mujoco.lib)
target_compile_definitions(blender_rt PRIVATE
  GLM_FORCE_DEPTH_ZERO_TO_ONE GLM_FORCE_RADIANS GLM_ENABLE_EXPERIMENTAL
  NOMINMAX WIN32_LEAN_AND_MEAN
  BRT_PROJECT_ROOT="${CMAKE_SOURCE_DIR}")  # (only a fallback: paths.cpp finds the app folder from the exe)
if(MINGW)
  target_link_options(blender_rt PRIVATE -static)
endif()
add_dependencies(blender_rt shaders)
set_target_properties(blender_rt PROPERTIES OUTPUT_NAME Electro)
# MuJoCo's include folder also ships its own (different) Dear ImGui headers: only the physics backend sees it.
set_source_files_properties(src/physics.cpp PROPERTIES INCLUDE_DIRECTORIES ${CMAKE_SOURCE_DIR}/third_party/mujoco/include)
# MuJoCo (physics) is a DLL: keep it next to the executable.
add_custom_command(TARGET blender_rt POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different ${CMAKE_SOURCE_DIR}/third_party/mujoco/bin/mujoco.dll $<TARGET_FILE_DIR:blender_rt>)
