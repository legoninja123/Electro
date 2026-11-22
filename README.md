# Blender RT

A standalone, GPU-driven real-time renderer (C++20 / Vulkan 1.3) with a live bridge to Blender.
Goal: Unreal Engine 5-class quality (Nanite-style geometry, Lumen-style GI, virtual shadow maps)
while staying fast on mid-range GPUs like the GTX 1660 Super.

## Status: milestone 1

| Feature | State |
|---|---|
| Vulkan 1.3 core: dynamic rendering, sync2, buffer device address, push descriptors | done |
| GPU-driven meshlet pipeline (task + mesh shaders, meshoptimizer clusters) | done |
| Per-meshlet frustum + backface-cone culling, per-triangle backface + small-triangle culling | done |
| Background-thread mesh processing (welding, vertex cache, meshlet build) | done |
| PBR (GGX + Smith + Schlick), sun + world ambient, emission | done |
| AgX view transform (Blender default) + exposure, halo-free sharpening | done |
| Stable TAA: Halton jitter, motion vectors, closest-depth dilation, Catmull-Rom history, adaptive variance clipping | done |
| Geometric specular anti-aliasing (no sparkling highlights) | done |
| Live Blender bridge: meshes, modifiers, instances, materials, sun/world, viewport camera | done |
| Two-pass Hi-Z occlusion culling | next |
| Virtual shadow maps | next |
| Cluster LOD DAG (Nanite-style) + software rasterizer for tiny triangles | planned |
| SDF / surface-cache GI (Lumen-style) + reflections | planned |
| FSR 3.1 upscaling | planned |

Measured on GTX 1660 Super, 1080p: 47M-triangle scene in 6.3 ms GPU, 189M triangles in 16.4 ms.
Temporal stability (static camera, consecutive frames): mean change 0.23/255, 0.42% of pixels change by more than 3/255.

## Build

Toolchain (portable, in `E:\compilers`): LLVM-MinGW (clang), CMake, Ninja, Vulkan SDK.

```powershell
.\build.ps1
```

Output: `build\blender_rt.exe` plus `build\shaders\*.spv`.

## Run

```powershell
build\blender_rt.exe              # built-in benchmark scene (24x24 rocks, 47M triangles)
build\blender_rt.exe --grid 48    # 189M triangles
build\blender_rt.exe --no-test-scene   # empty, waits for Blender
```

Options: `--validation`, `--uncapped`, `--vsync`, `--no-taa`, `--width/--height`, `--port`,
`--capture out.bmp --capture-frames N` (automated screenshot + stats).

Controls: right mouse drag = look, WASD/QE = move (Shift = fast), F = follow Blender camera,
1/2/3 = lit / meshlets / normals, T = TAA on/off, C = freeze culling (fly around to see it),
V = cycle present mode (mailbox / vsync / uncapped), Esc = quit.

## Blender add-on (Blender 4.2+, tested on 5.2)

1. Build the package: `blender --command extension build --source-dir blender_addon/blender_rt_bridge --output-dir dist`
2. Blender > Edit > Preferences > Get Extensions > (dropdown) Install from Disk > `dist/blender_rt_bridge-0.1.0.zip`
3. 3D View sidebar (N) > **Blender RT** tab > **Launch Renderer** (or start the exe yourself and press **Connect**).

Geometry is resent only when an object's evaluated geometry changes; transforms, viewport camera
and lighting stream live. Camera source can be the viewport or the scene camera.

Known limitations (milestone 1): first material slot per object, Principled BSDF constant values
only (no textures yet), orthographic views render as perspective, no shadows/GI yet (ambient is the
world colour).

## Layout

```
src/vk_context.*   instance, device, swapchain, VMA, uploads
src/renderer.*     frame loop, pipelines, TAA, tonemap, capture, GPU timing
src/scene.*        GPU data layouts, meshlet building (thread pool), instance/task lists
src/bridge.*       TCP server (127.0.0.1) + protocol
src/test_scene.cpp procedural benchmark scene
shaders/           task/mesh culling, shading, TAA, AgX tonemap
blender_addon/     Blender extension
tools/e2e_test.py  headless Blender end-to-end test
```

## End-to-end test

```bash
build/blender_rt.exe --no-test-scene --wait-bridge --capture e2e.bmp &
blender -b --factory-startup --python tools/e2e_test.py
```
