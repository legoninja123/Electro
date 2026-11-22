# Blender RT

A standalone, GPU-driven real-time renderer (C++20 / Vulkan 1.3) with a live bridge to Blender.
Goal: Unreal Engine 5-class quality (Nanite-style geometry, Lumen-style GI, virtual shadow maps)
while staying fast on mid-range GPUs like the GTX 1660 Super.

## Features

| Area | What's in |
|---|---|
| Geometry | GPU-driven meshlets (task + mesh shaders): per-meshlet frustum + backface-cone culling, per-triangle backface + small-triangle culling, background mesh processing |
| Cluster LOD | Nanite-style DAG per mesh (meshoptimizer clusterlod): per-cluster LOD cut on the GPU with a pixel-error threshold (default 1 px), normals included in the error, shadows use the camera's cut |
| Occlusion | Two-pass Hi-Z: draw last frame's visible clusters, build a depth pyramid, test everything else; per-cluster visibility bits. Verified pixel-identical to no culling under camera motion |
| Shading | Deferred G-buffer, GGX + Smith + Schlick with multi-scatter energy compensation, geometric specular AA |
| Shadows | 4 cascaded sun shadow maps, texel-snapped (no swimming), 4x4 bilinear PCF (soft, noise-free), cascade blending, light-space caster culling, cached far cascades |
| Sky & reflections | Physically based Rayleigh/Mie atmosphere baked to a cubemap, GGX-prefiltered specular IBL + irradiance, horizon & specular occlusion, sun disk |
| Ambient occlusion | Horizon-based AO with interleaved pattern + matching depth/normal-aware blur (stable, no temporal noise) |
| Post | Stable TAA (closest-depth dilation, Catmull-Rom history, adaptive variance clipping), physically based bloom (Karis-weighted 13-tap down / tent up), AgX view transform, halo-free sharpening, dither |
| Viewport | Blender navigation (MMB orbit, Shift pan, Ctrl/wheel zoom, numpad views, auto perspective, smooth view, walk mode), clickable axis gizmo |
| UI | Dear ImGui with custom dark theme, docking, properties panel, frame-time graph, per-pass GPU timings, debug views |
| Blender bridge | Live meshes/modifiers/instances/materials/sun/world/exposure + viewport camera incl. pivot and orthographic views |

Roadmap: cluster hierarchy (BVH) traversal to skip whole LOD levels/instances, software rasterizer for
tiny triangles, SDF / surface-cache GI (Lumen-style), screen-space reflections, image textures, FSR 3.1.

### Measured (GTX 1660 Super)

| Scene | Frame (GPU) |
|---|---|
| Blender test scene, 1600x900, everything on | 2.8 ms |
| 47M-triangle benchmark, 1600x900 | 7.0 ms (was 14.1 ms without LOD/occlusion) |
| 189M-triangle benchmark, 1600x900 | 12.3 ms (was 28.8 ms) |

Temporal stability (static camera, consecutive frames, all effects on): mean change 0.26/255,
0.16% of pixels change by more than 3/255.

## Build

Toolchain (portable, in `E:\compilers`): LLVM-MinGW (clang), CMake, Ninja, Vulkan SDK.

```powershell
.\build.ps1
```

## Run

```powershell
build\blender_rt.exe                 # benchmark scene (24x24 rocks, 47M triangles)
build\blender_rt.exe --no-test-scene # empty, waits for Blender
```

Options: `--validation`, `--uncapped`, `--vsync`, `--maximized`, `--no-ui`, `--no-taa`, `--grid N`,
`--width/--height`, `--port`, `--view yaw,pitch,dist`, `--debug N`, `--set name=value`
(`sharpen, bloom, ao, shadows, taa, exposure, sky, ibl, sun, elevation, azimuth, lod, lodpx, occlusion, shadowcache`),
`--spin deg` (deterministic camera motion for tests),
`--capture out.bmp --capture-frames N` (screenshot + stats, then exit).

### Controls (Blender defaults)

| Input | Action |
|---|---|
| Middle mouse | Orbit |
| Shift + Middle mouse | Pan |
| Ctrl + Middle mouse, Wheel | Zoom |
| Ctrl / Shift + Wheel | Pan horizontally / vertically |
| Numpad 1 / 3 / 7 (Ctrl = opposite) | Front / Right / Top |
| Numpad 2 4 6 8, 9 | Orbit 15°, opposite side |
| Numpad 5 | Perspective / Orthographic |
| Numpad 0 | Follow Blender camera |
| Home, Numpad . | Frame all |
| Shift + ` | Walk mode (WASD, Q/E, Shift, wheel = speed; LMB confirm, RMB/Esc cancel) |
| N | Properties panel |
| Ctrl + Space | Hide/show UI |
| F11 | Fullscreen |

Laptop options in the Viewport panel: Emulate 3 button mouse (Alt + LMB), Emulate numpad (top-row digits).

## Blender add-on (Blender 4.2+, tested on 5.2)

1. `blender --command extension build --source-dir blender_addon/blender_rt_bridge --output-dir dist`
2. Blender > Preferences > Get Extensions > Install from Disk > `dist/blender_rt_bridge-0.2.0.zip`
3. 3D View sidebar (N) > **Blender RT** > **Launch Renderer** (or start the exe and press **Connect**).

Known limitations: first material slot per object, constant Principled BSDF values (no textures yet),
Blender world is used as a colour (HDRIs not yet), procedural sky is on by default (toggle in Sun & Sky).

## Layout

```
src/vk_context.*   instance, device, swapchain, VMA, uploads
src/renderer.*     frame graph: shadows, G-buffer, AO, lighting, TAA, bloom, tonemap; env baking; timings
src/scene.*        GPU layouts, meshlet building (thread pool), instance/task lists, bounds
src/camera.*       Blender-style orbit camera, axis views, walk mode
src/gui.*          ImGui theme, panels, gizmo
src/bridge.*       TCP server (127.0.0.1) + protocol
shaders/           meshlet task/mesh, gbuffer, lighting, sky/prefilter/irradiance, ao, taa, bloom, tonemap
blender_addon/     Blender extension
tools/             e2e test, bmp2png, crop helpers
```
