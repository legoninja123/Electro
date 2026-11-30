# Electro

<img src="assets/icons/electro.png" width="96" alt="Electro icon">

(formerly Blender RT)

A standalone, GPU-driven real-time renderer (C++20 / Vulkan 1.3) with a live bridge to Blender, plus MuJoCo robot
simulation and training.
Goal: Unreal Engine 5-class quality (Nanite-style geometry, Lumen-style GI, virtual shadow maps)
while staying fast on mid-range GPUs like the GTX 1660 Super.

## Features

| Area | What's in |
|---|---|
| Geometry | GPU-driven meshlets (task + mesh shaders): per-meshlet frustum + backface-cone culling, per-triangle backface + small-triangle culling, background mesh processing |
| Cluster LOD | Nanite-style DAG per mesh (meshoptimizer clusterlod): per-cluster LOD cut on the GPU with a pixel-error threshold (default 1 px), normals included in the error, shadows use the camera's cut |
| Culling | Per-object sphere culling for every view (camera, cascades, voxels) before per-cluster tests |
| Occlusion | Two-pass Hi-Z: draw last frame's visible clusters, build a depth pyramid, test everything else; per-cluster visibility bits. Verified pixel-identical to no culling under camera motion |
| Shading | Deferred G-buffer, GGX + Smith + Schlick with multi-scatter energy compensation, geometric specular AA |
| Shadows | 4 cascaded sun shadow maps, texel-snapped (no swimming), 4x4 bilinear PCF (soft, noise-free), cascade blending, light-space caster culling, cached far cascades |
| Global illumination | Voxel cone tracing on a 4-level clipmap (Lumen-style fallback chain): nested 128^3 volumes around the camera, each twice the size of the last (default 32 m with 25 cm voxels up to 256 m), stacked in one mipmapped 3D texture. Level 0 is rebuilt every frame, the coarser levels take turns. Voxelization runs once per level from coarse LOD clusters (the mesh shader rasterizes along X, Y and Z, deterministic atomics). Sun, local lights and emission are injected with shadows. Multi-bounce: voxels gather the previous frame's radiance and sky, so bounces build up over time. Directional voxels (average surface orientation per voxel): surfaces seen edge-on and content lying in the receiver's own plane do not light it, so bright emissive panels no longer leak light onto the surfaces around them. 6-cone diffuse GI at half resolution with depth/normal-aware upsampling; roughness-driven glossy cone, skipped where screen-space reflections are confident; sky as the last fallback. Deterministic: no noise, no flicker |
| Area & emissive lights (LTC) | Blender area lights and bright, flat emissive surfaces (light panels, strips) are shaded as exact rectangle lights with Linearly Transformed Cosines (Heitz et al. 2016): exact diffuse form factor + GGX specular from a table fitted for this BRDF (tools/ltc_fit.cpp, validated against brute force), one-sided, soft shadows. No noise and no voxel leaks for those emitters; their emission is removed from the GI so it is not counted twice. Near field exact, point approximation beyond 2.5x the light size. The add-on fits rectangles to emissive meshes (plane clustering + minimum-area rectangle; curved or ring-shaped emitters stay in the GI). Light tab: Emissive surfaces as lights |
| Soft shadows | Contact-hardening shadows (PCSS, the shadow-map counterpart of Unreal's shadow-map ray tracing): blocker search + penumbra sized from Blender's Sun Angle and each light's Radius / Size; sharp at contact, softer with distance. Screen-space contact shadows (short depth-buffer rays towards each light) for detail the shadow maps cannot resolve. Shadows tab: Soft shadows, Contact shadows; Light tab: sun Angle |
| Lights | Blender point / spot / area lights (watts, spot cone + blend, area size, custom distance), sphere/area highlight widening, 4096^2 shadow atlas (spot/area 1 tile, point = 6-face cube), cached while nothing changes; lights feed voxel GI |
| Volumetric fog | UE-style froxel fog (160x90x128) from Blender Principled Volume boxes or manual fog; lit by the sun (cascaded shadows), local lights (atlas shadows), the voxel GI volume (emissive surfaces glow in fog) and the world; temporal reprojection |
| Textures | Bindless (one descriptor array, any number of textures), mipmaps, 8x anisotropic; base colour, roughness, metallic (incl. packed ORM via Separate Color), normal maps (tangent-free, derivative-based TBN, Toksvig AA), emission; multi-material objects |
| HDRI worlds | Blender Environment Texture (+ strength, Mapping Z rotation) baked into IBL and GI, sharp equirect background |
| Sky & reflections | Physically based Rayleigh/Mie atmosphere baked to a cubemap, GGX-prefiltered specular IBL + irradiance, horizon & specular occlusion, sun disk |
| Ambient occlusion | Horizon-based AO with interleaved pattern + matching depth/normal-aware blur (stable, no temporal noise) |
| Screen GI (Lumen-style) | Diffuse GI rays at half resolution (4 cosine-distributed rays per pixel per frame, rotated): screen trace first (last frame's light at the hit, exact contact bounce and occlusion, back-face hits block without light), then the ray continues as a voxel cone from where the screen gave up, then the sky. Spatial (depth + normal aware) and temporal filtering with variance clamping. Toggle: GI tab, Screen traces |
| Reflections | Lumen-style traced reflections: below "max roughness to trace" (0.4, Lumen's default) one GGX visible-normal-sampled ray per 2x2 pixels per frame (pixels take turns), screen trace first, then the voxel scene, then the sky; spatial reuse with each pixel's own GGX weights (ratio estimator) and temporal accumulation reprojected along the reflection's virtual position, clamped to the sample spread. Rougher surfaces use a wide voxel cone along the lobe (Lumen's rough-specular fallback). Split-sum specular from a pre-integrated BRDF table (like Unreal's EnvBRDF); dominant-direction lookups; specular AA on the geometric normal only |
| Glass & transparency | Principled BSDF transmission / IOR / roughness, Glass and Refraction BSDF, Alpha (constant or image alpha). Glass: screen-space ray-traced refraction through the object (back-face thickness pass: Snell refraction in and out, total internal reflection, so solid glass inverts the scene behind it; thin panes stay undistorted), traced reflections, dielectric Fresnel from the IOR, frosted glass (multi-ray + blurred scene mips), base-colour tint, sun/light highlights with shadows, voxel GI and sky fallback for rays leaving the screen. Partial (dithered) shadows from glass and alpha-blended objects, cut-out shadows from alpha-clipped ones. Alpha clip in the G-buffer, alpha blend sorted back to front. Not yet: caustics, glass seen through glass (inner layer) |
| Upscaling | Temporal upscaling (FSR 2-style, built into the TAA): Quality 1.5x, Balanced 1.7x, Performance 2x, Ultra Performance 3x. Scene passes (G-buffer, lighting, GI, AO, Hi-Z) run at the render resolution; jittered samples are reconstructed at full resolution with distance-weighted blending into the history, texture mip bias and scale-aware sharpening. 47M-triangle benchmark: 13.0 ms native, 9.9 ms Quality, 8.7 ms Balanced, 6.0 ms Ultra Performance |
| Post | Stable TAA (closest-depth dilation, Catmull-Rom history, adaptive variance clipping), physically based bloom (Karis-weighted 13-tap down / tent up) with tint and lens dirt, histogram auto exposure (eye adaptation), depth of field (half-res bokeh gather, Blender camera DOF sync or auto focus), camera motion blur, halo-free sharpening, dither |
| Color | AgX (+ Blender looks), Filmic, Standard, Khronos PBR Neutral; synced from Blender's color management; white balance, contrast, saturation, lift/gamma/gain, vignette, chromatic aberration, film grain |
| Viewport | Blender navigation (MMB orbit, Shift pan, Ctrl/wheel zoom, numpad views, auto perspective, smooth view, walk mode), clickable axis gizmo |
| Collision shapes | Imported robots' parts are split into optimized convex pieces that follow their shape (built-in voxel-based convex decomposition, exact hulls, parallel, cached): accurate grasps and contacts, ~0.2 s for a whole arm; prepared in the background with a progress card, cached, old cache entries cleaned |
| Preferences | Interface scale, themes (Blender Dark, Midnight, Graphite) and accent colour, navigation, ROS package folders, robot cache, file paths, system info; saved automatically |
| Collision settings | Per object, like Blender's rigid body panel: 20 collision collections (things collide only when they share one), friction, bounciness, contact stiffness, spin friction and rolling resistance; per robot: collections, stiffness and friction for all its parts |
| Physics insight | Contact points and force arrows (newtons on robot contacts), plain-words physics warnings (overlaps, slipping grips, joints forced on limits, servos that can't reach, motors at full force, instability), per-joint load bars |
| Robot profiles | What each robot is, for training: free or fixed base, motor groups (legs, arm, upper body, wheels, gripper) with how each is driven, named parts (feet, hand, fingers, base) and its default pose. Guessed from the robot file, edited in the Robot tab, parts picked by clicking the robot (outlined in orange), saved in `profiles/` |
| Robot training | A task editor in the Training tab (rewards, success and failure conditions, objects, actions, senses, randomization, curriculum, simulation accuracy and learning settings, each block picked from a menu with its explanation, checked as you edit, reward weights tunable while training); tasks built from building blocks like Isaac Lab's managers: named parts, actions, commands, observations (policy and critic), weighted rewards, end conditions and randomization events, each with its settings in the task file and checked when it loads; your own reward / observation / end-condition code in Python next to the task; objects (cubes, balls) to climb or push; success conditions held for a time; curriculum on any setting (a cube that grows as the robot succeeds); network size, activation and PPO settings in the task; PPO (rsl_rl) training from the Training tab with live curves and robots, policies played back in the engine |
| Sim-to-real | URDF effort / velocity limits, servo presets (SG90, MG996R, Braccio SR311 / SR431, Dynamixel...) with torque-speed curve, deadband, backlash and delay, your own presets in a library, sensor noise and delay for policies, one shared model for Electro and the trainer |
| Robot grasping | Load-aware servos for URDF robots (finger squeeze, payload holding), servo speed limit, grip assist (no-slip solver, torsional friction, stiff contacts for arms), URDF mimic joints: a gripper lifts a 1 kg cube or a 0.5 kg ball without slipping |
| Debugging | Physics on its own thread at a fixed rate (behaviour never depends on the frame rate), deterministic runs (same start, same result, bit for bit), every run recorded in a replica of Blender's Timeline (frame strip, playhead, markers for physics warnings, cache strip, Start / End, play / reverse / jump buttons): replay any moment like Blender's physics cache, or simulate again from it |
| Editing | Move / rotate / scale tools, box select, right-click menu, 3D cursor (new things appear there), editing several selected items at once in Properties, scene files that keep the camera and render settings |
| UI | Blender-style dark editor (Blender's default theme, top bar with File / Edit / Add / Simulation / Render / View / Help and workspace tabs, viewport header and tool shelf), scene files (.electro: new, open, recent, save, import, export MuJoCo XML), dockable panels (Outliner, Properties with icon tabs, any page popped out into its own panel, Training Curves), undo / redo, multi-selection, copy / paste, hide, grid snapping; Low/Medium/High/Epic presets, settings saved in `%APPDATA%\Electro`, PNG screenshots, toasts, frame-time graph, per-pass GPU timings, debug views |
| Blender bridge | Live meshes/modifiers/instances/materials/sun/world/exposure + viewport camera incl. pivot and orthographic views |

Roadmap: cluster hierarchy (BVH) traversal,
software rasterizer for tiny triangles, caustics, texture compression (BC7).

### Measured (GTX 1660 Super)

| Scene | Frame (GPU) |
|---|---|
| Blender test scene, 1600x900, everything incl. GI | 4.7 ms |
| 47M-triangle benchmark, 1600x900, everything incl. clipmap GI + multi-bounce + SSR | 11-13 ms |
| 189M-triangle benchmark, 1600x900, everything incl. GI + SSR | ~15.5 ms |

Temporal stability (static camera, consecutive frames, all effects incl. GI + SSR + textures): mean change 0.33/255,
0.075% of pixels change by more than 3/255.

## Build

Toolchain (portable, in `E:\compilers`): LLVM-MinGW (clang), CMake, Ninja, Vulkan SDK.

```powershell
.\build.ps1
```

## Package (one self-contained app folder)

```powershell
powershell -ExecutionPolicy Bypass -File tools\package.ps1   # -> dist\Electro (add -NoPython, -Zip, -Out <folder>)
```

`dist\Electro` holds Electro.exe, the MuJoCo DLL, shaders, assets, robots, the training tools and a portable Python
for training. Copy it anywhere and run `Electro.exe`: it finds everything next to itself.

## Run

```powershell
build\Electro.exe                 # benchmark scene (24x24 rocks, 47M triangles)
build\Electro.exe --no-test-scene # empty, waits for Blender
```

Options: `--validation`, `--uncapped`, `--vsync`, `--maximized`, `--no-ui`, `--no-taa`, `--grid N`,
`--width/--height`, `--port`, `--view yaw,pitch,dist`, `--debug N`, `--set name=value`
(`sharpen, bloom, ao, shadows, taa, exposure, sky, ibl, sun, elevation, azimuth, lod, lodpx, occlusion, shadowcache, gi, gispec, ssr, giint, girange`),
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
| Ctrl + N / O / S, Ctrl + Shift + S | New / open / save scene, save as |
| Ctrl + Z / Ctrl + Y | Undo / redo (edits, moves, imports, deletions) |
| Ctrl + C / X / V, Ctrl + D | Copy / cut / paste, duplicate |
| Shift + click, Ctrl + A, Esc | Add to the selection, select all, select nothing |
| H / Alt + H, F | Hide the selection / show all, frame the selection |
| Ctrl + G / Ctrl + Shift + G | Group the selection in the Outliner / take it out of its group |
| Double-click, F2 (Outliner) | Rename |
| Q / W / E | Select / Move / Rotate gizmo (toolbar magnet = grid snapping, Ctrl inverts) |
| Ctrl + Space | Hide/show UI |
| F11 | Fullscreen |
| F12 / Shift + F12 | Screenshot (PNG, to Pictures\Electro; Preferences > File Paths) / including the UI |
| Ctrl + , | Preferences |

Laptop options in the Camera tab: Emulate 3 button mouse (Alt + LMB), Emulate numpad (top-row digits).

## Blender add-on (Blender 4.2+, tested on 5.2)

1. `blender --command extension build --source-dir blender_addon/blender_rt_bridge --output-dir dist`
2. Blender > Preferences > Get Extensions > Install from Disk > `dist/blender_rt_bridge-0.10.0.zip` (then **restart Blender**, add-on code is not reloaded)
3. 3D View sidebar (N) > **Blender RT** > **Launch Renderer** (or start the exe and press **Connect**).

Supported materials (node chains: Image Texture, Separate Color / RGB / XYZ, 2-stop Color Ramp as a value remap, Mix (textured input), Mapping (UV scale / offset), Normal Map incl. DirectX green flip through Separate/Combine XYZ): Emission shader, Glass / Refraction BSDF, Principled transmission + IOR + Alpha (clip or blend, from any image or channel), Principled Volume (as fog), Principled BSDF with constant values or Image Texture nodes (directly, through
reroutes, or one channel through Separate Color), Normal Map node, emission. Not yet: procedural texture
nodes, mix shaders. Images larger than "Max Texture Size" (add-on panel) are downscaled.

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
