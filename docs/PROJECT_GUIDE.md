# Electro (formerly Blender RT): Project Guide (handover for new sessions)

The app is called **Electro** (since 2026-11-29): `build/Electro.exe`, window title, menu brand, desktop shortcut,
Blender add-on labels. Internal names were kept on purpose: the CMake target `blender_rt` (OUTPUT_NAME Electro),
the repository folder, source names, the add-on module `blender_rt_bridge`, `BLENDER_RT_PAGE`, `BRT_*` variables.

Read this first when you pick the project up in a new session. It explains what the engine is, how it is built
and tested, how the code fits together, what is finished, what is half done and what comes next.
`README.md` has the user-facing feature list and the rendering details. This guide is the developer's map.

Last updated: 2026-11-29, at commit `faf61fb` ("Robots: import MJCF / URDF files, motor control panel").

---

## 1. What the project is

**Blender RT** is a standalone real-time renderer written in C++20 on Vulkan 1.3. It has a live bridge to Blender:
a Blender add-on streams the open scene (meshes, materials, textures, lights, world, camera) over TCP, and the
renderer shows it in real time.

The project has two goals:

1. **Unreal Engine 5 / Lumen-class rendering on a mid-range GPU (GTX 1660 Super).**
   - Nanite-style cluster LOD with Hi-Z occlusion culling.
   - Lumen-style GI: voxel clipmaps plus screen traces.
   - Traced reflections, glass, LTC area lights, soft shadows.
   - Volumetric fog and temporal upscaling.
2. **A robot simulation and training app, in the spirit of Isaac Sim / Isaac Lab.**
   - MuJoCo physics, with robots imported from MJCF / URDF.
   - Joints, motors and sensors with a control panel.
   - Later: many parallel environments, Python / Gymnasium, PPO training.

Rendering is largely done (see section 9). The robotics side is in progress: physics, the walker, robot import and
the control panel are done, training is not started.

### The user's priorities (learned over the sessions)

- Wants **UE5 / Lumen-level quality** and keeps comparing against it. Wants things to look physically based.
- Before big features, wants a **detailed walkthrough or plan**, and research options with **pros and cons**.
- Long-term goal is **robot training**: define joints, DOF, motors, and use reinforcement learning.
- Cares about a **modern, pleasing UI** and about **performance**: an Ultra performance mode for training, instancing.
- Their test scene is a sci-fi tunnel: `E:\BD8PROJECT\untitled.blend`. **Always open it read-only, in the
  background, and never save it.**

---

## 2. Machine and environment

| Thing | Where / what |
|---|---|
| Repo | `E:\blender_rt` (git, branch `main`, local only, no remote) |
| GPU | NVIDIA GTX 1660 Super (6 GB, Turing, no RT cores, no tensor cores) |
| Toolchain | `E:\compilers`: `llvm-mingw` (clang), `cmake`, `ninja`, `VulkanSDK` |
| Blender | 5.2 at `E:\bd\blender.exe` |
| User test scene | `E:\BD8PROJECT\untitled.blend` (tunnel, ~600 objects, 0.4 M triangles, 18 emissive strips). Read-only, never save |
| MuJoCo | 4.0.1 prebuilt, in `third_party/mujoco` (not in git; fetched by `tools/get_mujoco.ps1`, SHA-256 checked) |
| Real robots | MuJoCo Menagerie `unitree_go2` + `unitree_h1` (BSD-3), sparse clone in `third_party/menagerie` (git-ignored), commit `79a68d4` |
| Training Python | `.venv` (git-ignored), made from the ESP-IDF Python 3.11 on PATH (do **not** pip-install into that one): torch 2.14.1+cu126, mujoco 4.0.1, gymnasium, tensorboard |
| CPU | Intel i5-9400F, 6 cores / 6 threads, 16 GB RAM |
| Shell | The Claude Code Bash tool runs Git Bash; PowerShell is also available |

Commit identity used for this repo: `git -c user.name=blender_rt -c user.email=noreply@localhost commit ...`.
There is no global git identity. End commit messages with the attribution line the session's system reminder gives.

---

## 3. Repository layout

```
CMakeLists.txt        build (FetchContent: glfw 3.4, meshoptimizer 1.3, VMA 3.1, glm 1.0.1, imgui 1.92.8-docking,
                      nlohmann/json 3.11.3); BRT_PROJECT_ROOT = the source folder (tasks/, runs/, .venv/)
build.ps1             portable build script (PowerShell)
src/
  main.cpp            frame loop, bridge message handling, input, CLI options, test hooks
  app.h               App struct (all state), Options (CLI)
  vk_context.*        Vulkan instance/device/swapchain, VMA, upload helpers
  renderer.*          the whole frame: shadows, G-buffer, Hi-Z, voxel GI, screen GI, reflections, lighting,
                      glass, fog, TAA/upscaling, bloom, exposure, DOF, motion blur, tonemap; timings; capture
  scene.*             mesh building (thread pool, cluster LOD), static + dynamic instances, GPU arrays,
                      collision shapes for physics, change tracking (version / xform / moved spheres)
  textures.*          bindless texture manager
  camera.*            Blender-style orbit camera, axis views, walk mode
  bridge.*            TCP server + message types (protocol 9)
  settings.*          settings registry (--set, ini persistence, presets, performanceSettings())
  gui.*               ImGui theme, ui:: widgets, dock layout, Outliner, Properties panel (tabs, pop-out pages),
                      Training Curves, toolbar, Edit menu, overlays
  convex_decomp.*     optimized collision shapes: voxel-based approximate convex decomposition, exact integer
                      quickhull, OBJ cache (URDF import); no MuJoCo, no Python
  editor.*            undo / redo (automatic scene snapshots), multi-selection, copy / paste, hide, snapping,
                      group moves
  test_scene.cpp      procedural rock benchmark scene
  physics.h/.cpp      PhysicsWorld: MuJoCo backend (objects, scene colliders, walker, grab, robots, async compile)
  physics_mesh.cpp    primitive render meshes, involute gear geometry, static collision shape builder
  physics_io.cpp      physics scene save/load (%APPDATA%\Electro\physics.txt)
  electro.rc.in       Windows resources (configured into build/): icon GLFW_ICON (window, taskbar, Explorer) + version info
  physics_app.*       glue: physics <-> renderer (instances, meshes), picking, dragging, walker, Play/Stop
  transform_gizmo.*   move / rotate gizmo for the selection (editor poses; Q/W/E; snapping: toolbar magnet, Ctrl inverts)
  training.*          Training tab backend: task JSON (nlohmann ordered_json), trainer process, TCP link, live view,
                      policy export / "Drive in scene"
  policy.*            trained policy (.policy file): header + actor MLP (ELU), self-check on load; no MuJoCo
  robot_profile.*     training profiles on disk (profiles/*.json: find by robot file, load, save); no MuJoCo. The guess
                      and the shape lookups are PhysicsWorld::guessProfile / shapeRef / profileShapes / pickShape
  urdf_fix.*          ROS URDF -> simulation-ready copy in %TEMP%\blender_rt_urdf (paths, collisions, compiler); no MuJoCo
  hardware.*          serial input from a microcontroller -> named channels -> robot joint mappings (Hardware tab)
  ltc_table.inc       fitted LTC table (generated by tools/ltc_fit.cpp)
shaders/              GLSL (compiled to SPIR-V by CMake with glslangValidator into build/shaders)
blender_addon/blender_rt_bridge/   Blender extension (add-on 0.10.0, protocol 9)
tools/
  e2e_blendfile.py    streams a .blend (opened by Blender in background) to a waiting renderer
  e2e_test.py, e2e_textures.py, make_glass_scene.py, make_shadow_scene.py, render_cycles.py (Cycles reference)
  ltc_fit.cpp         LTC table fitter
  get_mujoco.ps1      downloads + verifies MuJoCo 4.0.1 into third_party/mujoco
  tests/              standalone physics / robot tests + benchmark script (section 6)
third_party/mujoco/   (git-ignored) MuJoCo include/lib/bin + sample models (model/humanoid, car, tendon_arm...)
profiles/             robot training profiles (JSON, see "Robot profiles" in 6.x): base, motor groups, parts, default pose
robots/               Electro's own example robots (MJCF): electro_arm.xml (fixed base, 4 joints + 2-finger gripper),
                      electro_balancer.xml (two-wheel self-balancing body, wheel torque motors)
tasks/                training tasks (JSON, format 2: building blocks, see "Training tasks" in 6.x): robot, parts,
                      actions, commands, observations, rewards, terminations, events. Shared by the trainer and the engine
tools/train/          Python training side: brt_env.py (vectorized env), mdp/ (the building-block library: observations,
                      actions, commands, rewards, terminations, events, parts), task_format.py (load, format-1 upgrade,
                      editing helpers), rsl_env.py (rsl_rl adapter), train.py,
                      play.py (checkpoint -> labelled clip), summary.py (curves start vs end), test_env.py,
                      check_env.py, preview_env.py, profile_collect.py, bench_solver.py,
                      export_policy.py (checkpoint -> .policy for the engine), parity_check.py (engine vs Python)
tools/xacro_expand.py ROS xacro -> URDF without ROS ($(find pkg): walks up, or --pkg=name=folder from the engine); needs `xacro` in the .venv
tools/dae_to_obj.py   COLLADA -> OBJ per material + one all-in-one OBJ (standard library only, cached by time stamp)
runs/                 (git-ignored) training runs: runs/<task>/<date_time>/ events, model_<it>.pt, task.json
docs/PROJECT_GUIDE.md this file
```

Code size: about 11k lines of C++ in `src/`, plus about 40 shaders.

---

## 4. Building

```powershell
.\build.ps1                                      # configure + build (Release)
powershell -ExecutionPolicy Bypass -File tools/get_mujoco.ps1   # once, on a fresh checkout (CMake stops without it)
```

From the Bash tool (what the sessions use):

```bash
cd /e/blender_rt && export PATH="/e/compilers/llvm-mingw/bin:/e/compilers/cmake/bin:/e/compilers/ninja:$PATH"
cmake --build build 2>&1 | grep -E "error" -A3
```

- The output is `build/Electro.exe`. A post-build step copies `mujoco.dll` next to it. Shaders go to `build/shaders/*.spv`.
- **Locked exe:** the user often has the app running, and then the link fails with "Permission denied". Rename the
  running exe and rebuild: `mv build/Electro.exe build/blender_rt.old$RANDOM.exe`. Old copies pile up in
  `build/` and can be deleted once those processes have exited.
- Static linking (`-static`) for MinGW; `mujoco.lib` is an import library for the DLL.
- **The app folder (2026-11-30):** `powershell -ExecutionPolicy Bypass -File tools/package.ps1` (`-Build` builds
  first, `-NoPython` leaves Python out, `-Zip` also writes a zip, `-Out <folder>`) writes `dist/Electro`: Electro.exe,
  mujoco.dll + the Visual C++ runtime DLLs it needs (copied from System32), `shaders/`, `assets/`, `docs/`,
  `blender_addon/`, `tools/train/*.py`, `tools/xacro_expand.py` / `dae_to_obj.py`, `tasks/`, an empty `runs/`, MuJoCo's
  example models and the Menagerie Go2 / H1 (with licenses) under `third_party/`, and `python/`: a portable Python
  (the base interpreter named in `.venv/pyvenv.cfg`, without tcl / tests / pdb files, plus the venv's site-packages;
  about 4.5 GB because of torch). The script checks that the packaged Python imports torch, mujoco and gymnasium.
- **Paths (`paths.*`):** nothing uses the project folder at compile time any more. `paths::appRoot()` is the first
  of the exe's folder or its parent that holds `tools/train/train.py` (so `build/Electro.exe` finds the project and
  a packaged `Electro.exe` finds its own folder); `BRT_PROJECT_ROOT` is only a last fallback. `paths::python()`:
  `<root>/python/python.exe`, else `<root>/.venv/Scripts/python.exe`. TensorBoard runs as `python -m
  tensorboard.main` (venv launcher exes hold absolute paths). Shaders were already exe-relative (`vk_context.cpp`).
  User settings stay in `%APPDATA%\Electro`. Check: `Electro.exe --phys-script paths` prints `PATHS root=... python=...`.
- **MuJoCo ships its own Dear ImGui headers** in `third_party/mujoco/include`. That folder is added **only to
  `src/physics.cpp`** (`set_source_files_properties`). Never add it to the target's include path: the UI would
  silently compile against the wrong `imgui.h`, giving wrong colours and translucent blue panels. This happened
  once and was fixed in `d39a481`.
- Only `physics.cpp` may include `<mujoco/mujoco.h>`. Everything else goes through `physics.h` (the engine's own
  interface, so the backend can be swapped later, for example for a GPU solver).

---

## 5. Running

```powershell
build\Electro.exe                    # procedural benchmark scene (24x24 rocks, ~47 M triangles)
build\Electro.exe                    # empty floor, waits for Blender (Scene tab > Load test scene for the rocks)
```

### Command-line options

| Option | Meaning |
|---|---|
| `--validation` | Vulkan validation layers |
| `--uncapped` / `--vsync` | present mode (default mailbox) |
| `--no-ui`, `--maximized`, `--width/--height` | window |
| `--port N` | bridge port (default 52790). **Use a unique port per test run** |
| `--test-scene`, `--no-test-scene`, `--grid N`, `--subdiv N` | the procedural rock grid (a renderer test) loads only with `--grid` or `--test-scene`; every other launch, captures included, starts with an empty floor; `--grid 1` = one rock at the origin |
| `--wait-bridge` | wait for Blender's scene before capturing |
| `--view yaw,pitch,dist` | test camera (degrees / metres around pivot 0,0,1) |
| `--debug N`, `--set name=value`, `--no-taa`, `--spin deg` | debug view, any registered setting, deterministic motion |
| `--capture out.bmp --capture-frames N` | render N frames after the scene is ready, save BMP, print stats, exit |
| `--ultra` / `--cheap-render` | start in Ultra performance mode / only its cheap rendering part |
| `--phys-demo N` | add a box pyramid with N rows + a sphere, capsule and cylinder |
| `--phys-play N` | press Play N frames after the scene is ready |
| `--phys-script walk / walkcam / grab / add / addnone / wave / gizmo / gears / servo` | scripted tests (servo: every motor of the first robot commanded to 25% of its range, prints `SERVO name target joint force` at 2 s; walker; walker spawning from the camera; grab spring; add shapes during Play + hitch measure; same without adds; render-path stress; gizmo drags through the real input path, prints `GIZMO` lines, `BRT_GIZMO_ROTATE=1` leaves the rotate tool on for the capture; an upright motor-driven train of four gears, prints `GEARS` rpm per gear) |
| `--phys-stress N` | drop N small boxes (stress test) |
| `--phys-nosleep` | disable MuJoCo sleeping for the stress test |
| `--robot path` (repeatable) | load robot files (test placement: `(0, -2.5 - 4k, lifted z)`); capture prints `ROBOT name t= parts=N parts_z=[lo hi]` |
| `--pivot x,y,z` | orbit pivot for test captures (with `--view`) |
| `--policy file.policy` | the first `--robot` gets this trained policy (prints `POLICY ...`) |
| `--phys-script drive` | the selected policy-driven robot follows stand / walk 0.5 / run 1.0 / turn 1.0 / sideways 0.4 / backward 0.5 (23 s of sim time); prints `DRIVE phase cmd= got= base_z=` per phase, writes `runs/_policy_probe.json` (for `parity_check.py`) and captures at the end (use `--capture-frames 100000`) |
| `--hw-test` | Hardware tab: the simulated device's pot1 / pot2 mapped onto the first robot's first two hinges; prints `HW editing ...` (editor pose follows) then `HW playing ...` (servos follow), captures; the settings file is not written |
| `--tools-test` | Training tab tools as the buttons run them: Render clip on the newest run with a policy (waits, prints `TOOLS clip ...`), TensorBoard start until it listens (`TOOLS tensorboard ready=`); BRT_NO_BROWSER keeps the browser closed |
| `--drive-run text` | Training tab's "Drive in scene" with the newest run whose folder contains `text` (`-` = newest); exports the policy first if needed. Use with `--phys-script drive --pivot 0,-2.5,0.3` (the test rock sits at the origin) |
| `--train-test N` | Training tab test: saves the first task as `_roundtrip_test.json` (kp + 1), reloads it, switches random pushes off and on (save + reload each), trains it (256 envs, 6 shown), captures after N iterations, prints `TRAIN ...`; exiting stops and saves the run. Use with `--capture-frames 100000` |

Environment variables:
- `BLENDER_RT_PAGE=n` opens properties tab n. The order is Render 0, Camera 1, Light 2, GI 3, Shadows 4, Fog 5,
  Effects 6, Color 7, Geometry 8, Scene 9, Performance 10, Physics 11, Robots 12, Training 13, Hardware 14.
- `BRT_PHYS_DEBUG=1` prints model-swap timings and the walker spawn search.
- `BRT_ROBOT_DEBUG=1` prints robot part poses.
- `BRT_FULL_REBUILD=1` A/B tests the old instance-update path.
- `BRT_PORT` / `BRT_HOLD_SECONDS` are read by `tools/e2e_blendfile.py`.

Capture output lines (grep them):
- `STATS gpu_ms= ... instances= meshes=`
- `PASSES Shadows=... Lighting=...` (per-pass GPU ms)
- `PHYS objects= t= contacts= max_speed= z=[..] step_ms= steps= pieces= compile_ms= err=`
- `SPEED steps_per_s= realtime_x= cpu_ms= physics_ms= fps=`
- `WALKER start=(..) feet=(..) grounded=`
- `GRAB target=(..) point=(..)`
- `HITCH max_frame_ms=`
- `WAVE objects= fps= cpu_ms= gpu_ms= scene_prepare_ms=`

Captures are BMP; convert them with Python PIL (`Image.open('x.bmp').save('x.png')`) to view them with the Read tool.

Per-user files live in `%APPDATA%\Electro\` (`userFile()` in settings.cpp): `settings.ini`, `physics.txt` (the physics
scene), `hardware.json` (Hardware tab), `ui.ini` (ImGui layout). Auto-loaded at start and auto-saved on exit, never
in capture mode (captures also keep no ui.ini). The first time, a `blender_rt_<name>` file in the working folder is
copied there (older builds wrote them wherever they were started).

Electro.exe is a Windows GUI program (no console window from the desktop icon). Started from a terminal it attaches
to that console; piped / redirected output (the tests) works as before. Icon: `assets/icons/electro.ico` (16-256 px,
made from electro.png). Desktop shortcut: `Desktop\Electro.lnk` -> build\Electro.exe, working folder E:\blender_rt.

### Controls (also in Help > Controls)

- **Viewport:** Blender navigation. MMB orbits, Shift+MMB pans, the wheel zooms, numpad gives the axis views,
  Home frames everything, Shift+\` enters walk mode, N toggles properties, Ctrl+Space hides the UI, F12 takes a screenshot.
- **Editor:** arrow keys / Page Up-Down fly the camera. Left mouse selects and drags physics objects and robots
  (Ctrl = up/down, Shift+click adds to / removes from the selection; dragging a selected item moves the whole
  selection). Ctrl+G groups the selection (Outliner), Ctrl+Shift+G takes it out of its group. Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) undo / redo, Ctrl+C / X / V copy / cut / paste, Ctrl+D or Shift+D
  duplicates, Del deletes, Ctrl+A selects all, Esc selects nothing, H hides, Alt+H shows all, F frames the
  selection, F2 renames (Outliner). Everything is also in the Edit menu.
  Q / W / E pick the Select / Move / Rotate gizmo (also in the toolbar, with a World / Local axes toggle and the
  snapping magnet: right-click it for the grid 0.05-1 m and rotation 5-90° steps). Ctrl while dragging turns
  snapping on or off; right mouse or Esc cancels a gizmo drag.
- **Play (P), Pause (P), Stop (Esc):** buttons in the viewport header, plus a lightning button for Ultra
  performance mode. Play keeps the current view (`physapp::play(app)`); **Shift+P** (Simulation > Play in first
  person, Physics page) plays as the walker body (`play(app, true)`), and Stop brings the editor view back.
  Arrow keys fly the camera level with the ground (Page Up / Down: up / down), speed from the zoom
  (0.4 x distance, 0.4-25 m/s, Shift 3x) with a 0.25 s ramp. Test: `--phys-script playview`.
  - **With the walker:** arrows/WASD walk, Shift runs, Space jumps, right mouse looks around.
  - **Grabbing:** left mouse grabs objects or robot parts on a spring; the wheel pushes and pulls them.

---

## 6. Testing workflow

There is no automated test suite in CMake. Verification is done with:

1. **Capture runs** of the app (`--capture`, often with `--validation`). Grep the stats lines and look at the BMP.
2. **The user's Blender scene, end to end.** Start a waiting renderer on a unique port, then stream the .blend
   from Blender in background mode. Always read-only; the script never saves.
   ```bash
   cd /e/blender_rt/build
   (timeout 300 ./Electro.exe --no-test-scene --wait-bridge --port 53xxx --capture out.bmp --capture-frames 300 \
        --no-ui --uncapped > out.log 2>&1 &)
   sleep 2; BRT_PORT=53xxx BRT_HOLD_SECONDS=40 timeout 280 /e/bd/blender.exe -b "E:/BD8PROJECT/untitled.blend" \
        --python ../tools/e2e_blendfile.py > /dev/null 2>&1
   for i in $(seq 1 60); do grep -q -a PASSES out.log && break; ping -n 3 127.0.0.1 > /dev/null; done
   ```
   `tools/tests/bench_play.sh <port> <tag>` wraps this (with `SCRIPT=walk|walkcam|add|addnone`).
   The Bash tool blocks a plain `sleep N` followed by other commands, so poll with a `ping` loop as above.
3. **Standalone physics tests** (no renderer), compiled directly against the physics sources:
   ```bash
   cd /e/blender_rt/tools/tests && export PATH="/e/compilers/llvm-mingw/bin:$PATH"
   M=/e/blender_rt/build/_deps/meshoptimizer-src/src
   clang++ -O2 -std=c++20 -I../../src -I../../build/_deps/glm-src -I../../third_party/mujoco/include -I$M \
       phys_unit.cpp ../../src/physics.cpp ../../src/physics_io.cpp ../../src/physics_mesh.cpp \
       $M/simplifier.cpp $M/indexgenerator.cpp ../../third_party/mujoco/lib/mujoco.lib -o phys_unit.exe
   cp ../../build/mujoco.dll . && ./phys_unit.exe      # likewise robot_unit.cpp, pile.cpp
   ```
   - `phys_unit.cpp`: rest height, reset, bounciness, 10-box tower, save/load, live edits, sleeping + waking by
     grab/walker.
   - `robot_unit.cpp`: humanoid + car load, placement without recompile, starting pose, car drives, state survives
     recompile, grabbing a robot part, save/load.
   - `pile.cpp`: 400-box pile with and without sleeping.
   - `gear_unit.cpp`: 20 driving 40 (ratio), a 20-40-20 train, torque drive, gears out of reach, a loose gear
     falling flat, meshing placement, save/load. `gear_sweep.cpp`: turns two meshed gears with ideal kinematics
     and reports the deepest contact (args: teeth, angle, backlash, extra push in m) to check the tooth geometry.
   - Because models compile in the background, tests must call `waitIdle()` after `play()` or structural edits.
4. **Reference images:** `tools/render_cycles.py` renders the same view in Cycles for comparison.

Gotchas:
- **GPU timings are noisy** when the user runs other GPU apps (check `nvidia-smi`). Use alternating A/B runs or the
  best of several.
- **In Ultra mode, the GPU idles between 30 Hz redraws** and downclocks, which inflates per-pass times. Measure
  rendering cost with `--cheap-render` instead.
- **The capture waits for the scene to be built** (`instanceCount() > 0` when a test scene or Blender is expected;
  with `--no-test-scene` it captures the empty floor).
- **Robots spawn where the view centre hits** (often on the test rock). The test hook places them at fixed positions instead.

---

### Training side (Python, `tools/train`)

```bash
cd /e/blender_rt && .venv/Scripts/python -I tools/train/check_env.py   # GPU + MuJoCo speed
.venv/Scripts/python -I tools/train/test_env.py                         # environment checks (~1 min)
.venv/Scripts/python -I tools/train/train.py --envs 1024 --minutes 10   # PPO (rsl_rl 6.0); Ctrl+C saves
.venv/Scripts/python -I tools/train/summary.py runs/go2_walk/<run>      # curves: start vs end
.venv/Scripts/python -I tools/train/play.py runs/go2_walk/<run>/model_<it>.pt out.gif
.venv/Scripts/python -I tools/train/export_policy.py runs/go2_walk/<run>/model_<it>.pt   # -> model_<it>.policy
.venv/Scripts/python -I tools/train/parity_check.py      # after the engine's --phys-script drive test
.venv/Scripts/tensorboard --logdir runs                                 # http://localhost:6006
# Menagerie on a fresh checkout:
cd third_party && git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git menagerie
cd menagerie && git sparse-checkout set unitree_go2 unitree_h1
```

- `BrtEnv(task, num_envs)`: N robots stepped on a thread pool (`mj_step(m, d, nstep=decimation)` releases the GIL),
  NumPy for observations / rewards / resets, assembled from the task's building blocks (below). A joint_position
  action turns its motors into torque-limited PD servos (`set_to_position` + `forcerange` = the motor's ctrlrange),
  so the PD runs in C at the physics rate; actions are joint offsets around the keyframe pose x `scale`.
  Visual-only geoms are removed from the training model. Startup events (friction, mass) are drawn per model copy
  (`events.model_variants`), shared round-robin.
- Contacts: `env.contacts(part, against="ground")` counts, per shape of a part, its contacts with another part
  (from each robot's contact list; queries are registered on first use and refreshed with the state).

#### Training tasks (format 2: building blocks, 2026-11-30)

Like Isaac Lab / mjlab's manager-based environments: a task is lists of **terms** per section, each a building block
from the library (`tools/train/mdp/`) with its settings. Nothing about a particular robot is in code: parts are found
by the task's name patterns, joints by the action's pattern, the base by the free joint.

```json
"parts":        {"ground": {"geoms": "^floor$"}, "feet": {"geoms": "^(FL|FR|RL|RR)$"},
                 "base": {"root": true, "exclude": ["feet"]}, "legs": {"bodies": "thigh|calf", "exclude": ["feet", "base"]}},
"actions":      {"joints": {"type": "joint_position", "joints": ".*", "scale": 0.25, "kp": 35, "kd": 0.5}},
"commands":     {"base_velocity": {"type": "base_velocity", "lin_vel_x": [-0.6, 1.0], ...}},
"observations": {"policy": {"base_ang_vel": {"scale": 0.25, "noise": 0.2}, ...}, "critic": {"base_lin_vel": {...}, ...}},
"rewards":      {"track_lin_vel": {"type": "track_lin_vel_xy_exp", "weight": 1.0, "sigma": 0.25}, ...},
"terminations": {"tilt": {"type": "bad_orientation", "max_deg": 70}, ...},
"events":       {"model_variants": 16, "friction": {"type": "friction", "range": [0.4, 1.25]}, "push": {...}, ...}
```

- Each entry's key is a name of your choice; `type` picks the block (defaults to the key). Reserved keys: `type`,
  `weight` (rewards), `scale` / `noise` (observations), `comment`. Other keys are the block's settings, checked
  against its signature: an unknown block, a misspelled or missing setting, a missing weight, an unknown or empty
  part or command, or a term giving the wrong shape is a `TaskError` naming the term, when the task loads (stateless
  rewards and terminations are dry-run on the empty state for that).
- Blocks (`mdp/`): observations base_lin_vel, base_ang_vel, projected_gravity, command, joint_pos, joint_vel,
  last_action, base_height, feet_contact. Actions joint_position (joints pattern or list, scale, offset default / zero,
  clip, kp, kd). Commands base_velocity (ranges, resample_s, zero_prob, min_speed; metrics speed_err / turn_err).
  Rewards track_lin_vel_xy_exp, track_ang_vel_z_exp, lin_vel_z_l2, ang_vel_xy_l2, flat_orientation_l2,
  joint_torques_l2, joint_acc_l2, action_rate_l2, joint_pos_limits, feet_air_time, undesired_contacts,
  is_terminated. Terminations bad_orientation, base_height_below, illegal_contact (time-out is always on: `episode_s`).
  Events: startup friction, add_mass; reset reset_joints_offset, reset_base_velocity; interval push. Isaac Lab's names
  and format 1's names work as aliases.
- Adding a block: a function `fn(env, **settings)` (or a class with `__call__` and `reset(ids)` when it keeps state)
  decorated with `@register("reward")` etc. in the matching `mdp/` module; signatures per kind are in
  `mdp/__init__.py`. What a block can read: `env.base_lin_vel()`, `base_ang_vel()`, `projected_gravity()`,
  `base_height()`, `joint_pos()`, `joint_vel()`, `actions`, `last_actions`, `torque`, `command(name)`,
  `contacts(part, against)`, `part(name)`, `qpos` / `qvel`, `dt`, `rng`.
- Step order: actions -> physics -> terminations -> rewards (weighted x dt, summed) -> commands -> interval events ->
  resets (reset events robot by robot in task order, commands, stateful terms) -> observations. Reset events run
  robot by robot so a seed draws the same numbers as the format-1 environment.
- `observations.critic`: training-only extras for the value network (rsl_rl group `privileged`; without one the critic
  sees the policy group). The policy group is what the engine rebuilds at playback, so it can only use blocks the
  engine knows (`export_policy.ENGINE_OBS`); export refuses others with a clear message for now.
- Format 1 (the first go2_walk layout, runs before 2026-11-30) is upgraded on load (`task_format.upgrade`): same
  parts as its name rules, its `termination` reward weight / dt (format 1 added it once per step, not times dt).
#### Gamepad and demonstrations (phase 2, 2026-12-01)

- Gamepad (`hardware.h/.cpp`, Hardware tab > Gamepad): the first GLFW gamepad is read every frame into channels pad.lx /
  ly / rx / ry (sticks, -1..1, dead zone 0.12, y up), pad.lt / rt (0..1), pad.a / b / x / y / lb / rb / back / start /
  up / down / left / right (0 / 1). They map onto joints like a sensor board's channels; a new mapping from a stick
  gets -1..1 and **rate mode** (the offset from the middle moves the joint at up to Speed, deg/s or m/s; let go and it
  stays; it starts from where the joint is). Saved in blender_rt_hardware.json ("gamepad", mappings' rate / rate_speed).
- Policies (`physics_app.cpp`): with "Drive with keyboard / gamepad", a walking policy follows the left stick
  (forward / sideways) and the right stick (turn) within its trained ranges, eased like the keys; a reach policy's
  target point moves with the sticks (0.25 m/s, kept in its trained box).
- Demonstrations (`demo.h/.cpp`, Robot tab > Demonstrations): Record (while simulating) samples the robot every 20 ms of
  simulated time: base pose (free base from its joint, a fixed base where it is placed), every hinge / slide joint's
  position and speed, the command. Stop (or the simulation stopping / resetting, or the robot going) saves
  recordings/<robot>_<date>.json. The list shows this robot file's recordings; Play replays one on the robot in the
  editor (looping, `setRobotPose`), Delete asks first. The files are what phase 3 (learning from demonstrations) reads.
- Test: `--robot <file> --policy <p> --phys-script drive --phys-play 20 --demo-test` records 6 s while the policy drives,
  stops, loads and replays the file, prints frames / duration / distance moved, deletes the test file. A real
  gamepad is not exercised by the tests (no device): the channel and rate-mode code paths are.

#### Electro runs every trained policy; Continue, Evaluate, CPU use (2026-12-01)

- Policy files format 2 (`export_policy.py`, `src/policy.h`): `base` floating / fixed, `actions` (groups: joint_position
  with kp / kd, joint_velocity with kv, joint_torque; their joints, scale, clip, offsets and the training model's force
  limits), `idle` (motors no group drives: the control training gave them), `obs_joints` / `obs_default` (joint_pos /
  joint_vel), `command` (base_velocity with ranges and min_speed, or target_position with x / y / z ranges and its
  body), `objects` (shape, half size, centre from the robot's start, yaw, fixed, mass, friction, colour; at the
  curriculum level in curriculum.json), the observation terms (body_position with its body, object_position with its
  object). Format-1 files load as one position group. The engine (`physics.cpp` bindPolicy / runPolicy) computes
  base_height, body_position and object_position too, runs fixed-base robots (base from its body), drives each group
  through a motor (PD / speed servo / torque computed by Electro) or a servo of the group's kind (its own gains), adds the
  policy's objects to the scene when none of that name is there, draws a target point (red) and the Robot tab shows
  target sliders (reach) or speed sliders (walk) within the trained ranges. The drive test keeps its commands inside
  them (a balancer told to go sideways, never trained, blew up the physics).
- Parity (`parity_check.py`): each recorded state is set in training's own environment (base, joints, objects;
  a fixed base: objects relative to it), the observation computed by the training code: Go2 walk (actions 1.2e-6),
  balancer (wheel torques, 1.4e-7), arm (fixed base, 4 of 6 motors, target command, 5.5e-7): PARITY OK.
- Bug fixed: joint_position read a position servo's control range (radians) as its force limit (Electro's arm: 1.6
  N m for a shoulder that may give 15): `actions._torque` uses the force range, a plain motor's control range, else no
  limit. The arm then learned in minutes: Electro run (15 min) evaluated at 2.9 cm hand error (was 17 cm).
- go2_cube: `above_object` `while_off` (no reward for a raised foot once on the cube: robots stood on three legs).
- Continue training (Runs): the run's task file as it is now, from the latest checkpoint (`train.py --resume`); the
  curriculum continues from curriculum.json (written whenever it steps). Evaluate (Runs): evaluate.py on 64 robots for
  30 s in the background, kept in the run's evaluation.json and shown under the run.
- CPU use (Run card): all cores, all but one (default) or half (`train.py --threads`); the trainer runs at below-normal
  priority. Measured: 5 of 6 cores 4,142 robot-steps/s against 4,850. The PC crashed three times during long trainings
  (blue screens 0x0A / 0x139: a driver or hardware instability under load, not the load itself).
- Unattended (tests, long runs): `--train-task <file> [--train-minutes N] [--train-resume <ckpt>] [--train-cpu 0-2]`
  (the Start button's code, quits when done), `--eval-run <run folder part>` (the Evaluate button's).

#### Task editor in the Training tab (2026-11-30)

- Every part of a format-2 task is edited in Electro (Training tab > Task settings, `src/gui_task_editor.inc`, included
  by gui.cpp to share its widgets): About (description, robot file), Goal (commands), Rewards (weight on each term's
  row), End conditions (success / failure, hold time), Scene objects, Control (action groups), Senses (policy and
  critic inputs), Randomization, Curriculum, Simulation accuracy (episode length, control rate; physics rate and
  solver iterations: Electro's own settings when "Train with Electro's physics" is on, else the task's), Learning
  (network and PPO settings; dimmed = default, right-click resets). Terms are added from a menu of blocks with what
  each does, removed, renamed (Enter), opened for their settings. "+ New task": blank or a copy of a task, for a robot
  of the scene, the current task's or one in robots/.
- The forms come from the block catalogue (`tools/train/catalog.py`, run in the background once per task into
  runs/_catalog.json): each block's settings with kind (number, range, bool, part, object, body, group, command,
  enum...), default, required flag and explanation (docstring lines, else catalog.PARAM_DOCS), the reserved settings
  per kind (weight, scale / noise, success / hold_s), objects, curriculum and learning settings (train.py's defaults),
  the task's own code blocks (`custom`). A block added to tools/train/mdp shows up with no UI work.
- Checks: a moment (1.2 s) after the last edit the edited document is written to tasks/.editor_check.tmp and built for
  two robots (`catalog.py --check`, into runs/_check.json): "Task checks out: n sensor values, n actions, floating /
  fixed base", or the error, shown at the top and on the term it names (`reward 'bad' (on_object): no part 'nope'`).
  The check's names (parts, groups, bodies, objects, commands) fill the drop-downs.
- Saving: Training::doc() is the task as JSON; the editor changes it and calls markEdited() (the summary flags are
  parsed again); saveTask writes it as it is (format 1 files keep the fixed settings of before).
- Live weights: while training, reward weights stay editable; a change is sent over the link (`WEIGHT <key> <value>`,
  stream.py), applied at once (rsl_env), logged, and written into the run's task.json when training stops.
- The cube task's own rewards became built-in blocks: `above_object` (share of a part's shapes, optionally some of
  them, above an object's top + margin) and `steady_on_object` (on the object x calm body). go2_cube.json uses only
  built-in blocks; `tasks/own_code_example.py` is the example of own code (test_env checks both give the same).
- Tests: `--editor-test go2_cube.json` (new blank balancer task checked, catalogue, check, weight edit + added reward
  checked, a reward naming a missing part reported); `--train-test` edits through the document; live weight checked
  with a short run. UI captures: BRT_EDITOR_OPEN=all / terms, BRT_EDITOR_ONLY=<section title>.

#### Your own code, objects, success, curriculum, learning (2026-11-30)

- **Own blocks** (`"code": ["own_code_example.py"]`, files next to the task; `mdp.load_code`): every public function or
  class defined in them is a block usable by name in any section, like a built-in one (same signatures; an event
  gives `"mode"` in the task or as an attribute). A name that is already a built-in block is refused. Errors name
  the term, the file and the line: import errors (`bad.py: SyntaxError ... line 3`), errors when the term is first
  run at load (`reward 'steady_landing': ZeroDivisionError: division by zero (bad.py line 2)`), wrong shapes. A run
  keeps copies of its code files next to its task.json (train.py), so playback and export use the code it was
  trained with.
- **Objects** (`mdp/objects.py`): `"objects": {"cube": {"shape": "box", "size": [0.6, 0.6, 0.1], "pos": [0.8, 0],
  "fixed": true}}`: box (full size), sphere / cylinder / capsule (radius, length), pos [x, y] resting on the ground
  or [x, y, z], yaw (deg), fixed (a mocap body: placed per robot in the data) or mass (a free joint), friction,
  color. Added to the training model before it compiles (the robot file's keyframes get their pose). Each object is
  a part of its own name (`"against": "cube"`). Reading: `env.body_pos(name)`, `env.object_top(name)`,
  `env.geom_pos(geoms)` (world positions gathered only for what terms asked for), `env.to_base_frame(p)`.
- **Success**: a termination with `"success": true` ends the episode as a success (not a failure: `is_terminated`
  does not count it; `info["success"]`, logged as `/episode/success_fraction`, streamed as `success=`, plotted in
  the Training tab). `"hold_s": t` on any termination: its condition must hold t seconds in a row. PPO gets a
  success as a time-out (rsl_env: bootstrapped from the value of where the robot got to), never as a dead end:
  ending as a dead end cost the robot every reward it would still have collected, so the first go2_cube run learned
  to stand on the cube *without* finishing the 1 s hold (training success 8%, while its noise-free policy succeeded
  99%). A bonus for reaching the goal is the reward block `succeeded` (1 on the step the episode succeeds).
- **Curriculum** (`mdp/curriculum.py`): `"curriculum": {"cube_height": {"setting": "objects.cube.size.2", "start": 0.05,
  "end": 0.3, "step": 0.025, "when": "success", "above": 0.6, "min_episodes": 400}}`. setting: a dotted path into the
  task (list indices as numbers). The value starts at start and steps towards end when the measure over the episodes
  ended since the last check (at least min_episodes) is at least above: success, survival (did not fail),
  episode_length (/ episode_s), reward:<key> (per second). Objects change size / place in every model copy (geom
  size, bounds, start pose, keyframes); a term's setting rebuilds that term (a command draws new targets); reward
  weights and hold_s are read live; startup events and actions cannot change. Values: `/curriculum/<key>`,
  streamed as `curr:<key>=`, shown in the Training tab.
- **Learning** (`task_format.train_cfg`): `"learning": {"actor": [128, 128], "critic": [128, 128], "activation":
  "elu" | "relu" | "tanh", "init_std", "learning_rate", "desired_kl", "epochs", "mini_batches", "steps_per_env",
  "entropy", "gamma", "lam", "clip", "max_grad_norm", "envs"}` over train.py's defaults (rsl_rl's legged-robot
  settings); unknown keys are errors. The run's train_cfg.json is what play.py loads. `envs` is the default robot
  count (train.py `--envs` and the engine's slider, which takes it when the task loads, win). ReLU and tanh
  networks export and run in the engine too (`policy.cpp` Layer::act).
- New blocks: observations body_position (a body or a part's first body, e.g. "hand", in the base frame),
  object_position; command target_position (a point in the base frame, x / y / z ranges, metric pos_err for its
  body); rewards position_tracking_exp / _l2, alive, joint_deviation_l1 (group), base_height_exp (above the ground
  or an object's top), approach_object, on_object (share of a part's shapes standing on an object's top: touching
  it and above its top - tolerance); terminations on_object (share), base_too_far; event reset_object (offsets and
  turn per episode).
- Tasks: `balancer_balance.json` (torque on the wheels, 100 Hz, alive + speed / turn tracking + upright),
  `arm_reach.json` (fixed-base arm, target_position for the profile's hand), `go2_cube.json`
  (walk to a cube and climb on it: approach, front feet up, feet on cube, body over cube, own steady_landing reward;
  success = 4 feet on top for 1 s; the cube grows 5 -> 30 cm by curriculum). Policies using objects or target
  points train but do not export for the engine yet (step 4).
- play.py renders any task: one with a base_velocity command as before (its commands kept inside the task's
  ranges); any other runs six robots as in training, labelled with successes / falls, a target_position point drawn
  as a red ball, objects drawn at the curriculum's level (the robot file's visual meshes plus the task's objects).
  evaluate.py: success / failure / time-out counts and the metrics of a checkpoint.
- Tests: `test_env.py` section 7 (own code and its errors, cube per robot, a Go2 put on the cube succeeds after the
  1 s hold, curriculum steps on the cube and on a command, learning settings). `BRT_SKIP_SPEED=1` skips the speed
  section (e.g. while a training run uses the memory).

#### Robot profiles (2026-11-30)

What a robot is, for training, stored per robot file in `profiles/*.json` (found by its `"robot"` path, relative to
the project when inside it; `BRT_PROFILES=<folder>` elsewhere), written by Electro, read by
`tools/train/robot_profile.py`:

```json
{"format": 1, "robot": "third_party/menagerie/unitree_go2/scene.xml",
 "base": {"body": "base", "floating": true}, "default_pose": {"keyframe": "home"},
 "groups": {"legs": {"control": "position", "joints": ["FL_hip_joint", ...]}},
 "parts": {"base": {"bodies": ["base"]}, "feet": {"geoms": ["FL", "FR", "RL", "RR"]},
           "legs": {"bodies": ["FL_hip", ...], "exclude": ["feet"]}}}
```

- **Guess** (`PhysicsWorld::guessProfile`): the robot file loaded and compiled on its own (as Electro simulates it),
  at its first keyframe (else Electro's starting pose). Base: the world's child with the most bodies; floating if it
  has a free joint. Actuated hinge / slide joints in actuator order: names with "wheel" -> `wheels` (velocity);
  finger / gripper / grip / claw / jaw / thumb / pinch -> `gripper` (gripper); on a floating robot, branches (the
  base's child subtrees) whose lowest collision shape is within 4 cm of the robot's lowest -> `legs`; the rest ->
  `arm` (or `upper_body` when there are legs). Parts: `base` (when its body has collision shapes), `feet` (each leg's
  shapes within 1.5 cm of that leg's lowest point), `legs` (leg bodies minus feet), `wheels`, `fingers` (gripper
  bodies and below), `hand` (the gripper's parent body, else an arm's deepest body). Default pose: the keyframe, else
  the non-zero starting joint values. Shapes without a name are `<body>#<k>` (k-th collision shape of the body,
  model order: the same in Electro's scene model, the exported model and the trainer's model).
- Results: Go2 = legs (12), base, feet FL/FR/RL/RR, legs (identical to the hand-written profile); H1 = legs (10),
  upper_body (9: torso + arms), feet = 3 shapes per ankle, no base part (the pelvis has no collision shape);
  electro_arm = fixed, arm (4), gripper (2), base, fingers, hand = wrist; electro_balancer = floating, wheels (2,
  velocity), base, wheels.
- **Robot tab > Training profile** (`gui.cpp profileSection`, collapsed by default; guessed the first time it is
  opened, or read from its file): base, base part (fixed robots), default pose (a keyframe, or joint values: "Use
  the current pose"), motor groups (name, "Driven by" position / speed / torque / gripper, a checkbox per motor; a
  motor is in one group), parts (name, bodies and shapes with remove buttons, "Leave out the shapes of" other parts,
  **Pick in the viewport**: clicks on that robot add / remove the collision shape under the cursor, Shift+click its
  whole body, Esc stops; `App::profilePick`, `physapp::handleInput` -> `PhysicsWorld::pickShape`: a click on a visual
  part takes that body's collision shape nearest to the hit point). The open part's shapes are outlined in orange
  (`profileOverlay`). Save writes the file (keeping keys it does not know); Guess again replaces the edits.
- **Training** (`robot_profile.profile_for_task`): `"profile": "auto"` (default) finds the robot's profile, a path
  names one, `false` uses none. Its parts come first (the task's own parts add to or replace them), its groups are
  what actions name (`"group": "legs"`), its base body and floating flag set the base (checked against the model),
  its default pose is used unless the task names a keyframe. Parts accept lists of names (`<body>#<k>` for unnamed
  shapes) as well as regular expressions; `ground` defaults to the world body's shapes.
- **Fixed-base robots** train: base readings come from the base body's frame (`base_xpos` / `base_xquat`, gathered
  only for fixed bases), its velocities are zero; events that push the base (push, reset_base_velocity) are refused
  with a TaskError. New actions: `joint_velocity` (velocity servos, gain kv, force limited: wheels) and
  `joint_torque` (motor torque = scale x action, limited to the motor's range). `feet_air_time` works without a
  command (it then always rewards steps).
- Tests: `BRT_PROFILES=<temp> Electro --no-test-scene --robot <file> --phys-script profile` (guess printed, saved and
  read back the same, every part found in the scene's model, a ray at a foot picks that foot: `PROFILE PASSED` for
  Go2, H1, electro_arm, electro_balancer). `test_env.py` section 6: H1 (legs + upper_body groups, 6 foot shapes,
  stands), electro_arm (fixed base readings, 6 motors move), a push on a fixed base refused, electro_balancer with
  speed and torque wheels falls over with zero action after a nudge. go2_walk now uses the profile (group `legs`,
  feet, base; its own `legs` part keeps thighs and shins only) and is still bit-identical to the format-1 code.
  UI capture: `BRT_PAGE=9 BRT_PROFILE_OPEN=<part>` opens the card with that part shown (and outlined).

- **Proof:** the format-1 environment (old code) and the new one, with the format-2 go2_walk.json and with the
  format-1 file upgraded, give bit-identical observations, critic observations, rewards, dones, episode stats,
  metrics and states for 256 robots x 1500 steps of random actions (3062 episode ends, pushes, time-outs). The
  60-minute Go2 policy re-exported with the new code has identical arrays and check samples; engine parity OK
  (actions 1.3e-6); in the engine it walks 0.51, runs 1.00, turns 1.12, sideways 0.37, backward 0.50. Speed is
  unchanged (~14,800 env steps/s calm-ish, 6 threads).
- Speed depends on what the robots do: standing calmly is cheap, a fresh policy flails (many contacts). With
  flailing robots, 1024 envs, 6 threads: ~6,200 env steps/s at the file's 2 ms step, **~9,400 at 4 ms** (the task
  uses `physics.timestep` 0.004, like MuJoCo Playground; stable, same 50 Hz control). Solver iteration limits barely
  matter (Newton converges early); 4 iterations / 8 line-search steps is unstable. Zero action stands at 0.22-0.24 m.
- Training (`train.py`): rsl_rl 6.0 `OnPolicyRunner`, observation groups `policy` (actor) and `policy` +
  `privileged` (critic: true body velocity, foot contacts, height). MLP 512-256-128 ELU, observation normalization,
  PPO with adaptive LR, 24 steps x 1024 envs per iteration (~3 s: ~2.7 s collecting, ~0.4 s learning on the GPU).
  `torch.set_num_threads(1)`. Time limit: `RslEnv.deadline` raises `TimeUp` from step(). Logged: every reward term
  (`/reward/*`), the commands' metrics (`/metrics/speed_err`, `/metrics/turn_err`; streamed to the engine as
  `speed_err=` / `turn_err=`), `/episode/fall_fraction`, plus rsl_rl's Training / Loss / Model curves.
- **First result (10 min, 4.6 M steps, 7,700 steps/s):** reward -0.08 -> 16.9, episode length 185 -> 971 / 1000,
  speed error 0.48 -> 0.14 m/s, falls 6%. play.py: walk 0.5 -> 0.54, run 1.0 -> 0.94, sideways 0.4 -> 0.30,
  turn 1.0 -> 0.95, backward 0.5 -> 0.40 m/s, stand still. Run `runs/go2_walk/20261129_114707`.
- **M3 (60 min, 26.9 M steps, 7,467 steps/s, same task):** reward 3.9 -> 24.4, episode length 989 / 1000, speed
  error 0.35 -> 0.084 m/s, falls 2.8%. play.py: walk 0.50, run 0.98, sideways 0.38 / 0.4, turn 1.08 / 1.0, backward
  0.47 / 0.5, stands still. In the engine (drive test, 2 ms physics): walk 0.51, run 1.00, sideways 0.36, backward
  0.50, turn 0.85 with 0.26 m/s forward drift (weaker than in Python), stands taller (base 0.33-0.34 m); parity OK.
  Run `runs/go2_walk/20261129_133455` (model_1093). Local training is enough for flat-ground Go2: no rental needed.

### Training tab (engine side)

- `train::Training` (in `App::training`, updated every frame before `physapp::update`):
  - **Tasks:** lists `tasks/*.json`; the editable fields are parsed into `TaskSettings`, the rest of the file is kept
    (`ordered_json`, values rounded to 6 digits). Save writes back; Save as writes `tasks/<name>.json` with `name` = file stem.
    Format 2: the fields come from the first block of each type (joint_position kp / kd / scale, base_velocity
    ranges, bad_orientation, base_height_below, friction, add_mass, push); settings of blocks the task lacks are
    hidden and never added, except Random pushes, which adds / removes the push event. The tab shows a one-line
    summary of all the task's blocks. Format-1 files are still read and written in their own layout.
  - **Start:** saves pending edits, opens a listening socket on a free local port, launches
    `.venv\Scripts\python.exe -u -I tools\train\train.py --task ... --envs N --minutes M --stream 127.0.0.1:port --view K`
    hidden (only the log file handle is inherited, not the engine's sockets), output in `runs/_trainer.log` (tail shown).
  - **Link** (`tools/train/stream.py` documents it): HELLO, JOINTS, STAT per iteration, POSE per viewed robot per step,
    LOG, DONE; the engine sends STOP (trainer saves and exits; terminated after 30 s). App exit sends STOP too.
  - **Live view:** K `transient` robots (never saved) placed in a grid at the view centre, posed with
    `PhysicsWorld::setRobotPose` (editor only, `mj_kinematics`), joints matched by name. "Keep in place" removes the
    base x/y motion. Each streamed pose is kept with its simulated time (last 40 s per robot) and the view plays a clock
    over them, blending between the two samples around it (not across an episode reset). Why it looked slow and jerky
    (measured 2026-11-30, Go2 walk, 256 robots, 6 shown): every robot advances only (robot-steps per second / robots)
    steps a second, 0.38x real time here (0.1x with 1024 robots), and the stream stops while PPO updates the network
    (the old view drew the newest pose: slow motion with freezes). **Live view** setting: *Smooth slow motion*
    (default; the clock runs at the measured stream speed, held ~1.5 s of stream behind so the update pauses are bridged)
    or *Real speed (replay)* (the last 6 s replayed at real time, again from the newest when caught up). The Run card
    shows the speed ("each robot learns at 0.38x real time").
  - **Viewport cap while training** (default on, 60 fps; was 30): measured with the same run, 30 fps 4,780 robot-steps/s,
    60 fps 4,957 (no cost), uncapped (~500 fps) about 6x slower training. Test knobs: BRT_TRAIN_FPS, BRT_TRAIN_FULLRATE,
    BRT_VIEW_MODE; `--train-test` prints `TRAINVIEW fps / sim_speed / lag_s` once a second.
  - **Runs:** `runs/<task>/<stamp>/model_*.pt`; Render clip runs play.py (`model_<it>_play.gif`), Open clip / Folder via the
    shell, TensorBoard launches `.venv\Scripts\tensorboard.exe --logdir runs` (or reuses one already listening) and opens
    localhost:6006 once the port answers (checked twice a second, up to a minute; errors in the Runs status line).
  - **Drive in scene** (per run): adds the run's robot where the view centre hits the ground, gives it the run's latest
    policy (running `export_policy.py` in the background first if `model_<it>.policy` is missing or older, log in
    `runs/_export.log`), selects it, turns the first-person walker off and plays.

### Policy playback (engine side)

- `tools/train/export_policy.py` writes `model_<it>.policy` next to the checkpoint (train.py does it after saving):
  line 1 `BRTPOLICY 1`, line 2 a JSON header (robot, joint names in action order, keyframe pose, kp / kd, torque
  limits, action scale / clip, control and physics dt, start height, command ranges, observation layout + per-element
  scales, layers, array list, 4 check samples), then float32 arrays: `obs_mean`, `obs_den` (= std + 0.01, rsl_rl's
  `EmpiricalNormalization`), `w0 b0 ... w3 b3`. The start height is the keyframe's lifted until nothing is in the
  floor (the Menagerie Go2 keyframe has its feet 1.8 cm in the ground).
- `policy::load` (src/policy.cpp) parses it and re-runs the check samples: action error must be < 1e-3 (it is ~1e-6).
- `RobotDesc::policy` (path, saved as `rpolicy` in the physics scene) and `RobotDesc::command` (forward, sideways m/s,
  turn rad/s in the robot frame). `PhysicsWorld::setRobotPolicy` loads the file and sets the joints' starting pose
  to the policy's keyframe; `applyRobotParams` starts a policy robot standing on its position at the trained height.
- `applyControls` -> `runPolicy` for every robot with a bound policy (`bindPolicy` maps joints and motors by name):
  every `round(control_dt / timestep)` physics steps it builds the observation exactly like `brt_env.py`
  (`base_ang_vel` = free joint qvel[3:6] (body frame), projected gravity, command (tiny speeds -> 0), joint pos -
  keyframe, joint vel, last action; times the scales), runs the MLP, clips, targets = keyframe + scale x action. At
  every physics step the motors get `clamp(kp (target - q) - kd qd, +-limit) / gear` (position servos get the target).
  The policy restarts when sim time goes backwards (Reset) or on `resetRobotPose`. `PolicyProbe` keeps the last
  control step (state, observation, action) for tests.
- UI: Robots tab > Policy (pick a run, Use this policy, command sliders, "Drive with keyboard", "Camera follows").
  Keyboard (simulating, robot selected): W / S forward / back, A / D turn, Q / E sideways, Shift full speed; the
  command eases toward the keys (1.5 m/s^2, 3 rad/s^2). The walker gets no input while driving. Camera follow moves
  the orbit pivot by the robot's x/y motion.
- **Measured** (Go2, model_188, engine at 2 ms, `--phys-script drive`): stand 0.0, walk 0.5 -> 0.59, run 1.0 -> 1.00,
  turn 1.0 -> 0.98, sideways 0.4 -> 0.31, backward 0.5 -> 0.49 (Python play.py: 0.54 / 0.94 / 0.95 / 0.30 / 0.40).
  `parity_check.py`: observation terms match to < 1e-7, actions to 1.3e-6 (PARITY OK).

## 7. Architecture

### 7.1 Frame loop (`main.cpp`)

1. Poll GLFW, then drain bridge messages (`handleMessage`).
2. `gui::newFrame()`, then `updateInput()`, which calls `physapp::handleInput` first (picking, dragging, walker)
   and then the camera navigation.
3. `physapp::update(app, dt)`: syncs physics/robot meshes and instances into the Scene (from the state the
   previous frame's step produced; `BRT_PHYS_SYNC=1` steps here instead, for A/B tests).
4. `gui::build()` draws all the UI.
5. `scene.update()`: uploads finished meshes and retires old buffers.
6. Settings: if Ultra mode is on, `performanceSettings(app.settings)` gives a copy with the expensive effects off;
   the user's settings themselves are never modified.
7. `physapp::stepBegin(app, dt)` starts `PhysicsWorld::update(dt)` on a worker (`beginUpdate`, std::async), then
   `renderer.drawFrame(scene, camera, lighting, settings, ui)` records and submits the frame, then
   `physapp::stepEnd` waits (`finishUpdate`). Nothing touches the physics world in between (drawFrame reads only the
   Scene). Measured with 2,000 boxes: 95 vs 59 fps and 50 vs 38 fps (async vs inline, noisy: training ran meanwhile).
8. Capture / test hooks, then the FPS stats.

### 7.2 Renderer (`renderer.cpp`, ~2.4k lines)

GPU-driven meshlets (task + mesh shaders) with per-instance and per-cluster culling, Nanite-style cluster LOD, and
two-pass Hi-Z occlusion. The pass order is roughly:

1. Shadows: four sun cascades (far ones cached) and a local-light shadow atlas of 8×8 tiles of 512 px.
2. G-buffer, early pass, then Hi-Z, then the late pass.
3. Voxel GI clipmaps: four levels of 128³, voxelized, light injected, mipped.
4. AO.
5. Screen GI (`sgi_trace`/`sgi_filter`).
6. Traced reflections (`refl_trace`/`refl_resolve`).
7. Lighting: sun, local lights, LTC rectangles, IBL, GI.
8. Glass / transparency: forward pass, back-face thickness, refraction.
9. Fog (froxels).
10. TAA / temporal upscaling.
11. Bloom, exposure, DOF, motion blur, tonemap, then the UI.

Per-pass GPU timers are kept in `passMs[]`, with names in `Renderer::kTimerNames`.

Caches that depend on scene changes:
- **`scene.version()` is structural.** It covers meshes, materials, static instances and the set of moving
  objects, not their transforms. A change refreshes all shadow cascades, the whole shadow atlas, and the
  occlusion-culling history.
- **Moving objects report old and new bounding spheres** (`scene.takeMovedSpheres()`, merged into one sphere if
  there are more than 64). Only cascades whose depth slice they touch, and atlas tiles whose light range they
  touch, are re-rendered (each tile is cleared and redrawn on its own).

### 7.3 Scene (`scene.*`)

- **Meshes** arrive as unindexed triangle corners via `submitMesh(id, Material, pos, nrm, uv)`.
  - A thread pool welds them, builds the cluster LOD DAG (meshoptimizer clusterlod) and meshlets, and, for ids
    below `kAppMeshBase` (0x7E000000), a **collision shape** for physics (`buildCollisionShape`).
  - The GPU upload happens in `update()`.
- **Static instances** (`setInstances`) come from Blender or the test scene. Identical lists are ignored, since
  Blender resends often.
- **Dynamic instances** (`setDynamicInstances`) are physics objects, robot parts and the physics ground plane.
  - If the set (ids, meshes, looks) is unchanged, only the transforms are patched (`updateDynamicGpu`) and only
    the tail of the instance buffer is uploaded (the `xformVersion_` path).
  - Otherwise there is a full rebuild.
  - `InstanceDesc` can carry its own colour, roughness and metallic (`hasMaterial`), so many objects share one mesh.
- Version counters:
  - `version_`: anything that needs the GPU arrays rebuilt.
  - `structVersion_`: what `version()` returns.
  - `xformVersion_`: transforms only.
  - `collisionVersion()`: static colliders changed.
  - `clearCount()`: the scene was cleared.

### 7.4 Bridge and Blender add-on

- **Transport:** TCP on 127.0.0.1, protocol **9** (`kBridgeProtocol` in `bridge.h`, `PROTOCOL_VERSION` in the
  add-on). **Bump both together** whenever the format changes. The UI warns when Blender runs an outdated add-on,
  and the user must **restart Blender** after reinstalling it.
- **Messages:**
  - HELLO
  - MESH, REMOVE_MESH, INSTANCES
  - CAMERA (includes the pivot, ortho flag and DOF)
  - LIGHTING (sun, world, HDRI, sun angle)
  - CLEAR
  - TEXTURE, REMOVE_TEXTURE
  - LIGHTS (point, spot and area, with orientation)
  - FOG (Principled Volume boxes)
  - VIEW (colour management)
  - EMITTERS (emissive meshes fitted as rectangles for LTC)
- **Add-on side:**
  - It translates material node chains: Image Texture, Separate Color/RGB/XYZ, 2-stop Color Ramp, Mix, Mapping,
    Normal Map incl. DirectX green flip, Glass/Refraction, Principled transmission/alpha, Emission.
  - It fits emissive meshes to rectangles: plane clustering plus a minimum-area rectangle, up to 64 lights.
- **Building the add-on:** `blender --command extension build --source-dir blender_addon/blender_rt_bridge --output-dir dist`.

### 7.5 Settings and UI

- **Settings:** `settings.cpp` registers every user setting once in `settingRegistry`. That one list drives
  `--set`, the ini file and the presets. When adding a setting, add it there.
- **UI (`gui.cpp`):**
  - Dark graphite theme with a blue accent. Text uses Segoe UI Variable, headings Segoe UI Semibold, and icons
    come from the Segoe Fluent / MDL2 icon fonts, merged in (`icon(codepoint)`).
  - The `ui::` widgets (SliderFloat with a filled bar, Checkbox as a toggle switch, ColorEdit3 as a swatch with
    a picker, Combo, DragFloat/3, InputText) give label-left rows. Use them for new settings.
  - `segmented()` is a pill-shaped selector; `helpMarker()` shows a hover tooltip on the previous item;
    `sectionLabel()` draws a small-caps header.
  - **Docking:** `dockHost()` makes a dock space over the window (above the status bar) whose central node is
    see-through (the 3D view). The first time, or after View > Reset layout, `dockLayout()` docks the Outliner
    (top) and Properties (below) on the right; after that ImGui keeps the layout in ui.ini. `g_viewMin/Max` is
    the free viewport area (stats card, navigation gizmo and toasts are placed in it).
  - **Properties** is a dockable window with an icon rail. Tabs are defined by the enum `Category` and
    `kCategories[]`, each tab is a `xxxPage(App&)` function, drawn by `drawPage()`. The pop-out button (or
    View > Pages as panels) opens a page in its own dockable window (`g_popped[]`, title `Name###pageN`);
    the rail then focuses that window. **Training Curves** shows the live training plots on its own.
  - **Tabs** (2026-11-30, laid out like Blender's Properties editor; Unreal's Details panel and Isaac Sim's
    Property panel group the same way: transform, then rendering, then physics), in groups split by a line:
    - Scene look: **Render** (quality preset + cheap rendering, anti-aliasing, geometry LOD / culling, display:
      present mode and view mode, Statistics collapsed), **View** (lens, depth of field, motion blur, navigation
      preferences collapsed), **World** (sun, sky, fog), **Lighting** (GI, reflections, AO, shadows; shadow bias
      collapsed), **Color** (exposure, color management + white balance, grading collapsed, bloom, lens effects).
    - Scene: **Scene** (contents, Blender link), **Simulation** (world: status, gravity, rate, iterations;
      ground; speed (fast-forward); robots (grip assist, servo speed); robot import (collision shapes, URDF
      limits, ROS package folders); sim-to-real; first person collapsed).
    - Selection, shown only while something is selected (`tabShown`; Robot only for a robot): **Object**
      (object: name, shape, transform with Blender-style dimensions, gear, material, visibility; robot: name,
      file, transform, missing parts, visibility, export), **Physics** (rigid body type / mass / damping, the
      Collisions card; robot: its Collisions), **Robot** (servos, policy, motors, joints, loads, plot, sensors).
      A breadcrumb line under the title names the edited item (`selectionContext`). Picking a selection tab with
      nothing selected falls back to Simulation and returns once something is selected.
    - Tools: **Training**, **Hardware**.
  - Removed as duplicates: play buttons (viewport header, timeline), the Add card (Add menu), object / robot lists
    (Outliner), robot import buttons and examples (File > Import, Add > Robot from file / Robot examples), the
    settings save / reset card (Preferences > System), camera view buttons (View menu), the test-scene card, and the
    top bar's Blender status while Blender is not connected.
  - **Preferences** (Edit > Preferences..., Ctrl+,; `preferencesWindow`, like Blender's Preferences window): a section
    list on the left, cards on the right. Interface (resolution scale on top of Windows' display scale, viewport
    overlays), Themes (Blender Dark / Midnight / Graphite: `applyTheme` rebuilds the style from scratch from the
    preset's greys; accent presets and a custom colour: `kAccent` and the theme colours are mutable globals,
    `accentHover()` derives the hover tint), Navigation (orbit and zoom speed, invert wheel, auto perspective,
    3-button mouse and numpad emulation: these were never saved before), Robots (ROS package folders; the robot
    cache: size, open, clear), File Paths (screenshots folder, user data, cache, examples, app and Python folders;
    Browse / Open), System (GPU, Vulkan, driver, physics engine, threads; reset render settings / preferences).
    Saved by themselves to `%APPDATA%\Electro\preferences.ini` when a value changes (not mid-drag); automated runs
    (`--capture`) neither read nor write it. Screenshots now go to Preferences' folder (default
    `<Pictures>\Electro`, `Electro_<date>.png`) instead of the working folder. Captures: `BRT_PREFS=<section 0-5>`
    opens it, `BRT_THEME=<0-2>` picks a theme.
  - **Outliner** (`outlinerWindow`): groups (folders) first, then loose objects and robots (robots open to
    their joints; clicking a joint plots it on the Robots page). Search, group button (Ctrl+G), add menu, eye
    (hide), inline rename (double-click or F2), click / Ctrl+click / Shift+click range selection, drag rows onto
    a group (or onto loose rows / the empty space: out of it), context menus (items: rename, focus, group,
    move to group, duplicate, copy, paste, hide, delete; groups: rename, select, hide, ungroup, delete with
    contents). Clicking a group selects its items (move them together). The eye column is drawn over the
    rows' span: rows ignore clicks while an eye is hovered (`rowClickable`). Which panels are open is saved in
    ui.ini (`[Electro][Panels]`, a settings handler).
- **Overlays:** physics selection box, grab line and walker crosshair (`physicsOverlay`), the navigation gizmo,
  the stats card and toasts.

### 7.6 Physics (`physics.h/.cpp`, MuJoCo 4.0.1)

`PhysicsWorld` is the engine's own interface. Only `physics.cpp` knows about MuJoCo.

- **Objects:** box, sphere, capsule and cylinder; dynamic, static or kinematic (a mocap body); with mass,
  damping, start velocity, collisions and a look (colour, roughness, metallic).
- **Collisions** (Physics tab of a selected object, "Collisions" card, like Blender's rigid body Collisions panel; all
  applied live in `patchModel`, no recompile):
  - On / off; **collections**: 20 toggles (click: only this one, Shift+click: add / remove). `collisionGroups` bits
    become MuJoCo `contype = conaffinity`, so two geoms collide exactly when they share a bit (MuJoCo's rule is
    `(ct1 & ca2) | (ct2 & ca1)`). The ground, the walker and the scene pieces are in all 20 (`kAllCollisionGroups`);
    robots keep their file's bits (collection 1 for most files).
  - Friction; bounciness (contact damping ratio `1 - 0.96 b`, time constant `0.02 - 0.012 b`); **stiffness** (x the
    default: the time constant / sqrt(s), stiffness being 1/tc^2); **spin friction** and **rolling resistance**
    (MuJoCo's torsional and rolling friction: condim 4 / 6 only when set, so defaults cost nothing).
  - Robots (Physics tab of a selected robot): collections (anything but "1 only" replaces the bits of every colliding
    part), stiffness and friction, both x the file's values (`Impl::geomFric0 / geomTc0 / geomWidth0 / geomType0 /
    geomAff0`, captured in `mapRobots`, applied in `applyRobotParams`). Stiffness also divides the solimp width:
    files with soft feet (Menagerie's Go2: `solimp="0.015 1 0.022"`, impedance reaching 1 only 22 mm deep) sink
    because of that width, not the time constant.
  - Saved as `ocoll` / `rcoll` lines (only when not default). Multi-edit copies the changed setting.
  - Test: `--no-test-scene --robot <go2 scene.xml> --phys-script collision --capture-frames 1500` (`COLLISION
    PASSED`): same collection rests on a block, another collection falls through it, rolling resistance (0.01 m)
    stops a ball (1.5 m vs 4.3 m in 3 s), 0.05x stiffness sinks a box 0.74 mm (vs 0.05 mm), save + open, and the
    Go2 at 5x: its feet stop sinking (5.5 mm -> 0) while still carrying its weight. (Resting objects sleep and list
    no contacts: measure their height.)
- **The model:**
  - `buildXml()` generates MJCF for the objects, the ground plane and the walker.
  - Static scene pieces (thousands) and robots are added through the **spec API** inside `compileModel()`.
  - Option: the `implicitfast` integrator, an elliptic friction cone, 64 MB of working memory, and
    **sleeping on** (`settings.sleep`).
- **Background compile:**
  - `requestCompile(fresh)` runs `compileModel` with `std::async`. Parsing, compiling and `mj_makeData` all happen
    on the worker.
  - `pollCompile()` swaps the new model in via `applyModel()`. When `fresh` is false, the motion is carried over:
    objects by id, robot joints by name, and the walker.
  - Only one compile runs at a time; edits made meanwhile queue another (`again`).
  - Old models are freed on a detached thread.
- **Edits that need no recompile:** `patchModel()` writes parameters in place: friction, solref, mass (plus
  `mj_setConst`), damping, gravity, timestep, iterations, ground; editor poses; robot placement, starting pose and
  gains.
  - `structureKey()` decides whether a recompile is needed. It hashes the object ids, shapes, sizes, types and
    collide flags, the robot ids and paths, the walker, the ground, scene collision, sleeping and the scene-piece
    version.
- **State machine:** Edit, then Playing / Paused.
  - `play()` from Edit compiles fresh with the walker, and stepping waits for that model (`startPending_`; the UI
    shows "STARTING...").
  - `reset()` returns to the editor poses.
  - The model is kept current in Edit too, for picking.
- **Stepping:**
  - Real-time mode uses a fixed timestep (default 2 ms) with an accumulator, at most 0.1 s per frame.
  - Max-speed mode (`settings.maxSpeed`) steps until the frame budget runs out (`1000/renderHz` minus the rest of
    the frame).
  - Statistics: `stepsPerSecond()`, `realtimeFactor()`.
- **Static scene collision** (`physics_mesh.cpp` builds the shapes, `physics_app.cpp:buildScenePieces` places them):
  - Every render mesh is split into connected parts.
  - A convex or lumpy solid part becomes one convex hull. The test is a concavity depth below 8%, or a fill above
    0.25 with depth below 35%. Parts smaller than 1.2 m also become one hull.
  - A concave part becomes slab patches: neighbouring near-coplanar triangles within 23°, extruded backwards.
  - Pieces are sanitized: flat ones get thickness, line-like ones are dropped. At most 12,000 pieces.
  - The tunnel scene gives about 8,000 pieces and a ~0.35–0.8 s compile, which runs in the background.
  - The pieces are rebuilt 0.3 s after the scene stops changing.
- **Walker:** a capsule on x/y/z slide joints with priority=1 and condim=1. It is driven by a horizontal velocity
  controller with a force cap (so heavy objects resist), can jump, and detects ground contact.
  - Spawning tries, in order: under the camera, in front of the pivot, at the pivot, the scene centre.
  - It prefers indoor spots (scene geometry above), needs headroom, and uses the ground plane last.
- **Grabbing:** a critically damped spring on the grabbed point, through `xfrc_applied`, with a force cap.
  Kinematic objects follow the mouse exactly. Robot parts use `beginGrabBody`, with the spring sized by the
  robot's mass; the grabbed body is found again by name after a model swap.
- **Robots:**
  - Robot files go through `loadRobotSpec` (physics.cpp) everywhere. `.xacro` is refused with a hint. URDFs:
    `urdf::prepare` resolves `package://<pkg>/` (`urdf::findPackage`, below) and
    relative mesh paths to absolute, drops visual meshes MuJoCo cannot read (.dae), copies visuals to collisions for
    links without any, and adds `<mujoco><compiler strippath=false discardvisual=false fusestatic=false boundmass
    boundinertia>`. Then on the spec: visual geoms get no mass, a body with visuals hides its colliding geoms (group 3),
    every body gets its compiled mass / inertia written in (`explicitinertial`, so the child's compiler options do not
    matter after attach), joints whose zero sits on a limit start mid-range (`RobotDesc::initPose`), and a URDF
    without actuators gets a position servo per hinge / slide (kp = I (2 pi 8 Hz)^2 from `dof_M0`, kv critical,
    ctrlrange = joint range). The toast lists what was guessed. URDF robots are named after the file.
    URDF links get contact excludes with their parent link (MuJoCo's parent filter skips world-welded parents, so
    a fixed base plate would lock the first joint).
  - `addRobot` lifts the placement so no colliding geom of the starting pose is below the robot's origin
    (`geom_aabb` at the start pose); saved scenes keep their saved positions.
  - Robots tab: while editing, a position servo's slider also sets that joint's starting pose (visible at once).
  - Robot mesh normals (`geomMesh`): always Electro's own, like Blender's "Smooth by Angle": every triangle corner
    averages the triangles around that point (welded by position) within 30 degrees of its own triangle, weighted
    by their corner angles (`smoothMeshNormals`). MuJoCo's own (files without normals) average every face and bend
    flat CAD faces toward the faces across hard edges: dark smears on long thin triangles. Files' own normals are
    not better: Menagerie's Go2 OBJs are smoothed across hard edges too (smears around its lettering and dents).
    A/B captures: `BRT_FILE_NORMALS=1` (the file's / MuJoCo's), `BRT_SMOOTH_ANGLE=<deg>` (negative: MuJoCo's).
  - Robot textures: a material's 2D `mjTEXROLE_RGB` (or RGBA) texture on a mesh with texcoords is uploaded once per
    (file, texture name) as TextureManager id `kRobotTextureBase + n` (`App::physTextures`); the mesh gets UVs
    (`geomMesh(..., &uv)`, MuJoCo texcoords already address rows top-down: no flip) and its own mesh key per texture.
    Primitives with textures (MuJoCo's generated mapping) stay untextured. Tested: MuJoCo's cards model, an
    asymmetric test texture (upright, not mirrored).
  - URDF `.xacro` and COLLADA: `urdf::prepare` runs `tools/xacro_expand.py` (default args) and `tools/dae_to_obj.py`
    through the project .venv (hidden, waits, cached in %TEMP%\blender_rt_urdf by file time stamp). A `.dae` visual
    becomes one `<visual>` per material with its diffuse color; collisions use the all-in-one OBJ. Handles
    triangles / polylist / polygons, node transforms, unit, Y_UP / X_UP. Tested with a synthetic xacro package
    (include via $(find), macro, properties) and a cm / Y_UP two-material mesh.
  - Physics floor: 1 m grid texture (`kGroundTexture`, lines every metre, faint every 25 cm), UV = world x / y.
  - Close-up shadows: the camera's orbit distance (`CameraInput::focusDistance`) caps the first cascade at
    max(1 m, 1.6 x distance), so centimetre parts get ~1 mm shadow texels instead of ~6 mm.
  - `addRobot(path, pos)` validates by loading and compiling the robot alone (errors in a toast, nothing added); a
    robot that still breaks the scene compile shows "failed" plus the error in the Robots tab. `compileModel` attaches every top body of the file
    under a frame (`mjs_attach`), prefixing names with `r<id>/`; unnamed roots are named `r<id>/rootK`.
  - `mapRobots()` builds a `RobotInfo` per robot: bodies via `body_rootid`; joints; actuators found by name
    prefix, or through their joint or tendon (each classed as torque motor, position servo or velocity servo from
    the gain and bias types); named sensors; and visual parts (geom groups 0–2 with their material colour and
    MuJoCo 4 PBR roughness and metallic).
  - `applyRobotParams()` applies placement (root free joints through `qpos0`, fixed bases through `body_pos`),
    the starting pose (`qpos` only: MuJoCo measures hinge / slide angles from `qpos0`, so writing the pose into
    `qpos0` made it the zero pose; fixed), and gain overrides. Position servos without a command hold the
    starting pose (`holdTarget`).
  - `applyControls()` writes `d->ctrl` from `RobotDesc::ctrl`.
  - The child file's `<option>` (for example its timestep) is ignored: the parent's wins, and MuJoCo prints an
    "Attach conflict" warning to stdout.
- **Gears** (`ShapeType::Gear`, `GearParams` on the object):
  - Involute spur gears (teeth, module, thickness, pressure angle, bore, backlash). One render mesh per tooth shape
    (`buildGearMesh`); collision = hub cylinder (root radius, geom `g<id>`) + one convex mesh geom per tooth
    (`gearToothOutline`, a shared `tooth<id>` mesh asset). Gears drive each other **only through tooth contacts**.
  - Axle: Fixed = hinge about local Z at the editor pose (`Map::hinge`; pose = body_pos/quat x hinge angle);
    Free = free joint. Motor on fixed axles: `velocity` actuator (target rpm, torque limit) or `motor` (torque),
    actuator `m<id>`, ctrl written in `applyControls`, gains/limits patched live.
  - `meshWith`: a gear placed by "Add meshing gear" keeps centre distance m(z1+z2)/2 and the tooth phase to its
    partner while editing (`solveGearMeshes`, run from `prepareGears` in `ensureModel`); dragging it slides it
    around the partner.
  - **`diagexact` is enabled whenever the scene has gears.** MuJoCo's default constraint diagonal estimate uses
    each body's translational weight, which is ~0 for a gear on a fixed axle; the contact regularisation then
    vanishes and Newton / CG blow up (huge forces at ~0 penetration). PGS survived it; `diagexact` fixes it.
  - Small gears (under ~17 teeth at 20°) interfere with big ones (no undercut root is modelled): `gearsInterfere`
    warns in the UI. `gearSafeRpm`: above it a tooth moves more than a fifth of a pitch per step.
- **Persistence (`physics_io.cpp`)** uses line records: `world`, `player`, `perf`, `robot` (+ `rpose`/`rctrl`/`rgain`),
  `object` (+ `gear` after a gear object; its partner is stored as a 1-based list position since ids are renumbered).

### 7.7 Physics app glue (`physics_app.cpp`)

- `update()`:
  - Rebuilds the scene colliders when the scene changes, then steps the physics.
  - Puts the first-person camera on the walker.
  - Makes sure render meshes exist: **one per distinct shape and size** (the key ignores the look), plus one per
    distinct robot part (a model mesh by file path plus mesh name, or a primitive by kind and size).
  - Builds the dynamic instance list and calls `setDynamicInstances` only when it changed.
- `handleInput()`:
  - Picking with `raycast` (objects and robots).
  - Editor dragging on a horizontal plane (Ctrl for a vertical one), changing the placement pointer.
  - Grabbing during the simulation.
  - The walker's keys (blocked only while a text field is being edited).
  - The editor camera's arrow-key flying.
- `handleKey()`: P (play/pause), Esc (stop or deselect), Del/X (delete), Shift+D (duplicate), the editor's Ctrl
  shortcuts (undo, redo, copy, cut, paste, duplicate, select all), H / Alt+H (hide / show), F (frame).

### Editor (`editor.*`)

- **Undo / redo** needs no calls from the editing code: `editor::tick()` (start of `physapp::update`) compares
  the scene with the last recorded state once nothing is being edited (no mouse button held, no active widget,
  no gizmo or viewport drag) and, if it differs, pushes that state with a label from the difference ("Move
  Box.003", "Delete 3 items"). Snapshots hold every object and the saved (non-transient) robots, plus the
  selection; `PhysicsWorld::restoreEditorState()` puts one back exactly (ids included). Up to 200 steps. Not
  recorded while simulating (edits made then are adopted on Stop). Joint poses streamed from a connected
  microcontroller are not undo steps. `PhysicsObject` has `operator==`; robots are compared without `command`.
- **Selection:** `App::selectedBody / selectedRobot` stays the active item (the pages edit it);
  `editor::State::bodies / robots` hold the whole selection. Code that sets the active item directly selects just
  that item (`syncSelection` notices). Use `editor::select(app, body, robot, Pick::...)` for multi-selection.
- **Group moves:** the gizmo and viewport drags move the active item; `beginGroup` / `moveGroup` move the rest
  by the same offset (rotations turn them around the active item).
- **Snapping:** `editor.snap`, `snapMove`, `snapRotDeg`. World axes snap the position onto the grid, local axes
  snap the distance moved; rotations snap the angle.
- **Clipboard:** copies of the objects / robot descriptions; each paste lands 0.5 m further along X and Y.
  Pasted / duplicated names are made unique (`Box.007`, `go2 (2)`); `addObject` / `addRobotCopy`.
- **Hidden** (`PhysicsObject::hidden`, `RobotDesc::hidden`, saved): not drawn, not pickable, still simulated.
- **Multi-edit (2026-11-30):** with several items selected, a field changed in Properties changes every selected
  object (`propagateEdits` in gui.cpp, `gui::multiEdit` for tests): position and rotation move them all by the same
  amount, other fields are copied, only the fields that changed (and the size only between objects of the same
  shape; gear parameters except `meshWith`); the name stays per object. Robots: position / heading move every
  selected robot and object; a robot-wide servo preset goes to every selected robot.
- **Scale tool (R, 4th toolbar button):** `tgizmo::Mode::Scale`, handles `kScale` 10-12 (axis squares) and
  `kScaleAll` 13 (centre ring); `scaleBegin` / `scaleApply` resize box half sizes, sphere radius, capsule / cylinder
  radius + half length, gear module; other selected objects scale about the active one. Ctrl: 0.1x steps.
- **Box select:** a left drag on empty space with the Select tool (`App::boxSel`); Shift adds, Ctrl removes.
- **Right-click menu** in the viewport (`##vpctx`): Add (at the clicked point), Paste, Duplicate, Copy, Group, Hide,
  Frame, Delete, 3D cursor tools, Select all / none. A right *drag* still looks around (it opens only on a click).
- **3D cursor** (`App::cursor3d`, red / white ring): Shift+right-click places it; new shapes and imported robots
  appear there while it is in view (`spawnPoint`), else where the camera looks. Saved in scene files.
- **Groups:** `folder` on objects and robots (saved, undoable); a group exists while it has items.
  `groupSelection`, `moveToFolder`, `selectFolder`, `renameFolder`, `ungroup`, `deleteFolder`.
- Undo / redo also work while simulating (deleting, adding, renaming during Play); a restored object comes back
  at its editor pose.
- Test of the Outliner through real input: `--robot <go2 scene.xml> --phys-script outliner --capture-frames 360`
  injects ImGui mouse / key events (`gui::setTestInput`, positions from `gui::outlinerSpot`) and calls the GLFW
  key callback; prints `OUTLINER PASSED`.
- Test: `--grid 1 --phys-script editor --capture x.bmp --capture-frames 90` prints `EDITOR ... ok` lines and
  `EDITOR PASSED`.
- **Joints while simulating:** the Robots page's joint sliders stay live during Play. A joint with a position servo
  gets its command (`ctrl`); otherwise `RobotDesc::jointTarget` (not saved, cleared on Stop): torque motors get a
  critically damped PD torque at 6 Hz from `dof_M0` (clamped to the motor's range), joints without a motor are
  set directly. "Let go" releases them. Disabled while a trained policy drives the robot. Test:
  `--robot <go2> --phys-script simjoint` (`SIMJOINT ... ok`).
- **Grasping (2026-11-29)**, for any robot, not one model:
  - *Servos added to URDFs without motors* (`loadRobotSpec`): stiffness is the largest of an 8 Hz response for the
    joint's inertia, holding its subtree plus a 0.3 kg payload within ~1 degree / 2 mm, and on the last joint of a
    chain (a finger) a ~15 N squeeze; armature is added so stiff servos on light parts stay stable (<= 0.3 rad a
    step at 250 Hz); critically damped. The old inertia-only servos gave a finger ~0.01 N*m: nothing was held.
    `BRT_OLD_SERVOS=1` brings them back for A/B tests.
  - *Servo speed* (`PhysicsSettings::servoSpeed`, Physics page): position-servo commands ramp at 2 rad/s / 0.3 m/s
    x the factor (0 = instant) from where the joint is (`RobotRt::servoCmd`); skipped for policy-driven robots. A
    step command used to throw the arm hard enough to tear a held 1 kg object out of the grip.
  - *Grip assist* (`gripAssist`, `noslipIterations`, saved as `grip` in scene files): for fixed-base robots only
    (`gripContacts`: no free joint), robot collision geoms get condim 4 (torsional friction), friction >= 1, solref
    0.005, solimp 0.95/0.99, and the scene gets impratio 10 and MuJoCo's no-slip pass. Legged robots keep the
    contacts their policies were trained with.
  - *URDF `<mimic>`* becomes a stiff joint equality (q = offset + multiplier * q_other); the mimicking joint gets no
    motor.
  - Test: `--no-test-scene --robot tools/tests/grip_test.urdf --phys-script grip --capture-frames 2400` (a gripper
    with a mimic finger lifts a 5 cm cube 15 cm; `BRT_GRIP_OFF=1`, `BRT_GRIP_SPHERE=1`, `BRT_GRIP_MASS=1.0`). Results:
    before: dropped; now held with 0-1 mm slip with grip assist (0.2 kg cube, 0.5 kg ball, 1 kg cube).
- **ROS packages (2026-11-30, `urdf_fix.cpp`):** `package://<name>/` and xacro `$(find <name>)` go through
  `urdf::findPackage`, in order: remembered packages (`%APPDATA%\Electro\ros_packages.txt`: `package <name> <folder>`
  and `folder <path>` lines; `BRT_ROS_PACKAGES=<file>` overrides it, tests use that), above the file (the old walk
  up), near it (the folder two levels above, not the drive root or the home folder, scanned 4 levels down for
  package.xml `<name>`s), the robot folders (5 levels), `ROS_PACKAGE_PATH` (3 levels) and `AMENT_PREFIX_PATH`
  (`share/<name>`). Scans skip hidden / build / node_modules / AppData folders, stop at 40k entries and are cached;
  what a scan finds is remembered. Import (`physapp::importRobot`) asks for each package `urdf::missingPackages` cannot
  find with Windows' folder picker (`gui::pickFolder`, IFileOpenDialog; not in capture / test runs);
  `urdf::locatePackage` takes the package folder or any folder holding it (that one also becomes a robot folder).
  Parts whose mesh is still missing are left out so the robot loads anyway; `urdf::report(path)` keeps the missing
  packages / parts of the last prepare, shown on the Robots page ("Missing parts", Locate... re-reads the robots via
  `PhysicsWorld::reloadRobotFiles`). Import > ROS package folders lists / adds / removes robot folders. Xacro:
  `tools/xacro_expand.py` takes `--pkg=<name>=<folder>`; when it reports "ROS package 'x' not found", prepare finds
  x with the full search and runs it again. Test: `--no-test-scene --phys-script rospkg` (`ROSPKG PASSED`; builds
  its folders in `%TEMP%\electro_rospkg_test`). `BRT_PAGE=<n>` opens a Properties page for UI captures (`Category`: 6 = Simulation, 7 = Object, 8 = Physics,
  9 = Robot), `BRT_SCROLL=<px>` scrolls it,
  `--phys-script select` selects the first object (or robot).
- **Robot test set (2026-11-30):** `--robot <file> --phys-script robotcheck` loads one robot and prints ROBOTCHECK
  lines: load (parts, joints, motors, sensors, mass), missing parts (`urdf::report`), and after 10 s of simulation:
  no "unstable" warning, the base within 20 m, the strongest contact under 50x the robot's weight and no overlap over
  1 cm, plus every joint's final position. `BRT_XACRO_ARGS="name:=value ..."` passes xacro arguments (until the
  import lets you choose them). Run once on 11 robots (downloaded to %TEMP%, then deleted with their cached
  conversions): Go2, H1, Braccio, UR5e (ROS xacro, `name:=ur ur_type:=ur5e`), Franka FR3 (xacro), Robotiq 2F-85
  (xacro), TurtleBot3 Burger (URDF), ANYmal C, Kinova Gen3 (ROS xacro `dof:=7`, and Menagerie MJCF), Shadow Hand.
  All load with every part found; all pass except ANYmal C, which, collapsed without a controller, sinks a shank
  17 mm into the floor (normal forces, soft contact under 45 kg). Fixed on the way:
  - **Parts touching at rest** (`excludeTouchingAtRest`, every robot, MJCF too): pairs of the robot's bodies in
    contact at the zero pose or the start pose get a `<exclude>` (MoveIt's "default" collisions). Before: the Robotiq
    four-bar (fingertip vs inner knuckle, 7 mm) pushed with 1.2 kN, the Menagerie Gen3's base vs shoulder (12 mm)
    with 1.4e8 N.
  - **Wheeled URDF robots** (a root link named like `base_footprint`, or hinge joints named `*wheel*`) get a free
    root joint, and their wheel joints speed motors (kv = 0.3 x robot mass, range +-URDF velocity or 10 rad/s). Before:
    TurtleBot3 was bolted to the world and the floor pushed its wheels with 2.8e14 N.
  - **xacro on Windows:** `$(find)` returns forward slashes (Franka pastes it into a Python string: `C:\Users` made a
    `\U` escape error).
  - Left: xacro files whose arguments have no usable default (UR's `ur_type` = ur5x, which has no config; Kortex's
    `dof` = "") need the import to ask for arguments (roadmap step 6); TurtleBot3's URDF carries literal
    `${namespace}` in its link names (a template its ROS launch file fills in).
- **Robots load in the background (2026-11-30):** the UI's imports (`physapp::importRobotAsync`) and File > Open /
  Revert (`openSceneFileAsync`) run `urdf::prepare` for the robot files (xacro, COLLADA, collision split: the slow
  part, cached) on a worker thread first (`afterRobotFilesReady`, batches one at a time in order, polled in
  `physapp::update`), then add the robot / open the scene on the main thread from the cache. Before, the first
  load of a URDF froze the window for its whole preparation. `urdf::progress()` (robot, stage, done / total, set by
  `prepare`) feeds a card at the top of the viewport (`loadingCard`: stage, count, bar, seconds, queued batches).
  Tests keep the synchronous `importRobot` / `gui::openSceneFile`.
- **Robot cache cleanup:** `urdf::cleanCache(30 days, 2 GB)` runs at start on a worker thread (not in automated runs):
  entries are touched when reused (collision pieces, expanded xacro, converted COLLADA), so it removes what was not
  used for 30 days, then the oldest while over 2 GB. A cached collision entry whose piece files are not all there is
  recomputed. `prepare` deletes older prepared copies of the same robot right away (hour-old `<stem>_<tag>.urdf`).
  Preferences > Robots shows the size and clears it. `BRT_ROBOT_CACHE=<folder>` points the cache elsewhere (tests).
  Test: `BRT_ROBOT_CACHE=<empty temp> BRT_TEST_ROBOT=<urdf> --no-test-scene --phys-script asyncload` (`ASYNCLOAD
  PASSED`: Braccio at "Detailed", 58 frames drawn while it prepared, slowest 58 ms; the progress showed the split;
  a 40-day-old entry removed, the rest kept; a deleted piece recomputed; Clear empties the cache).
- **Optimized collision shapes for imported robots (2026-11-29, `convex_decomp.*`):** `urdf::prepare` splits every
  STL / OBJ collision mesh (the file's own, or the copies made from visuals) into convex pieces that follow the part's
  shape, then writes one `<collision>` per piece (same origin and scale). Algorithm (V-HACD-like, our own code): solid
  voxelization (dense triangle samples + flood fill from a 1.5-voxel padding), split the most concave piece by the
  best of up to 36 axis-aligned planes (concavity = hull volume of the boundary voxel centres minus the voxel volume),
  until every piece is under the concavity limit or the piece budget is used; each piece's hull comes from the real
  surface samples in it plus points on its cut faces, reduced by a progressive hull (axis extremes, then the point that
  sticks out farthest) to the point budget. Hulls: exact quickhull on integers (`cdecomp::quickhull`, coordinates
  quantized to 2^18). Presets (`PhysicsSettings::collisionDetail`, "Collision shapes" in the Robot grasping card,
  saved as `coll`): 0 single hull, 1 fast (32 voxels, 8 pieces, 24 points), 2 balanced (48, 16, 32), 3 detailed
  (72, 32, 48). A one-piece result keeps the original mesh. Parts run in parallel (one thread each, batches of the
  core count); results cached in `%TEMP%lender_rt_urdf\collision` (key: path, size, time, params). Braccio: 8 parts
  in ~0.2 s (CoACD needed 14-90 s per part), 34 pieces, 100% of the surface covered, 20-80% less volume than one hull
  per part, 0.16 ms physics a frame. Benchmark: `tools/tests/decomp_bench.cpp` (build line in the file).
- **Seeing what physics does (2026-11-29):**
  - *Contacts* (left toolbar under the collision toggle, View > Contacts and forces): `PhysicsWorld::contacts` lists
    every contact (point, normal, pressing and friction force from `mj_contactForce`, overlap, sliding speed from
    both bodies' point velocities, and which objects / robots touch); `contactOverlay` draws a dot and an arrow along
    the push on what a robot touches (length 1.1 cm x cbrt(N)), newtons on robot contacts; orange robot, blue
    others, red overlaps > 6 mm.
  - *Physics warnings* (`PhysicsWorld::health`, `healthPanel`, bottom left of the viewport while simulating, View >
    Physics warnings): plain-words issues with what to select: parts sinking into each other (> 6 mm), a held object
    slipping (>= 2 robot contacts, not resting on anything, sliding > 2 cm/s), a joint forced against its limit
    (active limit constraint, not where its servo was sent), a servo that cannot reach its target (> 5 deg / 8 mm off,
    not moving, nothing touching below its parent: grips are not faults), a motor at its maximum force, instability
    (MuJoCo's bad-acceleration reset, or a body faster than 60 m/s). Events show at once and stay 4 s; states need
    0.3 s and stay 1.5 s. Policy-driven robots are skipped for motor warnings.
  - *Joint loads* card (Robots page while simulating): each motor's force / torque now against `RobotActuator::
    maxForce()` (forcerange, or a torque motor's control range x gear; Electro's own servos have none), red at the
    maximum, orange when its joint is on a limit (`jointLimitActive`).
  - Test: `--phys-script grip` prints `HEALTH` lines during the lift (`BRT_GRIP_MASS=5`: slipping;
    `BRT_GRIP_VIEW=1`: contacts on; `BRT_GRIP_STOP_AT=<s>`: pause there for a capture).
- **Sim-to-real (2026-11-29):**
  - *URDF limits* (`PhysicsSettings::urdfLimits`, Physics page "Sim-to-real"): `<limit effort velocity>` is read while
    loading (`g_urdfLimits`, next to the mimic parse); effort becomes the added servo's forcerange, velocity its
    speed limit (`RobotActuator::urdfEffort / urdfVelocity`).
  - *Servo model* (`applyControls`, position servos on hinge joints, not for policy robots): command delay (queue) ->
    deadband (small command changes ignored) -> speed limit (ramp) -> gear backlash (no push inside the free play:
    ctrl = q + error shrunk by half the backlash) -> torque limit falling linearly with speed to 15 % (forcerange
    written into the model each step; the model's own range restored without a preset).
  - *Presets* (`ServoPreset`, `servo_library.*`): built-ins (SG90, MG90S, MG996R, DS3218, Braccio SR431 / SR311,
    Dynamixel XL430) from typical datasheets; the user's own in `%APPDATA%\Electro\servo_presets.txt` (Servo Library
    window: New, Duplicate, Delete, edit in hobby units kg*cm, s/60 deg, deg, ms; renames follow into robots; tests
    never write it). `RobotDesc::servoPreset` (whole robot) and `jointServo` (per motor) are saved (`rservo`,
    `rjservo`) and undoable; Robots page "Servos (real-world behaviour)" card. Braccio base step (1 rad): SR431 95 %
    in 0.25 s within its 0.5 deg deadband; SG90 / SR311 (too weak for the base) overshoot ~33 deg.
  - *Sensor noise / delay* for trained policies (`sensorNoise` x the training noise per observation term, now in
    the .policy header as `noise`; `sensorDelayMs`): the Go2 still walks, turns and strafes at 1x noise + 20 ms.
  - *One model for Electro and the trainer:* `PhysicsWorld::exportRobotModel` writes the robot file as Electro
    simulates it (URDF fixes, servos, collision pieces, gripContacts; the file's world geoms replaced by Electro's
    ground named "floor"; options reset to MuJoCo's defaults then Electro's timestep / gravity / iterations /
    implicitfast / elliptic, grip options for fixed-base robots - Electro never used a robot file's own <option>,
    e.g. the Go2's impratio=100; asset folders absolute). Training tab "Train with Electro's physics" (default on)
    exports to `runs/_electro_models/<task>.xml` and passes `train.py --model`, which stores `model` in the run's
    task.json; `brt_env.build_model` then loads it and skips the task's physics overrides. Robots page: "Export as
    Electro simulates it...". Check: `tools/train/compare_physics.py <ckpt> <model.xml>`: the Go2 run 20261129_133455
    walks 0.45 m/s / turns 1.00 rad/s as trained, 0.50 / 1.10 with Electro's model, and 0.51 / 1.12 in the engine:
    the export reproduces the engine within 2 %; training with it removes the difference. (The old 0.85 rad/s
    turning gap no longer shows: the engine turns 1.12 rad/s.)
  - Tests: `--phys-script export` (BRT_EXPORT_OUT), `--phys-script servo2` (BRT_SERVO_PRESET), `BRT_SENSOR_NOISE` /
    `BRT_SENSOR_DELAY` with the drive test; scenefile covers the servo fields.
- **Physics thread, determinism, recording (2026-11-29):**
  - `PhysicsWorld::startThread`: a persistent thread wakes every ~0.8 ms and calls `update(dt)` with the wall time
    since its last call (fixed-size MuJoCo steps owed by real time), so physics never waits for frames. The world is
    shared through `frameLock`: main.cpp takes it before the loop; `physapp::stepBegin` releases it while the frame
    renders, `stepEnd` takes it back (input callbacks, update, GUI all run under it). `BRT_PHYS_SYNC=1`: no thread.
  - Determinism: Play from the editor recompiles fresh and reseeds the world's RNG (`Impl::rng`: sensor noise), so
    the same start gives the same run bit for bit (only live input - drags, keys - differs).
  - Recording (`settings.record`, `recordSeconds` = 180): after each step, every ~1/60 s of sim time, the
    `mjSTATE_INTEGRATION` state plus the controllers' memory (`CtrlSnap`: policy last action / phase, servo ramps and
    delay queues, sensor-delay history, RNG) go into a ring buffer (<= 1 GB). `seek(i)` pauses and restores a frame
    exactly; `PhysicsWorld::play()` after a seek drops the recorded future and continues (`truncateAtCursor`; the app calls it through `physapp::simulateFromHere`). Cleared by Play from
    the editor, Stop and model rebuilds.
  - **Timeline (2026-11-30): a replica of Blender's Timeline editor** (`timelineArea`, namespace `tl` in gui.cpp), a
    window docked under the viewport (`dockLayout` splits the main node down; NoTabBar window class; layout version
    `Layout=2` in ui.ini lays out older ini files again; View > Timeline). Colours are Blender 5.2's factory theme,
    read from `blender -b --factory-startup` (region #303030, scrubbing strip #1D1D1D with #808080 numbers, playhead
    #4772B3, grid #161616, widgets #545454 / outline #3D3D3D / selected #4772B3, markers white 50%). Header: editor
    type, Playback / Recording (in Keying's place) / View / Marker menus, the record toggle (`settings.record`, in the
    auto-key button's place), the six joined transport buttons (jump to start, previous marker, play reverse, play,
    next marker, jump to end; icons drawn), the current-frame field and joined Start / End fields (`tl::numberField`:
    label left, value right, arrows on hover). Region: frame numbers (steps 1/2/5x10^n; View > Show Seconds), grid,
    darkened outside Start..End, physics warnings as markers (`g_healthMarks`; name hidden where it would cover
    another), the recording as a rigid-body-orange cache strip, the playhead box + line. Frames are 1/60 s of sim time.
    Input: click / drag scrubs (playing carries on from where it is let go), wheel zooms, Ctrl+wheel / middle drag pans,
    Ctrl+middle drag zooms, Home frames all; while hovered (`gui::timelineHovered`: the arrows then do not fly the
    camera): Left / Right one frame, Shift+Left / Right the ends, Up / Down markers, Space play / pause, Shift+Ctrl+Space
    reverse, Ctrl+T seconds; right-click: Simulate from this frame, jumps, Frame All.
  - Playback like Blender's cache (`App::replayDir / replayTime`, `physapp::update`): Play on an earlier frame replays
    the recording at real time x time scale (`w.seek` per frame; the recording is unchanged), and at its newest frame
    simulating carries on live; `playReverse` replays backwards to Start; Step on a recorded frame shows the next one.
    `physapp::simulateFromHere` (Playback menu, right-click) is the old "continue from this moment": the later frames
    are dropped and the simulation runs again from it (to compare a changed setting). `App::frameStart / frameEnd`
    (default 0 / 10800 = 3 min, saved in scene files as `timeline`), `stopAtEnd`: live simulation pauses when it
    reaches End (not in test scripts). `physapp::isPlaying` = simulating or replaying.
  - Test: `--no-test-scene --phys-demo 4 --phys-play 20 --phys-script timeline --capture-frames 1200` (`TIMELINE PASSED`).
  - Test: `--robot <go2> --policy <go2 .policy> --phys-demo 4 --phys-script determinism` (run A, run B, rewind to 1 s
    and continue: the state at 3 s is identical each time; `DETERMINISM PASSED`).
- **Frame rate while simulating:** measured with the user's Blender scene (8078 static colliders) + the Braccio:
  44 fps editing, 47 fps simulating; physics ~0.7 ms a frame on its worker; the lighting pass of that scene
  (14-17 ms) sets the frame rate. Ultra performance / Physics as fast as possible redraws at `renderHz` (30) on
  purpose; the viewport header says so in yellow. Since 2026-11-29 the lightning button / "Ultra performance" is cheap
  rendering only (`App::perfMode`, physics stays real time); "Fast-forward physics (training)" is
  `PhysicsSettings::maxSpeed` on its own (Physics page, Simulation menu; `--ultra` still sets both), and it runs in
  real time while the mouse grabs something. Grasp options: the "Robot grasping" card (`graspSettings`) on the
  Physics and Robots pages, Simulation > Robot grasping settings. Resting objects no longer count as moving for the shadow caches
  (moves under 0.02 mm / 0.001 degree keep the last transform, `physapp::update`). `--phys-script perf`
  (`BRT_PERF_START`, `BRT_COLLISION`) prints fps, pass timings, physics cost and joint drift.
- **Collision shapes** (toolbar toggle under the tools, View > Collision shapes): `PhysicsWorld::collisionGeoms`
  (every colliding geom except the ground plane and the walker, scene colliders included) and `geomWire` (outline
  segments in the geom frame: primitives, and for meshes the convex hull MuJoCo collides with, sharp edges only),
  drawn by `collisionOverlay` on the background draw list (mesh outlines cached per model generation).
  `--phys-script collision` turns it on for captures.
- `importRobot()` places a robot where the view centre hits the floor.

### 7.8 ID ranges (renderer meshes and instances)

| Range | Used by |
|---|---|
| < 0x7E000000 | Blender meshes / instances (instance ids are crc32 hashes from the add-on), test scene |
| 0x7D000000 + (robotId << 12) + k | robot part instances |
| 0x7EFFFFFF | physics ground mesh and instance |
| 0x7F000000 + n | shared physics / robot meshes (counter `physNextMesh`), physics object instances (0x7F000000 + object id) |

`Scene::kAppMeshBase = 0x7E000000`. Meshes at or above it get no collision shape and do not count towards the
scene bounds.

---

### Hardware input (`hardware.*`, Hardware tab)

- `hw::Link` in `App::hardware`, updated every frame before `physapp::update` (`update` polls, then `apply`).
- Port: the COM ports in HKLM\HARDWARE\DEVICEMAP\SERIALCOMM plus "Simulated device" (pot1-pot4 sines 0-4095 and
  a btn, 50 lines / s, for trying mappings without a board). 8N1 at the chosen baud, DTR / RTS switches (native-USB
  boards need DTR; classic ESP32 boards reset through DTR / RTS), non-blocking reads (ReadIntervalTimeout = MAXDWORD).
- Lines: `name:value` / `name=value` tokens (Arduino Serial Plotter style) or bare numbers (`ch1`, `ch2`...),
  separated by commas, semicolons, tabs or spaces; `#` lines and non-numbers are ignored. Each key is a `Channel`
  with a user name, last value and the range seen since connecting.
- `Mapping`: channel -> robot (by name) + hinge / slide joint (by name), input range -> joint range (clamped to the
  joint limits), invert, exponential smoothing, "Learn range". Editing: the joint's starting pose (`initPose`)
  follows; simulating: its position servo's command (`ctrl`). Joints without a position servo only work while
  editing (status says so).
- Saved to `%APPDATA%\Electro\hardware.json` 1.5 s after a change and on exit; loaded at start (not in tests).

### UI conventions (gui.cpp)

- Pages are stacks of **cards**: `sectionLabel("Title (n)")` closes the open card and opens the next one (rounded
  panel, header strip with chevron, title and a count badge from the "(n)" suffix, collapsed state in the page's
  ImGui storage); the page frame calls `endCard()` after the page. A collapsed card's widgets still run, clipped
  (zero clip rect, `DC.CursorMaxPos` restored), so page code never needs to know. Collapsible parts inside a card:
  `subHeader()` (quiet tint, not the accent). Rows: `ui::row` label column (40%) + control. `sectionLabel(t, false)`
  starts a card collapsed (advanced settings). `infoRow(label, fmt, ...)`: a read-only value in the field column;
  `note()`: a wrapped muted line. Check boxes sit in the field column; a label too long for it starts the row at
  the left instead of being cut.
- Theme (Blender's default dark theme, 2026-11-29): editors #303030 with panels #3D3D3D (header the same grey),
  widgets / buttons #545454 (hover #656565), top bar and menus #181818, Outliner #282828 with selected rows
  #334D80, text #E6E6E6, one accent #4772B3 (slider fills, check boxes, menu highlight, the active tool), dark
  3 px gaps between docked panels, radii 4 px. Property labels are right-aligned against their field;
  `ui::Checkbox` is Blender's square check box with the label after it.
- Frame layout (`build()`): `topBar` (logo, File / Edit / Add / Simulation / Render / View / Help menus, workspace
  tabs Layout / Rendering / Robots / Training / Hardware that open the matching page, scene name with an
  unsaved-changes star, Blender link), dock space, `statusBar` (hints, object / robot / selection counts),
  panels, then over the viewport `viewportHeader` (View / Select / Add menus, Global / Local orientation,
  snapping magnet + options, playback, fps) and `viewportToolbar` (Select / Move / Rotate, Blender's tool shelf).
- Scene files (`.electro`, the `PhysicsWorld::save` text format): File > New / Open / Open Recent / Revert / Save /
  Save As, Import (robot, merge another scene), Export (MuJoCo model XML, screenshots). Ctrl+N / Ctrl+O / Ctrl+S /
  Ctrl+Shift+S arrive as `App::fileRequest` (the key callback) and run in the frame (`fileRequests`). Unsaved =
  `editor.version != App::sceneSavedVersion`; New / Open ask "Save changes?" (`unsavedModal`) and clear the undo
  history. Recent files and the open scene's path: `%APPDATA%\Electro\recent.txt`; the window title shows the
  scene name. A scene file also keeps the view (`saveSceneView` / `loadSceneView`, lines the physics loader skips):
  `camera` (pivot, distance, yaw, pitch, fov, ortho), `cursor3d`, and one `render <key> <value>` per
  `settingRegistry` entry; opening applies them (files without them keep the current view).
  Test: `--robot <go2> --phys-script scenefile` (`SCENEFILE PASSED`, includes the view and `MULTIEDIT PASSED`); `--phys-script menu` opens a
  top-bar menu for UI captures (`BRT_MENU_X`).
- Icons: Phosphor, Fill weight (assets/fonts/phosphor: Phosphor-Fill.ttf from @phosphor-icons/web 2.1.2, MIT
  LICENSE, style.css = name -> code point), merged into the text fonts for 0xE000-0xEFFF, chosen to resemble UE5's
  solid editor icons (Epic's own icons are licensed for Unreal only). Named in `ic::` (gui.cpp). `drawIcon()`
  centres a glyph on its real bounds (FindGlyph X0..X1 / Y0..Y1) and draws Close / Add as strokes (the Fill weight
  boxes them); `iconButton()` for icon-only buttons. Text + icon labels: `icon(ic::X) + "  Label"`.

## 8. Conventions and pitfalls

- **Editing files from Bash:** heredocs with apostrophes or backslashes get mangled (for example `\n` turns into a
  real newline inside C++ strings). Write the patch as a Python script with the **Write** tool, then run it with
  `python -I script.py`, using `assert old in s` replacements. Or use the Edit tool directly. In C++ code
  generated from Python, `%c` with the value 10 is a safe way to get a newline in `fprintf`.
- **Never save the user's .blend.** Open it read-only in background mode only.
- **The bridge port** may be held by the user's running instance: always pass a unique `--port` (and the same `BRT_PORT`).
- **The exe is locked** while the user runs it: rename it before building (section 4).
- **Physics tests** must `waitIdle()` after `play()` or structural edits (the compile is asynchronous).
- **Robot test placement:** the capture-mode robot hook overrides robot placement to fixed positions.
- **MuJoCo `qpos0` of hinge / slide joints is their zero:** body poses use `qpos - qpos0`. Change only `d->qpos` to
  pose joints (free joints are absolute, their `qpos0` is just the reset value).
- **Shader rules:**
  - Shaders use scalar block layout and must match the C++ structs (`static_assert` sizes in `scene.h`).
  - The push descriptor array has 32 entries (asserted).
  - Avoid dynamically indexed local arrays in hot shaders (they spill to local memory; that was the
    `VOX_LV(k)` fix).
- **ImGui 1.92.8 swapped arguments:** `ImDrawList::AddRect(a, b, col, rounding, thickness, flags)`,
  `AddPolyline(pts, n, col, thickness, flags)` and `PathStroke(col, thickness, flags)` take the thickness *before*
  the flags now. Old-order calls still compile (the flags become a thickness: a 240 px outline covered the Timeline
  header). Pass both explicitly in the new order.
- **Settings preset:** `performanceSettings()` must stay a pure function: it copies the settings and must never
  write the user's settings.
- **Commits:** only commit when the user asked or the milestone is done; there's no remote, so no pushing. End
  commit messages with the attribution line.

---

## 9. Current state

### Rendering: done (see README for details)

GPU-driven meshlets with cluster LOD and Hi-Z culling; deferred PBR; four cascaded sun shadows with PCSS soft
shadows and screen-space contact shadows; a local-light shadow atlas; LTC area lights, including emissive surfaces
converted to rectangle lights; voxel GI clipmaps (4×128³, multi-bounce, directional voxels against leaks); screen
GI; traced reflections with the split-sum BRDF table; glass with refraction, reflection, frosted glass and shadows;
alpha clip and blend; volumetric fog; HDRI worlds; TAA plus FSR-2-style upscaling; bloom, auto exposure, DOF,
motion blur, AgX/Filmic colour management and grading; Blender material node chains; textures (bindless).

Measured (GTX 1660 Super, 1600×900):
- 47 M-triangle benchmark: 11–13 ms.
- User tunnel scene: ~13 ms GPU at High (Lighting ≈ 7–13 ms with 18 LTC strips), ~2.5 ms with cheap rendering.
- Compared with Cycles in the tunnel scene, with bloom off: truss 41 vs 16, wall 53 vs 46, floor 65 vs 51
  (8-bit pixel values). The truss excess near the panels is likely GI bounce; not confirmed.

### UI: done

Modern theme and widgets, properties tabs: Render, Camera, Light, GI, Shadows, Fog, Effects, Color, Geometry,
Scene, Performance, **Physics**, **Robots**, **Training**, **Hardware**. Dockable panels (Outliner, Properties,
pages popped out, Training Curves); undo / redo, multi-selection, copy / paste, hide, snapping (2026-11-29).
Toolbar with Select/Move/Rotate, axes, snapping, Play/Pause/Step/Stop and the Ultra toggle; stats card; gizmo;
toasts; help window.

### Physics: done

- **Shapes:** add primitives, edit them, select and drag them, Play/Pause/Step/Stop; grab and throw objects,
  wheel to push and pull them.
- **Walker:** first-person, with arrows/WASD, run, jump, look, and it pushes objects.
- **Scene collision:** static colliders from the Blender / test scene.
- **Live editing during Play.**
- **Background compiles:** no frame hitches (the swap takes under 1 ms).
- **Sleeping:** a resting 400-box pile costs 0.6 ms of physics per frame instead of 14.4 ms.
- **Instanced meshes:** 4,000 boxes use 6 meshes.
- **O(1) object lookup.**
- **Fast transform-only GPU updates.**
- **Ultra performance mode:** cheap rendering plus max-speed physics (~100k–270k steps/s, 200–535× real time in
  the tests; most objects were asleep).
- **Save/load** of the physics scene.
- **Gears:** involute spur gears driven only by tooth contacts, fixed or free axle, speed / torque motor, axle
  friction, "Add meshing gear" placement that stays in mesh, live rpm and measured ratio. Measured: 20 -> 40 ratio
  -0.4999, a 20-40-20 train 89.8 / -44.9 / 89.8 rpm for 90, ~0.02 ms per step for a pair.
- **Move / rotate gizmo** (Q/W/E, world/local, Ctrl snapping) for objects and robots.

### Robots: first part done (`faf61fb`)

- **Import:** MJCF / URDF through a file picker, plus bundled MuJoCo examples (Humanoid, Car, Tendon arm). URDF
  goes through the same MuJoCo loader but **hasn't been tested yet**.
- **Rendering:** with the file's materials; pick, move and rotate (heading), delete, grab parts during Play.
- **Robots tab:** motor sliders with live force; servo gains; joint starting-pose sliders (editor) and live
  readouts (Play); a joint plot (right-click a joint); sensor values; "Reset pose"; "Release all".
- **Persistence:** robots, poses, commands and gains are saved.
- **Tested** with MuJoCo's sample models only (humanoid: 21 motors, 22 joints; car: 2 motors).

---

## 10. Known issues and limitations

- **Robot visuals:** no textures (material colour only); plane and height-field geoms are not drawn.
- **Robot files:**
  - Robot `<option>` and timestep are ignored (the parent's win).
  - Sensors without names are not listed (MuJoCo's humanoid has none named).
  - Actuators on tendons or sites show no joint link.
- **Real robots not downloaded yet:** Unitree Go2 / H1 from MuJoCo Menagerie need the user's permission first;
  they were offered but not yet approved.
- **Scene colliders:**
  - Approximated: convex hulls can fill small concave details, and slabs sit on the surface with their thickness
    behind it.
  - Capped at 12k pieces.
  - The compile takes 0.3–0.8 s in big scenes (in the background, but new shapes appear after that delay).
- **Actively colliding piles are CPU-heavy:** 400 boxes in contact cost about 3.6 ms per solver step until they sleep.
- **Max-speed mode speeds up the walker too.**
- **Gears:** spur gears only (no rack, internal ring, bevel or helical yet); no undercut roots, so small pinions
  interfere with large gears (warned); an unloaded driven gear rattles inside the backlash (as real ones do).
- **Instance lists are rebuilt each frame:** the physics app rebuilds the dynamic instance list (O(N)) every frame
  while things move. That's fine for thousands of objects; at 10k+ moving parts a GPU-side transform buffer would be better.
- **README is behind:** its Layout and Features sections don't mention the physics and robot parts yet.
- **Rendering not done:** caustics, glass seen through glass (inner layer), procedural texture nodes, mix shaders,
  BC7 texture compression, BVH cluster traversal, software rasterizer for tiny triangles.
- **Stale debug code:** some test-only hooks and debug prints remain behind environment variables.

---

## 11. Roadmap (what to do next, in order)

### A. Finish the robot milestone

1. **Physics on its own thread:** done for stepping (overlaps drawFrame, see 7.1). Left: a fully decoupled
   physics thread (fixed rate independent of the frame rate) would need double-buffered poses for the UI.
2. **Keyboard / gamepad control of motors** (map keys to actuators).
3. **Save as MJCF:** export robots, or the whole scene, with edited gains and poses (`mj_saveXML` on a spec).
4. **Textures on robot parts:** done for meshes with UVs; MuJoCo's generated mapping on primitives is not.
5. **URDF:** done for plain URDFs (tested with the display-only Arduino Braccio URDF: loads upright with estimated
   masses and added motors), xacro and COLLADA too. Left: URDF `<mimic>` joints (grippers), `<transmission>` gains,
   textures inside COLLADA files, xacro arguments in the UI.
6. **MuJoCo Menagerie:** download (with permission) and test the Unitree Go2, H1 and an arm; tune performance for mesh-heavy robots.
7. **In-app robot builder:** links from primitives, joints (hinge/slide/ball/fixed) with axis, limits, damping and
   armature, actuators and sensors; a parent/child tree view; joint axis and limit overlays.

### B. Training milestone

Decided: **Option A**: the trainer is Python (official `mujoco` + PyTorch); Blender RT is the studio / viewer and
plays policies back. Milestones: **M1** task file + vectorized env (**done**), **M2** PPO (rsl_rl) + TensorBoard
per-term logging + clips (**done**: the Go2 walks after 10 min), **Training tab** (done: task editing, Start/Stop,
live curves, live robots in the viewport, runs + clips + TensorBoard), **M4** policy playback in the engine (**done**:
WASD driving, Drive in scene, Python/C++ parity test OK), **M3** Go2 walks on flat ground (**done**: 60 min local run, see 6.x; no rental needed for this),
**M5** the same scripts on a rented GPU (RunPod / Vast.ai).

1. **Vectorized environments on CPU threads:** one shared `mjModel` with N `mjData`, MuJoCo's thread pool
   (`mju_threadpool`) or our own, robots laid out in a grid, and environments that reset themselves.
2. **Python bridge:** a Gymnasium-compatible environment API (observations from sensors and joints, actions to
   ctrl, rewards, resets), probably as a pybind11 module or over a socket. Training runs in PyTorch on the GPU.
3. **PPO baseline:** stand up, then walk, for a quadruped. Use task templates (reach, walk, balance) and reward building blocks.
4. **Pipelining:** CPU physics for half A runs while the GPU network handles half B.
5. **Headless mode:** no window, maximum steps per second. The viewer shows chosen environments as instances.
6. **Later:** a GPU physics backend (MuJoCo Warp; MJX would need JAX on WSL2) behind `PhysicsWorld`, chosen per
   task, never mixed with the CPU engine in one run. Batched camera sensors rendered by our engine for vision-based policies.

### C. Rendering polish

- Caustics, the inner glass layer, procedural nodes and mix shaders, BC7, a GPU instance-transform buffer for very
  large robot clusters, and closing the truss GI excess against Cycles.

---

## 12. Quick reference: where to change things

| Task | Files |
|---|---|
| New render setting | `renderer.h` (RenderSettings), `settings.cpp` (registry, presets, performanceSettings), `gui.cpp` page |
| New render pass / shader | `renderer.cpp` (create pipeline, record), `shaders/*`, `CMakeLists.txt` SHADERS list |
| New bridge data | `bridge.h` (message), `main.cpp` (handleMessage), add-on `__init__.py`, bump protocol on both sides |
| Physics object field | `physics.h` (PhysicsObject), `physics.cpp` (buildXml + patchModel + structureKey if structural), `physics_io.cpp`, `gui.cpp` physicsPage |
| Robot feature | `physics.h` (Robot* structs, API), `physics.cpp` (compileModel attach, mapRobots, applyRobotParams, applyControls), `gui.cpp` robotPage, `physics_app.cpp` (rendering/picking) |
| New properties tab | `gui.cpp`: `Category` enum + `kCategories` (icon codepoint, name) + switch in `propertiesPanel` |
| Test hook / CLI flag | `app.h` (Options), `main.cpp` (parseArgs + hooks in the loop) |
| Training building block | `tools/train/mdp/<kind>.py` (`@register`), policy observations also in `physics.cpp` + `export_policy.ENGINE_OBS`; checks in `test_env.py` |
| Robot profile guess / editor | `physics.cpp` `guessProfile` (rules), `robot_profile.cpp` (file), `gui.cpp` `profileSection`; Python side `tools/train/robot_profile.py` |
