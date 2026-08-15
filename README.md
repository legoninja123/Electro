# Electro

Node based visual programming for ESP32 boards. Wire nodes on a canvas, let the
app turn the graph into an Arduino sketch, flash it over USB and watch the
board through the built in serial monitor.

![Electro](docs/screenshot.png)

## Features

- **Master board node** - the ESP32 is a first class node holding the target
  chip, port, CPU frequency, flash size, upload speed, monitor baud and the
  per GPIO configuration (mode, label, PWM frequency/resolution, initial level).
- **Auto detection** - USB serial ports are polled in the background; Espressif
  native USB, CP210x, CH340/CH9102 and FT232 descriptors are recognised and the
  master node binds itself to the first ESP32 found. `esptool chip_id` is used
  to identify the exact chip when esptool is installed.
- **Visual programming** - events (setup, loop, every N ms), GPIO read/write,
  PWM, timing, logic, math, variables, serial print and a raw C++ escape hatch.
  Links are type checked (exec / number / bool / string) as you draw them.
- **Code generation** - the graph is compiled to an Arduino sketch with warnings
  and errors surfaced before you build (unconfigured pins, cycles, unsupported
  GPIOs...).
- **Flashing** - `arduino-cli` compiles and uploads with the FQBN and options
  derived from the master node.
- **Serial monitor** - background reader with scrollback, send box and CR/LF
  toggle.
- **Projects** - graphs are saved as JSON (`*.electro.json`).

Supported targets: ESP32, ESP32-S2, ESP32-S3, ESP32-C3, ESP32-C6.

## Building

Requirements: a C++17 compiler, CMake 3.20+, Git (dependencies are fetched with
`FetchContent`: GLFW, Dear ImGui docking, imgui-node-editor, nlohmann/json).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
./build/bin/Electro          # build\bin\Release\Electro.exe on Windows
```

On Windows (Visual Studio 2019+ or CLion with MSVC/MinGW) no extra packages are
needed; serial enumeration uses SetupAPI.

On Linux install the X11/OpenGL headers first:

```bash
sudo apt install cmake ninja-build pkg-config libgl1-mesa-dev xorg-dev
```

Pass `-DELECTRO_GLFW_WAYLAND=ON` to build the Wayland backend as well; it
additionally needs `libwayland-dev wayland-protocols libxkbcommon-dev`.

## Toolchain setup

Flashing needs [`arduino-cli`](https://arduino.github.io/arduino-cli/) on the
`PATH` (or point at it in *Tools > arduino-cli path*), plus the ESP32 core:

```bash
arduino-cli config init
arduino-cli config add board_manager.additional_urls \
    https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core install esp32:esp32
```

*Tools > Install esp32 core* does the same from inside the app.

`esptool` is optional and only used to identify the exact chip behind a generic
USB-UART bridge.

On Linux your user must be able to open the port: `sudo usermod -aG dialout $USER`
(log out and back in).

## Using it

1. Plug in the board. The **Board** panel lists detected ports and the master
   node binds to the first ESP32 automatically (toggle with *Auto assign*).
2. Set the GPIO modes you need in the **Board** panel - nodes referencing a pin
   that is not configured are reported as warnings.
3. Right click the canvas to add nodes, drag between pins to connect them and
   edit the selected node in the **Inspector**.
4. Watch the sketch update live in **Generated code**, then hit **Verify** or
   **Flash**.
5. Open the **Serial monitor** to talk to the board.
