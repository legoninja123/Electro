# Renders the open .blend with Cycles (reference image).
#   blender -b scene.blend --python tools/render_cycles.py -- out.png [samples] [scale%]
import sys

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
out = args[0]
samples = int(args[1]) if len(args) > 1 else 128
scale = int(args[2]) if len(args) > 2 else 50
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = samples
scene.cycles.use_denoising = True
scene.render.resolution_percentage = scale
try:  # GPU when available
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            if any(d.type == backend for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == backend
                scene.cycles.device = "GPU"
                break
        except TypeError:
            continue
except Exception as e:  # noqa: BLE001
    print("CPU render:", e)
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
print("rendered", out)
