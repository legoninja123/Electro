# Streams an existing .blend file (opened by Blender) to a waiting renderer, using the scene camera.
#   blender_rt.exe --no-test-scene --wait-bridge --capture out.bmp
#   blender -b <file.blend> --python tools/e2e_blendfile.py
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender_addon"))
import bpy  # noqa: E402

import blender_rt_bridge as brt  # noqa: E402

scene = bpy.context.scene
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
depsgraph = bpy.context.evaluated_depsgraph_get()
bridge = brt.Bridge()
bridge.connect("127.0.0.1", int(os.environ.get("BRT_PORT", "52790")))
t0 = time.time()
bridge.full_sync(depsgraph)
if scene.camera is not None:
    bridge.send_camera(*brt._object_camera(scene, scene.camera))
bridge.sender.wait_idle()
print("E2E blend: %d meshes, %d textures, %.1f MB in %.2f s" % (
    bridge.meshes_sent, bridge.textures_sent, bridge.sender.bytes_sent / 1e6, time.time() - t0))
time.sleep(float(os.environ.get("BRT_HOLD_SECONDS", "15")))
bridge.disconnect()
print("E2E done")
