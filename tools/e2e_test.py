# End-to-end test: run inside Blender in background mode while the renderer is
# running with --no-test-scene --wait-bridge --capture <file>.
#   blender -b --factory-startup --python tools/e2e_test.py
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender_addon"))

import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import blender_rt_bridge as brt  # noqa: E402


def principled(name, color, metallic, roughness, emission=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    node.inputs["Base Color"].default_value = color
    node.inputs["Metallic"].default_value = metallic
    node.inputs["Roughness"].default_value = roughness
    if emission:
        node.inputs["Emission Color"].default_value = emission
        node.inputs["Emission Strength"].default_value = 4.0
    return mat


def assign(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

bpy.ops.mesh.primitive_plane_add(size=30)
assign(bpy.context.object, principled("Ground", (0.5, 0.5, 0.5, 1), 0.0, 0.8))

bpy.ops.mesh.primitive_monkey_add(location=(0, 0, 1.2))
monkey = bpy.context.object
monkey.modifiers.new("Subdiv", "SUBSURF").levels = 3
bpy.ops.object.shade_smooth()
assign(monkey, principled("Red", (0.8, 0.1, 0.08, 1), 0.0, 0.35))

# Mirrored copy (negative scale) to test winding handling.
bpy.ops.mesh.primitive_monkey_add(location=(-3.2, 0, 1.2))
mirror = bpy.context.object
mirror.scale = (-1, 1, 1)
mirror.modifiers.new("Subdiv", "SUBSURF").levels = 2
assign(mirror, principled("Blue", (0.1, 0.25, 0.8, 1), 0.0, 0.4))

bpy.ops.mesh.primitive_cube_add(location=(3.2, 0, 1))
cube = bpy.context.object
assign(cube, principled("Gold", (1.0, 0.7, 0.3, 1), 1.0, 0.25))

bpy.ops.mesh.primitive_cylinder_add(radius=0.4, depth=2, location=(-6, 3, 1))
cyl = bpy.context.object
arr = cyl.modifiers.new("Array", "ARRAY")
arr.count = 6
arr.relative_offset_displace = (2.5, 0, 0)
assign(cyl, principled("Glow", (0.9, 0.9, 0.9, 1), 0.0, 0.5, emission=(0.2, 0.6, 1.0, 1)))

# Collection instances (shared mesh, many transforms).
inst_col = bpy.data.collections.new("Rocks")
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=0.5, location=(0, 0, 0))
rock = bpy.context.object
for c in rock.users_collection:
    c.objects.unlink(rock)
inst_col.objects.link(rock)
assign(rock, principled("Rock", (0.45, 0.4, 0.35, 1), 0.0, 0.7))
for i in range(12):
    e = bpy.data.objects.new("RockInst%d" % i, None)
    e.instance_type = "COLLECTION"
    e.instance_collection = inst_col
    a = i / 12 * 2 * math.pi
    e.location = (6 * math.cos(a), 6 * math.sin(a) - 4, 0.5)
    scene.collection.objects.link(e)

sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = 3.0
sun = bpy.data.objects.new("Sun", sun_data)
sun.rotation_euler = (math.radians(50), 0, math.radians(35))
scene.collection.objects.link(sun)

scene.world = bpy.data.worlds.new("World")
scene.world.use_nodes = True
bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs["Color"].default_value = (0.3, 0.4, 0.55, 1)
bg.inputs["Strength"].default_value = 0.6

cam_data = bpy.data.cameras.new("Cam")
cam = bpy.data.objects.new("Cam", cam_data)
cam.location = (9, -13, 6.5)
cam.rotation_euler = (Vector((-0.5, 0, 1)) - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1600, 900

depsgraph = bpy.context.evaluated_depsgraph_get()
bridge = brt.Bridge()
bridge.connect("127.0.0.1", 52790)
t0 = time.time()
bridge.full_sync(depsgraph)
bridge.send_camera(*brt._object_camera(scene, cam))
bridge.sender.wait_idle()
print("E2E full sync: %d meshes, %.2f MB in %.3f s" % (bridge.meshes_sent, bridge.sender.bytes_sent / 1e6, time.time() - t0))

# Incremental update: move the cube and edit the monkey's subdivision.
cube.location.z += 1.0
monkey.modifiers["Subdiv"].levels = 2
depsgraph = bpy.context.evaluated_depsgraph_get()
depsgraph.update()
bridge.dirty_objects.add(monkey.name)
t0 = time.time()
bridge.sync(depsgraph)
bridge.sender.wait_idle()
print("E2E incremental sync: %.3f s, total %d meshes sent" % (time.time() - t0, bridge.meshes_sent))

time.sleep(float(os.environ.get("BRT_HOLD_SECONDS", "6")))
bridge.disconnect()
print("E2E done")
