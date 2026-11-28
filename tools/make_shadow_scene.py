# Builds a soft-shadow test scene (contact hardening from a 3 degree sun + an area light) and saves it.
#   blender -b --factory-startup --python tools/make_shadow_scene.py -- out.blend
import math
import os
import sys

import bpy

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(os.path.dirname(__file__), "shadow_scene.blend")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def mat(name, color, rough=0.6):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    n = next(x for x in m.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    n.inputs["Base Color"].default_value = color
    n.inputs["Roughness"].default_value = rough
    return m


def assign(ob, m):
    ob.data.materials.clear()
    ob.data.materials.append(m)


ground = mat("Ground", (0.7, 0.7, 0.7, 1))
grey = mat("Grey", (0.5, 0.5, 0.55, 1))
bpy.ops.mesh.primitive_plane_add(size=40)
assign(bpy.context.object, ground)
# Tall thin pole: its shadow starts sharp at the base and gets softer towards the tip.
bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=4.0, location=(-2.0, 1.0, 2.0))
assign(bpy.context.object, grey)
# Plate on legs, 1.2 m above the ground: soft shadow.
bpy.ops.mesh.primitive_cube_add(location=(1.5, 1.5, 1.2))
bpy.context.object.scale = (0.8, 0.8, 0.03)
assign(bpy.context.object, grey)
for dx in (-0.7, 0.7):
    for dy in (-0.7, 0.7):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=1.2, location=(1.5 + dx, 1.5 + dy, 0.6))
        assign(bpy.context.object, grey)
# Sphere and cube resting on the ground: contact shadows.
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(-0.3, -0.8, 0.5), segments=64, ring_count=32)
bpy.ops.object.shade_smooth()
assign(bpy.context.object, mat("Red", (0.7, 0.1, 0.08, 1), 0.4))
bpy.ops.mesh.primitive_cube_add(size=0.8, location=(2.2, -1.2, 0.4), rotation=(0, 0, 0.6))
assign(bpy.context.object, mat("Blue", (0.1, 0.2, 0.7, 1), 0.4))
# Area light lighting a second group (soft shadows from a 1 m light).
bpy.ops.mesh.primitive_cube_add(size=0.6, location=(-4.5, -2.0, 0.3))
assign(bpy.context.object, grey)
bpy.ops.object.light_add(type="AREA", location=(-4.5, -2.0, 2.2))
a = bpy.context.object.data
a.energy = 300.0
a.size = 1.0

bpy.ops.object.light_add(type="SUN", rotation=(math.radians(62), 0, math.radians(-35)))
sun = bpy.context.object.data
sun.energy = 3.0
sun.angle = math.radians(3.0)
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.45, 0.65, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

bpy.ops.object.camera_add(location=(0.5, -9.0, 4.0))
cam = bpy.context.object
cam.rotation_euler = (math.radians(67), 0, math.radians(3))
cam.data.lens = 28
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
