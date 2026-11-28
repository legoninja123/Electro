# Builds a glass / transparency test scene and saves it (default: glass_scene.blend next to this script).
#   blender -b --factory-startup --python tools/make_glass_scene.py -- [out.blend]
# Then stream it:   blender -b out.blend --python tools/e2e_blendfile.py
import math
import os
import sys

import bpy  # noqa: E402

out = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else os.path.join(os.path.dirname(__file__), "glass_scene.blend")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def principled(name, color, roughness=0.5, metallic=0.0, transmission=0.0, ior=1.45, alpha=1.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = next(x for x in mat.node_tree.nodes if x.type == "BSDF_PRINCIPLED")
    n.inputs["Base Color"].default_value = color
    n.inputs["Roughness"].default_value = roughness
    n.inputs["Metallic"].default_value = metallic
    n.inputs["Transmission Weight"].default_value = transmission
    n.inputs["IOR"].default_value = ior
    n.inputs["Alpha"].default_value = alpha
    return mat, n


def assign(ob, mat):
    ob.data.materials.clear()
    ob.data.materials.append(mat)


def image(name, w, h, fill):
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "sRGB"  # set before writing pixels (changing it resets generated images)
    px = [0.0] * (w * h * 4)
    for y in range(h):
        for x in range(w):
            px[(y * w + x) * 4:(y * w + x) * 4 + 4] = fill(x, y)
    img.pixels[:] = px
    img.pack()
    return img


def textured(name, img, alpha_from_image=False, roughness=0.6):
    mat, n = principled(name, (1, 1, 1, 1), roughness)
    t = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t.image = img
    mat.node_tree.links.new(t.outputs["Color"], n.inputs["Base Color"])
    if alpha_from_image:
        mat.node_tree.links.new(t.outputs["Alpha"], n.inputs["Alpha"])
    return mat


# Floor: checkerboard (shows refraction distortion clearly).
checker = image("Checker", 256, 256, lambda x, y: (0.9, 0.9, 0.9, 1) if ((x // 16) + (y // 16)) % 2 == 0 else (0.15, 0.15, 0.17, 1))
bpy.ops.mesh.primitive_plane_add(size=24)
assign(bpy.context.object, textured("Floor", checker))

# Coloured objects behind the glass.
for i, (loc, col) in enumerate([((-2.2, 3.2, 0.75), (0.8, 0.08, 0.05, 1)), ((0.0, 3.6, 0.75), (0.1, 0.6, 0.15, 1)),
                                 ((2.2, 3.2, 0.75), (0.1, 0.2, 0.85, 1))]):
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=loc, rotation=(0, 0, 0.4 * i))
    assign(bpy.context.object, principled("Block%d" % i, col, 0.4)[0])
bpy.ops.mesh.primitive_monkey_add(location=(0, 5.5, 1.4), rotation=(0, 0, math.pi))
m = bpy.context.object
m.modifiers.new("S", "SUBSURF").levels = 2
bpy.ops.object.shade_smooth()
assign(m, principled("Gold", (1.0, 0.75, 0.3, 1), 0.25, 1.0)[0])

# Solid clear glass sphere.
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=1.0, location=(0, 0, 1.0))
bpy.ops.object.shade_smooth()
assign(bpy.context.object, principled("Glass", (1, 1, 1, 1), 0.0, transmission=1.0, ior=1.45)[0])
# Tinted glass cube.
bpy.ops.mesh.primitive_cube_add(size=1.4, location=(-2.7, 0.3, 0.7), rotation=(0, 0, 0.5))
assign(bpy.context.object, principled("Tinted", (0.55, 0.85, 1.0, 1), 0.03, transmission=1.0, ior=1.5)[0])
# Frosted glass panel.
bpy.ops.mesh.primitive_cube_add(location=(2.8, 0.3, 1.0), rotation=(0, 0, -0.4))
p = bpy.context.object
p.scale = (0.8, 0.04, 1.0)
assign(p, principled("Frosted", (0.95, 0.95, 0.95, 1), 0.3, transmission=1.0, ior=1.5)[0])
# Thin window pane (single plane).
bpy.ops.mesh.primitive_plane_add(size=1.6, location=(4.8, 1.0, 1.0), rotation=(math.pi / 2, 0, -0.5))
assign(bpy.context.object, principled("Pane", (1, 1, 1, 1), 0.0, transmission=1.0, ior=1.5)[0])
# Alpha blended (semi-transparent red) panel.
bpy.ops.mesh.primitive_plane_add(size=1.6, location=(-4.9, 1.0, 1.0), rotation=(math.pi / 2, 0, 0.5))
mat, _ = principled("HalfRed", (0.9, 0.1, 0.1, 1), 0.5, alpha=0.35)
if hasattr(mat, "surface_render_method"):
    mat.surface_render_method = "BLENDED"
assign(bpy.context.object, mat)
# Alpha clipped (cut-out stripes) panel.
stripes = image("Stripes", 128, 128, lambda x, y: (0.2, 0.7, 0.2, 1.0 if (x // 16) % 2 == 0 else 0.0))
bpy.ops.mesh.primitive_plane_add(size=1.6, location=(-4.2, 3.6, 1.0), rotation=(math.pi / 2, 0, 0.3))
assign(bpy.context.object, textured("Leaves", stripes, alpha_from_image=True))

# Sun + sky.
bpy.ops.object.light_add(type="SUN", rotation=(math.radians(55), 0, math.radians(125)))  # shadows fall to the side
bpy.context.object.data.energy = 3.0
bpy.context.object.data.angle = math.radians(2)
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg = world.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (0.45, 0.55, 0.75, 1)
bg.inputs["Strength"].default_value = 1.0

bpy.ops.object.camera_add(location=(0, -8.5, 2.6))
cam = bpy.context.object
cam.data.lens = 32
direction = (0 - 0, 1.2 - (-8.5), 0.8 - 2.6)
cam.rotation_euler = (math.atan2(math.hypot(direction[0], direction[1]), -direction[2]), 0, 0)
scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
bpy.ops.wm.save_as_mainfile(filepath=out)
print("saved", out)
