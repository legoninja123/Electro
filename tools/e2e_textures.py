# End-to-end texture test: run inside Blender (background) while the renderer waits:
#   blender_rt.exe --no-test-scene --wait-bridge --capture out.bmp
#   blender -b --factory-startup --python tools/e2e_textures.py
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "blender_addon"))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import blender_rt_bridge as brt  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def principled(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, mat.node_tree, next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def image_node(tree, image, non_color=False):
    n = tree.nodes.new("ShaderNodeTexImage")
    n.image = image
    return n


# --- images
grid = bpy.data.images.new("UVGrid", 1024, 1024)
grid.generated_type = "COLOR_GRID"

N = 512
yy, xx = np.mgrid[0:N, 0:N] / N
height = 0.5 + 0.5 * np.sin(xx * 2 * np.pi * 8) * np.sin(yy * 2 * np.pi * 8)
gx = np.gradient(height, axis=1) * N / 40
gy = np.gradient(height, axis=0) * N / 40
nrm = np.dstack([-gx, -gy, np.ones_like(gx)])
nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
bumps = bpy.data.images.new("Bumps", N, N)
bumps.colorspace_settings.name = "Non-Color"  # must be set before the pixels (Blender regenerates them)
bumps.pixels.foreach_set(np.dstack([nrm * 0.5 + 0.5, np.ones((N, N, 1))]).astype(np.float32).ravel())

# packed ORM-style map: G = roughness stripes, B = metallic stripes
orm = np.zeros((N, N, 4), np.float32)
orm[..., 1] = np.where((xx * 6) % 1 < 0.5, 0.15, 0.7)
orm[..., 2] = np.where((yy * 6) % 1 < 0.5, 1.0, 0.0)
orm[..., 3] = 1
ormimg = bpy.data.images.new("ORM", N, N)
ormimg.colorspace_settings.name = "Non-Color"
ormimg.pixels.foreach_set(orm.ravel())

# HDRI: blue sky gradient, warm horizon, bright sun spot
H, W = 256, 512
v = (np.arange(H) + 0.5) / H
u = (np.arange(W) + 0.5) / W
lat = (v - 0.5) * np.pi
sky = np.zeros((H, W, 4), np.float32)
t = np.clip(np.sin(lat), 0, 1)[:, None]
sky[..., 0] = (0.9 - 0.7 * t) * 1.2
sky[..., 1] = (0.75 - 0.35 * t) * 1.2
sky[..., 2] = (0.6 + 0.3 * t) * 1.2
ground = lat[:, None] < 0
sky[..., :3] = np.where(ground[..., None], np.array([0.25, 0.22, 0.2]), sky[..., :3])
lon = (u - 0.5) * 2 * np.pi
sun = np.exp(-(((lat[:, None] - 0.6) ** 2) + ((lon[None, :] - 0.8) ** 2)) / 0.002) * 400
sky[..., 0] += sun
sky[..., 1] += sun * 0.95
sky[..., 2] += sun * 0.85
sky[..., 3] = 1
hdri = bpy.data.images.new("SkyHDRI", W, H, float_buffer=True)
hdri.pixels.foreach_set(sky.ravel())

# --- materials
grid_mat, tree, bsdf = principled("GridMat")
tree.links.new(image_node(tree, grid).outputs["Color"], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.4

bump_mat, tree, bsdf = principled("BumpMat")
bsdf.inputs["Base Color"].default_value = (0.7, 0.2, 0.15, 1)
nm = tree.nodes.new("ShaderNodeNormalMap")
nm.inputs["Strength"].default_value = 1.0
tree.links.new(image_node(tree, bumps, non_color=True).outputs["Color"], nm.inputs["Color"])
tree.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
bsdf.inputs["Roughness"].default_value = 0.35

orm_mat, tree, bsdf = principled("ORMMat")
bsdf.inputs["Base Color"].default_value = (0.9, 0.75, 0.4, 1)
sep = tree.nodes.new("ShaderNodeSeparateColor")
tree.links.new(image_node(tree, ormimg, non_color=True).outputs["Color"], sep.inputs["Color"])
tree.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
tree.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

plain_mat, tree, bsdf = principled("Plain")
bsdf.inputs["Base Color"].default_value = (0.2, 0.5, 0.25, 1)

# --- objects
bpy.ops.mesh.primitive_plane_add(size=30)
floor = bpy.context.object
floor.data.materials.append(grid_mat)

bpy.ops.mesh.primitive_uv_sphere_add(radius=1.2, location=(-2.8, 0, 1.2), segments=64, ring_count=32)
bpy.ops.object.shade_smooth()
bpy.context.object.data.materials.append(bump_mat)

bpy.ops.mesh.primitive_cube_add(size=2, location=(0.4, 0, 1))
cube = bpy.context.object
cube.data.materials.append(orm_mat)

# two materials on one object: top half / bottom half
bpy.ops.mesh.primitive_uv_sphere_add(radius=1.1, location=(3.4, 0.5, 1.1), segments=48, ring_count=24)
bpy.ops.object.shade_smooth()
two = bpy.context.object
two.data.materials.append(grid_mat)
two.data.materials.append(plain_mat)
for poly in two.data.polygons:
    poly.material_index = 1 if poly.center.z < 0 else 0

# --- world: HDRI with Z rotation, no sun lamp (lighting from the HDRI only)
scene.world = bpy.data.worlds.new("World")
wt = scene.world.node_tree if scene.world.node_tree else None
if wt is None:
    scene.world.use_nodes = True
    wt = scene.world.node_tree
bg = next(n for n in wt.nodes if n.type == "BACKGROUND")
env = wt.nodes.new("ShaderNodeTexEnvironment")
env.image = hdri
mapping = wt.nodes.new("ShaderNodeMapping")
coord = wt.nodes.new("ShaderNodeTexCoord")
mapping.inputs["Rotation"].default_value[2] = math.radians(30)
wt.links.new(coord.outputs["Generated"], mapping.inputs["Vector"])
wt.links.new(mapping.outputs["Vector"], env.inputs["Vector"])
wt.links.new(env.outputs["Color"], bg.inputs["Color"])
bg.inputs["Strength"].default_value = 1.0

cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
cam.location = (2.5, -9.5, 3.6)
cam.rotation_euler = (Vector((0.3, 0, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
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
print("E2E textures: %d meshes, %d textures, %.2f MB in %.3f s" % (
    bridge.meshes_sent, bridge.textures_sent, bridge.sender.bytes_sent / 1e6, time.time() - t0))
time.sleep(float(os.environ.get("BRT_HOLD_SECONDS", "8")))
bridge.disconnect()
print("E2E done")
