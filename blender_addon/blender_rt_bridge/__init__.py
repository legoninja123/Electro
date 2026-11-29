# Blender RT Bridge: streams the evaluated Blender scene to the Blender RT renderer
# over a local TCP socket. Geometry is sent only when it changes; transforms, the
# viewport camera and lighting are streamed live.
import math
import os
import queue
import socket
import struct
import subprocess
import threading
import zlib

import bpy
import numpy as np
from mathutils import Vector

MAGIC = 0x31545242  # "BRT1"
PROTOCOL_VERSION = 9  # bump whenever the renderer needs a newer add-on
MSG_VIEW = 12
MSG_EMITTERS = 13
MAX_EMITTER_LIGHTS = 64
VIEW_TRANSFORMS = {"AgX": 0, "Filmic": 1, "Standard": 2, "Khronos PBR Neutral": 3}
MSG_HELLO = 1
MSG_MESH = 2
MSG_REMOVE_MESH = 3
MSG_INSTANCES = 4
MSG_CAMERA = 5
MSG_LIGHTING = 6
MSG_CLEAR = 7
MSG_TEXTURE = 8
MSG_REMOVE_TEXTURE = 9
MSG_LIGHTS = 10
MSG_FOG = 11
LIGHT_TYPES = {"POINT": 0, "SPOT": 1, "AREA": 2}

TEX_SRGB8 = 0
TEX_UNORM8 = 1
TEX_RGBA16F = 2
MESH_HAS_UV = 0x100

MESH_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
MAT_DOUBLE_SIDED = 1
INSTANCE_DTYPE = np.dtype([("id", "<u4"), ("mesh", "<u4"), ("m", "<f4", (16,))])


# --------------------------------------------------------------------------- transport
class _Sender:
    """Background thread that writes queued messages so Blender's UI never blocks on the socket."""

    def __init__(self, sock):
        self.sock = sock
        self.q = queue.Queue()
        self.alive = True
        self.error = None
        self.bytes_sent = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def send(self, msg_type, *parts):
        size = sum(len(p) for p in parts)
        self.q.put((struct.pack("<IIQ", MAGIC, msg_type, size),) + parts)

    def pending(self):
        return self.q.qsize()

    def wait_idle(self):
        self.q.join()

    def close(self):
        self.q.put(None)

    def _run(self):
        while True:
            item = self.q.get()
            try:
                if item is None:
                    return
                if self.alive:
                    for part in item:
                        self.sock.sendall(part)
                        self.bytes_sent += len(part)
            except OSError as e:
                self.alive = False
                self.error = str(e)
            finally:
                self.q.task_done()


# --------------------------------------------------------------------------- scene extraction
def _output_links(mat):
    """(surface source node, volume source node) of the active material output."""
    if mat is None or not mat.node_tree:
        return None, None
    out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
    if out is None:
        out = next((n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        return None, None
    surf, _ = _source(out.inputs["Surface"])
    vol, _ = _source(out.inputs["Volume"])
    return surf, vol


def _volume_only(ob):
    """True when every material of the object renders only a volume (no surface): e.g. a fog box."""
    mats = [s.material for s in ob.material_slots if s.material is not None]
    if not mats:
        return False
    for m in mats:
        surf, vol = _output_links(m)
        if surf is not None or vol is None:
            return False
    return True


def _volume_params(ob):
    for s in ob.material_slots:
        _, vol = _output_links(s.material)
        if vol is not None and vol.type in ("PRINCIPLED_VOLUME", "VOLUME_SCATTER"):
            density = vol.inputs["Density"].default_value
            color = tuple(vol.inputs["Color"].default_value[:3])
            aniso = vol.inputs["Anisotropy"].default_value if "Anisotropy" in vol.inputs else 0.0
            return density, color, aniso
    return None


def _principled(mat):
    if mat is None or not mat.node_tree:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _source(socket):
    """Follow a socket's link back through reroutes. Returns (node, output_socket) or (None, None)."""
    if socket is None or not socket.is_linked:
        return None, None
    link = socket.links[0]
    node, out = link.from_node, link.from_socket
    while node.type == "REROUTE":
        if not node.inputs[0].is_linked:
            return None, None
        link = node.inputs[0].links[0]
        node, out = link.from_node, link.from_socket
    return node, out


def _image_node_of(socket):
    """Image Texture node feeding a socket (see _image_of) -- used to find its Mapping node."""
    node, out = _source(socket)
    if node is None:
        return None
    if node.type == "TEX_IMAGE":
        return node
    if node.type in ("SEPARATE_COLOR", "SEPRGB", "SEPARATE_RGB", "SEPXYZ", "SEPARATE_XYZ", "VALTORGB", "COMBXYZ"):
        return _image_node_of(node.inputs[0])
    if node.type in ("MIX", "MIX_RGB"):
        for sock in _mix_color_inputs(node):
            n = _image_node_of(sock)
            if n is not None:
                return n
    return None


def _mix_color_inputs(node):
    """The two colour inputs of a Mix (new RGBA mode) or MixRGB node, A first."""
    if node.type == "MIX":
        a = next((i for i in node.inputs if i.name == "A" and i.type == "RGBA" and i.enabled), None)
        b = next((i for i in node.inputs if i.name == "B" and i.type == "RGBA" and i.enabled), None)
        return [x for x in (a, b) if x is not None]
    return [node.inputs[1], node.inputs[2]]


def _image_of(socket):
    """Image feeding a socket: direct Image Texture, one channel through Separate Color / RGB / XYZ, or the
    textured input of a Mix node (e.g. base colour x AO: the AO multiply is dropped).
    Returns (image, channel 0..3) or (None, 0)."""
    node, out = _source(socket)
    if node is None:
        return None, 0
    if node.type == "TEX_IMAGE" and node.image is not None:
        return node.image, 3 if out.name == "Alpha" else 0
    if node.type in ("SEPARATE_COLOR", "SEPRGB", "SEPARATE_RGB", "SEPXYZ", "SEPARATE_XYZ"):
        names = {"Red": 0, "Green": 1, "Blue": 2, "R": 0, "G": 1, "B": 2, "X": 0, "Y": 1, "Z": 2}
        img, _ = _image_of(node.inputs[0])
        return img, names.get(out.name, 0)
    if node.type in ("MIX", "MIX_RGB"):
        for sock in _mix_color_inputs(node):
            img, ch = _image_of(sock)
            if img is not None:
                return img, ch
    return None, 0


def _ramp_remap(node):
    """A 2-stop linear Color Ramp as (pos0, pos1, value0, value1) on the grey value; None if not a ramp."""
    if node is None or node.type != "VALTORGB":
        return None
    el = node.color_ramp.elements
    if len(el) < 1:
        return None
    a, b = el[0], el[len(el) - 1]
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]  # noqa: E731
    if node.color_ramp.interpolation == "CONSTANT":
        mid = 0.5 * (a.position + b.position)
        return (mid - 1e-3, mid + 1e-3, lum(a.color), lum(b.color))
    return (a.position, b.position, lum(a.color), lum(b.color))


def _scalar_texture(socket):
    """Image channel feeding a grey input, optionally through a Color Ramp (remap).
    Returns (image, channel, remap or None)."""
    node, _ = _source(socket)
    remap = _ramp_remap(node)
    if remap is not None:
        img, ch = _image_of(node.inputs["Fac"] if "Fac" in node.inputs else node.inputs[0])
        return img, ch, remap
    img, ch = _image_of(socket)
    return img, ch, None


def _normal_texture(nmap):
    """Image of a Normal Map node and whether its green channel is flipped (DirectX normal map made OpenGL
    with Separate XYZ -> inverted ramp / 1-x on Y -> Combine XYZ)."""
    node, _ = _source(nmap.inputs["Color"])
    if node is not None and node.type in ("COMBXYZ", "COMBINE_XYZ", "COMBINE_COLOR", "COMBRGB"):
        img, _ = _image_of(node.inputs[0])
        ynode, _ = _source(node.inputs[1])
        flip = False
        r = _ramp_remap(ynode)
        if r is not None:
            flip = r[2] > r[3]
        elif ynode is not None and ynode.type == "MATH" and ynode.operation == "SUBTRACT":
            flip = not ynode.inputs[0].is_linked and abs(ynode.inputs[0].default_value - 1.0) < 1e-3
        return img, flip
    img, _ = _image_of(nmap.inputs["Color"])
    return img, False


def _uv_transform(img_node):
    """Scale / offset of a Mapping node in front of an Image Texture (rotation ignored)."""
    if img_node is None:
        return (1.0, 1.0, 0.0, 0.0)
    node, _ = _source(img_node.inputs["Vector"])
    if node is None or node.type != "MAPPING" or node.vector_type not in ("POINT", "TEXTURE"):
        return (1.0, 1.0, 0.0, 0.0)
    sc = node.inputs["Scale"].default_value if "Scale" in node.inputs else (1.0, 1.0, 1.0)
    lo = node.inputs["Location"].default_value if "Location" in node.inputs else (0.0, 0.0, 0.0)
    if node.vector_type == "TEXTURE":  # inverse transform
        sx, sy = (1.0 / sc[0] if sc[0] else 1.0), (1.0 / sc[1] if sc[1] else 1.0)
        return (sx, sy, -lo[0] * sx, -lo[1] * sy)
    return (sc[0], sc[1], lo[0], lo[1])


ALPHA_OPAQUE, ALPHA_CLIP, ALPHA_BLEND = 0, 1, 2


def _input(node, *names):
    """First existing input socket among `names` (socket names changed between Blender versions)."""
    for n in names:
        s = node.inputs.get(n)
        if s is not None:
            return s
    return None


def _blended(mat):
    """True when the material asks for real alpha blending (EEVEE 'Blended' / legacy 'Alpha Blend')."""
    method = getattr(mat, "surface_render_method", None)
    if method is not None:
        return method == "BLENDED"
    return getattr(mat, "blend_method", "OPAQUE") == "BLEND"


class _Material:
    __slots__ = ("base", "metallic", "roughness", "emission", "flags", "tex", "channels", "normal_strength",
                 "transmission", "ior", "alpha", "alpha_mode", "alpha_from_tex", "rough_remap", "normal_flip_y", "uv", "alpha_channel")

    def __init__(self):
        self.base = (0.8, 0.8, 0.8, 1.0)
        self.metallic, self.roughness = 0.0, 0.5
        self.emission = (0.0, 0.0, 0.0)
        self.flags = MAT_DOUBLE_SIDED
        self.tex = {"base": None, "metal": None, "rough": None, "normal": None, "emission": None, "alpha": None}
        self.channels = 0
        self.normal_strength = 1.0
        self.transmission = 0.0   # 1 = glass
        self.ior = 1.45
        self.alpha = 1.0
        self.alpha_mode = ALPHA_OPAQUE
        self.alpha_from_tex = False  # alpha from a texture (tex["alpha"], channel alpha_channel)
        self.alpha_channel = 3
        self.rough_remap = (0.0, 1.0, 0.0, 1.0)  # Color Ramp on the roughness texture: pos0, pos1, value0, value1
        self.normal_flip_y = False
        self.uv = (1.0, 1.0, 0.0, 0.0)  # Mapping node: uv * scale + offset


def _material_params(mat):
    m = _Material()
    if mat is None:
        return m
    m.flags = 0 if mat.use_backface_culling else MAT_DOUBLE_SIDED
    node = _principled(mat)
    surf, _ = _output_links(mat)
    if surf is not None and surf.type == "EMISSION":
        # Pure Emission shader: a light-emitting surface.
        c = surf.inputs["Color"].default_value
        st = surf.inputs["Strength"].default_value
        m.base = (0.0, 0.0, 0.0, 1.0)
        m.roughness = 1.0
        m.emission = (c[0] * st, c[1] * st, c[2] * st)
        img, _ = _image_of(surf.inputs["Color"])
        if img is not None:
            m.tex["emission"] = img
            m.emission = (st, st, st)
        return m
    if surf is not None and surf.type in ("BSDF_GLASS", "BSDF_REFRACTION"):
        # Glass / Refraction BSDF: fully transmissive dielectric tinted by its colour.
        m.base = tuple(surf.inputs["Color"].default_value)
        m.roughness = surf.inputs["Roughness"].default_value
        m.ior = surf.inputs["IOR"].default_value
        m.transmission = 1.0
        m.metallic = 0.0
        img, ch, remap = _scalar_texture(surf.inputs["Roughness"])
        if img is not None:
            m.tex["rough"], m.channels = img, ch
            if remap is not None:
                m.rough_remap = remap
            m.uv = _uv_transform(_image_node_of(surf.inputs["Roughness"]))
        img, _ = _image_of(surf.inputs["Color"])
        if img is not None:
            m.tex["base"] = img
            m.base = (1.0, 1.0, 1.0, 1.0)
        return m
    if node is None:
        m.base = tuple(mat.diffuse_color)
        m.metallic, m.roughness = mat.metallic, mat.roughness
        return m
    base_in = node.inputs["Base Color"]
    m.base = tuple(base_in.default_value)
    m.metallic = node.inputs["Metallic"].default_value
    m.roughness = node.inputs["Roughness"].default_value
    img, _ = _image_of(base_in)
    if img is not None:
        m.tex["base"] = img
        m.base = (1.0, 1.0, 1.0, 1.0)  # a linked socket ignores its default value
    img, ch, remap = _scalar_texture(node.inputs["Roughness"])
    if img is not None:
        m.tex["rough"], m.channels = img, m.channels | ch
        if remap is not None:
            m.rough_remap = remap
    img, ch = _image_of(node.inputs["Metallic"])
    if img is not None:
        m.tex["metal"], m.channels = img, m.channels | (ch << 2)
    nmap, _ = _source(node.inputs["Normal"])
    if nmap is not None and nmap.type == "NORMAL_MAP":
        img, m.normal_flip_y = _normal_texture(nmap)
        if img is not None:
            m.tex["normal"] = img
            m.normal_strength = nmap.inputs["Strength"].default_value
    for sock in (base_in, node.inputs["Roughness"], node.inputs["Metallic"], node.inputs["Normal"]):
        inode = _image_node_of(sock)
        if inode is None and sock.is_linked:
            nm, _ = _source(sock)
            if nm is not None and nm.type == "NORMAL_MAP":
                inode = _image_node_of(nm.inputs["Color"])
        if inode is not None:
            m.uv = _uv_transform(inode)
            break
    tr = _input(node, "Transmission Weight", "Transmission")
    if tr is not None:
        m.transmission = tr.default_value
    ior = _input(node, "IOR")
    if ior is not None:
        m.ior = ior.default_value
    alpha_in = _input(node, "Alpha")
    if alpha_in is not None:
        if alpha_in.is_linked:
            img, ch = _image_of(alpha_in)
            if img is not None:
                # Image Texture Alpha (or a grey channel of any image) -> Principled Alpha: leaves, grates, decals.
                m.tex["alpha"], m.alpha_channel = img, ch
                m.alpha_from_tex = True
                m.alpha_mode = ALPHA_BLEND if _blended(mat) else ALPHA_CLIP
        else:
            m.alpha = alpha_in.default_value
            if m.alpha < 0.999:
                m.alpha_mode = ALPHA_BLEND
    ec = node.inputs.get("Emission Color")
    es = node.inputs.get("Emission Strength")
    if ec is not None and es is not None:
        strength = es.default_value
        img, _ = _image_of(ec)
        if img is not None and strength > 0.0:
            m.tex["emission"] = img
            m.emission = (strength, strength, strength)
        else:
            m.emission = tuple(c * strength for c in ec.default_value[:3])
    return m


def _extract_submeshes(ob_eval):
    """Splits the evaluated mesh by material slot. Returns a list of
    (slot, _Material, corner_count, positions, normals, uvs or None)."""
    try:
        mesh = ob_eval.to_mesh()
    except RuntimeError:
        return None
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        tri_count = len(mesh.loop_triangles)
        slots = [s.material for s in ob_eval.material_slots] or list(mesh.materials) or [None]
        if tri_count == 0:
            return []
        tri_loops = np.empty(tri_count * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_loops)
        tri_mat = np.empty(tri_count, np.int32)
        mesh.loop_triangles.foreach_get("material_index", tri_mat)
        loop_count = len(mesh.loops)
        loop_vert = np.empty(loop_count, np.int32)
        mesh.loops.foreach_get("vertex_index", loop_vert)
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        cn = np.empty(loop_count * 3, np.float32)
        mesh.corner_normals.foreach_get("vector", cn)
        uv_all = None
        if mesh.uv_layers.active is not None:
            uv_all = np.empty(loop_count * 2, np.float32)
            mesh.uv_layers.active.data.foreach_get("uv", uv_all)
            uv_all = uv_all.reshape(-1, 2)
        co, cn = co.reshape(-1, 3), cn.reshape(-1, 3)
        result = []
        for slot in np.unique(tri_mat):
            tris = np.nonzero(tri_mat == slot)[0]
            loops = tri_loops.reshape(-1, 3)[tris].reshape(-1)
            pos = np.ascontiguousarray(co[loop_vert[loops]])
            nrm = np.ascontiguousarray(cn[loops])
            uv = np.ascontiguousarray(uv_all[loops]) if uv_all is not None else None
            mat = slots[min(int(slot), len(slots) - 1)] if slots else None
            result.append((int(slot), _material_params(mat), len(loops), pos, nrm, uv))
        return result
    finally:
        ob_eval.to_mesh_clear()


def _image_pixels(image, max_size):
    """RGBA pixels (bottom row first) as bytes, downscaled by 2x2 averaging to fit max_size."""
    w, h = image.size
    if w == 0 or h == 0:
        return None
    px = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)
    while max(w, h) > max_size and w > 1 and h > 1:
        w2, h2 = w // 2, h // 2
        px = px[: h2 * 2, : w2 * 2].reshape(h2, 2, w2, 2, 4).mean(axis=(1, 3))
        w, h = w2, h2
    if image.is_float:
        return w, h, TEX_RGBA16F, np.ascontiguousarray(px, dtype=np.float16).tobytes()
    fmt = TEX_SRGB8 if image.colorspace_settings.name == "sRGB" else TEX_UNORM8  # Non-Color / linear data
    return w, h, fmt, (np.clip(px, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).tobytes()


def _world_hdri(world):
    """(image, strength, z_rotation) of a world whose Background colour is an Environment Texture."""
    if world is None or not world.node_tree:
        return None
    for node in world.node_tree.nodes:
        if node.type != "BACKGROUND":
            continue
        env, _ = _source(node.inputs["Color"])
        if env is None or env.type != "TEX_ENVIRONMENT" or env.image is None:
            return None
        rot = 0.0
        mapping, _ = _source(env.inputs["Vector"])
        if mapping is not None and mapping.type == "MAPPING":
            r = mapping.inputs.get("Rotation")
            if r is not None:
                rot = r.default_value[2]
        return env.image, node.inputs["Strength"].default_value, rot
    return None


def _view_camera(context_wm):
    """Finds the largest 3D viewport and returns (view_matrix, fov_y, clip_start, ortho)."""
    best = None
    for window in context_wm.windows:
        screen = window.screen
        if screen is None:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            size = area.width * area.height
            if best is None or size > best[0]:
                best = (size, area)
    if best is None:
        return None
    space = best[1].spaces.active
    r3d = space.region_3d
    wm = r3d.window_matrix
    ortho = not r3d.is_perspective
    if ortho:
        fov_or_half = 1.0 / wm[1][1] if wm[1][1] != 0 else 10.0  # orthographic half height
    else:
        fov_or_half = 2.0 * math.atan(1.0 / wm[1][1]) if wm[1][1] != 0 else 0.8
    dof = (0, 10.0, 2.8, 50.0, 36.0)
    scene = bpy.context.scene
    if r3d.view_perspective == "CAMERA" and scene.camera is not None and scene.camera.type == "CAMERA":
        dof = _camera_dof(scene.camera)  # Blender only shows camera DOF when looking through the camera
    return (r3d.view_matrix.copy(), fov_or_half, space.clip_start, ortho,
            tuple(r3d.view_location), r3d.view_distance, dof)


def _camera_dof(cam_ob):
    """(enabled, focus distance m, f-stop, lens mm, sensor width mm) of a camera object."""
    cam = cam_ob.data
    d = cam.dof
    focus = d.focus_distance
    if d.focus_object is not None:
        fwd = (cam_ob.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
        focus = max((d.focus_object.matrix_world.translation - cam_ob.matrix_world.translation).dot(fwd), 0.01)
    sensor = cam.sensor_width if cam.sensor_fit != "VERTICAL" else cam.sensor_height
    return (1 if d.use_dof else 0, focus, d.aperture_fstop, cam.lens, sensor)


def _object_camera(scene, cam_ob):
    cam = cam_ob.data
    rx = scene.render.resolution_x * scene.render.pixel_aspect_x
    ry = scene.render.resolution_y * scene.render.pixel_aspect_y
    aspect = rx / max(ry, 1e-6)
    fit = cam.sensor_fit
    if fit == "AUTO":
        fit = "HORIZONTAL" if aspect >= 1.0 else "VERTICAL"
    ortho = cam.type == "ORTHO"
    if ortho:
        half = cam.ortho_scale * 0.5
        fov_or_half = half / aspect if fit == "HORIZONTAL" else half
    elif fit == "HORIZONTAL":
        fov_x = 2.0 * math.atan(cam.sensor_width / (2.0 * cam.lens))
        fov_or_half = 2.0 * math.atan(math.tan(fov_x / 2.0) / aspect)
    else:
        sensor = cam.sensor_width if cam.sensor_fit == "AUTO" else cam.sensor_height
        fov_or_half = 2.0 * math.atan(sensor / (2.0 * cam.lens))
    mw = cam_ob.matrix_world
    forward = -(mw.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized()
    pivot = tuple(mw.translation + forward * 10.0)
    return mw.inverted(), fov_or_half, cam.clip_start, ortho, pivot, 10.0, _camera_dof(cam_ob)


def _matrix_bytes(m):
    # mathutils is row-major; the renderer expects column-major floats.
    return np.asarray(m, dtype=np.float32).T.tobytes()


# --------------------------------------------------------------------------- emissive surfaces -> rectangle lights
def _emitter_radiance(mat):
    """Radiance of a material that can become a rectangle light (bright, untextured, opaque emission), else None."""
    if mat.tex["emission"] is not None or mat.transmission > 0.0 or mat.alpha_mode != ALPHA_OPAQUE:
        return None
    e = tuple(float(c) for c in mat.emission[:3])
    return e if max(e) >= 0.3 else None


def _fit_emitter_quads(pos):
    """Rectangles (object space) covering an emissive triangle soup: [(center, normal, tangent, sx, sy)], or [] when
    rectangles cannot represent it (curved / ring-shaped / too many pieces): it then stays in the GI path."""
    tris = np.asarray(pos, dtype=np.float64).reshape(-1, 3, 3)
    if len(tris) == 0 or len(tris) > 4000:
        return []
    cr = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    a2 = np.linalg.norm(cr, axis=1)
    keep = a2 > 1e-12
    if not keep.any():
        return []
    tris, n, area = tris[keep], cr[keep] / a2[keep, None], 0.5 * a2[keep]
    cen = tris.mean(axis=1)
    total = area.sum()
    extent = float(np.linalg.norm(tris.reshape(-1, 3).max(axis=0) - tris.reshape(-1, 3).min(axis=0)))
    tol = 0.005 + 0.01 * extent
    clusters = []  # [normal, plane offset, [triangle indices]]
    for i in np.argsort(-area):
        for c in clusters:
            if float(np.dot(n[i], c[0])) > 0.97 and abs(float(np.dot(cen[i], c[0])) - c[1]) < tol:
                c[2].append(i)
                break
        else:
            if len(clusters) >= 64:
                return []
            clusters.append([n[i], float(np.dot(cen[i], n[i])), [i]])
    # Keep the biggest planes (up to 6); slivers such as bevels are ignored as long as 90 % of the emitting area
    # is represented.
    clusters.sort(key=lambda c: -float(area[np.asarray(c[2])].sum()))
    clusters = clusters[:6]
    quads = []
    covered = 0.0
    for nrm0, _, idx in clusters:
        if float(area[np.asarray(idx)].sum()) < 0.01 * total:
            continue
        idx = np.asarray(idx)
        nrm = (n[idx] * area[idx, None]).sum(axis=0)
        nrm /= max(np.linalg.norm(nrm), 1e-12)
        pts = tris[idx].reshape(-1, 3)
        helper = np.array([0.0, 0.0, 1.0]) if abs(nrm[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t0 = np.cross(helper, nrm); t0 /= np.linalg.norm(t0)
        t1 = np.cross(nrm, t0)
        o = pts.mean(axis=0)
        uv = np.stack([(pts - o) @ t0, (pts - o) @ t1], axis=1)
        # Minimum-area bounding rectangle: try the directions of the longest mesh edges (a rectangle's optimal
        # orientation is along one of its hull edges) and keep the tightest.
        tri2 = uv.reshape(-1, 3, 2)
        edges = np.concatenate([tri2[:, 1] - tri2[:, 0], tri2[:, 2] - tri2[:, 1], tri2[:, 0] - tri2[:, 2]])
        el = np.linalg.norm(edges, axis=1)
        cand = edges[np.argsort(-el)[:48]]
        cand = cand[np.linalg.norm(cand, axis=1) > 1e-9]
        best = None
        for d in cand:
            d = d / np.linalg.norm(d)
            e = np.array([-d[1], d[0]])
            pu2, pv2 = uv @ d, uv @ e
            a = (pu2.max() - pu2.min()) * (pv2.max() - pv2.min())
            if best is None or a < best[0] - 1e-12:
                best = (a, d)
        ax = best[1] if best is not None else np.array([1.0, 0.0])
        tangent = ax[0] * t0 + ax[1] * t1
        bit = np.cross(nrm, tangent)
        pu, pv = (pts - o) @ tangent, (pts - o) @ bit
        su, sv = float(pu.max() - pu.min()), float(pv.max() - pv.min())
        carea = float(area[idx].sum())
        if su * sv <= 1e-8 or carea / (su * sv) < 0.55:
            return []  # not rectangular enough (ring, L-shape...)
        center = o + tangent * (0.5 * (pu.max() + pu.min())) + bit * (0.5 * (pv.max() + pv.min()))
        quads.append((center, nrm, tangent, max(su, 1e-3), max(sv, 1e-3)))
        covered += carea
    return quads if covered >= 0.9 * total else []


# --------------------------------------------------------------------------- bridge
class Bridge:
    def __init__(self):
        self.sock = None
        self.sender = None
        self.mesh_ids = {}  # legacy
        self.object_parts = {}  # object key -> [(material slot, mesh id)]
        self.emitter_quads = {}  # mesh id -> ([quads in object space], radiance)
        self.next_mesh_id = 1
        self.dirty_objects = set()
        self.need_sync = False
        self.need_lighting = True
        self.last_camera = None
        self.last_lighting = None
        self.meshes_sent = 0
        self.texture_ids = {}   # image name -> texture id
        self.next_texture_id = 1
        self.dirty_images = set()
        self.max_texture_size = 2048
        self.textures_sent = 0

    @property
    def connected(self):
        return self.sender is not None and self.sender.alive

    def connect(self, host, port):
        sock = socket.create_connection((host, port), timeout=2.0)
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        self.sock = sock
        self.sender = _Sender(sock)
        self.sender.send(MSG_HELLO, struct.pack("<I", PROTOCOL_VERSION))

    def disconnect(self):
        if self.sender:
            self.sender.close()
            self.sender.thread.join(timeout=2.0)
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None
        self.sender = None
        self.mesh_ids.clear()
        self.object_parts.clear()
        self.texture_ids.clear()
        self.last_camera = None
        self.last_lighting = None

    # ---- geometry + instances
    def full_sync(self, depsgraph):
        self.mesh_ids.clear()
        self.object_parts.clear()
        self.emitter_quads.clear()
        self.texture_ids.clear()
        self.sender.send(MSG_CLEAR)
        self.last_lighting = None
        self.send_lighting(depsgraph.scene_eval)
        self.sync(depsgraph, resend_all=True)

    def sync(self, depsgraph, resend_all=False):
        dirty = self.dirty_objects
        self.dirty_objects = set()
        self.need_sync = False
        seen = set()
        rows = []
        for inst in depsgraph.object_instances:
            ob = inst.object
            if ob.type not in MESH_TYPES:
                continue
            if not inst.is_instance and not inst.show_self:
                continue
            if _volume_only(ob.original if hasattr(ob, "original") else ob):
                continue  # rendered as volumetric fog, not as a surface
            data_name = ob.data.name if ob.data is not None else ""
            key = ob.name + "\x00" + data_name
            if key not in seen:
                seen.add(key)
                if resend_all or key not in self.object_parts or ob.name in dirty:
                    self._send_object(key, ob)
            parts = self.object_parts.get(key)
            if not parts:
                continue
            if inst.is_instance:
                parent = inst.parent.name if inst.parent else ""
                ident = "I\x00%s\x00%s\x00%s" % (parent, key, tuple(inst.persistent_id))
            else:
                ident = "O\x00" + ob.name
            m = inst.matrix_world.copy()
            for slot, mesh_id in parts:
                rows.append((zlib.crc32(("%s\x00%d" % (ident, slot)).encode()), mesh_id, m))

        for key in [k for k in self.object_parts if k not in seen]:
            for _, mesh_id in self.object_parts.pop(key):
                self.emitter_quads.pop(mesh_id, None)
                self.sender.send(MSG_REMOVE_MESH, struct.pack("<I", mesh_id))
                self.mesh_ids.pop((key, _), None)

        arr = np.zeros(len(rows), INSTANCE_DTYPE)
        if rows:
            arr["id"] = [r[0] for r in rows]
            arr["mesh"] = [r[1] for r in rows]
            mats = np.array([r[2] for r in rows], dtype=np.float32)  # (n, 4, 4) row-major
            arr["m"] = mats.transpose(0, 2, 1).reshape(-1, 16)
        self.sender.send(MSG_INSTANCES, struct.pack("<I", len(rows)), arr.tobytes())
        self._send_emitters(rows)

    def _send_emitters(self, rows):
        """Emissive surfaces as world-space rectangle lights (the renderer shades them with LTC)."""
        recs = []
        for _, mesh_id, m in rows:
            entry = self.emitter_quads.get(mesh_id)
            if entry is None:
                continue
            quads, rad = entry
            M = np.array(m, dtype=np.float64)
            R = M[:3, :3]
            try:
                NI = np.linalg.inv(R).T
            except np.linalg.LinAlgError:
                continue
            for c, nrm, tan, su, sv in quads:
                cw = R @ c + M[:3, 3]
                tw = R @ (tan * su)
                bw = R @ (np.cross(nrm, tan) * sv)
                nw = NI @ nrm
                lt, lb, ln = np.linalg.norm(tw), np.linalg.norm(bw), np.linalg.norm(nw)
                if lt < 1e-6 or lb < 1e-6 or ln < 1e-9:
                    continue
                power = max(rad) * lt * lb
                recs.append((power, mesh_id, cw, nw / ln, tw / lt, lt, lb, rad))
        if os.environ.get("BRT_NO_EMITTERS"):  # diagnostics
            recs = []
        recs.sort(key=lambda r: -r[0])
        # A mesh is only handed over when ALL of its rectangles fit in the budget (its emission leaves the GI).
        kept = recs
        if len(recs) > MAX_EMITTER_LIGHTS:
            dropped = {r[1] for r in recs[MAX_EMITTER_LIGHTS:]}
            kept = [r for r in recs[:MAX_EMITTER_LIGHTS] if r[1] not in dropped]
        payload = [struct.pack("<I", len(kept))]
        for _, mesh_id, cw, nw, tw, lt, lb, rad in kept:
            payload.append(struct.pack("<I3f3f3f2f3f", mesh_id, *cw, *nw, *tw, lt, lb, *rad))
        self.sender.send(MSG_EMITTERS, *payload)

    def _texture(self, image):
        """Sends an image once (or again after it changed). Returns its texture id, or -1."""
        if image is None:
            return -1
        tid = self.texture_ids.get(image.name)
        if tid is not None and image.name not in self.dirty_images:
            return tid
        self.dirty_images.discard(image.name)
        try:
            data = _image_pixels(image, self.max_texture_size)
        except Exception as e:  # missing file, unsupported format...
            print("Blender RT: cannot read image %s: %s" % (image.name, e))
            data = None
        if data is None:
            return -1
        if tid is None:
            tid = self.next_texture_id
            self.next_texture_id += 1
            self.texture_ids[image.name] = tid
        w, h, fmt, pixels = data
        self.sender.send(MSG_TEXTURE, struct.pack("<IIII", tid, w, h, fmt), pixels)
        self.textures_sent += 1
        return tid

    def _send_object(self, key, ob_eval):
        parts = _extract_submeshes(ob_eval)
        if parts is None:
            return
        old = {slot: mid for slot, mid in self.object_parts.get(key, [])}
        new_parts = []
        for slot, mat, corners, pos, nrm, uv in parts:
            mesh_id = old.pop(slot, None)
            if mesh_id is None:
                mesh_id = self.next_mesh_id
                self.next_mesh_id += 1
            tex = [self._texture(mat.tex[k]) for k in ("base", "metal", "rough", "normal", "emission")]
            tex_alpha = self._texture(mat.tex["alpha"])
            flags = mat.flags | (MESH_HAS_UV if uv is not None else 0)
            base = (*mat.base[:3], mat.alpha)
            header = struct.pack("<I4f2f3fI5iIf2fII4f4fIiII", mesh_id, *base, mat.metallic, mat.roughness, *mat.emission,
                                 flags, *tex, mat.channels, mat.normal_strength, mat.transmission, mat.ior,
                                 mat.alpha_mode, 1 if mat.alpha_from_tex else 0, *mat.rough_remap, *mat.uv,
                                 1 if mat.normal_flip_y else 0, tex_alpha, mat.alpha_channel, corners)
            chunks = [header, pos.tobytes(), nrm.tobytes()]
            if uv is not None:
                chunks.append(uv.tobytes())
            self.sender.send(MSG_MESH, *chunks)
            rad = _emitter_radiance(mat)
            quads = _fit_emitter_quads(pos) if rad is not None else []
            if quads:
                self.emitter_quads[mesh_id] = (quads, rad)
            else:
                self.emitter_quads.pop(mesh_id, None)
            self.meshes_sent += 1
            new_parts.append((slot, mesh_id))
        for mesh_id in old.values():  # material slots that disappeared
            self.sender.send(MSG_REMOVE_MESH, struct.pack("<I", mesh_id))
        self.object_parts[key] = new_parts

    # ---- camera + lighting
    def send_camera(self, view, fov_or_half, clip_start, ortho, pivot=(0.0, 0.0, 0.0), distance=10.0,
                    dof=(0, 10.0, 2.8, 50.0, 36.0)):
        # fov_or_half: vertical FOV in radians, or the orthographic half height when ortho.
        payload = _matrix_bytes(view) + struct.pack(
            "<ffI3ffIffff", fov_or_half, clip_start, 1 if ortho else 0, *pivot, distance, *dof)
        if payload != self.last_camera:
            self.last_camera = payload
            self.sender.send(MSG_CAMERA, payload)

    def send_lighting(self, scene):
        sun_dir, sun_col, strength, has_sun = (0.0, 0.0, -1.0), (1.0, 1.0, 1.0), 0.0, 0
        sun_angle = 0.00918  # Blender default (0.526 deg)
        lights = []
        fogs = []
        for ob in scene.objects:
            if not ob.visible_get():
                continue
            if ob.type == "LIGHT":
                d = ob.data
                mw = ob.matrix_world
                direction = (mw.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                if d.type == "SUN":
                    if d.energy > strength:  # the strongest sun drives the sun light + cascaded shadows
                        sun_dir, sun_col, strength, has_sun = tuple(direction), tuple(d.color), d.energy, 1
                        sun_angle = getattr(d, "angle", sun_angle)  # soft shadow size
                    continue
                ltype = LIGHT_TYPES.get(d.type)
                if ltype is None:
                    continue
                size_x = size_y = 0.0
                if d.type == "AREA":
                    size_x = d.size
                    size_y = d.size_y if d.shape in ("RECTANGLE", "ELLIPSE") else d.size
                cutoff = d.cutoff_distance if getattr(d, "use_custom_distance", False) else 0.0
                lights.append(struct.pack(
                    "<I3f3f3fffffffIf3f", ltype, *mw.translation, *direction, *d.color, d.energy,
                    getattr(d, "shadow_soft_size", 0.0), getattr(d, "spot_size", 0.785), getattr(d, "spot_blend", 0.15),
                    size_x, size_y, 1 if d.use_shadow else 0, cutoff,
                    *(mw.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()))
            elif ob.type in MESH_TYPES and _volume_only(ob):
                vp = _volume_params(ob)
                if vp is None:
                    continue
                corners = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
                lo = [min(c[i] for c in corners) for i in range(3)]
                hi = [max(c[i] for c in corners) for i in range(3)]
                density, color, aniso = vp
                fogs.append(struct.pack("<3f3ff3ff", *lo, *hi, density, *color, aniso))
        vs = scene.view_settings
        look = vs.look.lower()
        look_id = 0
        for key, value in (("punchy", 1), ("golden", 2), ("greyscale", 3), ("very high", 4), ("medium high", 6),
                           ("high", 5), ("medium low", 7), ("very low", 9), ("low", 8)):
            if key in look:
                look_id = value
                break
        self.sender.send(MSG_VIEW, struct.pack("<IIff", VIEW_TRANSFORMS.get(vs.view_transform, 0), look_id,
                                               vs.exposure, vs.gamma))
        self.sender.send(MSG_LIGHTS, struct.pack("<I", len(lights)), *lights)
        self.sender.send(MSG_FOG, struct.pack("<I", len(fogs)), *fogs)
        ambient = (0.05, 0.05, 0.05)
        world = scene.world
        if world is not None:
            ambient = tuple(world.color)
            if world.node_tree:
                for node in world.node_tree.nodes:
                    if node.type == "BACKGROUND":
                        c = node.inputs["Color"].default_value
                        s = node.inputs["Strength"].default_value
                        ambient = (c[0] * s, c[1] * s, c[2] * s)
                        break
        exposure = scene.view_settings.exposure
        hdri_id, hdri_strength, hdri_rot = -1, 1.0, 0.0
        hdri = _world_hdri(world)
        if hdri is not None:
            hdri_id = self._texture(hdri[0])
            hdri_strength, hdri_rot = hdri[1], hdri[2]
        payload = struct.pack("<3f3ff3ffIifff", *sun_dir, *sun_col, strength, *ambient, exposure, has_sun,
                              hdri_id, hdri_strength, hdri_rot, sun_angle)
        self.last_lighting = payload
        self.sender.send(MSG_LIGHTING, payload)


_bridge = Bridge()


# --------------------------------------------------------------------------- handlers / timer
def _on_depsgraph_update(scene, depsgraph):
    if not _bridge.connected:
        return
    for update in depsgraph.updates:
        idb = update.id
        if isinstance(idb, bpy.types.Object):
            if idb.type == "LIGHT" or _volume_only(idb):
                _bridge.need_lighting = True
                continue
            if update.is_updated_geometry:
                _bridge.dirty_objects.add(idb.name)
            _bridge.need_sync = True
        elif isinstance(idb, bpy.types.Material):
            for ob in scene.objects:
                if any(s.material is not None and s.material.name == idb.name for s in ob.material_slots):
                    _bridge.dirty_objects.add(ob.name)
            _bridge.need_sync = True
        elif isinstance(idb, bpy.types.Image):
            _bridge.dirty_images.add(idb.name)
            _bridge.need_lighting = True
            for ob in scene.objects:
                if any(sl.material is not None for sl in ob.material_slots):
                    _bridge.dirty_objects.add(ob.name)
            _bridge.need_sync = True
        elif isinstance(idb, (bpy.types.Light, bpy.types.World)):
            _bridge.need_lighting = True
        elif isinstance(idb, (bpy.types.Scene, bpy.types.Collection)):
            _bridge.need_sync = True
            _bridge.need_lighting = True


def _on_frame_change(scene, depsgraph):
    _on_depsgraph_update(scene, depsgraph)


def _tick():
    if not _bridge.connected:
        props = bpy.context.window_manager.blender_rt
        if _bridge.sender is not None and not _bridge.sender.alive:
            props.status = "Disconnected: " + (_bridge.sender.error or "")
            _stop_live()
            _bridge.disconnect()
        return None
    try:
        context = bpy.context
        props = context.window_manager.blender_rt
        # Don't pile up work if the renderer is still digesting large meshes.
        if _bridge.sender.pending() < 8:
            depsgraph = context.evaluated_depsgraph_get()
            if _bridge.need_sync:
                _bridge.sync(depsgraph)
            if _bridge.need_lighting:
                _bridge.need_lighting = False
                _bridge.send_lighting(depsgraph.scene_eval)
        cam = None
        if props.camera_source == "SCENE" and context.scene.camera is not None:
            cam = _object_camera(context.scene, context.scene.camera)
        else:
            cam = _view_camera(context.window_manager)
        if cam is not None:
            _bridge.send_camera(*cam)
        props.status = "Connected | %d meshes, %d textures | %.1f MB" % (
            _bridge.meshes_sent, _bridge.textures_sent, _bridge.sender.bytes_sent / 1e6)
    except Exception as e:  # keep the timer alive no matter what
        print("Blender RT bridge error:", e)
    return 1.0 / 120.0


def _start_live():
    if _on_depsgraph_update not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph_update)
    if _on_frame_change not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_on_frame_change)
    if not bpy.app.timers.is_registered(_tick):
        bpy.app.timers.register(_tick, first_interval=0.0)


def _stop_live():
    if _on_depsgraph_update in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(_on_depsgraph_update)
    if _on_frame_change in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(_on_frame_change)
    if bpy.app.timers.is_registered(_tick):
        bpy.app.timers.unregister(_tick)


# --------------------------------------------------------------------------- UI
class BRT_Props(bpy.types.PropertyGroup):
    host: bpy.props.StringProperty(name="Host", default="127.0.0.1")
    port: bpy.props.IntProperty(name="Port", default=52790, min=1, max=65535)
    renderer_path: bpy.props.StringProperty(
        name="Renderer", subtype="FILE_PATH", default=r"E:\blender_rt\build\blender_rt.exe"
    )
    camera_source: bpy.props.EnumProperty(
        name="Camera",
        items=[("VIEWPORT", "Viewport", "Follow the 3D viewport"), ("SCENE", "Scene Camera", "Use the active camera")],
        default="VIEWPORT",
    )
    status: bpy.props.StringProperty(name="Status", default="Not connected")
    max_texture_size: bpy.props.EnumProperty(
        name="Max Texture Size",
        items=[("1024", "1K", ""), ("2048", "2K", ""), ("4096", "4K", ""), ("8192", "8K", "")],
        default="2048",
        description="Larger images are downscaled before streaming (saves VRAM and transfer time)",
    )


def _connect(context):
    props = context.window_manager.blender_rt
    _bridge.connect(props.host, props.port)
    _bridge.meshes_sent = 0
    _bridge.max_texture_size = int(props.max_texture_size)
    _bridge.full_sync(context.evaluated_depsgraph_get())
    _start_live()
    props.status = "Connected"


class BRT_OT_connect(bpy.types.Operator):
    bl_idname = "blender_rt.connect"
    bl_label = "Connect"
    bl_description = "Connect to a running Blender RT renderer and stream the scene"

    def execute(self, context):
        if _bridge.connected:
            return {"FINISHED"}
        try:
            _connect(context)
        except OSError as e:
            context.window_manager.blender_rt.status = "Cannot connect: %s" % e
            self.report({"ERROR"}, "Blender RT renderer not reachable (%s). Is it running?" % e)
            return {"CANCELLED"}
        return {"FINISHED"}


class BRT_OT_launch(bpy.types.Operator):
    bl_idname = "blender_rt.launch"
    bl_label = "Launch Renderer"
    bl_description = "Start the Blender RT renderer and connect to it"

    def execute(self, context):
        props = context.window_manager.blender_rt
        exe = bpy.path.abspath(props.renderer_path)
        if not os.path.isfile(exe):
            self.report({"ERROR"}, "Renderer not found: %s" % exe)
            return {"CANCELLED"}
        subprocess.Popen([exe, "--no-test-scene", "--port", str(props.port)], cwd=os.path.dirname(exe))
        attempts = [0]

        def try_connect():
            attempts[0] += 1
            try:
                _connect(bpy.context)
                return None
            except OSError:
                if attempts[0] > 40:
                    bpy.context.window_manager.blender_rt.status = "Renderer did not start"
                    return None
                return 0.25

        bpy.app.timers.register(try_connect, first_interval=0.5)
        props.status = "Launching..."
        return {"FINISHED"}


class BRT_OT_disconnect(bpy.types.Operator):
    bl_idname = "blender_rt.disconnect"
    bl_label = "Disconnect"

    def execute(self, context):
        _stop_live()
        _bridge.disconnect()
        context.window_manager.blender_rt.status = "Not connected"
        return {"FINISHED"}


class BRT_OT_resync(bpy.types.Operator):
    bl_idname = "blender_rt.resync"
    bl_label = "Full Resync"
    bl_description = "Resend all geometry, materials and lighting"

    def execute(self, context):
        if _bridge.connected:
            _bridge.full_sync(context.evaluated_depsgraph_get())
        return {"FINISHED"}


class BRT_PT_panel(bpy.types.Panel):
    bl_label = "Blender RT"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Blender RT"

    def draw(self, context):
        props = context.window_manager.blender_rt
        layout = self.layout
        col = layout.column()
        if _bridge.connected:
            col.operator("blender_rt.disconnect", icon="CANCEL")
            col.operator("blender_rt.resync", icon="FILE_REFRESH")
        else:
            col.operator("blender_rt.launch", icon="PLAY")
            col.operator("blender_rt.connect", icon="LINKED")
        col.prop(props, "camera_source")
        col.prop(props, "max_texture_size")
        col.label(text=props.status)
        box = layout.box()
        box.prop(props, "renderer_path")
        row = box.row()
        row.prop(props, "host")
        row.prop(props, "port")


classes = (BRT_Props, BRT_OT_connect, BRT_OT_launch, BRT_OT_disconnect, BRT_OT_resync, BRT_PT_panel)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.WindowManager.blender_rt = bpy.props.PointerProperty(type=BRT_Props)


def unregister():
    _stop_live()
    _bridge.disconnect()
    del bpy.types.WindowManager.blender_rt
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
