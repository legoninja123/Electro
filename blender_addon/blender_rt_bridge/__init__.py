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
MSG_MESH = 2
MSG_REMOVE_MESH = 3
MSG_INSTANCES = 4
MSG_CAMERA = 5
MSG_LIGHTING = 6
MSG_CLEAR = 7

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
def _principled(mat):
    if mat is None:
        return None
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                return node
    return None


def _material_params(ob_eval, mesh):
    mat = None
    if ob_eval.material_slots:
        mat = ob_eval.material_slots[0].material
    elif mesh.materials:
        mat = mesh.materials[0]
    base = (0.8, 0.8, 0.8, 1.0)
    metallic, roughness, emission, flags = 0.0, 0.5, (0.0, 0.0, 0.0), MAT_DOUBLE_SIDED
    if mat is not None:
        flags = 0 if mat.use_backface_culling else MAT_DOUBLE_SIDED
        node = _principled(mat)
        if node is not None:
            base = tuple(node.inputs["Base Color"].default_value)
            metallic = node.inputs["Metallic"].default_value
            roughness = node.inputs["Roughness"].default_value
            ec = node.inputs.get("Emission Color")
            es = node.inputs.get("Emission Strength")
            if ec is not None and es is not None:
                emission = tuple(c * es.default_value for c in ec.default_value[:3])
        else:
            base = tuple(mat.diffuse_color)
            metallic, roughness = mat.metallic, mat.roughness
    return base, metallic, roughness, emission, flags


def _extract_mesh(ob_eval):
    """Returns (header_fields, positions bytes, normals bytes) as an unindexed triangle list."""
    try:
        mesh = ob_eval.to_mesh()
    except RuntimeError:
        return None
    if mesh is None:
        return None
    try:
        mesh.calc_loop_triangles()
        tri_count = len(mesh.loop_triangles)
        material = _material_params(ob_eval, mesh)
        if tri_count == 0:
            empty = np.zeros(0, np.float32)
            return material, 0, empty, empty
        tri_loops = np.empty(tri_count * 3, np.int32)
        mesh.loop_triangles.foreach_get("loops", tri_loops)
        loop_count = len(mesh.loops)
        loop_vert = np.empty(loop_count, np.int32)
        mesh.loops.foreach_get("vertex_index", loop_vert)
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        cn = np.empty(loop_count * 3, np.float32)
        mesh.corner_normals.foreach_get("vector", cn)
        pos = co.reshape(-1, 3)[loop_vert[tri_loops]]
        nrm = cn.reshape(-1, 3)[tri_loops]
        return material, tri_count * 3, np.ascontiguousarray(pos), np.ascontiguousarray(nrm)
    finally:
        ob_eval.to_mesh_clear()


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
    return (r3d.view_matrix.copy(), fov_or_half, space.clip_start, ortho,
            tuple(r3d.view_location), r3d.view_distance)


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
    return mw.inverted(), fov_or_half, cam.clip_start, ortho, pivot, 10.0


def _matrix_bytes(m):
    # mathutils is row-major; the renderer expects column-major floats.
    return np.asarray(m, dtype=np.float32).T.tobytes()


# --------------------------------------------------------------------------- bridge
class Bridge:
    def __init__(self):
        self.sock = None
        self.sender = None
        self.mesh_ids = {}  # key -> mesh id
        self.next_mesh_id = 1
        self.dirty_objects = set()
        self.need_sync = False
        self.need_lighting = True
        self.last_camera = None
        self.last_lighting = None
        self.meshes_sent = 0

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
        self.last_camera = None
        self.last_lighting = None

    # ---- geometry + instances
    def full_sync(self, depsgraph):
        self.mesh_ids.clear()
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
            data_name = ob.data.name if ob.data is not None else ""
            key = ob.name + "\x00" + data_name
            if key not in seen:
                seen.add(key)
                if resend_all or key not in self.mesh_ids or ob.name in dirty:
                    self._send_mesh(key, ob)
            mesh_id = self.mesh_ids.get(key)
            if mesh_id is None:
                continue
            if inst.is_instance:
                parent = inst.parent.name if inst.parent else ""
                ident = "I\x00%s\x00%s\x00%s" % (parent, key, tuple(inst.persistent_id))
            else:
                ident = "O\x00" + ob.name
            rows.append((zlib.crc32(ident.encode()), mesh_id, inst.matrix_world.copy()))

        for key in [k for k in self.mesh_ids if k not in seen]:
            self.sender.send(MSG_REMOVE_MESH, struct.pack("<I", self.mesh_ids.pop(key)))

        arr = np.zeros(len(rows), INSTANCE_DTYPE)
        if rows:
            arr["id"] = [r[0] for r in rows]
            arr["mesh"] = [r[1] for r in rows]
            mats = np.array([r[2] for r in rows], dtype=np.float32)  # (n, 4, 4) row-major
            arr["m"] = mats.transpose(0, 2, 1).reshape(-1, 16)
        self.sender.send(MSG_INSTANCES, struct.pack("<I", len(rows)), arr.tobytes())

    def _send_mesh(self, key, ob_eval):
        result = _extract_mesh(ob_eval)
        if result is None:
            return
        (base, metallic, roughness, emission, flags), corners, pos, nrm = result
        mesh_id = self.mesh_ids.get(key)
        if mesh_id is None:
            mesh_id = self.next_mesh_id
            self.next_mesh_id += 1
            self.mesh_ids[key] = mesh_id
        header = struct.pack("<I4f2f3fII", mesh_id, *base[:4], metallic, roughness, *emission, flags, corners)
        self.sender.send(MSG_MESH, header, pos.tobytes(), nrm.tobytes())
        self.meshes_sent += 1

    # ---- camera + lighting
    def send_camera(self, view, fov_or_half, clip_start, ortho, pivot=(0.0, 0.0, 0.0), distance=10.0):
        # fov_or_half: vertical FOV in radians, or the orthographic half height when ortho.
        payload = _matrix_bytes(view) + struct.pack(
            "<ffI3ff", fov_or_half, clip_start, 1 if ortho else 0, *pivot, distance)
        if payload != self.last_camera:
            self.last_camera = payload
            self.sender.send(MSG_CAMERA, payload)

    def send_lighting(self, scene):
        sun_dir, sun_col, strength, has_sun = (0.0, 0.0, -1.0), (1.0, 1.0, 1.0), 0.0, 0
        for ob in scene.objects:
            if ob.type == "LIGHT" and ob.data.type == "SUN" and ob.visible_get():
                d = (ob.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
                sun_dir, sun_col, strength, has_sun = tuple(d), tuple(ob.data.color), ob.data.energy, 1
                break
        ambient = (0.05, 0.05, 0.05)
        world = scene.world
        if world is not None:
            ambient = tuple(world.color)
            if world.use_nodes and world.node_tree:
                for node in world.node_tree.nodes:
                    if node.type == "BACKGROUND":
                        c = node.inputs["Color"].default_value
                        s = node.inputs["Strength"].default_value
                        ambient = (c[0] * s, c[1] * s, c[2] * s)
                        break
        exposure = scene.view_settings.exposure
        payload = struct.pack("<3f3ff3ffI", *sun_dir, *sun_col, strength, *ambient, exposure, has_sun)
        if payload != self.last_lighting:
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
            if update.is_updated_geometry:
                _bridge.dirty_objects.add(idb.name)
            _bridge.need_sync = True
        elif isinstance(idb, bpy.types.Material):
            for ob in scene.objects:
                if any(s.material is not None and s.material.name == idb.name for s in ob.material_slots):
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
        props.status = "Connected | %d meshes sent | %.1f MB" % (_bridge.meshes_sent, _bridge.sender.bytes_sent / 1e6)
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


def _connect(context):
    props = context.window_manager.blender_rt
    _bridge.connect(props.host, props.port)
    _bridge.meshes_sent = 0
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
