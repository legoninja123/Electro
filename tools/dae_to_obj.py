"""Converts COLLADA (.dae) meshes to OBJ files MuJoCo can load (standard library only).

    .venv\\Scripts\\python -I tools\\dae_to_obj.py out_dir mesh1.dae [mesh2.dae ...]

For each input it writes, into out_dir:
    <stem>_<hash>_m<k>.obj   one file per material (triangles in that material), for visuals with their colors
    <stem>_<hash>_all.obj    every triangle, for collision shapes
and prints one JSON line per input:
    {"dae": path, "all": all.obj, "parts": [{"obj": file, "rgba": [r, g, b, a]}, ...]}
or {"dae": path, "error": text}.

Handled: <triangles>, <polylist>, <polygons> (fan triangulated), node transforms (matrix / translate / rotate /
scale, nested nodes, instance_node), <unit meter>, Y_UP / X_UP to Z_UP, material diffuse colors (textured
materials become light gray). Positions are in meters, in the file's Z-up frame, as ROS tools load them.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET


def strip_ns(root):
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def floats(text):
    return [float(v) for v in (text or "").split()]


def ints(text):
    return [int(v) for v in (text or "").split()]


def mat_mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def ident():
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def node_matrix(node):
    m = ident()
    for t in node:
        if t.tag == "matrix":
            v = floats(t.text)
            m = mat_mul(m, [v[0:4], v[4:8], v[8:12], v[12:16]])
        elif t.tag == "translate":
            x, y, z = floats(t.text)
            m = mat_mul(m, [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
        elif t.tag == "scale":
            x, y, z = floats(t.text)
            m = mat_mul(m, [[x, 0, 0, 0], [0, y, 0, 0], [0, 0, z, 0], [0, 0, 0, 1]])
        elif t.tag == "rotate":
            x, y, z, a = floats(t.text)
            n = math.sqrt(x * x + y * y + z * z) or 1.0
            x, y, z = x / n, y / n, z / n
            c, s, C = math.cos(math.radians(a)), math.sin(math.radians(a)), 1 - math.cos(math.radians(a))
            m = mat_mul(m, [[c + x * x * C, x * y * C - z * s, x * z * C + y * s, 0],
                            [y * x * C + z * s, c + y * y * C, y * z * C - x * s, 0],
                            [z * x * C - y * s, z * y * C + x * s, c + z * z * C, 0], [0, 0, 0, 1]])
    return m


def xform(m, p, w):
    return [m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3] * w for i in range(3)]


class Dae:
    def __init__(self, path):
        self.root = strip_ns(ET.parse(path).getroot())
        r = self.root
        unit = r.find("asset/unit")
        self.unit = float(unit.get("meter", "1")) if unit is not None else 1.0
        up = (r.findtext("asset/up_axis") or "Z_UP").strip()
        s = self.unit
        if up == "Y_UP":  # (x, y, z) -> (x, -z, y)
            self.base = [[s, 0, 0, 0], [0, 0, -s, 0], [0, s, 0, 0], [0, 0, 0, 1]]
        elif up == "X_UP":  # (x, y, z) -> (-y, x, z)
            self.base = [[0, -s, 0, 0], [s, 0, 0, 0], [0, 0, s, 0], [0, 0, 0, 1]]
        else:
            self.base = [[s, 0, 0, 0], [0, s, 0, 0], [0, 0, s, 0], [0, 0, 0, 1]]
        self.ids = {el.get("id"): el for el in r.iter() if el.get("id")}
        self.tris = {}  # material key -> (positions, normals) lists of triangle corners
        self.colors = {}

    def color(self, material_id):
        mat = self.ids.get(material_id)
        if mat is None:
            return [0.75, 0.75, 0.75, 1.0]
        ie = mat.find("instance_effect")
        eff = self.ids.get((ie.get("url") or "#")[1:]) if ie is not None else None
        if eff is None:
            return [0.75, 0.75, 0.75, 1.0]
        for tech in eff.iter("technique"):
            for shade in tech:
                d = shade.find("diffuse")
                if d is None:
                    continue
                c = d.find("color")
                if c is not None:
                    v = floats(c.text) + [1.0] * 4
                    tr = shade.find("transparency/float")
                    a = v[3]
                    if tr is not None and tr.text:
                        a = min(a, float(tr.text)) if float(tr.text) < 1 else a
                    return [v[0], v[1], v[2], a]
                if d.find("texture") is not None:
                    return [0.8, 0.8, 0.8, 1.0]
        return [0.75, 0.75, 0.75, 1.0]

    def source(self, sid):
        src = self.ids.get(sid)
        if src is None:
            return [], 3
        if src.tag == "vertices":  # VERTEX -> its POSITION source
            for inp in src.findall("input"):
                if inp.get("semantic") == "POSITION":
                    return self.source(inp.get("source")[1:])
            return [], 3
        acc = src.find("technique_common/accessor")
        stride = int(acc.get("stride", "3")) if acc is not None else 3
        return floats(src.findtext("float_array")), stride

    def add_geometry(self, geom, m, bind):
        mesh = geom.find("mesh")
        if mesh is None:
            return
        nm = [[m[i][j] for j in range(3)] for i in range(3)]  # normals: rotation part (renormalized)
        for prim in mesh:
            if prim.tag not in ("triangles", "polylist", "polygons"):
                continue
            inputs = prim.findall("input")
            if not inputs:
                continue
            offs = 1 + max(int(i.get("offset", "0")) for i in inputs)
            pos = nrm = None
            for i in inputs:
                sem, off = i.get("semantic"), int(i.get("offset", "0"))
                data = self.source(i.get("source", "#")[1:])
                if sem == "VERTEX":
                    pos = (data, off)
                elif sem == "NORMAL":
                    nrm = (data, off)
            if pos is None:
                continue
            if prim.tag == "triangles":
                polys = [ints(prim.findtext("p"))]
                counts = [[3] * (len(polys[0]) // (3 * offs))]
            elif prim.tag == "polylist":
                polys = [ints(prim.findtext("p"))]
                counts = [ints(prim.findtext("vcount"))]
            else:
                polys = [ints(p.text) for p in prim.findall("p")]
                counts = [[len(p) // offs] for p in polys]
            key = bind.get(prim.get("material"), prim.get("material") or "")
            P, N = self.tris.setdefault(key, ([], []))
            if key not in self.colors:
                self.colors[key] = self.color(key)
            (pv, ps), po = pos[0], pos[1]
            for idx, cnt in zip(polys, counts):
                at = 0
                for c in cnt:
                    corners = []
                    for k in range(c):
                        base = (at + k) * offs
                        pi = idx[base + po]
                        p = xform(m, pv[pi * ps:pi * ps + 3], 1.0)
                        n = None
                        if nrm is not None:
                            (nv, ns), no = nrm
                            ni = idx[base + no]
                            v = nv[ni * ns:ni * ns + 3]
                            n = [nm[0][0] * v[0] + nm[0][1] * v[1] + nm[0][2] * v[2],
                                 nm[1][0] * v[0] + nm[1][1] * v[1] + nm[1][2] * v[2],
                                 nm[2][0] * v[0] + nm[2][1] * v[1] + nm[2][2] * v[2]]
                            ln = math.sqrt(sum(x * x for x in n)) or 1.0
                            n = [x / ln for x in n]
                        corners.append((p, n))
                    at += c
                    for k in range(1, c - 1):  # fan
                        for cc in (corners[0], corners[k], corners[k + 1]):
                            P.append(cc[0])
                            N.append(cc[1])

    def walk(self, node, m):
        m = mat_mul(m, node_matrix(node))
        for ig in node.findall("instance_geometry"):
            geom = self.ids.get((ig.get("url") or "#")[1:])
            bind = {im.get("symbol"): (im.get("target") or "#")[1:]
                    for im in ig.findall("bind_material/technique_common/instance_material")}
            if geom is not None:
                self.add_geometry(geom, m, bind)
        for inode in node.findall("instance_node"):
            ref = self.ids.get((inode.get("url") or "#")[1:])
            if ref is not None:
                self.walk(ref, m)
        for child in node.findall("node"):
            self.walk(child, m)

    def load(self):
        scene = None
        ivs = self.root.find("scene/instance_visual_scene")
        if ivs is not None:
            scene = self.ids.get((ivs.get("url") or "#")[1:])
        if scene is None:
            scene = self.root.find("library_visual_scenes/visual_scene")
        if scene is not None:
            for node in scene.findall("node"):
                self.walk(node, self.base)
        if not self.tris:  # no scene: every geometry as it is
            for geom in self.root.iter("geometry"):
                self.add_geometry(geom, self.base, {})


def write_obj(path, P, N):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# converted by Blender RT from COLLADA\n")
        for p in P:
            f.write(f"v {p[0]:.7g} {p[1]:.7g} {p[2]:.7g}\n")
        has_n = all(n is not None for n in N)
        if has_n:
            for n in N:
                f.write(f"vn {n[0]:.5g} {n[1]:.5g} {n[2]:.5g}\n")
        for t in range(0, len(P), 3):
            a, b, c = t + 1, t + 2, t + 3
            f.write(f"f {a}//{a} {b}//{b} {c}//{c}\n" if has_n else f"f {a} {b} {c}\n")


def convert(path, out_dir):
    st = os.stat(path)
    tag = hashlib.sha1(f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}".encode()).hexdigest()[:10]
    stem = os.path.splitext(os.path.basename(path))[0] + "_" + tag
    index = os.path.join(out_dir, stem + ".json")
    if os.path.exists(index):  # converted before (same file, same time stamp)
        with open(index, encoding="utf-8") as f:
            return json.load(f)
    d = Dae(path)
    d.load()
    parts, allP, allN = [], [], []
    for k, (key, (P, N)) in enumerate(d.tris.items()):
        if len(P) < 3:
            continue
        obj = os.path.join(out_dir, f"{stem}_m{k}.obj")
        write_obj(obj, P, N)
        parts.append({"obj": obj.replace("\\", "/"), "rgba": d.colors.get(key, [0.75, 0.75, 0.75, 1.0])})
        allP += P
        allN += N
    if not parts:
        raise ValueError("no triangles found")
    allobj = os.path.join(out_dir, stem + "_all.obj")
    write_obj(allobj, allP, allN)
    res = {"dae": path, "all": allobj.replace("\\", "/"), "parts": parts}
    with open(index, "w", encoding="utf-8") as f:
        json.dump(res, f)
    return res


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    for p in sys.argv[2:]:
        try:
            print(json.dumps(convert(p, out_dir)))
        except Exception as e:
            print(json.dumps({"dae": p, "error": f"{type(e).__name__}: {e}"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
