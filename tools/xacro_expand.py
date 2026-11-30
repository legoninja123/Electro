"""Expands a ROS xacro robot description (.urdf.xacro / .xacro) into a plain .urdf, without ROS installed.

    .venv\\Scripts\\python -I tools\\xacro_expand.py robot.urdf.xacro out.urdf [name:=value ...]

Blender RT runs this when a .xacro file is imported. $(find <package>) is resolved the way the engine resolves
package:// paths: walking up from the file to a folder whose package.xml names the package (or that is named like
it, or <name>-master / -main), or a child folder with that name.
"""
from __future__ import annotations

import os
import sys

import xacro
from xacro import substitution_args

START = ""
PKGS: dict[str, str] = {}  # --pkg=<name>=<folder>: found by the engine's full search


def find_package(name: str) -> str:
    # forward slashes: xacro files paste the folder into Python strings ('$(find x)/robots/...'), where a Windows
    # path's backslashes would be escape codes (C:\Users -> \U...)
    return _find_package(name).replace("\\", "/")


def _find_package(name: str) -> str:
    if name in PKGS:
        return PKGS[name]
    p = os.path.abspath(START)
    while True:
        px = os.path.join(p, "package.xml")
        if os.path.exists(px):
            base = os.path.basename(p)
            with open(px, encoding="utf-8", errors="replace") as f:
                text = f.read()
            if base == name or f"<name>{name}</name>" in text or base.startswith(name + "-"):
                return p
        if os.path.isdir(os.path.join(p, name)):
            return os.path.join(p, name)
        q = os.path.dirname(p)
        if q == p:
            raise RuntimeError(f"ROS package '{name}' not found above {START}")
        p = q


def main() -> int:
    global START
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    src, out = sys.argv[1], sys.argv[2]
    START = os.path.dirname(os.path.abspath(src))
    substitution_args._eval_find = find_package
    for a in sys.argv[3:]:
        if a.startswith("--pkg=") and "=" in a[6:]:
            name, folder = a[6:].split("=", 1)
            PKGS[name] = folder
    mappings = dict(a.split(":=", 1) for a in sys.argv[3:] if ":=" in a and not a.startswith("--pkg="))
    try:
        doc = xacro.process_file(src, mappings=mappings)
    except Exception as e:  # (xacro errors are plain text for the engine's toast)
        print(f"xacro failed: {e}", file=sys.stderr)
        return 1
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc.toprettyxml(indent="  "))
    print("expanded", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
