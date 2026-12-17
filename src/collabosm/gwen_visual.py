"""Render small self-contained SVG drawings in a bounded child process."""

from __future__ import annotations

import base64
import json
import re
import subprocess
import sys
from io import BytesIO
from pathlib import Path


def _render(svg, width):
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    import resvg_py
    from defusedxml.ElementTree import fromstring
    from PIL import Image

    root = fromstring(svg, forbid_dtd=True)
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise ValueError("Missing SVG root")
    allowed = {
        "svg",
        "path",
        "circle",
        "line",
        "rect",
        "ellipse",
        "polygon",
        "polyline",
        "defs",
        "linearGradient",
        "radialGradient",
        "stop",
        "clipPath",
        "g",
        "title",
        "desc",
        "text",
        "tspan",
        "mask",
        "use",
    }
    for i, node in enumerate(root.iter()):
        if i >= 1500 or node.tag.rsplit("}", 1)[-1] not in allowed:
            raise ValueError("Unsupported element")
        for k, v in node.attrib.items():
            name = k.rsplit("}", 1)[-1].lower()
            if name.startswith("on") or (name == "href" and not re.fullmatch(r"#[\w-]+", v)):
                raise ValueError("External reference")
            if re.search(r"(?i)@import|url\s*\(\s*[^#]|\\", v):
                raise ValueError("External style")
    if "viewBox" not in root.attrib:
        w, h = (float(root.get(k, "0").removesuffix("px")) for k in ("width", "height"))
        root.set("viewBox", f"0 0 {w} {h}")
    _, _, w, h = map(float, root.get("viewBox").replace(",", " ").split())
    if not (0 < w <= 1e6 and 0 < h <= 1e6 and 1 / 12 <= w / h <= 12):
        raise ValueError("Invalid aspect ratio")
    from xml.etree.ElementTree import tostring

    root.set("width", str(width))
    root.set("height", str(max(1, round(width * h / w))))
    png = resvg_py.svg_to_bytes(svg_string=tostring(root, encoding="unicode"))
    image = Image.open(BytesIO(png)).convert("RGBA")
    box = image.getbbox()
    if not box:
        raise ValueError("Empty SVG")
    return {
        "width": image.width,
        "height": image.height,
        "ink_box": box,
        "png": base64.b64encode(png).decode(),
    }


def preview(svg: str, width: int = 512):
    if not 16 <= width <= 1024 or len(svg.encode()) > 100000:
        raise ValueError("Use 16–1024 px and at most 100 KB of self-contained SVG.")
    try:
        run = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()), str(width)],
            input=svg.encode(),
            capture_output=True,
            check=True,
            timeout=7,
        )
        return json.loads(run.stdout)
    except (subprocess.SubprocessError, ValueError) as exc:
        raise ValueError(
            "Use static SVG with a valid viewBox, simple shapes and local references only."
        ) from exc


if __name__ == "__main__":
    print(json.dumps(_render(sys.stdin.buffer.read().decode(), int(sys.argv[1]))))
