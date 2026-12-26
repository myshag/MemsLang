"""GDSII export: the drawn masks of a device, ready for a layout tool or a fab.

One flat cell, 1 nm grid, one GDS layer per entry of the process ``masks``.
What a drawn polygon means follows the mask's action:

* ``etch(DEVICE)``           -- silicon that STAYS (light field);
* ``deposit(METAL)``         -- metal that stays;
* ``etch(HANDLE, backside)`` -- the OPENING that is etched away (dark field);
* ``etch(..., where = exposed)`` has no mask: nothing is drawn for it.

GDSII polygons have no holes, so a perforated plate or a ring is cut into
trapezoids that abut exactly on the grid.
"""

from __future__ import annotations

import math
import re
import struct
from typing import Dict, List, Tuple

from . import geometry as G
from .elaborate import InstanceResult, ProcessInfo

GRID = 1e-3                 # um: database unit, 1 nm
MAX_POINTS = 200            # per boundary, closing point included (the classic limit)
IPt = Tuple[int, int]


def _snap(v: float) -> int:
    # the nudge keeps two shapes that abut on a half-nanometre together even
    # if their coordinates differ in the last bit
    return math.floor(v / GRID + 0.5 + 1e-5)


def _clean(ring) -> List[IPt]:
    """Snap to the grid; drop repeated and collinear points."""
    pts: List[IPt] = []
    for x, y in ring:
        p = (_snap(x), _snap(y))
        if not pts or pts[-1] != p:
            pts.append(p)
    if len(pts) > 1 and pts[0] == pts[-1]:
        pts.pop()
    i = 0
    while len(pts) >= 3 and i < len(pts):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
        if (b[0] - a[0]) * (c[1] - b[1]) == (b[1] - a[1]) * (c[0] - b[0]):
            pts.pop(i)
            i = max(i - 1, 0)
        else:
            i += 1
    return pts if len(pts) >= 3 else []


def _trapezoids(rings: List[List[IPt]]) -> List[List[IPt]]:
    """Cut (exterior + holes, even-odd) into trapezoids between the vertex rows."""
    edges = []
    for r in rings:
        for (x0, y0), (x1, y1) in zip(r, r[1:] + r[:1]):
            if y0 != y1:
                edges.append((x0, y0, x1, y1) if y0 < y1 else (x1, y1, x0, y0))
    rows = sorted({y for e in edges for y in (e[1], e[3])})

    def x_at(e, y):
        return e[0] + (e[2] - e[0]) * (y - e[1]) / (e[3] - e[1])

    out = []
    for lo, hi in zip(rows, rows[1:]):
        mid = 0.5 * (lo + hi)
        cut = sorted((e for e in edges if e[1] <= lo and e[3] >= hi),
                     key=lambda e: x_at(e, mid))
        for a, b in zip(cut[::2], cut[1::2]):
            # both slabs sharing a row round the same crossing the same way
            quad = [(math.floor(x_at(e, y) + 0.5), y)
                    for e, y in ((a, lo), (b, lo), (b, hi), (a, hi))]
            quad = [p for i, p in enumerate(quad) if p != quad[i - 1]]
            if len(quad) >= 3:
                out.append(quad)
    return out


def boundaries(poly: G.Polygon) -> List[List[IPt]]:
    """The hole-free grid polygons that make up `poly`."""
    ext = _clean(poly.exterior)
    if not ext:
        return []
    holes = [h for h in map(_clean, poly.holes) if h]
    if not holes and len(ext) < MAX_POINTS:
        return [ext]
    return _trapezoids([ext] + holes)


# ---- stream format --------------------------------------------------------
def _record(kind: int, dtype: int, data: bytes = b"") -> bytes:
    return struct.pack(">HBB", len(data) + 4, kind, dtype) + data


def _int2(kind: int, *v: int) -> bytes:
    return _record(kind, 2, struct.pack(f">{len(v)}h", *v))


def _text(kind: int, s: str) -> bytes:
    b = s.encode("ascii")
    return _record(kind, 6, b + b"\0" * (len(b) % 2))


def _real8(v: float) -> bytes:
    """GDSII's own float: excess-64 exponent of 16, 56-bit fraction."""
    exp = 64
    while v < 1 / 16:
        v, exp = v * 16, exp - 1
    while v >= 1:
        v, exp = v / 16, exp + 1
    return struct.pack(">Q", (exp << 56) | int(round(v * (1 << 56))))


def write_gds(result: InstanceResult, proc: ProcessInfo, path: str,
              name: str) -> Dict[str, int]:
    """Write the masks to `path`; returns {mask: number of drawn shapes}."""
    if proc.ctx.etch_bias:
        raise ValueError(
            "write_gds needs the geometry as drawn: this process has an etch "
            "bias set, so the shapes are the etched ones; elaborate with the "
            "bias at 0")
    when = (1970, 1, 1, 0, 0, 0) * 2       # fixed: same source, same file
    cell = re.sub(r"[^A-Za-z0-9_?$]", "_", name)[:32]
    drawn: Dict[str, int] = {}
    with open(path, "wb") as f:
        f.write(_int2(0x00, 600) + _int2(0x01, *when) + _text(0x02, "SOIDL"))
        f.write(_record(0x03, 5, _real8(GRID) + _real8(GRID * 1e-6)))
        f.write(_int2(0x05, *when) + _text(0x06, cell))
        for m in proc.masks:
            shapes = [s for s in result.shapes if s.layer == m.shapes]
            drawn[m.name] = len(shapes)
            for s in shapes:
                for ring in boundaries(s.polygon):
                    xy = [c for p in ring + ring[:1] for c in p]
                    f.write(_record(0x08, 0) + _int2(0x0D, m.gds)
                            + _int2(0x0E, 0)
                            + _record(0x10, 3, struct.pack(f">{len(xy)}i", *xy))
                            + _record(0x11, 0))
        f.write(_record(0x07, 0) + _record(0x04, 0))
    return drawn
