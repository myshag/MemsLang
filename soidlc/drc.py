"""Design rules of the structural DRIE, checked on the drawn DEVICE layer.

* ``drie.aspect_ratio_max`` -- the etch only clears a gap of width g through
  a layer of thickness t while t/g stays below this, so it sets a minimum gap.
* ``drie.footing_margin`` -- at the BOX the ions deflect and notch the foot of
  each sidewall by up to this much; a feature narrower than two margins is cut
  through at its base.

Both reduce to one question about pairs of facing edges: is what lies between
them, over the *union* of the polygons, void (a gap) or silicon (a width)?
Working on the union matters, because devices are drawn as overlapping
polygons and most facing edges are buried inside other silicon.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Tuple

from . import geometry as G
from .connectivity import EPS, _point_in_poly

_CELL = 20.0            # um, bucket size of the spatial grid
_FACING = -0.966        # normals within 15 degrees of opposite


@dataclass
class Narrow:
    width: float                     # um
    at: Tuple[float, float]          # um, midpoint
    owners: Tuple[str, str]


def _cells(x0, y0, x1, y1):
    for i in range(int(x0 // _CELL), int(x1 // _CELL) + 1):
        for j in range(int(y0 // _CELL), int(y1 // _CELL) + 1):
            yield i, j


class _Layout:
    def __init__(self, shapes: List[G.Shape]):
        self.polys = [s.polygon.normalized() for s in shapes]
        self.owners = [s.owner or s.label for s in shapes]
        self.poly_grid = defaultdict(list)
        self.edge_grid = defaultdict(list)
        self.edges = []              # (ax, ay, tx, ty, length, polygon)
        for k, p in enumerate(self.polys):
            for c in _cells(*p.bbox()):
                self.poly_grid[c].append(k)
            for ring in [p.exterior] + p.holes:
                for a, b in zip(ring, ring[1:] + ring[:1]):
                    L = math.hypot(b[0] - a[0], b[1] - a[1])
                    if L < 1e-9:
                        continue
                    n = len(self.edges)
                    self.edges.append((a[0], a[1], (b[0] - a[0]) / L,
                                       (b[1] - a[1]) / L, L, k))
                    for c in _cells(min(a[0], b[0]), min(a[1], b[1]),
                                    max(a[0], b[0]), max(a[1], b[1])):
                        self.edge_grid[c].append(n)

    def solid(self, x: float, y: float) -> bool:
        cell = (int(x // _CELL), int(y // _CELL))
        return any(_point_in_poly(self.polys[k], x, y)
                   for k in self.poly_grid[cell])


def narrow(layout: _Layout, limit: float, gaps: bool) -> List[Narrow]:
    """Every pair of facing edges closer than `limit`, across void if `gaps`,
    across silicon otherwise."""
    out: List[Narrow] = []
    side = 1.0 if gaps else -1.0
    for n, (ax, ay, tx, ty, L, k) in enumerate(layout.edges):
        nx, ny = side * ty, -side * tx      # out of the silicon, or into it
        bx, by = ax + tx * L, ay + ty * L
        near = set()
        for c in _cells(min(ax, bx) - limit, min(ay, by) - limit,
                        max(ax, bx) + limit, max(ay, by) + limit):
            near.update(layout.edge_grid.get(c, ()))
        for m in near:
            if m <= n:
                continue
            ox, oy, ux, uy, M, q = layout.edges[m]
            if tx * ux + ty * uy > _FACING:
                continue
            s0 = (ox - ax) * tx + (oy - ay) * ty
            s1 = s0 + M * (ux * tx + uy * ty)
            lo, hi = max(0.0, min(s0, s1)), min(L, max(s0, s1))
            if hi - lo < EPS:
                continue
            for f in (0.1, 0.3, 0.5, 0.7, 0.9):
                s = lo + f * (hi - lo)
                px, py = ax + tx * s, ay + ty * s
                r = (s - s0) / (s1 - s0) * M
                d = (ox + ux * r - px) * nx + (oy + uy * r - py) * ny
                # a corner passing a corner is not a trench or a beam
                if not EPS < d < limit - 1e-6 or hi - lo < 0.5 * d:
                    continue
                e = min(0.25 * d, EPS)
                inside = [layout.solid(px + nx * v, py + ny * v)
                          for v in (e, 0.5 * d, d - e)]
                if any(inside) if gaps else not all(inside):
                    continue
                if not gaps and (layout.solid(px - nx * e, py - ny * e)
                                 or layout.solid(px + nx * (d + e),
                                                 py + ny * (d + e))):
                    continue                # buried edge: wider than it looks
                out.append(Narrow(d, (px + 0.5 * d * nx, py + 0.5 * d * ny),
                                  (layout.owners[k], layout.owners[q])))
                break
    return sorted(out, key=lambda v: v.width)


def _worst(found: List[Narrow]) -> str:
    v = found[0]
    who = " and ".join(sorted(set(v.owners)))
    more = f" ({len(found)} such places)" if len(found) > 1 else ""
    return f"{v.width:.3g} um in {who} at ({v.at[0]:.1f}, {v.at[1]:.1f}) um{more}"


def narrow_gaps(shapes: List[G.Shape], limit: float) -> str:
    """The narrowest gap under ``limit`` um and where it is; "" if none."""
    found = narrow(_Layout(shapes), limit, gaps=True)
    return _worst(found) if found else ""


def check(shapes: List[G.Shape], thickness: float, rules: dict
          ) -> Tuple[List[str], List[str]]:
    """(errors, report lines) for the ``drie`` rules, all lengths in um."""
    errors: List[str] = []
    report: List[str] = []
    ar = rules.get("aspect_ratio_max")
    foot = rules.get("footing_margin")
    if not shapes or (ar is None and foot is None):
        return errors, report
    layout = _Layout(shapes)
    if ar is not None:
        limit = thickness / ar.value
        found = narrow(layout, limit, gaps=True)
        if found:
            errors.append(
                f"drie.aspect_ratio_max = {ar.value:g}: a {thickness:g} um "
                f"etch needs gaps of at least {limit:.3g} um, but the "
                f"narrowest is {_worst(found)}, aspect ratio "
                f"{thickness / found[0].width:.0f}")
        else:
            report.append(f"rule   drie.aspect_ratio_max = {ar.value:g}: ok "
                          f"(no gap under {limit:.3g} um)")
    if foot is not None:
        limit = 2.0 * foot.um
        found = narrow(layout, limit, gaps=False)
        if found:
            errors.append(
                f"drie.footing_margin = {foot.um:g} um: silicon narrower than "
                f"{limit:g} um is cut through at its foot, but the narrowest "
                f"is {_worst(found)}")
        else:
            report.append(f"rule   drie.footing_margin = {foot.um:g} um: ok "
                          f"(no silicon under {limit:g} um wide)")
    return errors, report
