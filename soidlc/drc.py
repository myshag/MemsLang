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
from typing import Dict, List, Optional, Sequence, Tuple

from . import geometry as G
from .connectivity import EPS, _point_in_poly

_CELL = 20.0            # um, bucket size of the spatial grid
_FACING = -0.966        # normals within 15 degrees of opposite


@dataclass
class Narrow:
    width: float                     # um
    at: Tuple[float, float]          # um, midpoint
    owners: Tuple[str, str]

    def __str__(self) -> str:
        who = " and ".join(sorted(set(self.owners)))
        return (f"{self.width:.3g} um in {who} at "
                f"({self.at[0]:.1f}, {self.at[1]:.1f}) um")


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


    def distance(self, px: float, py: float, nx: float, ny: float) -> float:
        """From a free edge along its normal to the next silicon, um."""
        best = math.inf
        seen = set()
        for i in range(int(FAR / _CELL) + 1):
            a, b = i * _CELL, (i + 1) * _CELL
            xs, ys = (px + nx * a, px + nx * b), (py + ny * a, py + ny * b)
            for c in _cells(min(xs), min(ys), max(xs), max(ys)):
                for m in self.edge_grid.get(c, ()):
                    if m in seen:
                        continue
                    seen.add(m)
                    ox, oy, ux, uy, M, _ = self.edges[m]
                    det = nx * uy - ny * ux
                    if abs(det) < 1e-9:
                        continue             # parallel to the ray
                    rx, ry = ox - px, oy - py
                    d = (rx * uy - ry * ux) / det
                    s = (rx * ny - ry * nx) / det
                    if EPS < d < best and -1e-9 <= s <= M + 1e-9:
                        best = d
            if best <= b:
                break
        return best if best <= FAR else math.inf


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
    more = f" ({len(found)} such places)" if len(found) > 1 else ""
    return f"{found[0]}{more}"


def narrowest_gap(shapes: List[G.Shape], limit: float) -> Optional[Narrow]:
    """The narrowest gap under ``limit`` um (None: there is none)."""
    layout, reach = _Layout(shapes), min(4.0, limit)
    while True:
        found = narrow(layout, reach, gaps=True)
        if found or reach >= limit:
            return found[0] if found else None
        reach = min(2.0 * reach, limit)


FAR = 100.0             # um: silicon further away does not count


def facing_gaps(shapes: List[G.Shape], labels: Sequence[str]
                ) -> Dict[int, List[Tuple[float, float]]]:
    """How far the next silicon is from the free edges of the shapes with one
    of ``labels`` in their name: {site: [(gap, length of edge), ...]} in um,
    ``inf`` where there is none within ``FAR``."""
    layout = _Layout(shapes)
    out: Dict[int, List[Tuple[float, float]]] = {}
    for ax, ay, tx, ty, L, k in layout.edges:
        s = shapes[k]
        if s.mech != "released" or not any(w in s.label for w in labels):
            continue
        nx, ny = ty, -tx                     # out of the silicon
        n = max(1, min(20, int(L / 5.0)))
        for i in range(n):
            t = (i + 0.5) * L / n
            px, py = ax + tx * t, ay + ty * t
            if layout.solid(px + nx * EPS, py + ny * EPS):
                continue                     # buried in other silicon
            out.setdefault(s.site, []).append(
                (layout.distance(px, py, nx, ny), L / n))
    return out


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
