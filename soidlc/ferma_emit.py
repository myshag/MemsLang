"""Emit an elaborated device as a Ferma (`.ferma`) deck for a structural solve.

soidlc's own FEM (scikit-fem) is a 2D plane-stress solver; Ferma
(https://github.com/AIOS2/ferma) is a full 3D multiphysics FEM with MEMS
analyses (modal, pull_in, harmonic).  This module turns one connected island
(the same unit ``fem.analyze`` meshes) into a Ferma deck: every DEVICE polygon
is extruded through the device-layer thickness, the anchored shapes are fixed
at their bottom face (they sit on the kept BOX, tied to the handle), and a
``modal`` analysis is declared.  Ferma meshes it natively (no gmsh) and solves.

Out-of-plane and torsional modes a plane-stress solver cannot see come out
directly, and the same deck can carry ``pull_in`` / ``harmonic`` analyses.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from . import geometry as G
from .elaborate import ProcessInfo


def _is_axis_rect(poly: G.Polygon, eps: float = 1e-6) -> bool:
    """True if the exterior is an axis-aligned rectangle (so a box suffices)."""
    pts = list(poly.exterior)
    if pts and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) != 4:
        return False
    xs = sorted(set(round(x, 6) for x, _ in pts))
    ys = sorted(set(round(y, 6) for _, y in pts))
    return len(xs) == 2 and len(ys) == 2


def _num(v: float) -> str:
    return ("%.4f" % v).rstrip("0").rstrip(".")


def _box_str(name: str, x0: float, y0: float, x1: float, y1: float,
             t: float) -> str:
    return ("solid %s = box(min: [%s um, %s um, 0], size: [%s um, %s um, %s um])"
            % (name, _num(x0), _num(y0), _num(x1 - x0), _num(y1 - y0), _num(t)))


def _solid(name: str, poly: G.Polygon, t: float) -> str:
    """One extruded DEVICE polygon as a named Ferma solid (um)."""
    if _is_axis_rect(poly):
        return _box_str(name, *poly.bbox(), t=t)
    pts = list(poly.exterior)
    if pts and pts[0] == pts[-1]:
        pts = pts[:-1]
    ptstr = ", ".join("[%s um, %s um]" % (_num(x), _num(y)) for x, y in pts)
    return ("solid %s = extrude(profile: polygon(points: [%s]), h: %s um)"
            % (name, ptstr, _num(t)))


def _center(poly: G.Polygon):
    x0, y0, x1, y1 = poly.bbox()
    return 0.5 * (x0 + x1), 0.5 * (y0 + y1)


def _lump_extensions(kept, fingers, lump_into_labels):
    """Fold each finger's footprint into its nearest backbone box, so the
    mesh-friendly backbone carries the finger mass (the fingers move rigidly
    with the shuttle in the fundamental mode).  Returns {id(shape): bbox}."""
    bars = [s for s in kept if any(b in s.label for b in lump_into_labels)]
    if not bars:
        return {}
    area = {id(b): 0.0 for b in bars}
    for fg in fingers:
        fc = _center(fg.polygon)
        b = min(bars, key=lambda s: (_center(s.polygon)[0] - fc[0]) ** 2
                + (_center(s.polygon)[1] - fc[1]) ** 2)
        area[id(b)] += fg.polygon.area()
        area.setdefault("dir_" + str(id(b)), (0.0, 0.0))
        bc = _center(b.polygon)
        dx, dy = area["dir_" + str(id(b))]
        area["dir_" + str(id(b))] = (dx + fc[0] - bc[0], dy + fc[1] - bc[1])
    ext = {}
    for b in bars:
        a = area[id(b)]
        if a <= 0:
            continue
        x0, y0, x1, y1 = b.polygon.bbox()
        dx, dy = area["dir_" + str(id(b))]
        if abs(dx) >= abs(dy):                 # fingers reach out in x
            dw = a / (y1 - y0)                 # add_area = span_y * dw
            if dx < 0:
                x0 -= dw
            else:
                x1 += dw
        else:                                  # fingers reach out in y
            dw = a / (x1 - x0)
            if dy < 0:
                y0 -= dw
            else:
                y1 += dw
        ext[id(b)] = (x0, y0, x1, y1)
    return ext


def device_modal_deck(shapes: Sequence[G.Shape], proc: ProcessInfo,
                      modes: int = 4, base_um: float = 20.0,
                      refine_um: Optional[float] = None,
                      refine_labels: Sequence[str] = ("beam",),
                      drop_labels: Sequence[str] = ("finger",),
                      lump_fingers: bool = False,
                      lump_into_labels: Sequence[str] = ("bar", "backbone"),
                      order: int = 2) -> str:
    """A Ferma modal deck for one island (list of DEVICE ``Shape``).

    ``base_um`` is the global mesh size; ``refine_um`` (if set) refines the
    shapes whose label contains any of ``refine_labels`` (the flexures) so the
    slender beams that set the stiffness stay well resolved without meshing the
    whole plate that fine.  ``drop_labels`` omits shapes (by default the comb
    fingers) whose many thin solids would dominate the mesh.

    With ``lump_fingers`` the dropped shapes are not simply discarded: each
    finger's footprint is folded into its nearest backbone box (``lump_into_
    labels``), which is grown so the mesh-friendly backbone carries the exact
    finger mass.  The fingers move rigidly with the shuttle in the fundamental
    mode, and the backbone is a stiff bar far from the flexures, so this
    restores the mass without the thin solids or a spurious stiffness."""
    dev = proc.device()
    if dev is None:
        raise ValueError("process has no DEVICE layer")
    t = dev.thickness
    E, nu, rho = dev.E, dev.nu, dev.rho

    all_dev = [s for s in shapes if s.layer == "DEVICE"]
    dropped = [s for s in all_dev if any(d in s.label for d in drop_labels)]
    dev_shapes = [s for s in all_dev if s not in dropped]
    if not dev_shapes:
        raise ValueError("island has no DEVICE shapes")
    ext = (_lump_extensions(dev_shapes, dropped, lump_into_labels)
           if lump_fingers else {})

    lines = ["# Auto-generated by soidlc.ferma_emit: modal analysis of one",
             "# suspended island (device layer extruded to its full thickness).",
             "", "use structural", "",
             "material si = elastic(E: %s GPa, nu: %s, rho: %s kg/m^3)"
             % (_num(E / 1e9), _num(nu), _num(rho)), ""]

    names, anchored, refined = [], [], []
    for i, s in enumerate(dev_shapes):
        name = "p%d" % i
        if id(s) in ext:
            lines.append(_box_str(name, *ext[id(s)], t=t))   # grown to hold fingers
        else:
            lines.append(_solid(name, s.polygon, t))
        names.append(name)
        if s.mech == "anchored":
            anchored.append(name)
        if refine_um and any(lbl in s.label for lbl in refine_labels):
            refined.append(name)

    lines.append("")
    union = " + ".join(names)
    lines.append("part device = body(shape: %s, material: si)" % union)

    if not anchored:
        raise ValueError("island has no anchored shapes to fix")
    fixed = " + ".join("device.%s.zmin" % n for n in anchored)
    lines.append("support fix = fixed(on: %s)" % fixed)

    lines.append("mesh base = settings(size: %s um, order: %d)" % (_num(base_um), order))
    if refine_um and refined:
        faces = " + ".join("device.%s" % n for n in refined)
        lines.append("mesh fine = refine(on: %s, size: %s um)" % (faces, _num(refine_um)))

    lines.append("analysis tune = modal(modes: %d)" % modes)   # 'modal' is reserved
    lines.append("")
    return "\n".join(lines)
