"""Drive Ferma's structural solver for a device's modal analysis.

The sibling of :mod:`soidlc.plasma`: where that runs Ferma's ICP solver for the
etch plasma, this runs Ferma's FEM (``ferma solve``) for the device.  It emits
one suspended island as a ``.ferma`` deck (:mod:`soidlc.ferma_emit`), runs
``ferma build -> mesh (native) -> solve``, and reads the natural frequencies
from the result JSON.

Ferma is a full 3D solver, so out-of-plane and torsional modes that soidlc's
2D plane-stress ``fem`` cannot represent come out directly, and the same deck
can carry ``pull_in`` and ``harmonic`` analyses.  Validated against the
plane-stress solver on the comb resonator (mode 1 within a couple of %, the
difference being how the comb-finger mass is treated).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Sequence

from . import ferma_emit
from . import geometry as G
from .elaborate import ProcessInfo


@dataclass
class FermaModal:
    frequencies: List[float]       # Hz
    nodes: int = 0
    elements: int = 0
    deck: str = ""
    coords: Optional[List] = None  # per node: (x_um, y_um) projection
    vecs: Optional[List] = None    # per mode: flat [3*n+0,+1,+2] = ux,uy,uz
                                   # (mass-normalised, SI -- phi^T M phi = 1)

    def report(self) -> List[str]:
        out = ["ferma  modal: %d-node, %d-element 3D mesh"
               % (self.nodes, self.elements)]
        for i, f in enumerate(self.frequencies):
            out.append("ferma  mode %d: %.3f kHz" % (i + 1, f / 1e3))
        return out

    def mesh_dof_vecs(self):
        """Adapt to the (mesh, dof_of, vecs) triple ``soidlc.reduce`` consumes:
        a mesh with 2D (um) ``.nodes``, dof_of = {n: 3n}, and the per-mode
        displacement vectors (vec[3n+axis] = node n's displacement along axis).
        """
        mesh = _VtkMesh(self.coords or [])
        dof_of = {n: 3 * n for n in range(len(self.coords or []))}
        return mesh, dof_of, (self.vecs or [])


class _VtkMesh:
    """Minimal mesh for reduce: just the 2D node coordinates (um)."""
    def __init__(self, nodes):
        self.nodes = nodes


def _parse_modal_vtk(path: str):
    """Read a ferma_solve modal result.vtk: node coords (SI -> um, x/y only)
    and the per-mode nodal displacement vectors (``VECTORS mode_k``)."""
    with open(path) as f:
        toks = f.read().split()
    i, n = 0, len(toks)
    coords, vecs = [], []
    while i < n:
        t = toks[i]
        if t == "POINTS":
            npts = int(toks[i + 1])            # toks[i+2] == "double"
            i += 3
            for k in range(npts):
                x = float(toks[i + 3 * k]); y = float(toks[i + 3 * k + 1])
                coords.append((x * 1e6, y * 1e6))     # m -> um, 2D
            i += 3 * npts
        elif t == "VECTORS" and toks[i + 1].startswith("mode"):
            npts = len(coords)
            i += 3                              # VECTORS mode_k double
            vec = [0.0] * (3 * npts)
            for k in range(3 * npts):
                vec[k] = float(toks[i + k])
            vecs.append(vec)
            i += 3 * npts
        else:
            i += 1
    return coords, vecs


class FermaFEM:
    """Runs ``ferma solve`` on an emitted device deck."""

    def __init__(self, ferma: Optional[str] = None):
        self.ferma = ferma or os.environ.get("FERMA") or shutil.which("ferma")

    def available(self) -> bool:
        return bool(self.ferma and os.path.exists(self.ferma))

    def modal(self, shapes: Sequence[G.Shape], proc: ProcessInfo,
              modes: int = 4, base_um: float = 28.0, refine_um: float = 5.0,
              refine_labels: Sequence[str] = ("beam",),
              drop_labels: Sequence[str] = ("finger",),
              lump_fingers: bool = True, order: int = 2) -> FermaModal:
        """Natural frequencies of one island, solved by Ferma.  By default the
        comb-finger mass is lumped back onto the backbones (see
        ``ferma_emit.device_modal_deck``)."""
        if not self.available():
            raise RuntimeError(
                "ferma binary not found (set FERMA or put it on PATH)")
        deck = ferma_emit.device_modal_deck(
            shapes, proc, modes=modes, base_um=base_um, refine_um=refine_um,
            refine_labels=refine_labels, drop_labels=drop_labels,
            lump_fingers=lump_fingers, order=order)
        with tempfile.TemporaryDirectory() as work:
            dk = os.path.join(work, "device.ferma")
            with open(dk, "w") as f:
                f.write(deck)
            out = os.path.join(work, "out")
            run = subprocess.run([self.ferma, "solve", dk, "--out", out],
                                 capture_output=True, text=True)
            rj = os.path.join(out, "result.json")
            if run.returncode != 0 or not os.path.exists(rj):
                raise RuntimeError("ferma solve failed:\n%s%s"
                                   % (run.stdout[-2000:], run.stderr[-2000:]))
            with open(rj) as f:
                res = json.load(f)
            coords, vecs = (None, None)
            rv = os.path.join(out, "result.vtk")
            if os.path.exists(rv):
                coords, vecs = _parse_modal_vtk(rv)
        return FermaModal(frequencies=list(res.get("frequencies", [])),
                          nodes=int(res.get("nodes", 0)),
                          elements=int(res.get("elements", 0)), deck=deck,
                          coords=coords, vecs=vecs)


def moving_island(elab) -> Optional[Sequence[G.Shape]]:
    """The suspended island fem/Ferma analyse: both anchored and released,
    the most shapes (the shuttle)."""
    cands = [(cid, ss) for cid, ss in getattr(elab, "islands", [])
             if any(s.mech == "anchored" for s in ss)
             and any(s.mech == "released" for s in ss)]
    if not cands:
        return None
    cands.sort(key=lambda t: -len(t[1]))
    return cands[0][1]


def modal_device(elab, ferma: Optional[FermaFEM] = None, **kw) -> FermaModal:
    """Elaborate's moving island solved by Ferma (convenience)."""
    ss = moving_island(elab)
    if ss is None:
        raise ValueError("no suspended island to analyse")
    return (ferma or FermaFEM()).modal(ss, elab.process, **kw)


def analyze(elab, art, ferma: Optional[FermaFEM] = None, modes: int = 3,
            out_prefix: Optional[str] = None, **kw) -> None:
    """Pipeline hook mirroring :func:`soidlc.fem.analyze`, but solved by Ferma:
    modal FEM of every suspended island, appended to the report and compared
    with the lumped ``f0``, then the ROM is reduced from the Ferma mode shapes.
    A drop-in for the ``--fem`` step (``fem_engine="ferma"``).  Needs the ferma
    binary; without it the step is skipped with a warning rather than failing
    the compile."""
    ff = ferma or FermaFEM()
    if not ff.available():
        art.warnings.append(
            "fem(ferma): ferma binary not found (set FERMA or use the default "
            "scikit-fem engine); skipping the Ferma FEM")
        return
    if elab.process.device() is None:
        return
    f0 = art.model.get("f0")
    f0v = (f0.value if hasattr(f0, "value") else f0) if f0 is not None else None
    for cid, ss in getattr(elab, "islands", []):
        if not (any(s.mech == "anchored" for s in ss)
                and any(s.mech == "released" for s in ss)):
            continue
        try:
            res = ff.modal(ss, elab.process, modes=modes, **kw)
        except (RuntimeError, ValueError) as e:
            art.warnings.append("fem(ferma): island #%d not solved: %s"
                                % (cid, str(e).splitlines()[0][:120]))
            continue
        art.report.append("ferma  island #%d: %d-node, %d-element 3D mesh"
                          % (cid, res.nodes, res.elements))
        if not res.frequencies:
            continue
        art.report.append(
            "ferma  island #%d modes: %s" % (cid, ", ".join(
                "%.2f kHz" % (f / 1e3) for f in res.frequencies)))
        if f0v:
            m1 = res.frequencies[0]
            art.report.append(
                "ferma  mode 1 vs lumped f0: %.2f kHz vs %.2f kHz (%+.1f%%)"
                % (m1 / 1e3, f0v / 1e3, 100 * (m1 / f0v - 1)))
        # reduce the ROM from the Ferma (mass-normalised) mode shapes
        if res.coords and res.vecs:
            from . import reduce as _reduce
            mesh, dof_of, vecs = res.mesh_dof_vecs()
            try:
                _reduce.build(elab, art, ss, mesh, res.frequencies, vecs,
                              dof_of, out_prefix=out_prefix)
            except Exception as e:                       # noqa: BLE001
                art.warnings.append("rom(ferma): %s"
                                    % str(e).splitlines()[0][:120])
