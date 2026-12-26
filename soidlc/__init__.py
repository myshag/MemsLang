"""SOIDL — a compiler from SOI MEMS device descriptions to 3D models.

Public entry points::

    from soidlc import compile_file
    artifacts = compile_file("device.soidl", out_prefix="out/device")
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import build3d, exporters, gds, render, svg
from .elaborate import Elaborator, InstanceResult, ProcessInfo
from .parser import parse

__version__ = "0.1.0"


@dataclass
class Artifacts:
    process: ProcessInfo
    result: InstanceResult
    mesh: object
    report: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    files: Dict[str, str] = field(default_factory=dict)
    model: Dict[str, object] = field(default_factory=dict)
    elab: object = None


def compile_source(src: str, device: Optional[str] = None,
                   out_prefix: Optional[str] = None,
                   include_handle: bool = True,
                   fem: bool = False, fem_h: float = 12.0,
                   fem_closure: bool = False, fem_engine: str = "ferma",
                   base_dir: Optional[str] = None) -> Artifacts:
    ast = parse(src)
    elab = Elaborator(ast, base_dir=base_dir)

    # the etch the process' recipe gives, before anything is designed to it
    from . import closure, fab
    fab.apply(elab, device)

    # design closure: solve free parameters against the spec, then do the
    # final (loud) elaboration with the solved values
    overrides = closure.run(elab, device, fem_calibrate=fem_closure,
                            fem_h=fem_h if fem else 20.0)
    result = elab.elaborate_device(device, overrides=overrides)
    mesh = build3d.build_mesh(result, elab.process, include_handle=include_handle)

    art = Artifacts(elab.process, result, mesh, elab.report, elab.warnings,
                    elab.errors, model=result.model)
    art.elab = elab
    closure.enforce_requires(elab, art, device)
    closure.enforce_spread(elab, art, device, overrides)

    if out_prefix:
        os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
        stl = out_prefix + ".stl"
        obj = out_prefix + ".obj"
        svgf = out_prefix + ".svg"
        png = out_prefix + ".png"
        exporters.write_stl(mesh, stl)
        exporters.write_obj(mesh, obj, build3d.layer_colors(elab.process))
        svg.write_svg(result, elab.process, svgf)
        render.render_mesh(mesh, build3d.layer_colors(elab.process), png)
        gdsf = out_prefix + ".gds"
        drawn = gds.write_gds(elab.drawn, elab.process, gdsf,
                              elab.resolve_device_name(device))
        art.files = {"stl": stl, "obj": obj, "svg": svgf, "png": png,
                     "mtl": out_prefix + ".mtl", "gds": gdsf}
        for m in elab.process.masks:
            if drawn[m.name]:
                elab.report.append(f"gds    layer {m.gds}/0 = {m.name}: "
                                   f"{drawn[m.name]} shapes")
        for layer in sorted({s.layer for s in result.shapes}
                            - {m.shapes for m in elab.process.masks}):
            art.warnings.append(f"gds: no mask of {elab.process.name} draws "
                                f"{layer}, so its shapes are not in the file")

    if fem:
        if fem_engine not in ("ferma", "skfem"):
            raise ValueError("unknown fem_engine %r" % fem_engine)
        if fem_engine == "skfem":
            art.warnings.append(
                "fem: the scikit-fem engine was removed; using Ferma "
                "(fem_engine='ferma')")
        from . import ferma_fem
        ferma_fem.analyze(elab, art, modes=3, out_prefix=out_prefix)
    return art


def compile_file(path: str, **kw) -> Artifacts:
    # imports in the source resolve relative to the file that wrote them
    kw.setdefault("base_dir", os.path.dirname(os.path.abspath(path)))
    with open(path) as f:
        return compile_source(f.read(), **kw)
