"""Export a compiled soidlc device to a generic web-viewer JSON bundle.

Contract: { meta, geometry:{positions,indices,vertexLayer}, results:[...] }.
The bundle is device-agnostic; the frontend renders any result without
soidlc-specific knowledge.
"""
from __future__ import annotations

import os
from typing import List, Optional

from . import build3d
from .parser import parse
from .elaborate import Elaborator

# Layer names whose vertices must always carry zero displacement (static parts).
_STATIC_LAYERS = frozenset(("BOX", "HANDLE"))


def _compile_source(src: str, base_dir: Optional[str] = None):
    """Elaborate SOIDL source text and build its 3D mesh; return (elab, result, mesh)."""
    ast = parse(src)
    elab = Elaborator(ast, base_dir=base_dir)
    from . import closure, fab
    fab.apply(elab)
    overrides = closure.run(elab, None, fem_calibrate=False, fem_h=20.0)
    result = elab.elaborate_device(None, overrides=overrides)
    mesh = build3d.build_mesh(result, elab.process, include_handle=True)
    return elab, result, mesh


def _compile(path: str):
    """Elaborate a .soidl file and build its 3D mesh; return (elab, result, mesh)."""
    with open(path) as f:
        return _compile_source(f.read(),
                               base_dir=os.path.dirname(os.path.abspath(path)))


def build_bundle_from_source(src: str, n_modes: int = 6) -> dict:
    """Compile SOIDL source text and return the web-viewer bundle dict.

    Raises on parse/elaboration failure; if the elaborator collected
    errors (elab.errors non-empty), raises ValueError with them joined.
    """
    elab, result, mesh = _compile_source(src)
    if getattr(elab, "errors", None):
        raise ValueError("; ".join(str(e) for e in elab.errors))
    return build_bundle_from_compiled(elab, result, mesh, n_modes=n_modes)


def _geometry(mesh, process):
    colors = build3d.layer_colors(process)

    # Fix 4: order layer_names by process stack order, not alphabetically
    present = set(mesh.tri_group)
    layer_names = [n for n in process.layers if n in present]
    # append any unexpected names that aren't in process.layers
    layer_names += [n for n in present if n not in process.layers]

    layer_idx = {name: i for i, name in enumerate(layer_names)}
    positions: List[float] = []
    for (x, y, z) in mesh.vertices:
        positions.extend((float(x), float(y), float(z)))
    indices: List[int] = []
    vertex_layer = [0] * len(mesh.vertices)
    seen = [False] * len(mesh.vertices)
    for (a, b, c), grp in zip(mesh.triangles, mesh.tri_group):
        indices.extend((a, b, c))
        li = layer_idx[grp]
        for v in (a, b, c):           # first-writer-wins per shared vertex
            if not seen[v]:
                vertex_layer[v] = li
                seen[v] = True
    # Fix 4: cap colors to 3 components
    layers = [{"name": n,
               "color": [float(c) for c in colors.get(n, (0.6, 0.6, 0.6))][:3]}
              for n in layer_names]
    # bounds() returns ((x0,y0,z0),(x1,y1,z1)) — flatten to a 6-list
    lo, hi = mesh.bounds()
    bbox = [float(lo[0]), float(lo[1]), float(lo[2]),
            float(hi[0]), float(hi[1]), float(hi[2])]
    meta = {"units": "um",
            "bbox": bbox,
            "layers": layers}
    return {"positions": positions, "indices": indices,
            "vertexLayer": vertex_layer}, meta


def build_bundle(path: str, n_modes: int = 6) -> dict:
    """Compile `path` and return the web-viewer bundle dict."""
    elab, result, mesh = _compile(path)
    return build_bundle_from_compiled(elab, result, mesh, n_modes=n_modes)


def build_bundle_from_compiled(elab, result, mesh, n_modes: int = 6) -> dict:
    """Build the web-viewer bundle from already-compiled artifacts.

    This avoids re-compiling when the caller already has elab/result/mesh
    (e.g. the CLI after ``compile_file``).
    """
    geometry, meta = _geometry(mesh, elab.process)
    meta["device"] = getattr(getattr(elab, "device_ast", None), "name",
                             "device")
    f0 = result.model.get("f0")
    if f0 is not None and hasattr(f0, "value"):
        meta["lumped_f0_hz"] = f0.value

    # Build per-vertex static mask: True => BOX or HANDLE layer (zero disp).
    layer_names = [l["name"] for l in meta["layers"]]
    vertex_layer = geometry["vertexLayer"]
    nverts = len(vertex_layer)
    static_mask = [layer_names[vertex_layer[v]] in _STATIC_LAYERS
                   for v in range(nverts)]

    meta["warnings"] = []                     # why results are missing
    results = (_modal_results(elab, mesh, n_modes, static_mask,
                              meta["warnings"]) if n_modes else [])
    return {"meta": meta, "geometry": geometry, "results": results}


def _suspended_islands(elab):
    out = []
    for cid, ss in getattr(elab, "islands", []):
        if any(s.mech == "anchored" for s in ss) and \
           any(s.mech == "released" for s in ss):
            out.append((cid, ss))
    return out


def _nearest(points, queries):
    """Index of the point nearest to each query (both lists of xyz)."""
    import numpy as np
    p = np.asarray(points, dtype=float)
    q = np.asarray(queries, dtype=float)
    step = max(1, 4_000_000 // len(p))              # bounds the distance table
    out = [((q[i:i + step, None, :] - p[None, :, :]) ** 2).sum(axis=2)
           .argmin(axis=1) for i in range(0, len(q), step)]
    return np.concatenate(out)


def _modal_results(elab, mesh, n_modes, static_mask, warnings):
    """Mode shapes of every suspended island, solved by Ferma, on the vertices
    of the render mesh.  Only the island's own vertices move.  The comb fingers
    are not in Ferma's mesh (their mass is lumped into the backbones), so they
    follow the nearest point that is.
    """
    import numpy as np
    from . import ferma_fem
    from . import mesh as M
    dev = elab.process.device()
    islands = _suspended_islands(elab)
    if dev is None or not islands:
        return []
    ff = ferma_fem.FermaFEM()
    if not ff.available():
        warnings.append("no mode shapes: ferma binary not found "
                        "(set FERMA or put it on PATH)")
        return []
    out = []
    for cid, ss in islands:
        try:
            # coarser than the ROM's mesh, for seconds instead of minutes: on
            # the comb resonator mode 1 is 20.8 kHz against the design's 20
            res = ff.modal(ss, elab.process, modes=n_modes,
                           base_um=40.0, refine_um=0.0)
        except (RuntimeError, ValueError) as e:
            warnings.append(f"no mode shapes for island #{cid}: "
                            f"{str(e).splitlines()[0]}")
            continue
        if not res.points or not res.vecs:
            warnings.append(f"no mode shapes for island #{cid}: "
                            "ferma returned none")
            continue
        own = set()
        for s in ss:
            if s.layer == dev.name:
                own.update(M.extrude_polygon(s.polygon, dev.z0, dev.z1,
                                             s.layer).vertices)
        moving = [v for v, p in enumerate(mesh.vertices)
                  if p in own and not static_mask[v]]
        near = _nearest(res.points, [(x, y, z - dev.z0) for x, y, z in
                                     (mesh.vertices[v] for v in moving)])
        for mi, (f, vec) in enumerate(zip(res.frequencies, res.vecs), 1):
            u = np.asarray(vec, dtype=float).reshape(-1, 3)[near]
            peak = float(np.sqrt((u ** 2).sum(axis=1)).max()) or 1.0
            disp = np.zeros((len(mesh.vertices), 3))
            disp[moving] = u / peak
            mean = np.abs(u).mean(axis=0)
            oop = " (out-of-plane)" if mean[2] > np.hypot(*mean[:2]) else ""
            name = (f"Island {cid} — Mode {mi}" if len(islands) > 1
                    else f"Mode {mi}")
            out.append({
                "type": "modal",
                "label": name + oop,
                "freq_hz": float(f),
                "animate": True,
                "disp": disp.ravel().tolist(),
                "fields": {"disp_mag":
                           np.sqrt((disp ** 2).sum(axis=1)).tolist()},
            })
    return out
