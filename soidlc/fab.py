"""As-fabricated device model: fold the real etch bias back into the compiler.

The device pipeline builds geometry *as drawn*.  A DRIE etch, though, moves
every silicon/air sidewall in by a lateral CD bias (delta, um per side), so a
drawn flexure comes out ``2*delta`` narrower.  Because a bending flexure's
stiffness goes as width^3, a sub-tenth-micron CD loss is a several-percent
frequency error -- the dominant as-fabricated effect in a comb/flexure MEMS.

This module closes the loop:

    fluxes  --calibrate-->  CDBias(delta)  --set-->  process.ctx.etch_bias

After that the primitives emit the narrowed flexures/fingers (and widened
gaps), the geometry-fed FEM sees them directly, and the lumped ``derive k``
sees them through the ``etched()`` builtin -- so f_res, stroke and the whole
closure run on the *as-fabricated* device.  Set the bias before design closure
and the solved drawn dimensions come out pre-compensated for the etch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from . import etch


@dataclass
class CDBias:
    """Lateral critical-dimension bias of a structural etch, from a DRIE run."""
    lateral_um: float            # CD loss per side (+ = solids come out narrower)
    taper_deg: float             # sidewall taper (+ = narrowing with depth)
    trench_drawn_um: float
    trench_etched_um: float
    depth_um: float

    def report(self) -> List[str]:
        return [
            "fab    DRIE CD bias: drawn %.2f um trench -> %.2f um etched"
            % (self.trench_drawn_um, self.trench_etched_um),
            "fab    lateral bias %+.3f um/side, taper %+.2f deg, depth %.1f um"
            % (self.lateral_um, self.taper_deg, self.depth_um)]


def calibrate(fluxes, trench_w: float = 2.0, depth: float = 25.0,
              dx: float = 0.1, mask_thick: float = 2.0,
              domain_w: Optional[float] = None) -> CDBias:
    """Measure the lateral CD bias a process (``fluxes``) imparts, by etching a
    representative ``trench_w``-wide trench ``depth`` deep and comparing the
    etched opening against the drawn one.  ``fluxes`` is a
    :class:`soidlc.etch.BoschFluxes` (e.g. from a calibrated reactor)."""
    domain_w = domain_w or max(26.0, 10.0 * trench_w)
    x0 = 0.5 * (domain_w - trench_w)
    r = etch.simulate([(x0, x0 + trench_w)], domain_w=domain_w, depth=depth,
                      dx=dx, fluxes=fluxes, box_at=depth, mask_thick=mask_thick)
    etched = r.widths[0] if r.widths else trench_w
    return CDBias(lateral_um=0.5 * (etched - trench_w),
                  taper_deg=r.tapers[0] if r.tapers else 0.0,
                  trench_drawn_um=trench_w, trench_etched_um=etched,
                  depth_um=r.depths[0] if r.depths else 0.0)


def calibrate_recipe(recipe, trench_w: float = 2.0, depth: float = 25.0,
                     dx: float = 0.1, mask_thick: float = 2.0,
                     domain_w: Optional[float] = None) -> CDBias:
    """Like :func:`calibrate`, but takes a *recipe* and solves its plasma for
    the fluxes itself.  ``recipe`` is a
    :class:`soidlc.recipe_physics.BoschProcess` carrying a ``plasma`` (a
    :class:`soidlc.plasma.FermaPlasma`): ``recipe.fluxes()`` runs each step
    through Ferma's ICP solver -- a live ``ferma`` / ``ferma_icp`` run when the
    binaries are on ``PATH`` (or ``FERMA``/``FERMA_ICP``), else its on-disk
    cache.  So the CD bias follows the recipe's actual coil power, pressure,
    flow and bias, straight from the chamber model, rather than a fixed
    pre-solved summary.  (Needs the Ferma binaries or a cache hit; without
    either, ``recipe.fluxes()`` raises -- fall back to :func:`calibrate` with a
    pre-built ``BoschFluxes``.)"""
    return calibrate(recipe.fluxes(), trench_w=trench_w, depth=depth, dx=dx,
                     mask_thick=mask_thick, domain_w=domain_w)


def set_bias(elab, bias) -> None:
    """Apply an etch bias (a :class:`CDBias` or a float in um/side) to an
    elaborator's process, so every later elaboration is as-fabricated."""
    elab.process.ctx.etch_bias = bias.lateral_um if isinstance(bias, CDBias) \
        else float(bias)


def _f0(result) -> Optional[float]:
    v = result.model.get("f0")
    return v.value if hasattr(v, "value") else v


def compare(src: str, device: Optional[str] = None, bias=0.0,
            base_dir: Optional[str] = None) -> dict:
    """Elaborate ``src`` as-drawn and as-fabricated (``bias``: CDBias or
    um/side) and return both resonant frequencies and the shift."""
    from .parser import parse
    from .elaborate import Elaborator
    delta = bias.lateral_um if isinstance(bias, CDBias) else float(bias)

    elab = Elaborator(parse(src), base_dir=base_dir)
    elab.elaborate_device(device)             # build the process (ctx lives on it)
    f_drawn = _f0(elab.elaborate_device(device))
    set_bias(elab, delta)
    f_fab = _f0(elab.elaborate_device(device))
    out = {"etch_bias_um": delta, "f0_drawn": f_drawn, "f0_fab": f_fab}
    if f_drawn and f_fab:
        out["shift_pct"] = 100.0 * (f_fab / f_drawn - 1.0)
    return out
