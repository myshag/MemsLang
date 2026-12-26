"""As-fabricated device model: fold the real etch bias back into the compiler.

The device pipeline builds geometry *as drawn*.  A DRIE etch, though, moves
every silicon/air sidewall in by a lateral CD bias (delta, um per side), so a
drawn flexure comes out ``2*delta`` narrower.  Because a bending flexure's
stiffness goes as width^3, a sub-tenth-micron CD loss is a several-percent
frequency error -- the dominant as-fabricated effect in a comb/flexure MEMS.

This module closes the loop:

    process { recipe }  --spread-->  CD bias and its range
                        --apply-->   process.ctx.etch_bias

After that the primitives emit the narrowed flexures/fingers (and widened
gaps), the geometry-fed FEM sees them directly, and the lumped ``derive k``
sees them through the ``etched()`` builtin -- so f_res, stroke and the whole
closure run on the *as-fabricated* device, and the solved drawn dimensions
come out pre-compensated for the etch.  The mask layout stays as drawn.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from . import etch, plasma
from .recipe_physics import BoschProcess
from .units import Quantity


# grid cells across the trench: below 40 the etch at the oxide runs away (a
# 3 um trench 15 um deep: +0.87, +0.14, +0.02, 0.00, -0.04 um per side on 20,
# 30, 40, 50 and 60 cells)
_COARSE, _FINE = 40, 60


@dataclass
class CDBias:
    """Lateral critical-dimension bias of a structural etch, from a DRIE run."""
    lateral_um: float            # CD loss per side (+ = solids come out narrower)
    taper_deg: float             # sidewall taper (+ = narrowing with depth)
    trench_drawn_um: float
    trench_etched_um: float      # mean over the depth
    depth_um: float
    reached_box: bool = True     # False: the trench stopped short of `depth`

    def report(self) -> List[str]:
        return [
            "fab    DRIE CD bias: drawn %.2f um trench -> %.2f um etched"
            % (self.trench_drawn_um, self.trench_etched_um),
            "fab    lateral bias %+.3f um/side, taper %+.2f deg, depth %.1f um"
            % (self.lateral_um, self.taper_deg, self.depth_um)]


def calibrate(fluxes, trench_w: float = 2.0, depth: float = 25.0,
              dx: Optional[float] = None, mask_thick: float = 2.0,
              domain_w: Optional[float] = None) -> CDBias:
    """Measure the lateral CD bias a process (``fluxes``) imparts, by etching a
    representative ``trench_w``-wide trench ``depth`` deep and comparing its
    mean width against the drawn one.  ``fluxes`` is a
    :class:`soidlc.etch.BoschFluxes` (e.g. from a calibrated reactor).  The
    result depends on the grid ``dx`` (default: 60 cells across the trench):
    see ``_COARSE``."""
    dx = dx or trench_w / _FINE
    domain_w = domain_w or max(26.0, 10.0 * trench_w)
    x0 = round(0.5 * (domain_w - trench_w) / dx) * dx
    r = etch.simulate([(x0, x0 + trench_w)], domain_w=domain_w, depth=depth,
                      dx=dx, fluxes=fluxes, box_at=depth, mask_thick=mask_thick)
    etched = etch.mean_width(r)
    return CDBias(lateral_um=0.5 * (etched - trench_w),
                  taper_deg=r.tapers[0], trench_drawn_um=trench_w,
                  trench_etched_um=etched, depth_um=r.depths[0],
                  reached_box=r.reached_box[0])


# ---- the `recipe` of a .soidl process --------------------------------------
@dataclass
class Spread:
    """The CD bias of a process' recipe over its tolerances, um per side."""
    nominal: float
    low: float
    high: float
    report: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


_REACTORS = {
    "bosch": (plasma.ETCH_REACTOR, plasma.PASSIVATION_REACTOR),
    "icp180": (plasma.ICP180_ETCH, plasma.ICP180_PASSIVATION)}


def cache_dir() -> Optional[str]:
    """Where solved plasmas and etches are kept: ``SOIDLC_CACHE``, else
    ``soidlc`` in the user's cache directory; None if it cannot be written."""
    path = os.environ.get("SOIDLC_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME")
        or os.path.join(os.path.expanduser("~"), ".cache"), "soidlc")
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return None
    return path if os.access(path, os.W_OK) else None


def _cached_calibrate(fluxes, **kw) -> CDBias:
    """:func:`calibrate`, kept on disk by everything it depends on."""
    where = cache_dir()
    if where is None:
        return calibrate(fluxes, **kw)
    h = hashlib.sha1(repr((fluxes._params(), sorted(kw.items()))).encode())
    for src in (*etch._SRCS, etch.__file__, __file__):
        with open(src, "rb") as f:
            h.update(f.read())
    path = os.path.join(where, h.hexdigest()[:16] + "_cd.json")
    if os.path.exists(path):
        with open(path) as f:
            return CDBias(**json.load(f))
    out = calibrate(fluxes, **kw)
    tmp = "%s.%d" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(asdict(out), f)
    os.replace(tmp, path)
    return out


def _run_recipe(values: Dict[str, Quantity], ferma, depth: float, cells: int
                ) -> CDBias:
    """The CD bias of one set of a recipe's values, on a grid of ``cells``
    across the trench."""
    def v(name, unit, default=None):
        return values[name].to(unit) if name in values else default

    def bias(step):
        q = values.get(step + ".bias")
        if q is None:
            return 0.0, None
        volts = q.dim == (2, 1, -3, -1)
        return (0.0, q.value) if volts else (q.value, None)
    ew, ev = bias("etch")
    pw, pv = bias("passivation")
    proc = BoschProcess(
        t_etch=v("etch.time", "s"), t_pass=v("passivation.time", "s"),
        sf6=v("etch.flow", "sccm"), c4f8=v("passivation.flow", "sccm"),
        pressure=v("etch.pressure", "mTorr"),
        pass_pressure=v("passivation.pressure", "mTorr"),
        coil_w=v("coil", "W"), bias_w=ew, bias_v=ev, pass_bias_w=pw,
        pass_bias_v=pv, cycles=int(round(values["cycles"].value)),
        plasma=ferma)
    growth = values["film_growth"].value if "film_growth" in values else 1.0
    trench = v("trench", "um")
    return _cached_calibrate(
        proc.fluxes().growth_scaled(growth), trench_w=trench, depth=depth,
        dx=trench / cells, mask_thick=v("mask_thickness", "um", 2.0),
        domain_w=3.0 * trench)


def spread(recipe, depth: float, ferma=None) -> Spread:
    """The CD bias of a process' ``recipe`` (:class:`soidlc.elaborate.Recipe`)
    etched ``depth`` um deep, and its range.

    A measured ``cd_bias`` is taken with its tolerance.  Otherwise the recipe
    is run through the plasma and the etch model, on two grids: they differ,
    and the difference goes into the range.  Every value with a tolerance is
    then moved to both ends alone, and the shifts add up (the worst case)."""
    if "cd_bias" in recipe.values:
        b = recipe.values["cd_bias"].um
        t = recipe.tolerance.get("cd_bias", 0.0) * 1e6
        return Spread(b, b - t, b + t, [
            "fab    recipe %s: measured CD bias %+.3f um/side%s"
            % (recipe.name, b, " +- %.3f um" % t if t else "")])
    if ferma is None:
        e, p = _REACTORS[recipe.reactor]
        ferma = plasma.FermaPlasma(etch_reactor=e, passivation_reactor=p,
                                   cache_dir=cache_dir())
    fine = _run_recipe(recipe.values, ferma, depth, _FINE)
    coarse = _run_recipe(recipe.values, ferma, depth, _COARSE)
    b = fine.lateral_um
    grid = abs(coarse.lateral_um - b)
    out = Spread(b, b - grid, b + grid)
    out.report += [
        "fab    recipe %s on %s: a %.3g um trench is etched %.1f of %.1f um "
        "deep, taper %+.2f deg" % (recipe.name, recipe.reactor,
                                   fine.trench_drawn_um, fine.depth_um, depth,
                                   fine.taper_deg),
        "fab    computed CD bias %+.3f um/side; the grid makes it uncertain "
        "by %.3f um" % (b, grid)]

    def stopped(run: CDBias, how: str) -> None:
        if not run.reached_box:
            out.errors.append(
                "recipe %s%s: a %.3g um trench stops at %.1f of %.1f um, so "
                "the device stays attached under its gaps; more cycles or "
                "less passivation" % (recipe.name, how, run.trench_drawn_um,
                                      run.depth_um, depth))
    stopped(fine, "")
    for name, tol in recipe.tolerance.items():
        shifts = [0.0]
        for sign in (-1.0, 1.0):
            q = recipe.values[name]
            run = _run_recipe({**recipe.values, name: Quantity(
                q.value + sign * tol, q.dim)}, ferma, depth, _COARSE)
            shifts.append(run.lateral_um - coarse.lateral_um)
            if fine.reached_box:
                stopped(run, " with %s at the %s of its tolerance"
                        % (name, "low end" if sign < 0 else "high end"))
        out.low += min(shifts)
        out.high += max(shifts)
        out.report.append("fab    %s within %.2g%%: CD bias %+.3f .. %+.3f um"
                          % (name, 100 * tol / recipe.values[name].value,
                             min(shifts), max(shifts)))
    return out


def apply(elab, ferma=None) -> None:
    """Make every later elaboration of ``elab`` as fabricated by its process'
    recipe, if it has one.  Call it before the design closure."""
    recipe, dev = elab.process.recipe, elab.process.device()
    if recipe is None or dev is None:
        return
    from .elaborate import ElabError
    from .semantics import where
    try:
        elab.spread = spread(recipe, dev.thickness, ferma)
    except RuntimeError as e:
        raise ElabError(
            "%srecipe %s cannot be computed: %s; a measured `cd_bias` needs "
            "no solver" % (where(recipe.line), recipe.name,
                           str(e).splitlines()[0])) from e
    set_bias(elab, elab.spread.nominal)
    elab.report += elab.spread.report
    elab.errors += [where(recipe.line) + e for e in elab.spread.errors]


def set_bias(elab, bias) -> None:
    """Apply an etch bias (a :class:`CDBias` or a float in um/side) to an
    elaborator's process, so every later elaboration is as-fabricated."""
    elab.process.ctx.etch_bias = bias.lateral_um if isinstance(bias, CDBias) \
        else float(bias)
