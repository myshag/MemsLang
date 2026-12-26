"""As-fabricated device model: fold the real etch bias back into the compiler.

The device pipeline builds geometry *as drawn*.  A DRIE etch, though, moves
every silicon/air sidewall in by a lateral CD bias (delta, um per side), so a
drawn flexure comes out ``2*delta`` narrower.  Because a bending flexure's
stiffness goes as width^3, a sub-tenth-micron CD loss is a several-percent
frequency error -- the dominant as-fabricated effect in a comb/flexure MEMS.

This module closes the loop:

    process { recipe }  --spread-->  CD bias against the gap, and its range
                        --apply-->   process.ctx.bias_table

After that the primitives emit the narrowed flexures/fingers (and widened
gaps), the geometry-fed FEM sees them directly, and the lumped ``derive k``
sees them through the ``etched()`` builtin -- so f_res, stroke and the whole
closure run on the *as-fabricated* device, and the solved drawn dimensions
come out pre-compensated for the etch.  The mask layout stays as drawn.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from . import drc, etch, plasma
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
Table = Tuple[Tuple[float, float], ...]        # (gap, CD bias per side), um


@dataclass
class Spread:
    """The CD bias against the gap that a process' recipe gives, and its
    range: tables for :attr:`soidlc.primitives.PrimitiveCtx.bias_table`."""
    nominal: Table
    low: Table
    high: Table
    # the narrowest gap that the etch was run for; None: it was not run
    narrowest: Optional[float] = None
    report: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def outside(self, shapes) -> List[str]:
        """Warnings about gaps in the layout narrower than the recipe is
        known for."""
        first = self.nominal[0][0]
        for known, what in ((self.narrowest, "the etch was run for"),
                            (first if first < math.inf else 0.0,
                             "the CD bias is known for")):
            found = known and drc.narrowest_gap(shapes, 0.99 * known)
            if found:
                return [f"recipe: the layout has a gap of {found}, narrower "
                        f"than the {known:.3g} um {what}"]
        return []


def table_text(t: Table) -> str:
    """``+0.050 um`` or ``+0.050 um at 3 um, +0.100 um at 10 um``."""
    if len(t) == 1:
        return "%+.3f um" % t[0][1]
    return ", ".join("%+.3f um at %.3g um" % (b, g) for g, b in t)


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


def _run_recipe(values: Dict[str, Quantity], ferma, depth: float, gap: float,
                dx: float) -> CDBias:
    """The etch of a trench ``gap`` wide with one set of a recipe's values."""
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
    return _cached_calibrate(
        proc.fluxes().growth_scaled(growth), trench_w=gap, depth=depth, dx=dx,
        mask_thick=v("mask_thickness", "um", 2.0), domain_w=gap + 6.0)


def spread(recipe, depth: float, gap: float, ferma=None) -> Spread:
    """The CD bias of a process' ``recipe`` (:class:`soidlc.elaborate.Recipe`)
    etched ``depth`` um deep through gaps of ``gap`` um and more.

    The bias is the measured ``cd_bias`` where the recipe has one.  The tool's
    settings, if given, are run through the plasma and the etch model: does
    the narrowest gap reach the oxide, and how does each tolerance shift the
    bias?  Every value with one is moved to both ends alone, and the shifts
    add up (the worst case).  Without a measurement the bias is the model's
    too, on two grids whose difference goes into the range -- an estimate."""
    measured = [(g, b, t) for g, b, t in recipe.measured]
    if not recipe.values:
        out = Spread(*(tuple((g, b + k * t) for g, b, t in measured)
                       for k in (0, -1, 1)))
    else:
        if ferma is None:
            e, p = _REACTORS[recipe.reactor]
            ferma = plasma.FermaPlasma(etch_reactor=e, passivation_reactor=p,
                                       cache_dir=cache_dir())
        out = _run_spread(recipe, depth, gap, ferma, measured)
    if measured:
        tols = {t for _, _, t in measured}
        out.report.insert(0, "fab    recipe %s: measured CD bias per side %s%s"
                          % (recipe.name, table_text(tuple(
                              (g, b) for g, b, _ in measured)),
                             "" if tols == {0.0} else ", +- %s um" % ", ".join(
                                 "%.3g" % t for t in
                                 (sorted(tols) if len(tols) == 1 else
                                  [t for _, _, t in measured]))))
    return out


def _run_spread(recipe, depth, gap, ferma, measured) -> Spread:
    out = Spread((), (), (), gap)
    coarse_dx, fine_dx = gap / _COARSE, gap / _FINE

    def run(g, values=recipe.values, dx=coarse_dx):
        return _run_recipe(values, ferma, depth, g, dx)

    def stopped(r: CDBias, how: str) -> bool:
        if not r.reached_box:
            out.errors.append(
                "recipe %s%s: a gap of %.3g um, the layout's narrowest, is "
                "etched only %.1f of %.1f um deep, so the device stays "
                "attached under it; more cycles or less passivation"
                % (recipe.name, how, gap, r.depth_um, depth))
        return not r.reached_box
    # the gaps the bias is wanted at; wider than the depth, the walls see
    # hardly more of the plasma
    gaps = [gap]
    if not measured:
        while gaps[-1] < depth:
            gaps.append(min(2.0 * gaps[-1], depth))
    base = {g: run(g) for g in gaps}
    first = base[gap]
    out.report.append(
        "fab    recipe %s on %s: the narrowest gap, %.3g um, is etched %.1f "
        "of %.1f um deep" % (recipe.name, recipe.reactor, gap, first.depth_um,
                             depth))
    short = stopped(first, "")
    if measured:
        table = [(g, b, b - t, b + t) for g, b, t in measured]
    else:
        table = []
        for g in gaps:
            b = run(g, dx=fine_dx).lateral_um
            grid = abs(b - base[g].lateral_um)
            table.append((g, b, b - grid, b + grid))
        out.warnings.append(
            "recipe %s has no measured cd_bias, so the model's is used. Do "
            "not design to it: on the one trench it was compared with (Zhang "
            "et al. 2023, 6 um wide) it leaves 0.5 um too much silicon on "
            "each side" % recipe.name)
    lows, highs = dict.fromkeys(gaps, 0.0), dict.fromkeys(gaps, 0.0)
    for name, tol in recipe.tolerance.items():
        q = recipe.values[name]
        shift = {g: [0.0] for g in gaps}
        for sign, end in ((-1.0, "low"), (1.0, "high")):
            values = {**recipe.values,
                      name: Quantity(q.value + sign * tol, q.dim)}
            for g in gaps:
                r = run(g, values)
                shift[g].append(r.lateral_um - base[g].lateral_um)
                if g == gap and not short:
                    stopped(r, " with %s at the %s end of its tolerance"
                            % (name, end))
        for g in gaps:
            lows[g] += min(shift[g])
            highs[g] += max(shift[g])
        out.report.append(
            "fab    %s within %.2g%% shifts the CD bias by %+.3f .. %+.3f um "
            "at %.3g um" % (name, 100 * tol / q.value, min(shift[gap]),
                            max(shift[gap]), gap))
    # with measured biases the narrowest gap's shifts stand for all
    out.nominal = tuple((g, b) for g, b, _, _ in table)
    out.low = tuple((g, lo + lows.get(g, lows[gap])) for g, _, lo, _ in table)
    out.high = tuple((g, hi + highs.get(g, highs[gap])) for g, _, _, hi in table)
    if not measured:
        out.report.append("fab    computed CD bias per side %s"
                          % table_text(out.nominal))
    return out


def apply(elab, device: Optional[str] = None, ferma=None) -> None:
    """Make every later elaboration of ``elab`` as fabricated by its process'
    recipe, if it has one.  Call it before the design closure."""
    recipe, dev = elab.process.recipe, elab.process.device()
    if recipe is None or dev is None:
        return
    from .elaborate import ElabError
    from .semantics import where
    drawn = elab.measure_gaps(device)
    found = drc.narrowest_gap([s for s in drawn.shapes if s.layer == dev.name],
                              dev.thickness)
    try:
        elab.spread = spread(recipe, dev.thickness,
                             found.width if found else dev.thickness, ferma)
    except RuntimeError as e:
        raise ElabError(
            "%srecipe %s cannot be computed: %s; a measured `cd_bias` alone "
            "needs no solver" % (where(recipe.line), recipe.name,
                                 str(e).splitlines()[0])) from e
    elab.process.ctx.bias_table = elab.spread.nominal
    elab.report += elab.spread.report
    elab.warnings += [where(recipe.line) + w for w in elab.spread.warnings]
    elab.errors += [where(recipe.line) + e for e in elab.spread.errors]


def set_bias(elab, bias) -> None:
    """Apply one etch bias for all gaps (a :class:`CDBias` or a float in
    um/side) to an elaborator's process, so every later elaboration is
    as-fabricated."""
    elab.process.ctx.bias_table = ()
    elab.process.ctx.etch_bias = bias.lateral_um if isinstance(bias, CDBias) \
        else float(bias)
