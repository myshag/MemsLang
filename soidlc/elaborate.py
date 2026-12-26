"""Elaboration: AST -> concrete layered geometry + extracted model/report.

This stage resolves parameters, evaluates unit-checked expressions, expands
``repeat`` loops and component hierarchy, applies placement/attachment, and
produces a flat list of :class:`Shape` (micrometres, world coordinates) plus
a textual report of every ``derive`` / ``check`` / ``solve``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from . import connectivity, drc, semantics
from . import geometry as G
from . import sast as A
from .primitives import (KIND_DIMS, PRIMITIVES, SIGNATURES, PrimitiveCtx,
                         is_primitive)
from .units import (DIMLESS, LENGTH, DimensionError, Quantity, dim_name,
                    make_quantity)


# physical constants available to expressions
EPS0 = Quantity(8.8541878128e-12, (-3, -1, 4, 2))   # F/m


class Sym(str):
    """A bareword that is not a bound variable (e.g. a direction ``y`` or a
    material name).  Behaves like a string."""


class Unknown:
    """Placeholder produced by the ``?`` hole; carries a numeric fallback."""

    def __init__(self, fallback: Quantity):
        self.fallback = fallback


class ElabError(Exception):
    """A mistake in the source; the message starts with where it is."""


# ---------------------------------------------------------------------------
@dataclass
class Layer:
    name: str
    thickness: float          # um
    z0: float = 0.0           # um (bottom)
    z1: float = 0.0           # um (top)
    material: str = ""
    color: Tuple[float, float, float] = (0.6, 0.6, 0.6)
    E: float = 169e9          # Young's modulus, Pa
    rho: float = 2330.0       # density, kg/m^3
    nu: float = 0.22          # Poisson's ratio (plane-stress isotropic approx)


# the SOIDL standard library ships inside the package (see pyproject
# package-data), so an installed soidlc can still resolve `import "..."`
_LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib")


class SoidlImportError(Exception):
    """A SOIDL `import` could not be resolved."""


_LAYER_COLORS = {
    "METAL": (0.92, 0.78, 0.20),
    "DEVICE": (0.40, 0.55, 0.80),
    "BOX": (0.70, 0.45, 0.85),
    "HANDLE": (0.55, 0.55, 0.58),
}


@dataclass
class Mask:
    name: str
    shapes: str               # pseudo-layer of the shapes it draws
    gds: int                  # GDSII layer number


@dataclass
class Recipe:
    """`recipe` of the DEVICE etch, evaluated: soidlc.fab makes the CD bias
    of it."""
    name: str
    line: int
    values: Dict[str, Quantity]        # "coil", "etch.time", ...
    tolerance: Dict[str, float]        # the same names, absolute (SI)
    # the measured CD bias, um per side: (gap, bias, tolerance), by gap; one
    # for all gaps has the gap 0
    measured: List[Tuple[float, float, float]] = field(default_factory=list)
    reactor: str = ""


@dataclass
class ProcessInfo:
    name: str
    layers: Dict[str, Layer] = field(default_factory=dict)
    order: List[str] = field(default_factory=list)   # top -> bottom
    rules: Dict[str, object] = field(default_factory=dict)
    ctx: PrimitiveCtx = field(default_factory=PrimitiveCtx)
    # a process that declares no masks still has these three layouts
    masks: List[Mask] = field(default_factory=lambda: [
        Mask("SOI", "DEVICE", 1), Mask("TRENCH", "TRENCH", 2),
        Mask("METAL", "METAL", 3)])
    recipe: Optional[Recipe] = None

    def device(self) -> Optional[Layer]:
        return self.layers.get("DEVICE")

    def box(self) -> Optional[Layer]:
        return self.layers.get("BOX")

    def handle(self) -> Optional[Layer]:
        return self.layers.get("HANDLE")

    def metal(self) -> Optional[Layer]:
        return self.layers.get("METAL")


@dataclass
class InstanceResult:
    shapes: List[G.Shape]
    bbox: Tuple[float, float, float, float]
    ports: Dict[str, Tuple[float, float]]
    model: Dict[str, object] = field(default_factory=dict)
    etched: bool = False       # these shapes carry the etch's CD bias


def _default_process() -> ProcessInfo:
    p = ProcessInfo("default")
    specs = [("METAL", 0.52), ("DEVICE", 25.0), ("BOX", 2.0), ("HANDLE", 400.0)]
    for n, t in specs:
        p.layers[n] = Layer(n, t, material=n,
                            color=_LAYER_COLORS.get(n, (0.6, 0.6, 0.6)))
        p.order.append(n)
    _assign_z(p)
    return p


def _assign_z(p: ProcessInfo) -> None:
    """Assign z ranges, building bottom-up so HANDLE sits at z=0."""
    bottom_up = list(reversed(p.order))
    z = 0.0
    for name in bottom_up:
        lay = p.layers[name]
        lay.z0 = z
        lay.z1 = z + lay.thickness
        z = lay.z1


# ---------------------------------------------------------------------------
class Elaborator:
    def __init__(self, file: A.File, base_dir: Optional[str] = None):
        self.file = file
        self.base_dir = base_dir
        self._loaded_imports: set = set()
        self.components: Dict[str, A.Component] = {}
        self.devices: Dict[str, A.Device] = {}
        self.process = _default_process()
        self.report: List[str] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.observed_params: Dict[str, Quantity] = {}
        self._overrides: Dict[str, object] = {}
        self._quiet = False
        self._src, self._line = "", 0      # what is being elaborated
        self._checked: set = set()         # devices that passed the static checks
        self.drawn: Optional[InstanceResult] = None   # the last one, as drawn
        self.spread = None                 # soidlc.fab.Spread of the recipe
        # the gaps that the silicon of each primitive call, and of each
        # component, faces in the drawn layout (measure_gaps)
        self._site_gaps: Dict[int, list] = {}
        self._part_gaps: Dict[int, list] = {}
        self._parts: List[Tuple[int, int]] = []    # sites of each component
        self._sites = 0
        self._part = -1                    # the component being elaborated
        self._index()

    def _index(self) -> None:
        proc = None
        # imports first, so a local declaration of the same name shadows a
        # library one -- the same rule as a user component shadowing a builtin
        for d in self.file.decls:
            if isinstance(d, A.Import):
                self._load_import(d, self.base_dir)
        for d in self.file.decls:
            if isinstance(d, A.Process):
                proc = d
            elif isinstance(d, A.Component):
                self.components[d.name] = d
            elif isinstance(d, A.Device):
                if d.name == "__chip__":
                    self.warnings.append(semantics.where(d.line) + "`chip` is "
                                         "not implemented; its body is ignored")
                else:
                    self.devices[d.name] = d
        if proc is not None:
            self.process = self._build_process(proc)

    # ---- imports --------------------------------------------------------
    def _resolve_import(self, path: str, base_dir) -> str:
        cands = []
        if base_dir:
            cands.append(os.path.join(base_dir, path))
        cands.append(os.path.join(_LIB_DIR, path))
        for c in cands:
            if os.path.isfile(c):
                return os.path.abspath(c)
        looked = ", ".join(os.path.dirname(c) or "." for c in cands)
        raise SoidlImportError(
            f"cannot resolve import {path!r}; looked in {looked}")

    def _load_import(self, node: A.Import, base_dir) -> None:
        from .parser import parse as _parse
        abspath = self._resolve_import(node.path, base_dir)
        if abspath in self._loaded_imports:
            return                  # diamond import: load once, not an error
        self._loaded_imports.add(abspath)
        with open(abspath) as f:
            sub = _parse(f.read())
        sub_dir = os.path.dirname(abspath)
        # a library file's nested imports load first, so the file's own
        # components shadow the ones it imports -- shadowing, one level down
        for d in sub.decls:
            if isinstance(d, A.Import):
                self._load_import(d, sub_dir)
        for d in sub.decls:
            if isinstance(d, A.Component):
                d.src = os.path.basename(abspath)
                self.components[d.name] = d
            elif not isinstance(d, A.Import):
                raise SoidlImportError(
                    f"{os.path.basename(abspath)}: an imported file may only "
                    f"declare components, found "
                    f"{type(d).__name__.lower()!r}")

    # ---- process --------------------------------------------------------
    def _build_process(self, proc: A.Process) -> ProcessInfo:
        chk = semantics.Checker({}, [])
        chk.process(proc)
        if chk.errors:
            raise ElabError("\n".join(chk.errors))
        p = ProcessInfo(proc.name)
        for ld in proc.layers:
            for k, v in ld.props:
                self._want_dim(ld, f"layer {ld.name}: {k}", self._eval(v, {}),
                               semantics.LAYER_PROPS[k])
            th = 1.0
            material = ""
            props: Dict[str, float] = {}
            for k, v in ld.props:
                if k == "thickness":
                    th = self._eval(v, {}).um
                elif k == "material":
                    material = str(self._eval(v, {}))
                elif k in ("E", "rho", "nu"):
                    val = self._eval(v, {})
                    if isinstance(val, Quantity):
                        props[k] = val.value
            p.layers[ld.name] = Layer(
                ld.name, th, material=material,
                color=_LAYER_COLORS.get(ld.name, (0.6, 0.6, 0.6)),
                E=props.get("E", 169e9), rho=props.get("rho", 2330.0),
                nu=props.get("nu", 0.22))
            p.order.append(ld.name)
        if not p.order:
            return _default_process()
        _assign_z(p)
        p.rules = {g.name: {r.name: self._want_dim(
                                r, f"rule {g.name}.{r.name}",
                                self._eval(r.value, {}),
                                semantics.RULES[g.name][r.name])
                            for r in g.value}
                   for g in proc.rules}
        self._apply_release_rules(p)
        if proc.masks:
            p.masks = self._collect_masks(proc.masks)
        if proc.recipes:
            p.recipe = self._collect_recipe(proc.recipes[0])
        return p

    def _collect_recipe(self, rec: A.Recipe) -> Recipe:
        out = Recipe(rec.name, rec.line, {}, {})

        def walk(values, dims, prefix):
            for v in values:
                name = prefix + v.name
                if isinstance(v.value, list):
                    walk(v.value, dims[v.name], name + ".")
                    continue
                if v.name == "reactor":
                    out.reactor = A.expr_str(v.value)
                    continue
                what = f"recipe {rec.name}: {name}"
                q = self._eval(v.value, {})
                dim = next((d for d in dims[v.name] if isinstance(q, Quantity)
                            and q.dim == d), dims[v.name][0])
                q = self._want_dim(v, what, q, dim)
                if name != "cd_bias" and (q.value < 0 or q.value == 0
                                          and v.name != "bias"):
                    raise ElabError(f"{self._where(v)}{what} must be "
                                    f"positive, got {q!r}")
                t = Quantity(0.0) if v.within is None \
                    else self._eval(v.within, {})
                # a plain number is a share of the value, else a +- amount
                if isinstance(t, Quantity) and t.dim == DIMLESS:
                    t = Quantity(t.value * abs(q.value), dim)
                t = self._want_dim(v, what + ": the tolerance", t, dim)
                if t.value < 0 or (name != "cd_bias" and t.value >= q.value):
                    raise ElabError(f"{self._where(v)}{what}: a tolerance of "
                                    f"{t!r} on {q!r} makes no sense")
                if name == "cd_bias":
                    g = 0.0 if v.arg is None else self._want_dim(
                        v, what + "'s gap", self._eval(v.arg, {}),
                        dims[v.name][0]).um
                    if v.arg is not None and g <= 0:
                        raise ElabError(f"{self._where(v)}{what}: the gap "
                                        f"must be positive")
                    out.measured.append((g, q.um, t.value * 1e6))
                    continue
                out.values[name] = q
                if t.value:
                    out.tolerance[name] = t.value
        walk(rec.values, semantics.RECIPE, "")
        out.measured.sort()
        return out

    def _collect_masks(self, defs: List[A.MaskDef]) -> List[Mask]:
        """The masks that have a layout, each with its GDSII layer: the one
        given by `gds = n`, else the lowest number still free, in order."""
        out: List[Mask] = []
        drawn = [(d, dict(d.action.kwargs)) for d in defs
                 if "where" not in dict(d.action.kwargs)]   # self-aligned
        taken = {int(kw["gds"].value) for _, kw in drawn if "gds" in kw}
        free = (n for n in range(1, 1 << 15) if n not in taken)
        for d, kw in drawn:
            args = [A.expr_str(a) for a in d.action.args]
            shapes = "TRENCH" if "backside" in args else args[0]
            for m in out:
                if m.shapes == shapes:
                    raise ElabError(f"{self._where(d)}masks {m.name} and "
                                    f"{d.name} both draw {shapes}")
            gds = int(kw["gds"].value) if "gds" in kw else next(free)
            out.append(Mask(d.name, shapes, gds))
        return out

    def _apply_release_rules(self, p: ProcessInfo) -> None:
        rel = p.rules.get("release")
        if isinstance(rel, dict):
            for key, attr in (("hole_size", "hole_size"),
                              ("hole_pitch", "hole_pitch"),
                              ("max_solid_span", "max_solid_span")):
                v = rel.get(key)
                if isinstance(v, Quantity):
                    setattr(p.ctx, attr, v.um)
        dev = p.device()
        if dev:
            p.ctx.device_layer = "DEVICE"
        if p.metal():
            p.ctx.metal_layer = "METAL"

    # ---- diagnostics ----------------------------------------------------
    def _where(self, node=None) -> str:
        return semantics.where(getattr(node, "line", 0) or self._line,
                               self._src)

    def _error(self, msg: str, node=None) -> None:
        """Report a violated rule; the geometry is still built and exported."""
        text = self._where(node) + msg
        if text not in self.errors:         # an array repeats its element's
            self.errors.append(text)

    def _want_dim(self, node, what: str, v, dim):
        """`v` as a quantity of dimension `dim`; a bare 0 fits any."""
        if dim is None:
            return v
        if isinstance(v, Quantity):
            if v.dim == dim:
                return v
            if v.dim == DIMLESS and v.value == 0:
                return Quantity(0.0, dim)
        got = f"{v!r}" if isinstance(v, Quantity) else _symstr(v)
        if isinstance(v, Quantity) and v.dim == DIMLESS:
            got += " without a unit"
        want = "a plain number" if dim == DIMLESS else f"a {dim_name(dim)}"
        raise ElabError(f"{self._where(node)}{what} must be {want}, got {got}")

    # ---- expression evaluation -----------------------------------------
    def _eval(self, node, env: Dict[str, object]):
        if isinstance(node, A.Num):
            return make_quantity(node.value, node.unit)
        if isinstance(node, A.Str):
            return node.value
        if isinstance(node, A.Hole):
            return Unknown(Quantity(100e-6, LENGTH))
        if isinstance(node, A.Name):
            if node.id in env:
                return env[node.id]
            if node.id == "eps0":
                return EPS0
            if node.id == "pi":
                return Quantity(math.pi, DIMLESS)
            return Sym(node.id)
        if isinstance(node, A.Member):
            return self._eval_member(node, env)
        if isinstance(node, A.Unary):
            v = self._eval(node.operand, env)
            return (-v) if node.op == "-" else v
        if isinstance(node, A.Binary):
            return self._eval_binary(node, env)
        if isinstance(node, A.Call):
            return self._eval_call(node, env)
        if isinstance(node, A.Range):
            return (self._eval(node.lo, env), self._eval(node.hi, env))
        raise ElabError(f"cannot evaluate node {node!r}")

    def _eval_member(self, node: A.Member, env):
        obj = node.obj
        # process.LAYER.prop  /  process.rules.x
        if isinstance(obj, A.Member) and isinstance(obj.obj, A.Name) \
                and obj.obj.id == "process":
            layer = obj.attr
            lay = self.process.layers.get(layer)
            if lay is not None:
                if node.attr == "thickness":
                    return Quantity(lay.thickness * 1e-6, LENGTH)
                if node.attr == "E":
                    return Quantity(lay.E, (-1, 1, -2, 0))
                if node.attr == "rho":
                    return Quantity(lay.rho, (-3, 1, 0, 0))
                if node.attr == "nu":
                    return Quantity(lay.nu, DIMLESS)
            return Sym(f"process.{layer}.{node.attr}")
        full = A.expr_str(node)
        if full in env:                     # a dotted derive, e.g. k.x
            return env[full]
        base = self._eval(obj, env)
        if isinstance(base, dict) and node.attr in base:
            return base[node.attr]
        return Sym(f"{_symstr(base)}.{node.attr}")

    def _eval_binary(self, node: A.Binary, env):
        l = self._eval(node.left, env)
        r = self._eval(node.right, env)
        op = node.op
        try:
            if op == "+":
                return l + r
            if op == "-":
                return l - r
            if op == "*":
                return l * r
            if op == "/":
                return l / r
            if op == "^":
                return l ** r
            if op in (">=", "<=", ">", "<", "==", "!="):
                return _compare(op, l, r)
        except (TypeError, DimensionError, ZeroDivisionError) as e:
            raise ElabError(f"{self._where(node)}{e} in "
                            f"`{A.expr_str(node)}`") from e
        raise ElabError(f"{self._where(node)}operator {op!r} is not an "
                        f"expression operator")

    def _eval_call(self, node: A.Call, env):
        fname = node.func.id if isinstance(node.func, A.Name) else None
        args = [self._eval(a, env) for a in node.args]
        kwargs = {k: self._eval(v, env) for k, v in node.kwargs}
        # metric functions injected by the design-closure stage
        if fname and callable(env.get(fname)):
            try:
                return env[fname](*args, **kwargs)
            except DimensionError as e:
                raise ElabError(f"{self._where(node)}{e}") from e
        if fname == "sqrt":
            if isinstance(args[0], Quantity) and any(d % 2 for d in args[0].dim):
                raise ElabError(f"{self._where(node)}sqrt() of "
                                f"{args[0]!r} has no unit")
            return _qfunc(args[0], math.sqrt, half_dim=True)
        if fname in ("etched", "etched_gap", "drawn"):
            # etched(dim): the as-fabricated value of a drawn in-plane dimension,
            # narrowed by twice the CD bias of the component's walls (loss per
            # side); etched_gap(dim) the same for a gap, which widens.
            # drawn(dim) is the identity.  With bias 0 all are no-ops, so this
            # only bites once a recipe or a DRIE calibration sets the bias.
            q = args[0]
            if fname == "drawn" or not isinstance(q, Quantity):
                return q
            q = self._want_dim(node, f"{fname}()'s argument", q, (1, 0, 0, 0))
            ctx = self.process.ctx
            if fname == "etched_gap":
                return Quantity(ctx.gap(q.um) * 1e-6, q.dim)
            ctx.facing = self._part_gaps.get(self._part, ())
            return Quantity(ctx.solid(q.um) * 1e-6, q.dim)
        if fname in ("abs",):
            q = args[0]
            return Quantity(abs(q.value), q.dim) if isinstance(q, Quantity) else q
        if fname in ("min", "max"):
            for a in args[1:]:
                _compare(">=", args[0], a)      # same dimension, or raise
            f = min if fname == "min" else max
            return f(args, key=lambda q: q.value if isinstance(q, Quantity) else q)
        raise ElabError(f"{self._where(node)}unknown function "
                        f"{fname or '?'}()")

    # ---- top-level compile ---------------------------------------------
    def resolve_device_name(self, name: Optional[str] = None) -> str:
        if name is None:
            if not self.devices:
                raise ElabError("no device to elaborate")
            return list(self.devices.keys())[-1]
        if name not in self.devices:
            raise ElabError(f"unknown device {name!r}")
        return name

    def _check_names(self, dev: A.Device) -> None:
        """Static checks, once per device; raises with every mistake found."""
        if dev.name in self._checked:
            return
        chk = semantics.Checker(self.components, self.process.layers)
        for comp in self.components.values():
            chk.component(comp)
        chk.device(dev)
        if chk.errors:
            raise ElabError("\n".join(chk.errors))
        self._checked.add(dev.name)

    def elaborate_device(self, name: Optional[str] = None,
                         overrides: Optional[Dict[str, object]] = None,
                         quiet: bool = False) -> InstanceResult:
        dev = self.devices[self.resolve_device_name(name)]
        self._check_names(dev)
        ctx = self.process.ctx
        if ctx.etched and not quiet:
            # what goes on the mask, and what the design rules are about
            self.measure_gaps(name, overrides)
        self._overrides = dict(overrides or {})
        self._quiet = quiet
        try:
            return self._elab_device(dev)
        finally:
            self._quiet = False

    def measure_gaps(self, name: Optional[str] = None,
                     overrides: Optional[Dict[str, object]] = None
                     ) -> InstanceResult:
        """Elaborate the device as drawn (`self.drawn`) and note which gaps
        its silicon faces there: the etch's CD bias depends on them, so every
        elaboration of the etched device uses the last ones measured."""
        ctx = self.process.ctx
        kept, ctx.as_drawn = ctx.as_drawn, True
        marks = [(v, len(v)) for v in (self.report, self.warnings, self.errors)]
        try:
            self.drawn = self.elaborate_device(name, overrides, quiet=True)
        finally:
            ctx.as_drawn = kept
            for v, n in marks:
                del v[n:]
        self._site_gaps = drc.facing_gaps(
            [s for s in self.drawn.shapes if s.layer == ctx.device_layer],
            ("beam", "meander", "arm", "ring"))
        self._part_gaps = {
            i: [g for s in range(a, b) for g in self._site_gaps.get(s, ())]
            for i, (a, b) in enumerate(self._parts)}
        return self.drawn

    def _elab_device(self, dev: A.Device) -> InstanceResult:
        self._sites, self._part, self._parts = 0, -1, []
        env: Dict[str, object] = {}
        insts: Dict[str, InstanceResult] = {}
        all_shapes: List[G.Shape] = []
        self.device_ast = dev          # consumed by model reduction
        self.device_env = env

        # first pass: params
        self._src = ""
        for it in dev.items:
            if isinstance(it, A.Param):
                self._line = it.line
                env[it.name] = self._eval(it.default, env)

        # resolve solves (best effort) before instancing
        solve_targets = self._plan_solves(dev, env)

        for it in dev.items:
            self._src, self._line = "", it.line
            if isinstance(it, A.Inst):
                res = self._elab_inst(it, env, insts, solve_targets)
                for sh in res.shapes:
                    if not sh.owner:
                        sh.owner = it.name
                insts[it.name] = res
                all_shapes.extend(res.shapes)
            elif isinstance(it, A.Derive):
                self._record_derive(it, env)
            elif isinstance(it, A.Check):
                pass            # may use metrics: evaluated on the whole device
            elif isinstance(it, A.Require):
                pass            # enforced by the design-closure stage
            elif isinstance(it, A.Solve):
                pass            # solved by the design-closure stage

        bbox = G.bbox_of(all_shapes)
        model = self._extract_device_model(insts)
        result = InstanceResult(all_shapes, bbox, {}, model,
                                self.process.ctx.etched)
        self._src, self._line = "", dev.line
        if not self._quiet:
            self._check_connectivity(dev, all_shapes, model)
            self._check_constraints(dev, all_shapes)
            if not result.etched:
                self.drawn = result
            self._check_rules(self.drawn.shapes)
            self._check_device(dev, result)
        return result

    def _plan_solves(self, dev: A.Device, env) -> Dict[str, Quantity]:
        """Best-effort numeric solve.  Currently supports tuning a flexure
        length to a target resonant frequency; otherwise leaves a fallback."""
        out: Dict[str, Quantity] = {}
        for it in dev.items:
            if isinstance(it, A.Solve):
                # default fallback length
                out[it.target] = Quantity(150e-6, LENGTH)
        return out

    # ---- instance elaboration ------------------------------------------
    def _elab_inst(self, inst: A.Inst, env, insts, solves) -> InstanceResult:
        res = self._elab_call(inst.call, env, insts, solves, inst.name)
        if inst.attach:
            return self._apply_attach(res, inst.attach, insts)
        dx, dy = self._resolve_placement(inst, env, insts, res)
        if dx or dy:
            res = _translate_result(res, dx, dy)
        return res

    def _apply_attach(self, res: InstanceResult, attach, insts
                      ) -> InstanceResult:
        """Place an instance against a side of another instance.

        ``attach (rotor -> M.left)`` puts the instance just outside M's left
        edge, rotated so its ``rotor``-labelled geometry faces (and slightly
        overlaps) M — making the mechanical joint also an electrical one.
        """
        for port, target in attach:
            info = self._attach_side(target, insts)
            if info is None:
                continue
            pt, side = info
            if side not in _SIDE_VEC:
                cx, cy = _center(res.bbox)
                return _translate_result(res, pt[0] - cx, pt[1] - cy)
            sx, sy = _SIDE_VEC[side]
            desired = (-sx, -sy)              # port must face the target
            k = _rot_steps(_port_dir(res, port), desired)
            if k:
                res = _rotate_result(res, k)
            x0, y0, x1, y1 = res.bbox
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            ov = 2.0                          # um of electrical overlap
            if side == "left":
                dx, dy = pt[0] + ov - x1, pt[1] - cy
            elif side == "right":
                dx, dy = pt[0] - ov - x0, pt[1] - cy
            elif side == "bottom":
                dx, dy = pt[0] - cx, pt[1] + ov - y1
            else:                             # top
                dx, dy = pt[0] - cx, pt[1] - ov - y0
            return _translate_result(res, dx, dy)
        return res

    def _attach_side(self, target, insts):
        if isinstance(target, A.Member) and isinstance(target.obj, A.Name):
            iname, side = target.obj.id, target.attr
            if iname in insts:
                return _bbox_anchor(insts[iname].bbox, side), side
        if isinstance(target, A.Name) and target.id in insts:
            return _center(insts[target.id].bbox), "center"
        return None

    def _elab_call(self, call: A.Call, env, insts, solves,
                   inst_name: str) -> InstanceResult:
        fname = call.func.id if isinstance(call.func, A.Name) else None

        if fname == "array":
            return self._elab_array(call, env, insts, solves, inst_name)

        # a user-defined component shadows a builtin primitive of the
        # same name (e.g. a `combdrive` component wrapping the comb prim)
        if fname in self.components:
            return self._elab_component(self.components[fname], call, env,
                                        solves, inst_name)

        if fname and is_primitive(fname):
            shapes = self._call_primitive(fname, call, env)
            return InstanceResult(shapes, G.bbox_of(shapes), {})

        # unknown call -> empty geometry (e.g. behavioural-only component)
        self.warnings.append(f"inst {inst_name}: unknown component {fname!r}")
        return InstanceResult([], (0, 0, 0, 0), {})

    def _elab_array(self, call: A.Call, env, insts, solves,
                    inst_name: str) -> InstanceResult:
        if not call.args:
            return InstanceResult([], (0, 0, 0, 0), {})
        inner = call.args[0]
        kw = {k: v for k, v in call.kwargs}
        count = 4
        if "count" in kw:
            c = self._eval(kw["count"], env)
            count = int(self._want_dim(kw["count"], "count", c,
                                       DIMLESS).value)
        if "place" in kw and count > 4:
            raise ElabError(f"{self._where(call)}count = {count}, but a "
                            f"plate has four corners")
        points = self._resolve_points(kw.get("place"), env, insts, count)
        shapes: List[G.Shape] = []
        k_total = 0.0
        for i in range(count):
            sub = self._elab_call(inner if isinstance(inner, A.Call)
                                  else A.Call(inner, [], []),
                                  env, insts, solves, f"{inst_name}[{i}]")
            kx = sub.model.get("k_x")
            if isinstance(kx, Quantity):
                k_total += kx.value
            px, py, mx, my = (points[i % len(points)] if points
                              else (0.0, 0.0, False, False))
            if mx or my:
                sub = _mirror_result(sub, mx, my)
            sub = _translate_result(sub, px, py)
            shapes.extend(sub.shapes)
        model = {"k_x": Quantity(k_total, (0, 1, -2, 0))} if k_total else {}
        return InstanceResult(shapes, G.bbox_of(shapes), {}, model)

    def _resolve_points(self, place_node, env, insts, count
                        ) -> List[Tuple[float, float, bool, bool]]:
        if place_node is None:
            # default: spread along a line
            return [(i * 50.0, 0.0, False, False) for i in range(count)]
        if isinstance(place_node, A.Call) and isinstance(place_node.func, A.Name):
            fn = place_node.func.id
            if fn == "corners" and place_node.args:
                target = place_node.args[0]
                if isinstance(target, A.Name) and target.id in insts:
                    x0, y0, x1, y1 = insts[target.id].bbox
                    # mirror each instance outward, away from the target's
                    # centre, so anchors end up outboard at every corner
                    return [(x0, y0, False, False), (x1, y0, True, False),
                            (x1, y1, True, True), (x0, y1, False, True)]
        return [(0.0, 0.0, False, False)]

    def _call_primitive(self, fname, call: A.Call, env) -> List[G.Shape]:
        args = [self._eval(a, env) for a in call.args]
        kwargs = {k: self._eval(v, env) for k, v in call.kwargs}
        sig = SIGNATURES[fname]
        for i, v in enumerate(args):
            args[i] = self._want_dim(call, f"{fname}(): {sig[i][0]}", v,
                                     KIND_DIMS.get(sig[i][1]))
        for name, kind, _ in sig:
            if name in kwargs:
                kwargs[name] = self._want_dim(call, f"{fname}(): {name}",
                                              kwargs[name], KIND_DIMS.get(kind))
        self.process.ctx.facing = self._site_gaps.get(self._sites, ())
        shapes = PRIMITIVES[fname](args, kwargs, self.process.ctx)
        for s in shapes:
            s.site = self._sites
        self._sites += 1
        return shapes

    def _elab_component(self, comp: A.Component, call: A.Call, env, solves,
                        inst_name: str) -> InstanceResult:
        local: Dict[str, object] = {}
        pos = [self._eval(a, env) for a in call.args]
        named = {k: self._eval(v, env) for k, v in call.kwargs}
        base = inst_name.split("[")[0]
        for i, p in enumerate(comp.params):
            # a design-closure override beats even an explicit argument:
            # the declared value is just the initial guess for the solver
            ov = (self._overrides.get(f"{inst_name}.{p.name}")
                  or self._overrides.get(f"{base}.{p.name}"))
            if ov is not None:
                val = ov
            elif p.name in named:
                val = named[p.name]
            elif i < len(pos):
                val = pos[i]
            elif p.default is not None:
                val = self._eval(p.default, local)
            else:
                raise ElabError(f"{self._where(call)}{comp.name}() needs "
                                f"{p.name!r}")
            if isinstance(val, Unknown):
                # try a solved value for "<inst>.<param>"
                sv = solves.get(f"{inst_name}.{p.name}")
                val = sv if sv is not None else val.fallback
            elif ov is None and p.default is not None:
                # the default says what the parameter is measured in
                like = self._eval(p.default, local)
                if isinstance(like, Quantity):
                    val = self._want_dim(call, f"{comp.name}(): {p.name}",
                                         val, like.dim)
            if isinstance(val, Quantity):
                self.observed_params[f"{base}.{p.name}"] = val
            local[p.name] = val

        shapes: List[G.Shape] = []
        ports: Dict[str, Tuple[float, float]] = {}
        caller = self._src, self._line, self._part
        self._src = comp.src
        self._part, first = len(self._parts), self._sites
        self._parts.append((first, first))
        for it in comp.items:
            self._line = it.line
            if isinstance(it, A.Param):
                local[it.name] = self._eval(it.default, local)
            elif isinstance(it, A.Geometry):
                shapes.extend(self._elab_geometry(it.body, local, ports))
            elif isinstance(it, A.Derive):
                self._record_derive(it, local, prefix=comp.name)
            elif isinstance(it, A.Check):
                self._record_check(it, local, prefix=comp.name)
        self._parts[self._part] = (first, self._sites)
        self._src, self._line, self._part = caller
        model = self._extract_component_model(comp, local, shapes)
        return InstanceResult(shapes, G.bbox_of(shapes), ports, model)

    def _elab_geometry(self, body, env, ports) -> List[G.Shape]:
        shapes: List[G.Shape] = []
        for node in body:
            if isinstance(node, A.Repeat):
                lo_i, hi_i = (int(self._want_dim(
                    node, "a repeat bound", self._eval(b, env), DIMLESS).value)
                    for b in (node.rng.lo, node.rng.hi))
                for i in range(lo_i, hi_i + 1):
                    e2 = dict(env)
                    e2[node.var] = Quantity(float(i), DIMLESS)
                    shapes.extend(self._elab_geometry(node.body, e2, ports))
            elif isinstance(node, A.GeomCall):
                shapes.extend(self._elab_geomcall(node, env, ports))
        return shapes

    def _elab_geomcall(self, gc: A.GeomCall, env, ports) -> List[G.Shape]:
        fname = gc.call.func.id if isinstance(gc.call.func, A.Name) else None
        if fname in self.components:
            sub = self._elab_component(self.components[fname], gc.call, env,
                                       {}, fname)
            local_shapes = sub.shapes
        elif fname and is_primitive(fname):
            local_shapes = self._call_primitive(fname, gc.call, env)
        else:
            raise ElabError(f"{self._where(gc)}unknown component {fname!r}")
        dx, dy = self._geom_placement(gc.placement, env, ports)
        return [s.placed(s.polygon.translated(dx, dy))
                for s in local_shapes]

    def _geom_placement(self, pl: Optional[A.Placement], env, ports
                        ) -> Tuple[float, float]:
        if pl is None:
            return 0.0, 0.0
        if pl.kind == "at_xy":
            return self._point(pl, env)
        # at_port: use known port coords, else origin
        return ports.get(pl.port, (0.0, 0.0))

    def _point(self, pl: A.Placement, env) -> Tuple[float, float]:
        x, y = (self._want_dim(pl, f"the {ax} coordinate",
                               self._eval(e, env), LENGTH).um
                for ax, e in (("x", pl.x), ("y", pl.y)))
        return x, y

    def _resolve_placement(self, inst: A.Inst, env, insts, res
                          ) -> Tuple[float, float]:
        if inst.placement is not None:
            if inst.placement.kind == "at_xy":
                return self._point(inst.placement, env)
        return 0.0, 0.0

    # ---- model extraction (lumped) -------------------------------------
    def _extract_component_model(self, comp, local, shapes) -> Dict[str, object]:
        model: Dict[str, object] = {"name": comp.name}
        dev = self.process.device()
        t = (dev.thickness * 1e-6) if dev else 25e-6
        E = dev.E if dev else 169e9
        # prefer a stiffness the component derives itself (k.x / k): exact and
        # general (works for crab-legs, decoupling frames, anything)
        for it in comp.items:
            if isinstance(it, A.Derive) and it.target in ("k.x", "k", "kx"):
                try:
                    v = self._eval(it.expr, local)
                    if isinstance(v, Quantity) and v.dim == (0, 1, -2, 0):
                        model["k_x"] = v
                        break
                except Exception:
                    pass
        # a derived torsional stiffness [N*m/rad] -> dim (2,1,-2,0)
        for it in comp.items:
            if isinstance(it, A.Derive) and it.target in ("k_theta",
                                                          "k.theta"):
                try:
                    v = self._eval(it.expr, local)
                    if isinstance(v, Quantity) and v.dim == (2, 1, -2, 0):
                        model["k_theta"] = v
                        break
                except Exception:
                    pass
        if "k_x" not in model and any(tag in comp.name for tag in
               ("flexure", "suspension", "leg", "spring")):
            L = local.get("L")
            w = local.get("w")
            n = local.get("n_beams", local.get("n_folds"))
            if isinstance(L, Quantity) and isinstance(w, Quantity):
                # n clamped-guided beams in parallel: k = n * E t w^3 / L^3
                nf = int(n.value) if isinstance(n, Quantity) else 1
                k = nf * (E * t * (w.value ** 3)) / (L.value ** 3)
                model["k_x"] = Quantity(k, (0, 1, -2, 0))
        return model

    def _extract_device_model(self, insts) -> Dict[str, object]:
        dev = self.process.device()
        t = (dev.thickness * 1e-6) if dev else 25e-6
        rho = dev.rho if dev else 2330.0
        m = 0.0
        k = 0.0
        k_theta = 0.0
        j_m = 0.0
        for name, ir in insts.items():
            for sh in ir.shapes:
                if sh.layer == "DEVICE" and sh.mech == "released":
                    a_m2 = sh.polygon.area() * 1e-12
                    m += a_m2 * t * rho
                    # Mass moment of inertia about the HINGE, which is the
                    # global x axis (the line y = 0).  That is the axis
                    # torsion_bar defines: it draws its beam with dir = x, so
                    # the bars twist about x and instances belong collinear on
                    # y = 0.  A rectangle of height H about its own centre is
                    # H^2/12, carried to the hinge by the parallel-axis
                    # theorem.  Using the x extent here instead would report a
                    # mirror four times too stiff without complaining.
                    x0, y0, x1, y1 = sh.polygon.bbox()
                    h_m = (y1 - y0) * 1e-6
                    cy_m = ((y0 + y1) / 2.0) * 1e-6
                    j_m += a_m2 * t * rho * (h_m * h_m / 12.0 + cy_m * cy_m)
            kx = ir.model.get("k_x")
            if isinstance(kx, Quantity):
                k += kx.value
            kt = ir.model.get("k_theta")
            if isinstance(kt, Quantity):
                k_theta += kt.value
        model: Dict[str, object] = {}
        if m > 0:
            model["m"] = Quantity(m, (0, 1, 0, 0))
        if k > 0:
            model["k"] = Quantity(k, (0, 1, -2, 0))
        if m > 0 and k > 0:
            f0 = math.sqrt(k / m) / (2 * math.pi)
            model["f0"] = Quantity(f0, (0, 0, -1, 0))
        # A torsional mode is governed by inertia, not mass.  Feeding a
        # mirror's mass into sqrt(k/m) does not raise -- it returns a
        # plausible, meaningless number -- so the torsional path is explicit.
        if k_theta > 0:
            model["k_theta"] = Quantity(k_theta, (2, 1, -2, 0))
            if j_m > 0:
                model["J_m"] = Quantity(j_m, (2, 1, 0, 0))
                model["f0_theta"] = Quantity(
                    math.sqrt(k_theta / j_m) / (2 * math.pi), (0, 0, -1, 0))
        return model

    # ---- connectivity extraction (geometry -> netlist, LVS-style) ------
    def _check_connectivity(self, dev: A.Device,
                            all_shapes: List[G.Shape],
                            model: Optional[Dict[str, object]] = None):
        devlay = self.process.ctx.device_layer
        shapes = [s for s in all_shapes if s.layer == devlay]
        if not shapes:
            return
        comp = connectivity.components([s.polygon for s in shapes])
        comp_of = {id(s): c for s, c in zip(shapes, comp)}
        islands: Dict[int, List[G.Shape]] = {}
        for s, c in zip(shapes, comp):
            islands.setdefault(c, []).append(s)
        self.islands = sorted(islands.items())   # consumed by the FEM stage
        self.report.append(
            f"connectivity: {len(shapes)} DEVICE polygons -> "
            f"{len(islands)} electrical island(s)")

        # a fully released island has nothing holding it: it would detach
        for c, ss in sorted(islands.items()):
            if not any(s.mech == "anchored" for s in ss):
                x0, y0, x1, y1 = G.bbox_of(ss)
                owners = sorted({s.owner for s in ss if s.owner})
                self.errors.append(
                    f"island #{c} ({', '.join(owners) or 'unnamed'}) has no "
                    f"anchor — released geometry would float away "
                    f"(bbox [{x0:.0f},{y0:.0f}]..[{x1:.0f},{y1:.0f}] um)")

        self._check_suspension_not_bypassed(shapes, model)

        anchored_islands = {c for c, ss in islands.items()
                            if any(s.mech == "anchored" for s in ss)}

        # declared nets map onto islands.  A net may legitimately span several
        # *anchored* islands joined by METAL routing (separate stators wired
        # to one pad); but a net whose refs land on more than one *released*
        # island cannot be realised in silicon -> that is an error.
        net_comps: Dict[str, set] = {}
        for it in dev.items:
            if not isinstance(it, A.Net):
                continue
            comps: set = set()
            n_refs = 0
            for iname, port in _net_refs(it.expr):
                n_refs += 1
                ss = self._shapes_for_ref(shapes, iname, port)
                if not ss:
                    self.warnings.append(
                        f"net {it.name}: no DEVICE geometry for "
                        f"{iname}{'.' + port if port else ''}")
                    continue
                comps |= {comp_of[id(s)] for s in ss}
            net_comps[it.name] = comps
            released = comps - anchored_islands
            if len(released) > 1:
                self.errors.append(
                    f"net {it.name} is split across {len(released)} "
                    f"disconnected released islands ({sorted(released)}) — "
                    f"silicon does not realise the declared node")
            elif len(comps) > 1:
                self.report.append(
                    f"net    {it.name} -> {len(comps)} anchored islands "
                    f"{sorted(comps)} (METAL-routed)")
            elif comps:
                self.report.append(
                    f"net    {it.name} -> island #{min(comps)}")

        # two different nets sharing an island is a short
        names = [n for n in net_comps if net_comps[n]]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                shared = net_comps[names[i]] & net_comps[names[j]]
                if shared:
                    self.errors.append(
                        f"nets {names[i]} and {names[j]} are shorted: both "
                        f"lie on island #{min(shared)}")

        # explicit isolation requirements
        for it in dev.items:
            if not isinstance(it, A.Isolate):
                continue
            ca = self._netexpr_comps(it.a, net_comps, shapes, comp_of)
            cb = self._netexpr_comps(it.b, net_comps, shapes, comp_of)
            if not ca or not cb:
                continue
            da, db = _net_desc(it.a), _net_desc(it.b)
            if ca & cb:
                self.errors.append(
                    f"isolate violated: {da} and {db} share island "
                    f"#{min(ca & cb)} (trench does not separate them)")
            else:
                self.report.append(f"isolate {da} from {db}: ok")

    # Minimum released area, in um^2, for a shape to count as a proof mass
    # rather than a flexure member.  140x140 um: smaller than every proof mass
    # in examples/, larger than every beam and truss.
    _PROOF_MASS_AREA = 20000.0

    def _check_suspension_not_bypassed(self, shapes, model) -> None:
        """Warn when a declared suspension is short-circuited by the geometry.

        An anchor a few um out of place welds the proof mass straight to the
        substrate.  Nothing else here objects: it stays one legal island with
        an anchor and no shorts, and `derive k.x` is arithmetic that never
        sees the silicon, so it keeps reporting a compliant spring.  On the
        real case that produced 24.1 kHz where FEM measured 220.1 kHz.

        The contradiction is what is checkable: the device claims a stiffness
        AND its proof mass touches an anchor directly.  A warning rather than
        an error, because the same geometry with no such claim is legitimate
        -- a clamped membrane rim is exactly that.
        """
        if not model:
            return
        if not any(isinstance(model.get(k), Quantity)
                   for k in ("k", "k_theta")):
            return                      # no suspension declared, nothing to bypass
        anchored = [s for s in shapes if s.mech == "anchored"]
        masses = [s for s in shapes if s.mech == "released"
                  and s.polygon.area() > self._PROOF_MASS_AREA]
        seen = set()
        for m in masses:
            for a in anchored:
                if not connectivity.touches(a.polygon, m.polygon):
                    continue
                key = (m.owner, a.owner)
                if key in seen:
                    continue
                seen.add(key)
                x0, y0, x1, y1 = a.polygon.bbox()
                self.warnings.append(
                    f"suspension bypassed: released {m.owner or m.label} "
                    f"({m.polygon.area():.0f} um^2) is welded directly to "
                    f"anchored {a.owner or a.label} at "
                    f"[{x0:.0f},{y0:.0f}]..[{x1:.0f},{y1:.0f}] um — the "
                    f"declared stiffness does not describe this structure")

    def _shapes_for_ref(self, shapes: List[G.Shape], iname: str,
                        port: Optional[str]) -> List[G.Shape]:
        own = [s for s in shapes
               if s.owner == iname or s.owner.startswith(iname + "[")]
        if port:
            labelled = [s for s in own if port in s.label]
            if labelled:
                return labelled
            # ports named like an anchor map to the anchored geometry
            anchored = [s for s in own if s.mech == "anchored"]
            if anchored and port in ("fixed", "anchor", "anchors", "base"):
                return anchored
        return own

    def _netexpr_comps(self, expr, net_comps, shapes, comp_of) -> set:
        if isinstance(expr, A.Name) and expr.id in net_comps:
            return net_comps[expr.id]
        comps: set = set()
        for iname, port in _net_refs(expr):
            if iname in net_comps and port is None:
                comps |= net_comps[iname]
                continue
            for s in self._shapes_for_ref(shapes, iname, port):
                comps.add(comp_of[id(s)])
        return comps

    # ---- constraints and process rules ---------------------------------
    def _check_constraints(self, dev: A.Device, all_shapes) -> None:
        """`released(X)` / `anchored(X)` against the silicon X is made of.

        A port names specific shapes, so all of them must comply.  A whole
        instance may legitimately be both -- a flexure is a released beam with
        an anchor on its end -- so it needs at least one shape that does.
        """
        shapes = [s for s in all_shapes
                  if s.layer == self.process.ctx.device_layer]
        for it in dev.items:
            if not isinstance(it, A.Constraint):
                continue
            want = it.call.func.id
            bad = []
            for ref in it.call.args:
                iname, port = _net_refs(ref)[0]
                own = self._shapes_for_ref(shapes, iname, port)
                named = port is not None and (
                    any(port in s.label for s in own)
                    or port in semantics.ANCHOR_PORTS)
                ok = [s.mech == want for s in own]
                if not ok or not (all(ok) if named else any(ok)):
                    bad.append(_net_desc(ref))
            text = f"constraint {A.expr_str(it.call)}"
            if bad:
                other = "anchored" if want == "released" else "released"
                self._error(f"{text}: {', '.join(bad)} is {other}, "
                            f"not {want}", it)
            else:
                self.report.append(f"{text}: ok")

    def _check_rules(self, all_shapes) -> None:
        dev = self.process.device()
        shapes = [s for s in all_shapes
                  if s.layer == self.process.ctx.device_layer]
        if dev is None or not shapes:
            return
        errors, report = drc.check(shapes, dev.thickness,
                                   self.process.rules.get("drie", {}))
        self.errors.extend(errors)
        self.report.extend(report)

        if self.spread is not None:
            self.warnings += [w for w in self.spread.outside(shapes)
                              if w not in self.warnings]

        # the release etch also eats sideways under the anchors: an island
        # keeps its oxide only where an anchored shape is wider than that
        under = self.process.rules.get("release", {}).get("undercut")
        if under is None:
            return
        lost = False
        for c, ss in self.islands:
            widths = [min(x1 - x0, y1 - y0) for x0, y0, x1, y1 in
                      (s.polygon.bbox() for s in ss if s.mech == "anchored")]
            if widths and max(widths) <= 2 * under.um:
                lost = True
                owners = ", ".join(sorted({s.owner for s in ss if s.owner}))
                self.errors.append(
                    f"release.undercut = {under.um:g} um: the widest anchor "
                    f"of island #{c} ({owners}) is {max(widths):.3g} um, so "
                    f"the release etch detaches it")
        if not lost:
            self.report.append(f"rule   release.undercut = {under.um:g} um: "
                               f"ok (every island keeps its anchor oxide)")

    def _check_device(self, dev: A.Device, result: InstanceResult) -> None:
        checks = [it for it in dev.items if isinstance(it, A.Check)]
        if not checks:
            return
        from . import metrics            # lazy: metrics needs reduce
        env = metrics.build_env(self, result)
        for it in checks:
            self._line = it.line
            try:
                self._record_check(it, env)
            except metrics.MetricError as e:
                self._error(f"check {A.expr_str(it.expr)}: {e}", it)

    # ---- derive / check reporting --------------------------------------
    def _record_derive(self, it: A.Derive, env, prefix: str = ""):
        v = self._eval(it.expr, env)
        if it.op == "=":
            env[it.target] = v              # later expressions may use it
        if not self._quiet:
            tag = f"{prefix}." if prefix else ""
            self.report.append(f"derive {tag}{it.target} {it.op} {v!r}")

    def _record_check(self, it: A.Check, env, prefix: str = ""):
        """`check` is a rule: a false one is an error, unless it says `warn`
        (a warning) or `report` (just the value)."""
        if self._quiet:
            return
        text = f"{prefix + ': ' if prefix else ''}{A.expr_str(it.expr)}"
        if it.mode == "within":
            l, r = (self._eval(e, env) for e in (it.expr.left, it.expr.right))
            tol = self._want_dim(it, "a tolerance", self._eval(it.tail, env),
                                 DIMLESS)
            _compare("==", l, r)            # same dimension, or raise
            v = abs(l.value - r.value) <= tol.value * abs(r.value)
            text += f" within {tol!r}"
        else:
            v = self._eval(it.expr, env)
        if it.mode == "report":
            self.report.append(f"check  {text}: {_symstr(v)}")
        elif v is True:
            self.report.append(f"check  {text}: ok")
        elif v is not False:
            self._error(f"check {text}: not a condition (it is "
                        f"{_symstr(v)}); add `report` to print a value", it)
        elif it.mode == "warn":
            msg = f"{self._where(it)}check {text} fails" \
                + (f": {it.tail}" if it.tail else "")
            if msg not in self.warnings:
                self.warnings.append(msg)
        else:
            self._error(f"check failed: {text}", it)


# ---------------------------------------------------------------------------
_SIDE_VEC = {"left": (-1, 0), "right": (1, 0), "top": (0, 1), "bottom": (0, -1)}


def _translate_result(res: InstanceResult, dx: float, dy: float) -> InstanceResult:
    shapes = [s.placed(s.polygon.translated(dx, dy))
              for s in res.shapes]
    x0, y0, x1, y1 = res.bbox
    bbox = (x0 + dx, y0 + dy, x1 + dx, y1 + dy)
    ports = {k: (x + dx, y + dy) for k, (x, y) in res.ports.items()}
    return InstanceResult(shapes, bbox, ports, res.model)


def _mirror_result(res: InstanceResult, mx: bool, my: bool) -> InstanceResult:
    shapes = [s.placed(s.polygon.mirrored(mx, my))
              for s in res.shapes]
    fx = -1.0 if mx else 1.0
    fy = -1.0 if my else 1.0
    ports = {k: (x * fx, y * fy) for k, (x, y) in res.ports.items()}
    return InstanceResult(shapes, G.bbox_of(shapes), ports, res.model)


def _rotate_result(res: InstanceResult, k90: int) -> InstanceResult:
    deg = 90.0 * (k90 % 4)
    shapes = [s.placed(s.polygon.rotated(deg))
              for s in res.shapes]
    c, s_ = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    ports = {k: (x * c - y * s_, x * s_ + y * c)
             for k, (x, y) in res.ports.items()}
    return InstanceResult(shapes, G.bbox_of(shapes), ports, res.model)


def _port_dir(res: InstanceResult, port: str) -> Tuple[int, int]:
    """Which side of the instance the named port's geometry sits on."""
    tagged = [s for s in res.shapes if port in s.label]
    if not tagged:
        return (1, 0)
    px, py = _center(G.bbox_of(tagged))
    cx, cy = _center(res.bbox)
    dx, dy = px - cx, py - cy
    if abs(dx) >= abs(dy):
        return (1, 0) if dx >= 0 else (-1, 0)
    return (0, 1) if dy >= 0 else (0, -1)


def _rot_steps(d0: Tuple[int, int], d1: Tuple[int, int]) -> int:
    def ang(d):
        return {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}[d]
    return (ang(d1) - ang(d0)) % 4


def _net_refs(expr) -> List[Tuple[str, Optional[str]]]:
    """Flatten a net expression into (instance, port|None) references."""
    if isinstance(expr, A.Binary) and expr.op == "|":
        return _net_refs(expr.left) + _net_refs(expr.right)
    if isinstance(expr, A.Member) and isinstance(expr.obj, A.Name):
        return [(expr.obj.id, expr.attr)]
    if isinstance(expr, A.Name):
        return [(expr.id, None)]
    return []


def _net_desc(expr) -> str:
    if isinstance(expr, A.Binary) and expr.op == "|":
        return f"{_net_desc(expr.left)}|{_net_desc(expr.right)}"
    if isinstance(expr, A.Member) and isinstance(expr.obj, A.Name):
        return f"{expr.obj.id}.{expr.attr}"
    if isinstance(expr, A.Name):
        return expr.id
    return "?"


def _center(bbox) -> Tuple[float, float]:
    x0, y0, x1, y1 = bbox
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _bbox_anchor(bbox, side: str) -> Tuple[float, float]:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return {
        "left": (x0, cy), "right": (x1, cy),
        "top": (cx, y1), "bottom": (cx, y0),
        "center": (cx, cy),
    }.get(side, (cx, cy))


def _symstr(v) -> str:
    if isinstance(v, Quantity):
        return repr(v)
    return str(v)


def _compare(op, l, r):
    if isinstance(l, Quantity) and isinstance(r, Quantity) \
            and l._unify_dim(r) is None:
        raise DimensionError(f"cannot compare {dim_name(l.dim)} with "
                             f"{dim_name(r.dim)}")
    lv = l.value if isinstance(l, Quantity) else l
    rv = r.value if isinstance(r, Quantity) else r
    if op == ">=":
        return lv >= rv
    if op == "<=":
        return lv <= rv
    if op == ">":
        return lv > rv
    if op == "<":
        return lv < rv
    if op == "==":
        return lv == rv
    if op == "!=":
        return lv != rv
    raise ValueError(op)


def _qfunc(q, fn, half_dim=False):
    if isinstance(q, Quantity):
        from .units import _scale
        dim = q.dim
        if half_dim:
            dim = tuple(d // 2 for d in q.dim)
        return Quantity(fn(q.value), dim)  # type: ignore[arg-type]
    return fn(float(q))
