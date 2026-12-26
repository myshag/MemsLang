"""Static checks: every name in a .soidl source must mean something.

The elaborator is permissive by construction -- an unknown keyword argument is
never looked up, an unknown bareword evaluates to a symbol -- so a typo used
to be drawn with a default in its place.  This pass walks the AST before any
geometry exists and reports *all* such mistakes at once, each with its line.

It checks names, arguments and references.  Dimensions and values need
evaluated numbers and are checked by the elaborator.
"""

from __future__ import annotations

import difflib
from typing import Dict, Iterable, List, Optional, Set

from . import metrics
from . import sast as A
from .primitives import KIND_WORDS, PORTS, SIGNATURES, is_primitive
from .units import DIMLESS, LENGTH, TIME, Dim

PRESSURE: Dim = (-1, 1, -2, 0)
DENSITY: Dim = (-3, 1, 0, 0)

CONSTANTS = ("eps0", "pi")
FUNCTIONS = {"sqrt": (1, 1), "abs": (1, 1), "etched": (1, 1),
             "drawn": (1, 1), "etched_gap": (1, 1), "min": (1, None), "max": (1, None)}
CONSTRAINTS = ("released", "anchored")
SIDES = ("left", "right", "top", "bottom", "center")
ANCHOR_PORTS = ("fixed", "anchor", "anchors", "base")

LAYER_PROPS = {"thickness": LENGTH, "material": None, "E": PRESSURE,
               "rho": DENSITY, "nu": DIMLESS, "eps_r": DIMLESS}
READABLE_PROPS = ("thickness", "E", "rho", "nu")
RULES = {
    "release": {"undercut": LENGTH, "max_solid_span": LENGTH,
                "hole_size": LENGTH, "hole_pitch": LENGTH},
    "drie": {"aspect_ratio_max": DIMLESS, "footing_margin": LENGTH},
}

# a recipe: the etch as measured (cd_bias), as run on the tool, or both
_POWER: Dim = (2, 1, -3, 0)
_VOLTAGE: Dim = (2, 1, -3, -1)
_STEP = {"time": (TIME,), "flow": ((3, 0, -1, 0),), "pressure": (PRESSURE,),
         "bias": (_POWER, _VOLTAGE)}
RECIPE = {"cd_bias": (LENGTH,), "reactor": None, "coil": (_POWER,),
          "cycles": (DIMLESS,), "film_growth": (DIMLESS,),
          "mask_thickness": (LENGTH,),
          "etch": _STEP, "passivation": _STEP}
RECIPE_OPTIONAL = ("cd_bias", "film_growth", "mask_thickness",
                   "passivation.bias")
REACTORS = ("bosch", "icp180")

COMPONENT_ITEMS = (A.Port, A.Param, A.Derive, A.Geometry, A.Check)
DEVICE_ITEMS = (A.Param, A.Derive, A.Inst, A.Net, A.Isolate, A.Constraint,
                A.Check, A.Require, A.Solve)


def where(line: int, src: str = "") -> str:
    if src:
        return f"{src}:{line}: "
    return f"line {line}: " if line else ""


def _hint(name: str, known: Iterable[str]) -> str:
    known = sorted(set(known))
    close = difflib.get_close_matches(name, known, n=1)
    if close:
        return f"; did you mean {close[0]!r}?"
    return f" (known: {', '.join(known)})" if known else ""


class Checker:
    def __init__(self, components: Dict[str, A.Component],
                 layers: Iterable[str]):
        self.components = components
        self.layers = list(layers)
        self.errors: List[str] = []
        self.src = ""
        self.line = 0

    def err(self, node, msg: str) -> None:
        line = getattr(node, "line", 0) or self.line
        text = where(line, self.src) + msg
        if text not in self.errors:
            self.errors.append(text)

    # ---- process --------------------------------------------------------
    def process(self, proc: A.Process) -> None:
        self.line = proc.line
        for lay in proc.layers:
            seen = dict(lay.props)
            for key, _ in lay.props:
                if key not in LAYER_PROPS:
                    self.err(lay, f"layer {lay.name}: unknown property "
                                  f"{key!r}{_hint(key, LAYER_PROPS)}")
            if "thickness" not in seen:
                self.err(lay, f"layer {lay.name} has no thickness")
        names = [lay.name for lay in proc.layers]
        numbers: Dict[int, str] = {}
        for m in proc.masks:
            act = m.action
            fn = act.func.id if isinstance(act, A.Call) \
                and isinstance(act.func, A.Name) else None
            if fn not in ("etch", "deposit"):
                self.err(m, f"mask {m.name}: expected etch(...) or "
                            f"deposit(...), found {A.expr_str(act)}")
            elif not act.args or not isinstance(act.args[0], A.Name) \
                    or act.args[0].id not in names:
                got = A.expr_str(act.args[0]) if act.args else "nothing"
                self.err(m, f"mask {m.name}: {fn}() needs a layer of the "
                            f"stack, got {got}{_hint(got, names)}")
            else:
                self._mask_options(m, numbers)
        for group in proc.rules:
            if group.name not in RULES or not isinstance(group.value, list):
                self.err(group, f"unknown rule {group.name!r}"
                                f"{_hint(group.name, RULES)}")
                continue
            for r in group.value:
                if r.name not in RULES[group.name]:
                    self.err(r, f"unknown rule {group.name}.{r.name}"
                                f"{_hint(r.name, RULES[group.name])}")
                elif r.within is not None or r.arg is not None:
                    self.err(r, f"rule {group.name}.{r.name} is a limit and "
                                f"takes no `within` and no argument")
        for i, rec in enumerate(proc.recipes):
            if i:
                self.err(rec, f"recipe {rec.name}: the process already has "
                              f"one, {proc.recipes[0].name}")
            self._recipe(rec, proc.masks)

    def _recipe(self, rec: A.Recipe, masks: List[A.MaskDef]) -> None:
        etched = [m.name for m in masks if isinstance(m.action, A.Call)
                  and A.expr_str(m.action.func) == "etch"
                  and [A.expr_str(a) for a in m.action.args[:1]] == ["DEVICE"]]
        if rec.name not in etched:
            self.err(rec, f"recipe {rec.name}: only the etch of DEVICE can "
                          f"have a recipe, and no such mask has this name"
                          f"{_hint(rec.name, etched)}")
        seen: Set[str] = set()

        def walk(values, known, prefix):
            for v in values:
                name = prefix + v.name
                if v.name not in known:
                    self.err(v, f"recipe {rec.name}: unknown value {name!r}"
                                f"{_hint(v.name, known)}")
                    continue
                full = name if v.arg is None \
                    else f"{name}({A.expr_str(v.arg)})"
                if v.arg is not None and name != "cd_bias":
                    self.err(v, f"recipe {rec.name}: {name} takes no argument")
                elif full in seen or name == "cd_bias" and name in seen:
                    self.err(v, f"recipe {rec.name}: {full} is given twice")
                elif v.arg is None and name == "cd_bias" and any(
                        s.startswith("cd_bias") for s in seen):
                    self.err(v, f"recipe {rec.name}: give cd_bias either for "
                                f"all gaps or for each measured one")
                seen.add(full)
                if isinstance(known[v.name], dict) != isinstance(v.value, list):
                    self.err(v, f"recipe {rec.name}: {name} "
                                + ("is a step: { time, flow, pressure, bias }"
                                   if isinstance(known[v.name], dict)
                                   else "is a value, not a group"))
                elif isinstance(v.value, list):
                    walk(v.value, known[v.name], name + ".")
                elif v.name == "reactor" and (
                        v.within is not None
                        or A.expr_str(v.value) not in REACTORS):
                    self.err(v, f"recipe {rec.name}: reactor must be one of "
                                f"{', '.join(REACTORS)}, with no tolerance")
        walk(rec.values, RECIPE, "")
        if seen and all(s.startswith("cd_bias") for s in seen):
            return
        needed = [k for k, v in RECIPE.items() if not isinstance(v, dict)]
        needed += [f"{s}.{k}" for s in ("etch", "passivation") for k in _STEP]
        missing = [k for k in needed
                   if k not in seen and k not in RECIPE_OPTIONAL]
        if missing:
            self.err(rec, f"recipe {rec.name}: missing {', '.join(missing)} "
                          f"(a measured cd_bias can also stand alone)")

    def _mask_options(self, m: A.MaskDef, numbers: Dict[int, str]) -> None:
        for a in m.action.args[1:]:
            if A.expr_str(a) not in ("through", "backside"):
                self.err(m, f"mask {m.name}: unknown option {A.expr_str(a)!r} "
                            f"(known: backside, through)")
        for k, v in m.action.kwargs:
            if k == "where":
                if A.expr_str(v) != "exposed":
                    self.err(m, f"mask {m.name}: where = {A.expr_str(v)}: "
                                f"only `exposed` is known")
            elif k != "gds":
                self.err(m, f"mask {m.name}: unknown option {k!r}"
                            f"{_hint(k, ('gds', 'where'))}")
            elif not (isinstance(v, A.Num) and v.unit is None
                      and v.value == int(v.value) and 0 <= v.value < 1 << 15):
                self.err(m, f"mask {m.name}: gds must be a whole number from "
                            f"0 to 32767, got {A.expr_str(v)}")
            elif v.value in numbers:
                self.err(m, f"mask {m.name}: GDS layer {v.value:g} is already "
                            f"used by {numbers[v.value]}")
            else:
                numbers[v.value] = m.name

    # ---- expressions ----------------------------------------------------
    def expr(self, e, scope: Set[str],
             insts: Optional[Dict[str, A.Inst]] = None) -> None:
        """`insts` is given only where metrics may be called."""
        if e is None or isinstance(e, (A.Num, A.Str, A.Hole)):
            return
        if isinstance(e, A.Name):
            if e.id not in scope and e.id not in CONSTANTS:
                self.err(e, f"undefined name {e.id!r}"
                            f"{_hint(e.id, scope | set(CONSTANTS))}")
        elif isinstance(e, A.Member):
            self._member(e, scope)
        elif isinstance(e, A.Unary):
            self.expr(e.operand, scope, insts)
        elif isinstance(e, A.Binary):
            self.expr(e.left, scope, insts)
            self.expr(e.right, scope, insts)
        elif isinstance(e, A.Call):
            self._function(e, scope, insts)

    def _member(self, e: A.Member, scope: Set[str]) -> None:
        full = A.expr_str(e)
        parts = full.split(".")
        if parts[0] == "process":
            if len(parts) != 3 or parts[1] not in self.layers:
                layer = parts[1] if len(parts) > 1 else ""
                self.err(e, f"{full}: no layer {layer!r} in the process stack"
                            f"{_hint(layer, self.layers)}")
            elif parts[2] not in READABLE_PROPS:
                self.err(e, f"{full}: a layer has no readable property "
                            f"{parts[2]!r}{_hint(parts[2], READABLE_PROPS)}")
        elif full not in scope:
            self.err(e, f"undefined name {full!r}{_hint(full, scope)}")

    def _function(self, e: A.Call, scope, insts) -> None:
        name = A.expr_str(e.func)
        if name in FUNCTIONS:
            lo, hi = FUNCTIONS[name]
            if e.kwargs or len(e.args) < lo or (hi and len(e.args) > hi):
                self.err(e, f"{name}() takes {'at least ' if not hi else ''}"
                            f"{lo} positional argument(s)")
            for a in e.args:
                self.expr(a, scope, insts)
            return
        if name not in metrics.SIGNATURES:
            known = list(FUNCTIONS) + list(metrics.SIGNATURES)
            self.err(e, f"unknown function {name}(){_hint(name, known)}")
            return
        if insts is None:
            self.err(e, f"{name}() is a device metric: it can only be used "
                        f"in a device's check, require or solve")
            return
        sig = metrics.SIGNATURES[name]
        for k, v in e.kwargs:
            if name == "f_res" and k == "axis":
                if A.expr_str(v) not in ("theta", "x"):
                    self.err(e, f"f_res(axis = {A.expr_str(v)}): the axis is "
                                f"theta or x")
            else:
                self.err(e, f"{name}() has no argument {k!r}")
        if sig == metrics.INSTANCES:
            for a in e.args:
                if not isinstance(a, A.Name) or a.id not in insts:
                    self.err(e, f"{name}() takes instance names, got "
                                f"{A.expr_str(a)}"
                                f"{_hint(A.expr_str(a), insts)}")
            return
        need = 0 if name in metrics.OPTIONAL_ARGS else len(sig)
        if not need <= len(e.args) <= len(sig):
            self.err(e, f"{name}() takes {len(sig)} argument(s), "
                        f"got {len(e.args)}")
        for a in e.args:
            self.expr(a, scope, insts)

    # ---- component / primitive calls ------------------------------------
    def _signature(self, name: str):
        """[(parameter, words it may be spelt with, required)]"""
        if name in self.components:
            out = []
            for p in self.components[name].params:
                # a bareword default (dir = x) marks a word parameter
                word = isinstance(p.default, A.Name) \
                    and p.default.id not in CONSTANTS \
                    and p.default.id not in [q[0] for q in out]
                out.append((p.name, ("*",) if word else (),
                            p.default is None))
            return out
        return [(n, KIND_WORDS.get(k, ()), req) for n, k, req
                in SIGNATURES[name]]

    def call(self, c: A.Call, scope: Set[str]) -> None:
        """A component or primitive instantiation."""
        name = A.expr_str(c.func)
        if name not in self.components and not is_primitive(name):
            self.err(c, f"unknown component {name!r}"
                        f"{_hint(name, list(self.components) + list(SIGNATURES))}")
            return
        sig = self._signature(name)
        if len(c.args) > len(sig):
            self.err(c, f"{name}() takes at most {len(sig)} argument(s), "
                        f"got {len(c.args)}")
        params = {p[0]: p for p in sig}
        given = [(sig[i][0], a) for i, a in enumerate(c.args[:len(sig)])]
        for k, v in c.kwargs:
            if k not in params:
                self.err(v if getattr(v, "line", 0) else c,
                         f"{name}() has no parameter {k!r}{_hint(k, params)}")
                continue
            if k in [g[0] for g in given]:
                self.err(c, f"{name}(): {k!r} is given twice")
            given.append((k, v))
        for pname, _, required in sig:
            if required and pname not in [g[0] for g in given]:
                self.err(c, f"{name}() needs {pname!r}")
        for pname, v in given:
            words = params[pname][1]
            if words and isinstance(v, A.Name) and v.id not in scope:
                if words != ("*",) and v.id not in words:
                    self.err(v, f"{name}(): {pname} is one of "
                                f"{', '.join(words)}, got {v.id!r}")
            else:
                self.expr(v, scope)

    # ---- component ------------------------------------------------------
    def component(self, comp: A.Component) -> None:
        self.src, self.line = comp.src, comp.line
        scope: Set[str] = set()
        words = {n for n, w, _ in self._signature(comp.name) if w}
        for p in comp.params:
            if p.name in scope:
                self.err(p, f"{comp.name}: parameter {p.name!r} is declared "
                            f"twice")
            if p.name not in words:
                self.expr(p.default, scope)
            scope.add(p.name)
        for it in comp.items:
            self.line = it.line
            if not isinstance(it, COMPONENT_ITEMS):
                self.err(it, f"component {comp.name}: "
                             f"`{type(it).__name__.lower()}` belongs in a "
                             f"device and has no effect here")
            elif isinstance(it, A.Param):
                self.expr(it.default, scope)
                scope.add(it.name)
            elif isinstance(it, A.Derive):
                self.expr(it.expr, scope)
                scope.add(it.target)
            elif isinstance(it, A.Check):
                self._check_item(it, scope, None)
            elif isinstance(it, A.Geometry):
                self._geometry(it.body, scope)

    def _geometry(self, body, scope: Set[str]) -> None:
        for g in body:
            self.line = g.line or self.line
            if isinstance(g, A.Repeat):
                self.expr(g.rng.lo, scope)
                self.expr(g.rng.hi, scope)
                self._geometry(g.body, scope | {g.var})
                continue
            self.call(g.call, scope)
            if g.placement is not None:
                self._placement(g.placement, scope)

    def _placement(self, p: A.Placement, scope: Set[str]) -> None:
        if p.kind != "at_xy":
            self.err(p, f"`at {p.port}` places nothing: give coordinates, "
                        f"at (x, y), or attach (port -> target.side)")
            return
        self.expr(p.x, scope)
        self.expr(p.y, scope)

    def _check_item(self, it: A.Check, scope, insts) -> None:
        self.expr(it.expr, scope, insts)
        if it.mode == "within":
            self.expr(it.tail, scope, insts)
            if not (isinstance(it.expr, A.Binary) and it.expr.op == "=="):
                self.err(it, "`within` needs an equation: "
                             "check a == b within tol")

    # ---- device ---------------------------------------------------------
    def device(self, dev: A.Device) -> None:
        self.src, self.line = "", dev.line
        scope: Set[str] = set()
        insts: Dict[str, A.Inst] = {}
        nets: Set[str] = set()
        late = []                  # items that see the whole device
        for it in dev.items:
            self.line = it.line
            if not isinstance(it, DEVICE_ITEMS):
                self.err(it, f"device {dev.name}: "
                             f"`{type(it).__name__.lower()}` belongs in a "
                             f"component and has no effect here")
            elif isinstance(it, A.Param):
                if it.name in scope:
                    self.err(it, f"param {it.name!r} is declared twice")
                if it.default is None:
                    self.err(it, f"param {it.name!r} has no value")
                self.expr(it.default, scope)
                scope.add(it.name)
        for it in dev.items:
            self.line = it.line
            if isinstance(it, A.Derive):
                self.expr(it.expr, scope)
                scope.add(it.target)
            elif isinstance(it, A.Inst):
                if it.name in insts:
                    self.err(it, f"inst {it.name!r} is declared twice")
                self._inst(it, scope, insts)
                insts[it.name] = it
            else:
                late.append(it)
        for it in late:
            self.line = it.line
            if isinstance(it, A.Net):
                if it.name in nets:
                    self.err(it, f"net {it.name!r} is declared twice")
                self._refs(it, it.expr, insts, ())
                nets.add(it.name)
        for it in late:
            self.line = it.line
            if isinstance(it, A.Isolate):
                self._refs(it, it.a, insts, nets)
                self._refs(it, it.b, insts, nets)
            elif isinstance(it, A.Constraint):
                self._constraint(it, insts)
            elif isinstance(it, A.Check):
                self._check_item(it, scope, insts)
            elif isinstance(it, A.Require):
                self.expr(it.expr, scope, insts)
            elif isinstance(it, A.Solve):
                self._solve_target(it, insts)
                self.expr(it.expr, scope, insts)
                self.expr(it.within, scope, insts)

    def _inst(self, it: A.Inst, scope, insts) -> None:
        c = it.call
        if A.expr_str(c.func) == "array":
            if len(c.args) != 1:
                self.err(it, "array() takes one component, "
                             "array(comp(...), count = n, place = corners(M))")
            for a in c.args[:1]:
                self.call(a if isinstance(a, A.Call) else A.Call(a, [], []),
                          scope)
            for k, v in c.kwargs:
                if k == "count":
                    self.expr(v, scope)
                elif k == "place":
                    ok = isinstance(v, A.Call) and len(v.args) == 1 \
                        and A.expr_str(v.func) == "corners"
                    if not ok:
                        self.err(it, f"place = {A.expr_str(v)}: only "
                                     f"corners(<inst>) is supported")
                    else:
                        self._earlier(it, A.expr_str(v.args[0]), insts)
                else:
                    self.err(it, f"array() has no parameter {k!r}"
                                 f"{_hint(k, ('count', 'place'))}")
        else:
            self.call(c, scope)
        if it.placement is not None:
            self._placement(it.placement, scope)
        for port, target in it.attach or ():
            self._port(it, it, port)
            tgt = target.obj if isinstance(target, A.Member) else target
            self._earlier(it, A.expr_str(tgt), insts)
            if isinstance(target, A.Member) and target.attr not in SIDES:
                self.err(it, f"attach: {A.expr_str(target)} is not a side "
                             f"(sides: {', '.join(SIDES)})")

    def _earlier(self, node, name: str, insts) -> None:
        if name not in insts:
            self.err(node, f"no instance {name!r} is declared above this "
                           f"line{_hint(name, insts)}")

    def _component_of(self, inst: A.Inst) -> str:
        c = inst.call
        if A.expr_str(c.func) == "array" and c.args:
            c = c.args[0]
        return A.expr_str(c.func if isinstance(c, A.Call) else c)

    def _port(self, node, inst: A.Inst, port: str) -> None:
        name = self._component_of(inst)
        if name in self.components:
            ports = [n for p in self.components[name].items
                     if isinstance(p, A.Port) for n in p.names]
        else:
            ports = list(PORTS.get(name, ()))
        if ports and port not in ports and port not in ANCHOR_PORTS:
            self.err(node, f"{inst.name} ({name}) has no port {port!r}"
                           f"{_hint(port, ports)}")

    def _refs(self, node, e, insts, nets) -> None:
        if isinstance(e, A.Binary) and e.op == "|":
            self._refs(node, e.left, insts, nets)
            self._refs(node, e.right, insts, nets)
        elif isinstance(e, A.Name):
            if e.id not in insts and e.id not in nets:
                self.err(node, f"no instance {e.id!r}"
                               f"{_hint(e.id, list(insts) + list(nets))}")
        elif isinstance(e, A.Member) and isinstance(e.obj, A.Name):
            if e.obj.id not in insts:
                self.err(node, f"no instance {e.obj.id!r}"
                               f"{_hint(e.obj.id, insts)}")
            else:
                self._port(node, insts[e.obj.id], e.attr)
        else:
            self.err(node, f"expected an instance or a port, got "
                           f"{A.expr_str(e)}")

    def _constraint(self, it: A.Constraint, insts) -> None:
        name = A.expr_str(it.call.func)
        if name not in CONSTRAINTS:
            self.err(it, f"unknown constraint {name}()"
                         f"{_hint(name, CONSTRAINTS)}")
            return
        if it.call.kwargs or not it.call.args:
            self.err(it, f"constraint {name}() takes instances or ports")
        for a in it.call.args:
            self._refs(it, a, insts, ())

    def _solve_target(self, it: A.Solve, insts) -> None:
        iname, _, pname = it.target.partition(".")
        if iname not in insts:
            self.err(it, f"solve {it.target}: no instance {iname!r}"
                         f"{_hint(iname, insts)}")
            return
        comp = self.components.get(self._component_of(insts[iname]))
        if comp is None:
            self.err(it, f"solve {it.target}: only a component's parameter "
                         f"can be solved for, and {iname} is a primitive")
        elif pname not in [p.name for p in comp.params]:
            self.err(it, f"solve {it.target}: {comp.name} has no parameter "
                         f"{pname!r}{_hint(pname, [p.name for p in comp.params])}")
