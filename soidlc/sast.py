"""Abstract syntax tree node definitions for SOIDL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


class Node:
    """Base of every AST node; the parser stamps where it was written."""
    line = 0            # 1-based source line, 0 = unknown
    src = ""            # imported file's name, "" = the file being compiled


# ---- expressions ----------------------------------------------------------
@dataclass
class Import(Node):            # import "flexures.soidl";
    path: str


@dataclass
class Num(Node):
    value: float
    unit: Optional[str] = None


@dataclass
class Str(Node):
    value: str


@dataclass
class Name(Node):
    id: str


@dataclass
class Member(Node):        # a.b.c
    obj: "Expr"
    attr: str


@dataclass
class Call(Node):
    func: "Expr"
    args: List["Expr"]
    kwargs: List[Tuple[str, "Expr"]] = field(default_factory=list)


@dataclass
class Unary(Node):
    op: str
    operand: "Expr"


@dataclass
class Binary(Node):
    op: str
    left: "Expr"
    right: "Expr"


@dataclass
class Range(Node):
    lo: "Expr"
    hi: "Expr"


@dataclass
class Hole(Node):          # the '?' placeholder used by solve
    pass


Expr = object


# ---- statements / items ---------------------------------------------------
@dataclass
class LayerDef(Node):
    name: str
    props: List[Tuple[str, "Expr"]]


@dataclass
class MaskDef(Node):
    name: str
    action: "Expr"


@dataclass
class RuleDef(Node):
    name: str
    value: object       # Expr or nested list of rules
    within: Optional["Expr"] = None     # a recipe value's tolerance
    arg: Optional["Expr"] = None        # cd_bias(3 um) = ...: the gap


@dataclass
class Recipe(Node):         # recipe SOID { ... }: how a mask's etch is run
    name: str
    values: List[RuleDef]


@dataclass
class Process(Node):
    name: str
    layers: List[LayerDef]
    masks: List[MaskDef]
    rules: List[RuleDef]
    recipes: List[Recipe] = field(default_factory=list)


@dataclass
class Port(Node):
    domain: str         # mech | elec
    names: List[str]


@dataclass
class Param(Node):
    name: str
    default: Optional["Expr"]


@dataclass
class Derive(Node):
    target: str
    op: str             # '=' or '>=' (contract)
    expr: "Expr"


@dataclass
class Placement(Node):
    kind: str           # 'at_xy' | 'at_port'
    x: Optional["Expr"] = None
    y: Optional["Expr"] = None
    port: Optional[str] = None


@dataclass
class GeomCall(Node):         # a primitive or component call inside geometry{}
    call: Call
    placement: Optional[Placement] = None


@dataclass
class Repeat(Node):
    var: str
    rng: Range
    body: List[object]  # list of GeomCall | Repeat


@dataclass
class Geometry(Node):
    body: List[object]


@dataclass
class Inst(Node):
    name: str
    call: Call
    placement: Optional[Placement] = None
    attach: Optional[List[Tuple[str, "Expr"]]] = None   # (port -> target)


@dataclass
class Net(Node):
    name: str
    expr: "Expr"


@dataclass
class Isolate(Node):
    a: "Expr"
    b: "Expr"
    by: str


@dataclass
class Constraint(Node):
    call: Call


@dataclass
class Check(Node):
    expr: "Expr"
    mode: Optional[str] = None   # within | warn | report
    tail: object = None


@dataclass
class Require(Node):
    """A hard design requirement, enforced by the closure stage."""
    expr: "Expr"


@dataclass
class Solve(Node):
    target: str
    expr: "Expr"
    within: Optional["Expr"] = None


@dataclass
class Component(Node):
    name: str
    params: List[Param]
    items: List[object]


@dataclass
class Device(Node):
    name: str
    items: List[object]


@dataclass
class File(Node):
    decls: List[object]


def expr_str(e) -> str:
    """An expression as source text, for reports and error messages."""
    if isinstance(e, Binary):
        return f"{expr_str(e.left)} {e.op} {expr_str(e.right)}"
    if isinstance(e, Unary):
        return f"{e.op}{expr_str(e.operand)}"
    if isinstance(e, Call):
        args = [expr_str(a) for a in e.args]
        args += [f"{k} = {expr_str(v)}" for k, v in e.kwargs]
        return f"{expr_str(e.func)}({', '.join(args)})"
    if isinstance(e, Member):
        return f"{expr_str(e.obj)}.{e.attr}"
    if isinstance(e, Name):
        return e.id
    if isinstance(e, Num):
        return f"{e.value:g}{' ' + e.unit if e.unit else ''}"
    return "?"
