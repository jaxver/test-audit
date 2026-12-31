"""PIE/RIPR Python schemata helpers: single-pass paired evaluation and structural digests."""
from __future__ import annotations

import ast
import inspect
import math
import operator
import re
import types
from collections.abc import Callable
from typing import Any

UNSERIALIZABLE = "__unserializable__"
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]+")

_OP_STRINGS: dict[str, Callable[[Any, Any], Any]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}


def _resolve_op(op: Any) -> Callable[[Any, Any], Any]:
    if callable(op):
        return op
    if isinstance(op, str) and op in _OP_STRINGS:
        return _OP_STRINGS[op]
    raise TypeError(f"comparison operator must be callable or known string, got {op!r}")


def _safe_different(a: Any, b: Any) -> bool:
    """Strict-type + NaN-safe difference test; ambiguous array truth is conservatively unequal."""
    try:
        if type(a) is not type(b):
            return True
        if isinstance(a, float) and math.isnan(a) and math.isnan(b):
            return False
        try:
            neq = a != b
        except (ValueError, TypeError):
            return True
        if isinstance(neq, bool):
            return neq
        try:
            return bool(neq)
        except (ValueError, TypeError):
            return True
    except (ValueError, TypeError):
        return True


def ta_cmp(
    site_id: Any,
    lhs: Any,
    rhs: Any,
    orig_op: Any,
    mut_op: Any,
    infected_set: set[Any],
    active_slot: Any = -1,
) -> Any:
    """Evaluate both comparison operators on already-evaluated operands exactly once."""
    orig_fn = _resolve_op(orig_op)
    mut_fn = _resolve_op(mut_op)
    orig = orig_fn(lhs, rhs)
    try:
        mut = mut_fn(lhs, rhs)
    except (TypeError, ValueError):
        if active_slot == site_id:
            raise
        return orig
    if _safe_different(orig, mut):
        infected_set.add(site_id)
    return orig if active_slot != site_id else mut


def ta_ret(
    site_id: Any,
    expr_val: Any,
    const_val: Any,
    infected_set: set[Any],
    active_slot: Any = -1,
) -> Any:
    """Return original expression value unless this site's return-constant mutant is active."""
    if _safe_different(expr_val, const_val):
        infected_set.add(site_id)
    return expr_val if active_slot != site_id else const_val


def ta_neg(
    site_id: Any,
    value: Any,
    infected_set: set[Any],
    active_slot: Any = -1,
) -> Any:
    """Evaluate a condition once, mark infected (bool(v) != not bool(v)), invert when active."""
    infected_set.add(site_id)
    return (not bool(value)) if active_slot == site_id else value


def _digest_value(val: Any, depth: int, seen: set[int]) -> str:
    if depth > 8:
        raise ValueError("depth")
    if val is None:
        return "none"
    if type(val) is bool:
        return f"bool:{val}"
    if type(val) is int:
        return f"int:{val}"
    if type(val) is float:
        if math.isnan(val):
            return "float:nan"
        if math.isinf(val):
            return "float:inf" if val > 0 else "float:-inf"
        return f"float:{val!r}"
    if type(val) is complex:
        return f"complex:{val!r}"
    if type(val) is str:
        return f"str:{val!r}"
    if type(val) is bytes:
        return f"bytes:{val.hex()}"
    if type(val) in (list, tuple):
        if len(val) > 10000:
            raise ValueError("too large")
        oid = id(val)
        if oid in seen:
            raise ValueError("cycle")
        seen.add(oid)
        try:
            tag = "list" if type(val) is list else "tuple"
            inner = ",".join(_digest_value(x, depth + 1, seen) for x in val)
            return f"{tag}:[{inner}]"
        finally:
            seen.discard(oid)
    if type(val) in (set, frozenset):
        if len(val) > 10000:
            raise ValueError("too large")
        oid = id(val)
        if oid in seen:
            raise ValueError("cycle")
        seen.add(oid)
        try:
            tag = "set" if type(val) is set else "frozenset"
            inner = ",".join(sorted(_digest_value(x, depth + 1, seen) for x in val))
            return f"{tag}:{{{inner}}}"
        finally:
            seen.discard(oid)
    if type(val) is dict:
        if len(val) > 10000:
            raise ValueError("too large")
        oid = id(val)
        if oid in seen:
            raise ValueError("cycle")
        seen.add(oid)
        try:
            items = []
            for k, v in val.items():
                items.append(
                    _digest_value(k, depth + 1, seen) + "=>" + _digest_value(v, depth + 1, seen)
                )
            items.sort()
            return "dict:{" + ",".join(items) + "}"
        finally:
            seen.discard(oid)
    if isinstance(val, BaseException):
        cls = type(val)
        return f"exc:{cls.__module__}.{cls.__qualname__}"
    if isinstance(val, type):
        return f"type:{val.__module__}.{val.__qualname__}"
    unsafe_types = (
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
        types.BuiltinMethodType,
        types.ModuleType,
        types.CodeType,
        types.FrameType,
        types.TracebackType,
        types.GeneratorType,
        types.CoroutineType,
        types.AsyncGeneratorType,
    )
    if isinstance(val, unsafe_types):
        raise ValueError("unsafe type")
    mod = type(val).__module__
    if mod in ("_thread", "threading", "io", "socket", "selectors", "asyncio"):
        raise ValueError("unsafe module")
    if hasattr(val, "__next__") and not isinstance(val, (str, bytes, list, tuple, dict, set, frozenset)):
        raise ValueError("iterator")
    if type(val).__repr__ is object.__repr__:
        raise ValueError("default object repr")
    try:
        rep = repr(val)
    except Exception as exc:  # noqa: BLE001 - non-deterministic object
        raise ValueError("unreprable") from exc
    if not isinstance(rep, str):
        raise ValueError("bad repr")
    return "repr:" + _ADDR_RE.sub("", rep)


def structural_digest(val: Any) -> str:
    """Deterministic structural summary for SUT return values / exception types."""
    try:
        digest = _digest_value(val, 0, set())
    except Exception:  # noqa: BLE001 - any failure means unknown propagation
        return UNSERIALIZABLE
    return digest


def classify_ripr_stage(
    *,
    reached: bool,
    infected: bool | None,
    base_digest: str | None,
    mut_digest: str | None,
) -> str:
    if not reached:
        return "not_reached"
    if infected is False:
        return "non_infected"
    if infected is True:
        known = (
            base_digest is not None
            and mut_digest is not None
            and base_digest != UNSERIALIZABLE
            and mut_digest != UNSERIALIZABLE
        )
        if known:
            return "non_propagated" if base_digest == mut_digest else "unrevealed_oracle"
    return "unknown"


_PURE_NODE_TYPES = (
    ast.Module,
    ast.Expression,
    ast.Expr,
    ast.Name,
    ast.Constant,
    ast.Subscript,
    ast.Slice,
    ast.UnaryOp,
    ast.BinOp,
    ast.BoolOp,
    ast.Compare,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
    ast.Load,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Invert,
    ast.UAdd,
    ast.USub,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.MatMult,
    ast.LShift,
    ast.RShift,
    ast.BitOr,
    ast.BitXor,
    ast.BitAnd,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Is,
    ast.IsNot,
    ast.In,
    ast.NotIn,
)
_SHORT_CIRCUIT_UNSAFE = (ast.Subscript, ast.Div, ast.FloorDiv, ast.Mod)


def _short_circuit_rhs_safe(node: ast.AST) -> bool:
    return not any(isinstance(child, _SHORT_CIRCUIT_UNSAFE) for child in ast.walk(node))


def is_pure_expr(node: ast.AST) -> bool:
    """Conservative syntactic purity check for paired-evaluation operands."""
    if not isinstance(node, ast.AST):
        return False
    for child in ast.walk(node):
        if not isinstance(child, _PURE_NODE_TYPES):
            return False
    return True


def _mutated_constant(node: ast.AST) -> ast.AST:
    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool):
            return ast.Constant(value=not val)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return ast.Constant(value=0 if val != 0 else 1)
        if isinstance(val, str):
            return ast.Constant(value="" if val else "__mutated__")
        if val is None:
            return ast.Constant(value=0)
        return ast.Constant(value=None)
    return ast.Constant(value=None)


def _call_name(name: str, args: list[ast.expr]) -> ast.Call:
    return ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[])


def _inject_globals(active_slot: Any, infected: set[Any], reached: set[Any]) -> dict[str, Any]:
    def bool_and(a: Any, b: Any) -> Any:
        return a and b

    def bool_or(a: Any, b: Any) -> Any:
        return a or b

    return {
        "__name__": "ripr_sut",
        "__file__": "<ripr_sut>",
        "_ripr_active": active_slot,
        "_ripr_infected": infected,
        "_ripr_reached": reached,
        "_ripr_operator": operator,
        "_ta_cmp": ta_cmp,
        "_ta_ret": ta_ret,
        "_ta_neg": ta_neg,
        "_ripr_bool_and": bool_and,
        "_ripr_bool_or": bool_or,
    }


def _mark_reached(site_id: Any, expr: ast.expr) -> ast.expr:
    add_call = ast.Call(
        func=ast.Attribute(
            value=ast.Name(id="_ripr_reached", ctx=ast.Load()),
            attr="add",
            ctx=ast.Load(),
        ),
        args=[ast.Constant(value=site_id)],
        keywords=[],
    )
    return ast.BoolOp(op=ast.Or(), values=[add_call, expr])


def _instrument_for_site(
    sut_src: str,
    site_info: dict[str, Any],
) -> tuple[str | None, Any, int | None]:
    try:
        tree = ast.parse(sut_src)
    except SyntaxError:
        return None, None, None
    op = str(site_info.get("op") or "")
    want_line = site_info.get("line")
    if want_line is not None:
        try:
            want_line = int(want_line)
        except (TypeError, ValueError):
            want_line = None
    site_id = site_info.get("site_id")
    if site_id is None:
        site_id = want_line if want_line is not None else 0

    if op == "relational-flip":
        targets = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare) and len(node.ops) == 1:
                if want_line is None or getattr(node, "lineno", None) == want_line:
                    targets.append(node)
        if not targets:
            return None, None, None
        target = targets[0]
        cmp_op = type(target.ops[0])
        pairs = {
            ast.Lt: ("lt", "le"),
            ast.LtE: ("le", "lt"),
            ast.Gt: ("gt", "ge"),
            ast.GtE: ("ge", "gt"),
        }
        if cmp_op not in pairs:
            return None, None, None
        orig_name, mut_name = pairs[cmp_op]
        orig_op = ast.Attribute(
            value=ast.Name(id="_ripr_operator", ctx=ast.Load()),
            attr=orig_name,
            ctx=ast.Load(),
        )
        mut_op = ast.Attribute(
            value=ast.Name(id="_ripr_operator", ctx=ast.Load()),
            attr=mut_name,
            ctx=ast.Load(),
        )
        replacement = _call_name(
            "_ta_cmp",
            [
                ast.Constant(value=site_id),
                target.left,
                target.comparators[0],
                orig_op,
                mut_op,
                ast.Name(id="_ripr_infected", ctx=ast.Load()),
                ast.Name(id="_ripr_active", ctx=ast.Load()),
            ],
        )
        wrapped = _mark_reached(site_id, replacement)
        _replace_expr(tree, target, wrapped)
    elif op == "boolean-flip":
        targets = []
        for node in ast.walk(tree):
            if isinstance(node, ast.BoolOp) and len(node.values) == 2:
                if want_line is None or getattr(node, "lineno", None) == want_line:
                    targets.append(node)
        if not targets:
            return None, None, None
        target = targets[0]
        if not all(is_pure_expr(v) for v in target.values) or not _short_circuit_rhs_safe(target.values[1]):
            return None, None, None
        first, second = "and", "or"
        if isinstance(target.op, ast.Or):
            first, second = "or", "and"
        replacement = _call_name(
            "_ta_cmp",
            [
                ast.Constant(value=site_id),
                target.values[0],
                target.values[1],
                ast.Name(id=f"_ripr_bool_{first}", ctx=ast.Load()),
                ast.Name(id=f"_ripr_bool_{second}", ctx=ast.Load()),
                ast.Name(id="_ripr_infected", ctx=ast.Load()),
                ast.Name(id="_ripr_active", ctx=ast.Load()),
            ],
        )
        wrapped = _mark_reached(site_id, replacement)
        _replace_expr(tree, target, wrapped)
    elif op == "return-constant":
        targets = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Return) and node.value is not None:
                if want_line is None or getattr(node, "lineno", None) == want_line:
                    targets.append(node)
        if not targets:
            return None, None, None
        target = targets[0]
        mut_const = _mutated_constant(target.value)
        replacement = _call_name(
            "_ta_ret",
            [
                ast.Constant(value=site_id),
                target.value,
                mut_const,
                ast.Name(id="_ripr_infected", ctx=ast.Load()),
                ast.Name(id="_ripr_active", ctx=ast.Load()),
            ],
        )
        target.value = _mark_reached(site_id, replacement)
    elif op == "negate-condition":
        targets = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.IfExp)):
                if want_line is None or getattr(node, "lineno", None) == want_line:
                    targets.append(node)
        if not targets:
            return None, None, None
        target = targets[0]
        replacement = _call_name(
            "_ta_neg",
            [
                ast.Constant(value=site_id),
                target.test,
                ast.Name(id="_ripr_infected", ctx=ast.Load()),
                ast.Name(id="_ripr_active", ctx=ast.Load()),
            ],
        )
        target.test = _mark_reached(site_id, replacement)
    else:
        return None, None, None

    ast.fix_missing_locations(tree)
    return ast.unparse(tree), site_id, (want_line if want_line is not None else None)


def _replace_expr(tree: ast.AST, old: ast.AST, new: ast.AST) -> None:
    for parent in ast.walk(tree):
        for field, value in ast.iter_fields(parent):
            if value is old:
                setattr(parent, field, new)
                return
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if item is old:
                        value[i] = new
                        return


def _run_factory(factory: Callable[..., Any], module: types.ModuleType) -> Any:
    try:
        sig = inspect.signature(factory)
        positional = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [p for p in positional if p.default is inspect.Parameter.empty]
        nparams = len(positional)
    except (TypeError, ValueError):
        positional = []
        required = []
        nparams = 0
    produced = None
    if nparams >= 1 or len(required) >= 1:
        candidates: list[Any] = [module, module.__dict__]
        sut_objs = [
            v for k, v in vars(module).items()
            if not k.startswith("_")
            and (isinstance(v, types.FunctionType) or (isinstance(v, type) and getattr(v, "__module__", None) == "ripr_sut"))
        ]
        if len(sut_objs) == 1:
            candidates.append(sut_objs[0])
        last_exc: TypeError | None = None
        succeeded = False
        for candidate in candidates:
            try:
                produced = factory(candidate)
                succeeded = True
                break
            except TypeError as exc:
                tb = exc.__traceback__
                entered_sut = False
                while tb is not None:
                    if tb.tb_frame.f_code.co_filename == "<ripr_sut>":
                        entered_sut = True
                        break
                    tb = tb.tb_next
                if entered_sut:
                    raise
                last_exc = exc
                continue
        if not succeeded and last_exc is not None:
            raise last_exc
    else:
        produced = factory()
    if callable(produced) and not isinstance(produced, types.ModuleType):
        return produced()
    return produced


def _execute_probe(
    instrumented_src: str,
    site_id: Any,
    active_slot: Any,
    factory: Callable[..., Any],
) -> tuple[bool, set[Any], str, bool]:
    infected: set[Any] = set()
    reached: set[Any] = set()
    g = _inject_globals(active_slot, infected, reached)
    module = types.ModuleType("ripr_sut")
    try:
        exec(compile(instrumented_src, "<ripr_sut>", "exec"), g)  # noqa: S102 - probe-only source
        module.__dict__.update(g)
        try:
            result = _run_factory(factory, module)
            digest = structural_digest(result)
        except Exception as exc:  # noqa: BLE001 - digest exception type
            digest = structural_digest(exc)
        return site_id in reached, infected, digest, True
    except Exception as exc:  # noqa: BLE001 - instrumentation failure
        return site_id in reached, infected, structural_digest(exc), False


def probe_python_ripr(
    sut_src: str,
    test_fn_factory: Callable[..., Any],
    site_info: dict[str, Any],
) -> dict[str, Any]:
    """Run paired baseline/mutant evaluation for one Python mutation site."""
    instrumented, site_id, _line = _instrument_for_site(sut_src, site_info or {})
    if instrumented is None or site_id is None:
        return {"ripr_stage": "unknown", "infected": None, "ret_delta": None}

    reached, infected_base, base_digest, ok_base = _execute_probe(
        instrumented, site_id, -1, test_fn_factory
    )
    _reached_mut, infected_mut, mut_digest, ok_mut = _execute_probe(
        instrumented, site_id, site_id, test_fn_factory
    )
    if not ok_base or not ok_mut:
        return {"ripr_stage": "unknown", "infected": None, "ret_delta": None}
    infected_set = infected_base | infected_mut
    infected_flag = (site_id in infected_set) if reached else None
    stage = classify_ripr_stage(
        reached=reached,
        infected=infected_flag,
        base_digest=base_digest,
        mut_digest=mut_digest,
    )
    ret_delta = None
    if (
        base_digest != UNSERIALIZABLE
        and mut_digest != UNSERIALIZABLE
        and base_digest != mut_digest
    ):
        ret_delta = f"{base_digest} -> {mut_digest}"
    return {"ripr_stage": stage, "infected": infected_flag, "ret_delta": ret_delta}
