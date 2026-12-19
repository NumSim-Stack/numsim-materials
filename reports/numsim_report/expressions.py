"""Expressions of a report document and the checks built from them."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .data import CaseData


class Expressions:
    """Evaluates the document's expressions: strings are Python over numpy (`np`), the parameters,
    the derived values and, given a case, its columns; numbers pass through.

    Documents are trusted input: `np` alone gives an expression access to the file system."""

    BUILTINS = {"abs": abs, "max": max, "min": min}

    def __init__(self, spec: dict, cases: dict[str, CaseData]):
        self.spec = spec
        self.cases = cases
        self.scope = {"np": np, **spec.get("parameters", {})}
        pending = dict(spec.get("derived", {}))
        while pending:  # derived values may use each other in any key order
            resolved = {}
            for name, expr in pending.items():
                try:
                    resolved[name] = self(expr)
                except NameError:
                    continue
            if not resolved:
                raise NameError("derived values cannot be resolved: " + ", ".join(pending))
            self.scope.update(resolved)
            pending = {k: v for k, v in pending.items() if k not in resolved}

    def __call__(self, expr, case: str | None = None):
        if not isinstance(expr, str):
            return expr
        scope = self.scope if case is None else {**self.scope, **self.cases[case].columns}
        return eval(expr, {"__builtins__": self.BUILTINS}, scope)

    def case_names(self, item: dict) -> list[str]:
        """Cases an item applies to: "case", "cases" (a list or "*"), default all; missing ones dropped."""
        names = item.get("cases", [item["case"]] if "case" in item else "*")
        if names == "*":
            names = [c["name"] for c in self.spec["cases"]]
        return [n for n in names if n in self.cases]


@dataclass
class CheckResult:
    name: str
    case: str
    error: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return self.error <= self.tolerance


def check_samples(expr: Expressions, check: dict, case: str):
    """Use the same samples and normalization for the verdict and the error plot."""
    step = expr.cases[case].columns["step"]
    kind = check.get("kind", "difference")
    if kind == "reference_stress":
        mask = step == 0
    elif kind == "directional_stability":
        mask = step >= 0
    else:
        mask = step > 0
    if "where" in check:
        mask &= np.broadcast_to(np.asarray(expr(check["where"], case), bool), step.shape)
    full_value = np.broadcast_to(np.asarray(expr(check["value"], case), float), step.shape)
    value = full_value[mask]
    reference = check.get("minimum", 0) if kind == "directional_stability" else check.get("expected", 0)
    expected = np.broadcast_to(np.asarray(expr(reference, case), float), step.shape)[mask]
    if kind == "volumetric_response":
        # The previous state is the lower bound. Require a complete path and an overall rise.
        expected = np.r_[np.nan, full_value[:-1]][mask] if step.size else value
        errors = np.maximum(0.0, expected - value)
        if (step.size < 2 or not np.array_equal(step, np.arange(step.size)) or
                not np.isfinite(full_value).all() or full_value[-1] <= full_value[0]):
            errors.fill(math.inf)
    elif kind == "directional_stability":
        errors = np.where(np.isfinite(value) & np.isfinite(expected), np.maximum(0.0, expected - value), math.inf)
    else:
        errors = np.abs(value - expected)
    if check.get("relative", False):
        errors /= max(float(np.max(np.abs(expected), initial=0.0)), 1e-300)
    return mask, value, expected, errors


def evaluate_checks(expr: Expressions) -> list[CheckResult]:
    """Per check and case: max |value − expected| over the loaded steps, relative to max |expected| if asked."""
    results = []
    for check in expr.spec.get("checks", []):
        for case in expr.case_names(check):
            _, _, _, errors = check_samples(expr, check, case)
            error = (float(np.max(errors, initial=0.0)) if check.get("kind", "difference") == "difference"
                     else float(np.max(errors)) if errors.size else math.inf)
            results.append(CheckResult(check["name"], case, error if np.isfinite(error) else math.inf,
                                       float(check["tolerance"])))
    return results


CHECK_KEYS = {"kind", "minimum", "name", "case", "cases", "value", "expected", "tolerance", "relative", "where", "plot"}
CHECK_PLOT_KEYS = {"x", "y", "xlabel", "ylabel"}
FIGURE_KEYS = {"title", "text", "columns", "panels"}
PANEL_KEYS = {"title", "kind", "case", "cases", "x", "y", "reference", "logy", "xlabel", "ylabel"}
CURVE_KEYS = {"expr", "label"}
REFERENCE_KEYS = {"x", "y", "label"}


def _require_known(item, known: set[str], where: str) -> None:
    unknown = sorted(set(item) - known) if isinstance(item, dict) else []
    if unknown:
        raise ValueError(f"{where}: unknown key '{unknown[0]}' (one of {', '.join(sorted(known))})")


def _items(obj: dict, key: str, where: str = ""):
    path = f"{where}.{key}" if where else key
    items = obj.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f"{path}: expected an array")
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"{path}[{i}]: expected an object")
        yield f"{path}[{i}]", item


def _selectors(item: dict, where: str, declared: set[str]) -> None:
    if "case" in item and "cases" in item:
        raise ValueError(f"{where}: use either case or cases")
    names = [item["case"]] if "case" in item else item.get("cases", "*")
    if names == "*":
        return
    if not isinstance(names, list) or not names:
        raise ValueError(f"{where}: cases must be a non-empty list or '*'")
    for name in names:
        if not isinstance(name, str) or name not in declared:
            raise ValueError(f"{where}: unknown case {name!r}")


def check_keys(spec: dict) -> None:
    """Check selectors against declared cases, including those without a recorded step."""
    declared = {c["name"] for c in spec.get("cases", [])}
    for path, check in _items(spec, "checks"):
        where = path + (f" '{check['name']}'" if "name" in check else "")
        _require_known(check, CHECK_KEYS, where)
        _selectors(check, where, declared)
        kind = check.get("kind", "difference")
        if kind not in {"difference", "reference_stress", "volumetric_response", "directional_stability"}:
            raise ValueError(f"{where}: unknown check kind {kind!r}")
        if kind != "difference" and ("relative" in check or "where" in check):
            raise ValueError(f"{where}: physical checks use absolute values at all applicable steps")
        if "minimum" in check and kind != "directional_stability":
            raise ValueError(f"{where}: minimum requires directional_stability")
        if "expected" in check and kind in {"directional_stability", "volumetric_response"}:
            raise ValueError(f"{where}: expected is not used for {kind}")
        if isinstance(check.get("plot"), dict):
            _require_known(check["plot"], CHECK_PLOT_KEYS, where + ".plot")
    for path, figure in _items(spec, "figures"):
        _require_known(figure, FIGURE_KEYS, path)
        for where, panel in _items(figure, "panels", path):
            _require_known(panel, PANEL_KEYS, where)
            _selectors(panel, where, declared)
            ys = panel.get("y", [])
            for k, y in enumerate(ys if isinstance(ys, list) else [ys]):
                _require_known(y, CURVE_KEYS, f"{where}.y[{k}]")
            for ref_path, ref in _items(panel, "reference", where):
                _require_known(ref, REFERENCE_KEYS, ref_path)
