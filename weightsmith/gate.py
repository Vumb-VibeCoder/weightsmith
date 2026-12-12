"""Eval gate: keep a weight change only if the target improves and nothing else regresses."""


def gate(eval_fn, before, after, max_regress=0.0):
    """eval_fn(params) -> dict(target=float, general=float). Returns (accepted, report)."""
    b, a = eval_fn(before), eval_fn(after)
    ok = a["target"] > b["target"] and a["general"] >= b["general"] - max_regress
    return ok, {"before": b, "after": a, "accepted": ok}
