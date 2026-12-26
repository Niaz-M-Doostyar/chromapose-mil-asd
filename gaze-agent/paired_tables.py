"""Post hoc comparisons within the same WikiSQL tables. No model calls or fitting."""
from pathlib import Path
import numpy as np
import pandas as pd

METHODS = ("linear", "large", "field")
SEED = 20261226


def compare(data):
    """Use all matched tables for the main difference, then stratify by isolated success."""
    key = ["block", "direction", "frame"]
    frame = data.sort_values(key).reset_index(drop=True)
    expected = pd.MultiIndex.from_product(
        [sorted(frame.block.unique()), [0, 1], ["alone", "first", "last"]], names=key)
    if frame.empty or not frame.set_index(key).index.equals(expected):
        raise ValueError("Each table needs both directions and all three frames exactly once")
    if frame[key + ["gold", "row", "other", "other_row", *METHODS]].isna().any().any():
        raise ValueError("Incomplete paired data")
    if not frame.groupby(["block", "direction"])[["gold", "row", "other", "other_row"]].nunique().eq(1).all().all():
        raise ValueError("The target changed between frames")
    one = frame[frame.frame.eq("alone")]
    if one.row.duplicated().any() or one.gold.eq(one.other).any():
        raise ValueError("The two questions need distinct rows and distinct operations")
    for a, b in [("row", "other_row"), ("gold", "other")]:
        if not np.array_equal(one[a].to_numpy().reshape(-1, 2)[:, ::-1].ravel(), one[b]):
            raise ValueError("The two directions are not paired")
    if not frame.field.eq(frame.groupby(["block", "direction"]).linear.transform("first")).all():
        raise ValueError("Field control differs from the isolated prediction")

    score = frame[list(METHODS)].eq(frame.gold, axis=0)
    isolated = frame.frame.eq("alone")
    both = score[isolated].groupby(frame.block).all()
    counts = score[~isolated].groupby(frame.block).sum()
    shared = both.linear & both.large
    details = {}
    for name, part in [("all", counts), ("shared", counts[shared]), ("other", counts[~shared])]:
        details[name] = dict(tables=len(part), presentations=4 * len(part),
                             correct=part.sum().to_dict(), complete=part.eq(4).sum().to_dict())
    # Draw tables jointly, preserving both orders, both directions and all methods.
    draws = np.random.default_rng(SEED).integers(len(counts), size=(20_000, len(counts)))
    for ref in ("linear", "field"):
        delta = 25.0 * (counts.large - counts[ref]).to_numpy()
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        details["27B minus " + ref] = dict(points=float(delta.mean()), low=float(lo), high=float(hi))
    return details


if __name__ == "__main__":
    result = compare(pd.read_csv(Path("tables") / "external_followup_items.csv"))
    for name, values in result.items():
        print(name, values)
