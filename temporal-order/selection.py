"""Membership of the IPN availability subset. Rank in each archive, no individual records."""

PRIMARY = (32, 8, 6, 34, 40)
DENSE = (32, 0, 0, 34, 40)


def subset(d, counts=PRIMARY):
    assert len(counts) == 5 and all(0 <= x <= 40 for x in counts)
    keys = sorted(d.key.unique())
    assert len(keys) == 200
    use = [k for i, k in enumerate(keys) if i % 40 < counts[i // 40]]
    selected = d.loc[d.key.isin(use)].copy()
    assert selected.key.nunique() == sum(counts)
    # Final target endpoint 3897 exceeds the decoded frame count of 3896.
    return selected[selected.key != keys[187]].copy()


def report(d):
    data = []
    for name, counts in [("planned", (40,) * 5), ("analysed", PRIMARY), ("sampling", DENSE)]:
        a = d if name == "planned" else subset(d, counts)
        if name == "sampling":
            a = a[a.n >= 32]
        for label, b in a.groupby("split"):
            data.append(
                dict(
                    cohort=name,
                    split=label,
                    people=b.person.nunique(),
                    videos=b.key.nunique(),
                    clips=len(b),
                    **{k: int((b.action == k).sum()) for k in ["G03", "G04", "G05", "G06"]},
                    short=int((b.n < 16).sum())
                )
            )
    return data


if __name__ == "__main__":
    import argparse, pandas as pd
    from pathlib import Path
    from ipn import metadata

    parser = argparse.ArgumentParser()
    parser.add_argument("--ipn", type=Path, default=Path("data"))
    args = parser.parse_args()
    Path("tables").mkdir(exist_ok=True)
    result = pd.DataFrame(report(metadata(args.ipn)))
    result.to_csv("tables/cohort.csv", index=False)
    print(result)
