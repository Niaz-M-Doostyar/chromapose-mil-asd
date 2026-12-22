"""Extract label-blind scene and connected-component summaries at 4 Hz."""

from pathlib import Path
import sys, numpy as np, cv2, hashlib, json
from concurrent.futures import ProcessPoolExecutor

cv2.setNumThreads(1)


def group(h, mask):
    # histogram of six hue bands and moments at masked positions
    y, x = mask.nonzero()
    u = h[y, x].astype(int)
    # select red, orange/yellow, green, cyan, blue, magenta
    k = ((u + 10) % 180) // 30
    a = np.bincount(k, minlength=6)
    ux = np.bincount(k, x, minlength=6) / (a + 1e-4)
    uy = np.bincount(k, y, minlength=6) / (a + 1e-4)
    return a, ux, uy


def per_frame(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    mask = (v >= 35).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    good = np.flatnonzero(stats[1:, 4] >= 18) + 1
    good = good[np.argsort(-stats[good, 4], kind="stable")]
    # global signal, top two regions by area, relative displacement
    out = np.zeros(64, dtype="float32")
    out[:4] = len(good), mask.sum(), (v >= 105).sum(), np.sum(v[mask != 0], dtype=float)
    if len(good) == 0:
        return out
    for rank, j in enumerate(good[:2]):
        x, y, w, t, a = stats[j].astype(int)
        cx, cy = cent[j]
        b = 4 + rank * 26
        visible = lab[y : y + t, x : x + w] == j
        u, p, q = group(h[y : y + t, x : x + w], visible)
        out[b : b + 10] = (
            cx,
            cy,
            w,
            t,
            a,
            a / (w * t),
            w / t,
            int(x <= 1 or y <= 1 or x + w >= 127 or y + t >= 95),
            np.mean(v[y : y + t, x : x + w][visible]),
            np.std(v[y : y + t, x : x + w][visible]),
        )
        out[b + 10 : b + 16] = u / a
        # offsets for four bands relative to component centre
        for off, k in enumerate((0, 1, 2, 5)):
            if u[k] >= 3:
                out[b + 16 + 2 * off : b + 18 + 2 * off] = [
                    (x + p[k] - cx) / max(w, t),
                    (y + q[k] - cy) / max(w, t),
                ]
        out[b + 24 : b + 26] = int(u[5] >= 3), int(u[3] + u[4] >= 8)
    if len(good) > 1:
        dx, dy = out[30:32] - out[4:6]
        out[56:] = (
            abs(dx),
            abs(dy),
            np.hypot(dx, dy),
            out[34] / out[8],
            out[33] / out[7],
            out[32] / out[6],
            dx,
            dy,
        )
    return out


def child(args):
    root, c = args
    d = root / "data_cache/frames128_compressed" / c
    meta = json.loads((d / "complete.json").read_text())
    assert meta["child_id"] == c
    lst = []
    for k, digest in sorted(meta["output_sha256"].items()):
        path = d / k
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        if not k.endswith(".npz"):
            continue
        with np.load(path) as z:
            x = z["frames"][::2]
        lst.extend(per_frame(row) for row in x)
    a = np.stack(lst)
    assert len(a) == (meta["n_frames"] + 1) // 2
    np.save(Path("private") / (c + ".npy"), a)
    return len(a)


if __name__ == "__main__":
    import pandas as pd

    root = Path(sys.argv[1])
    m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
    assert len(m) == m.child_id.nunique() == 160
    Path("private").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        n = 0
        for i, k in enumerate(pool.map(child, [(root, c) for c in m.child_id])):
            n += k
            if (i + 1) % 20 == 0:
                print(i + 1, n, flush=True)
