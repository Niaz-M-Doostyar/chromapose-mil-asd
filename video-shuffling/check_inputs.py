"""Verify exact bytes and frame selections. No individual rows, images or identifiers leave memory."""

import numpy as np, pandas as pd, cv2, hashlib, argparse, re, io, zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

p = argparse.ArgumentParser()
p.add_argument("--analysis", type=Path, required=True)
p.add_argument("--davis", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("audit-results"))
a = p.parse_args()
a.out.mkdir(exist_ok=True)
cv2.setNumThreads(1)
catalog = pd.read_csv(a.analysis / "videos.csv")
assert catalog.sha256.is_unique and len(catalog) == 692
timing = (a.analysis / "refs/kth.txt").read_bytes()
assert (
    hashlib.sha256(timing).hexdigest()
    == "4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b"
)
spans = {}
for line in timing.decode().splitlines():
    row = line.split()
    if len(row) > 2 and row[0].startswith("person") and row[1] == "frames":
        lo, hi = map(int, row[2].rstrip(",").split("-"))
        spans[row[0]] = (lo, hi)
assert len(spans) == 599
digests = []
out = []


def verify(row):
    assert Path(row.relative).name == row.relative.split("/")[-1]
    f = a.analysis / "data" / row.task / Path(row.relative).name
    assert hashlib.sha256(f.read_bytes()).hexdigest() == row.sha256
    cap = cv2.VideoCapture(str(f))
    assert cap.isOpened()
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first, last = spans[f.stem] if row.task != "weizmann" else (1, n)
    start = (first + last - 17) // 2
    assert start >= 0 and start + 16 <= n
    # Decode from the start without consulting the saved position.
    for j in range(start):
        assert cap.grab()
    h = hashlib.sha256()
    for j in range(16):
        ok, bgr = cap.read()
        assert ok
        h.update(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes())
    cap.release()
    return f.stem, n, start, h.hexdigest()


def compare(k, checks):
    meta = np.load(a.analysis / "private" / (k + ".npz"))["meta"]
    m = {r[0]: (int(r[4]), int(r[5]), r[6]) for r in meta}
    assert len(checks) == len(meta) == len(m)
    assert set(m) == {v[0] for v in checks}
    good = 0
    for key, n, j, d in checks:
        good += int((n, j, d) == m[key])
        digests.append(d)
    out.append(dict(dataset=k, checked=len(m), match=good, errors=len(m) - good))
    assert good == len(m)


with ThreadPoolExecutor(max_workers=3) as pool:
    for k in ("weizmann", "d1", "d2", "d3", "d4"):
        compare(k, list(pool.map(verify, catalog[catalog.task == k].itertuples(index=False))))
with zipfile.ZipFile(a.davis) as f:
    keys = []
    for split in ("train", "val"):
        keys += [
            s
            for s in f.read("DAVIS/ImageSets/2017/" + split + ".txt").decode().splitlines()
            if s not in ("drift-turn", "motocross-bumps")
        ]
    keep = []
    for k in keys:
        imgs = sorted(
            n
            for n in f.namelist()
            if n.startswith("DAVIS/JPEGImages/480p/" + k + "/") and n.endswith(".jpg")
        )
        low = (len(imgs) - 16) // 2
        h = hashlib.sha256()
        for n in imgs[low : low + 16]:
            im = cv2.imdecode(np.frombuffer(f.read(n), np.uint8), cv2.IMREAD_COLOR)
            h.update(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).tobytes())
        keep.append((k, len(imgs), low, h.hexdigest()))
    compare("davis", keep)
df = pd.DataFrame(out)
assert len(set(digests)) == len(digests) == 780
print(df.to_string(index=False))
df.to_csv(a.out / "input_integrity.csv", index=False)
