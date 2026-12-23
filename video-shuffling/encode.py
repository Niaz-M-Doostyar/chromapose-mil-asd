"""Frozen encoders for additional benchmarks. Never use labels to extract features."""

import argparse, sys, zipfile, hashlib, time, re, os
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torchvision
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

cv2.setNumThreads(1)
torch.set_num_threads(4)
MIDDLE = np.column_stack([np.arange(8), np.arange(8, 16)]).ravel()
CACHE = Path("private")


def checksum(f):
    with open(f, "rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def seq(task, davis):
    if task == "davis":
        assert checksum(davis) == "e3d0b5b77c3d031b000a19e0e25e3e2cac65d183755601bc2cf066df1a2aa492"
        with zipfile.ZipFile(davis) as z:
            names = z.namelist()
            for split in ["train", "val"]:
                keys = z.read("DAVIS/ImageSets/2017/" + split + ".txt").decode().splitlines()
                assert len(keys) == (60 if split == "train" else 30)
                for key in keys:
                    if split == "train" and key in ["drift-turn", "motocross-bumps"]:
                        continue
                    fs = sorted(
                        f
                        for f in names
                        if f.startswith("DAVIS/JPEGImages/480p/" + key + "/") and f.endswith(".jpg")
                    )
                    n = len(fs)
                    assert n >= 16
                    start = (n - 16) // 2
                    frames = np.stack(
                        [
                            cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_COLOR)[
                                :, :, ::-1
                            ]
                            for f in fs[start : start + 16]
                        ]
                    )
                    yield (key, split, key, task, n, start), frames
        return
    g = pd.read_csv("videos.csv")
    assert (
        checksum("refs/kth.txt")
        == "4a1287ee0318ea6662c74fe66d4cfdadeb627996d1c34ac2fed38e628ab1eb4b"
    )
    spans = {
        e[0]: (int(e[1]) - 1, int(e[2]))
        for e in re.findall(
            r"(person\d+_\w+_d\d)\s+frames\s+(\d+)-(\d+)", Path("refs/kth.txt").read_text()
        )
    }
    for r in g[g.task == task].itertuples():
        f = Path("data") / task / Path(r.relative).name
        assert checksum(f) == r.sha256
        key = f.stem
        parts = key.split("_")
        actor = parts[0]
        action = parts[1]
        split = r.relative.split("/")[1]
        cap = cv2.VideoCapture(str(f))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if task == "weizmann":
            a, b = 0, n
            split = "loso"
            action = re.sub("^(run|skip|walk)[12]$", r"\1", action)
        else:
            assert (int(actor[6:]) in {22, 2, 3, 5, 6, 7, 8, 9, 10}) == (split == "test")
            a, b = spans[key]
        assert 0 <= a < b <= n and b - a >= 16, (key, a, b, n)
        start = a + (b - a - 16) // 2
        for _ in range(start):
            assert cap.grab()
        frames = np.stack([cap.read()[1][:, :, ::-1] for j in range(16)])
        cap.release()
        yield (key, split, actor, action, n, start), frames


def init(weights):
    net = []
    for name, file in [
        ("mobilenet_v3_small", "mobilenet_v3_small-047dcff4.pth"),
        ("resnet18", "resnet18-f37072fd.pth"),
    ]:
        path = weights / file
        assert checksum(path).startswith(file.split("-")[1][:8])
        model = getattr(torchvision.models, name)(weights=None)
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        if name == "resnet18":
            model.fc = torch.nn.Identity()
        else:
            model.classifier = torch.nn.Identity()
        net.append(model.eval())
    w = R2Plus1D_18_Weights.KINETICS400_V1
    v = r2plus1d_18(weights=w)
    v.fc = torch.nn.Identity()
    return net, v.eval(), w.transforms()


def schedule(key):
    seed = int.from_bytes(hashlib.sha256(("frame-audit-v1/" + key).encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(16) for _ in range(5)])


@torch.inference_mode()
def run(task, davis, models):
    CACHE.mkdir(exist_ok=True)
    target = CACHE / (task + ".npz")
    if target.exists():
        print(task, "exists, skipping", flush=True)
        return
    nets, v, prep = models
    meta = []
    A = []
    B = []
    C = []
    t = time.time()
    for row, frames in seq(task, davis):
        meta.append((*row, hashlib.sha256(frames.tobytes()).hexdigest()))
        x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
        y = torch.nn.functional.interpolate(
            x.float() / 255, (160, 160), mode="bilinear", align_corners=False
        )
        y = (y - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        A.append(nets[0](y).numpy())
        B.append(nets[1](y).numpy())
        # framewise resizing, centre crop and standardisation commute with permutation
        z = prep(x).permute(1, 0, 2, 3)
        idx = np.vstack([np.arange(16), np.arange(15, -1, -1), schedule(row[0])])
        if task == "davis":
            idx = np.vstack([idx, MIDDLE, MIDDLE[::-1]])
        with torch.inference_mode():
            h = torch.cat([v(b) for b in z[idx].transpose(1, 2).contiguous().split(4)])
        C.append(h.numpy())
        if len(meta) % 10 == 0:
            print(task, len(meta), round(time.time() - t, 2), flush=True)
    assert (
        len(meta) == {"d1": 150, "d2": 150, "d3": 149, "d4": 150, "weizmann": 93, "davis": 88}[task]
    )
    assert len(set(r[-1] for r in meta)) == len(meta)
    assert all(np.isfinite(x).all() for x in [A, B, C])
    np.savez(
        target,
        meta=np.asarray(meta),
        mobile=np.asarray(A),
        resnet=np.asarray(B),
        video=np.asarray(C),
    )
    print("completed", task, len(meta), round(time.time() - t), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("davis", type=Path)
    p.add_argument("tasks", nargs="+")
    opt = p.parse_args()
    models = init(opt.weights)
    for task in opt.tasks:
        run(task, opt.davis, models)
