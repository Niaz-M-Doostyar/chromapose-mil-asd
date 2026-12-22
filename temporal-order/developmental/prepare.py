"""Optional release-to-cache adapter for a NEW private project. See README."""

from pathlib import Path
import tempfile, hashlib, subprocess, json, shutil, sys, re, argparse
import numpy as np
import pandas as pd


def tensor(x, size):
    import torch

    x = torch.tensor(x).permute(0, 3, 1, 2).float() / 255
    if size == 160:
        x = torch.nn.functional.interpolate(x, (size, size), mode="bilinear", align_corners=False)
    return (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan_openpose(source):
    rows = []
    for part, code in [("training_set", "tr"), ("testing_set", "te")]:
        for group, label in [("ASD", 1), ("TD", 0)]:
            folder = source / part / group
            files = {}
            for f in folder.glob("Subj_*_part_*.mp4"):
                k, j = map(int, re.fullmatch(r"Subj_(\d+)_part_(\d+)\.mp4", f.name).groups())
                if j in files.setdefault(k, {}):
                    raise ValueError("Repeated part")
                files[k][j] = f
            assert len(files) == 40
            for number, record in sorted(files.items()):
                assert sorted(record) == list(range(1, 122))
                child = f"{code}{group}{number:03d}"
                rows.append(
                    dict(child_id=child, label=label, paths=[record[i] for i in sorted(record)])
                )
    m = pd.DataFrame(rows)
    assert m.child_id.nunique() == len(m) == 160
    folds = {}
    rng = np.random.default_rng(0)
    for i in (0, 1):
        ids = list(m.loc[m.label == i, "child_id"])
        rng.shuffle(ids)
        folds.update({name: j % 5 for j, name in enumerate(ids)})
    m["fold"] = m.child_id.map(folds)
    return m


def plan_infants(labels, directory):
    meta = pd.read_csv(labels)
    sub = meta.loc[meta.visit == 12].set_index("sub_id").asd_36
    assert sub.index.is_unique
    rows = []
    for p in sorted(directory.glob("sub-*_12_*.npy")):
        child = p.stem.split("_12_")[0]
        if child not in sub.index:
            continue
        x = np.load(p, mmap_mode="r", allow_pickle=False)
        if x.size == 0:
            continue
        assert x.ndim == 2 and x.shape[1] == 1024 and np.isfinite(x).all()
        label = ["Not ASD", "ASD"].index(sub[child])
        rows.append(
            dict(
                child_id=child,
                label=label,
                local_path=str(p.resolve()),
                n_windows=len(x),
                source_file_sha256=digest(p),
            )
        )
    f = pd.DataFrame(rows)
    assert len(f) == 472 and f.child_id.nunique() == 252 and f.n_windows.sum() == 217804
    assert f.groupby("child_id").label.first().sum() == 36
    return f


def frames(paths, hz, size, batch=128):
    w, h = size
    vf = "fps=8" if hz == 8 else "fps=4,scale=224:224:flags=area"
    with tempfile.TemporaryDirectory() as tmp:
        txt = Path(tmp) / "files.txt"
        lines = []
        for path in paths:
            text = str(path.resolve())
            if "\n" in text or "\r" in text:
                raise ValueError("Unexpected filename")
            lines.append("file '" + text.replace("'", "'\\''") + "'\n")
        txt.write_text("".join(lines))
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(txt),
            "-t",
            "700",
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
            while buf := p.stdout.read(batch * h * w * 3):
                yield np.frombuffer(buf, np.uint8).reshape(-1, h, w, 3)
            if p.wait():
                raise ValueError("FFmpeg decoding failed")


def video_cache(record, cache, net):
    import torch, cv2

    cv2.setNumThreads(1)
    output = cache / "frames128_compressed" / record.child_id
    target = cache / "feat_vgg16" / (record.child_id + ".npy")
    output.mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    sums = {}
    n = 0
    for i, batch in enumerate(frames(record.paths, 8, (320, 240))):
        x = np.stack([cv2.resize(t, (128, 96), interpolation=cv2.INTER_AREA) for t in batch])
        file = output / f"chunk_{i:06d}.npz"
        np.savez_compressed(file, frames=x)
        sums[file.name] = digest(file)
        n += len(batch)
    assert 4600 <= n <= 5000
    (output / "complete.json").write_text(
        json.dumps(dict(child_id=record.child_id, n_frames=n, output_sha256=sums))
    )
    with torch.inference_mode():
        v = np.vstack(
            [
                net(tensor(b, 224)).mean((2, 3)).half().numpy()
                for b in frames(record.paths, 4, (224, 224), 16)
            ]
        )
    assert abs(len(v) - (n + 1) // 2) <= 2
    np.save(target, v)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["recordings", "labels", "rgb", "weights", "newroot"]:
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    root = opt.newroot.resolve()
    if root.exists():
        raise FileExistsError("Use a new private destination")
    m = plan_openpose(opt.recordings)
    f = plan_infants(opt.labels, opt.rgb)
    root.mkdir(parents=True, mode=0o700)
    cache = root / "data_cache"
    params = cache / "pretrained_weights"
    params.mkdir(parents=True)
    for item in ["resnet18-f37072fd.pth", "mobilenet_v3_small-047dcff4.pth"]:
        assert digest(opt.weights / item).startswith(item.split("-")[1][:8])
        shutil.copyfile(opt.weights / item, params / item)
    ds = root / "datasets/ASD_FEAT_2026-10-15"
    dest = ds / "metadata/labels"
    dest.mkdir(parents=True)
    shutil.copyfile(opt.labels, dest / "subject_labels.csv")
    f.to_csv(ds / "rgb12m_manifest.csv", index=False)
    m[["child_id", "label"]].to_csv(cache / "manifest.csv", index=False)
    results = root / "results/nested_features"
    results.mkdir(parents=True)
    m[["child_id", "label", "fold"]].to_csv(results / "predictions.csv", index=False)
    import torch, torchvision

    torch.set_num_threads(4)
    net = torchvision.models.vgg16(weights="IMAGENET1K_V1").features.eval()
    for i, rec in enumerate(m.itertuples()):
        video_cache(rec, cache, net)
        print("Sessions prepared", i + 1, flush=True)


if __name__ == "__main__":
    run()
