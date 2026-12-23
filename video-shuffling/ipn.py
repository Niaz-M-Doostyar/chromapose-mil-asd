"""Extract frozen representations for IPN Hand. No model fitting or test scoring."""

from pathlib import Path
import argparse, hashlib, tarfile, tempfile, time
import cv2, numpy as np, pandas as pd, torch
from torchvision.models.video import swin3d_t, Swin3D_T_Weights
from encode import init, checksum
from selection import subset, PRIMARY

FILES = {
    "Annot_TrainList.txt": "e7ccae83a84e605acff6bdf6bf8dcc90fd6765f9ee147247641f8d8f8235fcb8",
    "Annot_TestList.txt": "82422611d68b393d67af2ba10639a53ce59e284f8df5e09ef12d2c18a75ed548",
    "metadata.csv": "aa32627e9066e6345e27969d605338be6bc45b0a2bb12b9f45e021d5416c8885",
}
CACHE = Path("private/ipn")


def metadata(root):
    for f, s in FILES.items():
        assert checksum(root / f) == s
    videos = pd.read_csv(root / "metadata.csv").set_index("Video Name", verify_integrity=True)
    order = []
    for name, count, actors in [("Train", 593, 37), ("Test", 208, 13)]:
        a = pd.read_csv(
            root / ("Annot_" + name + "List.txt"),
            names=["key", "action", "class_id", "a", "b", "n"],
        )
        a = a[a.action.isin(["G03", "G04", "G05", "G06"])].copy()
        a["split"] = name.lower()
        a["person"] = a.key.map(lambda k: "_".join(k.split("_")[:2]))
        assert len(a) == count and a.person.nunique() == actors
        assert (
            a.key.nunique() == 4 * actors
            and (videos.loc[a.key, "Set"].to_numpy() == name.lower()).all()
        )
        assert (a.a >= 1).all() and (a.b - a.a + 1 == a.n).all()
        order.append(a)
    d = pd.concat(order, ignore_index=True)
    assert d.person.nunique() == 50 and d.key.nunique() == 200
    d["number"] = np.random.default_rng(213601).permutation(len(d))
    return d


def schedule(number, r):
    rng = np.random.default_rng([955331, int(number), r])
    return np.stack([rng.permutation(16 * r) // r for _ in range(5)])


def models(weights, swin):
    assert checksum(swin) == "7615ae035996b65eb38dad437ae533d2dfcd36f9f89d28c0f0fa7bfb8e6b3130"
    net = swin3d_t(weights=None)
    net.load_state_dict(torch.load(swin, map_location="cpu", weights_only=True))
    net.head = torch.nn.Identity()
    return (*init(weights), net.eval(), Swin3D_T_Weights.KINETICS400_V1.transforms())


def chunks(z, idx, n):
    return z[idx].transpose(1, 2).contiguous().split(n)


@torch.inference_mode()
def extract(frames, number, test, nets):
    mobile_resnet, video, prep, sw, spre = nets
    x = torch.from_numpy(frames).permute(0, 3, 1, 2)
    y = torch.nn.functional.interpolate(
        x.float() / 255, (160, 160), mode="bilinear", align_corners=False
    )
    y = (y - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    pix = np.stack(
        [cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA) for frame in frames]
    )
    out = dict(
        pixels=pix.reshape(16, -1),
        mobile=mobile_resnet[0](y).numpy(),
        resnet=mobile_resnet[1](y).numpy(),
    )

    def orders(r):
        p = schedule(number, r)
        rows = [np.repeat(np.arange(16), r), *(p[1:] if test else p[:1])]
        if test and r == 1:
            rows.append(np.arange(15, -1, -1))
        return np.stack(rows)

    idx = orders(1)
    z = prep(x).transpose(0, 1)
    out["video"] = torch.cat([video(b) for b in chunks(z, idx, 3)]).numpy()
    z = spre(x).transpose(0, 1)

    def run(batch):
        return sw.norm(sw.features(sw.pos_drop(sw.patch_embed(batch)))).mean(dim=(2, 3))

    tokens = torch.cat([run(b) for b in chunks(z, idx, 2)])
    assert tokens.shape[1:] == (8, 768)
    out["token"] = tokens[0].numpy()
    out["swin"] = tokens.mean(1).numpy()
    out["swin2"] = torch.cat([run(b).mean(1) for b in chunks(z, orders(2), 1)]).numpy()
    return out


def read_video(data, rows):
    samples = {
        r.number: np.rint(np.linspace(r.a - 1, r.b - 1, 16)).astype(int)
        for r in rows.itertuples()
    }
    want = set(np.concatenate(list(samples.values())))
    buf = {}
    with tempfile.NamedTemporaryFile(suffix=".avi", dir=CACHE) as tmp:
        tmp.write(data)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        assert cap.isOpened()
        for i in range(max(want) + 1):
            assert cap.grab(), (rows.index[0], i)
            if i in want:
                ok, f = cap.retrieve()
                assert ok
                buf[i] = f[:, :, ::-1]
        cap.release()
    return {k: np.stack([buf[j] for j in v]) for k, v in samples.items()}


def process(data, rows, nets, check=False):
    h = hashlib.sha256(data).hexdigest()

    def dst(i):
        return CACHE / f"{i:04d}.npz"

    for i in rows.number:
        if dst(i).exists():
            with np.load(dst(i)) as saved:
                assert saved["source"] == h
    if not check and all(dst(i).exists() for i in rows.number):
        return
    samples = read_video(data, rows)
    for r in rows.itertuples():
        f = dst(r.number)
        frames = samples[r.number]
        digest = hashlib.sha256(frames.tobytes()).hexdigest()
        if check or f.exists():
            with np.load(f) as saved:
                assert saved["frames"] == digest and saved["source"] == h
            continue
        results = extract(frames, r.number, r.split == "test", nets)
        assert all(np.isfinite(a).all() for a in results.values())
        temp = f.with_suffix(".tmp.npz")
        np.savez(temp, frames=digest, source=h, **results)
        temp.replace(f)


def walk(root, func, counts=PRIMARY):
    seen = set()
    processed = set()
    selected = set(subset(metadata(root), counts).key)
    for i in range(1, 6):
        take = counts[i - 1]
        if not take:
            continue
        f = root / f"videos0{i}.tgz"
        print(f.name, checksum(f), flush=True)
        with tarfile.open(f, "r|gz") as tar:
            for item in tar:
                if not item.isfile() or Path(item.name).suffix.lower() not in (".avi", ".mp4"):
                    continue
                k = Path(item.name).stem
                assert k not in seen and 0 < item.size < 512 * 1024**2
                seen.add(k)
                if k in selected:
                    func(k, tar.extractfile(item).read())
                    processed.add(k)
                if len(seen) == sum(counts[:i]):
                    break
        assert len(seen) == sum(counts[:i])
    return processed


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--verify-inputs", action="store_true")
    a = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    d = subset(metadata(a.data))
    nets = None if a.verify_inputs else models(a.weights, a.weights / "swin3d_t-7615ae03.pth")
    t = time.time()

    def act(k, b):
        rows = d[d.key == k]
        assert len(rows)
        process(b, rows, nets, a.verify_inputs)
        print(len(list(CACHE.glob("????.npz"))), round(time.time() - t, 2), flush=True)

    assert walk(a.data, act) == set(d.key)
    print("Checked all clips.")


if __name__ == "__main__":
    run()
