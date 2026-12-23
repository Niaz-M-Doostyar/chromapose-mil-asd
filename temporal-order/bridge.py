"""Extend the Swin input and token checks to both discovery collections. Keep all inference local."""

from pathlib import Path
import argparse, time, hashlib
import numpy as np
import torch
from torchvision.models.video import Swin3D_T_Weights, swin3d_t
from encode import seq, checksum
from ipn import schedule, chunks

ROOT = Path("private/bridge")


def manifest():
    m = np.concatenate(
        [
            np.load(Path("private") / (k + ".npz"))["meta"]
            for k in ("weizmann", "d1", "d2", "d3", "d4")
        ]
    )
    assert len(m) == 692
    return m, np.random.default_rng(320601).permutation(len(m)) + 1000


@torch.inference_mode()
def run(file):
    m, num = manifest()
    ROOT.mkdir(exist_ok=True, parents=True)
    assert checksum(file) == "7615ae035996b65eb38dad437ae533d2dfcd36f9f89d28c0f0fa7bfb8e6b3130"
    sw = swin3d_t(weights=None)
    sw.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    sw.eval()
    sw.head = torch.nn.Identity()
    pre = Swin3D_T_Weights.KINETICS400_V1.transforms()
    j = 0
    t = time.time()
    for task in ("weizmann", "d1", "d2", "d3", "d4"):
        for row, frames in seq(task, None):
            ix = j
            j += 1
            h = hashlib.sha256(frames.tobytes()).hexdigest()
            assert m[ix, 0] == row[0] and m[ix, 6] == h
            f = ROOT / f"{num[ix]}.npz"
            if f.exists():
                with np.load(f) as d:
                    assert d["frames"] == h
                continue
            x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
            z = pre(x).transpose(0, 1)

            def run_sw(b):
                return sw.norm(sw.features(sw.pos_drop(sw.patch_embed(b)))).mean(dim=(2, 3))

            out = {}
            for r in [1, 2]:
                p = schedule(num[ix], r)
                # All Weizmann clips serve as both fitting and evaluation data in different folds.
                test = task == "weizmann" or row[1] == "test"
                idx = np.vstack([np.repeat(np.arange(16), r), p if test else p[:1]])
                v = torch.cat([run_sw(b) for b in chunks(z, idx, 2 if r == 1 else 1)])
                out["swin" if r == 1 else "swin2"] = v.mean(1).numpy()
                if r == 1:
                    out["token"] = v[0].numpy()
                    if ix == 0:
                        torch.testing.assert_close(
                            sw(z.transpose(0, 1)[None].contiguous())[0],
                            v[0].mean(0),
                            rtol=2e-4,
                            atol=3e-5,
                        )
            assert all(np.isfinite(q).all() for q in out.values())
            tmp = f.with_suffix(".tmp.npz")
            np.savez(tmp, frames=h, **out)
            tmp.replace(f)
            if j == 1 or j % 10 == 0:
                print(j, round(time.time() - t, 2), flush=True)
    assert j == 692
    print("Complete", j, round(time.time() - t, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    run(parser.parse_args().weights)
