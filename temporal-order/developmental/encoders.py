"""Fixed additional image encoders at 96 points on a uniform grid per child."""

import sys, numpy as np, torch, pandas as pd, time, hashlib, torchvision
from pathlib import Path

root = Path(sys.argv[1])
torch.set_num_threads(4)
t = time.time()
m = pd.read_csv(root / "results/nested_features/predictions.csv").sort_values("child_id")
backbones = []
for name, filename in [
    ("resnet18", "resnet18-f37072fd.pth"),
    ("mobilenet_v3_small", "mobilenet_v3_small-047dcff4.pth"),
]:
    path = root / "data_cache/pretrained_weights" / filename
    assert hashlib.sha256(path.read_bytes()).hexdigest().startswith(filename.split("-")[1][:8])
    model = getattr(torchvision.models, name)(weights=None)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if name == "resnet18":
        model.fc = torch.nn.Identity()
    else:
        model.classifier = torch.nn.Identity()
    backbones.append(model.eval())
rows = []
with torch.inference_mode():
    for i, c in enumerate(m.child_id):
        folder = root / "data_cache/frames128_compressed" / c
        n = len(np.load(f"private/{c}.npy"))
        take = np.linspace(0, n - 1, 96).round().astype(int) * 2
        a = []
        for j in sorted(set(take // 128)):
            with np.load(folder / f"chunk_{j:06d}.npz") as f:
                a.extend(f["frames"][take[take // 128 == j] % 128])
        x = torch.from_numpy(np.stack(a)).permute(0, 3, 1, 2).float() / 255
        x = torch.nn.functional.interpolate(x, (160, 160), mode="bilinear", align_corners=False)
        x = (x - torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]) / torch.tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        rows.append(np.hstack([model(x).numpy() for model in backbones]))
        if (i + 1) % 10 == 0:
            print(i + 1, round(time.time() - t, 1), flush=True)
np.savez("private/encoders.npz", X=np.stack(rows), ids=m.child_id.to_numpy(dtype=str))
