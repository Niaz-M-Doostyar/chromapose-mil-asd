"""Secondary comparisons. Probe sensitivity to the training permutation and a position-aware Transformer."""

import numpy as np, pandas as pd, torch, time, sys
from torch import nn
from experiment import data, folds, fit, C, T, threadpool_limits
from encode import schedule

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def accuracy(s, y, m):
    a = (s.argmax(-1) == y).reshape(-1, len(y)).mean(0)
    return np.mean([a[m == g].mean() for g in np.unique(m)])


class Transformer(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.embed = nn.Linear(d, 32)
        self.position = nn.Parameter(torch.randn(1, 16, 32) * 0.02)
        self.layers = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    32, 4, 64, 0.2, "gelu", batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, k))

    def forward(self, x):
        return self.head(self.layers(self.embed(x) + self.position).mean(1))


def pred(x, y, test, random_train):
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clip(min=1e-5)
    t = torch.tensor((test - mu) / sd, dtype=torch.float32)
    a = torch.tensor((x - mu) / sd, dtype=torch.float32)
    b = torch.tensor(y, dtype=torch.long)
    results = []
    for seed in [41, 42, 43]:
        torch.manual_seed(seed)
        model = Transformer(a.shape[2], len(set(y)))
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        for e in range(18):
            for ix in torch.randperm(len(x)).split(32):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(a[ix]), b[ix])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        model.eval()
        with torch.no_grad():
            results.append(torch.cat([model(v) for v in t.split(128)]).numpy())
    return np.mean(results, 0)


def go(task):
    m, z = data(task)
    Y = np.unique(m.action, return_inverse=True)[1].reshape(-1)
    k = len(set(Y))
    v = z["video"]
    a = z["mobile"]
    mod = len(a) // 2 if task == "DAVIS" else len(a)
    perm = np.stack([schedule(key) for key in m.key])
    shuffled = a[np.arange(len(a))[:, None, None] % mod, perm]
    R = np.full((5, 5, len(m), k), np.nan)
    H = np.full((2, 6, len(m), k), np.nan)
    for tr, te in folds(task, m):
        for j in range(5):
            fn = fit(v[tr, 2 + j], Y[tr], 0.01)[0]
            R[j][:, te] = fn(v[te, 2:7]).transpose(1, 0, 2)
        test = np.concatenate(
            [a[te][None], a[te, ::-1][None], shuffled[te, 1:].transpose(1, 0, 2, 3)]
        )
        for t, x in enumerate([a[tr], shuffled[tr, 0]]):
            H[t][:, te] = pred(x, Y[tr], test.reshape(-1, 16, a.shape[-1]), t).reshape(
                6, len(te), k
            )
    test = np.unique(np.concatenate([te for tr, te in folds(task, m)]))
    assert np.isfinite(H[:, :, test]).all() and np.isfinite(R[:, :, test]).all()
    y = Y[test]
    g = m.actor.to_numpy()[test]
    rows = []
    for j in range(5):
        vals = R[j][:, test]
        rows.append(["R(2+1)D", str(j), "shuffled", accuracy(vals[np.arange(5) != j], y, g)])
    for t, method in enumerate(["ordered", "shuffled"]):
        for name, idx in [("ordered", [0]), ("reverse", [1]), ("shuffled", [2, 3, 4, 5])]:
            rows.append(["Transformer", method, name, accuracy(H[t][idx][:, test], y, g)])
    out = pd.DataFrame(rows, columns=["encoder", "train", "test", "accuracy"])
    out.insert(0, "dataset", task)
    out.to_csv(T / (task + "_networks.csv"), index=False)
    print(out.to_string(index=False), flush=True)
    np.savez(C / (task + "_extra.npz"), H=H, R=R, indices=test)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for task in sys.argv[1:] or ["Weizmann", "DAVIS", "KTH"]:
            go(task)
