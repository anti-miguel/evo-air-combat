import csv
import numpy as np
import torch
from torch import nn
from pig.models import predictor as core


def load_fight(f):
    with open(f) as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("phase") == "fight"]
    if len(rows) < 30 or "your_controls_valid" not in rows[0]:
        return None
    try:
        return [core.rec_from_row(r) for r in rows]
    except (ValueError, KeyError):
        return None


def samples_for(recs):
    t = np.array([r["t"] for r in recs])
    Q = np.array([r["q"] for r in recs])
    out, last_t = [], -1e9
    for i, r in enumerate(recs):
        tn = r["t"]
        if (
            tn - last_t < 0.2 - 1e-6
            or tn - t[0] < 3 * core.LAG
            or tn + 2.0 > t[-1]
            or r["valid"] < 0.5
        ):
            continue
        lo, hi = (
            np.searchsorted(t, tn - 3 * core.LAG - 1e-9),
            np.searchsorted(t, tn + 2.0, side="right"),
        )
        if np.any(np.diff(t[max(lo - 1, 0) : min(hi + 1, len(t))]) > 0.3):
            continue
        back = _back(recs, t, tn)
        tgt = []
        M = core.frame(r)
        for h in core.HORIZONS:
            qf = np.array([np.interp(tn + h, t, Q[:, k]) for k in range(3)])
            tgt.append(M @ (qf - np.asarray(r["q"])))
        out.append((r, back, np.concatenate(tgt)))
        last_t = tn
    return out


def _back(recs, t, tn):
    def back(lag):
        j = np.searchsorted(t, tn - lag + 1e-9, side="right") - 1
        return recs[max(j, 0)]

    return back


class Net(nn.Module):
    def __init__(self, n_in, n_out=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, n_out)
        )

    def forward(self, x):
        return self.net(x)


def fit(X, Y, seed=0, epochs=300):
    if len(X) < 8 or Y.shape != (len(X), 6) or epochs < 1:
        raise ValueError("Require at least 8 rows, 6 targets and positive epochs")
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Require finite training data")
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-3] = 1.0
    ys = Y.std(0) + 1e-6
    perm = np.random.default_rng(seed).permutation(len(X))
    nv = len(X) // 8
    va, tr = perm[:nv], perm[nv:]
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y / ys, dtype=torch.float32)
    net = Net(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad, g = 1e9, None, 0, np.random.default_rng(seed + 1)
    for _ in range(epochs):
        net.train()
        for b in np.array_split(g.permutation(tr), max(1, len(tr) // 256)):
            opt.zero_grad()
            loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(((net(Xt[va]) - Yt[va]) ** 2).mean())
        if vl < best - 1e-4:
            best, state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 20:
                break
    net.load_state_dict(state)
    net.eval()
    return net, mu, sd, ys


def predict(model, X):
    net, mu, sd, ys = model
    with torch.no_grad():
        return net(torch.tensor((X - mu) / sd, dtype=torch.float32)).numpy() * ys


def dataset(paths, no_stick=True):
    """Build residual targets and whole-fight group IDs from explicit CSV paths."""
    inputs, targets, bases, groups = [], [], [], []
    for group, path in enumerate(paths):
        records = load_fight(path)
        if not records:
            continue
        for current, back, target in samples_for(records):
            x, base, _, _ = core.features(current, back, no_stick)
            inputs.append(x)
            targets.append(target - base)
            bases.append(base)
            groups.append(group)
    if not inputs:
        raise ValueError("No valid telemetry samples")
    return tuple(np.asarray(value) for value in (inputs, targets, bases, groups))


def grouped_predictions(X, Y, base, groups, folds=5, epochs=300):
    """Out-of-fold residual predictions; a fight never occurs in both sides."""
    unique = np.unique(groups)
    if not 2 <= folds <= len(unique):
        raise ValueError("Need at least one whole fight per fold")
    result = np.empty_like(Y)
    for seed, held in enumerate(
        np.array_split(np.random.default_rng(0).permutation(unique), folds)
    ):
        test = np.isin(groups, held)
        model = fit(X[~test], Y[~test], seed, epochs=epochs)
        result[test] = base[test] + predict(model, X[test])
    return result
