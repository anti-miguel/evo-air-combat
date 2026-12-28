import csv
import math
import numpy as np
import torch
from torch import nn
from evo.sim.flight import GtaLazerPlant, TensorState
from evo.resources import ASSETS
from evo.models.plant import FEATURES

GEAR = {0: 1.0, 1: 0.5, 3: 0.5, 4: 0.0}


def rotvecs(A, B):
    """Batched rotvec of B @ A^T for stacks of 3x3 frames."""
    Rm = B @ np.transpose(A, (0, 2, 1))
    c = np.clip((np.trace(Rm, axis1=1, axis2=2) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack(
        [Rm[:, 2, 1] - Rm[:, 1, 2], Rm[:, 0, 2] - Rm[:, 2, 0], Rm[:, 1, 0] - Rm[:, 0, 1]], 1
    )
    s = np.sin(th)
    k = np.where(s[:, None] > 1e-9, v / (2 * np.where(s > 1e-9, s, 1)[:, None]), 0)
    return k * th[:, None]


def load_lab(f):
    with open(f) as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) < 200:
        return []

    def g(k):
        return np.array([float(r[k]) for r in rows])

    t = g("t_ms") / 1000.0
    P = np.stack([g("px"), g("py"), g("pz")], 1)
    V = np.stack([g("vx"), g("vy"), g("vz")], 1)
    Fw = np.stack([g("fx"), g("fy"), g("fz")], 1)
    Uw = np.stack([g("ux"), g("uy"), g("uz")], 1)
    Fw /= np.linalg.norm(Fw, axis=1, keepdims=True)
    Uw -= (Uw * Fw).sum(1, keepdims=True) * Fw
    Uw /= np.linalg.norm(Uw, axis=1, keepdims=True)
    M = np.stack([Fw, np.cross(Fw, Uw), Uw], 1)
    C = np.stack([g("cmd_yaw"), g("cmd_pitch"), g("cmd_roll"), g("cmd_thr")], 1)
    gear = np.array([GEAR.get(int(x), 0.0) for x in g("gear_state")])
    hp = g("health")
    d = np.diff(t)
    cuts = np.where((d < 0.004) | (d > 0.035))[0]
    segs = []
    for lo, hi in zip(np.r_[0, cuts + 1], np.r_[cuts + 1, len(t)]):
        if hi - lo > 150:
            segs.append(
                dict(
                    t=t[lo:hi],
                    P=P[lo:hi],
                    V=V[lo:hi],
                    M=M[lo:hi],
                    C=C[lo:hi],
                    gear=gear[lo:hi],
                    hp=hp[lo:hi],
                    src=f,
                )
            )
    return segs


def features_np(V, M, w, z, C, gear, hp, dt):
    vb = np.einsum("nij,nj->ni", M, V)
    gb = M[:, :, 2]  # world up in body coordinates = third column of M
    return np.concatenate(
        [
            vb / 60,
            np.linalg.norm(V, axis=1, keepdims=True) / 60,
            w,
            gb,
            z[:, None] / 1000,
            C,
            gear[:, None],
            hp[:, None] / 1000,
            dt[:, None] * 60,
        ],
        1,
    )


def seg_dataset(sg):
    t, V, M = sg["t"], sg["V"], sg["M"]
    dt = np.diff(t)  # dt[i] = t[i+1]-t[i]
    w = rotvecs(M[:-1], M[1:]) / dt[:, None]  # w[i]: rate over step i -> i+1
    i = np.arange(1, len(t) - 1)  # need w[i-1] (current) and step i
    X = features_np(
        V[i], M[i], w[i - 1], sg["P"][i, 2], sg["C"][i], sg["gear"][i], sg["hp"][i], dt[i]
    )
    acc = np.einsum("nij,nj->ni", M[i], (V[i + 1] - V[i]) / dt[i][:, None])
    Y = np.concatenate([acc, w[i]], 1)
    return X, Y


class Plant(nn.Module):
    def __init__(self, mu, sd, ym, ys):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(len(FEATURES), 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 6),
        )
        for k, v in dict(mu=mu, sd=sd, ym=ym, ys=ys).items():
            self.register_buffer(k, torch.as_tensor(v, dtype=torch.float32))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd) * self.ys + self.ym


def train(X, Y, seed=0, epochs=60, device="cpu"):
    if len(X) < 20 or Y.shape != (len(X), 6) or X.shape[1:] != (18,):
        raise ValueError("Require at least 20 rows of 18 inputs and 6 targets")
    if epochs < 1 or not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError("Require finite data and positive epochs")
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-3] = 1
    ym, ys = Y.mean(0), Y.std(0) + 1e-6
    model = Plant(mu, sd, ym, ys).to(device)
    Xt, Yt = (
        torch.tensor(X, dtype=torch.float32, device=device),
        torch.tensor(Y, dtype=torch.float32, device=device),
    )
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed)).to(device)
    nv = len(X) // 20
    va, tr = perm[:nv], perm[nv:]
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ysd = model.ys
    best, state = 1e9, None
    for ep in range(epochs):
        model.train()
        for b in tr[torch.randperm(len(tr), device=device)].split(4096):
            opt.zero_grad()
            loss = (((model(Xt[b]) - Yt[b]) / ysd) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float((((model(Xt[va]) - Yt[va]) / ysd) ** 2).mean())
        if vl < best:
            best, state = vl, {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0:
            print(f"  epoch {ep} val {vl:.4f}", flush=True)
    model.load_state_dict(state)
    model.eval()
    return model.cpu()


def rotmats(r):
    th = np.linalg.norm(r, axis=1)
    k = np.where(th[:, None] > 1e-12, r / np.where(th > 1e-12, th, 1)[:, None], 0)
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
        -k[:, 2],
        k[:, 1],
        k[:, 2],
        -k[:, 0],
        -k[:, 1],
        k[:, 0],
    )
    identity = np.eye(3)[None]
    return identity + np.sin(th)[:, None, None] * K + (1 - np.cos(th))[:, None, None] * K @ K


def roll_learned(model, P, V, M, w, gear, hp, Cseq, dtseq, nsteps):
    P, V, M, w = P.copy(), V.copy(), M.copy(), w.copy()
    for k in range(nsteps.max()):
        act = k < nsteps
        if not act.any():
            break
        dt = dtseq[:, k]
        X = features_np(V, M, w, P[:, 2], Cseq[:, k], gear, hp, np.where(act, dt, 1 / 60))
        with torch.no_grad():
            y = model(torch.tensor(X, dtype=torch.float32)).numpy().astype(float)
        Vn = (
            V + np.einsum("nji,nj->ni", M, y[:, :3]) * dt[:, None]
        )  # body accel back to world (M^T a)
        Mn = rotmats(y[:, 3:] * dt[:, None]) @ M
        Pn = P + 0.5 * (V + Vn) * dt[:, None]
        P, V, M, w = (
            np.where(act[:, None], Pn, P),
            np.where(act[:, None], Vn, V),
            np.where(act[:, None, None], Mn, M),
            np.where(act[:, None], y[:, 3:], w),
        )
    return P, M


def quat_batch(M):
    out = []
    for F, R, U in M:
        m = np.column_stack([F, -R, U])
        t = np.trace(m)
        if t > 0:
            s = math.sqrt(t + 1) * 2
            q = [
                0.25 * s,
                (m[2, 1] - m[1, 2]) / s,
                (m[0, 2] - m[2, 0]) / s,
                (m[1, 0] - m[0, 1]) / s,
            ]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q = [
                (m[2, 1] - m[1, 2]) / s,
                0.25 * s,
                (m[0, 1] + m[1, 0]) / s,
                (m[0, 2] + m[2, 0]) / s,
            ]
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q = [
                (m[0, 2] - m[2, 0]) / s,
                (m[0, 1] + m[1, 0]) / s,
                0.25 * s,
                (m[1, 2] + m[2, 1]) / s,
            ]
        else:
            s = math.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q = [
                (m[1, 0] - m[0, 1]) / s,
                (m[0, 2] + m[2, 0]) / s,
                (m[1, 2] + m[2, 1]) / s,
                0.25 * s,
            ]
        q = np.array(q)
        out.append(q / np.linalg.norm(q))
    return np.array(out)


def roll_hand(P, V, M, w, gear, Cseq, dtseq, nsteps):
    plant = GtaLazerPlant.fitted(ASSETS / "flight-coefficients.json")
    wW = np.einsum("nji,nj->ni", M, w)  # body-rotation vector -> world angular velocity (M^T w)
    rates = np.stack([(wW * M[:, 0]).sum(1), (wW * M[:, 1]).sum(1), -(wW * M[:, 2]).sum(1)], 1)

    def T(a):
        return torch.tensor(a, dtype=torch.float64)

    st = TensorState(
        p_m=T(np.c_[P[:, :2], np.full(len(P), 1000.0)]),
        v_mps=T(V),
        q_WB=T(quat_batch(M)),
        rates_radps=T(rates),
        throttle=T(Cseq[:, 0, 3]),
        crashed=torch.zeros(len(P), dtype=torch.bool),
        gear_position=T(gear),
    )
    z0 = P[:, 2].copy()
    p_end = np.zeros_like(P)
    q_end = np.zeros((len(P), 4))
    done = np.zeros(len(P), bool)
    for k in range(nsteps.max() + 1):
        fin = (k == nsteps) & ~done
        if fin.any():
            p_end[fin] = st.p_m.numpy()[fin]
            q_end[fin] = st.q_WB.numpy()[fin]
            done |= fin
        if done.all():
            break
        plant.step(
            st,
            T(Cseq[:, min(k, Cseq.shape[1] - 1)]),
            dt_s=T(np.where(k < nsteps, dtseq[:, min(k, dtseq.shape[1] - 1)], 1e-6)),
            validate=False,
        )
    p_end[:, 2] += z0 - 1000.0
    w_, x, y, z = q_end.T
    nose = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w_ * z), 2 * (x * z - w_ * y)], 1)
    return p_end, nose


def lab_starts(segs, horizon=1.0, every=0.5):
    S = []
    for sg in segs:
        t = sg["t"]
        j = 1
        while j < len(t) - 2:
            end = np.searchsorted(t, t[j] + horizon)
            if end >= len(t):
                break
            S.append((sg, j, end))
            j = np.searchsorted(t, t[j] + every)
    return S


def eval_lab(model, segs):
    S = lab_starts(segs)
    n = np.array([e - j for _, j, e in S])
    L = n.max()
    P = np.array([sg["P"][j] for sg, j, _ in S])
    V = np.array([sg["V"][j] for sg, j, _ in S])
    M = np.array([sg["M"][j] for sg, j, _ in S])
    w = np.array(
        [
            rotvecs(sg["M"][j - 1 : j], sg["M"][j : j + 1])[0] / (sg["t"][j] - sg["t"][j - 1])
            for sg, j, _ in S
        ]
    )
    gear = np.array([sg["gear"][j] for sg, j, _ in S])
    hp = np.array([sg["hp"][j] for sg, j, _ in S])
    Cs = np.zeros((len(S), L, 4))
    Ds = np.full((len(S), L), 1 / 60)
    for a, (sg, j, e) in enumerate(S):
        Cs[a, : e - j] = sg["C"][j:e]
        Ds[a, : e - j] = np.diff(sg["t"][j : e + 1])
    Pt = np.array([sg["P"][e] for sg, _, e in S])
    Ft = np.array([sg["M"][e][0] for sg, _, e in S])
    Pl, Ml = roll_learned(model, P, V, M, w, gear, hp, Cs, Ds, n)
    Ph, Fh = roll_hand(P, V, M, w, gear, Cs, Ds, n)

    def ang(A, B):
        return np.degrees(np.arccos(np.clip((A * B).sum(1), -1, 1)))

    return dict(
        learned=summ(np.linalg.norm(Pl - Pt, axis=1), ang(Ml[:, 0], Ft)),
        hand=summ(np.linalg.norm(Ph - Pt, axis=1), ang(Fh, Ft)),
    )


def summ(pe, ne):
    return dict(
        position_err_m=float(np.median(pe)),
        nose_err_deg=float(np.median(ne)),
        nose_err_p90_deg=float(np.percentile(ne, 90)),
        n=int(len(pe)),
    )
