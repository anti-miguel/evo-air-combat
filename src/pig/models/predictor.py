import numpy as np

LAG = 0.2
HORIZONS = (1.0, 2.0)
FEATURE_VERSION = 1


def frame(rec):
    F = np.asarray(rec["F"], float)
    U = np.asarray(rec["U"], float)
    F = F / np.linalg.norm(F)
    U = U - (U @ F) * F
    U = U / np.linalg.norm(U)
    return np.stack([F, np.cross(F, U), U])


def _rotate(v, w, h):
    th = np.linalg.norm(w) * h
    if th < 1e-12:
        return v
    k = w / np.linalg.norm(w)
    return v * np.cos(th) + np.cross(k, v) * np.sin(th) + k * (k @ v) * (1 - np.cos(th))


def const_turn(v, w, horizon, steps=20):
    h = horizon / steps
    pos, vv = np.zeros(3), np.asarray(v, float).copy()
    for _ in range(steps):
        vn = _rotate(vv, w, h)
        pos += 0.5 * (vv + vn) * h
        vv = vn
    return pos


def features(cur, back, no_stick=False):
    """-> (feature vector, constant-turn guess (6,) in body frame, body matrix M, straight-line guess (6,))."""
    M = frame(cur)
    prev = back(LAG)
    v1, v0 = np.asarray(cur["v"], float), np.asarray(prev["v"], float)
    w = np.cross(v0, v1) / (max(v1 @ v1, 1.0) * LAG)  # turn rate of the velocity vector
    base = np.concatenate([M @ const_turn(v1, w, h) for h in HORIZONS])
    straight = np.concatenate([M @ (v1 * h) for h in HORIZONS])
    Mp = frame(prev)
    wb = 0.5 * sum(np.cross(a, b) for a, b in zip(Mp, M)) / LAG
    q = np.asarray(cur["q"], float)
    rel = np.asarray(cur["P"], float) - q
    hist = np.concatenate(
        [np.asarray(r["stick"], float) for r in (back(3 * LAG), back(2 * LAG), prev, cur)]
    )
    if no_stick:
        hist = np.zeros_like(hist)
    feat = np.concatenate(
        [
            M @ v1 / 60.0,
            [np.linalg.norm(v1) / 60.0],
            M @ wb,
            M @ w,
            M @ np.array([0, 0, 1.0]),
            [q[2] / 500.0],
            hist,
            M @ rel / 200.0,
            M @ (np.asarray(cur["PV"], float) - v1) / 60.0,
            M @ np.asarray(cur["PF"], float),
            [np.linalg.norm(rel) / 200.0],
            [
                cur["your_hp"] / 1000.0,
                cur["pig_hp"] / 1000.0,
                1.0 if cur["your_gear"] < 0.5 else 0.0,
            ],
        ]
    )
    return feat, base, M, straight


def rec_from_row(r):
    def f(*k):
        return [float(r[x]) for x in k]

    return dict(
        t=float(r["t"]),
        q=f("yx", "yy", "yz"),
        v=f("yvx", "yvy", "yvz"),
        F=f("yfx", "yfy", "yfz"),
        U=f("yux", "yuy", "yuz"),
        P=f("px", "py", "pz"),
        PV=f("pvx", "pvy", "pvz"),
        PF=f("pfx", "pfy", "pfz"),
        stick=f("your_yaw", "your_pitch", "your_roll", "your_throttle"),
        valid=float(r["your_controls_valid"]),
        your_hp=float(r["your_health"]),
        pig_hp=float(r["pig_health"]),
        your_gear=float(r["your_gear"]),
    )


class History:
    """Time-ordered records; back(lag) = latest record at or before (newest time - lag)."""

    def __init__(self, keep=1.5):
        self.recs, self.keep = [], keep

    def add(self, rec):
        if self.recs and rec["t"] <= self.recs[-1]["t"]:
            self.recs = []  # time went backwards: a new fight
        self.recs.append(rec)
        while self.recs and self.recs[-1]["t"] - self.recs[0]["t"] > self.keep + 1.0:
            self.recs.pop(0)

    def ready(self):
        return bool(self.recs) and self.recs[-1]["t"] - self.recs[0]["t"] >= 3 * LAG - 1e-9

    def back_from(self, t_now):
        def back(lag):
            target = t_now - lag + 1e-9
            best = None
            for r in self.recs:
                if r["t"] <= target:
                    best = r
                else:
                    break
            return best if best is not None else self.recs[0]

        return back


def load_fight(path):
    """Fight rows of a telemetry log as records (None if the log has no stick columns)."""
    import csv

    with open(path) as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("phase") == "fight"]
    if len(rows) < 30 or "your_controls_valid" not in rows[0]:
        return None
    try:
        return [rec_from_row(r) for r in rows]
    except (ValueError, KeyError):
        return None


def back_for(recs, t, tn):
    """back(lag) over a whole logged fight (t = array of record times)."""

    def back(lag):
        j = np.searchsorted(t, tn - lag + 1e-9, side="right") - 1
        return recs[max(j, 0)]

    return back
