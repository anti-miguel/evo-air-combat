from dataclasses import dataclass, asdict, replace
import numpy as np


@dataclass(frozen=True)
class AircraftSpec:
    V_c_mps: float = 150.0
    n_max: float = 7.5
    n_min: float = -3.0
    V_max_mps: float = 300.0
    a_T_max_mps2: float = 0.8 * 9.80665
    b_turn_mps2: float = 1.5 * 9.80665
    alpha_s_deg: float = 22.0
    delta_alpha_s_deg: float = 10.0
    c_fp: float = 0.5
    c_Dalpha: float = 1.0
    k_side: float = 0.15
    beta_s_deg: float = 15.0
    p_max_degps: float = 240.0
    q_max_degps: float = 35.0
    r_max_degps: float = 10.0
    tau_p_s: float = 0.1
    tau_q_s: float = 0.2
    tau_r_s: float = 0.4
    tau_T_s: float = 0.8
    eta_min: float = 0.15
    g_mps2: float = 9.80665
    low_speed_authority: bool = True

    def __post_init__(self):
        data = asdict(self)
        if not all(np.isfinite(v) for v in data.values()):
            raise ValueError("Aircraft parameters must be finite")
        positive = [k for k in data if k not in ("n_min", "low_speed_authority")]
        if any(data[k] <= 0 for k in positive) or self.n_min >= 0 or self.n_max <= 1:
            raise ValueError("Invalid performance envelope")
        if not 0 < self.alpha_s_deg < 90 or not 0 < self.beta_s_deg < 90 or self.eta_min > 1:
            raise ValueError("Invalid angle or authority")
        derived = dict(
            alpha_s_rad=np.deg2rad(self.alpha_s_deg),
            delta_alpha_s_rad=np.deg2rad(self.delta_alpha_s_deg),
            beta_s_rad=np.deg2rad(self.beta_s_deg),
            K_L=self.n_max * self.g_mps2 / self.V_c_mps**2,
            K_Y=self.k_side * self.n_max * self.g_mps2 / self.V_c_mps**2,
            K_D0=self.a_T_max_mps2 / self.V_max_mps**2,
            K_Di=self.b_turn_mps2 / self.V_c_mps**2,
            K_Dalpha=self.c_Dalpha * self.n_max * self.g_mps2 / self.V_c_mps**2,
            V_s_mps=self.V_c_mps / np.sqrt(self.n_max),
            V_eps_mps=self.V_c_mps / 150.0,
            R_c_m=self.V_c_mps**2 / (self.g_mps2 * np.sqrt(self.n_max**2 - 1)),
            T_c_s=self.V_c_mps / (self.g_mps2 * np.sqrt(self.n_max**2 - 1)),
            rate_max_radps=np.deg2rad([self.p_max_degps, self.q_max_degps, self.r_max_degps]),
            rate_tau_s=np.array([self.tau_p_s, self.tau_q_s, self.tau_r_s]),
        )
        for k, v in derived.items():
            object.__setattr__(self, k, v)
        if not self.V_max_mps > self.V_c_mps > self.V_s_mps:
            raise ValueError("Require V_max > V_c > V_s")
        if derived["rate_max_radps"][1] <= 1 / derived["T_c_s"]:
            raise ValueError("Pitch rate cannot reach the corner turn rate")

    def validate_dt(self, dt_s):
        if dt_s <= 0 or np.any(self.rate_tau_s <= 2 * dt_s) or self.tau_T_s <= 2 * dt_s:
            raise ValueError("Require every lag time constant > 2*dt")

    def scaled(self, length_scale):
        if not np.isfinite(length_scale) or length_scale <= 0:
            raise ValueError("Invalid Froude scale")
        t = np.sqrt(length_scale)
        return replace(
            self,
            V_c_mps=self.V_c_mps * t,
            V_max_mps=self.V_max_mps * t,
            p_max_degps=self.p_max_degps / t,
            q_max_degps=self.q_max_degps / t,
            r_max_degps=self.r_max_degps / t,
            tau_p_s=self.tau_p_s * t,
            tau_q_s=self.tau_q_s * t,
            tau_r_s=self.tau_r_s * t,
            tau_T_s=self.tau_T_s * t,
        )


class SpecBatch:
    """Performance arrays with one independent spec per SoA row."""

    def __init__(self, specs):
        self.specs = tuple(specs)
        for name in vars(specs[0]):
            setattr(self, name, np.array([getattr(s, name) for s in specs]))

    def validate_dt(self, dt_s):
        for s in self.specs:
            s.validate_dt(dt_s)


def randomized(spec, rng, fraction=0.15, froude=True):
    # Rejection preserves the documented pitch/corner constraint.
    for _ in range(1000):
        values = asdict(spec)
        for k in values:
            if k not in ("g_mps2", "low_speed_authority"):
                values[k] *= rng.uniform(1 - fraction, 1 + fraction)
        try:
            candidate = AircraftSpec(**values)
            return candidate.scaled(rng.uniform(0.5, 2)) if froude else candidate
        except ValueError:
            pass
    raise ValueError("Could not sample a valid aircraft")
