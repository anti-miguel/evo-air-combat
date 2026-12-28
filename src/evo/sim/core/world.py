from dataclasses import dataclass
import numpy as np


@dataclass
class World:
    center_m: np.ndarray
    yaw_rad: np.ndarray

    def margins(self, state, spec):
        delta = state.p_m[:, :2] - self.center_m
        c = np.cos(self.yaw_rad)
        s = np.sin(self.yaw_rad)
        x = c * delta[:, 0] + s * delta[:, 1]
        y = -s * delta[:, 0] + c * delta[:, 1]
        horizontal = 80 * spec.R_c_m - np.maximum(np.abs(x), np.abs(y))
        ceiling = 40 * spec.R_c_m - state.p_m[:, 2]
        return horizontal, ceiling

    def out_of_bounds(self, state, spec):
        horizontal, ceiling = self.margins(state, spec)
        return (horizontal < 0) | (ceiling < 0)
