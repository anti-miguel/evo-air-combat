import numpy as np


def dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def cross(a, b):
    return np.stack(
        [
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ],
        axis=-1,
    )


def norm(a):
    squared = a[..., 0] * a[..., 0] + a[..., 1] * a[..., 1] + a[..., 2] * a[..., 2]
    if a.shape[-1] == 4:
        squared = squared + a[..., 3] * a[..., 3]
    return np.sqrt(squared)


def unit(a, fallback=None):
    length = norm(a)
    result = a / np.maximum(length[..., None], 1e-15)
    if fallback is not None:
        result = np.where((length < 1e-12)[..., None], fallback, result)
    return result


def multiply(a, b):
    w = a[..., 0] * b[..., 0] - dot(a[..., 1:], b[..., 1:])
    xyz = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + cross(a[..., 1:], b[..., 1:])
    return np.concatenate([w[..., None], xyz], axis=-1)


def axis_angle(rotation_rad):
    angle = norm(rotation_rad)
    half = angle / 2
    factor = np.divide(np.sin(half), angle, out=np.full_like(angle, 0.5), where=angle != 0)
    return np.concatenate([np.cos(half)[..., None], rotation_rad * factor[..., None]], axis=-1)


def rotate(q, vector):
    if vector.shape == (3,):
        w, x, y, z = (q[..., i] for i in range(4))
        if np.array_equal(vector, [1.0, 0.0, 0.0]):
            return np.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1
            )
        if np.array_equal(vector, [0.0, 1.0, 0.0]):
            return np.stack(
                [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1
            )
        if np.array_equal(vector, [0.0, 0.0, 1.0]):
            return np.stack(
                [2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1
            )
    t = 2 * cross(q[..., 1:], vector)
    return vector + q[..., :1] * t + cross(q[..., 1:], t)


def body_axis(q, axis):
    w, x, y, z = (q[..., i] for i in range(4))
    if axis == 0:
        return np.stack(
            [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], axis=-1
        )
    if axis == 1:
        return np.stack(
            [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], axis=-1
        )
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=-1)


def inverse_rotate(q, vector):
    t = -2 * cross(q[..., 1:], vector)
    return vector + q[..., :1] * t - cross(q[..., 1:], t)


def pilot_to_flu(rates_radps):
    return rates_radps * np.array([1.0, -1.0, -1.0])


def velocity_frame(q, v):
    x = unit(v, np.array([1.0, 0.0, 0.0]))
    body_up = body_axis(q, 2)
    projected = body_up - dot(body_up, x)[..., None] * x
    # A nose/velocity separation of 90 degrees makes the projection degenerate.
    z = unit(projected)
    if np.any(norm(projected) < 1e-12):
        reference = body_axis(q, 0)
        fallback = unit(reference - dot(reference, x)[..., None] * x)
        z = np.where((norm(projected) < 1e-12)[..., None], fallback, z)
    y = cross(z, x)
    return x, y, z


def from_velocity_frame(q, v, direction):
    x, y, z = velocity_frame(q, v)
    return direction[..., :1] * x + direction[..., 1:2] * y + direction[..., 2:3] * z


def to_velocity_frame(q, v, direction):
    x, y, z = velocity_frame(q, v)
    return np.stack([dot(direction, x), dot(direction, y), dot(direction, z)], axis=-1)
