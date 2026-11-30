"""Quaternion utilities for three-dimensional rigid-body attitude."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

Quaternion = NDArray[np.float64]


def normalize_quaternion(quaternion: ArrayLike) -> Quaternion:
    """Return a normalized scalar-first quaternion."""
    value = np.asarray(quaternion, dtype=float)
    if value.shape != (4,) or not np.all(np.isfinite(value)):
        raise ValueError("quaternion must contain four finite values.")
    magnitude = float(np.linalg.norm(value))
    if magnitude <= 1e-15:
        raise ValueError("quaternion magnitude must be greater than zero.")
    return value / magnitude


def quaternion_multiply(left: ArrayLike, right: ArrayLike) -> Quaternion:
    """Return the Hamilton product of scalar-first quaternions."""
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    if a.shape != (4,) or b.shape != (4,):
        raise ValueError("quaternion operands must each contain four values.")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("quaternion operands must be finite.")
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=float,
    )


def quaternion_from_euler(roll_rad: float, pitch_rad: float, yaw_rad: float) -> Quaternion:
    """Build a body-to-world quaternion from intrinsic Z-Y-X Euler angles."""
    angles = np.asarray([roll_rad, pitch_rad, yaw_rad], dtype=float)
    if not np.all(np.isfinite(angles)):
        raise ValueError("Euler angles must be finite.")
    roll_half, pitch_half, yaw_half = angles / 2.0
    roll = np.array([np.cos(roll_half), np.sin(roll_half), 0.0, 0.0])
    pitch = np.array([np.cos(pitch_half), 0.0, np.sin(pitch_half), 0.0])
    yaw = np.array([np.cos(yaw_half), 0.0, 0.0, np.sin(yaw_half)])
    return normalize_quaternion(
        quaternion_multiply(yaw, quaternion_multiply(pitch, roll))
    )


def quaternion_to_rotation_matrix(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Return the matrix that rotates body-frame vectors into world axes."""
    w, x, y, z = normalize_quaternion(quaternion)
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=float,
    )


def quaternion_to_euler(quaternion: ArrayLike) -> NDArray[np.float64]:
    """Return display Euler angles [roll, pitch, yaw] in radians."""
    w, x, y, z = normalize_quaternion(quaternion)
    roll = np.arctan2(
        2.0 * (w * x + y * z),
        1.0 - 2.0 * (x * x + y * y),
    )
    pitch_sine = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = np.arcsin(pitch_sine)
    yaw = np.arctan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )
    return np.array([roll, pitch, yaw], dtype=float)


def quaternion_error_rotation_vector(
    quaternion: ArrayLike, reference_quaternion: ArrayLike
) -> NDArray[np.float64]:
    """Return the shortest body-frame rotation vector from reference to attitude."""
    reference = normalize_quaternion(reference_quaternion)
    conjugate = reference.copy()
    conjugate[1:] *= -1.0
    relative = normalize_quaternion(
        quaternion_multiply(conjugate, normalize_quaternion(quaternion))
    )
    if relative[0] < 0.0:
        relative = -relative
    vector_norm = float(np.linalg.norm(relative[1:]))
    if vector_norm < 1e-12:
        return 2.0 * relative[1:]
    angle = 2.0 * np.arctan2(vector_norm, relative[0])
    return relative[1:] * (angle / vector_norm)


def quaternion_derivative(
    quaternion: ArrayLike, angular_velocity_body_rad_s: ArrayLike
) -> Quaternion:
    """Return qdot for body-to-world q and body-frame angular velocity."""
    q = normalize_quaternion(quaternion)
    omega = np.asarray(angular_velocity_body_rad_s, dtype=float)
    if omega.shape != (3,) or not np.all(np.isfinite(omega)):
        raise ValueError("angular_velocity_body_rad_s must contain three finite values.")
    return 0.5 * quaternion_multiply(q, np.array([0.0, *omega], dtype=float))


def interpolate_quaternion(
    time_s: NDArray[np.float64],
    quaternions: NDArray[np.float64],
    sample_time_s: float,
) -> Quaternion:
    """Interpolate a normalized quaternion at one sample time (NLERP)."""
    upper = min(
        int(np.searchsorted(time_s, sample_time_s, side="right")),
        time_s.size - 1,
    )
    lower = max(upper - 1, 0)
    first = quaternions[lower]
    second = quaternions[upper].copy()
    if float(first @ second) < 0.0:
        second = -second
    interval = time_s[upper] - time_s[lower]
    fraction = 0.0 if interval <= 0.0 else (sample_time_s - time_s[lower]) / interval
    return normalize_quaternion((1.0 - fraction) * first + fraction * second)


def interpolate_quaternion_series(
    time_s: NDArray[np.float64],
    quaternions: NDArray[np.float64],
    sample_times: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Interpolate a sequence of normalized quaternions across sample_times."""
    sampled = np.empty((sample_times.size, 4), dtype=float)
    for index, sample_time in enumerate(sample_times):
        sampled[index] = interpolate_quaternion(
            time_s, quaternions, float(sample_time)
        )
    return sampled
