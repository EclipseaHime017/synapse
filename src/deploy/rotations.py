"""NumPy quaternion helpers, (w, x, y, z), matching mjlab's torch conventions.

``rot6d`` reproduces ``supermimic.utils.helpers.quat_to_rot6d``: the first two
columns of the rotation matrix flattened row-major,
``[r00, r01, r10, r11, r20, r21]``.
"""

from __future__ import annotations

import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -1.0])


def normalize(q: np.ndarray) -> np.ndarray:
  return q / np.linalg.norm(q, axis=-1, keepdims=True)


def conj(q: np.ndarray) -> np.ndarray:
  return q * np.array([1.0, -1.0, -1.0, -1.0])


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    axis=-1,
  )


def matrix(q: np.ndarray) -> np.ndarray:
  """Rotation matrix (..., 3, 3); same formula as mjlab ``matrix_from_quat``."""
  w, x, y, z = np.moveaxis(q, -1, 0)
  two_s = 2.0 / np.sum(q * q, axis=-1)
  m = np.stack(
    [
      1 - two_s * (y * y + z * z),
      two_s * (x * y - z * w),
      two_s * (x * z + y * w),
      two_s * (x * y + z * w),
      1 - two_s * (x * x + z * z),
      two_s * (y * z - x * w),
      two_s * (x * z - y * w),
      two_s * (y * z + x * w),
      1 - two_s * (x * x + y * y),
    ],
    axis=-1,
  )
  return m.reshape(q.shape[:-1] + (3, 3))


def rot6d(q: np.ndarray) -> np.ndarray:
  m = matrix(q)
  return m[..., :2].reshape(q.shape[:-1] + (6,))


def yaw(q: np.ndarray) -> np.ndarray:
  """Heading angle: direction of the body x-axis projected on the world xy-plane."""
  w, x, y, z = np.moveaxis(q, -1, 0)
  return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def from_yaw(angle: float) -> np.ndarray:
  return np.array([np.cos(angle / 2.0), 0.0, 0.0, np.sin(angle / 2.0)])


def projected_gravity(q: np.ndarray) -> np.ndarray:
  """World gravity direction expressed in the body frame: R(q)^T @ [0, 0, -1]."""
  return matrix(q).swapaxes(-1, -2) @ GRAVITY_W
