"""Unitree wireless remote: the 40-byte ``LowState.wireless_remote`` field.

Byte layout from unitree_sdk2_python ``example/wireless_controller``:
bytes 2 and 3 are button bitfields, then little-endian floats lx@4, rx@8,
ry@12, ly@20.
"""

from __future__ import annotations

import struct
from typing import Dict, Set

BUTTON_BITS = {
  # byte 2
  "R1": (2, 0),
  "L1": (2, 1),
  "start": (2, 2),
  "select": (2, 3),
  "R2": (2, 4),
  "L2": (2, 5),
  "F1": (2, 6),
  "F3": (2, 7),
  # byte 3
  "A": (3, 0),
  "B": (3, 1),
  "X": (3, 2),
  "Y": (3, 3),
  "up": (3, 4),
  "right": (3, 5),
  "down": (3, 6),
  "left": (3, 7),
}


def parse_buttons(data: bytes) -> Dict[str, bool]:
  if len(data) < 24:
    return {name: False for name in BUTTON_BITS}
  return {name: bool((data[byte] >> bit) & 1) for name, (byte, bit) in BUTTON_BITS.items()}


def parse_sticks(data: bytes) -> Dict[str, float]:
  if len(data) < 24:
    return {"lx": 0.0, "rx": 0.0, "ry": 0.0, "ly": 0.0}
  f = lambda off: struct.unpack("<f", bytes(data[off : off + 4]))[0]  # noqa: E731
  return {"lx": f(4), "rx": f(8), "ry": f(12), "ly": f(20)}


def set_button(data: bytearray, name: str, pressed: bool) -> None:
  """Test helper: write one button bit."""
  byte, bit = BUTTON_BITS[name]
  if pressed:
    data[byte] |= 1 << bit
  else:
    data[byte] &= ~(1 << bit) & 0xFF


class ButtonEdges:
  """Reports buttons that went from released to pressed since the last update."""

  def __init__(self):
    self._prev: Dict[str, bool] = {name: False for name in BUTTON_BITS}

  def update(self, data: bytes) -> Set[str]:
    now = parse_buttons(data)
    pressed = {n for n, v in now.items() if v and not self._prev[n]}
    self._prev = now
    return pressed
