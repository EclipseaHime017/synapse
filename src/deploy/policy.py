"""SuperMimic motion ONNX: metadata contract, baked reference tables, inference.

The graph is ``(obs [1, D], time_step [1, 1]) -> (actions, joint_pos, joint_vel,
body_pos_w, body_quat_w, body_lin_vel_w, body_ang_vel_w)`` (see
``supermimic/runners/exporter.py::_MotionDeployWrapper``). The reference clip is
baked into the graph, so the goal window is rebuilt from the graph's own
outputs instead of a separate NPZ: what the robot tracks is exactly the clip the
policy was trained on.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

# Actor observation contract this deploy code implements (exporter metadata order).
EXPECTED_OBSERVATIONS = [
  "projected_gravity",
  "base_ang_vel",
  "joint_pos",
  "joint_vel",
  "actions",
  "command",
  "motion_anchor_ori_b",
]
STAND_OBSERVATIONS = EXPECTED_OBSERVATIONS[:5]  # the PPO stand policy sees the proprio history only
STAND_ONNX = "policy_stand.onnx"
DEFAULT_GOAL_NUM_FRAMES = 10  # supermimic.representations.NUM_GOAL_FRAMES
DEFAULT_GOAL_FRAME_STRIDE = 5  # supermimic.representations.GOAL_FRAME_STRIDE
DEFAULT_CONTROL_DT = 0.02


def _floats(text: str) -> np.ndarray:
  return np.array([float(v) for v in text.split(",")], dtype=np.float64)


def _sha256(path: str) -> str:
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for block in iter(lambda: f.read(1 << 20), b""):
      h.update(block)
  return h.hexdigest()


@dataclass
class PolicySpec:
  joint_names: List[str]
  kp: np.ndarray
  kd: np.ndarray
  default_q: np.ndarray
  action_scale: np.ndarray
  anchor_body: str
  body_names: List[str]
  history_length: int
  term_widths: List[int]
  goal_num_frames: int
  goal_frame_stride: int
  control_dt: float
  num_frames: int
  obs_dim: int
  run_path: str

  @property
  def num_joints(self) -> int:
    return len(self.joint_names)

  @property
  def proprio_dim(self) -> int:
    return sum(self.term_widths)


FAST_REFERENCE = 20.0  # rad/s; a reference joint this fast is an IK branch jump, not motion a joint can follow


def fastest_step(ref: "Reference", dt: float, first: int = 0, last: Optional[int] = None) -> tuple:
  """(rad/s, joint index, frame) of the fastest joint step of the reference within frames first..last."""
  q = ref.joint_pos[first:(len(ref.joint_pos) if last is None else last + 1)]
  if len(q) < 2:
    return 0.0, 0, first
  v = np.abs(np.diff(q, axis=0)) / dt
  t, j = np.unravel_index(int(v.argmax()), v.shape)
  return float(v[t, j]), int(j), first + int(t)


@dataclass
class Reference:
  """Per-frame reference read back from the ONNX buffers, ``T`` frames."""

  joint_pos: np.ndarray  # (T, J)
  joint_vel: np.ndarray  # (T, J)
  anchor_quat: np.ndarray  # (T, 4) wxyz, anchor body (pelvis) in the clip's world frame


def parse_spec(meta: Dict[str, str], training_config: Optional[dict]) -> PolicySpec:
  names = meta["observation_names"].split(",")
  if names != EXPECTED_OBSERVATIONS:
    raise ValueError(f"unsupported actor observations {names}; expected {EXPECTED_OBSERVATIONS}")
  hist = [int(round(v)) for v in _floats(meta["observation_history_lengths"])]
  if len(set(hist[:5])) != 1 or hist[5:] != [1, 1]:
    raise ValueError(f"unexpected observation_history_lengths {hist}")
  joint_names = meta["joint_names"].split(",")
  j = len(joint_names)
  if "motion_frames" in meta:
    num_frames = int(meta["motion_frames"])
  elif training_config is not None:
    num_frames = int(training_config["motion_frames"])
  else:
    raise ValueError("clip length unknown: no motion_frames metadata and no training-config.json")
  spec = PolicySpec(
    joint_names=joint_names,
    kp=_floats(meta["joint_stiffness"]),
    kd=_floats(meta["joint_damping"]),
    default_q=_floats(meta["default_joint_pos"]),
    action_scale=_floats(meta["action_scale"]),
    anchor_body=meta["anchor_body_name"],
    body_names=meta["body_names"].split(","),
    history_length=hist[0],
    term_widths=[3, 3, j, j, j],
    goal_num_frames=int(meta.get("goal_num_frames", DEFAULT_GOAL_NUM_FRAMES)),
    goal_frame_stride=int(meta.get("goal_frame_stride", DEFAULT_GOAL_FRAME_STRIDE)),
    control_dt=float(meta.get("control_dt", DEFAULT_CONTROL_DT)),
    num_frames=num_frames,
    obs_dim=0,
    run_path=meta.get("run_path", ""),
  )
  for key in ("kp", "kd", "default_q", "action_scale"):
    if getattr(spec, key).shape != (j,):
      raise ValueError(f"metadata {key} has wrong length")
  spec.obs_dim = spec.history_length * spec.proprio_dim + spec.goal_num_frames * (2 * j + 6)
  return spec


class OnnxMotionPolicy:
  """One trained clip: its policy graph, contract and reference tables."""

  kind = "motion"

  def __init__(self, onnx_path: str, threads: int = 2, cache_reference: bool = True):
    import onnxruntime as ort

    self.path = os.path.abspath(onnx_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(
      self.path, sess_options=options, providers=["CPUExecutionProvider"]
    )
    meta = self.session.get_modelmeta().custom_metadata_map
    cfg_path = os.path.join(os.path.dirname(self.path), "training-config.json")
    self.training_config = None
    if os.path.exists(cfg_path):
      with open(cfg_path, encoding="utf-8") as f:
        self.training_config = json.load(f)
    self.spec = parse_spec(meta, self.training_config)
    shapes = {i.name: i.shape for i in self.session.get_inputs()}
    if shapes.get("obs") != [1, self.spec.obs_dim] or shapes.get("time_step") != [1, 1]:
      raise ValueError(f"ONNX inputs {shapes} do not match obs width {self.spec.obs_dim}")
    self.onnx_sha256 = _sha256(self.path)
    self.reference = self._load_reference(cache_reference)

  # -- reference -------------------------------------------------------------
  def _extract_reference(self) -> Reference:
    spec = self.spec
    anchor = spec.body_names.index(spec.anchor_body)
    zeros = np.zeros((1, spec.obs_dim), dtype=np.float32)
    jp, jv, aq = [], [], []
    for t in range(spec.num_frames):
      out = self.session.run(
        ["joint_pos", "joint_vel", "body_quat_w"],
        {"obs": zeros, "time_step": np.array([[t]], dtype=np.float32)},
      )
      jp.append(out[0][0])
      jv.append(out[1][0])
      aq.append(out[2][0, anchor])
    return Reference(
      joint_pos=np.asarray(jp, dtype=np.float64),
      joint_vel=np.asarray(jv, dtype=np.float64),
      anchor_quat=np.asarray(aq, dtype=np.float64),
    )

  def _load_reference(self, cache: bool) -> Reference:
    cache_path = self.path + ".reference.npz"
    if cache and os.path.exists(cache_path):
      with np.load(cache_path) as data:
        if str(data["onnx_sha256"]) == self.onnx_sha256:
          return Reference(data["joint_pos"], data["joint_vel"], data["anchor_quat"])
    ref = self._extract_reference()
    if cache:
      np.savez(
        cache_path,
        joint_pos=ref.joint_pos,
        joint_vel=ref.joint_vel,
        anchor_quat=ref.anchor_quat,
        onnx_sha256=np.array(self.onnx_sha256),
      )
    return ref

  # -- inference -------------------------------------------------------------
  def act(self, obs: np.ndarray, time_step: int) -> np.ndarray:
    out = self.session.run(
      ["actions"],
      {
        "obs": obs.astype(np.float32).reshape(1, -1),
        "time_step": np.array([[time_step]], dtype=np.float32),
      },
    )
    return out[0][0].astype(np.float64)

  def q_target(self, action: np.ndarray) -> np.ndarray:
    return self.spec.default_q + action * self.spec.action_scale


class OnnxStandPolicy:
  """PPO stand policy (src/train/stand.py): proprio history -> action. No reference and no clock.

  Its actor input is the dance policies' proprio history (same terms, same 10 frames, term-major), so
  control passes between them without touching the history."""

  kind = "stand"
  reference = None

  def __init__(self, onnx_path: str, threads: int = 2):
    import onnxruntime as ort

    self.path = os.path.abspath(onnx_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    self.session = ort.InferenceSession(self.path, sess_options=options, providers=["CPUExecutionProvider"])
    meta = self.session.get_modelmeta().custom_metadata_map
    names = meta["observation_names"].split(",")
    if names != STAND_OBSERVATIONS:
      raise ValueError(f"not a stand policy: actor observations {names}; expected {STAND_OBSERVATIONS}")
    if "observation_history_lengths" not in meta:
      raise ValueError("stand ONNX without observation_history_lengths: register it with ./train.sh stand --from")
    hist = sorted({int(round(v)) for v in _floats(meta["observation_history_lengths"])})
    if len(hist) != 1:
      raise ValueError(f"unexpected observation_history_lengths {meta['observation_history_lengths']}")
    joint_names = meta["joint_names"].split(",")
    j = len(joint_names)
    self.spec = PolicySpec(
      joint_names=joint_names,
      kp=_floats(meta["joint_stiffness"]),
      kd=_floats(meta["joint_damping"]),
      default_q=_floats(meta["default_joint_pos"]),
      action_scale=_floats(meta["action_scale"]),
      anchor_body="",
      body_names=[],
      history_length=hist[0],
      term_widths=[3, 3, j, j, j],
      goal_num_frames=0,
      goal_frame_stride=1,
      control_dt=float(meta.get("control_dt", DEFAULT_CONTROL_DT)),
      num_frames=1,
      obs_dim=hist[0] * (6 + 3 * j),
      run_path=meta.get("run_path", ""),
    )
    for key in ("kp", "kd", "default_q", "action_scale"):
      if getattr(self.spec, key).shape != (j,):
        raise ValueError(f"metadata {key} has wrong length")
    inputs = self.session.get_inputs()
    if len(inputs) != 1 or inputs[0].shape[-1] != self.spec.obs_dim:
      raise ValueError(f"ONNX inputs {[(i.name, i.shape) for i in inputs]} do not match obs width {self.spec.obs_dim}")
    self._input = inputs[0].name
    self._output = self.session.get_outputs()[0].name
    self.onnx_sha256 = _sha256(self.path)

  def act(self, obs: np.ndarray, time_step: int = 0) -> np.ndarray:
    out = self.session.run([self._output], {self._input: obs.astype(np.float32).reshape(1, -1)})
    return out[0][0].astype(np.float64)

  def q_target(self, action: np.ndarray) -> np.ndarray:
    return self.spec.default_q + action * self.spec.action_scale


def is_stand(policy) -> bool:
  return getattr(policy, "kind", "motion") == "stand"
