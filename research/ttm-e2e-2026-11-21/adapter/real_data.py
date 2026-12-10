"""Task C world poses, G1 sole contacts and resampling on a 50 Hz time axis."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import normalize

from .data import MotionClip, frame_times, speaking_mask
from .motion import FIELD_WIDTHS, FPS, G1_JOINT_NAMES, MotionFields, world_to_motion


G1_XML = (Path(__file__).resolve().parents[1] / "official-research/dependency/mjlab/src/mjlab"
          / "asset_zoo/robots/unitree_g1/xmls/g1.xml")
BODY_NAMES = ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")
CONTACT_HEIGHT_M = 0.025
CONTACT_SPEED_M_S = 0.10


def quaternion_matrix(quat: Tensor) -> Tensor:
    """Active root-to-world rotation for a wxyz quaternion."""
    w, x, y, z = normalize(quat, dim=-1).unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), dim=-1).unflatten(-1, (3, 3))


def _slerp(first: Tensor, second: Tensor, weight: Tensor) -> Tensor:
    first, second = normalize(first, dim=-1), normalize(second, dim=-1)
    dot = (first * second).sum(dim=-1, keepdim=True)
    second = torch.where(dot < 0, -second, second)
    angle = dot.abs().clamp(max=1).acos()
    denominator = angle.sin().clamp_min(1e-8)
    spherical = (((1-weight)*angle).sin() * first + (weight*angle).sin() * second) / denominator
    return normalize(torch.where(dot.abs() > 0.9995, torch.lerp(first, second, weight), spherical), dim=-1)


def _name_indices(names, required):
    names = [s.decode() if isinstance(s, bytes) else str(s) for s in names.tolist()]
    if len(set(names)) != len(names):
        raise ValueError("duplicate names in Task C archive")
    return [names.index(key) for key in required]


@dataclass
class G1Recording:
    joints: Tensor        # [T,29], adapter order
    positions: Tensor     # [T,3,3], pelvis, left and right ankle roll body origins
    quaternions: Tensor   # [T,3,4], wxyz, same bodies

    def resample(self, source_seconds: Tensor):
        """Interpolate world poses first, so rates and contact speeds follow the new clock."""
        if source_seconds.ndim != 1 or not len(source_seconds) or not torch.isfinite(source_seconds).all():
            raise ValueError("expected a nonempty finite vector of source times")
        if (source_seconds.diff() < 0).any() or source_seconds.min() < 0 or source_seconds.max() > len(self.joints)/FPS:
            raise ValueError("source times must be ordered and within the clip")
        index = (source_seconds * FPS).clamp(max=len(self.joints)-1)
        left = index.floor().long()
        right = (left + 1).clamp(max=len(self.joints)-1)
        weight = (index - left).to(self.joints.dtype)[:, None]
        return G1Recording(torch.lerp(self.joints[left], self.joints[right], weight),
                           torch.lerp(self.positions[left], self.positions[right], weight[:, None]),
                           _slerp(self.quaternions[left], self.quaternions[right], weight[:, None]))

    def to_clip(self, thinker_reply=None, talker_hidden=None, *, is_speaking=None,
                height_limit=CONTACT_HEIGHT_M, speed_limit=CONTACT_SPEED_M_S, xml=G1_XML) -> MotionClip:
        rotations = quaternion_matrix(self.quaternions)
        motion = world_to_motion(self.joints, self.positions[:, 0], rotations[:, 0])
        contacts = sole_contacts(self.positions[:, 1:], rotations[:, 1:], xml=xml,
                                 height_limit=height_limit, speed_limit=speed_limit)
        return MotionClip(thinker_reply, talker_hidden, motion, foot_contacts=contacts, is_speaking=is_speaking)


def load_g1(path: Path | str) -> G1Recording:
    with np.load(path, allow_pickle=False) as z:
        if float(z["fps"].item()) != FPS:
            raise ValueError("expected a 50 Hz G1 recording")
        names, bodies = z["joint_names"], z["body_names"]
        joint_idx, body_idx = _name_indices(names, G1_JOINT_NAMES), _name_indices(bodies, BODY_NAMES)
        joints, xyz, quat = z["joint_pos"], z["body_pos_w"], z["body_quat_w"]
        frames = len(joints)
        if (not frames or joints.shape != (frames, len(names)) or xyz.shape != (frames, len(bodies), 3)
                or quat.shape != (frames, len(bodies), 4)):
            raise ValueError("Task C world arrays and names have incompatible shapes")
        recording = G1Recording(*(torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
                                  for arr in (joints[:, joint_idx], xyz[:, body_idx], quat[:, body_idx])))
    if not all(t.isfinite().all() for t in (recording.joints, recording.positions, recording.quaternions)):
        raise ValueError("nonfinite G1 poses")
    if ((recording.quaternions.norm(dim=-1) - 1).abs() > 0.01).any():
        raise ValueError("expected unit body quaternions in wxyz order")
    return recording


def sole_kinematics(positions: Tensor, rotations: Tensor, *, xml=G1_XML) -> tuple[Tensor, Tensor]:
    """Sole heights [T,2] and previous contact point world velocities [T-1,2,3]."""
    model = ElementTree.parse(xml)
    default_radius = float(model.find(".//default[@class='foot_capsule']/geom").attrib["size"])
    sole_height, velocity = [], []
    for side, body_name in enumerate(BODY_NAMES[1:]):
        geoms = model.findall(f".//body[@name='{body_name}']/geom[@class='foot_capsule']")
        if not geoms:
            raise ValueError(f"no sole capsules on {body_name}")
        centers = positions.new_tensor([list(map(float, g.attrib["fromto"].split())) for g in geoms]).reshape(-1, 3)
        radii = positions.new_tensor([float(g.get("size", default_radius)) for g in geoms]).repeat_interleave(2)
        pos, rot = positions[:, side], rotations[:, side]
        heights = pos[:, 2:3] + rot[:, 2, :] @ centers.T - radii
        height, lowest = heights.min(dim=1)
        # Local material point touching the bottom of the chosen spherical cap at the previous pose.
        marker = centers[lowest[:-1]] - radii[lowest[:-1], None] * rot[:-1, 2, :]
        delta = pos.diff(dim=0) + (rot.diff(dim=0) @ marker.unsqueeze(-1)).squeeze(-1)
        sole_height.append(height)
        velocity.append(delta * FPS)
    return torch.stack(sole_height, dim=1), torch.stack(velocity, dim=1)


def sole_contacts(positions: Tensor, rotations: Tensor, *, height_limit=CONTACT_HEIGHT_M, speed_limit=CONTACT_SPEED_M_S,
                  xml=G1_XML) -> Tensor:
    """[T,2] bool for intervals ending at t. Track a single material point through each interval."""
    if not (np.isfinite(height_limit) and np.isfinite(speed_limit) and height_limit >= 0 and speed_limit >= 0):
        raise ValueError("contact thresholds must be finite and nonnegative")
    height, velocity = sole_kinematics(positions, rotations, xml=xml)
    contacts = torch.zeros(positions.shape[:2], dtype=torch.bool, device=positions.device)
    contacts[1:] = (height[:-1] <= height_limit) & (height[1:] <= height_limit) & (velocity.norm(dim=-1) <= speed_limit)
    return contacts


def main():
    parser = argparse.ArgumentParser(description="Pack the original Task C motion, sole contacts and speaking mask.")
    parser.add_argument("motion", type=Path)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--height-limit", type=float, default=CONTACT_HEIGHT_M)
    parser.add_argument("--speed-limit", type=float, default=CONTACT_SPEED_M_S)
    args = parser.parse_args()
    if args.output.resolve() in {args.motion.resolve(), args.transcript.resolve()}:
        parser.error("output must be a separate NPZ")
    recording = load_g1(args.motion)
    content = args.transcript.read_bytes()
    source = json.loads(content)
    if abs(source["duration"] - len(recording.joints)/FPS) > 1e-6:
        raise ValueError("original motion and transcript durations disagree")
    speaking = speaking_mask(source["sentences"], frame_times(source["duration"]))
    clip = recording.to_clip(is_speaking=speaking, height_limit=args.height_limit, speed_limit=args.speed_limit)
    with args.motion.open("rb") as file:
        source_hash = hashlib.file_digest(file, "sha256").hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        staged = Path(folder) / "packed.npz"
        np.savez_compressed(staged, fps=FPS, joint_names=G1_JOINT_NAMES, motion=clip.motion.numpy(),
                            field_names=MotionFields._fields, field_widths=FIELD_WIDTHS,
                            foot_contacts=clip.foot_contacts.numpy(), is_speaking=speaking.numpy(),
                            initial_root_position=recording.positions[0, 0].numpy(),
                            initial_root_quat_wxyz=recording.quaternions[0, 0].numpy(),
                            foot_order=["left", "right"], height_limit_m=args.height_limit,
                            speed_limit_m_s=args.speed_limit, source_motion_sha256=source_hash,
                            transcript_sha256=hashlib.sha256(content).hexdigest())
        staged.replace(args.output)
    print(f"{clip.frames} frames; contacts L/R {clip.foot_contacts.sum(0).tolist()}; "
          f"speaking {speaking.sum().item()} frames; {args.output}")


if __name__ == "__main__":
    main()
