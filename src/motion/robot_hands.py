"""G1 with dexterous hands instead of the rubber hands, for simulation and preview (the real G1 keeps its rubber
hands):

  revo2  BrainCo Revo2, 0.16 m, 6 driven joints: thumb turn, thumb bend and one bend per finger; the last joint of
         each finger follows at a fixed ratio and the fingers do not spread. Needs setup/revo2_hand.sh.
  wuji   Wuji Hand, 0.21 m (large on the G1), 20 driven joints. Needs setup/wuji_hand.sh.

Both hands use the G1 hand axes of wrist_yaw_link: x along the fingers, z to the thumb side, palm towards -y on the
left hand and +y on the right. The Revo2 is mounted as in Unitree's own G1 + Revo2 model, adapter included; for the
Wuji Hand the adapter is not modelled. The wrist link gets Unitree's mass without the rubber hand.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from robot import g1_model

SIDES = ("left", "right")
FLANGE = 0.0415  # x of the hand mount in wrist_yaw_link
# wrist_yaw_link without the rubber hand (0.170 kg lighter), from Unitree's g1_29dof_mode_15_brainco_hand.urdf:
# mass, centre of mass and xx yy zz xy xz yz inertia of the left side; y is mirrored on the right
WRIST = (0.08457647, (0.02200381568, 0.00049485096, 0.00053861123),
         (4.929128828e-5, 5.973338134e-5, 3.928083826e-5, -4.5735494e-7, 4.45867591e-6, 4.3217198e-7))
# Palm axes (columns) in the G1 hand axes; both models have z along the fingers and the palm towards +x
AXES = {"left": np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        "right": np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])}


def _show_visuals_only(spec):
    """Both models repeat every visual mesh (group 1) as a collision geom (group 0): hide those."""
    for geom in spec.geoms:
        if geom.group == 0:
            geom.group = 3


class Wuji:
    name = "wuji"
    palm_collides = True
    dir = ROOT / "models/wuji-hand"
    mount = {"left": (FLANGE + 0.009, 0.003, 0.0), "right": (FLANGE + 0.009, -0.003, 0.0)}  # palm starts 9 mm behind its origin
    joints = {s: tuple(f"{s}_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)) for s in SIDES}
    follow = {}
    # landmarks of every finger and the points of the robot finger that stand for them
    landmarks = {1: (1, 2, 3, 4), 2: (5, 6, 7, 8), 3: (9, 10, 11, 12), 4: (13, 14, 15, 16), 5: (17, 18, 19, 20)}
    bend = {f: tuple(4 * f - 4 + k for k in (0, 2, 3)) for f in range(2, 6)}  # bending joints of the four fingers
    bend_fit = (1.0, 0.0)
    tendon = {4 * f - 2: 4 * f - 1 for f in range(2, 6)}  # last joint: free, but bends with the middle one on people
    tip = {1: (-0.00105, 0.0002, 0.0313)}  # fingertip mesh origin in link4; the others share one value
    tip_other = (-0.00105, 0.0002, 0.0267)

    def points(self, side):
        return {f: [f"{side}_finger{f}_link2", f"{side}_finger{f}_link3", f"{side}_finger{f}_link4",
                    f"{side}_finger{f}_tip"] for f in range(1, 6)}

    def spec(self, side):
        spec = mujoco.MjSpec.from_file(str(_need(self.dir / f"mjcf/{side}.xml", self.name)))
        for mesh in spec.meshes:
            mesh.file = str(self.dir / "meshes" / side / mesh.file)
        spec.meshdir = ""
        _show_visuals_only(spec)
        for f in range(1, 6):
            spec.body(f"{side}_finger{f}_link4").add_body(name=f"{side}_finger{f}_tip",
                                                          pos=self.tip.get(f, self.tip_other))
        return spec, f"{side}_palm_link"


class Revo2:
    name = "revo2"
    palm_collides = False  # its collision mesh is the convex hull of the whole hollow palm
    dir = ROOT / "models/revo2-hand"
    mount = {s: (0.0591, 0.0, 0.0) for s in SIDES}
    fingers = ("thumb", "index", "middle", "ring", "pinky")
    joints = {s: (f"{s}_thumb_metacarpal_joint",
                  *(f"{s}_{f}_{k}_joint" for f in ("thumb", "index", "middle", "ring", "pinky") for k in ("proximal", "distal")))
              for s in SIDES}
    follow = {2: (1, 1.0945), 4: (3, 1.131), 6: (5, 1.267), 8: (7, 1.252), 10: (9, 1.271)}  # joint: (driver, ratio)
    # A finger has two segments: knuckle -> middle joint -> tip. The long thumb segment stands for two human ones.
    landmarks = {1: (1, 3, 4), 2: (5, 6, 8), 3: (9, 10, 12), 4: (13, 14, 16), 5: (17, 18, 20)}
    bend = {f: (2 * f - 1, 2 * f) for f in range(2, 6)}
    # Total bend of a finger that copies a human one (three joints) = slope * human + offset: two segments see less of
    # the bend, and the robot's last segment is already bent when the finger is straight. Fitted on reze.
    bend_fit = (0.79, np.radians(-20.0))
    tendon = {}

    def points(self, side):
        return {i + 1: [f"{side}_{f}_{k}_link" for k in ("proximal", "distal", "tip")] for i, f in enumerate(self.fingers)}

    def spec(self, side):
        path = _need(self.dir / f"urdf/revo2_{side}_hand.urdf", self.name)
        robot = ET.fromstring(path.read_text(encoding="utf-8").replace("package://revo2_description", str(self.dir)))
        compiler = ET.SubElement(ET.SubElement(robot, "mujoco"), "compiler")
        compiler.attrib.update(discardvisual="false", strippath="false", fusestatic="false", balanceinertia="true",
                               boundmass="1e-6", boundinertia="1e-9")
        # MuJoCo merges the root link into the world: give the palm a parent so that it stays a body
        ET.SubElement(robot, "link", name=f"{side}_mount")
        joint = ET.SubElement(robot, "joint", name=f"{side}_mount_joint", type="fixed")
        ET.SubElement(joint, "parent", link=f"{side}_mount")
        ET.SubElement(joint, "child", link=f"{side}_base_link")
        ratios = {j.get("name"): (j.find("mimic").get("joint"), float(j.find("mimic").get("multiplier")))
                  for j in robot.iter("joint") if j.find("mimic") is not None}
        names = self.joints[side]
        assert ratios == {names[j]: (names[i], r) for j, (i, r) in self.follow.items()}
        spec = mujoco.MjSpec.from_string(ET.tostring(robot, encoding="unicode"))
        _show_visuals_only(spec)
        for j, (i, r) in self.follow.items():  # MuJoCo drops the URDF's mimic joints
            spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT, name1=names[j],
                              name2=names[i], data=[0, r, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        return spec, f"{side}_base_link"

    def adapter(self, spec, wrist, side):
        spec.add_mesh(name=f"{side}_hand_adapter", file=str(_need(self.dir / f"g1_adapter/{side}_base2_link.STL", self.name)))
        body = wrist.add_body(name=f"{side}_hand_adapter", pos=[FLANGE, 0, 0], mass=0.02280635,
                              ipos=[-0.002834, 0, 0], inertia=[7.68e-6, 5.8e-6, 4.27e-6], explicitinertial=True)
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{side}_hand_adapter", contype=0, conaffinity=0, group=2)


HANDS = {h.name: h for h in (Revo2(), Wuji())}


def _need(path, name):
    if not path.is_file():
        raise SystemExit(f"{path} not found: run setup/{name}_hand.sh")
    return path


def load_hand(hand, side):
    """The hand alone, palm frame at the origin."""
    return hand.spec(side)[0].compile()


def load_g1(hand, floor=False):
    """G1 model with these hands: the 29 body joints keep their names, the finger joints are hand.joints."""
    return g1_spec(hand, floor).compile()


def g1_spec(hand=None, floor=False, keep_rubber=False):
    """MjSpec of load_g1. Without a hand, or with keep_rubber, the rubber hands are there (also)."""
    path = Path(g1_model.resolve_robot_xml())
    spec = mujoco.MjSpec.from_file(str(path))
    for mesh in spec.meshes:
        mesh.file = str((path.parent / spec.meshdir / mesh.file).resolve())
    spec.meshdir = ""
    if floor:
        g1_model._add_floor(spec)
    for side in SIDES if hand else ():
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for geom in list(wrist.geoms):
            if not keep_rubber and ("rubber_hand" in geom.meshname or "hand_collision" in geom.name):
                spec.delete(geom)
        mirror = 1 if side == "left" else -1
        mass, com, (xx, yy, zz, xy, xz, yz) = WRIST
        xy, yz = mirror * xy, mirror * yz
        moments, axes = np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        axes[:, 0] *= np.sign(np.linalg.det(axes))
        wrist.mass, wrist.ipos, wrist.inertia = mass, [com[0], mirror * com[1], com[2]], moments
        wrist.iquat = _quat(axes)
        if hasattr(hand, "adapter"):
            hand.adapter(spec, wrist, side)
        part, palm = hand.spec(side)
        for key in ("tolerance", "iterations", "integrator", "jacobian"):  # the robot's solver settings win
            setattr(part.option, key, getattr(spec.option, key))
        wrist.add_frame(pos=hand.mount[side], quat=_quat(AXES[side])).attach_body(part.body(palm), "", "")
    return spec


def _quat(rotation):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.asarray(rotation).reshape(-1))
    return quat


def joint_addresses(model, names):
    return np.array([model.joint(n).qposadr[0] for n in names])


def set_pose(model, data, row, fingers=None, names=()):
    """row: G1 CSV layout (root pos, quat xyzw, 29 joints). fingers: angles of the joints in names."""
    data.qpos[:] = 0
    data.qpos[:3], data.qpos[3:7] = row[:3], row[[6, 3, 4, 5]]
    data.qpos[joint_addresses(model, g1_model.G1_JOINT_NAMES)] = row[7:]
    if fingers is not None:
        data.qpos[joint_addresses(model, names)] = fingers


if __name__ == "__main__":
    for h in HANDS.values():
        if h.dir.is_dir():
            m = load_g1(h)
            print(f"G1 + {h.name}: {m.njnt - 1} joints, {m.body_mass.sum():.2f} kg")
