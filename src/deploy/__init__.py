"""Real-robot deployment of SuperMimic motion policies on the Unitree G1 (29-DoF).

Runtime dependencies are numpy, onnxruntime and pyyaml; unitree_sdk2py is
imported only by the real DDS interface. Kept Python 3.8 compatible so the same
code runs on the remote PC (main path) and on an onboard computer.
"""

__all__ = ["joint_map", "rotations", "policy", "observation", "state_machine", "safety"]
