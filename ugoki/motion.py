'''
The 272-dim motion representation (22 body joints, 30 fps) and its conversion to joint rotations.

  [0:2] root velocity on the ground   [2:8] change of heading (6D rotation)
  [8:74] joint positions              [74:140] joint velocities            [140:272] joint rotations (6D)

Positions, velocities and rotations are relative to the root, without the heading.
The representation is that of https://github.com/Li-xingXiao/272-dim-Motion-Representation
'''
import numpy as np
import torch
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

DIM = 272
JOINTS = 22
FPS = 30
MAX_FRAMES = 360
POS, VEL, ROT = 8, 74, 140

# joints: 0 pelvis, 1/2 hips, 3 spine1, 4/5 knees, 6 spine2, 7/8 ankles, 9 spine3, 10/11 feet, 12 neck, 13/14 collars,
# 15 head, 16/17 shoulders, 18/19 elbows, 20/21 wrists
UPPER_BODY = [3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]


def smooth(x, window=7, order=3):
    '''Savitzky-Golay filter along time: removes the decoder's high-frequency jitter. x (..., T, 272)'''
    if x.shape[-2] < window:
        return x
    return savgol_filter(x, window, order, axis=-2).astype(x.dtype)


def splice(lower, upper):
    '''two motions (T, 272) -> the legs and the path of `lower` with the upper body of `upper`'''
    out = lower.copy()
    for j in UPPER_BODY:
        p, v, r = POS + 3 * j, VEL + 3 * j, ROT + 6 * j
        out[:, p:p + 3] = upper[:, p:p + 3] - upper[:, POS:POS + 3] + lower[:, POS:POS + 3]
        out[:, v:v + 3] = upper[:, v:v + 3] - upper[:, VEL:VEL + 3] + lower[:, VEL:VEL + 3]
        out[:, r:r + 6] = upper[:, r:r + 6]
    return out


def rotation_6d_to_matrix(d6):
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = torch.nn.functional.normalize(a1, dim=-1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack((b1, b2, torch.cross(b1, b2, dim=-1)), dim=-2)


def to_rotations(x):
    '''motion (T, 272) -> local joint rotations (T, 22, 4) as quaternions (x, y, z, w), pelvis positions (T, 3), y up'''
    x = torch.as_tensor(np.asarray(x), dtype=torch.float64)
    T = x.shape[0]
    rot = rotation_6d_to_matrix(x[:, ROT:].reshape(T, JOINTS, 6))
    diff = rotation_6d_to_matrix(x[:, 2:8])
    heading = [diff[0]]
    for r in diff[1:]:
        heading.append(r @ heading[-1])
    inv = torch.stack(heading).transpose(1, 2)
    rot[:, 0] = inv @ rot[:, 0]
    vel = torch.zeros(T, 3, dtype=x.dtype)
    vel[:, 0], vel[:, 2] = x[:, 0], x[:, 1]
    vel[1:] = (inv[:-1] @ vel[1:, :, None])[..., 0]
    root = torch.cumsum(vel, 0)
    root[:, 1] = x[:, POS + 1]  # height of the pelvis
    return Rotation.from_matrix(rot.reshape(-1, 3, 3).numpy()).as_quat().reshape(T, JOINTS, 4), root.numpy()
