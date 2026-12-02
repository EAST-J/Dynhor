"""Per-frame object poses with GSplat's camera adjustment convention."""

import torch
from torch import nn
from torch.nn import functional as F


class ObjectPoseRefiner(nn.Module):
    """Learn a translation and a 6D rotation residual for each training frame."""

    def __init__(self, num_frames):
        super().__init__()
        self.deltas = nn.Parameter(torch.zeros(num_frames, 9))
        self.register_buffer("identity_6d", torch.tensor([1., 0., 0., 0., 1., 0.]))

    def forward(self, T_co, frame_index):
        translation, rotation_6d = self.deltas[frame_index].split((3, 6), dim=-1)
        a1, a2 = (rotation_6d + self.identity_6d).chunk(2, dim=-1)
        b1 = F.normalize(a1, dim=-1)
        b2 = F.normalize(a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1, dim=-1)
        b3 = torch.cross(b1, b2, dim=-1)
        rotation = torch.stack((b1, b2, b3), dim=-2)

        # GSplat adjusts camera-to-object as T_oc @ Delta. Inverting gives Delta^-1 @ T_co.
        R_inv = rotation.transpose(-1, -2)
        R = R_inv @ T_co[..., :3, :3]
        t = R_inv @ (T_co[..., :3, 3] - translation).unsqueeze(-1)
        return torch.cat((torch.cat((R, t), dim=-1), T_co[..., 3:, :]), dim=-2)
