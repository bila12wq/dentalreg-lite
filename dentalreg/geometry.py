import numpy as np
import torch


def rot6d_to_matrix(x):
    """(B, 6) -> (B, 3, 3) rotation matrices (Zhou et al., 2019 continuous 6D representation)."""
    a1, a2 = x[:, :3], x[:, 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=1)
    b2 = torch.nn.functional.normalize(a2 - (b1 * a2).sum(1, keepdim=True) * b1, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=2)


def rotation_error_deg(R_a, R_b):
    """Geodesic angle between two sets of rotations, numpy (B,3,3)."""
    M = np.einsum('bij,bkj->bik', R_a, R_b)
    cos = np.clip((np.trace(M, axis1=1, axis2=2) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cos))


def apply(R, t, pts):
    """numpy: R (3,3), t (3,), pts (n,3)."""
    return pts @ R.T + t
