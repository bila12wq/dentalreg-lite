import numpy as np


def chamfer_rmse(a, b):
    """Symmetric RMS nearest-neighbour distance (mm) between clouds a (n,3), b (m,3)."""
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    d2 = np.maximum(d2, 0)
    return float(np.sqrt(0.5 * (d2.min(1).mean() + d2.min(0).mean())))
