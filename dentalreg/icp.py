"""Point-to-point ICP in plain NumPy (brute-force nearest neighbours, trimmed for partial overlap)."""
import numpy as np


def _kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    H = (P - cp).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def icp(src, tgt, R0=None, t0=None, iters=30, trim=0.8):
    """Align src to tgt. Returns R, t such that R @ src_i + t ~ tgt. `trim` keeps the closest fraction."""
    R = np.eye(3) if R0 is None else R0.astype(np.float64)
    t = np.zeros(3) if t0 is None else t0.astype(np.float64)
    src = src.astype(np.float64)
    tgt = tgt.astype(np.float64)
    tt = (tgt ** 2).sum(1)
    for _ in range(iters):
        cur = src @ R.T + t
        d2 = (cur ** 2).sum(1)[:, None] + tt[None] - 2.0 * cur @ tgt.T
        nn = d2.argmin(1)
        dmin = d2[np.arange(len(cur)), nn]
        keep = dmin <= np.quantile(dmin, trim)
        dR, dt = _kabsch(cur[keep], tgt[nn[keep]])
        R, t = dR @ R, dR @ t + dt
    return R, t
