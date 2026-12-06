"""Procedural dental-arch generator (all units in millimetres).

The arch is a parabola in the XY plane. Each tooth is the upper half of an
ellipsoid placed along the arch; the gum is a flat strip that follows the arch.
This is a *toy* surface: it is NOT anatomically accurate and is meant only to
exercise registration and segmentation code without downloading any data.
"""
import numpy as np

N_TEETH = 14


def _arch_frame(t, a, b):
    """Position, unit tangent and unit normal of the arch at parameter t in [-1, 1]."""
    pos = np.stack([a * t, b * (1.0 - t ** 2)], axis=-1)
    tan = np.stack([np.full_like(t, a), -2.0 * b * t], axis=-1)
    tan = tan / np.linalg.norm(tan, axis=-1, keepdims=True)
    nor = np.stack([-tan[..., 1], tan[..., 0]], axis=-1)
    return pos, tan, nor


def make_arch(rng, n_points=2048):
    """Return points (n, 3) in mm and tooth labels (n,), 1 = tooth, 0 = gum."""
    a = rng.uniform(22.0, 28.0)          # half width
    b = rng.uniform(18.0, 26.0)          # depth
    t_c = np.linspace(-0.92, 0.92, N_TEETH)
    pos, tan, nor = _arch_frame(t_c, a, b)
    # incisors (front, |t| small) are narrower than molars (back, |t| large)
    width = 6.5 + 3.5 * np.abs(t_c) + rng.normal(0, 0.3, N_TEETH)
    depth = 6.0 + 3.0 * np.abs(t_c) + rng.normal(0, 0.3, N_TEETH)
    height = rng.uniform(5.0, 8.0, N_TEETH)

    n_tooth = int(0.6 * n_points)
    n_gum = n_points - n_tooth

    # --- teeth: random directions on the upper half of an ellipsoid
    idx = rng.integers(0, N_TEETH, n_tooth)
    d = rng.normal(size=(n_tooth, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    d[:, 2] = np.abs(d[:, 2])
    local = d * np.stack([width[idx] / 2, depth[idx] / 2, height[idx]], axis=1)
    xy = pos[idx] + local[:, :1] * tan[idx] + local[:, 1:2] * nor[idx]
    teeth = np.concatenate([xy, local[:, 2:3] + 1.0], axis=1)

    # --- gum: strip following the arch, slightly curved in z
    tg = rng.uniform(-1.0, 1.0, n_gum)
    posg, _, norg = _arch_frame(tg, a, b)
    off = rng.uniform(-7.0, 7.0, n_gum)
    xyg = posg + off[:, None] * norg
    zg = 0.02 * off ** 2 + rng.normal(0, 0.05, n_gum)
    gum = np.concatenate([xyg, zg[:, None]], axis=1)

    pts = np.concatenate([teeth, gum]).astype(np.float32)
    lab = np.concatenate([np.ones(n_tooth), np.zeros(n_gum)]).astype(np.int64)
    pts -= pts.mean(0, keepdims=True)
    return pts, lab


def _axis_rot(axis, ang):
    c, s = np.cos(ang), np.sin(ang)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def random_rigid(rng, max_yaw=40.0, max_tilt=15.0, max_shift=8.0):
    yaw = np.deg2rad(rng.uniform(-max_yaw, max_yaw))
    pit = np.deg2rad(rng.uniform(-max_tilt, max_tilt))
    rol = np.deg2rad(rng.uniform(-max_tilt, max_tilt))
    R = _axis_rot(2, yaw) @ _axis_rot(1, pit) @ _axis_rot(0, rol)
    t = rng.uniform(-max_shift, max_shift, 3)
    return R.astype(np.float32), t.astype(np.float32)


def make_pair(rng, n=512, noise=0.1, keep=(0.7, 1.0), **rigid_kw):
    """One registration sample: source cloud, partial noisy rigidly moved target, GT transform.

    target ~= R @ source_point + t, but the target is a *different random sample*
    of the same surface, has Gaussian noise, and a random cap of points removed
    (partial scan), so there are no point-to-point correspondences.
    """
    pts, _ = make_arch(rng, n_points=4 * n)
    src = pts[rng.choice(len(pts), n, replace=False)]
    tgt = pts[rng.choice(len(pts), n, replace=False)]
    R, t = random_rigid(rng, **rigid_kw)
    tgt = tgt @ R.T + t + rng.normal(0, noise, tgt.shape).astype(np.float32)
    # partial scan: drop points beyond a random plane
    direction = rng.normal(size=3)
    direction /= np.linalg.norm(direction)
    proj = (tgt - tgt.mean(0)) @ direction
    frac = rng.uniform(*keep)
    tgt = tgt[proj <= np.quantile(proj, frac)]
    # resample back to n points (with replacement) so batches have a fixed size
    tgt = tgt[rng.choice(len(tgt), n, replace=len(tgt) < n)]
    return src.astype(np.float32), tgt.astype(np.float32), R, t


def make_seg_sample(rng, n=1024, noise=0.05):
    pts, lab = make_arch(rng, n_points=n)
    R, _ = random_rigid(rng, max_yaw=20.0, max_tilt=8.0, max_shift=0.0)
    pts = pts @ R.T + rng.normal(0, noise, pts.shape).astype(np.float32)
    return pts.astype(np.float32), lab
