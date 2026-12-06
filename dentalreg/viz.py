"""Tiny OpenCV-only renderer: top-view (XY) scatter plots saved as PNG."""
import numpy as np
import cv2

COLORS = {"blue": (230, 120, 40), "red": (50, 50, 230), "green": (60, 170, 60), "gray": (150, 150, 150)}


def scatter(canvas, pts, color, scale, origin, r=2):
    for x, y in pts[:, :2]:
        cv2.circle(canvas, (int(origin[0] + x * scale), int(origin[1] - y * scale)), r, COLORS[color], -1, cv2.LINE_AA)


def save_registration_figure(path, src, tgt, pred, title):
    size, scale = 420, 6.0
    panels = []
    for name, layers in [("input", [(tgt, "red"), (src, "blue")]), ("aligned", [(tgt, "red"), (pred, "green")])]:
        c = np.full((size, size, 3), 255, np.uint8)
        for pts, col in layers:
            scatter(c, pts, col, scale, (size / 2, size / 2))
        cv2.putText(c, name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        panels.append(c)
    out = np.concatenate(panels, axis=1)
    cv2.putText(out, title, (10, size - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, out)


def save_segmentation_figure(path, pts, truth, pred):
    size, scale = 420, 6.0
    panels = []
    for name, lab in [("ground truth", truth), ("prediction", pred)]:
        c = np.full((size, size, 3), 255, np.uint8)
        scatter(c, pts[lab == 0], "gray", scale, (size / 2, size / 2))
        scatter(c, pts[lab == 1], "red", scale, (size / 2, size / 2))
        cv2.putText(c, name + " (red = tooth)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        panels.append(c)
    cv2.imwrite(path, np.concatenate(panels, axis=1))
