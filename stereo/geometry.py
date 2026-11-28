"""Disparity -> depth -> 3-D points, PLY export, and the hand calculation.

Camera frame (left / reference camera, OpenCV convention): origin at the left camera centre,
+X to the right, +Y down, +Z forward along the optical axis, all in metres.

For Middlebury, the two rectified cameras have different principal points (cx1 - cx0 = doffs), so
the true disparity between the image planes is d + doffs and

    Z = f * B / (d + doffs)          X = (x - cx0) * Z / f          Y = (y - cy) * Z / f
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def disparity_to_depth(disp: np.ndarray, f: float, baseline_m: float, doffs: float = 0.0):
    """Return depth [m] (NaN where invalid) and the validity mask used before division."""
    valid = np.isfinite(disp) & (disp > 0) & ((disp + doffs) > 0)
    Z = np.full(disp.shape, np.nan, dtype=np.float64)
    Z[valid] = f * baseline_m / (disp[valid].astype(np.float64) + doffs)
    return Z, valid


def back_project(Z: np.ndarray, f: float, cx: float, cy: float):
    H, W = Z.shape
    xs, ys = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    valid = np.isfinite(Z)
    X = (xs - cx) * Z / f
    Y = (ys - cy) * Z / f
    pts = np.stack([X[valid], Y[valid], Z[valid]], axis=1)
    return pts, valid


def write_ply(path: Path, pts: np.ndarray, rgb: np.ndarray) -> None:
    """Binary little-endian PLY with float32 x,y,z [m] and uchar r,g,b."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(pts)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment units: metres; frame: left camera, +X right, +Y down, +Z forward\n"
        "comment source: Middlebury 2014 Adirondack (MiddEval3 Q), Scharstein et al. GCPR 2014\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii"))
        fh.write(rec.tobytes())


def read_ply_vertex_count(path: Path) -> int:
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b"element vertex"):
                return int(line.split()[-1])
            if line.strip() == b"end_header":
                break
    raise ValueError("no vertex element")


def hand_calculation(f: float = 800.0, B: float = 0.12, disparities=(24, 12, 2)):
    """Z = fB/d and the effect of a one-pixel disparity error (first-order and exact)."""
    rows = []
    for d in disparities:
        Z = f * B / d
        rows.append(dict(
            f_px=f, B_m=B, d_px=d, Z_m=Z,
            dZ_first_order_m=Z ** 2 / (f * B),  # |dZ/dd| * 1 px = fB/d^2 = Z^2/(fB)
            Z_at_d_plus_1_m=f * B / (d + 1),
            Z_at_d_minus_1_m=f * B / (d - 1),
            err_d_plus_1_m=f * B / (d + 1) - Z,
            err_d_minus_1_m=f * B / (d - 1) - Z,
            rel_err_first_order_pct=100 * Z / (f * B),
        ))
    return rows
