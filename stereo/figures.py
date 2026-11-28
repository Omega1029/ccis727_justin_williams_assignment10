"""All report figures (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from . import geometry  # noqa: E402
from .data import Scene  # noqa: E402

DPI = 150
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9})


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _disp_cmap():
    cm = plt.get_cmap("turbo").copy()
    cm.set_bad("black")
    return cm


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def input_pair(scene: Scene, path: Path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, img, t in zip(axs, (scene.left, scene.right), ("Left im0 (reference)", "Right im1")):
        ax.imshow(_rgb(img))
        for y in range(40, scene.shape[0], 80):
            ax.axhline(y, color="yellow", lw=0.6, alpha=0.8)
        ax.set_title(t)
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px]")
    fig.suptitle("Middlebury 2014 Adirondack (MiddEval3 quarter res., 718x496). "
                 "Yellow lines: rectified rows (epipolar lines are horizontal)", fontsize=8)
    _save(fig, path)


def reference(scene: Scene, path: Path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    gt = np.where(scene.valid_ref, scene.gt_disp, np.nan)
    im = axs[0].imshow(gt, cmap=_disp_cmap(), vmin=0, vmax=scene.ndisp - 1)
    fig.colorbar(im, ax=axs[0], label="disparity [px]", fraction=0.035)
    axs[0].set_title("Ground-truth disparity (evaluation mask only)")
    cat = np.zeros(scene.shape, np.uint8)  # 0 valid
    cat[scene.occluded_ref] = 1
    cat[~(scene.valid_ref | scene.occluded_ref)] = 2
    axs[1].imshow(cat, cmap=ListedColormap(["#d9d9d9", "#e6550d", "#000000"]), vmin=0, vmax=2,
                  interpolation="nearest")
    axs[1].set_title("Reference mask")
    axs[1].legend(handles=[Patch(color="#d9d9d9", label="valid: finite GT & non-occluded"),
                           Patch(color="#e6550d", label="occluded in right view (excluded)"),
                           Patch(color="#000000", label="no GT (excluded)")],
                  loc="lower left", fontsize=6, framealpha=0.9)
    for ax in axs:
        ax.set_xlabel("x [px]")
        ax.set_ylabel("y [px]")
    _save(fig, path)


def disparity_grid(scene: Scene, disps: dict, results: pd.DataFrame, path: Path):
    names = list(disps)
    n = len(names) + 1
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(10, 2.1 * rows))
    axs = axs.ravel()
    gt = np.where(scene.valid_ref, scene.gt_disp, np.nan)
    items = [("Ground truth", gt, None)] + [(k, disps[k], results.set_index("config").loc[k]) for k in names]
    for ax, (t, d, r) in zip(axs, items):
        im = ax.imshow(d, cmap=_disp_cmap(), vmin=0, vmax=scene.ndisp - 1)
        if r is not None:
            t = f"{t}\nbad2(all) {r.bad2_all_pct:.1f}%, cov {r.coverage_pct:.1f}%"
        ax.set_title(t, fontsize=7)
        ax.axis("off")
    for ax in axs[n:]:
        ax.axis("off")
    fig.colorbar(im, ax=axs.tolist(), label="disparity [px] (black = invalid / rejected)",
                 fraction=0.02, pad=0.01)
    _save(fig, path)


def main_maps(scene: Scene, disps: dict, names: list[str], path: Path):
    fig, axs = plt.subplots(len(names), 3, figsize=(10.5, 2.6 * len(names)))
    axs = np.atleast_2d(axs)
    for row, name in zip(axs, names):
        d = disps[name]
        Z, _ = geometry.disparity_to_depth(d, scene.f, scene.baseline_m, scene.doffs)
        im = row[0].imshow(d, cmap=_disp_cmap(), vmin=0, vmax=scene.ndisp - 1)
        fig.colorbar(im, ax=row[0], label="disparity d [px]", fraction=0.035)
        row[0].set_title(f"{name}: disparity")
        zc = plt.get_cmap("viridis_r").copy()
        zc.set_bad("black")
        im = row[1].imshow(Z, cmap=zc, vmin=1.4, vmax=3.4)
        fig.colorbar(im, ax=row[1], label="depth Z [m]", fraction=0.035)
        row[1].set_title(f"{name}: depth")
        err = np.abs(d - scene.gt_disp)
        cat = np.full(scene.shape, 4, np.uint8)  # outside evaluation mask
        valid = scene.valid_ref
        cat[valid & ~np.isfinite(d)] = 2
        cat[valid & np.isfinite(d) & (err <= 2)] = 0
        cat[valid & np.isfinite(d) & (err > 2)] = 1
        cat[~valid & ~np.isfinite(d)] = 3
        cmap = ListedColormap(["#d9d9d9", "#d7301f", "#000000", "#525252", "#9ecae1"])
        row[2].imshow(cat, cmap=cmap, vmin=0, vmax=4, interpolation="nearest")
        row[2].set_title(f"{name}: invalid/error mask")
        row[2].legend(handles=[Patch(color="#d9d9d9", label="accepted, |err|<=2"),
                               Patch(color="#d7301f", label="accepted, |err|>2"),
                               Patch(color="#000000", label="invalid (ref-valid px)"),
                               Patch(color="#525252", label="invalid (outside ref mask)"),
                               Patch(color="#9ecae1", label="accepted, outside ref mask")],
                      loc="lower left", fontsize=5, framealpha=0.9)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    _save(fig, path)


def _read_ply(path: Path):
    with open(path, "rb") as fh:
        n = 0
        while True:
            line = fh.readline()
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.strip() == b"end_header":
                break
        rec = np.frombuffer(fh.read(), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                              ("r", "u1"), ("g", "u1"), ("b", "u1")], count=n)
    return rec


def pointcloud_views(plys: dict, path: Path, max_points: int = 80000, seed: int = 0):
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(10, 3.6 * len(plys)))
    views = [("near-frontal view", 18, -72), ("top-down view (X-Z plane)", 85, -90)]
    k = 1
    for name, ply in plys.items():
        rec = _read_ply(ply)
        idx = rng.choice(len(rec), size=min(max_points, len(rec)), replace=False)
        r = rec[idx]
        X, Y, Z = r["x"], r["y"], r["z"]
        col = np.stack([r["r"], r["g"], r["b"]], 1) / 255.0
        for title, elev, azim in views:
            ax = fig.add_subplot(len(plys), 2, k, projection="3d")
            k += 1
            # plot (X, Z, -Y) so that "up" in the scene is up on the page
            ax.scatter(X, Z, -Y, c=col, s=0.8, linewidths=0)
            ax.set_xlabel("X [m] (right)")
            ax.set_ylabel("Z [m] (depth)")
            ax.set_zlabel("-Y [m] (up)")
            if elev > 60:  # top-down: the vertical axis points at the viewer, hide its ticks
                ax.set_zticks([])
                ax.set_zlabel("")
            ax.view_init(elev=elev, azim=azim)
            ax.set_box_aspect((np.ptp(X), np.ptp(Z), np.ptp(Y)))
            ax.set_title(f"{name}: {title}\n{len(rec)} points, {len(idx)} drawn", fontsize=8)
    _save(fig, path)


def regions(scene: Scene, disps: dict, names: list[str], region_boxes: dict, path: Path):
    fig, axs = plt.subplots(1, len(names) + 1, figsize=(11, 1.9))
    axs[0].imshow(_rgb(scene.left))
    colors = {"textured_map": "lime", "chair_back": "red"}
    for rname, (x0, y0, x1, y1) in region_boxes.items():
        for ax in axs:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colors.get(rname, "w"), lw=1.2))
        axs[0].text(x0 + 3, y0 + 14, rname, color=colors.get(rname, "w"), fontsize=6,
                    bbox=dict(fc="black", alpha=0.5, lw=0))
    axs[0].set_title("Fixed analysis regions")
    for ax, n in zip(axs[1:], names):
        err = np.abs(disps[n] - scene.gt_disp)
        e = np.where(scene.valid_ref, err, np.nan)
        e[scene.valid_ref & ~np.isfinite(disps[n])] = 99  # invalid shown at top of scale
        cm = plt.get_cmap("magma").copy()
        cm.set_bad("#7f7f7f")
        im = ax.imshow(np.minimum(e, 10), cmap=cm, vmin=0, vmax=10)
        ax.set_title(f"|error| {n}", fontsize=7)
    fig.colorbar(im, ax=axs.tolist(), label="|d - d_GT| [px]",
                 fraction=0.015, pad=0.01)
    for ax in axs:
        ax.set_xticks([])
        ax.set_yticks([])
    _save(fig, path)


def tradeoff(results: pd.DataFrame, path: Path):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    for _, r in results.iterrows():
        m = "o" if r.config.startswith("Own") else "s"
        for ax, ycol in zip(axs, ("bad2_acc_pct", "mae_px")):
            ax.scatter(r.coverage_pct, r[ycol], marker=m, s=18)
            ax.annotate(r.config, (r.coverage_pct, r[ycol]), fontsize=5.5, xytext=(3, 2),
                        textcoords="offset points")
    axs[0].set_ylabel("bad>2px among accepted [%]")
    axs[1].set_ylabel("MAE among accepted [px]")
    for ax in axs:
        ax.set_xlabel("coverage [% of reference-valid pixels]")
        ax.grid(alpha=0.3)
    fig.suptitle("Accuracy / coverage trade-off (circles: own NumPy matcher, squares: OpenCV)", fontsize=8)
    _save(fig, path)


def depth_uncertainty(scene: Scene, path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 3.0))
    Z = np.linspace(0.5, 12, 300)
    for f, B, lab in ((800.0, 0.12, "hand-calc rig f=800 px, B=0.12 m"),
                      (scene.f, scene.baseline_m, f"Adirondack rig f={scene.f:.0f} px, B={scene.baseline_m:.3f} m")):
        ax.plot(Z, Z ** 2 / (f * B), label=lab)
    for d in (24, 12):
        z = 800 * 0.12 / d
        ax.plot([z], [z ** 2 / (800 * 0.12)], "ko", ms=3)
        ax.annotate(f"d={d}px: Z={z:.1f} m, dZ={z**2/96:.3f} m", (z, z ** 2 / 96), fontsize=6,
                    xytext=(-90, 8), textcoords="offset points")
    ax.set_xlabel("depth Z [m]")
    ax.set_ylabel("|dZ| for 1 px disparity error [m]")
    ax.set_title("Depth uncertainty grows quadratically: dZ = Z^2/(fB)")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3)
    _save(fig, path)
