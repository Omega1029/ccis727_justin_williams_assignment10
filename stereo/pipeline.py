"""Run every correspondence configuration, evaluate, compute depth and export point clouds."""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

from . import evaluate, geometry, matching
from .data import Scene

ZM_K = 9  # local-mean window of the zero-mean pre-filter
REPEATS = 5  # runtime = median wall-clock time over this many runs

# Fixed image regions (x0, y0, x1, y1), chosen from image content before looking at any results.
REGIONS = {
    "textured_map": (70, 10, 280, 160),  # campus map poster: rich, non-repetitive texture
    "chair_back": (470, 10, 700, 215),  # uniform grey paint + repeated slats (textureless/repetitive)
}


@dataclass
class Config:
    name: str
    method: str
    window: int
    params: dict
    run: Callable[[], np.ndarray] = field(repr=False)


def write_pfm(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.flipud(np.nan_to_num(img, nan=np.inf)).astype("<f4")
    with open(path, "wb") as fh:
        fh.write(f"Pf\n{a.shape[1]} {a.shape[0]}\n-1.0\n".encode("ascii"))
        fh.write(a.tobytes())


def build_configs(scene: Scene) -> list[Config]:
    d_min, d_max = 0, scene.ndisp - 1  # allowed search range from calib.txt (ndisp)
    gl = cv2.cvtColor(scene.left, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(scene.right, cv2.COLOR_BGR2GRAY)
    cfgs: list[Config] = []
    for cost in ("sad", "ssd"):
        for w in (5, 11):
            p = dict(cost=cost.upper(), d_min=d_min, d_max=d_max, window=w, input="gray uint8->float32",
                     prefilter="none", subpixel="parabola", border="edge-replicate", lr_check="none")
            cfgs.append(Config(f"Own-{cost.upper()}-w{w}", f"own {cost.upper()} (NumPy)", w, p,
                               lambda c=cost, w=w: matching.own_block_matcher(gl, gr, d_min, d_max, w, c)))
    # Justified improvement 1: remove the measured brightness offset between the views by
    # subtracting a 9x9 local mean before SAD ("ZSAD").
    for w in (5, 11):
        p = dict(cost="SAD", d_min=d_min, d_max=d_max, window=w, input="gray uint8->float32",
                 prefilter=f"I - mean{ZM_K}x{ZM_K}(I)", subpixel="parabola", border="edge-replicate",
                 lr_check="none")
        cfgs.append(Config(f"Own-ZSAD-w{w}", "own zero-mean SAD (NumPy)", w, p,
                           lambda w=w: matching.own_block_matcher(gl, gr, d_min, d_max, w, "sad",
                                                                  zero_mean_k=ZM_K)))
    # Justified improvement 2: left-right consistency check (trade coverage for reliability)
    w = 11
    p = dict(cost="SAD", d_min=d_min, d_max=d_max, window=w, input="gray uint8->float32",
             prefilter=f"I - mean{ZM_K}x{ZM_K}(I)", subpixel="parabola", border="edge-replicate",
             lr_check="|dL - dR| <= 1 px")
    cfgs.append(Config(f"Own-ZSAD-w{w}+LR", "own zero-mean SAD + LR check (NumPy)", w, p,
                       lambda w=w: matching.own_block_matcher(gl, gr, d_min, d_max, w, "sad",
                                                              lr_tol=1.0, zero_mean_k=ZM_K)))
    for w in (5, 11):
        bm, p = matching.make_stereobm(w, d_max)
        p["input"] = "gray uint8"
        cfgs.append(Config(f"CV-BM-w{w}", "OpenCV StereoBM", w, p,
                           lambda bm=bm: matching.opencv_to_float(bm.compute(gl, gr), 0)))
    for w in (5, 11):
        sg, p = matching.make_stereosgbm(w, d_max, channels=3)
        p["input"] = "BGR uint8"
        cfgs.append(Config(f"CV-SGBM-w{w}", "OpenCV StereoSGBM", w, p,
                           lambda sg=sg: matching.opencv_to_float(sg.compute(scene.left, scene.right), 0)))
    return cfgs


def timed(fn: Callable[[], np.ndarray], repeats: int = REPEATS):
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times)), times


def run_experiments(scene: Scene, out: Path, main_cfgs: list[str]) -> dict:
    cv2.setNumThreads(1)  # single-threaded OpenCV so runtimes are comparable with NumPy code
    d_max = scene.ndisp - 1
    ref = scene.valid_ref
    occ = scene.occluded_ref
    Z_gt, _ = geometry.disparity_to_depth(np.where(ref, scene.gt_disp, np.nan), scene.f,
                                          scene.baseline_m, scene.doffs)
    rows, region_rows, param_rows, disps = [], [], [], {}
    for cfg in build_configs(scene):
        raw, t_med, t_all = timed(cfg.run)
        disp = matching.restrict_to_allowed_range(raw, d_max)
        disps[cfg.name] = disp
        write_pfm(out / "disparity" / f"{cfg.name}.pfm", disp)
        Z, _ = geometry.disparity_to_depth(disp, scene.f, scene.baseline_m, scene.doffs)
        m = evaluate.disparity_metrics(disp, scene.gt_disp, ref)
        m.update(evaluate.depth_metrics(Z, Z_gt, ref))
        # out-of-range estimates rejected by the common post-processing (documented, not hidden)
        n_out_of_range = int((np.isfinite(raw) & ((raw <= 0) | (raw > d_max)) & ref).sum())
        # behaviour in occluded pixels (GT exists, but the point is not visible in the right view)
        mo = evaluate.disparity_metrics(disp, scene.gt_disp, occ)
        rows.append(dict(config=cfg.name, method=cfg.method, window=cfg.window,
                         runtime_s=t_med, **m, n_rejected_out_of_range=n_out_of_range,
                         occ_accepted_pct=mo["coverage_pct"], occ_bad2_acc_pct=mo["bad2_acc_pct"]))
        for rname, (x0, y0, x1, y1) in REGIONS.items():
            sub = np.zeros_like(ref)
            sub[y0:y1, x0:x1] = True
            rm = evaluate.disparity_metrics(disp, scene.gt_disp, ref & sub)
            region_rows.append(dict(config=cfg.name, region=rname, **rm))
        param_rows.append(dict(config=cfg.name, runtimes_s=json.dumps([round(t, 4) for t in t_all]),
                               params=json.dumps(cfg.params)))
        print(f"[run] {cfg.name:16s} t={t_med:6.3f}s cov={m['coverage_pct']:6.2f}% "
              f"MAE={m['mae_px']:.3f}px bad2(acc)={m['bad2_acc_pct']:.2f}% bad2(all)={m['bad2_all_pct']:.2f}%")

    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False, float_format="%.4f")
    pd.DataFrame(region_rows).to_csv(out / "results_regions.csv", index=False, float_format="%.4f")
    pd.DataFrame(param_rows).to_csv(out / "parameters.csv", index=False)
    hand = pd.DataFrame(geometry.hand_calculation())
    hand.to_csv(out / "hand_calculation.csv", index=False, float_format="%.4f")

    # Depth + point clouds for the main configurations and for the ground truth itself
    clouds = {}
    rgb_img = cv2.cvtColor(scene.left, cv2.COLOR_BGR2RGB)
    for name in main_cfgs + ["GroundTruth"]:
        disp = np.where(ref, scene.gt_disp, np.nan) if name == "GroundTruth" else disps[name]
        Z, _ = geometry.disparity_to_depth(disp, scene.f, scene.baseline_m, scene.doffs)
        pts, valid = geometry.back_project(Z, scene.f, scene.cx0, scene.cy)
        ply = out / "pointclouds" / f"{name}.ply"
        geometry.write_ply(ply, pts, rgb_img[valid])
        clouds[name] = dict(ply=str(ply.relative_to(out.parent)), n_points=int(len(pts)),
                            z_min_m=float(np.nanmin(Z)), z_max_m=float(np.nanmax(Z)),
                            z_median_m=float(np.nanmedian(Z)))
        print(f"[ply] {ply} ({len(pts)} points)")

    # Photometric check: warp the right image to the left with the GT disparity and compare
    gl = cv2.cvtColor(scene.left, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(scene.right, cv2.COLOR_BGR2GRAY).astype(np.float32)
    H, W = gl.shape
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    xr = np.where(ref, xs - np.nan_to_num(scene.gt_disp, posinf=0.0), 0).astype(np.float32)
    warped = cv2.remap(gr, xr, ys, cv2.INTER_LINEAR)
    photo_diff = (gl - warped)[ref]

    gt_d = scene.gt_disp[ref]
    Zg = Z_gt[ref]
    summary = dict(
        scene=scene.name, width=scene.shape[1], height=scene.shape[0],
        f_px=scene.f, cx0_px=scene.cx0, cx1_px=scene.cx1, cy_px=scene.cy, doffs_px=scene.doffs,
        baseline_m=scene.baseline_m, ndisp=scene.ndisp, vmin=scene.vmin, vmax=scene.vmax,
        search_d_min=0, search_d_max=d_max,
        opencv_num_disparities=matching.opencv_num_disparities(d_max),
        n_pixels=int(ref.size), n_ref_valid=int(ref.sum()), n_occluded=int(occ.sum()),
        n_no_gt=int((~np.isfinite(scene.gt_disp) | (scene.nocc_mask == 0)).sum()),
        ref_valid_pct=100.0 * ref.sum() / ref.size,
        gt_disp_min=float(gt_d.min()), gt_disp_max=float(gt_d.max()),
        gt_z_min_m=float(Zg.min()), gt_z_max_m=float(Zg.max()), gt_z_median_m=float(np.median(Zg)),
        dZ_1px_at_gt_zmin_m=float(Zg.min() ** 2 / (scene.f * scene.baseline_m)),
        dZ_1px_at_gt_zmax_m=float(Zg.max() ** 2 / (scene.f * scene.baseline_m)),
        dZ_1px_at_gt_zmed_m=float(np.median(Zg) ** 2 / (scene.f * scene.baseline_m)),
        photometric_mean_signed_diff=float(photo_diff.mean()),
        photometric_mean_abs_diff=float(np.abs(photo_diff).mean()),
        mean_gray_left=float(gl.mean()), mean_gray_right=float(gr.mean()),
        zero_mean_k=ZM_K,
        repeats=REPEATS, opencv_threads=cv2.getNumThreads(), opencv_version=cv2.__version__,
        numpy_version=np.__version__, python=platform.python_version(),
        cpu=platform.processor() or platform.machine(), regions=REGIONS, clouds=clouds,
        main_configs=main_cfgs,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return dict(results=res, disps=disps, summary=summary, Z_gt=Z_gt)
