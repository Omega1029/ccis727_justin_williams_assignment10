"""Quantitative evaluation against Middlebury ground truth.

Evaluation mask (reference-valid): finite GT disparity AND mask0nocc.png == 255 (non-occluded).
A prediction is "accepted" if it is finite after the common post-processing (0 < d <= d_max).
  coverage_pct          = accepted & ref-valid / ref-valid
  mae_px, bad2_acc_pct  = computed over accepted & ref-valid pixels only
  bad2_all_pct          = (accepted with |err| > 2  +  ref-valid pixels with no estimate) / ref-valid
                          i.e. every missing estimate is counted as a failure.
"""

from __future__ import annotations

import numpy as np

BAD_THRESH = 2.0


def disparity_metrics(pred: np.ndarray, gt: np.ndarray, ref_valid: np.ndarray) -> dict:
    n_ref = int(ref_valid.sum())
    acc = ref_valid & np.isfinite(pred)
    n_acc = int(acc.sum())
    err = np.abs(pred[acc] - gt[acc])
    n_bad = int((err > BAD_THRESH).sum())
    return dict(
        n_ref_valid=n_ref,
        n_accepted=n_acc,
        n_rejected=n_ref - n_acc,
        coverage_pct=100.0 * n_acc / n_ref if n_ref else np.nan,
        mae_px=float(err.mean()) if n_acc else np.nan,
        rmse_px=float(np.sqrt((err ** 2).mean())) if n_acc else np.nan,
        bad2_acc_pct=100.0 * n_bad / n_acc if n_acc else np.nan,
        bad2_all_pct=100.0 * (n_bad + (n_ref - n_acc)) / n_ref if n_ref else np.nan,
    )


def depth_metrics(Z_pred: np.ndarray, Z_gt: np.ndarray, ref_valid: np.ndarray) -> dict:
    acc = ref_valid & np.isfinite(Z_pred) & np.isfinite(Z_gt)
    if not acc.any():
        return dict(depth_mae_m=np.nan, depth_median_abs_err_m=np.nan)
    e = np.abs(Z_pred[acc] - Z_gt[acc])
    return dict(depth_mae_m=float(e.mean()), depth_median_abs_err_m=float(np.median(e)))
