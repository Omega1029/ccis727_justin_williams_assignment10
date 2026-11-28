"""Correspondence: our own vectorized SAD/SSD block matcher + OpenCV StereoBM/StereoSGBM wrappers.

Convention: disparity d = x_left - x_right >= 0 for the LEFT (reference) image, so a left pixel
(x, y) corresponds to the right pixel (x - d, y). Every matcher returns a float32 HxW map in pixels
with NaN for "no accepted estimate" (invalid). No invalid pixel is ever dropped silently: the
evaluation counts NaNs against coverage.
"""

from __future__ import annotations

import numpy as np
import cv2


# ----------------------------------------------------------------------------------------------
# Our own matcher (NumPy only)
# ----------------------------------------------------------------------------------------------
def box_sum(img: np.ndarray, window: int) -> np.ndarray:
    """Sum over a window x window neighbourhood via an integral image (edge-replicated borders)."""
    r = window // 2
    p = np.pad(img, r, mode="edge").astype(np.float64)
    ii = np.zeros((p.shape[0] + 1, p.shape[1] + 1), dtype=np.float64)
    ii[1:, 1:] = p.cumsum(0).cumsum(1)
    H, W = img.shape
    s = ii[window:window + H, window:window + W] - ii[:H, window:window + W] \
        - ii[window:window + H, :W] + ii[:H, :W]
    return s.astype(np.float32)


def cost_volume(left: np.ndarray, right: np.ndarray, d_min: int, d_max: int, window: int,
                cost: str = "sad") -> np.ndarray:
    """Aggregated matching cost C[d - d_min, y, x] for the left image (inf where x - d < 0).

    Each disparity plane is computed with whole-image NumPy operations (shift, |.| or (.)^2,
    integral-image box sum); the only Python loop is over the D candidate disparities.
    """
    L = left.astype(np.float32)
    R = right.astype(np.float32)
    H, W = L.shape
    D = d_max - d_min + 1
    C = np.full((D, H, W), np.inf, dtype=np.float32)
    for i, d in enumerate(range(d_min, d_max + 1)):
        shifted = np.empty_like(R)
        if d > 0:
            shifted[:, d:] = R[:, :W - d]
            shifted[:, :d] = R[:, :1]  # replicate border; these columns are invalidated below
        else:
            shifted[:] = R
        diff = L - shifted
        pix = np.abs(diff) if cost == "sad" else diff * diff
        agg = box_sum(pix, window)
        agg[:, :d] = np.inf  # right-image match x - d would fall outside the image
        C[i] = agg
    return C


def wta(C: np.ndarray, d_min: int, subpixel: bool = True) -> np.ndarray:
    """Winner-take-all over the cost volume with optional parabolic sub-pixel refinement."""
    D, H, W = C.shape
    idx = np.argmin(C, axis=0)
    best = np.take_along_axis(C, idx[None], 0)[0]
    disp = (idx + d_min).astype(np.float32)
    if subpixel:
        im1 = np.clip(idx - 1, 0, D - 1)
        ip1 = np.clip(idx + 1, 0, D - 1)
        cm = np.take_along_axis(C, im1[None], 0)[0]
        cp = np.take_along_axis(C, ip1[None], 0)[0]
        denom = cm - 2 * best + cp
        ok = (idx > 0) & (idx < D - 1) & np.isfinite(cm) & np.isfinite(cp) & (denom > 0)
        delta = np.zeros_like(disp)
        delta[ok] = 0.5 * (cm[ok] - cp[ok]) / denom[ok]
        disp += np.clip(delta, -0.5, 0.5)
    disp[~np.isfinite(best)] = np.nan
    return disp


def right_disparity_from_volume(C: np.ndarray, d_min: int, subpixel: bool = True) -> np.ndarray:
    """Disparity for the RIGHT image reusing the same costs: C_R(y, xr, d) = C_L(y, xr + d, d)."""
    D, H, W = C.shape
    CR = np.full_like(C, np.inf)
    for i in range(D):
        d = i + d_min
        if d > 0:
            CR[i, :, :W - d] = C[i, :, d:]
        else:
            CR[i] = C[i]
    return wta(CR, d_min, subpixel)


def lr_check(disp_l: np.ndarray, disp_r: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """Left-right consistency: keep d_L(x) only if |d_L(x) - d_R(x - d_L(x))| <= tol."""
    H, W = disp_l.shape
    out = disp_l.copy()
    xs = np.arange(W)[None, :].repeat(H, 0)
    ys = np.arange(H)[:, None].repeat(W, 1)
    valid = np.isfinite(disp_l)
    xr = np.full_like(xs, -1)
    xr[valid] = np.rint(xs[valid] - disp_l[valid]).astype(int)
    inside = valid & (xr >= 0) & (xr < W)
    dr = np.full_like(disp_l, np.nan)
    dr[inside] = disp_r[ys[inside], xr[inside]]
    consistent = inside & np.isfinite(dr) & (np.abs(disp_l - dr) <= tol)
    out[~consistent] = np.nan
    return out


def mean_subtract(img: np.ndarray, k: int = 9) -> np.ndarray:
    """High-pass pre-filter: I - (k x k local mean). Removes additive brightness offsets between
    the views (approximate zero-mean SAD/SSD, similar in spirit to OpenCV's BM pre-filter)."""
    I = img.astype(np.float32)
    return I - box_sum(I, k) / float(k * k)


def own_block_matcher(left_gray, right_gray, d_min, d_max, window, cost="sad", subpixel=True,
                      lr_tol: float | None = None, zero_mean_k: int | None = None) -> np.ndarray:
    if zero_mean_k:
        left_gray, right_gray = mean_subtract(left_gray, zero_mean_k), mean_subtract(right_gray, zero_mean_k)
    C = cost_volume(left_gray, right_gray, d_min, d_max, window, cost)
    dl = wta(C, d_min, subpixel)
    if lr_tol is not None:
        dr = right_disparity_from_volume(C, d_min, subpixel)
        dl = lr_check(dl, dr, lr_tol)
    return dl


# ----------------------------------------------------------------------------------------------
# OpenCV comparison methods
# ----------------------------------------------------------------------------------------------
def opencv_num_disparities(d_max: int) -> int:
    """OpenCV requires numDisparities to be a positive multiple of 16."""
    return int(np.ceil((d_max + 1) / 16.0) * 16)


def make_stereobm(window: int, d_max: int):
    bm = cv2.StereoBM_create(numDisparities=opencv_num_disparities(d_max), blockSize=window)
    bm.setMinDisparity(0)
    params = dict(minDisparity=bm.getMinDisparity(), numDisparities=bm.getNumDisparities(),
                  blockSize=bm.getBlockSize(), preFilterType=bm.getPreFilterType(),
                  preFilterSize=bm.getPreFilterSize(), preFilterCap=bm.getPreFilterCap(),
                  textureThreshold=bm.getTextureThreshold(),
                  uniquenessRatio=bm.getUniquenessRatio(),
                  speckleWindowSize=bm.getSpeckleWindowSize(), speckleRange=bm.getSpeckleRange(),
                  disp12MaxDiff=bm.getDisp12MaxDiff())
    return bm, params


def make_stereosgbm(window: int, d_max: int, channels: int = 3):
    sgbm = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=opencv_num_disparities(d_max),
        blockSize=window,
        P1=8 * channels * window * window,
        P2=32 * channels * window * window,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM,
    )
    params = dict(minDisparity=sgbm.getMinDisparity(), numDisparities=sgbm.getNumDisparities(),
                  blockSize=sgbm.getBlockSize(), P1=sgbm.getP1(), P2=sgbm.getP2(),
                  disp12MaxDiff=sgbm.getDisp12MaxDiff(), uniquenessRatio=sgbm.getUniquenessRatio(),
                  speckleWindowSize=sgbm.getSpeckleWindowSize(),
                  speckleRange=sgbm.getSpeckleRange(), preFilterCap=sgbm.getPreFilterCap(),
                  mode="STEREO_SGBM_MODE_SGBM")
    return sgbm, params


def opencv_to_float(raw: np.ndarray, min_disparity: int = 0) -> np.ndarray:
    """OpenCV StereoBM/SGBM return int16 fixed point with 4 fractional bits: d = raw / 16.

    Invalid pixels are reported as (minDisparity - 1) * 16; we map them to NaN.
    """
    disp = raw.astype(np.float32) / 16.0
    disp[raw < min_disparity * 16] = np.nan
    return disp


# ----------------------------------------------------------------------------------------------
# Common post-processing applied identically to every method
# ----------------------------------------------------------------------------------------------
def restrict_to_allowed_range(disp: np.ndarray, d_max: int) -> np.ndarray:
    """Reject non-finite, zero/negative (infinite depth) and out-of-range (> d_max) disparities."""
    out = disp.astype(np.float32).copy()
    bad = ~np.isfinite(out) | (out <= 0) | (out > d_max)
    out[bad] = np.nan
    return out
