"""Download and prepare the Middlebury 2014 / MiddEval3 quarter-resolution "Adirondack" pair.

Source: https://vision.middlebury.edu/stereo/submit3/  (training set, quarter resolution "Q").
Terms (https://vision.middlebury.edu/stereo/data/): "We grant permission to use and publish all
images and disparity maps on this website. However, if you use our datasets, we request that you
cite the appropriate paper(s)" -- for the 2014 datasets that is Scharstein et al., GCPR 2014.

The Q images are used at their native resolution (718 x 496); no resizing is performed, so the
calibration in calib.txt (already scaled by Middlebury to quarter resolution) is used unchanged.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

BASE_URL = "https://vision.middlebury.edu/stereo/submit3/zip/"
ZIPS = {
    "data": "MiddEval3-data-Q.zip",  # im0.png, im1.png, calib.txt
    "gt": "MiddEval3-GT0-Q.zip",  # disp0GT.pfm, mask0nocc.png
}
SCENE = "Adirondack"
SCENE_FILES = {
    "data": ["im0.png", "im1.png", "calib.txt"],
    "gt": ["disp0GT.pfm", "mask0nocc.png"],
}


@dataclass
class Scene:
    name: str
    left: np.ndarray  # HxWx3 uint8, BGR (OpenCV order)
    right: np.ndarray
    gt_disp: np.ndarray  # HxW float32, inf where unknown
    nocc_mask: np.ndarray  # HxW uint8: 255 non-occluded, 128 occluded, 0 no GT
    f: float  # focal length [px] (fx == fy)
    cx0: float  # principal point x of left camera [px]
    cx1: float  # principal point x of right camera [px]
    cy: float  # principal point y [px]
    doffs: float  # x-difference of principal points, doffs = cx1 - cx0 [px]
    baseline_m: float  # baseline [m]
    ndisp: int  # upper bound on disparity given by dataset (search range 0..ndisp-1)
    vmin: int
    vmax: int
    calib_raw: dict

    @property
    def shape(self):
        return self.gt_disp.shape

    @property
    def valid_ref(self) -> np.ndarray:
        """Exact evaluation mask: finite GT disparity AND non-occluded (mask0nocc == 255)."""
        return np.isfinite(self.gt_disp) & (self.nocc_mask == 255)

    @property
    def occluded_ref(self) -> np.ndarray:
        """Finite GT, but occluded in the right view (mask0nocc == 128)."""
        return np.isfinite(self.gt_disp) & (self.nocc_mask == 128)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "stereo-course-assignment/0.1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
        shutil.copyfileobj(r, fh)
    tmp.rename(dest)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare(root: Path, force: bool = False) -> Path:
    """Download the two MiddEval3 Q zips (if needed) and extract the Adirondack files.

    Returns the directory holding the prepared scene files.
    """
    raw = root / "data" / "raw"
    out = root / "data" / SCENE.lower()
    out.mkdir(parents=True, exist_ok=True)
    needed = [out / f for fs in SCENE_FILES.values() for f in fs]
    if not force and all(p.exists() for p in needed):
        print(f"[data] prepared files already present in {out}")
        return out
    for key, zname in ZIPS.items():
        zpath = raw / zname
        if force or not zpath.exists():
            print(f"[data] downloading {BASE_URL + zname}")
            _download(BASE_URL + zname, zpath)
        with zipfile.ZipFile(zpath) as zf:
            for fname in SCENE_FILES[key]:
                member = f"MiddEval3/trainingQ/{SCENE}/{fname}"
                with zf.open(member) as src, open(out / fname, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    with open(out / "SHA256SUMS", "w") as fh:
        for p in needed:
            fh.write(f"{sha256(p)}  {p.name}\n")
    print(f"[data] extracted {SCENE} to {out}")
    return out


def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as fh:
        header = fh.readline().strip()
        if header != b"Pf":
            raise ValueError(f"{path}: expected single-channel PFM, got {header!r}")
        w, h = map(int, fh.readline().split())
        scale = float(fh.readline())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(fh, dtype=endian + "f4", count=w * h)
    # PFM stores rows bottom-to-top
    return np.flipud(data.reshape(h, w)).astype(np.float32)


def read_calib(path: Path) -> dict:
    calib = {}
    for line in Path(path).read_text().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v.startswith("["):
            rows = [list(map(float, r.split())) for r in v.strip("[]").split(";")]
            calib[k] = np.array(rows)
        else:
            calib[k] = float(v)
    return calib


def load_scene(scene_dir: Path) -> Scene:
    c = read_calib(scene_dir / "calib.txt")
    K0, K1 = c["cam0"], c["cam1"]
    left = cv2.imread(str(scene_dir / "im0.png"), cv2.IMREAD_COLOR)
    right = cv2.imread(str(scene_dir / "im1.png"), cv2.IMREAD_COLOR)
    gt = read_pfm(scene_dir / "disp0GT.pfm")
    mask = cv2.imread(str(scene_dir / "mask0nocc.png"), cv2.IMREAD_UNCHANGED)
    assert left.shape[:2] == gt.shape == mask.shape == (int(c["height"]), int(c["width"]))
    assert abs(K0[0, 0] - K0[1, 1]) < 1e-6
    assert abs(c["doffs"] - (K1[0, 2] - K0[0, 2])) < 1e-2, "doffs should equal cx1 - cx0"
    return Scene(
        name=SCENE,
        left=left,
        right=right,
        gt_disp=gt,
        nocc_mask=mask,
        f=float(K0[0, 0]),
        cx0=float(K0[0, 2]),
        cx1=float(K1[0, 2]),
        cy=float(K0[1, 2]),
        doffs=float(c["doffs"]),
        baseline_m=float(c["baseline"]) / 1000.0,  # calib.txt baseline is in mm
        ndisp=int(c["ndisp"]),
        vmin=int(c["vmin"]),
        vmax=int(c["vmax"]),
        calib_raw=c,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = ap.parse_args()
    d = prepare(Path(__file__).resolve().parents[1], force=args.force)
    s = load_scene(d)
    print(f"{s.name}: {s.shape[1]}x{s.shape[0]} f={s.f} px B={s.baseline_m} m doffs={s.doffs} px "
          f"ndisp={s.ndisp} valid_ref={int(s.valid_ref.sum())}")
