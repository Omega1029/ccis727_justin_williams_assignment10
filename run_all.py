"""Single entry point: regenerate every output from scratch.

    uv run python run_all.py            # download (if needed) -> match -> evaluate -> PLY -> figures -> report
    uv run python run_all.py --no-report  # skip the PDF step (needs pandoc + headless Chrome)
    uv run python run_all.py --force-download
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from stereo import data, figures, pipeline, report

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MAIN_CONFIGS = ["Own-ZSAD-w11+LR", "CV-SGBM-w5"]  # used for depth maps and point clouds
REGION_FIG_CONFIGS = ["Own-SAD-w11", "Own-ZSAD-w11", "Own-ZSAD-w11+LR", "CV-SGBM-w5"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()

    if OUT.exists():
        shutil.rmtree(OUT)  # always regenerate from scratch
    OUT.mkdir(parents=True)

    scene_dir = data.prepare(ROOT, force=args.force_download)
    scene = data.load_scene(scene_dir)
    print(f"[scene] {scene.name} {scene.shape[1]}x{scene.shape[0]}  f={scene.f} px  "
          f"B={scene.baseline_m} m  doffs={scene.doffs} px  search d in [0, {scene.ndisp - 1}]")

    r = pipeline.run_experiments(scene, OUT, MAIN_CONFIGS)
    fig = OUT / "figures"
    figures.input_pair(scene, fig / "input_pair.png")
    figures.reference(scene, fig / "reference_mask.png")
    figures.disparity_grid(scene, r["disps"], r["results"], fig / "disparity_grid.png")
    figures.main_maps(scene, r["disps"], MAIN_CONFIGS, fig / "depth_maps.png")
    figures.pointcloud_views({n: OUT / "pointclouds" / f"{n}.ply" for n in MAIN_CONFIGS},
                             fig / "pointcloud_views.png")
    figures.regions(scene, r["disps"], REGION_FIG_CONFIGS, pipeline.REGIONS, fig / "regions.png")
    figures.tradeoff(r["results"], fig / "tradeoff.png")
    figures.depth_uncertainty(scene, fig / "depth_uncertainty.png")

    if args.no_report:
        report.write_markdown_tables(OUT)
    else:
        report.build(ROOT)
    print("[done] all outputs regenerated in", OUT)


if __name__ == "__main__":
    main()
