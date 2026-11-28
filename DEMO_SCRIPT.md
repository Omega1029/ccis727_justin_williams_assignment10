# Demo video script (target 2:30, max 3:00)

Record your screen with a terminal, a file browser / image viewer, and a point-cloud viewer
(MeshLab, CloudCompare, or `uv run python -c "import open3d as o3d; o3d.visualization.draw_geometries([o3d.io.read_point_cloud('outputs/pointclouds/CV-SGBM-w5.ply')])"`
if you install open3d separately). Speak the narration; numbers come from `outputs/results.csv`
and should be read off the screen, not from memory.

| time | show on screen | say |
|---|---|---|
| 0:00–0:15 | README.md top | "This is my Assignment 10 stereo pipeline. It turns the rectified Middlebury 2014 Adirondack pair into disparity, metric depth and a coloured point cloud, and evaluates everything against ground truth." |
| 0:15–0:40 | terminal: `uv sync` then `uv run python run_all.py` (let the `[run]` lines scroll) | "One command rebuilds everything from scratch: it downloads the data, runs my NumPy SAD/SSD block matcher and OpenCV StereoBM and SGBM at window sizes 5 and 11, times each configuration, and writes CSVs, PLY files, figures and the PDF report." |
| 0:40–1:00 | `outputs/figures/input_pair.png`, then `reference_mask.png` | "The pair is 718 by 496 pixels, f = 1038 px, baseline 0.176 m, and the principal points differ by doffs = 53.3 px, so depth is Z = fB/(d + doffs). I evaluate only where the ground truth is finite and non-occluded; orange pixels are occluded and excluded." |
| 1:00–1:30 | `outputs/figures/disparity_grid.png`, then `outputs/results.md` table | "Plain SAD and SSD fail badly. I measured why: the left image is about 6.7 grey levels brighter than the right. Subtracting a local mean, ZSAD, fixes most of it. Read the bad>2 numbers for Own-SAD-w11 and Own-ZSAD-w11 off the table. The left-right check trades coverage for accuracy; SGBM is the most accurate on the pixels it accepts." |
| 1:30–1:50 | `outputs/figures/depth_maps.png` | "Here is the disparity in pixels, the depth in metres, and the invalid mask: black pixels have no accepted match and count against coverage, red pixels are wrong by more than 2 px." |
| 1:50–2:15 | point-cloud viewer, rotate `outputs/pointclouds/Own-ZSAD-w11+LR.ply` (or `outputs/figures/pointcloud_views.png`) | "Back-projecting with the rectified intrinsics gives this cloud in metres in the left-camera frame. The ground-truth scene spans about 1.6 to 2.9 metres; the chair, books and map poster are clearly separated in depth." |
| 2:15–2:40 | `outputs/figures/regions.png` | "Success: the textured map poster. Failure: the grey, repetitive, slanted chair slats, plus occlusions and depth boundaries. My improvements were the zero-mean pre-filter and the LR consistency check, with the evidence in the table." |
| 2:40–2:55 | `outputs/figures/depth_uncertainty.png` / report section 4 | "Hand calculation: with f = 800 px and B = 0.12 m, d = 24 gives 4 m and d = 12 gives 8 m; a one-pixel error is about ±0.17 m at 4 m but ±0.67 m at 8 m, since the error grows with Z squared. That is why stereo struggles on distant scenes. Structured light would add texture with a projector; photometric stereo would avoid correspondence but give only relative shape." |
| 2:55–3:00 | `report/report.pdf` first page | "The report, data source and citations, and the AI-assistance disclosure are in the repository." |

Checklist before recording: run `uv run python run_all.py` once so the figures are fresh; zoom
the terminal font; keep the video under 3 minutes; upload it and add the link to README.md.
