# Assignment 10: Stereo Vision Pipeline (assignment prompt, verbatim)

Goal: Build a small, reproducible stereo pipeline that turns two images into a disparity map, depth map, and 3D point cloud. Explain where the estimates are reliable and where they fail. Work individually. Python/NumPy/OpenCV or MATLAB is acceptable; no GPU or paid service is required.

Read first: the 3D Vision Study Guide in this module, followed by the linked Utah lectures on camera calibration, rectification, correspondence, and triangulation. These historical readings supply concepts; follow the requirements below for this course.

## 1. Data and geometry (15 marks)
Use one publicly licensed calibrated, rectified stereo pair with calibration metadata and a ground-truth disparity or depth map. Cite the dataset and license. Alternatively, generate a synthetic rectified pair with known disparity and camera parameters; document how it was generated and which boundary pixels are occluded. Keep images at a manageable resolution (about 640 pixels wide). If you resize, scale focal lengths, principal points, disparities and reference data consistently. State focal length in pixels, baseline in meters, coordinate convention and valid reference mask. Do not guess a baseline and present the result as metric depth.

## 2. Correspondence experiment (25 marks)
Run a baseline block matcher and a second configuration or method. Implement a simple SSD/SAD matcher yourself for a small image or region; a library matcher may be the comparison. Search only the allowed horizontal disparity range. Compare at least two window sizes (for example 5 and 11). Keep data and evaluation regions fixed. Explain texture, repetition, occlusion and boundary failures. Record runtime and parameters.

## 3. Depth and reconstruction (20 marks)
For aligned rectified cameras use Z=fB/d, accounting for any principal-point offset. Mask invalid, zero and unreliable disparities before division. Back-project valid pixels with the rectified intrinsics and export a colored PLY point cloud. Label axes and units. Show the input pair, disparity map with scale, depth map with units, invalid mask and two views of the cloud. If using OpenCV fixed-point disparity output, convert its documented scale before calculations.

## 4. Quantitative evaluation and uncertainty (20 marks)
Report disparity MAE and percentage of pixels with error greater than 2 pixels, or depth MAE when only depth truth is available. State the exact valid evaluation mask. Report accepted coverage as a percentage of reference-valid pixels and runtime for every configuration; never silently discard failures. Include a table comparing settings and discuss the accuracy/coverage tradeoff. Hand-calculate depth for f=800 px, B=0.12 m and disparities 24 and 12 px. Estimate the effect of one-pixel disparity uncertainty and connect it to distant-scene errors.

## 5. Demonstration and reflection (10 marks)
Record a 2-3 minute demo showing the script running and the resulting maps and point cloud. Explain one successful region, one failure, and one justified improvement. Briefly compare this passive stereo solution with structured light or photometric stereo, including the assumptions that would change.

## 6. Reproducibility (10 marks)
Submit one github link containing runnable source/notebook, dependency versions, README with exact commands, a 3-5 page PDF report, results table, point-cloud file, and demo video or an accessible video link in the README. Include small input data when its license permits; otherwise provide download and preparation steps. Cite borrowed code and disclose assistance. Keep the report's numerical results consistent with saved outputs. Synthetic data is acceptable but must be explicitly identified; do not claim real-scene validation from a synthetic example.
