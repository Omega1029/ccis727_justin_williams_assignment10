# Results (generated from outputs/results.csv)

| Configuration   |   Win |   Runtime [s] |   Coverage [%] |   MAE [px] |   Bad>2 acc. [%] |   Bad>2 all [%] |   Depth MAE [m] |
|:----------------|------:|--------------:|---------------:|-----------:|-----------------:|----------------:|----------------:|
| Own-SAD-w5      |     5 |         1.415 |          96.31 |     12.542 |            67.37 |           68.57 |          0.3184 |
| Own-SAD-w11     |    11 |         1.345 |          96.62 |      9.845 |            53.28 |           54.86 |          0.2445 |
| Own-SSD-w5      |     5 |         1.303 |          96.79 |     11.752 |            63.31 |           64.49 |          0.2973 |
| Own-SSD-w11     |    11 |         1.332 |          97.24 |      8.769 |            47.12 |           48.59 |          0.2171 |
| Own-ZSAD-w5     |     5 |         1.451 |          99.69 |      3.889 |            21.94 |           22.18 |          0.1008 |
| Own-ZSAD-w11    |    11 |         1.399 |          99.76 |      2.610 |            13.54 |           13.74 |          0.0693 |
| Own-ZSAD-w11+LR |    11 |         1.544 |          88.85 |      1.454 |             7.82 |           18.09 |          0.0404 |
| CV-BM-w5        |     5 |         0.027 |          65.56 |      2.370 |            11.79 |           42.16 |          0.0612 |
| CV-BM-w11       |    11 |         0.038 |          72.59 |      1.108 |             4.81 |           30.91 |          0.0300 |
| CV-SGBM-w5      |     5 |         0.150 |          86.49 |      0.975 |             5.23 |           18.03 |          0.0262 |
| CV-SGBM-w11     |    11 |         0.129 |          83.03 |      1.075 |             5.85 |           21.83 |          0.0286 |

## Per-region results (outputs/results_regions.csv)

| Configuration   |   Map: cov [%] |   Map: bad>2 all [%] |   Chair back: cov [%] |   Chair back: bad>2 all [%] |
|:----------------|---------------:|---------------------:|----------------------:|----------------------------:|
| Own-SAD-w5      |           98.8 |                 59.8 |                  95.6 |                        69.4 |
| Own-SAD-w11     |           99.6 |                 37.7 |                  95.9 |                        52.3 |
| Own-SSD-w5      |           99.1 |                 50.5 |                  96.1 |                        65.8 |
| Own-SSD-w11     |           99.8 |                 26.1 |                  96.5 |                        47.0 |
| Own-ZSAD-w5     |          100.0 |                  4.8 |                  99.5 |                        32.4 |
| Own-ZSAD-w11    |           99.9 |                  2.9 |                  99.6 |                        15.9 |
| Own-ZSAD-w11+LR |           98.0 |                  3.4 |                  82.1 |                        25.0 |
| CV-BM-w5        |           85.4 |                 16.8 |                  60.3 |                        51.5 |
| CV-BM-w11       |           91.0 |                  9.4 |                  72.3 |                        32.3 |
| CV-SGBM-w5      |           94.3 |                  6.9 |                  93.8 |                         9.9 |
| CV-SGBM-w11     |           93.6 |                  7.6 |                  90.0 |                        15.2 |

## Hand calculation (outputs/hand_calculation.csv)

|   d [px] |   Z = fB/d [m] |   dZ ~ Z^2/(fB) [m] |       Z(d+1) [m] |       Z(d-1) [m] |   rel. err [%] |
|---------:|---------------:|--------------------:|-----------------:|-----------------:|---------------:|
|       24 |          4.000 |              ±0.167 |   3.840 (-0.160) |   4.174 (+0.174) |           4.17 |
|       12 |          8.000 |              ±0.667 |   7.385 (-0.615) |   8.727 (+0.727) |           8.33 |
|        2 |         48.000 |             ±24.000 | 32.000 (-16.000) | 96.000 (+48.000) |          50.00 |

## Parameters (outputs/parameters.csv)

| Configuration   | Parameters                                                                                                                                                                                                           |
|:----------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Own-SAD-w5      | cost=SAD, d_min=0, d_max=72, window=5, input=gray uint8->float32, prefilter=none, subpixel=parabola, border=edge-replicate, lr_check=none                                                                            |
| Own-SAD-w11     | cost=SAD, d_min=0, d_max=72, window=11, input=gray uint8->float32, prefilter=none, subpixel=parabola, border=edge-replicate, lr_check=none                                                                           |
| Own-SSD-w5      | cost=SSD, d_min=0, d_max=72, window=5, input=gray uint8->float32, prefilter=none, subpixel=parabola, border=edge-replicate, lr_check=none                                                                            |
| Own-SSD-w11     | cost=SSD, d_min=0, d_max=72, window=11, input=gray uint8->float32, prefilter=none, subpixel=parabola, border=edge-replicate, lr_check=none                                                                           |
| Own-ZSAD-w5     | cost=SAD, d_min=0, d_max=72, window=5, input=gray uint8->float32, prefilter=I - mean9x9(I), subpixel=parabola, border=edge-replicate, lr_check=none                                                                  |
| Own-ZSAD-w11    | cost=SAD, d_min=0, d_max=72, window=11, input=gray uint8->float32, prefilter=I - mean9x9(I), subpixel=parabola, border=edge-replicate, lr_check=none                                                                 |
| Own-ZSAD-w11+LR | cost=SAD, d_min=0, d_max=72, window=11, input=gray uint8->float32, prefilter=I - mean9x9(I), subpixel=parabola, border=edge-replicate, lr_check=|dL - dR| <= 1 px                                                    |
| CV-BM-w5        | minDisparity=0, numDisparities=80, blockSize=5, preFilterType=1, preFilterSize=9, preFilterCap=31, textureThreshold=10, uniquenessRatio=15, speckleWindowSize=0, speckleRange=0, disp12MaxDiff=-1, input=gray uint8  |
| CV-BM-w11       | minDisparity=0, numDisparities=80, blockSize=11, preFilterType=1, preFilterSize=9, preFilterCap=31, textureThreshold=10, uniquenessRatio=15, speckleWindowSize=0, speckleRange=0, disp12MaxDiff=-1, input=gray uint8 |
| CV-SGBM-w5      | minDisparity=0, numDisparities=80, blockSize=5, P1=600, P2=2400, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, preFilterCap=0, mode=STEREO_SGBM_MODE_SGBM, input=BGR uint8             |
| CV-SGBM-w11     | minDisparity=0, numDisparities=80, blockSize=11, P1=2904, P2=11616, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, preFilterCap=0, mode=STEREO_SGBM_MODE_SGBM, input=BGR uint8          |
