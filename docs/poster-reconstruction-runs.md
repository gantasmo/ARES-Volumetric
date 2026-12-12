# Reconstruction of the Nerfstudio poster scene into ARES mesh files: measured runs

Measurements recorded on 8 November 2026 on branch `research/ares-native-reconstruction`.

## 1. Data

The input is the `poster` scene of the Nerfstudio dataset archive (`nerfstudioteam/datasets`, revision `461701c17e83c3f4d2481db32315aa7df703d2f8`). Forty-eight of its 100 available photographs were selected at uniform intervals in calibration order, and the source calibration in `transforms.json` was retained without modification. The calibration describes 1080 × 1920 images with an OpenCV lens model.

Runs B to L decode the 540 × 960 images of the archive and resize them to 180 × 320 pixels. Run A uses the one-eighth-resolution images resized to 90 × 160 pixels. In both cases intrinsics are scaled to the decoded size and lens distortion is removed before reconstruction. Every eighth selected photograph is reserved for evaluation, which gives the held-out views 7, 15, 23, 31, 39 and 47. Reserved images take no part in reconstruction.

The calibration was checked against the archive's COLMAP model. Its 3D points were transformed into the calibration frame and projected through the imported cameras. With lens distortion omitted, the median distance to the observed keypoints was 2.9 to 5.8 pixels per image at 1080 × 1920 over the first 16 selected images.

The archive's sparse point cloud (`sparse_pc.ply`, 12,977 points) defines a depth search interval for each camera. For each camera the interval runs from the 1st to the 99th percentile of the depths of the points that project inside the image, widened by 15% at both ends. For camera 0 this interval is 2.03 to 14.07 scene units. Runs A and B search the fixed interval 1 to 6 units for every camera.

## 2. Evaluation

Each run writes one ARES file in the MeshIPB geometry profile. The file holds one frame with 14-bit quantized positions, 16-bit texture coordinates and one PNG texture atlas. Evaluation decodes geometry and atlas from the written file and renders each held-out camera with the CPU reference rasterizer of `tools/reconstruct/surface.mjs`, which uses a depth buffer and perspective-correct texture interpolation.

Coverage is the fraction of valid target pixels reached by the rendered surface. Covered PSNR is the peak signal-to-noise ratio of display RGB over covered pixels. Full-frame PSNR is computed over all valid pixels with uncovered pixels rendered black. Tables report the mean over the six held-out views.

Times are wall-clock durations of one single-threaded Node.js v24.19.0 process on an AMD Ryzen Threadripper 2950X (16 cores). Runs B to L ran with up to three other reconstruction processes executing at the same time. The time of run A is the value recorded in its original report, whose load conditions were not recorded. Run D ran on an earlier revision of the sweep that sorted the per-view costs of every depth hypothesis. Runs E to L select the two lowest costs in place, and the current revision produces results identical to the earlier one.

## 3. Methods

### 3.1 Plane sweep

Every run estimates depth with a plane sweep in the frame of a reference image. The sweep tests 192 depth hypotheses spaced uniformly in inverse depth, with the image grid sampled every second pixel. For each hypothesis a fronto-parallel patch around the reference pixel is projected into each support view, and the per-view matching costs are combined as the mean of the two lowest. A depth estimate is rejected when its minimum lies at either end of the search interval or when its patch fails a texture-variance threshold of 0.00002 on display RGB values scaled to the interval 0 to 1.

Runs A to C use the squared-difference cost: the mean squared difference of RGB values over a 3 × 3 patch, accepted at or below 0.004. Their support views are the four training cameras ranked by camera distance divided by the squared cosine between viewing directions.

Runs D to L use the zero-mean normalized cross-correlation (ZNCC) of luminance over a 5 × 5 patch. The cost is one minus the correlation and is accepted at or below 0.4. A uniqueness test requires the best cost to be at most 0.9 times the lowest cost found more than two hypotheses away. A parabola fitted through the three costs around the minimum refines the depth between hypotheses. Support views are up to six training cameras whose triangulation angle with the reference, measured at the middle of the search interval, is at least 2 degrees. Angles closest to 12 degrees rank first.

### 3.2 Patch surfaces

Runs A to D reconstruct ten reference views spaced evenly through the training set. Each reference's depth samples are triangulated into a surface patch, and a triangle is dropped when the depths of its vertices differ by more than 12%. A triangle is also dropped when another reference's depth map places a surface in front of it and no reference agrees with its depth within 4%, or when an earlier patch already covers it. Each patch is textured by its own reference image, and the reference images are packed unchanged into one atlas.

### 3.3 Fused surface

Runs E to L compute depth maps for sixteen reference views spaced evenly through the training set and fuse them into one mesh with one atlas.

1. A depth sample is kept when at least one other reference's depth map agrees with it within 2% of depth. Runs H and L keep every sample.
2. Kept samples are integrated into a sparse signed distance field on a cubic lattice. The lattice spacing defaults to the median sample depth divided by focal length, times the sampling step, and the truncation distance is three lattice spacings. The field exists only during reconstruction and is not written to the file.
3. Surface nets extract a triangle mesh from the zero crossing of the field. Each triangle is oriented toward the observed free space, and connected components with fewer than 64 triangles are removed.
4. Triangles are grouped into charts. Each chart is projected onto the coordinate plane of its axis, and the charts are packed into rows of one atlas with a 2-texel border. The default texel size is half the lattice spacing.
5. Every atlas texel is coloured from the 42 training views. A view contributes when the surface point is visible in its depth buffer of the fused mesh within 2% of depth, with weight equal to the squared cosine of the viewing angle divided by the squared depth. Colour is then dilated by four texels into unused atlas space.

Runs E to H group triangles by the dominant axis of each triangle normal. Runs I to L first average each normal with its edge neighbours over three iterations. They then move triangles of charts smaller than 24 triangles into an adjacent chart when the cosine between the triangle normal and that chart's axis is at least 0.3. Runs I to L reuse the depth maps of a single sweep, which took 198.8 s for sixteen references.

Runs F and J simplify the mesh with meshoptimizer to a target of 25% of the triangle count before encoding. Runs G and K set the lattice spacing to 0.05 units and request a texel size of 0.035 units. The packing step enlarged this texel size once, by a factor of 1.25, after the first packing attempt failed.

## 4. Results

**Table 1.** Configuration and measurements of all runs. Reconstruction time includes the depth sweep for runs A to H. For runs I to L it covers fusion, charting, baking and encoding after the shared 198.8 s sweep.

| Run | Directory (`tools/reconstruct/output/`) | Method | Depth interval | Lattice spacing | Texel | Triangles | Atlas (px) | Atlas bytes | File bytes | Time (s) | Coverage (%) | Covered PSNR (dB) | Full-frame PSNR (dB) |
| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | `poster-demo-result` | patches, squared difference, 90 × 160 | 1–6 | | | 9,186 | | 377,848 | 503,018 | 148.8 | 46.14 | 13.96 | 7.23 |
| B | `rp-320-legacy` | patches, squared difference | 1–6 | | | 36,032 | | 1,376,248 | 1,863,321 | 96.5 | 61.78 | 12.71 | 7.99 |
| C | `rp-320-legacy-depth` | patches, squared difference | per camera | | | 39,669 | | 1,376,248 | 1,884,854 | 113.3 | 55.15 | 14.48 | 7.75 |
| D | `rp-320-zncc-depth` | patches, ZNCC | per camera | | | 54,155 | | 1,376,248 | 1,974,221 | 473.2 | 52.16 | 16.22 | 7.63 |
| E | `rp-320-fused` | fused, axis charts | per camera | 0.0336 | 0.0210 | 149,960 | 1688 × 1668 | 4,290,476 | 6,610,789 | 207.3 | 35.71 | 19.34 | 6.87 |
| F | `rp-320-fused-r25` | as E, simplified to 25% | per camera | 0.0336 | 0.0210 | 99,814 | 1688 × 1668 | 4,290,476 | 6,098,095 | 218.1 | 35.75 | 19.29 | 6.87 |
| G | `rp-320-fused-coarse` | as E, coarse lattice | per camera | 0.0500 | 0.0438 | 69,040 | 1012 × 984 | 1,537,618 | 2,602,262 | 204.1 | 36.29 | 19.16 | 6.87 |
| H | `rp-320-fused-agree0` | as E, no agreement filter | per camera | 0.0372 | 0.0232 | 265,040 | 2348 × 2124 | 8,346,395 | 12,632,616 | 240.9 | 44.16 | 19.76 | 7.32 |
| I | `fsweep-320/charts-v2` | fused, merged charts | per camera | 0.0336 | 0.0210 | 149,960 | 1088 × 1112 | 1,837,593 | 3,405,522 | 21.7 | 35.71 | 19.31 | 6.87 |
| J | `fsweep-320/charts-v2-r25` | as I, simplified to 25% | per camera | 0.0336 | 0.0210 | 75,265 | 1088 × 1112 | 1,837,593 | 2,825,434 | 22.4 | 35.68 | 19.18 | 6.86 |
| K | `fsweep-320/charts-v2-coarse` | as I, coarse lattice | per camera | 0.0500 | 0.0438 | 69,040 | 608 × 620 | 597,321 | 1,321,192 | 9.7 | 36.29 | 19.10 | 6.87 |
| L | `fsweep-320/charts-v2-agree0` | as I, no agreement filter | per camera | 0.0372 | 0.0232 | 265,040 | 1548 × 1528 | 3,807,233 | 6,745,164 | 42.1 | 44.16 | 19.70 | 7.32 |

**Table 2.** Atlas use and mesh connectivity of the fused runs. Baked texels are atlas texels that received colour from at least one training view before dilation.

| Run | Charts | Baked texels (%) | Mesh components before filtering | Components kept |
| --- | ---: | ---: | ---: | ---: |
| E, F | 39,272 | 21.4 | 3,122 | 224 |
| G | 17,273 | 19.2 | 1,253 | 113 |
| H | 78,086 | 23.0 | 11,776 | 506 |
| I, J | 10,787 | 25.4 | 3,122 | 224 |
| K | 4,531 | 23.4 | 1,253 | 113 |
| L | 24,849 | 25.5 | 11,776 | 506 |

**Table 3.** Depth-map accuracy against the sparse point cloud for three reference views, computed by `tools/reconstruct/depth-check.mjs`. Each sparse point that projects onto a grid sample of the reference depth map is compared with the estimated depth at that sample. The relative error is the absolute depth difference divided by the point depth.

| Sweep | Reference | Points on grid | Depths estimated | Within 2% (%) | Median relative error | 90th percentile relative error | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| squared difference, 4 nearest supports | 0 | 7,610 | 6,199 | 23.8 | 0.104 | 0.650 | 2.9 |
| squared difference, 4 nearest supports | 11 | 6,932 | 5,465 | 20.5 | 0.123 | 0.603 | 3.1 |
| squared difference, 4 nearest supports | 22 | 7,317 | 5,855 | 22.8 | 0.111 | 0.734 | 2.9 |
| ZNCC, 6 supports by angle | 0 | 7,581 | 4,963 | 32.8 | 0.055 | 0.667 | 11.0 |
| ZNCC, 6 supports by angle | 11 | 6,884 | 4,626 | 29.0 | 0.067 | 0.600 | 11.6 |
| ZNCC, 6 supports by angle | 22 | 7,266 | 5,264 | 31.6 | 0.063 | 0.736 | 11.2 |

**Table 4.** Execution on a Meta Quest 3 (Snapdragon XR2 Gen 2, Android 14) under Node.js v24.19.0 for linux-arm64-musl, run from `adb shell`. The same JavaScript sources and dataset were used on both machines. The Quest result was not timed under the load of a running XR application.

| Configuration | PC time (s) | Quest 3 time (s) | SHA-256 of `scene.ares`, PC and Quest 3 |
| --- | ---: | ---: | --- |
| Run A configuration, revision of run A | 46.1 | 76.9 | `3194b81c...8ab1`, identical |
| Fused occlusion fixture (96 × 72, synthetic) | 2.5 | 3.2 | `026a72c1...39cd`, identical |

With the current sweep revision the run A configuration completes in 6.5 s on the PC and reproduces the held-out measurements of run A.

![Figure 1](figures/poster-reconstruction/fig1-targets.png)

**Figure 1.** Held-out target images at 180 × 320 pixels.

![Figure 2](figures/poster-reconstruction/fig2-patch-renders.png)

**Figure 2.** Renders of the decoded ARES files of runs A to D from the held-out cameras. Black pixels are uncovered. Run A was reconstructed at 90 × 160 and is shown enlarged with nearest-neighbour sampling.

![Figure 3](figures/poster-reconstruction/fig3-fused-renders.png)

**Figure 3.** Renders of the decoded ARES files of runs E to H from the held-out cameras.

![Figure 4](figures/poster-reconstruction/fig4-fused-chart-renders.png)

**Figure 4.** Renders of the decoded ARES files of runs I to L from the held-out cameras.

![Figure 5](figures/poster-reconstruction/fig5-coverage.png)

**Figure 5.** Coverage masks of runs A, C, D, E and H. White pixels are reached by the decoded surface.

## 5. Observations

At 180 × 320 the fixed depth interval of 1 to 6 units (run B) produces 61.78% coverage at 12.71 dB covered PSNR. The per-camera interval (run C) lowers coverage to 55.15% and raises covered PSNR to 14.48 dB. The scene extends to 14 units from the cameras, and pixels whose surface lies beyond 6 units cannot receive a correct depth under the fixed interval.

The ZNCC sweep raises the share of depth samples within 2% of the sparse points from 20.5–23.8% to 29.0–32.8% and halves the median relative error, at 3.7 to 3.9 times the sweep time per reference. Used in patch surfaces (run D), it raises covered PSNR to 16.22 dB. In Figure 2 the patch surfaces of runs A to D remain fragmented, and surfaces from different references occlude one another in the held-out views.

The fused surface (run E) gives the highest covered PSNR of the runs that apply the agreement filter, 19.34 dB, at 35.71% coverage. The chair and the poster board are recognizable in every held-out view of Figure 3. The PNG atlas accounts for 4,290,476 of the 6,610,789 bytes of run E, and 21.4% of its texels receive colour.

Merged charts reduce the chart count of run E from 39,272 to 10,787 (run I) and the atlas from 1688 × 1668 to 1088 × 1112 texels. The file shrinks from 6,610,789 to 3,405,522 bytes, while covered PSNR changes from 19.34 to 19.31 dB at identical coverage. With the coarse lattice, merged charts produce the smallest fused file, 1,321,192 bytes (run K), at 19.10 dB covered PSNR and 36.29% coverage.

Simplification to 25% of the triangles lowers covered PSNR by 0.05 dB (run F against run E) and 0.13 dB (run J against run I). The file shrinks by 512,694 and 580,088 bytes respectively, since the atlas is unchanged.

Removing the agreement filter (runs H and L) raises coverage from 35.71% to 44.16% and covered PSNR from 19.34 to 19.76 dB. In the same runs the mesh grows from 149,960 to 265,040 triangles and the number of components before filtering from 3,122 to 11,776. The scattered fragments of these components are visible in Figure 3, row H.

Full-frame PSNR lies between 6.86 and 7.99 dB in every run, since uncovered pixels are scored as black. In the fused runs of Figure 5 the largest uncovered regions are the walls and background above the chair and the floor nearest the camera.
