# Experimental Methods for Direct ARES Reconstruction

## 1. Implementation

The reference implementation in `tools/reconstruct/` estimates a textured surface from calibrated images and stores the result directly in an ARES file. Inverse-depth plane sweep supplies the geometric initialization. Multiple reference images contribute surface patches to a common mesh with a packed texture atlas.

Reconstruction and evaluation execute on the CPU. The evaluation renderer uses a depth buffer with perspective-correct texture interpolation. Its output provides a deterministic image comparison for the encoded representation.

The method assumes a static scene with locally fronto-parallel Lambertian patches. Camera translation supplies the triangulation baseline. Reconstruction covers regions supported by the reference image and at least two additional camera centers.

## 2. Execution Environment

The software requires Node.js version 22.15 or later. The following commands install the repository dependencies and compile the packages from the repository root.

```sh
npm ci
npm run build
```

The reconstruction regression suite is executed with the following command.

```sh
npm run test:reconstruction
```

A synthetic reconstruction is produced by this invocation.

```sh
node tools/reconstruct/run.mjs --synthetic --out tools/reconstruct/output/baseline
```

A denser reconstruction with subsequent simplification is produced by the following invocation.

```sh
node tools/reconstruct/run.mjs --synthetic --mode single --step 2 --ratio 0.25 --out tools/reconstruct/output/simplified
```

Each execution requires a previously unused output directory. This convention preserves the files associated with each experimental configuration.

PNG and JPEG inputs are decoded through ffmpeg. The program reads packed RGB files directly. Synthetic inputs are generated within the implementation.

### 2.1. Public photographic experiment

The demonstration uses the indoor `poster` capture from the [Nerfstudio dataset archive](https://huggingface.co/datasets/nerfstudioteam/datasets). The downloader fixes the source revision at `461701c17e83c3f4d2481db32315aa7df703d2f8`. It selects 48 calibrated photographs from the available reduced-resolution images and records their SHA-256 digests. Existing downloads are verified against the recorded digests before reuse.

```sh
npm run reconstruct:fetch-demo -- --out tools/reconstruct/output/poster-demo --scene poster --views 48
npm run reconstruct -- --transforms tools/reconstruct/output/poster-demo/transforms.json --max-views 48 --max-side 160 --near 1 --far 6 --planes 192 --step 2 --max-cost 0.004 --references 10 --support 4 --out tools/reconstruct/output/poster-demo-result
```

This configuration reserves six images for evaluation and reconstructs from 42 training images. The resulting `scene.ares` can be loaded through the ARES application's file picker. Every reconstruction invocation requires a fresh output directory; the download cache supports reuse.

### 2.2. Photographs and video

The capture command estimates camera calibration with COLMAP and then executes ARES surface reconstruction. On Windows, it detects the repository-local executable at `tools/bin/colmap/4.2.1/bin/colmap.exe`. An explicit `--colmap-exe` argument takes precedence, followed by the `COLMAP` environment variable. The command falls back to `colmap` on `PATH` when a repository-local installation is absent. The subprocess environment includes the selected executable's directory and adjacent Qt plugins.

The validated installation uses the [official COLMAP 4.2.1 CUDA release](https://github.com/colmap/colmap/releases/tag/4.2.1). Its Windows archive has SHA-256 digest `e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881`. Downloaded binaries reside under the repository's ignored `tools/bin/` directory.

```sh
npm run reconstruct:capture -- --photos path/to/photos --out tools/reconstruct/output/photo-job
npm run reconstruct:capture -- --video path/to/capture.mp4 --out tools/reconstruct/output/video-job
```

Photograph selection is distributed across the filename-sorted input set, with a default limit of 80 images. Video extraction samples two frames per second until that limit is reached. The scene must remain static during capture. COLMAP performs feature matching to estimate the cameras, followed by image undistortion. ARES then estimates the surface from those calibrated observations. The output appears at `result/scene.ares` within the job directory.

Depth bounds remain expressed in the estimated calibration scale. The `--near` and `--far` options therefore require adjustment for the capture. Each calibration stage writes a log under `logs/`; `capture-job.json` records completion or failure.

The integration experiment uses 48 photographs at 540 × 960 pixels. The following commands obtain these observations and execute calibration through native ARES output.

```sh
npm run reconstruct:fetch-demo -- --out tools/reconstruct/output/poster-calibration-photos --views 48 --image-scale 2
npm run reconstruct:capture -- --photos tools/reconstruct/output/poster-calibration-photos/images_2 --out tools/reconstruct/output/colmap-photo-integration-v2 --max-images 48 --max-side 160 --near 0.5 --far 30 --planes 192 --references 6 --max-cost 0.004
```

COLMAP registered 33 photographs in the selected model using GPU feature extraction and matching. The complete pipeline produced a 236,894-byte ARES file containing 667 triangles. Coverage across four evaluation cameras ranged from 11.15% to 17.49%. This experiment verifies execution from photographs through camera estimation; its estimated calibration and surface settings define a separate experiment from the supplied-calibration result in Section 2.1. The downloader's `--image-scale` option accepts 1, 2, 4, or 8, with 8 as the default.

### 2.3. Existing calibration

Nerfstudio `transforms.json` files use camera-to-world matrices. The importer converts these matrices into the internal projection convention and adjusts intrinsics for the decoded image dimensions. OpenCV radial and tangential distortion is supported. The `OPENCV_FISHEYE` model uses equidistant angular distortion. Rectification produces a validity mask that is retained during reconstruction and evaluation.

```sh
npm run reconstruct -- --transforms path/to/transforms.json --images path/to/images --out tools/reconstruct/output/calibrated-job
npm run reconstruct -- --colmap path/to/text-model --images path/to/images --out tools/reconstruct/output/colmap-job
```

The COLMAP text importer reads `cameras.txt` and `images.txt`. Supported camera models are `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, and `OPENCV`. Binary models can be exported with COLMAP's `model_converter`. Imported captures reserve every eighth selected image for evaluation by default. The `--holdout-every` option controls this interval. Evaluation uses the supplied camera calibration, which can have been estimated jointly from the original capture.

## 3. Dataset Specification

A calibrated capture is described by a JSON manifest. The top-level `version` field is set to `1`, and `convention` is set to `opencv-world-to-camera`. A `views` array contains the camera records. The following object illustrates one record.

```json
{
  "id": "reference",
  "split": "train",
  "image": "images/reference.png",
  "width": 960,
  "height": 720,
  "fx": 900,
  "fy": 900,
  "cx": 479.5,
  "cy": 359.5,
  "R": [1, 0, 0, 0, 1, 0, 0, 0, 1],
  "t": [0, 0, 0]
}
```

The projection convention is p = RP + t. The proper rotation matrix R is stored in row-major order. Translation t is expressed in the calibration's world units. Metric calibration gives depth bounds a corresponding interpretation in metres.

The camera x axis points right. Image coordinates increase downward along the y axis, and positive camera depth follows z. Pixel centers occur at integer coordinates. The focal lengths `fx` and `fy` are expressed in pixels; `cx` and `cy` locate the principal point.

Images must be undistorted and supplied at the resolution described by their intrinsics. Orientation is resolved during dataset preparation. ffmpeg decodes the stored image orientation with EXIF autorotation disabled. Input exposure should remain consistent across the capture.

Image paths are resolved relative to the manifest. Files with the `.rgb` extension contain packed, row-major, unsigned 8-bit RGB samples. Their required byte count is three times the product of image width and height.

Each camera record has a unique `id`. The `split` field assigns the record to `train` or `test`. Training views provide reconstruction evidence, while test views define the evaluation cameras. The `--reference` option gives a specified training record priority during reference selection. In single-reference mode, the first training record is used by default.

At least three training views are required. Two support cameras must have distinct centers relative to the reference and to each other. A candidate surface patch must project into both support images.

## 4. Reconstruction Parameters

The command defaults to `--mode multi`. Up to six reference images are distributed across the training set, with at most six support cameras selected for each reference. Support selection accounts for camera-center distance and viewing-direction alignment. The two lowest valid support costs determine each photometric match. The `--references` and `--support` options control the respective limits.

Cross-view depth comparisons reject a triangle whose centroid lies in front of another estimated surface when every available comparison lacks agreement. Redundant triangles are removed when previously assembled geometry covers their vertices and centroid at a consistent depth. The relative tolerance defaults to 0.04 and is controlled by `--consistency`. Surface patches retain independent boundaries. Reference images occupy atlas tiles with replicated border pixels.

The `--mode single` option retains the original single-reference experiment. That mode averages matching costs across all valid support observations.

The `--near` and `--far` options define the reference-camera depth interval. Their defaults are 1 and 4 in calibration units. The search contains 96 inverse-depth hypotheses by default.

The `--step` option sets the surface sampling interval in pixels; its default is 4. Matching uses a patch radius of one pixel, controlled by `--patch`. A three-by-three neighborhood therefore contributes to the default photometric cost.

A depth sample is accepted when its mean squared display-RGB matching error is at most 0.001 and the local texture variance is at least 0.00002. Samples at the boundary of the valid hypothesis interval are rejected. The `--max-cost` and `--min-variance` options configure these thresholds.

Triangle formation requires valid depths at each vertex. The maximum depth difference must be at most 12% of the smallest vertex depth. The `--max-depth-jump` option controls this condition.

The `--bits` option selects ARES position precision between 8 and 16 bits. Its default is 14. Optional mesh simplification is controlled by `--ratio`, with 1 retaining the reconstructed mesh. A value of 0.25 specifies a target of one quarter of the input triangles, subject to the simplifier's geometric constraints.

## 5. Coordinate Conversion and Rendering

Export applies the world-coordinate rotation (x, y, z) to (x, -y, -z). This conversion aligns the calibrated scene with the ARES viewing convention. Texture coordinates include the half-pixel offset required to sample the reference atlas at pixel centers.

The resulting file contains a single textured mesh frame. Unlit shading reproduces the captured atlas appearance in the ARES player. The surface extent follows the accepted regions across the selected reference images.

Evaluation projects the decoded mesh into each test camera. Triangles crossing the near plane are omitted by the reference renderer. Covered pixels receive the perspective-correct atlas sample, and uncovered pixels receive black.

## 6. Output Data

The file `scene.ares` contains the reconstructed geometry and its embedded PNG atlas. The associated `report.json` records the parameters required to identify the experiment. It also contains image hashes and the identifiers assigned to the training views.

The report includes complete file size and the byte count of the decoded geometry arrays. The latter measurement covers positions, with additional storage for texture coordinates and encoded normals when present. Triangle indices contribute their own array size. Texture residency and browser allocations require separate runtime measurements.

For each evaluation camera, `held-out-N.png` contains the decoded reconstruction and `target-N.png` contains the corresponding observation. The rasterized geometry mask appears in `coverage-N.png`. The saved `capture.json` manifest references lossless `input-N.rgb` files and optional validity masks. The `job.json` file records execution progress and preserves the error message after a failed run.

The following command reconstructs a saved capture.

```sh
node tools/reconstruct/run.mjs --dataset tools/reconstruct/output/baseline/capture.json --out tools/reconstruct/output/replay
```

## 7. Evaluation Metrics

PSNR is calculated from mean squared error after normalizing display-RGB values to the interval [0, 1]. Covered PSNR uses valid target pixels reached by the reconstructed geometry. Coverage records their fraction of the valid target domain. Full-frame PSNR includes uncovered pixels with the black background specified by the renderer. Rectification masks exclude pixels outside the source observation from all three measurements.

A `null` covered-PSNR value occurs when the rendered image has zero coverage or the covered samples have zero error. The coverage field distinguishes these cases. The full-frame PSNR value is `null` when its mean squared error is zero.

Reported timings describe individual CPU executions. The decode timing includes initialization of the WebAssembly decoder when required. Browser rendering performance is measured separately on its target hardware.

## 8. Validation Dataset

The synthetic dataset depicts a smooth curved surface with deterministic texture. Three translated cameras supply the training images at 96 × 72 pixels. A fourth camera provides the evaluation view.

Reconstruction consumes calibrated image observations. Independently generated depth values serve as geometric references in the regression suite. Tests also examine the influence of evaluation images on the reconstruction to verify dataset separation.

A second fixture places a foreground rectangle in front of a textured background. Five training cameras observe the resulting occlusion boundaries. The following invocation evaluates that fixture.

```sh
npm run reconstruct -- --synthetic --fixture occlusion --near 1.2 --far 3 --out tools/reconstruct/output/occlusion-test
```

The experimental results and representation-development method are presented in [Direct Image Reconstruction in the ARES Representation](../../docs/reconstruction-to-ares.md).

## 9. Gaussian Comparison

The comparison command trains a Gaussian model from the saved calibrated capture associated with an ARES result. Input digests and split assignments are checked before execution. The encoded ARES surface is decoded and rendered again at the reserved cameras. Gaussian observations use the same rectified RGB samples and validity masks.

The Windows GPU environment uses Python 3.10 with PyTorch 2.4.1 for CUDA 12.4. The official precompiled gsplat 1.5.3 wheel supplies the Gaussian renderer and densification strategy. The following setup command uses `uv` to install the pinned dependencies into the ignored experiment directory and executes the Python validation tests.

```powershell
powershell -NoProfile -File tools/reconstruct/setup-gsplat.ps1
```

The following command produces the comparison for the supplied-calibration photographic experiment.

```sh
npm run reconstruct:compare -- --ares tools/reconstruct/output/poster-demo-result --out tools/reconstruct/output/poster-comparison-v1 --steps 7000 --init-count 16000 --seed 42
```

The initial Gaussian model contains 16,000 primitives sampled along training-camera rays. Their depths follow a log-uniform distribution over the ARES experiment's search interval. The sampled training pixels initialize the constant appearance coefficient. This initialization uses the image observations directly. Camera parameters remain fixed during optimization.

Optimization minimizes a weighted image objective containing 80% absolute RGB error and 20% structural dissimilarity. The structural term uses an 11 × 11 Gaussian window with standard deviation 1.5. A window contributes only when all its pixels belong to the valid observation domain. The gsplat default strategy controls primitive densification, with refinement ending at 75% of the requested training duration or 15,000 steps, whichever occurs first. Spherical harmonic degree increases every 1,000 steps to a maximum of three. The training manifest records learning rates and strategy settings.

Scheduled checkpoints occur at 1,000 and 3,000 steps, followed by 7,000 steps when included in the run. The requested final step is always retained. Repository exporters write each checkpoint to binary PLY and SPZ. A basic `.splat` export provides a separate constant-appearance configuration. Every exported file is decoded before evaluation through the same gsplat renderer. The compressed-format measurements therefore include the effect of parameter quantization.

The output `comparison.json` records the complete delivered file sizes alongside image metrics. Pooled PSNR uses squared error over all valid target pixels across the reserved cameras. Uncovered ARES pixels retain the renderer's black background. SSIM uses fully valid windows and is averaged across cameras. A supplementary PSNR score applies the identical ARES surface-coverage mask to every representation. Gaussian alpha coverage is reported separately at a threshold of 0.5.

The generated `index.html` provides a camera selector with side-by-side observations and rendered results. It can be opened directly from the output directory. Training progress is recorded in `gsplat/progress.json`; the enclosing `job.json` tracks the complete comparison. An existing completed training directory can be evaluated again with `--trained`, subject to verification of its capture digest.

Reported CPU ARES render times and CUDA Gaussian render times describe separate implementations. CUDA timings use five initial warm-up renders and ten samples per evaluation camera. The benchmark records the median and 95th percentile. Browser performance requires a common runtime measurement on the target hardware.

The command below runs the JavaScript reconstruction checks. The Python suite additionally verifies CUDA projection against an independently specified image coordinate.

```sh
npm run test:reconstruction
tools/reconstruct/output/gsplat-env/Scripts/python.exe tools/reconstruct/test_gsplat_benchmark.py
```

### 9.1. Recorded experiments

The indoor comparison uses 42 training images with six reserved cameras at 90 × 160 pixels. At 7,000 optimization steps, its Gaussian model contains 138,847 primitives. SPZ delivery occupies 5.311 MB with pooled PSNR of 14.61 dB. The corresponding ARES surface occupies 0.503 MB with pooled PSNR of 7.12 dB. The 1,000-step Gaussian checkpoint occupies 0.803 MB in SPZ and yields 14.44 dB. Complete measurements are retained in `results/poster-2026-11-08.json`.

The outdoor comparison uses the saved `dozer-range-v2` capture with 28 training images and four reserved cameras at 192 × 128 pixels. Its native depth interval is 2–12 calibration units. The following invocation applies the same Gaussian optimization schedule to that capture.

```sh
npm run reconstruct:compare -- --ares tools/reconstruct/output/dozer-range-v2 --out tools/reconstruct/output/dozer-comparison-v1 --steps 7000 --init-count 16000 --seed 42
```

At 7,000 steps, the outdoor Gaussian model contains 192,861 primitives and occupies 7.781 MB in SPZ, yielding 15.38 dB pooled PSNR. The 0.513 MB ARES surface yields 2.94 dB over the same valid target domain. Complete measurements are retained in `results/dozer-2026-11-08.json`. Both experiments evaluate decoded files against reserved observations, with surface coverage included in the full-image error.
