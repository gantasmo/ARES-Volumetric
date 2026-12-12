# Direct Image Reconstruction in the ARES Representation

## Abstract

ARES is an open-source system under development for reconstructing captured images directly into a compressed scene representation. Its proposed architecture uses shared surfaces to represent coherent geometry, with a volumetric residual model for appearance that requires additional spatial support. Reconstruction is intended to account for the distortion introduced by the final encoding. The present implementation establishes surface reconstruction through calibrated multiview matching and evaluation of decoded ARES files. In a synthetic experiment, reducing the mesh from 2,178 to 544 triangles decreased the complete file size by 17.4% at constant evaluated coverage, with a 0.26 dB reduction in covered-image peak signal-to-noise ratio. A subsequent photographic experiment reconstructed 9,186 triangles from 42 training images into a 503,018-byte ARES file. Six reserved cameras provided evaluation coverage between 35.12% and 57.64%. These measurements establish the initial surface representation and its current reconstruction domain.

## 1. Introduction

Direct reconstruction into a delivery representation allows encoding constraints to influence scene estimation. ARES adopts this approach with the objective of exceeding the efficiency of Gaussian splatting at comparable reconstruction quality. The research concentrates on the redundancy associated with representing coherent surfaces through independently parameterized primitives.

The proposed representation assigns shared geometry to opaque surfaces. Appearance is stored over these surfaces, allowing neighboring regions to reuse a common parameterization. A volumetric residual model extends the representation where surface appearance leaves persistent image error. Directional appearance is planned for effects that change with the viewing direction.

The optimization objective relates image reconstruction error to the cost of storing the resulting scene. Rendering cost provides an additional constraint during representation selection. Evaluation through the decoded ARES representation makes quantization error part of the reconstruction process.

## 2. Surface Reconstruction Method

The implemented method accepts calibrated images through a native manifest or an external camera model. Import supports COLMAP text models and Nerfstudio transforms, with lens rectification applied during preparation. A capture command obtains calibration from photographs or video through COLMAP. Each camera follows the transformation p = RP + t, where P is a point in world coordinates and p is its camera-space position. The matrix R contains the world-to-camera rotation.

Depth estimation uses plane sweep with uniformly spaced inverse-depth hypotheses. Each selected reference image defines a sampling domain. At a sampled reference pixel, a local image patch is projected into supporting views. The matching cost is the mean squared difference between display-RGB samples. A candidate depth requires observations from at least two support cameras whose centers differ from the reference center and from each other. Multireference reconstruction selects support using camera proximity and viewing-direction alignment, then averages the two lowest valid matching costs. The original single-reference configuration averages all valid support costs.

The depth estimate is selected from the minimum matching cost. Acceptance depends on local texture variance and a photometric threshold. A minimum at the boundary of the valid search interval is rejected because its neighborhood provides incomplete evidence for the selected depth.

Accepted samples form triangulated surface patches. A relative depth-discontinuity threshold controls triangle formation across neighboring samples. Cross-view comparison rejects a triangle when its centroid conflicts with an estimated background surface and lacks an agreeing observation. Previously assembled geometry provides an additional overlap test at each candidate triangle's vertices and centroid. The reference images supply a packed texture atlas with replicated borders. Optional simplification reduces the triangle count while retaining the atlas mapping.

ARES stores the result as a single mesh frame with a PNG atlas. Position quantization uses the geometry bounds, and meshoptimizer compresses the resulting streams. Evaluation reconstructs the mesh from the encoded payload and decodes the stored texture. A CPU reference renderer then produces an image from each reserved evaluation camera using perspective-correct texture interpolation.

The reconstructed mesh retains independent patch boundaries. Its observed extent determines the coverage reported for each evaluation camera.

## 3. Experimental Design

The experiment uses a deterministic curved Lambertian surface rendered at 96 × 72 pixels. Three calibrated views provide the reconstruction input. A fourth view is reserved for evaluation. Independently generated depth values provide a geometric reference for the regression tests.

The search uses 96 inverse-depth hypotheses. ARES position encoding uses 14 bits. Sampling intervals of two and four pixels establish separate mesh densities. The denser reconstruction is also evaluated after simplification with a target triangle ratio of 0.25.

Peak signal-to-noise ratio (PSNR) is computed from display-RGB mean squared error. Covered-image PSNR measures pixels reached by the reconstructed surface. Coverage is the fraction of evaluation pixels reached by that surface. A full-frame score assigns black to uncovered pixels, incorporating missing reconstruction into the image error.

Rendering the estimated surface before encoding provides a reference for encoding distortion. The reported output scores are calculated after decoding the complete ARES file. File size includes the embedded atlas.

The photographic experiment uses the indoor `poster` scene from the [Nerfstudio dataset archive](https://huggingface.co/datasets/nerfstudioteam/datasets), fixed at revision `461701c17e83c3f4d2481db32315aa7df703d2f8`. Of the 100 photographs available in its reduced-resolution image directory, 48 are selected at uniform intervals in calibration-record order. Every eighth selected image is reserved for evaluation. The imported camera calibration is retained throughout the experiment.

Photographic reconstruction uses images resized to 90 × 160 pixels. Ten references are selected from the 42 training images, with four support cameras considered per reference. The depth interval is 1–6 in calibration units, sampled at 192 inverse-depth hypotheses. Surface samples are separated by two pixels, and the matching-cost threshold is 0.004. The cross-view depth tolerance is 4%. Position precision remains 14 bits, with the full reconstructed triangle count retained.

Rectification produces a common valid evaluation domain of 14,189 pixels per photographic view. All image metrics use this domain. Reserved image intensities participate only in evaluation; the supplied camera poses reflect the source calibration process.

## 4. Results

Table 1 reports the measurements obtained on 8 November 2026. Configuration A uses a four-pixel sampling interval. Configuration B uses a two-pixel interval, and configuration C applies simplification to configuration B.

| Configuration | Triangles | File size, bytes | Coverage | Covered PSNR, dB | Full-frame PSNR, dB |
|---|---:|---:|---:|---:|---:|
| A | 512 | 26,880 | 60.37% | 47.46 | 9.43 |
| B | 2,178 | 34,959 | 64.18% | 47.77 | 9.86 |
| C | 544 | 28,879 | 64.18% | 47.50 | 9.86 |

Simplification reduced configuration B by 1,634 triangles. The resulting file was 6,080 bytes smaller, corresponding to a 17.4% reduction. Evaluated coverage remained at 64.18%, while covered PSNR decreased by approximately 0.26 dB. The texture atlas was retained throughout this comparison.

Configuration A produced the smallest file in the experiment. Its wider sampling interval reduced evaluated coverage to 60.37%. The difference between covered and full-frame scores reflects the contribution of uncovered regions to total image error.

The single-reference measurements in Table 1 describe the original experiment, including its encoded metadata. The current command selects multireference reconstruction by default.

Table 2 reports the subsequent multireference experiments. The curved fixture uses the original four-pixel sampling interval. The occlusion fixture contains a foreground rectangle at depth 1.65 against a background at depth 2.45, observed by five training cameras and one evaluation camera. Its depth search spans 1.2–3. Photographic intervals show the minimum and maximum across six evaluation views.

| Capture | Triangles | File size, bytes | Coverage | Covered PSNR, dB | Full-frame PSNR, dB |
|---|---:|---:|---:|---:|---:|
| Curved fixture | 676 | 75,247 | 65.60% | 47.41 | 10.02 |
| Occlusion fixture | 926 | 116,889 | 77.46% | 43.41 | 12.22 |
| Indoor photographs | 9,186 | 503,018 | 35.12–57.64% | 11.92–15.27 | 5.25–8.19 |

Multiple references increased curved-fixture coverage from 60.37% to 65.60%. The accompanying atlas tiles increased the file size by 48,367 bytes relative to configuration A. The photographic result contains partially reconstructed surfaces; its full-frame error includes the remaining uncovered regions. These measurements identify surface completion and atlas allocation as immediate optimization targets.

The software validation run passed 144 JavaScript tests, including 20 reconstruction and comparison regressions. Three additional Python checks verify the Gaussian camera projection and metric implementation, with a separate check of observation isolation within the same suite. A subsequent integration run with COLMAP 4.2.1 estimated cameras from 48 photographs at 540 × 960 pixels and registered 33 in the selected model. The complete capture pipeline produced an ARES file from this calibration. Its experimental configuration and measurements are recorded in the methods supplement.

## 5. Representation Development

The next stage establishes continuous geometry across the reconstructed patch boundaries. Visibility relationships will guide surface association where overlapping observations provide consistent evidence. Occlusion-rich data will establish how that association affects geometric continuity.

Adaptive surface allocation will use spatial variation in image residuals to select reconstruction density. Joint refinement of geometry and appearance will operate under an encoded-size objective. The existing surface implementation supplies an initialization for that optimization.

Persistent appearance residuals will determine where volumetric support is introduced. The resulting mixed representation requires a compositing model that preserves visibility at surface boundaries. Directional appearance will be evaluated within the same reconstruction objective.

Quantization will be incorporated into refinement through an approximation of the final encoding operations. Measurements from encoded files will calibrate the storage term. Spatial paging will determine which parts of the representation remain resident during rendering.

## 6. Comparative Evaluation

The implemented comparison uses identical rectified capture images and reserved evaluation cameras. A Gaussian baseline is optimized with gsplat 1.5.3 using 16,000 initial primitives sampled along training-camera rays. Initialization depths follow a log-uniform distribution over the ARES search interval, and the corresponding training pixels initialize constant appearance. Camera parameters remain fixed. The optimization objective combines absolute RGB error with a structural dissimilarity term at weights of 0.8 and 0.2, respectively. The methods supplement specifies the densification schedule and remaining settings.

Each Gaussian checkpoint is exported and decoded before rendering. File size includes all delivered appearance data. Binary PLY retains floating-point Gaussian attributes, while SPZ introduces quantization and gzip compression. The basic SPLAT export stores constant appearance. Checkpoints follow a predefined schedule, with reserved observations used for subsequent evaluation.

Table 3 reports the indoor photographic comparison. Pooled PSNR includes every valid target pixel across the six evaluation cameras, with black retained in uncovered ARES regions. Structural similarity (SSIM) uses an 11 × 11 Gaussian window with standard deviation 1.5 and population covariance. Only fully valid windows contribute; camera-level SSIM scores are averaged. Decimal megabytes are used for file sizes.

| Representation | Training steps | Primitives | File size, MB | Pooled PSNR, dB | Mean SSIM |
|---|---:|---:|---:|---:|---:|
| ARES surface | — | 9,186 triangles | 0.503 | 7.12 | 0.068 |
| Gaussian SPZ | 1,000 | 48,812 splats | 0.803 | 14.44 | 0.523 |
| Gaussian SPZ | 3,000 | 114,252 splats | 3.069 | 14.65 | 0.538 |
| Gaussian SPZ | 7,000 | 138,847 splats | 5.311 | 14.61 | 0.536 |
| Gaussian PLY | 7,000 | 138,847 splats | 34.436 | 14.62 | 0.536 |
| Gaussian SPLAT | 7,000 | 138,847 splats | 4.443 | 14.65 | 0.536 |

The 1,000-step Gaussian checkpoint uses constant appearance. Harmonic degree reaches two at the 3,000-step checkpoint and three at the final checkpoint. Increased primitive count and appearance capacity therefore both contribute to the observed storage growth. Pooled PSNR changes by 0.17 dB between the first and final SPZ checkpoints. The ARES result's uncovered regions contribute directly to its lower full-image score. A supplementary comparison applies the same ARES surface mask to each representation and is retained in the machine-readable results.

The Gaussian training run completed in 133.8 seconds on an RTX 2080 Ti. Peak tensor allocation during training was 243.6 MB. The final SPZ model's decoded CUDA rendering had a median duration of 3.88 ms and a 95th percentile of 5.68 ms across 60 samples at 90 × 160 pixels. These measurements describe the gsplat CUDA execution path. A common browser-runtime benchmark remains necessary to compare rendering performance with the ARES surface implementation.

The portable [indoor result record](../tools/reconstruct/results/poster-2026-11-08.json) preserves checkpoint metrics and training settings. The comparison command also produces an interactive camera-indexed image viewer.

A second experiment uses the outdoor `dozer` capture from the same pinned dataset revision. Its 32 selected images provide 28 training views and four reserved cameras at 192 × 128 pixels. ARES uses eight reference images with four support cameras per reference. The depth search spans 2–12 calibration units with 192 hypotheses and a three-pixel sampling interval. The matching-cost threshold is 0.004. Gaussian initialization uses the same depth interval, with the remaining training settings retained from the indoor experiment.

| Outdoor representation | Training steps | Primitives | File size, MB | Pooled PSNR, dB | Mean SSIM |
|---|---:|---:|---:|---:|---:|
| ARES surface | — | 1,286 triangles | 0.513 | 2.94 | 0.005 |
| Gaussian SPZ | 1,000 | 79,686 splats | 1.338 | 15.39 | 0.385 |
| Gaussian SPZ | 3,000 | 177,748 splats | 5.000 | 15.39 | 0.404 |
| Gaussian SPZ | 7,000 | 192,861 splats | 7.781 | 15.38 | 0.398 |

The outdoor ARES result covers 5.48–15.84% of the valid evaluation domains. The resulting full-image error identifies geometric coverage as the immediate reconstruction constraint for this capture. The Gaussian optimization completed in 131.0 seconds. The portable [outdoor result record](../tools/reconstruct/results/dozer-2026-11-08.json) contains all evaluated exports, including PLY and basic SPLAT.

The initial comparison concerns static scenes. Dynamic reconstruction will require an evaluation protocol that accounts for temporal correspondence.

## Reproducibility

The executable implementation and dataset specification are described in the [experimental methods supplement](../tools/reconstruct/README.md). The accompanying [architecture assessment](reconstruction-ingest-assessment.md) identifies the format components used by the reconstruction system.
