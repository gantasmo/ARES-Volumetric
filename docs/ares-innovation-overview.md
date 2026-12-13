# Technical Innovation Overview: ARES Volumetric and ARES-Quest

## Abstract

ARES Volumetric and its companion headset application ARES-Quest unify volumetric video capture, 3D surface reconstruction, spatial editing, and hardware-accelerated playback into one portable pipeline. The system pairs 14-bit GPU-dequantized `meshoptimizer` geometry with closed-GOP hardware video bitstreams inside a single `.ares` v0.2 container, allowing standalone headsets and standard web browsers to stream and render dynamic 3D scenes without external workstations or multi-file asset directories. On Meta Quest 3, dual-eye depth-first stereo stitching, 6DoF pose-warped depth stabilization, adaptive planar quad merging, unbounded sparse-chunk TSDF fusion, and a temporally addressable `Texture2DArray` environment bank capture crisp foreground subjects alongside persistent multi-room surroundings, while optional wireless phone NPU and PC Studio links add neural segmentation, depth completion, and 360-degree human body synthesis.

## 1. Container and Runtime Architecture

ARES Volumetric replaces multi-file volumetric asset sequences with a single binary stream (`.ares` v0.2) designed for hardware-accelerated browser and headset playback. Geometry and imagery are coupled at closed Group of Pictures (GOP) boundaries so seeking, HTTP Range LOD streaming, and playback synchronization operate on one deterministic unit.

![Measured Quest 3 ARES v0.2 container sizes, adaptive planar triangle reduction, and CPU decode timings across Video, TSDF Object, and Planar Room modes](images/chart-quest-ares-benchmark.svg)

- **GPU-Native Quantized Geometry**: Vertex coordinates are quantized to 14 bits per GOP bounding volume and compressed with `meshoptimizer` (`0.224 ms/frame` measured on a 904-frame Quest 3 stereo video capture). Vertices remain in `UNorm16` form through upload and are dequantized directly inside the vertex shader, removing CPU float unpacking and cutting GPU memory bandwidth.
- **Hardware-Silicon Texture Transport**: Surface imagery is muxed directly inside each GOP block as closed AV1, VP9, HEVC, or AVC bitstreams. WebCodecs in browsers and Android `MediaCodec` on headsets decode textures on dedicated video hardware rather than loading per-frame image files, keeping a 60.27-second Quest 3 capture at `108.7 MB` (`1.80 MB/s`).
- **Unified Mesh, Gaussian Splat, and Audio Tracks**: The container carries triangle meshes (`MSHO`), dynamic 3D Gaussian splats (`SPLT`) with delta P-frame births and deaths sorted via a WebGPU GPU radix sort, and interleaved Opus audio blocks within one timeline.
- **World-Anchored Non-Destructive Editing and Targeted Temporal P-Frames**: Edits are stored as keyframed world-space regions (crop boxes, brushes, and SAM 3 bitmaps) in `.edits.json` sidecars so live previews and final bakes match regardless of changing per-frame vertex topology. When motion spans are coherent, targeted temporal registration aligns vertex connectivity across frames to emit position-delta P-frames.

## 2. Standalone Quest 3 Stereo Capture and Depth Reconstruction (`ARES-Quest`)

`ARES-Quest` runs standalone volumetric capture and playback on Meta Quest 3 by compiling `meshoptimizer` to ARM64 (`libaresmesh.so`) and encoding `1280×704` hardware `HVC1` video (`6.2 Mbps` at `15 fps`) alongside refined 3D geometry.

![Decoded Quest 3 volumetric video frame showing (1) stereo passthrough RGB, (2) 3D metric depth map, (3) adaptive planar wireframe mesh, and (4) rotated 3D point cloud](images/quest-video-depth-mesh-cloud.png)

1. **Depth-First Dual-Eye Stereo Stitching (`AresStereoStitch.shader`)**: Using per-device Camera2 extrinsics (`HeadFromCamera`), Pass 0 reprojects both hardware stereo depth slices (`_EnvironmentDepthTexture[0..1]`) into a centered virtual camera (`320×176` `RFloat`). Pass 1 fills pinholes and computes edge-jump metrics, and Pass 2 samples the primary Left passthrough camera at that refined surface depth while blending the Right camera across fringe regions, eliminating parallax ghosting on near hands.
2. **6DoF Pose-Warped Temporal Depth Stabilization**: `StabilizeDepthPoseWarped` warps each prior depth map into the current camera pose via 3D rotation and translation before applying inverse-depth exponential smoothing. This removes depth breathing during head motion and classifies steady background pixels (`staticDepthMask`) separately from moving subjects.
3. **RGB-Guided Inverse-Depth Straight-Line Enforcement**: `JointBilateralUpscale` and `EnforceStraightLines` snap coarse depth transitions to sharp passthrough RGB edges and enforce projective 3D collinearity (`1/z(s) = a·s + b`) along architectural edges, preserving crisp corners on walls, tables, and doorframes (`26,456` straight lines enforced across the 60.27 s capture).
4. **Watertight Adaptive Planar Quad Merging and LDI Disocclusion Skirts**: `BuildLdiReliefMesh` tests affine inverse-depth planarity (`1/z`) across `4×4` and `2×2` grid blocks, merging flat walls and tabletops into perimeter-stitched fans with unused-vertex compaction (`10,694` triangles per frame average versus `41,472` unmerged) while keeping `193×109` density on faces, hands, and silhouettes. Behind depth jumps, a second LDI backing layer propagates far-side depth and UV coordinates so lateral viewer parallax reveals continuous background instead of hollow cracks.

![3-pass depth-first stereo stitching and 6DoF pose-warped temporal depth stabilization pipeline](images/fig-depth-first-stereo-posewarp.svg)

![Watertight 4×4 and 2×2 perimeter-stitched planar quad merging and 2-layer LDI disocclusion skirt](images/fig-adaptive-merge-and-ldi.svg)

## 3. Multi-Room Environment Reconstruction and Memory

![Quest 3 environment texture capacity and measured pipeline latency comparison](images/chart-quest-pipeline-metrics.svg)

- **Temporally Addressable Paused-Frame Environment Bank (`.tenv`)**: During World-Locked video, `AresTemporalEnvBuilder` tracks up to 48 steady novel viewpoints (`< 55°/s`, `>= 18°` turn or `>= 0.30 m` walk) in an unbounded 5.5 cm 3D voxel hash and writes only newly observed geometry with `2×2` planar merging. On playback, `AresViewer` freezes each decoded `1280×704` frame into a GPU `Texture2DArray` slice via `Graphics.CopyTexture` (`~0.05 ms`), providing up to 43.2 megapixels of multi-room background imagery with zero duplicate texture bytes on disk and an `Offset 2, 2` depth bias so live moving subjects composite cleanly in front.

![Temporally addressable paused-frame Texture2DArray environment bank and depth-biased compositing](images/fig-temporal-env-bank.svg)

- **Unbounded Sparse-Chunk TSDF Object and Room Reconstruction**: Both `AresTsdfFusion` (`1.0 cm` Object, `2.2 cm` Space) and `AresSceneMemory` (`4.0 cm` Room) allocate `16³` voxel chunks dynamically on a spatial hash, removing fixed bounding-cube limits. Objects bake watertight Surface Nets meshes (`5.17 MB`, `306,776` vertices, `153,388` triangles in the measured table scan) with Taubin smoothing and `4096×4096` 6-view super-resolution `1280p` atlases; persistent rooms extract Manhattan and general flat planes via 2D greedy rectangle decomposition (`7.63 MB`, `6,967` panels, `56,578` triangles) paired with an area-proportional `2560×2560` photographic atlas.

![Planar morphological hole-filling, plane snapping, greedy straight-line rectangle merge, and area-proportional atlas packing](images/fig-planar-hole-fill-merge.svg)

![Real Quest 3 reconstructions: (1) 1.5 cm TSDF table object scan, (2) watertight TSDF wireframe mesh, and (3) low-poly Manhattan planar room with 2560×2560 photographic atlas](images/quest-tsdf-object-room-renders.png)

## 4. Hybrid Phone NPU, PC Studio Neural Completion, and Spatial UX

![RGB input, temporal neural depth alignment, and SAM 3 subject segmentation pipeline used for volumetric reconstruction](img/depth-vda-subject-compare.png)

- **Wireless Phone NPU Metric Fusion (`nLode`)**: Pairing a mobile NPU streams `yolo26n-seg` segmentation masks and neural `zipdepth` detail, which is least-squares anchored to Quest 3 hardware depth (`1/z_metric = a · d_neural + b`) for metric-scale micro-detail.
- **PC Studio Reconstruction and Real-Time Body Offload (`studio-upgrade.mjs`)**: Over local HTTP, takes can invoke server-side `SAM 3` segmentation, `MoGe-2` depth completion, and `SAM 3D Body` (`DINOv3`) 360-degree body synthesis assisted by audio-guided, horizontally un-mirrored mirror captures (`360° Self`). For live streaming, `instanthmr-worker.py` runs `instanthmr-nano.onnx` and `mhr-body.onnx` to return an 18,439-vertex (36,874-triangle) posed body mesh in 86.1 ms warm latency.
- **Untethered Spatial Controls**: Capture, thumbnail gallery management with 3D QWERTY renaming, timeline scrubbing, and seam-welded 3D sculpting run inside boundaryless passthrough using a palm-anchored radial menu, OpenXR hand microgestures, and two-hand finger-framing depth lock.

## 5. Summary and Implications

Together, ARES Volumetric and ARES-Quest move volumetric video out of multi-camera studio rigs and heavyweight offline asset pipelines onto untethered consumer hardware. Storing geometry in GPU-native quantized form alongside hardware-decoded video textures shrinks delivery to a single seekable stream, while adaptive planar simplification and temporally addressable keyframe banks let one standalone Quest 3 capture full-resolution moving subjects and expansive 3D environments within tight mobile bandwidth and memory budgets. Because the same `.ares` v0.2 container supports browser WebGPU playback, non-destructive world-anchored editing, and optional neural reconstruction via phone NPU or PC Studio offload, capture, editing, and distribution share one interoperable format from headset recording through final playback.

## 6. Planned Work

- **Phone-Captured Face Scans and Phone-Guided 360° Self Capture (`nLode`)**: Extend the paired `nLode` phone link so users can scan their face with the phone camera (headset on or off) and perform full 360-degree self-capture directly from the paired phone without needing a mirror or removing the headset mid-session.
