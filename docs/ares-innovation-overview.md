# Technical Overview: ARES Volumetric Container, Runtime, and Standalone Quest Capture

## 1. Purpose and System Architecture

ARES Volumetric defines a single-file binary container (`.ares` v0.2), a browser playback runtime targeting WebGPU and WebCodecs, and an untethered Meta Quest 3 capture and reconstruction application (`ARES-Quest`). Traditional volumetric video pipelines export per-frame meshes paired with individual PNG textures across hundreds of separate files, which creates high network request overhead and forces CPU-side decompression during playback. ARES consolidates mesh geometry, hardware-decodable video textures, optional Gaussian splat frames, and Opus audio into one GOP-aligned stream so a browser or standalone headset can fetch, seek, and render dynamic 3D captures from a single resource.

On a measured 272-frame volumetric recording (11,300 vertices per frame, 9.1 s at 30 fps), the raw OBJ and PNG source spans 1.58 GB across 544 files, and a sequence of Draco-compressed GLB assets totals 1.13 GB across 272 files. The equivalent ARES container reduces total delivered size to 49.7 MB in a single file (37.3 MB meshoptimizer geometry and 12.5 MB hardware-decoded AV1 video), with measured main-thread geometry decode times between 0.4 ms and 0.8 ms per frame.

## 2. Core Innovations in the ARES Runtime

1. **GPU-Native Quantized Geometry and Zero-Copy Video Textures.** Vertex positions are quantized to 14 bits within each GOP bounding box and remain quantized until the vertex shader dequantizes them on the GPU. Surface color imagery is muxed into closed GOP blocks encoded with AV1, VP9, HEVC, or AVC, allowing WebCodecs in browsers and `MediaCodec` on Android headsets to decode textures directly on dedicated video silicon.
2. **Unified Container for Meshes, Dynamic Gaussian Splats, and Audio.** Alongside triangle meshes (`MSHO`), ARES v0.2 defines a dedicated Gaussian splat track (`SPLT`) supporting both intra frames and delta P-frames with particle births and deaths, sorted on WebGPU using a GPU radix sort. Closed GOP boundaries also carry HTTP Range tier tables for adaptive LOD streaming and interleaved Opus audio blocks.
3. **World-Anchored Non-Destructive Editing and Targeted Temporal Compression.** Because per-frame volumetric meshes lack persistent vertex identifiers across time, the ARES editor defines edits as keyframed world-space regions (crop boxes, brush strokes, and SAM 3 segmentation bitmaps) stored in `.edits.json` sidecars that evaluate identically during live preview and final bake. For captures with coherent motion spans, targeted temporal registration aligns vertex topology across frames so delta P-frames encode position offsets rather than full intra meshes.

## 3. Standalone Quest 3 Capture Innovations (`ARES-Quest`)

`ARES-Quest` compiles `meshoptimizer` to an ARM64 shared library (`libaresmesh.so`) and pairs it with Qualcomm hardware `MediaCodec` (`HVC1` primary) to record and play back `.ares` files directly on the headset.

| Pipeline Component | Technical Mechanism | Measured or Structural Effect |
|---|---|---|
| Depth-First Dual-Eye Stereo Stitch | Camera2 per-lens extrinsics (`HeadFromCamera`) drive a 3-pass shader that fuses `_EnvironmentDepthTexture[0..1]` before reprojecting Left and Right passthrough RGB (`1280×704`) | Eliminates parallax ghosting on near hands while preserving wide stereo coverage |
| 6DoF Pose-Warped Depth Stabilization | Reprojects each depth pixel into the prior camera pose using 3D rotation and translation before inverse-depth exponential smoothing | Suppresses depth shimmer during head motion and isolates static background pixels (`staticDepthMask`) |
| Adaptive Planar Quad Merging | Evaluates affine inverse-depth planarity (`1/z`) across `4×4` and `2×2` grid blocks in `BuildLdiReliefMesh`, emitting perimeter-stitched fans with unused-vertex compaction | Reduces flat wall and table triangle counts while retaining `193×109` density on silhouettes and subjects |
| LDI Disocclusion Skirt | Propagates far-side depth and UV coordinates behind silhouette jump boundaries into a secondary backing layer | Prevents hollow gaps when the viewer translates laterally around foreground subjects |
| Temporally Addressable Environment Bank | Captures up to 48 novel steady viewpoints (`< 55°/s`, `>= 18°` turn or `>= 0.30 m` walk) in an unbounded 5.5 cm 3D voxel hash (`.tenv`) and freezes matching `1280×704` frames into a GPU `Texture2DArray` via `Graphics.CopyTexture` | Provides up to 43.2 megapixels of multi-room background texture with zero duplicate texture bytes in the `.ares` stream |
| Unbounded Sparse-Chunk TSDF | Allocates `16³` hashed voxel chunks dynamically (`1.0 cm` Object, `2.2 cm` Space, `4.0 cm` Room), extracting watertight Surface Nets meshes with `4096×4096` multi-view atlases or `2560×2560` Manhattan planar room atlases | Supports arbitrary room and object volumes without fixed bounding-cube cutoffs |

## 4. Hybrid NPU, PC Studio, and Natural Hand Interaction

When higher-complexity neural reconstruction is required, `ARES-Quest` bridges to sibling compute nodes without altering the standalone `.ares` output contract:

- **Wireless Phone NPU Offload (`nLode`)**: Pairing a mobile device via a 3D spatial keypad streams frames for real-time `yolo26n-seg` person segmentation and `zipdepth` neural detail, which is least-squares anchored to Quest 3 metric depth (`1/z_metric = a · d_neural + b`).
- **PC Studio Reconstruction Server (`studio-upgrade.mjs`)**: Over local HTTP (`adb reverse tcp:8766 tcp:8766`), `ARES-Quest` submits takes for server-side `SAM 3` segmentation, `MoGe-2` depth completion, and `SAM 3D Body` (`DINOv3`) 360-degree body reconstruction augmented by audio-guided, horizontally un-mirrored mirror captures (`360° Self`). For live body streaming, `instanthmr-worker.py` executes `instanthmr-nano.onnx` and `mhr-body.onnx`, producing an 18,439-vertex (36,874-triangle) posed body mesh in 86.1 ms warm latency.
- **Spatial Interaction**: All capture, gallery management, timeline scrubbing, and 3D mesh sculpting operations run inside boundaryless passthrough through a palm-anchored radial menu (`AresPalmMenu`), OpenXR hand microgestures, two-hand finger-framing focus lock, and fingertip 3D brushes.
