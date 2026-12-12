# Meta Quest 3 Scene Capture for ARES: Sensor Access and Reconstruction Architecture

Research date: 8 November 2026. Statements marked *(inference)* are derived by the author from cited material. Statements marked *(estimate)* are calculations that require measurement on the device. All other statements carry a source link.

## 0. Recommendation

The first component to build is the Tier A capture application: a native Unity application on the headset that records both passthrough RGB cameras with per-frame camera poses, together with environment depth, and writes a Nerfstudio `transforms.json` dataset that `tools/reconstruct` imports without modification. The Passthrough Camera API supplies timestamped frames, intrinsics and a camera pose evaluated at the frame timestamp, so the headset already provides metric calibration that the current pipeline obtains from COLMAP. Reconstruction then runs on the PC through the existing importer and gsplat comparison (Tier D). A live preview on the headset (Tier B) follows, using projective TSDF fusion of environment depth, which existing open-source Quest projects already run on the GPU. Full Gaussian optimization on the headset (Tier C) is judged infeasible at the quality and schedule of the current PC baseline, and plausible only as a short refinement schedule run while passthrough rendering is suspended.

## 1. Baseline in the ARES repository

The still-scene branch imports calibrated photographs through a native manifest, COLMAP text models or Nerfstudio `transforms.json`, reconstructs a textured surface by inverse-depth plane sweep, and writes a single ARES mesh frame with a PNG atlas (`docs/reconstruction-to-ares.md`, Section 2; `tools/reconstruct/README.md`, Sections 2–5). A gsplat 1.5.3 baseline trains on the same rectified images; the indoor `poster` comparison ran 7,000 steps in 133.8 s on an RTX 2080 Ti at 90 × 160 pixels, producing 138,847 splats and 5.311 MB in SPZ (`docs/reconstruction-to-ares.md`, Section 6). The splat profile decodes to 20 bytes per splat for base streams and 68 bytes with degree-three spherical harmonics (`docs/reconstruction-ingest-assessment.md`, Section 2). The mesh encoder accepts positions, optional UVs, optional normals and indices, with no per-vertex color attribute (`packages/encoder/src/geometry-encode.ts`, `EncodeMeshFrame`).

The Nerfstudio importer (`tools/reconstruct/calibration.mjs`, `nerfstudioCameras`) reads `frames[].transform_matrix` as a camera-to-world matrix in the OpenGL camera convention and converts it to the internal world-to-camera form R = diag(1, −1, −1) · R_c2wᵀ. It reads `fl_x`, `fl_y`, `cx`, `cy`, `w`, `h`, `camera_model` and `k1`–`k4`, `p1`, `p2` per frame or from the top level, accepts `OPENCV`, `OPENCV_FISHEYE`, `PINHOLE` and `SIMPLE_PINHOLE`, subtracts 0.5 from the principal point to move from pixel-edge to pixel-centre coordinates, and rescales intrinsics to the decoded image size. It ignores `applied_transform`, `depth_file_path` and `ply_file_path`. Image paths resolve relative to the manifest, and `--max-views` is limited to 4–512 (`calibration.mjs`, `importCalibration`). Export applies the fixed world rotation (x, y, z) → (x, −y, −z), which presumes a world with +y pointing down (`tools/reconstruct/README.md`, Section 5).

The demo application contains a Depth-Anything-V2 worker that runs through transformers.js on WebGPU with a WebAssembly fallback and returns relative inverse depth as float32 (`apps/demo/depth-worker.js`). No WebXR session code exists in `packages/core/src` or `apps/demo` *(inference from a repository search)*.

Two related Unity codebases already run the relevant Meta SDKs. The theDAW-XR package `com.gantasmo.passthrough` creates two `PassthroughCameraAccess` components at 1280 × 960, reads `GetCameraPose()` and `Intrinsics` for each, mirrors the SDK's sensor-crop computation, and reprojects through environment depth (`D:/Users/dtruj/Dev/theDAW-XR/Packages/com.gantasmo.passthrough/Runtime/GantasmoPassthroughStitch.cs`). That project uses `com.meta.xr.sdk.all` 203.0.0 with `com.unity.xr.openxr` 1.17.1 (`theDAW-XR/Packages/manifest.json`). Its `GantasmoStitchStreamer` encodes the stitched texture to H.264 through Android MediaCodec at a default of 1280 × 720, 30 fps and 6,000 kbps with one-second keyframes, and sends packets over `adb reverse` with the header `[u32 len][u8 type][u8 keyframe][f64 ptsUs]`; packet types are codec configuration, data and JSON metadata (`GantasmoStitchStreamer.cs`; `D:/Users/dtruj/Dev/theDAW/backend/modules/queststitch/bridge.py`). Its presentation timestamp is synthesised from the frame index (`ptsUs = frameIndex · 10⁶ / streamFps`), so it carries no camera capture time.

## 2. Device constraints

The following figures come from the user's measurements and notes.

- The SoC is SXR2230P with six Cortex-A78C cores; `/proc/cpuinfo` lists `asimddp` and `asimdhp` and lacks i8mm, bf16, SVE and SME. MemTotal is 7.76 GB, with 3.6–3.9 GB available during command-line runs (`quest3_measurements.md`, "CPU facts read from the device").
- The per-app limit is 5.75 GiB of PSS, and GPU memory counts toward it ([Meta Memory/RAM](https://developers.meta.com/horizon/essentials/memory-ram/); [Meta memory blog](https://developers.meta.com/horizon/blog/getting-a-handle-on-meta-quest-memory-usage/)).
- With passthrough enabled the CPU runs at level 3, 1.65 GHz; Boost reaches 2.36 GHz for at most 45 consecutive seconds and 20% of runtime ([Meta CPU and GPU levels](https://developers.meta.com/horizon/documentation/native/android/os-cpu-gpu-levels/); [Meta Boost](https://developers.meta.com/horizon/documentation/native/android/po-quest-boost/)). The measured AR bench pinned work to cpu3–cpu5 (`quest3_measurements.md`).
- GPU levels span 285–640 MHz ([Meta CPU and GPU levels](https://developers.meta.com/horizon/documentation/native/android/os-cpu-gpu-levels/)); a firmware update raised the default level from 545 to 599 MHz ([UploadVR, 2024-10-31](https://www.uploadvr.com/meta-quest-3-gpu-clock-speed-performance-boost/)). Adreno 740 has 1,536 FP32 ALUs and 2,089 GFLOPS at 680 MHz ([Wikipedia, Adreno](https://en.wikipedia.org/wiki/Adreno)). At 599 MHz this gives about 1,840 GFLOPS *(inference: linear clock scaling)*.
- OpenCL loading changed across OS releases, Vulkan is accessible, and no third-party NPU access is documented (`devices.md`, Section 9, citing [Meta forum](https://communityforums.atmeta.com/android-apps-143/request-for-supporting-dynamic-loading-opencl-157776) and [Meta Inference Engine](https://developers.meta.com/horizon/documentation/unity/unity-ai-unity-inference-engine/)).
- `adb push` measured 54–58 MB/s over USB (`quest3_measurements.md`, "Link behaviour").

For comparison, the RTX 2080 Ti used in the repository's gsplat run provides 13,448 GFLOPS FP32 and 616 GB/s ([Wikipedia, GeForce RTX 20 series](https://en.wikipedia.org/wiki/GeForce_RTX_20_series)). Its FP32 throughput is about 7.3 times that of the Quest GPU at 599 MHz *(inference)*.

## 3. Passthrough Camera API

### 3.1 Availability and access

The Passthrough Camera API requires Horizon OS v74 or later on Quest 3 or Quest 3S, is built on Android Camera2, and exposes the left and right forward RGB cameras ([Meta native PCA overview](https://developers.meta.com/horizon/documentation/native/android/pca-native-overview); [Meta Android passthrough camera](https://developers.meta.com/horizon/documentation/android-apps/passthrough-camera)). The Unity extension exists from v74 and an Unreal extension from v83 ([Meta native PCA overview](https://developers.meta.com/horizon/documentation/native/android/pca-native-overview)). Access requires `android.permission.CAMERA` or `horizonos.permission.HEADSET_CAMERA`, and passthrough must be enabled; `HEADSET_CAMERA` grants only the passthrough cameras ([Meta Unity PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/)). Camera2 clients identify the cameras through vendor tags `com.meta.extra_metadata.camera_source` (0x80004d00, value 0 for the passthrough RGB camera) and `com.meta.extra_metadata.position` (0x80004d01, 0 for left and 1 for right) ([Meta native PCA overview](https://developers.meta.com/horizon/documentation/native/android/pca-native-overview)).

### 3.2 Resolution, rate and cost

Supported resolutions are 1280 × 960, 1280 × 1280 from v83 and 1728 × 1728 from v209. Meta lists a 60 Hz data rate, 20–40 ms capture latency, about 1–2% GPU overhead per streamed camera, about 45 MB memory overhead and YUV420 internal format ([Meta native PCA overview](https://developers.meta.com/horizon/documentation/native/android/pca-native-overview); [Meta Unity PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/)). The 1280 × 960 image covers a rectangle smaller than the user's view, and 1280 × 1280 extends the vertical field without covering the full view ([Meta Unity PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/)). From v209 Camera2 also reports focus distance, exposure duration and sensor sensitivity per frame ([Meta native PCA overview](https://developers.meta.com/horizon/documentation/native/android/pca-native-overview)). The Horizon OS build on the user's headset determines which of these resolutions is present; MRUK package versions have reached 207.0.1 on Meta's registry ([npm.developer.oculus.com, com.meta.xr.mrutilitykit](https://npm.developer.oculus.com/com.meta.xr.mrutilitykit)).

### 3.3 Intrinsics, extrinsics and timestamps in Unity

The MRUK component `PassthroughCameraAccess` exposes `Intrinsics` with `FocalLength`, `PrincipalPoint`, `SensorResolution` and `LensOffset`, where `LensOffset` is "the translation and orientation of the camera sensor relative to the headset" ([MRUK API reference](https://developers.meta.com/horizon/reference/mruk/v83/class_meta_x_r_passthrough_camera_access)). Both cameras run simultaneously through two component instances with different `CameraPosition` values, `MaxFramerate` limits the stream rate, `GetColors()` returns CPU pixels at significant cost, and `GetTexture()` returns the GPU texture, with `AsyncGPUReadback` recommended for CPU access ([MRUK API reference](https://developers.meta.com/horizon/reference/mruk/v83/class_meta_x_r_passthrough_camera_access)).

The MRUK 207.0.1 source shows how pose and time are paired. Each frame carries a Unix timestamp and a monotonic nanosecond timestamp commented as "same time base as XrTime". `GetCameraPose()` calls the native `GetHeadsetPoseAtTime` with that monotonic timestamp and composes the result with `LensOffset`; the returned pose is the camera's world pose at the frame timestamp in Unity tracking space ([com.meta.xr.mrutilitykit-207.0.1.tgz](https://npm.developer.oculus.com/com.meta.xr.mrutilitykit/-/com.meta.xr.mrutilitykit-207.0.1.tgz), `Core/Scripts/PassthroughCameraAccess.cs`). The same file computes a centred sensor crop: the ratio of current to sensor resolution is normalised by its larger component, and the crop rectangle has that aspect ratio centred on the sensor. Its projection uses a pinhole model with no distortion term, and its viewport origin lies at the bottom-left. The pose is therefore available per frame without application-side timestamp interpolation, provided the pose is read through `GetCameraPose()` in the frame on which `IsUpdatedThisFrame` is true *(inference)*.

The Camera2 route outside MRUK exposes the standard `LENS_POSE_TRANSLATION`, `LENS_POSE_ROTATION`, `LENS_POSE_REFERENCE`, `LENS_INTRINSIC_CALIBRATION` and `SENSOR_INFO_TIMESTAMP_SOURCE` keys; `SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME` places `SENSOR_TIMESTAMP` in the `elapsedRealtimeNanos` time base ([Android CameraCharacteristics](https://developer.android.com/reference/android/hardware/camera2/CameraCharacteristics#LENS_POSE_REFERENCE)). Pairing such a timestamp with a head pose requires converting it to XrTime, for which OpenXR provides `xrConvertTimespecTimeToTimeKHR` ([XR_KHR_convert_timespec_time](https://registry.khronos.org/OpenXR/specs/1.1/man/html/XR_KHR_convert_timespec_time.html)). The open-source OpenQuestCapture project records Camera2 characteristics, including pose, intrinsics, distortion and timestamp source, as JSON, together with raw YUV_420_888 frames ([OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture), `CameraMetaData.cs`). Its companion reconstruction scripts interpolate the head pose at the image's Unix millisecond time and then apply the lens offset ([quest-3d-reconstruction](https://github.com/samuelm2/quest-3d-reconstruction), `scripts/dataio/image_data_io.py`). The MRUK route avoids that millisecond interpolation.

### 3.4 Unity integration with the user's stack

Meta's samples require Unity 6000.0.38f1 or newer and MRUK v81 or newer ([Unity-PassthroughCameraApiSamples](https://github.com/oculus-samples/Unity-PassthroughCameraApiSamples)); the current sample manifest pins MRUK 85.0.0 with `com.unity.xr.openxr` 1.15.1 (`Packages/manifest.json` at commit 3baac1a). MRUK 207.0.1 depends on `com.meta.xr.sdk.core` 207.0.1 (registry metadata). QuestRealityCapture combines MRUK 203.0.0 with `com.unity.xr.meta-openxr` 2.5.0 ([QuestRealityCapture](https://github.com/t-34400/QuestRealityCapture), `Packages/manifest.json`), which indicates that MRUK camera access can coexist with the AR Foundation stack the user builds with *(inference: the user's versions, meta-openxr 2.7.0 and AR Foundation 6.6.2, are newer and untested in that combination)*. Unity's Meta OpenXR package also implements a camera subsystem with `TryAcquireLatestCpuImageForPosition` for a specific camera ([Unity meta-openxr 2.6 API](https://docs.unity3d.com/Packages/com.unity.xr.meta-openxr@2.6/api/UnityEngine.XR.OpenXR.Features.Meta.MetaOpenXRCameraSubsystem.html)); whether that path exposes lens offset and a pose at frame time was not established from the documentation.

### 3.5 Policy

Camera images are classified as Device User Data under Meta's Developer Data Use Policy, and Teen and Youth account restrictions are not applied to applications installed through the developer hub ([Meta Unity PCA overview](https://developers.meta.com/horizon/documentation/unity/unity-pca-overview/)). A sideloaded research build therefore falls outside store review, while a store release would require a data-use declaration *(inference)*.

## 4. Environment depth, scene data and other sensors

### 4.1 XR_META_environment_depth

The runtime chooses the depth swapchain resolution and length, and a provider may own at most one swapchain ([Khronos, xrCreateEnvironmentDepthSwapchainMETA](https://registry.khronos.org/OpenXR/specs/1.1/man/html/xrCreateEnvironmentDepthSwapchainMETA.html)). The swapchain images are two-layer texture arrays, layer 0 for the left eye and layer 1 for the right, in `VK_FORMAT_D16_UNORM` or `GL_DEPTH_COMPONENT16` ([Khronos, XR_META_environment_depth](https://registry.khronos.org/OpenXR/specs/1.1/man/html/XR_META_environment_depth.html)). `xrAcquireEnvironmentDepthImageMETA` returns an image with `nearZ`, `farZ` and two views, each holding an `XrFovf` and an `XrPosef`; depth may only be accessed between `xrBeginFrame` and `xrEndFrame`, at most once per frame, and requires `com.oculus.permission.USE_SCENE` ([Meta native depth](https://developers.meta.com/horizon/documentation/native/android/mobile-depth/)). The minimum effective range is about 0.2 m ([Meta native depth](https://developers.meta.com/horizon/documentation/native/android/mobile-depth/)); Meta's early guidance recommended use out to about 4 m ([UploadVR, 2023-10-13](https://www.uploadvr.com/quest-3-depth-api-mixed-reality-dynamic-occlusion/)), and a 2025 report states operation to about 5 m ([UploadVR, 2025-05-02](https://www.uploadvr.com/developer-implemented-continuous-scene-meshing-quest-3-lasertag/)). Depth is computed from disparity between the front tracking cameras with assistance from a projected infrared pattern ([UploadVR, 2025-05-02](https://www.uploadvr.com/developer-implemented-continuous-scene-meshing-quest-3-lasertag/)). Hand removal replaces the wearer's hands with estimated background when `supportsHandRemoval` is true ([Meta native depth](https://developers.meta.com/horizon/documentation/native/android/mobile-depth/)).

Meta documents neither a fixed resolution nor an update rate. Meta's own `DepthTextureAccess` building block resamples each eye to a 320 × 320 grid in a compute shader before `AsyncGPUReadback` to the CPU, and asserts that the source texture is square ([com.meta.xr.sdk.core-207.0.1](https://npm.developer.oculus.com/com.meta.xr.sdk.core/-/com.meta.xr.sdk.core-207.0.1.tgz), `Scripts/BuildingBlocks/AIBlocks/DepthTools/DepthTextureAccess.cs`). The native resolution may differ from 320 and must be read from `xrGetEnvironmentDepthSwapchainStateMETA` on the device.

Metric conversion follows the Core SDK. With texel value d in [0, 1] and ndc = 2d − 1, linear depth is z = A / (ndc + B), where A = −2·f·n/(f − n) and B = −(f + n)/(f − n) for finite far plane f and near plane n, and A = −2n, B = −1 for an infinite far plane (`Scripts/EnvironmentDepth/EnvironmentDepthUtils.cs`, `ComputeNdcToLinearDepthParameters`). The per-eye projection is built from the four field-of-view tangents, and the view matrix is the inverse of TRS(createPoseLocation, createPoseRotation, (1, 1, −1)) (`CalculateDepthCameraMatrices`). A texel at normalised coordinates (u, v) therefore back-projects to the Unity-space point createPoseLocation + createPoseRotation · (z·(u(r + l) − l), z·(v(t + b) − b), z), where l, r, t, b are the tangent magnitudes *(inference from the projection matrix; the v origin must be confirmed on the device)*.

Two read paths exist. On the GPU, the depth texture array and per-eye reprojection matrices are bound as shader globals, which suits TSDF integration in a compute shader ([UXR.QuestMeshing](https://github.com/Uralstech/UXR.QuestMeshing)). On the CPU, a compute pass copies depth into a buffer and `AsyncGPUReadback` delivers it one or more frames later (`DepthTextureAccess.cs`). In the AR Foundation stack, `XROcclusionSubsystem.TryGetFrame` supplies timestamp, field of view, poses and near/far planes per frame, which OpenQuestCapture uses to export depth together with a descriptor of create-pose, tangents, near, far, width and height ([OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture), `DepthDataExtractor.cs`). A Quest Browser developer observed that the WebXR depth texture refreshed every 2–3 rendered frames in a three.js demo at about 90 fps ([Babylon.js forum, March 2025](https://forum.babylonjs.com/t/support-for-latest-webxr-features-in-babylon-js/54642)), which suggests a native rate in the 30–45 Hz range *(inference; requires measurement)*.

### 4.2 Scene mesh and spatial anchors

Space Setup produces a room scene model, including a concave global mesh, and must run on the device ([Meta blog, First Encounters](https://developers.meta.com/vr/blog/scene-mesh-destruction-first-encounters-meta-quest-developers-mixed-reality/); [MRUK scene data](https://developers.meta.com/horizon/documentation/unity/unity-mr-utility-kit-manage-scene-data/)). MRUK exposes it as vertex and index arrays ([MRUK GlobalMeshData](https://developers.meta.com/horizon/reference/mruk/v71/struct_meta_x_r_m_r_utility_kit_data_global_mesh_data/)). Meta publishes no triangle density for it. The global mesh is suitable as a coarse bound for depth search ranges and for culling, and its detail is insufficient as a reconstruction surface *(inference)*. Spatial anchors persist by UUID and can be reloaded and localised in later sessions ([Meta spatial anchors](https://developers.meta.com/horizon/documentation/unity/unity-spatial-anchors-persist-content/)). Expressing every recorded pose relative to one persisted anchor allows several capture sessions of the same room to share a world frame *(inference)*.

### 4.3 Raw stereo, infrared and time-of-flight

Meta documents Camera2 access to the passthrough RGB cameras and the front avatar camera only ([Meta Android passthrough camera](https://developers.meta.com/horizon/documentation/android-apps/passthrough-camera)). No documented API exposes the grayscale tracking cameras, the infrared projector or raw stereo pairs to third-party applications. Environment depth is the only metric depth product available.

## 5. WebXR on Quest Browser

- **Camera access.** A February 2026 report on Horizon OS v85 states that requesting `camera-access` in `immersive-ar` fails with "Feature 'camera-access' is not supported for mode: immersive-ar"; no Meta reply is recorded ([Meta forum](https://communityforums.atmeta.com/discussions/Questions_Discussions/request-webxr-raw-camera-access-camera-access-feature-in-quest-browser/1367463)). Meta's help page describes a "Headset cameras" site permission that gives a website "the real-time Passthrough camera feed" with camera metadata, one site at a time ([Meta help](https://www.meta.com/en-gb/help/quest/1406582186767703/)). Forum testers report that this feed arrives through `getUserMedia` without per-frame intrinsics or pose ([Babylon.js forum](https://forum.babylonjs.com/t/webxr-camera-passthrough-support/58274)). Browser 146.0 (21 April 2026) lists a fix for "experimental lens calibration and distortion for passthrough camera" ([Browser 146.0 notes](https://developers.meta.com/horizon/downloads/package/browser/146.0/)); the delivery mechanism for that calibration is undocumented.
- **Depth sensing.** The Depth Sensing module defines `cpu-optimized` and `gpu-optimized` usage, `luminance-alpha`, `float32` and `unsigned-short` formats, `normDepthBufferFromNormView`, `rawValueToMeters`, texture-array delivery with `imageIndex`, and an `XRGPUBinding.getDepthInformation` path for WebGPU ([W3C Editor's Draft, 25 August 2026](https://immersive-web.github.io/depth-sensing/)). Quest Browser updated its implementation to the current specification in Browser 36.5 ([Babylon.js forum](https://forum.babylonjs.com/t/support-for-latest-webxr-features-in-babylon-js/54642)) and added "in-browser WebXR depth projection" in 146.0 ([Browser 146.0 notes](https://developers.meta.com/horizon/downloads/package/browser/146.0/)). Support for `cpu-optimized` usage on Quest was not confirmed.
- **WebGPU.** Browser 146.0 "enabled experimental support for WebGPU in WebXR"; later releases add WebGPU space-warp layers (149.1), foveation (150.1) and composition layers (152.1) ([Meta web release notes](https://developers.meta.com/horizon/release-notes/web/)). A January 2026 report described the WebXR–WebGPU binding as unavailable before that release ([Meta forum](https://communityforums.atmeta.com/discussions/Questions_Discussions/webgpu-compute-into-webxr-on-quest/1360706)). WebGPU adapter limits on Quest were not found in a published source.

A capture inside the ARES web runtime can therefore obtain head poses, GPU depth and a `getUserMedia` RGB stream, but the camera's lens offset, intrinsics and capture time relative to `XRFrame` time are not exposed through a documented interface. The browser path suits a live depth-only preview and is unsuitable as the calibrated-dataset source until camera metadata is exposed *(inference)*.

## 6. Existing capture systems and reconstruction research

### 6.1 Headset capture applications

- **Meta Horizon Hyperscape Capture.** Capture runs on Quest 3 or 3S, "Hyperscape Capture data is processed on Meta's servers", processing "can take up to 8 hours", viewing uses on-device rendering, and no export is offered ([Meta help](https://www.meta.com/help/quest/1088536553019177/)). UploadVR reported a 30-second initial room scan followed by 5–10 minutes of close walking, with processing 1–8 hours later ([UploadVR, 2025-09-17](https://uploadvr.com/meta-horizon-hyperscape-photorealistic-scene-capture-quest-3)).
- **OpenQuestCapture and QuestRealityCapture.** These MIT-licensed Unity projects record HMD and controller poses, stereo YUV_420_888 frames, Camera2 characteristics and per-eye environment depth at a default 3 fps ([OpenQuestCapture](https://github.com/samuelm2/OpenQuestCapture)). QuestRealityCapture specifies an MRUK backend that stores RGBA frames with `GetCameraPose()` per frame and pairs stereo frames by minimum timestamp difference ([QuestRealityCapture specs](https://github.com/t-34400/QuestRealityCapture), `specs/mruk_recording_format.md`). The companion pipeline converts sessions to a COLMAP sparse model with Open3D ([quest-3d-reconstruction](https://github.com/samuelm2/quest-3d-reconstruction)).
- **Room Scan Exporter v0.3.** The headset sends scans over Wi-Fi to a Windows companion that refines poses with COLMAP and trains splats with Brush in about 3, 10 or 40 minutes for its three quality levels on a fast GPU ([Radiance Fields, 2026-10-18](https://radiancefields.com/room-scan-exporter-v0-3-brings-gaussian-splats-to-quest-3)).
- **SplataraScan.** The vendor states "on-headset training, no desktop GPU required" using FastGS, with SOG export, and publishes no timing or splat counts ([Radiance Fields, Splatara](https://radiancefields.com/platforms/splatara)).
- **Live meshing.** Lasertag builds a GPU volume from depth frames during play and meshes it with marching cubes; its source uses the PolyForm Noncommercial license ([UploadVR, 2025-05-02](https://www.uploadvr.com/developer-implemented-continuous-scene-meshing-quest-3-lasertag/); [lasertag](https://github.com/anaglyphs/lasertag)). UXR.QuestMeshing (Apache-2.0) integrates depth into a TSDF in a compute shader and meshes with Surface Nets; defaults are 0.1 m voxels, a 256 × 64 × 256 grid, 45 Hz TSDF updates, 1 Hz mesh refresh, 262,144 triangles and a 1–4 m depth window ([UXR.QuestMeshing quick start](https://uralstech.github.io/UXR.QuestMeshing/DocSource/QuickStart.html)). Neither project publishes GPU timings.

### 6.2 Mobile and SLAM-based Gaussian reconstruction

- **PocketGS** trains 3DGS on an iPhone 15 (A16, 6 GB) with Metal. Coarse ARKit or ARCore poses are refined by GPU bundle adjustment, a single-reference plane-sweep MVS builds a dense prior, and Gaussians are seeded as normal-oriented discs. On MobileScan, 500 steps produce 168k Gaussians and 23.67 dB PSNR, with 255.2 s average total time and peak memory below 3 GB; removing initialisation lowers PSNR to 22.49 dB ([arXiv 2601.17354](https://arxiv.org/html/2601.17354)). The A16 GPU has five cores at 1,398 MHz ([Wikipedia, Apple A16](https://en.wikipedia.org/wiki/Apple_A16)), which gives about 1.79 TFLOPS under an assumed 128 FP32 lanes per core, comparable to the Quest GPU *(inference)*.
- **Photo-SLAM** on Jetson AGX Orin averages 17.9 fps tracking, 116 fps rendering and 31.98 dB PSNR for RGB-D input on Replica, with operation time reported as "<<5 mins" ([arXiv 2311.16728, Table 1](https://arxiv.org/html/2311.16728v2)). The Orin GPU has 2,048 cores at up to 1.3 GHz and 204.8 GB/s ([NVIDIA Jetson Orin](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)), about 5.3 TFLOPS or 2.9 times the Quest GPU *(inference)*.
- **MonoGS** "runs live at 3fps" ([arXiv 2312.06741](https://arxiv.org/abs/2312.06741)). Gaussian-Plus-SDF SLAM states that Gaussian SLAM runs below 20 fps, and reaches over 150 fps on Azure Kinect sequences by fusing a coloured SDF without iterative optimisation and optimising Gaussians only where the SDF fails, with about 50% fewer Gaussians ([arXiv 2509.11574](https://arxiv.org/abs/2509.11574)). Hardware for both figures is not given in the abstracts.
- **Rendering on mobile GPUs.** Mobile-GS removes depth sorting through an order-independent scheme and leaves training on desktop hardware ([arXiv 2603.11531](https://arxiv.org/abs/2603.11531)). VkSplat implements 3DGS training in Vulkan compute for desktop GPUs ([arXiv 2605.00219](https://arxiv.org/abs/2605.00219)). No published measurement of 3DGS training on an Adreno GPU was found.

The headset already provides six-degree-of-freedom tracking, so the tracking half of SLAM systems is unnecessary; the relevant on-device workload is mapping from posed RGB and metric depth *(inference)*.

## 7. Architecture

### 7.1 Tier A: calibrated dataset written on the headset

**Recording.** Two `PassthroughCameraAccess` instances run at 1280 × 960 (or 1280 × 1280 where available). A keyframe selector stores a frame when the camera has moved at least 5 cm or rotated at least 5° since the previous stored frame, capped at 3 frames per second per camera, which matches the OpenQuestCapture default rate. For each stored frame the application records the monotonic timestamp, `GetCameraPose()`, `Intrinsics`, `CurrentResolution` and the v209 exposure metadata where present. Pixels come from `GetTexture()` through `AsyncGPUReadback` and are written as raw YUV or RGBA to app storage on a worker thread. Environment depth is acquired on every frame on which a new depth image arrives and stored with its near/far planes, tangents, create-pose and timestamp. All poses are expressed in one tracking space, preferably relative to a persisted spatial anchor. A post-capture step converts the recording to PNG and writes `transforms.json`, either on the headset during a loading state or on the PC after `adb pull`.

**File layout.**

```text
quest-capture-<UTC timestamp>/
  transforms.json            Nerfstudio manifest read by tools/reconstruct
  images/L_000123.png        8-bit sRGB, top row first
  images/R_000124.png
  depth/L_000123.png         optional 16-bit depth in mm, reprojected into the RGB view; 0 = unknown
  envdepth/000045.d16        raw two-layer D16 environment depth
  envdepth.jsonl             per depth frame: t_ns, nearZ, farZ, per-eye tangents and create-pose (Unity)
  frames.jsonl               per RGB frame: camera, t_ns, Unity position and rotation, raw intrinsics
  points3d.ply               optional seed points from depth fusion, referenced by ply_file_path
  session.json               OS build, SDK versions, sensor resolution, lens offsets, exposure settings
```

**`transforms.json`.** Left and right cameras have separate intrinsics, so intrinsics are written per frame; Nerfstudio requires that a per-frame field appear on every frame ([Nerfstudio data conventions](https://docs.nerf.studio/quickstart/data_conventions.html)), and the ARES importer resolves each field per frame before the top level (`calibration.mjs`).

```json
{
  "camera_model": "PINHOLE",
  "ares_source": "quest3-pca",
  "ply_file_path": "points3d.ply",
  "frames": [
    {
      "file_path": "images/L_000123.png",
      "depth_file_path": "depth/L_000123.png",
      "w": 1280, "h": 960,
      "fl_x": 0.0, "fl_y": 0.0, "cx": 0.0, "cy": 0.0,
      "transform_matrix": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,0,0,1]]
    }
  ]
}
```

`applied_transform` is omitted because the ARES importer ignores it; Nerfstudio's parser substitutes a COLMAP default only for datasets produced by its COLMAP processing, and its default `orientation_method` is `"up"`, which reorients from the mean camera up vector ([nerfstudio_dataparser.py](https://github.com/nerfstudio-project/nerfstudio/blob/main/nerfstudio/data/dataparsers/nerfstudio_dataparser.py)). `camera_model` becomes `OPENCV` with `k1`, `k2`, `p1`, `p2` only if Camera2 reports a non-zero `LENS_DISTORTION` for the delivered stream.

**Pose conversion.** Unity uses a left-handed world with +y up and +z forward, and a camera with +x right, +y up and +z along the optical axis, which is the frame `ViewportPointToLocalRay` assumes. The dataset world is defined as W = F·U with F = diag(1, −1, 1), which is right-handed with +y down and matches the presumption of the ARES export rotation (Section 1). Nerfstudio cameras use +x right, +y up and +z backward ([Nerfstudio data conventions](https://docs.nerf.studio/quickstart/data_conventions.html)), so the camera-axis change is D = diag(1, −1, −1) composed with F. For a Unity camera pose with position p and rotation matrix R = [r_ij] from `GetCameraPose()`:

```text
transform_matrix = [ F·R·F·D   F·p ]
                   [ 0 0 0      1  ]

                 = [  r00   r01  -r02   px ]
                   [ -r10  -r11   r12  -py ]
                   [  r20   r21  -r22   pz ]
                   [  0     0     0     1  ]
```

The ARES importer then yields the world-to-camera rotation diag(1, −1, −1)·(F·R·F·D)ᵀ = F·Rᵀ·F, which equals the OpenCV camera's world-to-camera rotation in W *(derivation by the author; a Unity identity camera maps to transform_matrix = diag(1, −1, −1, 1), whose camera up axis is world −y, the Unity up direction)*. Lengths remain in metres, so `--near` and `--far` take metric values.

**Intrinsics conversion.** Let (W, H) be `CurrentResolution`, (S_x, S_y) be `SensorResolution`, (f_x, f_y) be `FocalLength` and (p_x, p_y) be `PrincipalPoint`. Following `CalcSensorCropRegion`, define g = (W/S_x, H/S_y) / max(W/S_x, H/S_y), crop origin o = (S_x(1 − g_x)/2, S_y(1 − g_y)/2), crop width c_w = S_x·g_x and image scale s = W / c_w. Then:

```text
fl_x = f_x · s
fl_y = f_y · s
cx   = (p_x − o_x) · s
cy   = H − (p_y − o_y) · s      (rows written top-first)
```

The flip of `cy` follows from the bottom-left viewport origin in `PassthroughCameraAccess` and the bottom-up row order of Unity readback, which `GantasmoStitchStreamer` also corrects with `flipVertical` *(inference)*. The principal point is treated as a continuous pixel-edge coordinate, which matches the importer's subtraction of 0.5 *(inference)*. Both assumptions require the reprojection test in Section 8.

**Depth for the RGB views.** Environment depth is back-projected with the formula in Section 4.1, transformed to W with F, projected into each stored RGB view and written as 16-bit millimetres with zero for unknown pixels, the Nerfstudio convention ([Nerfstudio data conventions](https://docs.nerf.studio/quickstart/data_conventions.html)). The depth frame nearest in time to the RGB frame is used, and points are carried through world coordinates, so no time interpolation of depth pose is needed. `tools/reconstruct` does not read depth yet. Two importer extensions follow directly: per-reference `--near`/`--far` bounds taken from the depth percentiles of that reference view, and Gaussian initialisation from `points3d.ply` in place of the 16,000 random-ray primitives used by the comparison command *(proposed)*.

**Recording cost** *(estimate)*. A 1280 × 960 YUV420 frame occupies 1.84 MB. Three frames per second from two cameras for three minutes give 1,080 frames and 1.99 GB, which `adb pull` transfers in about 36 s at the measured 55 MB/s. Readback at that rate moves about 11 MB/s of YUV or 29 MB/s of RGBA. Camera streaming adds about 1–2% GPU per camera and about 45 MB of memory.

### 7.2 Tier B: live preview on the headset

The preview integrates environment depth into a voxel TSDF in a compute shader, colours voxels from the passthrough RGB textures projected with `GetCameraPose()`, and extracts a surface at about 1 Hz. UXR.QuestMeshing demonstrates the pipeline on Quest with Apache-2.0 code and the Meta OpenXR depth path (Section 6.1). For ARES output, each surface sample becomes a flat Gaussian oriented by the TSDF gradient with degree-zero colour, which the splat profile stores directly, as in the disc initialisation of PocketGS. A mesh export would require a UV atlas, because the mesh encoder has no vertex colour attribute (Section 1).

**Compute budget** *(estimate)*. A room of 4 × 2.5 × 4 m at 2 cm voxels contains 5.0 million voxels; with half-precision distance and weight plus RGBA8 colour (8 bytes), the volume occupies 40 MB, about 0.7% of the PSS limit. Integrating 15 depth frames per second touches at most 75 million voxels per second. At about 60 floating-point operations and 16 bytes of traffic per voxel, the load is about 4.5 GFLOP/s, 0.25% of the 1,840 GFLOPS at 599 MHz, and about 1.2 GB/s of memory traffic. Restricting integration to voxel bricks inside the depth frustum lowers both figures. Surface extraction at 1 Hz over the same grid adds a comparable once-per-second pass. A preview of 300,000 splats at 68 bytes occupies 20 MB decoded. The binding constraints are the 13.9 ms frame at 72 Hz, the compositor and Guardian running at higher GPU priority than the application ([Meta GPU measurement blog](https://developers.meta.com/horizon/blog/how-to-obtain-stable-gpu-measurements-on-quest/)), and the CPU at 1.65 GHz on three application cores; GPU dispatch of integration keeps CPU work to readback scheduling and file writes. The depth resolution, depth rate and the passthrough compositor's GPU share must be measured before these estimates are relied on.

### 7.3 Tier C: full optimisation on the headset

The repository baseline required 133.8 s for 7,000 steps at 90 × 160 pixels on an RTX 2080 Ti. Scaling by FP32 throughput alone gives about 16 minutes on the Quest GPU at 599 MHz; scaling by memory bandwidth, where the 2080 Ti has roughly ten times a 64-bit LPDDR5X interface, gives over 20 minutes *(estimate; Quest bandwidth is unpublished)*. A useful headset capture at 640 × 480 has 21 times more pixels per view than that baseline, and rasterisation and backward passes scale with covered pixels, so a 7,000-step schedule at that resolution would take hours *(estimate)*. The port itself is unbuilt: Unity compute or Vulkan kernels for the forward and backward rasteriser, with the floating-point atomic support of Adreno 740 under Vulkan still to be checked.

PocketGS supplies the favourable bound: 500 steps with depth-like initialisation in 255 s total on a GPU of similar FP32 class, with peak memory below 3 GB (Section 6.2). The verdict is that a 500–1,000-step refinement, seeded from Tier B surfels and run at reduced resolution while passthrough rendering is paused under a loading state, is plausible within roughly 5–10 minutes and fits the memory limit *(estimate)*. Matching the PC baseline's 7,000-step schedule or its full-resolution quality on the headset is infeasible within a session. Thermal behaviour at sustained GPU load is unmeasured; Meta reports that throttling is much more common at GPU level 5 ([Meta Boost](https://developers.meta.com/horizon/documentation/native/android/po-quest-boost/)).

### 7.4 Tier D: offload to the PC over ADB

Two transports are available. For datasets, the Tier A recording is pulled with `adb pull` at about 55 MB/s and processed on the PC by `npm run reconstruct -- --transforms <capture>/transforms.json --near 0.3 --far 4 ...` and `npm run reconstruct:compare`, with optional COLMAP pose refinement through point triangulation from known poses. For live use, the `queststitch` transport carries per-camera H.264. Three changes make it suitable for reconstruction: the presentation timestamp becomes the camera timestamp, a new packet type carries `{camera, t_ns, Unity pose, intrinsics, W, H}` per frame, and each camera is encoded unstitched at its native resolution at 20–30 Mbps. The stitched output used by theDAW is a homography reprojection with a feathered seam and has no single pinhole model, so it is unsuitable as reconstruction input *(inference from `GantasmoPassthroughStitch.cs`)*. H.264 compression adds block artefacts to photometric loss, so the lossless recording remains the reference dataset and the live stream serves preview and keyframe selection on the PC *(inference)*.

### 7.5 People in the scene

TSDF fusion and the still-scene pipeline assume a static scene. A person who remains still during capture is reconstructed with the room; motion produces ghosting in both fusion and optimisation *(inference)*. Hand removal in environment depth covers only the wearer's hands (Section 4.1). A moving subject belongs in the repository's separate video-to-volumetric-people path, with the headset recording supplying a metric camera trajectory and environment depth for the background *(proposed)*.

## 8. Build order and first experiment

Tier A is built first, since every other tier consumes its calibration, and Tier D's dataset path requires no new transport. Tier B follows, reusing the Tier A pose and depth plumbing.

The first experiment validates the calibration chain. A tabletop scene with printed texture and a ruler is captured for 60 seconds with both cameras at 1280 × 960, keyframes at up to 3 fps per camera, and environment depth on every new depth frame. The recording is converted to `transforms.json` as in Section 7.1. The following measurements decide whether the conventions hold.

1. Environment-depth points projected into each RGB image must align with image edges; the median reprojection residual against manually marked corners should be below 2 pixels at 1280 × 960. A vertical or horizontal mirror or a constant offset identifies an error in the `cy` flip or crop formula.
2. The distance between two ruler marks triangulated from left and right images must match the ruler in metres, which verifies metric scale and the lens offsets.
3. `npm run reconstruct` runs with `--near 0.3 --far 2` and metric bounds; coverage and covered PSNR on held-out frames are compared with a COLMAP calibration of the same images through `npm run reconstruct:capture --photos`.
4. `npm run reconstruct:compare` trains gsplat on the same capture, once with random-ray initialisation and once with depth-derived seed points, and records PSNR at 1,000 and 7,000 steps.

The same build logs the device facts listed in Section 9.

## 9. Open questions that require the headset

1. Horizon OS build and the resolutions returned by `GetSupportedResolutions` for each camera, including whether 1280 × 1280 and 1728 × 1728 are present.
2. `SensorResolution`, `FocalLength`, `PrincipalPoint` and `LensOffset` values for both cameras, and whether Camera2 reports non-zero `LENS_DISTORTION` for the delivered stream.
3. Image row order and principal-point origin in the readback, settled by the reprojection test.
4. Delivered camera frame rate with both cameras active under `MaxFramerate`, the timestamp offset between left and right frames, the shutter type, and whether exposure can be locked.
5. Environment depth swapchain width and height from `xrGetEnvironmentDepthSwapchainStateMETA`, new-image rate, `nearZ` and `farZ` values, and latency between depth timestamp and frame display time.
6. GPU time of TSDF integration and passthrough at GPU level 599 MHz, measured with OVR Metrics, and CPU headroom on cpu3–cpu5 at 1.65 GHz while recording.
7. Sustained thermal behaviour during a 3-minute recording and during a 10-minute GPU optimisation run.
8. Vulkan feature support on Adreno 740 relevant to a training port, including shader float atomics.
9. Quest Browser behaviour: `navigator.gpu` adapter limits, `depth-sensing` with `cpu-optimized` usage, the `getUserMedia` passthrough device list, and any camera metadata exposed after the Browser 146 calibration fix.
10. Coexistence of MRUK `PassthroughCameraAccess` with `com.unity.xr.meta-openxr` 2.7.0 and AR Foundation 6.6.2 in one build, or a decision to build the capture application on the theDAW-XR stack, which already runs both cameras with environment depth.

## 10. Camera characteristics read from the headset

The following values were read on 8 November 2026 with `adb shell dumpsys media.camera` from the Quest 3 with serial 2G0YC5ZGBW01VT, build `53145330016600520`, Android 14. They partly settle questions 1 and 2 of Section 9.

Camera2 lists five virtual devices. Devices 50 and 51 carry `com.meta.extra_metadata.camera_source` 0, the passthrough RGB camera, with `position` 0 (left) and 1 (right). Device 60 carries `camera_source` 3 and delivers both cameras side by side in one frame at 3456 × 972, 3456 × 1296 or 3456 × 1728, which gives left and right images captured under one request. Device 70 carries `camera_source` 3 with single-camera sizes up to 1728 × 1728. Device 1 carries `camera_source` 1 with sizes up to 1600 × 1200.

| Property | Left (device 50) | Right (device 51) |
| --- | --- | --- |
| Pixel array and active array | 1728 × 1728 | 1728 × 1728 |
| Output sizes | 320 × 240 to 1728 × 1728, including 1280 × 960, 1280 × 1080 and 1280 × 1280 | same |
| Intrinsic calibration fx, fy, cx, cy, skew (pixels, full array) | 1168.30, 1168.30, 870.95, 861.00, 0 | 1166.99, 1166.99, 859.13, 859.58, 0 |
| Lens pose translation (m) | −0.0321, −0.0175, −0.0629 | 0.0319, −0.0174, −0.0628 |
| Lens pose rotation (x, y, z, w) | −0.99538, −0.00216, −0.00323, 0.09598 | −0.99551, −0.00369, 0.00173, 0.09453 |
| Pose reference | GYROSCOPE | GYROSCOPE |
| Target frame rate ranges | 15, 30 and 60 fps | same |
| Timestamp source | UNKNOWN | UNKNOWN |
| `android.lens.distortion` | absent | absent |

The 1728 × 1728 size is present, so the build includes the v209 resolution set described in Section 3.2. The full-array focal length of 1168 pixels corresponds to a horizontal and vertical field of view of about 73.0 degrees *(inference: 2·atan(864/1168))*. The baseline between the two lens centres is 0.0639 m. The rotation quaternion corresponds to a rotation of about 169 degrees about the reference x axis, which combines the axis flip between the camera and gyroscope frames with a downward camera tilt of about 11 degrees *(inference)*. The absence of a distortion key is consistent with the pinhole model used by MRUK, and the reprojection test in Section 8 remains the check that delivered images are rectified. A timestamp source of UNKNOWN means the timestamps are not guaranteed to share the `elapsedRealtimeNanos` time base, which supports reading poses through MRUK's `GetCameraPose()` at the frame's monotonic timestamp in place of the Camera2 route.

Intrinsics for an output size other than 1728 × 1728 follow from the MRUK crop rule in Section 3.3: the crop is centred on the sensor with the output's aspect ratio, and the focal length and principal point scale by the ratio of output width to crop width.

## 11. Implemented Direct-to-ARES Capture Systems (December 2026)

Two capture paths were implemented and evaluated in December 2026: a PC-hosted direct-to-ARES streaming pipeline with optional mobile NPU offload, and a standalone untethered Meta Quest 3 companion application located in the sibling `ARES-Quest` repository.

### 11.1 Direct-to-ARES live encoder and depth refinement

The `@ares/encoder` package adds `packages/encoder/src/live-capture.ts`, `packages/encoder/src/depth-refine.ts`, and `packages/encoder/src/capture-calib.ts`, paired with an HTTP ingest bridge (`tools/capture-bridge.mjs`) and a mobile offload client (`tools/nlode-live-capture.py`). Incoming RGB frames and depth maps pass through an O(N) inverse-depth RGB-guided filter (`guidedDepthRefine`) that snaps coarse depth boundaries to color edges. Strong image gradients are grouped into straight segments and fitted in inverse-depth space (`1/z(s) = a·s + b`) by `enforceStraightLines`, preserving geometric collinearity under perspective projection using headset metric depth, multi-frame parallax depth, or single-image depth.

Foreground person and object segmentation (`autoForegroundMask`) combines external instance masks with exterior-connected background fringe peeling (`jumpRatio > 1.63`), removing background bleed strictly from pixels adjacent to the mask exterior so limbs and head geometry remain intact. When no external segmentation mask is available, a border flood-fill over depth salience isolates foreground subjects automatically. `LiveVolumetricEncoder` pipelines closed-GOP meshopt geometry encoding and parallel hardware or software video texture encoding directly into `.ares` v0.2 files.

End-to-end tests ran on a public indoor walking sequence (`60` frames, `672 × 384`) using a paired Samsung Galaxy S26 Ultra (`SM-S948U`) over Tailscale running `zipdepth` on the Hexagon v81 NPU (`31.3 ms` per frame) and `yolo26n-seg` on the Adreno 840 GPU (`5.4 ms` per frame) over separate `nLode` sessions with `jpeg:92` compact depth transport:

- **Masked person capture (`public-person-masked.ares`):** `60/60` frames masked with complete head, shoulder, and arm silhouette (`y = 127..383`), encoded to `762.6 KB` (`12.71 KB/frame`) with VP9 (`672 × 384`) and I+P meshopt geometry.
- **Full-scene capture (`public-walking-scene.ares`):** `60` frames encoded to `3.63 MB` (`61.97 KB/frame`) at `8.1 fps` end-to-end throughput, with `2,613` straight 3D segments enforced (`42–46` segments per frame).

### 11.2 Standalone untethered Meta Quest 3 companion application (`ARES-Quest`)

A standalone Unity 6000.6.0f1 application was built in `../ARES-Quest` using `com.unity.xr.meta-openxr` 2.7.0, `com.unity.xr.hands` 1.10.0, and `dev.nlode`, declared boundaryless through `com.oculus.feature.BOUNDARYLESS_APP`. On-device encoding requires no PC connection or USB tether.

- **Native ARM64 geometry codec (`libaresmesh.so`):** Compiles `meshoptimizer` (`vertexcodec.cpp` and `indexcodec.cpp`) with 16 KB page alignment and exports both encoding (`ares_encode_vertices`, `ares_encode_indices`) and decoding (`ares_decode_vertices`, `ares_decode_indices`) entry points.
- **Dual-eye depth-aware stereo capture (`AresStereoStitch.shader`):** Acquires synchronized left and right passthrough RGB frames via `MetaOpenXRCameraSubsystem.TryAcquireLatestStereoCpuImagePair`, applies Camera2 per-eye lens extrinsics, and reads both hardware stereo slices of `_EnvironmentDepthTexture` (`AROcclusionManager` + `ARShaderOcclusion`). Each output pixel of a centered `102°` horizontal field-of-view virtual camera reprojects through its metric depth into both physical cameras and feather-blends across the overlap, widening horizontal coverage relative to single-eye capture while eliminating seam parallax doubling.
- **Hardware video textures (`AresVp9HardwareEncoder.cs`):** Probes Android `MediaCodec` hardware encoders (`HVC1`, `AVC1`, `VP09`) at 64-pixel-aligned `1280 × 704` resolution, queries `stride` and `slice-height` from `getInputFormat()` to avoid Qualcomm chroma plane misalignment, and prepends cached codec configuration headers onto every keyframe for independent GOP seeking.
- **Capture modes and playback (`AresQuestCaptureRig.cs`, `AresViewer.cs`):** Video mode records multi-frame `1280 × 704` hardware-encoded `.ares` clips with `144 × 80` 14-bit meshes refined by joint cross-bilateral RGB upscaling, guided filtering, and straight-line enforcement. Object and space mode fuses up to `16` steady walk-around views into a voxel-deduplicated (`1.5 cm`) world-space triangle mesh with a `2048 × 2048` texture atlas stored natively as `.ares` v0.2. Finished captures spawn directly in passthrough via hardware `MediaCodec` playback with contrast-adaptive sharpening.
- **Natural hand interaction (`AresPalmMenu.cs`, `MicrogestureFeature.cs`, `AresPairingKeypad.cs`):** Interaction uses a left-palm radial iris menu with a curved wrist scale track, OpenXR `XR_META_hand_tracking_microgestures` for hands-free recording and playback control, two-hand finger framing to lock auto-mask depth via hardware depth raycasts, and a floating 3D touch keypad for optional wireless `nLode` phone pairing.
