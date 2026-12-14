# ARES | Technical Innovation Overview

Implemented methods and development priorities • 14 December 2026

## Scope

ARES combines a volumetric media container with capture and playback implementations. ARES-Quest reconstructs textured geometry from headset observations. The browser runtime delivers volumetric sequences through synchronized geometry and video decoding. The technical contribution lies in how capture evidence, surface representation, and media transport operate together within a practical recording workflow.

## Geometry and video on a shared timeline

The .ares container associates compressed geometry with video texture data at seekable groups of pictures. Quantized mesh positions remain compact during GPU upload and are reconstructed in the vertex shader. Hardware video decoding supplies time-aligned surface imagery. The runtime includes a Gaussian splat profile and audio support; compatibility depends on the selected playback path and codec.

Spatial editing uses time-varying regions and masks so edits can remain meaningful when mesh topology changes between frames. The editable project may retain sidecar metadata. Current Quest room takes also retain persistent environment geometry in .tenv files and camera poses in companion metadata.

![Browser playback of a textured volumetric sequence in the ARES viewer.](images/viewer-daniel.png)

## Metric reconstruction from headset observations

The Quest Environment Depth API remains the source of rapid metric distance measurements. Stereo camera calibration and depth reprojection align imagery with observed surfaces. Pose-aware temporal stabilization carries depth evidence between nearby frames. Inverse-depth fitting supports planar simplification, and image edges help constrain local structure.

The live mesh and persistent room serve different temporal roles. Live meshes describe the current observation, including moving subjects. Persistent reconstruction accumulates repeated measurements into a sparse truncated signed-distance field, which represents distance to an observed surface. Surface extraction produces shared geometry from that accumulated field.

Sparse chunks grow with observed space. Cold-data handling and resource allocation distribute a finite memory budget across the scene. Texture resources are assigned according to useful coverage and quality. This allocation allows closer observations to improve an area after distant observations have already contributed.

## Surface continuity and detail preservation

Connected regions guide texture selection. A broad source view can retain ownership of a coherent surface, with additional views filling uncovered areas. Visibility and depth checks reject unsuitable projections. Vertex color supplies a fallback where no photographic source passes those checks.

Repeated fine depth residuals contribute local relief within the room representation. Partially observed cells can produce surfaces when their measured crossings provide sufficient support. Small supported components receive different treatment from isolated noise. These methods aim to reduce square holes while retaining observed detail.

Short-baseline line registration estimates a bounded local translation from matched image edges. This correction improves nearby observations within its acceptance limits. Global loop closure and general rigid registration across revisited rooms remain development work.

The current room recording path disables synthetic far-depth backing that could project imagery across empty space. Free-space evidence and projection consistency provide additional rejection checks. Remaining gaps and misalignment are visible in recent captures and guide subsequent work.

![Recent headset playback showing room coverage and remaining reconstruction discontinuities. Extracted at 01:00 from the recording identified in the technology overview.](images/quest-room-playback-20261214.jpg)

## Surface-attached directional luminance

A compact model estimates broad brightness change with viewing direction. Accepted observations must span sufficiently different directions and exhibit a consistent relationship between luminance and viewpoint. Exposure normalization and observation gates reduce sensitivity to unstable samples.

The source texture defines the reference appearance. A fitted directional slope and source-view bias produce a bounded relative correction during playback. Supported vertices receive four signed coefficient bytes plus compressed indexing overhead in an optional LUM1 trailer to the room file. Vertices without accepted fits retain their ordinary texture appearance.

This model represents low-frequency directional luminance. Reconstruction of sharp reflections or spatially varying full-color radiance requires a richer representation. The container's Gaussian splat profile is a separate representation with its own rendering path.

Surface normals can be reconstructed in the shader without a stored normal attribute. Texture-gradient shading supplies additional apparent relief. Measured geometric detail remains determined by the depth evidence and reconstruction process.

## Capture guidance and responsive finalization

A peripheral capture indicator samples local surface evidence to report geometry and texture sufficiency. Directional appearance can be sufficient when observations establish either a stable matte response or a supported directional variation. The indicator is a local capture estimate.

Stopping a recording detaches its state for background finalization. Codec draining, file completion, and room export operate outside the rendering loop. Preview preparation moves substantial decoding and packing work to a worker before Unity resource creation. Take-generation checks prevent completion of an older recording from replacing a newer active take. On-device latency measurements are still needed for the revised path.

## Optional processing

The nLode phone link supplies neural segmentation and depth refinement. Neural depth is calibrated against metric depth associated with the request, then aligned to the receiving view. Acceptance checks determine whether it can contribute to reconstruction.

PC Studio exposes additional reconstruction and body-processing workflows. These integrations expand processing options while headset depth continues to establish the capture's metric reference.

## Earlier measurements

The previous implementation report recorded a 60.27-second Quest 3 stereo take containing 904 frames. Its .ares file occupied 108.7 MB, or approximately 1.80 MB per second. Reported mesh decode time was 0.224 ms per frame. Adaptive planar merging averaged 10,694 triangles per frame against 41,472 for the unmerged grid in that capture.

These retained results describe that earlier capture configuration. The previous report also recorded a 5.17 MB object mesh and a 7.63 MB planar room export. Current persistent-room reconstruction and directional appearance require separate measurements. The earlier measurements establish historical implementation results rather than a quality or performance guarantee for the revised system.

## Proposed development

Further work will evaluate stronger alignment across revisited regions and stable surface ownership over longer captures. A hybrid furniture representation is proposed: supported planar solids for large structure, with finer geometry for books and decorative objects. Globally closed manifold output requires explicit topology validation and reconstruction of unobserved boundaries.

Directional appearance development will evaluate observation coverage and fit stability before expanding model complexity. Recording-stop testing will measure device responsiveness and isolate remaining GPU-upload costs.

## Implementation references

The companion ARES-Quest implementation contains AresSurfaceCoverage.cs for connected-region source selection, AresDirectionalLight.cs for luminance fitting and serialization, and AresQuestCaptureRig.cs for capture finalization. The ARES repository contains the container/runtime packages and associated encoder tests. This overview describes the local implementation reviewed on 14 December 2026.

Repository: https://github.com/gantasmo/ARES-Volumetric
