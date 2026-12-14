# ARES | Spatial Capture and Playback

Technology overview • 14 December 2026

ARES records scenes as textured three-dimensional geometry that can be replayed from a changing viewpoint. ARES-Quest supplies headset capture and spatial review. The ARES runtime provides a common recording format and browser playback, with editing tools for preparing captured material.

## The 15-second pitch

ARES turns places and moving moments into playable 3D scenes. It combines volumetric video with scene reconstruction and editing, bringing the visual appeal of splats and photogrammetry into workflows for virtual production and motion capture.

![ARES browser viewer displaying the Daniel volumetric sequence. This repository demonstration illustrates textured geometry playback.](images/viewer-daniel.png)

## From observation to a persistent scene

The headset combines camera imagery with metric measurements from the Quest Environment Depth API. Camera poses place those observations in a shared coordinate system. Moving content is recorded as a sequence of textured meshes, while repeated observations accumulate into persistent room surfaces.

Broad surfaces receive planar treatment where the measurements support it. Repeated local depth differences retain relief on smaller features. Source-image selection considers connected surface regions, allowing a useful wide view to cover a couch or a run of flooring. Additional views supply coverage where the first view is insufficient.

![Room playback extracted from a recent headset screen recording at 01:00. Furniture and floor coverage are visible alongside remaining gaps and surface fragmentation.](images/quest-room-playback-20261214.jpg)

## Appearance that responds to viewpoint

The current room renderer can store a compact directional luminance response on supported surface vertices. During capture, observations from different directions establish whether brightness changes consistently with viewpoint. During playback, a bounded correction adjusts the source texture relative to its original viewing direction.

This surface-attached representation preserves broad changes in brightness with a sparse addition to the room data. The base photograph supplies color and fine visual detail. The ARES format also has a separate Gaussian splat representation for imported splat content.

## Capture and review

A small peripheral indicator reports local evidence for geometry and texture coverage, with a separate indication of directional appearance sufficiency. It gives capture guidance while keeping the scene visible. Its assessment applies to sampled surfaces near the current view.

Recording finalization and substantial preview preparation run in background work. The rendering thread performs Unity mesh and texture uploads. Headset testing remains necessary to establish the remaining stop-to-preview delay under large captures.

![Table detail from the same headset screen recording at 01:12. Books and decorative objects illustrate the value of preserving small features; discontinuities remain visible around some boundaries.](images/quest-table-detail-20261214.jpg)

## Delivery and extension

The .ares container synchronizes geometry with compressed video textures and supports seeking within a recording. Browser playback uses WebCodecs with GPU rendering where supported. Current Quest room recordings include a companion .tenv file for persistent surfaces, with pose and other metadata stored alongside the take.

Optional nLode phone processing contributes neural depth or segmentation. Its depth estimates are aligned to headset measurements before fusion. PC Studio provides additional reconstruction processing for supported workflows. These extensions build on the metric capture supplied by the headset.

## Development direction

Current work targets continuous room surfaces and stable texture ownership while preserving smaller observed structures. Further development includes stronger alignment across revisited areas and a hybrid representation with explicit solid surfaces for furniture plus finer reconstruction of nearby objects. Surface closure and reliable object separation require additional validation.

## Figure provenance and reference

The browser figure is the repository demonstration. Headset figures are unretouched frames from com.gantasmo.aresquest-20261214-130439-0.mp4 at 01:00 and 01:12. The GitHub README supplied the image-led layout reference: https://github.com/gantasmo/ARES-Volumetric
