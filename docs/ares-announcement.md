# ARES: volumetric video as a single browser-native file

Announcement, 8 November 2026. Every figure below is measured in this repository unless it is labelled as an estimate, and the conditions of each measurement are stated with it. The normative description of the format is the [ARES Runtime Specification](../ARES-Runtime-Specification.md); the full technical account is the [whitepaper](whitepaper.md).

## Summary

ARES is an open container format (`.ares`) and a browser runtime for volumetric video: textured three-dimensional surfaces captured or generated at video frame rates and played back inside a web page. One file carries the geometry of every frame, a hardware-decodable video texture and, optionally, an audio track. The player fetches that file in one request, keeps vertex positions in their compressed integer form until the vertex shader converts them on the GPU, and imports each decoded video frame to the GPU without a CPU pixel copy.

On the reference capture, a 272-frame multi-camera recording of one person (9.1 seconds at 30 frames per second, about 11,200 vertices and 20,000 triangles per frame, a 1024 × 1024 texture atlas per frame), the exported source occupies 1.58 GB in 544 files. The current ARES encode of the same capture is one file of 49.7 MB. Geometry decode costs between 0.4 and 0.8 milliseconds per frame on the main thread of the machines measured, and playback holds 59 to 60 frames per second in both the WebGPU and the WebGL2 renderer.

The runtime ships with an encoder command line, a local application for converting, inspecting, comparing and editing captures, a Gaussian splat profile with importers for the common splat file formats, and pipelines that produce volumetric clips from ordinary two-dimensional video.

## 1. The delivery problem

Volumetric capture pipelines export one mesh file and one texture image per frame. A web page playing such a sequence must issue hundreds of requests, parse a complete three-dimensional model thirty times per second, and upload geometry and texture to the GPU on the main thread. Seeking repeats that work at an arbitrary frame. Compressing each mesh with a geometry codec such as Draco reduces the geometry bytes and leaves the per-frame texture images and the one-file-per-frame model in place: on the reference capture, a Draco-GLB sequence occupies 1.13 GB in 272 files, of which 1.11 GB is texture.

Two-dimensional video solved the equivalent problem with temporal prediction, hardware decoders and seek tables aligned to groups of pictures. ARES applies the same structure to volumetric content.

## 2. The format

A `.ares` file is one buffer with a fixed 64-byte header followed by a superblock of clip-global metadata, a group-of-pictures (GOP) index, a track directory and a run of self-contained chunks. Each chunk holds one GOP: its own bounding box, a block directory, geometry blocks and one closed video GOP for the texture track. A chunk decodes without reference to any other chunk, so seeking is a binary search in the GOP index followed by one byte range. The header carries a CRC-32, the demuxer bounds-checks every offset, and unknown block types are skipped by length so the format can grow while older decoders keep playing.

Geometry is stored as quantized integers. Positions use 14 bits per axis over the chunk's bounding box, which places the root-mean-square position error at 1.8 parts per 100,000 of the bounding-box diagonal in the benchmark sweep. The quantized streams and the index buffer are compressed with the meshoptimizer vertex and index codecs. Within a GOP whose topology is stable, later frames are coded as 16-bit position deltas against the previous frame, applied with wrap-around arithmetic so reconstruction is exact; topology and texture coordinates are stored once per GOP. Captures without frame-to-frame correspondence are coded as intra frames.

The texture track is ordinary video. The per-frame atlas images are encoded to VP9 or AV1 with one closed video GOP per chunk, and the runtime decodes them through the WebCodecs `VideoDecoder` so that geometry frame N presents with texture frame N. On the reference capture this converts 1.11 GB of PNG atlases into 12.5 MB of AV1 at matched settings.

A profile byte selects the geometry representation. Profile 0 is the persistent-topology mesh described above. Profile 1 is Gaussian splats, carried as meshopt-coded attribute streams with the same per-chunk quantization and rendered as depth-sorted instanced quads in both renderers. The specification permits several representations within one asset, each stream carrying its representation identifier.

## 3. The runtime

`AresPlayer.create({canvas, src})` fetches the container, parses it, selects a renderer, wires the texture decoder and presents frame zero. The WebGPU renderer rotates through three position buffers so decode writes never race the frame in flight, uploads topology and texture coordinates once per GOP and streams position bytes for predicted frames. The WebGL2 renderer implements the same interface over vertex attributes and dequantizes positions in GLSL with the formula the WGSL shader uses; it is selected automatically where WebGPU is absent and was verified at 61 frames per second with the AV1 texture on the reference capture. Geometry decode can run in a worker thread, transferring the previous position buffer without a copy.

Playback keeps a microsecond clock independent of the browser's animation callback. When an audio track is present, the audio clock leads. Three.js and React wrappers hand the clock to the host application.

## 4. Measured results

### 4.1 Delivered size, reference capture

| Format | Geometry | Texture | Total | Files |
|---|---:|---:|---:|---:|
| Raw OBJ and PNG | 485.7 MB | 1,135.8 MB | 1.58 GB | 544 |
| Draco-GLB sequence | 20.3 MB | 1,135.8 MB | 1.13 GB | 272 |
| ARES, first encode (VP9) | 52.4 MB | 14.7 MB | 67.1 MB | 1 |
| ARES, current encode (AV1) | 37.3 MB | 12.5 MB | 49.7 MB | 1 |

The Draco figures come from encoding the actual frames with the `draco3d` encoder (14-bit positions, 12-bit texture coordinates, 10-bit normals). The first ARES encode is 24.2 times smaller than the raw export; the current encode is about 33 times smaller. Between the two encodes, a lossless meshoptimizer vertex reorder reduced geometry from 52.4 MB to 34.0 MB, octahedral 16-bit normals added 2.9 MB for an angular precision gain from roughly one degree to roughly 0.01 degree, and AV1 replaced VP9 for the texture. The reproduction script is `tools/measure-baselines.cjs`.

### 4.2 Intra geometry codecs

Measured on a synthetic clip of 40,962 vertices and 81,920 triangles, single thread, Node 24, AMD Ryzen 7 6800H, 14-bit positions (`bench/README.md`).

| Codec | KB per frame | Share of raw | Decode, ms per frame | Decoder size |
|---|---:|---:|---:|---:|
| Raw float32 | 1,440 | 100% | 0 | none |
| Quantized uint16 | 1,200 | 83% | 0.3 | none |
| Quantized and Brotli | 494 | 34% | 5.3 | none |
| meshopt | 210 | 14.6% | 1.1 | 29 KB |
| meshopt and Brotli | 92 | 6.4% | 2.1 | 29 KB |
| Draco edgebreaker, level 7 | 41 | 2.9% | 5.5 | 279 KB |

meshopt decodes five times faster than Draco with a decoder one tenth the size, and the runtime budget selected it as the default intra codec. Draco remains available as an optional profile for size-critical uses.

### 4.3 Playback

On an AMD 680M integrated GPU with an 8,800-vertex synthetic clip, time to first frame measured about 160 milliseconds against a 500 millisecond budget, and main-thread CPU time 0.35 milliseconds per frame against a 3 millisecond budget, at 60 frames per second. On the reference capture the main-thread geometry decode reads between 0.4 and 0.8 milliseconds per frame across the machines tried. The player's on-screen meter reports these figures live because they depend on the machine.

## 5. Comparison with a shipping commercial format

A structural parse of a shipping 4DViews `.4ds` file (455 frames, 15.2 seconds, 1440 × 1440 texture) read only the container skeleton: header, frame directory and block lengths. The accounting reconciles to the exact file size.

| Component | Bytes | Share | Structure |
|---|---:|---:|---|
| Geometry | 9,717,626 | 4.1% | 30 intra keyframes of about 100 KB and 425 predicted frames of 15 to 21 KB |
| Texture | 228,496,451 | 95.9% | one GPU block-compressed image of about 502 KB per frame, with no inter-frame compression |
| Overhead | 8,167 | under 0.1% | headers and directories |

Normalized to nine seconds, the ARES video texture is about 9 times smaller than the 4DViews per-frame texture, and the 4DViews temporal mesh codec produces geometry about 9.5 times smaller than the first ARES encode's intra geometry. At its high-resolution tier the 4DViews file carries 125 megabits per second, about 135 MB for a nine-second clip, against 67.1 MB for the first ARES encode of the reference capture; the comparison spans two different captures and carries that uncertainty. The ARES roadmap combines temporal geometry coding with video texture coding in one format, and the teardown establishes the size of the geometry gain available.

## 6. Authoring and editing

The encoder command line encodes a folder of per-frame OBJ or PLY meshes with PNG atlases, synthesizes test clips, prints a container's layout through the runtime demuxer, and exports any frame back to OBJ, PLY, SPZ, 3DGS PLY, glTF with `KHR_gaussian_splatting` or `.splat`. GOPs with stable topology are coded as predicted frames automatically. For captures whose atlas is re-laid-out every frame, a motion-gated coherent-span pass registers spans of low motion onto a stable template and rebakes the atlas, which reduced texture bytes by 28% at identical settings on the reference capture.

The local application runs on the developer's machine with Node as its only requirement. The Viewer tab plays a clip with a live meter of delivered size, byte split, decode cost and frame rate. The Convert tab encodes capture folders through a native folder dialog with presets for web, balanced and high-quality delivery, with optional texture enhancement through a vendored Real-ESRGAN binary or a local Stable Diffusion install. The Compare tab runs two frame-locked players from one clock for side-by-side evaluation of encodes. The Inspect tab reads the structure of a dropped `.ares` or `.4ds` file through byte ranges without uploading or decoding content.

The editor stores selections as world-anchored regions keyframed on the timeline, because per-frame reconstructed captures have no stable vertex numbering. Box, brush, lasso and click-to-select tools, the last backed by a local SAM 3 segmentation service that returns a mask in 360 to 550 milliseconds on an RTX 3060, produce regions that interpolate between keyframes by blending signed-distance fields. A triangle is removed when its centroid falls inside an active region, which keeps geometry and texture paired without re-atlasing. Edits persist in a sidecar file and bake to a new container through the encoder; one evaluator drives both the preview and the bake. Playback effects for meshes and splats are keyframed on the same timeline and may follow the clip's audio level.

## 7. Content sources beyond multi-camera capture

### 7.1 Gaussian splats

The splat profile accepts a folder with one splat file per frame in Niantic SPZ, 3DGS PLY, `.splat`, glTF with `KHR_gaussian_splatting` or PlayCanvas SOG. Each splat occupies 20 bytes of base attributes before spherical harmonics, with 12, 24 or 48 further bytes for degree one, two or three. Dynamic splat sequences code surviving primitives as attribute deltas with explicit birth and death records. Both renderers composite the splats back to front from a CPU counting sort that is reused while the view direction changes little.

### 7.2 Two-dimensional video to a relief clip

A monocular depth model (Depth-Anything-V2, run either by a local CUDA service or by a browser worker on WebGPU) estimates a depth map per frame. The encoder aligns the scale and shift of each map to its neighbours, smooths static pixels while leaving moving ones, unprojects each map through a pinhole ray table into a relief mesh cut at depth discontinuities, and uses the video frame itself as the texture. The video's audio is carried into the clip. The player opens such a clip at the camera that shot it.

### 7.3 Two-dimensional video to one volumetric clip per person

A SAM 3 tracker assigns an identifier to every person in the clip. For each person, 4DAnyone generates synchronized views from a ring of virtual cameras; a visual hull is carved from the views, meshed, unwrapped once per GOP with xatlas, deformed onto later frames so that topology and texture coordinates persist, and textured from the views that see each texel. On two RTX 2080 Ti cards, generating a 45-frame window at six views took 652 seconds at a peak of 10.0 GB of GPU memory, followed by 10 to 12 seconds per keyframe and 3.6 seconds per deformed frame at 40,000 faces and a 1024 × 1024 atlas. On a synthetic scene with a known surface, the keyframe mesh lay within 4.0 mm of the true surface at the median and 9.9 mm at the 95th percentile.

### 7.4 Still scenes from photographs

A research branch under `tools/reconstruct/` imports calibrated photographs (Nerfstudio or COLMAP calibration, or calibration estimated by COLMAP from photographs or video), reconstructs the scene, writes it as a single-frame container, and evaluates the decoded file against reserved photographs beside a Gaussian splat baseline trained on the same images. The method, dataset specification and evaluation protocol are described in [Direct Image Reconstruction in the ARES Representation](reconstruction-to-ares.md).

## 8. Roadmap

Temporal geometry coding for captures reconstructed independently per frame, through remeshing onto a persistent topology co-designed with a stable atlas, is the main compression target; the 4DViews teardown in section 5 sizes the gain. Streaming with adaptive bitrate is specified in the format (the GOP index already supports range requests) and is the next runtime milestone. Further planned work covers a level-of-detail path for the splat profile, crop preview and wireframe in the WebGL2 renderer, temporal denoising of per-frame reconstructions, and a skin-aware model for the texture enhancement tier. The whitepaper records the open questions and the assumptions register behind each item.

## 9. Status and reproduction

The repository is a TypeScript monorepo: `@ares/core` (runtime), `@ares/encoder` (encoder and command line), `@ares/three` and `@ares/react` (wrappers), the demo application, the benchmark harness and the specification source. Shipped components are listed with dates and evidence in the repository README's status table. The size measurements regenerate from the capture with `node tools/measure-baselines.cjs`, the codec benchmark with `npm run bench`, and the container inspection with `node tools/probe-4ds.cjs <file>`. Playback figures are read from the player's meter on the target machine.

The repository is published under the MIT license at [github.com/gantasmo/ARES-Volumetric](https://github.com/gantasmo/ARES-Volumetric).
