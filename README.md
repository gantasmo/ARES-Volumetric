# ARES Volumetric

Reference implementation of the [ARES Runtime Specification](ARES-Runtime-Specification.md):
a single-file container format (`.ares`) and a browser runtime for volumetric video, built for
WebGPU, WebCodecs, Three.js, and React. One `.ares` file carries meshopt-compressed quantized
mesh geometry and a hardware-decodable VP9/AV1 video texture in one GOP-aligned stream. The
player fetches that one file, keeps vertex positions quantized until the vertex shader
dequantizes them on the GPU, and imports each decoded video frame to the GPU without a CPU
pixel copy.

![Viewer tab playing the 272-frame Daniel capture](docs/images/viewer-daniel.png)

The screenshot shows the demo viewer playing a real 272-frame Microsoft-style volumetric
capture (11.3k vertices per frame, 9.1 s at 30 fps): 49.7 MB delivered as one file and one
request, against 1.58 GB across 544 files for the raw OBJ+PNG source. The left panel compares
live playback stats against a measured Draco-GLB baseline; the size bars underneath place the
same capture on raw, Draco, 4DViews, and ARES scales.

Three companion documents summarize the project at different depths:
[docs/whitepaper.md](docs/whitepaper.md) (full technical treatment),
[docs/briefing.md](docs/briefing.md) (plain-language overview), and
[docs/ares-innovation-overview.md](docs/ares-innovation-overview.md) ([PDF](docs/ares-innovation-overview.pdf), concise technical overview of ARES Volumetric and ARES-Quest).

## Technology documentation

- [Illustrated technology overview](docs/ares-technology-overview.md) ([PDF](docs/ares-technology-overview.pdf)).
- [Technical innovation overview](docs/ares-innovation-overview.md) ([PDF](docs/ares-innovation-overview.pdf)).
- [Application opportunities](docs/ares-use-cases.md) ([PDF](docs/ares-use-cases.pdf)).

## Layout

```
  ARES.mjs               The launcher, any OS: app | probe | bench | sam
  ARES.vbs               Windows double-click shim (windowless); ARES-console.cmd shows a console
  spec/                  Specification source, one file per chapter; spec/build.py
                         assembles ARES-Runtime-Specification.md + .html
  apps/phase0-probe/     Capability probe: WebGPU adapters, WebCodecs HW decode, isolation
  apps/demo/             The app: Viewer | Compare | Convert | Settings | Compute (+ mesh editor);
                         depth-card.js + depth-worker.js + depth-browser.js: 2D video → 2.5D
  packages/core/         @ares/core    container demux, HTTP Range streaming + LOD tiers, GPU radix
                                       splat sort, geometry decode, WebGPU + WebGL2 renderers,
                                       WebCodecs texture, edits, AresPlayer
  packages/encoder/      @ares/encoder OBJ/PLY/splat importers, temporal GOP builder, meshopt
                                       encode, parallel/HW VP9/AV1/HEVC/AVC texture mux, live
                                       volumetric capture + RGB-guided depth refinement, `ares` CLI
  packages/three/        @ares/three   AresObject (THREE.Object3D wrapper)
  packages/react/        @ares/react   <Ares/> for @react-three/fiber
  tools/serve.mjs        Zero-dependency dev server: COOP/COEP headers, Range streaming, local GUI
  tools/capture-bridge.mjs             Direct-to-ARES live capture HTTP ingest bridge
  tools/studio-upgrade.mjs             PC Studio upgrade server (SAM 3 + MoGe-2 + SAM 3D Body + InstantHMR)
  tools/instanthmr-worker.py           Persistent ONNX InstantHMR + MHR body worker (86.1 ms warm)
  tools/nlode-live-capture.py          Live capture client using paired nLode phone NPU/GPU offload
  tools/headset/unity/                 Unity C# live capture sender (AresLiveCaptureSender.cs)
  tools/installer.mjs    Component catalog + installers behind the Settings tab (GPU-aware)
  tools/shell-integration.mjs, tools/msix/   Windows right-click "Convert to .ares" verb
  tools/sam-service/     Local FastAPI service: SAM segmentation (editor assist), SAM 3 video
                         tracking, Depth-Anything-V2 depth engine (depth.py, 2D video → 2.5D)
  tools/4ds/             .4ds decode host for a locally licensed 4DViews codec DLL (not included)
  tools/coherent/        Coherent-GOP pre-pass: stable-template registration + atlas rebake
  tools/sam3d/           Multiview SAM-3D-Body pose tools + RunPod pod orchestration
  tools/svf-extract/     Unity editor exporter for Microsoft SVF/HoloVideo captures
  tools/bin/             realesrgan-ncnn-vulkan lands here (git-ignored; BSD-3, fetched separately)
  bench/                 Phase 0 intra geometry benchmark + report page
  docs/                  Whitepaper, briefing, measurements, design notes, screenshots
```

Toolchain: npm workspaces (npm ships with Node; pnpm and yarn are not used here),
TypeScript 7.x (`tsc -b` project references), Node 22.15 or newer (tested on 24 LTS), the SPZ
importer uses zstd from `node:zlib`. The browser packages themselves need no particular Node.

## Status

| Phase | State | Evidence |
|---|---|---|
| P0 probe + bench | Done | meshopt confirmed as intra default; report at `/bench/report/` |
| P1 vertical slice | Done (2026-07-08) | container + WebGPU player + demo; TTFF ~160 ms on synth clip |
| Video texture (spec 7.1) | Shipped | WebCodecs VP9/AV1, closed GOP per chunk, HW decoded |
| WebGL2 fallback (10.4) | Shipped | `?gl2=1`, verified 61 fps with AV1 texture |
| Worker decode (10.7) | Shipped, opt-in | `?worker=1`; falls back to main thread where import maps do not reach module workers |
| Editor v2 core | Shipped | time-ranged keyframed deletion regions, box/brush selection, bake |
| GUI convert + enhance | Shipped | native folder picker, SSE encode, Real-ESRGAN / SD tiers, batch |
| SAM 3 segmentation service | Shipped (2026-07-10) | in-app start, SAM 3 bf16 primary + ViT-H fallback, verified on the 6 GB GPU |
| SAM click-to-select editing | Shipped (2026-07-10) | SAM tool beside Box/Brush; masks become keyframed bitmap regions; preview == bake |
| Volcap history + Settings tab | Shipped (2026-07-10) | searchable analyse/encode/enhance/inspect history; dependency status with guided installs |
| Media rail + timeline trim | Shipped (2026-07-15) | clip library rail; NLE-style trim that really cuts (`--trim-in/--trim-out` + edit-list rebase) |
| Unlit viewport mode | Shipped (2026-07-16) | `litMix` in both renderers; video-textured captures carry baked lighting, lit shading double-lights them |
| Targeted temporal (P2 for repack captures) | Shipped (2026-07-16) | motion-gated coherent spans + per-span registration; [docs/targeted-temporal.md](docs/targeted-temporal.md) |
| RGBD rebuild pipeline (2.5D → volumetric) | Hybrid assembly staged (2026-07-17) | mask → upscale → fused depth → normal detail → template back; [docs/rgbd-rebuild-pipeline.md](docs/rgbd-rebuild-pipeline.md) |
| P4 Gaussian splat profile (intra + dynamic P-frames) | Shipped (2026-09-07) | `SPLT` track, both renderers, GPU radix sort (`splat-sort-gpu.ts`), SPZ/3DGS PLY/.splat/glTF/SOG import, P-frames with births/deaths; spec 6.8, 11.6.3 |
| Audio track (Opus) | Shipped (2026-09-07) | `--audio`, per-chunk audio block, WebCodecs decode, audio-led clock; spec 11.5, 11.6.2a |
| HTTP Range streaming & multi-tier LOD | Shipped (2026-12-12) | `AresStreamSource` (`stream.ts`), `HeaderFlags.HasTiers`, `--tiers`, `?tier=`, progressive GOP prefetch |
| Parallel GOP & HW video texture encode | Shipped (2026-12-12) | `--jobs` parallel ffmpeg GOP workers + `--hwaccel auto\|nvenc\|qsv\|amf` AV1/VP9 probe with SW fallback |
| Direct-to-ARES live capture & depth refinement | Shipped (2026-12-12) | `live-capture.ts`, `depth-refine.ts`, `capture-calib.ts`, `tools/capture-bridge.mjs`, `tools/nlode-live-capture.py`, companion standalone Quest 3 app (`../ARES-Quest`) |
| PC Studio & InstantHMR offload | Shipped (2026-12-12) | `tools/studio-upgrade.mjs`, `tools/instanthmr-worker.py` (`86.1 ms` warm MHR mesh), Quest spatial editor & `360° Self` mirror completion |
| P5 importers (additional mesh formats), P6 hardening | Planned | spec 14 |

Measured highlights on the real capture (details and provenance in
[docs/size-comparison.md](docs/size-comparison.md) and the [whitepaper](docs/whitepaper.md)):

| | Raw OBJ+PNG | Draco-GLB seq | ARES (current) |
|---|---|---|---|
| Delivered size | 1.58 GB | 1.13 GB | 49.7 MB |
| Files / requests | 544 | 272 | 1 |
| Geometry | 485.7 MB | 20.3 MB (measured, real draco3d) | 37.3 MB meshopt intra |
| Texture | 1.11 GB PNG | 1.11 GB PNG | 12.5 MB AV1 video, HW decoded |
| Geometry decode | n/a | ~3 ms/frame (est., needs worker) | 0.4-0.8 ms/frame main thread |
| Dequantize | n/a | CPU | GPU shader |

Draco still wins geometry alone; ARES wins texture, delivery (one request), and decode
cost. Temporal geometry coding is the
planned lever that closes the geometry gap; a byte-level teardown of a shipping 4DViews file
showed its temporal mesh codec spending only 4% of the file on geometry, which confirms the
direction. File history for the capture: `daniel.ares` 67.1 MB (first full encode), 49.0 MB
after lossless vertex reorder, 49.6 MB after oct16 normals + AV1, and `daniel-s0.ares`
49.7 MB as the current keeper (smoothing off, per visual evaluation on 2026-07-10).

## Launching it

One launcher, four modes. On Windows, double-click **`ARES.vbs`** at the repo root: it finds
Node (installing the LTS build via winget if the machine has none), installs dependencies and
builds when they are stale, synthesizes a demo clip if the checkout has no `.ares` file, starts
the COOP/COEP dev server or reuses a running one, and opens the browser: all windowless.
Every step is logged to `tools/launch.log`, and `ARES-console.cmd` runs the same flow with a
visible console.

| Command | Opens |
|---|---|
| `ARES.vbs` or `npm start` | the app: Viewer, Compare, Inspect, Convert, editor |
| `ARES.vbs probe` or `npm run probe` | Phase 0 capability probe |
| `ARES.vbs bench` | intra benchmark + Pareto report (~1-2 min) |
| `ARES.vbs sam` | optional manual start for the SAM service (the app starts it itself from the Edit panel) |

## Quick start (any OS, terminal)

```
npm install
npm run build                    # tsc -b across packages
npm start                        # launcher -> http://127.0.0.1:8137/apps/demo/
node ARES.mjs --help             # modes and flags (--port, --src, --detach, --no-open, ...)
npm run serve                    # just the dev server: no build, no browser
```

The demo lives at `http://127.0.0.1:8137/apps/demo/` (the server walks up to port 8147 if
8137 is taken). Capture data and `.ares` clips are not tracked in this repo, the tools that
read the reference capture take its path from `ARES_SRC_DIR`. A synth clip can be generated
without any capture data, and is all the demo needs to run:

```
node packages/encoder/dist/cli.js synth -o apps/demo/demo.ares --shape object --frames 60
```

The custom server exists because the probe measures cross-origin isolation and
`SharedArrayBuffer` availability (spec 10.2 assumes both stay reachable), which browsers only
grant under `Cross-Origin-Opener-Policy: same-origin` plus `Cross-Origin-Embedder-Policy:
require-corp`. Plain static servers such as `npx serve` or `python -m http.server` do not
send those headers, so the probe reports `crossOriginIsolated: no` under them. The runtime
itself does not need isolation: worker decode transfers ArrayBuffers rather than sharing
memory, so it works on any origin. `serve.mjs`
sends them on every response and also hosts the local GUI endpoints (`/encode`, `/enhance`,
`/pick`, `/analyse`, `/edits/*`, `/sam/*`, `/showcase`, `/import-ares`).

The probe requests WebGPU adapters for both `high-performance` and `low-power` preferences.
On dual-GPU machines the discrete GPU should appear for high-performance; if both
preferences resolve to the same integrated adapter, the browser's GPU assignment can be
changed under Windows Settings > System > Display > Graphics. If hardware AV1/VP9 decode
fails across the target device matrix, the texture plan falls back to VP9 primary (spec 7.2).

## Demo application

The demo app presents four tabs over one player canvas. `?src=<file>.ares` selects a
clip; `?gl2=1` forces the WebGL2 renderer; `?worker=1` enables worker-thread geometry
decode.

The Viewer tab plays a clip with a live HUD: delivered size, request count, geometry and
texture byte split, per-frame decode cost, dequantization path, time to first frame, and
render rate, each against a measured Draco-GLB baseline. The source switcher persists
server-side and carries camera pose, timestamp, and pause state across clip switches so
back-to-back comparisons hold the same viewpoint.

The editor (always-on Edit rail; `E` collapses it) works on world-anchored regions rather than vertex ids, because
per-frame reconstructed captures have no stable vertex numbering: crop box with live GPU
preview, box marquee, surface brush, and SAM click-to-select with a Blender-style X-ray
toggle, wireframe, and timeline ranges whose keyframed regions interpolate over time. The
SAM tool captures the held frame on click, requests a mask from the local SAM 3 service
(Shift-click adds exclusion points), previews it as a tint, and applies it as an RLE-coded
bitmap region keyframed into the active range, the same evaluator drives the live preview
and the bake. Edits persist as a non-destructive `.edits.json` sidecar and bake to a new
`.ares` through the encoder. The panel's SAM row starts and monitors the service without
leaving the app. Beyond selection: a lasso, a measure tool, grow / shrink / invert / mirror of
the active range, camera bookmarks, per-range mute, names and keyframe interpolation (linear,
hold, smooth), a bake-side sculpt action (move, inflate, smooth, flatten, pinch: weld-aware and
feathered like paint), analysis views (normals, UV checker, depth, point cloud), and an Export
section (frame to OBJ, still to PNG, turntable to WebM). An FX section applies playback effects to
meshes and splats alike (clip plane, dissolve, tint, rim, scanlines, wobble, splat jitter and size),
keyframed on the timeline, saved in the sidecar, and optionally driven by the clip's audio level.
`?` lists every shortcut.

![Editor panel with wireframe view](docs/images/editor-wireframe.png)

Compare runs two frame-locked players from one external clock (wipe divider or
side-by-side split) for A/B checks between encode recipes; the current default pairs the
keeper against a 2048x2048-texture variant.

![Compare tab, wipe mode](docs/images/compare-tab.png)

The Inspect tab reads the structure of a dropped `.ares` or 4DViews `.4ds` container in the
browser: header, frame directory, and block lengths only, via `File.slice()` byte ranges.
Nothing is uploaded and no mesh or texture content is decoded, which keeps it safe for
confidential files. It renders the geometry/texture byte split and a per-9.07 s equivalent
for cross-clip comparison.

![Inspect tab showing a parsed .ares container](docs/images/inspect-tab.png)

For capture folders, the Convert tab encodes per-frame OBJ/PLY meshes plus PNG atlases
into a `.ares` without a terminal: a native folder dialog fills the path (reopening in the
last-used folder), the server analyses the sequence (mesh count, vertex count, atlas
dimensions, size estimate), and presets cover Web (VP9 1024 crf32), Balanced (AV1 1024
crf30), and HQ (AV1 2048 crf26). Encoding runs the real CLI on the local machine and
streams progress over SSE. An optional pre-step enhances atlas textures with a local
Real-ESRGAN install (no server, tiled to fit 6 GB VRAM; fetched via the Settings tab) or a Stable Diffusion img2img tier that
auto-launches a local Forge install headless. Jobs can queue as a batch. Known limitation:
the default Real-ESRGAN model invents artifacts on skin, documented in
[docs/whitepaper.md](docs/whitepaper.md) under Known limitations.

The Convert tab's `completion` select also offers `4DAnyone views`, which builds one volumetric
clip per person in the video: the SAM 3 mask pass gives every tracked person an id, 4DAnyone
generates synchronized views around them, and a textured mesh per frame is carved from those views
and encoded. See [docs/video-to-4d-people.md](docs/video-to-4d-people.md) and its
[handoff note](docs/handoff-4d-people.md); the model install is
[tools/4danyone/README.md](tools/4danyone/README.md).

The Convert tab also takes a plain 2D video (`Open…`, or drop an mp4/webm/mov/mkv) and
produces a 2.5D clip: a monocular depth model (Depth-Anything-V2) estimates a depth map per
frame, the encoder unprojects each map through a pinhole ray table into a relief mesh with
silhouette cuts at depth discontinuities, and the video frame itself is the texture. Two depth
engines share one run contract: the local Python service on CUDA (batched, float output, any
model size, several times faster than real time on a mid-range GPU) or the browser worker ported
from VJ-9000 (transformers.js on WebGPU, no Python needed). Temporal stabilization aligns every
frame's scale and shift to its neighbour and smooths static pixels without smearing moving ones.
See [docs/depth-2d-to-25d.md](docs/depth-2d-to-25d.md).

Both tabs share a searchable history of every volcap touched: folders analysed, files
inspected, encodes and enhances produced: persisted server-side; entries re-open with one
click (replay an inspection, re-analyse a folder, play an encode). A Settings tab (gear
icon) reports every optional component: what is installed, what each piece enables, and
either a download link (for gated or manual downloads such as the SAM 3 weights) or a
one-click local install (the SAM Python environment from `requirements.txt`, the synthetic
demo clip). Missing components never block the app from opening or switching tabs;
features that need one warn at the point of use with a pointer to Settings.

![Convert tab with an analysed capture folder](docs/images/convert-tab-analysed.png)

![Phase 0 capability probe](docs/images/phase0-probe.png)

## Embedding the player

```
npm install @ares/core            # ESM; your bundler resolves meshoptimizer
import { AresPlayer } from "@ares/core";
const player = await AresPlayer.create({ canvas, src: "clip.ares" });
```

`npm run bundle` (esbuild) writes single-file builds to `packages/core/dist/bundle/`:
`ares-core.esm.js` for `<script type="module">`, `ares-core.iife.js` exposing `window.ARES`,
and `ares-decode-worker.js`; pass the worker file's URL as `workerUrl` when `useWorker` is on.
The Three.js wrapper bundles to `packages/three/dist/bundle/ares-three.esm.js` with `three`
left external. Bundles are also produced by CI (`.github/workflows/ci.yml`) as an artifact.

## Encoder CLI

```
node packages/encoder/dist/cli.js synth  -o demo.ares [--shape object|talk|splat] [--frames 60]
                                         [--fps 30] [--no-texture] [--sh-degree 0|1]
node packages/encoder/dist/cli.js encode <frames-dir> -o out.ares
                                         [--fps 30] [--max-frames N] [--gop 30]
                                         [--texture-codec vp9|av1] [--tex-size 1024]
                                         [--crf 32] [--no-texture] [--no-temporal]
                                         [--edits file.json] [--crop x0,y0,z0,x1,y1,z1]
                                         [--track] [--smooth N] [--smooth-temporal N]
                                         [--decimate ratio] [--trim-in N] [--trim-out N]
                                         [--repack-detect topology|image]
                                         [--up-axis y|z] [--center mode] [--scale s]
                                         [--rotate ...] [--translate x,y,z]
                                         [--meta-extra-file f.json]
                                         splat input: [--sh-degree 0..3] [--splat-min-alpha a]
                                         [--splat-box-alpha a] [--splat-order morton|none] [--quant-bits 8..16]
node packages/encoder/dist/cli.js depth  <video> --depth <run-dir> -o out.ares
                                         [--fov 55] [--near 0.5] [--far 6] [--grid 256] [--edge 0.08]
                                         [--sheets] [--stabilize 0.7] [--gop 30] [--tex-size 1024]
                                         [--texture-codec vp9|av1] [--crf 30] [--no-texture]
                                         [--no-audio] [--audio file] [--smooth-temporal N]
                                         [--center bottom|mass|none] [--meta-extra-file f.json]
node packages/encoder/dist/cli.js export file.ares -o out.(obj|ply|spz|glb|splat) [--frame N]
node packages/encoder/dist/cli.js info   file.ares
```

`encode` detects `*.obj`/`*.ply` meshes and `atlas-*.png` textures in the folder (descending
into a single frames subfolder when the parent is given), and needs ffmpeg on PATH or via
`FFMPEG=` for the video texture. GOPs with stable topology are coded as I+P deltas
automatically; `--track` forces persistent topology via nearest-point surface tracking with
per-frame UV transfer; everything else falls back to intra frames. `--smooth` applies
weld-aware Taubin smoothing (safe on atlased meshes; plain per-vertex filters crack UV
seams). `--repack-detect image` detects atlas repacks by image difference instead of
topology hash: required for stable-layout content, where the topology heuristic
false-positives every frame. `--trim-in/--trim-out` cut frames while rebasing the edit
list; the transform flags (`--up-axis`, `--center`, `--scale`, `--rotate`, `--translate`)
bake the same evaluator the viewer previews with, so preview and bake cannot drift.
`--meta-extra-file` merges pipeline provenance into the `.ares.meta.json` sidecar every
encode writes. `info` round-trips the file through the runtime demuxer and prints its
layout.

**Audio.** `--audio <file>` muxes an Opus track (any input ffmpeg reads, transcoded to 48 kHz;
`--audio-offset` shifts it, `--audio-bitrate` sets the rate). The runtime decodes it with
WebCodecs into Web Audio and lets the audio clock lead the video; the transport gains a mute
(U) and a volume slider, and the Convert tab has an audio row with a native file picker.

**Gaussian splats.** A folder of one splat file per frame: Niantic SPZ (Scaniverse, World Labs
Marble), 3DGS PLY (any trainer, Polycam, Luma), `.splat`, glTF/GLB carrying
`KHR_gaussian_splatting`, or PlayCanvas SOG (`.sog` bundle or directory): encodes as the splat
profile automatically; a lone SOG directory is one frame. `--sh-degree` caps the spherical
harmonic bands carried (0 is the view-independent fast path), `--splat-min-alpha` drops the
near-transparent outlier haze generated captures carry before the quantization box is fitted,
and `--quant-bits` sets the fixed-point precision per axis over each chunk's box. `export`
writes any frame back out as SPZ, 3DGS PLY, glTF/GLB or `.splat` (meshes: OBJ or PLY), so the
container is no longer write-only.

**2D video → 2.5D.** `depth <video> --depth <run-dir>` consumes a depth run (`depth.json` +
`depth.f32`, one float32 map per sampled frame, written by the Python engine
`tools/sam-service/depth.py` or by the browser engine through the dev server), stabilizes it,
unprojects every map into a relief mesh (`--fov`, `--near`/`--far` hyperbolic disparity mapping,
`--grid` columns, `--edge` silhouette cut, `--sheets` for a fixed full-grid topology that codes as
I+P deltas), extracts the texture frames from the video with the same sampling, carries the
video's own audio unless `--no-audio`, and muxes. The contract and the tuning notes are in
[docs/depth-2d-to-25d.md](docs/depth-2d-to-25d.md).

## Documentation

| Document | Content |
|---|---|
| [AUDIT.md](AUDIT.md) | 2026-09-07 audit: fixes, incomplete features, cutting-edge directions, and the progress tracker |
| [docs/whitepaper.md](docs/whitepaper.md) | Full technical whitepaper: design, format, runtime, measurements, limitations, roadmap |
| [docs/briefing.md](docs/briefing.md) | Plain-language briefing for non-specialists |
| [docs/size-comparison.md](docs/size-comparison.md) | Measured size baselines and the 4DViews teardown |
| [docs/editor-v2-design.md](docs/editor-v2-design.md) | Editor design: keyframed regions, selection law, SAM assist |
| [docs/sam3d-body-colab.md](docs/sam3d-body-colab.md) | SAM-3D Body skeleton fitting via the Colab notebook |
| [docs/targeted-temporal.md](docs/targeted-temporal.md) | Motion-gated coherent spans: the shipped temporal strategy for per-frame-reconstructed captures |
| [docs/rgbd-rebuild-pipeline.md](docs/rgbd-rebuild-pipeline.md) | 2.5D RGBD (Depthkit-style) captures rebuilt into volumetric clips: masking, fused metric depth, shading detail, hybrid body completion |
| [docs/depth-2d-to-volumetric.md](docs/depth-2d-to-volumetric.md) | 2D video to full volumetric: MoGe-2 metric shell with normal detail, SAM 3D Body completion on two GPUs, back texture from every frame |
| [bench/README.md](bench/README.md) | Benchmark harness: how to run it, corpus taxonomy, measured results |
| [ARES-Runtime-Specification.md](ARES-Runtime-Specification.md) | Built master spec (Draft 0.2), the normative document |
| [spec/](spec/) | Specification source, one file per chapter; rebuild with `python spec/build.py` |

## Capture rebuild pipelines

Beyond encoding well-formed mesh sequences, two pipelines rebuild difficult source
material into good `.ares` input:

- **Targeted temporal** ([docs/targeted-temporal.md](docs/targeted-temporal.md)): for
  per-frame-reconstructed captures whose topology resets every frame: motion-metric span
  selection, per-span registration (nearest-pull for static spans, ARAP for moving ones),
  gated boundary transitions, and image-based repack detection so coherent spans
  inter-code their texture (−28 % texture at identical settings on the reference clip).
- **RGBD rebuild** ([docs/rgbd-rebuild-pipeline.md](docs/rgbd-rebuild-pipeline.md)): for
  legacy 2.5D depth-sensor captures: hue-depth decode, subject masking (black background
  before any depth estimation), photoreal video upscale, video-consistent depth fused to
  metric sensor scale by a tiled locally-affine robust fit, shading detail integrated
  from estimated normal maps (screened Poisson on log-depth), and a fixed-topology
  parametric body completing the surfaces the camera never saw.

## Roadmap

The near-term queue (owner-steered):

1. **LOD ladder**, one-command multi-tier export (one source → N tiers via `--decimate`,
   `--tex-size`, `--crf`) plus a playback tier picker (2-tier minimal version of spec
   9.3; the container GOP index already supports it).
2. **SVF/HoloVideo texture passthrough**: a byte-level teardown of a licensed capture
   showed its texture is standard H.264 with the mesh riding in type-24 NAL units:
   stripping those yields a pure video track the runtime can carry natively (zero
   transcode; geometry still goes through the Unity exporter until the mesh NAL format
   is reversed).
3. **In-scene sculpt + texture-paint ops**, two new op kinds in the existing edit-op
   system; world-anchored (never texel-coordinate) so they survive per-frame atlas
   repacks. First acceptance target: healing residual face defects in registered spans.
4. **RGBD track continuation**: full first take, then the remaining takes as a batch;
   a watertight per-take asset (PSHuman-class) to replace the projected back texture;
   multi-frame UV texture accumulation on takes where the subject rotates.
5. **Reference-guided texture restoration**: re-unwrap to a stable atlas, then temporal
   restoration conditioned on reference photos of the subject (the capture textures are
   irreversibly AI-upscaled; reference photos are obtainable ground truth).

The staged roadmap (spec 14) continues with P3 streaming (range-request seek, prefetch,
ABR ladder), the remaining splat work (GPU sort, an LoD ladder, splat worker decode, hybrid
mesh+splat files), P5 importer suite for mesh formats (glTF, Alembic, USD, Depthkit,
4DViews), and P6 hardening toward a spec freeze. [AUDIT.md](AUDIT.md) tracks the 2026-09-07
audit queue.
