# ARES Architecture for Direct Reconstruction

## 1. Scope

This assessment describes the ARES implementation at source revision `2be0f46`, examined on 8 November 2026. It identifies the format components available to the direct reconstruction system and the changes associated with its proposed scene representation.

ARES combines a scene container with a browser runtime. Its geometry profiles support compressed meshes and Gaussian primitives. The direct reconstruction experiment uses the mesh profile to store a surface estimated from calibrated images. Its method and experimental results are presented in [Direct Image Reconstruction in the ARES Representation](reconstruction-to-ares.md).

## 2. Geometry and Appearance Storage

The container declares its geometry profile in `packages/core/src/format.ts`. The encoder's `MuxClip` interface accepts mesh frames or splat frames for a file. The player selects the rendering path from this profile.

Mesh frames contain indexed geometry with optional texture coordinates and normals. Position encoding uses quantization relative to an axis-aligned bounding box. Meshoptimizer compresses the attribute streams. Static appearance can be supplied as a PNG atlas, while volumetric sequences can carry a video texture.

The splat profile stores a position for each Gaussian primitive. Packed attributes describe its spatial covariance and opacity. Base color is supplemented by spherical harmonic coefficients, which represent directional appearance.

The decoded base streams occupy 20 bytes per splat. Degree-three spherical harmonics add 48 bytes, producing 68 bytes per primitive before auxiliary allocations. One million primitives therefore require 68 MB for those streams. The WebGL2 path pads each base record to 32 bytes to accommodate its texture layout.

Temporal splat encoding represents surviving primitives through attribute differences. Birth records introduce new primitives, and death records remove previous ones. Correspondence is established through persistent ordering or a spatial matching procedure.

## 3. Runtime Organization

The player retrieves the complete file before parsing its contents. Splat decoding executes on the main thread. A CPU counting sort establishes the depth order used for alpha compositing; the previous order can be reused when the camera direction remains sufficiently similar.

WebGPU and WebGL2 both render splats as instanced quadrilaterals. Their shaders reconstruct the projected covariance from the stored attributes. Spherical harmonic evaluation contributes the directional color term.

The existing group-of-pictures index provides temporal access. A spatially partitioned reconstruction requires an index that associates independently decodable regions with scene bounds. Page selection can then use projected error to determine the required representation detail.

A mixed surface and volumetric representation requires coordinated rendering of both components. Shared transforms must preserve their spatial relationship, and compositing must account for the depth established by the surface. These requirements extend the current profile-based organization.

## 4. Reconstruction Interfaces

The mesh encoder accepts `EncodeMeshFrame` arrays. The direct reconstruction implementation assembles these arrays from accepted depth samples and supplies the reference-image atlas to the muxer.

Existing importers provide compatibility with external reconstruction data. Gaussian inputs converge on the `SplatFrame` structure after parsing. The implementation supports 3DGS PLY, SPZ, SPLAT, Gaussian glTF and SOG. Mesh import accepts OBJ or PLY geometry, with texture discovery based on atlas PNG filenames.

A calibrated-image interface requires explicit projection conventions. Camera intrinsics must correspond to the supplied image resolution, and extrinsics must identify the transformation between world and camera coordinates. The convention for world units determines the interpretation of reconstruction depth.

Directional appearance requires consistent coordinate transformations. Rotating the geometry changes the directions at which its appearance model is evaluated. Spherical harmonic coefficients must therefore follow the corresponding basis transformation.

## 5. Encoding Constraints

Scale decoding follows `exp(b / 16 - 10)`, where b is an unsigned byte. Adjacent scale levels differ by approximately 6.45%. Within the represented range, rounding introduces a maximum relative error of approximately 3.2%. The scale encoding should be included in reconstruction refinement when it forms part of the selected representation.

Higher-order spherical harmonic values are quantized to the interval [-1, 127/128]. Base display color is clamped to [0, 1]. Saturation frequency provides a direct measure of how often the representation reaches these bounds.

The splat payload preserves an antialiasing flag. Current shaders apply fixed covariance dilation independently of that flag. Consistent reconstruction and rendering kernels require the dilation rule and its opacity treatment to be included in the encoding interface.

The `--splat-box-alpha` option restricts bounding-box estimation to primitives above an opacity threshold. Lower-opacity primitives remain in the encoded set. Position quantization clamps any retained point outside the estimated box to its boundary, making bounding-box selection relevant to geometric fidelity.

The temporal encoder applies Morton ordering to the initial frame. Subsequent source frames retain their input ordering before index-based matching. Preserving a consistent correspondence requires propagation of the initial permutation or an explicit primitive-identity mapping.

## 6. Relationship to Reconstruction Research

Surface-based reconstruction can use calibrated observations to estimate geometry before appearance refinement. [COLMAP](https://colmap.github.io/) provides a reference implementation of structure from motion and multiview stereo. The [gsplat COLMAP example](https://docs.gsplat.studio/main/examples/colmap.html) provides a Gaussian reconstruction procedure for calibrated captures and is relevant to the comparative evaluation.

[SuGaR](https://anttwo.github.io/sugar/) examines surface alignment within Gaussian reconstruction. [Gaussian Frosting](https://anttwo.github.io/frosting/) represents appearance using Gaussians associated with a mesh. These methods provide context for the relationship between surface structure and volumetric detail.

Adaptive sparse voxels provide another representation of a radiance field. [SVRaster](https://svraster.github.io/) couples that representation to a specialized rasterizer. [SMERF](https://smerf-3d.github.io/) addresses browser delivery through hierarchical partitioning of a distilled radiance field.

Compressed Gaussian formats provide storage references for evaluation. [SOG](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/) encodes spatially ordered Gaussian attributes, while [gsplat's compression interface](https://docs.gsplat.studio/main/apis/compression.html) includes quantization and coefficient clustering. Their decoded resource requirements form part of the comparison with ARES.

