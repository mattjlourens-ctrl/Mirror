# Mirror Architecture

Technical reference for Mirror's two halves: the live try-on app and the `image_to_3d` model generator. For setup and usage, see the [README](../README.md).

## Contents

- [Live pipeline](#live-pipeline)
- [Coordinate systems](#coordinate-systems)
- [Head-pose estimation](#head-pose-estimation)
- [Occlusion](#occlusion)
- [Mesh renderer](#mesh-renderer)
- [Image to 3D](#image-to-3d)
- [Generation reliability](#generation-reliability)
- [Appearance from the photo](#appearance-from-the-photo)
- [GLB format](#glb-format)
- [Generator options](#generator-options)
- [Validation and performance](#validation-and-performance)
- [Visual fidelity](#visual-fidelity)
- [Detailed limitations](#detailed-limitations)

## Live pipeline

```mermaid
flowchart LR
    A[Webcam frame] --> B[Landmarks<br/>MediaPipe]
    B --> C[Head pose<br/>solvePnP]
    C --> D[Model transform<br/>4x4 matrices]
    D --> E[Projection and<br/>rasterization]
    C --> F[Head depth buffer]
    E --> G[Depth test]
    F --> G
    G --> H[Final frame]
```

The frame is mirrored, then MediaPipe Face Mesh returns 478 landmarks. Head pose is computed only when something uses it: the 3D glasses, the axis overlay, or the debug panel. Static data, such as the model, its render arrays and the attachment matrix, is built once. Only the head pose changes per frame.

| Module | Responsibility |
|---|---|
| `main.py` | App loop, command line, keyboard controls, debug panel |
| `head_pose.py` | Camera model, `solvePnP`, Euler angles, axis overlay |
| `accessory_transform.py` | Attachment matrices and pinhole projection for any accessory |
| `glasses_3d.py` | Procedural wireframe glasses and line renderer |
| `glasses.py`, `geometry.py` | 2D overlay and 2D helpers |
| `occlusion.py` | Head proxy, NumPy rasterizer, depth buffer |
| `glb_model.py` | GLB loading, validation, caching, render arrays, texture pyramids |
| `mesh_renderer.py` | Filled, lit, textured triangle renderer |
| `fit_controls.py` | Live fit adjustments |

## Coordinate systems

```
accessory-local (cm) --attachment + fit--> face-local (cm) --head pose--> camera (cm) --pinhole--> pixels
```

- **Accessory-local and face-local** axes are the same: X towards the screen-right lens, Y up, Z out of the face. Units are cm. These match glTF, so GLB files need only metres → centimetres.
- **Camera** uses OpenCV axes: X right, Y down, Z forward.
- **Attachment.** The model's origin, the centre of the frame front, is anchored at the nose bridge (landmark 168), 0.6 cm lower and 0.5 cm forward. That offset was calibrated for the wireframe. Fit adjustments (scale, offsets, yaw, pitch, roll) are composed into the same matrix and never change the mesh.
- **Projection** is `x = f·X/Z + cx`, `y = f·Y/Z + cy`. The focal length is estimated from the frame width because webcams are uncalibrated. Points closer than 1 cm are not projected.
- "Left" and "right" always mean screen-left and screen-right, since the frame is mirrored.

## Head-pose estimation

`cv2.solvePnP` matches ten stable landmarks to MediaPipe's canonical 3D face: eye corners, nose bridge, nose tip, nostrils and forehead. The mouth, chin and eyelids are excluded because they move when talking or blinking. A pose is rejected if its mean reprojection error is too large relative to the face's size on screen. Pose is not smoothed between frames.

## Occlusion

MediaPipe's canonical face mesh (468 vertices, 898 triangles) covers only the front of the face. `occlusion.py` extends its outline backwards into a head proxy: a ring at the ear plane (Z = −6 cm), a narrower ring at the back (Z = −12 cm), and a cap. It has no ears or hair.

Each frame, the proxy is posed with the same head pose as the glasses and rasterized into a 320 px wide depth buffer. The rasterizer is vectorized NumPy. It builds every triangle's per-row pixel spans at once, then tests candidates with barycentric weights. Depth is interpolated perspective-correctly, because 1/Z is linear on screen. Glasses geometry more than 0.5 cm behind the head surface is hidden; that tolerance allows for parts resting on the skin.

The wireframe samples each edge every 2.5 mm and depth-tests the samples. The mesh renderer depth-tests each pixel.

## Mesh renderer

Per frame, `mesh_renderer.py`:

1. Transforms corners and normals to camera space.
2. Clips triangles against the near plane, interpolating normals and UVs along cut edges.
3. Projects, culls back faces, and rasterizes into a depth buffer covering only the model's bounding box, using `occlusion.py`'s rasterizer.
4. Discards pixels behind the head depth buffer.
5. Shades only the visible pixels, with interpolated normals.
6. Softens edges with a 3×3 coverage filter and blends the result into the frame.

**Lighting:** ambient plus diffuse from a fixed light above the camera, with a Blinn-Phong highlight scaled by gloss (1 − roughness). It is tuned so a surface facing the camera keeps roughly its texture colour (factor ≈ 0.98). Shading works in sRGB values directly. Normals are smoothed across edges under 35° and stay sharp elsewhere.

**Textures:** UVs are interpolated with the same perspective-correct weights as normals, so textures don't slide as the head turns. Each texture is stored as a pyramid of halved copies, built once at load. Each frame, the renderer picks the level where one texel covers about one pixel and blends the two nearest levels, so fine patterns average instead of shimmering. Sampling is bilinear, via `cv2.remap`.

**Cost control:** a model wider than 420 px on screen is rasterized at 420 px and scaled up. This bounds cost at any resolution or distance, at the price of slightly softer glasses.

## Image to 3D

`image_to_3d` converts a PNG or JPG of glasses (frontal or moderately angled, on a plain white, grey, tinted, gradient or transparent backdrop) into a GLB. It is deterministic and uses no machine learning, depth estimation or network services: the same input and options give a byte-identical file. It imports nothing from the live app.

| Part | Source |
|---|---|
| Frame outline and lens openings | The photo |
| Hinge and nose-pad positions, bridge if present | Estimated from the outline |
| Overall size | `--frame-width`; one image has no absolute scale |
| Depth, wrap curvature, temples, hinge and pad shapes | Procedural |
| Front colours and patterns | The photo, as a texture |
| Side, back, temple and hinge colours | Estimated from the photo |
| Roughness, metalness, pad colour | Settings |

**How the parts are built:**

- **Silhouette.** OpenCV segmentation separates the frame from a white or transparent background. With `--complete`, the white threshold adapts to halfway between the frame and white, which rejects faint drop shadows. `findContours` traces the outline and its holes into polygons at a 1024 px working size. Each lens opening is morphologically closed on its own. That removes strips such as temples seen through a lens, but can't erode a rim, because a rim's far side isn't part of the opening.
- **Curved front.** The outline is extruded with constrained Delaunay caps, which avoid the zero-area triangles that pixel-aligned outlines produce with ear clipping. It is then sheared along Z by `−depth·(x / half_width)²`. A shear keeps X and Y, so the front view stays exactly the traced outline, and it can't fold the surface. Faces are split at planes of constant X, spaced so the curve deviates by at most 0.05 mm.
- **Temples.** The centreline is two cubic Béziers sharing a tangent at the ear bend. Its reach is scaled so the arc length matches `--temple-length`. A rounded-rectangle section is swept along it with rotation-minimising frames, so it doesn't twist. The left temple is the mirror image of the right.
- **Hinges and nose supports.** Hinges are a cylinder and a connecting block anchored at the frame's outer edge. The nose rests on the photographed bridge; a Bézier bridge is generated only when the rims aren't joined. Nose pads are optional ellipsoids.
- **Validation.** Before export, every part is checked for non-finite vertices, degenerate triangles, non-manifold edges, inconsistent winding and inward normals. Joined parts must touch, other pairs must not intersect, and the frame and temples must not intersect themselves.

| Module (`image_to_3d/`) | Responsibility |
|---|---|
| `segmentation.py` | Image loading, background separation (white/alpha and fitted backdrop model), opening cleanup, tinted-lens and rim-gap repairs |
| `analysis.py` | Plausibility checks on a silhouette: lens pair, extra openings, continuity, proportions |
| `pose.py` | Roll/yaw estimation from lens symmetry, perspective rectification, one-sided trimming |
| `recovery.py` | Bounded candidate search, selection, and error categories |
| `mesh.py` | Polygon tracing, pixel ↔ cm mapping, flat extrusion, GLB writing |
| `curvature.py` | Wrap curve and curved front frame |
| `sweep.py`, `temples.py` | Béziers, swept tubes, temples |
| `hinges.py` | Hinges, nose pads, fallback bridge |
| `validation.py` | Topology and intersection checks |
| `appearance.py` | Texture, UVs, estimated colours and materials |
| `assembly.py` | Assembling parts and exporting the GLB |
| `pipeline.py`, `mirror_image_to_3d.py` | Conversions and the command line |

## Generation reliability

`convert_image_to_glasses` runs a bounded recovery pipeline (`recovery.py`); `recover=False` runs the original single pass. Everything is classical image processing and geometry.

1. **Original segmentation first.** Alpha, or darker than white. If its silhouette passes every check in `analysis.py` with no warning that another segmentation could fix, it is used unchanged, so clean frontal packshots give the same model as before.
2. **Backdrop model.** Otherwise a quadratic colour surface per Lab channel is fitted robustly to the image border (computed once). Pixels are thresholded at 0.5, 0.35, 0.22 and 0.65 of the frame's contrast against it, stopping at the first clean result. Hysteresis admits half-threshold pixels only where they touch confident ones. That keeps anti-aliased thin rims without growing into attached shadows. A border that doesn't match one plain backdrop (under 60% of it, or noise above 8 Lab units) is refused as `background_not_separable`.
3. **Repairs.** These run on every candidate that failed because two lenses weren't resolved, or because the silhouette was stretched to implausible proportions (as photographed temples do). Each repair proposal is scored by the same checks, and the best one wins.
   - *Photographed temples* (`arms.py`). In a three-quarter packshot the temples run from the hinges towards the camera. Traced with the front they stretch the silhouette, and an arm in front of a lens cuts its opening in two. The repair measures each frame pixel's distance from the large openings (lenses or pieces of lenses). It removes thin, elongated parts (≥ 3× longer than thick, at most a quarter of the lens size thick) lying more than 0.4 lens sizes from any opening. Two openings are then merged only when what separates them is a thin straight band as thick as a removed arm (0.5–1.6×), within 20° of its direction and lined up with its cut end. The pieces must lie on opposite sides of the band, and their convex hull may hold no more than 5% other frame material. The arm stub between the merged lens and the cut goes, the hinge end stays. If no arm is found, or the band isn't one, nothing is proposed.
   - *Tinted lenses* are carved out when two large, enclosed regions differ in colour from a rim colour sampled at the outline.
   - *Dark lenses* (`find_dark_lenses`) handle sunglasses whose lenses are nearly as dark as the frame, where the rim sample is unreliable because of gloss highlights. The interior of the silhouette (3 px in from its edge) is split by Otsu on Lab lightness, both ways round ("lighter" and "darker" lenses), plus a third proposal from closed Canny contours on edge-preserving smoothed L. A split counts only when the classes are at least 5 L apart and well separated (between-class variance ≥ 0.45 of the total).
   - Candidate regions must form a side-by-side pair, each at least 3% of the bounding box. Each region is completed to its convex hull only within the silhouette's interior (area growth ≤ 1.3×), which fills a temple seen through the lens without inventing material outside the frame.
   - Each proposed lens must be enclosed by frame, have at least 60% of its outline on a visible Canny edge, and leave a rim at least 2 px wide. A proposal failing any of these is logged as "lens evidence too weak" and discarded. If no proposal passes, the photo fails with `lens_openings_unresolved` rather than an opening being invented.
   - *Rim gaps* are closed with a disk 1.5% of the frame width.
4. **Checks.** A candidate is fatal unless it has two side-by-side, lens-sized openings of similar size and height, glasses proportions (width/height 1.4–5.5), and lenses spanning most of the width. It also must not run into the image edges. A large gap below the lens line (a shadow joined to the frame) is fatal too. Extra openings, separate pieces, unjoined lenses and uneven end pieces are warnings that lower the score.
5. **Pose.** Pose is modelled as a planar homography with three terms: roll, a vertical shear, and a perspective term for yaw. The shear (|dy/dx| ≤ 0.3) models a camera above or below the frame combined with yaw. That tilts the line through the lens centres without the frame being rolled, so levelling it as roll would shave the rims. The tilt is tried both as roll and as shear. For each, a 37-point grid over the perspective term is followed by a joint Nelder–Mead refinement of all three terms, maximising the IoU of the mirrored left lens with the right. One photo can't separate frame width from yaw, so the horizontal foreshortening uses an assumed focal length of 1.5 frame widths. It is clamped at 35°, and the yaw range for focal lengths of 1–3 widths is logged. If no yaw makes the lenses match (IoU < 0.7), the photo is kept as photographed. The photo is warped with the same homography, so the texture stays registered to the rectified outline. That registration is only as good as the planar assumption, and the report labels it `approximate (perspective-rectified photo)`.
6. **One-sided trimming.** Once the lenses match, the mirror image is used to remove material that can't belong to a symmetric front:
   - material that only one side has (a temple in a 3/4 view, a tag);
   - material lying where the other lens is open;
   - the far temple. It crosses the mirror axis behind the brow, so part of it is its own mirror image. Thin, elongated parts (no thicker than 1.5 rim widths, at least 3× longer than thick) are removed when they lie more than 2 rim widths from a lens, or more than 1.25 rim widths away and less than half covered by their mirror image. A horizontal brow is covered by its mirror image, so it stays.
   - small pieces (under 5% of the frame) that hang on by a neck and come loose when the frame is eroded by half a rim width.

   A tolerance band means rims are never thinned, and at most 30% of the silhouette can go.
7. **Geometry with fallback.** The best candidate is assembled and validated. If that fails, up to two runners-up are tried.

Failures raise a subclass of the original errors, each with a `code` and `stage`: `background_not_separable`, `no_glasses_found`, `lens_openings_unresolved`, `unsupported_image`, `reconstruction_failed`, `model_validation_failed` and `texture_failed`. The backend shows a short message per code and logs the full `GenerationReport` (attempts, scores, pose, timings) when `MIRROR_LOG_LEVEL=INFO`.

**Regression suite.** `tests/regression_images.py` builds 32 deterministic fixtures. 21 are the one real photo (`glasses.jpg`) under controlled changes:
- grey, off-white and gradient backdrops;
- soft and dense shadows;
- JPEG quality 30 and lens glare;
- a transparent cut-out;
- 18–35° yaw, roll, a 3/4 view with a temple, and a tag over one end;
- tinted lenses: dark grey, nearly black, with reflections, and at 25° yaw. The light through each lens is multiplied by the tint, so the temples show through darker, as they do in real sunglasses.

11 are drawn frames or non-glasses images. One of them is sunglasses whose lenses exactly match the frame, which must be refused.

The real product photos that originally failed are not redistributable, so they are not in the repository. `RealSunglassesTests` runs them when they are placed in the git-ignored `tests/fixtures/private/` folder, as `sunglasses_three_quarter.jpg` and `sunglasses_front.jpg`, and skips otherwise. Run `uv run python -m tools.generation_report` to compare both paths under the same checks:

| | Original single pass | Recovery pipeline |
|---|---|---|
| Fixtures meeting expectations | 9 / 32 | 32 / 32 |
| Derived from the real photo | 4 / 21 | 21 / 21 |
| Clean frontal photos | 0.35–0.52 s | 0.30–0.54 s |
| Photos needing the backdrop model, lens repair or rectification | 0.02–1.05 s (failed or wrong) | 0.47–1.90 s |

Median stage times with recovery: decode 0.01 s, segmentation 0.21 s, pose 0.12 s, geometry 0.21 s, texture 0.05 s, export 0.06 s. They come from a single run on a busy development laptop. The joint pose refinement made the pose stage slower than before, and timings vary between runs by up to about 2×. These fixtures pin known failure modes. They are not evidence of coverage for real-world photography in general, and more real product photos should be added as fixtures when legitimately available.

## Appearance from the photo

- **Texture.** The photo is cropped to the frame. Pixels within 2 px of the silhouette blend frame and background, so they aren't trusted. Every other texel, including background and lens openings, takes the nearest trusted pixel's colour, via OpenCV's labelled distance transform. Texture filtering therefore never reaches the background, white or transparent. Photographed highlights, shadows and patterns stay on the front as photographed; one photo can't separate lighting from material.
- **Unseen surfaces.** The texture has a second half, holding a copy with CIELAB lightness capped at the frame's 75th percentile, with hue and chroma unchanged. Side walls and the back sample this copy at the same X and Y as the front. Patterns therefore continue around edges without stretching photographed reflections across them.
- **UVs.** Generation already maps photo pixels to centimetres: crop, scale to the working size, then centre and scale with Y flipped. UVs invert that mapping from each vertex's X and Y. Curvature changes only Z, so UVs don't depend on it, and the front isn't rebuilt for texturing. Faces with normal Z above 0.5 use the photo half. Vertices are split only where the two halves meet, so the front surface has no seams.
- **Metal and non-metal.** `_metal_regions` classifies the front per connected *thin* region (narrower than 1.5% of the frame width, so a brow never qualifies). A region is metal when most of its pixels are light (L\* > 45), nearly neutral (chroma < 12) and banded (L\* std > 8 over 5 px: a polished wire's bright core between dark edge lines). The front then carries a glTF metallic-roughness texture: metal 1 at roughness 0.35, dielectric elsewhere at `frame_roughness`. `roughnessFactor` stays `frame_roughness`, so renderers without the texture (the desktop app) are unchanged. Gold or coloured wire, and anything uncertain, stays dielectric.
- **Second reflection.** The photo already shows the studio's reflections, so the front adds only a quarter of the usual dielectric reflection (`KHR_materials_specular`, `specularFactor` 0.25, written into the GLB after export). Without this, the room environment's 4% reflection alone doubled the brightness of black acetate.
- **Estimated colours.** The frame colour is the median of the flattened copy over trusted pixels. The temple colour is the same median over the outer 12% of the frame on each side, the end pieces where temples attach. Hinges match the frame unless `--hinge-material metal` is given.

## GLB format

One named node per part: `front_frame`, `left_temple`, `right_temple`, `left_hinge`, `right_hinge`, and optionally `bridge`, `left_nose_pad`, `right_nose_pad`, `left_lens`, `right_lens`.

**Tinted lenses.** In a product photo a lens looks dark because it passes only part of the backdrop's light, so `estimate_lens_tint` measures *transmission*, not a surface colour. It takes the median of each opening (4 px inside the rim) and divides it, in linear light, by the backdrop just outside the frame. A lens is tinted when both openings pass under 60% of the backdrop's luminance; clear lenses pass about 100% on any backdrop, so they get no lens parts and the model is unchanged.

The lenses (`left_lens`, `right_lens`, 1.2 mm curved plates) are exported as an absorber, for "over" compositing onto whatever is behind them:
- base colour **black** and metallic 0, so scene and environment light can't turn the lens into a lit grey layer;
- **opacity** = 1 − the smallest transmission channel (clamped to 0.3–0.96): the share of light blocked;
- **emissive** = the colour cast (transmission − that minimum) / opacity, in linear RGB. Over a white background this reproduces the photographed lens colour exactly. A grey lens has none; a brown or green one keeps its hue regardless of lighting.

Only the smooth dielectric surface reflection still responds to light, as on real glass. The earlier material (the photo's sRGB grey written as a linear base colour at 75% opacity, then lit) rendered lighter than the skin behind it: an effective transmission of 1.4 on the website, against 0.08–0.12 now and 0.07 measured in the photo. The desktop renderer has no transparency and draws the lenses opaque black. It is an assembly of closed shells that overlap at joints, not a single watertight solid.

The file is in metres, as glTF specifies. The origin is the centre of the frame front, X runs towards the screen-right lens, Y up, and Z forward. `front_frame` carries UVs and its texture embedded as a PNG in the binary buffer, so the file works without the original photo. Every part has its own PBR material. Blender imports it with the texture correctly oriented. No smooth normals are exported.

## Generator options

Lengths are in cm. Invalid values exit with an error and write nothing. Options in the second group require `--complete`.

| Option | Default | Meaning |
|---|---|---|
| `--demo` | | Generate and convert a sample image |
| `-o`, `--output` | image path with `.glb` | Output file |
| `--frame-width` | 14.0 | Outer edge to outer edge |
| `--frame-thickness` | 0.4 | Front to rear depth |
| `--white-threshold` | 240 | Background if every channel is at or above this (adapts with `--complete`) |
| `--alpha-threshold` | 200 | Background if alpha is below this |
| `--complete` | off | Build the full textured model |
| `--frame-curvature` | 0.5 | How far the outer edges sit behind the centre |
| `--temple-length` | 14.0 | Hinge to tip, along the arm |
| `--temple-width`, `--temple-thickness` | 0.55, 0.25 | Arm cross-section |
| `--temple-splay`, `--temple-curvature`, `--temple-ear-drop` | 1.6, 0.4, 1.5 | Outward offset, inward curl, and drop at the ear |
| `--left-temple-*`, `--right-temple-*` | | Per-arm overrides |
| `--nose-pads` | off | Add nose pads |
| `--opening-cleanup` | 0.04 | Remove strips narrower than this fraction of the width from openings |
| `--no-texture` | off | Fixed materials instead of the photo texture |
| `--hinge-material` | `match` | `match` the frame colour, or `metal` |
| `--frame-roughness` | 0.6 | 0 glossy, 1 matte; a setting, not measured |

## Validation and performance

`validate_appearance.py` regenerates a photo's model with and without texture. It renders the front view at the photo's exact scale, plus three-quarter and side views on the head proxy, into `image_to_3d/output/inspection/appearance/`. It reports two metrics:

- **Silhouette IoU:** overlap of the rendered frame with the photo's mask.
- **ΔE76:** CIELAB colour distance, over frame pixels at least 3 px inside both outlines.

Both measure agreement with one photo under Mirror's lighting, not photorealism.

| Input | Model | IoU | Mean ΔE76 | 95th percentile |
|---|---|---|---|---|
| `glasses.jpg` | textured | 0.947 | 2.2 | 6.2 |
| `glasses.jpg` | untextured | 0.947 | 8.7 | 14.3 |
| `glasses.jpg` with a synthetic tortoiseshell pattern | textured | 0.947 | 2.3 | 5.1 |
| same | untextured | 0.947 | 39.2 | 68.8 |

The tortoiseshell input was made by painting a procedural pattern over the photo's frame pixels, as a demonstration of pattern transfer. It is not a real product.

**Performance**, in median milliseconds. Measured on the development Mac under heavy background load (load average 5–9), with a synthetic moving head and real MediaPipe, not a webcam. The face is at 45 cm, using the textured `glasses.jpg` model (3,008 triangles, 987×650 texture).

| Frame size | Head depth buffer | Mesh render | Whole loop |
|---|---|---|---|
| 640×480 | 8 | 18 | 39 ms (26 fps) |
| 1280×720 | 8 | 33 | 62 ms (16 fps) |
| 1920×1080 | 9 | 39 | not measured |

Texturing adds about 10% to the mesh render. The wireframe renders in about 2 ms. Loading a model, including render arrays and the texture pyramid, takes about 75 ms once; later loads reuse the cache.

## Visual fidelity

A structurally valid GLB isn't the goal; it must look like the photo. These steps, all classical and deterministic, close the gaps measured on a three-quarter browline photo (black acetate brow, 0.9 mm silver lower rims):

- **Faint edges** (`segmentation.trim_faint_edges`, applied in `recovery._refine_edges`). A backdrop threshold low enough to keep a thin light rim closed also takes in its soft shadow, which can double the rim's width. Outline pixels are dropped when they are both under 35% of the frame's contrast and under 40% of the frame material within 7 px, lie within 4 px of the outline, and connect to the backdrop. The mask's Zhang–Suen skeleton (`cv2.ximgproc.thinning`) always stays, so no rim can break. This only runs on backdrop-threshold silhouettes, and the result is kept only if it has the same lens pair, no new problems, symmetry within 0.01, and loses at most 25% of the frame.
- **Outline smoothing** (`mesh._smoothed`). Traced contours are smoothed along their length (Gaussian, σ 1.5 working px ≈ 0.2 mm) before simplification. Corners are kept: a turn sharper than 55° over 5 px of a lightly smoothed contour. Smoothing is dropped for a polygon whose area changes by more than 3% or that loses a hole. Grown outlines are clipped to the content's pixel box.
- **Depth from local width** (`curvature.local_depth`). The rear surface sits at `clamp(1.5 × local width, 1.5 mm, frame_thickness)` behind the front. A wire rim is about 2 mm deep and a brow the full 4 mm. The front surface, outline and wrap are unchanged, and the mesh stays a closed volume. Hinges mount on the local depth at their anchor. Tinted lens sheets sit within the shallowest rim.
- **Hinge anchor.** At the end zone's area centre, not the middle of its bounding box, so a browline hinge sits on the brow end rather than below it.
- **Stub trimming retry.** When the one-sided trim would cut a rim open (because the lenses' mirror match is imperfect), it is retried with everything within 1.25 rim widths of a lens protected. This removes a temple stub left at an end piece.
- **Colour space.** glTF colour factors are linear; temple, hinge, frame and pad factors are now written in linear light (`appearance.linear_factor`). The desktop loader converts them back to sRGB, so the desktop rendering is unchanged within 8-bit rounding.
- **Lighting** (`frontend/src/lib/ar/lighting.ts`). Try-on and the preview viewer share one calibrated set-up: RoomEnvironment at 0.5, hemisphere at 0.35, key light at 0.7. That is roughly unit exposure on a surface facing the camera, so the photo texture reproduces the photo. Before, the try-on summed to about 1.9× and the viewer to about 3.5× (with no environment, so metal would render black there).

**Measuring it.** `uv run python -m tools.visual_fidelity photo.jpg out/` generates the model and renders it with the website's own `ArScene`. The renderer is `tools/render_glb/render.mjs`, which serves the frontend's TypeScript with types stripped to headless Chrome. The tool produces:
- an orthographic view registered pixel-for-pixel to the rectified photo, through the generator's own cm↔pixel mapping, so perspective never counts as a defect;
- that view warped back into the original angled photo with the inverse rectification homography;
- model views from the front, three-quarter and side, and AR views from straight ahead, turned left and right, and looking down.

`metrics.json` reports:
- silhouette precision, recall and F1 against the photo's frame pixels (shadows excluded);
- lens IoU;
- brow and lower-rim widths in mm;
- median CIE76 ΔE for dark and metal pixels;
- symmetry, outline roughness and sharp-turn share;
- mesh quality;
- hinge gaps and temple splay;
- timings.

**Model vs. try-on.** `uv run python -m tools.ar_alignment face.jpg out/` separates model defects from AR defects. It draws a calibration frame (14 cm wide, lens centres 6.4 cm apart, unlit markers at the lenses, bridge and hinges) on a still camera frame. The drawing goes through the site's own steps: mirror, MediaPipe, `estimateHeadPose`, `autoFit`, `ArScene`. It reports, in mm at the face:
- lens centres against the irises (468/473);
- the bridge against landmark 168;
- lens spacing against iris spacing, and frame width against cheek width;
- lens-line tilt against the eye line;
- where each marker was actually drawn against where the transform maths puts it.

`--roll` and `--scale` transform the frame first; `--glb` and `--hints` measure a generated model instead. `ar-math.test.ts` checks the same registration with synthetic landmarks at known yaw, pitch and roll.

`projected_silhouette` rasterises by coverage, with 8× supersampling. Plain `fillPoly` also paints every outline pixel, which overstated a 1 mm rim by about 0.3 mm.

`tests/test_visual_fidelity.py` runs the geometric part without a browser (`geometry_fidelity`, a rasterised projection of the front) as regression floors.

**Render-quality stages.** Three stages run after pose correction, each kept only if the frame still analyses as sound, with no new problems and no loss of symmetry:

- `lens_shape.fit_lens_openings` fits each opening as a polar Fourier curve (16 harmonics). A shared, robust (Tukey) fit of both lenses, one mirrored, finds what the pair agrees on; a ridge-damped per-lens correction keeps each lens's own shape. The mask changes only where curve and trace differ by more than max(1.5 px, 1.2 % of the lens size): a chord cut across a corner, a notch. When lens and rim differ in colour, the photo must agree with each change; tinted lenses leave it to the geometry.
- `metal_rims.regularize_metal_rims` trims metal (thin, light, neutral parts) to 1.25 × its median traced width about its centre line. It only removes pixels and never touches acetate or junctions, so a rim can't break.
- In the texture, metal texels become one plain silver (the median wire colour): a 1 mm wire has no trusted texels of its own, and filling it from the nearest ones painted streaks. Frames where metal is under 2 % of the front (bevel highlights on acetate) get no metal.

The assembly also changed in two ways. Lens sheets reach 0.5 mm into the rim groove, which hides the light ring that showed round tinted lenses. Temples slope from the hinge to an ear rest 3 mm below the lens centres (`GlassesParameters.ear_rest_above_lens`, from MediaPipe's canonical face: landmark 127 against 168), instead of running level and pointing above the ears.

`visual_fidelity` also reports `lens_edge_support` (the share of each lens outline within 1.5 px of a photo edge) and `render_L_iqr` per colour class. `tests/test_render_quality.py` pins each of these fixes.

**Metal as manufactured wire** (`wire_parts.py`, on by default, `GlassesParameters.wire_parts`). When the front has metal parts, thin rims, the bridge and nose pads are rebuilt as separate components instead of being extruded from the mask. A traced 1 mm wire follows every shadow and crossing (up to 2× its width), is stair-stepped, and its bridge breaks into fragments.

- **Rims.** Each lens opening is fitted as a robust 16-harmonic polar curve (the `lens_shape` fit; a notch where a temple or pad arm crossed is an outlier). The fit is walked round. Where the frame outward of it is thinner than 2 % of the frame width, it is wire; thick stretches under 1 cm between wire are crossings. A stretch whose photo shows under 30 % metal stays as traced acetate.
  - A rim whose brow edge shows the photographed silver line (≥ 40 % light pixels) becomes one closed loop, as browline rims are made. The brow then steps back 0.9 wire widths behind it.
  - Otherwise the rim's ends run 2 mm into the brow.
  - The tube is one constant rounded section. Its width is the median width of the photo's metal (local swellings don't count), clamped to 0.6–1.8 mm. Its depth is 1.5 mm. It is offset half a width outward from the fitted opening, so the lens keeps its photographed shape.
- **Bridge.** Light, neutral frame between the lenses (L* > 45) is metal. When the brows stand apart without it, one arch y = a + bx², symmetric about the centre, is fitted to the top of the middle 70 % of it, with ends inside both brows. Its broken traced shape and the pad-arm roots go.
- **Pads.** Clear silicone (alpha-blended) on metal arms from each rim's nasal side, 20 % of the lens height below its centre.
- **Acetate front.** It keeps only the broad parts: thin parts that the wire replaces (and stubs hanging off them) are removed by a morphological opening (radius 1.05 % of the frame width), then the edges are smoothed by 0.4 mm. Light photo pixels within 1.5 wire widths of a wire are untrusted in its texture, so the brow carries no grey slivers of wire. It has no metal map.
- **Materials.** Wire is fully metallic, roughness 0.3, one plain colour: the photographed hue at L* 84 (about 64 % reflectance, as steel or nickel). The photo's own colour of a polished wire is the studio it reflects (L* ~90 in its core): as a base colour it read as white paint. Its shine is the renderer's environment, with enough contrast at this roughness to read as metal.
- **Fallbacks.** The traced front is kept, and a note is added to the generation report, when there is no metal, no two lens openings, less than 30 % of the area left as acetate, hinge anchors not on acetate (metal end pieces), or when the assembled model fails validation. Contacts between metal parts and the front, the lenses or each other are declared where they meet. A wire through a temple or hinge is still an error.

The browline photo before → after:
- lower rims: 1.34 / 1.44 mm → 0.96 / 0.96 mm (photo 0.96);
- right lower-rim width variation (coefficient of variation): 0.37 → 0.12;
- rim breaks: 0;
- projected precision: 0.950 → 0.973. Recall fell 0.961 → 0.914, because the photo's pad-arm roots and double bridge wire aren't modelled.

`visual_fidelity` reports `lower_rims` (width spread and breaks below each lens, measured in each image against its own opening) and `metal_speckle`, lightness variation along the centre lines of the rendered silver. Polished wire scores higher on `metal_speckle` than the old flat texture did, because environment reflections vary along a curving tube; judge material from the renders, not from that number.

## Detailed limitations

- **Geometry is estimated.** Only the outline comes from the photo. Depth, curvature, temples and hinges are parametric defaults. The front is a uniform-thickness sheet with square edges.
- **Wire parts.**
  - Only rims around the two lens openings, an arched bridge and nose pads are rebuilt as wire. Double bridges, top bars (aviators) and metal end pieces stay traced, or keep the whole front traced.
  - Pad size and arm shape are defaults; the photographed pads aren't measured.
  - A rim's wire runs along the fitted opening, so a lens shape the Fourier fit can't follow (strongly non-star-shaped) keeps its traced outline, only lightly smoothed.
- **Input requirements.** The backdrop must be plain: white, grey, tinted, a gentle gradient or transparent. Busy or textured backgrounds are refused. Yaw up to about 50° is rectified (tested to 35°); beyond about 60° the far lens is too foreshortened and the photo is refused. Rectification assumes a planar, symmetric front and an assumed focal length, so frame height relative to width can be off by a few percent on angled photos. Dark lenses are opened only when there is evidence for a boundary: a lightness difference of at least 5 L between lens and rim, backed by a visible closed edge. Lenses indistinguishable from the frame are refused. Where a temple is seen through a dark lens, the convex completion can leave a small chamfer at a lens corner. On strongly angled photos, the texture can pick up a sliver of a hinge stud or backdrop at the near end piece. Lens tint is one flat colour: gradient tints, mirror coatings and photographed reflections are not reproduced on the lens. Frames with almost no contrast against the backdrop (about 5 Lab units, e.g. clear acetate on grey) can't be separated. A frame that touches three or four photo edges is accepted when it covers under 35% of the border (a tight product crop); more than that is treated as background leaking into the silhouette. Photographed temples are separated only when they leave the front region as thin elongated parts; a temple lying entirely in front of the frame, or one too thick to tell from the rim, is not. Partial lens arcs are not completed: a lens whose rim is broken in every candidate segmentation is still refused. Opening cleanup can remove thin real details.
- **Occlusion.** Something covering an end piece or lens is trimmed using the mirrored side, but where it covers the rim itself, the rim keeps the occluder's colour in the texture.
- **Appearance.** Photographed lighting is baked into the front texture. Edge highlights brighter than the background threshold are lost with the background. Unseen surfaces are estimates, and the temples are a single colour.
- **Fit and tracking.** The focal length is estimated, pose is solved against an average face, and there's no smoothing between frames. All models share one attachment offset, and fits aren't saved with a model.
- **Occlusion.** The head proxy has no ears or hair. The 320 px depth buffer makes temple cut-off lines slightly blocky at high resolutions.
- **Rendering.** No lenses or transparency, no gamma-correct lighting, and a fixed light.
