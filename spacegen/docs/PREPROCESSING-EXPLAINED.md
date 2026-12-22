# SpaceGen preprocessing, explained from scratch

This guide explains, step by step, what SpaceGen does between "here is a phone video"
and "here are cameras that know where they were". It follows one real capture,
**Vyas Room** (`outputs/spacegen/vyas_room_r2`, run with the default settings), so
every number you see was measured, not invented.

Code that this guide describes:

| Step | File |
| --- | --- |
| Settings and defaults | `src/spacegen/config.py`, `configs/default.toml` |
| Ingest (frame selection) | `src/spacegen/ingest.py` |
| Keypoints, retrieval, matching | `src/spacegen/sfm/features.py` |
| Loop check | `src/spacegen/sfm/loops.py` |
| COLMAP database, verification, mapping | `src/spacegen/sfm/mapping.py` |
| Camera solve orchestration and quality checks | `src/spacegen/sfm/solve.py` |
| Extra frames where the model is weak | `src/spacegen/reslice.py` |
| Stage order | `src/spacegen/pipeline.py` |

---

## 0. The big picture

### What problem are we solving?

A video is a pile of flat pictures. To build a 3D twin, every picture needs two extra
facts:

1. **Where the camera was and which way it pointed** when the picture was taken
   (its *pose*).
2. **How the camera's lens maps the 3D world onto pixels** (its *intrinsics*: focal
   length, image centre, lens distortion).

Nobody recorded these. The phone has no idea. Preprocessing works them out from the
pictures alone. Everything after it (depth, Gaussian splatting, navigation) depends on
those answers being right.

### The whole pipeline, and where "preprocessing" sits

```text
 phone video (4,316 frames, 30 fps, 144 s)
      │
      ▼
 ┌───────────────── PREPROCESSING (this guide) ──────────────────┐
 │                                                               │
 │  1. INGEST            pick ~10% of frames: sharp ones,        │
 │     ingest.py         spaced by how far the camera moved      │
 │                       → 431 JPEGs + frames.json               │
 │      │                                                        │
 │      ▼                                                        │
 │  2. SfM (camera solve)                                        │
 │     a. keypoints      ALIKED: 4,096 distinctive dots/image    │
 │     b. retrieval      DINOv2: "which far-apart frames look    │
 │                       alike?" (possible loops)                │
 │     c. pairs          neighbours in time + look-alikes        │
 │     d. matching       LightGlue: which dots are the same      │
 │                       physical spot in two images             │
 │     e. gates          drop pairs that are wrong or useless    │
 │     f. loop check     drop look-alike pairs that disagree     │
 │                       with the walk                           │
 │     g. COLMAP         verify geometry, guess focal length,    │
 │                       solve all cameras + 3D points           │
 │     h. undistort      straighten the lens → pinhole images    │
 │                       → 393 cameras, 42,239 3D points         │
 └───────────────────────────────────────────────────────────────┘
      │
      ▼
 3. depth + MVS  →  4. re-slice (extra frames where weak)  →  5. splat
 →  6. audit  →  7. fill  →  8. tour  →  9. demo
```

`pipeline.py` runs the stages in that order: `ingest, sfm, depth, reslice, splat, audit,
fill, tour, demo`. Each stage writes its own folder and is skipped on the next run if its
output already exists, so a crashed run resumes.

### The Vyas Room run in numbers

| What | Value |
| --- | --- |
| Video | 30 fps, 4,316 frames, 143.9 s, portrait (frames saved at 1072 × 1920) |
| Frames chosen by ingest | **431** (10% of the video, 3.0 per second on average) |
| Ingest time | 143 s |
| Keypoints per frame | 4,096 (every frame hit the cap) |
| Pairs matched | 3,412 neighbour pairs + 3,001 look-alike pairs |
| Pairs used after all checks | 4,777 |
| Cameras solved | **393 of 431** (91%) in the main model; 38 in a separate model that was discarded |
| 3D points | 42,239, each seen on average by 18 frames |
| Mean reprojection error | 1.62 pixels |
| Focal length | guessed 2,304 px, estimated 1,280 px, final 1,296 px |
| SfM time | 84 minutes (most of it in three mapping attempts) |

The rest of this guide explains where each of those numbers comes from.

---

## 1. Ingest: choosing which frames to keep

### Why not use every frame?

A 30 fps video has 30 nearly identical pictures per second. Using all 4,316:

- makes the camera solve far slower (matching cost grows with the number of pairs);
- adds almost no new information (frame 101 sees what frame 100 saw);
- includes many blurry frames (the phone moves while the shutter is open).

Using too *few* frames is worse: if two kept frames do not share enough of the scene,
the solver cannot connect them and the model breaks into pieces. So the goal is:

> Keep the **fewest** frames such that **each one overlaps its neighbour well**, and
> make every kept frame the **sharpest** available nearby.

### Why not "one frame every N"?

A fixed rate (say 3 per second) gives:

- far too many frames when you stand still or walk slowly (wasted), and
- far too few when you turn quickly (neighbouring frames stop overlapping, and the
  solve breaks).

SpaceGen therefore spaces frames by **how much the picture moved**, not by time. A slow
pan gets few frames; a fast turn gets many. (The docstring calls this "the Coorg
lesson": a sharp frame next to a blurred one beats an evenly spaced blurred one.)

### Step 1.1: decode the video (`_decode`, `_rotation`)

The video is read with PyAV (a Python wrapper around FFmpeg). Three details matter:

- **Rotation.** Phones store portrait video as landscape pixels plus a "rotate 90°"
  tag. `_rotation` reads the tag from the first frame and `_upright` turns every frame
  upright. Only multiples of 90° are allowed.
- **Colour range.** Phone video is often "full range" (0–255). If FFmpeg is not told,
  it assumes "limited range" (16–235) and stretches the contrast: windows blow out,
  shadows go black. `_decode` passes the frame's own colour range to the converter.
- **Timestamps.** Each frame's time comes from its presentation timestamp (`pts`). If
  the file has none, time = frame number ÷ frame rate.

The video is decoded **twice**: once small (480 px) to measure every frame, and once at
full size, keeping only the chosen frames.

### Step 1.2: measure every frame (`measure_video`)

Every one of the 4,316 frames is shrunk so its long side is **480 px**
(`analysis_long_side`; Vyas: 268 × 480), turned grey, and gets two numbers.

#### Measurement A: sharpness (`sharpness`)

**Idea.** A sharp image has crisp edges, meaning brightness changes suddenly from one
pixel to the next. Blur smears edges, so changes become gradual.

**How.** The **Laplacian** filter measures how suddenly brightness changes at each
pixel (it is the second derivative of brightness). On a sharp edge it gives large
positive and negative values; on a smooth area or a blurred edge it gives values near
zero. The **variance** of the Laplacian over an area is therefore large when the area
is sharp and small when it is blurred.

**Tiles.** The frame is cut into a 4 × 4 grid (16 tiles, each about 67 × 120 px).
Each tile gets its own Laplacian variance, and the frame's sharpness is the **75th
percentile** of the 16 values.

Why not the whole frame at once? Picture a frame that is half plain white wall and half
a bookshelf. The wall has no edges at all, so a whole-frame score would look "blurry"
even if the bookshelf is perfectly sharp. The 75th percentile asks "how sharp are the
textured parts?" and ignores blank areas.

Vyas Room: median sharpness 430; 10% of frames are below 220; the door stretch at
7.5–8.8 s scores 5–20. Sharpness has no absolute scale; it is only used to compare
nearby frames.

#### Measurement B: motion (optical flow)

**Idea.** If you know how far the picture slid between two consecutive frames, you know
how much new scene came into view.

**How.**

1. On the previous frame, find up to **400 corners** (`cv2.goodFeaturesToTrack(gray,
   400, 0.01, 8)`): points where brightness changes in two directions, like the corner
   of a table. A corner must be at least 1% as strong as the strongest one and at least
   8 px from any other corner.
2. Follow each corner into the current frame with **Lucas–Kanade optical flow**
   (`cv2.calcOpticalFlowPyrLK`). It searches for the small patch around each corner in
   the new frame. "Pyramidal" means it first searches in shrunken copies of the image,
   so it can follow larger movements.
3. Keep corners that were found (`status == 1`). If fewer than 8 survive, the motion
   is unknown for this frame.
4. Motion = the **median** distance the corners moved, divided by the **image
   diagonal** (Vyas: about 550 px at 480-px analysis size).

Why the **median**? If a person walks across the frame, their corners move a lot, but
they are a minority. The median follows the majority, which is the static room.

Why divide by the **diagonal**? So that motion is a share of the image, independent of
resolution. A motion of 0.035 means "the picture slid by 3.5% of its diagonal", whatever
the video's size.

Note that motion measures how the **picture** moves, not how the **camera** moves.
Turning on the spot produces a lot of motion, which is what we want: turning brings new
things into view.

**Untrackable frames.** On a blank wall or in heavy blur, motion is unknown. Those frames
get motion **interpolated** from their neighbours, never zero. If they got zero, the
selector would think the camera stood still and skip over the hard part.

Vyas Room: median motion per frame **0.0031** (about 1.7 px at 480-px size); 90% of
frames are below 0.0070; the fastest frame is 0.0337.

Both measurements are saved in `frames/measures.npz` (re-slicing reuses them later).

### Step 1.3: choose the frames (`choose_frames`)

This is the heart of ingest. Walk along the video frame by frame, adding up the motion:

```text
accumulated = 0
for each frame:
    accumulated += this frame's motion
    if accumulated ≥ motion_step (0.035)          ← moved enough
       or 0.75 s passed since the piece started   ← max_gap_s: waited long enough
       or the video ended:
        this "piece" of the video is finished
        keep the SHARPEST frame in the piece
        start a new piece, accumulated = 0
```

So the video is cut into **pieces**, each holding about 3.5% of image-diagonal of motion
(or at most 0.75 s), and **each piece contributes exactly one frame: its sharpest**.

#### Worked example: the first 3.4 seconds of Vyas Room

At the start the person stands almost still (motion ≈ 0.0005 per frame). Motion
accumulates slowly, so the **0.75 s timer** ends the first pieces:

| Piece | Frames | Time | Cut because | Accumulated motion | Kept frame (sharpness) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0–22 | 0.00–0.73 s | 0.75 s passed | 0.013 | **3** (221.6) |
| 2 | 23–45 | 0.77–1.50 s | 0.75 s passed | 0.021 | **35** (217.8) |
| 3 | 46–68 | 1.53–2.27 s | 0.75 s passed | 0.027 | **59** (216.2) |
| 4 | 69–83 | 2.30–2.77 s | **motion ≥ 0.035** | 0.036 | **69** (202.7) |
| 5 | 84–100 | 2.80–3.33 s | **motion ≥ 0.035** | 0.036 | **89** (178.7) |
| 6 | 101–111 | 3.37–3.70 s | **motion ≥ 0.035** | 0.039 | **105** (107.9) |

Look at piece 1 in detail: frames 0 to 22 have sharpness 199–222. Frame 3 is the
sharpest (221.6), so it becomes `00000.jpg`. Frame 35 becomes `00001.jpg`, and frame 59
becomes `00002.jpg`. You can confirm this in `frames/frames.json` (`"index": 3`,
`"index": 35`, `"index": 59`).

As the person starts moving, pieces get shorter (15 frames, then 17, then 11), so more
frames are kept per second. Across the whole video, all but 17 of the 431 pieces were
ended by motion; the timer (or the end of the video) ended the other 17.

![Vyas Room frame selection, first 12 seconds](img/vyas-selection-first-12s.png)

How to read the figure:

- **Panel 1:** motion per frame. Low at first (standing), higher from 4 s (walking and
  turning).
- **Panel 2:** the running total. Each time it reaches the dashed 0.035 line, the piece
  ends and the total resets: a sawtooth. Faster motion gives steeper, more frequent
  teeth, so more frames are kept. The first three teeth never reach the line; the
  0.75 s timer ends them (dotted lines).
- **Panel 3:** sharpness of every frame (grey line) and the frame kept from each piece
  (orange). Each orange dot sits on a local peak of the grey line.

#### What happens to blurry frames?

Within a piece, frames much blurrier than their surroundings are set aside first:

```text
local = median sharpness of the frames from 30 before the piece to 30 after it
sharp_enough = frames in the piece with sharpness ≥ 0.6 × local   (min_relative_sharpness)
candidates = sharp_enough, or the whole piece if none are sharp enough
keep the sharpest candidate
```

Example: piece 170–175 (5.67–5.83 s), local median 93.3, so the bar is 56.0. Frame 170
(sharpness 19.6) is below it; frames 171–175 (106–143) pass. Frame 172 (142.9) is kept.

Example: piece 166–169 (5.53–5.63 s), local median 108.8, bar 65.3. **All four** frames
(19–44) are below the bar, so the whole piece becomes the candidate list and frame 166
(43.5, the least blurry) is kept anyway. This happened in 13 pieces of the Vyas video.

> **Important:** ingest **never drops a piece**. Every piece keeps one frame, even if
> it is blurry. Dropping it would leave a gap the solver might not bridge. In the figure,
> the door stretch at 7.5–8.8 s (camera pressed against a door while a hand opens it)
> keeps a frame from every piece even though their sharpness is 5–20.

> **Code note: `min_relative_sharpness` never changes which frame is kept.** The
> sharpest frame of a piece always clears the bar whenever any frame does, and when
> none does the code falls back to the whole piece and again takes the sharpest. In both
> cases the result is simply "the sharpest frame of the piece". The setting has no
> effect today; to change that, it would have to *remove* frames or *widen* the search
> beyond the piece.

### Step 1.4: how many frames per second?

There is no fixed rate. Roughly:

```text
frames kept per second ≈ video fps × (average motion per frame) ÷ motion_step
```

with two limits:

- **At least about 1.3 per second**, even when standing still: a piece lasts at most
  `max_gap_s` = 0.75 s, which is 23 frames at 30 fps, and 30 ÷ 23 ≈ 1.3.
- **At most every frame** (30 per second), if a single frame moves more than 0.035.

| Situation | Motion per frame | Frames per piece | Kept per second |
| --- | --- | --- | --- |
| Standing still | 0.0005 | 23 (timer) | ~1.3 |
| Typical walking (Vyas median) | 0.0031 | ~11 | ~2.7 |
| Fast turn | 0.012 | ~3 | ~10 |

Vyas Room measured: **3.0 per second on average**. In one-second windows, the count
ranged from 1 to 8 (median 3). The time between kept frames had a median of 0.30 s and a
maximum of 1.33 s.

Why can the gap exceed 0.75 s? The timer limits each **piece** to 0.75 s, but the kept
frame can be at the start of one piece and the next kept frame at the end of the
following piece. Two pieces back to back allow a gap of up to about 1.5 s.

**The 1,200-frame cap (`select_video_frames`).** If the rule picks more than
`max_frames` (1,200), the step is enlarged (`step × chosen/1200 × 1.05`) and selection
runs again until it fits. For very long videos the timer is also stretched to
`duration ÷ 1199`, otherwise time cuts alone could exceed 1,200 and the loop would never
end. Vyas Room picked 431, so the step stayed at 0.035 (`frames.json` records the step
used as `motion_step`).

### Step 1.5: write the frames

The chosen frames are decoded again at full size, shrunk only if the long side exceeds
`max_long_side` (1,920 px), and saved as JPEG quality 95:

```text
<run>/frames/
  images/00000.jpg … 00430.jpg   upright RGB; numbered in capture order
  frames.json                    one record per kept frame (below)
  measures.npz                   times, sharpness, motion of ALL 4,316 frames
  selection.png                  motion and sharpness along the video, kept frames in red
```

One record in `frames.json`:

```json
{"name": "00001.jpg", "index": 35, "timestamp_s": 1.1665, "sharpness": 217.78,
 "width": 1072, "height": 1920, "position": 1}
```

`index` is the frame number in the source video, so you can always go back to the
original. `position` is the order among kept frames.

**Optional low-light enhancement (experiment branch only).** On
`experiment/m-block-low-light`, `ingest.enhancement` can be `clahe` or `clahe_dark`.
CLAHE (contrast-limited adaptive histogram equalisation) brightens dark regions locally,
tile by tile (8 × 8 tiles, clip limit 2.0), on the brightness channel only. `clahe_dark`
applies it only to frames whose median brightness is below 55/255. It runs **after**
selection, so motion and sharpness are always measured on the original frames, and it
never moves pixels, so coordinates stay valid. On two M Block corridor windows it raised
the number of solved cameras from 62 to 71 of 200 and from 49 to 85 of 120
(`docs/CORRIDOR-LOW-LIGHT.md` at the repository root). The default is `original`.

**A folder of photos instead of a video.** There is no selection: every image is used,
in name order, resized to 1,920 px and scored for sharpness only.

### Ingest settings (`[ingest]`)

| Setting | Default | What it controls | Raise it → | Lower it → |
| --- | --- | --- | --- | --- |
| `analysis_long_side` | 480 | Size used to measure motion and sharpness | slower, slightly finer motion | faster, coarser |
| `max_long_side` | 1920 | Size of the saved frames | more detail, slower SfM | less detail |
| `jpeg_quality` | 95 | Compression of the saved frames | bigger files | compression artefacts |
| `motion_step` | 0.035 | Motion per kept frame (share of diagonal) | **fewer** frames, less overlap, risk of breaks | **more** frames, more overlap, slower SfM |
| `max_gap_s` | 0.75 | Longest piece | fewer frames while standing still | more frames while standing still |
| `max_frames` | 1200 | Hard cap on kept frames | allows longer videos at full density | step grows on long videos |
| `min_relative_sharpness` | 0.6 | Bar for "too blurry" within a piece | no effect today (see code note) | no effect today |
| `enhancement` | original | Low-light contrast boost (branch only) | — | — |

Measured on the Vyas Room video with the real selection code: `motion_step` 0.035 keeps
431 frames, 0.0175 keeps **803**, and 0.07 keeps **249**. Halving the step does not
quite double the count, because the 0.75 s timer already sets a minimum.

---

## 2. Camera solve (structure from motion)

### 2.1 What is structure from motion?

**Structure from motion (SfM)** works out the 3D **structure** of a scene and the
**motion** of the camera from ordinary photos. It rests on one fact you already use:
your two eyes see slightly different pictures, and your brain turns the difference into
depth. SfM does the same with many photos taken from different places.

#### A tiny example

Imagine a lamp switch on a wall, and two photos of it:

- In photo A it appears at pixel (500, 800).
- In photo B, taken a step to the right, it appears at pixel (420, 800).

If we knew exactly where A and B were taken and how each lens maps directions to
pixels, each pixel defines a **ray**: a line from the camera through that pixel out into
the world. The switch lies where the two rays cross. That is **triangulation**.

But we do *not* know where A and B were. The trick is that **if we have many such
matched points**, there is only one arrangement of cameras (up to scale) that makes all
the rays cross properly. SfM searches for that arrangement.

#### The camera model in one paragraph

A camera is described by:

- **Pose (extrinsics):** where it is (a 3D position) and which way it looks (a 3D
  rotation). Six numbers.
- **Intrinsics:** the **focal length** in pixels (how zoomed in: a large focal length
  means a narrow view), the **principal point** (the pixel the lens centre lands on,
  usually near the image centre) and **distortion** (how much a cheap lens bends straight
  lines). SpaceGen uses COLMAP's `OPENCV` model: `fx, fy, cx, cy, k1, k2, p1, p2`.

**Projection:** a 3D point → move it into the camera's frame (pose) → divide by depth
→ multiply by focal length, add the principal point → apply distortion → pixel.

#### How do we know a solution is good?

Take a solved 3D point, project it into every camera that saw it, and measure how far the
projected pixel lands from where the keypoint actually was. That distance is the
**reprojection error**. Vyas Room: **1.62 px** on average, meaning the 3D model and the
photos agree to within about a pixel and a half.

**Bundle adjustment** is the final tightening step: it nudges every camera pose, every
intrinsic and every 3D point at once to make the total reprojection error as small as
possible. (The name comes from the "bundle" of rays leaving each camera.)

#### What SfM cannot know: scale

From photos alone, a room and a perfect 10× larger copy photographed from 10× farther
look identical. So SfM gives positions in **arbitrary units**. Later stages measure in
"camera heights" for this reason. (A separate floor-alignment step can give metres.)

### 2.2 What is COLMAP, and what does SpaceGen use it for?

**COLMAP** is the standard open-source SfM program (Schönberger and Frahm, 2016). It is
used by almost every Gaussian splatting and NeRF project to get camera poses. SpaceGen
uses it through **pycolmap**, its Python binding.

A classic COLMAP run does everything itself: SIFT keypoints → exhaustive or sequential
matching → geometric verification → mapping → undistortion. SpaceGen **replaces the
front half** with stronger learned tools and keeps COLMAP for the geometry:

| Job | Classic COLMAP | SpaceGen |
| --- | --- | --- |
| Find keypoints | SIFT | **ALIKED** (learned; more repeatable on blur and plain surfaces) |
| Decide which pairs to match | all pairs, or sequential | **neighbours in time + DINOv2 look-alikes** |
| Match keypoints | nearest descriptor + ratio test | **LightGlue** (learned; uses context of all points) |
| Reject false loops | — | **planarity gate + loop check** (SpaceGen's own) |
| Geometric verification | COLMAP | COLMAP |
| Focal length estimate | 1.2 × long side guess | **estimated from the matches**, then COLMAP |
| Solve cameras and 3D points | COLMAP | COLMAP (**global mapper** first, incremental as fallback) |
| Undistort images | COLMAP | COLMAP |

The hand-off between the two halves is the **COLMAP database** (`sfm/database.db`), a
SQLite file with tables for cameras, images, keypoints, matches and verified two-view
geometries. SpaceGen fills it with its own keypoints and matches, then lets COLMAP take
over.

### 2.3 Step a: keypoints with ALIKED (`extract_features`)

A **keypoint** is a small, distinctive spot in an image that can be found again in
another image: a corner of a picture frame, a knot in wood grain, a printed letter. Each
keypoint has:

- a **position** (x, y) in pixels;
- a **score** (how distinctive the detector thinks it is);
- a **descriptor**: a list of 128 numbers describing the patch around it, like a
  fingerprint. Two photos of the same spot should give similar fingerprints.

**ALIKED** is a small neural network that outputs a **score map** (one score per pixel:
"how good a keypoint would this be?") and descriptors.

#### Exactly which keypoints are kept and which are dropped

1. **Resize.** The 1072 × 1920 frame is shrunk so its long side is **1,600 px**
   (`feature_long_side`). Keypoint positions are converted back to 1072 × 1920
   coordinates afterwards.
2. **Score map.** ALIKED scores every pixel.
3. **Non-maximum suppression (NMS), radius 2.** A pixel survives only if it has the
   highest score in its 5 × 5 neighbourhood. This stops ten keypoints crowding onto one
   corner. The 2-pixel border of the image is zeroed.
4. **Threshold.** Survivors need score > **0.005** (`detection_threshold`). This is a
   very low bar: it only removes truly flat areas.
5. **Cap.** If more than **4,096** remain (`max_keypoints`), they are sorted by score
   and only the **top 4,096** are kept.

On Vyas Room **every one of the 431 frames hit the 4,096 cap**, so in practice the rule
was "the 4,096 strongest local peaks". On frame `00001.jpg` the kept scores ranged from
0.108 to 0.959 (median 0.232); everything below 0.108 was dropped by the cap, not by the
threshold. A blank wall or a very dark corridor can fall below the cap; there the 0.005
threshold decides.

Output: `sfm/features/<name>.npz` per frame (keypoints, scores, 128-number descriptors
stored as float16, image size).

### 2.4 Step b: "which frames look alike?" with DINOv2 (`global_descriptors`)

Keypoints describe small patches. To find **loops** (you walked back to a place you saw
a minute ago) we need a description of the **whole image**.

**DINOv2** is a large vision network trained to understand image content. SpaceGen
feeds each frame through `facebook/dinov2-base` and keeps one vector of 768 numbers
(the "CLS" token), scaled to length 1. Two images of the same place give vectors that
point in a similar direction. Their **cosine similarity** (dot product) is near 1 for
the same view, lower for different views.

Detail: DINOv2's pre-processing resizes the short side to 256 px and takes a **centred
224 × 224 square**. For a portrait frame that square covers the full width but only the
middle half of the height, so the top and bottom quarters do not influence retrieval.

Output: `sfm/features/descriptors.npy`.

### 2.5 Step c: which pairs to match (`build_pairs`)

Matching every frame with every other frame would be 431 × 430 ÷ 2 = 92,665 pairs, most
of them pointless (the kitchen never overlaps the bathroom). SpaceGen picks two kinds:

**Sequential pairs.** Each frame is paired with the next **8** frames
(`sequential_window`). Consecutive frames overlap by design (that is what ingest
guarantees), so these pairs form the backbone. Vyas: 431 × 8 − 36 (fewer at the end) =
**3,412** pairs.

**Retrieval pairs (loop candidates).** For each frame, take the **10** most similar
frames by DINOv2 (`retrieval_top_k`), but only if

- they are at least **12 frames** apart in the kept sequence (`retrieval_min_gap`; at
  least `sequential_window + 1`), so they are true revisits, not neighbours; and
- their similarity is at least **0.4** (`retrieval_min_similarity`).

Vyas: **3,001** retrieval candidates.

Why loops matter: if you only chain neighbours, small errors add up over the walk (like
a pedometer that drifts). A loop pair says "frame 200 and frame 160 see the same spot",
which pins the end of the loop back to the beginning and removes the drift.

### 2.6 Step d: matching with LightGlue (`match_pairs`)

For each pair, **LightGlue** (a neural network built for ALIKED and similar features)
takes both images' keypoints and descriptors and decides which keypoint in image A is the
same physical spot as which keypoint in image B. Unlike plain fingerprint comparison, it
also looks at the *arrangement* of all the other points, so it copes with repeated
patterns better.

What LightGlue drops:

- keypoints it decides have **no partner** in the other image (they left the view);
- matches that are not **mutual** (A's best partner is B, *and* B's best partner is A);
- matches with confidence ≤ **0.1** (LightGlue's default `filter_threshold`).

What is left are the **raw matches**. Vyas: neighbour pairs had a median of 2,047 raw
matches; the 10% weakest had fewer than 987.

### 2.7 Step e: the gates (`match_pairs` → `gate`, `planar_fraction`)

Not every pair with matches should be trusted.

**Sequential pairs** need at least **25** raw matches (`min_inliers`). Below that, the
pair is dropped. Vyas: 98 of 3,412 dropped.

**Retrieval pairs** must pass a much stricter test, because a false loop is
catastrophic: it glues two different places together and folds the whole model. Two
checks:

#### Check 1: epipolar geometry (at least 60 inliers)

If two photos really see the same 3D scene from two positions, their matches obey a
strict rule called **epipolar geometry**: a point in image A cannot appear just anywhere
in image B; it must lie on a specific line (its **epipolar line**). The 3 × 3
**fundamental matrix F** encodes all those lines for a pair.

**RANSAC** finds F despite wrong matches:

1. Pick a few matches at random, compute an F from them.
2. Count how many of *all* matches land within **2 px** (`ransac_px`) of their epipolar
   lines. Those are the **inliers**.
3. Repeat many times; keep the F with the most inliers.

(SpaceGen uses OpenCV's MAGSAC variant of RANSAC, 99.9% confidence.) A retrieval pair
needs **≥ 60 inliers** (`retrieval_min_inliers`).

#### Check 2: not "all on one plane" (at most 70% planar)

A **homography** is a simpler mapping that is exact for points on **one flat plane**
(or for a camera that only rotates). If almost all inliers fit one homography, the pair
is suspicious:

- **Repeated flat patterns** (floor tiles, window grilles, identical doors) match
  perfectly between *different* places, but only on that one plane.
- A single plane says little about depth, so the pair adds little to the solve.

So SpaceGen fits a homography to the inliers and rejects the pair if it explains more
than **70%** of them (`retrieval_max_planar_fraction`). This came from the Coorg
capture, where repeated grilles and tiles created false loops that folded the
trajectory.

#### Vyas Room examples

| Pair | Raw matches | F inliers | On one plane | Result |
| --- | --- | --- | --- | --- |
| 0 ↔ 15 | 211 | 154 | 32% | **accepted** |
| 200 ↔ 160 | 862 | 744 | 17% | **accepted** |
| 54 ↔ 73 | 2,083 | 1,860 | 73% | rejected (too planar) |
| 1 ↔ 420 | 43 | 16 | 38% | rejected (< 60 inliers) |

Of 3,001 retrieval candidates: **1,182** failed the 60-inlier check, **219** failed the
planarity check, **1,600** passed.

### 2.8 Step f: the loop check (`check_loops`)

The gates catch most false loops, but not all. The loop check uses a second, independent
witness: **the walk itself**.

1. Solve the cameras using **only sequential pairs** (`sfm/reference/`). A chain of
   neighbours drifts slowly but never jumps, so over one loop its rotation is wrong by a
   few degrees at most.
2. For each retrieval pair (i, j), compute the rotation between the two cameras in two
   ways:
   - **measured:** from their matches (essential matrix via RANSAC);
   - **expected:** from the sequential solve.
3. If they disagree by more than **10°** (`loop_max_rotation_deg`), the loop is false
   and dropped.

Special cases: if either frame did not solve in the sequential model, the pair is
dropped. If the two frames landed in *different* sequential models (the chain broke
between them), there is nothing to compare, so the pair is kept only if it is very strong
(≥ 2 × 60 = 120 matches), because such a pair is exactly what can join the pieces.

Vyas Room: 1,600 checked, **1,463 kept, 137 dropped**. The rotation disagreement was
0.15° at the 10th percentile, 0.6° at the median and 3.2° at the 90th percentile; at the
99th it was **178°**. Those last ones were look-alike places facing opposite directions:
exactly the false loops this check exists for.

Pairs going into COLMAP: (3,412 − 98) sequential + 1,463 retrieval = **4,777**.

### 2.9 Step g: the COLMAP database and two-view verification (`build_database`)

1. **Cameras.** One camera per image size (Vyas: one, 1072 × 1920), lens model
   `OPENCV`, with COLMAP's usual first guess of focal length = **1.2 × long side** =
   2,304 px, principal point at the centre, no distortion.
2. **Keypoints** are written with **+0.5 px** added: SpaceGen treats a pixel's centre as
   (0, 0), COLMAP as (0.5, 0.5).
3. **Matches** for the 4,777 pairs are written.
4. **Two-view verification** (`pycolmap.verify_matches`): COLMAP re-checks each pair
   with RANSAC (fundamental, essential and homography models), with an error limit of
   **4 px** (2 × `ransac_px`). Pairs with fewer than **25 inliers** are dropped, and only
   inlier matches are kept.

#### Estimating the focal length (`estimate_focal`)

The 1.2 × guess assumes a narrow lens. Phone main cameras are much wider. A wrong focal
length makes every relative pose wrong, so SpaceGen estimates it from the data
(Mendonça–Cipolla method):

- For each verified pair with ≥ 100 inliers, take its fundamental matrix F.
- For a trial focal length f, build the intrinsics K and compute E = Kᵀ F K. If f is
  right, E is a true **essential matrix**, whose two non-zero singular values are equal.
- Try many focal lengths (0.25× to 4× the long side, then a fine search) and keep the one
  that makes the two values most nearly equal across all pairs (median).
- If the estimate differs from the guess by more than about 15%, replace it and run
  verification again.

Vyas Room: guess **2,304 px**, estimate **1,280 px** (0.56 ×; replaced). After bundle
adjustment the final values were fx = 1,296, fy = 1,302 px: a field of view of about 45°
across and 73° top to bottom. The distortion terms came out small (k1 = 0.045,
k2 = −0.047): this phone lens is nearly ideal.

### 2.10 Step h: mapping, i.e. solving every camera at once (`run_mapper`, `_map_with_fallbacks`)

Now COLMAP solves all poses and 3D points. There are two strategies.

**Incremental mapper** (classic COLMAP): start from two well-matched images, triangulate
their points, then add images **one at a time** (each new image is placed by matching
its keypoints to already-known 3D points: **PnP**, "perspective-n-point"), triangulate
new points, and run bundle adjustment regularly. Robust, but slow on hundreds of images,
and errors early on can grow.

**Global mapper** (GLOMAP, now part of COLMAP; SpaceGen's default `mapper = "global"`):

1. **Rotation averaging:** find all camera orientations at once, so that they best agree
   with every pair's relative rotation.
2. **Global positioning:** find all camera positions and 3D points at once.
3. **Bundle adjustment** to tighten everything.

Faster and less prone to slow drift, but it trusts every pair, which is why SpaceGen
filters loop pairs so carefully before this point.

#### Fallbacks and how the "best" result is chosen

SpaceGen tries up to three attempts and stops at the first good one:

1. configured lens + configured mapper (`OPENCV` + global);
2. same lens + the other mapper (incremental);
3. `OPENCV_FISHEYE` lens + global (for ultra-wide or action cameras).

A result is **good** when at least **90%** of frames solved (`min_registered_fraction`),
the mean reprojection error is at most **1.6 px** (`max_reprojection_px`), and the
continuity check (below) finds no jumps. Otherwise the best attempt is kept, ranked by
the share of frames solved (minus penalties) and then by lower error.

**Continuity check** (`continuity`, videos only). Reprojection error cannot tell that
the cameras are in the wrong *places*. But in a video, consecutive kept frames are a
small, similar step apart. So:

- **jump:** a step between neighbours larger than **12 ×** the median step (two parts of
  the walk were joined in the wrong place);
- **isolated:** a camera whose median distance to its 6 nearest-in-time neighbours is
  more than **20 ×** the median step (its pose is arbitrary).

Each jump costs 0.02 of the score; each isolated camera costs its share. (The code
records why: a 991-frame apartment solved with 1.28 px error, yet its first 25 cameras
were scattered hundreds of units away.)

#### What happened on Vyas Room

| Attempt | Models (frames each) | Mean error | Jumps | Isolated | Verdict |
| --- | --- | --- | --- | --- | --- |
| OPENCV / global | 393 + 38 | 1.617 px | 0 | 0 | 91% solved, but error just over 1.6 → try more |
| OPENCV / incremental | 381 + 38 + 32 | 1.431 px | 0 | 0 | only 88% solved |
| OPENCV_FISHEYE / global | none | — | — | — | failed |

The first attempt won (0.91 > 0.88). Note the cost: three mapping attempts took 65 of
the 84 SfM minutes; the error limit was missed by 0.017 px.

### 2.11 Step i: undistortion (`undistort`)

Later stages (splatting) assume an ideal **pinhole** camera with no lens distortion.
COLMAP resamples every image so that straight lines are straight, and rewrites the
cameras as `PINHOLE` (just fx, fy, cx, cy). The images get slightly cropped at the
edges: Vyas 1072 × 1920 → **1050 × 1894**.

Output: `sfm/undistorted/images/` and `sfm/undistorted/sparse/`, the hand-off to the
next stages.

### 2.12 Step j: final clean-up when loading (`load_solution`)

When later stages read the solve, two more kinds of camera are left out:

- cameras that see fewer than **30** of the 3D points (the global mapper can "solve"
  an image with almost no support; once, on the "playroom" test scene, one such camera
  sat 870 units away from an 8-unit scene and made every learning rate 100 × too large);
- cameras the continuity check marks as **isolated**.

Vyas Room: none removed (the weakest camera saw 588 points, the median 1,953).
**393 cameras** go forward.

Conventions of the result: poses are **world-to-camera**; camera axes follow OpenCV
(x right, y down, z forward); units are arbitrary; the principal point is shifted by
−0.5 px back to SpaceGen's integer pixel centres.

### 2.13 The keypoint funnel: from 4,096 dots to 3D points

Follow one frame, `00200.jpg` (video frame 2,164, at 72.1 s, sharpness 536):

```text
4,096 keypoints (ALIKED, top-scored local peaks)
   │
   ├─ 16 neighbour pairs (frames 192–199 and 201–208)
   │     raw matches per pair: 656 … 2,803 (the nearer in time, the more)
   ├─ 10 look-alike pairs (frames 159–162, 180–182, 186–188)
   │     744 … 1,843 epipolar inliers each, 17–57% planar → all 10 accepted
   │
   ├─ COLMAP verification keeps only the inliers of each pair
   ├─ mapping triangulates the matches that agree across many frames
   │
   ▼
1,499 of its keypoints became 3D points (the other ~2,600 were never matched
consistently, or failed the reprojection checks during bundle adjustment)
```

Across the model: 42,239 points, each seen in **18 frames** on average (mean track
length). A long track means a point is pinned down from many directions, so it is
precise.

### 2.14 What went wrong in Vyas Room, and why: frames 0–37

The first **38 frames** (0–8.8 s) solved as a separate 38-frame model and were
**discarded**. Why?

![Frames 36–39: the camera passes through the door](img/vyas-break-frames-36-39.jpg)

- From 7.5 s to 8.8 s the camera is right up against a wooden door while a hand opens
  it (frames 26–37; see the sharpness dip in the selection figure). Then the view jumps
  to the inside of the room (frame 38, at 9.11 s), with a blown-out window in between.
- Every neighbour pair across the break was too weak. The best, 37 ↔ 38, had **24 raw
  matches: one short of the 25 required**. Pairs like 35 ↔ 38 had 14.
- The retrieval pairs that could have rescued it (DINOv2 suggested frames 418–430, the
  end of the video) had only 10–19 epipolar inliers, far below 60. All 117 retrieval
  candidates across the break failed the gate.
- The sequential reference solve broke at the same place (393 + 38), so the loop check
  could not help either.

Lessons for capture and tuning:

- When going through a door, keep the camera back from the door leaf and pan slowly so
  the before and after views share something in the frame.
- A smaller `motion_step` would not have helped much here: the problem is that the
  *frames themselves* show nothing but a blurry door, not that they are too far apart.
- Re-slicing (next section) also could not help: it only adds frames around cameras
  that solved.

### SfM settings (`[sfm]`)

| Setting | Default | What it controls | Raise it → | Lower it → |
| --- | --- | --- | --- | --- |
| `feature_long_side` | 1600 | Image size ALIKED sees | finer keypoints, slower | faster, less precise |
| `max_keypoints` | 4096 | Keypoints kept per image | more matches, slower matching | fewer matches; weak pairs break |
| `detection_threshold` | 0.005 | Minimum keypoint score | fewer points on plain walls | more weak points |
| `sequential_window` | 8 | Neighbours matched per frame | more links, slower | fewer links, more breaks |
| `retrieval_top_k` | 10 | Look-alikes tried per frame | more loop chances, slower | fewer loops |
| `retrieval_min_similarity` | 0.4 | DINOv2 similarity needed | fewer, safer candidates | more candidates |
| `retrieval_min_gap` | 12 | Minimum frame distance for a loop | only real revisits | near-neighbours count as loops |
| `retrieval_min_inliers` | 60 | Epipolar inliers for a loop | safer, fewer loops | more loops, more false ones |
| `retrieval_max_planar_fraction` | 0.7 | Max share on one plane | allows tiled/grille matches (risky) | stricter, fewer loops |
| `ransac_px` | 2.0 | Pixel tolerance in RANSAC (COLMAP uses 2×) | accepts sloppier matches | stricter |
| `min_inliers` | 25 | Matches needed to keep any pair | fewer, stronger pairs | weaker pairs kept (Vyas break was at 24) |
| `estimate_focal` | true | Estimate focal from matches | — | — |
| `loop_check` | true | Compare loops with the sequential solve | — | — |
| `loop_max_rotation_deg` | 10 | Allowed rotation disagreement | more loops, riskier | stricter |
| `camera_model` | OPENCV | Lens model | — | — |
| `mapper` | global | First mapper tried | — | — |
| `min_registered_fraction` | 0.9 | "Good" share of frames solved | more retries | fewer retries |
| `max_reprojection_px` | 1.6 | "Good" mean error | fewer retries | more retries (Vyas: 1.617 triggered two) |
| `fisheye_fallback` | true | Try a fisheye lens model last | — | — |

---

## 3. Re-slicing: extra frames where the model is weak (`reslice.py`)

This stage runs **after** the camera solve and depth, and only for videos
(`audit.reslice = true`). It did not run in the Vyas Room example (that run stopped
after MVS), so this section follows the code.

**Problem.** Ingest spaces frames by the same rule everywhere, but some stretches need
more: fast turns, frames that did not solve, places that render badly. Halving
`motion_step` for the whole video would double the solve time (Coorg: 3 hours).

**Solution: add frames only where needed.**

1. **Preview.** Train a short splat (`preview_steps` = 5,000) on the solved cameras and
   **audit** it: render it from many nearby viewpoints and flag weak **segments** (the
   stretch of video between two consecutive solved cameras): too many unmeasured or empty
   pixels, a turn over 12°, or a held-out view more than 2 dB worse than the median. At
   most 25% of segments are flagged, worst first.
2. **Choose extra frames** in each weak segment with **the same ingest rule** (sharpest
   frame per piece), but with a step of `motion_step ÷ density` = 0.035 ÷ 3 ≈ 0.012:
   three times denser. Frames already chosen are skipped. Frames within half a step of a
   **held-out** test frame are skipped too, so test views stay honest. At most 50% extra
   frames in total (`max_extra_share`).
3. **Undistort** each extra frame to the solved pinhole camera.
4. **Place it by PnP**: match it (ALIKED + LightGlue) to the two solved cameras at the
   ends of its segment. Those cameras' keypoints get 3D positions from the depth maps, so
   each match becomes a "this 3D point appears at this pixel" pair. RANSAC finds the pose
   that fits; the frame is kept only with **≥ 60 inliers** making up **≥ 35%** of the
   matches, and a position near its neighbours.
5. Give the kept frames depth maps fitted to the preview's depth.

Extra frames are used **only for training** the splat; they never change the SfM model.
They are saved in `reslice/images/` and listed in `reslice/extra.json`.

---

## 4. Running and inspecting it yourself

From `spacegen/`:

```sh
# Ingest + camera solve only
uv run spacegen run path/to/video.mp4 --out runs/my_room --until sfm

# About twice as many frames (Vyas: 803 instead of 431)
uv run spacegen run path/to/video.mp4 --out runs/my_room_dense --until sfm \
    --set ingest.motion_step=0.0175

# Ingest only, to check the frame selection quickly
uv run spacegen run path/to/video.mp4 --out runs/my_room --until ingest
```

Use a fresh `--out` folder when you change ingest settings: a finished ingest of the
same source is reused as is.

What to look at afterwards:

| File | What it tells you |
| --- | --- |
| `frames/selection.png` | motion and sharpness along the video; kept frames in red |
| `frames/frames.json` | which video frames were kept, their times and sharpness |
| `sfm/report.json` | pair counts, loop-check results, every mapping attempt, the final camera |
| `sfm/features/pairs.json` | every pair: kind, raw matches, inliers, planar share, accepted |
| `sfm/database.json` | focal length guess vs. estimate |
| `sfm/sparse/0/` | the main COLMAP model (open in the COLMAP GUI to see the cameras) |
| `log.txt` | stage timings |

---

## 5. Glossary

| Term | Meaning |
| --- | --- |
| **Bundle adjustment** | Adjusting all cameras and 3D points together to minimise reprojection error. |
| **CLAHE** | Contrast-limited adaptive histogram equalisation: local brightening of dark areas. |
| **Descriptor** | A list of numbers describing an image patch (keypoint) or a whole image (DINOv2). |
| **Epipolar line** | The line in image B where a point seen in image A must appear. |
| **Essential matrix (E)** | Like F, but for cameras with known intrinsics; gives the relative rotation and direction of travel. |
| **Extrinsics / pose** | Camera position and orientation. |
| **Fundamental matrix (F)** | 3 × 3 matrix encoding all epipolar lines between two uncalibrated images. |
| **Homography (H)** | 3 × 3 mapping that is exact for points on one plane, or a camera that only rotates. |
| **Inlier / outlier** | A match that agrees / disagrees with the fitted geometry. |
| **Intrinsics** | Focal length, principal point, lens distortion. |
| **Keypoint** | A distinctive spot in an image that can be found again in another image. |
| **Laplacian** | Filter measuring how sharply brightness changes; its variance measures sharpness. |
| **Non-maximum suppression** | Keeping only the strongest response in each small neighbourhood. |
| **Optical flow** | How far each point in an image moved between two consecutive frames. |
| **PnP** | Finding a camera's pose from known 3D points and where they appear in its image. |
| **RANSAC** | Fit a model to random small subsets, keep the one most matches agree with. |
| **Registration** | A frame "registered" = its camera pose was solved. |
| **Reprojection error** | Pixel distance between where a 3D point projects and where its keypoint actually is. |
| **Track** | All the keypoints, across frames, that belong to one 3D point. |
| **Triangulation** | Finding a 3D point where rays from two or more cameras meet. |

---

## 6. Check yourself

1. You film a room by standing still for 10 seconds, then turning quickly for 2 seconds.
   Roughly how many frames does ingest keep from each part, and why?
2. Why is a frame's motion divided by the image diagonal?
3. A piece of the video contains only blurry frames. What does ingest do?
4. Why are loop pairs checked so much more strictly than neighbour pairs?
5. A retrieval pair has 1,860 epipolar inliers but is rejected. How is that possible?
6. Why does SpaceGen estimate the focal length instead of trusting COLMAP's guess?
7. Why did Vyas Room lose its first 38 frames, and would `motion_step = 0.02` have
   fixed it?

Answers:

1. Standing: the 0.75 s timer ends each piece, so about 1.3 per second, about 13 in
   total. Turning: motion piles up fast, so pieces are 2–3 frames long and about 10–15
   frames per second are kept, about 20–30 in total.
2. So the step means "share of the picture that changed", the same at any resolution.
3. Keeps the least blurry one anyway: a piece is never skipped, because a gap could
   break the solve.
4. A false neighbour pair is rare and does little harm; a false loop glues two different
   places together and folds the whole model.
5. More than 70% of the inliers fit a single plane (54 ↔ 73: 73%), the signature of
   repeated flat patterns or a near pure rotation.
6. Phone lenses are much wider than the 1.2 × long-side guess (Vyas: 0.56 ×). A wrong
   focal length makes every relative pose wrong.
7. The frames around 8.8 s show only a blurry door, and the best pair across the break
   had 24 matches (25 needed). Denser frames of a blurry door would still be blurry
   frames of a door, so probably not; filming the doorway differently would.
