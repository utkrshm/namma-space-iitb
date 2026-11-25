# WP4 mirror, glass and opening experiments, explained

> Historical research record. On 25-11-26 WP4's model choice was frozen on
> SILICA and comparison implementations and outputs were removed at the user's
> request. Paths below to those removed artifacts are historical references,
> not promises that the files remain available. Required baseline inputs and
> SILICA/splat outputs were retained for active and reproducible runs.

**Evidence snapshot: 24 November 2026.** This is a reading guide to the available
records, not a new experiment. WP4 concerns mirrors, glass and openings in the
reconstructed space. It overlaps with depth estimation and image rendering, but a
good-looking reflection, a correct mirror location and a safe navigation map are
three different goals. Status below distinguishes completed runs, implemented
ideas and proposals. Some older status notes were not updated after later runs;
where they conflict, the later saved outputs are identified explicitly.

## The short version

* The first reflection layer improved some mirror images, but the model could
  still put an imaginary room behind the mirror. That makes a pretty picture
  potentially misleading for navigation.
* **Carving** tries to remove that imaginary geometry and put a surface at the
  mirror. On the tested Vyas views it reduced geometry behind the mirrors, but
  surface coverage remained incomplete and plane errors persisted. A wrongly identified or
  wrongly oriented mirror can remove a real room. It remains off by default in
  the later integration A/B; detection and plane orientation remain blockers.
* The revised detector is deliberately conservative: only a confirmed mirror is
  opaque for carving; uncertain openings can remain `unknown`. On a small
  hand-labelled set it avoided wrong opaque decisions, but missed mirrors,
  especially with MVSAnywhere depth. This is not a general safety guarantee.
* Real 3DRef segmentation runs exist for EBLNet, SILICA and Mirror3D. They
  answer where pixels are, not whether a complete reconstructed room is safe.
  SILICA's training exposure to 3DRef complicates claims about unseen scenes.
* Saved GW-Depth and known-pose WP2/WP4 baseline runs on 3DRef now exist. Their
   depth results use different inputs and coverage; a later common-pixel comparison
   is possible but remains conditional on those different inputs and reference
   limitations. WP4 returned three unknown openings in that baseline.
* Replacing reflective pixels with grey or reducing their influence is **a
  proposed experiment**, not a demonstrated improvement or adopted WP4 solution.

## A few terms, without the mathematics

* **Depth** is distance from the camera to a surface. Here camera-Z means
  distance along the camera's forward axis, not necessarily the straight-line
  distance to an off-centre pixel. A mirror image may look like a distant room,
  while the physical mirror is at the wall.
* A **mask** marks which picture pixels belong to a surface. A **segmenter** is
  a model that produces such labels. It can call a mirror a window or include
  the person reflected in it.
* A **plane** is a flat surface estimate with a position, direction and bounded
  extent. A bad plane can be more dangerous than a slightly inaccurate outline.
* **SfM** reconstructs cameras and sparse matching points from many images.
  **Stereo/MVS** uses several views to estimate depth; **own MVS** is the
  project's implementation, **MVSAnywhere** or **MVSA** is another model.
  **Monocular** depth is estimated from one image. These sources have different
  strengths and can disagree around reflective surfaces.
* A **Gaussian splat** is one soft, coloured 3D blob in the scene model. Many
  overlapping splats render the image. **Seeds** are starting points for them;
  training can create, move or remove splats later.
* A **weight** says how much a cue contributes. For example, the system may
  trust a depth estimate less in an uncertain region, or combine a reflection
  more strongly near a mirror. **Kernel** can mean a small neighbourhood and
  its weighting rule; it does not name one universal mirror algorithm. Different
  kernels below do different jobs.
* A **held-out** view is reserved for checking, not training. **PSNR** is an
  image-similarity score, in decibels: higher is generally better, but it is not
  a direct measure of physical correctness. Small differences may be run noise.
* A **reference** is what a prediction is checked against, not necessarily
  perfect truth. A **checkpoint** is a model's saved trained settings.

## Chronology: from a reflection effect to cautious geometry

### 31 October–1 November: planar reflection layer and door fixes

**Ran; mirror/window reflection adopted for that historical build; floor
reflection kept off.** The starting approach, inspired by MirrorGaussian and
TR-Gaussians, identified roughly flat reflecting surfaces and rendered a
mirrored copy of the front of the room on them. An ordinary render supplied the
surface depth. Mirror/window candidates came from Mask2Former labels, with a
plane fitted around a region and merged across views. The original design also
filtered seeds and depth targets behind presumed opaque surfaces; a window was
not opaque because a real scene can be visible through it. Curved surfaces and
moving people seen only in the reflection were not fully handled.

The 10,000-step Vyas-room comparisons in [the plan](../PLANS.md) included:

| Named arm | Held-out PSNR | What the record says |
| --- | ---: | --- |
| `needle` baseline | 23.32 | Previous settings. |
| `fix1`, everything including floor reflection | 22.89 | Shoes and chair legs smeared; fewer splats below the floor. |
| `norefl`, door fixes without reflections | 23.44 | Door fixes only. |
| `door2`, plus near metric depth | 23.64 | Better near-door depth; not a mirror-only change. |
| `mirrors`, plus mirror/window reflections | 23.31 | Two mirror views gained 0.9–1.8 dB; another lost 2 dB. |
| `hard`, plus hard-view sampling | 23.14 | The rarely seen door returned, still patchy; not a reflection-only comparison. |

The `mirrors` arm was 0.33 dB below its immediate `door2` parent overall, even
though selected mirror frames improved. Later 30,000-step historical builds and
their metrics are in [STATE](../STATE.md); their different captures and training
settings should not be pooled with this table. Extra reflection renders cost
time; an isolated render was recorded as 0.063 seconds plain, 0.15 with the
floor reflector and 0.21 with five planes. Some training timing was affected by
another GPU job.

**Weighting and kernels in this layer.** Each splat has a learned reflection
strength, reduced smoothly as it moves away from the candidate plane and
limited to its bounds. This smooth distance gate is a bell-shaped weighting
kernel: it keeps nearby surface splats influential rather than applying the
reflection equally throughout the room. A further angle-dependent reflection
weight, called Fresnel in the code, varies with viewing direction; `f0` is its
starting strength when looking straight at the surface. The reflected scene is
rendered at half resolution, a speed/softness tradeoff, not evidence of a
separately tested menu of kernel shapes. See
[`reflect.py`](../../spacegen/src/spacegen/splat/reflect.py).

### 3–4 November: protecting rooms and correcting reflection alignment

**Implemented and CPU-tested in the historical record; GPU verification was
then pending.** The seed/depth filter was restricted to lines of sight that
actually cross a bounded mirror, rather than everything behind an infinite
wall plane. A far-side real room must not be deleted just because it lies on
the other side of the same mathematical plane. A separate fix placed the
half-resolution reflection on an exact-size canvas, avoiding a one-pixel shift
for odd-sized images. These fixes address implementation errors, not proof
that the detector always finds the right plane.

**Glossy-floor overview alternative, tested 4 November.** In overhead views,
dropping geometry below the estimated floor made the semi-transparent floor look
like a hole. An alternative dropped that below-floor geometry and made the
floor's own nearby splats opaque. It still looked dark from the tested overview
angle in both Vyas and M-block: the floor splats alone did not cover enough of
the floor. The adopted display workaround kept the below-floor geometry instead,
so reflected ceiling or wood could show through. This made the overview read
better, but did not make the floor physically correct and could also retain a
real lower level. It was a display cutaway test, not a new carving or training
result. See the 4 November 04:52 entry in [PLANS](../PLANS.md).

### 11 November: carving the imaginary room

**Real training A/Bs ran; carving remained opt-in.** Review sheets showed
that the reflection layer was often too weak to take over: the model instead
learned a second room behind the mirror. The initial reflection settings were
low (`f0` 0.1 and a low initial per-splat strength). Merely filtering the
initial points did not suffice because training could regrow splats there.

The new **MirrorGaussian-inspired carving pipeline**: identify a confirmed
opaque mirror, find splats seen through its bounded rectangle from training
cameras, make those splats eligible for relocation during refinement, remove
remaining virtual splats at the end, seed a thin mirror surface, and render
the front room as a reflection. Initial mirror `f0` was raised to 0.8. The
physical `scene.ply` and viewer-friendly `scene_viewer.ply` have different
purposes: the latter bakes mirrored copies for ordinary viewers and marks them
`virtual` so geometry consumers can exclude them. A person visible only in a
mirror is a known hard case for a reflection made from the real front room.

The first protection rule failed: a door-mirror plane put 135 of 344 cameras
on its far side, and a broad camera-view test incorrectly protected virtual
geometry behind other mirrors. The **fixed-protection** version checks each
plane separately and uses rendered depth to decide whether a far-side camera
actually sees a real splat. It samples up to 48 far-side cameras per plane at
low resolution; this is still an approximation. See
[`carve.py`](../../spacegen/src/spacegen/splat/carve.py).

Vyas-room, 10,000 steps, same cameras and held-out views; historical mean
run noise was about ±0.1 dB, and individual frames varied much more:

| Arm | PSNR | Mirror pixels at surface / behind it |
| --- | ---: | --- |
| Current default | 22.87 | 33% / 56% |
| Carving, first version | 22.95 | 46% / 44% |
| Carving, fixed protection | 22.82 | Wardrobe 68% / 0%; dressing 80% / 0% |
| MVSAnywhere + fixed carving | 23.16 | Dressing 76% / 0%; wardrobe 33% / 1% |
| Carving + floor reflector | 22.52 | Floor smeared; keep floor option off. |

The separate mirror percentages are not the same aggregate as the default row.
Fixed protection reduced the recorded behind-mirror shares to zero in those
measurements, but only 68% and 80% of the respective mirror pixels were at the
surface; the MVSA wardrobe figure was 33%. These are incomplete coverage, not
proof that all mirror pixels or plane directions were correct.
The MVSAnywhere arm changes depth as well as carving. A higher image score does
not prove better mirror geometry. The **viewer bake** was also fixed: reflection
strength must not be applied twice, and overlapping surface splats must be
adjusted as a stack. Its neighbour falloff is another local weighting kernel,
used to estimate overlap for export; it is not a new detector or a kernel A/B.

**Failure on New Home:** carving cost 0.40 dB; MVSAnywhere plus carving cost
1.44 dB and smeared rooms. A proposed mirror merged with open archways, dropped
about 21,000 seeds and carved a real next room. A guard requiring a confirmed
mirror was added. In Vyas a window also scored like a mirror because its
monocular-fitted plane was 57 degrees off the wall. A different depth source
joined it to the window plane. These failures explain why a conservative
`unknown` is preferable to a confident destructive mistake.

Related options actually compared at this time: **bilateral colour grid** lost
3.9 / 2.3 dB on Vyas / M-block and washed out images; kept off. **Free-space
transient check** was −0.04 dB on Vyas, not run on M-block; essentially neutral
for that score. **Plane prior** was +0.11 / −0.16 dB and was judged primarily
on geometry. These are not separate mirror-detector victories. See the
11 November entry in [PLANS](../PLANS.md).

### 12 November: geometry-first WP4 detector

**Implemented and evaluated on labelled captures; not a finished general
opening detector.** The segmenter proposes candidates, rather than making the
final decision. `reflectors.decide` can output `mirror`, `glass`, `doorway` or
`unknown`. Only a confirmed mirror is opaque for WP4 carving. Glass and mirrors
may still be obstacles for navigation; non-opaque here does **not** mean glass
is walkable.

Named checks and why they were introduced:

1. **Mirror symmetry / shifted control.** Reflect points that appear behind a
   candidate plane and ask whether they line up with real points in front.
   Open rooms can look similar on both sides by coincidence, so compare with the
   reflected point cloud deliberately shifted in either direction along the
   plane's outward direction, not by shifting the candidate plane itself,
   preserving the floor and walls as a doorway can. Only sufficiently far-behind
   points are used, and front points come from SfM rather than depth seeds: a
   window previously matched its own surface. The score is a test, not certainty.
2. **Doorway veto.** A camera path crossing inside the opening, or enough
   behind-plane points actually observed from its far side, can veto a mirror.
   Otherwise a doorway can look artificially symmetric.
3. **Glass rule.** Without a mirror image, a suitable raised lower edge can
   support `glass`; otherwise abstain. Full-height glass doors can be difficult.
4. **Single-source ring fit and splitting.** Fit the surrounding wall using one
   depth source at a time, orient the plane toward the camera, avoid regions
   touching image borders, and split regions with enough wall between them.
   This addresses unstable fits and mirrors joined to archways.
5. **C1 plane search.** Search modest changes in plane direction and position;
   require enough behind-plane points, agreement at two matching distances and
   an additional label/original-plane check. Search alone gave high scores to
   floor-to-ceiling glass doors. **C3 was not used**: the segmenter can label
   the reflected photographer as a mirror.
6. **Deterministic merge and layer selection.** Decide labels before applying
   the four-plane reflection-layer limit; retain confirmed mirrors, exclude
   doorways from reflection rendering but retain them for navigation.
   `reflectors.json` version 4 remains readable alongside older versions.

The numeric thresholds, including camera-height-relative distances, are in the
12 November entry of [PLANS](../PLANS.md) and in
[`reflectors.py`](../../spacegen/src/spacegen/reflectors.py). A camera height is
an estimated scene-scale unit, not automatically a measured metre. The old floor
estimate sometimes chose a bed top, altering this unit and the decisions.

**Hand-labelled result, not a large benchmark.** The recorded evaluation on
Vyas, New Home, M-block and Coorg found zero wrong opaque planes under the
documented tested conditions. Own MVS confirmed **4 of 5** labelled mirrors:
Vyas 2/2, M-block 1/1, New Home 1/2. MVSAnywhere confirmed **0 of 5** with
estimated height and **1 of 5** after height correction; it produced few
behind-mirror points for this particular symmetry test. One New Home doorway
was found; most archways were not even proposed by the segmenter. Corrected
height also changed a Vyas fragment to glass. The record's summary describes
both depth sources and height settings, but the saved
[detection table](../../outputs/spacegen/r2/wp4/detection_table.txt) lists only
`coorg.json` for Coorg; do not infer separate Coorg MVSA or corrected-height
files from the summary alone. The table's candidate counts, labels and images
are available in [`outputs/spacegen/r2/wp4/`](../../outputs/spacegen/r2/wp4/).
Zero wrong opaque *among evaluated labelled cases* does not imply full recall,
correct boundaries, correct orientation, or zero mistakes in new buildings.
Opening proposals from SfM rays on wall planes, called **B2**, were not started.

### 13 November: integration A/B and the current carving warning

**Ran on Vyas and M-block; later integration record says defaults unchanged.**
The [integration plan](/home/utkarsh/r2-wt/integ/docs/PLANS.md) reports
10,000-step runs with the same held-out views and a corrected floor frame.
Repeat noise was ±0.1 dB on Vyas and up to ±0.35 dB on M-block. Selected rows:

| Capture | Arm | PSNR | Depth error | Wall unevenness | Holes in stepped views |
| --- | --- | ---: | ---: | ---: | ---: |
| Vyas | Fused MVSA | 23.27 | 1.15% | 0.94% | 0.7% |
| Vyas | + carving | 22.88 | 1.15% | 0.95% | 0.7% |
| M-block | Fused MVSA | 21.85 | 1.42% | 0.79% | 5.7% |
| M-block | + carving | 21.77 | 1.41% | 0.88% | 5.5% |

Depth error here is relative to available SfM points; wall unevenness is a
per-view measurement, not a full 3D wall truth. Mirror reference planes were
rebuilt for the scoreboard; 0–2.4% of Vyas mirror pixels showed a room behind
the glass across arms. The detector still split a dressing mirror into three
planes, one confirmed at the wrong orientation. Thus 0 wrong opaque labels in
the earlier small detection table did not ensure a correct plane. The record
specifically says **carving stays off by default**, costing about 0.4 dB on
Vyas. These rows are not directly comparable to the 11 November table: the
prior, floor frame, detector and reference changed. Scoreboards are recorded
under `outputs/spacegen/r2/ab1/<run>/scoreboard.md` in the integration work.

## Depth choices and the other meanings of weighting and kernel

WP4 depends on depth to fit wall planes and find apparent reflected geometry.
The 12 November WP2 fusion experiment smoothed a monocular guide against stereo,
excluded stereo at depth boundaries, used raw stereo mainly where image texture
supported it and kept a surface-direction cue over stereo pixels. A **Gaussian
window** gave nearby samples more influence; a **box window** weighted its
neighbourhood more uniformly. Box windows left 1.7–1.9 degrees of direction
spread on blank walls; another guide-fitting alternative raised own-MVS blank-wall
disagreement from 1.4% to 2.3% on 50 Vyas images. These are depth-fusion
comparisons, not reflection-kernel comparisons. The fusion reduced large
direction spikes in CPU checks, but some blank-wall cross-frame disagreement
became worse. See the WP2 entry in the [integration plan](/home/utkarsh/r2-wt/integ/docs/PLANS.md).

The later depth worktree makes a different WP3 training handoff decision:
**raw MVSAnywhere wherever valid, with a stereo-first/monocular-guided fallback
only for missing pixels**, with fallback reported. In Coffee Room, on 27
reference-supported frames, median frame-average relative errors were 1.78%
raw MVSA, 1.87% MVSA mono-first and 1.83% MVSA stereo-first. This is a
single-scene, reference-calibrated, transductive experiment with different
calibration details, not a WP4 mirror ranking. Own-MVS sparse-only errors and
dense errors are not directly comparable. DA3 had a different input and pose
alignment protocol. The historical MVSA checkpoint identity also has a caveat.
See [depth experiments](/home/utkarsh/r2-wt/depth/docs/DEPTH_EXPERIMENTS-R2.md).
The depth decision does not resolve WP4's mirror ambiguity; indeed the WP4
symmetry test found far fewer mirrors with MVSA than with own MVS.

Other kernels mentioned in project history are easily confused with these:
the exposure-neighbour kernel chooses colour corrections from nearby camera
views; the 3-by-3 transient-mask neighbourhood removes small isolated flags.
Neither is a tested grey-mirror mask or a WP4 carving kernel.

## 24 November: specialist model research and real 3DRef runs

### What dataset and scores mean

The 3DRef `seq1` inventory has 543 images and 541 matching reference-depth
files. Its mirror and glass test intersections contain 57 and 77 frames,
respectively. Labels and depth are rendered from a labelled mesh; they may
share errors and are not independent physical measurements. Reference depth
is 500-by-500 camera-Z in millimetres, with zero invalid; masks and rectified
RGB in these paired runs are 1,000-by-1,000. Image-to-mask/depth registration,
resampling and surface accuracy need inspection. Nearby video frames are
correlated. These counts are frames, not independent mirrors or buildings.

**IoU** is the overlap of predicted and labelled regions divided by their
combined area; higher is better. **Precision** is the share of predicted
positive pixels that match the label; **recall** is the share of labelled
positive pixels found. **Dice/F1** is another overlap score, also higher is
better. **Pooled** scores count all pixels together, so large surfaces and
large frames count more; they are not the average frame score. Every frame in
the paired sets has a positive label; these scores do not measure false alarms
on entirely negative images. Different class labels are not interchangeable.

### EBLNet: two external segmentation checkpoints

**Real GPU inference and independent rescoring completed.** The official GDD
checkpoint was trained for glass; MSD was trained for mirrors. No 3DRef-trained
EBLNet weights or fine-tuning were used. The GDD input was 416 pixels square;
the corrected MSD input was 384. An earlier MSD 416 run is preserved as a
nonstandard diagnostic, not the corrected result. On all available labelled
test pairs across sequences:

| Model / reference | Frames | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| GDD / glass | 784 | 0.440 | 0.485 | 0.825 |
| GDD / mirror | 98 | 0.424 | 0.503 | 0.729 |
| MSD / mirror | 98 | 0.366 | 0.624 | 0.470 |
| GDD / all reflective | 949 | 0.429 | 0.499 | 0.752 |

Only the two 98-frame mirror rows are directly paired here. GDD found more
labelled area, while MSD's predicted area was more precise on those frames.
GDD on mirrors or all reflective surfaces is a **transfer** test: it does not
separately classify these materials. Counts, provenance and selected strong,
weak and differing examples were recorded in the now-removed comparison outputs.
The three pictures were deliberately selected, not random examples. EBLNet
does not predict depth.

### Same seq1 frames: SILICA, EBLNet and Mirror3D

**Real inference and mask scoring completed.** This table uses the same 57
mirror frames for all four mirror rows and the same 77 glass frames for the
two glass rows. Values are pooled; higher overlap is better, but the training
and intended classes differ.

| Reference / model | Frames | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Mirror / EBLNet GDD, glass-trained | 57 | 0.417 | 0.539 | 0.647 |
| Mirror / EBLNet MSD, mirror-trained | 57 | 0.331 | 0.667 | 0.396 |
| Mirror / SILICA, glass model | 57 | 0.289 | 0.874 | 0.301 |
| Mirror / Mirror3D, Matterport RGB normal-only | 57 | 0.145 | 0.542 | 0.166 |
| Glass / SILICA | 77 | 0.896 | 0.937 | 0.953 |
| Glass / EBLNet GDD | 77 | 0.569 | 0.611 | 0.891 |

SILICA on the mirror label is a class-transfer diagnostic, not a dedicated
mirror output. Its paper says part of 3DRef was used for glass segmentation
training; exact scene and frame exposure for this checkpoint is unresolved.
Thus its high seq1 glass overlap cannot establish unseen-scene generalization
or a level-training-data contest. Its output called `depth_np` is relative
disparity, not metres; no physical-depth score was established. Its sampled
predictions depend on the cohort order even with the recorded seed. See
[SILICA instructions](../../experiments/mirror-seg-n-depth/silica/README.md)
and the historical comparison metrics, removed during cleanup.

Mirror3D used an official RGB normal-only Matterport checkpoint and produced
no depth output in this configuration. Seven of 57 frames had no detected
instances. A prior one-frame smoke test used a distorted resize and is not an
accuracy test. The proper cohort run used the upstream resize and instance-mask
settings; alignment has not been visually validated. The comparison code and
metrics were removed during cleanup.

### GW-Depth: saved glass-depth run, with important caveats

The earlier EBLNet-only report says this method had no accessible checkpoint or
inference. That description conflicts with the current saved artifacts; the
sequence and timing of those records have not been independently established.
The then-saved inference record documented
an official-checkpoint path, hash, upstream revision, RGB-only inference and
77 output frames and all 77 scored on labelled glass, with 4,300,240 valid paired pixels.
No evaluated reference depth was input to inference or used to fit predictions.

The independently reviewed pooled mean absolute error is **0.598 m**, root-mean-square error
**1.051 m**, mean absolute relative error **20.4%**, and delta1 **69.7%**
(the share where predicted depth is strictly between 0.8 and 1.25 times the
reference depth; this is not symmetric ±25%). All 4,300,240 eligible reference
pixels had valid predictions. Giving each frame equal weight instead yields
mean absolute error **1.098 m**, rather than the pixel-pooled 0.598 m. The
reviewed metrics also separated depths above 10 m; comparison artifacts have
since been removed. These are not a settled
model ranking: the reference is mesh-derived, pixel registration is approximate,
the model's metre-trained output is *assumed* to use comparable camera-Z on
this transfer but not independently verified, and the reference mask is used
to choose glass pixels. Checkpoint loading reports missing and unexpected
parameters described by the adapter as unused branches; that compatibility
was checked against the current forward path, but the mismatch remains relevant
to reproducibility. The baseline below is not scored on identical prediction
support. Do not
compare these numbers with Coffee Room or image PSNR.

### WP2/WP4 known-pose baseline on 3DRef

**Completed historical pipeline run and scores; not splat training.** An earlier
feasibility note said no baseline was available, but the retained
[pipeline log](../../outputs/openings/wp-baseline/pipeline.log) and outputs
record a completed run. It used 3DRef-provided camera poses and scale, with
triangulated feature tracks, rather than reconstructing cameras independently
from scratch. The run used 459 cameras and 20,354 tracks, raw MVSAnywhere and
the project's stereo-first fallback for missing depth, followed by WP4
reflector discovery. It is not an end-to-end smartphone reconstruction or a
training run. The camera poses and mesh-derived reference may share dataset
provenance, so this is not fully independent geometry validation. Reference
masks and depths were used for evaluation, not fed as inference inputs.

The recorded depth evaluation, removed during comparison cleanup,
uses class-labelled surface pixels and a mesh-raycast reference, no test-time
fit, and approximate resizing of 250-pixel predictions to the 500-pixel depth
grid. Pooled results:

| Reference | Frames with prediction / eligible frames | Eligible pixels with valid prediction | Mean absolute error | Mean relative error | Delta1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Glass | 71 / 77 | 96.1% | 1.656 m | 76.4% | 68.5% |
| Mirror | 39 / 57 | 59.5% | 0.968 m | 63.7% | 47.0% |

The raw MVSA and fallback rows are identical on these scored pixels; this does
not establish that the fallback is ineffective everywhere. The
[fallback validation](../../outputs/openings/wp-baseline/depth/fallback/validation.json)
records fallback pixels in seven of 459 frames and confirms valid raw pixels
were preserved. Missing frames count against the coverage denominator, not as
zero error. The GW-Depth glass score above covers 77/77 frames and uses a
different prediction resize and RGB-only input, whereas this baseline uses
multiple views and supplied poses. No common-pixel paired comparison or equal
input claim is warranted.

WP4 segmented 311 frames and reported 40 glass/mirror regions, which merged
into **three `unknown`, non-opaque openings**; no floor plane was found. This
is an abstention outcome, not a segmentation IoU or proof that no mirrors are
present. Without a labelled opening-by-opening evaluation, the outcome cannot
establish detector accuracy. The comparison-only reflector outputs and baseline
scripts were removed during cleanup; required baseline inputs were retained.

### Considered but not demonstrated as a complete comparison

* **MonoGlass3D:** glass masks and plane parameters were shortlisted; the
  available report says official weights were not obtained and runtime
  dependencies were missing. No saved run established here.
* **SATNet**, **GlassSemNet**, **GDNet** and an **RGB-D glass detector** were
  research candidates, not documented completed local comparisons. They
  differ in intended class, required depth input and checkpoint provenance.
* **Depth Anything V2 plus a separate mask and plane fit** was a proposed
  control. Combining a segmentation-only model with another depth method is
  a new composite pipeline, not a native output of the segmenter.
* **Mirage 18k** was identified as a potentially useful marker-based glass
  depth reference; no completed local head-to-head on it is established in these
  records. The comparison research shortlist was removed during cleanup.

## Proposed next experiment: grey masking or reduced weighting

**Proposal only: no completed run, result, default change or chosen winner is
claimed.** One could replace suspected mirror/glass pixels in training images
with neutral grey, ignore their image-matching contribution, or reduce that
contribution smoothly near uncertain boundaries. These are distinct arms:
painting grey changes the input appearance; ignoring a pixel removes its
training signal; soft weighting preserves some signal. A feathered boundary
could avoid a hard visible edge but may also leak reflection into the model.

Potential benefit: stop the trainer learning an imaginary reflected room or
fitting unstable reflections as physical geometry. Costs: lose useful visual
detail, real objects visible through glass, mirror-only content such as the
photographer, and potentially weaken camera/depth evidence or create grey
patches and holes. A false-positive mask can hide a real wall, doorway or room;
a false-negative leaves reflection artifacts. Glass must not automatically be
treated as opaque. Masking inputs for camera/depth estimation is a different
and riskier intervention than masking only the splat's image loss; state exactly
which stage receives it. A grey appearance is not a physical surface estimate.

A fair future test would freeze cameras, train/held-out split, depth, steps and
all other settings; compare unmasked, hard ignore, grey replacement and soft
weights with identical candidate masks, both with and without carving where
safe. Check false positives and boundaries by eye; measure surface position,
real-room preservation, off-path views and image scores separately. Include
negative examples, missed surfaces, coverage and independent scenes. No such
test is evidenced here.

## How to interpret the evidence and what remains open

1. Image quality is not physical geometry: a virtual room may improve a mirror
   image while breaking a mesh. Conversely carving can improve physical depth
   but lower PSNR or lose the filmer's reflection.
2. The detection table, splat A/B, 3DRef mask tests, GW-Depth score and Coffee
   Room depth results use different data, targets, models and aggregation. Do
   not compare their numbers as one leaderboard. Even same-frame mask scores
   do not compare models with equal training exposure or the same intended class.
3. `unknown` avoids an unsafe opaque decision, but misses a real mirror and
   does not itself provide a correct surface or navigation map. A correct label
   with a tilted or oversized plane can still delete useful content.
4. A sound future depth comparison needs identical valid pixels as well as each
   method's coverage, surface-only and end-to-end results, proper image/depth
   alignment, independently available calibration and explicit missing outputs.
   Fitting the evaluated reference surface itself is an optimistic diagnostic,
   not deployable accuracy. Segmentation comparisons need verified negative
   frames and boundary checks.
5. Some reports say SILICA, Mirror3D, GW-Depth or the WP2/WP4 baseline did not
   run, while saved artifacts document runs. Treat those status statements as
   incomplete; do not infer GW-Depth chronology from the conflicting records.
   No new model was run for this document.

## Source map

* Historical decisions, dated results and failures: [openings PLANS](../PLANS.md),
  [openings STATE](../STATE.md), and the later
  [integration PLANS](/home/utkarsh/r2-wt/integ/docs/PLANS.md).
* Implementation: [`reflectors.py`](../../spacegen/src/spacegen/reflectors.py),
  [`carve.py`](../../spacegen/src/spacegen/splat/carve.py),
  [`reflect.py`](../../spacegen/src/spacegen/splat/reflect.py).
* Detector labels, images and per-candidate results:
  [`outputs/spacegen/r2/wp4/`](../../outputs/spacegen/r2/wp4/).
* Retained SILICA and splat work:
  [`experiments/mirror-seg-n-depth/`](../../experiments/mirror-seg-n-depth/) and
  [`outputs/openings/`](../../outputs/openings/).
* Depth decisions and limitations:
  [DEPTH_EXPERIMENTS-R2](/home/utkarsh/r2-wt/depth/docs/DEPTH_EXPERIMENTS-R2.md).
  Paths under `outputs` or external worktrees depend on the local machine and
  may be unavailable if datasets or linked output directories are moved.
