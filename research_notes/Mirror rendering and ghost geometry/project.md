# Mirror rendering and ghost geometry: project implementation

## What is enabled, and how do integ and prod compare?

### Takeaway
Both inspected snapshots enable planar reflections and glass/mirror detection by default, but disable floor reflection and continuous carving. An initial opaque-plane seed filter still runs when detected reflectors exist; it is not the same as preventing ghosts from regrowing during training.

### Cited Findings
- Integration worktree is `r2/integ` at `3aecdf6`; prod is detached at `88d6ac1` (observed with `git status`, `git log`, `git worktree list`). Their core `reflect.py`, `carve.py`, `train.py`, and `splat_stage.py` have no differences in `git diff --stat 88d6ac1..3aecdf6 -- spacegen`; config defaults match. [integ config](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/config.py#L249-L266); [prod config](file:///home/utkarsh/r2-wt/prod/spacegen/src/spacegen/config.py#L263-L280).
- `reflections=true`, `glass_reflectors=true`, `floor_reflector=false`, `carve_reflections=false`; optional carving sets 3,000 seeds per plane and initial mirror f0 0.8. The generated TOML does not list carving, so consult Python config rather than assuming omission means enabled. [config](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/config.py#L249-L266); [TOML](file:///home/utkarsh/r2-wt/integ/spacegen/configs/default.toml#L109-L114).
- If reflection detection runs and returns planes, points with at least half their recorded observations passing through a bounded opaque reflector are removed before training; points without observations are retained. [splat stage](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat_stage.py#L108-L156).
- Continuous carving and construction of a `Carver` require `config.carve_reflections` and reflectors; mirror surface seeds are additionally conditional on a fresh model. [train](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/train.py#L798-L819).

### Inferences
- Default models can still develop reflected-room geometry during densification despite the seed filter; the project explicitly documented that failure. [historical finding](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L390-L396).

### Gaps
- No tests or new reconstruction runs were performed for this research; defaults are configuration-level, and a particular run can override them.

## How are reflections rendered and ghost geometry prevented?

### Takeaway
The native renderer composites reflected copies of real front-side Gaussians over the ordinary surface using learned, plane-gated strength and Fresnel response. Optional carving is deliberately conservative about real rooms observed from the far side.

### Cited Findings
- The main pass renders RGB, expected depth, and Gaussian reflection-strength maps; near-plane strength is sigmoid(logit) times a distance Gaussian and finite-bounds gate. For visible planes, a mirrored-scene pass uses front-side Gaussians, mirrored positions and orientations, and SH colour evaluated from the mirrored camera; reflection is rendered at half resolution, bilinearly enlarged, multiplied by strength and Schlick Fresnel, and added to RGB. Depth remains the main-pass depth. [renderer](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/reflect.py#L1-L29); [implementation](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/reflect.py#L224-L336).
- Detection classifies openings mirror/glass/doorway/unknown, abstains when uncertain, uses a doorway veto, and retains all confirmed mirrors while excluding doorways from the rendering layer. Mirror search and thresholds are specified in the source and recorded experiment. [detector constants](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/reflectors.py#L82-L135); [decision](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L149-L176).
- Optional carving identifies points behind an opaque plane whose camera ray intersects the bounded rectangle, then preserves candidates visible from a far-side camera based on per-plane rendered depth. It tests up to 48 far-side cameras per plane at 160-pixel long side, with 10% depth slack. During refinement it kills virtual opacity for relocation using up to 16 sampled training eyes; remaining candidates are removed at training end. [plane crossing](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/reflect.py#L118-L138); [carver](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L39-L48); [visibility and kill](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L124-L182); [training hook](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/train.py#L1003-L1004); [final removal](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/train.py#L1060-L1065).
- Optional mirror surfaces are thin, dark flat Gaussians on bounded opaque planes, initial opacity 0.9 and own-plane reflection logit +2. Confirmed opaque mirrors alone receive high initial f0. [surface](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L39-L42); [construction](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L59-L121).

### Inferences
- Plane classification and placement are safety-critical for scene fidelity: a mistaken opaque plane can delete genuine scene geometry; far-side visibility helps but cannot guarantee correct classification. [reported failure](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L454-L461).

### Gaps
- The detection study reports corpus-specific results rather than a universal false-positive or recall guarantee.

## What does viewer baking do, and what are its limitations?

### Takeaway
With carving enabled and a reflector model present, training writes a separate standard-viewer PLY with bounded opaque mirror reflections represented by marked virtual Gaussian copies. This approximation is not equivalent to the native reflection renderer.

### Cited Findings
- Final `scene.ply` retains native model; `scene_viewer.ply` is written only when a carver exists, using every fourth training eye. [training output](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/train.py#L1060-L1071).
- Bake mirrors front-side Gaussians only for bounded opaque planes and keeps copies visible through a mirror rectangle from selected eyes; copies get `virtual=1`, originals `virtual=0`. It strips the native reflection layer, copies only base colour and zeros higher-order SH; f0 is applied once via adjusted surface transmittance and grazing-angle Fresnel is omitted. [bake](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L278-L345).
- The surface adjustment accounts for overlapping Gaussian stacks using estimated neighbourhood transmittance rather than independently scaling alpha. [implementation](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L233-L275).
- Geometry consumers must explicitly drop the `virtual` copies; standard viewers ignore the custom native reflection properties. [contract](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L18-L23); [viewer caveat](file:///home/utkarsh/r2-wt/integ/docs/STATE.md#L114-L117).

### Inferences
- Because the baked model uses fixed copied geometry, limited sampled-eye visibility, no view-dependent SH, and no Fresnel rise, off-path appearance and specular fidelity can diverge from native rendering. [bake](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/splat/carve.py#L278-L320).

### Gaps
- No independent viewer integration test or geometry-consumer audit was performed; the existence of a virtual flag alone does not establish that every downstream tool honors it.

## What measurements and caveats are documented?

### Takeaway
Historical experiments show meaningful improvements in mirror depth for one capture but measurable image-quality costs and detector failures; a later reference revision changed the interpretation of the behind-glass metric. These results should not be presented as a fresh benchmark or as evidence carving is the default.

### Cited Findings
- A 10k-step vyas-room A/B reported baseline 22.87 dB and 33% mirror pixels at the plane / 56% behind; fixed carving 22.82 dB with wardrobe 68% / 0% and dressing 80% / 0%; MVSAnywhere + fixed carving 23.16 dB, dressing 76% / 0%, wardrobe 33% / 1%. Floor carving scored 22.52 dB and smeared the floor. The record estimates mean run-to-run noise ~±0.1 dB and single-frame noise ±2 dB. [A/B table](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L419-L438).
- On four captures, the WP4 detection record says zero wrong opaque planes across tested depth sources and camera-height conditions, but own MVS confirmed only 4/5 hand-labeled mirrors; MVSAnywhere confirmed 0/5 at estimated height and 1/5 at corrected height. The record explains weak MVSAnywhere depth behind mirrors and insufficient segmentation of archways. [study](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L170-L189).
- Later hand-label-based vyas reference reports 0–2.4% behind in every tested arm, dressing-mirror split into three planes with one wrongly oriented, and carving costs ~0.4 dB; carving stays disabled. This later reference and the earlier table are distinct evaluations, not directly interchangeable. [revised reference](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L304-L308).
- The historical 30k `vyas_room_v4` run records 22.35 dB vs 22.30 prior, with selected mirror frames +1.6–1.8 dB; that combined pipeline change predates the later carving work, so this is not an isolated carving effect. [state](file:///home/utkarsh/r2-wt/integ/docs/STATE.md#L70-L89).
- Mirror-report's `on_mirror` is the share of mirror pixels with rendered depth within 5% of ray-plane depth, evaluated on held-out views where the mirror occupies at least 2% of image; its `behind` is a Gaussian count, not the percentage in the cited historical table. [metric definition](file:///home/utkarsh/r2-wt/integ/spacegen/scripts/mirror_report.py#L1-L15).
- Native reflections require an extra render per visible plane and have caused GPU memory pressure; project reports floor rendering cost 0.15 s versus 0.063 s and 1.2 dB quality loss on a separate vyas experiment. Mirror-only content such as the photographer cannot be reconstructed from real front geometry alone. [memory](file:///home/utkarsh/r2-wt/integ/docs/STATE.md#L109-L112); [floor](file:///home/utkarsh/r2-wt/integ/spacegen/src/spacegen/config.py#L255-L258); [mirror-only content](file:///home/utkarsh/r2-wt/integ/docs/PLANS.md#L415-L418).

### Inferences
- Quality and geometry must be measured together and against a fixed, checked reference; depth-at-plane alone cannot establish visual realism or geometry correctness everywhere.

### Gaps
- No new measurements, tests, visual verification, or artifact inspection were performed; cited numbers are project-reported historical results and may use differing references and configurations.
