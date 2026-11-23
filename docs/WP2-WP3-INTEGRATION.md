# WP2–WP3 integration record

## Subsequent depth-fusion branch merges

After the original `r2/surface` integration recorded below, the user requested
full branch-history integration into `r2/depth-fusion`. The stereo-first branch
was fast-forwarded, then `r2/da3-benchmark` was merged in `c05d026`; their
`PLANS.md` and `STATE.md` conflicts were resolved by retaining both histories
and ordering the dated plan entries. The original WP3 commit `43108f4` was then
merged into `r2/depth-fusion`: its plan, state and `SplatConfig` conflicts were
reconciled with the newer R2 code. The `round2` preset's target-replacing planar
prior was disabled for the frozen raw-MVSA WP3 contract; depth-stage stereo
selection and other WPs were not changed. The notes below describe the earlier
selective integration on `r2/surface`, not the subsequent full branch merges.

Coorg result files and their Git history were left untouched at the user's
request. The separate `evaluation` branch was not merged into the R2 history.

## Scope

The requested implementation is on `r2/surface`, the WP3 splat-training worktree.
It adopts raw MVSAnywhere with silent stereo-first DA2-guided gap filling only for
WP3. Other work packages and the frozen preprocessing pipeline are not migrated to
the new contract by this change. The separate `evaluation` branch remains based on
`master` and is published independently; it is not merged into WP3 here.

## Source branches and integration

| Source | Pre-integration revision | Treatment |
| --- | --- | --- |
| `r2/depth-fusion` | `076f48d111e42e004fb47c909a235505e4c7781f` | Already in the ancestry of `r2/surface` through its existing merge `473cdf9`; no new merge is necessary. |
| `r2/stereo-first-exp` | `c350b93b25dc84374569298cff05a86c3beda58d` | Independent fallback and experiment code integrated selectively; the original branch and its history remain separate. |
| `r2/da3-benchmark` | `988b61611900dda684f30e0856197838518ceb28` | Selected committed benchmark code integrated under `experiments/depth_experiments/da3/`; the original branch and its history remain separate. |
| `evaluation` | Based on `dff8b0c920bcf45f1d451c923b7df51a20716476` | Coffee Room experiment code selected for WP3's experiment archive; the evaluation branch itself is committed and published separately, not merged. |

The DA3 branch contains 47 commits beyond the original `r2/surface` base, including
pipeline, navigation, viewer and dependency changes. A blanket merge would change
more than the requested WP3 scope. Selected source was therefore copied and adapted
instead. The stereo-first branch's experiment code was likewise relocated rather
than merged into its old root-level paths. `experiments/depth_experiments/provenance.json`
records the source revisions and hashes. Generated data, weights, environments,
image-only generators and Depth Pro 2 code are not included.

## Conflicts and resolution

No Git merge operation was performed for these selected imports, so there were
**no Git conflict markers or merge-conflict resolutions** in this integration.
The earlier pairwise experiments had identified documentation conflicts; they are
not represented here as conflicts that were resolved. Existing `docs/PLANS.md`
and `docs/STATE.md` entries on `r2/surface` were retained, with the new decision
and state added in their existing chronology. The separate source branches retain
their own history and documentation; a future full-history merge must reconcile
those files without dropping entries.

The DA3 worktree contained pre-existing, unstaged deletions under `experiments/da3/`.
The committed revision was read to recover the selected code; those local deletions
were not restored, committed or discarded. The evaluation worktree's `data` and
`outputs` symlinks and generated artifacts were not included in its commit.

## Validation and remaining scope

The WP3 non-CUDA tests and relocated experiment tests passed; a real 20-step GPU
smoke also completed on saved M-block data. Its raw MVSA maps had no gaps, so
fallback behavior is covered separately by CPU and saved-data checks. Full-length
GPU training, a complete multi-block merge, fresh model inference and reflection
handling remain to be verified. Repository-root Ruff reports pre-existing findings
outside the changed WP3 paths; targeted SpaceGen and experiment checks passed.
