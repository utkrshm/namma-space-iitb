# Reconstruction (Round 1)

Preserved documentation for the existing visually coherent reconstruction pipeline and its experiments. The Round 1 submission is on branch `r1-submission` (commit `5814b19`); this checkout also contains other experiments and follow-up records.

Read [current state](../STATE.md) and [Round 2 plans](../PLANS.md) first. Open only the historical guide relevant to the task:

| Need | Document |
| --- | --- |
| Submitted Round 1 pipeline and module contracts | [Architecture](ARCHITECTURE.md) |
| Video ingestion, selection and provenance | [Preprocessing](PREPROCESSING.md) |
| Preprocessing visual review and regressions | [Preprocessing review](PREPROCESSING_REVIEW.md) |
| VGGT, section alignment and floor alignment | [Reconstruction](RECONSTRUCTION.md) |
| Loop closure experiments | [Loop closure](LOOP_CLOSURE.md) |
| Full-resolution camera reconstruction | [Dense SfM](SFM.md) |
| Gaussian training, export, rendering and viewers | [Splatting](SPLATTING.md) |
| Deferred multi-view refinement experiments | [Refinement](REFINEMENT.md) |
| Historical decisions | [Plans](PLANS.md) |
| Historical runs, checks and limitations | [State](STATE.md) |

The archived state combines multiple branches and historical environments. Its process status, hardware observations and verification reports are historical. Read its [source availability boundary](STATE.md#historical-experiment-preservation) before reusing commands: some documented follow-up implementations were deliberately excluded from the committed repository.

Commands and code/configuration paths in these guides are relative to the repository root unless stated otherwise. Historical `git show <revision>:docs/...` paths refer to documents at those revisions and remain unchanged.

The separate [spacegen pipeline](../../spacegen/README.md) keeps its own [architecture](../../spacegen/docs/ARCHITECTURE.md), [learnings](../../spacegen/docs/LEARNINGS.md) and [benchmarks](../../spacegen/docs/BENCHMARKS.md) alongside its source.
