# Project MIKU Phase IV

Phase IV is an independent research directory. It uses the identifiers `P4-E01` through `P4-E06` and does not reuse Phase III experiment identifiers.

Phase III files remain in `../phase_iii/`. Phase IV work must not modify, rename, delete, or replace those files. Phase IV raw runs belong under `runs/` or `raw/` in this directory.

## Current Status

Initialization and evidence indexing are complete. P4-E01 development qualification was authorized and completed. Formal training, fast-weight writes, large-scale generation, confirmation sampling, and all stages after P4-E01 remain gated.

The Macintosh–Lisa Decision Judge Skill and its dependency files are not present in the current local skill inventory. No Macintosh or Lisa formula, weight, threshold, or decision has been inferred here. Phase IV stage decisions remain pending that Skill's formal import.

## Experiment Map

| Identifier | Phase IV scope | Status |
|---|---|---|
| `P4-E01` | Benchmark qualification | 125M and 760M development qualification failed at 25% context accuracy |
| `P4-E02` | Selective fast-weight memory | blocked on `P4-E01` qualification |
| `P4-E03` | Locality optimization | blocked on selective binding evidence |
| `P4-E04` | Memory capacity and interference | blocked on qualified memory baseline |
| `P4-E05` | Knowledge generalization | blocked on qualified binding baseline |
| `P4-E06` | Architecture validation | blocked on checkpoint qualification and governance gate |

See [phase4_experiment_design.md](phase4_experiment_design.md), [benchmark_v2.md](benchmark_v2.md), and [decision_log.md](decision_log.md).
