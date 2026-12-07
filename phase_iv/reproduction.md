# Phase IV Reproduction

Run from the project root with the existing locked virtual environment. The approved P4-E01 development run is already stored under `phase_iv/runs/P4-E01-125m-dev-v2/`. The first import failure is retained in `phase_iv/runs/P4-E01-125m-dev-v1.log`.

```sh
.venv/bin/python -m py_compile phase_iv/scripts/*.py
.venv/bin/python phase_iv/scripts/verify_benchmark_spec.py
.venv/bin/python -u -m phase_iv.scripts.p4_e01 dev 125m phase_iv/runs/replay-P4-E01-125m-dev
.venv/bin/python phase_iv/scripts/verify_p4_e01.py phase_iv/runs/replay-P4-E01-125m-dev
```

The P4-E01 runner sets `write_allowed=false`, writes only candidate scores and manifests, and checks frozen slow-weight and initial fast-state hashes. A failed qualification must stop before a confirmation run. P4-E02 through P4-E06 require separate approval and the Macintosh–Lisa Decision Judge Skill import.
