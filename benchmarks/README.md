# Benchmarks

Scores written by `tools/benchmark.py` (issue #75), one folder per match:
`<match_id>/<YYYYMMDD>_<label>.json` from `benchmark.py score` (coverage,
identity, possession, events, ball, jitter, interpolation hold-out, slices,
provenance) and `<match_id>/runs.jsonl` from `benchmark.py run` (wall time,
peak RSS, peak GPU memory, exit code per command). The files are small JSON
and committed, so any later model or algorithm change can be checked against a
baseline with `python tools/benchmark.py compare A.json B.json`. See the
"Benchmarks" section of `workflows/track_identities.md`.
