# Golden fixtures for `bench.metrics` (WP-5.1)

Hand-made traces whose expected metrics are computed on paper. `tests/test_metrics.py` asserts the
values written here. `make_fixtures.py` documents how the files were written (run it from the
repository root; the committed files are its output). The series are plain CSV here; the tests gzip
them into a temporary run directory (`*.csv.gz`, results-format §7.6/§7.7).

| Fixture | What it covers | Hand computation |
| --- | --- | --- |
| `requests_r5/` | W = 1, R = 5 (perf groups mem, compute, none, mem, compute): per-request metrics, merged stream items, a null stamp, aggregation, per-group Stats, CV above and below the threshold | `requests_r5/README.md` |
| `special/` | `output_tokens = 1`; depth buckets crossing the prompt boundary with the default parameters | `special/README.md` |
| `phases_2s/` | two sockets: markers, a `mem` and a `compute` perf series with edge prorating, powercap series, idle baseline; unknown calibration; perf unavailable; shared-interval fractions and the perf RAPL fallback (review F6, F7) | `phases_2s/README.md` |
| `amx_prefill_only/` | review F6: all AMX in prefill, inside a 200 ms perf interval that decode shares; prefill shorter than the interval; the attributable decode AMX and the `amx_unexpected` check | `amx_prefill_only/README.md` |

Conventions in the READMEs: times in ms (requests) or s (phases); gaps `g_i = t_token[i] − t_token[i−1]`;
percentiles by linear interpolation between closest ranks (type 7: `h = (n − 1)·p`,
`x[⌊h⌋] + (h − ⌊h⌋)(x[⌊h⌋+1] − x[⌊h⌋])`); `stdev` is the sample standard deviation (n − 1).
