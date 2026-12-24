# Running the benchmark

How to run one cell, a suite and a campaign, on a laptop and on Slurm. Setup (the environment, the engine builds and the
prepared models) is in [setup.md](setup.md). The definitions of what is measured are in [metrics.md](metrics.md), and
the files a run writes are in [results-format.md](results-format.md).

Commands below are examples. Outputs marked "seen" were produced on a laptop (macOS, no perf, no RAPL, no HBM). Nothing
on this page is validated on the cluster. The ordered list of what to check there is
[refactor/VALIDATION.md](refactor/VALIDATION.md) section 2.

Terms: a **cell** is one engine × model × checkpoint × placement × suite shape. A **suite** is a named list of shapes
(`configs/workloads/`). A **campaign** is a matrix of cells (`configs/campaigns/`). A cell runs in its own process.

All commands assume the virtual environment is active (`source .venv/bin/activate`), so `bench` is on `PATH`.

## 1. One cell

```bash
bench run --engine ENGINE --model MODEL --checkpoint {fp32,q8} --placement PLACEMENT \
          --workload SUITE --shape SHAPE_ID
```

Keys are the file names under `configs/engines/`, `configs/models/`, `configs/placements/` and `configs/workloads/`.
`--shape` is a shape id of the suite, such as `32x8`, and may be repeated. Without `--shape`, `bench run` runs every
non-optional shape of the suite, one cell each, one after the other.

Other options:

| Option | Meaning |
| --- | --- |
| `--protocol-from CAMPAIGN` | take the protocol (W, R, prewarm, perf cycle, CV threshold) from this campaign (a key or a path to its file), and file the run under the directory named by the campaign's key |
| `--warmup N`, `--measured N`, `--prewarm-seconds S` | override W, R or the prewarm of an ad-hoc run. The defaults are W = 1, R = 6, prewarm 30 s (`bench.config.Protocol`, ADR-013, ADR-016). Refused (exit 2) together with `--protocol-from`: such a run would be filed into the campaign with another protocol, and `bench campaign` would count the cell as done. |
| `--results-root DIR` | parent of the campaign directory. Default: `results/_local` in the checkout. |
| `--manifest PATH` | use this token-ID manifest instead of the suite's |
| `--dry-run` | print the exact command and write nothing |
| `--log-level LEVEL` | before the subcommand: `bench --log-level DEBUG run ...`. Same as `BENCH_LOG_LEVEL`. Logs go to stderr, command output to stdout. |

Without `--protocol-from`, a run is filed under the campaign directory `adhoc` (an empty `campaign` column in
`index.csv`, ADR-022). `adhoc` cannot be used as a campaign id.

**SIGTERM and SIGHUP** (a Slurm time limit, `scancel`, a closed terminal) end a run the way Ctrl-C does: the driver and
every process it started are killed, the monitors stop, and the run is written `invalid` with the `harness` reason
`terminated: SIGTERM` (or `SIGHUP`), with its `summary.json` and its `index.csv` row. Then `bench` exits with 128 + the
signal number (143 for SIGTERM) and runs nothing else: no further shape, no further campaign cell. A signal that arrives
while a run is being written is held until the run is complete. Seen locally with the fake engine; not verified under
Slurm.

### 1.1 With the fake engine

The `fake` engine computes nothing. It writes synthetic timing through the real driver contract, the real store, the
real metrics and the real checks. It exists to prove that the code path works. Its numbers mean nothing.

```bash
bench run --engine fake --model llama-3.2-1b --checkpoint fp32 --placement ddr-1s \
          --workload smoke --shape 32x8
```

Seen: the command ends with one line, and the exit code is 0.

```
valid  fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T223734Z  <checkout>/results/_local/adhoc/fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T223734Z
```

The fake engine defaults to a prewarm of 0 s when no protocol is given. Real engines use the protocol's 30 s. Warnings
about `perf`, `/proc` or the topology being unavailable are expected on a laptop and name the fields that are `null`.
Failure injection is set with `BENCH_FAKE_*` variables (`src/bench/engines/fake.py`). For example
`BENCH_FAKE_FAIL=token_count` ends a request one token short, and the run is written as `invalid`:

```
invalid  fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8_20261130T224140Z  <checkout>/results/_local/adhoc/...  [driver_exit,trace_valid,output_length]
```

The exit code of that run is 1 (seen).

A placement that this machine cannot provide stops before any run directory exists. On the laptop, `hbm-1s` ends with
`error: placement hbm-1s cannot be resolved on this machine: no_hbm_nodes: ...` and exit code 2 (seen). Use `--dry-run`
with `bench campaign --topology` (section 3) to see an HBM placement on a fixture.

### 1.2 Dry run

`--dry-run` prints, for each cell, the cell id, the resolved placement as JSON, the manifest, the model artifact and the
exact command, and writes nothing. The build program and the model artifact are the real paths when the build and model
stores hold them (the adapter's own lookups, as a real run does). Otherwise they stay placeholders (`<build:...>`,
`<vllm-image.sif>`, `<model-artifact>`) and a `# note:` line says what is missing. The run directory
(`<results>/<run id>`) and the control pipe (`<control-pipe>`) are always placeholders, because they are created when
a run starts; the last line of the dry run says so.

```bash
bench run --engine fake --model llama-3.2-1b --checkpoint fp32 --placement ddr-1s \
          --workload smoke --shape 32x8 --dry-run
```

Seen, abridged:

```
# fake_llama-3.2-1b_fp32_ddr-1s_smoke-32x8
# placement ddr-1s: {"treatment": "ddr-1s", "tier": "ddr", "sockets": 1, "policy": "membind", "ranks": [...], "notes": []}
# manifest: <checkout>/configs/workloads/manifests/natural-v1/79e3e522....json
# model: <model-artifact>
# note: model: the engine writes its own test inputs into the run directory
cd <checkout> && env PYTHONPATH=<checkout>/src <python> -m bench.engines.fake_driver --run-id ... --model '<model-artifact>' ...
```

### 1.3 With a real engine

A real engine needs a build (`bench build ENGINE`) and prepared model artifacts (`bench prepare MODEL ...`). Both are in
[setup.md](setup.md). Without them `bench run` stops with an error that names the missing artifact, before reserving a
run directory. A real engine also needs a token-ID manifest for the model's tokenizer (`configs/workloads/manifests/`,
[workloads.md](workloads.md)); it refuses a synthetic prompt (ADR-022).

The engine pages are the reference for what each engine receives: [engines/llamacpp.md](engines/llamacpp.md),
[engines/vllm.md](engines/vllm.md), [engines/tinyllama.md](engines/tinyllama.md).

## 2. A suite

A suite is run with `bench run` without `--shape`:

```bash
bench run --engine llamacpp --model llama-3.2-1b --checkpoint q8 --placement ddr-1s --workload smoke
```

This needs the llama.cpp build and the prepared 1B Q8 artifact of section 1.3.

Each shape is its own cell and its own process. The command's exit code is 1 if any cell was invalid, otherwise 0. The
suites and their shapes are in [workloads.md](workloads.md). To see the cells of a whole campaign and the capacity
verdict first, use `bench plan`:

```bash
bench plan pilot            # one line per cell, skips with reasons, an estimate
bench plan pilot --json     # the same as JSON
bench plan core --topology  # budgets from this machine's topology, not the node profile (run it on a compute node)
```

`bench plan` is planning only. By default its memory budgets come from the node profile `configs/nodes/xeon-max-9480-2s.yaml`
(`--node KEY`), whose values carry labels `brief`, `measured` or `assumption` and a source (ADR-024). Cells that cannot
fit are `status=skip` with the reason `capacity` and the numbers. The time estimate is a rough one (±35%, ADR-024),
from rates of the earlier comparison; it is not a measurement. Seen for the pilot:

```
24 cells in campaign 'pilot' (tier pilot)
cells to run: 24; skipped (capacity): 0; time unknown: 0
estimate (±35%): 2206 s = 0.6 node-hours (one node, cells in sequence, one process per cell; ...)
```

`bench check` prints the topology of the machine it runs on and loads every config:

```bash
bench check --configs     # load every file under configs/, expand every campaign
bench check --topology    # the topology snapshot as JSON (node kinds, sockets, hbm_mode, allowed CPUs)
bench check               # both
```

Seen: `configs: 21 schema-1.0 files checked`, `campaign pilot: 24 cells expand`, and `0 error(s)`. It exits 1 if a
config is invalid.

## 3. A campaign

```bash
bench campaign NAME [options]
```

`NAME` is a key under `configs/campaigns/`: `pilot`, `core`, `full`, `full-snc4` (SNC4 nodes) or `smoke` (the sizes are in [overview.md](overview.md)). The
runner plans the campaign with the same planner as `bench plan`, then runs the runnable cells **one at a time, shortest
estimated time first**. The order is a scheduling choice (ADR-039): the cluster caps how many nodes a user holds at
once, so short cells first lets more cells finish early. Each cell runs the same code path as `bench run`.

| Option | Meaning |
| --- | --- |
| `--campaign-id ID` | the campaign id and its directory name under the results root; it must match `^[a-z0-9][a-z0-9.-]*$` (lowercase, digits, `.`, `-`), else `bench campaign` refuses it. Default: `NAME`. A dated name such as `2026-12-<cluster>-pilot` is the convention of results-format §2. `adhoc` is refused. |
| `--results-root DIR` | parent of the campaign directory. Default: `results/_local`. |
| `--dry-run` | for every runnable cell print the placement, the manifest and the exact command, plus the idle-baseline step. Write nothing. |
| `--list-cells` | print `<cell_id><TAB><estimated seconds>` per runnable cell, shortest first, and nothing else. Skipped cells are not listed. `?` means the estimate is unknown. |
| `--pending` | with `--list-cells`: leave out cells that are already valid, and cells whose latest run is invalid (unless `--retry-invalid`) |
| `--record-skips` | write the `skipped` rows of `index.csv` (once each) and `campaign.yaml`, run nothing |
| `--only CELL_ID [CELL_ID ...]` | run, list or plan only these cells. Same campaign directory and the same idle baseline. Repeatable. Put `NAME` before it. |
| `--topology FIXTURE_OR_PATH` | plan and dry-run against a fixture under `tests/fixtures/topology/` (`quadrant-flat`, `quadrant-flat-interleaved`, `quadrant-flat-smt`, `snc4-flat`, `cache`, `laptop`) or a sysfs-like directory, instead of this machine. Only with `--dry-run` or `--list-cells`; a real run always uses its own node. |
| `--no-idle` | do not take the idle baseline of this node |
| `--retry-invalid` | run a cell again whose latest run is invalid, under a new run id. The old run stays. |

### 3.1 On a laptop

Seen, on the `quadrant-flat` fixture:

```bash
bench campaign pilot --dry-run --topology quadrant-flat
```

The first lines are `# campaign 'pilot' (config 'pilot', tier pilot): 8 runnable cell(s), 16 skipped; execution order:
shortest estimate first`, then the idle-baseline step, then one block per cell (placement JSON, manifest, command). The
16 skipped cells are skipped for `capacity`: the fixture's HBM budget is 4.0 GiB per socket (the message says so), which
is a property of the fixture, not of the cluster. The dry run exits 0 and writes nothing.

```bash
bench campaign pilot --list-cells --topology quadrant-flat
```

Seen: eight lines such as `llamacpp_llama-3.2-1b_q8_hbm-1s_smoke-32x8<TAB>54`.

The engines in these commands are real engines, so a dry run shows their exact command with the real build and model
paths where they exist, and `<build:...>` or `<model-artifact>` placeholders with a `# note:` line where they do not. A non-dry campaign run on a laptop needs the builds and the models, and an HBM
placement cannot resolve on a laptop. Use the fake engine with `bench run` for a local end-to-end run.

### 3.2 What a run writes

A real `bench campaign` run writes under `<results root>/<campaign id>/` (results-format §3):

- `campaign.yaml`, once, by the first invocation that runs. An existing file whose identity (key, tier, matrix and
  protocol, cell count) differs from this invocation is refused, and the file is never rewritten. The check runs before
  the idle baseline, so a refusal costs no node time.
- `idle/`: the idle baseline of this node, 10 s per source (RAPL, and perf groups `mem` and `compute`), no engine running,
  before the first cell on a node. A second node of the same campaign writes `idle/nodes/<hostname>/`. If the node
  already has a baseline, none is taken. With `--no-idle` none is taken, and `idle_baseline` in `campaign.yaml` is `null`
  with `idle_baseline_not_taken`.
- `index.csv` rows with `status: skipped`, once per cell, for capacity skips and for placements that cannot resolve on
  the node, or the engine refuses it (`skip_reason` is `capacity`, `placement:<reason>` or `engine:<reason>`, e.g.
  `placement:hybrid_unsupported` for llama.cpp and vLLM on `hybrid-*`; they use `mixed-*`, ADR-050). A skipped cell gets no run directory.
- One run directory per cell, then its `index.csv` row, and `agreement.csv` rows when a pair of engines finishes.

### 3.3 Resume rules

Nothing is deleted or overwritten (rule 4). The state of a campaign is its `index.csv`:

| Situation | What `bench campaign` does |
| --- | --- |
| a cell has a `valid` row | not run again. Prints `resume  <cell>  already valid in index.csv`. |
| a cell's latest row is `invalid` | not run, exit code 1. Prints that `--retry-invalid` runs it again. With `--retry-invalid` it runs under a new run id, and the old run directory and row stay. |
| a `skipped` row | does not block the cell if this machine can run it |
| a run directory with a run-id name and no `summary.json` | a job killed without a chance to finalize (SIGKILL), or one still running on another node. It is reported on stderr and never reused or removed. The cell gets a new run id. |

The runner cannot know that a cell is still running in another job. Do not start a second `bench campaign` for the same
campaign directory while jobs of it are queued or running.

Resubmitting after a killed job: the next invocation lists the cells that are not valid, so it continues where the
campaign stopped. A job that gets SIGTERM (time limit, `scancel`) writes the cell in flight `invalid` (`terminated:
SIGTERM`) and stops; `--retry-invalid` runs that cell again. Only a SIGKILL before the run is written (Slurm's KillWait
after the SIGTERM, value not verified) loses the cell in flight; see `BENCH_SLURM_SIGNAL_GRACE` in section 4.

## 4. On Slurm

Every Slurm value (partition, account, QOS, time limit, CPUs, node list, paths, modules) comes from one private env file.
None is in the repository. The values come from the cluster: `sinfo`, `sacctmgr`, `module avail` and the site's
documentation. Nothing in this repository knows them.

### 4.1 The env file

1. Copy `configs/cluster/cresco8.example.env` to a name ending in `.env` in the same directory. `configs/cluster/*.env` is
   git-ignored.
2. Replace every `<placeholder>` from your cluster. The file's comments say which command shows each value.
3. Point `BENCH_CONFIG` at it:

```bash
export BENCH_CONFIG=<path of your env file>
```

`scripts/_env.sh` loads it. It refuses to continue when `BENCH_CONFIG` is unset or unreadable, when any non-comment line
still has a `<placeholder>`, or when the file sets `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`. Secrets come from your shell
environment only: `export HF_TOKEN=...` in the session that runs `bench prepare`, never in the file.

| Variable | Required | Meaning |
| --- | --- | --- |
| `BENCH_CACHE` | yes | cache root: sources, builds, prepared models. Default if unset elsewhere: `~/.cache/bench`. |
| `BENCH_BUILD_ROOT`, `BENCH_MODEL_ROOT` | no | override `$BENCH_CACHE/builds` and `$BENCH_CACHE/models` |
| `BENCH_RESULTS_ROOT` | yes | where `bench campaign` writes campaigns |
| `BENCH_SLURM_LOG_DIR` | yes | job log directory. It must exist before submitting. |
| `BENCH_VENV` | no | a virtual environment other than `<checkout>/.venv` |
| `BENCH_MODULES` | no | space-separated module names, loaded with `module load` |
| `BENCH_SLURM_PARTITION`, `BENCH_SLURM_ACCOUNT`, `BENCH_SLURM_TIME_LIMIT`, `BENCH_SLURM_CPUS_PER_TASK` | yes | passed to `sbatch` |
| `BENCH_SLURM_QOS`, `BENCH_SLURM_NODELIST` | no | passed to `sbatch` when set |
| `BENCH_SLURM_MAX_CONCURRENT` | no | at most this many cells at once (below) |
| `BENCH_SLURM_SIGNAL_GRACE` | no | seconds: adds `--signal=B:TERM@<seconds>`, so `bench` gets SIGTERM that long before the time limit and writes the cell in flight `invalid` instead of losing it. No default; a useful value depends on the site's KillWait, which is not verified. |
| `BENCH_LOG_LEVEL` | no | `DEBUG`, `INFO` (default), `WARNING`, `ERROR`, `CRITICAL` |

`run.yaml` records the **values** of only those `BENCH_*` variables that describe the run itself: `BENCH_LOG_LEVEL`,
`BENCH_VLLM_MEMORY_NODES`, `BENCH_VLLM_IMAGE_CPU_WORKER`, `BENCH_TEST_ALLOWED_CPUS` and `BENCH_FAKE_*`. Every other
`BENCH_*` variable, which includes every variable of this env file except `BENCH_LOG_LEVEL`, is recorded by name only,
in `environment.redacted`, because campaigns are committed (brief §7, ADR-041).

### 4.2 Submit a campaign

`slurm/submit-campaign.sh` lists the cells with `bench campaign NAME --list-cells --pending`, records the skipped cells
once with `--record-skips`, and submits one job per runnable cell, shortest first. A job is one exclusive node
(`--nodes=1 --ntasks=1 --exclusive`) with an explicit `--cpus-per-task` from the env file. Run it on the login node.

```bash
slurm/submit-campaign.sh --dry-run [--max-concurrent N] [--campaign-id ID] [--retry-invalid] [--cells-from FILE] NAME   # prints only
slurm/submit-campaign.sh [--max-concurrent N] [--campaign-id ID] [--retry-invalid] [--cells-from FILE] NAME             # submits
```

Always do the dry run first. Seen on a laptop with an env file of example values and the `quadrant-flat` fixture
(`--topology` is forwarded to `--list-cells`; the values in `<...>` come from the env file):

```
# would first record the skipped cells: bench campaign pilot --results-root <results root> --campaign-id 2026-12-example-pilot --topology quadrant-flat --record-skips
sbatch --parsable --job-name=bench-2026-12-example-pilot-llamacpp_llama-3.2-1b_q8_hbm-1s_smoke-32x8 --partition=<partition> --account=<account> --time=<time limit> --nodes=1 --ntasks=1 --cpus-per-task=<cpus> --exclusive --output=<log dir>/%x-%j.out --export=ALL,BENCH_CONFIG=<env file>,BENCH_REPO_ROOT=<checkout> <checkout>/slurm/run-cell.sbatch pilot llamacpp_llama-3.2-1b_q8_hbm-1s_smoke-32x8 2026-12-example-pilot # est 54s
...
8 cell(s) listed (dry run, nothing submitted)
```

| Option | Meaning |
| --- | --- |
| `--dry-run` | print the exact `sbatch` lines, one per cell, with the estimate as a trailing comment |
| `--max-concurrent N` | at most `N` cells at once. Cell K gets `--dependency=afterany:<job of cell K-N>`, so the order is kept and a failed cell does not block the others. Default: `BENCH_SLURM_MAX_CONCURRENT`. Unset means no limit. |
| `--campaign-id ID` | the campaign id, forwarded to every `bench campaign` call and to each job |
| `--topology X` | forwarded to `--list-cells` (a fixture, for a laptop dry run) |
| `--cells-from FILE` | submit only the cells whose id is listed in `FILE`: one id per line, the first whitespace-separated field counts (so a `--list-cells` line works), blank lines and `#` lines are ignored. It filters the pending list after the existing checks; an id that is not pending (already valid, or unknown) is warned about on stderr and skipped. `--dry-run`, `--retry-invalid`, `--max-concurrent` and `--record-skips` behave as without it (the cap counts only the cells submitted). |

To run one campaign on several nodes at once, split the pending cells into disjoint, time-balanced lists and submit each
with its own `--cells-from`: `bench campaign NAME --list-cells --pending | slurm/split-cells.py --parts N --out PREFIX`
writes `PREFIX-1.txt` ... `PREFIX-N.txt` (greedy longest-first on the estimates, `?` counts as the median; the 70B cells
of one engine and checkpoint class stay together) and prints the cell count and hours of each part.

Why the order and the cap matter: on this cluster a QOS capped the nodes a user could hold at once, so the submission
order decided what ran. That is a prior observation from 2026-09, not verified now. The value of the cap is a setting of
your env file, never a constant in the scripts.

Resubmitting continues a campaign, because only cells that are not valid are listed, and cells whose job is still
pending or running are not submitted again: each job is named `bench-<campaign id>-<cell id>`, and a cell whose name
`squeue --me -h -t PENDING,CONFIGURING,RUNNING -o %j` prints is skipped (`--dry-run` prints `# would skip <cell>: ...`).
A real submission stops when `squeue` is missing or fails. Not verified on the cluster: that `--me` is supported and
that `%j` prints the full name (the longest name is 6 characters + the campaign id + 56, the longest shipped cell id).
Each cell whose estimate × 1.35 (the ±35 % of ADR-024) exceeds `BENCH_SLURM_TIME_LIMIT` gets a warning on stderr (never
a failure); the limit is read in Slurm's forms `MM`, `MM:SS`, `HH:MM:SS`, `D-HH`, `D-HH:MM`, `D-HH:MM:SS`. Also:

- `bench campaign` itself (outside `submit-campaign.sh`) still cannot see jobs: do not start a second `bench campaign`
  for the same campaign directory by hand while jobs of it are queued or running.
- `submit-campaign.sh --retry-invalid` also submits the cells whose latest run is invalid; each job runs its cell
  again under a new run id, and the old run stays. Without it, invalid cells are not resubmitted.

`slurm/run-campaign.sbatch CAMPAIGN [CAMPAIGN_ID]` runs a whole small campaign in one job, cell after cell. Estimate first
with `bench plan CAMPAIGN`, and size the time limit from it. It is resumable in the same way.

### 4.3 What a job does at start

`slurm/run-cell.sbatch` sources `scripts/_env.sh` (loads the env file, the modules and the virtual environment), then
`slurm/_preflight.sh`, then runs `bench campaign NAME --only CELL_ID --results-root "$BENCH_RESULTS_ROOT"
[--campaign-id ID]`. The job's exit code is that of `bench campaign`.

The preflight is read-only and logs, in this order:

- job id, node, UTC time, the campaign and the cell;
- `nproc` and `cpus_allowed_list` of the job;
- the topology (`bench check --topology`): `source`, `cpu_model`, `hbm_mode` (`flat` or `cache`), `snc_per_socket`, `smt`,
  `allowed_cpus`, `allowed_mems`, and the physical cores per socket;
- the campaign's `prewarm_seconds`;
- `perf_event_paranoid`, whether `perf` exists, and `system_wide_counters=plain|sudo|none|no-perf`: whether a system-wide
  `perf stat -a -e cycles` opens plain or only through `sudo -n` (tried in that order, like the monitor's probe; not
  `sudo -n true`, because a site may allow sudo only for `perf stat`);
- how many powercap `energy_uj` files are readable;
- a note that the one-CPU-cgroup and node-cap lessons are prior observations, not verified now.

Then the **cpuset guard** (`slurm/cpuset_guard.py`) compares the CPUs the job may use with the CPUs the placement needs:
the physical cores of the placement's sockets. It exits 2, and the job stops before any run, when the allowed set is
smaller. In 2026-09 `--exclusive` alone gave the task one CPU on this cluster (a prior observation, not verified now);
that is why the job asks for CPUs explicitly and why the guard exists. For `run-campaign.sbatch` the guard checks every
runnable cell of the campaign. No core count or NUMA id is written in the scripts. The guard asks for every physical core
of the sockets, which is stricter than the placement resolver when a placement reserves cores; the resolver itself also
refuses CPUs outside the allowed set (`cpus_not_allowed`).

The memory mode is logged, not enforced, by the preflight. Refusing an HBM placement on a Cache node is the placement
resolver's job (`no_hbm_nodes`), and it records the cell as skipped.

### 4.4 The Flat binding contract

Placements are symbolic. `hbm` and `ddr` are resolved at launch from the discovered topology: `ddr` is the CPU node(s) of
the chosen socket(s), and `hbm` is the CPU-less memory node(s) paired with that socket by NUMA distance. The CPUs are the
first hardware thread of each physical core of the socket(s), minus any reserved cores. No numeric node id or core count
is configured. The same placement therefore works on Quadrant and on SNC4. The engines then receive the resolved placement
in their own way (`numactl --physcpubind` and `--membind` or `--interleave` for llama.cpp, the engine's own variables for
TinyLlama.c, `VLLM_CPU_OMP_THREADS_BIND` per rank for vLLM). See [hardware.md](hardware.md) and the engine pages. Whether
the memory really landed on the requested tier is measured and recorded in `placement.json`, not assumed.

## 5. Where results land

```
<results root>/<campaign id>/
  campaign.yaml  index.csv  agreement.csv  idle/
  <run id>/   run.yaml  requests.jsonl  markers.jsonl  clock.json  summary.json
              perf/  power.csv.gz  placement.json  engine/
```

- On a laptop the results root is `results/_local/` (git-ignored). On the cluster it is `BENCH_RESULTS_ROOT` for Slurm
  jobs, and `--results-root` otherwise.
- The campaign id is `--campaign-id`, else the campaign key. A run id is `<cell id>_<UTC start>`, with `-2`, `-3`, ... if
  it exists. A re-run of a cell always has a new run id.
- `index.csv` has one row per run and one per skipped cell. It is append-only. Read `status` (`valid`, `invalid`,
  `skipped`), `reasons` and the headline medians there, then open `summary.json` of a run for the checks and warnings.
- Only cluster campaigns are committed to the repository, under `results/`, and only as the copy `bench publish`
  makes (ADR-019 amendment). Review the campaign first (BRIEF §7). `bench publish <results root>/<id>` copies it to
  `results/<id>/` with every site path written as a `${NAME}` token: the checkout, the home directory, the results
  root, the cache and other `BENCH_*` paths, the Hugging Face caches, the temporary directory, each run's directory and
  its control-pipe directory, also inside `engine/driver.json`, the engine logs and the `.gz` files. The source is
  never changed, and an existing `results/<id>/` is refused. Run it in the environment the campaign ran in, so the same
  roots are known. An absolute path left outside the system directories (`/usr`, `/proc`, ...) stops the copy: it is
  listed on stderr; add `--root NAME=PATH` for it and run again (`--allow-leftovers` after reviewing them). A run
  without `summary.json` is refused unless `--include-incomplete`. `--dry-run` checks without writing.
  `publish.json` in the copy lists the tokens and each scrubbed file with its sha256 before and after.
- Every file is described in [results-format.md](results-format.md). Every `null` has a warning in `summary.json`.

## 6. Exit codes

| Command | 0 | 1 | 2 |
| --- | --- | --- | --- |
| `bench run` | every cell valid (or a dry run) | at least one cell is `invalid` | usage, configuration, placement, engine or artifact error |
| `bench campaign` | every selected cell valid | a selected cell is invalid, either run now or kept invalid without `--retry-invalid` | an error: a cell that could not start, a refused `campaign.yaml`, bad arguments |
| `bench check` | no config error | a config failed to load | usage error |
| `bench publish` | published (or a dry run found no leftover) | leftovers found: nothing installed (also in a dry run) | a refusal: existing destination, incomplete runs, local results, a bad `--root` |
| `bench plan`, `bench build`, `bench prepare` | success | not used by `plan` and `build` | error. `bench prepare` also returns 2 when it refuses (missing token, tokenizer mismatch, an existing different artifact). |

`bench` returns 130 when interrupted. In a Slurm job the exit code is the one of `bench campaign`, except that the cpuset
guard and the env loader exit 2 before it starts. The exit codes of the drivers (0 to 7; for example 4 is an engine error
and 6 a wrong token count) are in `drivers/README.md` §5; the harness turns a non-zero driver exit into the failed
check `driver_exit`.

## 7. Common problems

- `error: placement hbm-1s cannot be resolved on this machine: no_hbm_nodes`: the node has no CPU-less memory node. On a
  Xeon Max this is a Cache node, and Flat placements cannot run there ([hardware.md](hardware.md)).
- `ERROR: BENCH_CONFIG is not set` or `still contains <placeholder> markers`: fill the env file (section 4.1).
- A job that stops at the cpuset guard with exit 2: the allocation gave fewer CPUs than the placement needs. Read
  `cpus_allowed_list` in the job log, and check `BENCH_SLURM_CPUS_PER_TASK`.
- A `null` metric: read the warning of the same name in `summary.json`. On a node without perf access it is expected.
- A real engine that stops with an error naming a missing build or model artifact: run `bench build` and `bench prepare`
  ([setup.md](setup.md)).
