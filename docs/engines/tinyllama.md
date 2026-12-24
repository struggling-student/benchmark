# TinyLlama.c

How the benchmark runs TinyLlama.c: the driver, settings, environment, placement, AMX, the Q8 repack, KV dtype, requests to
the engine and what is verified. Build and model files: [setup.md](../setup.md); the driver contract (version 1.1, with
`bye` after `done n`): `drivers/README.md`. **Nothing here is cluster-validated** (see `docs/refactor/VALIDATION.md`,
V-TL-1 to V-TL-3). Local tests prove that the command and environment are built as described, never performance.

Sources: **brief** = `docs/refactor/BRIEF.md`; **ADR-n**, **C-n** = `docs/refactor/DECISIONS.md`; **TL-config:n** =
`TinyLlama.c@c5c73e3:docs/configuration.md` line n; **TL-arch:n** = `TinyLlama.c@c5c73e3:docs/architecture.md` line n
(both read with `git show`, never checked out); **prior art** = `docs/refactor/phase0/tinyllama-prior-art.md`;
**driver** = `drivers/README.md`, `drivers/tinyllama_driver.c` (WP-3.1, ADR-027).

## 1. What runs

| Item | Value | Source |
| --- | --- | --- |
| Engine | TinyLlama.c `develop` at `c5c73e36f074addc08d705da7635101cda19c785`, stock; engine sources identical to the old `6647545` | ADR-002 |
| Programs | `tinyllama_driver_fp32` and `tinyllama_driver_q8`: the driver compiled and linked against the engine's own sources, FP32 or Q8 chosen at link time (the engine has no library or public header) | ADR-006, C16 |
| Model | `bench.artifacts.load_model_artifact(model, checkpoint, "tinyllama")`, file name `checkpoint`: the v3 export (FP32) or the gs32 repack of the llama.cpp Q8_0 blocks (Q8, `scale_storage_dtype` f32, exact) | ADR-010, ADR-026 |
| Adapter | `src/bench/engines/tinyllama.py` (`bench.engines.tinyllama.ENGINE`) | WP-3.6 |
| Processes | one per cell; two sockets are the engine's own tensor parallelism inside the process | TL-arch:41 |

The engine must not be edited (rule 6). Needs go to `docs/requests/tinyllama.md` (WP-3.1).

## 2. The command

```
env LLAMA_SOCKETS=.. LLAMA_PLACEMENT=.. LLAMA_PLACEMENT_STRICT=.. LLAMA_KERNELS=.. [LLAMA_PREFILL_BATCH=..] \
    numactl --physcpubind=<cpu list> <build>/tinyllama_driver_<fp32|q8> <common driver arguments>
```

There are no engine-specific driver options; everything engine-specific is in the environment. The environment is part
of the recorded command (`run.yaml` `command.env`), so every value used is recorded (brief §6.2).

| Variable | Value | Why | Source |
| --- | --- | --- | --- |
| `LLAMA_SOCKETS` | the placement's socket count (`1` or `2`) | explicit, "for controlled comparisons"; unset it would be 2 on a dual-socket HBM node | TL-config:94, 140 |
| `LLAMA_PLACEMENT` | `hbm-only` for `hbm-*`, `ddr` for `ddr-*`, `hybrid` for `hybrid-*` (section 9) | "`hbm-only` binds all planned data to socket-local HBM"; "strict `ddr` binds the same arenas to DDR". The `hbm` preset keeps an untied input embedding in DDR, so it is not the all-HBM treatment | TL-config:96, 138-140; TL-arch:166 |
| `LLAMA_PLACEMENT_STRICT` | `1` (setting `placement_strict`) | page placement is verified and a page on the wrong node fails the run; `hbm-only` and `hybrid` require it, and `0` on `ddr` selects the legacy fallback. The adapter refuses `hbm-*` and `hybrid-*` with `placement_strict: false` (skip `engine:placement_not_strict`) and notes `0` as "placement not enforced" | TL-config:97, 141 |
| `LLAMA_KERNELS` | `auto` (setting `kernels`) | `auto` takes AVX-512, and AMX for batched prefill where it can run | TL-config:57 |
| `LLAMA_PREFILL_BATCH` | the `prefill_batch` setting, only when not `null` | prompt tokens per forward pass; unset it is the engine's default, which depends on the kernel (128 FP32 one socket, 64 two, 1024 W8A8 on AMX-INT8) and is recorded by the engine | TL-config:73; TL-arch:66 |

For a placement with a rank unit (`tp_unit`, the `snc4-*` keys; ADR-046) three more:

| Variable | Value | Why | Source |
| --- | --- | --- | --- |
| `LLAMA_TP_UNIT` | the placement's `tp_unit`: `socket` or `domain` | a rank is a whole socket or one memory domain (14 cores and its own DDR and HBM node on SNC4) | `TinyLlama.c@3391d46:docs/configuration.md` "Ranks and memory domains" |
| `LLAMA_DOMAINS_PER_SOCKET` | the placement's `domains_per_socket` (domain ranks only; `4` is set even on two sockets, where it is the engine's default) | the first N allowed domains of each socket in node order | same |
| `LLAMA_THREADS` | the CPUs of one rank, equal to `--threads` | the arm's team size on record in `command.env`; the driver accepts an equal value | `drivers/tinyllama_driver.c` `set_knob` |

They are set only with `settings.tp_unit_knobs: true` (`tinyllama-snc4`, `tinyllama-snc4-rows`); another
engine config refuses such a placement (`engine:tp_unit_unsupported`). On a placement without a rank unit every engine
config gets exactly the five variables above, so `tinyllama` and `tinyllama-snc4` on a Quadrant key differ only in the
program (and the run id); `tests/test_quadrant_reference.py` keeps the Quadrant commands byte-identical.

The config `env` may carry other `LLAMA_*` variables (they pass through and are recorded). It must not set the five
above, nor `LLAMA_TP_UNIT` or `LLAMA_DOMAINS_PER_SOCKET`: the adapter refuses that, so a value has exactly one source.

**One pin (ADR-047).** The commit is written once, in `configs/engines/tinyllama.yaml` `pin.commit`; the other three
`tinyllama*` configs say `pin: {same_as: tinyllama}` and `run.yaml` records the resolved value. To change it, edit that
one line (and `source`), then build each key that will run: `bench build tinyllama`, `bench build tinyllama-snc4`.

**Engine defaults since `6e2a785` (part of the pin).** Two behaviours that would otherwise need a knob are defaults:
the two-level reduction (`LLAMA_TP_DECODE_REDUCE` and `LLAMA_TP_BATCH_REDUCE` unset, above two ranks with several per
socket) and 4 KiB pages for regions interleaved over several nodes (`LLAMA_THP` unset = `auto`: socket ranks on SNC4
only). No config here forces either; keep it so (`TinyLlama.c@3f0b606:docs/configuration.md`).

**Deliberately not set:**

- `LLAMA_BENCH_PREWARM_SECONDS`: it exists only with the CLI's `--benchmark` (TL-config:110), which the driver does not
  use (C10). The driver prewarms itself from `--prewarm-seconds`, ADR-013.
- `LLAMA_THREADS`: the driver receives `--threads` and sets `LLAMA_THREADS` itself (ADR-027). At the pin
  `LLAMA_THREADS` is the team size **per socket** ("each socket's allowed physical cores with two sockets", TL-config:92),
  and with a planned placement a value above one socket's allowed CPUs is fatal (`TinyLlama.c@c5c73e3:src/kernels/kernels_simd.c:295-332`).
  So `--threads` is the number of CPUs of **one socket** of the resolved placement (the adapter resolves one rank per
  socket, `rank_mode = "per-socket"`), not of the whole `--physcpubind` list: on two sockets of 56 cores (brief §2.4) it is 56, not
  112. One value serves every socket, so a placement whose sockets have unequal CPU counts is refused by the adapter. A different value already in the environment is refused with exit 2; every `LLAMA_*` value is recorded in
  `engine/driver.json` `resolved.llama_env`. `LLAMA_PROFILE` other than `0` is refused too (it times inside the measured
  windows, R-8).
- `LLAMA_TOPOLOGY` (auto), `LLAMA_PRECISION` (FP32 stays FP32; `bf16` would add AMX-BF16 to FP32 prefill, which ADR-012
  forbids for this matrix), `LLAMA_THP`, `LLAMA_PROFILE` and the other diagnostics.
- On a development machine without NUMA the engine runs only with `LLAMA_TOPOLOGY=virtual:SxT` and scalar or AVX-512
  kernels (brief §6.2). Export it in the shell; it passes through the parent environment but is not part of the recorded
  adapter environment. Such runs prove function only.

## 3. Is TinyLlama.c wrapped in `numactl`? Yes, for the CPU set only

The engine reads the topology and the process's allowed CPUs itself and binds its own memory, so the wrapper is
`numactl --physcpubind=<explicit list>` and nothing else:

- It selects the socket and keeps reserved cores free. "A job bound to one socket (`numactl --cpunodebind`, a one-socket
  allocation) therefore keeps one [socket]" (TL-arch:64); `LLAMA_THREADS` defaults to "every allowed CPU for one team"
  (TL-config:92); "Teams pin one worker per allowed physical core and verify the affinity" (TL-arch:191). With the explicit
  list from `bench.placement` the allowed CPUs are exactly the one-thread-per-core set (first SMT sibling only, reserved
  cores excluded).
- It adds **no memory policy**. Every owned region is one anonymous `mmap` bound to one node with `mbind` before first
  touch, queried page by page afterwards, and a bind failure is fatal (TL-arch:158-162; TL-config:138-141, 171). A
  `--membind` or `--interleave` underneath would add nothing and could hide a TinyLlama.c planning failure.

The engine's placement report goes to `engine/` as evidence (`drivers/README.md` §4); `docs/refactor/BRIEF.md` §6.2 asks
for it to be stored.

## 4. AMX (ADR-012)

`auto` and `amx` take AMX-INT8 for batched W8A8 prefill when the group size is a multiple of 64, or 32 when `dim` and
`hidden_dim` are multiples of 128 (TL-arch:67; for the 1B model `dim` 2048 and `hidden_dim` 8192 would qualify, **not
verified on the node**). Decode runs AVX-512 and FP32 never gets AMX unless `LLAMA_PRECISION=bf16` (not set)
(TL-config:57-58). `amx_expected(cell)` is `{prefill: true for q8, decode: false}`, and `prefill: false` for `kernels`
`scalar` or `avx512`, or `prefill_batch` 1 (no batched GEMM; TL-config:73). `bench.store` writes this adapter value into
`run.yaml` `amx_expected`, and `bench.checks` uses it (ADR-038).

## 5. KV dtype, Q8 treatment

FP32 cells run and record `kv_dtype: f32` (ADR-009). Q8 cells run `f32` or `bf16` (`settings.kv_dtype.q8`, ADR-049).
With `LLAMA_ATTN=amx` (the W8A8 default on AMX hosts) the engine also keeps a persistent BF16 copy of K and V, which costs
half the FP32 cache again (TL-config:65, 176); this is engine behaviour, recorded in the engine's report, and enters the
capacity estimate only if `bench.estimate` models it (not checked here). Q8 is the gs32 repack of the llama.cpp Q8_0
blocks (ADR-010); TinyLlama.c's own gs64 export and the W8A8 import (recorded as failed, C17) are not used.

**Q8 settings (ADR-049).** They reach Q8 cells only; an FP32 cell keeps the engine's defaults. `tinyllama` and
`tinyllama-snc4` set all four (BF16 K/V, packed decode, both hybrid settings); the `-rows` keys set none. `env` may not set these variables (it would reach FP32 cells too).

| Setting | Variable | Set for | Checked against `engine/driver.json` |
| --- | --- | --- | --- |
| `kv_dtype.q8: bf16` | `LLAMA_KV_DTYPE=bf16` (`f32` sets nothing) | every Q8 cell | `resolved.kv_dtype`, else `kv_dtype_mismatch` |
| `q8_decode: rows` or `packed` | `LLAMA_Q8_DECODE` | every Q8 cell | `resolved.q8_decode`, else `q8_decode_mismatch` |
| `hybrid_packed: split`, `hbm` or `ddr` | `LLAMA_HYBRID_PACKED` | Q8 on `hybrid` | through `q8_decode`: the engine falls back to `rows` when the copies are in DDR and weights in HBM. The share and the DDR cores of `split` are in `engine/placement_report.json` |
| `hybrid_weights_hbm_layers: N` | `LLAMA_HYBRID_WEIGHTS_HBM_LAYERS` | Q8 on `hybrid` | not checked; `resolved.llama_env` records it |

The reported values are what the engine runs, after its fallbacks at load (`kernels_kv_dtype_name()`,
`k_q8_decode_name()`). A mismatch fails `trace_valid`, so the run is not `valid`. Packed decode under `hybrid` needs
`hybrid_packed: hbm` or `split`, and `hybrid_weights_hbm_layers: 0` when both copies of the weights do not fit (70B). The configs
set `split` (ADR-051): with `hbm` the engine refuses 70B on one socket, because the packed copy alone needs 71.8 GiB of the 56 GiB
HBM budget. `split` puts the smallest share of rows that makes the rest fit in DDR, none when everything fits (70B on two sockets,
8B), and picks the DDR core count from that share. `LLAMA_HYBRID_DDR_FRACTION` and `LLAMA_HYBRID_DDR_CORES` stay unset. The
`tinyllama*-rows` variants refuse `q8_decode: packed` (decode would ignore the row split) and
`hybrid_weights_hbm_layers`. To switch a setting on, edit it in `tinyllama.yaml` and `tinyllama-snc4.yaml` (a test keeps
them equal) and regenerate the command dumps: `BENCH_UPDATE_GOLDEN=1 .venv/bin/python -m pytest
tests/test_native_engines.py tests/test_quadrant_reference.py`. With BF16 KV, `amx_expected.decode` is true: decode attention uses AMX-BF16.

## 6. Quirks and fairness notes

- SNC4: TL-config:138 documents Flat and Quadrant nodes only at `c5c73e3`. On a topology with more than one CPU node per
  socket the adapter notes "sub-NUMA clustering ... not verified" for `tinyllama` (`placement_notes`, visible in the
  golden files); it does not refuse. `tinyllama-snc4` (ADR-046) runs the `snc4-*` placements, one rank per socket or per
  memory domain; for those `thread_count` also checks the started ranks against `engine/placement_report.json` `ranks`
  (count, per-rank threads, CPUs, domain, bound nodes) and the driver's team count.
- The old cross-engine numbers (6647545) are not stall-controlled (C11); this benchmark prewarms for 30 s (ADR-013).
- The prior art compared engines on one node, same ids, 128 greedy tokens, EOS ignored; the driver contract keeps that.
- The engine's own default prefill batch differs from the other engines'; it is left at the engine default and recorded
  unless a campaign sets `prefill_batch` for all engines.

## 7. Verified and not verified

| Statement | State |
| --- | --- |
| Command, wrapper and environment for every placement × fixture × checkpoint are what the golden files show (`tests/fixtures/engines/tinyllama/`) | local test |
| `hbm-only` with strict placement works on a Flat-Quadrant node under `numactl --physcpubind` and lands on the socket's own HBM | not verified (V-TL-3) |
| `LLAMA_SOCKETS=1` with `--physcpubind` on socket 1 runs on socket 1's HBM | not verified (V-TL-3) |
| SNC4 behaviour of `LLAMA_PLACEMENT` | not verified |
| `snc4-*` commands with `tinyllama-snc4`: wrapper, `--threads` and `LLAMA_TP_UNIT`/`LLAMA_DOMAINS_PER_SOCKET`/`LLAMA_THREADS` per arm (`tests/test_snc4.py`, full-size synthetic SNC4 node) | local test |
| Domain ranks start with the requested CPUs and bind to the HBM node the harness pairs by distance | not verified (compare `placement_report.json` `ranks` with `run.yaml` on the first SNC4 cell) |
| The driver honours `--threads` and `--prefill-batch` alongside the environment above | local test (`tests/drivers`, V-TL-4); not cluster-validated |
| A 2-socket cell's `--threads` (one socket's CPUs) starts one team of that size per socket | local test with `LLAMA_TOPOLOGY=virtual:2x2` and the adapter's own `--threads` (`tests/drivers/test_tinyllama_driver.py`); not cluster-validated (R-07) |
| AMX-INT8 prefill is used for the gs32 repack of the 1B and 8B models | not verified (V-AMX-1) |
| `hybrid-*` and `tinyllama-rows` commands, environment and refusals are what the golden files show (`tests/fixtures/engines/tinyllama/`, `tests/fixtures/engines/tinyllama-rows/`) | local test |
| `LLAMA_PLACEMENT=hybrid` under `numactl --physcpubind` plans and lands as the engine's report says; `rows` runs through the driver | not verified |

## 8. The driver, the Q8 repack and requests to the engine

**Driver (ADR-006, ADR-027).** `drivers/tinyllama_driver.c` is compiled with `drivers/common/` against the pinned tree
(`scripts/build-tinyllama.sh`, `docs/setup.md` section 5.3). Every contract rule (request loop, own argmax, exactly
`output_tokens` tokens, markers, control pipe, files) lives in the shared core; the driver supplies only the engine
callbacks. Prefill uses `engine_forward_batch` in chunks of `engine_max_batch` (last-row logits), decode uses
`engine_forward`. Prewarm repeats the same chunks over the first `min(input_tokens, 1024)` tokens without logits, as the
engine's own `--benchmark` does (ADR-013). There is no KV reset call: each request restarts at position 0, which rewrites
the cache (R-7). The vocabulary is checked after load and before prewarm (R-6). If the engine calls `exit()` the driver
writes the remaining markers and files and exits 4 (R-5). It compiles the engine's `TinyLlama.c/src/app/report.c` unchanged and writes
the engine's placement report to `engine/placement_report.json`, plus page-verified KV statistics after the last request
(R-3). After `done n` it waits for `bye` or end of file from the harness (contract 1.1, ADR-034 amendment), so the harness
can take the after-run placement snapshot of the live process.

**Q8 repack.** The Q8 cell reads the gs32 repack of the llama.cpp Q8_0 GGUF, so llama.cpp and TinyLlama.c use numerically
identical weights (ADR-010); how it is made and what it needs first is in `docs/setup.md` section 6.1. The scales are the
GGUF's FP16 values stored as FP32 (`scale_storage_dtype: f32`), recorded in the checkpoint fields.

**Requests.** What the benchmark needs from the engine is in `docs/requests/tinyllama.md` (R-1 to R-10): an installable
library and header, a prewarm call, a driver-callable JSON report, `--prompt-ids` with an exact output length, errors that
return, a header-only read, a KV reset guarantee, a per-request profile, clock documentation and one resolved-configuration
call. The engine is not edited (brief §12 rule 7); each request names its workaround.

## 9. Hybrid placement

`hybrid-1s` and `hybrid-2s` (tier `hybrid`) put one model on a socket's HBM **and** DDR at once. Only TinyLlama.c does
this: its planner keeps work, logits, exchange and norms in HBM, defaults untied embeddings, loader scratch and packed
prefill weights to DDR, and fills HBM with whole layers up to `LLAMA_HBM_BUDGET_GIB` (default 56 per socket); the rest
goes to DDR (TL-config:143-168). llama.cpp and vLLM refuse the tier: their cells are skipped with
`placement:hybrid_unsupported`.

- **Command.** As section 2, with `LLAMA_PLACEMENT=hybrid` and `LLAMA_PLACEMENT_STRICT=1` (the engine requires strict
  placement for `hybrid`). The wrapper is still `numactl --physcpubind` only. The resolved placement lists the DDR and the
  HBM nodes of each socket in `mem_nodes` with policy `engine` and a note: memory is the engine's to bind.
- **Two variants.** `tinyllama` (stock) leaves `LLAMA_HYBRID_SPLIT` unset, so the engine's default `layers` split
  applies. `tinyllama-rows` (`configs/engines/tinyllama-rows.yaml`, variant `hybrid-rows`, `patched: false`) sets
  `LLAMA_HYBRID_SPLIT=rows`: every layer's weights are in HBM except the last rows of each large matrix, which sit in
  DDR and are read by the last cores of each team at the same time (TL-config:153-165). `LLAMA_HYBRID_DDR_FRACTION`
  and `LLAMA_HYBRID_DDR_CORES` are left at the engine's defaults (`auto`, and its default DDR core count); the values the
  engine chose are in its report. The variant label is in `run.yaml` (`engine.variant`) and in `index.csv` (`variant`).
  It is a tuned setting of the same engine, not a patch, and needs its own `bench build tinyllama-rows` (builds are
  stored per engine key).
- **What the rows variant refuses.** The engine accepts `rows` only with `LLAMA_PLACEMENT=hybrid` and a Q8 checkpoint, so
  the planner skips its other cells: `placement:rows_needs_hybrid` on `hbm-*`/`ddr-*`, `engine:rows_needs_q8` in FP32.
- **Other knobs.** An engine config may set any other `LLAMA_HYBRID_*` (not the two of ADR-049, §5), `LLAMA_HBM_BUDGET_GIB` or `LLAMA_DDR_BUDGET_GIB`
  in `env`; the adapter passes them through and records them (only the five variables of section 2 are refused).
- **Capacity and time (`bench plan`).** The budget of a hybrid cell is HBM + DDR per socket, so the 70B cells are planned.
  No hybrid rate has been measured here: the time estimate uses the DDR rates of the same engine family and socket
  count, a conservative scheduling estimate, never a result.
- **Checks.** `placement_match` is `skipped` with the warning `placement_match_hybrid`: there is no single requested
  tier, so `share_on_requested_tier` is `null`; `placement.json` keeps the measured bytes per tier. The guard is the
  engine's own strict page verification (a page on the wrong node fails the run). The harness does not compare the
  measured bytes per tier with the engine's planned bytes (`placement_plan` of the report); not done. `roofline_fraction`
  is `null` with `roofline_hybrid` (two tiers are read at once, so no single ceiling applies).
- **Pin.** The configuration documentation of the pin (`c5c73e3`) already documents `hybrid`, `LLAMA_HYBRID_SPLIT=rows`
  and `--plan-only` (TL-config:21, 138-172). Nothing here is cluster-validated.
