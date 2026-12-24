# Workloads and token-ID manifests

What is measured: every suite and shape with its tag and source, how a prompt is made (token-ID manifests, the corpus, the
long-prompt dataset), and the capacity and cost rules the planner applies before a campaign. How to run a suite is in
[running.md](running.md); what the metrics mean is in [metrics.md](metrics.md).

Decisions: ADR-014 (depth), ADR-015 (suites and manifests), ADR-022 (real engines refuse a missing manifest), ADR-023
(streams, index, pins), ADR-025 (long prompt), ADR-017 (capacity), ADR-024 (planning node profile). Shape sources:
`docs/refactor/phase0/workloads-capacity-cost.md` §3.

**Status of the data.** The `natural-v1` and `long-prompt-v1` manifests are built (2026-11-30) and verify (see
"Commands"). Each stream has one manifest, shared by all three models (the 1B, 8B and 70B tokenizer files are byte-identical since
the 1B was re-pinned to the official repository on 2026-12-01, see "Tokenizer provenance"): `natural-v1` 603918 bytes,
`long-prompt-v1` 1152621 bytes. The corpus of `natural-v1` comes from a pinned Hugging Face copy of a Project
Gutenberg ebook, because `www.gutenberg.org` resolves to `127.0.0.1` on the development machine (see "Corpus"). **Nothing
here was measured on an engine**: workloads define inputs, and no real model has run them yet (VALIDATION V-WL-1 to V-WL-5).

**Principles (brief §5.1).** Synthetic fixed lengths `(input_tokens, output_tokens)`, exact, one request in flight. The
suites favour decode because the focus is the memory system, and prefill is measured carefully too. Every shape is tagged
`prefill-heavy`, `decode-heavy`, `balanced`, `depth` or `long-prompt` and cites its source. The old `fixed_*` literature
workloads (batches of 128 prompts) do not fit single-request measurement and are in `docs/history/fixed-workloads/`, with
their baselines in `docs/history/06_LITERATURE_RESULTS.md`.

## Suites

Each shape has `input_tokens`, `output_tokens`, a tag and a `source`. The context cap of a shape is
`ceil128(input_tokens + output_tokens)` (ADR-015); it is computed by `bench.config`, never written, and is the same
for all engines (llama.cpp `n_ctx`, vLLM `max_model_len`, TinyLlama.c `--context-length`). It includes the BOS.
For `depth`, the depth D is the prompt length (ADR-014): a depth-D cell is (input D, output 128).

| suite | stream | shapes (input x output → cap), tag |
| --- | --- | --- |
| `smoke` | natural-v1 | 32x8 → 128, 128x16 → 256 (both `balanced`) |
| `prefill-sweep` | natural-v1 | {128, 512, 1024, 2048, 4096, 8192, 16384, 32768} x 1 → 256, 640, 1152, 2176, 4224, 8320, 16512, 32896 (`prefill-heavy`) |
| `decode` | natural-v1 | 128x128 → 256, 128x512 → 640, 128x2048 → 2176 (`decode-heavy`) |
| `depth` | natural-v1 | 2048x128 → 2176, 8192x128 → 8320, 32768x128 → 32896 (`depth`) |
| `shapes` | natural-v1 | 1024x1024 → 2048 (`balanced`), 1024x8192 → 9216 (`decode-heavy`), 8192x1024 → 9216 (`prefill-heavy`), 1500x13 → 1536 (`prefill-heavy`), 1020x129 → 1152 (`balanced`), 2048x128 → 2176 (`prefill-heavy`), 128x2048 → 2176 (`decode-heavy`), 5000x500 → 5504 (`balanced`) |
| `long-prompt` | long-prompt-v1 | 16384x128 → 16512, 32768x128 → 32896, 65536x128 → 65664, optional 130944x128 → 131072 (`long-prompt`) |

`depth` has no D = 0 point: that is `decode` 128x128 (ADR-014, ADR-015). A depth cell is (input D, output 128): decode speed
at depth comes from the trace (`decode_tps`, `decode_tps_by_depth`), and the TTFT at D comes free. A separate untimed
context cannot be built in vLLM with prefix caching off and an empty KV per request (correction C13). ADR-014 lets the planner skip a
`D/1` sweep point when the `D/128` cell is in the same campaign; **the planner does not do that**: every cell a campaign
lists is planned (`campaigns/core.yaml` has both `8192x1` and `8192x128`).

The caps above were read from the loaded configs and agree with the table in the Phase 0 note. The sources of the
`shapes` rows (InferenceMAX, Splitwise verified; the TensorRT-LLM rows "not verified") are quoted in the YAML files.
All shapes are at most 131072 positions, the `max_position_embeddings` of the three models.

## Manifest streams

A *stream* is one list of token ids: `ids[0]` is the BOS, then the corpus tokens. The prompt of length n is `ids[:n]`
(prefix-nested), so one file serves every length up to its size. A suite names a stream (`manifest: {stream: natural-v1}`
in its YAML); the manifest of a model is found through `configs/workloads/manifests/<stream>/index.json`.

```
configs/workloads/manifests/natural-v1/
  sources.json                    hand-maintained pins (corpus, tokenizers, stream length)
  <tokenizer_json_sha256>.json    one manifest per distinct tokenizer.json sha256 (derived)
  index.json                      model key -> tokenizer record + manifest file name or null + warnings (derived)
```

`natural-v1` has 131072 ids (= `max_position_embeddings`, so it also covers the optional `xl` shape of 130944).

### Manifest file

One JSON object, top-level keys sorted, one per line, compact values, trailing newline (rebuilds are byte-identical):

| key | content |
| --- | --- |
| `schema_version` | `"1.0"` |
| `stream`, `stream_length` | stream name; number of ids |
| `tokenizer` | `json_sha256`, `bos_token`, `sources`: one record per model key that uses this tokenizer file (`model`, `repo`, `revision`, `official`, `mirror_of`) |
| `bos_id`, `vocab_size` | 128000 (asserted against the tokenizer at build time) and 128256 |
| `corpus` | `url`, `ebook`, `title`, `raw_sha256`, `size_bytes`, `clean_text_sha256`, `strip_rule`, `normalisation` |
| `generation_rule` | text: how ids are produced |
| `lengths` | `{n: sha256}` for every input length of every suite (including `long-prompt`) and for the full stream |
| `ids` | the stream |

**Hash definition (one definition).** `lengths[n]` = sha256 of the little-endian uint32 bytes of `ids[:n]`, computed by
`bench.store.prompt_sha256`. The hash does not depend on JSON formatting. The sha256 of the manifest *file* is recorded
separately by `bench run` (`file_sha256`).

**BOS rule.** Exactly one BOS (128000) at index 0, counted in `input_tokens`. The text is tokenized with
`add_special_tokens=False` and one BOS is prepended; no chat template. No id ≥ 128000 after index 0 (every Llama 3
special token is ≥ 128000) and every id < `vocab_size`. The tokenizer library can still parse a special-token literal
that occurs in text even with `add_special_tokens=False`, so the build refuses a text that contains `<|` and any id
≥ BOS. Engines receive ids and must not add a BOS themselves.

**Verification** (`verify_manifest`, run by `resolve`, by `verify` and by tests): schema version, `ids[0]` = BOS, one BOS,
no id ≥ BOS after index 0, ids in `[0, vocab_size)`, every `lengths` entry within the stream and equal to the recomputed
hash, an entry for the full stream, and the file name equal to `tokenizer.json_sha256`.

**Resolution.** `bench.workloads.resolve(stream, model_key)` returns `(path, ids)`. `bench run` and `bench campaign` use it
when `--manifest PATH` is not given; for a per-length manifest (long prompt) they call `bench.workloads.prompt_file`
instead (see "Long-prompt"). An absent stream, an unknown model or a `null` manifest raises `ManifestUnavailable` with the reason: the
`fake` engine then uses its synthetic manifest; every real engine refuses (ADR-022). A manifest that exists but fails
verification is an error for every engine.

**`bench prepare` checks the tokenizer.** It computes the sha256 of the pinned snapshot's `tokenizer.json` and compares it
with `index.json[model].tokenizer.json_sha256` before any weights are downloaded; a mismatch means the run would use another
tokenizer than the manifest was built for and is refused (`docs/setup.md` section 6.4; VALIDATION V-WL-2).

## Corpus

| field | value |
| --- | --- |
| book | *The Last Man*, Mary Wollstonecraft Shelley (London: Henry Colburn, 1826), Project Gutenberg ebook 18247 (release 2006-04-24, updated 2022-10-29, per the file header) |
| container | Hugging Face dataset `stas/gutenberg-100`, revision `23209fe8d595664bd9c555f8e0305bd16d4ff437`, file `books-100.csv`, sha256 `2e1646296ca332659c9a3af6bae98d897e71355d87a78127e5334c9f41d24fb3` (equal to the LFS object id the Hub reports), 34618890 bytes; dataset card licence `apache-2.0`, derived from `stevez80/Sci-Fi-Books-gutenberg` per its README |
| extraction | the row with `id == "18247"`; its `text` column is a Python bytes literal, decoded with `ast.literal_eval` (literals only, never code) into the raw ebook file |
| sha256 of the raw file | `4b66d265497037685449e5c134bb7b448bcafcbf20e7fcec2bc93856788141e9` |
| size in bytes | 1042957 (UTF-8 with BOM, CRLF line ends; one `*** START OF` line, one `*** END OF` line) |
| tokens | 239458 text tokens after cleaning with both tokenizers (measured 2026-11-30); the stream uses the first 131071 |
| content check | the cleaned body contains no `Gutenberg` reference and no `<|` literal (checked 2026-11-30) |

**Why this copy.** Lucian chose Hugging Face on 2026-11-30 after the Gutenberg host turned out to be blocked here.
`stas/gutenberg-100` is a single pinnable file that keeps each ebook's original bytes, header and licence included, so
the strip rule below applies unchanged. Moby Dick (the first candidate) is not in this set; *The Last Man* is the
longest English original in it with exactly one START and one END marker. **Not verified:** byte identity of the
extracted file with the `pg18247.txt` that gutenberg.org serves today.

**Header/footer stripping rule** (deterministic; `bench.workloads.STRIP_RULE`): keep the text strictly between the line
that starts with `*** START OF` and the line that starts with `*** END OF`, both marker lines excluded. Exactly one of
each must exist, in that order, or the build fails.

**Normalisation** (`NORMALISATION`): decode as UTF-8 (a leading BOM is removed); CRLF and CR become LF; trailing spaces
and tabs are removed from every line; runs of three or more LF become two; leading and trailing whitespace of the
whole text is removed. Nothing else changes (no case folding, no Unicode normalisation).

**Licence status.** Source: the Project Gutenberg License contained in the extracted file itself (read 2026-11-30).
Its preamble says works made from print editions not protected by U.S. copyright law may be copied and distributed in
the United States and used for nearly any purpose, derivative works and research included; paragraph 1.C says the
Foundation does not claim a right to prevent derivative works of a U.S. public-domain work "as long as all references
to Project Gutenberg are removed". The cleaned text excludes the header, footer and licence, and the body contains no
`Gutenberg` reference. What the repository commits is a list of token ids, not the text; the manifest's metadata
names the source (ebook number, container) for provenance. Status outside the United States is not assessed (the file
header asks readers elsewhere to check local law). The raw file and the container stay in
`${BENCH_CACHE:-$HOME/.cache/bench}/corpus/`, outside git, and are untrusted data: nothing from them is executed.

## Tokenizer provenance

`tokenizer.json` was downloaded 2026-11-30 from the ungated mirrors below at the pinned revisions (`HF_TOKEN` was not set,
and no credential is sent). The sha256 values were computed locally from the downloaded bytes. `tokenizer_config.json`
was read only for `bos_token` (`<|begin_of_text|>` in all three).

| model key | repo (revision) | official? | `tokenizer.json` sha256 | bytes |
| --- | --- | --- | --- | --- |
| `llama-3.2-1b` | `meta-llama/Llama-3.2-1B-Instruct` (`9213176726f574b556790deb65791e0c5aa438b6`), the official repository (re-pinned 2026-12-01; the manifests were first built from the `unsloth/Llama-3.2-1B-Instruct` mirror at `5a8abab4…`, sha256 `6b9e4e7f…`, 17209920 bytes) | yes | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | 9085657 |
| `llama-3.1-8b` | `NousResearch/Meta-Llama-3.1-8B-Instruct` (`d10aef7999a2b5ba950ab3974312feeedbfe0b77`), mirror of `meta-llama/Llama-3.1-8B-Instruct` | no | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | 9085657 |
| `llama-3.1-70b` | `NousResearch/Meta-Llama-3.1-70B-Instruct` (`d50656ee28e2c2906d317cbbb6fcb55eb4055a84`, the revision of `configs/models/llama-3.1-70b.yaml`) | no (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | 9085657 |

Computed result of 2026-11-30: **8B and 70B are byte-identical; the unsloth 1B mirror file differed** (different size and
sha256), so two manifests were built. **Cluster finding of 2026-12-01 (V-WL-2):** the first `bench prepare` of the 1B
refused, because the official `meta-llama/Llama-3.2-1B-Instruct` file (`9213176…`) has sha256 `79e3e522…`, the hash of the
8B/70B file, not the mirror's. Compared as JSON, the mirror and the official file are equal in vocabulary, special tokens,
normalizer, pre-tokenizer, post-processor, decoder and all 280147 merges in the same order (the mirror writes merges as
pairs, the official file as `"a b"` strings); 2004 test texts encode to the same ids with both (tokenizers 0.21.4). The
1B was re-pinned to the official repository and both streams rebuilt: the token ids, the per-length prompt hashes and
the needle positions are identical to the mirror-built manifests, and only the `tokenizer` record of the shared
`79e3e522….json` changed (it now lists `llama-3.2-1b`), so its file sha256 (`workload_manifest_sha256`) changed. The
`6b9e4e7f….json` manifests were removed. Earlier comparison of the two distinct files after loading them as JSON: the vocabulary (128256 entries), the merge list (280147 entries, once pairs written as
lists are joined with a space), `added_tokens`, `pre_tokenizer`, `normalizer` and `decoder` are equal, and one
tokenization of a ≈ 20000-word test text gave the same ids; the 1B file only serialises the merges differently. The
`post_processor` was not compared. The two manifests are therefore expected to hold the same ids; this is not
assumed by the code (it builds each from its own file).

**Not verified:** byte identity of the 8B and 70B mirror files with the gated official repositories (the official 8B/70B
repositories were not downloaded). The official 1B file was verified on 2026-12-01. `bench prepare` compares the official
hash with this index when it downloads a pinned snapshot; a hash that differs is a finding to report, not to hide.
If `HF_TOKEN` is already set in the environment, a future maintainer may add official-repo records to `sources.json`
(never print, write or log the token).

## Commands

```
scripts/setup-venv.sh && .venv/bin/python -m pip install -e '.[tokenizers]'   # tokenizers library, needed for `build` only
scripts/fetch-corpus.sh                                    # container + extracted book into ${BENCH_CACHE:-~/.cache/bench}/corpus/, both sha256-checked
.venv/bin/python -m bench.workloads fetch-tokenizers       # tokenizer.json files, sha256-checked, into the cache
.venv/bin/python -m bench.workloads build                  # manifests + index.json (byte-identical rebuild)
.venv/bin/python -m bench.workloads build --index-only     # rewrite index.json from the manifest files present
.venv/bin/python -m bench.workloads verify                 # verify every manifest listed in the index
```

### Rebuilding

`fetch-corpus.sh` (= `python -m bench.workloads fetch-corpus`) downloads the container only when the cached copy is
missing or differs from its pin, then extracts the book and checks it against `raw_sha256`/`size_bytes`; any mismatch
is an error. `build` then rewrites the two manifests and `index.json`; on 2026-11-30 a second build was byte-identical.
Changing the book is an ADR-023 amendment: new pins in `sources.json`, a rebuild, and new prompt hashes for every
suite.

Note on the shortest prompts: the stream starts with the book's title page and table of contents, so the 32- and
128-token prompts are that front matter (title, publisher, a list of chapter headings), not running prose.

## Long-prompt (RULER single-needle NIAH; WP-2.3, ADR-025)

The `long-prompt` suite names the stream `long-prompt-v1` (`configs/workloads/manifests/long-prompt-v1/`, built by
`tools/long_prompt/`). Unlike `natural-v1` its prompts are **not prefix-nested**: each input length is its own prompt.

**Source and pin.** RULER, <https://github.com/NVIDIA/RULER>, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`
(HEAD on 2026-11-30, established by the manager). I read, at that commit: `LICENSE`, `RULER/scripts/data/synthetic/niah.py`,
`RULER/scripts/data/synthetic/constants.py`, `RULER/scripts/data/template.py`, `RULER/scripts/synthetic.yaml` (their sha256 are pinned in
`sources.json` and checked by `scripts/fetch-long-prompt.sh`). RULER's code is untrusted data: it is downloaded, hashed
and parsed with `ast`, never executed; the task is re-implemented in `tools/long_prompt/build.py`.

**Variant.** `niah_single_1` of `RULER/scripts/synthetic.yaml` (`type_haystack: noise`, `type_needle_k: words`,
`type_needle_v: numbers`, one key, one value, one query), model template `base` (no chat template, ADR-015).
`constants.py` gives `tokens_to_generate: 128` for `niah` = the suite's 128 output tokens.

**Template** (RULER's niah template with niah.py's single-needle substitutions: `Some`→`A`, `are all`→`is`,
`are`→`is`, plural `numbers`→`number`; context between two newlines; the prompt ends in RULER's answer prefix):

```
A special magic number is hidden within the following text. Make sure to memorize it. I will quiz you about the number afterwards.\n
<filler with the needle>\n
What is the special magic number for amber-lantern mentioned in the provided text? The special magic number for amber-lantern mentioned in the provided text is
```

Noise unit (the filler; RULER joins units with a newline): `The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.`
Needle (format string from niah.py): `One of the special magic numbers for amber-lantern is: 2867825.` Key `amber-lantern`
is fixed here (RULER draws an adjective-noun pair from the wonderwords word lists, which are not in its repository and
were not read). Value: `random.Random(42).randint(10**6, 10**7-1)` (42 = RULER's default `--random_seed`, checked in
`niah.py`; the draw order differs from RULER's, so the value is ours). Needle depth: 50 % of the filler, rounded down
to a unit boundary, the same in every length (RULER draws the position at random). All of these deviations are
listed in `sources.json` and ADR-025.

**Cut/fill rule (exact length).** `prompt(n) = [BOS] + head + filler[:d] + needle + filler[d:] + sep + tail`; each piece
is tokenized on its own (`add_special_tokens=False`, a text containing `<|` is refused, every id must be below 128000);
`sep` is the single newline token. `F = n − (1 + |head| + |needle| + 1 + |tail|)`; the filler is the unit ids repeated and
cut at exactly F tokens (the last unit may be partial); `d` = the largest multiple of |unit| not above `F·50/100`.
With both pinned tokenizers: |head| = 27, |unit| = 24, |needle| = 18, |tail| = 32, so F = n − 79. The question
suffix is never cut. Counting is as in ADR-015: the single BOS is part of n. The pieces are concatenated as ids and are
not guaranteed to equal the tokenization of the joined text (the pieces end and begin at newline/word boundaries).
RULER itself fills to *at most* the target (binary search on the number of units); this rule hits it exactly.

**Haystack and licence (what is committed).** The `essay` haystack (Paul Graham essays, downloaded by
`RULER/scripts/data/synthetic/json/download_paulgraham_essay.py`, README: "downloaded from" the web) is third-party text with
terms I did not verify, so **no ids derived from it are committed** and it is not used. The `noise` haystack is a
five-sentence string inside `niah.py`, whose header reads "Copyright (c) 2024, NVIDIA CORPORATION" and "Licensed under the
Apache License, Version 2.0"; `LICENSE` at the pinned commit is the Apache License 2.0 text; no `NOTICE` file exists in the
tree at that commit. Section 4 of that licence (read in the file) lets one redistribute Derivative Works on conditions that include giving
recipients a copy of the License and retaining the copyright and attribution notices; to meet that, the verbatim `LICENSE`
of the pinned commit is committed as `configs/workloads/manifests/long-prompt-v1/LICENSE-RULER` (its sha256 is the
`LICENSE` pin of `sources.json`, test-checked) and the notices are recorded in `sources.json`. I did not obtain legal advice. What is committed is the
list of token ids of that text plus the template, needle and noise strings, with the commit and licence recorded in
`sources.json` and in each manifest (`source.ruler`). Whether five short sentences are copyrightable at all is not a
question I can answer; the Apache-2.0 notice is kept regardless. wonderwords (a RULER dependency) is not used.

**Files.** `sources.json` (hand-maintained: RULER pin and file hashes, licence, task strings, seed, depth, tokenizers
copied from `natural-v1`, test-checked equal), `index.json` (model → manifest + warnings), and
`79e3e522….json` (all three models), 1152621 bytes (below the 2 MB warning size).
Manifest keys: `prompts` (`{n: {ids, sha256, needle_index, filler_tokens}}`, sha256 = `bench.store.prompt_sha256`),
`parts` (the five texts and their ids, enough to rebuild every prompt without a tokenizer), `ids` (the shortest
prompt), `lengths` (its hash), `prompt_layout: "per-length"`, `source`, plus the `natural-v1` keys.

| input tokens | needle token index | filler tokens | prompt sha256 (little-endian uint32 of the ids) |
| --- | --- | --- | --- |
| 16384 | 8164 | 16305 | `a97741ae4aed4a8d98360e1381d249b9030bb9814626b4eb8438437ce9b30a65` |
| 32768 | 16372 | 32689 | `a1795fc4f88c6144cc954d90680d8991c2494e03e1b64a711e2df8887da26465` |
| 65536 | 32740 | 65457 | `baca6763e5637f238ecd31efc61cd8629d4981742b7830f7b67560e9b46c5ba5` |
| 130944 (xl, optional) | 65452 | 130865 | `b224738195d222b314ae98da87944f8d5ea6e8676ed1ed0598eb973496d712aa` |

Computed 2026-11-30: the two tokenizer files (1B, 8B/70B) give identical prompts, so the two manifests differ only in
their `tokenizer` record. Decoding the 16384 prompt with the 8B tokenizer file gave the template, the repeated sentences,
the needle sentence and the question as described above (checked by eye on the head, the needle and the tail).

**Selection (ADR-025 amendment).** `bench.workloads.prompt_file(manifest, n)` returns the file a driver reads and the prompt
ids. A prefix-nested manifest (`natural-v1`) is returned as it is and the driver takes `ids[:n]`. For `prompt_layout:
"per-length"` it verifies `prompts[n]` (exact length, one BOS, no special id, sha256) and writes the exact prompt once to
`${BENCH_CACHE:-~/.cache/bench}/prompts/<prompt_sha256>.json` (content-addressed, re-verified on reuse, rewritten if
tampered); that file is passed to the driver as `--manifest`. The driver contract (`drivers/README.md`: read `ids`, take
`ids[:input_tokens]`) is unchanged for every engine. `run.yaml` `workload.manifest.path` is then the cache file, and
`prompt_sha256` equals `prompts[n].sha256` of the committed manifest: that hash is the identity of the prompt. A
`bench run --dry-run` of a long-prompt shape with the `fake` engine resolved the 32768 prompt this way (checked
2026-11-30; note that it creates the cache file even though it writes no result).

**Not in v1 / known limits.**
- The noise haystack is the same 24 tokens repeated: it is a speed/length workload, not a retrieval-difficulty one; how
  an engine's prefix caching, speculative or repetitive greedy output treats it is not measured (V-WL-5). Retrieval
  accuracy is not scored (performance only, brief §5.3).
- Needle value and key are one fixed pair for all lengths (one needle, one question).

**Commands.**

```
scripts/fetch-long-prompt.sh                                   # pinned RULER files into $BENCH_CACHE/long-prompt/ruler-files/<commit>/
.venv/bin/python -m bench.workloads fetch-tokenizers --stream long-prompt-v1
PYTHONPATH=src:tools .venv/bin/python -m long_prompt check-ruler   # pins + recorded strings vs the parsed RULER code
PYTHONPATH=src:tools .venv/bin/python -m long_prompt build         # manifests + index.json, byte-identical rebuild
PYTHONPATH=src:tools .venv/bin/python -m long_prompt verify        # no tokenizer, no network
```

## Capacity and cost rules (ADR-017, ADR-024)

Before a campaign the planner computes, for every cell, whether it fits, and roughly how long it takes. Code:
`src/bench/estimate.py`; command: `bench plan`. Every constant in it carries its source or the label "assumption".

**Capacity.** A cell needs resident weights + KV at the context cap + workspace, split evenly over the sockets of the
placement, against the usable memory of the tier (ADR-017):

- usable HBM is **56 GiB per socket** and usable DDR 481.03 GiB per socket, both from `configs/nodes/xeon-max-9480-2s.yaml`.
  The HBM figure is a budget (prior art, labelled `assumption`), not a measurement; the DDR figure is derived from an
  assumed even split of "about 1 TiB" over two sockets (labelled `assumption`). With `bench plan --topology` the budgets
  come from the machine's own `MemTotal` per socket instead, and the topology wins over the profile (V-CAP-1 is the cluster
  check);
- resident weights depend on the engine: llama.cpp Q8_0 is 1.118 times the file (its AMX repack buffer); TinyLlama.c Q8
  keeps a packed copy next to the file bytes (about 1.06 times the layer weights); FP32 and vLLM follow their formats;
- KV is `2 × layers × kv_heads × head_dim × bytes(kv_dtype)` per token at the cap, with the engine's KV dtype (ADR-009);
- workspace is `max(2 GiB, 8% of the weights)`, an assumption calibrated on the 70B RSS of the prior art;
- on `hybrid-*` the budget is HBM plus DDR, and TinyLlama.c Q8 must also fit in HBM what it cannot move to DDR (ADR-051): with
  `hybrid_packed: hbm` the whole packed copy, with `split` a tenth of it plus the KV cache and the classifier. The HBM budget is
  then at most the engine's own, 56 GiB per socket. The engine's work buffers (about 1 GiB) are not counted, so a cell within
  1 GiB of the limit can still be refused by the engine.

A cell that does not fit is `skip: capacity` with the numbers, in the plan and as a `skipped` row in `index.csv`. It is never
attempted. Unknown inputs (a model architecture fact that is `null`) give "capacity not verified", never a guess. Examples
from the shipped configs: no 70B cell fits `hbm-1s`; TinyLlama.c Q8 70B does not fit `hbm-2s` (the packed copy); the
weights, not the KV cache, are the limit, since 32K of context adds only 10 to 20 GiB (correction C15). The campaigns are
written so that few cells skip: `bench plan full` and `bench plan full-snc4` list 9 skips each, all TinyLlama.c 70B Q8 on two sockets of HBM.

**Cost.** A cell's wall clock is `load + prewarm + (W + R) × (prefill + decode)`, one process per cell (ADR-021). Rates
come from the prior art at 8B Q8 (decode as a fraction of the roofline per engine, tier and socket count; TTFT at 2048 and
8192 tokens) and are scaled by model size; load is `3 s per GiB + a fixed start-up (20 s, 60 s for vLLM)`, an assumption
(an upper bound from one prior 70B job). Prewarm and request counts come from the campaign's protocol (30 s, W = 1, R = 6).
Stock vLLM asked for an HBM placement is estimated with its DDR rates, because that is where its memory lands (ADR-007). The
result is an estimate within ±35% and **not a measurement**; the pilot's measured loads and rates are meant to replace the
constants (V-EST-2).

```bash
bench plan pilot                   # cells, skips with reasons, totals; capacity from the node profile
bench plan core --json             # the same as JSON
bench plan core --topology         # budgets from this machine's topology instead of the profile (use on a compute node)
bench plan full --node xeon-max-9480-2s
```

What `bench plan` printed on a laptop at the commit of this page (node profile, no topology; estimates ±35%):

| Campaign | Cells | Run | Skipped (capacity) | Estimate |
| --- | --- | --- | --- | --- |
| `pilot` | 24 | 24 | 0 | 2206 s = 0.6 node-hours |
| `core` | 288 | 288 | 0 | 160043 s = 44.5 node-hours |
| `full` | 1440 | 1431 | 9 | 780320 s = 216.8 node-hours |
| `full-snc4` | 1440 | 1431 | 9 | 780320 s = 216.8 node-hours (Quadrant rates) |
| `smoke` | 120 | 118 | 2 | 20000 s = 5.6 node-hours |

The estimate assumes one node and cells in sequence. A real campaign runs cells on several nodes at once, within the QOS
cap on simultaneous nodes (prior observation 2026-09, not verified now), so the elapsed time differs.
