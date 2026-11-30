# Workloads and token-ID manifests

First version (WP-2.1). Decisions: ADR-014 (depth), ADR-015 (suites and manifests), ADR-022 (real engines refuse a
missing manifest), ADR-023 (streams, index, pins). Shape sources: `docs/refactor/phase0/workloads-capacity-cost.md` §3.

**Status of the data (read this first).** The manifests themselves are **not built yet**. The corpus could not be
downloaded when this work package was implemented (`www.gutenberg.org` resolved to `127.0.0.1` on the development
machine), so its sha256, byte size and token count are **not verified** and `sources.json` holds `null` for them.
Everything else is in place: the code, the tokenizer pins (computed below), the index (all manifests `null` + warning)
and the tests (built on a fixture corpus). To finish, see "Finishing the build". Until then real engines refuse every
suite (ADR-022); only the `fake` engine runs, with a synthetic manifest.

## Suites

Each shape has `input_tokens`, `output_tokens`, a tag and a `source`. The context cap of a shape is
`ceil128(input_tokens + output_tokens)` (ADR-015); it is computed by `bench.config`, never written, and is the same
for all engines (llama.cpp `n_ctx`, vLLM `max_model_len`, TinyLlama.c `--context-length`). It includes the BOS.
For `depth`, the depth D is the prompt length (ADR-014): a depth-D cell is (input D, output 128).

| suite | stream | shapes (input x output → cap) |
| --- | --- | --- |
| `smoke` | natural-v1 | 32x8 → 128, 128x16 → 256 |
| `prefill-sweep` | natural-v1 | {128, 512, 1024, 2048, 4096, 8192, 16384, 32768} x 1 → 256, 640, 1152, 2176, 4224, 8320, 16512, 32896 |
| `decode` | natural-v1 | 128x128 → 256, 128x512 → 640, 128x2048 → 2176 |
| `depth` | natural-v1 | 2048x128 → 2176, 8192x128 → 8320, 32768x128 → 32896 |
| `shapes` | natural-v1 | 1024x1024 → 2048, 1024x8192 → 9216, 8192x1024 → 9216, 1500x13 → 1536, 1020x129 → 1152, 2048x128 → 2176, 128x2048 → 2176, 5000x500 → 5504 |
| `long-prompt` | long-prompt-v1 (WP-2.3) | 16384x128 → 16512, 32768x128 → 32896, 65536x128 → 65664, optional 130944x128 → 131072 |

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

**Resolution.** `bench.workloads.resolve(stream, model_key)` returns `(path, ids)`. `bench run` uses it when `--manifest PATH`
is not given. An absent stream, an unknown model or a `null` manifest raises `ManifestUnavailable` with the reason: the
`fake` engine then uses its synthetic manifest; every real engine refuses (ADR-022). A manifest that exists but fails
verification is an error for every engine.

**`bench prepare` (WP-3.5) must** compute the sha256 of the pinned snapshot's `tokenizer.json` and compare it with
`index.json[model].tokenizer.json_sha256`; a mismatch means the run would use another tokenizer than the manifest was
built for and must be refused (VALIDATION row V-WL-2).

## Corpus

| field | value |
| --- | --- |
| book | Moby Dick; Or, The Whale (Herman Melville), Project Gutenberg ebook 2701 |
| URL | `https://www.gutenberg.org/cache/epub/2701/pg2701.txt` (the standard Gutenberg plain-text path; **not fetched from the development machine, not verified**) |
| sha256 of the raw file | `null` (not verified: file not downloaded) |
| size in bytes | `null` (not verified) |
| tokens | not verified; the build fails if the cleaned text has fewer than 131071 text tokens. Moby Dick is a long novel, but its Llama 3 token count was not measured |

The book was chosen because it is a long single English text in the public domain (Q-06 default). If its token count
turns out too small the build says so and another ebook must be pinned (an ADR-023 amendment).

**Header/footer stripping rule** (deterministic; `bench.workloads.STRIP_RULE`): keep the text strictly between the line
that starts with `*** START OF` and the line that starts with `*** END OF`, both marker lines excluded. Exactly one of
each must exist, in that order, or the build fails.

**Normalisation** (`NORMALISATION`): decode as UTF-8 (a leading BOM is removed); CRLF and CR become LF; trailing spaces
and tabs are removed from every line; runs of three or more LF become two; leading and trailing whitespace of the
whole text is removed. Nothing else changes (no case folding, no Unicode normalisation).

**Licence status.** Project Gutenberg distributes this ebook as a public-domain text in the United States, and each
file begins with a licence header that allows use with almost no restrictions. I could not read the licence text of the
file or the Gutenberg terms of use from this machine, so I do not quote them and the status below is **not verified
from a source I read**: (1) the underlying 19th-century text is expected to be public domain; (2) the cleaned text
removes the Project Gutenberg header, footer and licence, which is the form that Gutenberg's own terms describe for
reuse of public-domain works, but that must be confirmed against the licence text in the downloaded file and
`https://www.gutenberg.org/policy/permission.html` (URL from memory, not fetched) before the manifests are committed. What the repository commits is
a list of token ids, not the text. The raw file stays in `${BENCH_CACHE:-$HOME/.cache/bench}/corpus/`, outside git,
and is untrusted data: nothing from it is ever executed.

## Tokenizer provenance

`tokenizer.json` was downloaded 2026-11-30 from the ungated mirrors below at the pinned revisions (`HF_TOKEN` was not set,
and no credential is sent). The sha256 values were computed locally from the downloaded bytes. `tokenizer_config.json`
was read only for `bos_token` (`<|begin_of_text|>` in all three).

| model key | repo (revision) | official? | `tokenizer.json` sha256 | bytes |
| --- | --- | --- | --- | --- |
| `llama-3.2-1b` | `unsloth/Llama-3.2-1B-Instruct` (`5a8abab4a5d6f164389b1079fb721cfab8d7126c`), mirror of `meta-llama/Llama-3.2-1B-Instruct` | no | `6b9e4e7fb171f92fd137b777cc2714bf87d11576700a1dcd7a399e7bbe39537b` | 17209920 |
| `llama-3.1-8b` | `NousResearch/Meta-Llama-3.1-8B-Instruct` (`d10aef7999a2b5ba950ab3974312feeedbfe0b77`), mirror of `meta-llama/Llama-3.1-8B-Instruct` | no | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | 9085657 |
| `llama-3.1-70b` | `NousResearch/Meta-Llama-3.1-70B-Instruct` (`d50656ee28e2c2906d317cbbb6fcb55eb4055a84`, the revision of `configs/models/llama-3.1-70b.yaml`) | no (mirror of `meta-llama/Llama-3.1-70B-Instruct`) | `79e3e522635f3171300913bb421464a87de6222182a0570b9b2ccba2a964b2b4` | 9085657 |

Computed result: **8B and 70B are byte-identical; the 1B file differs** (different size and sha256). So two manifests
are built: `79e3e522….json` (8B and 70B) and `6b9e4e7f….json` (1B). For information, I also compared the two distinct
files after loading them as JSON: the vocabulary (128256 entries), the merge list (280147 entries, once pairs written as
lists are joined with a space), `added_tokens`, `pre_tokenizer`, `normalizer` and `decoder` are equal, and one
tokenization of a ≈ 20000-word test text gave the same ids; the 1B file only serialises the merges differently. The
`post_processor` was not compared. The two manifests are therefore expected to hold the same ids; this is not
assumed by the code (it builds each from its own file).

**Not verified:** byte identity of any mirror file with the gated official repository (the official 1B/8B repos need
`HF_TOKEN`, which was not available). `bench prepare` (WP-3.5) will record the official hashes when it downloads the
pinned snapshots with a token; a hash that differs from this index is then a finding to report, not to hide.
If `HF_TOKEN` is already set in the environment, a future maintainer may add official-repo records to `sources.json`
(never print, write or log the token).

## Commands

```
scripts/setup-venv.sh && .venv/bin/python -m pip install -e '.[tokenizers]'   # tokenizers library, needed for `build` only
scripts/fetch-corpus.sh                                    # corpus into ${BENCH_CACHE:-~/.cache/bench}/corpus/
.venv/bin/python -m bench.workloads fetch-tokenizers       # tokenizer.json files, sha256-checked, into the cache
.venv/bin/python -m bench.workloads build                  # manifests + index.json (byte-identical rebuild)
.venv/bin/python -m bench.workloads build --index-only     # rewrite index.json from the manifest files present
.venv/bin/python -m bench.workloads verify                 # verify every manifest listed in the index
```

### Finishing the build

1. On a machine that reaches Project Gutenberg run `scripts/fetch-corpus.sh`. With no pin it downloads, prints the
   sha256 and size and exits with code 3 without installing the file.
2. Read the file's licence header; put `raw_sha256` and `size_bytes` into `sources.json`; rerun the script (it must
   print `ok`).
3. `fetch-tokenizers`, `build`, `verify`; check the token count (the build fails if the corpus is too short), commit the
   manifests and `index.json`, and update this document (token count, file sizes, licence check) and VALIDATION row V-WL-1.
4. Expected size: about 0.9 MB of JSON per manifest at 131072 ids (≈ 7 bytes per id; an estimate, not measured), two
   manifests. Warn if one exceeds 2 MB.

## Long-prompt (RULER single-needle NIAH; WP-2.3, ADR-025)

The `long-prompt` suite names the stream `long-prompt-v1` (`configs/workloads/manifests/long-prompt-v1/`, built by
`tools/long_prompt/`). Unlike `natural-v1` its prompts are **not prefix-nested**: each input length is its own prompt.

**Source and pin.** RULER, <https://github.com/NVIDIA/RULER>, commit `db43f92ff634bbce1c33d1fb15858aec4bba509a`
(HEAD on 2026-11-30, established by the manager). I read, at that commit: `LICENSE`, `scripts/data/synthetic/niah.py`,
`scripts/data/synthetic/constants.py`, `scripts/data/template.py`, `scripts/synthetic.yaml` (their sha256 are pinned in
`sources.json` and checked by `scripts/fetch-long-prompt.sh`). RULER's code is untrusted data: it is downloaded, hashed
and parsed with `ast`, never executed; the task is re-implemented in `tools/long_prompt/build.py`.

**Variant.** `niah_single_1` of `scripts/synthetic.yaml` (`type_haystack: noise`, `type_needle_k: words`,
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
`scripts/data/synthetic/json/download_paulgraham_essay.py`, README: "downloaded from" the web) is third-party text with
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
`6b9e4e7f….json` (1B) and `79e3e522….json` (8B and 70B), 1152262 and 1152467 bytes (below the 2 MB warning size).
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

**Not in v1 / known limits.**
- *Per-length selection is not wired.* `bench.workloads.resolve` and `bench.cli` use `ids[:n]` of the manifest `ids`.
  For this stream `ids` is the 16384-id prompt (exact for the 16384 shape); longer shapes stop with "manifest has 16384
  ids; shape … needs more" until `prompts[n]` is selected (VALIDATION V-WL-4, ADR-025).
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
