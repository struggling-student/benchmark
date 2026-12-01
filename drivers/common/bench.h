/* The shared timing core of the native drivers (drivers/README.md, contract 1.1).
 *
 * One engine-neutral loop for every native driver: command line, token-ID manifest and its sha256, load and prewarm
 * markers (ADR-013), the W + R request loop with one CLOCK_MONOTONIC stamp per generated token (ADR-003), the control
 * pipe between requests (ADR-016), the greedy argmax, and the four output files (requests.jsonl, markers.jsonl,
 * clock.json, engine/driver.json). A driver fills a BenchEngine with its engine's calls and returns bench_main().
 *
 * Port of TinyLlama.c@6647545:tools/xengine70/bench.h (same argmax, same "first token after the first argmax" rule),
 * extended with per-token stamps, markers, the realtime anchor, prewarm and the control pipe.
 *
 * Plain C11 with POSIX; usable from C++ (WP-3.2) through the extern "C" block below. No dependencies. */
#ifndef BENCH_DRIVER_COMMON_H
#define BENCH_DRIVER_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BENCH_CONTRACT_VERSION "1.2"     /* drivers/README.md */
#define BENCH_TRACE_SCHEMA_VERSION "1.0" /* bench.trace.TRACE_SCHEMA_VERSION */
#define BENCH_CLOCK "CLOCK_MONOTONIC"

/* Exit codes, drivers/README.md §5. */
enum {
  BENCH_EXIT_OK = 0,
  BENCH_EXIT_INTERNAL = 1,
  BENCH_EXIT_USAGE = 2,
  BENCH_EXIT_INPUT = 3,
  BENCH_EXIT_ENGINE = 4,
  BENCH_EXIT_PIPE = 5,
  BENCH_EXIT_COUNT = 6,
  BENCH_EXIT_WRITE = 7
};

/* ---- clocks and argmax ------------------------------------------------------------------------------------------ */

/* Integer nanoseconds of CLOCK_MONOTONIC / CLOCK_REALTIME. A failing clock_gettime ends the process with code 1. */
uint64_t bench_monotonic_ns(void);
uint64_t bench_realtime_ns(void);

/* Greedy decoding: the first index of the maximum (strict >), as TinyLlama.c@6647545:tools/xengine70/bench.h.
   Returns -1 when any logit is NaN or infinite (review F17): the caller fails the request with exit 4. */
int bench_argmax(const float *logits, int n);

/* ---- SHA-256 (FIPS 180-4) --------------------------------------------------------------------------------------- */

typedef struct {
  uint32_t state[8];
  uint64_t length; /* bytes hashed so far */
  unsigned char block[64];
  size_t used;
} BenchSha256;

void bench_sha256_init(BenchSha256 *sha);
void bench_sha256_update(BenchSha256 *sha, const void *data, size_t size);
void bench_sha256_final(BenchSha256 *sha, unsigned char digest[32]);
/* Lower-case hex of the sha256 of `size` bytes; `hex` holds 65 chars (NUL included). */
void bench_sha256_hex(const void *data, size_t size, char hex[65]);
/* The prompt hash of ADR-015: sha256 of the little-endian uint32 bytes of ids[0..count). */
void bench_prompt_sha256(const int32_t *ids, size_t count, char hex[65]);

/* ---- JSON ------------------------------------------------------------------------------------------------------- */

/* A small streaming writer. Members of an object are written as bench_json_key() followed by one value. Strings are
 * escaped; invalid UTF-8 bytes become \u00XX so the output is always valid JSON. `pretty` indents by two spaces. */
typedef struct {
  FILE *file;
  int pretty;
  int depth;
  int after_key;
  int failed; /* set when a nesting limit is exceeded; write errors show in ferror(file) */
  unsigned char count[64]; /* members written so far per level (saturating) */
} BenchJson;

void bench_json_init(BenchJson *json, FILE *file, int pretty);
void bench_json_object_begin(BenchJson *json);
void bench_json_object_end(BenchJson *json);
void bench_json_array_begin(BenchJson *json);
void bench_json_array_end(BenchJson *json);
void bench_json_key(BenchJson *json, const char *key);
void bench_json_string(BenchJson *json, const char *value); /* NULL writes null */
void bench_json_int(BenchJson *json, long long value);
void bench_json_uint(BenchJson *json, unsigned long long value);
void bench_json_double(BenchJson *json, double value); /* a non-finite value writes null */
void bench_json_bool(BenchJson *json, int value);
void bench_json_null(BenchJson *json);
/* Writes `text` escaped as the body of a JSON string (no quotes). */
void bench_json_escape(FILE *file, const char *text);

/* Reads the `ids` array of a token-ID manifest (a JSON object, ADR-015): every element an integer in
 * [0, INT32_MAX]. Returns 0, or -1 with a message in `error`. The caller frees *ids. */
int bench_read_manifest_ids(const char *path, int32_t **ids, size_t *count, char *error, size_t error_size);

/* ---- the driver ------------------------------------------------------------------------------------------------- */

enum { BENCH_PERF_CYCLE_MAX = 64 };

/* The common options of drivers/README.md §1, parsed and checked. */
typedef struct {
  const char *run_id, *model, *manifest, *manifest_sha256, *output_dir, *control_pipe; /* control_pipe may be NULL */
  long input_tokens, output_tokens, context_cap, warmup_requests, measured_requests, threads;
  long prefill_batch; /* 0 when --prefill-batch is absent */
  double prewarm_seconds;
  const char *perf_cycle_text;
  const char *perf_cycle[BENCH_PERF_CYCLE_MAX]; /* "mem", "compute" or "none" */
  int perf_cycle_length;
  int argc;
  char **argv;
} BenchOptions;

/* What the engine reports once loaded. */
typedef struct {
  int vocab_size;       /* logits per row; prompt ids must be below it */
  int max_batch;        /* tokens per prefill forward pass (the resolved prefill batch) */
  int context;          /* positions the engine allocated; must equal --context-cap */
  int threads;          /* compute threads per rank actually started; -1 when the engine does not say */
  const char *kv_dtype; /* "f32", "f16", "bf16"; NULL when unknown */
} BenchModelInfo;

/* An engine behind the loop. Every callback receives `context`. Error callbacks write a message into (error, size).
 * Callbacks marked "may be NULL" are optional. */
typedef struct {
  const char *name, *version, *source; /* engine/driver.json "driver" */
  void *context;
  /* An engine option `--name value` that is not a common option: return 1 when consumed, 0 when unknown, -1 when the
   * value is bad. May be NULL (no engine options). */
  int (*option)(void *context, const char *name, const char *value, char *error, size_t size);
  /* Before load: apply --threads, --prefill-batch and the like. Returns an exit code (0 = go on). May be NULL. */
  int (*configure)(void *context, const BenchOptions *options, char *error, size_t size);
  /* Load the model with the context cap. Returns an exit code (0, or BENCH_EXIT_ENGINE). An engine that exits the
   * process on failure is handled too (see failure below). */
  int (*load)(void *context, const BenchOptions *options, BenchModelInfo *info, char *error, size_t size);
  /* Forward `count` (1..max_batch) tokens at positions pos..pos+count-1. With want_logits, return the logits of the
   * last row (vocab_size floats, valid until the next call); else NULL is fine. */
  const float *(*prefill)(void *context, const int32_t *ids, int count, int pos, int want_logits);
  /* Forward one token at `pos` and return its logits. */
  const float *(*decode)(void *context, int32_t token, int pos);
  /* Empty the KV cache before a request. May be NULL (the engine restarts at position 0 by itself). */
  void (*reset)(void *context);
  /* Untimed evidence after the last request (e.g. KV placement); `positions` were written. Returns an exit code.
   * May be NULL. */
  int (*after_requests)(void *context, int positions, char *error, size_t size);
  /* The value of driver.json "engine" (one JSON value). May be NULL (null is written). */
  void (*describe_engine)(void *context, BenchJson *json);
  /* Extra members (key + value pairs) of driver.json "resolved". May be NULL. */
  void (*describe_resolved)(void *context, BenchJson *json);
  /* Engine self-reports and teardown, once, at the end. `process_ending` is 1 when the process is being ended by an
   * engine failure (do not free engine state then). May be NULL. */
  void (*finish)(void *context, int exit_code, int process_ending);
  /* The message of an engine failure that called exit() inside the engine, or NULL. May be NULL. */
  const char *(*failure)(void *context);
} BenchEngine;

/* Adds a line to driver.json "notes" (printf format). Safe to call from callbacks. */
void bench_note(const char *format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 1, 2)))
#endif
    ;

/* Runs the whole contract and returns the exit code for main(). If the engine ends the process with exit() (for
 * example TinyLlama.c's fail()), an atexit handler writes what the driver has, calls finish(…, 1) and ends the
 * process with BENCH_EXIT_ENGINE. */
int bench_main(int argc, char **argv, BenchEngine *engine);

#ifdef __cplusplus
}
#endif

#endif
