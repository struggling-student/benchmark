/* TinyLlama.c driver (drivers/README.md, ADR-006): the shared timing core (drivers/common) on TinyLlama.c's runtime API.
 *
 * Built by drivers/CMakeLists.txt from the source files of a pinned TinyLlama.c tree, without touching it: linked with
 * src/model/format_fp32.c it is tinyllama_driver_fp32 (the engine of `run`), with src/model/format_q8.c it is
 * tinyllama_driver_q8 (the engine of `runq`); engine_q8 tells them apart at run time.
 *
 * Engine calls (src/core/runtime.h at c5c73e3): engine_load_context (context = --context-cap), engine_forward_batch for
 * the prompt in microbatches of engine_max_batch(), engine_forward for each decode step, engine_kv_stats after the last
 * request. There is no KV reset: every request restarts at position 0 and overwrites the cache (runtime.h:109-110, the
 * caller-controlled positions of the API), exactly as TinyLlama.c@6647545:tools/xengine70/native_c.c did.
 *
 * Placement and execution are TinyLlama.c's own LLAMA_* variables, set by the harness (brief §6.2). The driver sets
 * only LLAMA_THREADS (from --threads) and LLAMA_PREFILL_BATCH (from --prefill-batch), refuses a conflicting value, and
 * records every LLAMA_* value in engine/driver.json. TinyLlama.c's own schema-v2 report (src/app/report.c, linked into
 * the driver) is written to engine/placement_report.json as placement evidence (topology, teams, regions, KV,
 * placement plan, build flags). */
#include "app/app.h"
#include "kernels/kernels.h"
#include "model/loader.h"
#include "model/tp.h"
#include "system/workers.h"

#include "bench.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif
#ifndef BUILD_MODE
#define BUILD_MODE "unknown"
#endif
#ifndef BUILD_FLAGS
#define BUILD_FLAGS "unknown"
#endif
#ifndef BENCH_TINYLLAMA_COMMIT
#define BENCH_TINYLLAMA_COMMIT ""
#endif

_Static_assert(sizeof(int) == sizeof(int32_t), "the engine takes int token ids");

extern char **environ;

/* The two globals src/app/report.c reads (defined in src/app/app.c, which the driver does not link). */
Options options;
Model model;

#define REPORT_NAME "placement_report.json"

typedef struct {
  char report_path[PATH_MAX];
  int report_ok;
  int load_started, loaded;
  KvStats kv;
  int kv_ready, kv_verify, kv_positions;
  const char *set_by_driver[2];
  int set_count;
} Tl;

static const char *program_name(void) {
  return engine_q8 ? "tinyllama_driver_q8" : "tinyllama_driver_fp32";
}

/* The K/V cache type the engine runs, in this contract's names; NULL when it was asked for one and cannot say. */
static const char *kv_dtype_used(void) {
#ifdef BENCH_HAS_KERNELS_KV_DTYPE_NAME
  const char *name = kernels_kv_dtype_name();
  return name && !strcmp(name, "fp32") ? "f32" : name;
#else /* a tree from before LLAMA_KV_DTYPE has only the FP32 cache */
  return getenv("LLAMA_KV_DTYPE") ? NULL : "f32";
#endif
}

/* The weights W8A8 decode reads, after any fallback at load ("rows" or "packed"); NULL when the engine cannot say. */
static const char *q8_decode_used(void) {
#ifdef BENCH_HAS_K_Q8_DECODE_NAME
  return engine_q8 ? k_q8_decode_name() : NULL;
#else
  return NULL;
#endif
}

/* Sets `name` from a driver option, refusing an environment value that says otherwise. */
static int set_knob(Tl *tl, const char *name, const char *option, long value, char *error, size_t size) {
  const char *current = getenv(name);
  if (current && *current) {
    char *end;
    errno = 0;
    long given = strtol(current, &end, 10);
    if (errno || *end || given != value) {
      snprintf(error, size, "%s=%s in the environment conflicts with %s %ld", name, current, option, value);
      return BENCH_EXIT_USAGE;
    }
    return 0;
  }
  char text[32];
  snprintf(text, sizeof(text), "%ld", value);
  if (setenv(name, text, 1)) {
    snprintf(error, size, "cannot set %s: %s", name, strerror(errno));
    return BENCH_EXIT_INTERNAL;
  }
  tl->set_by_driver[tl->set_count++] = name;
  return 0;
}

static int tl_configure(void *context, const BenchOptions *o, char *error, size_t size) {
  Tl *tl = context;
  const char *profile = getenv("LLAMA_PROFILE");
  if (profile && *profile && strcmp(profile, "0")) {
    snprintf(error, size, "LLAMA_PROFILE=%s: the driver does not support the engine profile (it would time inside "
                          "the measured windows)", profile);
    return BENCH_EXIT_USAGE;
  }
  const char *app_only[] = {"LLAMA_BENCH_PREWARM_SECONDS", "LLAMA_TOKENS_OUT"};
  for (size_t i = 0; i < sizeof(app_only) / sizeof(*app_only); i++)
    if (getenv(app_only[i]))
      bench_note("%s is read only by TinyLlama.c's run/runq app; the driver ignores it (prewarm: --prewarm-seconds; "
                 "tokens: requests.jsonl)", app_only[i]);
  int code = set_knob(tl, "LLAMA_THREADS", "--threads", o->threads, error, size);
  if (code)
    return code;
  if (o->prefill_batch)
    code = set_knob(tl, "LLAMA_PREFILL_BATCH", "--prefill-batch", o->prefill_batch, error, size);
  else if (getenv("LLAMA_PREFILL_BATCH"))
    bench_note("LLAMA_PREFILL_BATCH=%s comes from the environment (no --prefill-batch)", getenv("LLAMA_PREFILL_BATCH"));
  if (code)
    return code;
  if (snprintf(tl->report_path, sizeof(tl->report_path), "%s/engine/" REPORT_NAME, o->output_dir) >=
      (int)sizeof(tl->report_path)) {
    snprintf(error, size, "--output-dir is too long");
    return BENCH_EXIT_USAGE;
  }
  return 0;
}

static int tl_load(void *context, const BenchOptions *o, BenchModelInfo *info, char *error, size_t size) {
  Tl *tl = context;
  (void)error;
  (void)size;
  /* What report.c prints under "model" and "parameters". */
  options.checkpoint = o->model;
  options.tokenizer = NULL;
  options.mode = "bench-driver";
  options.context = (int)o->context_cap;
  options.steps = (int)o->context_cap;
  options.generation_length = (int)o->output_tokens;
  options.temperature = 0.0f;
  options.topp = 0.0f;
  options.no_text = 1;
  /* report.c gives up the whole process (_Exit) when it cannot create its file: only point it at a writable one. */
  FILE *probe = fopen(tl->report_path, "w");
  if (probe) {
    fclose(probe);
    tl->report_ok = 1;
    options.json = tl->report_path;
  } else
    bench_note("cannot create engine/%s (%s): no engine report", REPORT_NAME, strerror(errno));
  tl->load_started = 1;
  engine_load_context(&model, o->model, (int)o->context_cap); /* fail() ends the process: exit 4 via bench.c */
  tl->loaded = 1;
  info->vocab_size = model.config.vocab_size;
  info->max_batch = engine_max_batch(&model);
  info->context = model.config.seq_len;
  info->kv_dtype = kv_dtype_used();
  info->threads = -1;
  for (int t = 0; t < pool_summary_count(); t++) {
    int threads = pool_summary(t)->threads;
    if (t == 0)
      info->threads = threads;
    else if (threads != info->threads) {
      bench_note("teams have different sizes (team 0: %d, team %d: %d); resolved.threads is null", info->threads, t,
                 threads);
      info->threads = -1;
      break;
    }
  }
  if (info->threads > 0 && info->threads != o->threads)
    bench_note("the engine started %d threads per team, --threads %ld", info->threads, o->threads);
  if (o->prefill_batch && info->max_batch != o->prefill_batch)
    bench_note("--prefill-batch %ld resolved to %d (the engine caps it at the context)", o->prefill_batch,
               info->max_batch);
  return 0;
}

static const float *tl_prefill(void *context, const int32_t *ids, int count, int pos, int want_logits) {
  (void)context;
  /* As TinyLlama.c's run_sequence (src/app/app.c): ALL storage when LLAMA_PREFILL_LOGITS=all, then the last row. */
  LogitsWanted want = model.prefill_logits == LOGITS_ALL ? LOGITS_ALL : want_logits ? LOGITS_LAST : LOGITS_NONE;
  float *logits = engine_forward_batch(&model, (const int *)ids, count, pos, want);
  if (!want_logits)
    return NULL;
  if (want == LOGITS_ALL && logits)
    logits += (size_t)(count - 1) * (size_t)model.config.vocab_size;
  return logits;
}

static const float *tl_decode(void *context, int32_t token, int pos) {
  (void)context;
  return engine_forward(&model, token, pos);
}

static int tl_after_requests(void *context, int positions, char *error, size_t size) {
  Tl *tl = context;
  (void)error;
  (void)size;
  const char *verify = getenv("LLAMA_KV_VERIFY"); /* as the app's kv_snapshot: verify unless LLAMA_KV_VERIFY=0 */
  tl->kv_verify = !(verify && !strcmp(verify, "0"));
  tl->kv_positions = positions;
  /* Fails (exit 4) when strict placement is on and a cache page sits on the wrong node (runtime.h:122-124). */
  engine_kv_stats(&model, positions, tl->kv_verify, &tl->kv);
  tl->kv_ready = 1;
  metrics.kv_final = tl->kv;
  metrics.kv_final_ready = 1;
  if (!tl->kv.verified)
    bench_note("KV placement not verified by the engine (verified=false: no placement query on this topology or "
               "placement mode)");
  return 0;
}

static void kv_json(const Tl *tl, BenchJson *json) {
  if (!tl->kv_ready) {
    bench_json_null(json);
    return;
  }
  const KvStats *k = &tl->kv;
  bench_json_object_begin(json);
  bench_json_key(json, "positions");
  bench_json_int(json, tl->kv_positions);
  bench_json_key(json, "verify_requested");
  bench_json_bool(json, tl->kv_verify);
  bench_json_key(json, "reserved_bytes");
  bench_json_uint(json, k->reserved_bytes);
  bench_json_key(json, "active_bytes");
  bench_json_uint(json, k->active_bytes);
  bench_json_key(json, "resident_bytes");
  if (k->verified)
    bench_json_uint(json, k->resident_bytes);
  else
    bench_json_null(json);
  bench_json_key(json, "node");
  if (k->node >= 0)
    bench_json_int(json, k->node);
  else
    bench_json_null(json);
  bench_json_key(json, "verified");
  bench_json_bool(json, k->verified);
  bench_json_key(json, "full");
  bench_json_bool(json, k->full);
  bench_json_key(json, "pages_queried");
  bench_json_uint(json, k->pages_queried);
  bench_json_key(json, "pages_wrong_node");
  bench_json_uint(json, k->pages_wrong_node);
  bench_json_key(json, "pages_missing");
  bench_json_uint(json, k->pages_missing);
  bench_json_key(json, "bf16_copy_reserved_bytes");
  bench_json_uint(json, k->bf16_reserved_bytes);
  bench_json_object_end(json);
}

static void tl_describe_engine(void *context, BenchJson *json) {
  Tl *tl = context;
  bench_json_object_begin(json);
  bench_json_key(json, "name");
  bench_json_string(json, "TinyLlama.c");
  bench_json_key(json, "commit");
  bench_json_string(json, BENCH_TINYLLAMA_COMMIT[0] ? BENCH_TINYLLAMA_COMMIT : NULL);
  bench_json_key(json, "program");
  bench_json_string(json, program_name());
  bench_json_key(json, "engine_of");
  bench_json_string(json, engine_q8 ? "runq" : "run");
  bench_json_key(json, "precision");
  bench_json_string(json, tl->load_started ? engine_precision() : NULL);
  bench_json_key(json, "checkpoint_format");
  if (tl->loaded)
    bench_json_int(json, model.config.format);
  else
    bench_json_null(json);
  bench_json_key(json, "group_size");
  if (tl->loaded)
    bench_json_int(json, engine_group_size());
  else
    bench_json_null(json);
  bench_json_key(json, "build_mode");
  bench_json_string(json, BUILD_MODE);
  bench_json_key(json, "build_flags");
  bench_json_string(json, BUILD_FLAGS);
  bench_json_key(json, "compiler");
  bench_json_string(json, __VERSION__);
  bench_json_key(json, "report");
  bench_json_string(json, tl->report_ok ? "engine/" REPORT_NAME : NULL);
  bench_json_key(json, "kv");
  kv_json(tl, json);
  bench_json_object_end(json);
}

static int compare_strings(const void *a, const void *b) {
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static void tl_describe_resolved(void *context, BenchJson *json) {
  Tl *tl = context;
  bench_json_key(json, "sockets");
  if (metrics.runtime_ready)
    bench_json_int(json, metrics.sockets ? metrics.sockets : 1);
  else
    bench_json_null(json);
  bench_json_key(json, "placement");
  bench_json_string(json, tl->load_started ? placement_active() : NULL);
  bench_json_key(json, "precision");
  bench_json_string(json, tl->load_started ? engine_precision() : NULL);
  bench_json_key(json, "kernels");
  bench_json_string(json, kernels_name());
  bench_json_key(json, "attention");
  bench_json_string(json, kernels_name() ? kernels_attention_name() : NULL);
  bench_json_key(json, "q8_decode");
  bench_json_string(json, tl->loaded ? q8_decode_used() : NULL);
  bench_json_key(json, "prefill_gemm");
  if (tl->loaded)
    bench_json_bool(json, model.prefill_gemm);
  else
    bench_json_null(json);
  bench_json_key(json, "prefill_kernel");
  bench_json_string(json, tl->loaded && model.prefill_gemm ? model.prefill_kernel : NULL);
  bench_json_key(json, "prefill_logits");
  bench_json_string(json, tl->loaded ? (model.prefill_logits == LOGITS_ALL ? "all" : "last") : NULL);
  bench_json_key(json, "kv_reset");
  bench_json_string(json, "each request restarts at position 0 and overwrites the cache (no reset call in the API)");
  bench_json_key(json, "teams");
  bench_json_array_begin(json);
  for (int t = 0; t < pool_summary_count(); t++) {
    const TeamSummary *team = pool_summary(t);
    bench_json_object_begin(json);
    bench_json_key(json, "index");
    bench_json_int(json, team->index);
    bench_json_key(json, "threads");
    bench_json_int(json, team->threads);
    bench_json_key(json, "pinned");
    bench_json_bool(json, team->pinned);
    bench_json_key(json, "affinity_verified");
    bench_json_bool(json, team->verified);
    bench_json_object_end(json);
  }
  bench_json_array_end(json);
  /* Every LLAMA_* variable as the engine saw it, sorted by name. */
  const char *names[512];
  int count = 0;
  for (char **e = environ; e && *e && count < (int)(sizeof(names) / sizeof(*names)); e++)
    if (!strncmp(*e, "LLAMA_", 6))
      names[count++] = *e;
  qsort(names, (size_t)count, sizeof(*names), compare_strings);
  bench_json_key(json, "llama_env");
  bench_json_object_begin(json);
  for (int i = 0; i < count; i++) {
    const char *equals = strchr(names[i], '=');
    char key[256];
    size_t n = equals ? (size_t)(equals - names[i]) : strlen(names[i]);
    if (n >= sizeof(key))
      n = sizeof(key) - 1;
    memcpy(key, names[i], n);
    key[n] = 0;
    bench_json_key(json, key);
    bench_json_string(json, equals ? equals + 1 : "");
  }
  bench_json_object_end(json);
  bench_json_key(json, "llama_env_set_by_driver");
  bench_json_array_begin(json);
  for (int i = 0; i < tl->set_count; i++)
    bench_json_string(json, tl->set_by_driver[i]);
  bench_json_array_end(json);
}

static void tl_finish(void *context, int exit_code, int process_ending) {
  Tl *tl = context;
  if (!tl->load_started)
    return;
  metrics.completed = exit_code == BENCH_EXIT_OK;
  if (options.json)
    write_report();
  if (!process_ending && tl->loaded)
    engine_free(&model);
}

static const char *tl_failure(void *context) {
  (void)context;
  return failure_message[0] ? failure_message : NULL;
}

int main(int argc, char **argv) {
  static Tl tl;
  BenchEngine engine = {
      .name = program_name(),
      .version = "1.0",
      .source = "drivers/tinyllama_driver.c",
      .context = &tl,
      .option = NULL,
      .configure = tl_configure,
      .load = tl_load,
      .prefill = tl_prefill,
      .decode = tl_decode,
      .reset = NULL,
      .after_requests = tl_after_requests,
      .describe_engine = tl_describe_engine,
      .describe_resolved = tl_describe_resolved,
      .finish = tl_finish,
      .failure = tl_failure,
  };
  bench_note("TinyLlama.c's own report is engine/" REPORT_NAME " (src/app/report.c run in the driver): its runtime, "
             "topology, teams, regions, kv and placement_plan sections are the placement evidence; its tokens and "
             "timing sections are not kept by the driver (the trace is requests.jsonl)");
  bench_note("the prompt ids are checked against the vocabulary after load (TinyLlama.c reports the vocabulary once "
             "the checkpoint is open)");
  return bench_main(argc, argv, &engine);
}
