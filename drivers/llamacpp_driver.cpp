/* llama.cpp driver (drivers/README.md, ADR-005, ADR-030): the shared timing core (drivers/common) on libllama.
 *
 * Built by drivers/CMakeLists.txt against a pinned llama.cpp tree (b12864 = 2924a0e2, ADR-002) without touching it;
 * scripts/build-llamacpp.sh records the build. Citations below are llama.cpp@2924a0e:<path>:<line>.
 *
 * Engine calls (include/llama.h): llama_model_load_from_file (540), llama_init_from_model (564) with n_ctx = the
 * context cap, the extended batch API llama_batch_ext_* + llama_process(LLAMA_PROCESS_TYPE_DECODE) (1031-1113; the old
 * llama_batch_get_one/llama_decode are deprecated, 969-1017, correction C4), llama_get_logits_ith(-1) for the last row
 * (1157), llama_memory_clear before each request (782), and a strict ggml threadpool attached with
 * llama_attach_threadpool (519) as TinyLlama.c@6647545:tools/xengine70/native_cpp.cpp:50-60. Greedy decoding is the
 * core's own argmax over the logits; EOS is ignored; the core asks for exactly --output-tokens tokens.
 *
 * Engine options (ADR-030 item 1; the values are llama.cpp's CLI spellings, common/arg.cpp):
 *   --flash-attn on|off|auto       llama_context_params.flash_attn_type (llama.h:193-197, 392; arg.cpp:1746-1760)
 *   --cache-type-k T, --cache-type-v T
 *                                  type_k / type_v (llama.h:406-407); T is one of llama.cpp's KV cache types
 *                                  (common/arg.cpp:281-292), named by ggml_type_name
 *   --load-mode M                  llama_model_params.load_mode (llama.h:208-215, 340); M as `-lm`
 *                                  (common/arg.cpp:2678-2693): auto, none, mmap, mlock, mmap+mlock, dio
 *   --repack 0|1                   llama_model_params.use_extra_bufts (llama.h:364), the extra buffer types that hold
 *                                  repacked weights (AMX on an AMX build); the CLI's --repack/-nr (arg.cpp:2418-2424)
 *   --prefill-ubatch N             n_ubatch (llama.h:380); --prefill-batch (common option) is n_batch (379)
 * An absent option keeps libllama's default (llama-context.cpp:4410-4450, llama-model.cpp:3631-3649), recorded as such.
 *
 * Placement is the harness's (numactl, ADR-011): no llama_numa_init, no OMP_* (GGML_OPENMP=OFF). The threadpool's
 * strict cpumask is the process's allowed CPU set (sched_getaffinity, Linux), so ggml pins one thread per CPU of the
 * set the harness chose; the driver never chooses CPUs itself.
 *
 * Outside the timed windows the driver writes llama.cpp's log (engine/llama.log), its system info
 * (engine/system_info.txt) and the buffer lines (engine/llama_buffers.txt). Inside them (t_submit .. t_done) the
 * driver's own code does no I/O and no allocation: prompt batches are built at load, the decode batch is reused, and
 * llama.cpp's log goes to a buffer allocated before load. libllama itself allocates inside llama_process (for example
 * its batch allocator, src/llama-batch.cpp:28) and in llama_batch_ext_add_token (one unordered_set per entry,
 * src/llama-batch.h:127); that is the engine's cost and part of what is measured. */
#include "bench.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama.h"

#if defined(__linux__)
#include <sched.h>
#endif

#include <cerrno>
#include <climits>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifndef BENCH_LLAMACPP_COMMIT
#define BENCH_LLAMACPP_COMMIT ""
#endif

namespace {

constexpr const char *kProgram = "llamacpp_driver";
constexpr size_t kLogCapacity = size_t(8) << 20; /* bytes of llama.cpp log kept in memory */

/* llama.cpp's KV cache types (common/arg.cpp:281-292), matched by ggml_type_name as the CLI does (arg.cpp:294-300). */
const ggml_type kKvTypes[] = {GGML_TYPE_F32,  GGML_TYPE_F16,  GGML_TYPE_BF16,   GGML_TYPE_F8_E4M3, GGML_TYPE_Q8_0,
                              GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_0,    GGML_TYPE_Q5_1};

/* `-lm` values (common/arg.cpp:2686-2692; llama.h:208-215). llama_load_mode_from_str aborts on an unknown string
 * (src/llama.cpp:68-76), so the driver matches the names itself. */
struct LoadModeName {
  const char *name;
  llama_load_mode mode;
};
const LoadModeName kLoadModes[] = {{"auto", LLAMA_LOAD_MODE_AUTO},   {"none", LLAMA_LOAD_MODE_NONE},
                                   {"mmap", LLAMA_LOAD_MODE_MMAP},   {"mlock", LLAMA_LOAD_MODE_MLOCK},
                                   {"mmap+mlock", LLAMA_LOAD_MODE_MMAP_MLOCK},
                                   {"dio", LLAMA_LOAD_MODE_DIRECT_IO}};

struct PromptBatch {
  int pos, count, want_logits;
  llama_batch_ext *batch;
};

struct Lc {
  /* engine options; "given" = passed on the command line */
  bool fa_given = false, ctk_given = false, ctv_given = false, lm_given = false, repack_given = false;
  bool ubatch_given = false;
  llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
  ggml_type type_k = GGML_TYPE_F16, type_v = GGML_TYPE_F16;
  llama_load_mode load_mode = LLAMA_LOAD_MODE_AUTO;
  bool repack = true;
  long prefill_ubatch = 0;

  /* the run */
  const BenchOptions *options = nullptr;
  std::vector<int> cpus;           /* the strict cpumask, in CPU order; empty = no mask */
  bool affinity_known = false;     /* sched_getaffinity available and read */
  int allowed_cpus = -1;
  ggml_threadpool_params tpp{};
  bool tpp_ready = false;
  llama_model *model = nullptr;
  llama_context *ctx = nullptr;
  ggml_threadpool *pool = nullptr;
  llama_batch_ext *decode_batch = nullptr, *scratch_batch = nullptr;
  std::vector<PromptBatch> prompt_batches;
  std::vector<int32_t> prompt;
  int vocab = 0, next_pos = 0;
  uint32_t n_ctx = 0, n_batch = 0, n_ubatch = 0;
  int threads = -1, threads_batch = -1;
  bool loaded = false, context_padded = false;
  std::string model_desc;
  uint64_t model_bytes = 0, model_params = 0;
  int n_ctx_train = 0, n_layer = 0;
  std::vector<std::string> devices;
  char failure[512] = "";

  /* llama.cpp's log: kept in memory, echoed to stderr only while loading (no I/O in the timed windows) */
  std::mutex log_lock;
  char *log = nullptr;
  size_t log_used = 0, log_dropped = 0;
  bool log_echo = true;
  ggml_log_level log_level = GGML_LOG_LEVEL_INFO; /* level of the line a CONT piece continues */
};

void on_log(ggml_log_level level, const char *text, void *user) {
  Lc *lc = static_cast<Lc *>(user);
  if (!text)
    return;
  size_t n = std::strlen(text);
  std::lock_guard<std::mutex> guard(lc->log_lock);
  if (level != GGML_LOG_LEVEL_CONT)
    lc->log_level = level;
  if (lc->log_echo && lc->log_level >= GGML_LOG_LEVEL_INFO) /* debug lines go to engine/llama.log only */
    std::fputs(text, stderr);
  if (lc->log && lc->log_used + n <= kLogCapacity) {
    std::memcpy(lc->log + lc->log_used, text, n);
    lc->log_used += n;
  } else {
    lc->log_dropped += n;
  }
}

std::string log_text(Lc *lc) {
  std::lock_guard<std::mutex> guard(lc->log_lock);
  return lc->log ? std::string(lc->log, lc->log_used) : std::string();
}

std::vector<std::string> log_lines(Lc *lc, const char *needle) {
  std::vector<std::string> lines;
  std::string text = log_text(lc);
  size_t start = 0;
  while (start < text.size()) {
    size_t end = text.find('\n', start);
    if (end == std::string::npos)
      end = text.size();
    std::string line = text.substr(start, end - start);
    if (line.find(needle) != std::string::npos)
      lines.push_back(line);
    start = end + 1;
  }
  return lines;
}

void fail(Lc *lc, const char *format, ...) {
  if (lc->failure[0])
    return; /* keep the first failure */
  va_list args;
  va_start(args, format);
  std::vsnprintf(lc->failure, sizeof(lc->failure), format, args);
  va_end(args);
  bench_note("engine error: %s", lc->failure);
}

const char *flash_attn_text(llama_flash_attn_type type) {
  switch (type) {
  case LLAMA_FLASH_ATTN_TYPE_ENABLED:
    return "on";
  case LLAMA_FLASH_ATTN_TYPE_DISABLED:
    return "off";
  case LLAMA_FLASH_ATTN_TYPE_AUTO:
    return "auto";
  }
  return nullptr;
}

const char *load_mode_text(llama_load_mode mode) {
  for (const auto &entry : kLoadModes)
    if (entry.mode == mode)
      return entry.name;
  return nullptr;
}

/* ---- engine options --------------------------------------------------------------------------------------------- */

int lc_option(void *context, const char *name, const char *value, char *error, size_t size) {
  Lc *lc = static_cast<Lc *>(context);
  auto twice = [&](bool &given) {
    if (given) {
      std::snprintf(error, size, "%s given twice", name);
      return true;
    }
    given = true;
    return false;
  };
  if (!std::strcmp(name, "--flash-attn")) {
    if (twice(lc->fa_given))
      return -1;
    if (!std::strcmp(value, "on"))
      lc->flash_attn = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    else if (!std::strcmp(value, "off"))
      lc->flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else if (!std::strcmp(value, "auto"))
      lc->flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
    else {
      std::snprintf(error, size, "--flash-attn must be on, off or auto; got '%s'", value);
      return -1;
    }
    return 1;
  }
  if (!std::strcmp(name, "--cache-type-k") || !std::strcmp(name, "--cache-type-v")) {
    bool k = name[13] == 'k';
    if (twice(k ? lc->ctk_given : lc->ctv_given))
      return -1;
    for (ggml_type type : kKvTypes)
      if (!std::strcmp(ggml_type_name(type), value)) {
        (k ? lc->type_k : lc->type_v) = type;
        return 1;
      }
    std::string allowed;
    for (ggml_type type : kKvTypes)
      allowed += std::string(allowed.empty() ? "" : ", ") + ggml_type_name(type);
    std::snprintf(error, size, "%s must be one of %s; got '%s'", name, allowed.c_str(), value);
    return -1;
  }
  if (!std::strcmp(name, "--load-mode")) {
    if (twice(lc->lm_given))
      return -1;
    for (const auto &entry : kLoadModes)
      if (!std::strcmp(entry.name, value)) {
        lc->load_mode = entry.mode;
        return 1;
      }
    std::snprintf(error, size, "--load-mode must be auto, none, mmap, mlock, mmap+mlock or dio; got '%s'", value);
    return -1;
  }
  if (!std::strcmp(name, "--repack")) {
    if (twice(lc->repack_given))
      return -1;
    if (std::strcmp(value, "0") && std::strcmp(value, "1")) {
      std::snprintf(error, size, "--repack must be 0 or 1; got '%s'", value);
      return -1;
    }
    lc->repack = value[0] == '1';
    return 1;
  }
  if (!std::strcmp(name, "--prefill-ubatch")) {
    if (twice(lc->ubatch_given))
      return -1;
    char *end = nullptr;
    errno = 0;
    long n = std::strtol(value, &end, 10);
    if (!*value || *end || errno || n < 1 || n > INT_MAX / 4 || value[0] == '+' || value[0] == '-' ||
        value[0] == ' ') {
      std::snprintf(error, size, "--prefill-ubatch must be an integer >= 1, got '%s'", value);
      return -1;
    }
    lc->prefill_ubatch = n;
    return 1;
  }
  return 0;
}

/* ---- configure: the strict cpumask ------------------------------------------------------------------------------ */

int lc_configure(void *context, const BenchOptions *o, char *error, size_t size) {
  Lc *lc = static_cast<Lc *>(context);
  lc->options = o;
  lc->tpp = ggml_threadpool_params_default(int(o->threads)); /* ggml.c: poll 50, prio normal, no mask */
#if defined(__linux__)
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  if (sched_getaffinity(0, sizeof(allowed), &allowed)) {
    std::snprintf(error, size, "sched_getaffinity failed: %s", std::strerror(errno));
    return BENCH_EXIT_INTERNAL;
  }
  lc->affinity_known = true;
  lc->allowed_cpus = CPU_COUNT(&allowed);
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
    if (CPU_ISSET(cpu, &allowed)) {
      if (cpu >= GGML_MAX_N_THREADS) {
        std::snprintf(error, size, "allowed CPU %d is beyond ggml's cpumask (GGML_MAX_N_THREADS = %d)", cpu,
                      GGML_MAX_N_THREADS);
        return BENCH_EXIT_USAGE;
      }
      lc->cpus.push_back(cpu);
    }
  if (lc->allowed_cpus < o->threads) {
    std::snprintf(error, size, "--threads %ld, but the process may run on %d CPU(s) only (numactl/taskset)",
                  o->threads, lc->allowed_cpus);
    return BENCH_EXIT_USAGE;
  }
  for (int cpu : lc->cpus)
    lc->tpp.cpumask[cpu] = true;
  lc->tpp.strict_cpu = true;
  if (lc->allowed_cpus > o->threads)
    bench_note("the process may run on %d CPUs and --threads is %ld: with a strict cpumask ggml pins its threads to "
               "the first %ld CPUs of the set in CPU order (ggml-cpu.c:2875-2895)",
               lc->allowed_cpus, o->threads, o->threads);
#else
  (void)error;
  (void)size;
  bench_note("no sched_getaffinity on this platform: the ggml threadpool has no cpumask and no strict placement "
             "(local runs prove function only)");
#endif
  lc->tpp_ready = true;
  return 0;
}

/* ---- load ------------------------------------------------------------------------------------------------------- */

llama_batch_ext *make_batch(Lc *lc, const int32_t *ids, int count, int pos, bool want_logits) {
  llama_batch_ext *batch = llama_batch_ext_init(lc->ctx);
  if (!batch)
    return nullptr;
  for (int i = 0; i < count; i++) {
    int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
    llama_pos p = pos + i;
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p)) {
      llama_batch_ext_free(batch);
      return nullptr;
    }
  }
  if (want_logits && !llama_batch_ext_set_output_logits(batch, count - 1, true)) {
    llama_batch_ext_free(batch);
    return nullptr;
  }
  return batch;
}

/* Refills `batch` in place (prewarm chunks that are not a prompt batch, and the decode step). */
bool fill_batch(llama_batch_ext *batch, const int32_t *ids, int count, int pos, bool want_logits) {
  llama_batch_ext_clear(batch);
  for (int i = 0; i < count; i++) {
    int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
    llama_pos p = pos + i;
    if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &p))
      return false;
  }
  return !want_logits || llama_batch_ext_set_output_logits(batch, count - 1, true);
}

int lc_load(void *context, const BenchOptions *o, BenchModelInfo *info, char *error, size_t size) {
  Lc *lc = static_cast<Lc *>(context);
  llama_backend_init(); /* no llama_numa_init: placement is numactl's (ADR-011) */
  for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
    ggml_backend_dev_t dev = ggml_backend_dev_get(i);
    lc->devices.push_back(std::string(ggml_backend_dev_name(dev)) + " (" + ggml_backend_dev_description(dev) + ")");
    if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU)
      bench_note("a non-CPU ggml device is present (%s); n_gpu_layers is 0", ggml_backend_dev_name(dev));
  }

  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  mp.load_mode = lc->load_mode;
  mp.use_extra_bufts = lc->repack;
  lc->model = llama_model_load_from_file(o->model, mp);
  if (!lc->model) {
    std::snprintf(error, size, "llama_model_load_from_file failed for %s (engine/llama.log)", o->model);
    return BENCH_EXIT_ENGINE;
  }
  char desc[256] = "";
  llama_model_desc(lc->model, desc, sizeof(desc));
  lc->model_desc = desc;
  lc->model_bytes = llama_model_size(lc->model);
  lc->model_params = llama_model_n_params(lc->model);
  lc->n_ctx_train = llama_model_n_ctx_train(lc->model);
  lc->n_layer = llama_model_n_layer(lc->model);
  lc->vocab = llama_vocab_n_tokens(llama_model_get_vocab(lc->model));

  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = uint32_t(o->context_cap);
  if (o->prefill_batch)
    cp.n_batch = uint32_t(o->prefill_batch);
  if (lc->ubatch_given)
    cp.n_ubatch = uint32_t(lc->prefill_ubatch);
  cp.n_seq_max = 1;
  cp.n_threads = cp.n_threads_batch = int32_t(o->threads);
  cp.flash_attn_type = lc->flash_attn;
  cp.type_k = lc->type_k;
  cp.type_v = lc->type_v;
  lc->ctx = llama_init_from_model(lc->model, cp);
  if (!lc->ctx) {
    std::snprintf(error, size, "llama_init_from_model failed (n_ctx %ld, K %s, V %s, flash attention %s; "
                               "engine/llama.log)",
                  o->context_cap, ggml_type_name(lc->type_k), ggml_type_name(lc->type_v),
                  flash_attn_text(lc->flash_attn));
    return BENCH_EXIT_ENGINE;
  }
  lc->pool = ggml_threadpool_new(&lc->tpp);
  if (!lc->pool) {
    std::snprintf(error, size, "ggml_threadpool_new failed for %ld threads", o->threads);
    return BENCH_EXIT_ENGINE;
  }
  llama_attach_threadpool(lc->ctx, lc->pool, nullptr); /* the same pool for prompt and decode (llama-context.cpp:1381) */
  lc->n_ctx = llama_n_ctx(lc->ctx);
  lc->n_batch = llama_n_batch(lc->ctx);
  lc->n_ubatch = llama_n_ubatch(lc->ctx);
  lc->threads = llama_n_threads(lc->ctx);
  lc->threads_batch = llama_n_threads_batch(lc->ctx);

  /* llama.cpp pads n_ctx to a multiple of 256 (src/llama-context.cpp:425, GGML_PAD). The driver never uses a position
   * beyond the cap (input + output <= cap), so the cap is what it reports when the allocation is exactly the padded
   * cap; the allocated size is recorded as resolved.n_ctx_allocated. Anything else is reported as allocated, and the
   * core refuses it (exit 4). */
  const uint32_t cap = uint32_t(o->context_cap);
  const uint32_t padded = (cap + 255u) / 256u * 256u;
  if (lc->n_ctx == cap)
    info->context = int(cap);
  else if (lc->n_ctx == padded) {
    info->context = int(cap);
    lc->context_padded = true;
    bench_note("llama.cpp allocated n_ctx %u for --context-cap %u (it pads n_ctx to a multiple of 256, "
               "src/llama-context.cpp:425); no position beyond the cap is used",
               lc->n_ctx, cap);
  } else
    info->context = int(lc->n_ctx);
  info->vocab_size = lc->vocab;
  info->max_batch = int(lc->n_batch);
  info->threads = lc->threads == lc->threads_batch ? lc->threads : -1;
  info->kv_dtype = lc->type_k == lc->type_v ? ggml_type_name(lc->type_k) : nullptr;
  if (lc->type_k != lc->type_v)
    bench_note("K cache %s and V cache %s differ: resolved.kv_dtype is null (see kv_type_k, kv_type_v)",
               ggml_type_name(lc->type_k), ggml_type_name(lc->type_v));
  if (o->prefill_batch && lc->n_batch != uint32_t(o->prefill_batch))
    bench_note("--prefill-batch %ld resolved to n_batch %u (llama.cpp caps it at n_ctx, src/llama-context.cpp:349)",
               o->prefill_batch, lc->n_batch);
  if (lc->ubatch_given && lc->n_ubatch != uint32_t(lc->prefill_ubatch))
    bench_note("--prefill-ubatch %ld resolved to n_ubatch %u (llama.cpp caps it at n_batch, "
               "src/llama-context.cpp:351)",
               lc->prefill_ubatch, lc->n_ubatch);

  /* The prompt's batches, built once: chunks of n_batch from position 0, last-row logits on the last chunk (the order
   * in which the core calls prefill). The core has verified the manifest's sha256 before load. */
  lc->decode_batch = llama_batch_ext_init(lc->ctx);
  lc->scratch_batch = llama_batch_ext_init(lc->ctx);
  if (!lc->decode_batch || !lc->scratch_batch) {
    std::snprintf(error, size, "llama_batch_ext_init failed");
    return BENCH_EXIT_ENGINE;
  }
  int32_t *ids = nullptr;
  size_t count = 0;
  char reason[256] = "fewer ids than --input-tokens";
  bool usable = bench_read_manifest_ids(o->manifest, &ids, &count, reason, sizeof(reason)) == 0 &&
                count >= size_t(o->input_tokens);
  /* An id outside the vocabulary is the core's input error (exit 3, after load); llama_batch_ext_add_token would
   * refuse it here first, so such a prompt is left to the core's check. */
  for (long i = 0; usable && i < o->input_tokens; i++)
    if (ids[i] < 0 || ids[i] >= lc->vocab) {
      usable = false;
      std::snprintf(reason, sizeof(reason), "id %d at index %ld is outside the vocabulary", int(ids[i]), i);
    }
  if (usable) {
    lc->prompt.assign(ids, ids + o->input_tokens);
    const int n = int(o->input_tokens), step = int(lc->n_batch);
    for (int pos = 0; pos < n; pos += step) {
      int chunk = n - pos < step ? n - pos : step;
      bool last = pos + chunk == n;
      llama_batch_ext *batch = make_batch(lc, lc->prompt.data() + pos, chunk, pos, last);
      if (!batch) {
        std::free(ids);
        std::snprintf(error, size, "cannot build the prompt batch at position %d (%d tokens)", pos, chunk);
        return BENCH_EXIT_ENGINE;
      }
      lc->prompt_batches.push_back({pos, chunk, last ? 1 : 0, batch});
    }
  } else
    bench_note("the prompt batches were not prebuilt (manifest: %s); they are filled per call", reason);
  std::free(ids);
  lc->loaded = true;
  lc->log_echo = false; /* from here on (prewarm, requests) llama.cpp's log goes to memory only */
  return 0;
}

/* ---- forward calls ---------------------------------------------------------------------------------------------- */

const float *run(Lc *lc, llama_batch_ext *batch, int pos, int count, bool want_logits) {
  int32_t status = llama_process(lc->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
  if (status != 0) {
    fail(lc, "llama_process returned %d at position %d (%d tokens)", status, pos, count);
    return nullptr;
  }
  llama_synchronize(lc->ctx);
  lc->next_pos = pos + count;
  if (!want_logits)
    return nullptr;
  const float *logits = llama_get_logits_ith(lc->ctx, -1);
  if (!logits)
    fail(lc, "llama_get_logits_ith(-1) returned no logits at position %d", pos + count - 1);
  return logits;
}

const float *lc_prefill(void *context, const int32_t *ids, int count, int pos, int want_logits) {
  Lc *lc = static_cast<Lc *>(context);
  if (lc->failure[0])
    return nullptr;
  if (pos != lc->next_pos) {
    if (pos != 0) {
      fail(lc, "prefill at position %d, the cache holds %d positions", pos, lc->next_pos);
      return nullptr;
    }
    /* A new pass from position 0 without reset(): the prewarm (ADR-013). llama.cpp requires consecutive positions
     * per sequence, so the cache is emptied first; this is outside every timed window. */
    llama_memory_clear(llama_get_memory(lc->ctx), false);
    lc->next_pos = 0;
  }
  llama_batch_ext *batch = nullptr;
  for (const PromptBatch &b : lc->prompt_batches)
    if (b.pos == pos && b.count == count && b.want_logits == (want_logits ? 1 : 0) &&
        !std::memcmp(lc->prompt.data() + pos, ids, size_t(count) * sizeof(*ids))) {
      batch = b.batch;
      break;
    }
  if (!batch) {
    if (!fill_batch(lc->scratch_batch, ids, count, pos, want_logits != 0)) {
      fail(lc, "cannot fill a batch of %d tokens at position %d", count, pos);
      return nullptr;
    }
    batch = lc->scratch_batch;
  }
  return run(lc, batch, pos, count, want_logits != 0);
}

const float *lc_decode(void *context, int32_t token, int pos) {
  Lc *lc = static_cast<Lc *>(context);
  if (lc->failure[0])
    return nullptr;
  if (pos != lc->next_pos) {
    fail(lc, "decode at position %d, the cache holds %d positions", pos, lc->next_pos);
    return nullptr;
  }
  if (!fill_batch(lc->decode_batch, &token, 1, pos, true)) {
    fail(lc, "cannot fill the decode batch at position %d", pos);
    return nullptr;
  }
  return run(lc, lc->decode_batch, pos, 1, true);
}

/* drivers/README.md §2 step 5.2: an empty KV cache before each request. data = false clears the cells' metadata, as
 * TinyLlama.c@6647545:tools/xengine70/native_cpp.cpp:23 did; the buffers are rewritten by the next prefill. */
void lc_reset(void *context) {
  Lc *lc = static_cast<Lc *>(context);
  llama_memory_clear(llama_get_memory(lc->ctx), false);
  lc->next_pos = 0;
}

/* ---- self-description ------------------------------------------------------------------------------------------- */

/* "<func>: <name> model buffer size = <MiB> MiB" (src/llama-model.cpp:2128), "... KV buffer size = ..."
 * (src/llama-kv-cache.cpp:280), "... compute buffer size = ..." (src/llama-context.cpp:936), "... output buffer size
 * = ..." (llama-context.cpp:541): one {source, buffer, mib} per line, in log order, MiB as printed. */
void buffers_json(Lc *lc, BenchJson *json, const char *kind) {
  std::string needle = std::string(kind) + " buffer size = ";
  bench_json_array_begin(json);
  for (const std::string &line : log_lines(lc, needle.c_str())) {
    size_t at = line.find(needle);
    size_t colon = line.find(':');
    if (colon == std::string::npos || colon > at)
      continue;
    std::string name = line.substr(colon + 1, at - colon - 1);
    name.erase(0, name.find_first_not_of(' '));
    name.erase(name.find_last_not_of(' ') + 1);
    bench_json_object_begin(json);
    bench_json_key(json, "source");
    bench_json_string(json, line.substr(0, colon).c_str());
    bench_json_key(json, "buffer");
    bench_json_string(json, name.c_str());
    bench_json_key(json, "mib");
    bench_json_double(json, std::strtod(line.c_str() + at + needle.size(), nullptr));
    bench_json_object_end(json);
  }
  bench_json_array_end(json);
}

/* The value after `marker` up to `stop` in the last log line that contains it, or "" if none. */
std::string log_value(Lc *lc, const char *marker, const char *stop) {
  std::vector<std::string> lines = log_lines(lc, marker);
  if (lines.empty())
    return "";
  const std::string &line = lines.back();
  size_t at = line.find(marker) + std::strlen(marker);
  size_t end = stop ? line.find(stop, at) : std::string::npos;
  return line.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

void lc_describe_engine(void *context, BenchJson *json) {
  Lc *lc = static_cast<Lc *>(context);
  bench_json_object_begin(json);
  bench_json_key(json, "name");
  bench_json_string(json, "llama.cpp");
  bench_json_key(json, "commit");
  bench_json_string(json, BENCH_LLAMACPP_COMMIT[0] ? BENCH_LLAMACPP_COMMIT : nullptr);
  bench_json_key(json, "program");
  bench_json_string(json, kProgram);
  bench_json_key(json, "compiler");
  bench_json_string(json, __VERSION__);
  bench_json_key(json, "system_info");
  bench_json_string(json, llama_print_system_info());
  bench_json_key(json, "devices");
  bench_json_array_begin(json);
  for (const std::string &device : lc->devices)
    bench_json_string(json, device.c_str());
  bench_json_array_end(json);
  bench_json_key(json, "model");
  if (lc->model) {
    bench_json_object_begin(json);
    bench_json_key(json, "desc");
    bench_json_string(json, lc->model_desc.c_str());
    bench_json_key(json, "size_bytes");
    bench_json_uint(json, lc->model_bytes);
    bench_json_key(json, "n_params");
    bench_json_uint(json, lc->model_params);
    bench_json_key(json, "n_ctx_train");
    bench_json_int(json, lc->n_ctx_train);
    bench_json_key(json, "n_layer");
    bench_json_int(json, lc->n_layer);
    bench_json_key(json, "n_vocab");
    bench_json_int(json, lc->vocab);
    bench_json_object_end(json);
  } else
    bench_json_null(json);
  bench_json_key(json, "log");
  bench_json_string(json, "engine/llama.log");
  bench_json_key(json, "log_bytes_dropped");
  bench_json_uint(json, lc->log_dropped);
  bench_json_key(json, "files");
  bench_json_array_begin(json);
  bench_json_string(json, "engine/llama.log");
  bench_json_string(json, "engine/system_info.txt");
  bench_json_string(json, "engine/llama_buffers.txt");
  bench_json_array_end(json);
  bench_json_object_end(json);
}

void requested_json(BenchJson *json, bool given, const char *value) {
  bench_json_object_begin(json);
  bench_json_key(json, "value");
  bench_json_string(json, value);
  bench_json_key(json, "source");
  bench_json_string(json, given ? "option" : "libllama default");
  bench_json_object_end(json);
}

void lc_describe_resolved(void *context, BenchJson *json) {
  Lc *lc = static_cast<Lc *>(context);
  const BenchOptions *o = lc->options;
  /* What was asked for (option or libllama's default). */
  bench_json_key(json, "requested");
  bench_json_object_begin(json);
  bench_json_key(json, "flash_attn");
  requested_json(json, lc->fa_given, flash_attn_text(lc->flash_attn));
  bench_json_key(json, "cache_type_k");
  requested_json(json, lc->ctk_given, ggml_type_name(lc->type_k));
  bench_json_key(json, "cache_type_v");
  requested_json(json, lc->ctv_given, ggml_type_name(lc->type_v));
  bench_json_key(json, "load_mode");
  requested_json(json, lc->lm_given, load_mode_text(lc->load_mode));
  bench_json_key(json, "repack");
  requested_json(json, lc->repack_given, lc->repack ? "1" : "0");
  bench_json_key(json, "prefill_ubatch");
  if (lc->ubatch_given) {
    char text[32];
    std::snprintf(text, sizeof(text), "%ld", lc->prefill_ubatch);
    requested_json(json, true, text);
  } else {
    char text[32];
    std::snprintf(text, sizeof(text), "%u", llama_context_default_params().n_ubatch);
    requested_json(json, false, text);
  }
  bench_json_object_end(json);

  /* What the engine used. */
  bench_json_key(json, "flash_attention");
  if (lc->flash_attn != LLAMA_FLASH_ATTN_TYPE_AUTO)
    bench_json_string(json, flash_attn_text(lc->flash_attn));
  else {
    /* auto is resolved by a graph probe at context creation, which logs "Flash Attention enabled" or "... not
     * supported, set to disabled" (src/llama-context.cpp:707-722, 723-726, called from sched_reserve at 847). */
    bool on = !log_lines(lc, "Flash Attention enabled").empty();
    bool off = !log_lines(lc, "Flash Attention not supported").empty();
    if (on != off)
      bench_json_string(json, on ? "on" : "off");
    else
      bench_json_null(json);
  }
  bench_json_key(json, "kv_type_k");
  bench_json_string(json, ggml_type_name(lc->type_k));
  bench_json_key(json, "kv_type_v");
  bench_json_string(json, ggml_type_name(lc->type_v));
  /* "llama_kv_cache: size = ... K (f32): ... MiB, V (f32): ..." (src/llama-kv-cache.cpp:287) */
  bench_json_key(json, "kv_cache_log");
  std::vector<std::string> kv = log_lines(lc, "K (");
  bench_json_string(json, kv.empty() ? nullptr : kv.back().c_str());
  bench_json_key(json, "load_mode");
  bench_json_string(json, load_mode_text(lc->load_mode));
  /* "loading model tensors, this can take a while... (load_mode = X)" names auto's choice (src/llama-model.cpp:
   * 1869-1874). */
  bench_json_key(json, "load_mode_effective");
  std::string effective = log_value(lc, "(load_mode = ", ")");
  bench_json_string(json, effective.empty() ? nullptr : effective.c_str());
  bench_json_key(json, "repack");
  bench_json_bool(json, lc->repack);
  bench_json_key(json, "use_extra_bufts");
  bench_json_bool(json, lc->repack);
  bench_json_key(json, "prefill_ubatch");
  if (lc->ctx)
    bench_json_int(json, lc->n_ubatch);
  else
    bench_json_null(json);
  bench_json_key(json, "prefill_ubatch_requested");
  if (lc->ubatch_given)
    bench_json_int(json, lc->prefill_ubatch);
  else
    bench_json_null(json);
  bench_json_key(json, "n_ctx_allocated");
  if (lc->ctx)
    bench_json_int(json, lc->n_ctx);
  else
    bench_json_null(json);
  bench_json_key(json, "n_ctx_padded");
  bench_json_bool(json, lc->context_padded);
  bench_json_key(json, "n_seq_max");
  bench_json_int(json, 1);
  bench_json_key(json, "n_threads");
  if (lc->ctx)
    bench_json_int(json, lc->threads);
  else
    bench_json_null(json);
  bench_json_key(json, "n_threads_batch");
  if (lc->ctx)
    bench_json_int(json, lc->threads_batch);
  else
    bench_json_null(json);
  bench_json_key(json, "n_gpu_layers");
  bench_json_int(json, 0);
  bench_json_key(json, "numa");
  bench_json_string(json, "disabled: llama_numa_init not called; placement by numactl (ADR-011)");
  bench_json_key(json, "threadpool");
  bench_json_object_begin(json);
  bench_json_key(json, "threads");
  bench_json_int(json, o ? o->threads : -1);
  bench_json_key(json, "strict_cpu");
  bench_json_bool(json, lc->tpp_ready && lc->tpp.strict_cpu);
  bench_json_key(json, "poll");
  bench_json_int(json, lc->tpp_ready ? int(lc->tpp.poll) : -1);
  bench_json_key(json, "prio");
  bench_json_int(json, lc->tpp_ready ? int(lc->tpp.prio) : -1);
  bench_json_key(json, "cpumask_source");
  bench_json_string(json, lc->affinity_known ? "sched_getaffinity" : nullptr);
  bench_json_key(json, "allowed_cpus");
  if (lc->affinity_known)
    bench_json_int(json, lc->allowed_cpus);
  else
    bench_json_null(json);
  bench_json_key(json, "cpumask");
  if (lc->affinity_known) {
    bench_json_array_begin(json);
    for (int cpu : lc->cpus)
      bench_json_int(json, cpu);
    bench_json_array_end(json);
  } else
    bench_json_null(json);
  bench_json_object_end(json);
  bench_json_key(json, "model_buffers_mib");
  buffers_json(lc, json, "model");
  bench_json_key(json, "kv_buffers_mib");
  buffers_json(lc, json, "KV");
  bench_json_key(json, "compute_buffers_mib");
  buffers_json(lc, json, "compute");
  bench_json_key(json, "output_buffers_mib");
  buffers_json(lc, json, " output");
  bench_json_key(json, "batch_api");
  bench_json_string(json, "llama_batch_ext + llama_process(DECODE)");
  bench_json_key(json, "prompt_batches_prebuilt");
  bench_json_int(json, int(lc->prompt_batches.size()));
  bench_json_key(json, "kv_reset");
  bench_json_string(json, "llama_memory_clear(memory, data=false) before each request");
  bench_json_key(json, "perf_timings");
  bench_json_string(json, "off (llama_context_params.no_perf = true, the libllama default)");
}

bool write_file(const std::string &path, const std::string &text) {
  FILE *file = std::fopen(path.c_str(), "w");
  if (!file)
    return false;
  bool ok = std::fwrite(text.data(), 1, text.size(), file) == text.size();
  ok = std::fclose(file) == 0 && ok;
  return ok;
}

void lc_finish(void *context, int exit_code, int process_ending) {
  Lc *lc = static_cast<Lc *>(context);
  (void)exit_code;
  const BenchOptions *o = lc->options;
  if (o) {
    std::string dir = std::string(o->output_dir) + "/engine/";
    std::string log = log_text(lc);
    if (lc->log_dropped)
      log += "[llamacpp_driver: " + std::to_string(lc->log_dropped) + " bytes of log dropped (buffer full)]\n";
    std::string buffers;
    for (const std::string &line : log_lines(lc, "buffer size"))
      buffers += line + "\n";
    std::string system = std::string(llama_print_system_info()) + "\n";
    if (!write_file(dir + "llama.log", log) || !write_file(dir + "llama_buffers.txt", buffers) ||
        !write_file(dir + "system_info.txt", system))
      std::fprintf(stderr, "%s: cannot write the engine files in %s: %s\n", kProgram, dir.c_str(),
                   std::strerror(errno));
  }
  if (process_ending)
    return;
  for (PromptBatch &b : lc->prompt_batches)
    llama_batch_ext_free(b.batch);
  lc->prompt_batches.clear();
  if (lc->decode_batch)
    llama_batch_ext_free(lc->decode_batch);
  if (lc->scratch_batch)
    llama_batch_ext_free(lc->scratch_batch);
  if (lc->ctx) {
    llama_detach_threadpool(lc->ctx);
    llama_free(lc->ctx);
  }
  if (lc->pool)
    ggml_threadpool_free(lc->pool);
  if (lc->model)
    llama_model_free(lc->model);
  llama_backend_free();
}

const char *lc_failure(void *context) {
  Lc *lc = static_cast<Lc *>(context);
  return lc->failure[0] ? lc->failure : nullptr;
}

} // namespace

int main(int argc, char **argv) {
  static Lc lc;
  lc.log = static_cast<char *>(std::malloc(kLogCapacity));
  llama_log_set(on_log, &lc); /* before anything in llama.cpp or ggml can log */
  BenchEngine engine = {};
  engine.name = kProgram;
  engine.version = "1.0";
  engine.source = "drivers/llamacpp_driver.cpp";
  engine.context = &lc;
  engine.option = lc_option;
  engine.configure = lc_configure;
  engine.load = lc_load;
  engine.prefill = lc_prefill;
  engine.decode = lc_decode;
  engine.reset = lc_reset;
  engine.after_requests = nullptr;
  engine.describe_engine = lc_describe_engine;
  engine.describe_resolved = lc_describe_resolved;
  engine.finish = lc_finish;
  engine.failure = lc_failure;
  bench_note("llama.cpp's log is engine/llama.log (echoed to stderr during load only); its system info is "
             "engine/system_info.txt and its buffer lines engine/llama_buffers.txt");
  return bench_main(argc, argv, &engine);
}
