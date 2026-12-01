/* The shared timing core of the native drivers. See bench.h and drivers/README.md (the contract this implements). */
#include "bench.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* ================================================================================================================ */
/* clocks and argmax                                                                                                */
/* ================================================================================================================ */

static uint64_t clock_ns(clockid_t clock) {
  struct timespec now;
  if (clock_gettime(clock, &now)) {
    fprintf(stderr, "bench: clock_gettime failed: %s\n", strerror(errno));
    exit(BENCH_EXIT_INTERNAL);
  }
  return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

uint64_t bench_monotonic_ns(void) {
  return clock_ns(CLOCK_MONOTONIC);
}

uint64_t bench_realtime_ns(void) {
  return clock_ns(CLOCK_REALTIME);
}

/* The first index of the maximum (strict >), or -1 when any logit is NaN or infinite: with strict > a NaN never wins
 * a comparison, so without the check a NaN row would silently give a token (review F17). The finiteness test is one
 * compare per logit, inside the timed window like the argmax itself. */
int bench_argmax(const float *logits, int n) {
  int best = 0, finite = 1;
  for (int i = 0; i < n; ++i) {
    finite &= isfinite(logits[i]) != 0;
    if (logits[i] > logits[best])
      best = i;
  }
  return finite ? best : -1;
}

/* How many logits are NaN or infinite. Only called after bench_argmax returned -1, to name the failure. */
static long count_nonfinite(const float *logits, int n) {
  long count = 0;
  for (int i = 0; i < n; ++i)
    count += !isfinite(logits[i]);
  return count;
}

/* ================================================================================================================ */
/* SHA-256                                                                                                          */
/* ================================================================================================================ */

static const uint32_t sha_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

static uint32_t rotr(uint32_t x, int n) {
  return (x >> n) | (x << (32 - n));
}

static void sha_block(BenchSha256 *sha, const unsigned char *p) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++)
    w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = sha->state[0], b = sha->state[1], c = sha->state[2], d = sha->state[3];
  uint32_t e = sha->state[4], f = sha->state[5], g = sha->state[6], h = sha->state[7];
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + sha_k[i] + w[i];
    uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  sha->state[0] += a;
  sha->state[1] += b;
  sha->state[2] += c;
  sha->state[3] += d;
  sha->state[4] += e;
  sha->state[5] += f;
  sha->state[6] += g;
  sha->state[7] += h;
}

void bench_sha256_init(BenchSha256 *sha) {
  static const uint32_t initial[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                      0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  memcpy(sha->state, initial, sizeof(initial));
  sha->length = 0;
  sha->used = 0;
}

void bench_sha256_update(BenchSha256 *sha, const void *data, size_t size) {
  const unsigned char *p = (const unsigned char *)data;
  sha->length += size;
  while (size) {
    size_t take = 64 - sha->used < size ? 64 - sha->used : size;
    memcpy(sha->block + sha->used, p, take);
    sha->used += take;
    p += take;
    size -= take;
    if (sha->used == 64) {
      sha_block(sha, sha->block);
      sha->used = 0;
    }
  }
}

void bench_sha256_final(BenchSha256 *sha, unsigned char digest[32]) {
  uint64_t bits = sha->length * 8;
  unsigned char pad = 0x80;
  bench_sha256_update(sha, &pad, 1);
  unsigned char zero = 0;
  while (sha->used != 56)
    bench_sha256_update(sha, &zero, 1);
  unsigned char length[8];
  for (int i = 0; i < 8; i++)
    length[i] = (unsigned char)(bits >> (56 - 8 * i));
  bench_sha256_update(sha, length, 8);
  for (int i = 0; i < 8; i++) {
    digest[4 * i] = (unsigned char)(sha->state[i] >> 24);
    digest[4 * i + 1] = (unsigned char)(sha->state[i] >> 16);
    digest[4 * i + 2] = (unsigned char)(sha->state[i] >> 8);
    digest[4 * i + 3] = (unsigned char)sha->state[i];
  }
}

static void to_hex(const unsigned char digest[32], char hex[65]) {
  static const char digits[] = "0123456789abcdef";
  for (int i = 0; i < 32; i++) {
    hex[2 * i] = digits[digest[i] >> 4];
    hex[2 * i + 1] = digits[digest[i] & 15];
  }
  hex[64] = 0;
}

void bench_sha256_hex(const void *data, size_t size, char hex[65]) {
  BenchSha256 sha;
  unsigned char digest[32];
  bench_sha256_init(&sha);
  bench_sha256_update(&sha, data, size);
  bench_sha256_final(&sha, digest);
  to_hex(digest, hex);
}

void bench_prompt_sha256(const int32_t *ids, size_t count, char hex[65]) {
  BenchSha256 sha;
  unsigned char digest[32];
  bench_sha256_init(&sha);
  for (size_t i = 0; i < count; i++) {
    uint32_t v = (uint32_t)ids[i];
    unsigned char le[4] = {(unsigned char)v, (unsigned char)(v >> 8), (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
    bench_sha256_update(&sha, le, 4);
  }
  bench_sha256_final(&sha, digest);
  to_hex(digest, hex);
}

/* ================================================================================================================ */
/* JSON writer                                                                                                      */
/* ================================================================================================================ */

void bench_json_init(BenchJson *json, FILE *file, int pretty) {
  memset(json, 0, sizeof(*json));
  json->file = file;
  json->pretty = pretty;
}

static void json_indent(BenchJson *json) {
  if (!json->pretty)
    return;
  fputc('\n', json->file);
  for (int i = 0; i < json->depth; i++)
    fputs("  ", json->file);
}

/* Separator and indentation before a value (or before a key, inside an object). */
static void json_before_value(BenchJson *json) {
  if (json->after_key) {
    json->after_key = 0;
    return;
  }
  if (json->depth > 0) {
    if (json->count[json->depth])
      fputc(',', json->file);
    if (json->count[json->depth] < 255)
      json->count[json->depth]++;
    json_indent(json);
  }
}

static void json_open(BenchJson *json, char bracket) {
  json_before_value(json);
  fputc(bracket, json->file);
  if (json->depth + 1 >= (int)sizeof(json->count)) {
    json->failed = 1;
    return;
  }
  json->depth++;
  json->count[json->depth] = 0;
}

static void json_close(BenchJson *json, char bracket) {
  int had = json->depth > 0 && json->count[json->depth];
  if (json->depth > 0)
    json->depth--;
  if (had)
    json_indent(json);
  fputc(bracket, json->file);
}

void bench_json_object_begin(BenchJson *json) {
  json_open(json, '{');
}
void bench_json_object_end(BenchJson *json) {
  json_close(json, '}');
}
void bench_json_array_begin(BenchJson *json) {
  json_open(json, '[');
}
void bench_json_array_end(BenchJson *json) {
  json_close(json, ']');
}

/* Length of the valid UTF-8 sequence at p (1..4), or 0 when the bytes there are not valid UTF-8. */
static int utf8_length(const unsigned char *p) {
  int n = *p >= 0xc2 && *p <= 0xdf ? 2 : *p >= 0xe0 && *p <= 0xef ? 3 : *p >= 0xf0 && *p <= 0xf4 ? 4 : 0;
  for (int i = 1; i < n; i++)
    if ((p[i] & 0xc0) != 0x80)
      return 0;
  if ((*p == 0xe0 && p[1] < 0xa0) || (*p == 0xed && p[1] >= 0xa0) || (*p == 0xf0 && p[1] < 0x90) ||
      (*p == 0xf4 && p[1] >= 0x90))
    return 0;
  return n;
}

void bench_json_escape(FILE *file, const char *text) {
  const unsigned char *p = (const unsigned char *)text;
  while (*p) {
    if (*p == '"' || *p == '\\') {
      fputc('\\', file);
      fputc(*p++, file);
    } else if (*p == '\n') {
      fputs("\\n", file);
      p++;
    } else if (*p == '\t') {
      fputs("\\t", file);
      p++;
    } else if (*p < 0x20 || *p == 0x7f) {
      fprintf(file, "\\u%04x", *p++);
    } else if (*p < 0x80) {
      fputc(*p++, file);
    } else {
      int n = utf8_length(p);
      if (n) {
        fwrite(p, 1, (size_t)n, file);
        p += n;
      } else
        fprintf(file, "\\u%04x", *p++); /* an invalid byte, kept visible as U+00XX */
    }
  }
}

void bench_json_key(BenchJson *json, const char *key) {
  json_before_value(json);
  fputc('"', json->file);
  bench_json_escape(json->file, key);
  fputs(json->pretty ? "\": " : "\":", json->file);
  json->after_key = 1;
}

void bench_json_string(BenchJson *json, const char *value) {
  json_before_value(json);
  if (!value) {
    fputs("null", json->file);
    return;
  }
  fputc('"', json->file);
  bench_json_escape(json->file, value);
  fputc('"', json->file);
}

void bench_json_int(BenchJson *json, long long value) {
  json_before_value(json);
  fprintf(json->file, "%lld", value);
}

void bench_json_uint(BenchJson *json, unsigned long long value) {
  json_before_value(json);
  fprintf(json->file, "%llu", value);
}

void bench_json_double(BenchJson *json, double value) {
  json_before_value(json);
  if (isfinite(value))
    fprintf(json->file, "%.9g", value);
  else
    fputs("null", json->file);
}

void bench_json_bool(BenchJson *json, int value) {
  json_before_value(json);
  fputs(value ? "true" : "false", json->file);
}

void bench_json_null(BenchJson *json) {
  json_before_value(json);
  fputs("null", json->file);
}

/* ================================================================================================================ */
/* JSON reader (the manifest's `ids`)                                                                               */
/* ================================================================================================================ */

typedef struct {
  const char *p, *end;
  char *error;
  size_t error_size;
  int32_t *ids; /* the last top-level "ids" array seen (JSON: the last duplicate key wins) */
  size_t count;
} Reader;

static int reader_fail(Reader *r, const char *format, ...) {
  if (r->error[0])
    return -1;
  va_list args;
  va_start(args, format);
  vsnprintf(r->error, r->error_size, format, args);
  va_end(args);
  return -1;
}

static void skip_space(Reader *r) {
  while (r->p < r->end && (*r->p == ' ' || *r->p == '\t' || *r->p == '\n' || *r->p == '\r'))
    r->p++;
}

static int hex_digit(char c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

/* A string at r->p (the opening quote). Decoded into out (truncated, NUL-terminated) when out is not NULL. */
static int read_string(Reader *r, char *out, size_t out_size) {
  size_t n = 0;
  if (r->p >= r->end || *r->p != '"')
    return reader_fail(r, "expected a string");
  r->p++;
  while (r->p < r->end && *r->p != '"') {
    unsigned char c = (unsigned char)*r->p++;
    if (c < 0x20)
      return reader_fail(r, "control character in a string");
    if (c == '\\') {
      if (r->p >= r->end)
        break;
      char e = *r->p++;
      if (e == 'u') {
        unsigned code = 0;
        for (int i = 0; i < 4; i++) {
          int d = r->p < r->end ? hex_digit(*r->p++) : -1;
          if (d < 0)
            return reader_fail(r, "bad \\u escape");
          code = code * 16 + (unsigned)d;
        }
        c = code < 0x80 ? (unsigned char)code : '?'; /* keys we look for are ASCII */
      } else if (strchr("\"\\/bfnrt", e)) {
        c = e == 'b' ? '\b' : e == 'f' ? '\f' : e == 'n' ? '\n' : e == 'r' ? '\r' : e == 't' ? '\t' : (unsigned char)e;
      } else
        return reader_fail(r, "bad escape in a string");
    }
    if (out && n + 1 < out_size)
      out[n++] = (char)c;
  }
  if (r->p >= r->end)
    return reader_fail(r, "unterminated string");
  r->p++;
  if (out)
    out[n] = 0;
  return 0;
}

static int read_literal(Reader *r, const char *word) {
  size_t n = strlen(word);
  if ((size_t)(r->end - r->p) < n || memcmp(r->p, word, n))
    return reader_fail(r, "invalid JSON value");
  r->p += n;
  return 0;
}

/* A number; with `integer` set, store it in *value (it must then be an integer in [0, INT32_MAX]). */
static int read_number(Reader *r, int integer, int32_t *value) {
  const char *start = r->p;
  int negative = 0, fraction = 0;
  if (r->p < r->end && *r->p == '-') {
    negative = 1;
    r->p++;
  }
  const char *digits = r->p;
  while (r->p < r->end && *r->p >= '0' && *r->p <= '9')
    r->p++;
  if (r->p == digits || (*digits == '0' && r->p - digits > 1))
    return reader_fail(r, "invalid number");
  if (r->p < r->end && *r->p == '.') {
    fraction = 1;
    r->p++;
    const char *f = r->p;
    while (r->p < r->end && *r->p >= '0' && *r->p <= '9')
      r->p++;
    if (r->p == f)
      return reader_fail(r, "invalid number");
  }
  if (r->p < r->end && (*r->p == 'e' || *r->p == 'E')) {
    fraction = 1;
    r->p++;
    if (r->p < r->end && (*r->p == '+' || *r->p == '-'))
      r->p++;
    const char *x = r->p;
    while (r->p < r->end && *r->p >= '0' && *r->p <= '9')
      r->p++;
    if (r->p == x)
      return reader_fail(r, "invalid number");
  }
  if (!integer)
    return 0;
  if (negative || fraction)
    return reader_fail(r, "ids must be integers >= 0, found %.*s", (int)(r->p - start < 32 ? r->p - start : 32), start);
  long long v = 0;
  for (const char *q = digits; q < r->p; q++) {
    v = v * 10 + (*q - '0');
    if (v > INT32_MAX)
      return reader_fail(r, "id %.*s does not fit in int32", (int)(r->p - digits < 32 ? r->p - digits : 32), digits);
  }
  *value = (int32_t)v;
  return 0;
}

static int skip_value(Reader *r, int depth);

static int read_ids(Reader *r) {
  size_t capacity = 1024, count = 0;
  int32_t *ids = malloc(capacity * sizeof(*ids));
  if (!ids)
    return reader_fail(r, "out of memory");
  r->p++; /* [ */
  skip_space(r);
  if (r->p < r->end && *r->p == ']')
    r->p++;
  else
    for (;;) {
      skip_space(r);
      if (count == capacity) {
        int32_t *grown = realloc(ids, 2 * capacity * sizeof(*ids));
        if (!grown) {
          free(ids);
          return reader_fail(r, "out of memory");
        }
        ids = grown;
        capacity *= 2;
      }
      if (r->p >= r->end || !(*r->p == '-' || (*r->p >= '0' && *r->p <= '9'))) {
        free(ids);
        return reader_fail(r, "ids must be a list of integers >= 0");
      }
      if (read_number(r, 1, &ids[count])) {
        free(ids);
        return -1;
      }
      count++;
      skip_space(r);
      if (r->p < r->end && *r->p == ',') {
        r->p++;
        continue;
      }
      if (r->p < r->end && *r->p == ']') {
        r->p++;
        break;
      }
      free(ids);
      return reader_fail(r, "expected , or ] in ids");
    }
  free(r->ids);
  r->ids = ids;
  r->count = count;
  return 0;
}

static int skip_container(Reader *r, int depth, int object) {
  r->p++;
  skip_space(r);
  if (r->p < r->end && *r->p == (object ? '}' : ']')) {
    r->p++;
    return 0;
  }
  for (;;) {
    skip_space(r);
    if (object) {
      char key[16];
      if (read_string(r, key, sizeof(key)))
        return -1;
      skip_space(r);
      if (r->p >= r->end || *r->p != ':')
        return reader_fail(r, "expected : after a key");
      r->p++;
      skip_space(r);
      if (depth == 1 && !strcmp(key, "ids")) {
        if (r->p >= r->end || *r->p != '[')
          return reader_fail(r, "ids must be a list");
        if (read_ids(r))
          return -1;
      } else if (skip_value(r, depth + 1))
        return -1;
    } else if (skip_value(r, depth + 1))
      return -1;
    skip_space(r);
    if (r->p < r->end && *r->p == ',') {
      r->p++;
      continue;
    }
    if (r->p < r->end && *r->p == (object ? '}' : ']')) {
      r->p++;
      return 0;
    }
    return reader_fail(r, "expected , or %c", object ? '}' : ']');
  }
}

static int skip_value(Reader *r, int depth) {
  if (depth > 512)
    return reader_fail(r, "JSON nested too deeply");
  skip_space(r);
  if (r->p >= r->end)
    return reader_fail(r, "unexpected end of JSON");
  switch (*r->p) {
  case '{':
    return skip_container(r, depth, 1);
  case '[':
    return skip_container(r, depth, 0);
  case '"':
    return read_string(r, NULL, 0);
  case 't':
    return read_literal(r, "true");
  case 'f':
    return read_literal(r, "false");
  case 'n':
    return read_literal(r, "null");
  default:
    return read_number(r, 0, NULL);
  }
}

static char *read_file(const char *path, size_t *size, char *error, size_t error_size) {
  FILE *file = fopen(path, "rb");
  if (!file) {
    snprintf(error, error_size, "cannot open %s: %s", path, strerror(errno));
    return NULL;
  }
  size_t capacity = 1 << 16, n = 0;
  char *data = malloc(capacity);
  while (data) {
    if (n == capacity) {
      char *grown = realloc(data, capacity * 2);
      if (!grown) {
        free(data);
        data = NULL;
        break;
      }
      data = grown;
      capacity *= 2;
    }
    size_t got = fread(data + n, 1, capacity - n, file);
    n += got;
    if (got == 0)
      break;
  }
  int bad = ferror(file);
  fclose(file);
  if (!data || bad) {
    snprintf(error, error_size, "cannot read %s: %s", path, data ? "read error" : "out of memory");
    free(data);
    return NULL;
  }
  *size = n;
  return data;
}

int bench_read_manifest_ids(const char *path, int32_t **ids, size_t *count, char *error, size_t error_size) {
  size_t size = 0;
  error[0] = 0;
  char *data = read_file(path, &size, error, error_size);
  if (!data)
    return -1;
  Reader r = {data, data + size, error, error_size, NULL, 0};
  int status = 0;
  skip_space(&r);
  if (r.p >= r.end || *r.p != '{')
    status = reader_fail(&r, "a manifest must be a JSON object");
  else if (skip_value(&r, 1))
    status = -1;
  else {
    skip_space(&r);
    if (r.p != r.end)
      status = reader_fail(&r, "extra data after the JSON object");
    else if (!r.ids)
      status = reader_fail(&r, "the manifest has no ids");
  }
  if (status) {
    size_t at = (size_t)(r.p - data);
    size_t used = strlen(error);
    snprintf(error + used, error_size - used, " (%s, byte %zu)", path, at);
    free(r.ids);
  } else {
    *ids = r.ids;
    *count = r.count;
  }
  free(data);
  return status;
}

/* ================================================================================================================ */
/* the driver                                                                                                       */
/* ================================================================================================================ */

enum { NOTES_MAX = 128, MARKERS_MAX = 16 };

typedef struct {
  const char *name;
  uint64_t t_ns;
  long index; /* -1 = null (a process marker) */
} Marker;

typedef struct {
  BenchOptions options;
  BenchEngine *engine;
  char requests_path[PATH_MAX], markers_path[PATH_MAX], clock_path[PATH_MAX], driver_path[PATH_MAX];
  uint64_t start_realtime, start_monotonic;
  Marker pending[MARKERS_MAX];
  int pending_count;
  int loaded;
  BenchModelInfo info;
  double prewarm_spent_s;
  long prewarm_passes, prewarm_tokens;
  long requests_written;
  int finished;         /* bench_main reached its normal end: the atexit handler does nothing */
  int engine_finished;  /* finish() ran */
  int write_failed;
} State;

static State *active_state;
static char *notes[NOTES_MAX];
static int note_count;

void bench_note(const char *format, ...) {
  if (note_count >= NOTES_MAX)
    return;
  char buffer[1024];
  va_list args;
  va_start(args, format);
  vsnprintf(buffer, sizeof(buffer), format, args);
  va_end(args);
  size_t n = strlen(buffer) + 1;
  char *copy = malloc(n);
  if (copy) {
    memcpy(copy, buffer, n);
    notes[note_count++] = copy;
  }
}

static void say(const BenchEngine *engine, const char *message) {
  fprintf(stderr, "%s: %s\n", engine && engine->name ? engine->name : "bench", message);
  fflush(stderr);
}

/* ---- command line ----------------------------------------------------------------------------------------------- */

static void usage(const char *program) {
  fprintf(stderr,
          "usage: %s --run-id ID --model PATH --manifest PATH --manifest-sha256 HEX\n"
          "       --input-tokens N --output-tokens N --context-cap N\n"
          "       --warmup-requests W --measured-requests R --prewarm-seconds S\n"
          "       --perf-cycle LIST --threads N --output-dir DIR\n"
          "       [--prefill-batch N] [--control-pipe DIR] [engine options]\n"
          "(drivers/README.md, contract " BENCH_CONTRACT_VERSION ")\n",
          program);
}

static int parse_long(const char *text, long minimum, long *out) {
  if (!text || !*text || strspn(text, "0123456789") != strlen(text))
    return -1;
  errno = 0;
  char *end;
  long value = strtol(text, &end, 10);
  if (errno || *end || value < minimum)
    return -1;
  *out = value;
  return 0;
}

static int parse_seconds(const char *text, double *out) {
  if (!text || !*text || strspn(text, "0123456789.") != strlen(text))
    return -1;
  errno = 0;
  char *end;
  double value = strtod(text, &end);
  if (errno || *end || !isfinite(value) || value < 0)
    return -1;
  *out = value;
  return 0;
}

static int parse_cycle(const char *text, BenchOptions *o) {
  static const char *groups[] = {"mem", "compute", "none"};
  o->perf_cycle_length = 0;
  const char *p = text;
  for (;;) {
    const char *comma = strchr(p, ',');
    size_t n = comma ? (size_t)(comma - p) : strlen(p);
    int found = -1;
    for (int g = 0; g < 3; g++)
      if (strlen(groups[g]) == n && !strncmp(p, groups[g], n))
        found = g;
    if (found < 0 || o->perf_cycle_length >= BENCH_PERF_CYCLE_MAX)
      return -1;
    o->perf_cycle[o->perf_cycle_length++] = groups[found];
    if (!comma)
      return 0;
    p = comma + 1;
  }
}

static int is_hex64(const char *text) {
  if (!text || strlen(text) != 64)
    return 0;
  for (const char *p = text; *p; p++)
    if (!((*p >= '0' && *p <= '9') || (*p >= 'a' && *p <= 'f')))
      return 0;
  return 1;
}

static int parse_options(int argc, char **argv, BenchEngine *engine, BenchOptions *o, char *error, size_t size) {
  static const char *names[] = {"--run-id",          "--model",           "--manifest",       "--manifest-sha256",
                                "--input-tokens",    "--output-tokens",   "--context-cap",    "--warmup-requests",
                                "--measured-requests", "--prewarm-seconds", "--perf-cycle",   "--threads",
                                "--output-dir",      "--prefill-batch",   "--control-pipe"};
  enum { N_OPTIONS = sizeof(names) / sizeof(*names), N_REQUIRED = 13 };
  const char *values[N_OPTIONS] = {0};
  memset(o, 0, sizeof(*o));
  o->argc = argc;
  o->argv = argv;
  for (int i = 1; i < argc; i++) {
    const char *name = argv[i];
    if (strncmp(name, "--", 2)) {
      snprintf(error, size, "unexpected argument '%s'", name);
      return BENCH_EXIT_USAGE;
    }
    if (i + 1 >= argc) {
      snprintf(error, size, "missing value for %s", name);
      return BENCH_EXIT_USAGE;
    }
    const char *value = argv[++i];
    int known = -1;
    for (int k = 0; k < N_OPTIONS; k++)
      if (!strcmp(name, names[k]))
        known = k;
    if (known >= 0) {
      if (values[known]) {
        snprintf(error, size, "%s given twice", name);
        return BENCH_EXIT_USAGE;
      }
      values[known] = value;
      continue;
    }
    int status = engine->option ? engine->option(engine->context, name, value, error, size) : 0;
    if (status == 0) {
      snprintf(error, size, "unknown option %s", name);
      return BENCH_EXIT_USAGE;
    }
    if (status < 0)
      return BENCH_EXIT_USAGE;
  }
  for (int k = 0; k < N_REQUIRED; k++)
    if (!values[k]) {
      snprintf(error, size, "%s is required", names[k]);
      return BENCH_EXIT_USAGE;
    }
  o->run_id = values[0];
  o->model = values[1];
  o->manifest = values[2];
  o->manifest_sha256 = values[3];
  o->output_dir = values[12];
  o->control_pipe = values[14];
  o->perf_cycle_text = values[10];
  struct {
    int index;
    long minimum;
    long *out;
  } integers[] = {{4, 1, &o->input_tokens},      {5, 1, &o->output_tokens},     {6, 1, &o->context_cap},
                  {7, 0, &o->warmup_requests},   {8, 1, &o->measured_requests}, {11, 1, &o->threads}};
  for (size_t k = 0; k < sizeof(integers) / sizeof(*integers); k++)
    if (parse_long(values[integers[k].index], integers[k].minimum, integers[k].out) ||
        *integers[k].out > INT_MAX / 4) {
      snprintf(error, size, "%s must be an integer >= %ld, got '%s'", names[integers[k].index], integers[k].minimum,
               values[integers[k].index]);
      return BENCH_EXIT_USAGE;
    }
  if (values[13] && (parse_long(values[13], 1, &o->prefill_batch) || o->prefill_batch > INT_MAX / 4)) {
    snprintf(error, size, "--prefill-batch must be an integer >= 1, got '%s'", values[13]);
    return BENCH_EXIT_USAGE;
  }
  if (parse_seconds(values[9], &o->prewarm_seconds)) {
    snprintf(error, size, "--prewarm-seconds must be a number >= 0, got '%s'", values[9]);
    return BENCH_EXIT_USAGE;
  }
  if (parse_cycle(values[10], o)) {
    snprintf(error, size, "--perf-cycle must be a comma list of mem, compute, none; got '%s'", values[10]);
    return BENCH_EXIT_USAGE;
  }
  if (!is_hex64(o->manifest_sha256)) {
    snprintf(error, size, "--manifest-sha256 must be 64 lower-case hex characters");
    return BENCH_EXIT_USAGE;
  }
  if (!*o->run_id) {
    snprintf(error, size, "--run-id must not be empty");
    return BENCH_EXIT_USAGE;
  }
  if (o->input_tokens + o->output_tokens > o->context_cap) {
    snprintf(error, size, "input tokens + output tokens (%ld) exceed --context-cap %ld",
             o->input_tokens + o->output_tokens, o->context_cap);
    return BENCH_EXIT_USAGE;
  }
  return 0;
}

/* ---- files ------------------------------------------------------------------------------------------------------ */

static int make_directories(const char *path) {
  char buffer[PATH_MAX];
  if (snprintf(buffer, sizeof(buffer), "%s", path) >= (int)sizeof(buffer))
    return -1;
  for (char *p = buffer + 1; *p; p++)
    if (*p == '/') {
      *p = 0;
      if (mkdir(buffer, 0777) && errno != EEXIST)
        return -1;
      *p = '/';
    }
  if (mkdir(buffer, 0777) && errno != EEXIST)
    return -1;
  struct stat info;
  return stat(buffer, &info) == 0 && S_ISDIR(info.st_mode) ? 0 : -1;
}

/* Closes `file` and reports whether everything written reached the OS. */
static int close_checked(FILE *file) {
  int bad = fflush(file) != 0 || ferror(file);
  if (fclose(file))
    bad = 1;
  return bad ? -1 : 0;
}

static void write_anchor(BenchJson *json, uint64_t realtime, uint64_t monotonic) {
  bench_json_object_begin(json);
  bench_json_key(json, "realtime_ns");
  bench_json_uint(json, realtime);
  bench_json_key(json, "monotonic_ns");
  bench_json_uint(json, monotonic);
  bench_json_object_end(json);
}

/* Writes path atomically (temporary file + rename). */
static int write_atomically(const char *path, void (*body)(State *, BenchJson *), State *state) {
  char temporary[PATH_MAX];
  if (snprintf(temporary, sizeof(temporary), "%s.tmp", path) >= (int)sizeof(temporary))
    return -1;
  FILE *file = fopen(temporary, "w");
  if (!file)
    return -1;
  BenchJson json;
  bench_json_init(&json, file, 1);
  body(state, &json);
  fputc('\n', file);
  if (close_checked(file) || json.failed)
    return -1;
  return rename(temporary, path);
}

static int clock_end_set;
static uint64_t end_realtime, end_monotonic;

static void clock_body(State *s, BenchJson *json) {
  bench_json_object_begin(json);
  bench_json_key(json, "schema_version");
  bench_json_string(json, BENCH_TRACE_SCHEMA_VERSION);
  bench_json_key(json, "clock");
  bench_json_string(json, BENCH_CLOCK);
  bench_json_key(json, "start");
  write_anchor(json, s->start_realtime, s->start_monotonic);
  bench_json_key(json, "end");
  if (clock_end_set)
    write_anchor(json, end_realtime, end_monotonic);
  else
    bench_json_null(json);
  bench_json_object_end(json);
}

static void driver_body(State *s, BenchJson *json) {
  BenchEngine *e = s->engine;
  const BenchOptions *o = &s->options;
  bench_json_object_begin(json);
  bench_json_key(json, "schema_version");
  bench_json_string(json, BENCH_TRACE_SCHEMA_VERSION);
  bench_json_key(json, "driver");
  bench_json_object_begin(json);
  bench_json_key(json, "name");
  bench_json_string(json, e->name);
  bench_json_key(json, "version");
  bench_json_string(json, e->version);
  bench_json_key(json, "source");
  bench_json_string(json, e->source);
  bench_json_key(json, "contract");
  bench_json_string(json, BENCH_CONTRACT_VERSION);
  bench_json_object_end(json);
  bench_json_key(json, "engine");
  if (e->describe_engine)
    e->describe_engine(e->context, json);
  else
    bench_json_null(json);
  bench_json_key(json, "argv");
  bench_json_array_begin(json);
  for (int i = 0; i < o->argc; i++)
    bench_json_string(json, o->argv[i]);
  bench_json_array_end(json);
  bench_json_key(json, "resolved");
  bench_json_object_begin(json);
  bench_json_key(json, "threads");
  if (s->loaded && s->info.threads > 0)
    bench_json_int(json, s->info.threads);
  else
    bench_json_null(json);
  bench_json_key(json, "prefill_batch");
  if (s->loaded)
    bench_json_int(json, s->info.max_batch);
  else
    bench_json_null(json);
  bench_json_key(json, "context_cap");
  if (s->loaded)
    bench_json_int(json, s->info.context);
  else
    bench_json_null(json);
  bench_json_key(json, "kv_dtype");
  bench_json_string(json, s->loaded ? s->info.kv_dtype : NULL);
  bench_json_key(json, "vocab_size");
  if (s->loaded)
    bench_json_int(json, s->info.vocab_size);
  else
    bench_json_null(json);
  bench_json_key(json, "threads_requested");
  bench_json_int(json, o->threads);
  bench_json_key(json, "prefill_batch_requested");
  if (o->prefill_batch)
    bench_json_int(json, o->prefill_batch);
  else
    bench_json_null(json);
  bench_json_key(json, "prewarm");
  bench_json_object_begin(json);
  bench_json_key(json, "seconds_requested");
  bench_json_double(json, o->prewarm_seconds);
  bench_json_key(json, "seconds_spent");
  bench_json_double(json, s->prewarm_spent_s);
  bench_json_key(json, "passes");
  bench_json_int(json, s->prewarm_passes);
  bench_json_key(json, "tokens_per_pass");
  bench_json_int(json, s->prewarm_tokens);
  bench_json_object_end(json);
  bench_json_key(json, "decoding");
  bench_json_string(json, "greedy argmax over the logits, first index of the maximum; EOS ignored");
  if (e->describe_resolved)
    e->describe_resolved(e->context, json);
  bench_json_object_end(json);
  bench_json_key(json, "notes");
  bench_json_array_begin(json);
  for (int i = 0; i < note_count; i++)
    bench_json_string(json, notes[i]);
  bench_json_array_end(json);
  bench_json_object_end(json);
}

static int append_markers(State *s) {
  if (!s->pending_count)
    return 0;
  FILE *file = fopen(s->markers_path, "a");
  if (!file)
    return -1;
  for (int i = 0; i < s->pending_count; i++) {
    const Marker *m = &s->pending[i];
    fputs("{\"name\":\"", file);
    fputs(m->name, file);
    fprintf(file, "\",\"t_ns\":%" PRIu64 ",\"request_index\":", m->t_ns);
    if (m->index < 0)
      fputs("null}\n", file);
    else
      fprintf(file, "%ld}\n", m->index);
  }
  s->pending_count = 0;
  return close_checked(file);
}

static void mark(State *s, const char *name, uint64_t t_ns, long index) {
  if (s->pending_count < MARKERS_MAX)
    s->pending[s->pending_count++] = (Marker){name, t_ns, index};
}

static int append_request(State *s, long index, uint64_t t_submit, const uint64_t *stamps, const int32_t *tokens,
                          long produced) {
  const BenchOptions *o = &s->options;
  int warmup = index < o->warmup_requests;
  FILE *file = fopen(s->requests_path, "a");
  if (!file)
    return -1;
  BenchJson json;
  bench_json_init(&json, file, 0);
  bench_json_object_begin(&json);
  bench_json_key(&json, "schema_version");
  bench_json_string(&json, BENCH_TRACE_SCHEMA_VERSION);
  bench_json_key(&json, "run_id");
  bench_json_string(&json, o->run_id);
  bench_json_key(&json, "request_index");
  bench_json_int(&json, index);
  bench_json_key(&json, "kind");
  bench_json_string(&json, warmup ? "warmup" : "measured");
  bench_json_key(&json, "perf_group");
  bench_json_string(&json, warmup ? NULL : o->perf_cycle[(index - o->warmup_requests) % o->perf_cycle_length]);
  bench_json_key(&json, "prompt_tokens");
  bench_json_int(&json, o->input_tokens);
  bench_json_key(&json, "output_tokens_requested");
  bench_json_int(&json, o->output_tokens);
  bench_json_key(&json, "manifest_sha256");
  bench_json_string(&json, o->manifest_sha256);
  bench_json_key(&json, "t_submit_ns");
  bench_json_uint(&json, t_submit);
  bench_json_key(&json, "t_first_token_ns");
  bench_json_uint(&json, stamps[0]);
  bench_json_key(&json, "t_token_ns");
  bench_json_array_begin(&json);
  for (long i = 0; i < produced; i++)
    bench_json_uint(&json, stamps[i]);
  bench_json_array_end(&json);
  bench_json_key(&json, "t_done_ns");
  bench_json_uint(&json, stamps[produced - 1]);
  bench_json_key(&json, "token_ids");
  bench_json_array_begin(&json);
  for (long i = 0; i < produced; i++)
    bench_json_int(&json, tokens[i]);
  bench_json_array_end(&json);
  bench_json_key(&json, "clock");
  bench_json_string(&json, BENCH_CLOCK);
  if (produced != o->output_tokens) {
    bench_json_key(&json, "notes");
    bench_json_array_begin(&json);
    bench_json_string(&json, "the engine stopped early: fewer tokens than requested (written as observed)");
    bench_json_array_end(&json);
  }
  bench_json_object_end(&json);
  fputc('\n', file);
  return close_checked(file);
}

/* The end of every path that got as far as clock.json: end anchor, clock.json, driver.json. */
static int write_end_files(State *s) {
  end_realtime = bench_realtime_ns();
  end_monotonic = bench_monotonic_ns();
  clock_end_set = 1;
  int bad = write_atomically(s->clock_path, clock_body, s) != 0;
  if (write_atomically(s->driver_path, driver_body, s))
    bad = 1;
  return bad ? -1 : 0;
}

/* An engine ended the process with exit() (TinyLlama.c fail()): keep what was written, add what is buffered, and end
 * with BENCH_EXIT_ENGINE (drivers/README.md §5). Runs after the engine's own exit handlers (registered later). */
static void on_exit_handler(void) {
  State *s = active_state;
  if (!s || s->finished)
    return;
  s->finished = 1;
  BenchEngine *e = s->engine;
  const char *message = e->failure ? e->failure(e->context) : NULL;
  bench_note("engine error: the engine ended the process%s%s", message ? ": " : "", message ? message : "");
  say(e, message ? message : "the engine ended the process");
  append_markers(s);
  if (e->finish && !s->engine_finished) {
    s->engine_finished = 1;
    e->finish(e->context, BENCH_EXIT_ENGINE, 1);
  }
  int code = write_end_files(s) ? BENCH_EXIT_WRITE : BENCH_EXIT_ENGINE;
  fflush(NULL);
  _exit(code);
}

/* ---- control pipe ----------------------------------------------------------------------------------------------- */

typedef struct {
  int to_harness, to_driver;
} Pipe;

static int open_retry(const char *path, int flags) {
  int fd;
  do
    fd = open(path, flags);
  while (fd < 0 && errno == EINTR);
  return fd;
}

static int pipe_open(Pipe *channel, const char *directory, char *error, size_t size) {
  char path[PATH_MAX];
  channel->to_harness = channel->to_driver = -1;
  /* drivers/README.md §3: to-harness for writing first, then to-driver for reading (no deadlock). */
  snprintf(path, sizeof(path), "%s/to-harness", directory);
  channel->to_harness = open_retry(path, O_WRONLY);
  if (channel->to_harness < 0) {
    snprintf(error, size, "cannot open %s: %s", path, strerror(errno));
    return -1;
  }
  snprintf(path, sizeof(path), "%s/to-driver", directory);
  channel->to_driver = open_retry(path, O_RDONLY);
  if (channel->to_driver < 0) {
    snprintf(error, size, "cannot open %s: %s", path, strerror(errno));
    return -1;
  }
  return 0;
}

static int pipe_send(Pipe *channel, const char *line, char *error, size_t size) {
  size_t n = strlen(line), done = 0;
  while (done < n) {
    ssize_t wrote = write(channel->to_harness, line + done, n - done);
    if (wrote < 0 && errno == EINTR)
      continue;
    if (wrote <= 0) {
      snprintf(error, size, "control pipe closed by the harness: %s", strerror(errno));
      return -1;
    }
    done += (size_t)wrote;
  }
  return 0;
}

/* Read one line from to-driver into `line` (without the '\n'). Returns 1 for a line, 0 for end of file (the harness
 * closed its end), -1 for a read error or an over-long line. */
static int pipe_read_line(Pipe *channel, char *line, size_t capacity) {
  size_t n = 0;
  for (;;) {
    char c;
    ssize_t got = read(channel->to_driver, &c, 1);
    if (got < 0 && errno == EINTR)
      continue;
    if (got < 0)
      return -1;
    if (got == 0)
      return 0;
    if (c == '\n')
      break;
    if (n + 1 < capacity)
      line[n++] = c;
    else
      return -1;
  }
  line[n] = 0;
  return 1;
}

static int pipe_wait_for_go(Pipe *channel, long index, char *error, size_t size) {
  char line[64], expected[64];
  snprintf(line, sizeof(line), "ready %ld\n", index);
  if (pipe_send(channel, line, error, size))
    return -1;
  int got = pipe_read_line(channel, line, sizeof(line));
  if (got <= 0) {
    snprintf(error, size, "expected 'go %ld', got %s", index,
             got ? "a read error or an over-long line" : "end of file");
    return -1;
  }
  snprintf(expected, sizeof(expected), "go %ld", index);
  if (strcmp(line, expected)) {
    snprintf(error, size, "expected 'go %ld', got '%s'", index, line);
    return -1;
  }
  return 0;
}

/* drivers/README.md §2 step 6 (contract 1.1): after `done n`, wait for `bye` or end of file before tearing down, so
 * the harness can read the process (numa_maps, ADR-034) while it is alive. The wait lies after t_done of the last
 * request, outside every timed window. End of file is not an error (the harness closed its end, e.g. after a timeout):
 * it is noted in driver.json. Any other line is a protocol error (exit 5). */
static int pipe_finish(Pipe *channel, long total, char *error, size_t size) {
  char line[64];
  snprintf(line, sizeof(line), "done %ld\n", total);
  if (pipe_send(channel, line, error, size))
    return -1;
  int got = pipe_read_line(channel, line, sizeof(line));
  if (got == 0) {
    bench_note("control pipe: end of file instead of 'bye' after 'done %ld' (the harness closed its end)", total);
    return 0;
  }
  if (got < 0) {
    snprintf(error, size, "expected 'bye', got a read error or an over-long line");
    return -1;
  }
  if (strcmp(line, "bye")) {
    snprintf(error, size, "expected 'bye', got '%s'", line);
    return -1;
  }
  return 0;
}

static void pipe_close(Pipe *channel) {
  if (channel->to_harness >= 0)
    close(channel->to_harness);
  if (channel->to_driver >= 0)
    close(channel->to_driver);
  channel->to_harness = channel->to_driver = -1;
}

/* ---- the run ---------------------------------------------------------------------------------------------------- */

static int join_path(char *out, const char *directory, const char *name) {
  return snprintf(out, PATH_MAX, "%s/%s", directory, name) >= PATH_MAX ? -1 : 0;
}

/* ADR-013: untimed forwards of the first min(input, 1024) prompt tokens from position 0, without logits, in prefill
 * batches, until at least `seconds` have passed (at least one pass when seconds > 0; none when 0). */
static void prewarm(State *s, const int32_t *prompt) {
  BenchEngine *e = s->engine;
  const BenchOptions *o = &s->options;
  int unit = o->input_tokens < 1024 ? (int)o->input_tokens : 1024;
  s->prewarm_tokens = unit;
  if (o->prewarm_seconds <= 0)
    return;
  uint64_t start = bench_monotonic_ns();
  uint64_t budget = (uint64_t)(o->prewarm_seconds * 1e9);
  do {
    for (int pos = 0; pos < unit;) {
      int count = unit - pos < s->info.max_batch ? unit - pos : s->info.max_batch;
      e->prefill(e->context, prompt + pos, count, pos, 0);
      pos += count;
    }
    s->prewarm_passes++;
  } while (bench_monotonic_ns() - start < budget);
  s->prewarm_spent_s = (double)(bench_monotonic_ns() - start) / 1e9;
}

int bench_main(int argc, char **argv, BenchEngine *engine) {
  static State state;
  State *s = &state;
  char error[1024] = "";
  memset(s, 0, sizeof(*s));
  s->engine = engine;
  signal(SIGPIPE, SIG_IGN); /* a harness that closed the pipe gives EPIPE (exit 5), not a silent death */

  int code = parse_options(argc, argv, engine, &s->options, error, sizeof(error));
  if (code) {
    say(engine, error);
    usage(argc ? argv[0] : "driver");
    return code;
  }
  const BenchOptions *o = &s->options;
  char engine_dir[PATH_MAX];
  if (join_path(engine_dir, o->output_dir, "engine") || join_path(s->requests_path, o->output_dir, "requests.jsonl") ||
      join_path(s->markers_path, o->output_dir, "markers.jsonl") ||
      join_path(s->clock_path, o->output_dir, "clock.json") ||
      join_path(s->driver_path, engine_dir, "driver.json")) {
    say(engine, "--output-dir is too long");
    return BENCH_EXIT_USAGE;
  }
  if (make_directories(engine_dir)) {
    snprintf(error, sizeof(error), "cannot create %s: %s", engine_dir, strerror(errno));
    say(engine, error);
    return BENCH_EXIT_WRITE;
  }
  /* 1. Start anchor (realtime first, then monotonic, back to back, as in the prior art) and clock.json, end null. */
  s->start_realtime = bench_realtime_ns();
  s->start_monotonic = bench_monotonic_ns();
  if (write_atomically(s->clock_path, clock_body, s)) {
    snprintf(error, sizeof(error), "cannot write %s: %s", s->clock_path, strerror(errno));
    say(engine, error);
    return BENCH_EXIT_WRITE;
  }
  active_state = s;
  atexit(on_exit_handler); /* before the engine registers its own handlers, so it runs after them */

  int32_t *ids = NULL, *tokens = NULL;
  uint64_t *stamps = NULL;
  size_t id_count = 0;
  Pipe control = {-1, -1};
  long positions = 0;
  int mismatched = 0;

  /* 2. Inputs, verified before the model is loaded. */
  FILE *model_file = fopen(o->model, "rb");
  if (!model_file) {
    snprintf(error, sizeof(error), "model unreadable: %s: %s", o->model, strerror(errno));
    code = BENCH_EXIT_INPUT;
    goto end;
  }
  fclose(model_file);
  if (bench_read_manifest_ids(o->manifest, &ids, &id_count, error, sizeof(error))) {
    code = BENCH_EXIT_INPUT;
    goto end;
  }
  if (id_count < (size_t)o->input_tokens) {
    snprintf(error, sizeof(error), "the manifest has %zu ids, fewer than --input-tokens %ld (prompt longer than it)",
             id_count, o->input_tokens);
    code = BENCH_EXIT_INPUT;
    goto end;
  }
  char digest[65];
  bench_prompt_sha256(ids, (size_t)o->input_tokens, digest);
  if (strcmp(digest, o->manifest_sha256)) {
    snprintf(error, sizeof(error), "manifest sha256 mismatch: ids[:%ld] hash to %s, expected %s", o->input_tokens,
             digest, o->manifest_sha256);
    code = BENCH_EXIT_INPUT;
    goto end;
  }
  tokens = malloc((size_t)o->output_tokens * sizeof(*tokens));
  stamps = malloc((size_t)o->output_tokens * sizeof(*stamps));
  if (!tokens || !stamps) {
    snprintf(error, sizeof(error), "out of memory for %ld output tokens", o->output_tokens);
    code = BENCH_EXIT_INTERNAL;
    goto end;
  }
  if (engine->configure && (code = engine->configure(engine->context, o, error, sizeof(error))))
    goto end;

  /* 3. Load. */
  mark(s, "load_start", bench_monotonic_ns(), -1);
  code = engine->load(engine->context, o, &s->info, error, sizeof(error));
  uint64_t load_end = bench_monotonic_ns();
  if (code) {
    if (append_markers(s))
      s->write_failed = 1;
    goto end;
  }
  s->loaded = 1;
  mark(s, "load_end", load_end, -1);
  if (append_markers(s)) {
    code = BENCH_EXIT_WRITE;
    goto end;
  }
  if (s->info.max_batch < 1 || s->info.vocab_size < 1) {
    snprintf(error, sizeof(error), "the engine reports prefill batch %d and vocabulary %d", s->info.max_batch,
             s->info.vocab_size);
    code = BENCH_EXIT_ENGINE;
    goto end;
  }
  if (s->info.context != o->context_cap) {
    snprintf(error, sizeof(error), "the engine allocated a context of %d positions, --context-cap is %ld",
             s->info.context, o->context_cap);
    code = BENCH_EXIT_ENGINE;
    goto end;
  }
  /* The vocabulary is known once the engine has loaded the model (README §2 step 2 checks it here, before prewarm). */
  for (long i = 0; i < o->input_tokens; i++)
    if (ids[i] >= s->info.vocab_size) {
      snprintf(error, sizeof(error), "prompt id %" PRId32 " at index %ld is outside the vocabulary (%d)", ids[i], i,
               s->info.vocab_size);
      code = BENCH_EXIT_INPUT;
      goto end;
    }

  /* 4. Prewarm (ADR-013); both markers even with 0 s. */
  mark(s, "prewarm_start", bench_monotonic_ns(), -1);
  prewarm(s, ids);
  mark(s, "prewarm_end", bench_monotonic_ns(), -1);
  if (append_markers(s)) {
    code = BENCH_EXIT_WRITE;
    goto end;
  }
  if (o->control_pipe && pipe_open(&control, o->control_pipe, error, sizeof(error))) {
    code = BENCH_EXIT_PIPE;
    goto end;
  }

  /* 5. Requests: warm-ups first. */
  const long total = o->warmup_requests + o->measured_requests;
  const int n = (int)o->input_tokens, max_batch = s->info.max_batch, vocab = s->info.vocab_size;
  const long output = o->output_tokens;
  for (long k = 0; k < total; k++) {
    if (o->control_pipe && pipe_wait_for_go(&control, k, error, sizeof(error))) {
      code = BENCH_EXIT_PIPE;
      goto end;
    }
    mark(s, "request_start", bench_monotonic_ns(), k);
    if (engine->reset)
      engine->reset(engine->context);
    long produced = 0;
    long nonfinite = 0, nonfinite_at = -1; /* logits that are NaN or infinite, and the token index where they came */
    /* ---- timed window: no file I/O and no allocation from t_submit to t_done ---------------------------------- */
    const uint64_t t_submit = bench_monotonic_ns();
    const float *logits = NULL;
    for (int pos = 0; pos < n;) {
      int count = n - pos < max_batch ? n - pos : max_batch;
      logits = engine->prefill(engine->context, ids + pos, count, pos, pos + count == n);
      pos += count;
    }
    if (logits) {
      int token = bench_argmax(logits, vocab);
      if (token < 0) {
        nonfinite = count_nonfinite(logits, vocab);
        nonfinite_at = 0;
      } else {
        tokens[0] = token;
        stamps[0] = bench_monotonic_ns();
        produced = 1;
      }
      for (long i = 1; produced && i < output; i++) {
        logits = engine->decode(engine->context, tokens[i - 1], n + (int)i - 1);
        if (!logits)
          break;
        token = bench_argmax(logits, vocab);
        if (token < 0) {
          nonfinite = count_nonfinite(logits, vocab);
          nonfinite_at = i;
          break;
        }
        tokens[i] = token;
        stamps[i] = bench_monotonic_ns();
        produced = i + 1;
      }
    }
    /* ---------------------------------------------------------------------------------------------------------- */
    if (!produced) {
      mark(s, "prefill_start", t_submit, k);
      append_markers(s);
      if (nonfinite)
        snprintf(error, sizeof(error),
                 "request %ld: %ld of %d logits for token 0 are NaN or infinite; no token was taken (engine error)", k,
                 nonfinite, vocab);
      else
        snprintf(error, sizeof(error), "request %ld: the engine returned no logits for the prompt", k);
      code = BENCH_EXIT_ENGINE;
      goto end;
    }
    mark(s, "prefill_start", t_submit, k);
    mark(s, "first_token", stamps[0], k);
    mark(s, "decode_end", stamps[produced - 1], k);
    if (append_request(s, k, t_submit, stamps, tokens, produced) || append_markers(s)) {
      snprintf(error, sizeof(error), "cannot write request %ld: %s", k, strerror(errno));
      code = BENCH_EXIT_WRITE;
      goto end;
    }
    s->requests_written++;
    positions = n + produced - 1;
    if (nonfinite) { /* the request is written as observed (the tokens before the bad logits), then the run fails */
      snprintf(error, sizeof(error),
               "request %ld: %ld of %d logits for token %ld are NaN or infinite; the request stops after %ld token(s) "
               "(engine error)",
               k, nonfinite, vocab, nonfinite_at, produced);
      code = BENCH_EXIT_ENGINE;
      goto end;
    }
    if (produced != output) {
      mismatched = 1;
      bench_note("request %ld produced %ld tokens, %ld requested", k, produced, output);
    }
  }
  if (engine->after_requests && positions > 0 &&
      (code = engine->after_requests(engine->context, (int)positions, error, sizeof(error))))
    goto end;
  if (o->control_pipe && pipe_finish(&control, total, error, sizeof(error))) {
    code = BENCH_EXIT_PIPE;
    goto end;
  }
  if (mismatched) {
    code = BENCH_EXIT_COUNT;
    snprintf(error, sizeof(error), "at least one request produced a different number of tokens than requested");
  }

end:
  /* 6. End (after `done n` and the wait for `bye`): end anchor, clock.json, driver.json; then the engine's own reports
   * and teardown. */
  if (code && error[0]) {
    say(engine, error);
    bench_note("%s", error);
  }
  pipe_close(&control);
  if (append_markers(s))
    s->write_failed = 1;
  s->finished = 1;
  if (write_end_files(s))
    s->write_failed = 1;
  if (engine->finish && !s->engine_finished) {
    s->engine_finished = 1;
    engine->finish(engine->context, code, 0);
  }
  free(ids);
  free(tokens);
  free(stamps);
  if (s->write_failed && (code == BENCH_EXIT_OK || code == BENCH_EXIT_COUNT)) {
    say(engine, "an output file could not be written");
    code = BENCH_EXIT_WRITE;
  }
  return code;
}
