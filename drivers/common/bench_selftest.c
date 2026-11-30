/* A command-line probe of drivers/common for tests (tests/drivers/): SHA-256, the manifest reader, the JSON writer and
 * the argmax, each checked against Python's own implementation. Not used by any benchmark run. */
#include "bench.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int usage(void) {
  fputs("usage: bench_selftest sha256 FILE | prompt-sha256 MANIFEST N | manifest MANIFEST | json-string TEXT |\n"
        "                      json-sample | argmax X...\n",
        stderr);
  return 2;
}

static int sha256_file(const char *path) {
  FILE *file = fopen(path, "rb");
  if (!file)
    return 3;
  BenchSha256 sha;
  bench_sha256_init(&sha);
  unsigned char buffer[4093]; /* an odd size, so block boundaries fall inside reads */
  size_t got;
  while ((got = fread(buffer, 1, sizeof(buffer), file)) > 0)
    bench_sha256_update(&sha, buffer, got);
  fclose(file);
  unsigned char digest[32];
  bench_sha256_final(&sha, digest);
  for (int i = 0; i < 32; i++)
    printf("%02x", digest[i]);
  putchar('\n');
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 2)
    return usage();
  const char *command = argv[1];
  char error[512];
  if (!strcmp(command, "sha256") && argc == 3)
    return sha256_file(argv[2]);
  if ((!strcmp(command, "prompt-sha256") && argc == 4) || (!strcmp(command, "manifest") && argc == 3)) {
    int32_t *ids = NULL;
    size_t count = 0;
    if (bench_read_manifest_ids(argv[2], &ids, &count, error, sizeof(error))) {
      fprintf(stderr, "%s\n", error);
      return 3;
    }
    if (!strcmp(command, "manifest")) {
      BenchJson json;
      bench_json_init(&json, stdout, 0);
      bench_json_object_begin(&json);
      bench_json_key(&json, "count");
      bench_json_uint(&json, count);
      bench_json_key(&json, "ids");
      bench_json_array_begin(&json);
      for (size_t i = 0; i < count; i++)
        bench_json_int(&json, ids[i]);
      bench_json_array_end(&json);
      bench_json_object_end(&json);
      putchar('\n');
    } else {
      long n = strtol(argv[3], NULL, 10);
      if (n < 0 || (size_t)n > count) {
        free(ids);
        return 3;
      }
      char hex[65];
      bench_prompt_sha256(ids, (size_t)n, hex);
      puts(hex);
    }
    free(ids);
    return 0;
  }
  if (!strcmp(command, "json-string") && argc == 3) {
    BenchJson json;
    bench_json_init(&json, stdout, 0);
    bench_json_string(&json, argv[2]);
    putchar('\n');
    return 0;
  }
  if (!strcmp(command, "json-sample") && argc == 2) { /* every writer call, nested, pretty-printed */
    BenchJson json;
    bench_json_init(&json, stdout, 1);
    bench_json_object_begin(&json);
    bench_json_key(&json, "empty_object");
    bench_json_object_begin(&json);
    bench_json_object_end(&json);
    bench_json_key(&json, "empty_array");
    bench_json_array_begin(&json);
    bench_json_array_end(&json);
    bench_json_key(&json, "values");
    bench_json_array_begin(&json);
    bench_json_int(&json, -42);
    bench_json_uint(&json, 18446744073709551615ULL);
    bench_json_double(&json, 0.25);
    bench_json_double(&json, (double)INFINITY);
    bench_json_bool(&json, 1);
    bench_json_bool(&json, 0);
    bench_json_null(&json);
    bench_json_string(&json, NULL);
    bench_json_string(&json, "quote \" backslash \\ tab \t newline \n bell \a");
    bench_json_array_end(&json);
    bench_json_key(&json, "nested");
    bench_json_object_begin(&json);
    bench_json_key(&json, "a");
    bench_json_array_begin(&json);
    bench_json_object_begin(&json);
    bench_json_key(&json, "b");
    bench_json_int(&json, 1);
    bench_json_object_end(&json);
    bench_json_array_end(&json);
    bench_json_object_end(&json);
    bench_json_object_end(&json);
    putchar('\n');
    return json.failed;
  }
  if (!strcmp(command, "argmax") && argc >= 3) {
    int n = argc - 2;
    float *values = malloc((size_t)n * sizeof(*values));
    if (!values)
      return 1;
    for (int i = 0; i < n; i++)
      values[i] = strtof(argv[i + 2], NULL);
    printf("%d\n", bench_argmax(values, n));
    free(values);
    return 0;
  }
  return usage();
}
