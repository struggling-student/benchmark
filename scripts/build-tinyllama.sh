#!/usr/bin/env bash
# Build the TinyLlama.c drivers (ADR-006) from a TinyLlama.c source tree and describe the build (ADR-026).
#
#   scripts/build-tinyllama.sh --source DIR --out DIR [--commit HEX] [--build-dir DIR]
#                              [--require-amx] [--with-engine-cli] [--pcre2 auto|on|off]
#
# --source           a TinyLlama.c tree at the pinned commit (configs/engines/tinyllama.yaml). Read only: nothing is
#                    written into it (the CMake build tree lives in --build-dir).
# --out              receives tinyllama_driver_fp32, tinyllama_driver_q8 (driver.programs of the engine config) and
#                    build-facts.json: commit, compiler, compiler_version, flags, isa, openmp, options, warnings
#                    (unknown -> null + a warning).
# --commit           the commit of --source; default: `git rev-parse HEAD` when --source is the top of a git work tree,
#                    else null + warning (a `git archive` export has no history).
# --build-dir        CMake build tree (default: <out>/cmake-build).
# --require-amx      fail unless the compiler builds TinyLlama.c's AMX kernels (x86-64 and <amxtileintrin.h> or
#                    <amxintrin.h>, TinyLlama.c@c5c73e3:src/kernels/gemm.c:212-213). Use it on the cluster.
# --with-engine-cli  also build TinyLlama.c's own `run` and `runq` into --out (the --benchmark --json cross-check).
# --pcre2            TinyLlama.c's regex pre-tokenizer (only its tokenizer uses it; the drivers never tokenize).
#                    auto (default) = on when pkg-config finds libpcre2-8.
#
# Release build (TinyLlama.c's MODE=release: -O3, asserts on), no -march=native (TinyLlama.c dispatches AVX-512 and
# AMX at run time). The compiler is CMake's choice, or $CC. Parallel jobs come from the machine, never a literal.
# Exit codes: 0 built; 1 build failed; 2 usage; 3 --require-amx not met.
set -euo pipefail

die() { echo "build-tinyllama: $*" >&2; exit "${2:-1}"; }
usage() { sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

source_dir="" out_dir="" commit="" build_dir="" require_amx=0 engine_cli=0 pcre2=auto
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) source_dir="${2:-}"; shift 2 ;;
    --out) out_dir="${2:-}"; shift 2 ;;
    --commit) commit="${2:-}"; shift 2 ;;
    --build-dir) build_dir="${2:-}"; shift 2 ;;
    --require-amx) require_amx=1; shift ;;
    --with-engine-cli) engine_cli=1; shift ;;
    --pcre2) pcre2="${2:-}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "build-tinyllama: unknown argument $1" >&2; usage ;;
  esac
done
[[ -n "$source_dir" && -n "$out_dir" ]] || usage
[[ "$pcre2" =~ ^(auto|on|off)$ ]] || die "--pcre2 must be auto, on or off" 2
[[ -z "$commit" || "$commit" =~ ^[0-9a-f]{40}$ ]] || die "--commit must be 40 lower-case hex characters" 2
[[ -f "$source_dir/CMakeLists.txt" && -f "$source_dir/src/core/runtime.h" ]] \
  || die "--source $source_dir is not a TinyLlama.c tree" 2
command -v cmake >/dev/null || die "cmake not found"
command -v python3 >/dev/null || die "python3 not found (writes build-facts.json)"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$(cd "$source_dir" && pwd)"
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
build_dir="${build_dir:-$out_dir/cmake-build}"
mkdir -p "$build_dir"
build_dir="$(cd "$build_dir" && pwd)"
warnings_file="$build_dir/warnings.jsonl"
: > "$warnings_file"
warn() { # code message
  python3 -c 'import json,sys; print(json.dumps({"code": sys.argv[1], "message": sys.argv[2], "fields": sys.argv[3:]}))' \
    "$@" >> "$warnings_file"
  echo "build-tinyllama: warning: $2" >&2
}

# ---- commit -------------------------------------------------------------------------------------------------------
commit_source="--commit"
if [[ -z "$commit" ]]; then
  top="$(git -C "$source_dir" rev-parse --show-toplevel 2>/dev/null || true)"
  if [[ -n "$top" && "$(cd "$top" && pwd)" == "$source_dir" ]]; then
    commit="$(git -C "$source_dir" rev-parse HEAD)"
    commit_source="git rev-parse HEAD"
    if [[ -n "$(git -C "$source_dir" status --porcelain 2>/dev/null)" ]]; then
      warn source_dirty "the TinyLlama.c work tree has uncommitted changes: the build is not the commit" commit
    fi
  else
    commit_source=null
    warn commit_unknown "no --commit and $source_dir is not a git work tree top: commit unknown" commit
  fi
fi

# ---- PCRE2 --------------------------------------------------------------------------------------------------------
if [[ "$pcre2" == auto ]]; then
  if command -v pkg-config >/dev/null && pkg-config --exists libpcre2-8; then pcre2=on; else
    pcre2=off
    warn pcre2_off "libpcre2-8 not found: TinyLlama.c built without its regex pre-tokenizer (the drivers do not tokenize; the engine CLI cannot read versioned tokenizers)" options.tinyllama_pcre2
  fi
fi
pcre2_cmake=$([[ "$pcre2" == on ]] && echo ON || echo OFF)

# ---- configure and build ------------------------------------------------------------------------------------------
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)}"
log="$build_dir/build.log"
{
  cmake -S "$repo_root/drivers" -B "$build_dir" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DTINYLLAMA_SOURCE="$source_dir" \
    -DTINYLLAMA_COMMIT="$commit" \
    -DTINYLLAMA_PCRE2="$pcre2_cmake" \
    -DTINYLLAMA_NATIVE=OFF
} > "$log" 2>&1 || { cat "$log" >&2; die "cmake configure failed (log: $log)"; }

compiler="$(sed -n 's/^CMAKE_C_COMPILER:[A-Z]*=//p' "$build_dir/CMakeCache.txt" | head -n1)"
[[ -n "$compiler" ]] || die "cannot read CMAKE_C_COMPILER from $build_dir/CMakeCache.txt"

# Does this compiler build TinyLlama.c's AVX-512 and AMX kernels? The same conditions as the engine's sources.
probe="$build_dir/isa-probe.c"
cat > "$probe" <<'EOF'
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
BENCH_AVX512=1
#if defined(__has_include)
#if __has_include(<amxtileintrin.h>) || __has_include(<amxintrin.h>)
BENCH_AMX=1
#endif
#endif
#endif
EOF
probe_out="$("$compiler" -E -P "$probe" 2>/dev/null || true)"
avx512_compiled=$([[ "$probe_out" == *BENCH_AVX512=1* ]] && echo true || echo false)
amx_compiled=$([[ "$probe_out" == *BENCH_AMX=1* ]] && echo true || echo false)
target="$("$compiler" -dumpmachine 2>/dev/null || uname -m)"
if [[ "$amx_compiled" != true ]]; then
  if [[ $require_amx -eq 1 ]]; then
    die "--require-amx: $compiler ($target) does not build TinyLlama.c's AMX kernels (x86-64 with <amxtileintrin.h> or <amxintrin.h> needed)" 3
  fi
  warn amx_not_compiled "the AMX kernels are not compiled ($target): Q8 prefill cannot use AMX-INT8 with this build" isa options.amx_compiled
fi
host_amx=null
if [[ -r /proc/cpuinfo ]]; then
  if grep -qw amx_tile /proc/cpuinfo; then host_amx=true; else host_amx=false; fi
fi

targets=(tinyllama_driver_fp32 tinyllama_driver_q8)
[[ $engine_cli -eq 1 ]] && targets+=(run runq)
cmake --build "$build_dir" --parallel "$jobs" --target "${targets[@]}" >> "$log" 2>&1 \
  || { tail -n 60 "$log" >&2; die "build failed (log: $log)"; }
compiler_warnings="$(grep -c 'warning:' "$log" || true)"
if [[ "$compiler_warnings" != 0 ]]; then
  warn compiler_warnings "$compiler_warnings compiler warning line(s) in $log" warnings
fi
for program in "${targets[@]}"; do
  cp -f "$build_dir/$program" "$out_dir/$program"
done

# ---- build-facts.json ---------------------------------------------------------------------------------------------
BT_BUILD="$build_dir" BT_COMPILER="$compiler" BT_COMMIT="$commit" BT_COMMIT_SOURCE="$commit_source" \
BT_SOURCE="$source_dir" BT_TARGET="$target" BT_AMX="$amx_compiled" BT_AVX512="$avx512_compiled" \
BT_REQUIRE_AMX="$require_amx" BT_HOST_AMX="$host_amx" BT_PCRE2="$pcre2" BT_ENGINE_CLI="$engine_cli" \
python3 - "$out_dir/build-facts.json" <<'EOF'
import json, os, shlex, subprocess, sys

env = os.environ
build, compiler = env["BT_BUILD"], env["BT_COMPILER"]


def first_line(argv):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=30)
        text = (out.stdout or out.stderr).strip().splitlines()
        return text[0] if text else None
    except (OSError, subprocess.SubprocessError):
        return None


def warning(code, message, *fields):
    return {"code": code, "message": message, "fields": list(fields)}


with open(os.path.join(build, "warnings.jsonl")) as handle:
    warnings = [json.loads(line) for line in handle if line.strip()]

# TinyLlama.c records its flags in <build>/config as "<compiler> <CPPFLAGS CFLAGS LDFLAGS LDLIBS>".
flags = None
try:
    with open(os.path.join(build, "config")) as handle:
        words = shlex.split(handle.read().strip())
    flags = words[1:] if words and words[0] == compiler else words
except OSError:
    warnings.append(warning("flags_unknown", "TinyLlama.c's <build>/config file is missing", "flags"))


def commands_of(suffix):
    """Every compile command of a driver source (tinyllama_driver.c is compiled once per program); None if unknown."""
    try:
        with open(os.path.join(build, "compile_commands.json")) as handle:
            found = [
                entry.get("command") or " ".join(entry.get("arguments", []))
                for entry in json.load(handle)
                if entry["file"].endswith(suffix)
            ]
    except (OSError, ValueError, KeyError):
        found = []
    if not found:
        warnings.append(
            warning("compile_command_unknown", f"no compile command for {suffix} in compile_commands.json",
                    "options.driver_compile")
        )
        return None
    return found


try:
    with open(os.path.join(build, "tinyllama-sources.json")) as handle:
        sources = json.load(handle)
except (OSError, ValueError):
    sources = None
    warnings.append(warning("sources_unknown", "tinyllama-sources.json is missing", "options.tinyllama_sources"))

version = first_line([compiler, "--version"])
if version is None:
    warnings.append(warning("compiler_version_unknown", f"{compiler} --version printed nothing", "compiler_version"))
amx, avx512, target = env["BT_AMX"] == "true", env["BT_AVX512"] == "true", env["BT_TARGET"]
if amx:
    isa = "x86-64: AVX-512 and AMX (AMX-INT8, AMX-BF16) kernels compiled; chosen at run time (LLAMA_KERNELS)"
elif avx512:
    isa = "x86-64: AVX-512 kernels compiled, no AMX; chosen at run time (LLAMA_KERNELS)"
else:
    isa = f"{target}: scalar kernels only (no AVX-512 or AMX code compiled)"
host_amx = {"true": True, "false": False}.get(env["BT_HOST_AMX"])
engine_cli = env["BT_ENGINE_CLI"] == "1"
facts = {
    "commit": env["BT_COMMIT"] or None,
    "compiler": compiler,
    "compiler_version": version,
    "flags": flags,
    "isa": isa,
    "openmp": False,
    "options": {
        "build_type": "Release",
        "generator": "Unix Makefiles",
        "commit_source": None if env["BT_COMMIT_SOURCE"] == "null" else env["BT_COMMIT_SOURCE"],
        "source_dir": env["BT_SOURCE"],
        "target": target,
        "avx512_compiled": avx512,
        "amx_compiled": amx,
        "amx_rule": "TinyLlama.c@c5c73e3:src/kernels/gemm.c:212-213: x86-64, GCC or Clang, and <amxtileintrin.h> "
        "or <amxintrin.h>; the kernel is chosen at run time and needs the kernel's AMX permission",
        "require_amx": env["BT_REQUIRE_AMX"] == "1",
        "build_host_cpu_amx": host_amx,
        "tinyllama_pcre2": env["BT_PCRE2"] == "on",
        "tinyllama_native": False,
        "tinyllama_build_tests": False,
        "openmp_note": "TinyLlama.c has no OpenMP backend (its CMakeLists.txt refuses OPENMP); it runs its own "
        "worker teams",
        "tinyllama_sources": sources,
        "driver_compile": {
            "drivers/tinyllama_driver.c": commands_of("drivers/tinyllama_driver.c"),
            "drivers/common/bench.c": commands_of("drivers/common/bench.c"),
        },
        "cmake_version": first_line(["cmake", "--version"]),
        "programs": {"fp32": "tinyllama_driver_fp32", "q8": "tinyllama_driver_q8"},
        "engine_cli": {"run": "run", "runq": "runq"} if engine_cli else None,
        "build_log": os.path.join(build, "build.log"),
    },
    "warnings": warnings,
}
if host_amx is None:
    facts["warnings"].append(
        warning("host_amx_unknown", "no /proc/cpuinfo on the build host: its AMX support is not recorded",
                "options.build_host_cpu_amx")
    )
target_path = sys.argv[1]
with open(target_path + ".tmp", "w") as handle:
    json.dump(facts, handle, indent=2)
    handle.write("\n")
os.replace(target_path + ".tmp", target_path)
EOF
echo "build-tinyllama: built ${targets[*]} into $out_dir (facts: $out_dir/build-facts.json)" >&2
