#!/usr/bin/env bash
# Build the llama.cpp driver (ADR-005) and the cross-check tools from a llama.cpp tree and describe the build (ADR-026).
#
#   scripts/build-llamacpp.sh --source DIR --out DIR [--commit HEX] [--build-dir DIR]
#                             [--mode auto|cluster|local] [--require-amx] [--skip-compiler-check]
#
# --source               a llama.cpp tree at the pinned commit (configs/engines/llamacpp.yaml: b12864 = 2924a0e2).
#                        Read only: the CMake build tree lives in --build-dir, nothing is written into --source.
# --out                  receives llamacpp_driver (driver.programs of the engine config), llama-bench (the ADR-005
#                        cross-check), llama-simple (greedy text generation, the tests' agreement check) and
#                        build-facts.json: commit, compiler, compiler_version, flags, isa, openmp, options, warnings,
#                        programs (unknown -> null + a warning).
# --commit               the commit of --source; default: `git rev-parse HEAD` when --source is the top of a git work
#                        tree, else null + warning (a `git archive` export has no history).
# --build-dir            CMake build tree (default: <out>/cmake-build).
# --mode                 cluster: a Linux compute node (GGML_NATIVE=ON, so -march=native; GGML_OPENMP=OFF; the
#                        compiler must be GCC 14 or newer, see below). local: a development machine, CPU only
#                        (GGML_METAL=OFF, GGML_BLAS=OFF, GGML_ACCELERATE=OFF). auto (default): local on macOS,
#                        cluster elsewhere.
# --require-amx          fail (exit 3) unless the AMX kernels are compiled in: ggml compiles them only when the CPU
#                        backend is built with __AMX_INT8__ and __AVX512VNNI__ (llama.cpp@2924a0e:
#                        ggml/src/ggml-cpu/amx/amx.cpp:19). Use it on the cluster.
# --skip-compiler-check  cluster mode only: build with a compiler that is not GCC >= 14, recorded as a warning.
#
# Both modes: static libraries, GGML_NATIVE=ON, GGML_OPENMP=OFF (ADR-011: no OMP_* variables), GGML_BACKEND_DL=OFF and
# GGML_CPU_ALL_VARIANTS=OFF (GGML_NATIVE with GGML_BACKEND_DL is a configure error, ggml/src/ggml-cpu/CMakeLists.txt:
# 413-415), GGML_CCACHE=OFF, Release with CMake's default "-O3 -DNDEBUG". Every other llama.cpp option keeps its
# default and is recorded. The compiler is CMake's choice, or $CC/$CXX. Parallel jobs come from the machine.
# Exit codes: 0 built; 1 build failed (or the compiler policy refused); 2 usage; 3 --require-amx not met.
set -euo pipefail

die() { echo "build-llamacpp: $1" >&2; exit "${2:-1}"; }
usage() { sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }

source_dir="" out_dir="" commit="" build_dir="" mode=auto require_amx=0 skip_compiler_check=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) source_dir="${2:-}"; shift 2 ;;
    --out) out_dir="${2:-}"; shift 2 ;;
    --commit) commit="${2:-}"; shift 2 ;;
    --build-dir) build_dir="${2:-}"; shift 2 ;;
    --mode) mode="${2:-}"; shift 2 ;;
    --require-amx) require_amx=1; shift ;;
    --skip-compiler-check) skip_compiler_check=1; shift ;;
    -h|--help) usage ;;
    *) echo "build-llamacpp: unknown argument $1" >&2; usage ;;
  esac
done
[[ -n "$source_dir" && -n "$out_dir" ]] || usage
[[ "$mode" =~ ^(auto|cluster|local)$ ]] || die "--mode must be auto, cluster or local" 2
[[ -z "$commit" || "$commit" =~ ^[0-9a-f]{40}$ ]] || die "--commit must be 40 lower-case hex characters" 2
[[ -f "$source_dir/CMakeLists.txt" && -f "$source_dir/include/llama.h" && -f "$source_dir/ggml/include/ggml-cpu.h" ]] \
  || die "--source $source_dir is not a llama.cpp tree" 2
command -v cmake >/dev/null || die "cmake not found"
command -v python3 >/dev/null || die "python3 not found (writes build-facts.json)"
if [[ "$mode" == auto ]]; then
  if [[ "$(uname -s)" == Darwin ]]; then mode=local; else mode=cluster; fi
fi
if [[ $skip_compiler_check -eq 1 && "$mode" != cluster ]]; then
  die "--skip-compiler-check applies to --mode cluster only" 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_dir="$(cd "$source_dir" && pwd)"
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"
build_dir="${build_dir:-$out_dir/cmake-build}"
mkdir -p "$build_dir"
build_dir="$(cd "$build_dir" && pwd)"
warnings_file="$build_dir/warnings.jsonl"
: > "$warnings_file"
warn() { # code message field...
  python3 -c 'import json,sys; print(json.dumps({"code": sys.argv[1], "message": sys.argv[2], "fields": sys.argv[3:]}))' \
    "$@" >> "$warnings_file"
  echo "build-llamacpp: warning: $2" >&2
}

# ---- commit -------------------------------------------------------------------------------------------------------
commit_source="--commit"
if [[ -z "$commit" ]]; then
  top="$(git -C "$source_dir" rev-parse --show-toplevel 2>/dev/null || true)"
  if [[ -n "$top" && "$(cd "$top" && pwd)" == "$source_dir" ]]; then
    commit="$(git -C "$source_dir" rev-parse HEAD)"
    commit_source="git rev-parse HEAD"
    if [[ -n "$(git -C "$source_dir" status --porcelain 2>/dev/null)" ]]; then
      warn source_dirty "the llama.cpp work tree has uncommitted changes: the build is not the commit" commit
    fi
  else
    commit_source=null
    warn commit_unknown "no --commit and $source_dir is not a git work tree top: commit unknown" commit
  fi
fi

# ---- configure ----------------------------------------------------------------------------------------------------
cmake_options=(
  -DBUILD_SHARED_LIBS=OFF
  -DGGML_NATIVE=ON
  -DGGML_OPENMP=OFF
  -DGGML_BACKEND_DL=OFF
  -DGGML_CPU_ALL_VARIANTS=OFF
  -DGGML_CCACHE=OFF
)
if [[ "$mode" == local ]]; then
  # CPU only: no Metal, no BLAS, no Accelerate (they default to ON on Apple, ggml/CMakeLists.txt:95-98,193-194,240).
  cmake_options+=(-DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_ACCELERATE=OFF)
fi
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)}"
log="$build_dir/build.log"
{
  cmake -S "$repo_root/drivers" -B "$build_dir" -G "Unix Makefiles" \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG" \
    "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DLLAMACPP_SOURCE="$source_dir" \
    -DLLAMACPP_COMMIT="$commit" \
    "${cmake_options[@]}"
} > "$log" 2>&1 || { cat "$log" >&2; die "cmake configure failed (log: $log)"; }
[[ -f "$build_dir/llamacpp-config.json" && -f "$build_dir/compile_commands.json" ]] \
  || die "configure left no llamacpp-config.json or compile_commands.json in $build_dir"

# ---- compiler policy (cluster) --------------------------------------------------------------------------------------
# GCC >= 14 is this benchmark's policy for the cluster build, not a requirement stated by llama.cpp: PLAN.md WP-3.2 and
# VALIDATION.md V-LC-1 ask for it, after ADR-002 (consequences) recorded that the prior art's gcc-toolset-13 -O3 builds
# crashed in the AMX kernel (TinyLlama.c@6647545:docs/results/xengine-8b.md:584).
read -r c_id c_version cxx_id cxx_version < <(python3 -c '
import json, sys
c = json.load(open(sys.argv[1]))
print(c["c_compiler_id"] or "-", c["c_compiler_version"] or "-", c["cxx_compiler_id"] or "-", c["cxx_compiler_version"] or "-")
' "$build_dir/llamacpp-config.json")
compiler_policy=not-applicable
if [[ "$mode" == cluster ]]; then
  policy_ok=1
  for pair in "C:$c_id:$c_version" "CXX:$cxx_id:$cxx_version"; do
    IFS=: read -r lang id version <<< "$pair"
    major="${version%%.*}"
    if [[ "$id" != GNU || ! "$major" =~ ^[0-9]+$ || "$major" -lt 14 ]]; then
      policy_ok=0
      policy_message="the $lang compiler is $id $version; the cluster build requires GCC 14 or newer (PLAN.md WP-3.2, V-LC-1, ADR-002)"
    fi
  done
  if [[ $policy_ok -eq 1 ]]; then
    compiler_policy=passed
  elif [[ $skip_compiler_check -eq 1 ]]; then
    compiler_policy=skipped
    warn compiler_policy_skipped "$policy_message; built anyway (--skip-compiler-check)" compiler options.compiler_policy
  else
    die "$policy_message (set CC/CXX, or --skip-compiler-check to record an exception)"
  fi
fi

# ---- ISA: what the CPU backend is compiled for ----------------------------------------------------------------------
# The predefined macros of the compile command of ggml's AMX source decide whether the AMX kernels exist
# (ggml/src/ggml-cpu/amx/amx.cpp:19, ggml-cpu.cpp:46). The command is taken from compile_commands.json and re-run with
# -dM -E on an empty input: the compiler and flags are exactly the build's.
isa_file="$build_dir/isa-macros.json"
python3 - "$build_dir/compile_commands.json" "$isa_file" <<'EOF' || die "cannot probe the CPU backend's ISA macros"
import json, shlex, subprocess, sys

commands = json.load(open(sys.argv[1]))
entry = next((e for e in commands if e["file"].endswith("ggml/src/ggml-cpu/amx/amx.cpp")), None)
result = {"source": "ggml/src/ggml-cpu/amx/amx.cpp", "macros": None, "error": None}
if entry is None:
    result["error"] = "no compile command for ggml/src/ggml-cpu/amx/amx.cpp"
else:
    words = shlex.split(entry.get("command") or " ".join(entry["arguments"]))
    argv, skip = [], False
    for word in words:
        if skip:
            skip = False
            continue
        if word in ("-o", "-MF", "-MT", "-MQ"):
            skip = True
            continue
        if word in ("-c", "-MD", "-MMD") or word == entry["file"] or word.endswith("amx/amx.cpp"):
            continue
        argv.append(word)
    run = subprocess.run(argv + ["-dM", "-E", "-x", "c++", "-"], input="", capture_output=True, text=True,
                         cwd=entry.get("directory"))
    if run.returncode:
        result["error"] = run.stderr.strip()[:500]
    else:
        wanted = ("__x86_64__", "__aarch64__", "__AVX2__", "__AVX512F__", "__AVX512BW__", "__AVX512VNNI__",
                  "__AVX512BF16__", "__AVXVNNI__", "__AMX_TILE__", "__AMX_INT8__", "__AMX_BF16__", "__ARM_NEON",
                  "__ARM_FEATURE_DOTPROD", "__ARM_FEATURE_MATMUL_INT8", "__ARM_FEATURE_SVE")
        defined = {line.split()[1] for line in run.stdout.splitlines() if line.startswith("#define ")}
        result["macros"] = {name: name in defined for name in wanted}
json.dump(result, open(sys.argv[2], "w"), indent=2)
EOF
amx_compiled="$(python3 -c '
import json, sys
m = json.load(open(sys.argv[1]))["macros"]
print("null" if m is None else ("true" if m["__AMX_INT8__"] and m["__AVX512VNNI__"] else "false"))
' "$isa_file")"
if [[ "$amx_compiled" != true ]]; then
  if [[ $require_amx -eq 1 ]]; then
    die "--require-amx: the CPU backend is not compiled with __AMX_INT8__ and __AVX512VNNI__ (see $isa_file)" 3
  fi
  if [[ "$amx_compiled" == null ]]; then
    warn amx_unknown "the CPU backend's ISA macros could not be read ($isa_file): AMX compile state unknown" isa options.amx_compiled
  else
    warn amx_not_compiled "the AMX kernels are not compiled (no __AMX_INT8__/__AVX512VNNI__): Q8_0 prefill cannot use AMX with this build" isa options.amx_compiled
  fi
fi

# ---- build --------------------------------------------------------------------------------------------------------
targets=(llamacpp_driver llama-bench llama-simple)
cmake --build "$build_dir" --parallel "$jobs" --target "${targets[@]}" >> "$log" 2>&1 \
  || { tail -n 60 "$log" >&2; die "build failed (log: $log)"; }
cp -f "$build_dir/llamacpp_driver" "$out_dir/llamacpp_driver"
for program in llama-bench llama-simple; do
  cp -f "$build_dir/bin/$program" "$out_dir/$program"
done
driver_warnings="$(grep -c 'llamacpp_driver.cpp.*warning:\|bench\.c.*warning:' "$log" || true)"
if [[ "$driver_warnings" != 0 ]]; then
  warn compiler_warnings "$driver_warnings compiler warning line(s) in the driver or drivers/common ($log)" warnings
fi

# AMX instructions in the driver binary (x86-64 with objdump only): the opcodes ggml's AMX kernels emit.
amx_instructions=null
if [[ "$amx_compiled" == true ]] && command -v objdump >/dev/null; then
  amx_instructions="$(objdump -d --no-show-raw-insn "$out_dir/llamacpp_driver" 2>/dev/null | grep -cE '\b(tdpbssd|tdpbusd|tdpbf16ps|tileloadd|tileloaddt1)\b' || true)"
fi
host_amx=null
if [[ -r /proc/cpuinfo ]]; then
  if grep -qw amx_int8 /proc/cpuinfo; then host_amx=true; else host_amx=false; fi
fi

# ---- build-facts.json ---------------------------------------------------------------------------------------------
BL_BUILD="$build_dir" BL_COMMIT="$commit" BL_COMMIT_SOURCE="$commit_source" BL_SOURCE="$source_dir" BL_MODE="$mode" \
BL_REQUIRE_AMX="$require_amx" BL_AMX="$amx_compiled" BL_AMX_INSTRUCTIONS="$amx_instructions" BL_HOST_AMX="$host_amx" \
BL_POLICY="$compiler_policy" \
python3 - "$out_dir/build-facts.json" "${cmake_options[@]}" <<'EOF'
import json, os, shlex, subprocess, sys

env = os.environ
build = env["BL_BUILD"]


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
with open(os.path.join(build, "llamacpp-config.json")) as handle:
    config = json.load(handle)
with open(os.path.join(build, "isa-macros.json")) as handle:
    isa_probe = json.load(handle)
with open(os.path.join(build, "compile_commands.json")) as handle:
    commands = json.load(handle)


def command_of(suffix):
    found = [e for e in commands if e["file"].endswith(suffix)]
    if not found:
        warnings.append(warning("compile_command_unknown", f"no compile command for {suffix}", "options.compile"))
        return None
    return found[0].get("command") or " ".join(found[0].get("arguments", []))


def flags_of(command, source):
    """Compiler flags of one command: no compiler, no input/output, no include directories."""
    if command is None:
        return None
    words, out, skip = shlex.split(command)[1:], [], False
    for word in words:
        if skip:
            skip = False
            continue
        if word in ("-o", "-MF", "-MT", "-MQ", "-I", "-isystem"):
            skip = True
            continue
        if word in ("-c", "-MD", "-MMD") or word.startswith("-I") or word.endswith(source):
            continue
        out.append(word)
    return out


sources = {
    "ggml-cpu.c": "ggml/src/ggml-cpu/ggml-cpu.c",
    "amx.cpp": "ggml/src/ggml-cpu/amx/amx.cpp",
    "mmq.cpp": "ggml/src/ggml-cpu/amx/mmq.cpp",
    "llama.cpp": "src/llama.cpp",
    "llamacpp_driver.cpp": "drivers/llamacpp_driver.cpp",
    "bench.c": "drivers/common/bench.c",
}
compile_commands = {name: command_of(path) for name, path in sources.items()}
flags = flags_of(compile_commands["ggml-cpu.c"], sources["ggml-cpu.c"])
if flags is None:
    warnings.append(warning("flags_unknown", "no compile command for ggml-cpu.c: flags unknown", "flags"))

cxx = config["cxx_compiler"]
version = first_line([cxx, "--version"])
if version is None:
    warnings.append(warning("compiler_version_unknown", f"{cxx} --version printed nothing", "compiler_version"))

macros = isa_probe["macros"]
amx = {"true": True, "false": False}.get(env["BL_AMX"])
if macros is None:
    isa = None
    warnings.append(warning("isa_unknown", f"ISA macros not readable: {isa_probe['error']}", "isa"))
else:
    on = [name.strip("_") for name, value in macros.items() if value]
    arch = "x86-64" if macros["__x86_64__"] else "aarch64" if macros["__aarch64__"] else config["system_processor"]
    if amx:
        kernels = "AMX-INT8 kernels compiled (AMX extra buffer type for Q4_0/Q4_1/Q8_0/K-quants/IQ4_XS)"
    elif macros["__AVX512F__"]:
        kernels = "AVX-512 kernels compiled, no AMX kernels"
    else:
        kernels = "no AVX-512 or AMX kernels"
    isa = f"{arch}: {kernels}; CPU backend predefined macros: {', '.join(on) or 'none'}"

openmp_cmd = compile_commands["ggml-cpu.c"]
openmp = bool(openmp_cmd and "-DGGML_USE_OPENMP" in shlex.split(openmp_cmd))
amx_instructions = env["BL_AMX_INSTRUCTIONS"]
host_amx = {"true": True, "false": False}.get(env["BL_HOST_AMX"])
if host_amx is None:
    warnings.append(warning("host_amx_unknown", "no /proc/cpuinfo on the build host: its AMX support is not recorded",
                            "options.build_host_cpu_amx"))
programs = {"llamacpp_driver": "llamacpp_driver", "llama-bench": "llama-bench", "llama-simple": "llama-simple"}
facts = {
    "commit": env["BL_COMMIT"] or None,
    "compiler": cxx,
    "compiler_version": version,
    "flags": flags,
    "isa": isa,
    "openmp": openmp,
    "programs": programs,
    "options": {
        "mode": env["BL_MODE"],
        "build_type": "Release",
        "generator": "Unix Makefiles",
        "commit_source": None if env["BL_COMMIT_SOURCE"] == "null" else env["BL_COMMIT_SOURCE"],
        "source_dir": env["BL_SOURCE"],
        "cmake_options": sys.argv[2:],
        "cmake_resolved": config["options"],
        "c_compiler": {"id": config["c_compiler_id"], "version": config["c_compiler_version"]},
        "cxx_compiler": {"id": config["cxx_compiler_id"], "version": config["cxx_compiler_version"]},
        "compiler_policy": env["BL_POLICY"],
        "compiler_policy_rule": "cluster: GCC >= 14 for C and C++ (PLAN.md WP-3.2, VALIDATION.md V-LC-1, ADR-002); "
        "a benchmark policy from the prior art's crash with gcc-toolset-13, not a llama.cpp requirement",
        "system_processor": config["system_processor"],
        "isa_macros": macros,
        "isa_probe": "predefined macros of the compile command of ggml/src/ggml-cpu/amx/amx.cpp (-dM -E)",
        "amx_compiled": amx,
        "amx_rule": "llama.cpp@2924a0e:ggml/src/ggml-cpu/amx/amx.cpp:19: the AMX buffer type is compiled only with "
        "__AMX_INT8__ and __AVX512VNNI__; it is used at run time only after ggml_amx_init (arch_prctl XTILEDATA) "
        "succeeds and with repack on",
        "amx_instructions_in_driver": None if amx_instructions == "null" else int(amx_instructions),
        "require_amx": env["BL_REQUIRE_AMX"] == "1",
        "build_host_cpu_amx": host_amx,
        "flags_source": "compile command of ggml/src/ggml-cpu/ggml-cpu.c (include directories, input and output "
        "removed)",
        "compile": compile_commands,
        "cmake_version": first_line(["cmake", "--version"]),
        "build_log": os.path.join(build, "build.log"),
    },
    "warnings": warnings,
}
target = sys.argv[1]
with open(target + ".tmp", "w") as handle:
    json.dump(facts, handle, indent=2)
    handle.write("\n")
os.replace(target + ".tmp", target)
EOF
echo "build-llamacpp: built ${targets[*]} into $out_dir (facts: $out_dir/build-facts.json)" >&2
