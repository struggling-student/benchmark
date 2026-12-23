"""The `bench` command line: `prepare`, `build`, `plan`, `run`, `campaign`, `check`.

Output goes to stdout; diagnostics (logging) go to stderr, set globally with `--log-level` or the
`BENCH_LOG_LEVEL` environment variable. Exit codes: 0 success, 1 a run finished but is `invalid`
(or `bench check` found errors), 2 a usage, configuration, placement or engine-selection error or a
subcommand that is not implemented yet.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import logging
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import ArtifactError
from .config import (
    CHECKPOINT_CLASSES,
    KEY_PATTERN,
    KIND_DIRS,
    REPO_ROOT,
    Cell,
    ConfigError,
    EngineConfig,
    ModelConfig,
    PlacementConfig,
    Protocol,
    Shape,
    WorkloadSuite,
    config_path,
    expand_campaign,
    load_campaign,
    load_config,
    load_engine,
    load_model,
    load_placement,
    load_workload,
)
from .engines.base import CellPlan, Engine, EngineError, RunPaths
from .launch import LaunchError
from .logging import LOG_LEVELS, configure_logging
from .placement import PlacementError, resolve
from .store import (
    ADHOC_CAMPAIGN,
    ManifestInfo,
    StoreError,
    Terminated,
    campaign_dir,
    execute_cell,
    load_manifest,
    prompt_sha256,
    reserve_run,
    terminate_on_signals,
)
from .topology import Topology, discover
from .types import ResolvedPlacement

# Not __name__: `python -m bench.cli` runs this module as "__main__", which sits outside the `bench`
# logger hierarchy that configure_logging() sets up and would silently drop every message here.
logger = logging.getLogger("bench.cli")

DEFAULT_RESULTS_ROOT = REPO_ROOT / "results" / "_local"
NOT_IMPLEMENTED: dict[str, tuple[str, str]] = {}
EXIT_OK, EXIT_INVALID, EXIT_ERROR = 0, 1, 2


class CliError(RuntimeError):
    """A user-facing error: printed as `error: ...`, exit code 2."""


# --------------------------------------------------------------------------------------------------
# bench plan
# --------------------------------------------------------------------------------------------------


def _amx_text(cell: Cell) -> str:
    expected = cell.amx_expected
    phases = [name for name in ("prefill", "decode") if expected[name]]
    return ",".join(phases) if phases else "none"


def _cmd_plan(args: argparse.Namespace) -> int:
    from . import estimate  # local import: keeps this subcommand's edit self-contained

    campaign = load_campaign(args.campaign)
    try:
        profile = estimate.load_node_profile(args.node)
        budget = estimate.budget_from_profile(profile)
        if args.topology:
            from .topology import discover

            budget = estimate.budget_from_topology(discover())
        plan = estimate.plan_campaign(campaign, profile=profile, budget=budget)
    except estimate.EstimateError as exc:
        raise CliError(str(exc)) from exc
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
        return EXIT_OK
    protocol = plan.protocol
    print(
        f"campaign {plan.campaign!r} (tier {plan.tier}): W={protocol.warmup_requests} "
        f"R={protocol.measured_requests} prewarm={protocol.prewarm_seconds} s; capacity from "
        f"{plan.budget_source}; KV dtype per ADR-009"
    )
    for item in plan.cells:
        cell, cap = item.cell, item.capacity
        resident = "?" if cap.weights_gib is None else f"{cap.weights_gib:.1f}"
        needed = "?" if cap.needed_gib_per_socket is None else f"{cap.needed_gib_per_socket:.1f}"
        status = "skip" if item.skipped else ("run" if cap.fits else "unverified")
        seconds = "?" if item.time is None else f"{item.time.total_s:.0f}"
        print(
            f"{cell.cell_id}  engine={cell.engine} model={cell.model} checkpoint={cell.checkpoint}"
            f" placement={cell.placement} shape={cell.input_tokens}x{cell.output_tokens}"
            f" context_cap={cell.context_cap} amx_expected={_amx_text(cell)}"
            f" resident_gib={resident} need_gib_per_socket={needed} status={status} est_s={seconds}"
        )
    if plan.skipped:
        print(f"skipped cells ({len(plan.skipped)}):")
        for item in plan.skipped:
            print(f"  {item.cell.cell_id}: skip: {item.skip_reason}")
    totals = plan.totals()
    print(f"{totals['cells']} cells in campaign {plan.campaign!r} (tier {plan.tier})")
    print(
        f"cells to run: {totals['to_run']}; "
        f"skipped (capacity): {totals['skipped'] - totals['refused']}; "
        f"skipped (engine or placement refusal): {totals['refused']}; "
        f"time unknown: {totals['unknown_time']}"
    )
    print(
        f"{estimate.ESTIMATE_LABEL}: {totals['estimated_seconds']:.0f} s = "
        f"{totals['estimated_node_hours']:.1f} node-hours (one node, cells in sequence, one "
        "process per cell; rates from prior art, load time an assumption; measured values "
        "replace them)"
    )
    for text in (*plan.warnings, *campaign.warnings):
        print(f"warning: {campaign.source_path}: {text}", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------------------------------
# bench check
# --------------------------------------------------------------------------------------------------


def _check_configs() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    legacy: list[Path] = []
    checked = 0
    campaigns = []
    for kind in KIND_DIRS:
        directory = config_path(kind, "x").parent
        for path in sorted(directory.glob("*.yaml")):
            if not KEY_PATTERN.match(path.stem):
                legacy.append(path)  # v2 files (underscore names): loaded by bench.legacy_config
                continue
            checked += 1
            try:
                config = load_config(kind, path)
            except ConfigError as exc:
                errors.append(str(exc))
                continue
            warnings.extend(f"{path}: {text}" for text in getattr(config, "warnings", ()))
            if kind == "campaign":
                campaigns.append(config)
    for config in campaigns:
        try:
            cells = expand_campaign(config)
        except ConfigError as exc:
            errors.append(str(exc))
        else:
            print(f"campaign {config.key}: {len(cells)} cells expand")
    profiles = REPO_ROOT / "configs" / "profiles"
    legacy.extend(sorted(profiles.glob("*.yaml")) if profiles.is_dir() else [])
    print(f"configs: {checked} schema-1.0 files checked, {len(legacy)} legacy v2 files skipped")
    for path in legacy:
        print(f"skipped (legacy v2, bench.legacy_config): {path.relative_to(REPO_ROOT)}")
    for text in warnings:
        print(f"warning: {text}")
    for text in errors:
        print(f"error: {text}")
    print(f"configs: {len(errors)} error(s), {len(warnings)} warning(s)")
    return EXIT_INVALID if errors else EXIT_OK


def _cmd_check(args: argparse.Namespace) -> int:
    both = not args.topology and not args.configs
    status = EXIT_OK
    if args.topology or both:
        json.dump(discover().snapshot(), sys.stdout, indent=2)
        sys.stdout.write("\n")
    if args.configs or both:
        status = _check_configs()
    return status


# --------------------------------------------------------------------------------------------------
# bench run
# --------------------------------------------------------------------------------------------------


def _adapter(config: EngineConfig) -> type[Engine]:
    """The adapter class of an engine family: `bench.engines.<family>.ENGINE`."""
    try:
        module = importlib.import_module(f"bench.engines.{config.family}")
    except ModuleNotFoundError as exc:
        if exc.name != f"bench.engines.{config.family}":
            raise
        raise CliError(
            f"engine {config.key!r} (family {config.family!r}) has no adapter yet; "
            "the engine work packages (WP-3.x) add them"
        ) from None
    engine: type[Engine] = module.ENGINE
    return engine


#: `bench run` options that change the protocol; refused with `--protocol-from` (R-2, F5): such a
#: run would be filed into the campaign under the campaign's cell id with another protocol, and
#: `bench campaign` would then treat the cell as done.
PROTOCOL_OVERRIDES = (
    ("warmup", "--warmup"),
    ("measured", "--measured"),
    ("prewarm_seconds", "--prewarm-seconds"),
)


def _protocol(args: argparse.Namespace, engine: EngineConfig) -> tuple[Protocol, str | None]:
    """The run's protocol and the campaign it is filed under: the loaded campaign's `key`, never
    the raw `--protocol-from` argument, which may be a path (`--protocol-from /x/pilot.yaml` files
    the run under `<results>/pilot/`, as `bench campaign /x/pilot.yaml` does)."""
    if args.protocol_from:
        given = [flag for name, flag in PROTOCOL_OVERRIDES if getattr(args, name) is not None]
        if given:
            raise CliError(
                f"{', '.join(given)} cannot be combined with --protocol-from: the run would be "
                f"filed into campaign {args.protocol_from!r} with another protocol than the "
                "campaign's, and the campaign would count the cell as done. Drop the option(s), "
                "or leave out --protocol-from for an ad-hoc run."
            )
    campaign = load_campaign(args.protocol_from) if args.protocol_from else None
    if campaign is not None and campaign.key == ADHOC_CAMPAIGN:
        raise CliError(f"{ADHOC_CAMPAIGN!r} is reserved for ad-hoc `bench run` results")
    protocol = campaign.protocol if campaign is not None else Protocol()
    changes: dict[str, Any] = {}
    if args.warmup is not None:
        changes["warmup_requests"] = args.warmup
    if args.measured is not None:
        changes["measured_requests"] = args.measured
    if args.prewarm_seconds is not None:
        changes["prewarm_seconds"] = args.prewarm_seconds
    elif engine.family == "fake" and not args.protocol_from:
        # The fake driver computes nothing: waiting the protocol's 30 s teaches nothing.
        changes["prewarm_seconds"] = 0
    # The store downgrades the cycle to `none` itself when perf is unavailable (I-2). vLLM server
    # mode is a transport cross-check and always runs without perf groups (ADR-004, `vllm.py`).
    if engine.family == "vllm" and engine.settings.get("mode") == "server":
        changes["perf_cycle"] = ("none",)
    return dataclasses.replace(protocol, **changes), campaign.key if campaign is not None else None


def _manifest(
    args: argparse.Namespace, suite: WorkloadSuite, model: ModelConfig, shape: Shape, family: str
) -> ManifestInfo:
    from .store import file_sha256
    from .workloads import ManifestUnavailable, WorkloadError, prompt_file, resolve

    if args.manifest:
        path = Path(args.manifest).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        ids, file_hash = load_manifest(path)
        if len(ids) < shape.input_tokens:
            raise CliError(f"manifest {path} has {len(ids)} ids; shape {shape.id} needs more")
        return ManifestInfo(path, file_hash, prompt_sha256(ids, shape.input_tokens))
    try:
        source, _ = resolve(suite.manifest.stream, model.key)
        path, prompt = prompt_file(source, shape.input_tokens)
    except ManifestUnavailable as exc:
        if family != "fake":
            raise CliError(
                f"suite {suite.key!r}: no token-ID manifest for {model.key!r} ({exc}); "
                f"{family!r} engines need one (ADR-022); pass --manifest PATH"
            ) from exc
    except WorkloadError as exc:
        raise CliError(f"shape {shape.id}: {exc}") from exc
    else:
        return ManifestInfo(path, file_sha256(path), prompt_sha256(prompt))
    from .engines.fake import synthetic_ids

    vocab = model.fact("vocab")
    if not isinstance(vocab, int):
        raise CliError(f"model {model.key!r} has no vocab size: cannot build a synthetic manifest")
    ids = synthetic_ids(vocab, shape.input_tokens)
    return ManifestInfo(None, None, prompt_sha256(ids), synthetic=True)


def _check_context(model: ModelConfig, shape: Shape) -> None:
    limit = model.fact("max_position_embeddings")
    if isinstance(limit, int) and shape.context_cap > limit:
        raise CliError(
            f"shape {shape.id}: context cap {shape.context_cap} exceeds {model.key} "
            f"max_position_embeddings {limit}"
        )


def _placement(
    config: PlacementConfig, topology: Topology, adapter: type[Engine]
) -> ResolvedPlacement:
    mode = getattr(adapter, "rank_mode", "single")
    try:
        resolved = resolve(
            config.tier,
            config.sockets,
            config.socket or 0,
            topology=topology,
            cores_per_socket=config.cores_per_socket,
            ranks=mode,
            tp_unit=config.tp_unit,
            domains_per_socket=config.domains_per_socket,
            snc_per_socket=config.snc_per_socket,
            reserve_cores_per_domain=config.reserve_cores_per_domain,
            thp=config.thp,
            hybrid_policy=config.hybrid_policy,
        )
        return dataclasses.replace(resolved, treatment=config.key)
    except PlacementError as exc:
        raise CliError(
            f"placement {config.key} cannot be resolved on this machine: "
            f"{exc.reason}: {exc.message}"
        ) from exc


def _cmd_run(args: argparse.Namespace) -> int:
    engine_config = load_engine(args.engine)
    model = load_model(args.model)
    suite = load_workload(args.workload)
    placement_config = load_placement(args.placement)
    protocol, campaign = _protocol(args, engine_config)
    shapes = suite.select(args.shape or None)
    adapter = _adapter(engine_config)
    engine = adapter(engine_config)
    for shape in shapes:
        _check_context(model, shape)
    topology = discover()
    placement = _placement(placement_config, topology, adapter)
    results = campaign_dir(args.results_root or DEFAULT_RESULTS_ROOT, campaign)
    logger.info(
        "running %d cell(s) of %s/%s with %s: W=%d R=%d prewarm=%ss",
        len(shapes),
        suite.key,
        model.key,
        engine_config.key,
        protocol.warmup_requests,
        protocol.measured_requests,
        protocol.prewarm_seconds,
    )

    status = EXIT_OK
    for shape in shapes:
        cell = Cell(
            engine=engine_config.key,
            model=model.key,
            checkpoint=args.checkpoint,
            placement=placement_config.key,
            suite=suite.key,
            shape_id=shape.id,
            input_tokens=shape.input_tokens,
            output_tokens=shape.output_tokens,
        )
        manifest = _manifest(args, suite, model, shape, engine_config.family)

        def plan_for(
            run_id: str, *, cell: Cell = cell, shape: Shape = shape, info: ManifestInfo = manifest
        ) -> CellPlan:
            return CellPlan(
                cell=cell,
                run_id=run_id,
                engine=engine_config,
                model=model,
                shape=shape,
                protocol=protocol,
                manifest_sha256=info.prompt_sha256,
            )

        if args.dry_run:
            run_id = cell.run_id(datetime.now(timezone.utc))
            print(dry_run_text(engine, plan_for(run_id), placement, placement_config, manifest))
            continue

        try:  # resolved before a run directory is reserved: a missing artifact reserves nothing
            model_path = engine.model_path(plan_for(cell.run_id(datetime.now(timezone.utc))))
        except ArtifactError as exc:
            raise CliError(f"{cell.cell_id}: {exc}") from exc
        reservation = reserve_run(results, cell)
        try:
            result = execute_cell(
                plan_for(reservation.run_id),
                engine,
                placement_config=placement_config,
                placement=placement,
                topology=topology,
                suite=suite,
                manifest=manifest,
                reservation=reservation,
                campaign=campaign,
                model_path=model_path,
                manifest_path=manifest.path,
            )
        except Terminated as exc:  # finalized invalid; the remaining shapes are not run
            print_terminated(exc)
            raise
        reasons = ",".join(reason["check"] for reason in result.reasons)
        suffix = f"  [{reasons}]" if reasons else ""
        print(f"{result.status}  {result.run_id}  {result.run_dir}{suffix}")
        if not result.valid:
            status = EXIT_INVALID
    if args.dry_run:
        print(f"# {DRY_RUN_PLACEHOLDER_NOTE}")
        print("# dry run: nothing was written", file=sys.stderr)
    return status


def print_terminated(exc: Terminated) -> None:
    """The result line of a run that a terminating signal ended (R-2, F3)."""
    result = exc.result
    if result is not None:
        reasons = ",".join(reason["check"] for reason in result.reasons)
        print(f"{result.status}  {result.run_id}  {result.run_dir}  [{reasons}]", flush=True)
    print(f"stopped: {exc.signal_name} received; nothing else is run", file=sys.stderr)


# --------------------------------------------------------------------------------------------------
# Dry runs (shared with `bench campaign --dry-run`)
# --------------------------------------------------------------------------------------------------

#: Said once per dry run (R-2, F16): these two never exist before a run starts.
DRY_RUN_PLACEHOLDER_NOTE = (
    "<results>/<run id> and <control-pipe> are placeholders: the run directory and the control "
    "pipe are created when the run starts"
)
_BUILD_PLACEHOLDERS = ("<build:", "<vllm-image.sif>")


def dry_run_text(
    engine: Engine,
    plan: CellPlan,
    placement: ResolvedPlacement,
    placement_config: PlacementConfig,
    manifest: ManifestInfo,
) -> str:
    """What a dry run prints for one cell: the placement, the manifest, the model artifact and the
    exact command. The model artifact and the build program are the real paths when they exist
    (the adapter's own lookups, as a real run does); otherwise the placeholder stays and a note
    says why. The run directory and the control pipe are always placeholders."""
    notes: list[str] = []
    try:
        model_path = engine.model_path(plan)
    except ArtifactError as exc:
        model_path = None
        notes.append(f"model artifact not found, placeholder kept: {exc}")
    paths = dataclasses.replace(
        RunPaths.placeholder(plan.run_id),
        model_path=model_path if model_path is not None else Path("<model-artifact>"),
        manifest_path=manifest.path if manifest.path is not None else Path("<manifest>"),
        control_pipe=Path("<control-pipe>"),
    )
    command = engine.dry_run(plan, placement, paths)
    rendered = command.render()
    if model_path is None and not notes:
        notes.append("model: the engine writes its own test inputs into the run directory")
    if any(marker in rendered for marker in _BUILD_PLACEHOLDERS):
        notes.append(
            f"build of {plan.engine.key!r} not found in the build store, placeholder kept "
            f"(`bench build {plan.engine.key}`)"
        )
    lines = [
        f"# {plan.cell.cell_id}",
        f"# placement {placement_config.key}: {json.dumps(placement.to_dict())}",
        f"# manifest: {'synthetic' if manifest.synthetic else manifest.path}",
        f"# model: {model_path if model_path is not None else '<model-artifact>'}",
        *(f"# note: {note}" for note in notes),
        rendered,
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------
# bench build
# --------------------------------------------------------------------------------------------------


def _cmd_build(args: argparse.Namespace) -> int:
    from . import build  # local import: keeps this subcommand's edit self-contained

    config = load_engine(args.engine)
    try:
        options = {"require_amx": args.require_amx, "build_mode": args.mode}
        plan = build.plan_build(
            config, source_repo=args.source_repo, clone=args.clone, image=args.image, **options
        )
        if args.dry_run:
            print(build.render_plan(plan))
            return EXIT_OK
        outcome = build.run_build(
            config, source_repo=args.source_repo, clone=args.clone, image=args.image, **options
        )
    except build.BuildError as exc:
        raise CliError(str(exc)) from exc
    print(f"built {config.key}: {outcome.directory}")
    for name, entry in outcome.record["programs"].items():
        print(f"  {name}  {entry['path']}  sha256={entry['sha256']}")
    if outcome.moved_aside is not None:
        print(f"previous build moved aside to {outcome.moved_aside}")
    for item in outcome.record["warnings"]:
        print(f"warning: {item['code']}: {item['message']}", file=sys.stderr)
    return EXIT_OK


# --------------------------------------------------------------------------------------------------
# bench prepare
# --------------------------------------------------------------------------------------------------


def _cmd_prepare(args: argparse.Namespace) -> int:
    from . import prepare as prepare_module

    try:
        return prepare_module.run(args)
    except prepare_module.PrepareError as exc:
        raise CliError(str(exc)) from exc


# --------------------------------------------------------------------------------------------------
# bench campaign
# --------------------------------------------------------------------------------------------------


def _cmd_campaign(args: argparse.Namespace) -> int:
    from . import campaign as campaign_module  # imports this module: loaded on use

    try:
        return campaign_module.run(campaign_module.options_from_args(args))
    except campaign_module.CampaignError as exc:
        raise CliError(str(exc)) from exc


def _cmd_publish(args: argparse.Namespace) -> int:
    from . import publish as publish_module

    try:
        return publish_module.run(args)
    except publish_module.PublishError as exc:
        raise CliError(str(exc)) from exc


# --------------------------------------------------------------------------------------------------
# Parser and entry point
# --------------------------------------------------------------------------------------------------


def _not_implemented(name: str) -> Any:
    work_package, purpose = NOT_IMPLEMENTED[name]

    def handler(args: argparse.Namespace) -> int:
        del args
        print(f"bench {name}: not implemented yet ({work_package}): {purpose}", file=sys.stderr)
        return EXIT_ERROR

    return handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bench",
        description="Three-engine CPU inference benchmark: llama.cpp, vLLM CPU and TinyLlama.c.",
    )
    parser.add_argument(
        "--log-level",
        choices=LOG_LEVELS,
        default=None,
        help=(
            "diagnostic verbosity for this invocation (overrides BENCH_LOG_LEVEL; default INFO). "
            "Must come before the subcommand, e.g. 'bench --log-level DEBUG run ...'. Logs go to "
            "stderr; stdout stays reserved for command output."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    for name, (work_package, purpose) in NOT_IMPLEMENTED.items():
        stub = commands.add_parser(name, help=f"{purpose} (not implemented yet, {work_package})")
        stub.set_defaults(handler=_not_implemented(name), stub=True)

    build = commands.add_parser(
        "build",
        help="build an engine from its pin and record the build (ADR-026)",
        description=(
            "Take the source at the pinned commit without modifying any engine repository, run "
            "scripts/build-<family>.sh, hash the programs and install the build in the build store."
        ),
    )
    build.add_argument("engine", help="engine key (configs/engines/<key>.yaml)")
    build.add_argument(
        "--source-repo",
        type=Path,
        metavar="PATH",
        help="local clone to `git archive` the pinned commit from (read only)",
    )
    build.add_argument(
        "--clone",
        action="store_true",
        help="clone the pin's repository into the cache first (the only network access)",
    )
    build.add_argument(
        "--image", metavar="REF@DIGEST", help="image engines: must equal the pinned image"
    )
    build.add_argument(
        "--require-amx",
        action="store_true",
        help="source builds: the build script fails (exit 3) unless AMX kernels are compiled in; "
        "use it for cluster builds (brief §2.3)",
    )
    build.add_argument(
        "--mode",
        choices=("auto", "cluster", "local"),
        help="llama.cpp only: the build script's --mode (default: the script's own, auto)",
    )
    build.add_argument(
        "--dry-run",
        action="store_true",
        help="print the plan and the script command, write nothing",
    )
    build.set_defaults(handler=_cmd_build)

    from . import prepare as prepare_module

    prepare = commands.add_parser(
        "prepare",
        help="download a pinned model snapshot and prepare the engine artifacts (ADR-026)",
        description=prepare_module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    prepare_module.add_arguments(prepare)
    prepare.set_defaults(handler=_cmd_prepare)

    plan = commands.add_parser("plan", help="expand a campaign into its cells")
    plan.add_argument("campaign", help="campaign key (configs/campaigns/<key>.yaml) or a path")
    plan.add_argument("--json", action="store_true", help="print the plan as JSON")
    plan.add_argument(
        "--node",
        default="xeon-max-9480-2s",
        metavar="KEY",
        help="node profile for capacity and rates (configs/nodes/<key>.yaml; planning only)",
    )
    plan.add_argument(
        "--topology",
        action="store_true",
        help="take the memory budgets from this machine's topology instead of the node profile",
    )
    plan.set_defaults(handler=_cmd_plan)

    run = commands.add_parser("run", help="run one cell per shape through an engine")
    run.add_argument("--engine", required=True, help="engine key (configs/engines/<key>.yaml)")
    run.add_argument("--model", required=True, help="model key (configs/models/<key>.yaml)")
    run.add_argument("--checkpoint", required=True, choices=CHECKPOINT_CLASSES)
    run.add_argument("--placement", required=True, help="placement key, e.g. ddr-1s")
    run.add_argument("--workload", required=True, help="workload suite key, e.g. smoke")
    run.add_argument(
        "--shape",
        action="append",
        metavar="ID",
        help="shape id of the suite (repeatable); default: every non-optional shape",
    )
    run.add_argument(
        "--protocol-from",
        metavar="CAMPAIGN",
        help="take the protocol from this campaign and file the run under its directory",
    )
    run.add_argument("--warmup", type=int, metavar="N", help="warm-up requests (W)")
    run.add_argument("--measured", type=int, metavar="N", help="measured requests (R)")
    run.add_argument(
        "--prewarm-seconds", type=float, metavar="S", help="untimed prewarm; fractions allowed"
    )
    run.add_argument(
        "--results-root",
        type=Path,
        metavar="DIR",
        help=f"parent of the campaign directory (default: {DEFAULT_RESULTS_ROOT})",
    )
    run.add_argument("--manifest", metavar="PATH", help="token-ID manifest (JSON with `ids`)")
    run.add_argument(
        "--dry-run", action="store_true", help="print the exact command and write nothing"
    )
    run.set_defaults(handler=_cmd_run)

    from . import campaign as campaign_module

    campaign = commands.add_parser(
        "campaign",
        help="run the cells of a campaign one at a time, resumably (ADR-039)",
        description=campaign_module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    campaign_module.add_arguments(campaign)
    campaign.set_defaults(handler=_cmd_campaign)

    from . import publish as publish_module

    publish = commands.add_parser(
        "publish",
        help="copy a finished campaign into results/ with site paths scrubbed (ADR-019)",
        description=publish_module.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    publish_module.add_arguments(publish)
    publish.set_defaults(handler=_cmd_publish)

    check = commands.add_parser("check", help="check the topology and the configs")
    check.add_argument("--topology", action="store_true", help="print the topology snapshot (JSON)")
    check.add_argument(
        "--configs", action="store_true", help="load every config under configs/ and report"
    )
    check.set_defaults(handler=_cmd_check)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and not getattr(args, "stub", False):  # a stub accepts and ignores any arguments
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    level = configure_logging(args.log_level)
    logger.debug("log level resolved to %s for command %r", level, args.command)
    try:
        with terminate_on_signals():  # SIGTERM/SIGHUP finalize the run in flight (R-2, F3)
            return int(args.handler(args))
    except Terminated as exc:
        logger.warning("%s: stopped by %s", args.command, exc.signal_name)
        return exc.exit_code
    except (
        CliError,
        ConfigError,
        EngineError,
        LaunchError,
        PlacementError,
        StoreError,
        OSError,
        ValueError,
    ) as exc:
        logger.error("%s failed: %s", args.command, exc)
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    except KeyboardInterrupt:
        logger.warning("interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())
