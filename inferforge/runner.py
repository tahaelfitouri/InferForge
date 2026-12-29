"""Sweep llama.cpp GPU-layer offload (NGL) settings with llama-bench."""

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BENCH_NAME = "llama-bench"
BENCH_ENV_VAR = "LLAMA_BENCH_PATH"

DEFAULT_MODEL = "ggml-org/Qwen3-1.7B-GGUF:Q4_K_M"
DEFAULT_LAYERS = [0, 1, 5, 10]
DEFAULT_STEP = 5
DEFAULT_LIMIT = 40
DEFAULT_REPEATS = 3
DEFAULT_THRESHOLD = 0.99
DEFAULT_OUTPUT_DIR = Path("results")

PROMPT_TOKENS = 512
GENERATION_TOKENS = 128

SCHEMA_VERSION = 2

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2  # Also what argparse uses for invalid arguments.
EXIT_PARTIAL = 3


class ConfigError(Exception):
    """The environment or arguments do not allow a benchmark to start."""


class BenchmarkError(Exception):
    """A benchmark did not produce a usable measurement."""


def expand_path(value: str) -> Path:
    """
    Expand a leading ~, which the shell leaves alone in --option=~/path.

    Unlike Path.expanduser(), this does not raise for an unknown user.
    """

    return Path(os.path.expanduser(value))


def resolve_benchmark_path(explicit: str | None = None) -> Path:
    """
    Locate llama-bench: --benchmark-path, then $LLAMA_BENCH_PATH, then PATH.

    A location that was set explicitly but is unusable is an error. Falling
    back to another binary would silently benchmark the wrong build.
    """

    env_value = os.environ.get(BENCH_ENV_VAR)

    if explicit is not None:
        source, value = "--benchmark-path", explicit
    elif env_value:
        source, value = f"${BENCH_ENV_VAR}", env_value
    else:
        found = shutil.which(BENCH_NAME)

        if found is None:
            raise ConfigError(
                f"{BENCH_NAME} was not found on PATH. Build llama.cpp, then "
                f"pass --benchmark-path /path/to/{BENCH_NAME} or set "
                f"{BENCH_ENV_VAR}."
            )

        return Path(found).absolute()

    path = expand_path(value).absolute()

    if not path.exists():
        raise ConfigError(f"{source}: no such file: {path}")

    if not path.is_file():
        raise ConfigError(
            f"{source}: expected the {BENCH_NAME} executable, "
            f"but this is not a file: {path}"
        )

    if not os.access(path, os.X_OK):
        raise ConfigError(f"{source}: file is not executable: {path}")

    return path


def model_arguments(model: str) -> list[str]:
    """Map a local GGUF path to -m and a Hugging Face reference to -hf."""

    if not model.strip():
        raise ConfigError("--model cannot be empty")

    if "," in model:
        # llama-bench would treat this as a list of several models.
        raise ConfigError(f"--model cannot contain a comma: {model}")

    path = expand_path(model)

    if path.is_file():
        return ["-m", str(path)]

    if model.lower().endswith(".gguf"):
        raise ConfigError(f"--model: no such file: {path}")

    return ["-hf", model]


def build_command(
    bench_path: Path,
    model_args: list[str],
    gpu_layers: int,
    repeats: int,
) -> list[str]:
    return [
        str(bench_path),
        *model_args,
        "-ngl",
        str(gpu_layers),
        "-p",
        str(PROMPT_TOKENS),
        "-n",
        str(GENERATION_TOKENS),
        "-r",
        str(repeats),
        "-o",
        "json",
    ]


def parse_finite_float(text: str) -> float:
    """Reject NaN, Infinity and 1e999, which json.loads() accepts by default."""

    value = float(text)

    if not math.isfinite(value):
        raise ValueError(f"{text} is not a finite number")

    return value


def run_benchmark(command: list[str]) -> list[dict]:
    """Run one llama-bench command and return its JSON rows."""

    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise BenchmarkError(f"could not run {command[0]}: {exc}") from exc

    if result.returncode != 0:
        if result.returncode < 0:
            reason = f"killed by signal {-result.returncode}"
        else:
            reason = f"exit code {result.returncode}"

        stderr = result.stderr.strip()
        raise BenchmarkError(
            f"{BENCH_NAME} failed ({reason})" + (f":\n{stderr}" if stderr else "")
        )

    try:
        rows = json.loads(
            result.stdout,
            parse_float=parse_finite_float,
            parse_constant=parse_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        raise BenchmarkError(f"{BENCH_NAME} returned invalid JSON: {exc}") from exc

    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise BenchmarkError(f"{BENCH_NAME} JSON is not a list of objects")

    return rows


def read_throughput(
    row: dict, field: str, label: str, *, allow_zero: bool = False
) -> float:
    """Return a tokens-per-second field of a row, or fail if it is unusable."""

    value = row.get(field)

    # NaN fails the range check, as do integers too large for a float.
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= sys.float_info.max
        or (value == 0 and not allow_zero)
    ):
        raise BenchmarkError(f"invalid {label} throughput ({field}={value!r})")

    return value


def summarize_run(gpu_layers: int, rows: list[dict]) -> dict:
    """Extract the prompt-only and generation-only measurements of one run."""

    def find(n_prompt: int, n_gen: int, label: str) -> dict:
        matches = [
            row
            for row in rows
            if row.get("n_prompt") == n_prompt and row.get("n_gen") == n_gen
        ]

        if len(matches) != 1:
            raise BenchmarkError(
                f"expected one {label} result (n_prompt={n_prompt}, "
                f"n_gen={n_gen}) in {BENCH_NAME} output, found {len(matches)}"
            )

        return matches[0]

    prompt = find(PROMPT_TOKENS, 0, "prompt-processing")
    generation = find(0, GENERATION_TOKENS, "token-generation")

    for row in (prompt, generation):
        if row.get("n_gpu_layers") != gpu_layers:
            raise BenchmarkError(
                f"{BENCH_NAME} reported n_gpu_layers="
                f"{row.get('n_gpu_layers')!r}, expected {gpu_layers}"
            )

    # llama-bench always prints stddev_ts. It is 0 when there is one repeat.
    return {
        "gpu_layers": gpu_layers,
        "prompt_tps": read_throughput(prompt, "avg_ts", "prompt-processing"),
        "prompt_tps_stddev": read_throughput(
            prompt, "stddev_ts", "prompt-processing", allow_zero=True
        ),
        "generation_tps": read_throughput(generation, "avg_ts", "token-generation"),
        "generation_tps_stddev": read_throughput(
            generation, "stddev_ts", "token-generation", allow_zero=True
        ),
        "backend": generation.get("backends"),
        "gpu": generation.get("gpu_info"),
        "cpu": generation.get("cpu_info"),
        "model": generation.get("model_type"),
    }


def generate_auto_layers(
    start: int = 0,
    step: int = DEFAULT_STEP,
    limit: int = DEFAULT_LIMIT,
) -> list[int]:
    return list(range(start, limit + 1, step))


def run_sweep(
    layers: list[int],
    bench_path: Path,
    model_args: list[str],
    repeats: int = DEFAULT_REPEATS,
) -> dict:
    """
    Benchmark each NGL value. `layers` must be ascending and unique.

    The sweep stops at the first failure: the usual cause is running out of
    GPU memory, which higher values would only repeat. Measurements taken
    before the failure are kept, and the failure is returned with them.
    """

    results: list[dict] = []
    runs: list[dict] = []
    failure = None

    for gpu_layers in layers:
        command = build_command(bench_path, model_args, gpu_layers, repeats)
        print(f"Benchmarking NGL={gpu_layers}...", flush=True)

        try:
            rows = run_benchmark(command)
            results.append(summarize_run(gpu_layers, rows))
        except BenchmarkError as exc:
            error = str(exc)
        except KeyboardInterrupt:
            error = "interrupted by user"
        else:
            runs.append({"command": command, "rows": rows})
            continue

        failure = {"gpu_layers": gpu_layers, "error": error}
        print(
            f"\nBenchmark failed at NGL={gpu_layers}: {error}\nStopping sweep.",
            file=sys.stderr,
        )
        break

    if results:
        baseline = results[0]["generation_tps"]

        for result in results:
            result["generation_speedup"] = result["generation_tps"] / baseline

    measured = {result["gpu_layers"] for result in results}

    return {
        "results": results,
        "runs": runs,
        "failure": failure,
        "unmeasured_layers": [n for n in layers if n not in measured],
    }


def find_recommended_result(
    results: list[dict],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Return the lowest tested NGL that reaches the requested fraction of the
    maximum observed generation throughput.

    Example:
        threshold=0.99 means the smallest tested NGL that
        achieves at least 99% of maximum observed TG throughput.
    """

    max_tps = max(result["generation_tps"] for result in results)

    recommended = min(
        (r for r in results if r["generation_tps"] >= max_tps * threshold),
        key=lambda r: r["gpu_layers"],
    )

    return {
        **recommended,
        "max_generation_tps": max_tps,
        "max_performance_percent": recommended["generation_tps"] / max_tps * 100,
        "saturation_threshold_percent": threshold * 100,
    }


def collect_warnings(
    sweep: dict,
    recommended: dict,
    threshold: float,
    repeats: int,
) -> list[str]:
    """List the reasons a reader should be careful with this sweep."""

    results = sweep["results"]
    warnings = []

    if sweep["failure"]:
        warnings.append(
            f"Incomplete sweep: NGL={sweep['failure']['gpu_layers']} failed. "
            f"Not measured: {sweep['unmeasured_layers']}."
        )

    if not recommended["gpu"]:
        warnings.append(
            f"{BENCH_NAME} reported no GPU device, so NGL probably had no "
            "effect and differences between rows are noise."
        )

    if results[0]["gpu_layers"] != 0:
        warnings.append(
            f"NGL=0 was not measured; speedup is relative to "
            f"NGL={results[0]['gpu_layers']}."
        )

    if len(results) == 1:
        warnings.append(
            "Only one configuration was measured, so there is nothing to "
            "compare the recommendation with."
        )
    elif recommended["gpu"] and (
        recommended["gpu_layers"] == results[-1]["gpu_layers"]
    ):
        warnings.append(
            "The recommended NGL is the highest one measured, so no plateau "
            "was observed; higher values may be faster."
        )

    if repeats == 1:
        warnings.append("A single repeat gives no estimate of run-to-run variation.")

    fastest = max(results, key=lambda r: r["generation_tps"])
    variation = max(
        r["generation_tps_stddev"] / r["generation_tps"] for r in (recommended, fastest)
    )

    if variation > 1 - threshold:
        warnings.append(
            f"Run-to-run variation ({variation:.1%}) exceeds the threshold "
            f"margin ({1 - threshold:.1%}); the recommendation may change "
            "between sweeps."
        )

    return warnings


def build_report(
    sweep: dict,
    recommended: dict,
    warnings: list[str],
    *,
    model: str,
    bench_path: Path,
    threshold: float,
    repeats: int,
) -> dict:
    first_row = sweep["runs"][0]["rows"][0]

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "model": model,
        "benchmark": {
            "executable": str(bench_path),
            "build_commit": first_row.get("build_commit"),
            "build_number": first_row.get("build_number"),
        },
        "parameters": {
            "prompt_tokens": PROMPT_TOKENS,
            "generation_tokens": GENERATION_TOKENS,
            "repeats": repeats,
        },
        "saturation_threshold": threshold,
        "baseline_gpu_layers": sweep["results"][0]["gpu_layers"],
        "recommended": recommended,
        "results": sweep["results"],
        "failure": sweep["failure"],
        "unmeasured_layers": sweep["unmeasured_layers"],
        "warnings": warnings,
        "runs": sweep["runs"],
    }


def save_report(report: dict, output_dir: Path) -> Path:
    """Write the report to a new file, never replacing an existing one."""

    output_dir.mkdir(parents=True, exist_ok=True)

    content = json.dumps(report, indent=2) + "\n"
    stem = f"ngl-sweep-{report['timestamp_utc']}"
    path = output_dir / f"{stem}.json"
    attempt = 1

    while True:
        try:
            path.touch(exist_ok=False)
            break
        except FileExistsError:
            attempt += 1
            path = output_dir / f"{stem}-{attempt}.json"

    try:
        path.write_text(content, encoding="utf-8")
    except OSError:
        path.unlink()  # A truncated report would look like a complete one.
        raise

    return path


def prepare_output_dir(output_dir: Path) -> None:
    """Fail before a long sweep, not after it, if results cannot be saved."""

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ConfigError(f"--output-dir: cannot create directory: {exc}") from exc

    if not os.access(output_dir, os.W_OK | os.X_OK):
        raise ConfigError(f"--output-dir: directory is not writable: {output_dir}")


def print_summary(results: list[dict]) -> None:
    print("\nNGL sweep summary")
    print("-" * 55)
    print(f"{'NGL':>5} {'PP tok/s':>12} {'TG tok/s':>12} {'Speedup':>10}")
    print("-" * 55)

    for result in results:
        print(
            f"{result['gpu_layers']:>5} "
            f"{result['prompt_tps']:>12.2f} "
            f"{result['generation_tps']:>12.2f} "
            f"{result['generation_speedup']:>9.2f}x"
        )

    print(
        "\nPP = prompt processing, TG = token generation, "
        f"Speedup = TG relative to NGL={results[0]['gpu_layers']}"
    )


def print_recommended_result(result: dict) -> None:
    print("\nRecommended configuration (among those tested)")
    print("-" * 46)
    print(f"GPU layers       : {result['gpu_layers']}")
    print(f"PP tok/s         : {result['prompt_tps']:.2f}")
    print(f"TG tok/s         : {result['generation_tps']:.2f}")
    print(f"Maximum observed : {result['max_generation_tps']:.2f}")
    print(f"Max performance  : {result['max_performance_percent']:.2f}%")
    print(f"Threshold        : {result['saturation_threshold_percent']:.2f}%")
    print(f"Speedup          : {result['generation_speedup']:.2f}x")


def parse_layers(value: str) -> list[int]:
    try:
        layers = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "layers must be comma-separated integers"
        ) from exc

    if not layers:
        raise argparse.ArgumentTypeError("at least one layer value is required")

    if any(layer < 0 for layer in layers):
        raise argparse.ArgumentTypeError("layer values cannot be negative")

    return layers


def parse_threshold(value: str) -> float:
    try:
        threshold = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("threshold must be a number") from exc

    if not 0 < threshold <= 1:
        raise argparse.ArgumentTypeError(
            "threshold must be a fraction above 0 and at most 1 (example: 0.99)"
        )

    return threshold


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inferforge",
        description=(
            "Benchmark llama.cpp GPU-layer offload (NGL) settings with "
            "llama-bench and recommend the lowest tested setting that is close "
            "to the fastest one observed."
        ),
        epilog=(
            "exit codes: 0 = complete sweep, 1 = no usable result or report not "
            "saved, 2 = invalid arguments or configuration, 3 = partial sweep "
            "(report saved)"
        ),
    )

    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--layers",
        type=parse_layers,
        help=(
            "comma-separated GPU layer counts, run in ascending order "
            f"(default: {','.join(map(str, DEFAULT_LAYERS))})"
        ),
    )
    selection.add_argument(
        "--auto",
        action="store_true",
        help="test 0, STEP, 2*STEP, ... up to LIMIT",
    )
    parser.add_argument(
        "--step",
        type=int,
        help=f"GPU-layer step used with --auto (default: {DEFAULT_STEP})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help=f"maximum GPU-layer value used with --auto (default: {DEFAULT_LIMIT})",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            "local .gguf file, or Hugging Face <user>/<repo>[:quant], which "
            "llama-bench downloads if needed (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--benchmark-path",
        metavar="PATH",
        help=(
            f"{BENCH_NAME} executable (default: ${BENCH_ENV_VAR}, "
            f"then {BENCH_NAME} on PATH)"
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="measurements averaged per configuration (default: %(default)s)",
    )
    parser.add_argument(
        "--threshold",
        type=parse_threshold,
        default=DEFAULT_THRESHOLD,
        help=(
            "fraction of the maximum observed TG throughput that the "
            "recommendation must reach (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=expand_path,
        default=DEFAULT_OUTPUT_DIR,
        help="directory for JSON reports (default: ./%(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="check the configuration and print the commands without running them",
    )

    return parser


def select_layers(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> list[int]:
    if not args.auto:
        if args.step is not None or args.limit is not None:
            parser.error("--step and --limit require --auto")

        return sorted(set(args.layers or DEFAULT_LAYERS))

    step = DEFAULT_STEP if args.step is None else args.step
    limit = DEFAULT_LIMIT if args.limit is None else args.limit

    if step <= 0:
        parser.error("--step must be greater than zero")

    if limit < 0:
        parser.error("--limit cannot be negative")

    return generate_auto_layers(step=step, limit=limit)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    layers = select_layers(parser, args)

    if args.repeats <= 0:
        parser.error("--repeats must be greater than zero")

    try:
        bench_path = resolve_benchmark_path(args.benchmark_path)
        model_args = model_arguments(args.model)

        if not args.dry_run:
            prepare_output_dir(args.output_dir)
    except (ConfigError, OSError) as exc:
        # Before Python 3.14, Path.exists() and Path.is_file() raise OSError
        # when a path cannot be checked, for example without permission.
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.dry_run:
        for gpu_layers in layers:
            print(
                shlex.join(
                    build_command(bench_path, model_args, gpu_layers, args.repeats)
                )
            )
        return EXIT_OK

    print(f"Model      : {args.model}")
    print(f"Executable : {bench_path}")

    sweep = run_sweep(layers, bench_path, model_args, args.repeats)

    if not sweep["results"]:
        print("error: no benchmark completed successfully.", file=sys.stderr)
        return EXIT_FAILURE

    recommended = find_recommended_result(sweep["results"], args.threshold)
    warnings = collect_warnings(sweep, recommended, args.threshold, args.repeats)

    report = build_report(
        sweep,
        recommended,
        warnings,
        model=args.model,
        bench_path=bench_path,
        threshold=args.threshold,
        repeats=args.repeats,
    )

    # Save before printing, so that a closed pipe cannot lose the results.
    save_error = None

    try:
        output_path = save_report(report, args.output_dir)
    except OSError as exc:
        save_error = exc

    print_summary(sweep["results"])
    print_recommended_result(recommended)

    if warnings:
        print()
        for warning in warnings:
            print(f"warning: {warning}", flush=True)

    if save_error:
        print(f"error: could not save results: {save_error}", file=sys.stderr)
        return EXIT_FAILURE

    print(f"\nSaved results to {output_path}")

    return EXIT_PARTIAL if sweep["failure"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
