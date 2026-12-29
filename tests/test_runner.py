"""
Tests for the runner. None of them needs a GPU, a model or llama.cpp: they
replace subprocess.run, except for one that starts a stand-in script.
"""

import json
import math
import re
import resource
import subprocess
from types import SimpleNamespace

import pytest

from inferforge import runner


def make_rows(ngl, prompt=100.0, generation=10.0, **overrides):
    """Rows as `llama-bench -o json` emits them, reduced to the fields used."""
    common = {
        "build_commit": "abc1234",
        "build_number": 1,
        "cpu_info": "Test CPU",
        "gpu_info": "Test GPU",
        "backends": "TestBackend",
        "model_type": "test model",
        "n_gpu_layers": ngl,
        "stddev_ts": 0.01,
        **overrides,
    }
    return [
        {**common, "n_prompt": 512, "n_gen": 0, "avg_ts": prompt},
        {**common, "n_prompt": 0, "n_gen": 128, "avg_ts": generation},
    ]


def result(ngl, tps):
    return {"gpu_layers": ngl, "generation_tps": tps}


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """An executable placeholder; running it for real would fail."""
    path = tmp_path / "llama-bench"
    path.write_text("#!/bin/false\n")
    path.chmod(0o755)
    monkeypatch.delenv(runner.BENCH_ENV_VAR, raising=False)
    monkeypatch.chdir(tmp_path)
    return path


@pytest.fixture
def fake_run(monkeypatch):
    """
    Replace subprocess.run. Set `outcomes[ngl]` to a TG throughput, a list of
    rows, a CompletedProcess or an exception. Commands are kept in `calls`.
    """

    fake = SimpleNamespace(outcomes={}, calls=[])

    def run(command, **kwargs):
        fake.calls.append(command)
        ngl = int(command[command.index("-ngl") + 1])
        outcome = fake.outcomes[ngl]
        if isinstance(outcome, BaseException):
            raise outcome
        if isinstance(outcome, subprocess.CompletedProcess):
            return outcome
        rows = outcome if isinstance(outcome, list) else make_rows(ngl, 100.0, outcome)
        return completed(stdout=json.dumps(rows))

    monkeypatch.setattr(runner.subprocess, "run", run)
    return fake


def completed(returncode=0, stdout="", stderr=""):
    return subprocess.CompletedProcess([], returncode, stdout, stderr)


def run_main(bench, *args):
    return runner.main(["--benchmark-path", str(bench), *args])


def saved_reports(directory):
    """Parse strictly: by default, json.loads() accepts NaN and Infinity."""
    return [
        json.loads(path.read_text(), parse_constant=pytest.fail)
        for path in sorted(directory.glob("*.json"))
    ]


# --- Arguments ---------------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [("0", [0]), ("0,5,10", [0, 5, 10]), (" 0 , 5 ,", [0, 5])],
)
def test_parse_layers(value, expected):
    assert runner.parse_layers(value) == expected


@pytest.mark.parametrize(
    "step, limit, expected",
    [(5, 10, [0, 5, 10]), (4, 10, [0, 4, 8]), (5, 0, [0]), (5, 3, [0])],
)
def test_generate_auto_layers(step, limit, expected):
    assert runner.generate_auto_layers(step=step, limit=limit) == expected


@pytest.mark.parametrize(
    "args",
    [
        ["--layers", "a,b"],
        ["--layers", ""],
        ["--layers=-1,5"],
        ["--layers", "0,5", "--auto"],
        ["--auto", "--step", "0"],
        ["--auto", "--limit", "-1"],
        ["--step", "5"],
        ["--layers", "0", "--limit", "5"],
        ["--repeats", "0"],
        ["--threshold", "0"],
        ["--threshold", "1.01"],
        ["--threshold", "nan"],
        ["--threshold", "high"],
    ],
)
def test_invalid_arguments_exit_with_usage_error(bench, fake_run, args):
    with pytest.raises(SystemExit) as exc:
        run_main(bench, *args)
    assert exc.value.code == runner.EXIT_USAGE
    assert fake_run.calls == []


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--help"])
    assert exc.value.code == 0
    assert "LLAMA_BENCH_PATH" in capsys.readouterr().out


# --- Executable discovery ----------------------------------------------------


def make_executable(directory):
    directory.mkdir()
    path = directory / "llama-bench"
    path.write_text("")
    path.chmod(0o755)
    return path


def test_discovery_precedence(tmp_path, monkeypatch):
    cli, env, on_path = (make_executable(tmp_path / n) for n in ("cli", "env", "bin"))
    monkeypatch.setenv("PATH", str(on_path.parent))

    monkeypatch.setenv(runner.BENCH_ENV_VAR, str(env))
    assert runner.resolve_benchmark_path(str(cli)) == cli
    assert runner.resolve_benchmark_path() == env

    monkeypatch.delenv(runner.BENCH_ENV_VAR)
    assert runner.resolve_benchmark_path() == on_path


def test_not_found_anywhere_explains_the_options(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv(runner.BENCH_ENV_VAR, raising=False)
    with pytest.raises(runner.ConfigError, match="--benchmark-path.*LLAMA_BENCH_PATH"):
        runner.resolve_benchmark_path()


def test_bad_env_path_does_not_fall_back_to_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(make_executable(tmp_path / "bin").parent))
    monkeypatch.setenv(runner.BENCH_ENV_VAR, str(tmp_path / "missing"))
    with pytest.raises(runner.ConfigError, match="LLAMA_BENCH_PATH: no such file"):
        runner.resolve_benchmark_path()


def test_directory_and_non_executable_are_rejected(tmp_path):
    with pytest.raises(runner.ConfigError, match="not a file"):
        runner.resolve_benchmark_path(str(tmp_path))
    plain = tmp_path / "plain"
    plain.write_text("")
    plain.chmod(0o644)
    with pytest.raises(runner.ConfigError, match="not executable"):
        runner.resolve_benchmark_path(str(plain))


@pytest.mark.parametrize("option", ["--benchmark-path", "--model"])
@pytest.mark.parametrize(
    "path",
    ["~no-such-user/a.gguf", pytest.param("a" * 300 + ".gguf", id="long-name")],
)
def test_path_that_cannot_be_checked(bench, fake_run, capsys, option, path):
    """pathlib raises for an unknown user and, before 3.14, for a long name."""
    assert run_main(bench, option, path) == runner.EXIT_USAGE
    assert capsys.readouterr().err.startswith("error: ")
    assert fake_run.calls == []


def test_missing_executable_exits_before_running(tmp_path, fake_run, capsys):
    assert run_main(tmp_path / "missing") == runner.EXIT_USAGE
    assert "no such file" in capsys.readouterr().err
    assert fake_run.calls == []


# --- Model selection ---------------------------------------------------------


def test_model_arguments(tmp_path):
    local = tmp_path / "model.gguf"
    local.write_text("")
    assert runner.model_arguments(str(local)) == ["-m", str(local)]
    assert runner.model_arguments("org/repo:Q4_K_M") == ["-hf", "org/repo:Q4_K_M"]


@pytest.mark.parametrize("model", ["", "missing.gguf", "org/a,org/b"])
def test_invalid_model_is_rejected(bench, fake_run, model):
    assert run_main(bench, "--model", model) == runner.EXIT_USAGE
    assert fake_run.calls == []


# --- Running and parsing -----------------------------------------------------


@pytest.mark.parametrize(
    "outcome, message",
    [
        (completed(1, "[\n", "out of memory"), "exit code 1.*\n.*out of memory"),
        (completed(-6), "killed by signal 6"),
        (OSError("Exec format error"), "could not run.*Exec format error"),
        (completed(stdout="[\n"), "invalid JSON"),
        (completed(stdout=""), "invalid JSON"),
        (completed(stdout="{}"), "not a list"),
        (completed(stdout="[1]"), "not a list"),
        # Accepted by json.loads(), but the saved report would not be JSON.
        (completed(stdout='[{"samples_ts": [NaN]}]'), "invalid JSON.*NaN"),
        (completed(stdout='[{"samples_ts": [-Infinity]}]'), "invalid JSON.*Inf"),
        (completed(stdout='[{"samples_ts": [1e999]}]'), "invalid JSON.*1e999"),
        # Beyond Python's limits on integer length and on nesting.
        (completed(stdout="[" + "9" * 5000 + "]"), "invalid JSON"),
        (completed(stdout="[" * 100_000), "invalid JSON"),
    ],
)
def test_run_benchmark_failures(fake_run, outcome, message):
    fake_run.outcomes[0] = outcome
    with pytest.raises(runner.BenchmarkError, match=message):
        runner.run_benchmark(["llama-bench", "-ngl", "0"])


def test_summarize_selects_the_requested_tests():
    """A wrapper script may add options that make llama-bench run more tests."""
    combined = {"n_prompt": 512, "n_gen": 128, "avg_ts": 999.0, "n_gpu_layers": 5}
    shorter = {**combined, "n_prompt": 32, "n_gen": 0}
    prompt, generation = make_rows(5, 200.0, 20.0)
    prompt["stddev_ts"], generation["stddev_ts"] = 1.5, 0

    summary = runner.summarize_run(5, [combined, shorter, prompt, generation])

    assert summary["prompt_tps"] == 200.0
    assert summary["prompt_tps_stddev"] == 1.5
    assert summary["generation_tps"] == 20.0
    assert summary["generation_tps_stddev"] == 0


@pytest.mark.parametrize("index, kind", [(0, "prompt"), (1, "token-generation")])
def test_exactly_one_result_of_each_kind_is_required(index, kind):
    missing, wrong_length, repeated = make_rows(0), make_rows(0), make_rows(0)
    del missing[index]
    wrong_length[index]["n_gen" if index else "n_prompt"] = 16
    repeated.append(repeated[index])

    for rows, found in ((missing, 0), (wrong_length, 0), (repeated, 2)):
        with pytest.raises(runner.BenchmarkError, match=f"one {kind}.*found {found}"):
            runner.summarize_run(0, rows)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize(
    "field, value",
    [("avg_ts", 0), ("avg_ts", 0.0)]
    + [
        (field, value)
        for field in ("avg_ts", "stddev_ts")
        for value in (-1.0, None, "12", True, [], math.nan, math.inf, 10**400)
    ],
    ids=lambda value: str(value)[:10],
)
def test_unusable_measurement(index, field, value):
    rows = make_rows(0)
    rows[index][field] = value
    with pytest.raises(runner.BenchmarkError, match=rf"throughput \({field}="):
        runner.summarize_run(0, rows)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("field", ["avg_ts", "stddev_ts"])
def test_missing_measurement_field(index, field):
    rows = make_rows(0)
    del rows[index][field]
    with pytest.raises(runner.BenchmarkError, match=f"{field}=None"):
        runner.summarize_run(0, rows)


def test_result_for_another_configuration_is_rejected():
    with pytest.raises(runner.BenchmarkError, match="expected 10"):
        runner.summarize_run(10, make_rows(5))


# --- Recommendation ----------------------------------------------------------


@pytest.mark.parametrize(
    "threshold, expected",
    [(1.0, 20), (0.99, 10), (0.9901, 20), (0.5, 5), (0.51, 10)],
)
def test_threshold_boundary_is_inclusive(threshold, expected):
    results = [result(0, 10.0), result(5, 50.0), result(10, 99.0), result(20, 100.0)]
    best = runner.find_recommended_result(results, threshold)
    assert best["gpu_layers"] == expected
    assert best["max_generation_tps"] == 100.0


def test_recommendation_does_not_depend_on_result_order():
    results = [result(40, 100.0), result(30, 100.0), result(0, 10.0)]
    assert runner.find_recommended_result(results)["gpu_layers"] == 30


def test_recommendation_when_more_offload_is_slower():
    results = [result(0, 10.0), result(10, 100.0), result(20, 60.0)]
    best = runner.find_recommended_result(results)
    assert best["gpu_layers"] == 10
    assert best["max_performance_percent"] == 100.0


# --- Whole program -----------------------------------------------------------


def test_complete_sweep(bench, fake_run, tmp_path, capsys):
    fake_run.outcomes = {0: 10.0, 5: 40.0, 10: 80.0, 15: 80.1}

    code = run_main(bench, "--auto", "--limit", "15", "--output-dir", "out")

    assert code == runner.EXIT_OK
    out = capsys.readouterr().out
    assert "GPU layers       : 10" in out
    assert "warning" not in out

    [report] = saved_reports(tmp_path / "out")
    assert report["model"] == runner.DEFAULT_MODEL
    assert report["benchmark"] == {
        "executable": str(bench),
        "build_commit": "abc1234",
        "build_number": 1,
    }
    assert report["parameters"]["repeats"] == 3
    assert report["saturation_threshold"] == 0.99
    assert report["recommended"]["gpu_layers"] == 10
    assert report["recommended"]["generation_speedup"] == 8.0
    assert [r["gpu_layers"] for r in report["results"]] == [0, 5, 10, 15]
    assert report["results"][0]["gpu"] == "Test GPU"
    assert report["results"][0]["cpu"] == "Test CPU"
    assert report["results"][0]["backend"] == "TestBackend"
    assert report["failure"] is None
    assert report["warnings"] == []
    assert report["runs"][1]["command"] == fake_run.calls[1]
    assert report["runs"][1]["rows"] == make_rows(5, 100.0, 40.0)


def test_command_line_passed_to_llama_bench(bench, fake_run):
    fake_run.outcomes[7] = 10.0
    run_main(bench, "--layers", "7", "--repeats", "2", "--model", "org/repo")
    assert fake_run.calls == [
        [str(bench), "-hf", "org/repo", "-ngl", "7"]
        + ["-p", "512", "-n", "128", "-r", "2", "-o", "json"]
    ]


def test_layers_are_sorted_and_deduplicated(bench, fake_run, tmp_path):
    fake_run.outcomes = {0: 10.0, 5: 20.0}
    run_main(bench, "--layers", "5,0,5")
    assert len(fake_run.calls) == 2
    [report] = saved_reports(tmp_path / "results")
    assert report["baseline_gpu_layers"] == 0
    assert report["results"][1]["generation_speedup"] == 2.0


@pytest.mark.parametrize(
    "failure",
    [
        completed(1, stderr="out of memory"),
        completed(stdout="oops"),
        make_rows(5, generation=0),
        make_rows(5, stddev_ts="0.1"),
        make_rows(5, stddev_ts=math.nan),
        KeyboardInterrupt(),
    ],
)
def test_partial_sweep_is_saved_and_flagged(bench, fake_run, tmp_path, failure):
    fake_run.outcomes = {0: 10.0, 1: 20.0, 5: failure}

    assert run_main(bench) == runner.EXIT_PARTIAL

    assert len(fake_run.calls) == 3  # NGL=10 is not attempted.
    [report] = saved_reports(tmp_path / "results")
    assert [r["gpu_layers"] for r in report["results"]] == [0, 1]
    assert report["failure"]["gpu_layers"] == 5
    assert report["unmeasured_layers"] == [5, 10]
    assert "Incomplete sweep" in report["warnings"][0]


def test_sweep_with_a_real_process(bench, tmp_path):
    """Nothing is replaced here: the script succeeds at NGL 0 and then fails."""
    (tmp_path / "rows.json").write_text(json.dumps(make_rows(0)))
    bench.write_text(
        "#!/bin/sh\n"
        '[ "$3 $4" = "-ngl 0" ] && exec cat rows.json\n'
        "printf 'out of memory \\377' >&2\n"  # \377 is not valid UTF-8.
        "exit 1\n"
    )

    assert run_main(bench, "--layers", "0,5") == runner.EXIT_PARTIAL

    [report] = saved_reports(tmp_path / "results")
    assert report["runs"][0]["rows"] == make_rows(0)
    assert report["failure"] == {
        "gpu_layers": 5,
        "error": "llama-bench failed (exit code 1):\nout of memory \ufffd",
    }


def test_no_successful_run_saves_nothing(bench, fake_run, tmp_path, capsys):
    fake_run.outcomes[0] = completed(1, stderr="failed to load model")
    assert run_main(bench) == runner.EXIT_FAILURE
    assert "failed to load model" in capsys.readouterr().err
    assert saved_reports(tmp_path / "results") == []


@pytest.mark.parametrize(
    "args, outcomes, message",
    [
        (["--layers", "5,10"], {5: 10.0, 10: 10.0}, "relative to NGL=5"),
        (["--layers", "0,5"], {0: 10.0, 5: 20.0}, "no plateau"),
        (["--layers", "0"], {0: 10.0}, "Only one configuration"),
        # With one repeat, llama-bench reports a standard deviation of 0.
        (
            ["--layers", "0", "--repeats", "1"],
            {0: make_rows(0, stddev_ts=0)},
            "single repeat",
        ),
        (["--layers", "0"], {0: make_rows(0, gpu_info="")}, "no GPU device"),
        (["--layers", "0"], {0: make_rows(0, stddev_ts=0.5)}, "5.0%.*1.0%"),
        # NGL 0 is recommended and NGL 5 is fastest. The noisier one counts.
        (
            ["--layers", "0,5"],
            {0: make_rows(0, generation=99.5, stddev_ts=1.99), 5: 100.0},
            "2.0%.*1.0%",
        ),
        (
            ["--layers", "0,5"],
            {0: 99.5, 5: make_rows(5, generation=100.0, stddev_ts=2)},
            "2.0%.*1.0%",
        ),
    ],
)
def test_warnings(bench, fake_run, capsys, args, outcomes, message):
    fake_run.outcomes = outcomes
    assert run_main(bench, *args) == runner.EXIT_OK
    assert re.search(f"warning: .*{message}", capsys.readouterr().out)


def test_dry_run_prints_commands_only(bench, fake_run, tmp_path, capsys):
    code = run_main(bench, "--layers", "0,5", "--dry-run", "--output-dir", "out")
    assert code == runner.EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert "-ngl 5 -p 512 -n 128 -r 3 -o json" in lines[1]
    assert fake_run.calls == []
    assert not (tmp_path / "out").exists()


# --- Output files ------------------------------------------------------------


def test_reports_are_never_overwritten(tmp_path):
    output_dir = tmp_path / "nested" / "out"
    reports = [{"timestamp_utc": "20260101T000000Z", "n": n} for n in range(3)]
    paths = [runner.save_report(report, output_dir) for report in reports]
    assert len(set(paths)) == 3
    assert [json.loads(p.read_text()) for p in paths] == reports


def test_failed_write_leaves_no_truncated_report(tmp_path):
    """A file size limit makes the write fail part-way, as a full disk would."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (10, hard))
    try:
        with pytest.raises(OSError):
            runner.save_report({"timestamp_utc": "20260101T000000Z"}, tmp_path)
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    assert list(tmp_path.iterdir()) == []


def test_output_dir_expands_home(bench, fake_run, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    fake_run.outcomes[0] = 10.0
    run_main(bench, "--layers", "0", "--output-dir=~/reports")
    assert len(saved_reports(tmp_path / "home" / "reports")) == 1


def test_unusable_output_dir_fails_before_the_sweep(bench, fake_run, tmp_path):
    (tmp_path / "file").write_text("")
    assert run_main(bench, "--output-dir", "file") == runner.EXIT_USAGE
    assert fake_run.calls == []


def test_save_failure_is_reported(bench, fake_run, monkeypatch, capsys):
    fake_run.outcomes[0] = 10.0

    def fail(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr(runner, "save_report", fail)
    assert run_main(bench, "--layers", "0") == runner.EXIT_FAILURE
    captured = capsys.readouterr()
    assert "NGL sweep summary" in captured.out
    assert "No space left" in captured.err


def test_report_is_saved_before_printing(bench, fake_run, tmp_path, monkeypatch):
    fake_run.outcomes[0] = 10.0

    def closed_pipe(*args):
        raise BrokenPipeError

    monkeypatch.setattr(runner, "print_summary", closed_pipe)
    with pytest.raises(BrokenPipeError):
        run_main(bench, "--layers", "0")
    assert len(saved_reports(tmp_path / "results")) == 1
