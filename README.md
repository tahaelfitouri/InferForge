# InferForge

InferForge runs llama.cpp's `llama-bench` at a series of GPU-layer offload settings (`-ngl`, "NGL" below) and reports the lowest one that comes within a chosen fraction of the best generation speed it measured. It is a single Python module with no runtime dependencies, and it writes a JSON report detailed enough to check the result or repeat the sweep.

> **Validation status:** one full sweep has been run on a real GPU, an NVIDIA T1200 with the CUDA backend; see [Hardware validation](#hardware-validation). Other GPUs and backends, and running out of GPU memory, have not been tested. The automated tests use simulated `llama-bench` output. [Validation status](#validation-status) has the details.

## Why measure it

When a model does not fit comfortably in GPU memory, llama.cpp can keep some layers on the CPU, and `-ngl` sets how many go to the GPU. Each additional layer uses more GPU memory. What it gives back in speed depends on the model, the quantization, the hardware and the llama.cpp build.

That return is also hard to estimate from a few points. Generation time per token is roughly the sum of the time spent in each layer, so moving layers to a faster device can shorten it by a steady amount while tokens per second rises slowly at first and steeply near the end. In the [historical sweep](#historical-results) below, going from NGL 5 to 10 added 5 tok/s and going from 25 to 30 added 43. A sweep that stopped at 10 would have missed most of the gain.

More layers are not always faster either. In the [December 2026 sweep](#hardware-validation) on the same GPU model, generation peaked at NGL 25 and was about 14% slower at 30 and above.

`llama-bench` already does the measuring, and it accepts several `-ngl` values in one call. InferForge adds what surrounds the measurement:

- a separate process for each setting, so a failure at one NGL does not discard the results before it
- checks that each result is usable and belongs to the setting that was requested
- a fixed, documented rule for choosing a setting
- a report that keeps the raw data next to the conclusion

## How it works

A sweep goes through the NGL values in ascending order. For each one, InferForge runs one of these commands. The first is for a local GGUF file, the second for a Hugging Face reference:

```text
llama-bench -m <file.gguf> -ngl <N> -p 512 -n 128 -r 3 -o json
llama-bench -hf <user>/<repo>[:quant] -ngl <N> -p 512 -n 128 -r 3 -o json
```

[Choosing a model](#choosing-a-model) describes how the value of `--model` decides between them.

`llama-bench` runs two separate tests and InferForge keeps them apart:

- **PP (prompt processing):** tokens per second while reading a 512-token prompt in batches.
- **TG (token generation):** tokens per second while producing 128 tokens one at a time.

Each figure is the average over the repeats, three by default. The recommendation uses TG only; PP is reported so that you can judge it yourself.

### Validation and failures

A setting counts as measured only if the process exits successfully and prints valid JSON with exactly one PP and one TG result for the requested NGL and token counts. Each result needs a positive, finite average and a finite standard deviation of zero or more. Anything else is a failure, never a zero or a gap in the table.

The sweep stops at the first failure. This assumes the likely cause is running out of GPU memory, in which case higher values would fail too. Settings measured before the failure are kept. If there are any, InferForge still makes a recommendation, records the error and the unmeasured values in the report, and exits with code 3. Pressing Ctrl+C is handled the same way.

## Installation

You need:

- Linux
- Python 3.10 or newer
- `llama-bench` from a [llama.cpp](https://github.com/ggml-org/llama.cpp) build. For NGL to have any effect, that build needs a GPU backend that supports your hardware; see llama.cpp's [build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

InferForge is installed from source:

```bash
git clone https://github.com/tahaelfitouri/InferForge.git
cd InferForge
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

You can also run it from the checkout without installing anything, using `python3 inferforge/runner.py` in place of `inferforge`.

### Locating llama-bench

InferForge uses the first of these that is set:

1. `--benchmark-path PATH`
2. the `LLAMA_BENCH_PATH` environment variable
3. `llama-bench` on your `PATH`

For regular use, the environment variable is the simplest:

```bash
export LLAMA_BENCH_PATH=/path/to/llama.cpp/build/bin/llama-bench
```

If you name a path that does not exist or is not executable, InferForge stops. It does not fall through to the next location, because that could benchmark a different llama.cpp build from the one you meant.

## Usage

Start with a dry run. It checks the arguments, the executable and any local model path, then prints the commands without running them:

```bash
inferforge --auto --dry-run
```

It does not check the output directory or whether a Hugging Face model exists.

### Automatic sweep

```bash
inferforge --auto --step 5 --limit 40
```

This tests 0, 5, 10 and so on up to 40, which are also the defaults for `--auto`. Set `--limit` to at least the model's layer count plus one if you want the sweep to reach full offload. The limit itself is tested only when it is a multiple of the step.

### Selected layers

```bash
inferforge --layers 25,26,27,28,29,30
```

This is useful after a coarse sweep. If `--auto` recommends 30 with a step of 5, the lowest suitable value could be anywhere from 26 to 30. Values are sorted and duplicates removed before the sweep starts.

Speedup is calculated against the lowest NGL measured, so include 0 if you want it relative to no offloaded layers.

With neither `--auto` nor `--layers`, InferForge tests 0, 1, 5 and 10. That is a quick check that everything works, but too narrow to tune most models.

### Choosing a model

A local GGUF file:

```bash
inferforge --auto --model ./model.gguf
```

A Hugging Face reference, in the form `<user>/<repo>[:quant]`:

```bash
inferforge --auto --model ggml-org/Qwen3-1.7B-GGUF:Q4_K_M
```

That second model is also the default. An existing file is passed to `llama-bench` with `-m`. A missing path ending in `.gguf` is an error, and any other value is passed with `-hf`, which [older builds do not support](#llamacpp-compatibility). `llama-bench` does the downloading; InferForge captures its output, so a first run can look idle while a large model is fetched.

## Configuration reference

| Option | Default | Description |
| --- | --- | --- |
| `--layers LIST` | `0,1,5,10` | Comma-separated NGL values, 0 or higher. Cannot be combined with `--auto`. |
| `--auto` | off | Test 0, STEP, 2×STEP, … up to LIMIT. |
| `--step N` | `5` | Interval for `--auto`, at least 1. Requires `--auto`. |
| `--limit N` | `40` | Upper bound for `--auto`, 0 or higher. Requires `--auto`. |
| `--model MODEL` | `ggml-org/Qwen3-1.7B-GGUF:Q4_K_M` | Local GGUF file or Hugging Face reference. Must not contain a comma, which `llama-bench` treats as a list separator. |
| `--benchmark-path PATH` | see [above](#locating-llama-bench) | The `llama-bench` executable. |
| `--repeats N` | `3` | Repetitions averaged for each measurement, at least 1. |
| `--threshold F` | `0.99` | Fraction of the highest TG throughput that a setting must reach, above 0 and at most 1. |
| `--output-dir DIR` | `results` | Directory for reports, relative to the current directory. Created if missing. |
| `--dry-run` | off | Check the configuration and print the commands. |
| `-h`, `--help` | | Show the built-in help. |

The prompt and generation lengths are fixed at 512 and 128 tokens.

| Exit code | Meaning |
| --- | --- |
| 0 | Every setting was measured and the report was saved. Also returned by `--dry-run` and `--help`. |
| 1 | No setting produced a usable result, or the report could not be saved. |
| 2 | Invalid arguments or configuration. No benchmark was started. |
| 3 | The sweep stopped early. A report covering the measured settings was saved. |

## Recommendation logic

Let `max_tg` be the highest TG throughput in the sweep. Then:

```text
recommended = lowest tested NGL where TG >= threshold * max_tg
```

With the default threshold of 0.99, a setting qualifies if it reaches at least 99% of the best TG result. The lowest qualifying NGL wins because it puts the fewest layers on the GPU, which leaves memory for a longer context or other work.

Lowering the threshold trades generation speed for fewer offloaded layers. At `1.0`, only the best TG result qualifies, along with any exact tie, so measurement noise can decide the outcome.

The result describes the settings you tested, with this workload, on that machine at that time. It is not a property of the GPU, it says nothing about values you skipped, and it does not guarantee that the setting will fit in memory in your application.

### Warnings

InferForge prints a warning, and saves it in the report, when the recommendation needs extra care:

| Condition | Why it matters |
| --- | --- |
| The sweep stopped early | Higher settings were not compared. |
| `llama-bench` reported no GPU | NGL probably had no effect, so differences are likely to be noise. |
| NGL 0 was not measured | Speedup is relative to a different baseline. |
| Only one setting was measured | There is nothing to compare it with. |
| The highest measured NGL was recommended | No plateau was seen, so higher values may be faster. |
| `--repeats 1` was used | One sample gives no estimate of variation. `llama-bench` reports its standard deviation as 0. |
| Variation is larger than the threshold margin | Another sweep could give a different answer. This compares the relative standard deviation of the recommended and fastest settings with `1 - threshold`. |

Warnings do not change the exit code.

## Reports

Each sweep that produces a result writes `ngl-sweep-<UTC timestamp>.json` to the output directory. Existing files are never overwritten; if the name is taken, a number is appended.

| Field | Contents |
| --- | --- |
| `schema_version` | Currently `2`. |
| `timestamp_utc` | When the report was created. |
| `model` | The `--model` value. |
| `benchmark` | Path to `llama-bench`, and the llama.cpp build commit and number it reported. |
| `parameters` | Prompt tokens, generation tokens and repeats. |
| `saturation_threshold` | The `--threshold` value. |
| `baseline_gpu_layers` | The NGL that speedups are relative to. |
| `recommended` | The selected result, with the maximum TG throughput and threshold it was compared with. |
| `results` | One entry per measured NGL: PP and TG throughput, their standard deviations, speedup, backend, GPU, CPU and model type. |
| `failure` | The NGL and error that stopped the sweep, or `null`. |
| `unmeasured_layers` | Requested values without a usable result. |
| `warnings` | The warnings that were printed. |
| `runs` | The exact command and unmodified `llama-bench` rows for each measured NGL. |

`runs` is there because a throughput figure means little without its conditions. The raw rows hold settings that InferForge does not control or summarize, such as the thread count, batch sizes and individual samples. They let you explain why two reports differ, or apply another selection rule without repeating the benchmark.

Reports from before `schema_version` was introduced come in two forms. The earliest were a plain list of results; later ones were an object whose fields still exist with the same names and meanings.

Reports contain local file paths and hardware names, so look through them before sharing. The default `results/` directory is ignored by Git in this repository.

## Hardware validation

On December 29, 2026, the maintainer ran a complete sweep on a laptop with an NVIDIA T1200. It is one validation case: it shows InferForge completing a sweep with a CUDA build of `llama-bench` on this machine. It does not predict the speed or the best NGL of any other system.

| | |
| --- | --- |
| CPU | Intel Core i7-11850H |
| GPU | NVIDIA T1200 Laptop GPU, 4 GB VRAM |
| Operating system | Debian GNU/Linux 13.8 |
| NVIDIA driver | 550.163.01 |
| CUDA | 12.4, architecture `sm_75` |
| llama.cpp commit | `7bbd213` |
| Model | `ggml-org/Qwen3-1.7B-GGUF:Q4_K_M`, 1,276,487,680 bytes |
| Workload | 512 prompt tokens, 128 generated tokens, 3 repeats |
| Sweep | NGL 0 to 40 in steps of 5, threshold 99% |

That makes 54 measurements: 9 settings, 2 tests (PP and TG) and 3 repeats of each. All nine settings were measured, and the report contains no failure and no warnings.

| Requested NGL | PP tok/s | TG tok/s | TG speedup |
| ---: | ---: | ---: | ---: |
| 0 | 380.77 | 26.19 | 1.00x |
| 5 | 393.38 | 36.12 | 1.38x |
| 10 | 407.15 | 42.25 | 1.61x |
| 15 | 420.76 | 50.10 | 1.91x |
| 20 | 434.92 | 59.13 | 2.26x |
| **25** | **450.34** | **63.94** | **2.44x** |
| 30 | 464.67 | 54.69 | 2.09x |
| 35 | 464.58 | 55.04 | 2.10x |
| 40 | 464.81 | 54.93 | 2.10x |

- **PP** is the speed of reading the 512-token prompt in batches. It rose steadily to 465 tok/s at NGL 30 and then stayed level. It gained 22% over the whole sweep and does not affect the recommendation.
- **TG** is the speed of producing 128 tokens one at a time. It rose to 63.94 tok/s at NGL 25, then fell to about 55 tok/s from 30 onwards. Speedup is TG relative to NGL 0.

### Why NGL 25 was recommended

The highest TG average was 63.936267 tok/s, so a setting needed at least 99% of that, about 63.30 tok/s, to qualify. NGL 25 is the lowest tested value that does. Here it is also the only one, and the fastest, which is why it stands at 100% of the maximum:

| NGL 25 | Average | Standard deviation |
| --- | ---: | ---: |
| PP tok/s | 450.343661 | 1.213383 |
| TG tok/s | 63.936267 | 0.377936 |

Its TG speedup over NGL 0 was 2.440987924x. The values between the steps were not tested, so a setting such as 23 or 27 could be better. [`--layers`](#selected-layers) can check them.

### What this sweep does not show

- **How many layers were on the GPU.** The table lists the NGL that was requested. `llama-bench` repeats that number in its output, and InferForge checks only that the two match. The actual placement of the layers was not verified. In particular, 30, 35 and 40 exceed the 28 layers of Qwen3-1.7B plus its output layer, so they cannot each mean a different number of offloaded layers.
- **CPU-only speed.** NGL 0 is the baseline, but a CUDA build may still use the GPU for large batches at that setting; see the [explanation below](#historical-results).
- **Why TG fell above NGL 25.** Settings run in ascending order, so this sweep cannot separate the effect of NGL from a change in the machine during the run, such as temperature or power limits. The small deviation at NGL 25 describes only its three consecutive repeats.
- **That the numbers will repeat.** The historical sweep below used the same GPU model, CPU model and quantization with another llama.cpp build. It measured 17 tok/s instead of 26 at NGL 0, 118 instead of 55 from NGL 30, and led to a different recommendation. The cause is not known.

The report is `ngl-sweep-20261229T195011Z.json`, with schema version 2. Like all reports, it is not in this repository.

## Historical results

**These are historical figures, not validation of the current version.** The maintainer recorded them in September 2026 with an earlier version of InferForge that used the same `llama-bench` options. The [December 2026 sweep](#hardware-validation) did not reproduce them, and the raw reports are not in this repository. The numbers are as recorded; the text layout is that of the current version.

- **Model:** Qwen3-1.7B, `Q4_K_M`
- **GPU:** NVIDIA T1200 Laptop GPU, 4 GB, CUDA backend
- **CPU:** Intel Core i7-11850H
- **llama.cpp:** build 10866 (`9113cc188`)

```text
NGL sweep summary
-------------------------------------------------------
  NGL     PP tok/s     TG tok/s    Speedup
-------------------------------------------------------
    0       393.36        17.37      1.00x
    5       408.06        24.92      1.43x
   10       424.21        29.77      1.71x
   15       442.07        37.33      2.15x
   20       458.87        49.18      2.83x
   25       479.02        75.59      4.35x
   30       492.55       118.34      6.81x
   35       492.56       118.33      6.81x
   40       496.26       118.36      6.81x

PP = prompt processing, TG = token generation, Speedup = TG relative to NGL=0

Recommended configuration (among those tested)
----------------------------------------------
GPU layers       : 30
PP tok/s         : 492.55
TG tok/s         : 118.34
Maximum observed : 118.36
Max performance  : 99.99%
Threshold        : 99.00%
Speedup          : 6.81x
```

The measurements show TG levelling off somewhere above NGL 25 and no later than 30. They do not show why. The following explanations come from reading llama.cpp source code, in a different version from the one benchmarked, and have not been tested:

- **The plateau is probably full offload.** llama.cpp caps the effective NGL at the model's layer count plus one, for the output layer. Qwen3-1.7B has 28 layers, so 30, 35 and 40 should all behave like 29. If so, the plateau reflects the size of the model rather than a limit of the GPU.
- **NGL 0 is probably not a CPU-only baseline.** Even with no layers offloaded, a CUDA build can send operations on large batches to the GPU. That would explain why PP is already 393 tok/s at NGL 0 and rises by only 26% over the sweep.

## Limitations

### Validation status

| Area | Checked for the current version |
| --- | --- |
| Arguments, parsing, recommendation, warnings, reports | Yes, by automated tests with simulated `llama-bench` output |
| Installation from a clean clone | Yes, on Linux with Python 3.10 to 3.15 |
| Sweep with a real `llama-bench` on a CPU | Yes, with a tiny random-weight model: CPU builds of the llama.cpp source bundled in llama-cpp-python 0.3.4 and 0.3.38, and a Vulkan build of the latter on Mesa's software device |
| Sweep on a GPU | **Not confirmed for this version.** One complete sweep was run on an [NVIDIA T1200 with CUDA](#hardware-validation) and llama.cpp commit `7bbd213`, but the exact InferForge commit used was not recorded |
| Other GPUs and GPU backends | **No** |
| Number of layers actually offloaded | **No**, only that `llama-bench` reports the requested NGL |
| Running out of GPU memory during a sweep | **No** |
| Downloading a model from Hugging Face | **Not confirmed.** The GPU sweep used a Hugging Face model, but whether it was downloaded during the run was not recorded |

InferForge has no GPU-specific code of its own. Whether a GPU is used, and how it behaves, depends on your llama.cpp build, driver and hardware.

### What the benchmark leaves out

- **Your workload.** Every sweep uses 512 prompt tokens and 128 generated tokens from an empty context, with `llama-bench` defaults for everything else. Long contexts and parallel requests can perform differently.
- **GPU memory.** InferForge does not measure it. A larger context needs more memory than the benchmark does, so a setting that passes here can still fail in your application.
- **The model's layer count.** `llama-bench` does not report it, so InferForge cannot tell when several NGL values amount to the same configuration.

### Variation between runs

Throughput shifts with temperature, power limits and background load. Two T1200 sweeps in this repository's history recorded 16.18 and 17.37 tok/s at NGL 0, a difference of about 7%, while the default threshold margin is 1%. The [December 2026 sweep](#hardware-validation), with another llama.cpp build, differed far more. Settings also run in ascending order, so a machine that heats up during the sweep can put the later ones at a disadvantage. Repeat the sweep before acting on a small difference.

### llama.cpp compatibility

InferForge depends on the `llama-bench` options shown under [How it works](#how-it-works) and on five fields in its JSON output: `n_prompt`, `n_gen`, `n_gpu_layers`, `avg_ts` and `stddev_ts`. If a llama.cpp release removes or renames any of these, the sweep fails with an error. Other fields are optional and are stored as `null` when missing.

The `llama-bench` source was checked in 21 llama-cpp-python releases between 0.1.80 (August 2023) and 0.3.38 (November 2026). All of them always print these fields and accept these options, except for `-hf`, which is missing up to 0.3.16 (August 2025) and present from 0.3.17 (March 2026). With an older build, use a local file. Only the builds listed under [Validation status](#validation-status) were actually run.

InferForge sets no timeout, so a `llama-bench` process that hangs has to be stopped with Ctrl+C.

## Development

Install the package in editable mode with its development tools, then run the tests and Ruff:

```bash
pip install -e ".[dev]"
pytest
ruff check .
ruff format --check .
```

GitHub Actions runs the same checks for pull requests and for pushes to `main`, with the tests on Python 3.10 to 3.15.

The tests replace the `llama-bench` process with prepared output or, in one case, with a small script, so they need no GPU, model or llama.cpp build. They cover argument handling, executable discovery, process and JSON failures, unusable measurements, threshold boundaries, partial sweeps, warnings and report writing.

They do not show that InferForge works with a particular llama.cpp version, that any GPU backend behaves as expected, or that measured throughput is accurate. Those need a real `llama-bench` and the hardware in question.

All of the code is in [`inferforge/runner.py`](inferforge/runner.py), and the tests are in [`tests/test_runner.py`](tests/test_runner.py).

## License

InferForge is released under the [MIT License](LICENSE).
