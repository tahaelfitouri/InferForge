# InferForge

InferForge is a small command-line tool that benchmarks a model with llama.cpp's `llama-bench` at several GPU-layer offload settings (`-ngl`, "NGL") and recommends the lowest tested setting that is close to the fastest one observed.

## What problem it solves

llama.cpp can place some or all of a model's layers on the GPU. More offload is usually faster, but it also uses more GPU memory, and beyond some point extra layers may add little or nothing. Where that point lies depends on the model, quantization, hardware and llama.cpp build, so it has to be measured.

`llama-bench` can take the measurements. InferForge adds the sweep, validation of each result, a recommendation rule, and a JSON report that records how the numbers were obtained.

## How it works

1. Locate and check the `llama-bench` executable, the model argument and the output directory.
2. Run `llama-bench` once per NGL value, in ascending order, with 512 prompt tokens and 128 generated tokens.
3. Read two separate measurements from each run:
   - **PP tok/s**: prompt-processing throughput
   - **TG tok/s**: token-generation throughput
4. Reject anything unusable: a failed process, invalid JSON, a missing measurement, or a throughput that is not a positive finite number.
5. Compare the configurations, print a summary and save a report.

The sweep stops at the first failure, because the usual cause is running out of GPU memory and higher values would fail too. Earlier measurements are kept, and the report and exit code mark the sweep as partial.

## Requirements

- Linux
- Python 3.10 or newer (no third-party runtime dependencies)
- A [llama.cpp](https://github.com/ggml-org/llama.cpp) build that includes `llama-bench`, with GPU support for your hardware

InferForge does not contain GPU-specific code. Which GPUs work depends on the llama.cpp build.

## Installation

```bash
git clone https://github.com/tahaelfitouri/InferForge.git
cd InferForge
python3 -m venv .venv
.venv/bin/pip install .
```

This installs the command as `.venv/bin/inferforge`; activate the environment to call it as `inferforge`. Running from a checkout without installing also works:

```bash
python3 inferforge/runner.py --help
```

## Configuration

`llama-bench` is looked up in this order:

1. `--benchmark-path PATH`
2. the `LLAMA_BENCH_PATH` environment variable
3. `llama-bench` on `PATH`

If the first or second is set but unusable, InferForge stops instead of trying the next one, so it never benchmarks a different build than the one you named.

| Option | Default | Meaning |
| --- | --- | --- |
| `--layers 0,5,10` | `0,1,5,10` | NGL values to test. Duplicates are removed. |
| `--auto` | off | Test 0, STEP, 2×STEP, … up to LIMIT. Cannot be combined with `--layers`. |
| `--step N` | `5` | Step for `--auto` |
| `--limit N` | `40` | Upper bound for `--auto`; tested only if it is a multiple of the step |
| `--model MODEL` | `ggml-org/Qwen3-1.7B-GGUF:Q4_K_M` | Local `.gguf` file, or Hugging Face `<user>/<repo>[:quant]` |
| `--benchmark-path PATH` | see above | `llama-bench` executable |
| `--repeats N` | `3` | Measurements averaged per configuration |
| `--threshold F` | `0.99` | Fraction of the maximum TG throughput to reach, above 0 and at most 1 |
| `--output-dir DIR` | `./results` | Where reports are written |
| `--dry-run` | off | Check the configuration and print the commands without running them |

`llama-bench` downloads Hugging Face models itself on first use. InferForge captures its output, so no download progress is shown.

| Exit code | Meaning |
| --- | --- |
| 0 | Every configuration was measured |
| 1 | No usable result, or the report could not be saved |
| 2 | Invalid arguments or configuration; nothing was run |
| 3 | Partial sweep; a report was saved |

## Usage

```bash
export LLAMA_BENCH_PATH=/path/to/llama.cpp/build/bin/llama-bench

# Check the setup first
inferforge --auto --dry-run

# Sweep NGL 0, 5, ..., 40 with the default model
inferforge --auto --step 5 --limit 40

# Selected values, local model, more repeats
inferforge --model ./model.gguf --layers 0,10,20,30 --repeats 5
```

## Example output

These numbers were measured by the maintainer on one laptop with an earlier version of InferForge that used the same `llama-bench` parameters. They are shown in the current output format and are an example, not a prediction for other systems. The percentage was computed from unrounded values.

Setup: Qwen3-1.7B `Q4_K_M`, NVIDIA T1200 Laptop GPU (4 GB), Intel Core i7-11850H, CUDA backend, llama.cpp build 10866 (`9113cc188`).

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

Two things to know when reading this:

- **The plateau is full offload, not a hardware limit.** Qwen3-1.7B has 28 layers, and llama.cpp counts the output layer as one more, so every value from 29 up is the same configuration. The rows for 30, 35 and 40 differ only by measurement noise.
- **NGL 0 is not a CPU-only run.** With a CUDA build, llama.cpp can still send large-batch operations to the GPU when no layers are offloaded. This affects prompt processing in particular, which is why PP barely changes across the table.

## How the recommendation works

With `max_tg` as the highest token-generation throughput in the sweep:

```text
recommended = lowest tested NGL where TG >= threshold * max_tg
```

- Only TG throughput is used. PP throughput is reported but does not influence the choice.
- Speedup is TG throughput divided by that of the lowest NGL measured. That is normally NGL 0; otherwise InferForge says so.
- The result is a statement about the configurations you tested. It is not a universal saturation point of the hardware.

InferForge prints a warning, and stores it in the report, when the sweep is incomplete, no GPU was reported, the recommendation is the highest value measured (so no plateau was seen), or run-to-run variation is larger than the threshold margin.

## Reports

Each sweep writes a new `ngl-sweep-<UTC timestamp>.json`. Existing files are never overwritten; a numeric suffix is added if the name is taken.

| Field | Content |
| --- | --- |
| `schema_version` | `2` |
| `timestamp_utc`, `model`, `saturation_threshold` | As in earlier reports |
| `benchmark` | Executable path, llama.cpp build commit and number |
| `parameters` | Prompt tokens, generated tokens, repeats |
| `baseline_gpu_layers` | NGL that speedups are relative to |
| `recommended` | The chosen entry of `results`, plus the maximum and threshold it was compared with |
| `results` | Per NGL: PP and TG throughput with standard deviations, speedup, backend, GPU, CPU, model type |
| `failure`, `unmeasured_layers` | The error that stopped the sweep and the values not measured |
| `warnings` | The warnings that were printed |
| `runs` | Exact command and unmodified `llama-bench` rows for each successful run, including thread count, batch sizes and individual samples |

Reports from earlier versions have no `schema_version`. All of their fields still exist with the same meaning, except that `results` is now always sorted by NGL.

Reports contain local file paths and hardware names. Check them before sharing.

## Limitations

- One workload is measured: 512 prompt tokens, 128 generated tokens, starting from an empty context, with `llama-bench` defaults for everything else. Long contexts or parallel requests can behave differently and need more memory, so a setting that fits here may not fit in your application.
- GPU memory use is not measured.
- InferForge cannot tell how many layers a model has, so it cannot detect that several NGL values are equivalent.
- Results depend on temperature, power limits and background load. Configurations run one after another in ascending order, so heating up during a sweep can bias later rows. In this repository's history, two sweeps on the same machine measured 16.18 and 17.37 tok/s at NGL 0, a 7% difference. Repeat a sweep before relying on small differences.
- There is no timeout. Ctrl+C stops the sweep and keeps the completed measurements.
- `llama-bench` output can change between llama.cpp versions. InferForge needs `n_prompt`, `n_gen`, `n_gpu_layers` and `avg_ts`, and reports an error if they are missing.

## Tests

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

The tests replace the `llama-bench` process with simulated output. They need no GPU, model or llama.cpp installation, and they do not check compatibility with a particular llama.cpp version.

## License

[MIT](LICENSE)
