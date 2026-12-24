# Contributing a Mac result

**We especially need benchmarks from Macs with 16–24 GB of unified memory.** We welcome every M-series Mac, including models with 8 GB, 32 GB or more. One standard run on your Mac helps us compare response speed, memory use and reliability across chips and RAM sizes.

If C6 cannot start or the benchmark stops early, please [share what happened](#4-submit-if-you-want-to). Those results help us identify where memory becomes a limit.

**Opt in by running `./contribute` yourself.** It runs built-in questions in a separate process and saves one local JSON file. It never watches normal chat, reads your projects, uploads a report or runs in the background after the command exits. There is no telemetry service or account setup.

## 1. Install and preview the fields

Follow the [installation guide](README.md#install). For a new install, choose `./qwen-mac prebuilt "$BASE"` to download just the finished model. If you already have C6, reuse its data folder. Run the commands from the release root. In the examples replace `$HOME/QwenMacModels` with your own absolute folder if different.

```sh
BASE="$HOME/QwenMacModels"
./contribute --preview
./qwen-mac chat "$BASE" --workspace small --plan
```

Quit Qwen 35B with Command-Q or stop the local browser server with Control-C before benchmarking. Leave power and any external model drive connected. Keep the lid open. Run only one model test at a time. Normal desktop use is fine. Set `--load dedicated` only if you have set the machine aside for the benchmark.

## 2. Run one test

The recommended test runs four fixed chat checks, then three 512-input, 128-output direct generation fixtures. It checks the reasoning and direct paths, streamed replies, prefix reuse, reset and shutdown. The chat stage includes a deliberate one-minute idle period. The direct benchmark follows only when the chat stage has a clean process result.

```sh
./contribute --base "$BASE" --mode standard --load desktop \
  --out "$BASE/qwen-standard-01.json"
```

Add `--computer macbook-air` if applicable. The accepted labels are `macbook-air`, `macbook-pro`, `mac-mini`, `mac-studio`, `imac`, `mac-pro`, `other` and `unspecified`. The script detects chip family and installed RAM. It does not ask for your serial number.

| Option | What changes |
| --- | --- |
| `--mode quick` | Four short chat checks only. Use this first if you are unsure the model fits. |
| `--mode standard` | The recommended test. Includes three direct generation fixtures. |
| `--mode sustained` | Chat checks and at least 30 minutes of mixed direct workloads per model if the guard permits. |
| `--storage auto` | Prefer temporary internal copies when all tested models can use that mode. Otherwise use in-place reads for all. |
| `--storage in-place` | Read experts on the model drive. No temporary internal weight copy. |
| `--storage staged` | Use an external model plus temporary internal expert copies. Reports a refusal if this storage plan is unavailable. |
| `--folder "/absolute/path/to/model"` | Replace `--base` with one or two finished kit folders. They must be on the same volume. |

The staged setting temporarily writes 16.875 GiB of expert weights per C6 process, once for chat and once for speed. These files are released when each process ends. Choose `--storage in-place` to avoid internal staging writes.

**Why a benchmark can refuse when chat works.** Chat, the Mac app and the local API warn and continue below the suggested free memory. The benchmark requires the full startup reserve to make runs comparable. A small C6 chat check needs 7.375 GiB free plus file-backed memory. A refusal is still a useful result.

Use a new output filename for every run. A memory, pressure, power or storage refusal can end a run with a nonzero exit status. If a JSON file was saved, review and share that failure just like a successful visit. Do not disable the guard. If setup itself failed and no file exists, describe the failed step without including paths or logs.

## Understanding the original Qwen comparison

The [published comparison](RESULTS.md) uses Qwen's original BF16 text weights. The standard contributor test measures how C6 runs on your machine. You do not need to download the 103.41 GiB original text weights. Please keep your local speed measurement separate from the original-weight timing on the development Mac. Different hardware, prompt sizes, storage settings and caching change the results.

### Optional four-bit diagnostic

Use this only to investigate how the six-bit projections change performance on the same device. The optional `--paired` control is an MLX four-bit conversion. It does **not** run original BF16 Qwen. Label these reports as four-bit diagnostics. For ordinary submissions, use the single-model C6 command above.

The optional `./qwen-mac get "$BASE" --pair` builds the four-bit control first and shares 56 files with C6 on APFS. Reserve at least 77.68 GiB plus scratch space. If you already downloaded the inputs, `./qwen-mac build "$BASE" --pair` works offline. Adding the control after a standalone C6 can require another 29.12 GiB. For separate copies, use `./qwen-mac build "$BASE" --pair --separate` with fresh outputs, at least 105.28 GiB plus scratch space and a filesystem supporting hard links.

```sh
./contribute --base "$BASE" --paired --mode standard \
  --out "$BASE/qwen-pair-01.json"
```

If you have time, repeat with `--reverse` and a second filename. Use the same Mac, volume, power, storage option and background load. If the first visit fails, the runner stops. A separate C6-only run is useful in this case. A repeat is another observation of the same machine.

## 3. Inspect before sharing

```sh
./contribute --inspect "$BASE/qwen-standard-01.json"
cat "$BASE/qwen-standard-01.json"
```

Inspection checks allowed fields, kit version, model IDs, workload and the order of completed or stopped visits. The summary shows a subset of the information. Read the actual file before sharing. A report records the following when available.

- Chip family, RAM, optional computer class, software versions, storage connection category, power and chosen load class.
- Kit and runner fingerprints, profile, workspace, context length, cache layout, staging, model and preset fingerprints.
- Available memory and pressure at stage boundaries, thermal categories, memory peaks, swap growth, disk counters, stop reason category, startup and shutdown times.
- Correctness flags for the four fixed chat checks, reasoning counts, time to first output and prefix reuse. Direct benchmarks include token counts, timing, generation rate, token gaps and hashes of fixed test inputs and model outputs.

No personal prompt or answer text, project contents, file paths, drive names, hardware serials, account names, credentials or raw errors are report fields. A hardware and software combination could still be distinctive. Do not share a report if you are uncomfortable with that. The JSON schema is for reproducible testing. It cannot authenticate a person or prove two runs used different physical computers.

## 4. Submit if you want to

Open a [Mac benchmark issue](https://github.com/RishTheFish21/qwen35-mac/issues/new?template=mac-benchmark.md) and attach just the reviewed `.json` file or paste its full contents in a fenced JSON block. Include the release tag or commit and mention whether it is a repeat on the same machine. A public issue is visible to others. There is no automatic submission. Do not attach a Terminal transcript, chat history, model weights, cache folders or screenshots of your desktop.

For code contributions, keep the normal chat path local, avoid collecting additional fields by default and include a test for a changed measurement or report field. Run `python3.12 -IB -m unittest discover -s tests` from the release root. Do not commit model data, locally built app bundles or private reports. To check the published aggregate math without installing the model, run `python3.12 -IB check_results.py`.
