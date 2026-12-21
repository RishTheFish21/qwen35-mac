# Qwen4 35B on Apple silicon

This local preview runs text generation and measures fixed workloads on your own machine. The archive contains the Python source and an environment lock. Supply a separate, verified local Qwen checkpoint in the project's four-bit control format or a v2 bundle. A raw Hugging Face checkout or GGUF file cannot be used here.

## Install

Use a native Apple silicon Python 3.12 on macOS, with the machine plugged into power. In the extracted folder run

```sh
shasum -a 256 -c SHA256SUMS
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r evals/q35-mac-hashes.txt
.venv/bin/python -B evals/q35_dependency_audit.py
./qwen35-bench --preview
```

Package installation needs internet access or a local package cache. The benchmark takes no user prompts and sends no reports. The model files stay on the selected drive. Keep it connected throughout a session. Set `MODEL` to the absolute directory of your unpacked model. The launchers change to the archive directory, so use absolute paths for models and any external reports.

## Run

```sh
MODEL="/absolute/path/to/the/v2/bundle"
./qwen35 --folder "$MODEL" --check --verify
./qwen35 --folder "$MODEL" --plan
./qwen35 --folder "$MODEL" --max-tokens 96 "Explain why seasons change."
```

Use `--check` without `--verify` for a control folder. The full v2 check reads every weight file and can take a while. If the guard refuses the launch, preserve the message and wait for free memory, power or drive space. Start with `--slots 8` for a smaller cache. A smaller cache can cause substantial disk reads. Avoid other model workers. The guard checks current pressure and does not make a particular computer or profile a validated target.

### Independent questions about a text file

Run `./qwen35-read --folder "$MODEL"` with a verified v2 model on external storage and AC power. Drop one local UTF-8 text file into Terminal, press Return, then ask a question. Each turn starts with the document and the current question. Use `/reset` to switch documents and `/quit` to release the model. Input and displayed answers are local. Terminal scrollback and normal operating system memory management still apply. The reader requires temporary internal storage for all expert banks and at least 64 GiB left over.

For the tested 1,920 to 8,192 token input range, the reader can reuse a single checkpoint of the unchanged input before the question. It uses a 16,384-token context, Low effort, up to 2,048 thinking and 2,048 answer tokens, with a separate closing marker. It never trims an oversized document. A question outside the reuse range that still fits the context is read in full. Test the shortcut with `./qwen35-read --folder "$MODEL" --self-test 4096` or choose 8192. This asks three synthetic numeric questions without loading any user document.

### Experimental options for v2 bundles

The optional `--prefill-order sorted-exact` groups the routed projections. The experimental `sorted-bf16` and `sorted-fp16` variants enable different floating-point arithmetic and can change answers. Each sorted option reserves an additional 384 MiB. They apply to 256–960 tokens, and to 1,920–8,192 tokens if the full input fits the reserved prompt span with `--prefetch-prompt` enabled. Decoding keeps the default path. Start with the ordinary profile for reference.

A v2 model can use `--prefill-order grouped` to sort the routed calls by expert or `--prefill-order demand` to divide the requested experts into three groups. In the latter mode GPU work on frequently used experts can overlap reads of the remaining weights. Both options add 320 MiB to the memory estimate and apply to 256–960 new prompt tokens in 96-token chunks. Shorter prompts, longer windows, fully resident layers and ordinary generation retain the original order. The plan and local benchmark report which option was selected. Check the plan with `--plan` before committing to a cache size.

Use `--stream-embedding` to fetch only requested input rows and keep up to 2,048 in memory. The output head stays resident. For long inputs, `--prompt-span 4096` reuses expert rows across prompt chunks. Choose a span of 2,048, 4,096 or 8,192 within the context length. With `--prefetch-prompt`, the runtime reads the next expert bank during computation for groups of at least 1,920 tokens. Shorter groups stay on demand. If no span is given it picks the largest supported by the context. Extra scratch space can reduce the number of cached experts. These switches are optional, and the benchmark accepts the same options.

```sh
./qwen35 --folder "$MODEL" --context 4096 --stream-embedding --prefetch-prompt --plan
```

## Compare

Use a new report name for each command. Choose `--load desktop` for a normal workload or `--load dedicated` if the computer is idle. Keep the context, background load and drive fixed for both models.

```sh
./qwen35-bench --folder "$MODEL" --load desktop --slots 8 --mode smoke --report smoke.json
./qwen35-bench --inspect smoke.json
./qwen35-bench --folder "$MODEL" --load desktop --context 4096 --mode standard --report standard.json
./qwen35-bench --folder "$MODEL" --load desktop --context 4096 --mode sustained --report sustained.json
```

A smoke run checks one short generation. Standard measures three 512-token prompts with a 128-token limit. Sustained runs mixed lengths for at least 30 minutes. Inspect two reports together with `./qwen35-bench --inspect A.json B.json`. Changes are B minus A. The comparison checks the machine class and workload. Keep matched runs from one physical Mac together.

Reports include hardware class, OS, versions, performance, pressure, swap changes and fingerprints. Review the file before sharing it. The benchmark checks execution and stability. It cannot establish answer quality. The inspector accepts earlier v1 reports. In v2 an unavailable or wrapped OS disk counter is recorded as null. It cannot be interpreted as zero traffic. Preserve any failures alongside successes. Source files for research commands are included for build identification only. Use the three launchers above in this preview.


### Optional temporary space on the Mac

This v2g preview checks one complete temporary bank while copying the next. Two 2 MiB buffers let reads and writes overlap. The verifier uses a separate 4 MiB buffer. The worker waits for all 40 checksums before switching to the copies. A failed copy or checksum stops startup and releases the temporary files. The change affects the optional temporary storage mode only.

On an external v2 model, add `--temporary-local` to the plan, generation, or benchmark command to copy and verify the expert banks on internal storage. Inspect `temporary_expert_bytes` in the plan before use. This needs that space plus at least 64 GiB free on the internal Data volume. Keep the source drive connected. Input, output, and lookup weights still come from it. Each launch writes the banks again. The temporary files have no permanent names and the OS releases them on exit. Use this option for longer sessions where any speedup is worth the startup delay and writes. A benchmark includes copying in its load time. Compare the same input and settings with and without the flag.

## Inventory

See [NOTICES.md](NOTICES.md) for the scope of the dependency checks, source model references and open licensing decisions. This local preview includes no weights. Verify the archive digest against the source you obtained it from before running the supplied code.
